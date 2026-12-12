
import json
import logging
import os
import random
import signal
import socket
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import yaml
from confluent_kafka import Producer
from faker import Faker
from jsonschema import FormatChecker, ValidationError, validate

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(module)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("playproof.producer")





PLAY_EVENT_SCHEMA = {
    "type": "object",
    "properties": {
        "event_id": {"type": "string"},
        "user_id": {"type": "integer", "minimum": 100000, "maximum": 199999},
        "account_age_days": {"type": "integer", "minimum": 0},
        "track_id": {"type": "string", "pattern": "^trk_[0-9]{5}$"},
        "artist_id": {"type": "string", "pattern": "^art_[0-9]{4}$"},
        "track_duration_sec": {"type": "integer", "minimum": 60, "maximum": 600},
        "play_duration_sec": {"type": "number", "minimum": 0},
        "device_id": {"type": "string"},
        "device_type": {"enum": ["mobile", "desktop", "web", "smart_speaker", "tv"]},
        "ip_address": {"type": "string", "format": "ipv4"},
        "country": {"type": "string", "pattern": "^[A-Z]{2}$"},
        "timestamp": {"type": "string", "format": "date-time"},
        "is_fake": {"type": "integer", "minimum": 0, "maximum": 1},
        "sent_at": {"type": "number"},
    },
    "required": [
        "event_id", "user_id", "track_id", "artist_id", "play_duration_sec",
        "track_duration_sec", "device_id", "ip_address", "country", "timestamp", "is_fake",
    ],
}

# Size of the simulated music catalog 
N_TRACKS = 5000
N_ARTISTS = 500

# Minimum playback duration for a play to qualify in this simulation
ROYALTY_THRESHOLD_SEC = 30  

# Country codes / Device types and their relative sampling weights
COUNTRIES = ["US", "GB", "DE", "FR", "JP", "TW", "BR", "MX", "CA", "AU", "KR", "IN"]
COUNTRY_WEIGHTS = [0.30, 0.08, 0.07, 0.06, 0.08, 0.05, 0.08, 0.06, 0.05, 0.04, 0.05, 0.08]
DEVICE_TYPES = ["mobile", "desktop", "web", "smart_speaker", "tv"]
DEVICE_WEIGHTS = [0.62, 0.15, 0.12, 0.07, 0.04]

# IP prefixes used to simulate data center / VPN traffic and residential traffic.
DATACENTER_SUBNETS = ["45.13.104", "185.220.101", "103.152.220", "194.36.55", "89.187.163"]
RESIDENTIAL_FIRST_OCTETS = [24, 67, 73, 98, 108, 112, 174, 180, 201, 220]


# Distribution of patterns among simulated fake plays.
FAKE_PATTERN_WEIGHTS = {
    "bot_farm": 0.40,        # Bots share IPs or devices and skip just after 30 seconds.
    "track_looping": 0.25,   # One account repeatedly plays the same track.
    "fresh_accounts": 0.20,  # Newly created accounts play only the targeted artist.
    "vpn_geo_hop": 0.15,     # A VPN play appears in a country different from the account's signup country.
}


class PlayEventGenerator:

    def __init__(self, fake_rate: float = 0.05, seed: Optional[int] = None, scenario_seed: int = 42):

        # Per-event randomness: different every run unless a seed is given
        self.rng = random.Random(seed)
        self.fake = Faker()
        if seed is not None:
            Faker.seed(seed)
        self.fake_rate = fake_rate

        # Fixed scenario: the same bots, boosted artists and bot devices in every
        # producer replica and after every restart, so the model learns stable patterns
        scenario = random.Random(scenario_seed)

        # Sample distinct users for the bot farm, track looping, and fresh account scenarios
        all_users = list(range(100000, 200000))
        sampled = scenario.sample(all_users, 1100)
        self.bot_users: List[int] = sampled[:600]
        self.loop_users: List[int] = sampled[600:800]
        self.fresh_users: List[int] = sampled[800:1100]

        # Select artists and their tracks as targets for artificial stream boosting
        self.boosted_artists: List[int] = scenario.sample(range(N_ARTISTS), 8)
        self.boosted_tracks: List[int] = [t for t in range(N_TRACKS) if self._artist_of(t) in self.boosted_artists]

        # Simulate a bot farm that shares a small pool of devices
        self.bot_devices = [f"dev_{scenario.getrandbits(48):012x}" for _ in range(25)]

        # Use Zipf-like weights so higher-ranked tracks are sampled more often
        self._track_weights = [1 / (rank + 1) ** 0.9 for rank in range(N_TRACKS)]

        # Prepare matching lists of fake-play patterns and their sampling weights
        self._patterns = list(FAKE_PATTERN_WEIGHTS)
        self._pattern_weights = list(FAKE_PATTERN_WEIGHTS.values())


    @staticmethod
    def _artist_of(track: int) -> int:
        return (track * 7919) % N_ARTISTS

    @staticmethod
    def _track_duration(track: int) -> int:
        return random.Random(f"trk{track}").randint(120, 360)

    @staticmethod
    def _profile(user_id: int) -> Dict[str, Any]:
        r = random.Random(f"user{user_id}")
        return {
            "country": r.choices(COUNTRIES, COUNTRY_WEIGHTS)[0],
            "device_type": r.choices(DEVICE_TYPES, DEVICE_WEIGHTS)[0],
            "device_id": f"dev_{r.getrandbits(48):012x}",
            "home_ip": f"{r.choice(RESIDENTIAL_FIRST_OCTETS)}.{r.randint(0, 255)}.{r.randint(0, 255)}.{r.randint(1, 254)}",
            "account_age_days": r.randint(0, 3) if r.random() < 0.02 else int(min(r.lognormvariate(5.5, 1.2), 4000)),
            "uses_vpn": r.random() < 0.02,
            "loop_track": r.randrange(N_TRACKS),
        }

    def _datacenter_ip(self) -> str:
        return f"{self.rng.choice(DATACENTER_SUBNETS)}.{self.rng.randint(1, 254)}"

    def _popular_track(self) -> int:
        return self.rng.choices(range(N_TRACKS), weights=self._track_weights)[0]

    def _build(self, user_id: int, track: int, play_sec: float, *, account_age: int, device_id: str,
               device_type: str, ip: str, country: str, is_fake: int) -> Dict[str, Any]:
        track_sec = self._track_duration(track)
        return {
            "event_id": self.fake.uuid4(),
            "user_id": user_id,
            "account_age_days": account_age,
            "track_id": f"trk_{track:05d}",
            "artist_id": f"art_{self._artist_of(track):04d}",
            "track_duration_sec": track_sec,
            "play_duration_sec": round(min(play_sec, track_sec), 1),
            "device_id": device_id,
            "device_type": device_type,
            "ip_address": ip,
            "country": country,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "is_fake": is_fake,
            "sent_at": time.time(),
        }

    # generate a normal playback event -----------------------------------------------------------
    def _real(self) -> Dict[str, Any]:

        # Select a user and sample a track based on its popularity
        user_id = self.rng.randint(100000, 199999)
        p = self._profile(user_id)
        track = self._popular_track()
        track_sec = self._track_duration(track)

        # Simulate a full listen 55% of the time. Otherwise, sample a shorter listen
        if self.rng.random() < 0.55:
            play_sec = track_sec
        else:
            play_sec = self.rng.uniform(3, track_sec)

        # Allow the playback IP and country to vary across events
        ip = p["home_ip"] if self.rng.random() < 0.9 else f"{self.rng.choice(RESIDENTIAL_FIRST_OCTETS)}.{self.rng.randint(0, 255)}.{self.rng.randint(0, 255)}.{self.rng.randint(1, 254)}"
        country = p["country"] if self.rng.random() < 0.97 else self.rng.choice(COUNTRIES)

        # Use a data center IP for normal users whose profiles indicate VPN use
        if p["uses_vpn"]:  
            ip = self._datacenter_ip()
        return self._build(user_id, track, play_sec, account_age=p["account_age_days"], device_id=p["device_id"],
                           device_type=p["device_type"], ip=ip, country=country, is_fake=0)

    # generate a fake playback event -----------------------------------------------------------
    def _fake_bot_farm(self) -> Dict[str, Any]:
        user_id = self.rng.choice(self.bot_users)
        p = self._profile(user_id)

        # Use a shared device pool, a data center IP, and a short play of a boosted track
        return self._build(
            user_id, self.rng.choice(self.boosted_tracks), self.rng.uniform(30.5, 38),
            account_age=self.rng.randint(1, 90), device_id=self.rng.choice(self.bot_devices),
            device_type=self.rng.choice(["web", "desktop"]), ip=self._datacenter_ip(),
            country=p["country"], is_fake=1,
        )

    def _fake_track_looping(self) -> Dict[str, Any]:
        user_id = self.rng.choice(self.loop_users)
        p = self._profile(user_id)

        # Use the account's fixed loop value to select the same boosted track each time
        track = self.boosted_tracks[p["loop_track"] % len(self.boosted_tracks)]

        # Simulate a full listen 70% of the time and a 31–60 second listen otherwis
        play_sec = self._track_duration(track) if self.rng.random() < 0.7 else self.rng.uniform(31, 60)
        return self._build(user_id, track, play_sec, account_age=p["account_age_days"], device_id=p["device_id"],
                           device_type=p["device_type"], ip=p["home_ip"], country=p["country"], is_fake=1)

    def _fake_fresh_accounts(self) -> Dict[str, Any]:
        user_id = self.rng.choice(self.fresh_users)
        p = self._profile(user_id)
        return self._build(
            user_id, self.rng.choice(self.boosted_tracks), self.rng.uniform(30.5, 90),
            account_age=self.rng.randint(0, 3), device_id=p["device_id"], device_type="mobile",
            ip=self._datacenter_ip() if self.rng.random() < 0.6 else p["home_ip"],
            country=p["country"], is_fake=1,
        )

    def _fake_vpn_geo_hop(self) -> Dict[str, Any]:
        user_id = self.rng.randint(100000, 199999)
        p = self._profile(user_id)

        # Choose a playback country that differs from the user's home country
        country = self.rng.choice([c for c in COUNTRIES if c != p["country"]])

        # # Favor boosted tracks and use a data center IP to simulate VPN traffic
        track = self.rng.choice(self.boosted_tracks) if self.rng.random() < 0.8 else self._popular_track()
        return self._build(user_id, track, self.rng.uniform(30.5, 45), account_age=p["account_age_days"],
                           device_id=p["device_id"], device_type=p["device_type"], ip=self._datacenter_ip(),
                           country=country, is_fake=1)

    # ---- public -----------------------------------------------------------
    def generate(self) -> Dict[str, Any]:
        if self.rng.random() < self.fake_rate:
            pattern = self.rng.choices(self._patterns, weights=self._pattern_weights)[0]
            return getattr(self, f"_fake_{pattern}")()
        return self._real()


class PlayEventProducer:

    def __init__(self, config_path: str = "/app/config.yaml"):
        self.config = self._load_config(config_path)
        self.kafka_cfg = self.config["kafka"]
        self.producer_cfg = self.config["producer"]
        self.bootstrap_servers = self.kafka_cfg["bootstrap_servers"]
        self.topic = self.kafka_cfg["topic"]
        self.interval = float(self.producer_cfg["interval_seconds"])
        self.generator = PlayEventGenerator(fake_rate=float(self.producer_cfg["fake_rate"]))

        self.running = False
        self.sent = 0
        self.fake_sent = 0
        self.delivered = 0
        self.failed = 0

        producer_config = {
            **self._kafka_settings(self.kafka_cfg),
            "client.id": f"playproof-producer-{socket.gethostname()}",
            "acks": "all",
            "enable.idempotence": True,
            "compression.type": "gzip",
            "linger.ms": 5,
            "batch.size": 16384,
        }

        try:
            self.producer = Producer(producer_config)
            logger.info("Kafka producer initialized (bootstrap=%s)", self.bootstrap_servers)
        except Exception:
            logger.exception("Failed to initialize Kafka producer")
            raise

        signal.signal(signal.SIGINT, self.shutdown)
        signal.signal(signal.SIGTERM, self.shutdown)

    @staticmethod
    def _load_config(path: str) -> Dict[str, Any]:
        with open(path, "r") as f:
            return yaml.safe_load(f)

    @staticmethod
    def _kafka_settings(kafka_cfg: Dict[str, Any]) -> Dict[str, Any]:
        """Settings from config.yaml; only the username / password come from the environment (.env)."""
        protocol = kafka_cfg.get("security_protocol", "PLAINTEXT").upper()
        settings = {"bootstrap.servers": kafka_cfg["bootstrap_servers"], "security.protocol": protocol}
        if protocol.startswith("SASL"):
            username, password = os.getenv("KAFKA_USERNAME"), os.getenv("KAFKA_PASSWORD")
            if not username or not password:
                raise ValueError(f"security_protocol is {protocol}: set KAFKA_USERNAME and KAFKA_PASSWORD in .env")
            settings.update({
                "sasl.mechanism": kafka_cfg.get("sasl_mechanism", "PLAIN"),
                "sasl.username": username,
                "sasl.password": password,
            })
        return settings

    def delivery_report(self, err, msg):
        if err is not None:
            self.failed += 1
            logger.error("Message delivery failed: %s", err)
        else:
            self.delivered += 1

    @staticmethod
    def validate_event(event: Dict[str, Any]) -> bool:
        try:
            validate(instance=event, schema=PLAY_EVENT_SCHEMA, format_checker=FormatChecker())
            return True
        except ValidationError as e:
            logger.error("Invalid play event: %s", e.message)
            return False

    def send_event(self) -> bool:
        event = self.generator.generate()
        if not self.validate_event(event):
            return False

        try:
            self.producer.produce(
                self.topic,
                key=str(event["user_id"]),  # Use the user ID as the key to keep each user's events in the same partition
                value=json.dumps(event),
                callback=self.delivery_report,
            )
        except BufferError:
            logger.warning("Local producer queue is full, waiting for deliveries...")
            self.producer.poll(1)
            return False
        except Exception:
            logger.exception("Error producing message")
            return False

        self.producer.poll(0)
        self.sent += 1
        self.fake_sent += event["is_fake"]
        if self.sent % 1000 == 0:
            logger.info(
                "sent=%d delivered=%d failed=%d fake_ratio=%.2f%%",
                self.sent, self.delivered, self.failed, 100 * self.fake_sent / self.sent,
            )
        return True

    def run(self):
        logger.info(
            "Starting PlayProof producer -> topic=%s interval=%.3fs fake_rate=%.2f%%",
            self.topic, self.interval, 100 * self.generator.fake_rate,
        )
        self.running = True
        try:
            while self.running:
                if self.send_event() and self.interval > 0:
                    time.sleep(self.interval)
        finally:
            logger.info("Flushing pending messages...")
            remaining = self.producer.flush(30)
            if remaining:
                logger.warning("%d messages were not delivered before shutdown", remaining)
            logger.info("Producer stopped (sent=%d, delivered=%d, failed=%d)", self.sent, self.delivered, self.failed)

    def shutdown(self, signum=None, frame=None):
        logger.info("Received signal %s, shutting down...", signum)
        self.running = False


if __name__ == "__main__":
    PlayEventProducer().run()
