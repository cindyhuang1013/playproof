"""Inject bad play events to test the DLQ, de-duplication and the training quality gate.

Run it inside the Docker network (uses the producer image and .env):
  docker compose run --rm --no-deps --entrypoint python3 producer inject_bad_data.py --mode all
  docker compose run --rm --no-deps --entrypoint python3 producer inject_bad_data.py --mode flood --count 20000

Modes and what should happen:
  garbage    non-JSON / truncated JSON      -> DLQ, reason "unparseable"
  negative   play_duration_sec < 0          -> DLQ, reason "invalid_values"
  duplicate  one valid event sent N times   -> exactly 1 row in bronze
  all        garbage + negative + duplicate
  flood      many bad events                -> next training DAG run fails at quality_gate (dlq_ratio)
"""
import argparse
import json
import logging
import random
import time

from confluent_kafka import Producer

from main import PlayEventGenerator, PlayEventProducer

logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)
logger = logging.getLogger("playproof.inject")

GARBAGE = [
    b"this is not json",
    b'{"event_id": "abc", "user_id": ',
    b"\x00\xff\xfe\x00",
    b"[1, 2, 3",
    b"",
]


def send(producer: Producer, topic: str, key: str, value: bytes) -> None:
    while True:
        try:
            producer.produce(topic, key=key, value=value)
            producer.poll(0)
            return
        except BufferError:
            producer.poll(0.5)


# Send malformed payloads to verify that Spark routes them to the DLQ as "unparseable".
def inject_garbage(producer: Producer, topic: str, count: int) -> None:
    for i in range(count):
        send(producer, topic, f"garbage-{i}", GARBAGE[i % len(GARBAGE)])
    logger.info("garbage: sent %d malformed messages  -> expect DLQ reason 'unparseable'", count)


# Send valid JSON with a negative play duration to test the "invalid_values" rule.
def inject_negative(producer: Producer, topic: str, count: int, gen: PlayEventGenerator) -> None:
    for i in range(count):
        event = gen.generate()
        event["event_id"] = f"neg-{int(time.time())}-{i}"
        event["play_duration_sec"] = -round(random.uniform(1, 300), 1)
        send(producer, topic, str(event["user_id"]), json.dumps(event).encode())
    logger.info("negative: sent %d events with play_duration_sec < 0 -> expect DLQ reason 'invalid_values'", count)


# Replay one valid event with the same event_id and check that Bronze keeps one row.
def inject_duplicate(producer: Producer, topic: str, count: int, gen: PlayEventGenerator) -> str:
    event = gen.generate()
    event["event_id"] = f"dup-{int(time.time())}"
    payload = json.dumps(event).encode()
    for _ in range(count):
        send(producer, topic, str(event["user_id"]), payload)
    logger.info("duplicate: sent event_id=%s %d times -> expect exactly 1 row in bronze", event["event_id"], count)
    return event["event_id"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["garbage", "negative", "duplicate", "all", "flood"], default="all")
    parser.add_argument("--count", type=int, default=20, help="messages per mode (flood: total)")
    args = parser.parse_args()

    # Same config.yaml and Kafka settings (with or without password) as the producer
    kafka_cfg = PlayEventProducer._load_config("/app/config.yaml")["kafka"]
    topic = kafka_cfg["topic"]
    producer = Producer({
        **PlayEventProducer._kafka_settings(kafka_cfg),
        "client.id": "playproof-bad-data-injector",
    })
    gen = PlayEventGenerator()

    dup_id = None
    if args.mode in ("garbage", "all"):
        inject_garbage(producer, topic, args.count)
    if args.mode in ("negative", "all"):
        inject_negative(producer, topic, args.count, gen)
    if args.mode in ("duplicate", "all"):
        dup_id = inject_duplicate(producer, topic, args.count, gen)
    if args.mode == "flood":
        inject_garbage(producer, topic, args.count // 2)
        inject_negative(producer, topic, args.count - args.count // 2, gen)
        logger.info("flood: next DAG run should FAIL at quality_gate (dlq_ratio above max_dlq_ratio)")

    remaining = producer.flush(30)
    if remaining:
        logger.error("%d messages were not delivered", remaining)

    print("\nVerify after ~30 seconds (one or two Spark micro-batches):")
    print(f"  DLQ topic : Kafka UI http://localhost:8085 -> Topics -> {kafka_cfg['dlq_topic']} -> Messages")
    print("  DLQ files : ls data/dlq/play_events/")
    if dup_id:
        print(f"  Duplicate : docker compose exec inference python -c \"import pandas as pd; "
              f"df = pd.read_parquet('/data/bronze/play_events'); print((df.event_id == '{dup_id}').sum())\"   # expect 1")


if __name__ == "__main__":
    main()
