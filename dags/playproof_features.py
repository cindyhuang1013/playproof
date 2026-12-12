"""Stateless feature engineering shared by training (Airflow) and inference (Spark).

Every feature is computed from a single play event, with no per-user history or
other state. Training and inference therefore call the same function and always
get identical feature values for the same event.
"""

from typing import List
import pandas as pd

# IP ranges treated as data center / VPN traffic. In a real system this would come
# from an IP-intelligence feed; here it matches the ranges the producer simulates.
DATACENTER_IP_PREFIXES = (
    "45.13.104.",
    "185.220.101.",
    "103.152.220.",
    "194.36.55.",
    "89.187.163.",
)

# Most platforms only count a play after 30 seconds.
ROYALTY_THRESHOLD_SEC = 30
JUST_OVER_THRESHOLD_SEC = 40

CATEGORICAL_FEATURES: List[str] = ["country", "device_type", "artist_id"]
NUMERIC_FEATURES: List[str] = [
    "play_duration_sec",
    "track_duration_sec",
    "play_ratio",
    "is_full_play",
    "just_over_threshold",
    "account_age_days",
    "is_new_account",
    "is_datacenter_ip",
    "hour",
    "is_weekend",
]
FEATURE_COLUMNS: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Raw event columns that build_features() reads.
REQUIRED_INPUT_COLUMNS: List[str] = [
    "timestamp",
    "play_duration_sec",
    "track_duration_sec",
    "account_age_days",
    "ip_address",
    "country",
    "device_type",
    "artist_id",
]


def build_features(events: pd.DataFrame) -> pd.DataFrame:
    """Turn raw play events into model features (one row in, one row out)."""

    missing = [c for c in REQUIRED_INPUT_COLUMNS if c not in events.columns]
    if missing:
        raise ValueError(f"Missing columns for feature engineering: {missing}")

    ts = pd.to_datetime(events["timestamp"], utc=True)
    play = pd.to_numeric(events["play_duration_sec"], errors="coerce").astype("float64")
    track = pd.to_numeric(events["track_duration_sec"], errors="coerce").astype("float64")
    ratio = (play / track.where(track > 0)).clip(lower=0.0, upper=1.0).fillna(0.0)
    age = pd.to_numeric(events["account_age_days"], errors="coerce").fillna(-1).astype("int64")

    features = pd.DataFrame(
        {
            "play_duration_sec": play.fillna(0.0),
            "track_duration_sec": track.fillna(0.0),
            "play_ratio": ratio,
            "is_full_play": (ratio >= 0.98).astype("int64"),
            "just_over_threshold": ((play >= ROYALTY_THRESHOLD_SEC) & (play < JUST_OVER_THRESHOLD_SEC)).astype("int64"),
            "account_age_days": age,
            "is_new_account": ((age >= 0) & (age <= 3)).astype("int64"),
            "is_datacenter_ip": events["ip_address"].fillna("").astype(str).str.startswith(DATACENTER_IP_PREFIXES).astype("int64"),
            "hour": ts.dt.hour.fillna(0).astype("int64"),
            "is_weekend": (ts.dt.dayofweek >= 5).astype("int64"),
            "country": events["country"].fillna("UNK").astype(str),
            "device_type": events["device_type"].fillna("unknown").astype(str),
            "artist_id": events["artist_id"].fillna("unknown").astype(str),
        },
        index=events.index,
    )
    return features[FEATURE_COLUMNS]


__all__ = [
    "CATEGORICAL_FEATURES",
    "NUMERIC_FEATURES",
    "FEATURE_COLUMNS",
    "REQUIRED_INPUT_COLUMNS",
    "build_features",
]
