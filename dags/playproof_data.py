"""Shared helpers for reading the PlayProof config and the Parquet data written by inference."""
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Union

import pandas as pd
import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = "/app/config.yaml"
LABEL = "is_fake"
REQUIRED_EVENT_COLUMNS = [
    "event_id", "user_id", "track_id", "artist_id", "play_duration_sec", "track_duration_sec",
    "device_id", "ip_address", "country", "timestamp", LABEL,
]


def load_config(path: str = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def parse_cutoff(value: Optional[Union[str, datetime]]) -> datetime:
    """Return a timezone-aware UTC datetime. None means "now"."""
    if value is None:
        return datetime.now(timezone.utc)
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def training_window(config: Dict[str, Any], cutoff: datetime) -> (datetime, datetime):
    hours = config["training"].get("lookback_hours", 24)
    return cutoff - timedelta(hours=hours), cutoff


def _partition_dates(start: datetime, end: datetime) -> List[str]:
    return pd.date_range(start.date(), end.date(), freq="D").strftime("%Y-%m-%d").tolist()


def _read_partitions(path: str, start: datetime, end: datetime,
                     columns: Optional[List[str]] = None) -> pd.DataFrame:
    if not os.path.isdir(path):
        logger.warning("Parquet path %s does not exist yet", path)
        return pd.DataFrame()
    dates = [d for d in _partition_dates(start, end) if os.path.isdir(os.path.join(path, f"event_date={d}"))]
    if not dates:
        return pd.DataFrame()
    frames = [pd.read_parquet(os.path.join(path, f"event_date={d}"), columns=columns) for d in dates]
    return pd.concat(frames, ignore_index=True)


def load_bronze(path: str, start: datetime, end: datetime, dedupe: bool = True) -> pd.DataFrame:
    """Read bronze events with start <= timestamp < end, sorted by time."""
    df = _read_partitions(path, start, end)
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df[(df["timestamp"] >= start) & (df["timestamp"] < end)]
    df = df.sort_values(["timestamp", "event_id"], kind="mergesort")
    if dedupe:
        df = df.drop_duplicates(subset="event_id", keep="first")
    return df.reset_index(drop=True)


def load_dlq(path: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Read rejected events ingested in [start, end).

    Only the columns the quality gate needs are read: raw_value holds whatever bytes
    were sent to Kafka (possibly not valid UTF-8), and pandas cannot decode those.
    """
    df = _read_partitions(path, start, end, columns=["reject_reason", "ingested_at"])
    if df.empty:
        return df
    df["ingested_at"] = pd.to_datetime(df["ingested_at"], utc=True)
    return df[(df["ingested_at"] >= start) & (df["ingested_at"] < end)].reset_index(drop=True)
