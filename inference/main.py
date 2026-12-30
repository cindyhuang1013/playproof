"""PlayProof streaming inference (Spark Structured Streaming).

Kafka play-events
  -> parse + validate
       |- bad   -> Kafka play-events-dlq  + Parquet /data/dlq    
       |- good  -> watermark + drop duplicate event_id
                     -> Parquet /data/bronze  (training data)
                     -> score with MLflow models:/<name>@champion
                          |- every score -> Parquet /data/scores  (monitoring)
                          |- flagged     -> Kafka play-events-flagged (alerts)

Inference starts fine before any model exists: it keeps writing bronze data, and
starts scoring once training has promoted a @champion.
"""

import logging
import os
import time
from functools import reduce
from typing import Any, Dict, Optional

import mlflow
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

from playproof_features import build_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("playproof.inference")


# Same fields the producer sends
EVENT_SCHEMA = StructType([
    StructField("event_id", StringType()),
    StructField("user_id", IntegerType()),
    StructField("account_age_days", IntegerType()),
    StructField("track_id", StringType()),
    StructField("artist_id", StringType()),
    StructField("track_duration_sec", IntegerType()),
    StructField("play_duration_sec", DoubleType()),
    StructField("device_id", StringType()),
    StructField("device_type", StringType()),
    StructField("ip_address", StringType()),
    StructField("country", StringType()),
    StructField("timestamp", StringType()),
    StructField("is_fake", IntegerType()),
    StructField("sent_at", DoubleType()),
])

REQUIRED_FIELDS = [
    "event_id", "user_id", "track_id", "artist_id", "play_duration_sec", "track_duration_sec",
    "device_id", "ip_address", "country", "timestamp", "is_fake",
]


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def kafka_options(kafka_cfg: Dict[str, Any]) -> Dict[str, str]:
    """Settings from config.yaml; only the username / password come from the environment (.env)."""
    protocol = kafka_cfg.get("security_protocol", "PLAINTEXT").upper()
    options = {"kafka.bootstrap.servers": kafka_cfg["bootstrap_servers"], "kafka.security.protocol": protocol}
    if protocol.startswith("SASL"):
        username, password = os.getenv("KAFKA_USERNAME"), os.getenv("KAFKA_PASSWORD")
        if not username or not password:
            raise ValueError(f"security_protocol is {protocol}: set KAFKA_USERNAME and KAFKA_PASSWORD in .env")
        options["kafka.sasl.mechanism"] = kafka_cfg.get("sasl_mechanism", "PLAIN")
        options["kafka.sasl.jaas.config"] = (
            "org.apache.kafka.common.security.plain.PlainLoginModule required "
            f'username="{username}" password="{password}";'
        )
    return options


def parse_and_validate(raw: DataFrame) -> DataFrame:
    """Adds `data` (parsed struct), `event_ts` and `reject_reason` (null = valid)."""
    df = (
        raw.select(
            F.decode(F.col("key"), "UTF-8").alias("kafka_key"),
            F.decode(F.col("value"), "UTF-8").alias("raw_value"),
            F.col("partition").alias("kafka_partition"),
            F.col("offset").alias("kafka_offset"),
        )
        .withColumn("data", F.from_json("raw_value", EVENT_SCHEMA))
        .withColumn("event_ts", F.to_timestamp("data.timestamp"))
    )
    d = lambda name: F.col(f"data.{name}")  
    any_required_missing = reduce(lambda a, b: a | b, [d(c).isNull() for c in REQUIRED_FIELDS])
    bad_values = (
        (d("play_duration_sec") < 0)
        | (d("track_duration_sec") < 60) | (d("track_duration_sec") > 600)
        | (d("play_duration_sec") > d("track_duration_sec") + 1)
        | (F.coalesce(d("account_age_days"), F.lit(0)) < 0)
    )
    reason = (
        F.when(F.col("data").isNull() | d("event_id").isNull(), F.lit("unparseable"))
        .when(any_required_missing, F.lit("missing_field"))
        .when(F.col("event_ts").isNull(), F.lit("bad_timestamp"))
        .when(bad_values, F.lit("invalid_values"))
        .when(~d("is_fake").isin(0, 1), F.lit("invalid_label"))
    )
    return df.withColumn("reject_reason", reason)


def valid_events(checked: DataFrame) -> DataFrame:
    return (
        checked.filter(F.col("reject_reason").isNull())
        .select("data.*", "event_ts")
        .withColumn("timestamp", F.col("event_ts"))
        .drop("event_ts")
        .withColumn("event_date", F.date_format("timestamp", "yyyy-MM-dd"))
        .withColumn("ingested_at", F.current_timestamp())
    )


def rejected_events(checked: DataFrame) -> DataFrame:
    return (
        checked.filter(F.col("reject_reason").isNotNull())
        .select("kafka_key", "raw_value", "reject_reason", "kafka_partition", "kafka_offset")
        .withColumn("ingested_at", F.current_timestamp())
        .withColumn("event_date", F.date_format("ingested_at", "yyyy-MM-dd"))
    )





class PlayProofInference:
    def __init__(self, config_path: str = "/app/config.yaml"):
        self.config = load_config(config_path)
        self.kafka_cfg = self.config["kafka"]
        self.kafka_opts = kafka_options(self.kafka_cfg)
        self.topic = self.kafka_cfg["topic"]
        self.storage = self.config["storage"]
        self.inference_cfg = self.config.get("inference", {})

        mlflow_cfg = self.config["mlflow"]
        mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
        self.client = MlflowClient()
        self.model_name = mlflow_cfg["registered_model_name"]
        self.alias = mlflow_cfg.get("champion_alias", "champion")

        self.model = None
        self.model_version: Optional[str] = None
        self.threshold: float = 0.5
        self._last_model_check = 0.0

        self.spark = (
            SparkSession.builder.appName("PlayProofInference")
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.sql.parquet.outputTimestampType", "TIMESTAMP_MICROS")
            # Micro-batches are small (a few hundred rows), so plain toPandas() is fine and
            # avoids Arrow's extra JVM flags on Java 17+.
            .config("spark.sql.execution.arrow.pyspark.enabled", "false")
            .getOrCreate()
        )
        self.spark.sparkContext.setLogLevel("WARN")

    # ----------------------------------------------------------------- model
    def refresh_model(self, force: bool = False) -> None:
        """Load models:/<name>@champion, and reload when the alias moves (promotion or rollback)."""
        interval = self.inference_cfg.get("model_refresh_seconds", 300)
        if not force and time.time() - self._last_model_check < interval:
            return
        self._last_model_check = time.time()
        try:
            version = self.client.get_model_version_by_alias(self.model_name, self.alias)
        except Exception:
            if self.model is None:
                logger.warning("No model %s@%s yet: writing bronze data only", self.model_name, self.alias)
            return
        if version.version == self.model_version:
            return
        model = mlflow.sklearn.load_model(f"models:/{self.model_name}@{self.alias}")
        self.model, self.model_version = model, version.version
        self.threshold = float(version.tags.get("threshold", 0.5))
        logger.info("Loaded %s v%s (@%s), threshold=%.4f", self.model_name, self.model_version,
                    self.alias, self.threshold)

    # ---------------------------------------------------------------- sinks
    def _write_kafka(self, df: DataFrame, topic: str, key_col: str) -> None:
        (df.select(F.col(key_col).cast("string").alias("key"), F.to_json(F.struct("*")).alias("value"))
           .write.format("kafka").options(**self.kafka_opts).option("topic", topic).save())

    def _write_scores(self, events: pd.DataFrame, proba, is_flagged, scored_at: str) -> None:
        """Save every scored event, flagged or not. Used to watch score drift, measure
        recall against is_fake, and test what a different threshold would have caught."""
        scores = pd.DataFrame({
            "event_id": events["event_id"].astype(str),
            "user_id": events["user_id"].astype("int64"),
            "artist_id": events["artist_id"].astype(str),
            "timestamp": pd.to_datetime(events["timestamp"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "is_fake": events["is_fake"].astype("int64"),
            "fake_probability": proba.round(4).astype(float),
            "is_flagged": is_flagged.astype("int64"),
            "threshold": float(round(self.threshold, 4)),
            "model_version": str(self.model_version),
            "scored_at": scored_at,
        })
        scores["event_date"] = scores["timestamp"].str[:10]
        (self.spark.createDataFrame(scores)
            .withColumn("timestamp", F.to_timestamp("timestamp"))
            .withColumn("scored_at", F.to_timestamp("scored_at"))
            .write.mode("append").partitionBy("event_date").parquet(self.storage["scores_path"]))

    def handle_rejected(self, batch: DataFrame, batch_id: int) -> None:
        if batch.isEmpty():
            return
        batch.persist()
        try:
            self._write_kafka(batch, self.kafka_cfg["dlq_topic"], "kafka_key")
            batch.write.mode("append").partitionBy("event_date").parquet(self.storage["dlq_path"])
            counts = {r["reject_reason"]: r["count"] for r in batch.groupBy("reject_reason").count().collect()}
            logger.warning("Batch %s: sent %s rejected events to DLQ", batch_id, counts)
        finally:
            batch.unpersist()

    def handle_valid(self, batch: DataFrame, batch_id: int) -> None:
        if batch.isEmpty():
            return
        batch.persist()
        try:
            batch.write.mode("append").partitionBy("event_date").parquet(self.storage["bronze_path"])
            rows = batch.count()

            self.refresh_model()
            if self.model is None:
                logger.info("Batch %s: wrote %d events to bronze (no model yet)", batch_id, rows)
                return

            # if there is model =========================================
            events = batch.drop("event_date", "ingested_at").toPandas()
            proba = self.model.predict_proba(build_features(events))[:, 1]
            is_flagged = proba >= self.threshold
            scored_at = pd.Timestamp.now(tz="UTC").isoformat()

            # Every score (flagged or not) -> Parquet, for monitoring
            self._write_scores(events, proba, is_flagged, scored_at)

            # Only flagged events -> Kafka, for downstream action
            flagged = events.loc[is_flagged, [
                "event_id", "user_id", "track_id", "artist_id", "device_id", "ip_address", "country", "timestamp",
            ]].copy()
            if not flagged.empty:
                flagged["fake_probability"] = proba[is_flagged].round(4)
                flagged["timestamp"] = pd.to_datetime(flagged["timestamp"], utc=True).dt.strftime(
                    "%Y-%m-%dT%H:%M:%S.%fZ")
                flagged["model_version"] = str(self.model_version)
                flagged["threshold"] = round(self.threshold, 4)
                flagged["scored_at"] = scored_at
                self._write_kafka(self.spark.createDataFrame(flagged), self.kafka_cfg["flagged_topic"], "user_id")
            logger.info("Batch %s: %d events -> bronze, %d flagged as fake (model v%s)",
                        batch_id, rows, len(flagged), self.model_version)
        finally:
            batch.unpersist()

    # ------------------------------------------------------------------ run
    def run(self) -> None:
        raw = (
            self.spark.readStream.format("kafka")
            .options(**self.kafka_opts)
            .option("subscribe", self.topic)
            .option("startingOffsets", self.kafka_cfg.get("starting_offsets", "earliest"))
            .option("maxOffsetsPerTrigger", 200000)
            .option("failOnDataLoss", "false")
            .load()
        )
        checked = parse_and_validate(raw)
        trigger = f"{self.inference_cfg.get('trigger_seconds', 10)} seconds"
        checkpoints = self.storage["checkpoint_dir"]

        deduped = (
            valid_events(checked)
            .withWatermark("timestamp", self.inference_cfg.get("watermark", "10 minutes"))
            .dropDuplicatesWithinWatermark(["event_id"])
        )

        self.refresh_model(force=True)
        (rejected_events(checked).writeStream.foreachBatch(self.handle_rejected)
            .option("checkpointLocation", f"{checkpoints}/dlq").trigger(processingTime=trigger)
            .queryName("dlq").start())
        main_query = (deduped.writeStream.foreachBatch(self.handle_valid)
            .option("checkpointLocation", f"{checkpoints}/bronze").trigger(processingTime=trigger)
            .queryName("bronze_and_predictions").start())

        logger.info("Streaming from %s (bronze=%s, dlq=%s)", self.topic,
                    self.storage["bronze_path"], self.storage["dlq_path"])

        # Log throughput of the main query every 10s; exits when any query stops
        last_batch = -1
        while not self.spark.streams.awaitAnyTermination(timeout=10):
            p = main_query.lastProgress
            if p and p["batchId"] != last_batch and p["numInputRows"] > 0:
                last_batch = p["batchId"]
                logger.info("[progress] batch=%s rows=%s proc_rate=%.0f/s duration_ms=%s",
                            p["batchId"], p["numInputRows"],
                            p.get("processedRowsPerSecond") or 0,
                            p["durationMs"].get("triggerExecution"))


if __name__ == "__main__":
    PlayProofInference().run()
