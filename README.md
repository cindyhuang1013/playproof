# PlayProof — real-time fake-stream detection
 
PlayProof detects fake plays (bot farms, track looping, new accounts, VPN geo-hopping) on a simulated music streaming platform. Events stream through Kafka, are validated and scored in real time by Spark, and an XGBoost model is retrained daily with Airflow. A new model goes live only if it beats the current one.
 
## Architecture
 
```mermaid
flowchart TD
    P["Producer"] --> K["Kafka: play-events"]
    K --> S["Spark: parse + validate"]
    S -->|invalid| DLQ["DLQ (Kafka + Parquet)"]
    S -->|valid, de-duplicated| B["Bronze (Parquet)"]
    B --> SC["Score with @champion"]
    SC --> ALL["All scores (monitoring)"]
    SC -->|above threshold| ALERT["Kafka: fake-play alerts"]
    B --> A["Airflow: quality gate -> train"]
    A --> M["MLflow registry + S3"]
    M -.->|reloaded every 5 min| SC
```
 
## Tech stack
 
Kafka (KRaft) · Spark Structured Streaming · Airflow · XGBoost · MLflow · AWS S3 · Docker Compose
 
## How it works
 
**Streaming (every 10 seconds)**
- Invalid events (bad JSON, missing fields, impossible values) go to a dead-letter queue with a reason.
- Valid events are de-duplicated on `event_id` and saved to bronze Parquet, even before any model exists.
- Each event is scored by the `@champion` model. All scores are saved for monitoring; events above the threshold are sent to Kafka as alerts.
 
**Training (daily, or on demand)**
- A quality gate checks the last 24 hours of data (volume, fake rate, nulls, duplicates, DLQ ratio) and stops the run if the data looks wrong.
- Training uses a fixed time window and a time-ordered split, so re-running with the same cutoff gives the same result.
- The new model replaces `@champion` only if it scores a higher PR-AUC on the same test data. `dags/playproof_rollback.py` moves it back in one command.
 
Training and inference share one feature function (`dags/playproof_features.py`), so features are always computed the same way.
 
## Results
 
Model v1, trained on about 55,000 events, evaluated on the most recent 15%:
 
| PR-AUC | Precision | Recall | F1 |
|---|---|---|---|
| 0.991 | 0.972 | 0.946 | 0.959 |
 
**Limitations:** All events are simulated. The producer generates fake plays from fixed rules (known data-center IP ranges, a fixed set of boosted artists), and some features capture those same rules. The 0.991 PR-AUC shows that the pipeline works end to end, not how well it would detect real fraud.
 
## Quick start
 
Requires Docker (8 GB memory) and an AWS S3 bucket.
 
```bash
cp .env.example .env          # add AWS keys, bucket name and AIRFLOW_UID
docker compose build
docker compose up -d
```
 
After about 10 minutes of data, trigger `playproof_training` in Airflow.
 
| UI | URL |
|---|---|
| Airflow (`airflow` / `airflow`) | http://localhost:8080 |
| MLflow | http://localhost:5500 |
| Kafka UI | http://localhost:8085 |
 
Settings live in `config.yaml`; only secrets and machine-specific values go in `.env`.
 
To roll back to the previous model:
 
```bash
docker compose exec airflow-scheduler python /opt/airflow/dags/playproof_rollback.py
```
 
## Project structure
 
```
producer/     event simulator and bad-data injector
inference/    Spark streaming job
dags/         Airflow DAG, training, quality gate, rollback
airflow/      Airflow image
mlflow/       MLflow server image
config.yaml   all non-secret settings
.env.example  template for .env
```
 
## Next steps
 
- Per-account features (plays per hour, repeat ratio) to better catch looping and bot farms
- A monitoring DAG for score drift and online precision / recall
- Delayed labels, as in real fraud review
 