"""PlayProof training pipeline: validate -> quality gate -> train & (maybe) promote.

Trigger options (Airflow UI -> Trigger DAG w/ config):
  {"cutoff": "2026-12-06T18:00:00Z"}   re-train on exactly the same data window
  {"sabotage": true}                   shuffle labels to check a bad model is NOT promoted
"""
import logging
from datetime import datetime, timedelta

from airflow import DAG
from airflow.exceptions import AirflowFailException
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator

logger = logging.getLogger(__name__)

CONFIG_PATH = "/app/config.yaml"


def _resolve_cutoff(context) -> str:
    """Explicit cutoff from the trigger config wins; manual runs use the trigger time;
    scheduled runs use the end of their data interval."""
    dag_run = context.get("dag_run")
    conf = (dag_run.conf or {}) if dag_run else {}
    if conf.get("cutoff"):
        return conf["cutoff"]
    if dag_run is not None and str(dag_run.run_type).lower().endswith("manual"):
        return context["logical_date"].isoformat()
    return context["data_interval_end"].isoformat()


def _quality_gate(**context):
    from playproof_data import load_config, parse_cutoff
    from playproof_quality import QualityGateError, run_quality_gate

    cutoff = _resolve_cutoff(context)
    logger.info("Quality gate for cutoff %s", cutoff)
    try:
        report = run_quality_gate(load_config(CONFIG_PATH), parse_cutoff(cutoff))
    except QualityGateError as e:
        # AirflowFailException = fail immediately, no retries (bad data will not fix itself).
        raise AirflowFailException(str(e))
    return {**report, "cutoff": cutoff}


def _train(**context):
    from playproof_training import PlayProofTrainer

    gate = context["ti"].xcom_pull(task_ids="quality_gate") or {}
    cutoff = gate.get("cutoff") or _resolve_cutoff(context)
    sabotage = bool((context["dag_run"].conf or {}).get("sabotage", False))
    return PlayProofTrainer(CONFIG_PATH).run(cutoff=cutoff, sabotage=sabotage)


default_args = {
    "owner": "playproof",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="playproof_training",
    description="Train the PlayProof fake-play model and promote it if it beats @champion",
    default_args=default_args,
    start_date=datetime(2026, 12, 1),
    schedule="0 3 * * *",
    catchup=False,
    max_active_runs=1,
    tags=["playproof", "ml"],
    doc_md=__doc__,
) as dag:
    validate_environment = BashOperator(
        task_id="validate_environment",
        bash_command=(
            "set -e; "
            "test -f /app/config.yaml || (echo 'missing /app/config.yaml' && exit 1); "
            "test -d /data/bronze/play_events || (echo 'no bronze data yet: start inference first' && exit 1); "
            "echo 'Environment is valid'"
        ),
    )

    quality_gate = PythonOperator(task_id="quality_gate", python_callable=_quality_gate)

    train_model = PythonOperator(
        task_id="train_model",
        python_callable=_train,
        execution_timeout=timedelta(hours=2),
    )

    validate_environment >> quality_gate >> train_model
