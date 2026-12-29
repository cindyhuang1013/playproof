"""Move the @champion alias back to an earlier model version.

Run inside an Airflow container (settings come from /app/config.yaml):
  docker compose exec airflow-scheduler python /opt/airflow/dags/playproof_rollback.py --list
  docker compose exec airflow-scheduler python /opt/airflow/dags/playproof_rollback.py            # back to @previous_champion
  docker compose exec airflow-scheduler python /opt/airflow/dags/playproof_rollback.py --version 3

Inference checks @champion every few minutes, so it picks up the change on its own.
"""
import argparse
import sys
from mlflow.tracking import MlflowClient
from playproof_data import DEFAULT_CONFIG_PATH, load_config


def _alias_version(client: MlflowClient, name: str, alias: str):
    try:
        return client.get_model_version_by_alias(name, alias).version
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", help="model version to make champion (default: @previous_champion)")
    parser.add_argument("--list", action="store_true", help="list versions and exit")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    cfg = load_config(args.config)["mlflow"]
    name, champion_alias = cfg["registered_model_name"], cfg.get("champion_alias", "champion")
    previous_alias = cfg.get("previous_alias", "previous_champion")
    client = MlflowClient(tracking_uri=cfg["tracking_uri"])

    champion = _alias_version(client, name, champion_alias)
    previous = _alias_version(client, name, previous_alias)

    if args.list:
        print(f"{'version':>7}  {'test_pr_auc':>11}  {'promotion':<22} alias")
        for v in sorted(client.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version)):
            if v.version == champion:
                alias = "champion"
            elif v.version == previous:
                alias = "previous_champion"
            else:
                alias = ""
            print(f"{v.version:>7}  {v.tags.get('test_pr_auc', '-')[:11]:>11}  "
                  f"{v.tags.get('promotion', '-'):<22} {alias}")
        return 0

    target = args.version or previous
    if target is None:
        print("No target version: pass --version or train at least two promoted models first.", file=sys.stderr)
        return 1
    if target == champion:
        print(f"Version {target} is already @{champion_alias}; nothing to do.")
        return 0

    client.get_model_version(name, target)  # fails clearly if the version does not exist
    client.set_registered_model_alias(name, champion_alias, target)
    if champion is not None:
        # Keep the rollback reversible: the old champion becomes @previous_champion.
        client.set_registered_model_alias(name, previous_alias, champion)
    client.set_model_version_tag(name, target, "promotion", "rolled_back_to")
    print(f"@{champion_alias}: v{champion} -> v{target}  (@{previous_alias} is now v{champion})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
