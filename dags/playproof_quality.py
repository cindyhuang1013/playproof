"""Data quality gate that runs before training. Fails the DAG if the data looks wrong."""
import logging
from datetime import datetime
from typing import Any, Dict, List

from playproof_data import LABEL, REQUIRED_EVENT_COLUMNS, load_bronze, load_dlq, training_window

logger = logging.getLogger(__name__)


class QualityGateError(Exception):
    """Raised when one or more data quality checks fail."""


def run_quality_gate(config: Dict[str, Any], cutoff: datetime) -> Dict[str, Any]:
    rules = config["quality_gate"]
    storage = config["storage"]
    start, end = training_window(config, cutoff)

    bronze = load_bronze(storage["bronze_path"], start, end, dedupe=False)
    dlq = load_dlq(storage["dlq_path"], start, end)

    rows = len(bronze)
    dlq_rows = len(dlq)
    checks: List[Dict[str, Any]] = []

    def check(name: str, value: float, ok: bool, rule: str) -> None:
        checks.append({"check": name, "value": round(float(value), 6), "rule": rule, "passed": bool(ok)})

    check("rows", rows, rows >= rules["min_rows"], f">= {rules['min_rows']}")
    dlq_ratio = dlq_rows / (rows + dlq_rows) if (rows + dlq_rows) else 0.0
    check("dlq_ratio", dlq_ratio, dlq_ratio <= rules["max_dlq_ratio"], f"<= {rules['max_dlq_ratio']}")

    if rows:
        positives = int(bronze[LABEL].fillna(0).astype(int).sum())
        fake_rate = positives / rows
        null_rate = float(bronze.reindex(columns=REQUIRED_EVENT_COLUMNS).isna().mean().max())
        duplicate_ratio = 1 - bronze["event_id"].nunique() / rows
        check("positives", positives, positives >= rules["min_positives"], f">= {rules['min_positives']}")
        check(
            "fake_rate", fake_rate,
            rules["min_fake_rate"] <= fake_rate <= rules["max_fake_rate"],
            f"between {rules['min_fake_rate']} and {rules['max_fake_rate']}",
        )
        check("max_null_rate", null_rate, null_rate <= rules["max_null_rate"], f"<= {rules['max_null_rate']}")
        check(
            "duplicate_ratio", duplicate_ratio,
            duplicate_ratio <= rules["max_duplicate_ratio"], f"<= {rules['max_duplicate_ratio']}",
        )

    report = {
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "bronze_rows": rows,
        "dlq_rows": dlq_rows,
        "checks": checks,
        "passed": all(c["passed"] for c in checks),
    }

    for c in checks:
        logger.info("[%s] %s = %s (rule %s)", "PASS" if c["passed"] else "FAIL", c["check"], c["value"], c["rule"])

    if not report["passed"]:
        failed = [c["check"] for c in checks if not c["passed"]] # collect failed types
        raise QualityGateError(f"Quality gate failed: {failed}. Report: {report}")
    return report
