"""PlayProof training: bronze Parquet -> stateless features -> XGBoost -> MLflow registry.

- Reads only events in [cutoff - lookback, cutoff), so re-running with the same
  cutoff trains on the same data and gives the same result.
- Splits by time (train | valid | test), never randomly.
- Picks the decision threshold on the validation slice, reports on the test slice.
- Registers every run, but moves the @champion alias only if the new model beats
  the current champion on the same test slice.
"""
import logging
import os
import tempfile
import time
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  
import mlflow 
import numpy as np 
import pandas as pd 
from mlflow.models import infer_signature  
from mlflow.tracking import MlflowClient  
from sklearn.compose import ColumnTransformer  
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score,)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit  
from sklearn.pipeline import Pipeline 
from sklearn.preprocessing import OrdinalEncoder 
from xgboost import XGBClassifier 

from playproof_data import ( DEFAULT_CONFIG_PATH, LABEL, load_bronze, load_config, parse_cutoff, training_window,)
from playproof_features import CATEGORICAL_FEATURES, build_features 

logger = logging.getLogger(__name__)

PARAM_DISTRIBUTIONS = {
    "classifier__max_depth": [3, 5, 7],
    "classifier__learning_rate": [0.03, 0.05, 0.1],
    "classifier__subsample": [0.7, 0.85, 1.0],
    "classifier__colsample_bytree": [0.7, 0.85, 1.0],
    "classifier__min_child_weight": [1, 5, 10],
    "classifier__reg_alpha": [0, 0.1, 0.5],
}


def time_split(X: pd.DataFrame, y: pd.Series, valid_frac: float, test_frac: float):
    """Rows must already be sorted by time. Returns (train, valid, test) tuples of (X, y)."""
    n = len(X)
    train_end = int(n * (1 - valid_frac - test_frac))
    valid_end = int(n * (1 - test_frac))
    return (
        (X.iloc[:train_end], y.iloc[:train_end]),
        (X.iloc[train_end:valid_end], y.iloc[train_end:valid_end]),
        (X.iloc[valid_end:], y.iloc[valid_end:]),
    )


def build_pipeline(seed: int, n_estimators: int, scale_pos_weight: float) -> Pipeline:
    preprocessor = ColumnTransformer(
        [(
            "categorical",
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                           encoded_missing_value=-1, dtype=np.float64),
            CATEGORICAL_FEATURES,
        )],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    # Class imbalance is handled with scale_pos_weight instead of SMOTE: SMOTE would
    # interpolate ordinal-encoded categories (e.g. "country 3.4"), which is meaningless.
    classifier = XGBClassifier(
        n_estimators=n_estimators,
        eval_metric="aucpr",
        tree_method="hist",
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
        n_jobs=1,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def choose_threshold(y_true: pd.Series, proba: np.ndarray, beta: float) -> Tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]
    denom = beta ** 2 * precision + recall
    fbeta = np.where(denom > 0, (1 + beta ** 2) * precision * recall / np.where(denom > 0, denom, 1), 0.0)
    best = int(np.argmax(fbeta))
    return float(thresholds[best]), float(fbeta[best])


def evaluate(y_true: pd.Series, proba: np.ndarray, threshold: float, prefix: str) -> Dict[str, float]:
    y_pred = (proba >= threshold).astype(int)
    return {
        f"{prefix}_pr_auc": float(average_precision_score(y_true, proba)),
        f"{prefix}_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        f"{prefix}_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        f"{prefix}_f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def _save_plots(out_dir: str, y_test: pd.Series, test_proba: np.ndarray, threshold: float) -> None:
    cm = confusion_matrix(y_test, (test_proba >= threshold).astype(int), labels=[0, 1])
    plt.figure(figsize=(6, 4))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix (test)")
    plt.colorbar()
    plt.xticks([0, 1], ["Real", "Fake"])
    plt.yticks([0, 1], ["Real", "Fake"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color="red")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"))
    plt.close()

    precision, recall, _ = precision_recall_curve(y_test, test_proba)
    plt.figure(figsize=(8, 5))
    plt.plot(recall, precision, marker=".")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (test)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "precision_recall_curve.png"))
    plt.close()


XGBOOST_TRUSTED_TYPES = ["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"]


def _log_model(model: Pipeline, signature, registered_model_name: str):
    """Log + register the model; works across MLflow versions.

    Newer MLflow saves sklearn models with skops and needs XGBoost's types marked as
    trusted; MLflow 3.0 uses `name=`; MLflow 2.x uses `artifact_path=`.
    """
    common = {"signature": signature, "registered_model_name": registered_model_name}
    attempts = [
        {"name": "model", "skops_trusted_types": XGBOOST_TRUSTED_TYPES},
        {"name": "model"},
        {"artifact_path": "model"},
    ]
    last_error = None
    for extra in attempts:
        try:
            return mlflow.sklearn.log_model(model, **common, **extra)
        except TypeError as e:  # this MLflow version does not accept one of the arguments
            last_error = e
    raise last_error


class PlayProofTrainer:
    def __init__(self, config_path: str = DEFAULT_CONFIG_PATH):
        self.config = load_config(config_path)
        mlflow_cfg = self.config["mlflow"]
        self.model_name = mlflow_cfg["registered_model_name"]
        self.champion_alias = mlflow_cfg.get("champion_alias", "champion")
        self.previous_alias = mlflow_cfg.get("previous_alias", "previous_champion")

        mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
        mlflow.set_experiment(mlflow_cfg["experiment_name"])
        self.client = MlflowClient()

    # ------------------------------------------------------------------ data
    def load_dataset(self, cutoff: datetime) -> pd.DataFrame:
        start, end = training_window(self.config, cutoff)
        df = load_bronze(self.config["storage"]["bronze_path"], start, end)
        if df.empty:
            raise ValueError(f"No bronze data between {start} and {end}")
        logger.info("Loaded %d events between %s and %s", len(df), start, end)
        return df

    # ----------------------------------------------------------------- train
    def run(self, cutoff: Optional[str] = None, sabotage: bool = False) -> Dict[str, Any]:
        cfg = self.config["training"]
        seed = cfg.get("seed", 42)
        cutoff_dt = parse_cutoff(cutoff)

        df = self.load_dataset(cutoff_dt)
        X = build_features(df)
        y = df[LABEL].astype(int)
        (X_train, y_train), (X_valid, y_valid), (X_test, y_test) = time_split(
            X, y, cfg.get("valid_fraction", 0.15), cfg.get("test_fraction", 0.15)
        )
        for name, part in [("train", y_train), ("valid", y_valid), ("test", y_test)]:
            if part.sum() == 0 or part.sum() == len(part):
                raise ValueError(f"The {name} split needs both classes; got {int(part.sum())}/{len(part)} positives")

        if sabotage:
            # Used to test the promotion guard: labels are shuffled, so the model learns nothing.
            logger.warning("SABOTAGE MODE: shuffling training labels")
            y_train = pd.Series(np.random.default_rng(seed).permutation(y_train.values), index=y_train.index)

        scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
        search = RandomizedSearchCV(
            build_pipeline(seed, cfg.get("n_estimators", 300), scale_pos_weight),
            PARAM_DISTRIBUTIONS,
            n_iter=cfg.get("n_iter", 10),
            scoring="average_precision",
            cv=TimeSeriesSplit(n_splits=cfg.get("cv_splits", 3)),
            n_jobs=1,
            refit=True,
            random_state=seed,
        )
        logger.info("Hyperparameter search on %d training rows...", len(X_train))
        search.fit(X_train, y_train)
        model = search.best_estimator_

        valid_proba = model.predict_proba(X_valid)[:, 1]
        threshold, valid_fbeta = choose_threshold(y_valid, valid_proba, cfg.get("threshold_beta", 1.0))
        test_proba = model.predict_proba(X_test)[:, 1]

        metrics = {"threshold": threshold, "valid_fbeta": valid_fbeta}
        metrics.update(evaluate(y_valid, valid_proba, threshold, "valid"))
        metrics.update(evaluate(y_test, test_proba, threshold, "test"))
        logger.info("Metrics: %s", metrics)

        with mlflow.start_run(run_name=f"train-{cutoff_dt:%Y%m%dT%H%M%SZ}") as run:
            mlflow.log_params({
                "data_cutoff": cutoff_dt.isoformat(),
                "lookback_hours": cfg.get("lookback_hours", 24),
                "rows_train": len(X_train), "rows_valid": len(X_valid), "rows_test": len(X_test),
                "positives_train": int(y_train.sum()),
                "scale_pos_weight": round(scale_pos_weight, 4),
                "sabotage": sabotage,
                **{k.replace("classifier__", ""): v for k, v in search.best_params_.items()},
            })
            mlflow.log_metrics(metrics)

            with tempfile.TemporaryDirectory() as tmp:
                _save_plots(tmp, y_test, test_proba, threshold)
                mlflow.log_artifacts(tmp, artifact_path="plots")

            sample = X_train.head(100)
            signature = infer_signature(sample, model.predict_proba(sample)[:, 1])
            _log_model(model, signature, self.model_name)

            version = self._find_version(run.info.run_id)
            for key, value in {
                "threshold": threshold,
                "test_pr_auc": metrics["test_pr_auc"],
                "data_cutoff": cutoff_dt.isoformat(),
                "sabotage": sabotage,
            }.items():
                self.client.set_model_version_tag(self.model_name, version, key, str(value))

            decision = self._promote_if_better(version, X_test, y_test, metrics["test_pr_auc"])
            mlflow.set_tag("promotion_decision", decision["decision"])
            if decision.get("champion_test_pr_auc") is not None:
                mlflow.log_metric("champion_test_pr_auc", decision["champion_test_pr_auc"])

        result = {"run_id": run.info.run_id, "model_version": version, "data_cutoff": cutoff_dt.isoformat(),
                  "metrics": metrics, **decision}
        logger.info("Training finished: %s", result)
        return result

    # -------------------------------------------------------------- registry
    def _find_version(self, run_id: str) -> str:
        for _ in range(10):
            versions = self.client.search_model_versions(f"name='{self.model_name}' and run_id='{run_id}'")
            if versions:
                return str(max(int(v.version) for v in versions))
            time.sleep(1)
        raise RuntimeError(f"Could not find the registered model version for run {run_id}")

    def _current_champion(self):
        try:
            return self.client.get_model_version_by_alias(self.model_name, self.champion_alias)
        except Exception:  # registered model or alias does not exist yet
            return None

    def _promote_if_better(self, version: str, X_test: pd.DataFrame, y_test: pd.Series,
                           new_pr_auc: float) -> Dict[str, Any]:
        champion = self._current_champion()
        if champion is None:
            self.client.set_registered_model_alias(self.model_name, self.champion_alias, version)
            self.client.set_model_version_tag(self.model_name, version, "promotion", "promoted_first_model")
            logger.info("No champion yet: version %s is now @%s", version, self.champion_alias)
            return {"decision": "promoted", "reason": "no existing champion", "champion_version": version,
                    "champion_test_pr_auc": None}

        # Score the current champion on the SAME test slice so the comparison is fair.
        try:
            champion_model = mlflow.sklearn.load_model(f"models:/{self.model_name}/{champion.version}")
            champion_pr_auc = float(average_precision_score(y_test, champion_model.predict_proba(X_test)[:, 1]))
        except Exception as e:
            logger.warning("Could not score champion v%s (%s); treating its PR-AUC as 0", champion.version, e)
            champion_pr_auc = 0.0

        min_improvement = self.config["training"].get("promotion_min_improvement", 0.0)
        # Strictly better is required: an equally good model would only churn the alias.
        if new_pr_auc > champion_pr_auc + min_improvement:
            self.client.set_registered_model_alias(self.model_name, self.previous_alias, champion.version)
            self.client.set_registered_model_alias(self.model_name, self.champion_alias, version)
            self.client.set_model_version_tag(self.model_name, version, "promotion", "promoted")
            logger.info("Promoted v%s (PR-AUC %.4f) over v%s (PR-AUC %.4f)",
                        version, new_pr_auc, champion.version, champion_pr_auc)
            return {"decision": "promoted", "reason": "beat champion", "champion_version": version,
                    "previous_champion_version": champion.version, "champion_test_pr_auc": champion_pr_auc}

        self.client.set_model_version_tag(self.model_name, version, "promotion", "rejected")
        logger.warning("Rejected v%s (PR-AUC %.4f): champion v%s has PR-AUC %.4f (min improvement %.4f)",
                       version, new_pr_auc, champion.version, champion_pr_auc, min_improvement)
        return {"decision": "rejected", "reason": "did not beat champion", "champion_version": champion.version,
                "champion_test_pr_auc": champion_pr_auc}
