"""MLflow helpers shared by train.py, log_experiments.py and the notebooks.

Every approach — trained here, recorded from a Kaggle run, or a baseline — is one run in the same
experiment, with the same metric names and tags, so they line up in MLflow's compare view.

Tags
    approach_id  stable id, also the key in reports/approach_results.csv
    source       trained | recorded | baseline
    ran_on       local | kaggle
    family       logreg | ann | cnn | setfit | augmentation | baseline
    notebook     notebook holding the full experiment
    final        "true" on the chosen model
"""

import json
import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

import mlflow
import pandas as pd

from modeling.config import EXPERIMENT_NAME, RESULTS_CSV, TRACKING_URI

logger = logging.getLogger(__name__)

# Shared metric names (columns of reports/approach_results.csv as well).
METRIC_COLS = [
    "dev_test_f1",
    "dev_test_f1_sd",
    "dev_test_f1_ci_low",
    "dev_test_f1_ci_high",
    "gold_f1",
    "gold_f1_sd",
    "gold_f1_ci_low",
    "gold_f1_ci_high",
    "threshold",
]
RESULT_COLS = [
    "approach_id",
    "approach",
    "family",
    "source",
    "ran_on",
    "notebook",
    "features",
    "model",
    "key_params",
    "n_seeds",
    *METRIC_COLS,
]


def setup_mlflow() -> None:
    """Point MLflow at the configured server and experiment."""
    if TRACKING_URI:
        mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)


def _delete_previous(approach_id: str, source: str) -> None:
    """Make logging idempotent: soft-delete earlier runs of the same approach and source."""
    exp = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if exp is None:
        return
    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string=f"tags.approach_id = '{approach_id}' AND tags.source = '{source}'",
        output_format="list",
    )
    for run in runs:
        mlflow.delete_run(run.info.run_id)
        logger.info("Replaced previous run %s (%s)", run.info.run_id, approach_id)


@contextmanager
def approach_run(
    *,
    approach_id: str,
    run_name: str,
    source: str,
    family: str,
    ran_on: str,
    notebook: str = "",
    final: bool = False,
    extra_tags: Mapping[str, str] | None = None,
) -> Iterator[mlflow.ActiveRun]:
    """Start an MLflow run for one approach, replacing any earlier run with the same id/source."""
    _delete_previous(approach_id, source)
    tags = {
        "approach_id": approach_id,
        "source": source,
        "family": family,
        "ran_on": ran_on,
        "notebook": notebook,
        "final": str(final).lower(),
        **(extra_tags or {}),
    }
    with mlflow.start_run(run_name=run_name, tags=tags) as run:
        yield run


def _clean_metrics(values: Mapping) -> dict[str, float]:
    return {k: float(v) for k, v in values.items() if v is not None and pd.notna(v)}


def log_recorded_approach(row: Mapping, notebooks_dir: Path) -> str:
    """Log one Kaggle-run approach (aggregate results from reports/approach_results.csv)."""
    params = json.loads(row["key_params"]) if pd.notna(row.get("key_params")) else {}
    with approach_run(
        approach_id=row["approach_id"],
        run_name=row["approach"],
        source="recorded",
        family=row["family"],
        ran_on=row["ran_on"],
        notebook=row["notebook"],
    ) as run:
        mlflow.log_params(
            {"features": row["features"], "model": row["model"], "n_seeds": row["n_seeds"], **params}
        )
        mlflow.log_metrics(_clean_metrics({k: row.get(k) for k in METRIC_COLS}))
        nb = notebooks_dir / row["notebook"]
        if nb.exists():
            mlflow.log_artifact(str(nb), artifact_path="notebook")
        else:
            logger.warning("Notebook %s not found; run logged without it", nb)
        return run.info.run_id


# --- results registry ----------------------------------------------------------
def read_results(path: Path = RESULTS_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


def upsert_results(rows: list[dict], path: Path = RESULTS_CSV) -> None:
    """Insert or replace rows (keyed by approach_id) in reports/approach_results.csv."""
    existing = read_results(path).to_dict("records") if path.exists() else []
    records = {r["approach_id"]: r for r in existing}  # dicts keep insertion order
    for row in rows:
        records[row["approach_id"]] = {c: row.get(c) for c in RESULT_COLS}
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(list(records.values())).reindex(columns=RESULT_COLS).to_csv(path, index=False)
