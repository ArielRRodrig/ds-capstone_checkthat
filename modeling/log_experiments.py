"""Log every alternative approach and the official baselines to MLflow.

- Recorded approaches (run on Kaggle) come from reports/approach_results.csv (source == "recorded").
- The three official baselines are computed here on dev_test and gold.
- The final model is logged by `python -m modeling.train`, not here.

Re-running replaces earlier runs instead of duplicating them.

    python -m modeling.log_experiments [--skip-baselines]
"""

import argparse
import logging

import mlflow

from modeling.baselines import BASELINES, official_baselines
from modeling.config import NOTEBOOKS_DIR
from modeling.feature_engineering import load_split
from modeling.tracking import approach_run, log_recorded_approach, read_results, setup_mlflow

logger = logging.getLogger(__name__)


def log_recorded() -> int:
    df = read_results()
    recorded = df[df["source"] == "recorded"]
    for row in recorded.to_dict("records"):
        log_recorded_approach(row, NOTEBOOKS_DIR)
        logger.info(
            "recorded  %-24s dev_test %.3f  gold %.3f", row["approach_id"], row["dev_test_f1"], row["gold_f1"]
        )
    return len(recorded)


def log_baselines() -> int:
    train = load_split("train")
    scores = {split: official_baselines(train, load_split(split)) for split in ("dev_test", "gold")}
    for key, name in BASELINES.items():
        metrics = {}
        for split, res in scores.items():
            value, sd = res[key]
            metrics[f"{split}_f1"] = value
            if sd is not None:
                metrics[f"{split}_f1_sd"] = sd
        with approach_run(
            approach_id=f"baseline_{key}",
            run_name=name,
            source="baseline",
            family="baseline",
            ran_on="local",
            notebook="01_SUMMARY_task1A_all_approaches.ipynb",
        ):
            mlflow.log_params({"baseline": key, "reference": "CheckThat! 2022 task1/baselines/subtask_1.py"})
            mlflow.log_metrics(metrics)
        logger.info(
            "baseline  %-24s dev_test %.3f  gold %.3f", key, metrics["dev_test_f1"], metrics["gold_f1"]
        )
    return len(BASELINES)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--skip-baselines", action="store_true")
    args = parser.parse_args()

    setup_mlflow()
    n = log_recorded()
    if not args.skip_baselines:
        n += log_baselines()
    logger.info("Logged %d runs", n)


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
    main()
