"""Project configuration: paths, experiment settings, model settings and secrets."""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# --- paths -------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"

RESULTS_CSV = REPORTS_DIR / "approach_results.csv"
MODEL_PATH = MODELS_DIR / "logreg_claimclassifier.joblib"
META_PATH = MODELS_DIR / "model_meta.json"

# Official CheckThat! 2022 Task 1A English splits.
SPLITS = {
    "train": DATA_DIR / "CT22_english_1A_checkworthy_train.tsv",
    "dev": DATA_DIR / "CT22_english_1A_checkworthy_dev.tsv",
    "dev_test": DATA_DIR / "CT22_english_1A_checkworthy_dev_test.tsv",
    "gold": DATA_DIR / "CT22_english_1A_checkworthy_test_gold.tsv",
}
# dev_test selects (threshold, configuration); gold is reported once and never used to choose.
EVAL_SPLITS = ("dev", "dev_test", "gold")

# --- secrets -----------------------------------------------------------------
load_dotenv(ROOT_DIR / ".env")
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HF_ACCESS_TOKEN")

try:
    TRACKING_URI = (ROOT_DIR / ".mlflow_uri").read_text().strip()
except FileNotFoundError:
    TRACKING_URI = os.getenv("MLFLOW_URI", "")
    if not TRACKING_URI:
        logger.warning("No .mlflow_uri file or MLFLOW_URI env var: MLflow will use its local default store.")

EXPERIMENT_NAME = "checkthat2022-task1a"

# --- model -------------------------------------------------------------------
ENCODER_NAME = "cardiffnlp/twitter-roberta-base-2022-154m"
RANDOM_STATE = 42

# Best LogisticRegression parameters from the 6-fold RandomizedSearchCV on train (CV F1 0.614),
# i.e. the configuration behind the numbers reported in 01_SUMMARY. In scikit-learn >= 1.8
# `l1_ratio` alone selects the penalty (elastic-net here), which only `saga` supports.
BEST_PARAMS = {
    "solver": "saga",
    "l1_ratio": 0.8888888888888888,
    "C": 0.03,
    "class_weight": "balanced",
    "max_iter": 100,
}
