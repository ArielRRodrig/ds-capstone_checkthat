"""Train the final model: frozen twitter-roberta embeddings -> PCA -> scaler -> LogisticRegression.

The decision threshold is tuned on dev_test (the selection split); gold is reported once.
The run is logged to MLflow and the model is saved to models/.

    python -m modeling.train            # best parameters from the reported search
    python -m modeling.train --search   # redo the 6-fold RandomizedSearchCV on train
"""

import argparse
import json
import logging
import warnings
from datetime import datetime, timezone

import joblib
import mlflow
import numpy as np
import sklearn
from mlflow.models import infer_signature
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from modeling.config import (
    BEST_PARAMS,
    ENCODER_NAME,
    EVAL_SPLITS,
    META_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    SPLITS,
)
from modeling.feature_engineering import embed, load_encoder, load_split
from modeling.metrics import bootstrap_ci, f1_pos, tune_threshold
from modeling.tracking import approach_run, setup_mlflow, upsert_results

logger = logging.getLogger(__name__)

NOTEBOOK = "03_LogReg_embeddings_FINAL.ipynb"

# Search space of the reported RandomizedSearchCV. Solvers other than saga cannot fit an
# elastic-net penalty, so their candidates score NaN: that is expected.
PARAM_DISTRIBUTIONS = {
    "clf__solver": ["lbfgs", "newton-cg", "liblinear", "sag", "saga"],
    "clf__l1_ratio": np.linspace(0, 1, num=10),
    "clf__C": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0, 100, 1000],
    "clf__class_weight": [None, "balanced"],
    "clf__max_iter": [100, 500, 1000, 5000, 10000],
}


def build_pipeline(**clf_params) -> Pipeline:
    """Every transform sits inside the pipeline, so CV refits it on each training fold only."""
    return Pipeline(
        [
            ("pca", PCA()),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(random_state=RANDOM_STATE, **clf_params)),
        ]
    )


def search_params(X: np.ndarray, y: np.ndarray, n_iter: int) -> tuple[dict, float]:
    """6-fold RandomizedSearchCV on train only, scored on positive-class F1."""
    search = RandomizedSearchCV(
        build_pipeline(),
        PARAM_DISTRIBUTIONS,
        scoring=make_scorer(f1_pos),
        cv=StratifiedKFold(n_splits=6, shuffle=True, random_state=RANDOM_STATE),
        n_iter=n_iter,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    search.fit(X, y)
    params = {k.removeprefix("clf__"): v for k, v in search.best_params_.items()}
    params = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in params.items()}
    return params, float(search.best_score_)


def evaluate(y_true, proba, threshold: float) -> dict[str, float]:
    pred = (proba >= threshold).astype(int)
    lo, hi = bootstrap_ci(y_true, pred)
    return {
        "f1": f1_pos(y_true, pred),
        "f1_ci_low": lo,
        "f1_ci_high": hi,
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
    }


def run_training(search: bool = False, n_iter: int = 100) -> dict:
    logger.info("Loading splits and encoding with %s", ENCODER_NAME)
    splits = {name: load_split(name) for name in SPLITS}
    y = {name: df["class_label"].to_numpy() for name, df in splits.items()}
    encoder = load_encoder()
    X = {name: embed(df["cleaned_text"], encoder) for name, df in splits.items()}

    # saga with max_iter=100 stops before full convergence; that is the configuration
    # behind the reported results, so the warning is expected.
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

    cv_f1 = None
    if search:
        logger.info("Running RandomizedSearchCV (%d candidates x 6 folds)", n_iter)
        clf_params, cv_f1 = search_params(X["train"], y["train"], n_iter)
    else:
        clf_params = dict(BEST_PARAMS)
    model = build_pipeline(**clf_params).fit(X["train"], y["train"])

    proba = {name: model.predict_proba(X[name])[:, 1] for name in EVAL_SPLITS}
    threshold, _ = tune_threshold(y["dev_test"], proba["dev_test"])  # dev_test selects
    res = {
        (name, thr_name): evaluate(y[name], proba[name], thr)
        for name in EVAL_SPLITS
        for thr_name, thr in [("thr050", 0.5), ("tuned", threshold)]
    }
    for (name, thr_name), r in res.items():
        logger.info(
            "%-8s %-6s F1 = %.3f  95%% CI [%.3f, %.3f]  P %.2f  R %.2f",
            name,
            thr_name,
            r["f1"],
            r["f1_ci_low"],
            r["f1_ci_high"],
            r["precision"],
            r["recall"],
        )
    logger.info("Threshold tuned on dev_test: %.3f", threshold)

    meta = {
        "encoder": ENCODER_NAME,
        "threshold": threshold,
        "clf_params": clf_params,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    # --- MLflow -------------------------------------------------------------------
    setup_mlflow()
    with approach_run(
        approach_id="logreg_emb_final",
        run_name="LogReg · embeddings + tuned threshold (FINAL)",
        source="trained",
        family="logreg",
        ran_on="local",
        notebook=NOTEBOOK,
        final=True,
    ) as run:
        mlflow.log_params(
            {
                "encoder": ENCODER_NAME,
                "features": "normalized sentence embeddings -> PCA (all components) -> StandardScaler",
                "model": "LogisticRegression",
                "search": search,
                **{f"clf_{k}": v for k, v in clf_params.items()},
            }
        )
        metrics = {"threshold": threshold}
        if cv_f1 is not None:
            metrics["cv_f1"] = cv_f1
        for (name, thr_name), r in res.items():
            suffix = "" if thr_name == "tuned" else "_thr050"
            for k, v in r.items():
                metrics[f"{name}_{k}{suffix}"] = v
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(X["dev_test"][:5], proba["dev_test"][:5]),
        )
        meta["mlflow_run_id"] = run.info.run_id
        mlflow.log_dict(meta, "model_meta.json")

    # --- local artifacts --------------------------------------------------------------
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    META_PATH.write_text(json.dumps(meta, indent=2))
    logger.info("Saved %s and %s", MODEL_PATH.name, META_PATH.name)

    # --- results registry (read by 01_SUMMARY) -------------------------------------
    common = {
        "family": "logreg",
        "source": "trained",
        "ran_on": "local",
        "notebook": NOTEBOOK,
        "features": f"{ENCODER_NAME} (768) -> PCA -> StandardScaler",
        "model": "LogisticRegression",
        "key_params": json.dumps(clf_params),
        "n_seeds": 1,
    }
    rows = []
    for thr_name, thr, aid, label in [
        ("thr050", 0.5, "logreg_emb_thr050", "LogReg · embeddings, thr 0.5"),
        (
            "tuned",
            threshold,
            "logreg_emb_tuned",
            f"LogReg · embeddings, thr {threshold:.3f} (tuned on dev_test)",
        ),
    ]:
        dt, g = res[("dev_test", thr_name)], res[("gold", thr_name)]
        rows.append(
            {
                **common,
                "approach_id": aid,
                "approach": label,
                "dev_test_f1": round(dt["f1"], 4),
                "dev_test_f1_ci_low": round(dt["f1_ci_low"], 4),
                "dev_test_f1_ci_high": round(dt["f1_ci_high"], 4),
                "gold_f1": round(g["f1"], 4),
                "gold_f1_ci_low": round(g["f1_ci_low"], 4),
                "gold_f1_ci_high": round(g["f1_ci_high"], 4),
                "threshold": round(thr, 4),
            }
        )
    upsert_results(rows)
    return {"threshold": threshold, "results": res, "run_id": meta["mlflow_run_id"]}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--search", action="store_true", help="re-run the hyperparameter search on train")
    parser.add_argument("--n-iter", type=int, default=100, help="search candidates (default 100)")
    args = parser.parse_args()
    run_training(search=args.search, n_iter=args.n_iter)


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
    main()
