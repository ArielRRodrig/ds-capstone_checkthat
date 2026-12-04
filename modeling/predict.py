"""Score tweets as check-worthy with the saved final model.

python -m modeling.predict --input data/CT22_english_1A_checkworthy_test_gold.tsv --label-col class_label
python -m modeling.predict --input my_tweets.csv --text-col text --output my_tweets_scored.csv
"""

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score

from modeling.config import META_PATH, MODEL_PATH
from modeling.feature_engineering import clean_tweet, embed, load_encoder
from modeling.metrics import f1_pos

logger = logging.getLogger(__name__)


def load_model(model_path: Path = MODEL_PATH, meta_path: Path = META_PATH):
    """Return the fitted sklearn pipeline and its metadata (encoder name, threshold, ...)."""
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found: run `python -m modeling.train` first.")
    return joblib.load(model_path), json.loads(meta_path.read_text())


def predict_texts(texts, model, meta: dict, encoder=None) -> tuple[np.ndarray, np.ndarray]:
    """Return (probability of check-worthy, 0/1 label at the saved threshold)."""
    encoder = encoder or load_encoder(meta["encoder"])
    X = embed([clean_tweet(t) for t in texts], encoder)
    proba = model.predict_proba(X)[:, 1]
    return proba, (proba >= meta["threshold"]).astype(int)


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path, sep=None, engine="python")  # sniff , or ;


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", required=True, type=Path, help="CSV or TSV file with tweets")
    parser.add_argument("--text-col", default="tweet_text", help="column holding the raw tweet text")
    parser.add_argument("--label-col", default=None, help="optional gold-label column: prints F1")
    parser.add_argument("--output", type=Path, default=None, help="default: <input>_predictions.csv")
    args = parser.parse_args()

    df = read_table(args.input)
    model, meta = load_model()
    df["checkworthy_proba"], df["checkworthy"] = predict_texts(df[args.text_col].astype(str), model, meta)

    out = args.output or args.input.with_name(f"{args.input.stem}_predictions.csv")
    df.to_csv(out, index=False)
    logger.info(
        "Scored %d tweets (threshold %.3f): %.1f%% check-worthy -> %s",
        len(df),
        meta["threshold"],
        100 * df["checkworthy"].mean(),
        out,
    )

    if args.label_col:
        y, p = df[args.label_col], df["checkworthy"]
        logger.info(
            "Positive-class F1 = %.3f  (P %.2f, R %.2f)",
            f1_pos(y, p),
            precision_score(y, p, zero_division=0),
            recall_score(y, p, zero_division=0),
        )


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
    main()
