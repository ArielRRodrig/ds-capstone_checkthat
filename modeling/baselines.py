"""The three baselines shipped in the CheckThat! 2022 task repo (task1/baselines/subtask_1.py)."""

import random

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from modeling.metrics import f1_pos

BASELINES = {
    "majority": "Baseline · majority class",
    "random": "Baseline · random (repo)",
    "ngram_svc": "Baseline · n-gram TF-IDF + linear SVC (repo)",
}


def official_baselines(
    train: pd.DataFrame, test: pd.DataFrame, n_random: int = 1000
) -> dict[str, tuple[float, float | None]]:
    """Positive-class F1 of each baseline on `test`, as (value, sd). sd is only set for `random`."""
    out: dict[str, tuple[float, float | None]] = {}

    maj = DummyClassifier(strategy="most_frequent").fit(train.tweet_text, train.class_label)
    out["majority"] = (f1_pos(test.class_label, maj.predict(test.tweet_text)), None)

    labels = test.class_label.to_list()  # repo: random.choice over the test labels
    scores = []
    for seed in range(n_random):
        random.seed(seed)
        scores.append(f1_pos(test.class_label, [random.choice(labels) for _ in labels]))
    out["random"] = (float(np.mean(scores)), float(np.std(scores)))

    ngram = Pipeline(
        [
            (
                "ngrams",
                TfidfVectorizer(
                    ngram_range=(1, 1),
                    lowercase=True,
                    use_idf=True,
                    max_df=0.95,
                    min_df=3,
                    max_features=5000,
                ),
            ),
            ("clf", SVC(C=1, gamma="scale", kernel="linear", random_state=0)),
        ]
    ).fit(train.tweet_text, train.class_label)
    out["ngram_svc"] = (f1_pos(test.class_label, ngram.predict(test.tweet_text)), None)
    return out
