import numpy as np
import pandas as pd
import pytest

from modeling.feature_engineering import clean_tweet
from modeling.metrics import bootstrap_ci, f1_pos, tune_threshold
from modeling.tracking import RESULT_COLS, upsert_results


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Vaccines work https://t.co/abc123", "Vaccines work"),
        ("@WHO says masks help", "[USER] says masks help"),
        ("RT @user: 5 new cases", "[USER] 5 new cases"),  # @\S+ also eats the colon
        ("see www.example.com now", "see  now"),
        ("  plain text  ", "plain text"),
        (None, "None"),
    ],
)
def test_clean_tweet(raw, expected):
    assert clean_tweet(raw) == expected


def test_tune_threshold_separable():
    y = np.array([0, 0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    thr, f1 = tune_threshold(y, proba)
    assert 0.3 < thr <= 0.8
    assert f1 == pytest.approx(1.0, abs=1e-6)
    assert f1_pos(y, (proba >= thr).astype(int)) == 1.0


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    pred = np.where(rng.random(300) < 0.8, y, 1 - y)
    lo, hi = bootstrap_ci(y, pred, n_boot=500)
    assert lo <= f1_pos(y, pred) <= hi


def test_upsert_results_replaces_by_id(tmp_path):
    path = tmp_path / "results.csv"
    upsert_results([{"approach_id": "a", "dev_test_f1": 0.1}], path)
    upsert_results([{"approach_id": "b", "dev_test_f1": 0.2}], path)
    upsert_results([{"approach_id": "a", "dev_test_f1": 0.3}], path)
    df = pd.read_csv(path)
    assert list(df.columns) == RESULT_COLS
    assert df.set_index("approach_id")["dev_test_f1"].to_dict() == {"a": 0.3, "b": 0.2}
