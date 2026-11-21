from __future__ import annotations

import json

import numpy as np

from src.rediscovery import PASS_THRESHOLD, REDISCOVERY_JSON_PATH, REDISCOVERY_MD_PATH, series_folds

FIELDS = {
    "action_type", "short_code", "n_true_windows", "n_heldout_hits", "window_recall", "union_coverage", "lift",
    "best_leaf_recall", "best_leaf_precision", "defining_feature_recall", "rediscovered",
}


def test_rediscovery_report_structure():
    assert REDISCOVERY_JSON_PATH.exists() and REDISCOVERY_JSON_PATH.stat().st_size > 0
    assert REDISCOVERY_MD_PATH.exists() and REDISCOVERY_MD_PATH.stat().st_size > 0
    s = json.loads(REDISCOVERY_JSON_PATH.read_text(encoding="utf-8"))
    assert s["pass_threshold"] == PASS_THRESHOLD
    assert s["n_hidden_behaviours_tested"] == 6 and len(s["per_behaviour"]) == 6
    for r in s["per_behaviour"]:
        assert FIELDS <= set(r), r
        for f in ("window_recall", "union_coverage", "best_leaf_recall", "best_leaf_precision", "defining_feature_recall"):
            assert 0.0 <= r[f] <= 1.0, (f, r)
        assert abs(r["lift"] - r["window_recall"] / r["union_coverage"]) < 0.01 * max(1.0, r["lift"]), r


def test_heldout_split_never_shares_series():
    series = np.repeat(np.array(["a", "b", "c", "d", "e", "f", "g"]), 4)
    folds = series_folds(series, n_splits=5)
    assert len(folds) == 5
    for tr, te in folds:
        assert not set(series[tr]) & set(series[te])
    assert sorted(np.concatenate([te for _, te in folds])) == list(range(len(series)))
