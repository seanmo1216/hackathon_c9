from __future__ import annotations

import json

from src.rediscovery import REDISCOVERY_JSON_PATH, REDISCOVERY_MD_PATH


def test_rediscovery_report_and_recall():
    assert REDISCOVERY_JSON_PATH.exists() and REDISCOVERY_JSON_PATH.stat().st_size > 0
    assert REDISCOVERY_MD_PATH.exists() and REDISCOVERY_MD_PATH.stat().st_size > 0
    s = json.loads(REDISCOVERY_JSON_PATH.read_text(encoding="utf-8"))
    assert s["n_hidden_behaviours_tested"] == 6
    assert s["n_behaviours_rediscovered"] >= 5
    assert s["mean_window_recall"] >= 0.75
    for r in s["per_behaviour"]:
        assert r["window_recall"] > 0.50, r
        assert r["defining_feature_recall"] >= 0.60, r
