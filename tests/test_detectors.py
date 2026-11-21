from __future__ import annotations

import json

import pandas as pd

from src.detectors import ACTIONS_PATH, DETECTORS_REPORT_PATH, TOP_6_BEHAVIOUR_DETECTORS


def test_actions_parquet_and_detectors_summary():
    assert ACTIONS_PATH.exists() and ACTIONS_PATH.stat().st_size > 0
    assert DETECTORS_REPORT_PATH.exists()
    df = pd.read_parquet(ACTIONS_PATH)
    assert len(df) > 50_000
    expected_types = {b["action_type"] for b in TOP_6_BEHAVIOUR_DETECTORS}
    assert set(df["action_type"].unique()) == expected_types
    for atype in expected_types:
        assert int((df["action_type"] == atype).sum()) > 0
    required_cols = {
        "game_id", "t", "player_id", "player_name", "role", "action_type",
        "action_name", "value_15s_pts", "value_60s_pts", "value_obj_pts", "replay_link",
    }
    assert required_cols <= set(df.columns)
    s = json.loads(DETECTORS_REPORT_PATH.read_text(encoding="utf-8"))
    assert len(s["by_behaviour"]) == 6
    assert len(s["spot_checks_5"]) == 5
