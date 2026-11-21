from __future__ import annotations

import json

import pandas as pd

from src.detectors import ACTIONS_PATH, DETECTORS_REPORT_PATH, TOP_6_BEHAVIOUR_DETECTORS


def test_actions_parquet_and_detectors_summary():
    assert ACTIONS_PATH.exists() and ACTIONS_PATH.stat().st_size > 0
    assert DETECTORS_REPORT_PATH.exists()
    df = pd.read_parquet(ACTIONS_PATH)
    assert len(df) > 30_000  # macro-only (fight windows excluded): 36,008 actions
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


def test_drop_fight_context_synthetic():
    from src.detectors import drop_fight_context

    w = pd.DataFrame({
        "series_id": "s", "game_id": "g", "player_id": ["a", "b"], "team_id": "t1",
        "t_start": 100.0, "t_end": 115.0, "x": [1000.0, 20000.0], "y": 1000.0, "position_unknown": False,
        # a: B05-style row; b: same but far away from the kill
        "team_alive_diff": -1.0, "depth_from_own_base": 0.6, "dist_nearest_enemy": 1000.0,
    })
    for c in ["dist_to_team_centroid", "game_time", "next_baron_timer", "enemies_near_baron_3000", "enemy_baron_active",
              "dist_nearest_own_tower", "unspent_gold", "own_base_dist", "time_to_next_objective",
              "time_since_recall_or_death", "local_numbers_diff", "team_spread"]:
        w[c] = 0.0
    ev = pd.DataFrame({"type": ["player-killed-player"], "game_id": "g", "t": 105.0, "x": 1500.0, "y": 1000.0,
                       "actor_id": "z", "target_id": "z2", "target_team_id": "t2"})
    kept, removed = drop_fight_context(w, ev)
    assert kept["player_id"].tolist() == ["b"]
    assert removed["B05_forward_while_numbers_down"] == 1
    assert removed["B01_split_vs_baron_4man"] == 0
