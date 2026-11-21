from __future__ import annotations

import json

from src.habits import HABITS_CSV_PATH, HABITS_JSON_PATH, MIN_TEST_N, REPLICATION_JSON_PATH


def test_habits_json_and_power_threshold():
    assert HABITS_JSON_PATH.exists() and HABITS_JSON_PATH.stat().st_size > 0
    assert HABITS_CSV_PATH.exists() and HABITS_CSV_PATH.stat().st_size > 0
    assert REPLICATION_JSON_PATH.exists()

    data = json.loads(HABITS_JSON_PATH.read_text(encoding="utf-8"))
    assert data["primary_horizon"] == "value_60s_pts"
    flagged = data["flagged_habits"]
    assert len(flagged) >= 10
    # Acceptance check: no player with n < 15 flagged alone
    for h in flagged:
        assert h["n"] >= MIN_TEST_N, h
        assert h["mean_value_60s_pts"] < 0.0
        assert h["shrunk_mean_60s_pts"] < 0.0
        assert "mean_value_15s_pts" in h and "mean_value_obj_pts" in h
        assert len(h["example_timestamps"]) >= 1
        assert "?game_id=" in h["example_timestamps"][0]["replay_link"]

    rep = data["replication"]
    assert rep["odd_even_series_split"]["behaviour_replication_rate"] >= 0.80
    assert rep["first_second_half_split"]["behaviour_replication_rate"] == 1.0
    assert rep["odd_even_series_split"]["player_freq_replication_rate"] >= 0.70
