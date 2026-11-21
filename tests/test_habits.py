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
    assert rep["first_second_half_split"]["behaviour_replication_rate"] >= 0.80  # P07 is positive outside fights (5/6)
    assert rep["odd_even_series_split"]["player_freq_replication_rate"] >= 0.70


def test_team_habit_flags_elevated_negative_team_only(monkeypatch):
    import numpy as np
    import pandas as pd

    import src.habits as h

    monkeypatch.setattr(h, "fight_context_mask", lambda df: pd.Series(False, index=df.index))
    rng = np.random.default_rng(0)
    teams = [str(i) for i in range(10)]
    wf = pd.DataFrame({"team_id": np.repeat(teams, 2000), "alive": True, "position_unknown": False,
                       "delta_wp_30s": 0.0})
    rows = []
    for t in teams:
        n, mu = (150, -4.0) if t == "0" else (40, 0.0)
        for i in range(n):
            v = float(rng.normal(mu, 8.0))
            rows.append({"action_type": "A", "action_name": "A", "team_id": t, "team_name": "T" + t,
                         "game_id": f"g{i % 10}", "t": i, "value_60s_pts": v, "value_15s_pts": v, "value_obj_pts": v})
    out = {r["team_id"]: r for r in h.compute_team_habits(wf, pd.DataFrame(rows))}
    assert out["0"]["flagged"] and out["0"]["freq_ratio_vs_league"] >= 1.10
    assert not any(r["flagged"] for t, r in out.items() if t != "0")
