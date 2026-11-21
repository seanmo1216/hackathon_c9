from pathlib import Path

import pandas as pd
import pytest

from src.config import ARTIFACTS_DIR
from src.scouting import (V_COSTLY, V_HABIT, V_MORE, V_NORMAL, V_RARE, player_behaviour_table,
                          team_behaviour_table, team_habit_callouts, verdict, worst_instances)

A, B = "P10_forward_posture_against_enemy_baron", "P04_no_recall_unspent_gold"


def _cell(pid, name, team, at, n, flagged, val=-2.0, hi=-1.0):
    return {"player_id": pid, "player": name, "team_id": team, "team_name": "T" + team, "role": "mid",
            "action_type": at, "n": n, "player_games": 10, "player_total_windows": 1000,
            "rate_per_100_windows": n / 10, "role_avg_rate_per_100_windows": 1.0, "freq_ratio_vs_role": n / 10,
            "mean_value_60s_pts": val, "shrunk_mean_60s_pts": val, "shrunk_ci_low_pts": val - 1,
            "shrunk_ci_high_pts": hi, "q_value_bh": 0.01, "flagged": flagged}


def _habits():
    cells = [_cell("1", "a", "9", A, 50, True), _cell("2", "b", "9", A, 40, True),
             _cell("3", "c", "9", B, 5, False), _cell("4", "d", "8", A, 20, False)]
    teams = [{"team_id": "9", "action_type": A, "n": 90, "mean_value_60s_pts": -3.0, "ci_60s_low_pts": -4.0,
              "ci_60s_high_pts": -2.0},
             {"team_id": "9", "action_type": B, "n": 5, "mean_value_60s_pts": -9.0, "ci_60s_low_pts": -20.0,
              "ci_60s_high_pts": 2.0}]
    return {"min_test_n": 15, "all_player_habits": cells, "team_habits": teams}


def test_team_table(monkeypatch):
    import src.scouting as s
    monkeypatch.setattr(s, "BEHAVIOURS", {A: "A", B: "B"})
    t = team_behaviour_table(_habits(), "9").set_index("action_type")
    assert t.loc[A, "Verdict"] == V_HABIT and t.loc[B, "Verdict"] == V_RARE
    assert list(t.index)[0] == A  # largest expected cost first
    assert t.loc[A, "Ratio"] == pytest.approx(4.5 / (100 * 110 / 3000), abs=0.01)
    assert t.loc[A, "Rate /100 windows"] == pytest.approx(100 * 90 / 2000)


def test_player_table_and_tendency(monkeypatch):
    import src.scouting as s
    monkeypatch.setattr(s, "BEHAVIOURS", {A: "A", B: "B"})
    p = player_behaviour_table(_habits(), "4").set_index("action_type")
    assert p.loc[A, "Small sample"] is False or not p.loc[A, "Small sample"]
    assert p.loc[A, "Verdict"] == V_HABIT  # shrunk CI high < 0
    assert p.loc[B, "Verdict"] == V_RARE and p.loc[B, "n"] == 0
    h = _habits()
    h["all_player_habits"][3]["shrunk_ci_high_pts"] = 1.0
    assert player_behaviour_table(h, "4").set_index("action_type").loc[A, "Verdict"] == V_MORE


@pytest.mark.parametrize("n,hi,flagged,ratio,want", [
    (5, -1.0, True, 2.0, V_RARE),
    (50, 1.0, True, 0.5, V_HABIT),      # flagged wins
    (50, -1.0, False, 1.10, V_HABIT),   # more + costly
    (50, -1.0, False, 0.92, V_COSTLY),  # costly but not more frequent
    (50, 1.0, False, 1.5, V_MORE),      # more, CI includes 0
    (50, None, False, 1.5, V_MORE),
    (50, 1.0, False, 1.0, V_NORMAL),
    (50, 1.0, False, None, V_NORMAL),
])
def test_verdict_branches(n, hi, flagged, ratio, want):
    assert verdict(n, hi, flagged, 15, ratio) == want


def test_callouts_and_worst():
    c = team_habit_callouts(_habits(), "9")
    assert len(c) == 1 and c[0]["players"] == ["a", "b"]
    assert team_habit_callouts(_habits(), "8") == []
    acts = pd.DataFrame({"action_type": [A] * 3, "team_id": ["9"] * 3, "player_id": ["1", "1", "2"],
                         "value_60s_pts": [-1.0, -5.0, -3.0]})
    assert worst_instances(acts, A, team_id="9", k=2)["value_60s_pts"].tolist() == [-5.0, -3.0]
    assert len(worst_instances(acts, A, team_id="9", player_id="2")) == 1


def test_app_smoke():
    if not (ARTIFACTS_DIR / "habits.json").exists() or not (ARTIFACTS_DIR / "actions.parquet").exists():
        pytest.skip("artifacts missing")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "scouting.py"), default_timeout=120).run()
    assert not at.exception


def test_watch_list_filters_and_ranking():
    from src.scouting import watch_list
    def row(n, flagged, mean, shrunk, ratio=1.5):
        return {"n": n, "flagged": flagged, "mean_value_60s_pts": mean, "shrunk_mean_60s_pts": shrunk, "r": ratio}
    df = pd.DataFrame([row(30, True, -3, -3),      # flagged: excluded
                       row(10, False, -5, -5),     # small n: excluded
                       row(40, False, 1.0, -0.5),  # positive raw mean: excluded
                       row(30, False, -1, -1.0, 1.05),  # ratio < 1.10: excluded
                       row(20, False, -2, -1.0),   # cost 20
                       row(50, False, -1, -0.8),   # cost 40
                       row(30, False, -3, -2.0)])  # cost 60
    w = watch_list(df, "r", min_n=15, k=3)
    assert list(w["n"]) == [30, 50, 20]
    assert len(watch_list(df, "r", k=1)) == 1
