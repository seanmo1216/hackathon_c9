"""Coach-facing scouting tables built from artifacts/habits.json and artifacts/actions.parquet (no Streamlit)."""
from __future__ import annotations

from typing import Any

import pandas as pd

from src.detectors import TOP_6_BEHAVIOUR_DETECTORS

BEHAVIOURS: dict[str, str] = {str(s["action_type"]): str(s["action_name"]) for s in TOP_6_BEHAVIOUR_DETECTORS}
V_HABIT = "Habit — does it more, costs WP"
V_COSTLY = "Costly when it happens"
V_MORE = "Does it more — no clear cost"
V_NORMAL, V_RARE = "Normal", "Rare"
MORE_RATIO = 1.10


def verdict(n: int, ci_high: float | None, flagged: bool, min_n: int, ratio: float | None = None) -> str:
    """`ratio` = rate vs peers (league for teams, role average for players). A habit needs ratio >= 1.10."""
    if n < min_n:
        return V_RARE
    more = ratio is not None and ratio >= MORE_RATIO
    costly = ci_high is not None and ci_high < 0
    if flagged or (more and costly):
        return V_HABIT
    if costly:
        return V_COSTLY
    return V_MORE if more else V_NORMAL


def team_behaviour_table(habits: dict[str, Any], team_id: str) -> pd.DataFrame:
    """One row per behaviour for a team: rate vs league rate (per 100 windows), 60 s value + CI, verdict.
    Rates are summed from player cells (n / player_total_windows); value comes from `team_habits`."""
    min_n = int(habits.get("min_test_n", 15))
    ph = pd.DataFrame(habits["all_player_habits"])
    th = {(str(r["team_id"]), r["action_type"]): r for r in habits["team_habits"]}
    flagged = {(str(t), a) for t, a in ph.loc[ph["flagged"], ["team_id", "action_type"]].itertuples(index=False)}
    rows = []
    for at, name in BEHAVIOURS.items():
        b = ph[ph["action_type"] == at]
        mine = b[b["team_id"].astype(str) == str(team_id)]
        league = 100 * b["n"].sum() / max(b["player_total_windows"].sum(), 1)
        rate = 100 * mine["n"].sum() / max(mine["player_total_windows"].sum(), 1)
        t = th.get((str(team_id), at))
        n = int(t["n"]) if t else 0
        ratio = round(rate / league, 2) if league else None
        rows.append({
            "action_type": at, "Behaviour": name, "n": n,
            "Rate /100 windows": round(rate, 3), "League /100": round(league, 3),
            "Ratio": ratio,
            "Mean 60 s WP (pts)": t["mean_value_60s_pts"] if t else None,
            "CI low": t["ci_60s_low_pts"] if t else None, "CI high": t["ci_60s_high_pts"] if t else None,
            "Verdict": verdict(n, t["ci_60s_high_pts"] if t else None,
                               bool(t and t.get("flagged")) or ((str(team_id), at) in flagged and ratio is not None and ratio >= MORE_RATIO),  # a player flag only makes a team habit if the team does it more than the league
                               min_n, ratio),
        })
    df = pd.DataFrame(rows)
    df["_cost"] = (df["Mean 60 s WP (pts)"].fillna(0) * df["n"]).where(df["Verdict"] != V_RARE, 0)
    return df.sort_values("_cost").drop(columns="_cost").reset_index(drop=True)


def player_behaviour_table(habits: dict[str, Any], player_id: str) -> pd.DataFrame:
    """One row per behaviour for a player vs their role average; `Small sample` marks n < min_test_n."""
    min_n = int(habits.get("min_test_n", 15))
    ph = pd.DataFrame(habits["all_player_habits"])
    mine = ph[ph["player_id"].astype(str) == str(player_id)].set_index("action_type")
    rows = []
    for at, name in BEHAVIOURS.items():
        if at not in mine.index:
            rows.append({"action_type": at, "Behaviour": name, "n": 0, "Small sample": True, "Verdict": V_RARE})
            continue
        r = mine.loc[at]
        n = int(r["n"])
        rows.append({
            "action_type": at, "Behaviour": name, "n": n, "Games": int(r["player_games"]),
            "Rate /100 windows": r["rate_per_100_windows"], "Role avg /100": r["role_avg_rate_per_100_windows"],
            "Ratio": r["freq_ratio_vs_role"], "Mean 60 s WP (pts)": r["mean_value_60s_pts"],
            "Shrunk 60 s (pts)": r["shrunk_mean_60s_pts"],
            "Shrunk CI": f"[{r['shrunk_ci_low_pts']:+.1f}, {r['shrunk_ci_high_pts']:+.1f}]",
            "q (BH)": r["q_value_bh"], "Flagged": bool(r["flagged"]), "Small sample": n < min_n,
            "Verdict": verdict(n, r["shrunk_ci_high_pts"], bool(r["flagged"]), min_n,
                               r["freq_ratio_vs_role"]),
        })
    return pd.DataFrame(rows)


def team_habit_callouts(habits: dict[str, Any], team_id: str, min_players: int = 2) -> list[dict[str, Any]]:
    """Behaviours flagged for >= `min_players` players of the same team (team habit, not one player)."""
    ph = pd.DataFrame(habits["all_player_habits"])
    f = ph[(ph["team_id"].astype(str) == str(team_id)) & ph["flagged"]]
    return [
        {"action_type": at, "behaviour": BEHAVIOURS.get(at, at), "players": sorted(g["player"])}
        for at, g in f.groupby("action_type") if len(g) >= min_players
    ]


def watch_list(cells: pd.DataFrame, ratio_col: str, min_n: int = 15, k: int = 3) -> pd.DataFrame:
    """Unconfirmed leanings: not flagged, n >= min_n, ratio >= 1.10, raw mean 60 s value < 0.
    Ranked by shrunk expected cost (-shrunk_mean_60s_pts * n); top k. Needs n, flagged, `ratio_col`,
    mean_value_60s_pts, shrunk_mean_60s_pts (+ optional shrunk CI / prob_negative_60s, kept)."""
    if cells.empty:
        return cells.copy()
    c = cells[(~cells["flagged"].astype(bool)) & (cells["n"] >= min_n) & (cells[ratio_col] >= MORE_RATIO)
              & (cells["mean_value_60s_pts"] < 0)].copy()
    c["cost_pts"] = -c["shrunk_mean_60s_pts"] * c["n"]
    return c.sort_values("cost_pts", ascending=False).head(k).reset_index(drop=True)


def team_cells(habits: dict[str, Any], team_id: str) -> pd.DataFrame:
    th = pd.DataFrame(habits.get("team_habits", []))
    return th[th["team_id"].astype(str) == str(team_id)] if len(th) else th


def worst_instances(actions: pd.DataFrame, action_type: str, team_id: str | None = None,
                    player_id: str | None = None, k: int = 5) -> pd.DataFrame:
    """Up to k lowest-60 s-value instances for a behaviour, for a player (if given) else a team."""
    a = actions[actions["action_type"] == action_type]
    if player_id is not None:
        a = a[a["player_id"].astype(str) == str(player_id)]
    elif team_id is not None:
        a = a[a["team_id"].astype(str) == str(team_id)]
    return a.nsmallest(k, "value_60s_pts").reset_index(drop=True)
