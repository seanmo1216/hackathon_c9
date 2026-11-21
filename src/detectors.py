"""Task 4.4: Rule detectors for the top 6 macro behaviours (by 60 s value and n) -> artifacts/actions.parquet."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from app.replay import deep_link_url
from src.config import ARTIFACTS_DIR, get_data_dir
from src.discovery import ensure_baron_pit_counts
from src.fight_context import fight_context_mask
from src.window_features import WINDOW_FEATURES_PATH

ACTIONS_PATH = ARTIFACTS_DIR / "actions.parquet"
DETECTORS_REPORT_PATH = ARTIFACTS_DIR / "detectors_summary.json"

# Top 6 rules from docs/behaviours.md by 60 s value and n
TOP_6_BEHAVIOUR_DETECTORS: list[dict[str, Any]] = [
    {
        "action_type": "P05_sidelane_overextension_outnumbered",
        "short_code": "B01_split_vs_baron_4man",
        "action_name": "Split Past River While Enemy 4-Man Pressures Baron",
        "rule_expr": "dist_to_team_centroid > 5000 & depth_from_own_base > 0.50 & game_time >= 1140 & next_baron_timer <= 60 & enemies_near_baron_3000 >= 4",
        "detector_fn": lambda df: (df["dist_to_team_centroid"] > 5000.0)
        & (df["depth_from_own_base"] > 0.50)
        & (df["game_time"] >= 1140.0)
        & (df["next_baron_timer"] <= 60.0)
        & (df["enemies_near_baron_3000"] >= 4.0),
    },
    {
        "action_type": "P10_forward_posture_against_enemy_baron",
        "short_code": "B02_past_tower_vs_enemy_baron",
        "action_name": "Stepping Past Own Tower Line vs Enemy Baron Buff",
        "rule_expr": "enemy_baron_active == 1 & dist_nearest_own_tower > 2500 & dist_nearest_enemy < 2600",
        "detector_fn": lambda df: (df["enemy_baron_active"] == 1)
        & (df["dist_nearest_own_tower"] > 2500.0)
        & (df["dist_nearest_enemy"] < 2600.0),
    },
    {
        "action_type": "P04_high_unspent_gold_before_objective",
        "short_code": "B03_unspent_gold_2000_pre_obj",
        "action_name": "No Recall: Sitting on 2,000+ Gold Before Objective",
        "rule_expr": "unspent_gold >= 2000 & own_base_dist > 4500 & time_to_next_objective <= 60 & dist_nearest_enemy < 3000",
        "detector_fn": lambda df: (df["unspent_gold"] >= 2000.0)
        & (df["own_base_dist"] > 4500.0)
        & (df["time_to_next_objective"] <= 60.0)
        & (df["dist_nearest_enemy"] < 3000.0),
    },
    {
        "action_type": "P11_long_since_reset_isolated_with_gold",
        "short_code": "B04_overstay_150s_unspent_gold",
        "action_name": "Overstaying 2.5+ Min Without Reset While Outnumbered",
        "rule_expr": "own_base_dist > 5000 & time_since_recall_or_death > 150 & unspent_gold >= 1500 & local_numbers_diff <= -1",
        "detector_fn": lambda df: (df["own_base_dist"] > 5000.0)
        & (df["time_since_recall_or_death"] > 150.0)
        & (df["unspent_gold"] >= 1500.0)
        & (df["local_numbers_diff"] <= -1.0),
    },
    {
        "action_type": "P07_contesting_while_team_numbers_down",
        "short_code": "B05_forward_while_numbers_down",
        "action_name": "Posturing Past River While Team Is Down Numbers (4v5/3v5)",
        "rule_expr": "team_alive_diff <= -1 & depth_from_own_base > 0.48 & dist_nearest_enemy < 2500",
        "detector_fn": lambda df: (df["team_alive_diff"] <= -1.0)
        & (df["depth_from_own_base"] > 0.48)
        & (df["dist_nearest_enemy"] < 2500.0),
    },
    {
        "action_type": "P08_high_team_spread_near_baron_late",
        "short_code": "B06_wide_team_spread_pre_baron",
        "action_name": "Wide Team Split (> 3,800u) Within 30 s of Baron",
        "rule_expr": "game_time >= 1200 & next_baron_timer <= 30 & team_spread > 3800 & dist_to_team_centroid > 4200 & dist_nearest_enemy < 2800",
        "detector_fn": lambda df: (df["game_time"] >= 1200.0)
        & (df["next_baron_timer"] <= 30.0)
        & (df["team_spread"] > 3800.0)
        & (df["dist_to_team_centroid"] > 4200.0)
        & (df["dist_nearest_enemy"] < 2800.0),
    },
]


def drop_fight_context(
    eligible: pd.DataFrame, events: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Macro-only filter shared by detectors and rediscovery: drop fight-context windows (src.fight_context).

    Returns (remaining windows, {short_code: n windows each detector would have flagged that were dropped})."""
    fight = fight_context_mask(eligible, events).to_numpy(dtype=bool)
    removed = {
        str(s["short_code"]): int((s["detector_fn"](eligible).to_numpy(dtype=bool) & fight).sum())
        for s in TOP_6_BEHAVIOUR_DETECTORS
    }
    return eligible.loc[~fight].copy(), removed


def detect_actions(
    wf_df: pd.DataFrame,
    events: pd.DataFrame | None = None,
    removed: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Evaluate all top-6 behaviour detectors on active on-map, non-fight windows and return actions DataFrame.

    `events`: kill events for the fight mask (None = load from artifacts/events). If `removed` is a dict it is
    filled with the per-behaviour count of fight-context windows excluded."""
    df = ensure_baron_pit_counts(wf_df)
    if "team_name" not in df.columns:
        df = df.copy()
        team_map: dict[str, str] = {}
        teams_csv = get_data_dir() / "meta" / "teams.csv"
        if teams_csv.exists():
            try:
                tdf = pd.read_csv(teams_csv)
                if "title" in tdf.columns:
                    tdf = tdf[tdf["title"].astype(str).str.lower() == "lol"]
                id_col = "team_id" if "team_id" in tdf.columns else ("id" if "id" in tdf.columns else None)
                if id_col and "name" in tdf.columns:
                    team_map = dict(zip(tdf[id_col].astype(str), tdf["name"].astype(str)))
            except Exception:
                pass
        if "team_id" in df.columns:
            df["team_name"] = df["team_id"].astype(str).map(lambda x: team_map.get(x, x))
        else:
            df["team_name"] = ""
    eligible = df.loc[
        df["alive"].astype(bool)
        & (~df["position_unknown"].astype(bool))
        & df["delta_wp_30s"].notna()
    ].copy()
    eligible["player_name"] = eligible["player_name"].astype(str).str.strip()
    eligible, rem = drop_fight_context(eligible, events)
    if removed is not None:
        removed.update(rem)

    base_cols = [
        "series_id", "game_id", "t_start", "t_end", "player_id", "player_name",
        "team_id", "team_name", "side", "role", "champion", "game_phase", "map_zone",
        "x", "y", "wp_start", "value_15s", "value_60s", "value_obj",
        "value_15s_pts", "value_60s_pts", "value_obj_pts",
        "dist_nearest_ally", "dist_nearest_enemy", "dist_to_team_centroid",
        "team_spread", "unspent_gold", "time_to_next_objective", "next_baron_timer",
        "enemies_near_baron_3000", "local_numbers_diff", "team_alive_diff",
        "dist_nearest_own_tower", "enemy_baron_active", "time_since_recall_or_death",
        "depth_from_own_base",
    ]
    keep_cols = [c for c in base_cols if c in eligible.columns]

    parts: list[pd.DataFrame] = []
    for spec in TOP_6_BEHAVIOUR_DETECTORS:
        mask = spec["detector_fn"](eligible).to_numpy(dtype=bool)
        if not mask.any():
            continue
        sub = eligible.loc[mask, keep_cols].copy()
        sub["t"] = sub["t_start"].astype(int)
        sub["action_type"] = str(spec["action_type"])
        sub["short_code"] = str(spec["short_code"])
        sub["action_name"] = str(spec["action_name"])
        sub["replay_link"] = [
            deep_link_url(str(g), int(t0), str(s))
            for g, t0, s in zip(sub["game_id"], sub["t_start"], sub["series_id"])
        ]
        parts.append(sub)

    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values(["game_id", "t", "action_type", "player_id"], kind="stable").reset_index(drop=True)
    return out


def summarize_actions(actions_df: pd.DataFrame, removed: dict[str, int] | None = None) -> dict[str, Any]:
    """Summarize instance counts per behaviour and per player, plus 5 spot-check links."""
    by_behaviour: list[dict[str, Any]] = []
    for spec in TOP_6_BEHAVIOUR_DETECTORS:
        atype = spec["action_type"]
        sub = actions_df.loc[actions_df["action_type"] == atype]
        by_behaviour.append({
            "action_type": atype,
            "short_code": spec["short_code"],
            "action_name": spec["action_name"],
            "rule_expr": spec["rule_expr"],
            "n_instances": int(len(sub)),
            "n_removed_fight_context": int((removed or {}).get(spec["short_code"], 0)),
            "n_games": int(sub["game_id"].nunique()) if len(sub) else 0,
            "n_players": int(sub["player_id"].nunique()) if len(sub) else 0,
            "mean_value_15s_pts": float(sub["value_15s_pts"].mean()) if len(sub) else float("nan"),
            "mean_value_60s_pts": float(sub["value_60s_pts"].mean()) if len(sub) else float("nan"),
            "mean_value_obj_pts": float(sub["value_obj_pts"].mean()) if len(sub) else float("nan"),
        })

    per_player = (
        actions_df.groupby(["player_id", "player_name", "role"], sort=False)
        .agg(
            total_instances=("action_type", "count"),
            n_games=("game_id", "nunique"),
            n_behaviours=("action_type", "nunique"),
            mean_value_60s_pts=("value_60s_pts", "mean"),
            mean_value_15s_pts=("value_15s_pts", "mean"),
        )
        .reset_index()
        .sort_values("total_instances", ascending=False)
        .reset_index(drop=True)
    )

    per_player_behaviour = (
        actions_df.groupby(["action_type", "player_id", "player_name", "role"], sort=False)
        .agg(
            n_instances=("t", "count"),
            n_games=("game_id", "nunique"),
            mean_value_60s_pts=("value_60s_pts", "mean"),
        )
        .reset_index()
        .sort_values(["action_type", "n_instances"], ascending=[True, False])
        .reset_index(drop=True)
    )

    # Pick 5 distinct-game spot-check examples across the top behaviours
    spot_checks: list[dict[str, Any]] = []
    used_games: set[str] = set()
    for spec in TOP_6_BEHAVIOUR_DETECTORS:
        sub = actions_df.loc[actions_df["action_type"] == spec["action_type"]].sort_values("value_60s_pts")
        for r in sub.itertuples(index=False):
            gid = str(r.game_id)
            if gid in used_games:
                continue
            used_games.add(gid)
            spot_checks.append({
                "action_type": str(r.action_type),
                "action_name": str(r.action_name),
                "player_name": str(r.player_name),
                "role": str(r.role),
                "champion": str(r.champion),
                "game_id": gid,
                "series_id": str(r.series_id),
                "t": int(r.t),
                "value_15s_pts": round(float(r.value_15s_pts), 2),
                "value_60s_pts": round(float(r.value_60s_pts), 2),
                "value_obj_pts": round(float(r.value_obj_pts), 2),
                "replay_link": str(r.replay_link),
            })
            break
        if len(spot_checks) >= 5:
            break

    return {
        "exclusion": "macro-only: fight-context windows excluded (src.fight_context)",
        "total_actions": int(len(actions_df)),
        "total_games": int(actions_df["game_id"].nunique()),
        "total_players": int(actions_df["player_id"].nunique()),
        "by_behaviour": by_behaviour,
        "top_20_players_by_count": per_player.head(20).to_dict(orient="records"),
        "top_player_per_behaviour": (
            per_player_behaviour.groupby("action_type", sort=False).head(3).to_dict(orient="records")
        ),
        "spot_checks_5": spot_checks,
    }


def run_detectors(
    wf_path: Path = WINDOW_FEATURES_PATH,
    out_path: Path = ACTIONS_PATH,
    summary_path: Path = DETECTORS_REPORT_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    wf_df = pd.read_parquet(wf_path)
    removed: dict[str, int] = {}
    actions_df = detect_actions(wf_df, removed=removed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    actions_df.to_parquet(out_path, index=False)
    summary = summarize_actions(actions_df, removed)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return actions_df, summary


if __name__ == "__main__":
    _, s = run_detectors()
    print(f"Total detected actions: {s['total_actions']:,} across {s['total_games']:,} games and {s['total_players']:,} players")
    print("\nBy behaviour:")
    print(pd.DataFrame(s["by_behaviour"])[["action_type", "action_name", "n_instances", "n_games", "n_players", "mean_value_15s_pts", "mean_value_60s_pts", "mean_value_obj_pts"]].to_string(index=False))
    print("\nTop 15 players by total instances:")
    print(pd.DataFrame(s["top_20_players_by_count"]).head(15).to_string(index=False))
    print("\n5 Spot-check replay links:")
    print(pd.DataFrame(s["spot_checks_5"]).to_string(index=False))
