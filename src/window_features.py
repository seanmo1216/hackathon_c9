"""Task 4.2: Causal per-player window features evaluated at `t_start`.

Reads `artifacts/windows.parquet`, `artifacts/wp_features.parquet`, `artifacts/states_3s/*.parquet`,
and `artifacts/objectives/*.parquet`, and writes `artifacts/window_features.parquet`.
All features for window [t_start, t_end] use only information at or before `t_start`.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.replay import BARON_PIT, DRAGON_PIT, FOUNTAIN_POS, TOWER_POSITIONS
from src.config import ARTIFACTS_DIR
from src.windows import WINDOWS_PATH

WINDOW_FEATURES_PATH = ARTIFACTS_DIR / "window_features.parquet"
WP_FEATURES_PATH = ARTIFACTS_DIR / "wp_features.parquet"

ZONE_CODES: dict[str, int] = {
    "own_base": 0,
    "enemy_base": 1,
    "baron_pit": 2,
    "dragon_pit": 3,
    "top_lane": 4,
    "mid_lane": 5,
    "bot_lane": 6,
    "river": 7,
    "own_jungle": 8,
    "enemy_jungle": 9,
}
PHASE_CODES: dict[str, int] = {
    "early_0_14": 0,
    "mid_14_25": 1,
    "late_25_plus": 2,
}

_BLUE_TOWERS = np.array([v for k, v in TOWER_POSITIONS.items() if k.startswith("blue-")], dtype=float)
_BLUE_TOWER_IDS = [k for k in TOWER_POSITIONS if k.startswith("blue-")]
_RED_TOWERS = np.array([v for k, v in TOWER_POSITIONS.items() if k.startswith("red-")], dtype=float)
_RED_TOWER_IDS = [k for k in TOWER_POSITIONS if k.startswith("red-")]


def classify_map_zones(
    x: np.ndarray,
    y: np.ndarray,
    is_blue: np.ndarray,
    own_base_dist: np.ndarray,
    enemy_base_dist: np.ndarray,
    dist_baron: np.ndarray,
    dist_dragon: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify (x, y) into side-relative Summoner's Rift macro zones."""
    in_enemy_half = np.where(is_blue, (x + y) > 15000.0, (x + y) < 15000.0)
    zone = np.where(in_enemy_half, "enemy_jungle", "own_jungle")

    # River corridor (perpendicular to main diagonal, outside outer lanes)
    in_river = (np.abs((x + y) - 15000.0) <= 1500.0) & (x >= 2400.0) & (x <= 12600.0) & (y >= 2400.0) & (y <= 12600.0)
    zone = np.where(in_river, "river", zone)

    # Lanes
    in_mid = np.abs(x - y) <= 1500.0
    in_top = ((x <= 2500.0) & (y >= 2500.0)) | ((y >= 12500.0) & (x <= 12500.0))
    in_bot = ((y <= 2500.0) & (x >= 2500.0)) | ((x >= 12500.0) & (y <= 12500.0))
    zone = np.where(in_bot, "bot_lane", zone)
    zone = np.where(in_top, "top_lane", zone)
    zone = np.where(in_mid, "mid_lane", zone)

    # Objective pits & bases take precedence
    zone = np.where(dist_dragon <= 1500.0, "dragon_pit", zone)
    zone = np.where(dist_baron <= 1500.0, "baron_pit", zone)
    zone = np.where(enemy_base_dist <= 4200.0, "enemy_base", zone)
    zone = np.where(own_base_dist <= 4200.0, "own_base", zone)

    codes = np.array([ZONE_CODES[z] for z in zone], dtype=np.int16)
    return zone, codes


def _compute_player_history_timers(states_3s: pd.DataFrame) -> pd.DataFrame:
    """Compute causal `time_since_death` and `time_since_recall` for every (game_id, t_seconds, player_id)."""
    df = states_3s[
        ["game_id", "t_seconds", "player_id", "side", "alive", "x_interp", "y_interp"]
    ].sort_values(["game_id", "player_id", "t_seconds"], kind="stable").copy()

    t = df["t_seconds"].to_numpy(dtype=float)
    alive = df["alive"].to_numpy(dtype=bool)
    is_blue = (df["side"] == "blue").to_numpy()
    x = df["x_interp"].to_numpy(dtype=float)
    y = df["y_interp"].to_numpy(dtype=float)

    fx = np.where(is_blue, FOUNTAIN_POS["blue"][0], FOUNTAIN_POS["red"][0])
    fy = np.where(is_blue, FOUNTAIN_POS["blue"][1], FOUNTAIN_POS["red"][1])
    in_fountain = alive & (np.hypot(x - fx, y - fy) <= 1350.0)
    is_dead = ~alive

    # Group boundaries per (game_id, player_id)
    gkey = df["game_id"].astype(str) + "|" + df["player_id"].astype(str)
    g_arr = gkey.to_numpy()
    n = len(df)
    time_since_death = np.zeros(n, dtype=float)
    time_since_recall = np.zeros(n, dtype=float)

    last_dead_t = 0.0
    last_fountain_t = 0.0
    prev_g = ""
    for i in range(n):
        g = g_arr[i]
        ti = t[i]
        if g != prev_g:
            prev_g = g
            last_dead_t = 0.0
            last_fountain_t = ti
        if is_dead[i]:
            last_dead_t = ti
        if in_fountain[i]:
            last_fountain_t = ti
        time_since_death[i] = max(0.0, ti - last_dead_t)
        time_since_recall[i] = max(0.0, ti - last_fountain_t)

    df["time_since_death"] = time_since_death
    df["time_since_recall"] = time_since_recall
    df["time_since_recall_or_death"] = np.minimum(time_since_death, time_since_recall)
    return df[["game_id", "t_seconds", "player_id", "time_since_death", "time_since_recall", "time_since_recall_or_death"]]


def _tower_distances_at_t(
    game_df: pd.DataFrame,
    objectives_game: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal distance to nearest standing own tower and enemy tower at each row's `t_start`."""
    destroy_t: dict[str, float] = {}
    if objectives_game is not None and not objectives_game.empty:
        tw = objectives_game[
            (objectives_game["objective_family"] == "tower") & (objectives_game["action"] == "destroy")
        ]
        for r in tw.itertuples(index=False):
            tid = str(r.objective_id)
            ts = float(r.t_seconds)
            if tid not in destroy_t or ts < destroy_t[tid]:
                destroy_t[tid] = ts

    blue_d = np.array([destroy_t.get(tid, np.inf) for tid in _BLUE_TOWER_IDS], dtype=float)
    red_d = np.array([destroy_t.get(tid, np.inf) for tid in _RED_TOWER_IDS], dtype=float)

    t = game_df["t_start"].to_numpy(dtype=float)[:, None]
    x = game_df["x"].to_numpy(dtype=float)[:, None]
    y = game_df["y"].to_numpy(dtype=float)[:, None]
    is_blue = (game_df["side"] == "blue").to_numpy()

    # Distances to all 11 Blue towers and 11 Red towers: shape (N, 11)
    dist_blue = np.hypot(x - _BLUE_TOWERS[:, 0][None, :], y - _BLUE_TOWERS[:, 1][None, :])
    dist_red = np.hypot(x - _RED_TOWERS[:, 0][None, :], y - _RED_TOWERS[:, 1][None, :])

    # Mask towers destroyed at or before t_start (strictly > t_start means standing at t_start)
    blue_alive = t < blue_d[None, :]
    red_alive = t < red_d[None, :]

    dist_blue_masked = np.where(blue_alive, dist_blue, np.inf)
    dist_red_masked = np.where(red_alive, dist_red, np.inf)

    min_blue = np.min(dist_blue_masked, axis=1)
    min_red = np.min(dist_red_masked, axis=1)

    # Fallback to fountain if all 11 towers of a side are destroyed
    fb_blue = np.hypot(x[:, 0] - FOUNTAIN_POS["blue"][0], y[:, 0] - FOUNTAIN_POS["blue"][1])
    fb_red = np.hypot(x[:, 0] - FOUNTAIN_POS["red"][0], y[:, 0] - FOUNTAIN_POS["red"][1])
    min_blue = np.where(np.isfinite(min_blue), min_blue, fb_blue)
    min_red = np.where(np.isfinite(min_red), min_red, fb_red)

    own_tower_dist = np.where(is_blue, min_blue, min_red)
    enemy_tower_dist = np.where(is_blue, min_red, min_blue)
    return own_tower_dist, enemy_tower_dist


def _spatial_team_metrics(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute pairwise ally/enemy distances and team spread per (game_id, t_start) snapshot."""
    n = len(df)
    dist_nearest_ally = np.zeros(n, dtype=float)
    dist_nearest_enemy = np.zeros(n, dtype=float)
    allies_within_2500 = np.zeros(n, dtype=float)
    enemies_within_2500 = np.zeros(n, dtype=float)
    team_spread = np.zeros(n, dtype=float)
    dist_to_team_centroid = np.zeros(n, dtype=float)

    x_all = df["x"].to_numpy(dtype=float)
    y_all = df["y"].to_numpy(dtype=float)
    alive_all = df["alive"].to_numpy(dtype=bool)
    blue_all = (df["side"] == "blue").to_numpy()
    own_fb = df["own_base_dist"].to_numpy(dtype=float)
    enemy_fb = df["enemy_base_dist"].to_numpy(dtype=float)

    # Since df is sorted by (game_id, t_start), each group of 10 rows is one timestamp
    # Use groupby indices for robustness even if a timestamp has != 10 rows
    for _, idx in df.groupby(["game_id", "t_start"], sort=False).indices.items():
        ix = np.asarray(idx, dtype=int)
        m = len(ix)
        xs = x_all[ix]
        ys = y_all[ix]
        alv = alive_all[ix]
        bl = blue_all[ix]

        dx = xs[:, None] - xs[None, :]
        dy = ys[:, None] - ys[None, :]
        dmat = np.hypot(dx, dy)

        same_side = bl[:, None] == bl[None, :]
        not_self = ~np.eye(m, dtype=bool)
        target_alive = alv[None, :]

        ally_mask = same_side & not_self & target_alive
        enemy_mask = (~same_side) & target_alive

        ally_d = np.where(ally_mask, dmat, np.inf)
        enemy_d = np.where(enemy_mask, dmat, np.inf)

        min_ally = np.min(ally_d, axis=1)
        min_enemy = np.min(enemy_d, axis=1)

        dist_nearest_ally[ix] = np.where(np.isfinite(min_ally), min_ally, own_fb[ix])
        dist_nearest_enemy[ix] = np.where(np.isfinite(min_enemy), min_enemy, enemy_fb[ix])
        allies_within_2500[ix] = np.sum(ally_d <= 2500.0, axis=1)
        enemies_within_2500[ix] = np.sum(enemy_d <= 2500.0, axis=1)

        # Team spread (RMS distance of alive players on that side to their centroid)
        for side_val in (True, False):
            s_local = np.where(bl == side_val)[0]
            if len(s_local) == 0:
                continue
            s_alive = s_local[alv[s_local]]
            if len(s_alive) >= 2:
                cx = float(np.mean(xs[s_alive]))
                cy = float(np.mean(ys[s_alive]))
                d_cent = np.hypot(xs[s_local] - cx, ys[s_local] - cy)
                spread = float(np.mean(np.hypot(xs[s_alive] - cx, ys[s_alive] - cy)))
                team_spread[ix[s_local]] = spread
                dist_to_team_centroid[ix[s_local]] = d_cent
            else:
                team_spread[ix[s_local]] = 0.0
                dist_to_team_centroid[ix[s_local]] = 0.0

    return {
        "dist_nearest_ally": dist_nearest_ally,
        "dist_nearest_enemy": dist_nearest_enemy,
        "allies_within_2500": allies_within_2500,
        "enemies_within_2500": enemies_within_2500,
        "local_numbers_diff": allies_within_2500 - enemies_within_2500,
        "team_spread": team_spread,
        "dist_to_team_centroid": dist_to_team_centroid,
    }


def build_series_window_features(
    windows_series: pd.DataFrame,
    states_3s: pd.DataFrame,
    objectives: pd.DataFrame,
    wp_series: pd.DataFrame,
) -> pd.DataFrame:
    """Build all Task 4.2 window features for one series."""
    if windows_series.empty or states_3s.empty:
        return pd.DataFrame()

    hist_timers = _compute_player_history_timers(states_3s)
    if "out_of_bounds" not in states_3s.columns:
        xi = states_3s["x_interp"].to_numpy(dtype=float)
        yi = states_3s["y_interp"].to_numpy(dtype=float)
        states_3s = states_3s.assign(
            out_of_bounds=~((xi >= 300.0) & (xi <= 16000.0) & (yi >= 200.0) & (yi <= 16000.0))
        )
    st_cols = [
        "game_id", "t_seconds", "player_id",
        "x_interp", "y_interp", "position_unknown", "out_of_bounds",
        "alive", "hp", "max_hp", "hp_pct", "armor",
        "gold", "net_worth", "xp", "level",
        "q_ready", "w_ready", "e_ready", "r_ready", "ult_ready",
        "kills", "deaths", "assists", "respawn_clock",
    ]
    st_sub = states_3s[st_cols].merge(
        hist_timers, on=["game_id", "t_seconds", "player_id"], how="left"
    ).rename(columns={"t_seconds": "t_start"})

    df = windows_series.merge(st_sub, on=["game_id", "t_start", "player_id"], how="inner")
    if df.empty:
        return pd.DataFrame()

    wp_cols = [
        "game_id", "t_seconds", "patch", "patch_num",
        "gold_diff", "gold_diff_ratio", "xp_diff", "kills_diff",
        "towers_diff", "dragons_diff", "inhibitors_diff",
        "blue_ults_ready", "red_ults_ready",
        "blue_alive", "red_alive",
        "blue_baron_active", "red_baron_active",
        "blue_elder_active", "red_elder_active",
        "next_dragon_timer", "next_baron_timer",
    ]
    wp_sub = wp_series[wp_cols].drop_duplicates(["game_id", "t_seconds"]).rename(
        columns={"t_seconds": "t_start"}
    )
    df = df.merge(wp_sub, on=["game_id", "t_start"], how="inner")
    df = df.sort_values(["game_id", "t_start", "side", "role", "player_id"], kind="stable").reset_index(drop=True)

    is_blue = (df["side"] == "blue").to_numpy()
    sign = np.where(is_blue, 1.0, -1.0)

    x = df["x_interp"].to_numpy(dtype=float)
    y = df["y_interp"].to_numpy(dtype=float)
    df["x"] = x
    df["y"] = y
    df["hp_pct"] = np.clip(df["hp_pct"].to_numpy(dtype=float), 0.0, 1.0)
    df["unspent_gold"] = df["gold"].to_numpy(dtype=float)

    own_fx = np.where(is_blue, FOUNTAIN_POS["blue"][0], FOUNTAIN_POS["red"][0])
    own_fy = np.where(is_blue, FOUNTAIN_POS["blue"][1], FOUNTAIN_POS["red"][1])
    enemy_fx = np.where(is_blue, FOUNTAIN_POS["red"][0], FOUNTAIN_POS["blue"][0])
    enemy_fy = np.where(is_blue, FOUNTAIN_POS["red"][1], FOUNTAIN_POS["blue"][1])

    own_base_dist = np.hypot(x - own_fx, y - own_fy)
    enemy_base_dist = np.hypot(x - enemy_fx, y - enemy_fy)
    depth_ratio = own_base_dist / np.maximum(1.0, own_base_dist + enemy_base_dist)

    dist_dragon = np.hypot(x - DRAGON_PIT[0], y - DRAGON_PIT[1])
    dist_baron = np.hypot(x - BARON_PIT[0], y - BARON_PIT[1])
    dist_nearest_obj = np.minimum(dist_dragon, dist_baron)

    zone_str, zone_code = classify_map_zones(
        x, y, is_blue, own_base_dist, enemy_base_dist, dist_baron, dist_dragon
    )
    df["map_zone"] = zone_str
    df["map_zone_id"] = zone_code
    df["own_base_dist"] = own_base_dist
    df["enemy_base_dist"] = enemy_base_dist
    df["depth_from_own_base"] = depth_ratio
    df["in_enemy_territory"] = (depth_ratio > 0.5).astype(int)
    df["dist_dragon_pit"] = dist_dragon
    df["dist_baron_pit"] = dist_baron
    df["dist_nearest_objective"] = dist_nearest_obj

    # Tower distances per game
    own_tw = np.zeros(len(df), dtype=float)
    enemy_tw = np.zeros(len(df), dtype=float)
    obj_by_game = {k: v for k, v in objectives.groupby("game_id")} if not objectives.empty else {}
    for gid, g_idx in df.groupby("game_id", sort=False).indices.items():
        ix = np.asarray(g_idx, dtype=int)
        ot, et = _tower_distances_at_t(df.iloc[ix], obj_by_game.get(gid, pd.DataFrame()))
        own_tw[ix] = ot
        enemy_tw[ix] = et
    df["dist_nearest_own_tower"] = own_tw
    df["dist_nearest_enemy_tower"] = enemy_tw

    # Spatial ally/enemy metrics
    spatial = _spatial_team_metrics(df)
    for k, v in spatial.items():
        df[k] = v

    # Count alive players within 3,000 units of the Baron pit per side
    in_baron_3000 = df["alive"].to_numpy(dtype=bool) & (df["dist_baron_pit"].to_numpy(dtype=float) <= 3000.0)
    blue_b3000 = pd.Series(is_blue & in_baron_3000, index=df.index).groupby([df["game_id"], df["t_start"]], sort=False).transform("sum").to_numpy(dtype=float)
    red_b3000 = pd.Series((~is_blue) & in_baron_3000, index=df.index).groupby([df["game_id"], df["t_start"]], sort=False).transform("sum").to_numpy(dtype=float)
    df["allies_near_baron_3000"] = np.where(is_blue, blue_b3000, red_b3000)
    df["enemies_near_baron_3000"] = np.where(is_blue, red_b3000, blue_b3000)

    # Objective timers & team context oriented to the player's side
    df["time_to_next_objective"] = np.minimum(
        df["next_dragon_timer"].to_numpy(dtype=float),
        df["next_baron_timer"].to_numpy(dtype=float),
    )
    df["own_ults_ready"] = np.where(is_blue, df["blue_ults_ready"], df["red_ults_ready"]).astype(float)
    df["enemy_ults_ready"] = np.where(is_blue, df["red_ults_ready"], df["blue_ults_ready"]).astype(float)
    df["ults_ready_diff"] = df["own_ults_ready"] - df["enemy_ults_ready"]

    df["own_alive_count"] = np.where(is_blue, df["blue_alive"], df["red_alive"]).astype(float)
    df["enemy_alive_count"] = np.where(is_blue, df["red_alive"], df["blue_alive"]).astype(float)
    df["team_alive_diff"] = df["own_alive_count"] - df["enemy_alive_count"]

    df["team_gold_diff"] = df["gold_diff"].to_numpy(dtype=float) * sign
    df["team_gold_diff_ratio"] = df["gold_diff_ratio"].to_numpy(dtype=float) * sign
    df["team_xp_diff"] = df["xp_diff"].to_numpy(dtype=float) * sign
    df["team_kills_diff"] = df["kills_diff"].to_numpy(dtype=float) * sign
    df["team_towers_diff"] = df["towers_diff"].to_numpy(dtype=float) * sign
    df["team_dragons_diff"] = df["dragons_diff"].to_numpy(dtype=float) * sign
    df["team_inhibitors_diff"] = df["inhibitors_diff"].to_numpy(dtype=float) * sign
    df["own_baron_active"] = np.where(is_blue, df["blue_baron_active"], df["red_baron_active"]).astype(float)
    df["enemy_baron_active"] = np.where(is_blue, df["red_baron_active"], df["blue_baron_active"]).astype(float)
    df["own_elder_active"] = np.where(is_blue, df["blue_elder_active"], df["red_elder_active"]).astype(float)
    df["enemy_elder_active"] = np.where(is_blue, df["red_elder_active"], df["blue_elder_active"]).astype(float)

    t_sec = df["t_start"].to_numpy(dtype=float)
    df["game_time"] = t_sec
    df["game_phase"] = np.where(
        t_sec < 840.0, "early_0_14", np.where(t_sec < 1500.0, "mid_14_25", "late_25_plus")
    )
    df["game_phase_id"] = np.where(t_sec < 840.0, 0, np.where(t_sec < 1500.0, 1, 2)).astype(np.int16)

    drop_raw = [
        "gold_diff", "gold_diff_ratio", "xp_diff", "kills_diff", "towers_diff",
        "dragons_diff", "inhibitors_diff", "blue_ults_ready", "red_ults_ready",
        "blue_alive", "red_alive", "blue_baron_active", "red_baron_active",
        "blue_elder_active", "red_elder_active", "x_interp", "y_interp",
    ]
    df = df.drop(columns=[c for c in drop_raw if c in df.columns])
    return df


def _worker_series_features(args: tuple[str, str, pd.DataFrame, pd.DataFrame]) -> pd.DataFrame:
    sid, art_str, win_s, wp_s = args
    art = Path(art_str)
    st_path = art / "states_3s" / f"{sid}.parquet"
    obj_path = art / "objectives" / f"{sid}.parquet"
    if not st_path.exists():
        return pd.DataFrame()
    states_3s = pd.read_parquet(st_path)
    objectives = pd.read_parquet(obj_path) if obj_path.exists() else pd.DataFrame()
    return build_series_window_features(win_s, states_3s, objectives, wp_s)


def run_all(
    series_ids: list[str] | None = None,
    artifacts_dir: Path | None = None,
    windows_path: Path | None = None,
    wp_features_path: Path | None = None,
    out_path: Path | None = None,
    workers: int = 8,
) -> pd.DataFrame:
    art = Path(artifacts_dir) if artifacts_dir else ARTIFACTS_DIR
    w_file = Path(windows_path) if windows_path else WINDOWS_PATH
    wp_file = Path(wp_features_path) if wp_features_path else WP_FEATURES_PATH

    win_df = pd.read_parquet(w_file)
    wp_df = pd.read_parquet(wp_file)
    win_df["series_id"] = win_df["series_id"].astype(str)
    wp_df["series_id"] = wp_df["series_id"].astype(str)

    if series_ids is not None:
        s_set = {str(s) for s in series_ids}
        win_df = win_df[win_df["series_id"].isin(s_set)].reset_index(drop=True)
        wp_df = wp_df[wp_df["series_id"].isin(s_set)].reset_index(drop=True)

    win_by_s = {str(sid): g for sid, g in win_df.groupby("series_id", sort=True)}
    wp_by_s = {str(sid): g for sid, g in wp_df.groupby("series_id", sort=True)}
    tasks = [
        (sid, str(art), win_by_s[sid], wp_by_s[sid])
        for sid in sorted(win_by_s)
        if sid in wp_by_s
    ]

    if len(tasks) <= 4 or workers <= 1:
        parts = [_worker_series_features(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_worker_series_features, tasks, chunksize=8))

    out_df = pd.concat([p for p in parts if not p.empty], ignore_index=True)

    if series_ids is None:
        target = Path(out_path) if out_path else WINDOW_FEATURES_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_parquet(target, index=False)
    elif out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        out_df.to_parquet(out_path, index=False)

    return out_df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", nargs="*", help="Optional series IDs for small subset run")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    df = run_all(series_ids=args.series, workers=args.workers)
    print(
        json.dumps(
            {
                "n_rows": len(df),
                "n_games": int(df["game_id"].nunique()),
                "n_cols": int(df.shape[1]),
                "zone_counts": df["map_zone"].value_counts().to_dict(),
                "phase_counts": df["game_phase"].value_counts().to_dict(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
