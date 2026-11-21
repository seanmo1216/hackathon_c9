"""Task 3.1: team-state win-probability features on the 3 s grid (Blue perspective).

Every feature at `t_seconds` T uses only states/objective events with timestamp <= T.
Counts use `searchsorted(..., side="right")` on event times, so nothing after T is read.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR
from src.io import _resolve_data_dir

DRAGON_TYPES = {
    "oceanDrake": "ocean_drake", "infernalDrake": "infernal_drake", "mountainDrake": "mountain_drake",
    "cloudDrake": "cloud_drake", "hextechDrake": "hextech_drake", "chemtechDrake": "chemtech_drake",
}
BARON_BUFF_S = 180.0
ELDER_BUFF_S = 150.0
DRAGON_PIT = (9866.0, 4414.0)
BARON_PIT = (5007.0, 10471.0)
PIT_NEAR_RADIUS = 2500.0
OBJ_FAR_RADIUS = 5000.0
OBJ_SPAWN_WINDOW_S = 60.0
SIDES = ("blue", "red")
STATE_AGGS = {
    "net_worth": "sum", "gold": "sum", "xp": "sum", "level_sum": "sum", "level_max": "max", "kills": "sum",
    "alive": "sum", "hp_pct_sum": "sum", "respawn_sum": "sum", "respawn_max": "max", "ults_ready": "sum",
    "near_baron_raw": "sum", "near_dragon_raw": "sum",
    "dead_or_far_baron_raw": "sum", "dead_or_far_dragon_raw": "sum",
    "centroid_dist_mean": "mean", "centroid_dist_max": "max",
}


def load_game_meta(data_dir: Path | None = None) -> pd.DataFrame:
    """One row per LoL game: series_id, patch, blue/red team ids, blue_won (from meta/games.csv)."""
    g = pd.read_csv(_resolve_data_dir(data_dir) / "meta" / "games.csv", dtype=str)
    g = g[g["title"] == "lol"]
    t1_blue = g["team1_side"] == "blue"
    out = pd.DataFrame({
        "game_id": g["game_id"], "series_id": g["series_id"], "patch": g["patch"],
        "blue_team_id": np.where(t1_blue, g["team1_id"], g["team2_id"]),
        "red_team_id": np.where(t1_blue, g["team2_id"], g["team1_id"]),
        "winner_team_id": g["winner_team_id"],
    })
    out["blue_won"] = (out["winner_team_id"] == out["blue_team_id"]).astype(int)
    return out.drop(columns="winner_team_id").set_index("game_id")


def parse_patch_num(patch: str) -> float:
    major, _, minor = str(patch).partition(".")
    return float(int(major) + int(minor or 0) / 100.0)


def _cnt(times: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Number of events with time <= grid value (times sorted)."""
    return np.searchsorted(times, grid, side="right").astype(float)


def _state_features(states: pd.DataFrame, grid: np.ndarray) -> dict[str, np.ndarray]:
    t_sec = states["t_seconds"].to_numpy()
    side_arr = states["side"].to_numpy()
    alive_bool = states["alive"].astype(bool).to_numpy()
    alive_f = alive_bool.astype(float)
    if "x_interp" in states.columns and "y_interp" in states.columns:
        px = states["x_interp"].astype(float).fillna(0.0).to_numpy()
        py = states["y_interp"].astype(float).fillna(0.0).to_numpy()
    elif "x" in states.columns and "y" in states.columns:
        px = states["x"].astype(float).fillna(0.0).to_numpy()
        py = states["y"].astype(float).fillna(0.0).to_numpy()
    else:
        px = np.zeros(len(states), dtype=float)
        py = np.zeros(len(states), dtype=float)

    n_grid = len(grid)
    t_idx = np.searchsorted(grid, t_sec)
    s_idx = (side_arr == "red").astype(int)
    grp = t_idx * 2 + s_idx
    alive_cnt = np.bincount(grp, weights=alive_f, minlength=2 * n_grid)
    cx = np.bincount(grp, weights=px * alive_f, minlength=2 * n_grid) / np.maximum(1.0, alive_cnt)
    cy = np.bincount(grp, weights=py * alive_f, minlength=2 * n_grid) / np.maximum(1.0, alive_cnt)
    d_cent = np.where(
        alive_bool,
        np.where(alive_cnt[grp] >= 2.0, np.hypot(px - cx[grp], py - cy[grp]), 0.0),
        np.nan,
    )
    dist_baron = np.hypot(px - BARON_PIT[0], py - BARON_PIT[1])
    dist_dragon = np.hypot(px - DRAGON_PIT[0], py - DRAGON_PIT[1])

    s = pd.DataFrame({
        "t_seconds": t_sec, "side": side_arr,
        "net_worth": states["net_worth"].astype(float).to_numpy(), "gold": states["gold"].astype(float).to_numpy(),
        "xp": states["xp"].astype(float).to_numpy(), "level_sum": states["level"].astype(float).to_numpy(),
        "level_max": states["level"].astype(float).to_numpy(), "kills": states["kills"].astype(float).to_numpy(),
        "alive": alive_f, "hp_pct_sum": states["hp_pct"].astype(float).to_numpy(),
        "respawn_sum": states["respawn_clock"].astype(float).fillna(0.0).to_numpy(),
        "respawn_max": states["respawn_clock"].astype(float).fillna(0.0).to_numpy(),
        "ults_ready": states["ult_ready"].astype(float).to_numpy(),
        "near_baron_raw": (alive_bool & (dist_baron <= PIT_NEAR_RADIUS)).astype(float),
        "near_dragon_raw": (alive_bool & (dist_dragon <= PIT_NEAR_RADIUS)).astype(float),
        "dead_or_far_baron_raw": ((~alive_bool) | (dist_baron > OBJ_FAR_RADIUS)).astype(float),
        "dead_or_far_dragon_raw": ((~alive_bool) | (dist_dragon > OBJ_FAR_RADIUS)).astype(float),
        "centroid_dist_mean": d_cent,
        "centroid_dist_max": np.where(np.isnan(d_cent), 0.0, d_cent),
    })
    agg = s.groupby(["t_seconds", "side"], sort=True).agg(STATE_AGGS)
    out: dict[str, np.ndarray] = {}
    for side in SIDES:
        a = agg.xs(side, level="side").reindex(grid)
        for col in STATE_AGGS:
            out[f"{side}_{col}"] = a[col].fillna(0.0).to_numpy()
    return out


def _timer(times: np.ndarray, is_kill: np.ndarray, grid: np.ndarray, initial: float,
           cooldown: np.ndarray | float) -> np.ndarray:
    """Time until next spawn, from the last event at or before each grid time."""
    idx = np.searchsorted(times, grid, side="right") - 1
    out = np.maximum(0.0, initial - grid)
    has = idx >= 0
    if len(times):
        i = np.clip(idx, 0, None)
        kill = is_kill[i] & has
        cd = np.broadcast_to(np.asarray(cooldown, dtype=float), times.shape)[i]
        after_kill = np.maximum(0.0, times[i] + cd - grid)
        out = np.where(has, np.where(kill, after_kill, 0.0), out)
    return out


def _sorted_events(o: pd.DataFrame, families: tuple[str, ...], actions: tuple[str, ...]) -> pd.DataFrame:
    e = o[o["objective_family"].isin(families) & o["action"].isin(actions)]
    return e.sort_values("t_seconds", kind="stable")


def build_game_features(states: pd.DataFrame, objectives: pd.DataFrame, meta: pd.Series) -> pd.DataFrame:
    """Blue-perspective features for one game. `meta` has blue_team_id, red_team_id, patch, blue_won, series_id."""
    grid = np.sort(states["t_seconds"].unique()).astype(float)
    n = len(grid)
    f: dict[str, np.ndarray] = {}
    gid = states["game_id"].iloc[0]

    o = objectives.copy()
    o["t_seconds"] = pd.to_numeric(o["t_seconds"], errors="coerce")
    o = o.dropna(subset=["t_seconds"])
    team = o["team_id"].astype(object)
    o["side"] = np.where(team == meta["blue_team_id"], "blue", np.where(team == meta["red_team_id"], "red", ""))
    oid_side = o["objective_id"].astype(str).str.split("-").str[0]

    st = _state_features(states, grid)
    f.update(st)
    f["gold_diff"] = st["blue_net_worth"] - st["red_net_worth"]
    f["unspent_gold_diff"] = st["blue_gold"] - st["red_gold"]
    f["gold_diff_ratio"] = f["gold_diff"] / np.maximum(1.0, st["blue_net_worth"] + st["red_net_worth"])
    f["xp_diff"] = st["blue_xp"] - st["red_xp"]
    f["level_diff"] = st["blue_level_sum"] - st["red_level_sum"]
    f["max_level_diff"] = st["blue_level_max"] - st["red_level_max"]
    f["kills_diff"] = st["blue_kills"] - st["red_kills"]
    f["alive_diff"] = st["blue_alive"] - st["red_alive"]
    f["hp_pct_sum_diff"] = st["blue_hp_pct_sum"] - st["red_hp_pct_sum"]
    f["respawn_timer_diff"] = st["red_respawn_sum"] - st["blue_respawn_sum"]
    f["ults_ready_diff"] = st["blue_ults_ready"] - st["red_ults_ready"]
    f = {("blue_respawn_timer_sum" if k == "blue_respawn_sum" else "red_respawn_timer_sum" if k == "red_respawn_sum"
          else "blue_max_respawn" if k == "blue_respawn_max" else "red_max_respawn" if k == "red_respawn_max" else k): v
         for k, v in f.items()}

    def side_counts(family: str, action: str, name: str, mask: pd.Series | None = None) -> None:
        sel = (o["objective_family"] == family) & (o["action"] == action)
        if mask is not None:
            sel &= mask
        for side in SIDES:
            times = np.sort(o.loc[sel & (o["side"] == side), "t_seconds"].to_numpy(dtype=float))
            f[f"{side}_{name}"] = _cnt(times, grid)
        f[f"{name}_diff"] = f[f"blue_{name}"] - f[f"red_{name}"]

    side_counts("tower", "destroy", "towers")
    f["towers_diff"] = f["blue_towers"] - f["red_towers"]
    side_counts("plate", "destroy", "plates")
    side_counts("dragon", "kill", "dragons")
    for oid, name in DRAGON_TYPES.items():
        sel = (o["objective_family"] == "dragon") & (o["action"] == "kill") & (o["objective_id"] == oid)
        for side in SIDES:
            times = np.sort(o.loc[sel & (o["side"] == side), "t_seconds"].to_numpy(dtype=float))
            f[f"{side}_{name}"] = _cnt(times, grid)
        f[f"{name}_diff"] = f[f"blue_{name}"] - f[f"red_{name}"]
    side_counts("grub", "kill", "grubs")
    side_counts("herald", "kill", "heralds")
    side_counts("atakhan", "kill", "atakhan")

    # inhibitors: enemy inhibitors currently down (destroy by side - respawn of the other side's inhibitor)
    inh = o["objective_family"] == "inhibitor"
    for side, other in (("blue", "red"), ("red", "blue")):
        d = np.sort(o.loc[inh & (o["action"] == "destroy") & (o["side"] == side), "t_seconds"].to_numpy(dtype=float))
        r = np.sort(o.loc[inh & (o["action"] == "respawn") & (oid_side == other), "t_seconds"].to_numpy(dtype=float))
        f[f"{side}_inhibitors"] = _cnt(d, grid) - _cnt(r, grid)
        f[f"{side}_inhibitors_destroyed_total"] = _cnt(d, grid)
    f["inhibitors_diff"] = f["blue_inhibitors"] - f["red_inhibitors"]
    f["total_inhibitors_diff"] = f["blue_inhibitors_destroyed_total"] - f["red_inhibitors_destroyed_total"]

    # soul: first team to 4 elemental drakes keeps it
    t4 = {}
    for side in SIDES:
        times = np.sort(o.loc[(o["objective_family"] == "dragon") & (o["action"] == "kill") & (o["side"] == side),
                              "t_seconds"].to_numpy(dtype=float))
        t4[side] = times[3] if len(times) >= 4 else np.inf
    owner = "blue" if t4["blue"] < t4["red"] else "red" if t4["red"] < t4["blue"] else None
    for side in SIDES:
        f[f"{side}_soul"] = ((owner == side) & (grid >= t4[side])).astype(float)
    f["soul_diff"] = f["blue_soul"] - f["red_soul"]
    soul_time = min(t4.values())

    # buffs
    for fam, dur, name in (("baron", BARON_BUFF_S, "baron"), ("elder_dragon", ELDER_BUFF_S, "elder")):
        rem = {}
        for side in SIDES:
            times = np.sort(o.loc[(o["objective_family"] == fam) & (o["action"] == "kill") & (o["side"] == side),
                                  "t_seconds"].to_numpy(dtype=float))
            idx = np.searchsorted(times, grid, side="right") - 1
            last = times[np.clip(idx, 0, None)] if len(times) else np.zeros(n)
            r = np.where(idx >= 0, last + dur - grid, -1.0) if len(times) else np.full(n, -1.0)
            f[f"{side}_{name}_active"] = (r >= 0).astype(float)
            rem[side] = np.maximum(0.0, r)
        f[f"{name}_active_diff"] = f[f"blue_{name}_active"] - f[f"red_{name}_active"]
        f[f"{name}_buff_remaining_diff"] = rem["blue"] - rem["red"]

    # objective spawn timers (last event at or before t only)
    e = _sorted_events(o, ("dragon", "elder_dragon"), ("spawn", "kill"))
    times = e["t_seconds"].to_numpy(dtype=float)
    kill = (e["action"] == "kill").to_numpy()
    cd = np.where(times >= soul_time, 360.0, 300.0)
    f["next_dragon_timer"] = _timer(times, kill, grid, 300.0, cd)
    e = _sorted_events(o, ("baron",), ("spawn", "kill"))
    f["next_baron_timer"] = _timer(e["t_seconds"].to_numpy(dtype=float), (e["action"] == "kill").to_numpy(), grid,
                                   1500.0, 360.0)

    # causal positional features (Step E.1): active when objective is alive or spawns within 60 s
    baron_window = (f["next_baron_timer"] <= OBJ_SPAWN_WINDOW_S).astype(float)
    dragon_window = (f["next_dragon_timer"] <= OBJ_SPAWN_WINDOW_S).astype(float)
    for side in SIDES:
        f[f"{side}_players_near_baron"] = f.pop(f"{side}_near_baron_raw") * baron_window
        f[f"{side}_players_near_dragon"] = f.pop(f"{side}_near_dragon_raw") * dragon_window
        f[f"{side}_dead_or_far_baron"] = f.pop(f"{side}_dead_or_far_baron_raw") * baron_window
        f[f"{side}_dead_or_far_dragon"] = f.pop(f"{side}_dead_or_far_dragon_raw") * dragon_window
    f["baron_numbers_diff"] = f["blue_players_near_baron"] - f["red_players_near_baron"]
    f["dragon_numbers_diff"] = f["blue_players_near_dragon"] - f["red_players_near_dragon"]
    f["dead_or_far_baron_diff"] = f["blue_dead_or_far_baron"] - f["red_dead_or_far_baron"]
    f["dead_or_far_dragon_diff"] = f["blue_dead_or_far_dragon"] - f["red_dead_or_far_dragon"]
    f["centroid_dist_mean_diff"] = f["blue_centroid_dist_mean"] - f["red_centroid_dist_mean"]
    f["centroid_dist_max_diff"] = f["blue_centroid_dist_max"] - f["red_centroid_dist_max"]

    out = pd.DataFrame(f)
    out.insert(0, "game_id", gid)
    out.insert(1, "t_seconds", grid.astype(int))
    out.insert(2, "game_time", grid)
    out["blue_side"] = 1
    out["patch"] = meta["patch"]
    out["patch_num"] = parse_patch_num(meta["patch"])
    out["series_id"] = meta["series_id"]
    out["blue_team_id"] = meta["blue_team_id"]
    out["red_team_id"] = meta["red_team_id"]
    out["blue_won"] = int(meta["blue_won"])
    return out


def build_wp_features(states_3s: pd.DataFrame, objectives: pd.DataFrame, game_meta: pd.DataFrame) -> pd.DataFrame:
    parts = []
    obj_by_game = {k: v for k, v in objectives.groupby("game_id")}
    empty = objectives.iloc[0:0]
    for gid, s in states_3s.groupby("game_id", sort=False):
        if gid not in game_meta.index:
            continue
        parts.append(build_game_features(s, obj_by_game.get(gid, empty), game_meta.loc[gid]))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def expand_team_perspective(wp_df: pd.DataFrame) -> pd.DataFrame:
    """Blue-perspective rows -> both perspectives (adds a Red-perspective copy; `blue_side` marks the focal team).

    In the Red copy the focal team's columns keep the `blue_` prefix: blue_/red_ columns are swapped,
    `*_diff` features are negated and the target is flipped.
    """
    r = wp_df.copy()
    cols = list(wp_df.columns)
    for c in cols:
        if c.startswith("blue_") and "red_" + c[5:] in wp_df.columns:
            r[c] = wp_df["red_" + c[5:]]
            r["red_" + c[5:]] = wp_df[c]
        if c.endswith("_diff") or c == "gold_diff_ratio":
            r[c] = -wp_df[c]
    r["blue_won"] = 1 - wp_df["blue_won"]
    r["blue_side"] = 0
    return pd.concat([wp_df, r], ignore_index=True)


def _process_series(args: tuple[str, str]) -> pd.DataFrame:
    series_id, artifacts = args
    art = Path(artifacts)
    s = pd.read_parquet(art / "states_3s" / f"{series_id}.parquet")
    o = pd.read_parquet(art / "objectives" / f"{series_id}.parquet")
    return build_wp_features(s, o, load_game_meta())


def run_all(artifacts_dir: Path | None = None, workers: int = 6) -> Path:
    art = Path(artifacts_dir) if artifacts_dir else ARTIFACTS_DIR
    ids = sorted(p.stem for p in (art / "states_3s").glob("*.parquet"))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_process_series, [(i, str(art)) for i in ids], chunksize=4))
    df = pd.concat(parts, ignore_index=True)
    out = art / "wp_features.parquet"
    df.to_parquet(out, index=False)
    print(f"wrote {out}: {len(df)} rows, {df['game_id'].nunique()} games, {df.shape[1]} cols")
    return out


if __name__ == "__main__":
    run_all(workers=int(sys.argv[1]) if len(sys.argv) > 1 else 6)
