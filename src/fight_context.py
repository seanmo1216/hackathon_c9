"""Fight-context filter: marks windows that are fights or fight aftermath (micro, not macro decisions).

Fields used (verified on artifacts/events/2748702.parquet): events `type`=='player-killed-player' with
`t` (s), `x`,`y` (non-null for all kills; killer position), `actor_id` (killer), `target_id` (victim),
`target_team_id` (victim team). Windows: game_id, t_start, t_end, player_id, team_id, x, y, position_unknown.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR

EVENTS_DIR = ARTIFACTS_DIR / "events"
KILL_TYPE = "player-killed-player"
LOOKBACK_S = 20.0  # a fight that ended just before the window still drives the player's behaviour (retreat, regroup)
NEAR_UNITS = 3000.0  # roughly a teamfight radius: a kill this close means the player is in or next to the fight
WIPE_DEATHS = 2  # >=2 own-team deaths = numbers collapse, so the next seconds are aftermath wherever the player is
_KILL_COLS = ["game_id", "t", "x", "y", "actor_id", "target_id", "target_team_id"]


def load_kill_events(series_ids, events_dir: Path = EVENTS_DIR) -> pd.DataFrame:
    """Champion-kill rows only, read lazily from artifacts/events/{series_id}.parquet."""
    frames = []
    for sid in sorted(set(map(str, series_ids))):
        p = events_dir / f"{sid}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p, columns=_KILL_COLS + ["type"], filters=[("type", "==", KILL_TYPE)]))
    if not frames:
        return pd.DataFrame(columns=_KILL_COLS)
    return pd.concat(frames, ignore_index=True)[_KILL_COLS]


def fight_context_mask(windows: pd.DataFrame, events: pd.DataFrame | None = None) -> pd.Series:
    """True where the window is fight context (see module constants). `events` may hold any event types;
    if None, kills are loaded from artifacts/events for the windows' `series_id`s.
    Windows with position_unknown (or NaN x/y) skip the proximity test but still get killer/victim and wipe tests."""
    if events is None:
        events = load_kill_events(windows["series_id"].unique())
    kills = events[events["type"] == KILL_TYPE] if "type" in events.columns else events
    out = np.zeros(len(windows), dtype=bool)
    if len(windows) == 0 or len(kills) == 0:
        return pd.Series(out, index=windows.index)

    gid = windows["game_id"].astype(str).to_numpy()
    t0 = windows["t_start"].to_numpy(float)
    t1 = windows["t_end"].to_numpy(float)
    pid = windows["player_id"].astype(str).to_numpy()
    team = windows["team_id"].astype(str).to_numpy()
    wx = windows["x"].to_numpy(float).copy()
    wy = windows["y"].to_numpy(float).copy()
    if "position_unknown" in windows.columns:
        unk = windows["position_unknown"].to_numpy(bool)
        wx[unk] = np.nan
        wy[unk] = np.nan

    kg = kills.groupby(kills["game_id"].astype(str)).indices
    for g, widx in _group(gid):
        kidx = kg.get(g)
        if kidx is None:
            continue
        k = kills.iloc[kidx]
        kt = k["t"].to_numpy(float)[None, :]
        inwin = (kt >= t0[widx, None] - LOOKBACK_S) & (kt <= t1[widx, None])
        with np.errstate(invalid="ignore"):  # NaN positions compare False
            near = np.hypot(wx[widx, None] - k["x"].to_numpy(float)[None, :],
                            wy[widx, None] - k["y"].to_numpy(float)[None, :]) <= NEAR_UNITS
        own = (k["actor_id"].astype(str).to_numpy()[None, :] == pid[widx, None]) | (
            k["target_id"].astype(str).to_numpy()[None, :] == pid[widx, None])
        wipe = (inwin & (k["target_team_id"].astype(str).to_numpy()[None, :] == team[widx, None])).sum(1) >= WIPE_DEATHS
        out[widx] = (inwin & (near | own)).any(1) | wipe
    return pd.Series(out, index=windows.index)


def _group(keys: np.ndarray):
    """Yield (key, positional indices) per distinct key."""
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    bounds = np.flatnonzero(sk[1:] != sk[:-1]) + 1
    for part in np.split(order, bounds):
        yield keys[part[0]], part
