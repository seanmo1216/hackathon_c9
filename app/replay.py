"""Streamlit replay viewer (Tasks 2.1 + 2.2).

Run: streamlit run app/replay.py
Deep link: ?game_id=<uuid>&t=<seconds>   (optional series_id)

Reads local parquet tables from artifacts/ (states_3s, events, objectives) and
meta/games.csv. Nothing is written outside artifacts/.
"""

from __future__ import annotations

import base64
import bisect
import functools
import io
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlencode

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.patheffects as patheffects  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from src.config import ARTIFACTS_DIR, get_data_dir  # noqa: E402

MAP_MAX = 15000
MAP_IMAGE_PATH = Path(__file__).resolve().parent / "assets" / "summoners_rift.png"
GRID_S = 3
KILL_WINDOW_S = 15
MAX_WALK_SPEED_UPS = 600.0
MAX_INTERP_GAP_S = 10.0
CANVAS_SPEEDS: tuple[int, ...] = (1, 2, 4, 8)
PLAYBACK_SPEEDS: tuple[int, ...] = (1, 2, 4, 5, 8, 10, 20)
FOUNTAIN_POS: dict[str, tuple[float, float]] = {
    "blue": (394.0, 461.0),
    "red": (14340.0, 14391.0),
}
BLUE_COLOR = "#1f77b4"
RED_COLOR = "#d62728"
SIDE_COLOR = {"blue": BLUE_COLOR, "red": RED_COLOR}

# Standard Summoner's Rift turret positions (checked against destroy-event
# coordinates, e.g. red-turret-top-1 destroyed at ~(4109, 13972)).
TOWER_POSITIONS: dict[str, tuple[float, float]] = {
    "blue-turret-top-1": (981, 10441), "blue-turret-top-2": (1512, 6699), "blue-turret-top-3": (1169, 4287),
    "blue-turret-mid-1": (5846, 6396), "blue-turret-mid-2": (5048, 4812), "blue-turret-mid-3": (3651, 3696),
    "blue-turret-bot-1": (10504, 1029), "blue-turret-bot-2": (6919, 1483), "blue-turret-bot-3": (4281, 1253),
    "blue-turret-base-1": (1748, 2270), "blue-turret-base-2": (2177, 1807),
    "red-turret-top-1": (4318, 13875), "red-turret-top-2": (7943, 13411), "red-turret-top-3": (10481, 13650),
    "red-turret-mid-1": (8955, 8510), "red-turret-mid-2": (9767, 10113), "red-turret-mid-3": (11134, 11207),
    "red-turret-bot-1": (13866, 4505), "red-turret-bot-2": (13327, 8226), "red-turret-bot-3": (13624, 10572),
    "red-turret-base-1": (12611, 13084), "red-turret-base-2": (13052, 12612),
}
DRAGON_PIT = (9866, 4414)
BARON_PIT = (5007, 10471)


# ---------------------------------------------------------------- helpers
def fmt_time(t_seconds: float) -> str:
    t = int(t_seconds)
    return f"{t // 60:02d}:{t % 60:02d}"


def build_deep_link_query(game_id: str, t_seconds: int, series_id: str | None = None) -> dict[str, str]:
    q = {"game_id": str(game_id), "t": str(int(t_seconds))}
    if series_id is not None:
        q["series_id"] = str(series_id)
    return q


REPLAY_URL_PATH = "replay"  # url_path of the Replay page in app/main.py


def deep_link_url(game_id: str, t_seconds: int, series_id: str | None = None) -> str:
    return f"/{REPLAY_URL_PATH}?" + urlencode(build_deep_link_query(game_id, t_seconds, series_id))


def to_replay_path(link: str) -> str:
    """Upgrade a stored legacy '?game_id=...' link (artifacts) to the Replay page path."""
    return f"/{REPLAY_URL_PATH}{link}" if link.startswith("?") else link


def set_page_config_once(**kwargs: Any) -> None:
    """set_page_config unless app/main.py (st.navigation) already did it."""
    import streamlit as st

    if not st.session_state.get("_multipage"):
        st.set_page_config(**kwargs)


def _first(value: str | list[str] | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return str(value[0]) if value else None
    return str(value)


def snap_t(t: float, valid_t_values: Sequence[int]) -> int:
    """Nearest valid grid timestamp (ties go to the earlier one)."""
    if not len(valid_t_values):
        return int(round(t))
    return int(min(valid_t_values, key=lambda v: (abs(v - t), v)))


def playback_step_and_interval(speed: int | float) -> tuple[int, float]:
    """Return (step_seconds, interval_seconds) for a given playback speed multiplier.

    Keeps the refresh interval >= 0.3s so matplotlib rendering stays smooth while
    preserving exact real-time speed multipliers (1x, 2x, 5x, 10x, 20x).
    """
    spd = max(float(speed), 0.1)
    min_interval = 0.3
    raw_interval = GRID_S / spd
    if raw_interval >= min_interval - 1e-9:
        return GRID_S, round(raw_interval, 4)
    n_steps = max(1, int(round((min_interval * spd) / GRID_S)))
    step_s = n_steps * GRID_S
    return step_s, round(step_s / spd, 4)


def advance_playback_t(current_t: int, step_s: int, valid_t_values: Sequence[int]) -> tuple[int, bool]:
    """Advance timestamp by step_s on valid_t_values; returns (next_t, still_playing)."""
    if not len(valid_t_values):
        return int(current_t + step_s), False
    min_t, max_t = int(min(valid_t_values)), int(max(valid_t_values))
    target = min(max(int(current_t) + int(step_s), min_t), max_t)
    next_t = snap_t(target, valid_t_values)
    if next_t <= current_t and current_t < max_t:
        higher = [int(v) for v in valid_t_values if int(v) > current_t]
        if higher:
            next_t = higher[0]
    return next_t, next_t < max_t


def resolve_deep_link(
    query_params: Mapping[str, str | list[str]],
    available_games: list[dict],
    valid_t_values: Sequence[int],
) -> tuple[str, int]:
    """Resolve (game_id, t_seconds) from URL query parameters.

    game_id wins; else the first game of series_id; else the first available game.
    t / t_seconds is snapped to the nearest value in valid_t_values (default: first).
    """
    if not available_games:
        raise ValueError("no games available")
    ids = [str(g["game_id"]) for g in available_games]
    game_id = _first(query_params.get("game_id"))
    if game_id not in ids:
        game_id = None
        series_id = _first(query_params.get("series_id"))
        if series_id is not None:
            cands = [g for g in available_games if str(g.get("series_id")) == series_id]
            cands.sort(key=lambda g: int(g.get("game_number") or 0))
            if cands:
                game_id = str(cands[0]["game_id"])
        if game_id is None:
            game_id = ids[0]
    raw_t = _first(query_params.get("t")) or _first(query_params.get("t_seconds"))
    try:
        t = float(raw_t) if raw_t is not None else None
    except ValueError:
        t = None
    if t is None:
        t_snapped = int(min(valid_t_values)) if len(valid_t_values) else 0
    else:
        t_snapped = snap_t(t, valid_t_values)
    return game_id, t_snapped


# ---------------------------------------------------------------- data loading
def _data_dir() -> Path:
    d = get_data_dir()
    return d if d.is_absolute() else _ROOT / d


def list_games(artifacts_dir: Path | None = None, data_dir: Path | None = None) -> list[dict]:
    """Parsed LoL games (series with a states_3s parquet and a started game)."""
    art = artifacts_dir or ARTIFACTS_DIR
    meta = data_dir or _data_dir()
    parsed = {p.stem for p in (art / "states_3s").glob("*.parquet")}
    g = pd.read_csv(meta / "meta" / "games.csv", dtype=str)
    g = g[(g["title"] == "lol") & g["series_id"].isin(parsed) & g["started_at"].notna()].copy()
    g["gn"] = pd.to_numeric(g["game_number"], errors="coerce").fillna(0).astype(int)
    g = g.sort_values(["started_at", "series_id", "gn"], ascending=[False, True, True])
    out = []
    for r in g.itertuples(index=False):
        out.append({
            "game_id": r.game_id, "series_id": r.series_id, "game_number": r.gn, "patch": r.patch,
            "team1_id": r.team1_id, "team1_name": r.team1_name,
            "team2_id": r.team2_id, "team2_name": r.team2_name,
            "winner_team_id": r.winner_team_id, "started_at": r.started_at,
            "label": f"{r.team1_name} vs {r.team2_name} | G{r.gn} | patch {r.patch} | series {r.series_id}",
        })
    return out


def filter_games(games: list[dict], query: str) -> list[dict]:
    q = query.strip().lower()
    if not q:
        return games
    return [g for g in games if q in g["game_id"].lower() or q in str(g["series_id"]).lower()
            or q in str(g["team1_name"]).lower() or q in str(g["team2_name"]).lower()]


def load_game_tables(series_id: str, game_id: str, artifacts_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    art = artifacts_dir or ARTIFACTS_DIR
    out: dict[str, pd.DataFrame] = {}
    for name in ("states_3s", "events", "objectives"):
        df = pd.read_parquet(art / name / f"{series_id}.parquet")
        out[name] = df[df["game_id"] == game_id].reset_index(drop=True)
    raw_path = art / "states" / f"{series_id}.parquet"
    if raw_path.exists():
        raw_df = pd.read_parquet(raw_path)
        out["states"] = raw_df[raw_df["game_id"] == game_id].reset_index(drop=True)
    else:
        out["states"] = out["states_3s"].copy()
    return out


def player_table(states: pd.DataFrame) -> pd.DataFrame:
    cols = ["player_id", "player_name", "champion", "role", "team_id", "side"]
    return states.drop_duplicates("player_id")[cols].set_index("player_id")


def team_sides(states: pd.DataFrame) -> dict[str, str]:
    return states.drop_duplicates("team_id").set_index("team_id")["side"].to_dict()


def state_slice(states: pd.DataFrame, t_seconds: int) -> pd.DataFrame:
    return states[states["t_seconds"] == t_seconds].reset_index(drop=True)


# ---------------------------------------------------------------- kill log / objectives
def build_kill_log(events: pd.DataFrame, states: pd.DataFrame, game_id: str, series_id: str | None = None) -> pd.DataFrame:
    """One row per player-killed-player event."""
    k = events[events["type"] == "player-killed-player"].sort_values("sequence_number")
    pt = player_table(states)

    def lab(pid: Any, col: str) -> str:
        return str(pt.at[pid, col]) if pid in pt.index else "?"

    rows = []
    for r in k.itertuples(index=False):
        t = int(r.t_seconds)
        x = r.target_x if pd.notna(r.target_x) else r.x
        y = r.target_y if pd.notna(r.target_y) else r.y
        rows.append({
            "t_seconds": t, "time": fmt_time(t),
            "killer": f"{lab(r.actor_id, 'player_name')} ({lab(r.actor_id, 'champion')})",
            "victim": f"{lab(r.target_id, 'player_name')} ({lab(r.target_id, 'champion')})",
            "killer_label": f"{lab(r.actor_id, 'role').upper()}: {lab(r.actor_id, 'champion')}",
            "victim_label": f"{lab(r.target_id, 'role').upper()}: {lab(r.target_id, 'champion')}",
            "killer_id": r.actor_id, "victim_id": r.target_id,
            "killer_side": lab(r.actor_id, "side"),
            "x": x, "y": y,
            "position": "?" if pd.isna(x) or pd.isna(y) else f"({int(x)}, {int(y)})",
            "link": deep_link_url(game_id, t, series_id),
        })
    cols = ["t_seconds", "time", "killer", "victim", "killer_label", "victim_label", "killer_id", "victim_id",
            "killer_side", "x", "y", "position", "link"]
    return pd.DataFrame(rows, columns=cols)


def kills_near(kill_log: pd.DataFrame, t_seconds: int, window_s: int = KILL_WINDOW_S) -> pd.DataFrame:
    return kill_log[(kill_log["t_seconds"] - t_seconds).abs() <= window_s].reset_index(drop=True)


def towers_alive_at(objectives: pd.DataFrame, t_seconds: float) -> dict[str, bool]:
    alive = {tid: True for tid in TOWER_POSITIONS}
    d = objectives[(objectives["objective_family"] == "tower") & (objectives["action"] == "destroy")
                   & (objectives["t_seconds"] <= t_seconds)]
    for tid in d["objective_id"]:
        alive[tid] = False
    return alive


def _next_spawn(obj: pd.DataFrame, family: str, t: float) -> dict[str, Any]:
    f = obj[obj["objective_family"] == family]
    spawns = f[f["action"] == "spawn"]["t_seconds"]
    kills = f[f["action"] == "kill"]["t_seconds"]
    ls = spawns[spawns <= t].max() if (spawns <= t).any() else None
    lk = kills[kills <= t].max() if (kills <= t).any() else None
    if ls is not None and (lk is None or lk < ls):
        return {"status": "up", "seconds": float(t - ls)}
    nxt = spawns[spawns > t]
    if len(nxt):
        return {"status": "spawns_in", "seconds": float(nxt.min() - t)}
    return {"status": "none", "seconds": None}


def objective_summary(objectives: pd.DataFrame, t_seconds: float, sides: Mapping[str, str],
                      recent_s: int = 60) -> dict[str, Any]:
    """Objective status at t. Counts are credited to the killing/destroying team's side."""
    o = objectives[objectives["t_seconds"] <= t_seconds]

    def per_side(family: str, action: str) -> dict[str, int]:
        d = o[(o["objective_family"] == family) & (o["action"] == action)]
        res = {"blue": 0, "red": 0}
        for tid in d["team_id"].dropna():
            s = sides.get(str(tid))
            if s in res:
                res[s] += 1
        return res

    drag = o[(o["objective_family"] == "dragon") & (o["action"] == "kill")]
    dragon_types: dict[str, list[str]] = {"blue": [], "red": []}
    for r in drag.itertuples(index=False):
        s = sides.get(str(r.team_id))
        if s in dragon_types:
            dragon_types[s].append(str(r.objective_id))
    recent = o[(o["action"] == "kill") & (o["t_seconds"] >= t_seconds - recent_s)]
    return {
        "t_seconds": t_seconds,
        "dragons": per_side("dragon", "kill"),
        "dragon_types": dragon_types,
        "elder_dragons": per_side("elder_dragon", "kill"),
        "grubs": per_side("grub", "kill"),
        "heralds": per_side("herald", "kill"),
        "barons": per_side("baron", "kill"),
        "atakhans": per_side("atakhan", "kill"),
        "towers": per_side("tower", "destroy"),
        "inhibitors": per_side("inhibitor", "destroy"),
        "next_dragon": _next_spawn(objectives, "dragon", t_seconds),
        "next_baron": _next_spawn(objectives, "baron", t_seconds),
        "recent_kills": [
            {"t_seconds": int(r.t_seconds), "objective": f"{r.objective_family}:{r.objective_id}",
             "side": sides.get(str(r.team_id), "?")}
            for r in recent.itertuples(index=False)
        ],
    }


def jump_targets(kill_log: pd.DataFrame, objectives: pd.DataFrame) -> list[tuple[str, int]]:
    """(label, t_seconds) for every kill and objective kill/destroy in the game."""
    items: list[tuple[int, str]] = []
    for r in kill_log.itertuples(index=False):
        items.append((r.t_seconds, f"{r.time} kill: {r.killer_label} -> {r.victim_label}"))
    o = objectives[objectives["action"].isin(["kill", "destroy"]) & (objectives["objective_family"] != "plate")]
    for r in o.itertuples(index=False):
        items.append((int(r.t_seconds), f"{fmt_time(r.t_seconds)} {r.objective_family}: {r.objective_id} ({r.action})"))
    items.sort()
    return [(label, t) for t, label in items]


# ---------------------------------------------------------------- rendering
@functools.lru_cache(maxsize=1)
def _load_map_image(path: str = str(MAP_IMAGE_PATH)) -> np.ndarray | None:
    p = Path(path)
    if p.exists():
        return mpimg.imread(p)
    return None


def render_minimap_figure(
    state_slice: pd.DataFrame,
    kills_near_t: pd.DataFrame | None = None,
    towers_alive: Mapping[str, bool] | None = None,
    t_seconds: int | None = None,
    show_player_names: bool = False,
) -> Figure:
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.92)
    ax.set_xlim(0, MAP_MAX)
    ax.set_ylim(0, MAP_MAX)
    ax.set_aspect("equal")
    ax.set_facecolor("#030a10")
    ax.set_xticks([])
    ax.set_yticks([])
    stroke = [patheffects.withStroke(linewidth=1.8, foreground="black")]

    map_img = _load_map_image()
    if map_img is not None:
        ax.imshow(map_img, extent=(0, MAP_MAX, 0, MAP_MAX), origin="upper", zorder=1)
        for (px, py), name in ((DRAGON_PIT, "Dragon"), (BARON_PIT, "Baron")):
            ax.add_patch(Circle((px, py), 550, fc="none", ec="white", lw=0.9, alpha=0.65, zorder=2, clip_on=True))
            ax.text(px, py - 850, name, color="white", ha="center", fontsize=6.5,
                    path_effects=stroke, zorder=2, clip_on=True)
    else:
        lane_kw = dict(color="#8a8f6a", lw=7, alpha=0.5, solid_capstyle="round")
        top_x, top_y = [1500, 1000, 1000, 2500, 13000], [2500, 4000, 13000, 14000, 14000]
        ax.plot(top_x, top_y, **lane_kw)
        ax.plot(top_y, top_x, **lane_kw)
        ax.plot([2000, 14000], [2000, 14000], **lane_kw)
        ax.plot([2500, 13500], [13500, 2500], color="#3b7ea1", lw=14, alpha=0.45)
        for (px, py), name in ((DRAGON_PIT, "Dragon"), (BARON_PIT, "Baron")):
            ax.add_patch(Circle((px, py), 650, fc="#3b7ea1", ec="white", alpha=0.6, clip_on=True))
            ax.text(px, py - 950, name, color="white", ha="center", fontsize=6.5,
                    path_effects=stroke, clip_on=True)

    ax.add_patch(Rectangle((0, 0), MAP_MAX, MAP_MAX, fill=False, ec="white", lw=1.2, zorder=2))
    ax.text(650, 650, "BLUE base", color="#6bb8ff", fontsize=7.5, fontweight="bold",
            path_effects=stroke, zorder=3, clip_on=True)
    ax.text(MAP_MAX - 650, MAP_MAX - 650, "RED base", color="#ff7b7b", fontsize=7.5, fontweight="bold",
            ha="right", path_effects=stroke, zorder=3, clip_on=True)

    if towers_alive is not None:
        for side in ("blue", "red"):
            pts = [
                (tx, ty)
                for tid, (tx, ty) in TOWER_POSITIONS.items()
                if tid.startswith(side) and towers_alive.get(tid, True)
            ]
            if pts:
                ax.scatter(
                    [p[0] for p in pts],
                    [p[1] for p in pts],
                    marker="^",
                    s=45,
                    c=SIDE_COLOR[side],
                    ec="white",
                    lw=0.7,
                    zorder=4,
                )
        dead_pts = [(tx, ty) for tid, (tx, ty) in TOWER_POSITIONS.items() if not towers_alive.get(tid, True)]
        if dead_pts:
            ax.scatter(
                [p[0] for p in dead_pts],
                [p[1] for p in dead_pts],
                marker="x",
                s=32,
                c="#444444",
                lw=1.0,
                zorder=4,
            )

    if state_slice is not None and len(state_slice):
        for r in state_slice.itertuples(index=False):
            unknown = bool(r.position_unknown) or pd.isna(r.x) or pd.isna(r.y)
            x = r.x_interp if unknown else r.x
            y = r.y_interp if unknown else r.y
            if pd.isna(x) or pd.isna(y):
                continue
            x = float(min(max(x, 250.0), MAP_MAX - 250.0))
            y = float(min(max(y, 250.0), MAP_MAX - 250.0))
            color = SIDE_COLOR.get(r.side, "gray")
            dead = not bool(r.alive)
            alpha = 0.35 if dead else (0.65 if unknown else 1.0)
            if unknown:
                ax.scatter([x], [y], marker="o", s=95, c=color, alpha=alpha, ec="white", lw=1.0, zorder=5)
                ax.text(x, y, "?", color="white", ha="center", va="center", fontsize=7, fontweight="bold",
                        path_effects=stroke, zorder=6, clip_on=True)
            else:
                ax.scatter([x], [y], marker="v" if dead else "o", s=95, c=color, alpha=alpha, ec="white",
                           lw=1.0, zorder=5)
            hp = 0.0 if dead else float(min(max(r.hp_pct, 0.0), 1.0))
            bw, bh = 800.0, 150.0
            near_top = y > MAP_MAX - 1100.0
            bx = min(max(x - bw / 2.0, 150.0), MAP_MAX - bw - 150.0)
            by = (y - 520.0) if near_top else (y + 360.0)
            ax.add_patch(Rectangle((bx, by), bw, bh, fc="#222222", ec="black", lw=0.5, zorder=6, clip_on=True))
            ax.add_patch(Rectangle((bx, by), bw * hp, bh, fc="#2ca02c" if hp >= 0.35 else "#d62728",
                                   zorder=7, clip_on=True))
            label = f"{r.player_name} ({r.champion})" if show_player_names else f"{str(r.role).upper()}: {r.champion}"
            lx = min(max(x, 1400.0), MAP_MAX - 1400.0)
            ly = (by - 70.0) if near_top else (by + bh + 60.0)
            va = "top" if near_top else "bottom"
            ax.text(lx, ly, label, color="white", fontsize=5.8, fontweight="bold", ha="center", va=va,
                    zorder=8, alpha=max(alpha, 0.6), path_effects=stroke, clip_on=True)

    if kills_near_t is not None and len(kills_near_t):
        for r in kills_near_t.itertuples(index=False):
            if pd.isna(r.x) or pd.isna(r.y):
                continue
            kx = float(min(max(r.x, 300.0), MAP_MAX - 300.0))
            ky = float(min(max(r.y, 300.0), MAP_MAX - 300.0))
            ax.scatter([kx], [ky], marker="X", s=115, c="#ffeb3b", ec="black", lw=0.9, zorder=9)
            near_bottom = ky < 1000.0
            klx = min(max(kx, 1700.0), MAP_MAX - 1700.0)
            kly = (ky + 420.0) if near_bottom else (ky - 400.0)
            kva = "bottom" if near_bottom else "top"
            ax.text(klx, kly, f"{r.killer_label} \u2192 {r.victim_label}", color="#ffeb3b", fontsize=5.8,
                    fontweight="bold", ha="center", va=kva, path_effects=stroke, zorder=10, clip_on=True)
    if t_seconds is not None:
        ax.set_title(f"t = {fmt_time(t_seconds)} ({t_seconds}s)", fontsize=9.5, family="monospace")
    return fig


def render_minimap_png(fig: Figure, dpi: int = 140) -> bytes:
    """Serialize a minimap Figure to fixed-canvas PNG bytes so frames never shift."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    return buf.getvalue()


# ---------------------------------------------------------------- raw-sample 60fps canvas replay
@functools.lru_cache(maxsize=1)
def _load_map_image_data_uri(path: str = str(MAP_IMAGE_PATH)) -> str:
    p = Path(path)
    if not p.exists():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def prepare_player_samples(raw_states: pd.DataFrame) -> list[dict[str, Any]]:
    """Build per-player sorted raw sample lists (~2s cadence) with death lock and fountain respawn snap.

    - While a player is dead (`alive == False`), their coordinates stay locked at the death spot
      so a dead player never glides.
    - When a player respawns (`alive` transitions `False -> True`), any sample that still carries
      the stale corpse coordinates (far from the team fountain) is snapped to `FOUNTAIN_POS[side]`.
    """
    if raw_states is None or raw_states.empty:
        return []
    role_order = {"top": 0, "jg": 1, "mid": 2, "bot": 3, "sup": 4}
    side_order = {"blue": 0, "red": 1}
    players: list[dict[str, Any]] = []

    for pid, grp in raw_states.groupby("player_id", sort=False):
        sub = grp.sort_values("t_seconds").reset_index(drop=True)
        r0 = sub.iloc[0]
        side = str(r0.get("side", "blue")).lower()
        role = str(r0.get("role", "")).lower()
        fx, fy = FOUNTAIN_POS.get(side, (394.0, 461.0))

        samples: list[dict[str, Any]] = []
        death_pos: tuple[float, float] | None = None
        last_dead_raw: tuple[float, float] | None = None
        last_valid_pos: tuple[float, float] = (fx, fy)

        for r in sub.itertuples(index=False):
            t_val = float(r.t_seconds)
            rx = float(r.x) if pd.notna(r.x) else last_valid_pos[0]
            ry = float(r.y) if pd.notna(r.y) else last_valid_pos[1]
            alive = bool(r.alive)
            if hasattr(r, "hp_pct") and pd.notna(getattr(r, "hp_pct")):
                hp_pct = 0.0 if not alive else float(min(max(float(getattr(r, "hp_pct")), 0.0), 1.0))
            else:
                max_hp = float(getattr(r, "max_hp", 1.0) or 1.0)
                hp = float(getattr(r, "hp", 0.0) or 0.0)
                hp_pct = 0.0 if (not alive or max_hp <= 0.0) else float(min(max(hp / max_hp, 0.0), 1.0))

            if not alive:
                if death_pos is None:
                    death_pos = (rx, ry)
                last_dead_raw = (rx, ry)
                x, y = death_pos
            else:
                if death_pos is not None and last_dead_raw is not None:
                    dist_from_corpse = min(
                        math.hypot(rx - death_pos[0], ry - death_pos[1]),
                        math.hypot(rx - last_dead_raw[0], ry - last_dead_raw[1]),
                    )
                    dist_from_fountain = math.hypot(rx - fx, ry - fy)
                    if dist_from_corpse < 250.0 and dist_from_fountain > 1500.0:
                        x, y = fx, fy
                    else:
                        x, y = rx, ry
                        death_pos = None
                        last_dead_raw = None
                else:
                    x, y = rx, ry
            last_valid_pos = (x, y)
            gold_val = int(round(float(getattr(r, "gold", 0) or 0)))
            nw_raw = getattr(r, "net_worth", None)
            nw_val = int(round(float(nw_raw))) if (nw_raw is not None and not pd.isna(nw_raw)) else gold_val
            samples.append({
                "t": t_val,
                "x": round(float(x), 1),
                "y": round(float(y), 1),
                "alive": alive,
                "hp_pct": round(float(hp_pct), 4),
                "level": int(getattr(r, "level", 1) or 1),
                "gold": gold_val,
                "net_worth": nw_val,
            })

        players.append({
            "player_id": str(pid),
            "player_name": str(r0.get("player_name", pid)),
            "champion": str(r0.get("champion", "?")),
            "role": role,
            "side": side,
            "team_id": str(r0.get("team_id", "")),
            "samples": samples,
        })

    players.sort(key=lambda p: (side_order.get(p["side"], 9), role_order.get(p["role"], 9), p["player_id"]))
    return players


def interpolate_player_at(
    samples: Sequence[Mapping[str, Any]],
    t: float,
    max_speed_ups: float = MAX_WALK_SPEED_UPS,
    max_gap_s: float = MAX_INTERP_GAP_S,
) -> dict[str, Any]:
    """Interpolate a player's state at continuous time `t` from prepared raw samples.

    Rules:
    - Dead (`not s0['alive']`): do not interpolate; stay grey at death spot `(s0['x'], s0['y'])`
      until respawn sample `s1['t']`, where position snaps to fountain.
    - Gap > 10 s (`dt > max_gap_s`): do not interpolate; hold `(s0['x'], s0['y'])` and mark
      `position_unknown = True` (faded dot).
    - Jump > 600 units/s (`dist / dt > max_speed_ups`, recall/teleport): do not interpolate;
      hold `(s0['x'], s0['y'])` for `t < s1['t']` and snap to `(s1['x'], s1['y'])` at `t == s1['t']`.
    - Otherwise: linearly interpolate `x`, `y`, and `hp_pct`.
    """
    if not samples:
        return {
            "t": float(t), "x": 0.0, "y": 0.0, "alive": False, "hp_pct": 0.0,
            "level": 1, "gold": 0, "net_worth": 0, "position_unknown": True, "mode": "unknown",
        }
    ts = [float(s["t"]) for s in samples]
    if t <= ts[0]:
        s0 = samples[0]
        return {
            "t": float(t), "x": float(s0["x"]), "y": float(s0["y"]),
            "alive": bool(s0["alive"]), "hp_pct": float(s0["hp_pct"]),
            "level": int(s0["level"]), "gold": int(s0["gold"]),
            "net_worth": int(s0.get("net_worth", s0["gold"])),
            "position_unknown": False, "mode": "dead" if not s0["alive"] else "clamp",
        }
    if t >= ts[-1]:
        s_last = samples[-1]
        return {
            "t": float(t), "x": float(s_last["x"]), "y": float(s_last["y"]),
            "alive": bool(s_last["alive"]), "hp_pct": float(s_last["hp_pct"]),
            "level": int(s_last["level"]), "gold": int(s_last["gold"]),
            "net_worth": int(s_last.get("net_worth", s_last["gold"])),
            "position_unknown": False, "mode": "dead" if not s_last["alive"] else "clamp",
        }

    idx = bisect.bisect_right(ts, t) - 1
    idx = max(0, min(idx, len(samples) - 2))
    s0 = samples[idx]
    s1 = samples[idx + 1]
    t0, t1 = float(s0["t"]), float(s1["t"])

    if abs(t - t1) <= 1e-6:
        return {
            "t": float(t), "x": float(s1["x"]), "y": float(s1["y"]),
            "alive": bool(s1["alive"]), "hp_pct": float(s1["hp_pct"]),
            "level": int(s1["level"]), "gold": int(s1["gold"]),
            "net_worth": int(s1.get("net_worth", s1["gold"])),
            "position_unknown": False, "mode": "dead" if not s1["alive"] else "exact",
        }

    dt = t1 - t0
    x0, y0 = float(s0["x"]), float(s0["y"])
    x1, y1 = float(s1["x"]), float(s1["y"])
    dist = math.hypot(x1 - x0, y1 - y0)
    speed = (dist / dt) if dt > 0.0 else 0.0

    if not bool(s0["alive"]):
        return {
            "t": float(t), "x": x0, "y": y0,
            "alive": False, "hp_pct": 0.0,
            "level": int(s0["level"]), "gold": int(s0["gold"]),
            "net_worth": int(s0.get("net_worth", s0["gold"])),
            "position_unknown": False, "mode": "dead",
        }

    if dt > max_gap_s:
        return {
            "t": float(t), "x": x0, "y": y0,
            "alive": bool(s0["alive"]), "hp_pct": float(s0["hp_pct"]),
            "level": int(s0["level"]), "gold": int(s0["gold"]),
            "net_worth": int(s0.get("net_worth", s0["gold"])),
            "position_unknown": True, "mode": "unknown",
        }

    if speed > max_speed_ups:
        return {
            "t": float(t), "x": x0, "y": y0,
            "alive": bool(s0["alive"]), "hp_pct": float(s0["hp_pct"]),
            "level": int(s0["level"]), "gold": int(s0["gold"]),
            "net_worth": int(s0.get("net_worth", s0["gold"])),
            "position_unknown": False, "mode": "snap",
        }

    alpha = (t - t0) / dt if dt > 0.0 else 0.0
    ix = x0 + alpha * (x1 - x0)
    iy = y0 + alpha * (y1 - y0)
    ihp = (
        float(s0["hp_pct"]) + alpha * (float(s1["hp_pct"]) - float(s0["hp_pct"]))
        if bool(s1["alive"])
        else float(s0["hp_pct"])
    )
    return {
        "t": float(t), "x": ix, "y": iy,
        "alive": True, "hp_pct": float(min(max(ihp, 0.0), 1.0)),
        "level": int(s0["level"]), "gold": int(s0["gold"]),
        "net_worth": int(s0.get("net_worth", s0["gold"])),
        "position_unknown": False, "mode": "interp",
    }


def interpolate_frame(players: Sequence[Mapping[str, Any]], t: float) -> list[dict[str, Any]]:
    """Interpolate all 10 players at continuous timestamp `t`."""
    out: list[dict[str, Any]] = []
    for p in players:
        st = interpolate_player_at(p["samples"], t)
        out.append({
            "player_id": p["player_id"],
            "player_name": p["player_name"],
            "champion": p["champion"],
            "role": p["role"],
            "side": p["side"],
            **st,
        })
    return out


@functools.lru_cache(maxsize=8)
def _load_oof_wp_by_game(oof_path_str: str) -> dict[str, list[list[float]]]:
    p = Path(oof_path_str)
    if not p.exists():
        return {}
    df = pd.read_parquet(p, columns=["game_id", "t_seconds", "wp_pred"])
    df = df.sort_values(["game_id", "t_seconds"], kind="stable")
    out: dict[str, list[list[float]]] = {}
    for gid, grp in df.groupby("game_id", sort=False):
        ts = grp["t_seconds"].to_numpy(dtype=float)
        wps = grp["wp_pred"].to_numpy(dtype=float)
        out[str(gid)] = [[float(t), round(float(w), 4)] for t, w in zip(ts, wps)]
    return out


def load_game_wp_timeline(game_id: str, artifacts_dir: Path | None = None) -> list[list[float]]:
    """Return `[[t, wp_blue], ...]` from `artifacts/wp_model/oof_predictions.parquet` for `game_id`."""
    art = artifacts_dir or ARTIFACTS_DIR
    oof_path = art / "wp_model" / "oof_predictions.parquet"
    if not oof_path.exists():
        return []
    return list(_load_oof_wp_by_game(str(oof_path.resolve())).get(str(game_id), []))


@functools.lru_cache(maxsize=4)
def _load_pattern_annotations_by_game(pw_path_str: str) -> dict[str, list[list[Any]]]:
    p = Path(pw_path_str)
    if not p.exists():
        return {}
    cols = ["game_id", "t_start", "t_end", "pattern_id", "player_id", "value_60s"]
    df = pd.read_parquet(p, columns=cols)
    df = df.sort_values(["game_id", "t_start", "pattern_id", "player_id"], kind="stable")
    out: dict[str, list[list[Any]]] = {}
    for gid, grp in df.groupby("game_id", sort=False):
        rows: list[list[Any]] = []
        for r in grp.itertuples(index=False):
            rows.append([
                int(r.t_start),
                int(r.t_end),
                str(r.pattern_id),
                str(r.player_id),
                round(float(r.value_60s), 4),
            ])
        out[str(gid)] = rows
    return out


def load_game_pattern_annotations(game_id: str, artifacts_dir: Path | None = None) -> list[list[Any]]:
    """Return `[[t_start, t_end, pattern_label, player_id, value_60s], ...]` from discovery and detector outputs."""
    art = artifacts_dir or ARTIFACTS_DIR
    rows: list[list[Any]] = []
    seen: set[tuple[int, str, str]] = set()
    pw_path = art / "discovery" / "pattern_windows.parquet"
    if pw_path.exists():
        for x in _load_pattern_annotations_by_game(str(pw_path.resolve())).get(str(game_id), []):
            key = (int(x[0]), str(x[2]), str(x[3]))
            if key not in seen:
                seen.add(key)
                rows.append(list(x))
    act_path = art / "actions.parquet"
    if act_path.exists():
        try:
            adf = pd.read_parquet(act_path)
            adf = adf[adf["game_id"].astype(str) == str(game_id)]
            for r in adf.itertuples(index=False):
                t0 = int(getattr(r, "t_start", getattr(r, "t", 0)))
                t1 = int(getattr(r, "t_end", t0 + 15))
                pid_lbl = str(getattr(r, "action_type", getattr(r, "pattern_id", "ACTION")))
                pl_id = str(getattr(r, "player_id", ""))
                v60 = float(getattr(r, "value_60s", getattr(r, "value_60s_pts", 0.0) / 100.0))
                key = (t0, pid_lbl, pl_id)
                if key not in seen:
                    seen.add(key)
                    rows.append([t0, t1, pid_lbl, pl_id, round(v60, 4)])
        except Exception:
            pass
    rows.sort(key=lambda r: (r[0], r[2], r[3]))
    return rows


PATTERN_PLAIN_TITLES: dict[str, dict[str, str]] = {
    "P01_deep_isolated_in_enemy_territory": {
        "title": "Deep Isolated in Enemy Territory",
        "rule": "In enemy territory > 3,000u from nearest ally and < 2,500u from an enemy",
    },
    "P02_outnumbered_near_spawning_objective": {
        "title": "Outnumbered Near Spawning Objective",
        "rule": "Within 3,000u of Dragon/Baron pit with objective up/spawning in <= 45s while locally outnumbered",
    },
    "P03_low_hp_overstay_outnumbered": {
        "title": "Low-HP Overstay Far From Tower",
        "rule": "HP < 45%, > 3,000u from own standing tower, and locally outnumbered within 2,500u of enemy",
    },
    "P04_high_unspent_gold_before_objective": {
        "title": "Unspent Gold (>= 2,000g) Before Objective",
        "rule": "Carrying >= 2,000 unspent gold outside base within 60s of major objective near enemies",
    },
    "P05_sidelane_overextension_outnumbered": {
        "title": "Split Far From Team While Enemy Pressures Baron",
        "rule": "Past river in sidelane / > 5,000u from team while locally outnumbered or Baron pressured",
    },
    "P06_engage_with_team_ult_deficit_outnumbered": {
        "title": "Skirmish With Team Ultimate Deficit",
        "rule": "Within 2,000u of enemy outside base while team has >= 2 fewer ultimates ready and outnumbered",
    },
    "P07_contesting_while_team_numbers_down": {
        "title": "Pushing Forward While Team Numbers Down (4v5/3v5)",
        "rule": "Past river (depth > 0.48) within 2,500u of enemy while team has fewer players alive",
    },
    "P08_high_team_spread_near_baron_late": {
        "title": "Team Split Wide (> 3,800u) With Baron Up/Spawning",
        "rule": "Game time >= 20m, Baron up/spawning in <= 30s, team spread > 3,800u, player > 4,200u from centroid",
    },
    "P09_river_entry_isolated_no_ult": {
        "title": "Isolated River Entry Without Ultimate",
        "rule": "In river/pit without ultimate ready, > 2,400u from nearest ally and < 2,200u from enemy",
    },
    "P10_forward_posture_against_enemy_baron": {
        "title": "Pushing Past Tower Line vs Enemy Baron Buff",
        "rule": "Enemy Baron buff active, player > 2,500u past own standing tower and < 2,600u from enemy",
    },
    "P11_long_since_reset_isolated_with_gold": {
        "title": "No Reset (> 150s) With Unspent Gold While Outnumbered",
        "rule": "> 150s since last recall/death outside base with >= 1,500g unspent gold while outnumbered",
    },
    "P12_carry_frontlining_closest_to_enemy": {
        "title": "Mid/Bot Carry Frontlining Ahead of Teammates",
        "rule": "Mid/Bot carry after 15m within 1,400u of enemy while > 1,600u from nearest ally and outnumbered",
    },
}


def load_pattern_labels(artifacts_dir: Path | None = None) -> dict[str, dict[str, str]]:
    """Return mapping `pattern_id -> {title, rule, source_tag}` combining known + discovered patterns."""
    out = {k: {"title": v["title"], "rule": v["rule"], "source_tag": "hand-written"} for k, v in PATTERN_PLAIN_TITLES.items()}
    art = artifacts_dir or ARTIFACTS_DIR
    cand_path = art / "discovery" / "candidate_patterns.json"
    if cand_path.exists():
        try:
            items = json.loads(cand_path.read_text(encoding="utf-8"))
            for item in items:
                pid = str(item.get("pattern_id", ""))
                if not pid:
                    continue
                existing = out.get(pid, {})
                out[pid] = {
                    "title": existing.get("title") or str(item.get("short_name") or item.get("description") or pid),
                    "rule": str(item.get("rule_expr") or existing.get("rule") or ""),
                    "source_tag": str(item.get("source_tag") or existing.get("source_tag") or "hand-written"),
                }
        except Exception:
            pass
    return out


def build_gold_diff_timeline(players: Sequence[Mapping[str, Any]], min_t: float, max_t: float) -> list[list[float]]:
    """Build `[[t, blue_gold - red_gold], ...]` across the game at 3 s intervals."""
    if not players or max_t < min_t:
        return []
    t_start = int(math.ceil(min_t))
    t_end = int(math.floor(max_t))
    grid = list(range(t_start, t_end + 1, 3))
    if not grid or grid[-1] != t_end:
        grid.append(t_end)
    series: list[list[float]] = []
    for t in grid:
        b_gold = 0
        r_gold = 0
        for p in players:
            st = interpolate_player_at(p["samples"], float(t))
            val = int(st.get("net_worth", st.get("gold", 0)))
            if p.get("side") == "blue":
                b_gold += val
            elif p.get("side") == "red":
                r_gold += val
        series.append([float(t), float(b_gold - r_gold)])
    return series


def compute_objective_marker_states(
    obj_events: Sequence[Mapping[str, Any]],
    t: float,
) -> dict[str, dict[str, Any]]:
    """Compute state ('alive', 'dead', 'not_spawned') and live countdown timer (s & mm:ss) at `t`
    for Dragon, Baron, Void Grubs, Rift Herald, and Atakhan from the serialized objectives events.
    """
    t_f = float(t)
    default_first = {
        "dragon": 300.0,
        "grub": 360.0,
        "herald": 960.0,
        "atakhan": 1200.0,
        "baron": 1500.0,
    }
    respawn_cd = {
        "dragon": 300.0,
        "baron": 360.0,
    }

    # Find first herald and baron spawns for despawn rules
    herald_spawns = sorted(float(e["t"]) for e in obj_events if e.get("family") == "herald" and e.get("action") == "spawn")
    baron_spawns = sorted(float(e["t"]) for e in obj_events if e.get("family") == "baron" and e.get("action") == "spawn")
    first_herald_t = herald_spawns[0] if herald_spawns else 895.0
    first_baron_t = baron_spawns[0] if baron_spawns else 1500.0

    out: dict[str, dict[str, Any]] = {}

    # 1. Single-boss families: dragon (incl. elder_dragon), baron, herald, atakhan
    family_map = {
        "dragon": ("dragon", "elder_dragon"),
        "baron": ("baron",),
        "herald": ("herald",),
        "atakhan": ("atakhan",),
    }
    for key, fams in family_map.items():
        spawns = sorted(float(e["t"]) for e in obj_events if e.get("family") in fams and e.get("action") == "spawn")
        kills = sorted(float(e["t"]) for e in obj_events if e.get("family") in fams and e.get("action") == "kill")
        past_s = [s for s in spawns if s <= t_f + 1e-6]
        fut_s = [s for s in spawns if s > t_f + 1e-6]
        past_k = [k for k in kills if k <= t_f + 1e-6]

        if not past_s:
            target_t = fut_s[0] if fut_s else default_first[key]
            cd_s = max(0.0, float(target_t - t_f))
            out[key] = {
                "state": "not_spawned",
                "countdown_s": round(cd_s, 2),
                "timer_text": fmt_time(round(cd_s)),
                "next_spawn_t": float(target_t),
            }
            continue

        last_s = past_s[-1]
        last_k = past_k[-1] if past_k else -1.0
        despawned = (key == "herald" and t_f >= first_baron_t and last_k < last_s)
        if last_k < last_s and not despawned:
            out[key] = {
                "state": "alive",
                "countdown_s": 0.0,
                "timer_text": "ALIVE",
                "spawned_at": float(last_s),
            }
        else:
            if fut_s:
                cd_s = max(0.0, float(fut_s[0] - t_f))
                out[key] = {
                    "state": "dead",
                    "countdown_s": round(cd_s, 2),
                    "timer_text": fmt_time(round(cd_s)),
                    "next_spawn_t": float(fut_s[0]),
                }
            elif key in respawn_cd and last_k >= last_s:
                est_next = last_k + respawn_cd[key]
                cd_s = max(0.0, float(est_next - t_f))
                out[key] = {
                    "state": "dead",
                    "countdown_s": round(cd_s, 2),
                    "timer_text": fmt_time(round(cd_s)),
                    "next_spawn_t": float(est_next),
                }
            else:
                out[key] = {
                    "state": "dead",
                    "countdown_s": None,
                    "timer_text": "CLEARED",
                    "next_spawn_t": None,
                }

    # 2. Void Grubs (waves of 3 grubs)
    g_spawns = sorted(float(e["t"]) for e in obj_events if e.get("family") == "grub" and e.get("action") == "spawn")
    g_kills = sorted(float(e["t"]) for e in obj_events if e.get("family") == "grub" and e.get("action") == "kill")
    waves: list[tuple[float, int]] = []
    for gs in g_spawns:
        if not waves or (gs - waves[-1][0]) > 5.0:
            waves.append((gs, 1))
        else:
            waves[-1] = (waves[-1][0], waves[-1][1] + 1)

    past_w = [w for w in waves if w[0] <= t_f + 1e-6]
    fut_w = [w for w in waves if w[0] > t_f + 1e-6]
    if not past_w:
        target_t = fut_w[0][0] if fut_w else default_first["grub"]
        cd_s = max(0.0, float(target_t - t_f))
        out["grub"] = {
            "state": "not_spawned",
            "countdown_s": round(cd_s, 2),
            "timer_text": fmt_time(round(cd_s)),
            "next_spawn_t": float(target_t),
            "alive_count": 0,
        }
    else:
        w_t, w_cnt = past_w[-1]
        kills_since = sum(1 for k in g_kills if w_t <= k <= t_f + 1e-6)
        alive_cnt = 0 if (t_f >= first_herald_t and not fut_w and kills_since < w_cnt and t_f > w_t + 240.0) else max(0, w_cnt - kills_since)
        if alive_cnt > 0:
            out["grub"] = {
                "state": "alive",
                "countdown_s": 0.0,
                "timer_text": f"ALIVE ({alive_cnt}/{w_cnt})",
                "spawned_at": float(w_t),
                "alive_count": int(alive_cnt),
            }
        elif fut_w:
            cd_s = max(0.0, float(fut_w[0][0] - t_f))
            out["grub"] = {
                "state": "dead",
                "countdown_s": round(cd_s, 2),
                "timer_text": fmt_time(round(cd_s)),
                "next_spawn_t": float(fut_w[0][0]),
                "alive_count": 0,
            }
        else:
            out["grub"] = {
                "state": "dead",
                "countdown_s": None,
                "timer_text": "CLEARED",
                "next_spawn_t": None,
                "alive_count": 0,
            }
    return out


def build_replay_payload(
    raw_states: pd.DataFrame,
    events: pd.DataFrame,
    objectives: pd.DataFrame,
    game: Mapping[str, Any],
    initial_t: float,
    timelines: Mapping[str, Any] | None = None,
    annotations: Sequence[Any] | None = None,
    artifacts_dir: Path | None = None,
    highlight_player_id: str | None = None,
    clip_window: tuple[float, float] | list[float] | None = None,
    auto_play: bool = False,
) -> dict[str, Any]:
    """Serialize one game's raw player samples (~2s), kills, objectives, timelines, and annotations."""
    players = prepare_player_samples(raw_states)
    sides = team_sides(raw_states)
    names = {str(game.get("team1_id")): str(game.get("team1_name")),
             str(game.get("team2_id")): str(game.get("team2_name"))}
    side_name = {s: names.get(tid, tid) for tid, s in sides.items()}

    all_ts = [s["t"] for p in players for s in p["samples"]]
    min_t = float(min(all_ts)) if all_ts else 0.0
    max_t = float(max(all_ts)) if all_ts else 0.0
    init_t = float(min(max(float(initial_t), min_t), max_t))

    game_id = str(game.get("game_id", ""))
    series_id = str(game.get("series_id", ""))
    if timelines is None:
        timelines_dict: dict[str, Any] = {
            "wp_blue": load_game_wp_timeline(game_id, artifacts_dir=artifacts_dir),
            "gold_diff": build_gold_diff_timeline(players, min_t, max_t),
        }
    else:
        timelines_dict = {str(k): list(v) for k, v in timelines.items()}
        if "wp_blue" not in timelines_dict:
            timelines_dict["wp_blue"] = load_game_wp_timeline(game_id, artifacts_dir=artifacts_dir)
        if "gold_diff" not in timelines_dict:
            timelines_dict["gold_diff"] = build_gold_diff_timeline(players, min_t, max_t)
    if annotations is None:
        annotations_list: list[Any] = load_game_pattern_annotations(game_id, artifacts_dir=artifacts_dir)
    else:
        annotations_list = list(annotations)
    pattern_labels = load_pattern_labels(artifacts_dir=artifacts_dir)
    kill_log = build_kill_log(events, raw_states, game_id, series_id)
    kills_list: list[dict[str, Any]] = []
    for r in kill_log.itertuples(index=False):
        if pd.isna(r.x) or pd.isna(r.y):
            continue
        kills_list.append({
            "t": float(r.t_seconds),
            "time": str(r.time),
            "x": round(float(r.x), 1),
            "y": round(float(r.y), 1),
            "killer": str(r.killer),
            "victim": str(r.victim),
            "killer_label": str(r.killer_label),
            "victim_label": str(r.victim_label),
            "killer_side": str(r.killer_side),
            "link": str(r.link),
        })

    destroy_times: dict[str, float] = {}
    if objectives is not None and not objectives.empty:
        tw_df = objectives[(objectives["objective_family"] == "tower") & (objectives["action"] == "destroy")]
        for r in tw_df.itertuples(index=False):
            tid = str(r.objective_id)
            t_d = float(r.t_seconds)
            if tid not in destroy_times or t_d < destroy_times[tid]:
                destroy_times[tid] = t_d

    towers_list: list[dict[str, Any]] = []
    for tid, (tx, ty) in TOWER_POSITIONS.items():
        side = tid.split("-")[0]
        towers_list.append({
            "id": tid,
            "side": side,
            "x": float(tx),
            "y": float(ty),
            "destroyed_at": destroy_times.get(tid),
        })

    obj_events: list[dict[str, Any]] = []
    atakhan_pos: list[float] = [2550.0, 12450.0]
    if objectives is not None and not objectives.empty:
        for r in objectives.sort_values("t_seconds").itertuples(index=False):
            team_side = sides.get(str(r.team_id)) if pd.notna(r.team_id) else None
            if str(r.objective_family) == "atakhan" and pd.notna(getattr(r, "x", None)) and pd.notna(getattr(r, "y", None)):
                if float(r.x) > float(r.y):
                    atakhan_pos = [12450.0, 2550.0]
                else:
                    atakhan_pos = [2550.0, 12450.0]
            obj_events.append({
                "t": float(r.t_seconds),
                "family": str(r.objective_family),
                "id": str(r.objective_id),
                "action": str(r.action),
                "side": team_side,
            })

    return {
        "game_id": game_id,
        "series_id": series_id,
        "patch": str(game.get("patch", "")),
        "game_number": int(game.get("game_number", 1) or 1),
        "min_t": min_t,
        "max_t": max_t,
        "initial_t": init_t,
        "map_max": MAP_MAX,
        "max_walk_speed_ups": MAX_WALK_SPEED_UPS,
        "max_interp_gap_s": MAX_INTERP_GAP_S,
        "kill_window_s": KILL_WINDOW_S,
        "speeds": list(CANVAS_SPEEDS),
        "fountains": {k: [v[0], v[1]] for k, v in FOUNTAIN_POS.items()},
        "pits": {
            "dragon": [float(DRAGON_PIT[0]), float(DRAGON_PIT[1])],
            "baron": [float(BARON_PIT[0]), float(BARON_PIT[1])],
            "grub": [3550.0, 11400.0],
            "herald": [6450.0, 9550.0],
            "atakhan": atakhan_pos,
        },
        "teams": {
            "blue": side_name.get("blue", "Blue"),
            "red": side_name.get("red", "Red"),
        },
        "towers": towers_list,
        "objectives": obj_events,
        "kills": kills_list,
        "players": players,
        "timelines": timelines_dict,
        "annotations": annotations_list,
        "pattern_labels": pattern_labels,
        "highlight_player_id": str(highlight_player_id) if highlight_player_id is not None else None,
        "clip_window": [float(clip_window[0]), float(clip_window[1])] if clip_window is not None else None,
        "auto_play": bool(auto_play),
    }


def build_replay_component_html(payload: Mapping[str, Any], map_data_uri: str | None = None) -> str:
    """Build self-contained HTML5 canvas component (60fps requestAnimationFrame, no Streamlit reruns)."""
    uri = _load_map_image_data_uri() if map_data_uri is None else map_data_uri
    payload_json = json.dumps(payload, separators=(",", ":"))
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  body {{ margin: 0; padding: 6px 4px 14px 4px; background: transparent; color: #e6edf3; overflow-x: hidden; }}
  .toolbar {{
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
    background: #111822; border: 1px solid #263244; border-radius: 8px;
    padding: 8px 12px; margin-bottom: 10px;
  }}
  .btn {{
    background: #1c2736; color: #e6edf3; border: 1px solid #34465e;
    border-radius: 6px; padding: 5px 11px; font-size: 13px; font-weight: 600;
    cursor: pointer; user-select: none;
  }}
  .btn:hover {{ background: #263549; }}
  .btn.primary {{ background: #1f6feb; border-color: #388bfd; min-width: 82px; }}
  .btn.primary:hover {{ background: #388bfd; }}
  .btn.speed-active {{ background: #238636; border-color: #2ea043; color: #fff; }}
  .scrubber-wrap {{ flex: 1; min-width: 180px; display: flex; align-items: center; gap: 8px; }}
  #time-scrubber {{ width: 100%; accent-color: #388bfd; cursor: pointer; }}
  .time-badge {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13px; font-weight: 600; color: #f0f6fc; min-width: 175px; text-align: right;
  }}
  .main-grid {{
    display: grid; grid-template-columns: 560px minmax(320px, 1fr); gap: 14px; align-items: start;
  }}
  @media (max-width: 920px) {{
    .main-grid {{ grid-template-columns: 1fr; }}
  }}
  .canvas-card {{
    background: #070d14; border: 1px solid #263244; border-radius: 8px; padding: 8px;
    display: flex; flex-direction: column; align-items: center;
  }}
  #minimap-canvas {{
    width: 540px; height: 540px; max-width: 100%; aspect-ratio: 1 / 1;
    border-radius: 4px; display: block; background: #030a10;
  }}
  .interp-note {{
    margin-top: 6px; font-size: 12px; color: #8b949e;
    display: flex; justify-content: space-between; width: 100%; padding: 0 4px;
  }}
  .macro-callout {{
    width: 100%; margin-top: 8px; padding: 8px 10px;
    background: #111822; border: 1px solid #1f2a38; border-left: 4px solid #d29922; border-radius: 6px;
    font-size: 12px; line-height: 1.45; color: #c9d1d9;
  }}
  .macro-callout.active-neg {{
    background: #111822; border-color: #1f2a38; border-left-color: #f0a020;
  }}
  .macro-callout-title {{
    font-weight: 700; font-size: 13px; color: #ffc533; margin-bottom: 2px;
  }}
  #macro-callout-body {{ color: #c9d1d9; }}
  .wp-chart-wrap {{
    width: 100%; margin-top: 8px; padding-top: 6px; border-top: 1px solid #1f2a38;
  }}
  .wp-chart-header {{
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 4px;
    font-size: 12px; font-weight: 600; color: #c9d1d9; padding: 0 4px 4px 4px;
  }}
  .chart-legend {{
    display: flex; align-items: center; gap: 10px; font-size: 11px; color: #8b949e; padding: 0 4px 4px 4px; width: 100%;
  }}
  .legend-dot {{
    display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; vertical-align: middle;
  }}
  #wp-timeline-canvas {{
    width: 540px; height: 150px; max-width: 100%; display: block;
    background: #0b131e; border: 1px solid #1f2a38; border-radius: 4px; cursor: pointer;
  }}
  #gold-timeline-canvas {{
    width: 540px; height: 145px; max-width: 100%; display: block;
    background: #0b131e; border: 1px solid #1f2a38; border-radius: 4px; cursor: pointer;
  }}
  .side-panel {{
    display: flex; flex-direction: column; gap: 10px;
  }}
  .panel-card {{
    background: #111822; border: 1px solid #263244; border-radius: 8px; padding: 10px 12px;
  }}
  .panel-title {{
    font-size: 14px; font-weight: 700; margin: 0 0 6px 0; color: #f0f6fc;
    display: flex; justify-content: space-between; align-items: center;
  }}
  .gold-diff-banner {{
    display: flex; justify-content: space-between; align-items: baseline;
    padding: 6px 10px; border-radius: 6px; background: #0b131e; border: 1px solid #1f2a38;
    font-variant-numeric: tabular-nums;
  }}
  .gold-diff-main {{
    font-size: 18px; font-weight: 800; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }}
  .gold-diff-sub {{
    font-size: 11.5px; color: #8b949e; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }}
  table.stat-table {{
    width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums;
  }}
  table.stat-table th, table.stat-table td {{
    padding: 4px 6px; border-bottom: 1px solid #1f2a38; text-align: left; white-space: nowrap;
  }}
  table.stat-table th {{ color: #8b949e; font-weight: 600; }}
  .timers-box {{
    margin-top: 7px; font-size: 12px; line-height: 1.5; color: #c9d1d9;
    font-variant-numeric: tabular-nums;
  }}
  .hp-mini {{
    display: inline-block; width: 42px; height: 7px; background: #262c36;
    border-radius: 3px; overflow: hidden; vertical-align: middle; margin-right: 4px;
  }}
  .hp-mini-fill {{ height: 100%; display: block; }}
  .side-pill {{
    display: inline-block; padding: 1px 5px; border-radius: 4px; font-size: 10px; font-weight: 700;
  }}
  .side-blue {{ background: rgba(31, 119, 180, 0.25); color: #6bb8ff; border: 1px solid #1f77b4; }}
  .side-red {{ background: rgba(214, 39, 40, 0.25); color: #ff7b7b; border: 1px solid #d62728; }}
</style>
</head>
<body>
  <div class="toolbar">
    <button id="play-pause-btn" class="btn primary" type="button">\u25b6 Play</button>
    <button id="step-b15" class="btn" type="button">-15s</button>
    <button id="step-b3" class="btn" type="button">-3s</button>
    <button id="step-f3" class="btn" type="button">+3s</button>
    <button id="step-f15" class="btn" type="button">+15s</button>
    <div id="speed-buttons" style="display:flex;gap:4px;">
      <button class="btn speed-btn speed-active" data-speed="1" type="button">1x</button>
      <button class="btn speed-btn" data-speed="2" type="button">2x</button>
      <button class="btn speed-btn" data-speed="4" type="button">4x</button>
      <button class="btn speed-btn" data-speed="8" type="button">8x</button>
    </div>
    <div class="scrubber-wrap">
      <input id="time-scrubber" type="range" step="0.05" />
    </div>
    <div id="time-display" class="time-badge">00:00 (0.0s) | Paused</div>
  </div>

  <div class="main-grid">
    <div class="canvas-card">
      <canvas id="minimap-canvas" width="540" height="540"></canvas>
      <div class="interp-note" style="align-items:center;">
        <span>Wheel: zoom at cursor | drag: pan | double-click: reset</span>
        <button id="zoom-reset-btn" class="btn" type="button">Reset zoom (1.0x)</button>
      </div>
      <div id="kill-feed" class="timers-box" style="width:100%;padding:0 4px;max-height:112px;overflow-y:auto;position:static;"></div>
      <div class="interp-note">
        <span>Movement between samples is interpolated.</span>
        <span id="deep-link-code" style="font-family:monospace;color:#6bb8ff;"></span>
      </div>
      <div class="panel-card" style="width:100%;margin-top:8px;">
        <div class="panel-title">Objectives</div>
        <table class="stat-table">
          <thead>
            <tr>
              <th>Objective</th>
              <th id="th-blue">Blue</th>
              <th id="th-red">Red</th>
            </tr>
          </thead>
          <tbody id="objectives-tbody"></tbody>
        </table>
        <div id="objective-timers" class="timers-box"></div>
      </div>
    </div>

    <div class="side-panel">
      <div id="macro-callout-banner" class="macro-callout" style="margin-top:0;">
        <div id="macro-callout-title" class="macro-callout-title">Detected Macro Ideas (On-Screen Live Feed)</div>
        <div id="macro-callout-body">Scrub or play to see active macro patterns and coaching callouts on screen.</div>
      </div>

      <div class="panel-card">
        <div class="wp-chart-header" style="padding-top:0;">
          <span id="wp-chart-title">Blue win probability (model estimate)</span>
          <span id="wp-current-val" style="font-family:monospace;color:#6bb8ff;">--</span>
        </div>
        <div id="wp-legend" class="chart-legend">
          <span><span class="legend-dot" style="background:#388bfd;"></span>Blue WP (&gt;50% Blue lead)</span>
          <span><span class="legend-dot" style="background:#f85149;"></span>Red WP (&lt;50% Red lead)</span>
          <span style="border-bottom:1px dashed #e6edf3;padding-bottom:1px;">50% reference line</span>
        </div>
        <canvas id="wp-timeline-canvas" width="540" height="150"></canvas>
        <div id="wp-annotation-info" class="interp-note" style="margin-top:4px;"></div>
      </div>

      <div class="panel-card" id="team-gold-diff-card">
        <div class="panel-title">
          <span id="gold-chart-title">Team gold difference (Blue minus Red)</span>
          <span id="team-gold-leader-pill" class="side-pill side-blue">EVEN</span>
        </div>
        <div class="gold-diff-banner" style="margin-bottom:6px;">
          <span id="team-gold-diff-val" class="gold-diff-main">0 g</span>
          <span id="team-gold-totals" class="gold-diff-sub">Blue 0 | Red 0</span>
          <span id="gold-chart-current-val" style="display:none;">0 g</span>
        </div>
        <div id="gold-legend" class="chart-legend">
          <span><span class="legend-dot" style="background:#388bfd;"></span>Blue gold lead (&gt; 0)</span>
          <span><span class="legend-dot" style="background:#f85149;"></span>Red gold lead (&lt; 0)</span>
          <span style="border-bottom:1px dashed #e6edf3;padding-bottom:1px;">0 g reference line</span>
        </div>
        <canvas id="gold-timeline-canvas" width="540" height="145"></canvas>
      </div>
    </div>
  </div>

  <div class="panel-card" id="bottom-players-card" style="margin-top:10px;">
    <div class="panel-title">Players</div>
    <table class="stat-table">
      <thead>
        <tr>
          <th>Role</th>
          <th>Champion</th>
          <th>Player</th>
          <th>Side</th>
          <th>Lv</th>
          <th>HP</th>
          <th>Gold</th>
          <th>State</th>
        </tr>
      </thead>
      <tbody id="players-tbody"></tbody>
    </table>
  </div>

<script>
(function() {{
  const DATA = {payload_json};
  const MAP_URI = "{uri}";
  const MAP_MAX = DATA.map_max || 15000;
  const MAX_SPEED_UPS = DATA.max_walk_speed_ups || 600.0;
  const MAX_GAP_S = DATA.max_interp_gap_s || 10.0;
  const KILL_WINDOW_S = DATA.kill_window_s || 15.0;
  const PATTERN_LABELS = DATA.pattern_labels || {{}};

  const canvas = document.getElementById("minimap-canvas");
  const ctx = canvas.getContext("2d");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const CSS_SIZE = 540;
  canvas.width = CSS_SIZE * dpr;
  canvas.height = CSS_SIZE * dpr;
  ctx.scale(dpr, dpr);

  const wpCanvas = document.getElementById("wp-timeline-canvas");
  const wpCtx = wpCanvas.getContext("2d");
  const WP_W = 540;
  const WP_H = 150;
  wpCanvas.width = WP_W * dpr;
  wpCanvas.height = WP_H * dpr;
  wpCtx.scale(dpr, dpr);

  const goldCanvas = document.getElementById("gold-timeline-canvas");
  const goldCtx = goldCanvas.getContext("2d");
  const GOLD_W = 540;
  const GOLD_H = 145;
  goldCanvas.width = GOLD_W * dpr;
  goldCanvas.height = GOLD_H * dpr;
  goldCtx.scale(dpr, dpr);

  const wpCurrentVal = document.getElementById("wp-current-val");
  const wpAnnotationInfo = document.getElementById("wp-annotation-info");
  const macroCalloutBanner = document.getElementById("macro-callout-banner");
  const macroCalloutTitle = document.getElementById("macro-callout-title");
  const macroCalloutBody = document.getElementById("macro-callout-body");
  const goldChartCurrentVal = document.getElementById("gold-chart-current-val");
  const teamGoldDiffVal = document.getElementById("team-gold-diff-val");
  const teamGoldTotals = document.getElementById("team-gold-totals");
  const teamGoldLeaderPill = document.getElementById("team-gold-leader-pill");

  const wpSeries = (DATA.timelines && Array.isArray(DATA.timelines.wp_blue)) ? DATA.timelines.wp_blue : [];
  const goldSeries = (DATA.timelines && Array.isArray(DATA.timelines.gold_diff)) ? DATA.timelines.gold_diff : [];
  const annotations = Array.isArray(DATA.annotations) ? DATA.annotations : [];
  const playerById = {{}};
  DATA.players.forEach(function(p) {{ playerById[String(p.player_id)] = p; }});

  let maxAbsGoldDiff = 5000.0;
  for (let i = 0; i < goldSeries.length; i++) {{
    const av = Math.abs(Number(goldSeries[i][1]) || 0);
    if (av > maxAbsGoldDiff) maxAbsGoldDiff = av;
  }}
  maxAbsGoldDiff = Math.ceil(maxAbsGoldDiff / 1000.0) * 1000.0;

  const playBtn = document.getElementById("play-pause-btn");
  const scrubber = document.getElementById("time-scrubber");
  const timeDisplay = document.getElementById("time-display");
  const deepLinkCode = document.getElementById("deep-link-code");
  const objTbody = document.getElementById("objectives-tbody");
  const objTimers = document.getElementById("objective-timers");
  const playersTbody = document.getElementById("players-tbody");

  document.getElementById("th-blue").textContent = "Blue (" + DATA.teams.blue + ")";
  document.getElementById("th-red").textContent = "Red (" + DATA.teams.red + ")";

  scrubber.min = String(DATA.min_t);
  scrubber.max = String(DATA.max_t);
  scrubber.value = String(DATA.initial_t);

  const state = {{
    currentT: Number(DATA.initial_t),
    isPlaying: Boolean(DATA.auto_play),
    speed: 1,
    lastRafTs: null,
    lastDomUpdateTs: 0,
    fps: 60,
    frameCount: 0,
    lastFramePlayers: [],
    currentWpBlue: null,
    currentGoldDiff: 0,
    currentBlueGold: 0,
    currentRedGold: 0,
    objectiveMarkers: {{}},
    activeMacroIdeas: [],
    selectedAnnotation: null,
    zoom: 1, panX: 0, panY: 0,
    highlightPlayerId: DATA.highlight_player_id ? String(DATA.highlight_player_id) : null,
    clipWindow: Array.isArray(DATA.clip_window) && DATA.clip_window.length === 2 ? [Number(DATA.clip_window[0]), Number(DATA.clip_window[1])] : null,
  }};
  window.__replayState = state;
  window.__replayData = DATA;
  if (state.isPlaying) {{
    playBtn.textContent = "\u23f8 Pause";
  }}

  const mapImg = new Image();
  let mapLoaded = false;
  if (MAP_URI) {{
    mapImg.onload = function() {{ mapLoaded = true; renderFrame(true); }};
    mapImg.src = MAP_URI;
  }}

  function fmtTime(sec) {{
    const s = Math.max(0, Math.round(Number(sec) || 0));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return String(m).padStart(2, "0") + ":" + String(r).padStart(2, "0");
  }}

  function fmtSignedGold(g) {{
    const v = Math.round(Number(g) || 0);
    if (v > 0) return "Blue +" + v.toLocaleString() + " g";
    if (v < 0) return "Red +" + Math.abs(v).toLocaleString() + " g";
    return "Even (0 g)";
  }}

  // View transform: only positions/map extents scale with zoom; dot/line/font sizes stay in screen px.
  function toCanvasX(wx) {{ return (wx / MAP_MAX) * CSS_SIZE * state.zoom + state.panX; }}
  function toCanvasY(wy) {{ return ((MAP_MAX - wy) / MAP_MAX) * CSS_SIZE * state.zoom + state.panY; }}
  const DOT_R_ALIVE = 5.5, DOT_R_DEAD = 4.8;
  window.__aliveDotRadius = function() {{ return DOT_R_ALIVE; }};
  function clampPan() {{
    const lo = CSS_SIZE * (1 - state.zoom);
    state.panX = Math.max(lo, Math.min(0, state.panX));
    state.panY = Math.max(lo, Math.min(0, state.panY));
  }}
  function setZoom(z2, mx, my) {{
    z2 = Math.max(1, Math.min(6, z2));
    const k = z2 / state.zoom;
    state.panX = mx - (mx - state.panX) * k;
    state.panY = my - (my - state.panY) * k;
    state.zoom = z2;
    clampPan();
    zoomBtn.textContent = "Reset zoom (" + z2.toFixed(1) + "x)";
    renderFrame(false);
  }}
  const zoomBtn = document.getElementById("zoom-reset-btn");
  const killFeed = document.getElementById("kill-feed");
  function canvasPt(e) {{
    const r = canvas.getBoundingClientRect();
    return [(e.clientX - r.left) * CSS_SIZE / r.width, (e.clientY - r.top) * CSS_SIZE / r.height];
  }}
  function resetZoom() {{ state.panX = 0; state.panY = 0; setZoom(1, 0, 0); }}
  canvas.addEventListener("wheel", function(e) {{
    e.preventDefault();
    const pt = canvasPt(e);
    setZoom(state.zoom * Math.exp(-e.deltaY * 0.0015), pt[0], pt[1]);
  }}, {{ passive: false }});
  let dragLast = null;
  canvas.addEventListener("mousedown", function(e) {{ dragLast = canvasPt(e); }});
  window.addEventListener("mouseup", function() {{ dragLast = null; }});
  window.addEventListener("mousemove", function(e) {{
    if (!dragLast || state.zoom <= 1) return;
    const pt = canvasPt(e);
    state.panX += pt[0] - dragLast[0];
    state.panY += pt[1] - dragLast[1];
    dragLast = pt;
    clampPan();
    renderFrame(false);
  }});
  canvas.addEventListener("dblclick", resetZoom);
  zoomBtn.addEventListener("click", resetZoom);
  window.__setZoom = setZoom;

  function patternMeta(patId) {{
    const key = String(patId || "");
    if (PATTERN_LABELS[key]) return PATTERN_LABELS[key];
    return {{ title: key.replace(/_/g, " "), rule: "", source_tag: "pattern" }};
  }}

  function computeObjectiveMarkerStates(t) {{
    const tf = Number(t) || 0;
    const defaultFirst = {{ dragon: 300.0, grub: 360.0, herald: 960.0, atakhan: 1200.0, baron: 1500.0 }};
    const respawnCd = {{ dragon: 300.0, baron: 360.0 }};
    const objEv = DATA.objectives || [];

    const heraldSpawns = [];
    const baronSpawns = [];
    for (let i = 0; i < objEv.length; i++) {{
      const e = objEv[i];
      if (e.action === "spawn") {{
        if (e.family === "herald") heraldSpawns.push(Number(e.t));
        else if (e.family === "baron") baronSpawns.push(Number(e.t));
      }}
    }}
    heraldSpawns.sort(function(a, b) {{ return a - b; }});
    baronSpawns.sort(function(a, b) {{ return a - b; }});
    const firstHeraldT = heraldSpawns.length ? heraldSpawns[0] : 895.0;
    const firstBaronT = baronSpawns.length ? baronSpawns[0] : 1500.0;

    const out = {{}};
    const famMap = {{
      dragon: ["dragon", "elder_dragon"],
      baron: ["baron"],
      herald: ["herald"],
      atakhan: ["atakhan"],
    }};

    Object.keys(famMap).forEach(function(key) {{
      const fams = famMap[key];
      const spawns = [];
      const kills = [];
      for (let i = 0; i < objEv.length; i++) {{
        const e = objEv[i];
        if (fams.indexOf(e.family) === -1) continue;
        if (e.action === "spawn") spawns.push(Number(e.t));
        else if (e.action === "kill") kills.push(Number(e.t));
      }}
      spawns.sort(function(a, b) {{ return a - b; }});
      kills.sort(function(a, b) {{ return a - b; }});
      const pastS = spawns.filter(function(s) {{ return s <= tf + 1e-6; }});
      const futS = spawns.filter(function(s) {{ return s > tf + 1e-6; }});
      const pastK = kills.filter(function(k) {{ return k <= tf + 1e-6; }});

      if (pastS.length === 0) {{
        const targetT = futS.length ? futS[0] : defaultFirst[key];
        const cd = Math.max(0.0, targetT - tf);
        out[key] = {{ state: "not_spawned", countdown_s: Number(cd.toFixed(2)), timer_text: fmtTime(cd), next_spawn_t: targetT }};
        return;
      }}
      const lastS = pastS[pastS.length - 1];
      const lastK = pastK.length ? pastK[pastK.length - 1] : -1.0;
      const despawned = (key === "herald" && tf >= firstBaronT && lastK < lastS);
      if (lastK < lastS && !despawned) {{
        out[key] = {{ state: "alive", countdown_s: 0.0, timer_text: "ALIVE", spawned_at: lastS }};
      }} else if (futS.length > 0) {{
        const cd = Math.max(0.0, futS[0] - tf);
        out[key] = {{ state: "dead", countdown_s: Number(cd.toFixed(2)), timer_text: fmtTime(cd), next_spawn_t: futS[0] }};
      }} else if (respawnCd[key] !== undefined && lastK >= lastS) {{
        const estNext = lastK + respawnCd[key];
        const cd = Math.max(0.0, estNext - tf);
        out[key] = {{ state: "dead", countdown_s: Number(cd.toFixed(2)), timer_text: fmtTime(cd), next_spawn_t: estNext }};
      }} else {{
        out[key] = {{ state: "dead", countdown_s: null, timer_text: "CLEARED", next_spawn_t: null }};
      }}
    }});

    // Void Grubs (waves of 3)
    const gSpawns = [];
    const gKills = [];
    for (let i = 0; i < objEv.length; i++) {{
      const e = objEv[i];
      if (e.family !== "grub") continue;
      if (e.action === "spawn") gSpawns.push(Number(e.t));
      else if (e.action === "kill") gKills.push(Number(e.t));
    }}
    gSpawns.sort(function(a, b) {{ return a - b; }});
    gKills.sort(function(a, b) {{ return a - b; }});
    const waves = [];
    for (let i = 0; i < gSpawns.length; i++) {{
      const gs = gSpawns[i];
      if (waves.length === 0 || (gs - waves[waves.length - 1][0]) > 5.0) {{
        waves.push([gs, 1]);
      }} else {{
        waves[waves.length - 1][1] += 1;
      }}
    }}
    const pastW = waves.filter(function(w) {{ return w[0] <= tf + 1e-6; }});
    const futW = waves.filter(function(w) {{ return w[0] > tf + 1e-6; }});
    if (pastW.length === 0) {{
      const targetT = futW.length ? futW[0][0] : defaultFirst.grub;
      const cd = Math.max(0.0, targetT - tf);
      out.grub = {{ state: "not_spawned", countdown_s: Number(cd.toFixed(2)), timer_text: fmtTime(cd), next_spawn_t: targetT, alive_count: 0 }};
    }} else {{
      const wLast = pastW[pastW.length - 1];
      const wT = wLast[0], wCnt = wLast[1];
      let killsSince = 0;
      for (let i = 0; i < gKills.length; i++) {{
        if (gKills[i] >= wT && gKills[i] <= tf + 1e-6) killsSince++;
      }}
      const aliveCnt = (tf >= firstHeraldT && futW.length === 0 && killsSince < wCnt && tf > wT + 240.0)
        ? 0
        : Math.max(0, wCnt - killsSince);
      if (aliveCnt > 0) {{
        out.grub = {{ state: "alive", countdown_s: 0.0, timer_text: "ALIVE (" + aliveCnt + "/" + wCnt + ")", spawned_at: wT, alive_count: aliveCnt }};
      }} else if (futW.length > 0) {{
        const cd = Math.max(0.0, futW[0][0] - tf);
        out.grub = {{ state: "dead", countdown_s: Number(cd.toFixed(2)), timer_text: fmtTime(cd), next_spawn_t: futW[0][0], alive_count: 0 }};
      }} else {{
        out.grub = {{ state: "dead", countdown_s: null, timer_text: "CLEARED", next_spawn_t: null, alive_count: 0 }};
      }}
    }}
    return out;
  }}
  window.__getObjectiveMarkerStates = computeObjectiveMarkerStates;

  function interpolateWpAt(series, t) {{
    if (!series || series.length === 0) return null;
    const n = series.length;
    if (t <= series[0][0]) return Number(series[0][1]);
    if (t >= series[n - 1][0]) return Number(series[n - 1][1]);
    let lo = 0, hi = n - 1;
    while (lo + 1 < hi) {{
      const mid = (lo + hi) >> 1;
      if (series[mid][0] <= t) lo = mid;
      else hi = mid;
    }}
    const t0 = Number(series[lo][0]), v0 = Number(series[lo][1]);
    const t1 = Number(series[lo + 1][0]), v1 = Number(series[lo + 1][1]);
    const dt = t1 - t0;
    const alpha = dt > 0 ? ((t - t0) / dt) : 0.0;
    return v0 + alpha * (v1 - v0);
  }}
  window.__interpolateWpAt = interpolateWpAt;

  function renderWpChart(t) {{
    wpCtx.clearRect(0, 0, WP_W, WP_H);
    wpCtx.fillStyle = "#0b131e";
    wpCtx.fillRect(0, 0, WP_W, WP_H);

    const padL = 36, padR = 12, padT = 12, padB = 22;
    const plotW = WP_W - padL - padR;
    const plotH = WP_H - padT - padB;
    const spanT = Math.max(1.0, DATA.max_t - DATA.min_t);
    function tToX(sec) {{
      return padL + Math.max(0, Math.min(1, (sec - DATA.min_t) / spanT)) * plotW;
    }}
    function wpToY(wp) {{
      return padT + (1.0 - Math.max(0, Math.min(1, wp))) * plotH;
    }}
    const y50 = wpToY(0.5);

    // Grid & 50% reference line
    wpCtx.save();
    wpCtx.strokeStyle = "#1f2a38";
    wpCtx.lineWidth = 1;
    [0.0, 0.25, 0.5, 0.75, 1.0].forEach(function(lvl) {{
      const gy = wpToY(lvl);
      wpCtx.beginPath();
      if (lvl === 0.5) {{
        wpCtx.strokeStyle = "rgba(230, 237, 243, 0.65)";
        wpCtx.setLineDash([4, 4]);
      }} else {{
        wpCtx.strokeStyle = "#1f2a38";
        wpCtx.setLineDash([]);
      }}
      wpCtx.moveTo(padL, gy);
      wpCtx.lineTo(padL + plotW, gy);
      wpCtx.stroke();
    }});
    wpCtx.setLineDash([]);
    wpCtx.fillStyle = "#8b949e";
    wpCtx.font = "10px sans-serif";
    wpCtx.textAlign = "right";
    wpCtx.textBaseline = "middle";
    wpCtx.fillText("100%", padL - 5, wpToY(1.0));
    wpCtx.fillText("50%", padL - 5, y50);
    wpCtx.fillText("0%", padL - 5, wpToY(0.0));
    wpCtx.textAlign = "left";
    wpCtx.textBaseline = "bottom";
    wpCtx.fillText(fmtTime(DATA.min_t), padL, WP_H - 3);
    wpCtx.textAlign = "center";
    wpCtx.fillText(fmtTime(0.5 * (DATA.min_t + DATA.max_t)), padL + plotW * 0.5, WP_H - 3);
    wpCtx.textAlign = "right";
    wpCtx.fillText(fmtTime(DATA.max_t), padL + plotW, WP_H - 3);
    wpCtx.restore();

    // Shade Blue lead above 50% and Red lead below 50% + draw both team WP curves
    if (wpSeries.length > 1) {{
      // Blue > 50% area clip
      wpCtx.save();
      wpCtx.beginPath();
      wpCtx.rect(padL, padT, plotW, y50 - padT);
      wpCtx.clip();
      wpCtx.fillStyle = "rgba(56, 139, 253, 0.24)";
      wpCtx.beginPath();
      wpCtx.moveTo(tToX(wpSeries[0][0]), y50);
      for (let i = 0; i < wpSeries.length; i++) {{
        wpCtx.lineTo(tToX(wpSeries[i][0]), wpToY(wpSeries[i][1]));
      }}
      wpCtx.lineTo(tToX(wpSeries[wpSeries.length - 1][0]), y50);
      wpCtx.closePath();
      wpCtx.fill();
      wpCtx.restore();

      // Red > 50% (Blue < 50%) area clip
      wpCtx.save();
      wpCtx.beginPath();
      wpCtx.rect(padL, y50, plotW, (padT + plotH) - y50);
      wpCtx.clip();
      wpCtx.fillStyle = "rgba(248, 81, 73, 0.24)";
      wpCtx.beginPath();
      wpCtx.moveTo(tToX(wpSeries[0][0]), y50);
      for (let i = 0; i < wpSeries.length; i++) {{
        wpCtx.lineTo(tToX(wpSeries[i][0]), wpToY(wpSeries[i][1]));
      }}
      wpCtx.lineTo(tToX(wpSeries[wpSeries.length - 1][0]), y50);
      wpCtx.closePath();
      wpCtx.fill();
      wpCtx.restore();

      // Red WP line (1 - wp_blue)
      wpCtx.save();
      wpCtx.strokeStyle = "rgba(248, 81, 73, 0.80)";
      wpCtx.lineWidth = 1.4;
      wpCtx.beginPath();
      for (let i = 0; i < wpSeries.length; i++) {{
        const px = tToX(wpSeries[i][0]);
        const py = wpToY(1.0 - Number(wpSeries[i][1]));
        if (i === 0) wpCtx.moveTo(px, py);
        else wpCtx.lineTo(px, py);
      }}
      wpCtx.stroke();
      wpCtx.restore();

      // Blue WP line
      wpCtx.save();
      wpCtx.strokeStyle = "#388bfd";
      wpCtx.lineWidth = 2.0;
      wpCtx.beginPath();
      for (let i = 0; i < wpSeries.length; i++) {{
        const px = tToX(wpSeries[i][0]);
        const py = wpToY(wpSeries[i][1]);
        if (i === 0) wpCtx.moveTo(px, py);
        else wpCtx.lineTo(px, py);
      }}
      wpCtx.stroke();
      wpCtx.restore();
    }}

    // Annotations: [t_start, t_end, label, player_id, value_60s]
    let activeAnn = state.selectedAnnotation;
    if (activeAnn && (t < Number(activeAnn[0]) - 0.5 || t > Number(activeAnn[1]) + 0.5)) {{
      activeAnn = null;
    }}
    const currentAnns = [];
    for (let i = 0; i < annotations.length; i++) {{
      const a = annotations[i];
      if (!Array.isArray(a) || a.length < 2) continue;
      const t0 = Number(a[0]);
      const t1 = Number(a[1]);
      const ax0 = tToX(t0);
      const ax1 = tToX(t1);
      const val60 = a.length >= 5 ? Number(a[4]) : 0.0;
      const isCurrent = (t >= t0 && t <= t1);
      if (isCurrent) {{
        currentAnns.push(a);
        if (!activeAnn || val60 < Number(activeAnn[4] || 0)) {{
          activeAnn = a;
        }}
      }}
      wpCtx.save();
      wpCtx.fillStyle = isCurrent ? "rgba(248, 81, 73, 0.25)" : "rgba(210, 153, 34, 0.10)";
      wpCtx.fillRect(Math.min(ax0, ax1), padT, Math.max(2, Math.abs(ax1 - ax0)), plotH);
      const markY = padT + 4;
      wpCtx.fillStyle = val60 < 0 ? "#f85149" : "#d29922";
      wpCtx.strokeStyle = (activeAnn === a) ? "#ffffff" : "#0b131e";
      wpCtx.lineWidth = (activeAnn === a) ? 1.5 : 0.8;
      wpCtx.beginPath();
      wpCtx.arc(ax0, markY, (activeAnn === a) ? 3.8 : 2.8, 0, Math.PI * 2);
      wpCtx.fill();
      wpCtx.stroke();
      wpCtx.restore();
    }}
    state.activeMacroIdeas = currentAnns;

    if (wpAnnotationInfo) {{
      if (activeAnn) {{
        const pInfo = playerById[String(activeAnn[3])];
        const pLabel = pInfo ? (pInfo.player_name + " (" + pInfo.role.toUpperCase() + " " + pInfo.champion + ")") : ("player " + String(activeAnn[3]));
        const meta = patternMeta(activeAnn[2]);
        const vPts = (Number(activeAnn[4] || 0) * 100.0);
        const vSign = vPts >= 0 ? "+" : "";
        wpAnnotationInfo.textContent =
          "Window [" + fmtTime(Number(activeAnn[0])) + "\u2013" + fmtTime(Number(activeAnn[1])) + "] " +
          meta.title + " (" + String(activeAnn[2]) + ") \u2014 " + pLabel +
          " | WP change in this window (60s): " + vSign + vPts.toFixed(1) + " WP pts (association, not cause)";
        if (macroCalloutBanner) {{
          macroCalloutBanner.className = "macro-callout active-neg";
          macroCalloutTitle.textContent = "Detected Macro Idea: " + meta.title + " [" + fmtTime(Number(activeAnn[0])) + "\u2013" + fmtTime(Number(activeAnn[1])) + "]";
          macroCalloutBody.textContent =
            pLabel + " | " + (meta.rule ? ("Rule: " + meta.rule + " | ") : "") +
            "WP change in this window (60s): " + vSign + vPts.toFixed(1) + " WP pts (association, not cause)";
        }}
      }} else if (annotations.length > 0) {{
        wpAnnotationInfo.textContent =
          "Pattern marks (" + annotations.length + "): click a mark on the WP timeline to jump to that moment (values show WP change in this window, not cause).";
        if (macroCalloutBanner) {{
          macroCalloutBanner.className = "macro-callout";
          macroCalloutTitle.textContent = "Detected Macro Ideas (" + annotations.length + " in this game)";
          macroCalloutBody.textContent = "No macro pattern active at " + fmtTime(t) + " \u2014 click any mark on the WP timeline or play forward to view on-screen callouts.";
        }}
      }} else {{
        wpAnnotationInfo.textContent = "";
      }}
    }}

    // Playhead synced to playback
    const phX = tToX(t);
    wpCtx.save();
    wpCtx.strokeStyle = "#f0f6fc";
    wpCtx.lineWidth = 1.5;
    wpCtx.beginPath();
    wpCtx.moveTo(phX, padT);
    wpCtx.lineTo(phX, padT + plotH);
    wpCtx.stroke();

    const curWp = interpolateWpAt(wpSeries, t);
    state.currentWpBlue = curWp;
    if (curWp !== null) {{
      const phYBlue = wpToY(curWp);
      const phYRed = wpToY(1.0 - curWp);
      wpCtx.fillStyle = "#f85149";
      wpCtx.strokeStyle = "#ffffff";
      wpCtx.lineWidth = 1.2;
      wpCtx.beginPath();
      wpCtx.arc(phX, phYRed, 3.0, 0, Math.PI * 2);
      wpCtx.fill();
      wpCtx.stroke();

      wpCtx.fillStyle = "#388bfd";
      wpCtx.strokeStyle = "#ffffff";
      wpCtx.lineWidth = 1.5;
      wpCtx.beginPath();
      wpCtx.arc(phX, phYBlue, 3.8, 0, Math.PI * 2);
      wpCtx.fill();
      wpCtx.stroke();
    }}
    wpCtx.restore();
  }}

  function renderGoldChart(t) {{
    goldCtx.clearRect(0, 0, GOLD_W, GOLD_H);
    goldCtx.fillStyle = "#0b131e";
    goldCtx.fillRect(0, 0, GOLD_W, GOLD_H);

    const padL = 42, padR = 12, padT = 12, padB = 22;
    const plotW = GOLD_W - padL - padR;
    const plotH = GOLD_H - padT - padB;
    const spanT = Math.max(1.0, DATA.max_t - DATA.min_t);
    function tToX(sec) {{
      return padL + Math.max(0, Math.min(1, (sec - DATA.min_t) / spanT)) * plotW;
    }}
    function gToY(g) {{
      const norm = Math.max(-1.0, Math.min(1.0, (Number(g) || 0) / maxAbsGoldDiff));
      return padT + (0.5 - 0.5 * norm) * plotH;
    }}
    const y0 = gToY(0.0);

    // Grid & 0g reference line
    goldCtx.save();
    [-maxAbsGoldDiff, 0.0, maxAbsGoldDiff].forEach(function(lvl) {{
      const gy = gToY(lvl);
      goldCtx.beginPath();
      if (lvl === 0.0) {{
        goldCtx.strokeStyle = "rgba(230, 237, 243, 0.65)";
        goldCtx.setLineDash([4, 4]);
      }} else {{
        goldCtx.strokeStyle = "#1f2a38";
        goldCtx.setLineDash([]);
      }}
      goldCtx.moveTo(padL, gy);
      goldCtx.lineTo(padL + plotW, gy);
      goldCtx.stroke();
    }});
    goldCtx.setLineDash([]);
    goldCtx.fillStyle = "#8b949e";
    goldCtx.font = "10px sans-serif";
    goldCtx.textAlign = "right";
    goldCtx.textBaseline = "middle";
    goldCtx.fillText("+" + Math.round(maxAbsGoldDiff / 1000) + "k", padL - 5, gToY(maxAbsGoldDiff));
    goldCtx.fillText("0", padL - 5, y0);
    goldCtx.fillText("-" + Math.round(maxAbsGoldDiff / 1000) + "k", padL - 5, gToY(-maxAbsGoldDiff));
    goldCtx.textAlign = "left";
    goldCtx.textBaseline = "bottom";
    goldCtx.fillText(fmtTime(DATA.min_t), padL, GOLD_H - 3);
    goldCtx.textAlign = "center";
    goldCtx.fillText(fmtTime(0.5 * (DATA.min_t + DATA.max_t)), padL + plotW * 0.5, GOLD_H - 3);
    goldCtx.textAlign = "right";
    goldCtx.fillText(fmtTime(DATA.max_t), padL + plotW, GOLD_H - 3);
    goldCtx.restore();

    if (goldSeries.length > 1) {{
      // Blue lead (> 0) shaded area
      goldCtx.save();
      goldCtx.beginPath();
      goldCtx.rect(padL, padT, plotW, y0 - padT);
      goldCtx.clip();
      goldCtx.fillStyle = "rgba(56, 139, 253, 0.28)";
      goldCtx.beginPath();
      goldCtx.moveTo(tToX(goldSeries[0][0]), y0);
      for (let i = 0; i < goldSeries.length; i++) {{
        goldCtx.lineTo(tToX(goldSeries[i][0]), gToY(goldSeries[i][1]));
      }}
      goldCtx.lineTo(tToX(goldSeries[goldSeries.length - 1][0]), y0);
      goldCtx.closePath();
      goldCtx.fill();
      goldCtx.strokeStyle = "#388bfd";
      goldCtx.lineWidth = 2.0;
      goldCtx.beginPath();
      for (let i = 0; i < goldSeries.length; i++) {{
        const px = tToX(goldSeries[i][0]), py = gToY(goldSeries[i][1]);
        if (i === 0) goldCtx.moveTo(px, py);
        else goldCtx.lineTo(px, py);
      }}
      goldCtx.stroke();
      goldCtx.restore();

      // Red lead (< 0) shaded area
      goldCtx.save();
      goldCtx.beginPath();
      goldCtx.rect(padL, y0, plotW, (padT + plotH) - y0);
      goldCtx.clip();
      goldCtx.fillStyle = "rgba(248, 81, 73, 0.28)";
      goldCtx.beginPath();
      goldCtx.moveTo(tToX(goldSeries[0][0]), y0);
      for (let i = 0; i < goldSeries.length; i++) {{
        goldCtx.lineTo(tToX(goldSeries[i][0]), gToY(goldSeries[i][1]));
      }}
      goldCtx.lineTo(tToX(goldSeries[goldSeries.length - 1][0]), y0);
      goldCtx.closePath();
      goldCtx.fill();
      goldCtx.strokeStyle = "#f85149";
      goldCtx.lineWidth = 2.0;
      goldCtx.beginPath();
      for (let i = 0; i < goldSeries.length; i++) {{
        const px = tToX(goldSeries[i][0]), py = gToY(goldSeries[i][1]);
        if (i === 0) goldCtx.moveTo(px, py);
        else goldCtx.lineTo(px, py);
      }}
      goldCtx.stroke();
      goldCtx.restore();
    }}

    // Playhead synced to playback
    const phX = tToX(t);
    goldCtx.save();
    goldCtx.strokeStyle = "#f0f6fc";
    goldCtx.lineWidth = 1.5;
    goldCtx.beginPath();
    goldCtx.moveTo(phX, padT);
    goldCtx.lineTo(phX, padT + plotH);
    goldCtx.stroke();

    const curG = state.currentGoldDiff;
    const phY = gToY(curG);
    goldCtx.fillStyle = curG >= 0 ? "#388bfd" : "#f85149";
    goldCtx.strokeStyle = "#ffffff";
    goldCtx.lineWidth = 1.5;
    goldCtx.beginPath();
    goldCtx.arc(phX, phY, 3.8, 0, Math.PI * 2);
    goldCtx.fill();
    goldCtx.stroke();
    goldCtx.restore();
  }}

  function interpolatePlayerAt(samples, t) {{
    if (!samples || samples.length === 0) {{
      return {{ t: t, x: 0, y: 0, alive: false, hp_pct: 0, level: 1, gold: 0, net_worth: 0, position_unknown: true, mode: "unknown" }};
    }}
    const n = samples.length;
    if (t <= samples[0].t) {{
      const s0 = samples[0];
      return {{
        t: t, x: s0.x, y: s0.y, alive: s0.alive, hp_pct: s0.hp_pct,
        level: s0.level, gold: s0.gold, net_worth: (s0.net_worth !== undefined ? s0.net_worth : s0.gold),
        position_unknown: false, mode: s0.alive ? "clamp" : "dead"
      }};
    }}
    if (t >= samples[n - 1].t) {{
      const sl = samples[n - 1];
      return {{
        t: t, x: sl.x, y: sl.y, alive: sl.alive, hp_pct: sl.hp_pct,
        level: sl.level, gold: sl.gold, net_worth: (sl.net_worth !== undefined ? sl.net_worth : sl.gold),
        position_unknown: false, mode: sl.alive ? "clamp" : "dead"
      }};
    }}
    let lo = 0, hi = n - 1;
    while (lo + 1 < hi) {{
      const mid = (lo + hi) >> 1;
      if (samples[mid].t <= t) lo = mid;
      else hi = mid;
    }}
    const s0 = samples[lo];
    const s1 = samples[lo + 1];
    if (Math.abs(t - s1.t) <= 1e-6) {{
      return {{
        t: t, x: s1.x, y: s1.y, alive: s1.alive, hp_pct: s1.hp_pct,
        level: s1.level, gold: s1.gold, net_worth: (s1.net_worth !== undefined ? s1.net_worth : s1.gold),
        position_unknown: false, mode: s1.alive ? "exact" : "dead"
      }};
    }}
    const dt = s1.t - s0.t;
    const dx = s1.x - s0.x;
    const dy = s1.y - s0.y;
    const dist = Math.hypot(dx, dy);
    const speed = dt > 0 ? (dist / dt) : 0;
    const nw0 = (s0.net_worth !== undefined ? s0.net_worth : s0.gold);

    if (!s0.alive) {{
      return {{
        t: t, x: s0.x, y: s0.y, alive: false, hp_pct: 0.0,
        level: s0.level, gold: s0.gold, net_worth: nw0, position_unknown: false, mode: "dead"
      }};
    }}
    if (dt > MAX_GAP_S) {{
      return {{
        t: t, x: s0.x, y: s0.y, alive: s0.alive, hp_pct: s0.hp_pct,
        level: s0.level, gold: s0.gold, net_worth: nw0, position_unknown: true, mode: "unknown"
      }};
    }}
    if (speed > MAX_SPEED_UPS) {{
      return {{
        t: t, x: s0.x, y: s0.y, alive: s0.alive, hp_pct: s0.hp_pct,
        level: s0.level, gold: s0.gold, net_worth: nw0, position_unknown: false, mode: "snap"
      }};
    }}
    const alpha = dt > 0 ? ((t - s0.t) / dt) : 0.0;
    const ix = s0.x + alpha * dx;
    const iy = s0.y + alpha * dy;
    const ihp = s1.alive ? (s0.hp_pct + alpha * (s1.hp_pct - s0.hp_pct)) : s0.hp_pct;
    return {{
      t: t, x: ix, y: iy, alive: true, hp_pct: Math.max(0, Math.min(1, ihp)),
      level: s0.level, gold: s0.gold, net_worth: nw0, position_unknown: false, mode: "interp"
    }};
  }}
  window.__interpolatePlayerAt = interpolatePlayerAt;

  const objDefs = [
    ["Dragons", "dragon", "kill"],
    ["Void Grubs", "grub", "kill"],
    ["Herald", "herald", "kill"],
    ["Baron", "baron", "kill"],
    ["Atakhan", "atakhan", "kill"],
    ["Towers destroyed", "tower", "destroy"],
    ["Inhibitors destroyed", "inhibitor", "destroy"],
  ];
  const objCells = objDefs.map(function(def) {{
    const tr = document.createElement("tr");
    const tdName = document.createElement("td");
    const tdBlue = document.createElement("td");
    const tdRed = document.createElement("td");
    tdName.textContent = def[0];
    tr.appendChild(tdName);
    tr.appendChild(tdBlue);
    tr.appendChild(tdRed);
    objTbody.appendChild(tr);
    return {{ family: def[1], action: def[2], blueCell: tdBlue, redCell: tdRed }};
  }});

  const playerRows = DATA.players.map(function(p) {{
    const tr = document.createElement("tr");
    const tdRole = document.createElement("td");
    const tdChamp = document.createElement("td");
    const tdName = document.createElement("td");
    const tdSide = document.createElement("td");
    const tdLv = document.createElement("td");
    const tdHp = document.createElement("td");
    const tdGold = document.createElement("td");
    const tdState = document.createElement("td");

    tdRole.textContent = p.role.toUpperCase();
    tdChamp.textContent = p.champion;
    tdChamp.style.fontWeight = "600";
    tdName.textContent = p.player_name;
    const pill = document.createElement("span");
    pill.className = "side-pill " + (p.side === "blue" ? "side-blue" : "side-red");
    pill.textContent = p.side;
    tdSide.appendChild(pill);

    const hpBar = document.createElement("span");
    hpBar.className = "hp-mini";
    const hpFill = document.createElement("span");
    hpFill.className = "hp-mini-fill";
    hpBar.appendChild(hpFill);
    const hpTxt = document.createElement("span");
    tdHp.appendChild(hpBar);
    tdHp.appendChild(hpTxt);

    tr.appendChild(tdRole);
    tr.appendChild(tdChamp);
    tr.appendChild(tdName);
    tr.appendChild(tdSide);
    tr.appendChild(tdLv);
    tr.appendChild(tdHp);
    tr.appendChild(tdGold);
    tr.appendChild(tdState);
    playersTbody.appendChild(tr);
    return {{ lv: tdLv, hpFill: hpFill, hpTxt: hpTxt, gold: tdGold, state: tdState }};
  }});

  function drawStrokedText(text, x, y, fillStyle, font, align, baseline) {{
    ctx.save();
    ctx.font = font;
    ctx.textAlign = align || "center";
    ctx.textBaseline = baseline || "middle";
    ctx.lineWidth = 3.0;
    ctx.strokeStyle = "rgba(0, 0, 0, 0.92)";
    ctx.lineJoin = "round";
    ctx.strokeText(text, x, y);
    ctx.fillStyle = fillStyle;
    ctx.fillText(text, x, y);
    ctx.restore();
  }}

  function drawOriginalRiftMap() {{
    // Clean, original programmatic vector map (no Riot/League trademarked artwork)
    ctx.save();
    const grad = ctx.createLinearGradient(0, CSS_SIZE, CSS_SIZE, 0);
    grad.addColorStop(0.0, "#071422");
    grad.addColorStop(0.5, "#091820");
    grad.addColorStop(1.0, "#1c0e16");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, CSS_SIZE, CSS_SIZE);

    // River corridor
    ctx.strokeStyle = "rgba(45, 136, 184, 0.36)";
    ctx.lineWidth = 28 * state.zoom;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(toCanvasX(2200), toCanvasY(12800));
    ctx.lineTo(toCanvasX(5007), toCanvasY(10471));
    ctx.lineTo(toCanvasX(7500), toCanvasY(7500));
    ctx.lineTo(toCanvasX(9866), toCanvasY(4414));
    ctx.lineTo(toCanvasX(12800), toCanvasY(2200));
    ctx.stroke();

    // Lanes (Top, Mid, Bot)
    ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
    ctx.lineWidth = 16 * state.zoom;
    ctx.lineJoin = "round";
    // Top lane
    ctx.beginPath();
    ctx.moveTo(toCanvasX(1100), toCanvasY(1800));
    ctx.lineTo(toCanvasX(1100), toCanvasY(13600));
    ctx.lineTo(toCanvasX(13200), toCanvasY(13800));
    ctx.stroke();
    // Bot lane
    ctx.beginPath();
    ctx.moveTo(toCanvasX(1800), toCanvasY(1100));
    ctx.lineTo(toCanvasX(13600), toCanvasY(1100));
    ctx.lineTo(toCanvasX(13800), toCanvasY(13200));
    ctx.stroke();
    // Mid lane
    ctx.beginPath();
    ctx.moveTo(toCanvasX(1400), toCanvasY(1400));
    ctx.lineTo(toCanvasX(13600), toCanvasY(13600));
    ctx.stroke();

    // Base arcs
    ctx.strokeStyle = "rgba(56, 139, 253, 0.35)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(toCanvasX(400), toCanvasY(400), (3400 / MAP_MAX) * CSS_SIZE * state.zoom, -Math.PI / 2, 0);
    ctx.stroke();
    ctx.strokeStyle = "rgba(248, 81, 73, 0.35)";
    ctx.beginPath();
    ctx.arc(toCanvasX(14600), toCanvasY(14600), (3400 / MAP_MAX) * CSS_SIZE * state.zoom, Math.PI / 2, Math.PI);
    ctx.stroke();
    ctx.restore();
  }}

  function drawObjectiveShape(shape, cx, cy, r, fill, stroke, isDashed) {{
    ctx.save();
    ctx.fillStyle = fill;
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 2.0;
    if (isDashed) ctx.setLineDash([3, 2]);
    ctx.beginPath();
    if (shape === "diamond") {{
      // Dragon: winged diamond
      ctx.moveTo(cx, cy - r);
      ctx.lineTo(cx + r, cy);
      ctx.lineTo(cx, cy + r);
      ctx.lineTo(cx - r, cy);
      ctx.closePath();
    }} else if (shape === "crown") {{
      // Baron: 5-point crown/pentagon
      for (let i = 0; i < 5; i++) {{
        const ang = -Math.PI / 2 + (i * 2 * Math.PI) / 5;
        const px = cx + r * Math.cos(ang);
        const py = cy + r * Math.sin(ang);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }}
      ctx.closePath();
    }} else if (shape === "hex") {{
      // Void Grubs: hexagon
      for (let i = 0; i < 6; i++) {{
        const ang = (i * Math.PI) / 3;
        const px = cx + r * Math.cos(ang);
        const py = cy + r * Math.sin(ang);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }}
      ctx.closePath();
    }} else if (shape === "shield") {{
      // Rift Herald: shield / chevron
      ctx.moveTo(cx - r * 0.85, cy - r * 0.75);
      ctx.lineTo(cx + r * 0.85, cy - r * 0.75);
      ctx.lineTo(cx + r * 0.85, cy + r * 0.1);
      ctx.lineTo(cx, cy + r);
      ctx.lineTo(cx - r * 0.85, cy + r * 0.1);
      ctx.closePath();
    }} else {{
      // Atakhan: 8-point octagon/star
      for (let i = 0; i < 8; i++) {{
        const rad = (i % 2 === 0) ? r : r * 0.62;
        const ang = -Math.PI / 2 + (i * Math.PI) / 4;
        const px = cx + rad * Math.cos(ang);
        const py = cy + rad * Math.sin(ang);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }}
      ctx.closePath();
    }}
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }}

  function renderObjectiveMarkers(t) {{
    const markers = computeObjectiveMarkerStates(t);
    state.objectiveMarkers = markers;
    const baronPit = DATA.pits.baron || [5007, 10471];
    const dragonPit = DATA.pits.dragon || [9866, 4414];
    const grubPos = DATA.pits.grub || [3550, 11400];
    const heraldPos = DATA.pits.herald || [6450, 9550];
    const atakhanPos = DATA.pits.atakhan || [2550, 12450];

    const specs = [
      {{ key: "dragon", label: "Dragon", pos: dragonPit, pit: dragonPit, shape: "diamond", activeColor: "#f59e0b" }},
      {{ key: "baron", label: "Baron", pos: baronPit, pit: baronPit, shape: "crown", activeColor: "#a855f7" }},
      {{ key: "grub", label: "Grubs", pos: grubPos, pit: baronPit, shape: "hex", activeColor: "#10b981" }},
      {{ key: "herald", label: "Herald", pos: heraldPos, pit: baronPit, shape: "shield", activeColor: "#ec4899" }},
      {{ key: "atakhan", label: "Atakhan", pos: atakhanPos, pit: atakhanPos, shape: "star", activeColor: "#ef4444" }},
    ];

    specs.forEach(function(sp) {{
      const st = markers[sp.key] || {{ state: "not_spawned", timer_text: "--:--" }};
      const cx = toCanvasX(sp.pos[0]), cy = toCanvasY(sp.pos[1]);
      const px = toCanvasX(sp.pit[0]), py = toCanvasY(sp.pit[1]);

      if (Math.hypot(cx - px, cy - py) > 4) {{
        ctx.save();
        ctx.strokeStyle = "rgba(201, 209, 217, 0.35)";
        ctx.setLineDash([2, 2]);
        ctx.lineWidth = 1.0;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(px, py);
        ctx.stroke();
        ctx.restore();
      }}

      let fill = "#1e293b";
      let stroke = "#64748b";
      let textColor = "#c9d1d9";
      let isDashed = false;
      if (st.state === "alive") {{
        fill = sp.activeColor;
        stroke = "#ffffff";
        textColor = "#ffdf5d";
        // Highlight halo
        ctx.save();
        ctx.strokeStyle = sp.activeColor;
        ctx.globalAlpha = 0.45;
        ctx.lineWidth = 4.0;
        ctx.beginPath();
        ctx.arc(cx, cy, 12.5, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }} else if (st.state === "not_spawned") {{
        fill = "rgba(15, 23, 42, 0.85)";
        stroke = "#94a3b8";
        textColor = "#93c5fd";
        isDashed = true;
      }} else {{
        fill = "rgba(15, 23, 42, 0.75)";
        stroke = "#475569";
        textColor = (st.timer_text === "CLEARED") ? "#64748b" : "#cbd5e1";
      }}

      drawObjectiveShape(sp.shape, cx, cy, 8.5, fill, stroke, isDashed);
      const badge = sp.label + ": " + st.timer_text;
      drawStrokedText(badge, cx, cy + 12, textColor, "700 9px sans-serif", "center", "top");
    }});
  }}

  function renderFrame(forceDom) {{
    const t = state.currentT;
    ctx.clearRect(0, 0, CSS_SIZE, CSS_SIZE);
    if (mapLoaded) {{
      ctx.drawImage(mapImg, state.panX, state.panY, CSS_SIZE * state.zoom, CSS_SIZE * state.zoom);
    }} else {{
      drawOriginalRiftMap();
    }}

    ctx.strokeStyle = "rgba(255,255,255,0.75)";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(0.75, 0.75, CSS_SIZE - 1.5, CSS_SIZE - 1.5);

    drawStrokedText("BLUE base", toCanvasX(650), toCanvasY(650), "#6bb8ff", "700 11px sans-serif", "left", "bottom");
    drawStrokedText("RED base", toCanvasX(MAP_MAX - 650), toCanvasY(MAP_MAX - 650), "#ff7b7b", "700 11px sans-serif", "right", "top");

    // 5 Objective Markers with live timers & original geometric icons
    renderObjectiveMarkers(t);

    // Towers
    for (let i = 0; i < DATA.towers.length; i++) {{
      const tw = DATA.towers[i];
      const cx = toCanvasX(tw.x), cy = toCanvasY(tw.y);
      const alive = (tw.destroyed_at === null || tw.destroyed_at === undefined || tw.destroyed_at > t);
      ctx.save();
      if (alive) {{
        ctx.fillStyle = tw.side === "blue" ? "#1f77b4" : "#d62728";
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.0;
        ctx.beginPath();
        ctx.moveTo(cx, cy - 5);
        ctx.lineTo(cx - 4.5, cy + 4);
        ctx.lineTo(cx + 4.5, cy + 4);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }} else {{
        ctx.strokeStyle = "#555555";
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(cx - 3.5, cy - 3.5);
        ctx.lineTo(cx + 3.5, cy + 3.5);
        ctx.moveTo(cx + 3.5, cy - 3.5);
        ctx.lineTo(cx - 3.5, cy + 3.5);
        ctx.stroke();
      }}
      ctx.restore();
    }}

    // Determine active macro pattern players at t
    const activePlayerPatterns = {{}};
    for (let i = 0; i < annotations.length; i++) {{
      const a = annotations[i];
      if (!Array.isArray(a) || a.length < 4) continue;
      if (t >= Number(a[0]) && t <= Number(a[1])) {{
        const pidStr = String(a[3]);
        if (!activePlayerPatterns[pidStr] || Number(a[4] || 0) < Number(activePlayerPatterns[pidStr][4] || 0)) {{
          activePlayerPatterns[pidStr] = a;
        }}
      }}
    }}

    // Players + live team gold calculation
    const framePlayers = [];
    const labelQueue = [];
    let blueGoldSum = 0;
    let redGoldSum = 0;
    for (let i = 0; i < DATA.players.length; i++) {{
      const p = DATA.players[i];
      const st = interpolatePlayerAt(p.samples, t);
      framePlayers.push({{ player_id: p.player_id, role: p.role, champion: p.champion, side: p.side, state: st }});
      const nw = (st.net_worth !== undefined ? st.net_worth : st.gold);
      if (p.side === "blue") blueGoldSum += nw;
      else if (p.side === "red") redGoldSum += nw;

      const wx = Math.max(250, Math.min(MAP_MAX - 250, st.x));
      const wy = Math.max(250, Math.min(MAP_MAX - 250, st.y));
      const cx = toCanvasX(wx);
      const cy = toCanvasY(wy);
      const isDead = !st.alive;
      const isUnknown = Boolean(st.position_unknown);
      const alpha = isDead ? 0.50 : (isUnknown ? 0.35 : 1.0);
      const dotColor = isDead ? "#7a828e" : (p.side === "blue" ? "#1f77b4" : "#d62728");

      const activePat = activePlayerPatterns[String(p.player_id)];
      const isFocalHighlight = state.highlightPlayerId && String(p.player_id) === state.highlightPlayerId;
      if (isFocalHighlight) {{
        ctx.save();
        ctx.strokeStyle = "#00f2fe";
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.arc(cx, cy, 10.5, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }}
      if (activePat) {{
        ctx.save();
        ctx.strokeStyle = "#ffdf5d";
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(cx, cy, 8.8, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }}

      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.fillStyle = dotColor;
      ctx.strokeStyle = isDead ? "#cccccc" : "#ffffff";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(cx, cy, isDead ? DOT_R_DEAD : DOT_R_ALIVE, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();

      if (isDead) {{
        drawStrokedText("\u00d7", cx, cy, "#e6edf3", "700 9px sans-serif", "center", "middle");
      }} else if (isUnknown) {{
        drawStrokedText("?", cx, cy, "#ffffff", "700 10px sans-serif", "center", "middle");
      }}

      // HP bar & label (flipped below dot if near top border)
      const nearTop = cy < 32;
      const bw = 30, bh = 5;
      const bx = Math.max(4, Math.min(CSS_SIZE - bw - 4, cx - bw / 2));
      const by = nearTop ? (cy + 10) : (cy - 15);
      ctx.save();
      ctx.globalAlpha = Math.max(alpha, 0.55);
      ctx.fillStyle = "#1c2128";
      ctx.strokeStyle = "#000000";
      ctx.lineWidth = 0.8;
      ctx.fillRect(bx, by, bw, bh);
      ctx.strokeRect(bx, by, bw, bh);
      const hp = isDead ? 0 : Math.max(0, Math.min(1, st.hp_pct));
      ctx.fillStyle = hp >= 0.35 ? "#2ea043" : "#f85149";
      ctx.fillRect(bx, by, bw * hp, bh);
      ctx.restore();

      labelQueue.push({{ text: p.champion, x: Math.max(24, Math.min(CSS_SIZE - 24, cx)),
        y: nearTop ? (by + bh + 2) : (by - 2), base: nearTop ? "top" : "bottom",
        alpha: Math.max(alpha, 0.65), prio: isFocalHighlight ? 0 : (activePat ? 1 : 2) }});
    }}
    // Greedy label placement: highest priority first, skip any label overlapping one already drawn.
    labelQueue.sort(function(a, b) {{ return a.prio - b.prio; }});
    const placed = [];
    ctx.save();
    ctx.font = "700 9px sans-serif";
    labelQueue.forEach(function(L) {{
      const w = ctx.measureText(L.text).width + 2, h = 11;
      const x0 = L.x - w / 2, y0 = L.base === "top" ? L.y : L.y - h;
      for (let i = 0; i < placed.length; i++) {{
        const r = placed[i];
        if (x0 < r[0] + r[2] && x0 + w > r[0] && y0 < r[1] + r[3] && y0 + h > r[1]) return;
      }}
      placed.push([x0, y0, w, h]);
      ctx.globalAlpha = L.alpha;
      drawStrokedText(L.text, L.x, L.y, "#ffffff", "700 9px sans-serif", "center", L.base);
    }});
    ctx.restore();
    state.lastFramePlayers = framePlayers;
    state.currentBlueGold = blueGoldSum;
    state.currentRedGold = redGoldSum;
    state.currentGoldDiff = blueGoldSum - redGoldSum;

    // Kill markers within +/-15 s
    for (let i = 0; i < DATA.kills.length; i++) {{
      const k = DATA.kills[i];
      if (Math.abs(k.t - t) > KILL_WINDOW_S) continue;
      const kx = toCanvasX(Math.max(300, Math.min(MAP_MAX - 300, k.x)));
      const ky = toCanvasY(Math.max(300, Math.min(MAP_MAX - 300, k.y)));
      ctx.save();
      ctx.globalAlpha = 0.6;
      ctx.strokeStyle = "#ffeb3b";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(kx - 4, ky - 4); ctx.lineTo(kx + 4, ky + 4);
      ctx.moveTo(kx + 4, ky - 4); ctx.lineTo(kx - 4, ky + 4);
      ctx.stroke();
      ctx.restore();
    }}

    const nowMs = performance.now();
    renderWpChart(t);
    renderGoldChart(t);
    if (forceDom || (nowMs - state.lastDomUpdateTs >= 90)) {{
      state.lastDomUpdateTs = nowMs;
      scrubber.value = String(t.toFixed(2));
      const modeStr = state.isPlaying ? ("Playing " + state.speed + "x") : "Paused";
      timeDisplay.textContent = fmtTime(t) + " (" + t.toFixed(1) + "s) | " + modeStr;
      deepLinkCode.textContent = "?game_id=" + DATA.game_id + "&t=" + Math.round(t);
      if (state.currentWpBlue !== null) {{
        const bWp = (state.currentWpBlue * 100).toFixed(1);
        const rWp = ((1.0 - state.currentWpBlue) * 100).toFixed(1);
        wpCurrentVal.textContent = "Blue " + bWp + "% | Red " + rWp + "%";
      }} else {{
        wpCurrentVal.textContent = "n/a";
      }}

      // Update live Team Gold Difference side-panel card and chart header
      const gDiff = state.currentGoldDiff;
      const gText = fmtSignedGold(gDiff);
      const gColor = gDiff > 0 ? "#6bb8ff" : (gDiff < 0 ? "#ff7b7b" : "#c9d1d9");
      teamGoldDiffVal.textContent = gText;
      teamGoldDiffVal.style.color = gColor;
      goldChartCurrentVal.textContent = gText;
      goldChartCurrentVal.style.color = gColor;
      teamGoldTotals.textContent =
        "Blue " + (state.currentBlueGold / 1000.0).toFixed(1) + "k | Red " + (state.currentRedGold / 1000.0).toFixed(1) + "k";
      if (gDiff > 0) {{
        teamGoldLeaderPill.className = "side-pill side-blue";
        teamGoldLeaderPill.textContent = "BLUE LEAD";
      }} else if (gDiff < 0) {{
        teamGoldLeaderPill.className = "side-pill side-red";
        teamGoldLeaderPill.textContent = "RED LEAD";
      }} else {{
        teamGoldLeaderPill.className = "side-pill";
        teamGoldLeaderPill.textContent = "EVEN";
      }}

      // Update Objectives table in-place
      for (let i = 0; i < objCells.length; i++) {{
        const row = objCells[i];
        let bCount = 0, rCount = 0;
        for (let j = 0; j < DATA.objectives.length; j++) {{
          const e = DATA.objectives[j];
          if (e.t <= t && e.family === row.family && e.action === row.action) {{
            if (e.side === "blue") bCount++;
            else if (e.side === "red") rCount++;
          }}
        }}
        row.blueCell.textContent = String(bCount);
        row.redCell.textContent = String(rCount);
      }}

      const recent = [];
      for (let j = 0; j < DATA.objectives.length; j++) {{
        const e = DATA.objectives[j];
        if (e.action === "kill" && e.t <= t && e.t >= t - 60) {{
          recent.push(fmtTime(e.t) + " " + e.id + " (" + (e.side || "?") + ")");
        }}
      }}
      const feed = [];
      for (let i = 0; i < DATA.kills.length; i++) {{
        const k = DATA.kills[i];
        if (Math.abs(k.t - t) <= KILL_WINDOW_S) feed.push(fmtTime(k.t) + " " + k.killer_label + " → " + k.victim_label);
      }}
      killFeed.replaceChildren();
      if (feed.length) {{
        const hd = document.createElement("div");
        hd.textContent = "Kills (±15 s):";
        killFeed.appendChild(hd);
        feed.reverse().forEach(function(line) {{
          const d = document.createElement("div");
          d.textContent = line;
          killFeed.appendChild(d);
        }});
      }}
      const mk = state.objectiveMarkers;
      objTimers.innerHTML =
        "<div><b>Dragon:</b> " + (mk.dragon ? mk.dragon.timer_text : "--") +
        " | <b>Baron:</b> " + (mk.baron ? mk.baron.timer_text : "--") + "</div>" +
        "<div><b>Grubs:</b> " + (mk.grub ? mk.grub.timer_text : "--") +
        " | <b>Herald:</b> " + (mk.herald ? mk.herald.timer_text : "--") +
        " | <b>Atakhan:</b> " + (mk.atakhan ? mk.atakhan.timer_text : "--") + "</div>" +
        "<div><b>Recent (60 s):</b> " + (recent.length ? recent.join(", ") : "none") + "</div>";

      // Update Players table in-place
      for (let i = 0; i < framePlayers.length; i++) {{
        const fp = framePlayers[i].state;
        const pr = playerRows[i];
        const hpPct = Math.round(fp.hp_pct * 100);
        pr.lv.textContent = String(fp.level);
        pr.hpFill.style.width = hpPct + "%";
        pr.hpFill.style.background = hpPct >= 35 ? "#2ea043" : "#f85149";
        pr.hpTxt.textContent = hpPct + "%";
        pr.gold.textContent = fp.gold.toLocaleString();
        pr.state.textContent = !fp.alive ? "Dead" : (fp.position_unknown ? "Unknown (>10s)" : "Alive");
        pr.state.style.color = !fp.alive ? "#f85149" : (fp.position_unknown ? "#d29922" : "#3fb950");
      }}
    }}
  }}

  function setPlaying(playing) {{
    state.isPlaying = Boolean(playing);
    state.lastRafTs = null;
    playBtn.textContent = state.isPlaying ? "\u23f8 Pause" : "\u25b6 Play";
    renderFrame(true);
  }}

  playBtn.addEventListener("click", function() {{
    if (!state.isPlaying && state.currentT >= DATA.max_t) {{
      state.currentT = DATA.min_t;
    }}
    setPlaying(!state.isPlaying);
  }});

  function stepBy(delta) {{
    state.currentT = Math.max(DATA.min_t, Math.min(DATA.max_t, state.currentT + delta));
    renderFrame(true);
  }}
  document.getElementById("step-b15").addEventListener("click", function() {{ stepBy(-15); }});
  document.getElementById("step-b3").addEventListener("click", function() {{ stepBy(-3); }});
  document.getElementById("step-f3").addEventListener("click", function() {{ stepBy(3); }});
  document.getElementById("step-f15").addEventListener("click", function() {{ stepBy(15); }});

  const speedBtns = document.querySelectorAll(".speed-btn");
  speedBtns.forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      state.speed = Number(btn.getAttribute("data-speed")) || 1;
      speedBtns.forEach(function(b) {{ b.classList.remove("speed-active"); }});
      btn.classList.add("speed-active");
      renderFrame(true);
    }});
  }});

  scrubber.addEventListener("input", function() {{
    state.currentT = Math.max(DATA.min_t, Math.min(DATA.max_t, Number(scrubber.value)));
    renderFrame(true);
  }});

  function selectAnnotationMark(a) {{
    if (!a || !Array.isArray(a) || a.length < 2) return;
    state.selectedAnnotation = a;
    state.currentT = Math.max(DATA.min_t, Math.min(DATA.max_t, Number(a[0])));
    renderFrame(true);
  }}
  window.__clickAnnotationMark = function(idx) {{
    if (idx >= 0 && idx < annotations.length) {{
      selectAnnotationMark(annotations[idx]);
      return annotations[idx];
    }}
    return null;
  }};

  wpCanvas.addEventListener("click", function(ev) {{
    const rect = wpCanvas.getBoundingClientRect();
    const padL = 36, padR = 12;
    const plotW = Math.max(1, rect.width - padL - padR);
    const clickX = ev.clientX - rect.left;
    const spanT = Math.max(1.0, DATA.max_t - DATA.min_t);
    let bestAnn = null;
    let bestDistPx = 6.5;
    for (let i = 0; i < annotations.length; i++) {{
      const a = annotations[i];
      if (!Array.isArray(a) || a.length < 2) continue;
      const ax0 = padL + Math.max(0, Math.min(1, (Number(a[0]) - DATA.min_t) / spanT)) * plotW;
      const dPx = Math.abs(clickX - ax0);
      if (dPx <= bestDistPx) {{
        if (!bestAnn || dPx < bestDistPx - 0.5 || Number(a[4] || 0) < Number(bestAnn[4] || 0)) {{
          bestAnn = a;
          bestDistPx = dPx;
        }}
      }}
    }}
    if (bestAnn) {{
      selectAnnotationMark(bestAnn);
      return;
    }}
    state.selectedAnnotation = null;
    const relX = Math.max(0, Math.min(1, (clickX - padL) / plotW));
    state.currentT = DATA.min_t + relX * (DATA.max_t - DATA.min_t);
    renderFrame(true);
  }});

  goldCanvas.addEventListener("click", function(ev) {{
    const rect = goldCanvas.getBoundingClientRect();
    const padL = 42, padR = 12;
    const plotW = Math.max(1, rect.width - padL - padR);
    const clickX = ev.clientX - rect.left;
    state.selectedAnnotation = null;
    const relX = Math.max(0, Math.min(1, (clickX - padL) / plotW));
    state.currentT = DATA.min_t + relX * (DATA.max_t - DATA.min_t);
    renderFrame(true);
  }});
  window.__scrubGoldChartAtFraction = function(frac) {{
    const r = Math.max(0.0, Math.min(1.0, Number(frac) || 0.0));
    state.selectedAnnotation = null;
    state.currentT = DATA.min_t + r * (DATA.max_t - DATA.min_t);
    renderFrame(true);
    return state.currentT;
  }};
  window.__scrubWpChartAtFraction = function(frac) {{
    const r = Math.max(0.0, Math.min(1.0, Number(frac) || 0.0));
    state.selectedAnnotation = null;
    state.currentT = DATA.min_t + r * (DATA.max_t - DATA.min_t);
    renderFrame(true);
    return state.currentT;
  }};

  function tick(ts) {{
    state.frameCount++;
    if (state.isPlaying) {{
      if (state.lastRafTs !== null) {{
        const dtSec = Math.min(0.1, (ts - state.lastRafTs) / 1000.0);
        if (dtSec > 0) state.fps = Math.round(1.0 / dtSec);
        state.currentT += dtSec * state.speed;
        if (state.clipWindow && state.currentT >= state.clipWindow[1]) {{
          state.currentT = state.clipWindow[0];
        }} else if (state.currentT >= DATA.max_t) {{
          state.currentT = DATA.max_t;
          setPlaying(false);
        }}
      }}
      state.lastRafTs = ts;
      renderFrame(false);
    }}
    requestAnimationFrame(tick);
  }}
  window.__replayTick = tick;

  renderFrame(true);
  try {{
    if (window.frameElement) {{
      const h = Math.max(1180, document.body.scrollHeight + 24);
      window.frameElement.style.height = h + "px";
    }}
  }} catch (e) {{}}
  requestAnimationFrame(tick);
}})();
</script>
</body>
</html>"""


# ---------------------------------------------------------------- streamlit page
def main() -> None:
    import streamlit as st
    import streamlit.components.v1 as components

    set_page_config_once(page_title="LoL replay viewer", layout="wide")
    st.title("LoL replay viewer")

    from src.label_agreement import detect_network_urls
    net_urls = detect_network_urls(port=8501)
    st.sidebar.caption(f"Network URL: `{net_urls['network_url']}` | Tailscale: `{net_urls['tailscale_url']}`")
    page_mode = "Replay Viewer" if st.session_state.get("_multipage") else st.sidebar.radio(
        "View",
        options=["Replay Viewer", "Labelling & Rule Review"],
        index=0,
        key="app_page_mode",
    )
    if page_mode == "Labelling & Rule Review":
        import importlib
        import app.labelling as _labelling_mod
        import src.label_agreement as _label_agreement_mod

        importlib.reload(_label_agreement_mod)
        importlib.reload(_labelling_mod)
        _labelling_mod.render_labelling_page()
        return

    @st.cache_data(show_spinner=False)
    def _games() -> list[dict]:
        return list_games()

    @st.cache_data(show_spinner=False)
    def _tables_v2(series_id: str, game_id: str) -> dict[str, pd.DataFrame]:
        return load_game_tables(series_id, game_id)

    def _get_tables(series_id: str, game_id: str) -> dict[str, pd.DataFrame]:
        tb = _tables_v2(series_id, game_id)
        if "states" not in tb:
            tb = load_game_tables(series_id, game_id)
        return tb

    games = _games()
    if not games:
        st.error("No parsed games found in artifacts/. Run the parser first.")
        return
    by_id = {g["game_id"]: g for g in games}

    if (
        "initialised" not in st.session_state
        or "game_choice" not in st.session_state
        or st.session_state.get("game_choice") not in by_id
    ):
        gid0, _ = resolve_deep_link(st.query_params, games, [])
        g0 = by_id[gid0]
        tb = _get_tables(g0["series_id"], gid0)
        raw0 = tb["states"]
        min_t0 = int(raw0["t_seconds"].min())
        max_t0 = int(raw0["t_seconds"].max())
        gid0, t0 = resolve_deep_link(st.query_params, games, range(min_t0, max_t0 + 1))
        st.session_state["game_choice"] = gid0
        st.session_state["t_slider"] = t0
        st.session_state["last_game"] = gid0
        st.session_state["initialised"] = True

    search = st.sidebar.text_input("Search team name, series id or game_id", key="search")
    cur = st.session_state["game_choice"]
    options = [g["game_id"] for g in filter_games(games, search)]
    if cur not in options:
        options.insert(0, cur)
    game_id = st.sidebar.selectbox("Game", options, key="game_choice", format_func=lambda i: by_id[i]["label"])
    game = by_id[game_id]
    series_id = game["series_id"]
    tables = _get_tables(series_id, game_id)
    raw_states, events, objectives = tables["states"], tables["events"], tables["objectives"]
    min_t, max_t = int(raw_states["t_seconds"].min()), int(raw_states["t_seconds"].max())
    if st.session_state.get("last_game") != game_id:
        st.session_state["t_slider"] = min_t
        st.session_state["last_game"] = game_id
    initial_t = int(min(max(int(st.session_state.get("t_slider", min_t)), min_t), max_t))
    st.session_state["t_slider"] = initial_t

    sides = team_sides(raw_states)
    names = {game["team1_id"]: game["team1_name"], game["team2_id"]: game["team2_name"]}
    side_name = {s: names.get(t, t) for t, s in sides.items()}
    kill_log = build_kill_log(events, raw_states, game_id, series_id)
    targets = jump_targets(kill_log, objectives)

    jump_map = {label: t for label, t in targets}

    def _jump() -> None:
        label = st.session_state.get("jump")
        if label in jump_map:
            st.session_state["t_slider"] = int(min(max(int(jump_map[label]), min_t), max_t))

    st.sidebar.caption(f"Patch {game['patch']} | game {game['game_number']} | "
                       f"blue: {side_name.get('blue')} | red: {side_name.get('red')}")
    st.sidebar.selectbox("Jump to kill / objective", [label for label, _ in targets], index=None,
                         key="jump", on_change=_jump, placeholder="Pick an event...")

    st.query_params.update(build_deep_link_query(game_id, initial_t, series_id))
    st.caption("Movement between samples is interpolated.")

    payload = build_replay_payload(raw_states, events, objectives, game, initial_t=initial_t)
    html_component = build_replay_component_html(payload)
    components.html(html_component, height=1500, scrolling=False)

    st.subheader("Kill log")
    q = st.text_input("Filter kill log (player / champion / MM:SS)", key="kill_filter").strip().lower()
    kl = kill_log
    if q:
        kl = kl[kl.apply(lambda r: q in f"{r['killer']} {r['victim']} {r['time']} {r['t_seconds']}".lower(), axis=1)]
    st.dataframe(kl[["time", "t_seconds", "killer", "victim", "position", "link"]], hide_index=True,
                 column_config={"link": st.column_config.LinkColumn("deep link")})


if __name__ == "__main__":
    main()
