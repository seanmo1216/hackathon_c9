"""Tasks 1.2/1.3: build the `states` and `events` tables from GRID LoL feeds."""
from __future__ import annotations

import math
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR
from src.io import _read_csv, _resolve_data_dir, iter_events, load_lol_games, load_lol_series

STATE_COLUMNS = [
    "game_id", "t_seconds", "player_id", "team_id", "side", "champion", "role", "x", "y",
    "out_of_bounds", "alive", "hp", "max_hp", "armor", "gold", "net_worth", "xp", "level",
    "q_ready", "w_ready", "e_ready", "r_ready", "kills", "deaths", "assists", "respawn_clock",
]
DEFAULT_BOUNDS = {"min": {"x": 300.0, "y": 200.0}, "max": {"x": 16000.0, "y": 16000.0}}
_SLOTS = ("q", "w", "e", "r")
MAX_CLOCK_S = 7200.0       # no LoL game lasts 2 h; larger values are feed glitches
MAX_CLOCK_JUMP_S = 600.0   # forward jump vs last accepted clock of the same game


def _valid_clock(prev: float | None, c) -> bool:
    """False for clock values that are glitches (seen: one-snapshot spikes to ~7e6 s)."""
    if c is None or c < 0 or c > MAX_CLOCK_S:
        return False
    return prev is None or c <= prev + MAX_CLOCK_JUMP_S


def load_roster(series_id: str, data_dir: Path | None = None) -> dict[str, dict[str, dict]]:
    """game_id -> player_id -> {team_id, side, champion, player_name}."""
    out: dict[str, dict[str, dict]] = {}
    counts: dict[tuple[str, str], int] = {}
    for r in _read_csv(_resolve_data_dir(data_dir) / "meta" / "rosters.csv"):
        if r["title"] == "lol" and r["series_id"] == str(series_id):
            if r.get("participation_status", "active") != "active":
                continue
            k = (r["game_id"], r["team_id"])
            idx = counts.get(k, 0)
            counts[k] = idx + 1
            out.setdefault(r["game_id"], {})[r["player_id"]] = {
                "team_id": r["team_id"], "side": r["side"],
                "champion": r["character_name"], "player_name": r["player_name"],
                "roster_idx": idx,
            }
    return out


ROLES = ["top", "jg", "mid", "bot", "sup"]
_SUP_ITEMS = {
    "World Atlas", "Runic Compass", "Bounty of Worlds", "Bloodsong", "Celestial Opposition",
    "Dream Maker", "Solstice Sleigh", "Zaz'Zak's Realmspike",
}
_LANER_STARTERS = ("Doran's", "Cull", "Dark Seal", "Tear of the Goddess")
_BOT_CARRIES = {
    "Ezreal", "Corki", "Varus", "Kai'Sa", "Jhin", "Miss Fortune", "Lucian", "Ashe", "Xayah",
    "Yunara", "Sivir", "Kalista", "Caitlyn", "Zeri", "Aphelios", "Jinx", "Ziggs", "Senna",
    "Draven", "Tristana", "Smolder", "Samira", "Nilah", "Twitch", "Vayne", "Kog'Maw",
}
_CARRY_RATE: dict[tuple[str, str], float] | None = None


def _career_carry_rates(data_dir: Path | None = None) -> dict[tuple[str, str], float]:
    """(title, player_id) -> fraction of games on a _BOT_CARRIES champion (cached once)."""
    global _CARRY_RATE
    if _CARRY_RATE is None:
        tot: dict[tuple[str, str], int] = {}
        car: dict[tuple[str, str], int] = {}
        for r in _read_csv(_resolve_data_dir(data_dir) / "meta" / "rosters.csv"):
            if r["title"] != "lol" or r.get("participation_status", "active") != "active":
                continue
            k = (r["title"], r["player_id"])
            tot[k] = tot.get(k, 0) + 1
            car[k] = car.get(k, 0) + (r["character_name"] in _BOT_CARRIES)
        _CARRY_RATE = {k: car[k] / n for k, n in tot.items()}
    return _CARRY_RATE


def _window(pos: pd.DataFrame, pid: str, lo: float, hi: float) -> pd.DataFrame:
    p = pos[(pos["player_id"] == pid) & pos["t_seconds"].between(lo, hi)]
    return p.sort_values("t_seconds")


def assign_team_roles(pos: pd.DataFrame, meta: dict[str, dict]) -> dict[str, str]:
    """player_id -> role for one team of 5.

    pos: rows with player_id, t_seconds, x, y. meta[pid]: neutral, minion (final unitKills),
    items (set of item names seen in inventory), roster_idx.
    """
    pids = list(meta)
    if len(pids) != 5:
        return {p: ROLES[meta[p].get("roster_idx", i) % 5] for i, p in enumerate(pids)}
    out: dict[str, str] = {}

    def has_sup_item(p: str) -> bool:
        return bool(meta[p]["items"] & _SUP_ITEMS)

    def has_laner_item(p: str) -> bool:
        return any(i.startswith(_LANER_STARTERS) for i in meta[p]["items"])

    cands = [p for p in pids if not has_sup_item(p)] or pids
    soft = [p for p in cands if not has_laner_item(p)] or cands
    jg = max(soft, key=lambda p: (meta[p]["neutral"] - meta[p]["minion"], -meta[p]["roster_idx"]))
    out[jg] = "jg"
    rest = [p for p in pids if p != jg]
    sc = [p for p in rest if has_sup_item(p)] or rest
    sup = min(sc, key=lambda p: (meta[p]["minion"], -meta[p]["roster_idx"]))
    out[sup] = "sup"
    lane = [p for p in rest if p != sup]

    def mean_diag(p: str) -> float:
        w = _window(pos, p, 90, 420)
        if w.empty:
            return math.inf
        return float((np.abs(w["x"] - w["y"]) / math.sqrt(2)).mean())

    mid = min(lane, key=lambda p: (mean_diag(p), abs(meta[p]["roster_idx"] - 2)))
    out[mid] = "mid"
    side = [p for p in lane if p != mid]

    sw = _window(pos, sup, 90, 420)
    dist: dict[str, float] = {}
    for p in side:
        w = _window(pos, p, 90, 420)
        if w.empty or sw.empty:
            dist[p] = math.inf
            continue
        sx = np.interp(w["t_seconds"], sw["t_seconds"], sw["x"])
        sy = np.interp(w["t_seconds"], sw["t_seconds"], sw["y"])
        dist[p] = float(np.hypot(w["x"].to_numpy() - sx, w["y"].to_numpy() - sy).mean())
    a, b = side
    bot = top = None
    rates = _career_carry_rates()
    ca, cb = meta[a].get("champion") in _BOT_CARRIES, meta[b].get("champion") in _BOT_CARRIES
    ra, rb = rates.get(("lol", str(a)), 0.0), rates.get(("lol", str(b)), 0.0)
    if ca != cb:
        bot = a if ca else b
    elif abs(ra - rb) >= 0.25:
        bot = a if ra > rb else b
    elif math.isfinite(dist[a]) and math.isfinite(dist[b]) and abs(dist[a] - dist[b]) >= 1500:
        bot = a if dist[a] < dist[b] else b
    else:
        def yx(p: str) -> float:
            w = _window(pos, p, 90, 600)
            return float((w["y"] - w["x"]).mean()) if len(w) else float("nan")
        ya, yb = yx(a), yx(b)
        if math.isfinite(ya) and math.isfinite(yb) and abs(ya - yb) >= 500:
            bot = a if ya < yb else b
        else:
            bot = a if meta[a]["roster_idx"] >= meta[b]["roster_idx"] else b
    top = b if bot == a else a
    out[bot], out[top] = "bot", "top"
    return out


def assign_game_roles(df: pd.DataFrame, meta: dict[tuple[str, str], dict]) -> dict[tuple[str, str], str]:
    """(game_id, player_id) -> role, for every team in the states table."""
    out: dict[tuple[str, str], str] = {}
    for (gid, _tid), g in df.groupby(["game_id", "team_id"]):
        pids = list(g["player_id"].unique())
        m = {p: meta[(gid, p)] for p in pids}
        for p, r in assign_team_roles(g[["player_id", "t_seconds", "x", "y"]], m).items():
            out[(gid, p)] = r
    return out


def _new_player(info: dict) -> dict:
    return {
        **info, "x": None, "y": None, "out_of_bounds": False, "alive": True, "hp": None,
        "max_hp": None, "armor": None, "gold": None, "net_worth": None, "xp": 0.0, "level": 1,
        "q_ready": True, "w_ready": True, "e_ready": True, "r_ready": False, "kills": 0,
        "deaths": 0, "assists": 0, "respawn_clock": 0.0,
    }


def _slot(a: dict) -> str | None:
    for key in ("id", "name"):
        if a.get(key):
            s = str(a[key]).rsplit("-", 1)[-1].lower()
            if s in _SLOTS:
                return s
    return None


def _merge_player(st: dict, p: dict, bounds: dict) -> None:
    for src, dst in (
        ("currentHealth", "hp"), ("maxHealth", "max_hp"), ("currentArmor", "armor"),
        ("money", "gold"), ("netWorth", "net_worth"), ("experiencePoints", "xp"),
        ("alive", "alive"), ("kills", "kills"), ("deaths", "deaths"),
        ("killAssistsGiven", "assists"),
    ):
        if p.get(src) is not None:
            st[dst] = p[src]
    rc = (p.get("respawnClock") or {}).get("currentSeconds")
    if rc is not None:
        st["respawn_clock"] = float(rc)
    for o in p.get("objectives") or []:
        if (o.get("id") or o.get("type")) == "increaseLevel" or o.get("type") == "increaseLevel":
            st["level"] = 1 + int(o.get("completionCount") or 0)
    for a in p.get("abilities") or []:
        s = _slot(a)
        if s and a.get("ready") is not None:
            st[f"{s}_ready"] = bool(a["ready"])
    pos = p.get("position")
    if pos and pos.get("x") is not None and pos.get("y") is not None:
        lo, hi = bounds["min"], bounds["max"]
        x, y = float(pos["x"]), float(pos["y"])
        st["x"] = x
        st["y"] = y
        st["out_of_bounds"] = not (lo["x"] <= x <= hi["x"] and lo["y"] <= y <= hi["y"])
        st["_pos_updated"] = True


def parse_series_states(
    series_id: str, data_dir: Path | None = None, game_ids: set[str] | None = None, events=None
) -> pd.DataFrame:
    """Parse one series feed into the `states` table (columns STATE_COLUMNS + series_id, player_name)."""
    d = _resolve_data_dir(data_dir)
    roster = load_roster(series_id, d)
    valid = set(roster) if game_ids is None else set(roster) & set(game_ids)
    path = d / "lol" / f"events_{series_id}_grid.jsonl.zst"

    players: dict[str, dict[str, dict]] = {}
    bounds: dict[str, dict] = {}
    finished: set[str] = set()
    rows: dict[tuple[str, int, str], dict] = {}
    first_full: dict[tuple[str, str], dict] = {}
    rmeta: dict[tuple[str, str], dict] = {}
    last_clock: dict[str, float] = {}

    if events is None:
        events = iter_events(path, valid_game_ids=valid, include_cancelled=True)
    for ev in events:
        ss = ev.get("seriesState")
        if not ss:
            continue
        for g in ss.get("games") or []:
            gid = g.get("id")
            if gid not in valid or gid in finished:
                continue
            if g.get("map", {}).get("bounds"):
                bounds[gid] = g["map"]["bounds"]
            b = bounds.get(gid, DEFAULT_BOUNDS)
            gp = players.setdefault(gid, {pid: _new_player(i) for pid, i in roster[gid].items()})
            clock = (g.get("clock") or {}).get("currentSeconds")
            if _valid_clock(last_clock.get(gid), clock):
                last_clock[gid] = clock
            else:
                clock = None
            for team in g.get("teams") or []:
                for p in team.get("players") or []:
                    st = gp.get(str(p.get("id")))
                    if st is None:
                        continue
                    st["_pos_updated"] = False
                    _merge_player(st, p, b)
                    rm = rmeta.setdefault((gid, str(p["id"])), {
                        "neutral": 0, "minion": 0, "items": set(), "roster_idx": st["roster_idx"],
                        "champion": st.get("champion")})
                    for uk in p.get("unitKills") or []:
                        if uk.get("unitName") in ("neutralMinion", "minion") and uk.get("count") is not None:
                            rm[uk["unitName"] if uk["unitName"] == "minion" else "neutral"] = int(uk["count"])
                    for it in (p.get("inventory") or {}).get("items") or []:
                        if it.get("name"):
                            rm["items"].add(it["name"])
                    if "currentHealth" in p and (gid, str(p["id"])) not in first_full:
                        first_full[(gid, str(p["id"]))] = {
                            k: st[k] for k in ("hp", "max_hp", "armor")
                        }
                    if st["_pos_updated"] and clock is not None and clock >= 1 and g.get("started") is not False:
                        row = {k: st.get(k) for k in STATE_COLUMNS if k not in ("game_id", "t_seconds", "player_id")}
                        rows[(gid, int(clock), str(p["id"]))] = {
                            "game_id": gid, "t_seconds": int(clock), "player_id": str(p["id"]),
                            **row, "series_id": str(series_id), "player_name": st["player_name"],
                        }
            if g.get("finished") is True:
                finished.add(gid)

    df = pd.DataFrame(list(rows.values()))
    if df.empty:
        return pd.DataFrame(columns=STATE_COLUMNS + ["series_id", "player_name"])
    # backfill leading NaN hp/max_hp/armor from the player's first full snapshot
    for (gid, pid), init in first_full.items():
        m = (df["game_id"] == gid) & (df["player_id"] == pid)
        for k, v in init.items():
            df.loc[m, k] = df.loc[m, k].fillna(v)
    roles = assign_game_roles(df, rmeta)
    df["role"] = [roles[(g, p)] for g, p in zip(df["game_id"], df["player_id"])]
    df = df.sort_values(["game_id", "t_seconds", "player_id"]).reset_index(drop=True)
    return df[STATE_COLUMNS + ["series_id", "player_name"]]


def write_series_states(series_id: str, data_dir: Path | None = None, out_dir: Path | None = None) -> Path:
    out = Path(out_dir) if out_dir else ARTIFACTS_DIR / "states"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{series_id}.parquet"
    parse_series_states(series_id, data_dir).to_parquet(path, index=False)
    return path


GRID_STEP = 3
MAX_POSITION_GAP_S = 10.0
_FFILL_COLUMNS = [
    "series_id", "player_name", "team_id", "side", "champion", "role", "alive", "hp", "max_hp", "armor",
    "gold", "net_worth", "xp", "level", "q_ready", "w_ready", "e_ready", "r_ready", "kills", "deaths",
    "assists", "respawn_clock",
]
STATE_3S_COLUMNS = (
    ["game_id", "t", "t_seconds", "player_id", "gap_s", "position_unknown", "x", "y",
     "out_of_bounds", "x_interp", "y_interp"]
    + _FFILL_COLUMNS + ["hp_pct", "ult_ready"]
)


def _resample_player(g: pd.DataFrame, grid: np.ndarray, bounds: dict) -> pd.DataFrame:
    g = g.sort_values("t_seconds").drop_duplicates("t_seconds", keep="last")
    obs = g["t_seconds"].to_numpy(dtype=float)
    n = len(obs)
    left = np.searchsorted(obs, grid, side="left")    # first obs >= t
    right = np.searchsorted(obs, grid, side="right") - 1  # last obs <= t
    i_prev = np.clip(right, 0, n - 1)  # no future state: backfill only before first observation
    i_next = np.clip(left, 0, n - 1)
    t_prev, t_next = obs[i_prev], obs[i_next]
    gap = np.where(
        right < 0, obs[0] - grid,
        np.where(left >= n, grid - obs[-1], np.where(t_prev == grid, 0.0, t_next - t_prev)),
    ).astype(float)
    span = t_next - t_prev
    frac = np.divide(grid - t_prev, span, out=np.zeros(len(grid)), where=span > 0)
    lo, hi = bounds["min"], bounds["max"]
    pos = {}
    for c in ("x", "y"):
        v = g[c].to_numpy(dtype=float)
        pos[c] = v[i_prev] + (v[i_next] - v[i_prev]) * frac
    out = g.iloc[i_prev][[c for c in _FFILL_COLUMNS if c in g.columns]].reset_index(drop=True)
    out.insert(0, "game_id", g["game_id"].iloc[0])
    out.insert(1, "player_id", g["player_id"].iloc[0])
    out["t_seconds"] = grid.astype(int)
    out["t"] = out["t_seconds"]
    out["gap_s"] = gap
    unknown = gap > MAX_POSITION_GAP_S
    out["position_unknown"] = unknown
    out["x_interp"], out["y_interp"] = pos["x"], pos["y"]
    out["x"] = np.where(unknown, np.nan, pos["x"])
    out["y"] = np.where(unknown, np.nan, pos["y"])
    out["out_of_bounds"] = ~((pos["x"] >= lo["x"]) & (pos["x"] <= hi["x"])
                             & (pos["y"] >= lo["y"]) & (pos["y"] <= hi["y"]))
    return out


def resample_states_3s(states: pd.DataFrame, bounds: dict | None = None) -> pd.DataFrame:
    """Resample `states` onto a regular 3 s grid shared by all players of each game.

    Only past observations are used for non-position columns (forward fill). Positions are linearly
    interpolated; where the surrounding observation gap exceeds 10 s, x/y are NaN and
    `position_unknown` is True (raw interpolation kept in x_interp/y_interp).
    """
    b = bounds or DEFAULT_BOUNDS
    parts = []
    for gid, gdf in states.groupby("game_id", sort=True):
        start = int(np.ceil(gdf["t_seconds"].min() / GRID_STEP)) * GRID_STEP
        stop = int(gdf["t_seconds"].max() // GRID_STEP) * GRID_STEP
        grid = np.arange(start, stop + 1, GRID_STEP, dtype=float)
        for _, pdf in gdf.groupby("player_id", sort=True):
            parts.append(_resample_player(pdf, grid, b))
    if not parts:
        return pd.DataFrame(columns=STATE_3S_COLUMNS)
    df = pd.concat(parts, ignore_index=True)
    df["hp_pct"] = np.where(df["max_hp"] > 0, df["hp"] / df["max_hp"], 0.0)
    df["ult_ready"] = df["r_ready"]
    df = df.sort_values(["game_id", "t_seconds", "player_id"]).reset_index(drop=True)
    return df[[c for c in STATE_3S_COLUMNS if c in df.columns]]


def parse_series_states_3s(series_id: str, data_dir: Path | None = None) -> pd.DataFrame:
    return resample_states_3s(parse_series_states(series_id, data_dir))


def write_series_states_3s(series_id: str, data_dir: Path | None = None, out_dir: Path | None = None) -> Path:
    out = Path(out_dir) if out_dir else ARTIFACTS_DIR / "states_3s"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{series_id}.parquet"
    parse_series_states_3s(series_id, data_dir).to_parquet(path, index=False)
    return path


EVENT_COLUMNS = [
    "game_id", "series_id", "sequence_number", "t", "t_seconds", "type", "actor_id", "target_id",
    "actor_team_id", "target_team_id", "x", "y", "actor_x", "actor_y", "target_x", "target_y",
    "item_name",
]
_ITEM_NAME_EVENTS = {"player-purchased-item", "player-acquired-item", "player-pickedUp-item"}


def _clamp_pos(pos: dict | None, bounds: dict) -> tuple[float, float]:
    nan = float("nan")
    if not pos or pos.get("x") is None or pos.get("y") is None:
        return nan, nan
    lo, hi = bounds["min"], bounds["max"]
    return min(max(float(pos["x"]), lo["x"]), hi["x"]), min(max(float(pos["y"]), lo["y"]), hi["y"])


def _entity_pos(ent: dict) -> dict | None:
    st = ent.get("state") or {}
    return (st.get("game") or {}).get("position") or st.get("position")


def _harvest_items(obj: dict | None, names: dict[str, str]) -> None:
    """Record item_id -> name from any inventory/item dict found in a state object."""
    if not obj:
        return
    for it in (obj.get("inventory") or {}).get("items") or []:
        if it.get("id") and it.get("name"):
            names[it["id"]] = it["name"]


def parse_series_events(
    series_id: str, data_dir: Path | None = None, game_ids: set[str] | None = None, events=None
) -> pd.DataFrame:
    """Parse one series feed into the `events` table (columns EVENT_COLUMNS).

    Reversals and rolled-back games are removed (iter_events apply_reversals=True). Item names are
    resolved after streaming from a lookup filled from all snapshots and events (incl. cancelled).
    """
    d = _resolve_data_dir(data_dir)
    valid = set(load_roster(series_id, d)) if game_ids is None else set(game_ids)
    path = d / "lol" / f"events_{series_id}_grid.jsonl.zst"

    names: dict[str, str] = {}
    bounds: dict[str, dict] = {}
    clock: dict[str, float] = {}
    last_pos: dict[tuple[str, str], dict] = {}
    rows: list[dict] = []

    if events is None:
        events = iter_events(path, valid_game_ids=valid, apply_reversals=True, include_cancelled=True)
    for ev in events:
        gid = ev.get("game_id")
        actor, target = ev.get("actor") or {}, ev.get("target") or {}
        for ent in (actor, target):
            st = ent.get("state") or {}
            _harvest_items(st.get("game"), names)
            _harvest_items(ent.get("stateDelta", {}).get("game"), names)
            if ent.get("type") == "item" and (st.get("name") or ent.get("stateDelta", {}).get("name")):
                names[ent["id"]] = st.get("name") or ent["stateDelta"]["name"]
        for g in (ev.get("seriesState") or {}).get("games") or []:
            g_id = g.get("id")
            if g_id not in valid:
                continue
            if g.get("map", {}).get("bounds"):
                bounds[g_id] = g["map"]["bounds"]
            c = (g.get("clock") or {}).get("currentSeconds")
            if _valid_clock(clock.get(g_id), c):
                clock[g_id] = float(c)
            for team in g.get("teams") or []:
                for p in team.get("players") or []:
                    _harvest_items(p, names)
                    if (p.get("position") or {}).get("x") is not None:
                        last_pos[(g_id, str(p["id"]))] = p["position"]
        if ev.get("cancelled") or gid is None or gid not in valid:
            continue
        b = bounds.get(gid, DEFAULT_BOUNDS)
        apos, tpos = _entity_pos(actor), _entity_pos(target)
        if apos is None and actor.get("type") == "player":
            apos = last_pos.get((gid, str(actor.get("id"))))
        if tpos is None and target.get("type") == "player":
            tpos = last_pos.get((gid, str(target.get("id"))))
        ax, ay = _clamp_pos(apos if actor.get("type") == "player" else None, b)
        tx, ty = _clamp_pos(tpos, b)
        t = clock.get(gid)
        rows.append({
            "game_id": gid, "series_id": str(series_id), "sequence_number": ev.get("sequenceNumber"),
            "t": t, "t_seconds": t, "type": ev.get("type"),
            "actor_id": None if actor.get("id") is None else str(actor["id"]),
            "target_id": None if target.get("id") is None else str(target["id"]),
            "actor_team_id": (actor.get("state") or {}).get("teamId"),
            "target_team_id": (target.get("state") or {}).get("teamId"),
            "x": ax, "y": ay, "actor_x": ax, "actor_y": ay, "target_x": tx, "target_y": ty,
            "_item_id": target["id"] if target.get("type") == "item" else None,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    df["item_name"] = df["_item_id"].map(names).where(df["_item_id"].notna(), None)
    df["item_name"] = df["item_name"].astype(object).where(df["item_name"].notna(), None)
    return df[EVENT_COLUMNS]


def write_series_events(series_id: str, data_dir: Path | None = None, out_dir: Path | None = None) -> Path:
    out = Path(out_dir) if out_dir else ARTIFACTS_DIR / "events"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{series_id}.parquet"
    parse_series_events(series_id, data_dir).to_parquet(path, index=False)
    return path



OBJECTIVE_COLUMNS = [
    "series_id", "game_id", "t", "t_seconds", "event_type", "action", "objective_family",
    "objective_id", "team_id", "actor_id", "x", "y",
]
_NPC_FAMILY = {
    "chemtechDrake": "dragon", "cloudDrake": "dragon", "hextechDrake": "dragon",
    "infernalDrake": "dragon", "mountainDrake": "dragon", "oceanDrake": "dragon",
    "elderDragon": "elder_dragon", "baron": "baron", "riftHerald": "herald",
    "voidGrub1": "grub", "voidGrub2": "grub", "voidGrub3": "grub",
    "voraciousAtakhan": "atakhan", "ruinousAtakhan": "atakhan",
}
_NPC_TYPES = {"ATierNPC", "STierNPC"}
_STRUCT = {"tower": "tower", "fortifier": "inhibitor", "base": "nexus"}


def _classify_objective(typ: str, target: dict) -> tuple[str, str] | None:
    """(action, objective_family) for an objective event type, else None."""
    parts = typ.split("-", 2)
    if len(parts) != 3:
        return None
    actor_t, act, tgt = parts
    if target.get("type") in _NPC_TYPES and act in ("respawned", "killed"):
        fam = _NPC_FAMILY.get(str(target.get("id")))
        return (("spawn" if act == "respawned" else "kill"), fam) if fam else None
    if act == "destroyed" and tgt in _STRUCT and actor_t in ("player", "team"):
        return "destroy", _STRUCT[tgt]
    if act == "completed" and tgt.startswith("destroyTurretPlate") and actor_t in ("player", "team"):
        return "destroy", "plate"
    if typ == "game-respawned-fortifier":
        return "respawn", "inhibitor"
    return None


def parse_series_objectives(
    series_id: str, data_dir: Path | None = None, game_ids: set[str] | None = None, events=None
) -> pd.DataFrame:
    """Parse one series feed into the `objectives` table (columns OBJECTIVE_COLUMNS).

    Neutral spawns/kills come from `game-respawned-*NPC` / `player-killed-*NPC` (the
    `player-completed-slay*` events are not used, to avoid double counting). Structure rows
    (tower, plate, inhibitor, nexus) come from player- and team-level events, each counted once
    (verified: player+team plate events sum to the final team completionCount). x/y are the
    killer's last known position; NaN for team actors and neutral spawns (no NPC positions in feed).
    """
    d = _resolve_data_dir(data_dir)
    valid = set(load_roster(series_id, d)) if game_ids is None else set(game_ids)
    path = d / "lol" / f"events_{series_id}_grid.jsonl.zst"
    bounds: dict[str, dict] = {}
    clock: dict[str, float] = {}
    last_pos: dict[tuple[str, str], dict] = {}
    rows: list[dict] = []
    if events is None:
        events = iter_events(path, valid_game_ids=valid, apply_reversals=True, include_cancelled=True)
    for ev in events:
        for g in (ev.get("seriesState") or {}).get("games") or []:
            g_id = g.get("id")
            if g_id not in valid:
                continue
            if g.get("map", {}).get("bounds"):
                bounds[g_id] = g["map"]["bounds"]
            c = (g.get("clock") or {}).get("currentSeconds")
            if _valid_clock(clock.get(g_id), c):
                clock[g_id] = float(c)
            for team in g.get("teams") or []:
                for p in team.get("players") or []:
                    if (p.get("position") or {}).get("x") is not None:
                        last_pos[(g_id, str(p["id"]))] = p["position"]
        gid = ev.get("game_id")
        if ev.get("cancelled") or gid is None or gid not in valid:
            continue
        actor, target = ev.get("actor") or {}, ev.get("target") or {}
        cls = _classify_objective(str(ev.get("type")), target)
        if cls is None:
            continue
        action, family = cls
        team_id = None
        if actor.get("type") == "team":
            team_id = str(actor["id"])
        elif actor.get("type") == "player":
            team_id = (actor.get("state") or {}).get("teamId")
        pos = None
        if actor.get("type") == "player":
            pos = _entity_pos(actor) or last_pos.get((gid, str(actor.get("id"))))
        x, y = _clamp_pos(pos, bounds.get(gid, DEFAULT_BOUNDS))
        t = clock.get(gid)
        rows.append({
            "series_id": str(series_id), "game_id": gid, "t": t, "t_seconds": t,
            "event_type": ev["type"], "action": action, "objective_family": family,
            "objective_id": str(target.get("id")), "team_id": team_id,
            "actor_id": None if actor.get("type") == "game" or actor.get("id") is None else str(actor["id"]),
            "x": x, "y": y,
        })
    df = pd.DataFrame(rows, columns=OBJECTIVE_COLUMNS)
    return df.sort_values(["game_id", "t_seconds"], kind="stable").reset_index(drop=True)


def write_series_objectives(series_id: str, data_dir: Path | None = None, out_dir: Path | None = None) -> Path:
    out = Path(out_dir) if out_dir else ARTIFACTS_DIR / "objectives"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{series_id}.parquet"
    parse_series_objectives(series_id, data_dir).to_parquet(path, index=False)
    return path


# ---- Task 1.7: single-pass parse + full run ----
def _fan_out(events, n: int, maxsize: int = 2000):
    """Feed one event iterator to n consumer generators (threads, bounded queues)."""
    import queue
    import threading

    qs = [queue.Queue(maxsize) for _ in range(n)]
    done = object()

    def gen(q):
        while True:
            item = q.get()
            if item is done:
                return
            yield item

    return qs, done, gen


def parse_series_all(
    series_id: str, data_dir: Path | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One pass over the feed -> (states, states_3s, events, objectives)."""
    import threading

    d = _resolve_data_dir(data_dir)
    valid = set(load_roster(series_id, d))
    path = d / "lol" / f"events_{series_id}_grid.jsonl.zst"
    fns = [parse_series_states, parse_series_events, parse_series_objectives]
    qs, done, gen = _fan_out(None, len(fns))
    results: list = [None] * len(fns)

    def run(i: int) -> None:
        try:
            results[i] = fns[i](series_id, d, valid, events=gen(qs[i]))
        except BaseException as e:  # keep draining so the producer never blocks
            results[i] = e
            while qs[i].get() is not done:
                pass

    threads = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(len(fns))]
    for t in threads:
        t.start()
    try:
        for ev in iter_events(path, valid_game_ids=valid, apply_reversals=True, include_cancelled=True):
            for q in qs:
                q.put(ev)
    finally:
        for q in qs:
            q.put(done)
        for t in threads:
            t.join()
    for r in results:
        if isinstance(r, BaseException):
            raise r
    states, events, objectives = results
    return states, resample_states_3s(states), events, objectives


def _team_role_stats(states: pd.DataFrame) -> tuple[int, int, list[str]]:
    """(teams total, teams with strict 5-role bijection, descriptions of bad teams)."""
    if states.empty:
        return 0, 0, []
    x = states.drop_duplicates(["game_id", "player_id"])
    total = ok = 0
    bad: list[str] = []
    for (gid, tid), g in x.groupby(["game_id", "team_id"]):
        total += 1
        if len(g) == 5 and set(g["role"]) == set(ROLES):
            ok += 1
        else:
            bad.append(f"{gid}/{tid}: {sorted(g['role'])}")
    return total, ok, bad


def _series_worker(args: tuple) -> dict:
    series_id, data_dir, out_dir = args
    res: dict = {"series_id": series_id, "ok": False, "error": None, "games": [], "rows": {},
                 "teams": 0, "teams_ok": 0, "bad_teams": [], "seconds": 0.0}
    t0 = time.time()
    try:
        states, s3, ev, obj = parse_series_all(series_id, data_dir)
        out = Path(out_dir)
        for name, df in (("states", states), ("states_3s", s3), ("events", ev), ("objectives", obj)):
            (out / name).mkdir(parents=True, exist_ok=True)
            df.to_parquet(out / name / f"{series_id}.parquet", index=False)
            res["rows"][name] = len(df)
        res["games"] = sorted(s3["game_id"].unique()) if len(s3) else []
        res["teams"], res["teams_ok"], res["bad_teams"] = _team_role_stats(states)
        res["ok"] = bool(res["games"])
        if not res["ok"]:
            res["error"] = "no states rows produced"
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc(limit=3)
    res["seconds"] = time.time() - t0
    return res


def parse_all_series(data_dir: Path | None = None, out_dir: Path | None = None, max_workers: int = 12) -> dict:
    """Parse every series in lol/series.csv in parallel; write parquet + artifacts/parse_report.md."""
    d = _resolve_data_dir(data_dir)
    out = Path(out_dir) if out_dir else ARTIFACTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    series_ids = [r["series_id"] for r in load_lol_series(d)]
    games_by_series: dict[str, set[str]] = {}
    game_info: dict[str, dict] = {}
    for g in load_lol_games(d):
        games_by_series.setdefault(g["series_id"], set()).add(g["game_id"])
        game_info[g["game_id"]] = g
    all_games = set().union(*games_by_series.values()) if games_by_series else set()
    t0 = time.time()
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_series_worker, (s, d, out)): s for s in series_ids}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                results.append(f.result())
            except Exception as e:  # worker crash
                results.append({"series_id": futs[f], "ok": False, "error": f"{type(e).__name__}: {e}",
                                "games": [], "rows": {}, "teams": 0, "teams_ok": 0, "bad_teams": [],
                                "seconds": 0.0})
            if i % 50 == 0 or i == len(series_ids):
                nok = sum(r["ok"] for r in results)
                print(f"[{i}/{len(series_ids)}] ok={nok} failed={i - nok} elapsed={time.time() - t0:.0f}s", flush=True)
    results.sort(key=lambda r: r["series_id"])
    parsed_games = {g for r in results for g in r["games"]}
    rows = {k: sum(r["rows"].get(k, 0) for r in results) for k in ("states", "states_3s", "events", "objectives")}
    teams = sum(r["teams"] for r in results)
    teams_ok = sum(r["teams_ok"] for r in results)
    failed_series = [(r["series_id"], r["error"]) for r in results if not r["ok"]]
    failed_games = []
    for r in results:
        for g in sorted(games_by_series.get(r["series_id"], set()) - set(r["games"])):
            gi = game_info[g]
            reason = r["error"] or "game absent from parsed states"
            if not gi.get("started_at") and gi.get("finished") != "True":
                reason += " (meta/games.csv: started_at empty and finished=False, i.e. game never played)"
            failed_games.append((r["series_id"], g, reason))
    summary = {
        "series_total": len(series_ids), "series_ok": len(series_ids) - len(failed_series),
        "games_total": len(all_games), "games_ok": len(parsed_games & all_games),
        "rows": rows, "teams_total": teams, "teams_bijection": teams_ok,
        "bijection_fraction": teams_ok / teams if teams else 0.0,
        "failed_series": failed_series, "failed_games": failed_games,
        "elapsed_s": time.time() - t0,
    }
    bad = [b for r in results for b in r["bad_teams"]]
    slow = sorted(results, key=lambda r: -r["seconds"])[:5]
    lines = [
        "# Parse report (Task 1.7)", "",
        f"- Series parsed: **{summary['series_ok']} / {summary['series_total']}**",
        f"- Games parsed: **{summary['games_ok']} / {summary['games_total']}** "
        f"({summary['games_ok'] / max(summary['games_total'], 1):.2%})",
        f"- Rows: states={rows['states']:,}, states_3s={rows['states_3s']:,}, "
        f"events={rows['events']:,}, objectives={rows['objectives']:,}",
        f"- Teams with strict 5-role bijection: **{teams_ok} / {teams}** ({summary['bijection_fraction']:.2%})",
        f"- Workers: {max_workers}; wall time {summary['elapsed_s']:.0f} s", "",
        f"## Failed series ({len(failed_series)})", "",
        *([f"- {s}: {e}" for s, e in failed_series] or ["None."]), "",
        f"## Failed games ({len(failed_games)})", "",
        *([f"- series {s} game {g}: {e}" for s, g, e in failed_games] or ["None."]), "",
        f"## Teams without a 5-role bijection ({len(bad)})", "",
        *([f"- {b}" for b in bad] or ["None."]), "",
        "## Slowest series", "",
        *[f"- {r['series_id']}: {r['seconds']:.1f} s" for r in slow], "",
    ]
    (out / "parse_report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = parse_all_series()
    print({k: v for k, v in s.items() if k not in ("failed_series", "failed_games")})
    print("failed series:", len(s["failed_series"]), "failed games:", len(s["failed_games"]))