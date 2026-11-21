"""Streaming reader for GRID LoL event feeds (.zst, one JSON envelope per line)."""
from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from pathlib import Path
from typing import IO

from src.config import PROJECT_ROOT, get_data_dir


def _resolve_data_dir(data_dir: Path | None) -> Path:
    d = Path(data_dir) if data_dir is not None else get_data_dir()
    return d if d.is_absolute() else PROJECT_ROOT / d


def _open_zst_text(path: str | Path) -> IO[str]:
    """Open a .zst file as a text stream (decompresses incrementally)."""
    try:
        import zstandard

        return zstandard.open(path, "rt", encoding="utf-8")
    except ImportError:  # Python 3.14+
        from compression import zstd

        return zstd.open(path, "rt", encoding="utf-8")


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_lol_games(data_dir: Path | None = None) -> list[dict]:
    rows = _read_csv(_resolve_data_dir(data_dir) / "meta" / "games.csv")
    return [r for r in rows if r.get("title") == "lol"]


def load_lol_series(data_dir: Path | None = None) -> list[dict]:
    return _read_csv(_resolve_data_dir(data_dir) / "lol" / "series.csv")


def get_valid_game_ids(series_id: str | None = None, data_dir: Path | None = None) -> set[str]:
    """Game ids listed in meta/games.csv (optionally for one series)."""
    return {
        g["game_id"]
        for g in load_lol_games(data_dir)
        if series_id is None or g["series_id"] == str(series_id)
    }


def get_event_game_id(event: dict, current_game_id: str | None = None) -> str | None:
    """Game id an event belongs to, falling back to `current_game_id`.

    Note: the `actor.state.game` sub-object of player/team actors has the *player's* id
    (verified on series 2754338), so it is deliberately not used as a game id.
    """
    actor = event.get("actor") or {}
    target = event.get("target") or {}
    if actor.get("type") == "game":
        return actor.get("id")
    if target.get("type") == "game":
        return target.get("id")
    games = (event.get("seriesState") or {}).get("games")
    if games:
        started = [g for g in games if g.get("started")]
        running = [g for g in started if not g.get("finished")]
        if running:
            return running[-1].get("id")
        if started:
            return started[-1].get("id")
    return current_game_id


def _action(event: dict) -> str:
    action = event.get("action")
    if action is None:
        parts = str(event.get("type", "")).split("-", 2)
        action = parts[1] if len(parts) == 3 else ""
    return action


def _actor_target_ids(event: dict) -> tuple[str | None, str | None]:
    return (event.get("actor") or {}).get("id"), (event.get("target") or {}).get("id")


def _lines(path: str | Path) -> Iterator[dict]:
    with _open_zst_text(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def scan_feed(path: str | Path) -> tuple[set[str], set[str]]:
    """First pass: (rolled_back_game_ids, cancelled_event_ids).

    cancelled_event_ids holds both the reversal events and the events they undo.
    Reversals are matched by `revertedEventId`; if absent, by the most recent earlier
    event with the same (game_id, type without '!', actor_id, target_id).
    """
    rolled_back: set[str] = set()
    cancelled: set[str] = set()
    last_by_key: dict[tuple, list[str]] = {}
    current: str | None = None
    for env in _lines(path):
        for ev in env.get("events", []):
            gid = get_event_game_id(ev, current)
            if ev.get("type") != "series-!started-game" and gid:
                current = gid
            if ev.get("type") == "series-!started-game":
                if gid:
                    rolled_back.add(gid)
                continue
            actor_id, target_id = _actor_target_ids(ev)
            action = _action(ev)
            if action.startswith("!"):
                if ev.get("id"):
                    cancelled.add(ev["id"])
                reverted = ev.get("revertedEventId")
                if reverted:
                    cancelled.add(reverted)
                else:
                    typ = ev["type"].replace("-!", "-", 1)
                    stack = last_by_key.get((gid, typ, actor_id, target_id))
                    if stack:
                        cancelled.add(stack.pop())
            elif ev.get("id"):
                last_by_key.setdefault((gid, ev["type"], actor_id, target_id), []).append(ev["id"])
    return rolled_back, cancelled


def _walk(
    path: str | Path,
    valid_game_ids: set[str] | None,
    rolled_back: set[str],
) -> Iterator[tuple[dict, list[tuple[dict, str | None]]]]:
    """Yield (envelope, [(event, game_id)]) with events of dropped games removed."""
    current: str | None = None
    for env in _lines(path):
        kept: list[tuple[dict, str | None]] = []
        events = env.get("events", [])
        for ev in events:
            gid = get_event_game_id(ev, current)
            if gid:
                current = gid
            if gid and (gid in rolled_back or (valid_game_ids is not None and gid not in valid_game_ids)):
                continue
            kept.append((ev, gid))
        if kept or not events:
            yield env, kept


def stream_envelopes(path: str | Path, valid_game_ids: set[str] | None = None) -> Iterator[dict]:
    """Stream envelopes line by line; events of rolled-back / invalid games are dropped.

    Envelopes keep their full contents (incl. seriesState snapshots) and `!` events.
    Envelopes whose events were all dropped are skipped.
    """
    rolled_back, _ = scan_feed(path)
    for env, kept in _walk(path, valid_game_ids, rolled_back):
        if len(kept) == len(env.get("events", [])):
            yield env
        else:
            yield {**env, "events": [ev for ev, _ in kept]}


def iter_events(
    path: str | Path,
    valid_game_ids: set[str] | None = None,
    apply_reversals: bool = True,
    include_cancelled: bool = False,
) -> Iterator[dict]:
    """Yield events augmented with occurredAt, sequenceNumber, seriesId, game_id.

    apply_reversals=True removes `!` events and the events they undo. Those events carry
    seriesState snapshots, so pass include_cancelled=True (Task 1.2 states table) to still
    receive them, flagged with `cancelled=True` (all events carry a `cancelled` key).
    """
    rolled_back, cancelled_ids = scan_feed(path)
    if not apply_reversals:
        cancelled_ids = set()
    for env, kept in _walk(path, valid_game_ids, rolled_back):
        for ev, gid in kept:
            is_cancelled = ev.get("id") in cancelled_ids
            if is_cancelled and not include_cancelled:
                continue
            yield {
                **ev,
                "occurredAt": env.get("occurredAt"),
                "sequenceNumber": env.get("sequenceNumber"),
                "seriesId": env.get("seriesId"),
                "game_id": gid,
                "cancelled": is_cancelled,
            }
