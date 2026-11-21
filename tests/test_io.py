import json
from collections import Counter
from pathlib import Path

import pytest
import zstandard

from src.config import PROJECT_ROOT, get_data_dir
from src.io import (
    get_event_game_id,
    get_valid_game_ids,
    iter_events,
    load_lol_games,
    load_lol_series,
    stream_envelopes,
)

_d = get_data_dir()
DATA_DIR = _d if _d.is_absolute() else PROJECT_ROOT / _d
REAL = DATA_DIR / "lol" / "events_2754338_grid.jsonl.zst"
needs_data = pytest.mark.skipif(not REAL.exists(), reason="GRID data not present")


def _direct_count(path: Path) -> tuple[int, Counter]:
    n, c = 0, Counter()
    with zstandard.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            env = json.loads(line)
            n += 1
            c.update(e["type"] for e in env["events"])
    return n, c


@needs_data
def test_counts_match_direct_count() -> None:
    n, c = _direct_count(REAL)
    envs = list(stream_envelopes(REAL))
    assert len(envs) == n == 2413
    assert Counter(e["type"] for env in envs for e in env["events"]) == c
    evs = list(iter_events(REAL, apply_reversals=False))
    assert Counter(e["type"] for e in evs) == c
    assert sum(c.values()) == 2700


@needs_data
def test_reversals_cancel_purchases() -> None:
    _, c = _direct_count(REAL)
    n_rev = c["player-!purchased-item"]
    assert n_rev == 19  # actual count in this feed (task text said 52)
    evs = list(iter_events(REAL, apply_reversals=True))
    out = Counter(e["type"] for e in evs)
    assert not any("-!" in t for t in out)
    assert out["player-purchased-item"] == c["player-purchased-item"] - n_rev
    kept = list(iter_events(REAL, apply_reversals=True, include_cancelled=True))
    assert len(kept) == sum(c.values())
    assert sum(e["cancelled"] for e in kept) == 2 * n_rev


@needs_data
def test_game_ids_valid_series() -> None:
    valid = get_valid_game_ids("2754338")
    assert valid
    gids = {e["game_id"] for e in iter_events(REAL, valid_game_ids=valid)}
    assert gids <= valid | {None}
    assert len(valid) >= 1


@needs_data
def test_csv_helpers() -> None:
    assert len(load_lol_series()) == 745
    assert len(load_lol_games()) == 1739


def _ev(i, typ, actor=None, target=None, **kw):
    return {"id": i, "type": typ, "action": typ.split("-")[1], "actor": actor or {}, "target": target or {}, **kw}


def _write(path: Path, envs: list[dict]) -> None:
    with zstandard.open(path, "wt", encoding="utf-8") as f:
        for e in envs:
            f.write(json.dumps(e) + "\n")


def test_rolled_back_game_dropped(tmp_path: Path) -> None:
    g = lambda i: {"type": "game", "id": i}
    envs = [
        {"occurredAt": "t0", "sequenceNumber": 1, "seriesId": "s", "events": [_ev("a", "series-started-game", {"type": "series", "id": "s"}, g("bad"))]},
        {"occurredAt": "t1", "sequenceNumber": 2, "seriesId": "s", "events": [_ev("b", "player-killed-player", {"type": "player", "id": "1"}, {"type": "player", "id": "2"}, seriesState={"games": [{"id": "bad", "started": True, "finished": False}]})]},
        {"occurredAt": "t2", "sequenceNumber": 3, "seriesId": "s", "events": [_ev("c", "series-!started-game", {"type": "series", "id": "s"}, g("bad"))]},
        {"occurredAt": "t3", "sequenceNumber": 4, "seriesId": "s", "events": [_ev("d", "series-started-game", {"type": "series", "id": "s"}, g("good"))]},
        {"occurredAt": "t4", "sequenceNumber": 5, "seriesId": "s", "events": [_ev("e", "player-killed-player", {"type": "player", "id": "1"}, {"type": "player", "id": "2"}, seriesState={"games": [{"id": "bad", "started": True, "finished": True}, {"id": "good", "started": True, "finished": False}]})]},
    ]
    p = tmp_path / "x.jsonl.zst"
    _write(p, envs)
    evs = list(iter_events(p))
    assert [e["id"] for e in evs] == ["d", "e"]
    assert {e["game_id"] for e in evs} == {"good"}
    assert len(list(stream_envelopes(p))) == 2
    assert [e["id"] for e in iter_events(p, valid_game_ids={"good"})] == ["d", "e"]


def test_reversal_fallback_without_reverted_id(tmp_path: Path) -> None:
    a = {"type": "player", "id": "1"}
    it = {"type": "item", "id": "i"}
    envs = [
        {"occurredAt": "t", "sequenceNumber": n, "seriesId": "s", "events": [e]}
        for n, e in enumerate([_ev("p1", "player-purchased-item", a, it), _ev("p2", "player-purchased-item", a, it), _ev("r", "player-!purchased-item", a, it)])
    ]
    p = tmp_path / "y.jsonl.zst"
    _write(p, envs)
    assert [e["id"] for e in iter_events(p)] == ["p1"]


def test_get_event_game_id() -> None:
    assert get_event_game_id({"target": {"type": "game", "id": "g"}}) == "g"
    assert get_event_game_id({"actor": {"type": "game", "id": "h"}}) == "h"
    ss = {"seriesState": {"games": [{"id": "a", "started": True, "finished": True}, {"id": "b", "started": True, "finished": False}]}}
    assert get_event_game_id(ss) == "b"
    assert get_event_game_id({}, "cur") == "cur"
