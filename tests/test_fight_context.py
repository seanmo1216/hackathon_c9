from __future__ import annotations

import pandas as pd

from src.fight_context import fight_context_mask


def _kill(t, x, y, actor="K", target="V", target_team="T2", game="g1"):
    return dict(game_id=game, type="player-killed-player", t=t, x=x, y=y,
                actor_id=actor, target_id=target, target_team_id=target_team)


def _win(t0, x=5000.0, y=5000.0, pid="P", team="T1", unk=False):
    return dict(game_id="g1", series_id="s", t_start=t0, t_end=t0 + 15, player_id=pid, team_id=team,
                x=x, y=y, position_unknown=unk)


def test_fight_context_mask_cases():
    events = pd.DataFrame([
        _kill(100, 6000, 5000),                       # 1000 u from window A
        _kill(200, 14000, 14000),                     # far from window B
        _kill(300, 5000, 5000),                       # 25 s before window D starts (t_start 325)
        _kill(400, 14000, 14000, target="a1", target_team="T1"),  # two T1 deaths far away -> wipe for window E
        _kill(405, 14000, 14000, target="a2", target_team="T1"),
        _kill(500, 14000, 14000, actor="P"),          # player is killer, far away -> window F
        _kill(600, 5000, 5000),                       # near, but position unknown -> window G False
        dict(game_id="g1", type="player-took-tower", t=700, x=5000, y=5000,
             actor_id="P", target_id="x", target_team_id="T2"),  # non-kill event ignored (window H)
    ])
    wins = pd.DataFrame([
        _win(95),            # A near kill -> True
        _win(195),           # B far kill -> False
        _win(325),           # D kill 25 s before t_start -> False
        _win(405),           # E wipe -> True
        _win(495),           # F player is killer -> True
        _win(595, unk=True), # G unknown position, not involved -> False
        _win(695),           # H -> False
    ])
    got = fight_context_mask(wins, events).tolist()
    assert got == [True, False, False, True, True, False, False]


def test_lookback_boundary_and_empty():
    events = pd.DataFrame([_kill(100, 5000, 5000)])
    assert fight_context_mask(pd.DataFrame([_win(120)]), events).tolist() == [True]   # exactly 20 s before
    assert fight_context_mask(pd.DataFrame([_win(121)]), events).tolist() == [False]  # 21 s before
    assert len(fight_context_mask(pd.DataFrame([_win(0)]).iloc[:0], events)) == 0
