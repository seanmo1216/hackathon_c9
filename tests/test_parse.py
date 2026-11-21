import numpy as np
import pandas as pd
import pytest

from src.config import ARTIFACTS_DIR
from src.io import _resolve_data_dir, load_lol_games
from src.parse import (
    EVENT_COLUMNS, OBJECTIVE_COLUMNS, STATE_COLUMNS, _classify_objective, _merge_player, _slot,
    parse_series_states, resample_states_3s, write_series_events, write_series_objectives, write_series_states,
    write_series_states_3s,
)

SERIES = "2754338"
REAL = _resolve_data_dir(None) / "lol" / f"events_{SERIES}_grid.jsonl.zst"
needs_data = pytest.mark.skipif(not REAL.exists(), reason="GRID data not present")


@pytest.fixture(scope="module")
def states() -> pd.DataFrame:
    path = write_series_states(SERIES)
    assert path == ARTIFACTS_DIR / "states" / f"{SERIES}.parquet"
    return pd.read_parquet(path)


@needs_data
def test_columns_and_games(states: pd.DataFrame) -> None:
    assert set(STATE_COLUMNS) <= set(states.columns)
    assert states["game_id"].nunique() >= 2
    print("rows", len(states), "games", states["game_id"].nunique())


@needs_data
def test_ten_players_per_game(states: pd.DataFrame) -> None:
    assert (states.groupby("game_id")["player_id"].nunique() == 10).all()


@needs_data
def test_positions_in_bounds(states: pd.DataFrame) -> None:
    assert "out_of_bounds" in states.columns
    assert states["out_of_bounds"].dtype == bool
    expected_oob = ~(states["x"].between(300, 16000) & states["y"].between(200, 16000))
    assert (states["out_of_bounds"] == expected_oob).all()
    oob = states[states["out_of_bounds"]]
    oob_share = float(states["out_of_bounds"].mean())
    print(
        f"out_of_bounds: {len(oob)}/{len(states)} ({oob_share:.4%}), "
        f"x in [{oob['x'].min()}, {oob['x'].max()}], y in [{oob['y'].min()}, {oob['y'].max()}], "
        f"sides={oob['side'].value_counts().to_dict()}"
    )
    # Expect small share (< 2%) and exclusively in blue fountain/spawn area (x <= 600, y <= 700)
    assert oob_share < 0.02
    assert (oob["x"] <= 600).all() and (oob["y"] <= 700).all()
    assert (oob["side"] == "blue").all()


@needs_data
def test_median_gap(states: pd.DataFrame) -> None:
    for (gid, pid), g in states.groupby(["game_id", "player_id"]):
        med = np.median(np.diff(g["t_seconds"].to_numpy()))
        assert 2 <= med <= 3, (gid, pid, med)


@needs_data
def test_unique_and_no_leading_nan(states: pd.DataFrame) -> None:
    assert not states.duplicated(["game_id", "t_seconds", "player_id"]).any()
    early = states[states["t_seconds"] <= 10]
    assert len(early) > 0
    assert early[["hp", "max_hp", "armor"]].notna().all().all()


def test_merge_player_unit() -> None:
    b = {"min": {"x": 300.0, "y": 200.0}, "max": {"x": 16000.0, "y": 16000.0}}
    st = {"level": 1, "q_ready": True, "r_ready": False}
    _merge_player(st, {
        "currentHealth": 5, "position": {"x": 130, "y": 135},
        "objectives": [{"id": "increaseLevel", "type": "increaseLevel", "completionCount": 3}],
        "abilities": [{"id": "k-sante-r", "ready": True}, {"id": "ahri-q", "ready": False}],
        "respawnClock": {"currentSeconds": 12},
    }, b)
    assert (st["x"], st["y"]) == (130.0, 135.0)
    assert st["out_of_bounds"] is True
    assert st["level"] == 4 and st["r_ready"] is True and st["q_ready"] is False
    assert st["hp"] == 5 and st["respawn_clock"] == 12.0
    _merge_player(st, {"position": {"x": 500, "y": 500}}, b)
    assert (st["x"], st["y"]) == (500.0, 500.0) and st["out_of_bounds"] is False
    assert _slot({"name": "x-e"}) == "e"


# ---- Task 1.3: events table ----
ITEM_EVENTS = ["player-purchased-item", "player-lost-item", "player-sold-item",
               "player-acquired-item", "player-pickedUp-item"]
BOX_SCORE = {1: (18, 2), 2: (5, 13), 3: (17, 22)}


@pytest.fixture(scope="module")
def events() -> pd.DataFrame:
    path = write_series_events(SERIES)
    assert path == ARTIFACTS_DIR / "events" / f"{SERIES}.parquet"
    return pd.read_parquet(path)


@needs_data
def test_event_columns(events: pd.DataFrame) -> None:
    assert set(EVENT_COLUMNS) <= set(events.columns)
    assert events["game_id"].notna().all() and events["game_id"].nunique() == 3
    assert not events["type"].str.contains("-!").any()
    print("event rows", len(events))


@needs_data
def test_kills_match_box_score(events: pd.DataFrame) -> None:
    games = [g for g in load_lol_games() if g["series_id"] == SERIES]
    assert len(games) == 3
    kills = events[events["type"] == "player-killed-player"]
    for g in games:
        gk = kills[kills["game_id"] == g["game_id"]]
        by_team = gk["actor_team_id"].value_counts()
        got = (int(by_team.get(g["team1_id"], 0)), int(by_team.get(g["team2_id"], 0)))
        assert got == (int(g["team1_score"]), int(g["team2_score"])), (g["game_id"], got)
        assert sorted(got) == sorted(BOX_SCORE[int(g["game_number"])]) if "game_number" in g else True


@needs_data
def test_item_names_present(events: pd.DataFrame) -> None:
    items = events[events["type"].isin(ITEM_EVENTS)]
    assert len(items) > 0
    assert items["item_name"].notna().all(), items[items["item_name"].isna()]["type"].value_counts()
    lost = events[events["type"] == "player-lost-item"]
    assert (lost["item_name"] == "Control Ward").any()
    assert events[~events["type"].isin(ITEM_EVENTS)]["item_name"].isna().all()


@needs_data
def test_player_event_positions(events: pd.DataFrame) -> None:
    pe = events[events["type"].str.startswith("player-") & (events["t"] >= 1)]
    assert len(pe) > 0
    assert pe[["x", "y"]].notna().all().all(), len(pe[pe["x"].isna()])
    assert pe["x"].between(300, 16000).all() and pe["y"].between(200, 16000).all()
    assert (events["x"].fillna(0) == events["actor_x"].fillna(0)).all()


# ---- Task 1.4: objectives table ----
def _final_snapshots() -> dict[str, dict]:
    """game_id -> last seen game dict from seriesState."""
    from src.io import iter_events
    last: dict[str, dict] = {}
    for ev in iter_events(REAL, apply_reversals=True, include_cancelled=True):
        for g in (ev.get("seriesState") or {}).get("games") or []:
            if g.get("started"):
                last[g["id"]] = g
    return last


@pytest.fixture(scope="module")
def objectives() -> pd.DataFrame:
    path = write_series_objectives(SERIES)
    assert path == ARTIFACTS_DIR / "objectives" / f"{SERIES}.parquet"
    return pd.read_parquet(path)


@pytest.fixture(scope="module")
def finals() -> dict[str, dict]:
    return _final_snapshots()


def test_classify_objective_unit() -> None:
    assert _classify_objective("player-killed-ATierNPC", {"type": "ATierNPC", "id": "voidGrub2"}) == ("kill", "grub")
    assert _classify_objective("game-respawned-STierNPC", {"type": "STierNPC", "id": "elderDragon"}) == ("spawn", "elder_dragon")
    assert _classify_objective("player-killed-BTierNPC", {"type": "BTierNPC", "id": "riftScuttlerBot"}) is None
    assert _classify_objective("team-destroyed-tower", {"type": "tower"}) == ("destroy", "tower")
    assert _classify_objective("player-completed-destroyTurretPlateTop", {"type": "x"}) == ("destroy", "plate")
    assert _classify_objective("player-completed-slayBaron", {"type": "slayBaron"}) is None
    assert _classify_objective("game-respawned-fortifier", {"type": "fortifier"}) == ("respawn", "inhibitor")


@needs_data
def test_objective_columns(objectives: pd.DataFrame) -> None:
    assert list(objectives.columns) == OBJECTIVE_COLUMNS
    assert objectives["game_id"].nunique() == 3
    assert set(objectives["action"]) <= {"spawn", "kill", "destroy", "respawn"}
    assert set(objectives["objective_family"]) <= {
        "dragon", "elder_dragon", "baron", "herald", "grub", "atakhan", "tower", "plate", "inhibitor", "nexus"}
    assert objectives[objectives["action"] == "spawn"]["team_id"].isna().all()
    assert objectives[objectives["action"].isin(["kill", "destroy"])]["team_id"].notna().all()
    print("objective rows", len(objectives), objectives["objective_family"].value_counts().to_dict())


SLAY_FAMILY = {
    "slayOceanDrake": ("dragon", "oceanDrake"), "slayHextechDrake": ("dragon", "hextechDrake"),
    "slayMountainDrake": ("dragon", "mountainDrake"), "slayCloudDrake": ("dragon", "cloudDrake"),
    "slayInfernalDrake": ("dragon", "infernalDrake"), "slayChemtechDrake": ("dragon", "chemtechDrake"),
    "slayElderDragon": ("elder_dragon", "elderDragon"), "slayBaron": ("baron", "baron"),
    "slayRiftHerald": ("herald", "riftHerald"), "slayVoidGrub": ("grub", None),
    "slayVoraciousAtakhan": ("atakhan", "voraciousAtakhan"), "slayRuinousAtakhan": ("atakhan", "ruinousAtakhan"),
    "destroyTower": ("tower", None), "destroyFortifier": ("inhibitor", None), "destroyNexus": ("nexus", None),
}


@needs_data
def test_objective_counts_match_final_snapshot(objectives: pd.DataFrame, finals: dict[str, dict]) -> None:
    assert len(finals) == 3
    checked = 0
    for gid, g in finals.items():
        og = objectives[objectives["game_id"] == gid]
        kills = og[og["action"].isin(["kill", "destroy"])]
        for team in g["teams"]:
            tk = kills[kills["team_id"] == team["id"]]
            plates = 0
            for o in team.get("objectives") or []:
                oid, cnt = o["id"], int(o.get("completionCount") or 0)
                if oid.startswith("destroyTurretPlate"):
                    plates += cnt
                    got = int((tk["objective_id"] == oid).sum())
                    assert got == cnt, (gid, team["id"], oid, got, cnt)
                    checked += 1
                elif oid in SLAY_FAMILY:
                    fam, nid = SLAY_FAMILY[oid]
                    m = tk["objective_family"] == fam
                    if nid:
                        m &= tk["objective_id"] == nid
                    assert int(m.sum()) == cnt, (gid, team["id"], oid, int(m.sum()), cnt)
                    checked += 1
            assert int((tk["objective_family"] == "plate").sum()) == plates, (gid, team["id"])
        st = {s["id"]: s for s in g.get("structures") or []}
        for fam, key in (("tower", "turret"), ("nexus", "nexus")):
            ev_ids = set(kills[kills["objective_family"] == fam]["objective_id"])
            snap_ids = {i for i, s in st.items() if key in i and s.get("destroyed")}
            assert ev_ids == snap_ids, (gid, fam, ev_ids ^ snap_ids)
            checked += 1
        inh = og[og["objective_family"] == "inhibitor"]
        net = inh.groupby("objective_id")["action"].apply(lambda a: (a == "destroy").sum() - (a == "respawn").sum())
        snap_inh = {i for i, s in st.items() if "inhibitor" in i and s.get("destroyed")}
        assert set(net[net > 0].index) == snap_inh and (net >= 0).all(), (gid, net.to_dict(), snap_inh)
        checked += 1
    print("objective count checks", checked)


# ---- Task 1.5: roles ----
SERIES_B = "2754505"
REAL_B = _resolve_data_dir(None) / "lol" / f"events_{SERIES_B}_grid.jsonl.zst"
needs_both = pytest.mark.skipif(not (REAL.exists() and REAL_B.exists()), reason="GRID data not present")
ROLE_SET = {"top", "jg", "mid", "bot", "sup"}
# series 2754338 (same roles in all 3 games), keyed by player name
EXPECTED_A = {
    "Rich": "top", "Sponge": "jg", "Ucal": "mid", "LazyFeel": "bot", "Andil": "sup",
    "Morgan": "top", "HamBak": "jg", "Clozer": "mid", "Hype": "bot", "Pollu": "sup",
}
EXPECTED_B = {
    "Thanatos": "top", "Blaber": "jg", "Loki": "mid", "Zven": "bot", "Vulcan": "sup",
    "Licorice": "top", "Oddielan": "jg", "Saint": "mid", "Hena": "bot", "Lyonz": "sup",
}


@pytest.fixture(scope="module")
def states_b() -> pd.DataFrame:
    path = write_series_states(SERIES_B)
    assert path == ARTIFACTS_DIR / "states" / f"{SERIES_B}.parquet"
    return pd.read_parquet(path)


def _check_roles(df: pd.DataFrame, expected: dict[str, str], n_games: int) -> None:
    assert "role" in df.columns
    x = df.drop_duplicates(["game_id", "player_id"]).assign(name=lambda d: d["player_name"].str.strip())
    assert x["game_id"].nunique() == n_games
    teams = x.groupby(["game_id", "team_id"])["role"].agg(list)
    assert len(teams) == 2 * n_games
    assert all(len(r) == 5 and set(r) == ROLE_SET for r in teams), teams.to_dict()
    for r in x.itertuples():
        assert expected[r.name] == r.role, (r.game_id, r.name, r.champion, r.role)


@needs_data
def test_roles_series_2754338(states: pd.DataFrame) -> None:
    assert (ARTIFACTS_DIR / "states" / f"{SERIES}.parquet").exists()
    _check_roles(pd.read_parquet(ARTIFACTS_DIR / "states" / f"{SERIES}.parquet"), EXPECTED_A, 3)


@needs_both
def test_roles_series_2754505(states_b: pd.DataFrame) -> None:
    _check_roles(states_b, EXPECTED_B, 2)
    hena = states_b[states_b["player_name"].str.strip() == "Hena"]
    assert set(hena["role"]) == {"bot"} and hena["game_id"].nunique() == 2


# ---- Task 1.6: 3 s resampling ----
def test_resample_synthetic_gaps() -> None:
    obs = pd.DataFrame({
        "game_id": "g", "player_id": "p", "t_seconds": [0.0, 6.0, 21.0],
        "x": [1000.0, 2000.0, 5000.0], "y": [1000.0, 1000.0, 4000.0],
        "gold": [100, 200, 300], "hp": [50, 60, 70], "max_hp": [100, 100, 0],
        "r_ready": [False, True, False],
    })
    r = resample_states_3s(obs).set_index("t_seconds")
    assert list(r.index) == [0, 3, 6, 9, 12, 15, 18, 21] or list(r.index) == [0, 3, 6, 9, 12, 15, 18, 21][0:]
    assert (np.diff(r.index.to_numpy()) == 3).all()
    # 6 s gap: linear interpolation, known
    assert r.loc[3, "gap_s"] == 6.0 and not r.loc[3, "position_unknown"]
    assert r.loc[3, "x"] == pytest.approx(1500.0) and r.loc[3, "y"] == pytest.approx(1000.0)
    # observed points: gap 0
    assert r.loc[6, "gap_s"] == 0.0 and r.loc[6, "x"] == 2000.0
    # 15 s gap: unknown
    for t in (9, 12, 15, 18):
        assert r.loc[t, "gap_s"] == 15.0 and r.loc[t, "position_unknown"]
        assert np.isnan(r.loc[t, "x"]) and np.isnan(r.loc[t, "y"])
    assert r.loc[9, "x_interp"] == pytest.approx(2000 + 3000 * 3 / 15)
    # forward fill only (no leakage from future), aliases
    assert r.loc[3, "gold"] == 100 and r.loc[18, "gold"] == 200 and r.loc[21, "gold"] == 300
    assert r.loc[3, "hp_pct"] == 0.5 and r.loc[21, "hp_pct"] == 0.0
    assert bool(r.loc[9, "ult_ready"]) is True and (r["t"] == r.index).all()


def test_resample_leading_and_trailing_gap() -> None:
    obs = pd.DataFrame({
        "game_id": "g", "player_id": ["a", "a", "b", "b"], "t_seconds": [2.0, 5.0, 0.5, 20.0],
        "x": [400.0, 500.0, 400.0, 600.0], "y": [300.0, 300.0, 300.0, 300.0],
        "hp": 1, "max_hp": 2, "r_ready": False,
    })
    r = resample_states_3s(obs)
    assert r.groupby("player_id").size().nunique() == 1  # shared grid
    a = r[r["player_id"] == "a"].set_index("t_seconds")
    assert a.loc[12, "gap_s"] == 7.0 and a.loc[12, "x"] == 500.0  # trailing, <=10 s: held
    assert a.loc[18, "gap_s"] == 13.0 and a.loc[18, "position_unknown"] and np.isnan(a.loc[18, "x"])


@pytest.fixture(scope="module")
def states_3s() -> pd.DataFrame:
    path = write_series_states_3s(SERIES)
    assert path == ARTIFACTS_DIR / "states_3s" / f"{SERIES}.parquet"
    return pd.read_parquet(path)


@needs_data
def test_states_3s_regular_grid(states_3s: pd.DataFrame) -> None:
    assert states_3s["game_id"].nunique() == 3
    for gid, g in states_3s.groupby("game_id"):
        assert g["player_id"].nunique() == 10
        counts = g.groupby("player_id").size()
        assert counts.nunique() == 1, (gid, counts.to_dict())
        for pid, p in g.groupby("player_id"):
            assert (np.diff(p["t_seconds"].to_numpy()) == 3).all()
        first = g[g["player_id"] == g["player_id"].iloc[0]]["t_seconds"].to_numpy()
        assert all((p["t_seconds"].to_numpy() == first).all() for _, p in g.groupby("player_id"))
        print(gid, "rows/player", int(counts.iloc[0]))
    assert (states_3s["t"] == states_3s["t_seconds"]).all()


@needs_data
def test_states_3s_positions(states_3s: pd.DataFrame) -> None:
    known = states_3s[states_3s["gap_s"] <= 10.0]
    assert known[["x", "y"]].notna().all().all()
    assert not known["position_unknown"].any()
    unk = states_3s[states_3s["gap_s"] > 10.0]
    assert unk["position_unknown"].all() and unk[["x", "y"]].isna().all().all()
    oob_3s = known[known["out_of_bounds"]]
    assert (oob_3s["x"] <= 600).all() and (oob_3s["y"] <= 700).all() and (oob_3s["side"] == "blue").all()
    print(
        "rows", len(states_3s),
        "position_unknown", int(states_3s["position_unknown"].sum()),
        "known_out_of_bounds", len(oob_3s),
    )


# ---- Task 1.7: full run ----
def test_valid_clock_filters_glitches() -> None:
    from src.parse import _valid_clock

    assert _valid_clock(None, 0) and _valid_clock(100, 105)
    assert not _valid_clock(1334, 7152220) and not _valid_clock(10, -1) and not _valid_clock(10, None)
    assert not _valid_clock(100, 1000)  # forward jump > 600 s


@needs_data
def test_parse_series_all_matches_separate_parsers() -> None:
    from src.parse import parse_series_all, parse_series_events, parse_series_objectives

    st, s3, ev, ob = parse_series_all(SERIES)
    assert st.equals(parse_series_states(SERIES))
    assert ev.equals(parse_series_events(SERIES))
    assert ob.equals(parse_series_objectives(SERIES))
    assert len(s3) == len(resample_states_3s(st))


REPORT = ARTIFACTS_DIR / "parse_report.md"
needs_full_run = pytest.mark.skipif(
    not (REPORT.exists() and (ARTIFACTS_DIR / "states_3s").exists()), reason="run `python -m src.parse` first"
)


@needs_full_run
def test_full_run_report_and_coverage() -> None:
    assert REPORT.exists()
    games = {g["game_id"] for g in load_lol_games()}
    assert len(games) == 1739
    seen: set[str] = set()
    for f in (ARTIFACTS_DIR / "states_3s").glob("*.parquet"):
        seen |= set(pd.read_parquet(f, columns=["game_id"])["game_id"].unique())
    frac = len(seen & games) / len(games)
    print("games parsed", len(seen & games), "of", len(games), f"{frac:.4f}")
    assert frac >= 0.99


@needs_full_run
def test_full_run_role_bijection() -> None:
    total = ok = 0
    for f in (ARTIFACTS_DIR / "states").glob("*.parquet"):
        s = pd.read_parquet(f, columns=["game_id", "team_id", "player_id", "role"])
        s = s.drop_duplicates(["game_id", "player_id"])
        for _, g in s.groupby(["game_id", "team_id"]):
            total += 1
            ok += len(g) == 5 and set(g["role"]) == ROLE_SET
    print("teams", ok, "of", total, f"{ok / total:.4f}")
    assert total > 0 and ok / total >= 0.98