import numpy as np
import pandas as pd
import pytest

from src.config import ARTIFACTS_DIR
from src.wp_features import (
    _timer, build_game_features, build_wp_features, expand_team_perspective, load_game_meta, parse_patch_num,
)

SERIES = "2754338"
S_PATH = ARTIFACTS_DIR / "states_3s" / f"{SERIES}.parquet"
O_PATH = ARTIFACTS_DIR / "objectives" / f"{SERIES}.parquet"
needs_parsed = pytest.mark.skipif(not (S_PATH.exists() and O_PATH.exists()), reason="run `python -m src.parse` first")
FULL = ARTIFACTS_DIR / "wp_features.parquet"


@pytest.fixture(scope="module")
def meta() -> pd.DataFrame:
    return load_game_meta()


@pytest.fixture(scope="module")
def inputs():
    return pd.read_parquet(S_PATH), pd.read_parquet(O_PATH)


@pytest.fixture(scope="module")
def feats(inputs, meta) -> pd.DataFrame:
    return build_wp_features(inputs[0], inputs[1], meta)


def test_parse_patch_num():
    assert parse_patch_num("15.1") == 15.01
    assert parse_patch_num("15.12") == 15.12


def test_timer_synthetic():
    grid = np.array([0.0, 100.0, 299.0, 300.0, 400.0, 700.0])
    times = np.array([300.0, 350.0])
    kill = np.array([False, True])
    out = _timer(times, kill, grid, 300.0, np.array([300.0, 300.0]))
    # before spawn: 300 - t; spawned & alive: 0; after kill@350: 350+300-t
    assert out.tolist() == [300.0, 200.0, 1.0, 0.0, 250.0, 0.0]


@needs_parsed
def test_three_games_shape_and_columns(feats, inputs, meta):
    states, _ = inputs
    assert feats["game_id"].nunique() == 3
    assert len(feats) == states.drop_duplicates(["game_id", "t_seconds"]).shape[0]
    assert not feats.duplicated(["game_id", "t_seconds"]).any()
    for c in ["game_time", "gold_diff", "unspent_gold_diff", "gold_diff_ratio", "xp_diff", "level_diff",
              "max_level_diff", "kills_diff", "towers_diff", "plates_diff", "inhibitors_diff", "total_inhibitors_diff",
              "dragons_diff", "ocean_drake_diff", "chemtech_drake_diff", "grubs_diff", "heralds_diff",
              "atakhan_diff", "soul_diff", "blue_soul", "baron_active_diff", "baron_buff_remaining_diff",
              "elder_active_diff", "elder_buff_remaining_diff", "alive_diff", "hp_pct_sum_diff",
              "blue_respawn_timer_sum", "respawn_timer_diff", "blue_max_respawn", "ults_ready_diff",
              "next_dragon_timer", "next_baron_timer", "blue_side", "patch", "patch_num", "blue_won",
              "blue_team_id", "red_team_id", "series_id", "blue_ocean_drake", "red_ocean_drake",
              "blue_players_near_baron", "red_players_near_baron", "baron_numbers_diff",
              "blue_players_near_dragon", "red_players_near_dragon", "dragon_numbers_diff",
              "blue_centroid_dist_mean", "red_centroid_dist_mean", "centroid_dist_mean_diff",
              "blue_centroid_dist_max", "red_centroid_dist_max", "centroid_dist_max_diff",
              "blue_dead_or_far_baron", "red_dead_or_far_baron", "dead_or_far_baron_diff",
              "blue_dead_or_far_dragon", "red_dead_or_far_dragon", "dead_or_far_dragon_diff"]:
        assert c in feats.columns, c
    assert set(feats["blue_won"].unique()) <= {0, 1}
    assert (feats["blue_side"] == 1).all()
    assert (feats["game_time"] == feats["t_seconds"].astype(float)).all()
    # target matches meta
    for gid, g in feats.groupby("game_id"):
        assert g["blue_won"].iloc[0] == meta.loc[gid, "blue_won"]
    assert (feats["gold_diff"] == feats["blue_net_worth"] - feats["red_net_worth"]).all()


@needs_parsed
def test_values_sane(feats, inputs):
    assert feats["blue_alive"].between(0, 5).all() and feats["red_alive"].between(0, 5).all()
    assert feats["next_dragon_timer"].min() >= 0 and feats["next_baron_timer"].min() >= 0
    # counts are monotone non-decreasing within a game
    for c in ["blue_towers", "red_towers", "blue_dragons", "red_dragons", "blue_kills", "red_kills"]:
        assert (feats.groupby("game_id")[c].diff().dropna() >= 0).all(), c
    # dragon types sum to dragons (elder is a separate family)
    types = ["ocean", "infernal", "mountain", "cloud", "hextech", "chemtech"]
    for side in ("blue", "red"):
        tot = sum(feats[f"{side}_{t}_drake"] for t in types)
        assert (tot == feats[f"{side}_dragons"]).all()
    # soul only after 4 drakes, and at most one team has it
    assert ((feats["blue_soul"] + feats["red_soul"]) <= 1).all()
    assert (feats.loc[feats["blue_soul"] == 1, "blue_dragons"] >= 4).all()
    # active flags binary; remaining time within window
    assert feats["baron_buff_remaining_diff"].abs().max() <= 180
    assert feats["elder_buff_remaining_diff"].abs().max() <= 150
    # final towers agree with the objectives table
    _, o = inputs
    for gid, g in feats.groupby("game_id"):
        n_tower = ((o["game_id"] == gid) & (o["objective_family"] == "tower") & (o["action"] == "destroy")).sum()
        last = g.iloc[-1]
        assert last["blue_towers"] + last["red_towers"] == n_tower
    # positional features: 0 when timer > 60, max >= mean >= 0
    assert (feats.loc[feats["next_baron_timer"] > 60, "blue_players_near_baron"] == 0).all()
    assert (feats.loc[feats["next_baron_timer"] > 60, "red_players_near_baron"] == 0).all()
    assert (feats.loc[feats["next_baron_timer"] > 60, "blue_dead_or_far_baron"] == 0).all()
    assert (feats.loc[feats["next_dragon_timer"] > 60, "blue_players_near_dragon"] == 0).all()
    assert (feats["blue_centroid_dist_max"] + 1e-9 >= feats["blue_centroid_dist_mean"]).all()
    assert (feats["red_centroid_dist_max"] + 1e-9 >= feats["red_centroid_dist_mean"]).all()
    assert (feats["baron_numbers_diff"] == feats["blue_players_near_baron"] - feats["red_players_near_baron"]).all()
    assert (feats["dragon_numbers_diff"] == feats["blue_players_near_dragon"] - feats["red_players_near_dragon"]).all()


def _corrupt(states: pd.DataFrame, objs: pd.DataFrame, T: int, rng: np.random.Generator):
    s = states.copy()
    late = (s["t_seconds"] > T).to_numpy()
    for c in ["net_worth", "gold", "xp", "level", "kills", "hp_pct", "respawn_clock"]:
        s.loc[late, c] = rng.integers(0, 20000, late.sum()).astype(s[c].dtype)
    for c in ["x", "y", "x_interp", "y_interp"]:
        if c in s.columns:
            s.loc[late, c] = rng.uniform(500.0, 14500.0, late.sum())
    s.loc[late, "alive"] = rng.random(late.sum()) < 0.5
    s.loc[late, "ult_ready"] = rng.random(late.sum()) < 0.5
    o = objs.copy()
    olate = (o["t_seconds"] > T).to_numpy()
    teams = o["team_id"].dropna().unique()
    o.loc[olate, "team_id"] = rng.choice(teams, olate.sum())
    o.loc[olate, "action"] = rng.choice(["kill", "spawn", "destroy", "respawn"], olate.sum())
    o.loc[olate, "objective_family"] = rng.choice(["dragon", "baron", "tower", "inhibitor", "elder_dragon"], olate.sum())
    # extra bogus future events
    extra = o[olate].head(5).copy()
    extra["t_seconds"] = T + 1.0
    extra["objective_family"] = "baron"
    extra["action"] = "kill"
    return s, pd.concat([o, extra.assign(t_seconds=T + 3.0)], ignore_index=True)


@needs_parsed
@pytest.mark.parametrize("T", [450, 900, 1350])
def test_no_future_leakage(inputs, meta, T):
    states, objs = inputs
    gid = states["game_id"].unique()[0]
    s = states[states["game_id"] == gid].reset_index(drop=True)
    o = objs[objs["game_id"] == gid].reset_index(drop=True)
    full = build_game_features(s, o, meta.loc[gid])
    assert full["t_seconds"].max() > T

    # (a) truncate the inputs
    trunc = build_game_features(s[s["t_seconds"] <= T], o[o["t_seconds"] <= T], meta.loc[gid])
    # (b) corrupt everything after T
    cs, co = _corrupt(s, o, T, np.random.default_rng(0))
    corr = build_game_features(cs, co, meta.loc[gid])

    ref = full[full["t_seconds"] <= T].reset_index(drop=True)
    assert len(ref) == T // 3
    for name, other in (("truncated", trunc), ("corrupted", corr)):
        got = other[other["t_seconds"] <= T].reset_index(drop=True)
        pd.testing.assert_frame_equal(ref, got, check_exact=True, obj=name)
    # sanity: the corruption really changed later rows
    late_full = full[full["t_seconds"] > T].reset_index(drop=True)
    late_corr = corr[corr["t_seconds"] > T].reset_index(drop=True)
    assert not late_full["blue_net_worth"].equals(late_corr["blue_net_worth"])


@needs_parsed
def test_expand_team_perspective(feats):
    both = expand_team_perspective(feats)
    n = len(feats)
    a, b = both.iloc[:n].reset_index(drop=True), both.iloc[n:].reset_index(drop=True)
    assert (b["blue_side"] == 0).all() and (a["blue_side"] == 1).all()
    assert (b["gold_diff"] == -a["gold_diff"]).all()
    assert (b["blue_kills"] == a["red_kills"]).all()
    assert (b["blue_won"] == 1 - a["blue_won"]).all()


@pytest.mark.skipif(not FULL.exists(), reason="run `python -m src.wp_features` first")
def test_full_artifact_covers_parsed_games(meta):
    df = pd.read_parquet(FULL, columns=["game_id", "t_seconds", "blue_won", "gold_diff", "series_id"])
    parsed = set()
    for p in (ARTIFACTS_DIR / "states_3s").glob("*.parquet"):
        parsed |= set(pd.read_parquet(p, columns=["game_id"])["game_id"].unique())
    assert set(df["game_id"].unique()) == parsed
    assert len(parsed) == 1737
    assert not df.duplicated(["game_id", "t_seconds"]).any()
    assert df["blue_won"].isin([0, 1]).all()
    assert df["gold_diff"].notna().all()
