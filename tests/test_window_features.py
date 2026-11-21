from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import ARTIFACTS_DIR
from src.window_features import (
    WINDOW_FEATURES_PATH,
    WP_FEATURES_PATH,
    ZONE_CODES,
    build_series_window_features,
    run_all,
)
from src.windows import WINDOWS_PATH

SERIES = "2754338"
DOCS_FEATURES = Path(__file__).resolve().parent.parent / "docs" / "features.md"

pytestmark = pytest.mark.skipif(
    not WINDOWS_PATH.exists() or not WP_FEATURES_PATH.exists(),
    reason="windows.parquet or wp_features.parquet missing",
)


def test_small_series_window_features():
    win = pd.read_parquet(WINDOWS_PATH)
    win_s = win[win["series_id"].astype(str) == SERIES].reset_index(drop=True)
    wp = pd.read_parquet(WP_FEATURES_PATH)
    wp_s = wp[wp["series_id"].astype(str) == SERIES].reset_index(drop=True)
    st = pd.read_parquet(ARTIFACTS_DIR / "states_3s" / f"{SERIES}.parquet")
    obj = pd.read_parquet(ARTIFACTS_DIR / "objectives" / f"{SERIES}.parquet")

    df = build_series_window_features(win_s, st, obj, wp_s)
    assert len(df) == len(win_s) == 3880
    required_cols = [
        "map_zone", "map_zone_id", "dist_nearest_ally", "dist_nearest_enemy",
        "dist_nearest_objective", "dist_nearest_own_tower", "dist_nearest_enemy_tower",
        "hp_pct", "unspent_gold", "time_to_next_objective",
        "time_since_death", "time_since_recall", "time_since_recall_or_death",
        "team_spread", "own_ults_ready", "enemy_ults_ready", "ults_ready_diff",
        "game_time", "game_phase",
    ]
    for col in required_cols:
        assert col in df.columns, col
        assert df[col].notna().all(), col

    assert set(df["map_zone"].unique()) <= set(ZONE_CODES)
    assert df["hp_pct"].between(0.0, 1.0).all()
    assert (df["dist_nearest_ally"] >= 0.0).all()
    assert (df["dist_nearest_enemy"] >= 0.0).all()
    assert (df["dist_nearest_own_tower"] >= 0.0).all()
    assert (df["time_to_next_objective"] >= 0.0).all()
    assert (df["time_since_recall_or_death"] >= 0.0).all()
    assert (df["team_spread"] >= 0.0).all()
    assert df["own_ults_ready"].between(0.0, 5.0).all()
    assert df["enemy_ults_ready"].between(0.0, 5.0).all()


def test_full_window_features_and_docs():
    if not WINDOW_FEATURES_PATH.exists():
        run_all()
    assert WINDOW_FEATURES_PATH.exists()
    assert DOCS_FEATURES.exists()
    text = DOCS_FEATURES.read_text(encoding="utf-8")
    for col in [
        "map_zone", "dist_nearest_ally", "dist_nearest_enemy", "dist_nearest_objective",
        "dist_nearest_own_tower", "hp_pct", "unspent_gold", "time_to_next_objective",
        "time_since_recall_or_death", "team_spread", "own_ults_ready", "enemy_ults_ready", "game_time",
    ]:
        assert col in text, col

    df = pd.read_parquet(
        WINDOW_FEATURES_PATH,
        columns=["game_id", "t_start", "player_id", "map_zone", "dist_nearest_enemy", "hp_pct", "game_time"],
    )
    assert len(df) == 2_267_440
    assert df["game_id"].nunique() == 1737
    assert df["dist_nearest_enemy"].notna().all()
