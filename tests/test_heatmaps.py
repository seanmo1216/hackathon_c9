import numpy as np
import pandas as pd
import pytest

from src.heatmaps import (
    HEATMAP_REPORT_MD,
    HEATMAPS_PARQUET,
    PHASES,
    TOP_CELLS_CSV,
    compute_player_heatmaps,
    normalize_side_coords,
    run_all,
)
from src.window_features import WINDOW_FEATURES_PATH

SERIES = "2754338"

pytestmark = pytest.mark.skipif(
    not WINDOW_FEATURES_PATH.exists(),
    reason="window_features.parquet missing",
)


def test_normalize_side_coords_symmetry():
    # Blue top turret (981, 10441) and Red top turret (4318, 13875) both map to top-left (x_norm < y_norm)
    x = np.array([981.0, 4318.0, 394.0, 14340.0])
    y = np.array([10441.0, 13875.0, 461.0, 14391.0])
    side = np.array(["blue", "red", "blue", "red"])
    xn, yn = normalize_side_coords(x, y, side)
    assert xn[0] == 981.0 and yn[0] == 10441.0
    assert xn[1] == 15000.0 - 13875.0 and yn[1] == 15000.0 - 4318.0
    # Both fountains map near (0, 0)
    assert xn[2] < 1000.0 and yn[2] < 1000.0
    assert xn[3] < 1000.0 and yn[3] < 1000.0


def test_small_series_heatmaps():
    cols = [
        "game_id", "series_id", "t_start", "player_id", "player_name",
        "team_id", "side", "role", "game_phase", "x", "y",
        "alive", "position_unknown", "map_zone", "value", "value_pts",
    ]
    wf = pd.read_parquet(WINDOW_FEATURES_PATH, columns=cols)
    wf_s = wf[wf["series_id"].astype(str) == SERIES].reset_index(drop=True)
    pc, tc = compute_player_heatmaps(wf_s, min_player_phase_windows=5, min_cell_windows=2)
    assert not pc.empty and not tc.empty
    assert set(pc["game_phase"].unique()) == set(PHASES)
    # Within each (player_id, role, game_phase), player_freq sums to 1.0
    sums = pc.groupby(["player_id", "role", "game_phase"])["player_freq"].sum()
    assert np.allclose(sums.to_numpy(), 1.0, atol=1e-6)
    assert tc["top_replay_link"].str.startswith("?game_id=").all()


def test_full_heatmaps_artifacts():
    if not HEATMAPS_PARQUET.exists():
        run_all()
    assert HEATMAPS_PARQUET.exists()
    assert TOP_CELLS_CSV.exists()
    assert HEATMAP_REPORT_MD.exists()

    tc = pd.read_csv(TOP_CELLS_CSV)
    assert len(tc) > 100
    assert tc["top_replay_link"].str.startswith("?game_id=").all()
    report = HEATMAP_REPORT_MD.read_text(encoding="utf-8")
    assert "?game_id=" in report
