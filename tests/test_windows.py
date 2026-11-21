import json
import numpy as np
import pandas as pd
import pytest

from src.config import ARTIFACTS_DIR
from src.windows import (
    OOF_PATH,
    REPORT_PATH,
    SUMMARY_PATH,
    WINDOWS_PATH,
    build_series_windows,
    compute_consecutive_3s_wp_noise,
    run_all,
)

SERIES = "2754338"

pytestmark = pytest.mark.skipif(
    not (ARTIFACTS_DIR / "states_3s" / f"{SERIES}.parquet").exists() or not OOF_PATH.exists(),
    reason="states_3s or oof_predictions.parquet not available",
)


def test_small_series_windows_and_symmetry():
    states = pd.read_parquet(ARTIFACTS_DIR / "states_3s" / f"{SERIES}.parquet")
    oof = pd.read_parquet(OOF_PATH)
    oof_s = oof[oof["series_id"].astype(str) == SERIES].reset_index(drop=True)

    win = build_series_windows(states, oof_s)
    assert win["game_id"].nunique() == 3
    assert set(win["side"].unique()) == {"blue", "red"}
    assert ((win["t_end"] - win["t_start"]) == 15).all()
    assert ((win["t_start"] % 15) == 0).all()

    # Every (game_id, t_start) has 5 Blue and 5 Red players with opposite values
    grp = win.groupby(["game_id", "t_start"])
    assert (grp["player_id"].count() == 10).all()
    for col in ["value", "value_15s", "value_60s", "value_obj", "value_15s_pts", "value_60s_pts", "value_obj_pts"]:
        assert col in win.columns, col
        assert win[col].notna().all(), col
        assert np.allclose(grp[col].sum(), 0.0, atol=1e-10)
        assert abs(float(win[col].mean())) < 1e-10
    assert (win["t_end_60s"] >= win["t_start"]).all() and ((win["t_end_60s"] - win["t_start"]) <= 60).all()
    assert (win["t_end_obj"] >= win["t_start"]).all() and ((win["t_end_obj"] - win["t_start"]) <= 90).all()

    # Blue + Red perspective check
    blue_rows = win[win["side"] == "blue"]
    red_rows = win[win["side"] == "red"]
    assert len(blue_rows) == len(red_rows)
    assert np.allclose(blue_rows["value"].to_numpy() + red_rows["value"].to_numpy(), 0.0, atol=1e-12)

    noise = compute_consecutive_3s_wp_noise(oof_s)
    assert noise["n_consecutive_3s_pairs"] > 1000
    assert 0.0 < noise["mean_abs_wp_change_3s"] < 0.05


def test_full_windows_artifact():
    if not WINDOWS_PATH.exists():
        run_all()
    assert WINDOWS_PATH.exists()
    assert SUMMARY_PATH.exists()
    assert REPORT_PATH.exists()

    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert summary["n_games"] == 1737
    assert summary["n_player_windows"] > 2_000_000
    assert abs(summary["mean_value"]) < 1e-4
    assert abs(summary["mean_value_blue"]) < 1e-3
    dist = summary["window_value_distribution_pts"]
    assert dist["p01"] < dist["p05"] < dist["p25"] <= dist["p50"] <= dist["p75"] < dist["p95"] < dist["p99"]
    for h_key in ["window_value_15s_distribution_pts", "window_value_60s_distribution_pts", "window_value_obj_distribution_pts"]:
        assert h_key in summary
        d = summary[h_key]
        assert d["count"] == summary["n_player_windows"]
        assert d["p01"] < d["p05"] < d["p25"] <= d["p50"] <= d["p75"] < d["p95"] < d["p99"]
    assert 0.0 < summary["consecutive_3s_noise"]["mean_abs_wp_change_3s"] < 0.05
