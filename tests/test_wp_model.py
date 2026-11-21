import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from src import wp_model as wm
from src.config import ARTIFACTS_DIR

OUT = ARTIFACTS_DIR / "wp_model"
SMALL_PARAMS = dict(n_estimators=100, min_child_samples=50)


@pytest.fixture(scope="module")
def small_df():
    if not wm.FEATURES_PATH.exists():
        pytest.skip("artifacts/wp_features.parquet missing")
    df = wm.load_features()
    # Pick 6 distinct series (1 game per series: 3 Blue wins, 3 Red wins) for series-grouped CV
    first_game_per_series = df.groupby("series_id", sort=True).agg(
        game_id=("game_id", "first"), blue_won=("blue_won", "first")
    )
    win_games = list(first_game_per_series[first_game_per_series["blue_won"] == 1]["game_id"][:3])
    loss_games = list(first_game_per_series[first_game_per_series["blue_won"] == 0]["game_id"][:3])
    games = win_games + loss_games
    return df[df["game_id"].isin(games)].reset_index(drop=True)


@pytest.fixture(scope="module")
def small_run(small_df):
    return wm.cross_validate(small_df, n_splits=3, params=SMALL_PARAMS)


def test_constraints_cover_features():
    assert set(wm.WP_FEATURE_COLS) == set(wm.MONOTONE_CONSTRAINTS)
    assert "patch_num" not in wm.WP_FEATURE_COLS
    assert len(wm.WP_FEATURE_COLS) == 52
    assert sum(v == 1 for v in wm.MONOTONE_CONSTRAINTS.values()) == 30
    assert all(wm.MONOTONE_CONSTRAINTS[c] == 0 for c in
               ["game_time", "next_dragon_timer", "next_baron_timer", "blue_side"] + wm._POSITIONAL)


def test_small_subset_has_both_classes_and_6_games(small_df):
    assert small_df["game_id"].nunique() == 6
    assert small_df["series_id"].nunique() == 6
    assert set(small_df["blue_won"].unique()) == {0, 1}


def test_groupkfold_series_isolation(small_df, small_run):
    oof, bundle = small_run
    for tr, te in GroupKFold(n_splits=3).split(small_df, groups=small_df["series_id"]):
        assert not set(small_df.iloc[tr]["series_id"]) & set(small_df.iloc[te]["series_id"])
        assert not set(small_df.iloc[tr]["game_id"]) & set(small_df.iloc[te]["game_id"])
    seen_series: list[str] = []
    seen_games: list[str] = []
    for f in bundle["folds"]:
        assert not set(f["test_series"]) & set(seen_series)
        assert not set(f["test_games"]) & set(seen_games)
        seen_series += f["test_series"]
        seen_games += f["test_games"]
    assert sorted(seen_series) == sorted(small_df["series_id"].unique())
    assert sorted(seen_games) == sorted(small_df["game_id"].unique())
    assert oof["wp_pred"].notna().all() and oof["wp_raw"].notna().all()
    assert oof["wp_pred"].between(0.001, 0.999).all()


def test_monotone_constraints_hold(small_df, small_run):
    _, bundle = small_run
    base = small_df.copy()
    p0 = wm.predict_wp(bundle, base)
    for col, delta in [("gold_diff", 2000.0), ("xp_diff", 1500.0), ("towers_diff", 2.0)]:
        up = base.copy()
        up[col] = up[col] + delta
        p1 = wm.predict_wp(bundle, up)
        assert (p1 - p0 >= -1e-9).all(), col
    for m in bundle["models"]:
        raw0 = m.predict_proba(base[wm.WP_FEATURE_COLS])[:, 1]
        up = base.copy()
        up["gold_diff"] += 2000.0
        assert (m.predict_proba(up[wm.WP_FEATURE_COLS])[:, 1] - raw0 >= -1e-9).all()


def test_metrics_and_calibration_table_shape(small_run):
    oof, _ = small_run
    m = wm.metrics(oof["blue_won"].to_numpy(), oof["wp_raw"].to_numpy())
    assert set(m) == {"log_loss", "brier", "roc_auc", "accuracy"}
    t = wm.calibration_table(oof["blue_won"].to_numpy(), oof["wp_raw"].to_numpy())
    assert (t[t.kind == "quantile"].groupby("decile")["count"].sum() > 0).all()
    assert len(t[t.kind == "quantile"]) == 10


# ---- full-run artifacts ----
def test_full_artifacts_exist():
    for f in ["metrics.json", "oof_predictions.parquet", "calibration_table.csv",
              "calibration_curve.png", "wp_model_report.md", "model.pkl"]:
        assert (OUT / f).exists(), f


def test_full_oof_shape():
    oof = pd.read_parquet(OUT / "oof_predictions.parquet")
    for c in ["game_id", "series_id", "t_seconds", "blue_won", "wp_raw", "wp_pred", "wp_logistic_gold"]:
        assert c in oof.columns
    assert oof["game_id"].nunique() == 1737
    assert len(oof) == 1_145_775
    assert oof["wp_pred"].notna().all()


def test_full_lightgbm_beats_baseline():
    m = json.loads((OUT / "metrics.json").read_text())["models"]
    assert m["lightgbm_calibrated"]["log_loss"] < m["logistic_gold_diff"]["log_loss"]


def test_wp_curve_plots_exist():
    paths = wm.plot_wp_curves_for_games()
    assert len(paths) == 5
    for p in paths:
        assert p.exists() and p.stat().st_size > 0, p
    s = OUT / "wp_curves_summary.md"
    assert s.exists() and s.stat().st_size > 0
    assert s.read_text(encoding="utf-8").count("?game_id=") == 15


def test_top_swings_non_overlapping():
    g = pd.DataFrame({"t_seconds": range(0, 300, 3),
                      "wp_pred": np.r_[np.full(50, 0.3), np.full(50, 0.8)]})
    sw = wm.top_wp_swings(g)
    assert len(sw) == 3
    ts = sorted(sw["t_start"])
    assert all(b - a >= 30 for a, b in zip(ts, ts[1:]))
    assert abs(sw["delta"].iloc[0]) > 0.3


def test_full_calibration_within_3pts():
    t = pd.read_csv(OUT / "calibration_table.csv")
    assert (t["abs_error"] <= 0.03).all(), t[t["abs_error"] > 0.03]
    m = json.loads((OUT / "metrics.json").read_text())
    assert "nested_calibrators" in m and len(m["nested_calibrators"]) == 5
    for b in m["time_buckets"]:
        assert "max_decile_abs_error" in b
        assert "max_quantile_decile_abs_error" in b
        assert "max_uniform_decile_abs_error" in b


def test_speed_benchmark_artifact():
    p = OUT / "speed_benchmark.json"
    assert p.exists()
    b = json.loads(p.read_text(encoding="utf-8"))
    assert set(b) == {"lightgbm_cpu", "lightgbm_gpu", "xgboost_cuda"}
    assert b["lightgbm_cpu"]["status"] == "ok"
    assert b["xgboost_cuda"]["status"] == "ok"


def test_objective_check_artifact():
    md = OUT / "objective_check.md"
    js = OUT / "objective_check.json"
    assert md.exists() and md.stat().st_size > 0
    assert js.exists()
    data = json.loads(js.read_text(encoding="utf-8"))
    assert "unconstrained" in data and "step_j2_constrained" in data and "reality" in data
    assert data["step_h_prev"]["metrics"]["log_loss"] < data["unconstrained"]["metrics"]["log_loss"]


def test_importance_artifacts():
    imp_dir = OUT / "importance"
    for f in [
        "grouped_permutation_importance.csv",
        "shap_by_time_bucket.csv",
        "shap_by_time_bucket.png",
        "importance_report.md",
        "importance.json",
    ]:
        p = imp_dir / f
        assert p.exists() and p.stat().st_size > 0, f
    perm = pd.read_csv(imp_dir / "grouped_permutation_importance.csv")
    assert set(perm["group"]) == {"resources", "objectives", "kills_deaths", "timers", "positional", "champion_state"}
    assert perm.iloc[0]["group"] == "resources"
    shap_df = pd.read_csv(imp_dir / "shap_by_time_bucket.csv")
    assert len(shap_df) == 52
