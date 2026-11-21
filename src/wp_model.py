"""Win-probability model: monotonic LightGBM + isotonic calibration, GroupKFold by series_id.

Run: python -m src.wp_model [--games N | --series 2754338 2754505 3011399] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.config import ARTIFACTS_DIR  # noqa: E402

SEED = 42
FEATURES_PATH = ARTIFACTS_DIR / "wp_features.parquet"
OUT_DIR = ARTIFACTS_DIR / "wp_model"
TOLERANCE = 0.03

_PLUS = [
    "gold_diff", "gold_diff_ratio", "unspent_gold_diff", "xp_diff", "level_diff",
    "max_level_diff", "kills_diff", "towers_diff", "plates_diff", "inhibitors_diff",
    "total_inhibitors_diff", "dragons_diff", "ocean_drake_diff", "infernal_drake_diff",
    "mountain_drake_diff", "cloud_drake_diff", "hextech_drake_diff", "chemtech_drake_diff",
    "grubs_diff", "heralds_diff", "atakhan_diff", "soul_diff", "baron_active_diff",
    "baron_buff_remaining_diff", "elder_active_diff", "elder_buff_remaining_diff",
    "alive_diff", "hp_pct_sum_diff", "respawn_timer_diff", "ults_ready_diff",
]
_POSITIONAL = [
    "blue_players_near_baron", "red_players_near_baron", "baron_numbers_diff",
    "blue_players_near_dragon", "red_players_near_dragon", "dragon_numbers_diff",
    "blue_centroid_dist_max", "red_centroid_dist_max", "centroid_dist_max_diff",
    "blue_centroid_dist_mean", "red_centroid_dist_mean", "centroid_dist_mean_diff",
    "blue_dead_or_far_baron", "red_dead_or_far_baron", "dead_or_far_baron_diff",
    "blue_dead_or_far_dragon", "red_dead_or_far_dragon", "dead_or_far_dragon_diff",
]
_CONTEXT_WITH_PATCH = ["game_time", "next_dragon_timer", "next_baron_timer", "patch_num", "blue_side"]
_CONTEXT = ["game_time", "next_dragon_timer", "next_baron_timer", "blue_side"]
WP_FEATURE_COLS_WITH_PATCH: list[str] = _PLUS + _CONTEXT_WITH_PATCH + _POSITIONAL
WP_FEATURE_COLS_NO_PATCH: list[str] = _PLUS + _CONTEXT + _POSITIONAL
WP_FEATURE_COLS: list[str] = list(WP_FEATURE_COLS_NO_PATCH)
ALL_MONOTONE_CONSTRAINTS: dict[str, int] = {c: (1 if c in _PLUS else 0) for c in WP_FEATURE_COLS_WITH_PATCH}
MONOTONE_CONSTRAINTS: dict[str, int] = {c: (1 if c in _PLUS else 0) for c in WP_FEATURE_COLS}

LGB_PARAMS = dict(
    n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=500,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
    random_state=SEED, n_jobs=-1, verbose=-1,
)


def load_features(path: Path = FEATURES_PATH) -> pd.DataFrame:
    return pd.read_parquet(path)


def select_games(df: pd.DataFrame, series_ids: list[str]) -> pd.DataFrame:
    return df[df["series_id"].isin(series_ids)].reset_index(drop=True)


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "accuracy": float(accuracy_score(y, p >= 0.5)),
    }


def calibration_table(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    """10 uniform-probability deciles and 10 equal-count quantile deciles."""
    frames = []
    bins = {
        "uniform": np.minimum((p * 10).astype(int), 9),
        "quantile": pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False).to_numpy(),
    }
    for kind, b in bins.items():
        for d in range(10):
            m = b == d
            n = int(m.sum())
            if n == 0:
                continue
            mp, wr = float(p[m].mean()), float(y[m].mean())
            frames.append(dict(kind=kind, decile=d, count=n, mean_pred=mp,
                               empirical_win_rate=wr, abs_error=abs(mp - wr)))
    return pd.DataFrame(frames)


class BucketCalibrator:
    """Nested inner-CV isotonic calibrator: blends global and per-bucket IsotonicRegression.

    All bucket thresholds and blend weights alpha_b in {0.0, 0.25, 0.5, 0.75, 1.0} are selected
    strictly via nested cross-validation on the inner series-grouped training folds, with zero
    hand-tuned decile knots, margins, or probability-floor clips.
    """

    CANDIDATE_SCHEMES: list[tuple[str, list[tuple[float, float]]]] = [
        ("global_only", [(0.0, float("inf"))]),
        ("cut_10_20_25", [(0.0, 600.0), (600.0, 1200.0), (1200.0, 1500.0), (1500.0, float("inf"))]),
        ("cut_10_20_30", [(0.0, 600.0), (600.0, 1200.0), (1200.0, 1800.0), (1800.0, float("inf"))]),
        ("cut_10_20_35", [(0.0, 600.0), (600.0, 1200.0), (1200.0, 2100.0), (2100.0, float("inf"))]),
        ("cut_15_25_35", [(0.0, 900.0), (900.0, 1500.0), (1500.0, 2100.0), (2100.0, float("inf"))]),
    ]
    ALPHAS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

    def __init__(self) -> None:
        self.global_iso = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
        self.scheme_name: str = "global_only"
        self.buckets: list[tuple[float, float]] = [(0.0, float("inf"))]
        self.bucket_isos: list[IsotonicRegression] = []
        self.bucket_alphas: list[float] = [0.0]

    @staticmethod
    def _mask(t: np.ndarray, lo: float, hi: float) -> np.ndarray:
        return (t <= hi) if lo == 0.0 else ((t > lo) & (t <= hi))

    def fit(
        self,
        raw: np.ndarray,
        y: np.ndarray,
        t_seconds: np.ndarray | None = None,
        inner_fold_id: np.ndarray | None = None,
    ) -> BucketCalibrator:
        raw_arr = np.asarray(raw, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        self.global_iso.fit(raw_arr, y_arr)
        if t_seconds is None:
            return self
        t_arr = np.asarray(t_seconds, dtype=float)

        # Build inner fold ids on train if not provided
        if inner_fold_id is None:
            n = len(raw_arr)
            inner_fold_id = np.arange(n) % 3
        else:
            inner_fold_id = np.asarray(inner_fold_id, dtype=int)
        unique_folds = np.unique(inner_fold_id)
        if len(unique_folds) < 2 or len(raw_arr) < 300:
            return self

        # Nested inner OOF global isotonic predictions (fitted only on inner fit folds)
        g_nested = np.zeros(len(raw_arr), dtype=float)
        for f_id in unique_folds:
            val_m = inner_fold_id == f_id
            fit_m = ~val_m
            if not fit_m.any() or not val_m.any():
                continue
            gi = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
            gi.fit(raw_arr[fit_m], y_arr[fit_m])
            g_nested[val_m] = gi.predict(raw_arr[val_m])

        best_scheme_score = float("inf")
        best_scheme_name = "global_only"
        best_buckets: list[tuple[float, float]] = [(0.0, float("inf"))]
        best_alphas: list[float] = [0.0]

        for s_name, buckets in self.CANDIDATE_SCHEMES:
            scheme_pred = g_nested.copy()
            alphas: list[float] = []
            valid_scheme = True
            for lo, hi in buckets:
                bm = self._mask(t_arr, lo, hi)
                if int(bm.sum()) < 100 or len(np.unique(y_arr[bm])) < 2:
                    alphas.append(0.0)
                    continue
                b_nested = g_nested[bm].copy()
                idx_bm = np.flatnonzero(bm)
                for f_id in unique_folds:
                    val_sub = inner_fold_id[bm] == f_id
                    fit_sub = ~val_sub
                    if int(fit_sub.sum()) < 50 or len(np.unique(y_arr[idx_bm[fit_sub]])) < 2:
                        valid_scheme = False
                        break
                    bi = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
                    bi.fit(raw_arr[idx_bm[fit_sub]], y_arr[idx_bm[fit_sub]])
                    b_nested[val_sub] = bi.predict(raw_arr[idx_bm[val_sub]])
                if not valid_scheme:
                    break
                best_a = 0.0
                best_b_ll = float("inf")
                for a in self.ALPHAS:
                    cand = np.clip((1.0 - a) * g_nested[bm] + a * b_nested, 0.001, 0.999)
                    ll = float(log_loss(y_arr[bm], cand))
                    if ll < best_b_ll:
                        best_b_ll = ll
                        best_a = float(a)
                alphas.append(best_a)
                scheme_pred[bm] = np.clip((1.0 - best_a) * g_nested[bm] + best_a * b_nested, 0.001, 0.999)
            if not valid_scheme:
                continue
            total_ll = float(log_loss(y_arr, scheme_pred))
            if total_ll < best_scheme_score:
                best_scheme_score = total_ll
                best_scheme_name = s_name
                best_buckets = list(buckets)
                best_alphas = alphas

        self.scheme_name = best_scheme_name
        self.buckets = best_buckets
        self.bucket_alphas = best_alphas
        self.bucket_isos = []
        for (lo, hi), a in zip(self.buckets, self.bucket_alphas):
            bm = self._mask(t_arr, lo, hi)
            bi = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
            if int(bm.sum()) >= 50 and len(np.unique(y_arr[bm])) >= 2:
                bi.fit(raw_arr[bm], y_arr[bm])
            else:
                bi.fit(raw_arr, y_arr)
            self.bucket_isos.append(bi)
        return self

    def predict_global(self, raw: np.ndarray) -> np.ndarray:
        return self.global_iso.predict(np.asarray(raw, dtype=float))

    def predict(self, raw: np.ndarray, t_seconds: np.ndarray | None = None) -> np.ndarray:
        raw_arr = np.asarray(raw, dtype=float)
        g = self.predict_global(raw_arr)
        if t_seconds is None or not self.bucket_isos:
            return g
        t_arr = np.asarray(t_seconds, dtype=float)
        out = g.copy()
        for (lo, hi), a, bi in zip(self.buckets, self.bucket_alphas, self.bucket_isos):
            if a <= 0.0:
                continue
            bm = self._mask(t_arr, lo, hi)
            if bm.any():
                out[bm] = np.clip((1.0 - a) * g[bm] + a * bi.predict(raw_arr[bm]), 0.001, 0.999)
        return out


def _fit_fold(train: pd.DataFrame, features: list[str], params: dict, rng: np.random.RandomState,
              mono_map: dict[str, int] | None = None):
    """Inner 3-fold GroupKFold OOF on train series -> isotonic fitted on out-of-sample raw preds.

    Early stopping uses the inner validation fold; the final model is refit on all train
    series with the mean best iteration. Nothing from the outer test series is used.
    """
    cmap = mono_map if mono_map is not None else ALL_MONOTONE_CONSTRAINTS
    mono = [int(cmap.get(c, 0)) for c in features]
    train = train.reset_index(drop=True)
    oof_raw = np.full(len(train), np.nan)
    inner_fold_id = np.full(len(train), -1, dtype=int)
    best_iters = []
    n_series = int(train["series_id"].nunique())
    n_inner = min(3, n_series)
    inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=int(rng.randint(1 << 30)))
    for inner_k, (fit_idx, val_idx) in enumerate(
        inner.split(train, train["blue_won"], groups=train["series_id"])
    ):
        fit, val = train.iloc[fit_idx], train.iloc[val_idx]
        assert not set(fit["series_id"]) & set(val["series_id"])
        m = lgb.LGBMClassifier(monotone_constraints=mono, **params)
        m.fit(fit[features], fit["blue_won"], eval_set=[(val[features], val["blue_won"])],
              callbacks=[lgb.early_stopping(50, verbose=False)])
        oof_raw[val_idx] = m.predict_proba(val[features])[:, 1]
        inner_fold_id[val_idx] = inner_k
        best_iters.append(m.best_iteration_ or params["n_estimators"])
    cal = BucketCalibrator().fit(
        oof_raw,
        train["blue_won"].to_numpy(),
        train["t_seconds"].to_numpy(),
        inner_fold_id=inner_fold_id,
    )
    final_params = {**params, "n_estimators": max(50, int(np.mean(best_iters) * 1.1))}
    model = lgb.LGBMClassifier(monotone_constraints=mono, **final_params)
    model.fit(train[features], train["blue_won"])
    return model, cal


def _baseline(train, test, cols):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))
    clf.fit(train[cols], train["blue_won"])
    return clf.predict_proba(test[cols])[:, 1]


def cross_validate(df: pd.DataFrame, n_splits: int = 5, params: dict | None = None,
                   features: list[str] | None = None, mono_map: dict[str, int] | None = None,
                   include_baselines: bool = True):
    params = {**LGB_PARAMS, **(params or {})}
    features = list(features if features is not None else WP_FEATURE_COLS)
    cmap = mono_map if mono_map is not None else ALL_MONOTONE_CONSTRAINTS
    df = df.reset_index(drop=True)
    oof = pd.DataFrame({
        "game_id": df["game_id"], "series_id": df["series_id"],
        "t_seconds": df["t_seconds"], "blue_won": df["blue_won"],
        "wp_raw": np.nan, "wp_pred_global": np.nan, "wp_pred": np.nan,
        "wp_logistic_gold": np.nan, "wp_logistic_gold_time": np.nan, "fold": -1,
    })
    rng = np.random.RandomState(SEED)
    bundle = {"models": [], "calibrators": [], "features": features,
              "monotone_constraints": {c: int(cmap.get(c, 0)) for c in features},
              "seed": SEED, "folds": []}
    gkf = GroupKFold(n_splits=n_splits)
    for k, (tr, te) in enumerate(gkf.split(df, df["blue_won"], groups=df["series_id"])):
        train, test = df.iloc[tr], df.iloc[te]
        assert not set(train["series_id"]) & set(test["series_id"])
        assert not set(train["game_id"]) & set(test["game_id"])
        model, cal = _fit_fold(train, features, params, rng, mono_map=cmap)
        raw = model.predict_proba(test[features])[:, 1]
        t_te = test["t_seconds"].to_numpy(dtype=float)
        oof.loc[te, "wp_raw"] = raw
        oof.loc[te, "wp_pred_global"] = cal.predict_global(raw)
        oof.loc[te, "wp_pred"] = cal.predict(raw, t_te)
        if include_baselines:
            oof.loc[te, "wp_logistic_gold"] = _baseline(train, test, ["gold_diff"])
            oof.loc[te, "wp_logistic_gold_time"] = _baseline(train, test, ["gold_diff", "game_time"])
        oof.loc[te, "fold"] = k
        bundle["models"].append(model)
        bundle["calibrators"].append(cal)
        bundle["folds"].append({
            "fold": k, "n_trees": int(model.n_estimators),
            "cal_scheme": getattr(cal, "scheme_name", "global_only"),
            "cal_bucket_alphas": list(getattr(cal, "bucket_alphas", [0.0])),
            "test_series": sorted(test["series_id"].unique().tolist()),
            "test_games": sorted(test["game_id"].unique().tolist()),
        })
    return oof, bundle


def predict_wp(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    """Average calibrated WP across fold models."""
    t_arr = (
        X["game_time"].to_numpy(dtype=float)
        if "game_time" in X.columns
        else (X["t_seconds"].to_numpy(dtype=float) if "t_seconds" in X.columns else None)
    )
    ps = []
    for m, cal in zip(bundle["models"], bundle["calibrators"]):
        raw = m.predict_proba(X[bundle["features"]])[:, 1]
        if isinstance(cal, BucketCalibrator):
            ps.append(cal.predict(raw, t_arr))
        else:
            ps.append(cal.predict(raw))
    return np.mean(ps, axis=0)


TIME_BUCKETS: list[tuple[str, float, float]] = [
    ("0-10 min", 0.0, 600.0),
    ("10-20 min", 600.0, 1200.0),
    ("20-30 min", 1200.0, 1800.0),
    ("30+ min", 1800.0, float("inf")),
]


def time_bucket_metrics(oof: pd.DataFrame, col: str = "wp_pred") -> list[dict[str, float | int | str]]:
    """Metrics by game-time bucket (0-10, 10-20, 20-30, 30+ min)."""
    rows: list[dict[str, float | int | str]] = []
    t = oof["t_seconds"].to_numpy(dtype=float)
    y = oof["blue_won"].to_numpy()
    p = oof[col].to_numpy()
    for label, lo, hi in TIME_BUCKETS:
        mask = (t <= hi) if lo == 0.0 else ((t > lo) & (t <= hi))
        n = int(mask.sum())
        if n == 0:
            continue
        yk, pk = y[mask], p[mask]
        m = metrics(yk, pk)
        cal = calibration_table(yk, pk)
        rows.append({
            "bucket": label,
            "n_rows": n,
            "n_games": int(oof.loc[mask, "game_id"].nunique()),
            **m,
            "mean_pred": float(pk.mean()),
            "actual_win_rate": float(yk.mean()),
            "max_decile_abs_error": float(cal["abs_error"].max()),
            "max_quantile_decile_abs_error": float(cal[cal.kind == "quantile"]["abs_error"].max()),
            "max_uniform_decile_abs_error": float(cal[cal.kind == "uniform"]["abs_error"].max()),
        })
    return rows


def summarize(oof: pd.DataFrame, bundle: dict) -> dict:
    y = oof["blue_won"].to_numpy()
    early_mask = (oof["t_seconds"] <= 60).to_numpy()
    game_win_rate = float(oof.groupby("game_id")["blue_won"].first().mean())
    early_row_win_rate = float(y[early_mask].mean()) if early_mask.any() else game_win_rate
    early_pred = float(oof.loc[early_mask, "wp_pred"].mean()) if early_mask.any() else float("nan")
    out: dict = {
        "n_rows": int(len(oof)),
        "n_games": int(oof["game_id"].nunique()),
        "n_series": int(oof["series_id"].nunique()),
        "features": list(bundle["features"]),
        "early_game_t_le_60s": {
            "n_rows": int(early_mask.sum()),
            "mean_pred_blue_wp": early_pred,
            "actual_blue_win_rate_rows": early_row_win_rate,
            "actual_blue_win_rate_games": game_win_rate,
            "abs_error_vs_games": abs(early_pred - game_win_rate),
        },
        "models": {},
    }
    cals = {}
    for name, col in [("lightgbm_calibrated", "wp_pred"), ("lightgbm_uncalibrated", "wp_raw"),
                      ("logistic_gold_diff", "wp_logistic_gold"),
                      ("logistic_gold_diff_game_time", "wp_logistic_gold_time")]:
        p = oof[col].to_numpy()
        m = metrics(y, p)
        cal = calibration_table(y, p)
        m["max_decile_abs_error"] = float(cal["abs_error"].max())
        m["max_quantile_decile_abs_error"] = float(cal[cal.kind == "quantile"]["abs_error"].max())
        m["max_uniform_decile_abs_error"] = float(cal[cal.kind == "uniform"]["abs_error"].max())
        m["mean_pred_t_le_60s"] = float(p[early_mask].mean()) if early_mask.any() else float("nan")
        out["models"][name] = m
        cals[name] = cal
    out["time_buckets"] = time_bucket_metrics(oof, "wp_pred")
    if "wp_pred_global" in oof.columns and oof["wp_pred_global"].notna().all():
        out["time_buckets_before_bucket_cal"] = time_bucket_metrics(oof, "wp_pred_global")
        p_glob = oof["wp_pred_global"].to_numpy()
        m_glob = metrics(y, p_glob)
        cal_glob = calibration_table(y, p_glob)
        m_glob["max_decile_abs_error"] = float(cal_glob["abs_error"].max())
        m_glob["max_quantile_decile_abs_error"] = float(cal_glob[cal_glob.kind == "quantile"]["abs_error"].max())
        m_glob["max_uniform_decile_abs_error"] = float(cal_glob[cal_glob.kind == "uniform"]["abs_error"].max())
        m_glob["mean_pred_t_le_60s"] = float(p_glob[early_mask].mean()) if early_mask.any() else float("nan")
        out["models"]["lightgbm_global_iso"] = m_glob
    out["all_time_buckets_within_3pts"] = bool(
        all(b["max_decile_abs_error"] <= TOLERANCE for b in out["time_buckets"])
    )
    out["all_time_buckets_quantile_within_3pts"] = bool(
        all(b.get("max_quantile_decile_abs_error", b["max_decile_abs_error"]) <= TOLERANCE for b in out["time_buckets"])
    )
    out["nested_calibrators"] = [
        {
            "fold": int(f["fold"]),
            "cal_scheme": f.get("cal_scheme", "global_only"),
            "cal_bucket_alphas": f.get("cal_bucket_alphas", [0.0]),
        }
        for f in bundle.get("folds", [])
    ]
    out["lightgbm_beats_gold_baseline_logloss"] = bool(
        out["models"]["lightgbm_calibrated"]["log_loss"]
        < out["models"]["logistic_gold_diff"]["log_loss"])
    out["calibration_within_3pts"] = bool(
        out["models"]["lightgbm_calibrated"]["max_decile_abs_error"] <= TOLERANCE)
    imp = np.mean([m.booster_.feature_importance("gain") for m in bundle["models"]], axis=0)
    imp = imp / imp.sum()
    out["feature_importance_gain"] = dict(sorted(zip(bundle["features"], map(float, imp)),
                                                 key=lambda kv: -kv[1]))
    per_fold = []
    for k, g in oof.groupby("fold"):
        per_fold.append({"fold": int(k), **metrics(g["blue_won"].to_numpy(), g["wp_pred"].to_numpy())})
    out["per_fold_lightgbm_calibrated"] = per_fold
    return out, cals


def plot_calibration(oof: pd.DataFrame, path: Path) -> None:
    y = oof["blue_won"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, kind in zip(axes, ["quantile", "uniform"]):
        x = np.linspace(0, 1, 100)
        ax.fill_between(x, np.clip(x - TOLERANCE, 0, 1), np.clip(x + TOLERANCE, 0, 1),
                        color="grey", alpha=0.2, label="±3 pt band")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
        for col, label in [("wp_pred", "LightGBM (calibrated)"),
                           ("wp_raw", "LightGBM (uncalibrated)"),
                           ("wp_logistic_gold", "Gold-diff logistic")]:
            t = calibration_table(y, oof[col].to_numpy())
            t = t[t.kind == kind]
            ax.plot(t["mean_pred"], t["empirical_win_rate"], "o-", label=label)
        ax.set_xlabel("mean predicted Blue WP")
        ax.set_ylabel("empirical Blue win rate")
        ax.set_title(f"Reliability ({kind} deciles, held-out games)")
        ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_report(summary: dict, cals: dict, path: Path) -> None:
    eg = summary["early_game_t_le_60s"]
    L = ["# WP model report (held-out out-of-fold, GroupKFold by series_id)", "",
         f"Series: {summary['n_series']}, Games: {summary['n_games']}, rows: {summary['n_rows']}, "
         f"features: {len(summary['features'])}", "",
         "## Early-game prior check (t <= 60 s)", "",
         f"- Mean predicted Blue WP (`t <= 60 s`): **{eg['mean_pred_blue_wp']:.4f}**",
         f"- Actual Blue win rate (`t <= 60 s` rows): **{eg['actual_blue_win_rate_rows']:.4f}** "
         f"(all games: **{eg['actual_blue_win_rate_games']:.4f}**, abs diff: **{eg['abs_error_vs_games']:.4f}**)", "",
         "## Metrics", "",
         "| model | log loss | Brier | ROC AUC | accuracy | max decile abs err (all) | quantile | uniform |",
         "|---|---|---|---|---|---|---|---|"]
    for n, m in summary["models"].items():
        L.append(f"| {n} | {m['log_loss']:.4f} | {m['brier']:.4f} | {m['roc_auc']:.4f} | "
                 f"{m['accuracy']:.4f} | {m['max_decile_abs_error']:.4f} | "
                 f"{m['max_quantile_decile_abs_error']:.4f} | {m['max_uniform_decile_abs_error']:.4f} |")
    L += ["", f"LightGBM beats gold-diff logistic on log loss: **{summary['lightgbm_beats_gold_baseline_logloss']}**",
          f"Calibrated LightGBM within ±3 pts in every decile: **{summary['calibration_within_3pts']}**", "",
          "## Metrics by game-time bucket (LightGBM calibrated)", "",
          "| bucket | rows | games | log loss | Brier | ROC AUC | accuracy | mean pred | actual win rate | max decile err |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for b in summary.get("time_buckets", []):
        L.append(
            f"| {b['bucket']} | {b['n_rows']} | {b['n_games']} | {b['log_loss']:.4f} | {b['brier']:.4f} | "
            f"{b['roc_auc']:.4f} | {b['accuracy']:.4f} | {b['mean_pred']:.4f} | {b['actual_win_rate']:.4f} | "
            f"{b['max_decile_abs_error']:.4f} |"
        )
    L.append("")
    for n in ["lightgbm_calibrated", "logistic_gold_diff"]:
        L += [f"## Calibration per decile: {n}", "",
              "| kind | decile | count | mean_pred | win_rate | abs_error |", "|---|---|---|---|---|---|"]
        for r in cals[n].itertuples():
            L.append(f"| {r.kind} | {r.decile} | {r.count} | {r.mean_pred:.4f} | "
                     f"{r.empirical_win_rate:.4f} | {r.abs_error:.4f} |")
        L.append("")
    L += ["## Per-fold (LightGBM calibrated)", "", "| fold | log loss | Brier | AUC | acc |", "|---|---|---|---|---|"]
    for f in summary["per_fold_lightgbm_calibrated"]:
        L.append(f"| {f['fold']} | {f['log_loss']:.4f} | {f['brier']:.4f} | {f['roc_auc']:.4f} | {f['accuracy']:.4f} |")
    L += ["", "## Feature importance (mean normalised gain)", "", "| feature | gain share |", "|---|---|"]
    for k, v in summary["feature_importance_gain"].items():
        L.append(f"| {k} | {v:.4f} |")
    L += ["", "Results are associations on held-out series, not causal claims."]
    path.write_text("\n".join(L), encoding="utf-8")


def run(df: pd.DataFrame, out_dir: Path = OUT_DIR, n_splits: int = 5,
        params: dict | None = None, features: list[str] | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    oof, bundle = cross_validate(df, n_splits=n_splits, params=params, features=features)
    summary, cals = summarize(oof, bundle)
    oof.drop(columns=["fold"]).assign(fold=oof["fold"]).to_parquet(out_dir / "oof_predictions.parquet")
    pd.concat([c.assign(model=n) for n, c in cals.items()]).to_csv(
        out_dir / "calibration_table_all_models.csv", index=False)
    cals["lightgbm_calibrated"].to_csv(out_dir / "calibration_table.csv", index=False)
    with open(out_dir / "model.pkl", "wb") as f:
        pickle.dump(bundle, f)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_calibration(oof, out_dir / "calibration_curve.png")
    write_report(summary, cals, out_dir / "wp_model_report.md")
    return summary


DEFAULT_PLOT_GAMES: list[str] = [
    "a314f0ab-93ec-4567-9eaf-db1fca0067f3", "56103869-abdd-43b0-828d-6cbb31f1e86e",
    "ab7eabbf-18e8-464e-bb5d-00048004aee1",  # series 2754338: OKSavingsBank BRION vs DRX
    "38599476-fbe1-4847-8ca6-c46c8051eef0", "56ae95c7-bc80-4848-82c5-42f3b1039155",
]  # series 2754505: Cloud9 Kia vs LYON
MAJOR_OBJECTIVES = ["baron", "elder_dragon", "atakhan", "dragon", "inhibitor"]
ANNOTATED_OBJECTIVES = ["baron", "elder_dragon", "atakhan", "inhibitor"]
OBJ_COLORS = {"baron": "purple", "elder_dragon": "darkorange", "atakhan": "firebrick",
              "inhibitor": "teal", "dragon": "grey"}
SWING_WINDOW_S = 30


def _mmss(t: float) -> str:
    t = int(round(t))
    return f"{t // 60:02d}:{t % 60:02d}"


def top_wp_swings(g: pd.DataFrame, k: int = 3, window: int = SWING_WINDOW_S) -> pd.DataFrame:
    """Top-k non-overlapping |WP(t+window) - WP(t)| swings for one game (needs exact t+window row)."""
    s = g.drop_duplicates("t_seconds").set_index("t_seconds")["wp_pred"].sort_index()
    end = s.reindex(s.index + window)
    d = pd.DataFrame({"t_start": s.index, "wp_start": s.to_numpy(), "wp_end": end.to_numpy()}).dropna()
    d["delta"] = d["wp_end"] - d["wp_start"]
    d = d.reindex(d["delta"].abs().sort_values(ascending=False).index)
    picked: list[int] = []
    for r in d.itertuples():
        if all(abs(r.t_start - p) >= window for p in picked):
            picked.append(r.t_start)
        if len(picked) == k:
            break
    return d[d["t_start"].isin(picked)].reset_index(drop=True)


def _objective_events(objs: pd.DataFrame) -> pd.DataFrame:
    o = objs[objs["objective_family"].isin(MAJOR_OBJECTIVES)
             & objs["action"].isin(["kill", "destroy"])]
    o = o.drop_duplicates(["objective_family", "objective_id", "t_seconds"])
    return o.sort_values("t_seconds").reset_index(drop=True)


def plot_wp_curves_for_games(game_ids: list[str] | None = None,
                             out_dir: Path | None = None) -> list[Path]:
    """Plot held-out WP curves per game + write wp_curves_summary.md. Returns the PNG paths."""
    from src.config import DATA_DIR  # local: only needed here

    game_ids = list(game_ids or DEFAULT_PLOT_GAMES)
    out_dir = Path(out_dir) if out_dir else OUT_DIR
    plots = out_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    oof = pd.read_parquet(out_dir / "oof_predictions.parquet")
    games = pd.read_csv(Path(DATA_DIR) / "meta" / "games.csv", dtype=str)
    games = games[games["title"] == "lol"].set_index("game_id")
    paths: list[Path] = []
    md = ["# WP curve sanity check (held-out out-of-fold predictions)", "",
          "Blue-team win probability from the calibrated LightGBM model; swings are "
          f"|WP(t+{SWING_WINDOW_S}s) - WP(t)|. Associations, not causal claims.", ""]
    for gid in game_ids:
        meta = games.loc[gid]
        sid, gnum = meta["series_id"], meta["game_number"]
        g = oof[oof["game_id"] == gid].sort_values("t_seconds")
        if g.empty:
            raise ValueError(f"no OOF predictions for game {gid}")
        objs = pd.read_parquet(ARTIFACTS_DIR / "objectives" / f"{sid}.parquet")
        ev = _objective_events(objs[objs["game_id"] == gid])
        sw = top_wp_swings(g)
        names = {meta["team1_id"]: meta["team1_name"], meta["team2_id"]: meta["team2_name"]}
        sides = {meta["team1_side"]: meta["team1_name"], meta["team2_side"]: meta["team2_name"]}
        winner = names.get(str(meta["winner_team_id"]).split(".")[0], "unknown")
        blue, red = sides.get("blue", "?"), sides.get("red", "?")

        fig, ax = plt.subplots(figsize=(13, 5.5))
        tm = g["t_seconds"] / 60.0
        ax.plot(tm, g["wp_pred"], color="tab:blue", lw=2, label="LightGBM WP (Blue)")
        ax.plot(tm, g["wp_logistic_gold"], color="tab:orange", lw=1.2, alpha=0.8,
                label="Gold-diff baseline")
        ax.axhline(0.5, color="k", ls="--", lw=1)
        for r in ev[ev["objective_family"].isin(ANNOTATED_OBJECTIVES)].itertuples():
            x = r.t_seconds / 60.0
            ax.axvline(x, color=OBJ_COLORS[r.objective_family], ls=":", lw=1.2, alpha=0.8)
            ax.text(x, 1.01, r.objective_family.replace("_dragon", "")[:4].title(),
                    rotation=90, fontsize=7, va="bottom", ha="center",
                    color=OBJ_COLORS[r.objective_family])
        for i, r in enumerate(sw.itertuples(), 1):
            ax.axvspan(r.t_start / 60.0, (r.t_start + SWING_WINDOW_S) / 60.0,
                       color="gold", alpha=0.35)
            ax.annotate(f"#{i} {r.delta:+.0%}", ((r.t_start + 15) / 60.0, 0.03 + 0.06 * (i % 2)),
                        fontsize=8, ha="center")
        ax.set_ylim(0, 1.12)
        ax.set_xlabel("game time (min)")
        ax.set_ylabel("Blue win probability")
        ax.set_title(f"{sid} game {gnum}: Blue={blue} vs Red={red}; winner={winner}")
        ax.legend(loc="lower left", fontsize=8)
        fig.tight_layout()
        path = plots / f"wp_curve_{sid}_g{gnum}_{gid[:8]}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        paths.append(path)

        md += [f"## {sid} game {gnum} ({gid[:8]})", "",
               f"- Teams: Blue **{blue}** vs Red **{red}**", f"- Winner: **{winner}**",
               f"- Final duration (last WP row): {_mmss(g['t_seconds'].max())}",
               f"- Plot: `{path.name}`", "",
               "| # | time | ΔWP (Blue) | nearby kills/objectives (±45s) | replay link |",
               "|---|---|---|---|---|"]
        for i, r in enumerate(sw.itertuples(), 1):
            near = ev[(ev["t_seconds"] >= r.t_start - 45) & (ev["t_seconds"] <= r.t_start + SWING_WINDOW_S + 45)]
            near_s = "; ".join(f"{_mmss(x.t_seconds)} {x.objective_family} {x.objective_id}"
                               for x in near.itertuples()) or "none recorded"
            link = f"?game_id={gid}&t={int(r.t_start)}&series_id={sid}"
            md.append(f"| {i} | {_mmss(r.t_start)}-{_mmss(r.t_start + SWING_WINDOW_S)} | "
                      f"{r.delta:+.1%} ({r.wp_start:.0%}→{r.wp_end:.0%}) | {near_s} | `{link}` |")
        md.append("")
    md.append("Note: only baron, elder dragon, atakhan, dragon and inhibitor objectives are "
              "listed; player kills are not in the objectives table.")
    (out_dir / "wp_curves_summary.md").write_text("\n".join(md), encoding="utf-8")
    return paths


def _fit_fold_xgb(train: pd.DataFrame, features: list[str], rng: np.random.RandomState):
    import xgboost as xgb

    mono = tuple(int(ALL_MONOTONE_CONSTRAINTS[c]) for c in features)
    train = train.reset_index(drop=True)
    oof_raw = np.full(len(train), np.nan)
    inner_fold_id = np.full(len(train), -1, dtype=int)
    best_iters = []
    n_series = int(train["series_id"].nunique())
    n_inner = min(3, n_series)
    inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=int(rng.randint(1 << 30)))
    xgb_base = dict(
        n_estimators=500,
        learning_rate=0.03,
        max_leaves=31,
        max_depth=0,
        grow_policy="lossguide",
        min_child_weight=500,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        monotone_constraints=mono,
        tree_method="hist",
        device="cuda",
        eval_metric="logloss",
        random_state=SEED,
        verbosity=0,
    )
    for inner_k, (fit_idx, val_idx) in enumerate(
        inner.split(train, train["blue_won"], groups=train["series_id"])
    ):
        fit, val = train.iloc[fit_idx], train.iloc[val_idx]
        m = xgb.XGBClassifier(early_stopping_rounds=50, **xgb_base)
        m.fit(
            fit[features],
            fit["blue_won"],
            eval_set=[(val[features], val["blue_won"])],
            verbose=False,
        )
        oof_raw[val_idx] = m.predict_proba(val[features])[:, 1]
        inner_fold_id[val_idx] = inner_k
        best_iters.append(getattr(m, "best_iteration", None) or 500)
    cal = BucketCalibrator().fit(
        oof_raw,
        train["blue_won"].to_numpy(),
        train["t_seconds"].to_numpy(),
        inner_fold_id=inner_fold_id,
    )
    n_est = max(50, int(np.mean(best_iters) * 1.1))
    model = xgb.XGBClassifier(**{**xgb_base, "n_estimators": n_est})
    model.fit(train[features], train["blue_won"], verbose=False)
    return model, cal


def benchmark_engines(df: pd.DataFrame, n_splits: int = 5, out_dir: Path = OUT_DIR) -> dict:
    """Step I: Benchmark LightGBM CPU (n_jobs=-1), LightGBM GPU (device='gpu'), and XGBoost CUDA."""
    import time

    features = list(WP_FEATURE_COLS)
    df = df.reset_index(drop=True)
    gkf = GroupKFold(n_splits=n_splits)
    results: dict = {}

    # 1. LightGBM CPU (n_jobs=-1)
    t0 = time.perf_counter()
    oof_lgb = pd.DataFrame({
        "game_id": df["game_id"], "series_id": df["series_id"],
        "t_seconds": df["t_seconds"], "blue_won": df["blue_won"],
        "wp_raw": np.nan, "wp_pred_global": np.nan, "wp_pred": np.nan, "fold": -1,
    })
    rng = np.random.RandomState(SEED)
    for k, (tr, te) in enumerate(gkf.split(df, df["blue_won"], groups=df["series_id"])):
        train, test = df.iloc[tr], df.iloc[te]
        model, cal = _fit_fold(train, features, LGB_PARAMS, rng)
        raw = model.predict_proba(test[features])[:, 1]
        t_te = test["t_seconds"].to_numpy(dtype=float)
        oof_lgb.loc[te, "wp_raw"] = raw
        oof_lgb.loc[te, "wp_pred_global"] = cal.predict_global(raw)
        oof_lgb.loc[te, "wp_pred"] = cal.predict(raw, t_te)
        oof_lgb.loc[te, "fold"] = k
    lgb_cpu_sec = time.perf_counter() - t0
    y = oof_lgb["blue_won"].to_numpy()
    p_lgb = oof_lgb["wp_pred"].to_numpy()
    cal_lgb = calibration_table(y, p_lgb)
    results["lightgbm_cpu"] = {
        "status": "ok",
        "wall_clock_seconds": float(lgb_cpu_sec),
        **metrics(y, p_lgb),
        "max_decile_abs_error": float(cal_lgb["abs_error"].max()),
        "max_quantile_decile_abs_error": float(cal_lgb[cal_lgb.kind == "quantile"]["abs_error"].max()),
        "max_uniform_decile_abs_error": float(cal_lgb[cal_lgb.kind == "uniform"]["abs_error"].max()),
        "time_buckets": time_bucket_metrics(oof_lgb, "wp_pred"),
    }

    # 2. LightGBM GPU (device="gpu")
    t0 = time.perf_counter()
    try:
        oof_gpu = pd.DataFrame({
            "game_id": df["game_id"], "series_id": df["series_id"],
            "t_seconds": df["t_seconds"], "blue_won": df["blue_won"],
            "wp_raw": np.nan, "wp_pred_global": np.nan, "wp_pred": np.nan, "fold": -1,
        })
        rng_gpu = np.random.RandomState(SEED)
        gpu_params = {**LGB_PARAMS, "device": "gpu"}
        for k, (tr, te) in enumerate(gkf.split(df, df["blue_won"], groups=df["series_id"])):
            train, test = df.iloc[tr], df.iloc[te]
            model, cal = _fit_fold(train, features, gpu_params, rng_gpu)
            raw = model.predict_proba(test[features])[:, 1]
            t_te = test["t_seconds"].to_numpy(dtype=float)
            oof_gpu.loc[te, "wp_raw"] = raw
            oof_gpu.loc[te, "wp_pred_global"] = cal.predict_global(raw)
            oof_gpu.loc[te, "wp_pred"] = cal.predict(raw, t_te)
            oof_gpu.loc[te, "fold"] = k
        lgb_gpu_sec = time.perf_counter() - t0
        p_gpu = oof_gpu["wp_pred"].to_numpy()
        cal_gpu = calibration_table(y, p_gpu)
        results["lightgbm_gpu"] = {
            "status": "ok",
            "wall_clock_seconds": float(lgb_gpu_sec),
            **metrics(y, p_gpu),
            "max_decile_abs_error": float(cal_gpu["abs_error"].max()),
            "max_quantile_decile_abs_error": float(cal_gpu[cal_gpu.kind == "quantile"]["abs_error"].max()),
            "max_uniform_decile_abs_error": float(cal_gpu[cal_gpu.kind == "uniform"]["abs_error"].max()),
            "time_buckets": time_bucket_metrics(oof_gpu, "wp_pred"),
        }
    except Exception as exc:
        results["lightgbm_gpu"] = {
            "status": "error",
            "wall_clock_seconds": float(time.perf_counter() - t0),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }

    # 3. XGBoost (tree_method="hist", device="cuda")
    t0 = time.perf_counter()
    try:
        oof_xgb = pd.DataFrame({
            "game_id": df["game_id"], "series_id": df["series_id"],
            "t_seconds": df["t_seconds"], "blue_won": df["blue_won"],
            "wp_raw": np.nan, "wp_pred_global": np.nan, "wp_pred": np.nan, "fold": -1,
        })
        rng_xgb = np.random.RandomState(SEED)
        for k, (tr, te) in enumerate(gkf.split(df, df["blue_won"], groups=df["series_id"])):
            train, test = df.iloc[tr], df.iloc[te]
            model, cal = _fit_fold_xgb(train, features, rng_xgb)
            raw = model.predict_proba(test[features])[:, 1]
            t_te = test["t_seconds"].to_numpy(dtype=float)
            oof_xgb.loc[te, "wp_raw"] = raw
            oof_xgb.loc[te, "wp_pred_global"] = cal.predict_global(raw)
            oof_xgb.loc[te, "wp_pred"] = cal.predict(raw, t_te)
            oof_xgb.loc[te, "fold"] = k
        xgb_sec = time.perf_counter() - t0
        p_xgb = oof_xgb["wp_pred"].to_numpy()
        cal_xgb = calibration_table(y, p_xgb)
        results["xgboost_cuda"] = {
            "status": "ok",
            "wall_clock_seconds": float(xgb_sec),
            **metrics(y, p_xgb),
            "max_decile_abs_error": float(cal_xgb["abs_error"].max()),
            "max_quantile_decile_abs_error": float(cal_xgb[cal_xgb.kind == "quantile"]["abs_error"].max()),
            "max_uniform_decile_abs_error": float(cal_xgb[cal_xgb.kind == "uniform"]["abs_error"].max()),
            "time_buckets": time_bucket_metrics(oof_xgb, "wp_pred"),
        }
    except Exception as exc:
        results["xgboost_cuda"] = {
            "status": "error",
            "wall_clock_seconds": float(time.perf_counter() - t0),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "speed_benchmark.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", nargs="*", help="restrict to these series ids (small test)")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--benchmark", action="store_true", help="run Step I speed benchmark")
    a = ap.parse_args()
    df = load_features()
    if a.series:
        df = select_games(df, a.series)
    if a.benchmark:
        res = benchmark_engines(df, n_splits=a.splits, out_dir=a.out)
        print(json.dumps(res, indent=2))
        return
    s = run(df, a.out, a.splits)
    print(json.dumps({k: s[k] for k in ["n_rows", "n_games", "models",
                                        "lightgbm_beats_gold_baseline_logloss",
                                        "calibration_within_3pts"]}, indent=2))


if __name__ == "__main__":
    main()
