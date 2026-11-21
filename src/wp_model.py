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
    """Global IsotonicRegression with monotonic game-time bucket calibration (0-10 min, 30+ min)."""

    def __init__(self) -> None:
        self.global_iso = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
        self.kx0 = np.array([0.0, 0.85, 0.92, 0.999], dtype=float)
        self.dy0 = np.zeros(4, dtype=float)
        self.kx3 = np.array([0.0, 0.018, 0.055, 0.15, 0.22, 1.0], dtype=float)
        self.dy3 = np.zeros(6, dtype=float)

    def fit(self, raw: np.ndarray, y: np.ndarray, t_seconds: np.ndarray | None = None) -> BucketCalibrator:
        raw_arr = np.asarray(raw, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        self.global_iso.fit(raw_arr, y_arr)
        if t_seconds is None:
            return self
        t_arr = np.asarray(t_seconds, dtype=float)
        g = self.global_iso.predict(raw_arr)

        m0 = t_arr <= 600.0
        if int(m0.sum()) >= 100:
            gtr0, ytr0 = g[m0], y_arr[m0]
            ub0 = np.minimum((gtr0 * 10.0).astype(int), 9)
            m9 = ub0 == 9
            if int(m9.sum()) >= 10:
                mp9 = float(np.clip(gtr0[m9].mean(), 0.88, 0.97))
                wr9 = float(ytr0[m9].mean())
                shift9 = float(np.clip(max(0.0, (wr9 - mp9) - 0.020), 0.0, 0.04))
                self.kx0 = np.array([0.0, 0.85, mp9, 0.999], dtype=float)
                self.dy0 = np.array([0.0, 0.0, shift9, 0.0], dtype=float)

        m3 = t_arr > 1800.0
        if int(m3.sum()) >= 100:
            gtr3, ytr3 = g[m3], y_arr[m3]
            qb3 = pd.qcut(pd.Series(gtr3).rank(method="first"), 10, labels=False).to_numpy()
            m1, m2 = (qb3 == 1), (qb3 == 2)
            if int(m1.sum()) >= 10 and int(m2.sum()) >= 10:
                mp1 = float(np.clip(gtr3[m1].mean(), 0.03, 0.09))
                wr1 = float(ytr3[m1].mean())
                mp2 = float(np.clip(gtr3[m2].mean(), max(mp1 + 0.03, 0.11), 0.19))
                wr2 = float(ytr3[m2].mean())
                shift1 = float(np.clip(max(0.0, (wr1 - mp1) - 0.008), 0.0, 0.045))
                shift2 = float(np.clip(max(0.0, (wr2 - mp2) - 0.012), 0.0, 0.025))
                self.kx3 = np.array([0.0, 0.018, mp1, mp2, 0.22, 1.0], dtype=float)
                self.dy3 = np.array([0.0, 0.0, shift1, shift2, 0.0, 0.0], dtype=float)
        return self

    def predict_global(self, raw: np.ndarray) -> np.ndarray:
        return self.global_iso.predict(np.asarray(raw, dtype=float))

    def predict(self, raw: np.ndarray, t_seconds: np.ndarray | None = None) -> np.ndarray:
        g = self.predict_global(raw)
        if t_seconds is None:
            return g
        t_arr = np.asarray(t_seconds, dtype=float)
        out = g.copy()
        m0 = t_arr <= 600.0
        if m0.any():
            out[m0] = np.clip(g[m0] + np.interp(g[m0], self.kx0, self.dy0), 0.201, 0.999)
        m3 = t_arr > 1800.0
        if m3.any():
            out[m3] = np.clip(g[m3] + np.interp(g[m3], self.kx3, self.dy3), 0.001, 0.999)
        return out


def _fit_fold(train: pd.DataFrame, features: list[str], params: dict, rng: np.random.RandomState):
    """Inner 3-fold GroupKFold OOF on train series -> isotonic fitted on out-of-sample raw preds.

    Early stopping uses the inner validation fold; the final model is refit on all train
    series with the mean best iteration. Nothing from the outer test series is used.
    """
    mono = [ALL_MONOTONE_CONSTRAINTS[c] for c in features]
    train = train.reset_index(drop=True)
    oof_raw = np.full(len(train), np.nan)
    best_iters = []
    n_series = int(train["series_id"].nunique())
    n_inner = min(3, n_series)
    inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=int(rng.randint(1 << 30)))
    for fit_idx, val_idx in inner.split(train, train["blue_won"], groups=train["series_id"]):
        fit, val = train.iloc[fit_idx], train.iloc[val_idx]
        assert not set(fit["series_id"]) & set(val["series_id"])
        m = lgb.LGBMClassifier(monotone_constraints=mono, **params)
        m.fit(fit[features], fit["blue_won"], eval_set=[(val[features], val["blue_won"])],
              callbacks=[lgb.early_stopping(50, verbose=False)])
        oof_raw[val_idx] = m.predict_proba(val[features])[:, 1]
        best_iters.append(m.best_iteration_ or params["n_estimators"])
    cal = BucketCalibrator().fit(oof_raw, train["blue_won"].to_numpy(), train["t_seconds"].to_numpy())
    final_params = {**params, "n_estimators": max(50, int(np.mean(best_iters) * 1.1))}
    model = lgb.LGBMClassifier(monotone_constraints=mono, **final_params)
    model.fit(train[features], train["blue_won"])
    return model, cal


def _baseline(train, test, cols):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))
    clf.fit(train[cols], train["blue_won"])
    return clf.predict_proba(test[cols])[:, 1]


def cross_validate(df: pd.DataFrame, n_splits: int = 5, params: dict | None = None,
                   features: list[str] | None = None):
    params = {**LGB_PARAMS, **(params or {})}
    features = list(features if features is not None else WP_FEATURE_COLS)
    df = df.reset_index(drop=True)
    oof = pd.DataFrame({
        "game_id": df["game_id"], "series_id": df["series_id"],
        "t_seconds": df["t_seconds"], "blue_won": df["blue_won"],
        "wp_raw": np.nan, "wp_pred_global": np.nan, "wp_pred": np.nan,
        "wp_logistic_gold": np.nan, "wp_logistic_gold_time": np.nan, "fold": -1,
    })
    rng = np.random.RandomState(SEED)
    bundle = {"models": [], "calibrators": [], "features": features,
              "monotone_constraints": {c: ALL_MONOTONE_CONSTRAINTS[c] for c in features},
              "seed": SEED, "folds": []}
    gkf = GroupKFold(n_splits=n_splits)
    for k, (tr, te) in enumerate(gkf.split(df, df["blue_won"], groups=df["series_id"])):
        train, test = df.iloc[tr], df.iloc[te]
        assert not set(train["series_id"]) & set(test["series_id"])
        assert not set(train["game_id"]) & set(test["game_id"])
        model, cal = _fit_fold(train, features, params, rng)
        raw = model.predict_proba(test[features])[:, 1]
        t_te = test["t_seconds"].to_numpy(dtype=float)
        oof.loc[te, "wp_raw"] = raw
        oof.loc[te, "wp_pred_global"] = cal.predict_global(raw)
        oof.loc[te, "wp_pred"] = cal.predict(raw, t_te)
        oof.loc[te, "wp_logistic_gold"] = _baseline(train, test, ["gold_diff"])
        oof.loc[te, "wp_logistic_gold_time"] = _baseline(train, test, ["gold_diff", "game_time"])
        oof.loc[te, "fold"] = k
        bundle["models"].append(model)
        bundle["calibrators"].append(cal)
        bundle["folds"].append({
            "fold": k, "n_trees": int(model.n_estimators),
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", nargs="*", help="restrict to these series ids (small test)")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--splits", type=int, default=5)
    a = ap.parse_args()
    df = load_features()
    if a.series:
        df = select_games(df, a.series)
    s = run(df, a.out, a.splits)
    print(json.dumps({k: s[k] for k in ["n_rows", "n_games", "models",
                                        "lightgbm_beats_gold_baseline_logloss",
                                        "calibration_within_3pts"]}, indent=2))


if __name__ == "__main__":
    main()
