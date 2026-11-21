"""Step K: Grouped permutation importance on held-out series-grouped folds + Mean |SHAP| by game-time bucket."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from src import wp_model as wm  # noqa: E402
from src.wp_model import BucketCalibrator  # noqa: E402, F401

IMPORTANCE_DIR = wm.OUT_DIR / "importance"

FEATURE_GROUPS: dict[str, list[str]] = {
    "resources": [
        "gold_diff", "gold_diff_ratio", "unspent_gold_diff",
        "xp_diff", "level_diff", "max_level_diff",
    ],
    "objectives": [
        "dragons_diff", "ocean_drake_diff", "infernal_drake_diff",
        "mountain_drake_diff", "cloud_drake_diff", "hextech_drake_diff",
        "chemtech_drake_diff", "soul_diff", "grubs_diff", "heralds_diff",
        "atakhan_diff", "towers_diff", "plates_diff", "inhibitors_diff",
        "total_inhibitors_diff", "baron_active_diff", "baron_buff_remaining_diff",
        "elder_active_diff", "elder_buff_remaining_diff",
    ],
    "kills_deaths": [
        "kills_diff", "alive_diff", "respawn_timer_diff",
    ],
    "timers": [
        "next_dragon_timer", "next_baron_timer", "game_time",
    ],
    "positional": list(wm._POSITIONAL),
    "champion_state": [
        "hp_pct_sum_diff", "ults_ready_diff",
    ],
}


def compute_grouped_permutation_importance(
    df: pd.DataFrame,
    oof: pd.DataFrame,
    bundle: dict,
    n_repeats: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """Permute each feature group jointly on held-out series-grouped folds and report log loss increase."""
    features = list(bundle["features"])
    y = oof["blue_won"].to_numpy()
    p_base = oof["wp_pred"].to_numpy()
    base_m = wm.metrics(y, p_base)
    base_ll = base_m["log_loss"]
    base_brier = base_m["brier"]
    base_auc = base_m["roc_auc"]
    folds = oof["fold"].to_numpy()

    rows: list[dict] = []
    for g_name, g_cols in FEATURE_GROUPS.items():
        cols = [c for c in g_cols if c in features]
        ll_list: list[float] = []
        brier_list: list[float] = []
        auc_list: list[float] = []
        for rep in range(n_repeats):
            rng = np.random.RandomState(seed + 100 * rep + len(rows))
            p_perm = np.zeros(len(df), dtype=float)
            for k in range(len(bundle["models"])):
                mk = np.flatnonzero(folds == k)
                if len(mk) == 0:
                    continue
                sub = df.iloc[mk][features].copy()
                perm_order = rng.permutation(len(mk))
                for col in cols:
                    sub[col] = sub[col].to_numpy()[perm_order]
                raw_k = bundle["models"][k].predict_proba(sub)[:, 1]
                t_te = df.iloc[mk]["t_seconds"].to_numpy(dtype=float)
                p_perm[mk] = bundle["calibrators"][k].predict(raw_k, t_te)
            m_p = wm.metrics(y, p_perm)
            ll_list.append(m_p["log_loss"] - base_ll)
            brier_list.append(m_p["brier"] - base_brier)
            auc_list.append(base_auc - m_p["roc_auc"])
        rows.append({
            "group": g_name,
            "n_features": len(cols),
            "features": ", ".join(cols),
            "baseline_log_loss": float(base_ll),
            "permuted_log_loss": float(base_ll + np.mean(ll_list)),
            "log_loss_increase": float(np.mean(ll_list)),
            "log_loss_increase_sd": float(np.std(ll_list)),
            "brier_increase": float(np.mean(brier_list)),
            "roc_auc_drop": float(np.mean(auc_list)),
        })
    out = pd.DataFrame(rows).sort_values("log_loss_increase", ascending=False).reset_index(drop=True)
    return out


def compute_shap_by_time_bucket(
    df: pd.DataFrame,
    oof: pd.DataFrame,
    bundle: dict,
    max_per_fold_bucket: int = 8000,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute held-out TreeSHAP mean(|SHAP|) per feature by game-time bucket (0-10, 10-20, 20-30, 30+ min)."""
    features = list(bundle["features"])
    folds = oof["fold"].to_numpy()
    t_sec = df["t_seconds"].to_numpy(dtype=float)
    rng = np.random.RandomState(seed)

    bucket_Accum: dict[str, list[np.ndarray]] = {b[0]: [] for b in wm.TIME_BUCKETS}
    bucket_counts: dict[str, int] = {b[0]: 0 for b in wm.TIME_BUCKETS}

    for k, model in enumerate(bundle["models"]):
        explainer = shap.TreeExplainer(model)
        mk = folds == k
        for b_label, lo, hi in wm.TIME_BUCKETS:
            bm = mk & ((t_sec <= hi) if lo == 0.0 else ((t_sec > lo) & (t_sec <= hi)))
            idx = np.flatnonzero(bm)
            if len(idx) == 0:
                continue
            if len(idx) > max_per_fold_bucket:
                idx = np.sort(rng.choice(idx, size=max_per_fold_bucket, replace=False))
            X_sub = df.iloc[idx][features]
            sv = explainer.shap_values(X_sub)
            if isinstance(sv, list):
                sv_pos = np.asarray(sv[1], dtype=float)
            elif getattr(sv, "ndim", 2) == 3:
                sv_pos = np.asarray(sv[:, :, 1], dtype=float)
            else:
                sv_pos = np.asarray(sv, dtype=float)
            bucket_Accum[b_label].append(np.abs(sv_pos).sum(axis=0))
            bucket_counts[b_label] += len(idx)

    # Build feature -> group lookup
    feat_to_group = {}
    for g_name, g_cols in FEATURE_GROUPS.items():
        for c in g_cols:
            feat_to_group[c] = g_name

    bucket_means: dict[str, np.ndarray] = {}
    total_abs = np.zeros(len(features), dtype=float)
    total_n = 0
    for b_label, _, _ in wm.TIME_BUCKETS:
        s_abs = np.sum(bucket_Accum[b_label], axis=0)
        n_b = bucket_counts[b_label]
        bucket_means[b_label] = s_abs / max(1, n_b)
        total_abs += s_abs
        total_n += n_b

    overall_mean = total_abs / max(1, total_n)
    rows: list[dict] = []
    for i, f_name in enumerate(features):
        rows.append({
            "feature": f_name,
            "group": feat_to_group.get(f_name, "context"),
            "mean_abs_shap_overall": float(overall_mean[i]),
            "mean_abs_shap_0_10m": float(bucket_means["0-10 min"][i]),
            "mean_abs_shap_10_20m": float(bucket_means["10-20 min"][i]),
            "mean_abs_shap_20_30m": float(bucket_means["20-30 min"][i]),
            "mean_abs_shap_30m_plus": float(bucket_means["30+ min"][i]),
        })
    return pd.DataFrame(rows).sort_values("mean_abs_shap_overall", ascending=False).reset_index(drop=True)


def plot_importance_chart(perm_df: pd.DataFrame, shap_df: pd.DataFrame, out_path: Path) -> None:
    """One chart combining grouped permutation importance and top-15 feature mean |SHAP| by game-time bucket."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1.0, 1.55]})

    # Left panel: Grouped permutation importance (log loss increase)
    p_sorted = perm_df.sort_values("log_loss_increase", ascending=True)
    y_pos = np.arange(len(p_sorted))
    bars = ax1.barh(y_pos, p_sorted["log_loss_increase"], xerr=p_sorted["log_loss_increase_sd"],
                    color="#2563eb", alpha=0.88, height=0.62)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([f"{r.group} ({r.n_features})" for r in p_sorted.itertuples()], fontsize=9)
    ax1.set_xlabel("Held-out Log Loss Increase when Permuted (+ΔLogLoss)")
    ax1.set_title("Step K.1: Grouped Permutation Importance (Held-Out Folds)")
    for bar, val in zip(bars, p_sorted["log_loss_increase"]):
        ax1.text(max(val, 0.0) + 0.002, bar.get_y() + bar.get_height() / 2,
                 f"+{val:.4f}", va="center", ha="left", fontsize=8)
    ax1.set_xlim(0, float(p_sorted["log_loss_increase"].max()) * 1.22)

    # Right panel: Top 15 features Mean |SHAP| by game-time bucket
    top15 = shap_df.head(15).iloc[::-1].reset_index(drop=True)
    y15 = np.arange(len(top15))
    h = 0.19
    b_cols = [
        ("0-10 min", "mean_abs_shap_0_10m", "#60a5fa", -1.5 * h),
        ("10-20 min", "mean_abs_shap_10_20m", "#34d399", -0.5 * h),
        ("20-30 min", "mean_abs_shap_20_30m", "#f59e0b", 0.5 * h),
        ("30+ min", "mean_abs_shap_30m_plus", "#ef4444", 1.5 * h),
    ]
    for label, col, color, offset in b_cols:
        ax2.barh(y15 + offset, top15[col], height=h, label=label, color=color, alpha=0.9)
    ax2.set_yticks(y15)
    ax2.set_yticklabels(top15["feature"], fontsize=8.5)
    ax2.set_xlabel("Mean |SHAP| (log-odds contribution on held-out folds)")
    ax2.set_title("Step K.2: Top 15 Features Mean |SHAP| by Game-Time Bucket")
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def write_importance_report(perm_df: pd.DataFrame, shap_df: pd.DataFrame, out_dir: Path) -> None:
    lines = [
        "# Step K — WP Model Feature Importance (Grouped Permutation & Mean |SHAP| by Time Bucket)",
        "",
        "## 1. Grouped Permutation Importance on Held-Out Series-Grouped Folds",
        "",
        "Each group of features is permuted jointly within each held-out outer fold (`n_repeats = 3`), preserving within-group correlations.",
        "",
        "| Rank | Group | Features (`n`) | Baseline Log Loss | Permuted Log Loss | Log Loss Increase (`ΔLogLoss ± SD`) | Brier Increase (`ΔBrier`) | ROC AUC Drop (`-ΔAUC`) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(perm_df.itertuples(), 1):
        lines.append(
            f"| {i} | `{r.group}` | {r.n_features} | `{r.baseline_log_loss:.4f}` | `{r.permuted_log_loss:.4f}` | "
            f"**`+{r.log_loss_increase:.4f}`** (`±{r.log_loss_increase_sd:.4f}`) | `+{r.brier_increase:.4f}` | `-{r.roc_auc_drop:.4f}` |"
        )

    lines += [
        "",
        "## 2. Mean `|SHAP|` per Feature by Game-Time Bucket (Held-Out Folds, Log-Odds Scale)",
        "",
        "Chart saved to `artifacts/wp_model/importance/shap_by_time_bucket.png`.",
        "",
        "| Rank | Feature | Group | Overall Mean `|SHAP|` | `0-10 min` | `10-20 min` | `20-30 min` | `30+ min` |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(shap_df.itertuples(), 1):
        lines.append(
            f"| {i} | `{r.feature}` | `{r.group}` | **`{r.mean_abs_shap_overall:.4f}`** | "
            f"`{r.mean_abs_shap_0_10m:.4f}` | `{r.mean_abs_shap_10_20m:.4f}` | "
            f"`{r.mean_abs_shap_20_30m:.4f}` | `{r.mean_abs_shap_30m_plus:.4f}` |"
        )
    (out_dir / "importance_report.md").write_text("\n".join(lines), encoding="utf-8")


def run_step_k(out_dir: Path = IMPORTANCE_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = wm.load_features()
    oof = pd.read_parquet(wm.OUT_DIR / "oof_predictions.parquet")
    with open(wm.OUT_DIR / "model.pkl", "rb") as f:
        bundle = pickle.load(f)

    perm_df = compute_grouped_permutation_importance(df, oof, bundle)
    shap_df = compute_shap_by_time_bucket(df, oof, bundle)

    perm_df.to_csv(out_dir / "grouped_permutation_importance.csv", index=False)
    shap_df.to_csv(out_dir / "shap_by_time_bucket.csv", index=False)
    plot_importance_chart(perm_df, shap_df, out_dir / "shap_by_time_bucket.png")
    write_importance_report(perm_df, shap_df, out_dir)

    summary = {
        "grouped_permutation": perm_df.to_dict(orient="records"),
        "top_15_shap_by_bucket": shap_df.head(15).to_dict(orient="records"),
    }
    (out_dir / "importance.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run_step_k()
    print("Grouped permutation importance:")
    print(pd.DataFrame(s["grouped_permutation"])[["group", "n_features", "log_loss_increase", "brier_increase", "roc_auc_drop"]].to_string(index=False))
    print("\nTop 15 Mean |SHAP| by time bucket:")
    print(pd.DataFrame(s["top_15_shap_by_bucket"]).to_string(index=False))
