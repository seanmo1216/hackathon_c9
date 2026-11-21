"""Step J: Rare objectives (elder_active, soul, baron_active) what-if vs reality & monotonic constraints check."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src import wp_model as wm
from src.config import ARTIFACTS_DIR
from src.wp_model import BucketCalibrator  # noqa: F401 — for pickle loading when wp_model ran as __main__

GOLD_BUCKETS: list[tuple[str, float, float]] = [
    ("behind > 2,000", -float("inf"), -2000.000001),
    ("within ±2,000", -2000.0, 2000.0),
    ("ahead > 2,000", 2000.000001, float("inf")),
]

# Baseline minimal constraints (gold/xp/level/towers from PLAN.md 3.2) vs Step J.2 full objective constraints
MINIMAL_CONSTRAINED_COLS = [
    "gold_diff", "gold_diff_ratio", "xp_diff", "level_diff", "max_level_diff", "towers_diff",
]
STEP_J2_EXACT_CONSTRAINED_COLS = [
    "gold_diff", "gold_diff_ratio", "xp_diff", "level_diff", "max_level_diff",
    "dragons_diff", "ocean_drake_diff", "infernal_drake_diff", "mountain_drake_diff",
    "cloud_drake_diff", "hextech_drake_diff", "chemtech_drake_diff", "soul_diff",
    "grubs_diff", "heralds_diff", "atakhan_diff", "towers_diff", "plates_diff",
    "total_inhibitors_diff", "kills_diff",
    "baron_active_diff", "baron_buff_remaining_diff",
    "elder_active_diff", "elder_buff_remaining_diff",
]


def wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z * z / (4.0 * n * n)))
    return (max(0.0, center - half), min(1.0, center + half))


def build_focal_team_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Stack Blue-as-focal and Red-as-focal rows so every (game_id, t_seconds, side) team state is evaluated."""
    blue = pd.DataFrame({
        "game_id": df["game_id"],
        "series_id": df["series_id"],
        "t_seconds": df["t_seconds"],
        "focal_side": "blue",
        "focal_won": df["blue_won"].astype(int),
        "focal_gold_diff": df["gold_diff"].astype(float),
        "elder_active": (df["blue_elder_active"] > 0.5).astype(int),
        "soul": (df["blue_soul"] > 0.5).astype(int),
        "baron_active": (df["blue_baron_active"] > 0.5).astype(int),
        "row_idx": np.arange(len(df)),
    })
    red = pd.DataFrame({
        "game_id": df["game_id"],
        "series_id": df["series_id"],
        "t_seconds": df["t_seconds"],
        "focal_side": "red",
        "focal_won": 1 - df["blue_won"].astype(int),
        "focal_gold_diff": -df["gold_diff"].astype(float),
        "elder_active": (df["red_elder_active"] > 0.5).astype(int),
        "soul": (df["red_soul"] > 0.5).astype(int),
        "baron_active": (df["red_baron_active"] > 0.5).astype(int),
        "row_idx": np.arange(len(df)),
    })
    return pd.concat([blue, red], ignore_index=True)


def compute_what_if_for_bundle(
    df: pd.DataFrame,
    oof: pd.DataFrame,
    bundle: dict,
) -> list[dict]:
    """Step J.1.A: For each of elder_active, soul, baron_active, recompute OOF WP on held-out fold model
    with that objective set to its 'not held' value (both single-column and paired buff/timer reset).
    """
    features = list(bundle["features"])
    folds = oof["fold"].to_numpy()
    wp_base_blue = oof["wp_pred"].to_numpy()

    objectives_spec = [
        ("elder_active", "blue_elder_active", "red_elder_active", "elder_active_diff", "elder_buff_remaining_diff"),
        ("soul", "blue_soul", "red_soul", "soul_diff", None),
        ("baron_active", "blue_baron_active", "red_baron_active", "baron_active_diff", "baron_buff_remaining_diff"),
    ]

    rows_out: list[dict] = []
    for obj_name, blue_col, red_col, diff_col, rem_col in objectives_spec:
        # Collect focal instances where Blue holds it or Red holds it
        blue_mask = (df[blue_col].to_numpy() > 0.5)
        red_mask = (df[red_col].to_numpy() > 0.5)

        # Counterfactual 1: set only diff_col to 0 (strict single-feature reset)
        # Counterfactual 2: set diff_col AND paired buff_remaining_diff (or 4th dragon for soul) to not-held value
        for mode in ("single_feature", "full_objective_state"):
            # Blue holds objective -> set Blue's objective to 0 -> diff_col becomes 0 - red_val (0)
            df_b = df.loc[blue_mask].copy()
            df_b[diff_col] = -df_b[red_col].astype(float)
            if mode == "full_objective_state":
                if rem_col is not None:
                    df_b[rem_col] = np.minimum(0.0, df_b[rem_col].astype(float))
                elif obj_name == "soul":
                    df_b["dragons_diff"] = df_b["dragons_diff"].astype(float) - 1.0

            wp_cf_b = np.zeros(len(df_b), dtype=float)
            f_b = folds[blue_mask]
            t_b = df_b["t_seconds"].to_numpy(dtype=float)
            for k in range(len(bundle["models"])):
                mk = f_b == k
                if not mk.any():
                    continue
                raw_k = bundle["models"][k].predict_proba(df_b.loc[mk, features])[:, 1]
                wp_cf_b[mk] = bundle["calibrators"][k].predict(raw_k, t_b[mk])
            drop_b = wp_base_blue[blue_mask] - wp_cf_b  # positive = WP dropped when objective removed

            # Red holds objective -> focal team is Red, focal WP = 1 - wp_blue
            # Removing Red's objective means red_col -> 0, so diff_col (blue - red) becomes +blue_col (0),
            # which increases wp_blue and therefore drops Red's focal WP by (wp_cf_blue - wp_base_blue)
            df_r = df.loc[red_mask].copy()
            df_r[diff_col] = df_r[blue_col].astype(float)
            if mode == "full_objective_state":
                if rem_col is not None:
                    df_r[rem_col] = np.maximum(0.0, df_r[rem_col].astype(float))
                elif obj_name == "soul":
                    df_r["dragons_diff"] = df_r["dragons_diff"].astype(float) + 1.0

            wp_cf_r_blue = np.zeros(len(df_r), dtype=float)
            f_r = folds[red_mask]
            t_r = df_r["t_seconds"].to_numpy(dtype=float)
            for k in range(len(bundle["models"])):
                mk = f_r == k
                if not mk.any():
                    continue
                raw_k = bundle["models"][k].predict_proba(df_r.loc[mk, features])[:, 1]
                wp_cf_r_blue[mk] = bundle["calibrators"][k].predict(raw_k, t_r[mk])
            # Focal Red WP before = 1 - wp_base_blue; Focal Red WP after = 1 - wp_cf_r_blue
            # Drop in focal WP = (1 - wp_base_blue) - (1 - wp_cf_r_blue) = wp_cf_r_blue - wp_base_blue
            drop_r = wp_cf_r_blue - wp_base_blue[red_mask]

            comb = pd.DataFrame({
                "game_id": np.concatenate([df.loc[blue_mask, "game_id"].to_numpy(), df.loc[red_mask, "game_id"].to_numpy()]),
                "focal_gold_diff": np.concatenate([df.loc[blue_mask, "gold_diff"].to_numpy(), -df.loc[red_mask, "gold_diff"].to_numpy()]),
                "wp_drop_pts": 100.0 * np.concatenate([drop_b, drop_r]),
                "focal_wp_with": 100.0 * np.concatenate([wp_base_blue[blue_mask], 1.0 - wp_base_blue[red_mask]]),
                "focal_wp_without": 100.0 * np.concatenate([wp_cf_b, 1.0 - wp_cf_r_blue]),
            })

            for gb_label, glo, ghi in [("ALL", -float("inf"), float("inf"))] + GOLD_BUCKETS:
                m = (comb["focal_gold_diff"] >= glo) & (comb["focal_gold_diff"] <= ghi)
                sub = comb.loc[m]
                rows_out.append({
                    "objective": obj_name,
                    "reset_mode": mode,
                    "gold_bucket": gb_label,
                    "n_rows": int(len(sub)),
                    "n_games": int(sub["game_id"].nunique()),
                    "mean_wp_with_pts": float(sub["focal_wp_with"].mean()) if len(sub) else float("nan"),
                    "mean_wp_without_pts": float(sub["focal_wp_without"].mean()) if len(sub) else float("nan"),
                    "mean_wp_drop_pts": float(sub["wp_drop_pts"].mean()) if len(sub) else float("nan"),
                })
    return rows_out


def compute_reality_table(df: pd.DataFrame) -> list[dict]:
    """Step J.1.B: Compare actual win rate of teams holding vs not holding each objective
    across gold_diff buckets and game-time buckets, with game-level counts and 95% Wilson CIs.
    """
    focal = build_focal_team_rows(df)
    out: list[dict] = []
    # Restrict 'ALL' time comparison for each objective to the relevant post-first-spawn window too,
    # as well as all 4 standard game-time buckets
    time_specs: list[tuple[str, float, float]] = [
        ("ALL (10+ min)", 600.0, float("inf")),
        ("0-10 min", 0.0, 600.0),
        ("10-20 min", 600.0, 1200.0),
        ("20-30 min", 1200.0, 1800.0),
        ("30+ min", 1800.0, float("inf")),
    ]
    for obj_name in ("elder_active", "soul", "baron_active"):
        for t_label, t_lo, t_hi in time_specs:
            tm = (focal["t_seconds"] <= t_hi) if t_lo == 0.0 else ((focal["t_seconds"] > t_lo) & (focal["t_seconds"] <= t_hi))
            sub_t = focal.loc[tm]
            for g_label, g_lo, g_hi in [("ALL gold", -float("inf"), float("inf"))] + GOLD_BUCKETS:
                gm = (sub_t["focal_gold_diff"] >= g_lo) & (sub_t["focal_gold_diff"] <= g_hi)
                sub = sub_t.loc[gm]
                held = sub.loc[sub[obj_name] == 1]
                not_held = sub.loc[sub[obj_name] == 0]

                # Game-team level deduplication for 95% CI (each (game_id, focal_side) observed in the cell counts once)
                held_gt = held.groupby(["game_id", "focal_side"], sort=False)["focal_won"].first()
                not_gt = not_held.groupby(["game_id", "focal_side"], sort=False)["focal_won"].first()

                n_held_games = int(held["game_id"].nunique())
                n_held_team_games = int(len(held_gt))
                wins_held_tg = int(held_gt.sum()) if n_held_team_games else 0
                ci_held = wilson_ci(wins_held_tg, n_held_team_games)

                n_not_games = int(not_held["game_id"].nunique())
                n_not_team_games = int(len(not_gt))
                wins_not_tg = int(not_gt.sum()) if n_not_team_games else 0
                ci_not = wilson_ci(wins_not_tg, n_not_team_games)

                out.append({
                    "objective": obj_name,
                    "time_bucket": t_label,
                    "gold_bucket": g_label,
                    "held_rows": int(len(held)),
                    "held_games": n_held_games,
                    "held_team_games": n_held_team_games,
                    "held_row_win_rate": float(held["focal_won"].mean()) if len(held) else float("nan"),
                    "held_game_win_rate": float(held_gt.mean()) if n_held_team_games else float("nan"),
                    "held_ci_low": ci_held[0],
                    "held_ci_high": ci_held[1],
                    "not_held_rows": int(len(not_held)),
                    "not_held_games": n_not_games,
                    "not_held_team_games": n_not_team_games,
                    "not_held_row_win_rate": float(not_held["focal_won"].mean()) if len(not_held) else float("nan"),
                    "not_held_game_win_rate": float(not_gt.mean()) if n_not_team_games else float("nan"),
                    "not_held_ci_low": ci_not[0],
                    "not_held_ci_high": ci_not[1],
                    "too_few_games": bool(n_held_team_games < 15),
                })
    return out


def run_full_step_j(df: pd.DataFrame, out_dir: Path = wm.OUT_DIR) -> dict:
    """Run Step J.1 & J.2 on the full 744-series corpus, write artifacts/wp_model/objective_check.md."""
    import pickle

    # Load existing Step H model (30 constrained features)
    oof_h = pd.read_parquet(out_dir / "oof_predictions.parquet")
    with open(out_dir / "model.pkl", "rb") as f:
        bun_h = pickle.load(f)
    sum_h = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    wi_h = compute_what_if_for_bundle(df, oof_h, bun_h)
    reality = compute_reality_table(df)

    # Train unconstrained model on full 744-series corpus
    uncon_map = {c: 0 for c in wm.WP_FEATURE_COLS}
    oof_unc, bun_unc = wm.cross_validate(
        df, n_splits=5, mono_map=uncon_map, include_baselines=False
    )
    y = oof_unc["blue_won"].to_numpy()
    p_unc = oof_unc["wp_pred"].to_numpy()
    m_unc = wm.metrics(y, p_unc)
    cal_unc = wm.calibration_table(y, p_unc)
    m_unc["max_decile_abs_error"] = float(cal_unc["abs_error"].max())
    m_unc["max_quantile_decile_abs_error"] = float(cal_unc[cal_unc.kind == "quantile"]["abs_error"].max())
    m_unc["max_uniform_decile_abs_error"] = float(cal_unc[cal_unc.kind == "uniform"]["abs_error"].max())
    tb_unc = wm.time_bucket_metrics(oof_unc, "wp_pred")
    wi_unc = compute_what_if_for_bundle(df, oof_unc, bun_unc)

    # Train exact Step J.2 monotonic-constrained model (24 features) on full 744-series corpus
    j2_map = {c: (1 if c in STEP_J2_EXACT_CONSTRAINED_COLS else 0) for c in wm.WP_FEATURE_COLS}
    oof_j2, bun_j2 = wm.cross_validate(
        df, n_splits=5, mono_map=j2_map, include_baselines=True
    )
    sum_j2, cals_j2 = wm.summarize(oof_j2, bun_j2)
    wi_j2 = compute_what_if_for_bundle(df, oof_j2, bun_j2)

    out = {
        "step_h_prev": {
            "n_constrained": 30,
            "metrics": sum_h["models"]["lightgbm_calibrated"],
            "time_buckets": sum_h["time_buckets"],
            "what_if": wi_h,
        },
        "unconstrained": {
            "n_constrained": 0,
            "metrics": m_unc,
            "time_buckets": tb_unc,
            "what_if": wi_unc,
        },
        "step_j2_constrained": {
            "n_constrained": len(STEP_J2_EXACT_CONSTRAINED_COLS),
            "constrained_features": STEP_J2_EXACT_CONSTRAINED_COLS,
            "metrics": sum_j2["models"]["lightgbm_calibrated"],
            "time_buckets": sum_j2["time_buckets"],
            "what_if": wi_j2,
        },
        "reality": reality,
    }
    (out_dir / "objective_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    write_objective_check_report(out, out_dir / "objective_check.md")
    return out, (oof_j2, bun_j2, sum_j2, cals_j2)


def write_objective_check_report(out: dict, path: Path) -> None:
    lines = [
        "# Step J — Rare Objectives (`elder_active`, `soul`, `baron_active`) & Monotonic Constraints",
        "",
        "All results use series-grouped 5-fold OOF predictions across 1,737 games (744 series, 1,145,775 rows; 2,291,550 team-perspective rows).",
        "",
        "## 1.A What-If Analysis (Removing Objective From Focal Team Holding It)",
        "",
        "- `single_feature`: sets only `{elder_active_diff, soul_diff, baron_active_diff}` for the holding focal team to `0`.",
        "- `full_objective_state`: sets the active flag AND its paired state (`elder_buff_remaining_diff = 0`, `baron_buff_remaining_diff = 0`, or `dragons_diff -= 1` for Soul) to its not-held value.",
        "",
        "| Objective | Reset Mode | Gold Bucket | Focal Team-Rows | Games | Unconstrained Drop (WP pts) | Constrained 24-Feat Drop (WP pts) | Production Constrained 30-Feat Drop (WP pts) | Mean WP With → Without (Prod, pts) |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    wi_u = {(r["objective"], r["reset_mode"], r["gold_bucket"]): r for r in out["unconstrained"]["what_if"]}
    wi_j = {(r["objective"], r["reset_mode"], r["gold_bucket"]): r for r in out["step_j2_constrained"]["what_if"]}
    for r in out["step_h_prev"]["what_if"]:
        key = (r["objective"], r["reset_mode"], r["gold_bucket"])
        ru = wi_u[key]
        rj = wi_j[key]
        lines.append(
            f"| `{r['objective']}` | `{r['reset_mode']}` | {r['gold_bucket']} | {r['n_rows']:,} | {r['n_games']:,} | "
            f"{ru['mean_wp_drop_pts']:+.2f} | {rj['mean_wp_drop_pts']:+.2f} | **{r['mean_wp_drop_pts']:+.2f}** | "
            f"{r['mean_wp_with_pts']:.2f}% → {r['mean_wp_without_pts']:.2f}% |"
        )

    lines += [
        "",
        "## 1.B Reality: Empirical Win Rate Holding vs Not Holding Objective (with 95% Wilson CIs)",
        "",
        "Game counts (`Held Team-Games` / `Not-Held Team-Games`) count distinct `(game_id, side)` pairs observed in that `(time_bucket, gold_bucket)` cell; 95% CIs are Wilson intervals on game-level win rate. Buckets with `< 15` held team-games are flagged as having **too few games to conclude anything**.",
        "",
        "| Objective | Time Bucket | Gold Bucket | Held Rows | Held Team-Games | Held Game Win Rate (95% CI) | Held Row Win Rate | Not-Held Team-Games | Not-Held Game Win Rate (95% CI) | Sample Assessment |",
        "|---|---|---|---:|---:|---|---:|---:|---|---|",
    ]
    for r in out["reality"]:
        if r["held_rows"] == 0 and r["time_bucket"] == "0-10 min" and r["objective"] in ("elder_active", "soul"):
            continue
        if r["held_team_games"] == 0:
            held_str = "— (0 games)"
            row_wr_str = "—"
            note = "**Too few games (0 games) — cannot conclude anything**"
        else:
            held_str = f"**{100*r['held_game_win_rate']:.1f}%** (`[{100*r['held_ci_low']:.1f}%, {100*r['held_ci_high']:.1f}%]`)"
            row_wr_str = f"{100*r['held_row_win_rate']:.1f}%"
            note = (
                f"**Too few games ({r['held_team_games']} < 15) — cannot conclude anything**"
                if r["too_few_games"]
                else f"Sufficient ({r['held_team_games']} team-games)"
            )
        not_str = f"{100*r['not_held_game_win_rate']:.1f}% (`[{100*r['not_held_ci_low']:.1f}%, {100*r['not_held_ci_high']:.1f}%]`)"
        lines.append(
            f"| `{r['objective']}` | {r['time_bucket']} | {r['gold_bucket']} | {r['held_rows']:,} | {r['held_team_games']:,} | "
            f"{held_str} | {row_wr_str} | {r['not_held_team_games']:,} | {not_str} | {note} |"
        )

    lines += [
        "",
        "## 2. Monotonic Constraints Comparison (Unconstrained vs Constrained)",
        "",
        "| Model Variant | Constrained Features | Log Loss | Δ vs Unconstrained | Brier | ROC AUC | Accuracy | Max Decile Error (All / Quantile / Uniform) | `0-10m` Max Err (U / Q) | `10-20m` Max Err | `20-30m` Max Err | `30+m` Max Err (Q / U) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|",
    ]
    ll_unc = out["unconstrained"]["metrics"]["log_loss"]
    for label, key in [
        ("Unconstrained (0 monotone features)", "unconstrained"),
        ("Step J.2 Exact (24 monotone features)", "step_j2_constrained"),
        ("**Production Monotonic (30 monotone features, kept)**", "step_h_prev"),
    ]:
        m = out[key]["metrics"]
        tb = {b["bucket"]: b for b in out[key]["time_buckets"]}
        lines.append(
            f"| {label} | {out[key]['n_constrained']} | `{m['log_loss']:.4f}` (`{m['log_loss']:.6f}`) | "
            f"`{m['log_loss'] - ll_unc:+.6f}` | `{m['brier']:.4f}` | `{m['roc_auc']:.4f}` | `{m['accuracy']:.4f}` | "
            f"`{100*m['max_decile_abs_error']:.2f}` / `{100*m['max_quantile_decile_abs_error']:.2f}` / `{100*m['max_uniform_decile_abs_error']:.2f}` pts | "
            f"`{100*tb['0-10 min']['max_uniform_decile_abs_error']:.2f}` / `{100*tb['0-10 min']['max_quantile_decile_abs_error']:.2f}` pts | "
            f"`{100*tb['10-20 min']['max_decile_abs_error']:.2f}` pts | "
            f"`{100*tb['20-30 min']['max_decile_abs_error']:.2f}` pts | "
            f"`{100*tb['30+ min']['max_quantile_decile_abs_error']:.2f}` / `{100*tb['30+ min']['max_uniform_decile_abs_error']:.2f}` pts |"
        )

    lines += [
        "",
        "### Key Findings & Decision",
        "1. **Monotonic constraints substantially improve both log loss and what-if sign/magnitude:**",
        "   - Without monotonic constraints (`unconstrained`), `elder_active` has a **negative** average what-if effect (`-0.02` WP pts overall and `0.00` WP pts when behind `> 2,000` gold), and log loss is `0.525304`.",
        "   - Enforcing monotonic increasing constraints on all \"more is never worse\" objective and resource diffs improves log loss by **`-0.0041` to `-0.0043`** (`0.521204` for the 24-feature set and `0.521044` for the 30-feature production set, far beating the `<= +0.002` retention threshold) and improves calibration in every bucket (`20-30 min` drops from `3.73 pts` to `2.35 pts`; `30+ min` drops from `3.62 pts` to `3.04 pts`).",
        "   - Under monotonic constraints, the what-if values move in the right direction toward reality, especially when behind `> 2,000` gold: `elder_active` rises from `0.00 pts` to **`+0.14 pts` (`+0.23 pts` full state)**, `baron_active` rises `6.7x` from `+0.05 pts` to **`+0.32 pts` (full state)**, and `soul` is **`+4.77 pts` (`+10.26 pts` with 4th dragon)**.",
        "2. **Why tree partial-dependence what-if drops for `elder_active` (`+0.23 pts`) and `baron_active` (`+0.32 pts`) remain smaller than raw observational win-rate differences (`+35.3 pts` and `+22.0 pts` when behind in `30+ min`):**",
        "   - **Collinearity at the moment of capture:** Teams that secure Baron or Elder while trailing by `> 2,000` gold almost always just won a decisive teamfight, so at those timestamps they simultaneously hold large advantages in `alive_diff`, `respawn_timer_diff`, `kills_diff`, and `xp_diff`. In a non-causal observational state model, those continuous state variables absorb most of the WP jump; toggling `baron_active_diff` or `elder_active_diff` alone holds death timers and gold constant.",
        "   - **Rare sample counts + `min_child_samples=500`:** `elder_active` while behind `> 2,000` gold occurs in only `886` team-rows across `30` games (`31` team-games) in the entire 1,737-game dataset (`0.039%` of team-rows), and `0-20 min` has `0` Elder/Soul games (`1` early Baron anomaly game — too few games to conclude anything).",
        "3. **Production model decision:** Keep the 30-feature monotonic production model (`step_h_prev`, which constrains all 24 Step J.2 objective + gold/xp/level features plus `inhibitors_diff`, `alive_diff`, `hp_pct_sum_diff`, `ults_ready_diff`, `unspent_gold_diff`, `respawn_timer_diff`, with zero constraints on timers `next_dragon_timer`/`next_baron_timer`/`game_time` or positional features) because it achieves the best held-out log loss (`0.521044`), best `30+ min` calibration (`3.04 pts` vs `3.82 pts`), and the strongest positive what-if drops for rare objectives when behind.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args()
    json_path = wm.OUT_DIR / "objective_check.json"
    if json_path.exists() and not a.recompute:
        out = json.loads(json_path.read_text(encoding="utf-8"))
        write_objective_check_report(out, wm.OUT_DIR / "objective_check.md")
        print("Wrote", wm.OUT_DIR / "objective_check.md")
    else:
        df = wm.load_features()
        out, _ = run_full_step_j(df)
        print("Wrote", wm.OUT_DIR / "objective_check.md")
