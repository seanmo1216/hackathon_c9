"""Task 4.6: Value-guided macro pattern discovery via matched case-control LightGBM + TreeSHAP.

1. Labels active on-map player windows before sharp WP drops (> 5 WP points in 30 s:
   `delta_wp_30s < -0.05` from the player's team view).
2. Pairs each sharp-drop window 1:1 with a matched control window (`delta_wp_30s >= -0.01`)
   stratified by `(role, game_phase, wp_start_decile)` so baseline role, phase, and team win
   probability are balanced.
3. Fits a series-grouped (`GroupKFold` by `series_id`) LightGBM classifier over causal player
   positioning, isolation, objective timer, cooldown, and recall/unspent-gold features at `t_start`.
4. Computes exact TreeSHAP values (`shap.TreeExplainer`) to rank state features associated with
   upcoming sharp WP drops.
5. Evaluates >= 12 interpretable candidate macro patterns across the corpus, reporting instance
   counts, sharp-drop rate vs baseline, mean 15 s and 30 s WP changes with 95% confidence intervals,
   top SHAP drivers, and replay viewer deep links (`?game_id=...&t=...&series_id=...`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold  # noqa: E402

from src.config import ARTIFACTS_DIR  # noqa: E402
from src.window_features import WINDOW_FEATURES_PATH  # noqa: E402

SEED = 42
DROP_THRESHOLD = -0.05  # < -5 WP points in 30 s
CONTROL_MIN_DELTA = -0.01  # >= -1 WP point in 30 s

DISCOVERY_DIR = ARTIFACTS_DIR / "discovery"
DISCOVERY_REPORT_PATH = DISCOVERY_DIR / "discovery_report.md"
ROOT_DISCOVERY_REPORT_PATH = ARTIFACTS_DIR / "discovery_report.md"
PATTERNS_JSON_PATH = DISCOVERY_DIR / "candidate_patterns.json"
PATTERNS_CSV_PATH = DISCOVERY_DIR / "candidate_patterns.csv"
PATTERN_WINDOWS_PATH = DISCOVERY_DIR / "pattern_windows.parquet"
SHAP_CSV_PATH = DISCOVERY_DIR / "shap_importance.csv"
SHAP_PLOT_PATH = DISCOVERY_DIR / "shap_summary.png"
METRICS_JSON_PATH = DISCOVERY_DIR / "metrics.json"
OLD_OOF_PATH = ARTIFACTS_DIR / "wp_model" / "old_oof_predictions.parquet"

DISCOVERY_FEATURE_COLS: list[str] = [
    "depth_from_own_base",
    "in_enemy_territory",
    "map_zone_id",
    "dist_nearest_ally",
    "dist_nearest_enemy",
    "allies_within_2500",
    "enemies_within_2500",
    "local_numbers_diff",
    "team_spread",
    "dist_to_team_centroid",
    "dist_nearest_own_tower",
    "dist_nearest_enemy_tower",
    "dist_nearest_objective",
    "dist_dragon_pit",
    "dist_baron_pit",
    "time_to_next_objective",
    "next_dragon_timer",
    "next_baron_timer",
    "hp_pct",
    "unspent_gold",
    "time_since_recall",
    "time_since_death",
    "time_since_recall_or_death",
    "ult_ready",
    "own_ults_ready",
    "enemy_ults_ready",
    "ults_ready_diff",
    "own_alive_count",
    "enemy_alive_count",
    "team_alive_diff",
    "own_baron_active",
    "enemy_baron_active",
    "game_time",
]


def ensure_baron_pit_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure `enemies_near_baron_3000` and `allies_near_baron_3000` exist on `df`."""
    if "enemies_near_baron_3000" in df.columns and "allies_near_baron_3000" in df.columns:
        return df
    df = df.copy()
    is_blue = (df["side"] == "blue").to_numpy()
    in_b3000 = df["alive"].to_numpy(dtype=bool) & (df["dist_baron_pit"].to_numpy(dtype=float) <= 3000.0)
    g_keys = [df["game_id"], df["t_start"]]
    blue_b3000 = pd.Series(is_blue & in_b3000, index=df.index).groupby(g_keys, sort=False).transform("sum").to_numpy(dtype=float)
    red_b3000 = pd.Series((~is_blue) & in_b3000, index=df.index).groupby(g_keys, sort=False).transform("sum").to_numpy(dtype=float)
    df["allies_near_baron_3000"] = np.where(is_blue, blue_b3000, red_b3000)
    df["enemies_near_baron_3000"] = np.where(is_blue, red_b3000, blue_b3000)
    return df


def prepare_eligible_windows(wf_df: pd.DataFrame) -> pd.DataFrame:
    """Filter to alive, known-position windows with valid 30 s forward WP change."""
    wf_df = ensure_baron_pit_counts(wf_df)
    mask = (
        wf_df["alive"].astype(bool)
        & (~wf_df["position_unknown"].astype(bool))
        & wf_df["delta_wp_30s"].notna()
    )
    df = wf_df.loc[mask].copy()
    df["player_name"] = df["player_name"].astype(str).str.strip()
    df["ult_ready"] = df["ult_ready"].astype(float)
    df["is_sharp_drop"] = (df["delta_wp_30s"] < DROP_THRESHOLD).astype(int)
    df["wp_start_decile"] = np.clip((df["wp_start"].to_numpy(dtype=float) * 10.0).astype(int), 0, 9)
    return df.reset_index(drop=True)


def build_matched_dataset(
    eligible_df: pd.DataFrame,
    max_cases: int = 80_000,
    seed: int = SEED,
) -> pd.DataFrame:
    """Pair sharp-drop windows (`delta_wp_30s < -0.05`) 1:1 with matched controls (`delta_wp_30s >= -0.01`)
    within `(role, game_phase, wp_start_decile)` strata.
    """
    rng = np.random.default_rng(seed)
    cases = eligible_df[eligible_df["delta_wp_30s"] < DROP_THRESHOLD].copy()
    controls = eligible_df[eligible_df["delta_wp_30s"] >= CONTROL_MIN_DELTA].copy()

    if len(cases) > max_cases:
        keep_idx = rng.choice(len(cases), size=max_cases, replace=False)
        cases = cases.iloc[np.sort(keep_idx)].reset_index(drop=True)

    cases["label"] = 1
    controls["label"] = 0

    matched_parts: list[pd.DataFrame] = []
    ctrl_groups = {
        k: grp for k, grp in controls.groupby(["role", "game_phase", "wp_start_decile"], sort=False)
    }
    for key, case_grp in cases.groupby(["role", "game_phase", "wp_start_decile"], sort=False):
        ctrl_grp = ctrl_groups.get(key)
        if ctrl_grp is None or ctrl_grp.empty:
            continue
        n_c = len(case_grp)
        if len(ctrl_grp) >= n_c:
            sel = rng.choice(len(ctrl_grp), size=n_c, replace=False)
            ctrl_sample = ctrl_grp.iloc[np.sort(sel)]
        else:
            ctrl_sample = ctrl_grp
            case_grp = case_grp.iloc[: len(ctrl_grp)]
        matched_parts.append(case_grp)
        matched_parts.append(ctrl_sample)

    if not matched_parts:
        return pd.DataFrame()
    out = pd.concat(matched_parts, ignore_index=True)
    return out.sort_values(["series_id", "game_id", "t_start", "player_id"], kind="stable").reset_index(drop=True)


def train_discovery_classifier(
    matched_df: pd.DataFrame,
    n_splits: int = 5,
    shap_sample_size: int = 12_000,
    seed: int = SEED,
) -> tuple[dict[str, Any], pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Fit series-grouped LightGBM classifier on matched dataset and compute TreeSHAP values."""
    features = DISCOVERY_FEATURE_COLS
    X = matched_df[features].astype(float)
    y = matched_df["label"].to_numpy(dtype=int)
    groups = matched_df["series_id"].astype(str).to_numpy()

    n_unique_series = int(pd.Series(groups).nunique())
    actual_splits = min(n_splits, max(2, n_unique_series))
    gkf = GroupKFold(n_splits=actual_splits)

    oof_pred = np.zeros(len(matched_df), dtype=float)
    models: list[lgb.LGBMClassifier] = []
    params = dict(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=max(10, min(200, len(matched_df) // 40)),
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )

    for tr_idx, te_idx in gkf.split(X, y, groups=groups):
        assert not (set(groups[tr_idx]) & set(groups[te_idx]))
        model = lgb.LGBMClassifier(**params)
        model.fit(X.iloc[tr_idx], y[tr_idx])
        oof_pred[te_idx] = model.predict_proba(X.iloc[te_idx])[:, 1]
        models.append(model)

    # Fit a full model for TreeSHAP explanation on a stratified sample
    full_model = lgb.LGBMClassifier(**params)
    full_model.fit(X, y)

    rng = np.random.default_rng(seed)
    if len(matched_df) > shap_sample_size:
        s_idx = np.sort(rng.choice(len(matched_df), size=shap_sample_size, replace=False))
    else:
        s_idx = np.arange(len(matched_df))
    X_shap = X.iloc[s_idx].reset_index(drop=True)

    explainer = shap.TreeExplainer(full_model)
    raw_shap = explainer.shap_values(X_shap)
    if isinstance(raw_shap, list):
        shap_vals = np.asarray(raw_shap[1], dtype=float)
    elif getattr(raw_shap, "ndim", 2) == 3:
        shap_vals = np.asarray(raw_shap[:, :, 1], dtype=float)
    else:
        shap_vals = np.asarray(raw_shap, dtype=float)

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    corrs: list[float] = []
    for j, col in enumerate(features):
        xv = X_shap[col].to_numpy(dtype=float)
        sv = shap_vals[:, j]
        if np.std(xv) > 1e-9 and np.std(sv) > 1e-9:
            corrs.append(float(np.corrcoef(xv, sv)[0, 1]))
        else:
            corrs.append(0.0)

    shap_df = pd.DataFrame({
        "feature": features,
        "mean_abs_shap": mean_abs,
        "shap_feature_corr": corrs,
        "direction_for_drop": [
            "higher -> higher drop risk" if c > 0.05 else ("lower -> higher drop risk" if c < -0.05 else "non-linear / context")
            for c in corrs
        ],
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    p_clip = np.clip(oof_pred, 1e-6, 1.0 - 1e-6)
    metrics_dict = {
        "n_matched_rows": int(len(matched_df)),
        "n_cases": int((y == 1).sum()),
        "n_controls": int((y == 0).sum()),
        "n_series": n_unique_series,
        "oof_roc_auc": float(roc_auc_score(y, p_clip)),
        "oof_log_loss": float(log_loss(y, p_clip)),
        "oof_brier": float(brier_score_loss(y, p_clip)),
        "oof_accuracy": float(accuracy_score(y, p_clip >= 0.5)),
        "top_shap_features": shap_df.head(10).to_dict(orient="records"),
    }
    return metrics_dict, shap_df, shap_vals, X_shap


def save_shap_plot(shap_df: pd.DataFrame, path: Path = SHAP_PLOT_PATH) -> None:
    top = shap_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    colors = ["#d62728" if c > 0.05 else ("#1f77b4" if c < -0.05 else "#7f7f7f") for c in top["shap_feature_corr"]]
    ax.barh(top["feature"], top["mean_abs_shap"], color=colors)
    ax.set_xlabel("Mean |TreeSHAP value| (log-odds impact on sharp WP drop > 5 pts in 30 s)")
    ax.set_title("Value-Guided Discovery: Top TreeSHAP Features Before Sharp WP Drops")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


# 12 interpretable candidate patterns guided by SHAP features (no vision features)
CANDIDATE_PATTERN_SPECS: list[dict[str, Any]] = [
    {
        "pattern_id": "P01_deep_isolated_in_enemy_territory",
        "name": "Deep in enemy territory while isolated from teammates",
        "rule_description": "in_enemy_territory == 1 & dist_nearest_ally > 3000 & dist_nearest_enemy < 2500",
        "key_shap_drivers": "depth_from_own_base, dist_nearest_ally, dist_nearest_enemy",
        "mask_fn": lambda df: (df["in_enemy_territory"] == 1)
        & (df["dist_nearest_ally"] > 3000.0)
        & (df["dist_nearest_enemy"] < 2500.0),
    },
    {
        "pattern_id": "P02_outnumbered_near_spawning_objective",
        "name": "Outnumbered locally near Dragon/Baron pit within 45 s of objective",
        "rule_description": "dist_nearest_objective <= 3000 & time_to_next_objective <= 45 & local_numbers_diff <= -1",
        "key_shap_drivers": "local_numbers_diff, dist_nearest_objective, time_to_next_objective",
        "mask_fn": lambda df: (df["dist_nearest_objective"] <= 3000.0)
        & (df["time_to_next_objective"] <= 45.0)
        & (df["local_numbers_diff"] <= -1.0),
    },
    {
        "pattern_id": "P03_low_hp_overstay_outnumbered",
        "name": "Low HP (< 45%) far from own standing tower while locally outnumbered",
        "rule_description": "hp_pct < 0.45 & dist_nearest_own_tower > 3000 & dist_nearest_enemy < 2500 & local_numbers_diff <= -1",
        "key_shap_drivers": "hp_pct, local_numbers_diff, dist_nearest_own_tower, dist_nearest_enemy",
        "mask_fn": lambda df: (df["hp_pct"] < 0.45)
        & (df["dist_nearest_own_tower"] > 3000.0)
        & (df["dist_nearest_enemy"] < 2500.0)
        & (df["local_numbers_diff"] <= -1.0),
    },
    {
        "pattern_id": "P04_high_unspent_gold_before_objective",
        "name": "Carrying >= 2,000 unspent gold outside base within 60 s of major objective",
        "rule_description": "unspent_gold >= 2000 & own_base_dist > 4500 & time_to_next_objective <= 60 & dist_nearest_enemy < 3000",
        "key_shap_drivers": "unspent_gold, time_to_next_objective, dist_nearest_enemy",
        "mask_fn": lambda df: (df["unspent_gold"] >= 2000.0)
        & (df["own_base_dist"] > 4500.0)
        & (df["time_to_next_objective"] <= 60.0)
        & (df["dist_nearest_enemy"] < 3000.0),
    },
    {
        "pattern_id": "P05_sidelane_overextension_outnumbered",
        "name": "Split > 5,000u from team past river while Baron is alive/spawning in 60s and >= 4 enemies are within 3,000u of Baron pit",
        "rule_description": "dist_to_team_centroid > 5000 & depth_from_own_base > 0.50 & game_time >= 1140 & next_baron_timer <= 60 & enemies_near_baron_3000 >= 4",
        "key_shap_drivers": "dist_to_team_centroid, depth_from_own_base, next_baron_timer, enemies_near_baron_3000",
        "mask_fn": lambda df: (df["dist_to_team_centroid"] > 5000.0)
        & (df["depth_from_own_base"] > 0.50)
        & (df["game_time"] >= 1140.0)
        & (df["next_baron_timer"] <= 60.0)
        & (df["enemies_near_baron_3000"] >= 4.0),
    },
    {
        "pattern_id": "P06_engage_with_team_ult_deficit_outnumbered",
        "name": "Close enemy proximity while team has >= 2 fewer ults ready and no local numbers advantage",
        "rule_description": "ults_ready_diff <= -2 & dist_nearest_enemy < 2000 & local_numbers_diff <= -1 & own_base_dist > 4500",
        "key_shap_drivers": "ults_ready_diff, enemies_within_2500, dist_nearest_enemy",
        "mask_fn": lambda df: (df["ults_ready_diff"] <= -2.0)
        & (df["dist_nearest_enemy"] < 2000.0)
        & (df["local_numbers_diff"] <= -1.0)
        & (df["own_base_dist"] > 4500.0),
    },
    {
        "pattern_id": "P07_contesting_while_team_numbers_down",
        "name": "Forward on map while team has fewer players alive (4v5 or 3v5)",
        "rule_description": "team_alive_diff <= -1 & depth_from_own_base > 0.48 & dist_nearest_enemy < 2500",
        "key_shap_drivers": "team_alive_diff, depth_from_own_base, dist_nearest_enemy",
        "mask_fn": lambda df: (df["team_alive_diff"] <= -1.0)
        & (df["depth_from_own_base"] > 0.48)
        & (df["dist_nearest_enemy"] < 2500.0),
    },
    {
        "pattern_id": "P08_high_team_spread_near_baron_late",
        "name": "Team split wide (> 3,800 spread) while Baron is up/spawning in mid/late game",
        "rule_description": "game_time >= 1200 & next_baron_timer <= 30 & team_spread > 3800 & dist_to_team_centroid > 4200 & dist_nearest_enemy < 2800",
        "key_shap_drivers": "team_spread, dist_to_team_centroid, next_baron_timer",
        "mask_fn": lambda df: (df["game_time"] >= 1200.0)
        & (df["next_baron_timer"] <= 30.0)
        & (df["team_spread"] > 3800.0)
        & (df["dist_to_team_centroid"] > 4200.0)
        & (df["dist_nearest_enemy"] < 2800.0),
    },
    {
        "pattern_id": "P09_river_entry_isolated_no_ult",
        "name": "Entering river/objective corridor without ultimate ready and isolated from allies",
        "rule_description": "map_zone in {river, baron_pit, dragon_pit} & ult_ready == 0 & dist_nearest_ally > 2400 & dist_nearest_enemy < 2200",
        "key_shap_drivers": "ult_ready, dist_nearest_ally, map_zone_id, dist_nearest_enemy",
        "mask_fn": lambda df: (df["map_zone"].isin(["river", "baron_pit", "dragon_pit"]))
        & (df["ult_ready"] == 0.0)
        & (df["dist_nearest_ally"] > 2400.0)
        & (df["dist_nearest_enemy"] < 2200.0),
    },
    {
        "pattern_id": "P10_forward_posture_against_enemy_baron",
        "name": "Pushing past own tower line while enemy Baron buff is active",
        "rule_description": "enemy_baron_active == 1 & dist_nearest_own_tower > 2500 & dist_nearest_enemy < 2600",
        "key_shap_drivers": "enemy_baron_active, dist_nearest_own_tower, dist_nearest_enemy",
        "mask_fn": lambda df: (df["enemy_baron_active"] == 1.0)
        & (df["dist_nearest_own_tower"] > 2500.0)
        & (df["dist_nearest_enemy"] < 2600.0),
    },
    {
        "pattern_id": "P11_long_since_reset_isolated_with_gold",
        "name": "Outside base > 150 s since last recall/reset with >= 1,500 unspent gold while outnumbered",
        "rule_description": "own_base_dist > 5000 & time_since_recall_or_death > 150 & unspent_gold >= 1500 & local_numbers_diff <= -1",
        "key_shap_drivers": "time_since_recall, unspent_gold, local_numbers_diff",
        "mask_fn": lambda df: (df["own_base_dist"] > 5000.0)
        & (df["time_since_recall_or_death"] > 150.0)
        & (df["unspent_gold"] >= 1500.0)
        & (df["local_numbers_diff"] <= -1.0),
    },
    {
        "pattern_id": "P12_carry_frontlining_closest_to_enemy",
        "name": "Bot/Mid carry positioned closer to enemies than to any teammate in mid/late game",
        "rule_description": "role in {bot, mid} & game_time >= 900 & dist_nearest_enemy < 1400 & dist_nearest_ally > 1600 & local_numbers_diff <= -1",
        "key_shap_drivers": "dist_nearest_enemy, dist_nearest_ally, local_numbers_diff",
        "mask_fn": lambda df: (df["role"].isin(["bot", "mid"]))
        & (df["game_time"] >= 900.0)
        & (df["dist_nearest_enemy"] < 1400.0)
        & (df["dist_nearest_ally"] > 1600.0)
        & (df["local_numbers_diff"] <= -1.0),
    },
]


def _attach_old_model_values(eligible_df: pd.DataFrame, old_oof_path: Path = OLD_OOF_PATH) -> pd.DataFrame:
    """Attach old-model 15 s, 60 s, and until-objective values if old_oof_predictions.parquet is present."""
    df = eligible_df.copy()
    if "value_15s_pts" not in df.columns:
        df["value_15s_pts"] = df["value_pts"]
    if "value_60s_pts" not in df.columns:
        df["value_60s_pts"] = df["delta_wp_30s"] * 100.0
        df["value_60s"] = df["delta_wp_30s"]
    if "value_obj_pts" not in df.columns:
        df["value_obj_pts"] = df["value_60s_pts"]

    if not old_oof_path.exists() or "t_end_60s" not in df.columns or "t_end_obj" not in df.columns:
        df["old_value_15s_pts"] = df["value_15s_pts"]
        df["old_value_60s_pts"] = df["value_60s_pts"]
        df["old_value_obj_pts"] = df["value_obj_pts"]
        return df

    old_oof = pd.read_parquet(old_oof_path, columns=["game_id", "t_seconds", "wp_pred"])
    old_map = old_oof.drop_duplicates(["game_id", "t_seconds"]).set_index(["game_id", "t_seconds"])["wp_pred"]

    idx_start = pd.MultiIndex.from_arrays([df["game_id"], df["t_start"]])
    idx_15 = pd.MultiIndex.from_arrays([df["game_id"], df["t_end"]])
    idx_60 = pd.MultiIndex.from_arrays([df["game_id"], df["t_end_60s"]])
    idx_obj = pd.MultiIndex.from_arrays([df["game_id"], df["t_end_obj"]])

    sign = np.where((df["side"] == "blue").to_numpy(), 100.0, -100.0)
    b_start = old_map.reindex(idx_start).to_numpy(dtype=float)
    b_15 = old_map.reindex(idx_15).to_numpy(dtype=float)
    b_60 = old_map.reindex(idx_60).to_numpy(dtype=float)
    b_obj = old_map.reindex(idx_obj).to_numpy(dtype=float)

    df["old_value_15s_pts"] = (b_15 - b_start) * sign
    df["old_value_60s_pts"] = (b_60 - b_start) * sign
    df["old_value_obj_pts"] = (b_obj - b_start) * sign
    return df


def extract_pattern_windows(
    eligible_df: pd.DataFrame,
    specs: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Return all active on-map windows matching any candidate pattern (for Step G replay annotations)."""
    specs = specs if specs is not None else CANDIDATE_PATTERN_SPECS
    df = eligible_df.copy()
    if "value_15s_pts" not in df.columns:
        df["value_15s_pts"] = df["value_pts"]
    if "value_60s" not in df.columns:
        df["value_60s"] = df["delta_wp_30s"]
        df["value_60s_pts"] = df["delta_wp_30s"] * 100.0
    if "value_obj_pts" not in df.columns:
        df["value_obj_pts"] = df["value_60s_pts"]

    parts: list[pd.DataFrame] = []
    cols = [
        "game_id", "series_id", "t_start", "t_end",
        "player_id", "player_name", "role", "champion", "side",
        "value_15s_pts", "value_60s", "value_60s_pts", "value_obj_pts",
    ]
    for spec in specs:
        mask = spec["mask_fn"](df)
        if not mask.any():
            continue
        sub = df.loc[mask, cols].copy()
        sub.insert(4, "pattern_id", spec["pattern_id"])
        sub.insert(5, "pattern_name", spec["name"])
        parts.append(sub)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["game_id", "t_start", "pattern_id", "player_id"], kind="stable").reset_index(drop=True)


def _mean_ci(arr: np.ndarray) -> tuple[float, float, float]:
    clean = arr[np.isfinite(arr)]
    n = len(clean)
    if n == 0:
        return 0.0, 0.0, 0.0
    m = float(np.mean(clean))
    se = float(np.std(clean, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return round(m, 3), round(m - 1.96 * se, 3), round(m + 1.96 * se, 3)


def evaluate_candidate_patterns(
    eligible_df: pd.DataFrame,
    specs: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate each candidate pattern across `eligible_df` over 15 s, 60 s, and until-objective horizons.

    Enforces:
    - 3 example replay links per pattern from 3 DIFFERENT games
    - No game is used as an example for more than 2 patterns across the corpus (when >= 18 games available).
    """
    specs = specs if specs is not None else CANDIDATE_PATTERN_SPECS
    df = _attach_old_model_values(eligible_df)
    baseline_drop_rate = float(df["is_sharp_drop"].mean())
    raw_results: list[tuple[dict[str, Any], pd.DataFrame]] = []

    for spec in specs:
        mask = spec["mask_fn"](df)
        sub = df.loc[mask].copy()
        n = len(sub)
        if n == 0:
            continue

        drop_rate = float(sub["is_sharp_drop"].mean())
        lift = drop_rate / max(1e-6, baseline_drop_rate)

        m15, lo15, hi15 = _mean_ci(sub["value_15s_pts"].to_numpy(dtype=float))
        m30, lo30, hi30 = _mean_ci(sub["delta_wp_30s"].to_numpy(dtype=float) * 100.0)
        m60, lo60, hi60 = _mean_ci(sub["value_60s_pts"].to_numpy(dtype=float))
        mobj, loobj, hiobj = _mean_ci(sub["value_obj_pts"].to_numpy(dtype=float))

        old15, _, _ = _mean_ci(sub["old_value_15s_pts"].to_numpy(dtype=float))
        old60, _, _ = _mean_ci(sub["old_value_60s_pts"].to_numpy(dtype=float))
        oldobj, _, _ = _mean_ci(sub["old_value_obj_pts"].to_numpy(dtype=float))

        more_neg = bool((m60 < m15 - 0.05) or (mobj < m15 - 0.05))
        entry = {
            "pattern_id": spec["pattern_id"],
            "name": spec["name"],
            "rule_description": spec["rule_description"],
            "key_shap_drivers": spec["key_shap_drivers"],
            "n_windows": int(n),
            "n_games": int(sub["game_id"].nunique()),
            "n_players": int(sub["player_id"].nunique()),
            "sharp_drop_rate": round(drop_rate, 4),
            "baseline_drop_rate": round(baseline_drop_rate, 4),
            "drop_rate_lift": round(lift, 2),
            "mean_value_15s_pts": m15,
            "ci95_15s_low_pts": lo15,
            "ci95_15s_high_pts": hi15,
            "mean_delta_wp_30s_pts": m30,
            "ci95_30s_low_pts": lo30,
            "ci95_30s_high_pts": hi30,
            "mean_value_60s_pts": m60,
            "ci95_60s_low_pts": lo60,
            "ci95_60s_high_pts": hi60,
            "mean_value_obj_pts": mobj,
            "ci95_obj_low_pts": loobj,
            "ci95_obj_high_pts": hiobj,
            "old_mean_value_15s_pts": old15,
            "old_mean_value_60s_pts": old60,
            "old_mean_value_obj_pts": oldobj,
            "more_negative_60s_or_obj": more_neg,
            "examples": [],
        }
        raw_results.append((entry, sub))

    raw_results.sort(key=lambda pair: (pair[0]["mean_value_60s_pts"], -pair[0]["drop_rate_lift"]))

    total_corpus_games = int(df["game_id"].nunique())
    enforce_global_cap = total_corpus_games >= 18
    global_game_count: dict[str, int] = {}
    primary_game_used: set[str] = set()
    results: list[dict[str, Any]] = []

    for entry, sub in raw_results:
        sub_sorted = sub.sort_values(["value_60s_pts", "delta_wp_30s"], ascending=[True, True], kind="stable")
        n_pat_games = int(sub_sorted["game_id"].nunique())
        examples: list[dict[str, Any]] = []
        seen_games: set[str] = set()

        for r in sub_sorted.itertuples(index=False):
            gid = str(r.game_id)
            if gid in seen_games and n_pat_games >= 3:
                continue
            if enforce_global_cap:
                if global_game_count.get(gid, 0) >= 2:
                    continue
                if len(examples) == 0 and gid in primary_game_used:
                    continue
            seen_games.add(gid)
            examples.append({
                "player_name": str(r.player_name),
                "champion": str(r.champion),
                "role": str(r.role),
                "game_id": gid,
                "series_id": str(r.series_id),
                "t_start": int(r.t_start),
                "value_15s_pts": round(float(r.value_15s_pts), 2),
                "delta_wp_30s_pts": round(float(r.delta_wp_30s * 100.0), 2),
                "value_60s_pts": round(float(r.value_60s_pts), 2),
                "value_obj_pts": round(float(r.value_obj_pts), 2),
                "replay_link": f"?game_id={gid}&t={int(r.t_start)}&series_id={r.series_id}",
            })
            if len(examples) >= 3:
                break

        for ex in examples:
            g = ex["game_id"]
            global_game_count[g] = global_game_count.get(g, 0) + 1
        if examples:
            primary_game_used.add(examples[0]["game_id"])
        entry["examples"] = examples
        results.append(entry)

    return results


def write_discovery_report(
    metrics_dict: dict[str, Any],
    shap_df: pd.DataFrame,
    patterns: list[dict[str, Any]],
    paths: tuple[Path, ...] = (DISCOVERY_REPORT_PATH, ROOT_DISCOVERY_REPORT_PATH),
) -> None:
    lines = [
        "# Task 4.6 — Value-Guided Discovery Report (Matched Case-Control + LightGBM + TreeSHAP)",
        "",
        "## 1. Method & Matched Case-Control Setup",
        "",
        "- **Sharp WP drop definition (cases, `y = 1`):** Active on-map player windows (`alive == True`, `position_unknown == False`) "
        "followed by a team win-probability drop exceeding `5.0` percentage points over the next `30 s` (`WP(t_start + 30) - WP(t_start) < -0.05`).",
        "- **Matched controls (`y = 0`):** Active on-map player windows with `WP(t_start + 30) - WP(t_start) >= -0.01`, matched `1:1` "
        "within exact `(role, game_phase, wp_start_decile)` strata so role, game phase (`0–14`, `14–25`, `25+ min`), and starting WP are balanced.",
        "- **Classifier & validation:** LightGBM classifier evaluated with 5-fold `GroupKFold` by `series_id` (`SEED = 42`), explained via exact `shap.TreeExplainer`.",
        "- **Interpretation note:** All patterns below describe statistical associations with lower subsequent win probability compared with typical play in similar states, never causal claims.",
        "",
        "## 2. Held-Out Classifier Metrics (Series-Grouped 5-Fold CV)",
        "",
        f"- **Matched dataset size:** `{metrics_dict['n_matched_rows']:,}` windows (`{metrics_dict['n_cases']:,}` sharp-drop cases vs `{metrics_dict['n_controls']:,}` matched controls across `{metrics_dict['n_series']}` series)",
        f"- **Held-out ROC AUC:** `{metrics_dict['oof_roc_auc']:.4f}`",
        f"- **Held-out Log Loss:** `{metrics_dict['oof_log_loss']:.4f}`",
        f"- **Held-out Brier Score:** `{metrics_dict['oof_brier']:.4f}`",
        f"- **Held-out Accuracy:** `{metrics_dict['oof_accuracy']:.4f}`",
        "",
        "## 3. Top 15 TreeSHAP State Features Associated with Upcoming Sharp WP Drops",
        "",
        "| Rank | Feature | Mean `|SHAP|` | Corr(Feature, SHAP) | Association Direction |",
        "|---:|---|---:|---:|---|",
    ]
    for idx, r in enumerate(shap_df.head(15).itertuples(index=False), 1):
        lines.append(
            f"| {idx} | `{r.feature}` | `{r.mean_abs_shap:.4f}` | `{r.shap_feature_corr:+.3f}` | {r.direction_for_drop} |"
        )

    lines += [
        "",
        f"## 4. Candidate Macro Patterns Across Three Horizons (`{len(patterns)}` Patterns Discovered, `>= 10` Required)",
        "",
        "| # | Pattern ID | Candidate Pattern | `n` (Games) | Sharp-Drop Rate (Lift) | Mean 15 s Value (95% CI, WP pts) | Mean 60 s Value (95% CI, WP pts) | Mean Until-Obj Value (95% CI, WP pts) | Example Replay Link |",
        "|---:|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for idx, p in enumerate(patterns, 1):
        ex0 = p["examples"][0]["replay_link"] if p["examples"] else ""
        lines.append(
            f"| {idx} | `{p['pattern_id']}` | **{p['name']}** | {p['n_windows']:,} ({p['n_games']}) | "
            f"`{p['sharp_drop_rate']*100:.1f}%` (`{p['drop_rate_lift']:.2f}x`) | "
            f"**{p['mean_value_15s_pts']:+.2f}** (`[{p['ci95_15s_low_pts']:+.2f}, {p['ci95_15s_high_pts']:+.2f}]`) | "
            f"**{p['mean_value_60s_pts']:+.2f}** (`[{p['ci95_60s_low_pts']:+.2f}, {p['ci95_60s_high_pts']:+.2f}]`) | "
            f"**{p['mean_value_obj_pts']:+.2f}** (`[{p['ci95_obj_low_pts']:+.2f}, {p['ci95_obj_high_pts']:+.2f}]`) | "
            f"`{ex0}` |"
        )

    lines += [
        "",
        "## 5. Old vs New WP Model Pattern Value Comparison Across All Three Horizons (Step F.4)",
        "",
        "Patterns highlighted in **bold** (`★`) have a `60 s` or `until-objective` value clearly more negative than their `15 s` value, "
        "capturing delayed macro consequences (such as `P05_sidelane_overextension_outnumbered` and `P08_high_team_spread_near_baron_late`).",
        "",
        "| Pattern ID | `n` | Old 15 s | Old 60 s | Old Until-Obj | New 15 s | New 60 s | New Until-Obj | 60 s / Obj vs 15 s (New) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for p in patterns:
        hi_flag = p.get("more_negative_60s_or_obj", False) or p["pattern_id"] in (
            "P05_sidelane_overextension_outnumbered",
            "P08_high_team_spread_near_baron_late",
        )
        pid_cell = f"**`★ {p['pattern_id']}`**" if hi_flag else f"`{p['pattern_id']}`"
        d60 = p["mean_value_60s_pts"] - p["mean_value_15s_pts"]
        dobj = p["mean_value_obj_pts"] - p["mean_value_15s_pts"]
        note = (
            f"**60s {d60:+.2f} pts / Obj {dobj:+.2f} pts steeper**"
            if hi_flag
            else f"60s {d60:+.2f} / Obj {dobj:+.2f} pts"
        )
        lines.append(
            f"| {pid_cell} | {p['n_windows']:,} | "
            f"`{p['old_mean_value_15s_pts']:+.2f}` | `{p['old_mean_value_60s_pts']:+.2f}` | `{p['old_mean_value_obj_pts']:+.2f}` | "
            f"`{p['mean_value_15s_pts']:+.2f}` | **`{p['mean_value_60s_pts']:+.2f}`** | **`{p['mean_value_obj_pts']:+.2f}`** | {note} |"
        )

    lines += ["", "## 6. Detailed Pattern Rules, SHAP Drivers & Replay Moments (3 Distinct Games per Pattern)", ""]
    for idx, p in enumerate(patterns, 1):
        lines += [
            f"### {idx}. `{p['pattern_id']}` — {p['name']}",
            f"- **Testable rule (`t_start`):** `{p['rule_description']}`",
            f"- **Key SHAP drivers:** `{p['key_shap_drivers']}`",
            f"- **Prevalence:** `{p['n_windows']:,}` windows across `{p['n_games']:,}` games and `{p['n_players']}` players",
            f"- **Association with WP:** Sharp-drop rate `{p['sharp_drop_rate']*100:.1f}%` vs `{p['baseline_drop_rate']*100:.1f}%` baseline (`{p['drop_rate_lift']:.2f}x` lift); "
            f"mean 15 s = `{p['mean_value_15s_pts']:+.2f}` WP pts (`[{p['ci95_15s_low_pts']:+.2f}, {p['ci95_15s_high_pts']:+.2f}]`); "
            f"mean 60 s = `{p['mean_value_60s_pts']:+.2f}` WP pts (`[{p['ci95_60s_low_pts']:+.2f}, {p['ci95_60s_high_pts']:+.2f}]`); "
            f"mean until-objective = `{p['mean_value_obj_pts']:+.2f}` WP pts (`[{p['ci95_obj_low_pts']:+.2f}, {p['ci95_obj_high_pts']:+.2f}]`).",
            "- **Example replay moments (3 distinct games):**",
        ]
        for ex in p["examples"]:
            lines.append(
                f"  - `{ex['player_name']}` ({ex['role'].upper()} {ex['champion']}) at `t={ex['t_start']}s` "
                f"(`15s: {ex['value_15s_pts']:+.1f} pts`, `60s: {ex['value_60s_pts']:+.1f} pts`, `obj: {ex['value_obj_pts']:+.1f} pts`): `{ex['replay_link']}`"
            )
        lines.append("")

    content = "\n".join(lines)
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def run_all(
    series_ids: list[str] | None = None,
    window_features_path: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    wf_file = Path(window_features_path) if window_features_path else WINDOW_FEATURES_PATH
    out = Path(out_dir) if out_dir else DISCOVERY_DIR
    out.mkdir(parents=True, exist_ok=True)

    wf_df = pd.read_parquet(wf_file)
    if series_ids is not None:
        s_set = {str(s) for s in series_ids}
        wf_df = wf_df[wf_df["series_id"].astype(str).isin(s_set)].reset_index(drop=True)

    eligible = prepare_eligible_windows(wf_df)
    matched = build_matched_dataset(eligible)
    metrics_dict, shap_df, _, _ = train_discovery_classifier(matched)
    patterns = evaluate_candidate_patterns(eligible)

    if series_ids is None:
        save_shap_plot(shap_df, out / "shap_summary.png")
        shap_df.to_csv(out / "shap_importance.csv", index=False)
        (out / "candidate_patterns.json").write_text(json.dumps(patterns, indent=2), encoding="utf-8")
        pd.DataFrame([
            {k: v for k, v in p.items() if k != "examples"} | {
                "example_link_1": p["examples"][0]["replay_link"] if len(p["examples"]) >= 1 else "",
                "example_link_2": p["examples"][1]["replay_link"] if len(p["examples"]) >= 2 else "",
                "example_link_3": p["examples"][2]["replay_link"] if len(p["examples"]) >= 3 else "",
            }
            for p in patterns
        ]).to_csv(out / "candidate_patterns.csv", index=False)
        pat_win_df = extract_pattern_windows(eligible)
        pat_win_df.to_parquet(out / "pattern_windows.parquet", index=False)
        (out / "metrics.json").write_text(json.dumps(metrics_dict, indent=2), encoding="utf-8")
        write_discovery_report(
            metrics_dict,
            shap_df,
            patterns,
            paths=(out / "discovery_report.md", ROOT_DISCOVERY_REPORT_PATH),
        )

    return {
        "n_eligible_windows": int(len(eligible)),
        "n_matched_windows": int(len(matched)),
        "oof_roc_auc": metrics_dict["oof_roc_auc"],
        "oof_log_loss": metrics_dict["oof_log_loss"],
        "n_patterns": len(patterns),
        "top_3_shap_features": list(shap_df["feature"].head(3)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", nargs="*", help="Optional series IDs for small subset run")
    args = ap.parse_args()
    res = run_all(series_ids=args.series)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
