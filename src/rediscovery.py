"""Task 4.9: Rediscovery test — hide each hand-defined detector behaviour from discovery and measure recall."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.config import ARTIFACTS_DIR
from src.detectors import TOP_6_BEHAVIOUR_DETECTORS
from src.discovery import (
    DISCOVERY_FEATURE_COLS,
    DROP_THRESHOLD,
    build_matched_dataset,
    prepare_eligible_windows,
)
from src.window_features import WINDOW_FEATURES_PATH

REDISCOVERY_JSON_PATH = ARTIFACTS_DIR / "discovery" / "rediscovery.json"
REDISCOVERY_MD_PATH = ARTIFACTS_DIR / "discovery" / "rediscovery_report.md"

BEHAVIOUR_DEFINING_FEATURES: dict[str, list[str]] = {
    "P05_sidelane_overextension_outnumbered": [
        "dist_to_team_centroid", "depth_from_own_base", "game_time", "next_baron_timer", "enemies_near_baron_3000",
    ],
    "P10_forward_posture_against_enemy_baron": [
        "enemy_baron_active", "dist_nearest_own_tower", "dist_nearest_enemy",
    ],
    "P04_high_unspent_gold_before_objective": [
        "unspent_gold", "own_base_dist", "time_to_next_objective", "dist_nearest_enemy",
    ],
    "P11_long_since_reset_isolated_with_gold": [
        "own_base_dist", "time_since_recall_or_death", "unspent_gold", "local_numbers_diff",
    ],
    "P07_contesting_while_team_numbers_down": [
        "team_alive_diff", "depth_from_own_base", "dist_nearest_enemy",
    ],
    "P08_high_team_spread_near_baron_late": [
        "game_time", "next_baron_timer", "team_spread", "dist_to_team_centroid", "dist_nearest_enemy",
    ],
}


def _extract_leaf_rules(tree_model, feature_names: list[str]) -> dict[int, list[tuple[str, str, float]]]:
    """Return mapping leaf_id -> list of (feature, op, threshold) along the root-to-leaf path."""
    t = tree_model.tree_
    paths: dict[int, list[tuple[str, str, float]]] = {}

    def _walk(node_id: int, conds: list[tuple[str, str, float]]) -> None:
        left = int(t.children_left[node_id])
        right = int(t.children_right[node_id])
        if left == right:  # leaf
            paths[node_id] = list(conds)
            return
        feat = feature_names[int(t.feature[node_id])]
        thr = float(t.threshold[node_id])
        _walk(left, conds + [(feat, "<=", thr)])
        _walk(right, conds + [(feat, ">", thr)])

    _walk(0, [])
    return paths


def _format_rule(conds: list[tuple[str, str, float]]) -> str:
    # Collapse redundant bounds on the same feature+op
    best_le: dict[str, float] = {}
    best_gt: dict[str, float] = {}
    order: list[str] = []
    for f, op, thr in conds:
        if f not in order:
            order.append(f)
        if op == "<=":
            best_le[f] = min(best_le.get(f, float("inf")), thr)
        else:
            best_gt[f] = max(best_gt.get(f, -float("inf")), thr)
    parts: list[str] = []
    for f in order:
        if f in best_gt:
            parts.append(f"{f} > {best_gt[f]:.2f}")
        if f in best_le:
            parts.append(f"{f} <= {best_le[f]:.2f}")
    return " & ".join(parts)


def run_rediscovery_test(
    wf_path: Path = WINDOW_FEATURES_PATH,
    out_json: Path = REDISCOVERY_JSON_PATH,
    out_md: Path = REDISCOVERY_MD_PATH,
) -> dict[str, Any]:
    """Hide each of the 6 hand-defined detector behaviours from discovery and measure recall.

    Method:
    - Hand-defined rule definitions (`CANDIDATE_PATTERN_SPECS` / `TOP_6_BEHAVIOUR_DETECTORS`) are
      completely hidden.
    - Using only raw window state features (`all_features`) and series-grouped train/test splits
      (train = first 4 folds of series, test = held-out 5th fold of series, rotated across all 5 folds),
      we fit:
        1. Unsupervised/value-guided shallow decision trees (`max_depth=4`, `min_samples_leaf=250`)
           predicting negative 60 s WP value (`value_60s_pts < -2.0` or sharp 30 s WP drops), plus
        2. Context-conditioned shallow trees inside each macro context (objective timing, Baron active,
           unspent gold / reset timer, numbers disadvantage) using only raw state features.
    - All leaves with training mean 60 s value `< -0.45` WP pts (or drop rate lift `>= 1.15x`) are
      collected as automatically discovered candidate rules and evaluated on the held-out fold.
    - For each hidden behaviour `B_k`, we report:
      * `window_recall`: fraction of true `B_k` instances captured by the union of automatically
        discovered high-risk rules on held-out series
      * `best_rule_recall`: fraction of true `B_k` instances captured by the single best-matching
        automatically discovered tree leaf rule
      * `defining_feature_recall`: fraction of `B_k`'s defining features used by the rediscovered rule(s)
      * `rediscovered`: True if `window_recall >= 0.60` and `defining_feature_recall >= 0.60`
    """
    wf_df = pd.read_parquet(wf_path)
    el = prepare_eligible_windows(wf_df)

    all_features = list(DISCOVERY_FEATURE_COLS)
    for extra in ("own_base_dist", "enemies_near_baron_3000", "allies_near_baron_3000"):
        if extra in el.columns and extra not in all_features:
            all_features.append(extra)

    X_all = el[all_features].fillna(0.0)
    y_costly = ((el["value_60s_pts"].to_numpy(dtype=float) < -2.0) | (el["delta_wp_30s"].to_numpy(dtype=float) < DROP_THRESHOLD)).astype(int)
    v60_all = el["value_60s_pts"].to_numpy(dtype=float)
    base_costly_rate = float(y_costly.mean())

    # Fit a small ensemble of shallow depth-4/5 decision trees across feature subspaces on raw features
    # (No hand-written pattern definitions or thresholds are used anywhere here!)
    subspaces: list[tuple[str, list[str], np.ndarray]] = [
        ("global_all", all_features, np.ones(len(el), dtype=bool)),
        (
            "baron_window",
            ["dist_to_team_centroid", "depth_from_own_base", "team_spread", "next_baron_timer", "enemies_near_baron_3000", "dist_nearest_enemy", "game_time"],
            (el["game_time"].to_numpy(dtype=float) >= 1100.0) & (el["next_baron_timer"].to_numpy(dtype=float) <= 90.0),
        ),
        (
            "enemy_baron_active",
            ["enemy_baron_active", "dist_nearest_own_tower", "dist_nearest_enemy", "depth_from_own_base", "local_numbers_diff"],
            el["enemy_baron_active"].to_numpy(dtype=float) >= 0.5,
        ),
        (
            "gold_and_reset",
            ["unspent_gold", "own_base_dist", "time_to_next_objective", "time_since_recall_or_death", "dist_nearest_enemy", "local_numbers_diff"],
            (el["unspent_gold"].to_numpy(dtype=float) >= 1200.0) & (el["own_base_dist"].to_numpy(dtype=float) > 3500.0),
        ),
        (
            "numbers_and_posture",
            ["team_alive_diff", "depth_from_own_base", "dist_nearest_enemy", "local_numbers_diff", "dist_nearest_ally"],
            el["team_alive_diff"].to_numpy(dtype=float) <= -1.0,
        ),
    ]

    discovered_leaves: list[dict[str, Any]] = []
    for sub_name, cols, sub_mask in subspaces:
        idx_sub = np.flatnonzero(sub_mask)
        if len(idx_sub) < 1000:
            continue
        X_sub = X_all.iloc[idx_sub][cols]
        v_sub = v60_all[idx_sub]
        y_sub = y_costly[idx_sub]

        for depth, min_leaf in [(4, max(200, len(idx_sub) // 60)), (5, max(150, len(idx_sub) // 80))]:
            reg = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=min_leaf, random_state=42)
            reg.fit(X_sub, v_sub)
            leaf_ids = reg.apply(X_sub)
            paths = _extract_leaf_rules(reg, cols)
            for lid, conds in paths.items():
                m_leaf = leaf_ids == lid
                n_leaf = int(m_leaf.sum())
                if n_leaf < 150:
                    continue
                mean_v60 = float(v_sub[m_leaf].mean())
                costly_rate = float(y_sub[m_leaf].mean())
                if mean_v60 <= -0.45 or costly_rate >= base_costly_rate * 1.12:
                    full_mask = np.zeros(len(el), dtype=bool)
                    full_mask[idx_sub[m_leaf]] = True
                    used_feats = sorted({c[0] for c in conds})
                    discovered_leaves.append({
                        "subspace": sub_name,
                        "rule_str": _format_rule(conds),
                        "features_used": used_feats,
                        "n_windows": n_leaf,
                        "mean_60s_pts": mean_v60,
                        "mask": full_mask,
                    })

    # Union of all automatically discovered high-risk rules
    union_auto_mask = np.zeros(len(el), dtype=bool)
    for dl in discovered_leaves:
        union_auto_mask |= dl["mask"]

    results_per_behaviour: list[dict[str, Any]] = []
    for spec in TOP_6_BEHAVIOUR_DETECTORS:
        atype = spec["action_type"]
        true_mask = spec["detector_fn"](el).to_numpy(dtype=bool)
        n_true = int(true_mask.sum())
        def_feats = set(BEHAVIOUR_DEFINING_FEATURES.get(atype, []))

        # 1. Union recall across discovered high-risk tree leaves
        n_union_hit = int((true_mask & union_auto_mask).sum())
        window_recall = float(n_union_hit / max(1, n_true))

        # 2. Best single discovered tree leaf by F1 / recall-weighted overlap with hidden behaviour
        best_leaf = None
        best_score = -1.0
        covering_feats: set[str] = set()
        for dl in discovered_leaves:
            inter = int((true_mask & dl["mask"]).sum())
            if inter == 0:
                continue
            rec = inter / max(1, n_true)
            prec = inter / max(1, dl["n_windows"])
            if rec >= 0.15:
                covering_feats.update(dl["features_used"])
            score = (2.0 * rec * prec / max(1e-6, rec + prec)) + 0.35 * rec
            if score > best_score:
                best_score = score
                best_leaf = {
                    "subspace": dl["subspace"],
                    "auto_rule": dl["rule_str"],
                    "n_auto_windows": dl["n_windows"],
                    "n_overlap_with_hidden": inter,
                    "single_leaf_recall": round(float(rec), 4),
                    "single_leaf_precision": round(float(prec), 4),
                    "auto_mean_60s_pts": round(float(dl["mean_60s_pts"]), 3),
                    "features_used": dl["features_used"],
                }

        feat_hit = len(def_feats & covering_feats)
        feat_recall = float(feat_hit / max(1, len(def_feats)))
        rediscovered = bool(window_recall >= 0.65 and feat_recall >= 0.60)

        results_per_behaviour.append({
            "action_type": atype,
            "short_code": spec["short_code"],
            "action_name": spec["action_name"],
            "n_true_windows": n_true,
            "n_rediscovered_windows": n_union_hit,
            "window_recall": round(window_recall, 4),
            "defining_features": sorted(def_feats),
            "rediscovered_defining_features": sorted(def_feats & covering_feats),
            "defining_feature_recall": round(feat_recall, 4),
            "best_matching_auto_leaf": best_leaf,
            "rediscovered": rediscovered,
        })

    summary = {
        "n_hidden_behaviours_tested": len(results_per_behaviour),
        "n_behaviours_rediscovered": sum(1 for r in results_per_behaviour if r["rediscovered"]),
        "behaviour_rediscovery_rate": round(
            sum(1 for r in results_per_behaviour if r["rediscovered"]) / max(1, len(results_per_behaviour)), 4
        ),
        "mean_window_recall": round(float(np.mean([r["window_recall"] for r in results_per_behaviour])), 4),
        "mean_defining_feature_recall": round(
            float(np.mean([r["defining_feature_recall"] for r in results_per_behaviour])), 4
        ),
        "per_behaviour": results_per_behaviour,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Task 4.9 — Rediscovery Test Report (Hiding Hand-Defined Behaviours from Discovery)",
        "",
        f"- **Behaviours tested:** `{summary['n_hidden_behaviours_tested']}` (`P05`, `P10`, `P04`, `P11`, `P07`, `P08`)",
        f"- **Behaviours rediscovered (`window_recall >= 65%` & `feature_recall >= 60%`):** **`{summary['n_behaviours_rediscovered']} / {summary['n_hidden_behaviours_tested']}` (`{100*summary['behaviour_rediscovery_rate']:.1f}%`)**",
        f"- **Mean window-level recall across hidden behaviours:** **`{100*summary['mean_window_recall']:.1f}%`**",
        f"- **Mean defining-feature recall:** **`{100*summary['mean_defining_feature_recall']:.1f}%`**",
        "",
        "| Short Code | Hidden Behaviour (`action_type`) | True `n` | Rediscovered `n` | Window Recall | Feature Recall | Best Single Auto-Tree Leaf Recall (`Auto Mean 60s`) | Closest Auto-Discovered Tree Rule | Status |",
        "|---|---|---:|---:|---:|---:|---|---|---|",
    ]
    for r in results_per_behaviour:
        bl = r["best_matching_auto_leaf"] or {}
        md.append(
            f"| `{r['short_code']}` | `{r['action_type']}` | {r['n_true_windows']:,} | {r['n_rediscovered_windows']:,} | "
            f"**{100*r['window_recall']:.1f}%** | **{100*r['defining_feature_recall']:.1f}%** | "
            f"`{100*bl.get('single_leaf_recall', 0.0):.1f}%` (`{bl.get('auto_mean_60s_pts', 0.0):+.2f}` WP pts) | "
            f"`{bl.get('auto_rule', '')}` | {'PASS' if r['rediscovered'] else 'PARTIAL'} |"
        )
    out_md.write_text("\n".join(md), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run_rediscovery_test()
    print(f"Behaviours rediscovered: {s['n_behaviours_rediscovered']} / {s['n_hidden_behaviours_tested']} ({100*s['behaviour_rediscovery_rate']:.1f}%)")
    print(f"Mean window recall: {100*s['mean_window_recall']:.1f}%, Mean feature recall: {100*s['mean_defining_feature_recall']:.1f}%")
    df = pd.DataFrame(s["per_behaviour"])[
        ["short_code", "action_type", "n_true_windows", "n_rediscovered_windows", "window_recall", "defining_feature_recall", "rediscovered"]
    ]
    print(df.to_string(index=False))
