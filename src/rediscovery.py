"""Task 4.9: Blind rediscovery test (AGENTS.md section 5 step 7).

What "hidden" means here
------------------------
Discovery never sees the hand-written detector rules, their thresholds, their feature lists or any
slice of the data chosen to mirror them. It sees only:
  * `DISCOVERY_FEATURE_COLS` (generic window state features), and
  * generic strata: the whole data set plus three game-phase buckets (0-14 / 14-25 / 25+ min).
Inside each stratum a shallow `DecisionTreeRegressor` predicts `value_60s_pts`; leaves whose training
mean value is clearly negative (or whose training costly-window rate is elevated) are "discovered
high-risk rules". The detectors in `src.detectors` are evaluated only afterwards, as ground-truth
labels to score the discovered leaves. Features that a detector uses but that are not in
`DISCOVERY_FEATURE_COLS` (e.g. `enemies_near_baron_3000`, `own_base_dist`) are not available to
discovery, so they are excluded from the defining-feature list when scoring feature recall.

Evaluation is held out: leaves are fitted on training series and scored on unseen series
(`GroupKFold` by `series_id`, 5 folds, seed 42 for the trees). For each behaviour we report
pooled held-out `window_recall`, the base rate (`union_coverage`: fraction of ALL eligible windows
flagged by the union of leaves) and `lift = window_recall / union_coverage`, since a union that flags
60% of windows trivially gets ~60% recall.

Macro-only: fight-context windows (`src.fight_context`) are dropped from the eligible table via the same
`src.detectors.drop_fight_context` helper the detectors use, before discovery and evaluation, so ground truth
matches the detectors exactly.

Pass rule (single constant `PASS_THRESHOLD`): `window_recall >= PASS_THRESHOLD` and
`defining_feature_recall >= PASS_THRESHOLD` and `lift > 1`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeRegressor

from src.config import ARTIFACTS_DIR
from src.detectors import TOP_6_BEHAVIOUR_DETECTORS, drop_fight_context
from src.discovery import (
    DISCOVERY_FEATURE_COLS,
    DROP_THRESHOLD,
    prepare_eligible_windows,
)
from src.window_features import WINDOW_FEATURES_PATH

REDISCOVERY_JSON_PATH = ARTIFACTS_DIR / "discovery" / "rediscovery.json"
REDISCOVERY_MD_PATH = ARTIFACTS_DIR / "discovery" / "rediscovery_report.md"

SEED = 42
N_FOLDS = 5
PASS_THRESHOLD = 0.60
LEAF_MEAN_THRESHOLD = -0.45   # train mean value_60s_pts (WP points) to flag a leaf
COSTLY_LIFT = 1.12            # or train costly rate >= this x train base rate
MIN_LEAF_WINDOWS = 150
PHASE_BUCKETS_S: list[tuple[str, float, float]] = [
    ("global", -np.inf, np.inf),
    ("phase_0_14min", 0.0, 840.0),
    ("phase_14_25min", 840.0, 1500.0),
    ("phase_25plus_min", 1500.0, np.inf),
]

# Features each hidden behaviour is defined on (used only to score feature recall, never by discovery).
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


def series_folds(series_ids: np.ndarray, n_splits: int = N_FOLDS) -> list[tuple[np.ndarray, np.ndarray]]:
    """Series-grouped (train_idx, test_idx) splits; no series appears on both sides."""
    groups = np.asarray(series_ids).astype(str)
    n = min(n_splits, len(np.unique(groups)))
    return [(tr, te) for tr, te in GroupKFold(n_splits=n).split(np.zeros(len(groups)), groups=groups)]


def _leaf_features(tree_model, feature_names: list[str]) -> dict[int, list[str]]:
    """Leaf id -> sorted features on the root-to-leaf path."""
    t = tree_model.tree_
    out: dict[int, list[str]] = {}

    def _walk(node: int, used: frozenset[str]) -> None:
        left, right = int(t.children_left[node]), int(t.children_right[node])
        if left == right:
            out[node] = sorted(used)
            return
        u = used | {feature_names[int(t.feature[node])]}
        _walk(left, u)
        _walk(right, u)

    _walk(0, frozenset())
    return out


def _bc(ids: np.ndarray, n_nodes: int, w: np.ndarray | None = None) -> np.ndarray:
    return np.bincount(ids, weights=w, minlength=n_nodes).astype(float)


def run_rediscovery_test(
    wf_path: Path = WINDOW_FEATURES_PATH,
    out_json: Path = REDISCOVERY_JSON_PATH,
    out_md: Path = REDISCOVERY_MD_PATH,
) -> dict[str, Any]:
    """Blind, held-out rediscovery of the 6 hand-defined behaviours. See module docstring."""
    el = drop_fight_context(prepare_eligible_windows(pd.read_parquet(wf_path)))[0].reset_index(drop=True)
    feats = list(DISCOVERY_FEATURE_COLS)
    X = el[feats].fillna(0.0).to_numpy(dtype=np.float32)
    v60 = el["value_60s_pts"].to_numpy(dtype=float)
    costly = ((v60 < -2.0) | (el["delta_wp_30s"].to_numpy(dtype=float) < DROP_THRESHOLD)).astype(float)
    gt = el["game_time"].to_numpy(dtype=float)
    n = len(el)

    specs = list(TOP_6_BEHAVIOUR_DETECTORS)
    truth = [s["detector_fn"](el).to_numpy(dtype=bool) for s in specs]  # ground truth only, post hoc
    def_feats = [set(BEHAVIOUR_DEFINING_FEATURES.get(s["action_type"], [])) & set(feats) for s in specs]
    strata = [(nm, (gt >= lo) & (gt < hi)) for nm, lo, hi in PHASE_BUCKETS_S]

    flagged_rows = np.zeros(n, dtype=bool)  # held-out union of discovered leaves
    pooled = [dict(inter=0.0, leaf_n=0.0, true_n=0.0, leaves=[]) for _ in specs]
    cover_feats: list[set[str]] = [set() for _ in specs]
    n_leaves_flagged = 0

    for tr, te in series_folds(el["series_id"].to_numpy()):
        in_tr = np.zeros(n, dtype=bool)
        in_tr[tr] = True
        in_te = ~in_tr
        # best train-selected leaf per behaviour for this fold: (score, test_inter, test_leaf_n, rule feats)
        best: list[tuple[float, float, float, list[str], str] | None] = [None] * len(specs)
        for sname, smask in strata:
            tr_i = np.flatnonzero(smask & in_tr)
            te_i = np.flatnonzero(smask & in_te)
            if len(tr_i) < 1000 or len(te_i) == 0:
                continue
            base_costly = costly[tr_i].mean()
            for depth, min_leaf in [(4, max(200, len(tr_i) // 60)), (5, max(150, len(tr_i) // 80))]:
                reg = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=min_leaf, random_state=SEED)
                reg.fit(X[tr_i], v60[tr_i])
                nn = reg.tree_.node_count
                l_tr, l_te = reg.apply(X[tr_i]), reg.apply(X[te_i])
                cnt_tr = _bc(l_tr, nn)
                mean_v = _bc(l_tr, nn, v60[tr_i]) / np.maximum(cnt_tr, 1)
                cost_r = _bc(l_tr, nn, costly[tr_i]) / np.maximum(cnt_tr, 1)
                flag = (cnt_tr >= MIN_LEAF_WINDOWS) & ((mean_v <= LEAF_MEAN_THRESHOLD) | (cost_r >= base_costly * COSTLY_LIFT))
                n_leaves_flagged += int(flag.sum())
                flagged_rows[te_i] |= flag[l_te]
                cnt_te = _bc(l_te, nn)
                lf = _leaf_features(reg, feats)
                for k in range(len(specs)):
                    h_tr = _bc(l_tr, nn, truth[k][tr_i].astype(float))
                    h_te = _bc(l_te, nn, truth[k][te_i].astype(float))
                    n_true_tr = max(1.0, truth[k][tr_i].sum())
                    rec_tr = h_tr / n_true_tr
                    prec_tr = h_tr / np.maximum(cnt_tr, 1)
                    f1 = 2 * rec_tr * prec_tr / np.maximum(rec_tr + prec_tr, 1e-9)
                    score = np.where(flag & (h_tr > 0), f1 + 0.35 * rec_tr, -1.0)
                    for lid in np.flatnonzero(flag & (rec_tr >= 0.15)):
                        cover_feats[k].update(lf[int(lid)])
                    j = int(score.argmax())
                    if score[j] > 0 and (best[k] is None or score[j] > best[k][0]):
                        best[k] = (float(score[j]), float(h_te[j]), float(cnt_te[j]), lf[j], f"{sname}/d{depth}")
        for k in range(len(specs)):
            pooled[k]["true_n"] += float(truth[k][te].sum())
            if best[k] is not None:
                pooled[k]["inter"] += best[k][1]
                pooled[k]["leaf_n"] += best[k][2]
                pooled[k]["leaves"].append(best[k][3])

    coverage = float(flagged_rows.mean())
    rows: list[dict[str, Any]] = []
    for k, spec in enumerate(specs):
        n_true = int(truth[k].sum())
        hits = int((truth[k] & flagged_rows).sum())
        recall = hits / max(1, n_true)
        feat_rec = len(def_feats[k] & cover_feats[k]) / max(1, len(def_feats[k]))
        lift = recall / coverage if coverage > 0 else float("nan")
        rows.append({
            "action_type": spec["action_type"],
            "short_code": spec["short_code"],
            "action_name": spec["action_name"],
            "n_true_windows": n_true,
            "n_heldout_hits": hits,
            "window_recall": round(recall, 4),
            "union_coverage": round(coverage, 4),
            "lift": round(lift, 3),
            "best_leaf_recall": round(pooled[k]["inter"] / max(1.0, pooled[k]["true_n"]), 4),
            "best_leaf_precision": round(pooled[k]["inter"] / max(1.0, pooled[k]["leaf_n"]), 4),
            "defining_features": sorted(def_feats[k]),
            "rediscovered_defining_features": sorted(def_feats[k] & cover_feats[k]),
            "defining_feature_recall": round(feat_rec, 4),
            "rediscovered": bool(recall >= PASS_THRESHOLD and feat_rec >= PASS_THRESHOLD and lift > 1.0),
        })

    summary = {
        "pass_threshold": PASS_THRESHOLD,
        "n_folds": N_FOLDS,
        "n_eligible_windows": n,
        "union_coverage": round(coverage, 4),
        "n_hidden_behaviours_tested": len(rows),
        "n_behaviours_rediscovered": sum(r["rediscovered"] for r in rows),
        "mean_window_recall": round(float(np.mean([r["window_recall"] for r in rows])), 4),
        "mean_lift": round(float(np.mean([r["lift"] for r in rows])), 3),
        "mean_defining_feature_recall": round(float(np.mean([r["defining_feature_recall"] for r in rows])), 4),
        "per_behaviour": rows,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = [
        "# Task 4.9 - Blind Rediscovery Test (held-out series, generic splits only)",
        "",
        f"- Eligible windows: `{n:,}`; folds: `{N_FOLDS}` (GroupKFold by series_id); trees seed `{SEED}`.",
        f"- Pass = window_recall >= {PASS_THRESHOLD} and defining_feature_recall >= {PASS_THRESHOLD} and lift > 1.",
        f"- Behaviours passing: **{summary['n_behaviours_rediscovered']} / {len(rows)}**; mean window recall "
        f"**{100*summary['mean_window_recall']:.1f}%** vs union coverage **{100*coverage:.1f}%** "
        f"(mean lift **{summary['mean_lift']:.2f}x**).",
        "",
        "| Code | Behaviour | True n | Window recall | Union coverage | Lift | Best-leaf recall | Best-leaf precision | Feature recall | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        md.append(
            f"| `{r['short_code']}` | `{r['action_type']}` | {r['n_true_windows']:,} | {100*r['window_recall']:.1f}% | "
            f"{100*r['union_coverage']:.1f}% | {r['lift']:.2f}x | {100*r['best_leaf_recall']:.1f}% | "
            f"{100*r['best_leaf_precision']:.1f}% | {100*r['defining_feature_recall']:.1f}% | "
            f"{'PASS' if r['rediscovered'] else 'FAIL'} |"
        )
    out_md.write_text("\n".join(md), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run_rediscovery_test()
    print(f"Passing: {s['n_behaviours_rediscovered']} / {s['n_hidden_behaviours_tested']}; "
          f"mean recall {100*s['mean_window_recall']:.1f}%, union coverage {100*s['union_coverage']:.1f}%, "
          f"mean lift {s['mean_lift']:.2f}x, mean feature recall {100*s['mean_defining_feature_recall']:.1f}%")
    print(pd.DataFrame(s["per_behaviour"]).drop(columns=["action_name", "defining_features", "rediscovered_defining_features"]).to_string(index=False))
