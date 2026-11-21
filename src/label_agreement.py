"""Step N (Task 4.10 tooling): Stratified 300-window pool, first-come queue assignment,
per-labeller CSV persistence, and inter-rater agreement (percentage agreement & Fleiss' kappa).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, get_data_dir
from src.detectors import ACTIONS_PATH
from src.fight_context import fight_context_mask
from src.discovery import CANDIDATE_PATTERN_SPECS, prepare_eligible_windows
from src.window_features import WINDOW_FEATURES_PATH

REVIEW_DIR = ARTIFACTS_DIR / "review"
# v2 = pool with fight-context windows removed. Queue/label files carry the suffix so v1 labels are kept, not mixed.
POOL_VERSION = "v2"
log = logging.getLogger(__name__)


def _vsuffix(pool_version: str) -> str:
    return f"_{pool_version}" if pool_version else ""


POOL_PARQUET_PATH = REVIEW_DIR / f"window_pool_300{_vsuffix(POOL_VERSION)}.parquet"
POOL_JSON_PATH = REVIEW_DIR / f"window_pool_300{_vsuffix(POOL_VERSION)}.json"

LEAGUE_RANKS: list[str] = [
    "Challenger",
    "Grandmaster",
    "Master",
    "Diamond",
    "Emerald",
    "Platinum",
    "Gold",
    "Silver",
    "Bronze",
    "Iron",
    "Unranked / Coach",
]

VALID_WINDOW_LABELS = ("Mistake", "Fine", "Good play", "Skip", "Not macro (fight)")
NOT_MACRO_LABEL = "Not macro (fight)"
VALID_RULE_VERDICTS = ("Real", "Not real", "Change it")

POOL_SIZE = 300
OVERLAP_SIZE = 60
UNIQUE_BATCH_PER_LABELLER = 60


def ensure_team_name(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure `team_name` column exists on `df`, mapping from `meta/teams.csv` via `team_id` when absent."""
    if df.empty or "team_name" in df.columns:
        return df
    out = df.copy()
    team_map: dict[str, str] = {}
    teams_csv = get_data_dir() / "meta" / "teams.csv"
    if teams_csv.exists():
        try:
            tdf = pd.read_csv(teams_csv)
            if "title" in tdf.columns:
                tdf = tdf[tdf["title"].astype(str).str.lower() == "lol"]
            id_col = "team_id" if "team_id" in tdf.columns else ("id" if "id" in tdf.columns else None)
            if id_col and "name" in tdf.columns:
                team_map = dict(zip(tdf[id_col].astype(str), tdf["name"].astype(str)))
        except Exception:
            pass
    if "team_id" in out.columns:
        tids = out["team_id"].astype(str)
        out["team_name"] = tids.map(lambda x: team_map.get(x, x))
    else:
        out["team_name"] = ""
    return out


def sanitize_labeller_name(name: str) -> str:
    """Return filesystem-safe lowercase identifier for a labeller's own files."""
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(name).strip()).strip("_").lower()
    return clean or "anonymous"


def detect_network_urls(port: int = 8501) -> dict[str, str]:
    """Detect local LAN and Tailscale (100.x.y.z) network URLs for Streamlit."""
    lan_ip = "127.0.0.1"
    tailscale_ip = None
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, family=socket.AF_INET):
            ip = str(info[4][0])
            if ip.startswith("100."):
                tailscale_ip = ip
            elif not ip.startswith("127.") and lan_ip == "127.0.0.1":
                lan_ip = ip
    except Exception:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip.startswith("100."):
                tailscale_ip = ip
            elif not ip.startswith("127."):
                lan_ip = ip
    except Exception:
        pass
    return {
        "local_url": f"http://localhost:{port}",
        "network_url": f"http://{lan_ip}:{port}",
        "tailscale_url": f"http://{tailscale_ip}:{port}" if tailscale_ip else f"http://<your-tailscale-100.x.y.z-ip>:{port}",
    }


def _stratified_pick(df: pd.DataFrame, n_target: int, rng: np.random.RandomState) -> pd.DataFrame:
    """Sample `n_target` windows stratified across role and distinct games/teams."""
    if len(df) <= n_target:
        return df.copy().reset_index(drop=True)
    # Shuffle deterministically then round-robin across roles while preferring distinct games
    shuffled = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
    roles = ["top", "jg", "mid", "bot", "sup"]
    by_role = {r: shuffled[shuffled["role"] == r].reset_index(drop=True) for r in roles}
    ptrs = {r: 0 for r in roles}
    picked_idx: list[pd.Series] = []
    used_window_keys: set[tuple[str, int, str]] = set()
    used_game_counts: dict[str, int] = {}

    for max_per_game in (1, 2, 5, 999):
        if len(picked_idx) >= n_target:
            break
        made_progress = True
        while made_progress and len(picked_idx) < n_target:
            made_progress = False
            for r in roles:
                if len(picked_idx) >= n_target:
                    break
                sub = by_role[r]
                while ptrs[r] < len(sub):
                    row = sub.iloc[ptrs[r]]
                    ptrs[r] += 1
                    wkey = (str(row["game_id"]), int(row["t_start"]), str(row["player_id"]))
                    gid = str(row["game_id"])
                    if wkey in used_window_keys:
                        continue
                    if used_game_counts.get(gid, 0) >= max_per_game:
                        continue
                    used_window_keys.add(wkey)
                    used_game_counts[gid] = used_game_counts.get(gid, 0) + 1
                    picked_idx.append(row)
                    made_progress = True
                    break
        # Reset pointers for next pass if needed
        if len(picked_idx) < n_target:
            ptrs = {r: 0 for r in roles}
    return pd.DataFrame(picked_idx).reset_index(drop=True)


def build_or_load_window_pool(
    review_dir: Path = REVIEW_DIR,
    wf_path: Path = WINDOW_FEATURES_PATH,
    actions_path: Path = ACTIONS_PATH,
    force_rebuild: bool = False,
    pool_version: str = POOL_VERSION,
) -> pd.DataFrame:
    """Build or load the stratified pool of 300 windows (100 flagged, 100 random, 100 big swings;
    60 overlap windows + 240 unique split windows). Version v2+ excludes fight-context windows
    (src/fight_context.py) from all three strata; `pool_version=""` is the legacy unfiltered pool.
    """
    review_dir.mkdir(parents=True, exist_ok=True)
    pq_path = review_dir / f"window_pool_300{_vsuffix(pool_version)}.parquet"
    js_path = review_dir / f"window_pool_300{_vsuffix(pool_version)}.json"
    if pq_path.exists() and not force_rebuild:
        pool_existing = pd.read_parquet(pq_path)
        if "team_name" not in pool_existing.columns:
            pool_existing = ensure_team_name(pool_existing)
            pool_existing.to_parquet(pq_path, index=False)
        return pool_existing

    rng = np.random.RandomState(42)
    wf_df = ensure_team_name(pd.read_parquet(wf_path))
    el = ensure_team_name(prepare_eligible_windows(wf_df))
    stats: dict[str, Any] = {"pool_version": pool_version, "eligible_windows": int(len(el))}
    if pool_version:
        el_fight = fight_context_mask(el).to_numpy()
        stats["eligible_fight_context_removed"] = int(el_fight.sum())
        el = el.loc[~el_fight].reset_index(drop=True)
    actions_df = ensure_team_name(pd.read_parquet(actions_path)) if actions_path.exists() else pd.DataFrame()

    keep_cols = [
        "series_id", "game_id", "t_start", "t_end", "player_id", "player_name",
        "team_id", "team_name", "side", "role", "champion", "game_phase", "map_zone",
        "wp_start", "value_15s_pts", "value_60s_pts", "value_obj_pts", "x", "y",
    ]
    el_cols = [c for c in keep_cols if c in el.columns]

    # 1. 100 from flagged patterns (equally across top-6 behaviours)
    if not actions_df.empty:
        act_sub = actions_df[[c for c in keep_cols if c in actions_df.columns] + ["action_type"]].drop_duplicates(
            subset=["game_id", "t_start", "player_id"]
        )
        act_sub = ensure_team_name(act_sub)
        if pool_version:
            act_fight = fight_context_mask(act_sub).to_numpy()
            stats["flagged_candidates"] = int(len(act_sub))
            stats["flagged_fight_context_removed"] = int(act_fight.sum())
            act_sub = act_sub.loc[~act_fight].reset_index(drop=True)
    else:
        act_sub = el.iloc[:1000][el_cols].copy()
        act_sub = ensure_team_name(act_sub)
        act_sub["action_type"] = "flagged"
    flagged_100 = _stratified_pick(act_sub, 100, rng)
    flagged_100["hidden_source"] = "flagged_pattern"
    used_keys = {
        (str(r.game_id), int(r.t_start), str(r.player_id))
        for r in flagged_100.itertuples(index=False)
    }

    # Filter remaining eligible windows
    rem_mask = [
        (str(g), int(t0), str(p)) not in used_keys
        for g, t0, p in zip(el["game_id"], el["t_start"], el["player_id"])
    ]
    rem_el = ensure_team_name(el.loc[rem_mask, el_cols].copy())

    # 2. 100 from big WP swings (|value_15s_pts| >= 8 or |value_60s_pts| >= 12)
    swing_cand = rem_el.loc[
        (rem_el["value_15s_pts"].abs() >= 8.0) | (rem_el["value_60s_pts"].abs() >= 12.0)
    ].copy()
    swing_100 = _stratified_pick(swing_cand, 100, rng)
    swing_100["action_type"] = "big_swing"
    swing_100["hidden_source"] = "big_wp_swing"
    used_keys.update(
        (str(r.game_id), int(r.t_start), str(r.player_id))
        for r in swing_100.itertuples(index=False)
    )

    # 3. 100 from random typical windows (|value_15s_pts| < 5.0)
    not_used_arr = np.array(
        [
            (str(g), int(t0), str(p)) not in used_keys
            for g, t0, p in zip(rem_el["game_id"], rem_el["t_start"], rem_el["player_id"])
        ],
        dtype=bool,
    )
    rand_cand = rem_el.loc[
        (rem_el["value_15s_pts"].abs().to_numpy() < 5.0) & not_used_arr
    ].copy()
    rand_100 = _stratified_pick(rand_cand, 100, rng)
    rand_100["action_type"] = "random_window"
    rand_100["hidden_source"] = "random"

    # Mark 20 overlap windows in each stratum (60 overlap total, 240 non-overlap)
    for part in (flagged_100, swing_100, rand_100):
        part["is_overlap"] = False
        part.loc[part.index[:20], "is_overlap"] = True

    pool = pd.concat([flagged_100, swing_100, rand_100], ignore_index=True)
    # Shuffle pool order deterministically and assign stable window_id W001..W300
    pool = pool.iloc[rng.permutation(len(pool))].reset_index(drop=True)
    pool["window_id"] = [f"W{i + 1:03d}" for i in range(len(pool))]

    stats["stratum_counts"] = {k: int(v) for k, v in pool["hidden_source"].value_counts().items()}
    for name in ("big_wp_swing", "random", "flagged_pattern"):
        if stats["stratum_counts"].get(name, 0) < 100:
            log.warning("Stratum %s has only %d windows after fight filter", name, stats["stratum_counts"].get(name, 0))
    log.info("Pool %s stats: %s", pool_version, stats)
    pool.to_parquet(pq_path, index=False)
    js_path.with_name(js_path.stem + "_meta.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    # Public metadata JSON (without hidden_source so client inspection doesn't spoil)
    public_cols = [
        "window_id", "series_id", "game_id", "t_start", "t_end",
        "player_id", "player_name", "team_name", "side", "role", "champion", "is_overlap",
    ]
    js_path.write_text(
        json.dumps(pool[public_cols].to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )
    return pool


def get_or_assign_labeller_queue(
    labeller_name: str,
    labeller_rank: str = "",
    review_dir: Path = REVIEW_DIR,
    unique_batch_size: int = UNIQUE_BATCH_PER_LABELLER,
    pool_version: str = POOL_VERSION,
) -> list[dict[str, Any]]:
    """Assign and persist a shuffled queue for `labeller_name`:
    - All 60 overlap windows
    - Plus `unique_batch_size` (60) non-overlap windows not yet claimed by any existing `queue_*.json`
    Writes ONLY `review_dir / f"queue_{safe_name}{_vsuffix(pool_version)}.json"`. Never writes to another labeller's file.
    """
    review_dir.mkdir(parents=True, exist_ok=True)
    safe = sanitize_labeller_name(labeller_name)
    q_path = review_dir / f"queue_{safe}{_vsuffix(pool_version)}.json"
    pool = build_or_load_window_pool(review_dir=review_dir, pool_version=pool_version)

    if q_path.exists():
        data = json.loads(q_path.read_text(encoding="utf-8"))
        return data["queue"]

    # Inspect other labellers' queue files (read-only) to find already-claimed non-overlap window_ids
    claimed_non_overlap: set[str] = set()
    for other_q in sorted(review_dir.glob(f"queue_*{_vsuffix(pool_version)}.json")):
        if other_q.name == q_path.name:
            continue
        try:
            odata = json.loads(other_q.read_text(encoding="utf-8"))
            for item in odata.get("queue", []):
                if not item.get("is_overlap"):
                    claimed_non_overlap.add(str(item["window_id"]))
        except Exception:
            pass

    overlap_df = pool[pool["is_overlap"]].copy()
    unclaimed_df = pool[(~pool["is_overlap"]) & (~pool["window_id"].isin(claimed_non_overlap))].copy()
    my_unique_df = unclaimed_df.iloc[:unique_batch_size].copy()

    combined = pd.concat([overlap_df, my_unique_df], ignore_index=True)
    # Deterministic per-labeller shuffle so every labeller's queue is shuffled differently
    seed_int = int(hashlib.sha256(safe.encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
    rng = np.random.RandomState(seed_int)
    combined = combined.iloc[rng.permutation(len(combined))].reset_index(drop=True)

    public_cols = [
        "window_id", "series_id", "game_id", "t_start", "t_end",
        "player_id", "player_name", "team_name", "side", "role", "champion", "is_overlap",
    ]
    queue_items = combined[public_cols].to_dict(orient="records")
    payload = {
        "labeller_name": str(labeller_name).strip(),
        "safe_name": safe,
        "labeller_rank": str(labeller_rank),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_overlap": int(len(overlap_df)),
        "n_unique": int(len(my_unique_df)),
        "n_total": int(len(queue_items)),
        "queue": queue_items,
    }
    q_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return queue_items


def labels_csv_path(labeller_name: str, review_dir: Path = REVIEW_DIR, pool_version: str = POOL_VERSION) -> Path:
    return review_dir / f"labels_{sanitize_labeller_name(labeller_name)}{_vsuffix(pool_version)}.csv"


def rule_review_csv_path(labeller_name: str, review_dir: Path = REVIEW_DIR) -> Path:
    return review_dir / f"rule_review_{sanitize_labeller_name(labeller_name)}.csv"


def load_labeller_labels(labeller_name: str, review_dir: Path = REVIEW_DIR, pool_version: str = POOL_VERSION) -> pd.DataFrame:
    p = labels_csv_path(labeller_name, review_dir=review_dir, pool_version=pool_version)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


def save_window_label(
    labeller_name: str,
    labeller_rank: str = "",
    window_item: dict[str, Any] | None = None,
    label: str = "",
    note: str = "",
    review_dir: Path = REVIEW_DIR,
    pool_version: str = POOL_VERSION,
) -> Path:
    """Write or update one window label in `artifacts/review/labels_<name>_<pool_version>.csv` immediately."""
    if window_item is None:
        raise ValueError("window_item is required")
    if label not in VALID_WINDOW_LABELS:
        raise ValueError(f"Invalid label {label!r}; expected one of {VALID_WINDOW_LABELS}")
    review_dir.mkdir(parents=True, exist_ok=True)
    p = labels_csv_path(labeller_name, review_dir=review_dir, pool_version=pool_version)
    existing = load_labeller_labels(labeller_name, review_dir=review_dir, pool_version=pool_version)

    new_row = {
        "labeller_name": str(labeller_name).strip(),
        "labeller_rank": str(labeller_rank or "").strip(),
        "window_id": str(window_item["window_id"]),
        "series_id": str(window_item["series_id"]),
        "game_id": str(window_item["game_id"]),
        "t_start": int(window_item["t_start"]),
        "t_end": int(window_item["t_end"]),
        "player_id": str(window_item["player_id"]),
        "player_name": str(window_item["player_name"]),
        "team_name": str(window_item.get("team_name", "")),
        "side": str(window_item.get("side", "")),
        "role": str(window_item["role"]),
        "champion": str(window_item["champion"]),
        "is_overlap": bool(window_item.get("is_overlap", False)),
        "label": str(label),
        "note": str(note or "").strip(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    if existing.empty:
        out_df = pd.DataFrame([new_row])
    else:
        existing = existing[existing["window_id"].astype(str) != str(window_item["window_id"])]
        out_df = pd.concat([existing, pd.DataFrame([new_row])], ignore_index=True)
    out_df.to_csv(p, index=False)
    return p


def load_labeller_rule_reviews(labeller_name: str, review_dir: Path = REVIEW_DIR) -> pd.DataFrame:
    p = rule_review_csv_path(labeller_name, review_dir=review_dir)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


def save_rule_review(
    labeller_name: str,
    labeller_rank: str = "",
    pattern_id: str = "",
    plain_name: str = "",
    verdict: str = "",
    note: str = "",
    review_dir: Path = REVIEW_DIR,
) -> Path:
    """Write or update one rule review verdict in `artifacts/review/rule_review_<name>.csv`."""
    if verdict not in VALID_RULE_VERDICTS:
        raise ValueError(f"Invalid verdict {verdict!r}; expected one of {VALID_RULE_VERDICTS}")
    review_dir.mkdir(parents=True, exist_ok=True)
    p = rule_review_csv_path(labeller_name, review_dir=review_dir)
    existing = load_labeller_rule_reviews(labeller_name, review_dir=review_dir)

    new_row = {
        "labeller_name": str(labeller_name).strip(),
        "labeller_rank": str(labeller_rank or "").strip(),
        "pattern_id": str(pattern_id),
        "plain_name": str(plain_name),
        "verdict": str(verdict),
        "note": str(note or "").strip(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    if existing.empty:
        out_df = pd.DataFrame([new_row])
    else:
        existing = existing[existing["pattern_id"].astype(str) != str(pattern_id)]
        out_df = pd.concat([existing, pd.DataFrame([new_row])], ignore_index=True)
    out_df.to_csv(p, index=False)
    return p


def fleiss_kappa(counts_matrix: np.ndarray) -> float:
    """Compute Fleiss' kappa for an (N_items, K_categories) count matrix where each row has >= 2 raters.

    Handles both fixed and variable number of raters per item (generalized Fleiss' kappa).
    """
    mat = np.asarray(counts_matrix, dtype=float)
    if mat.ndim != 2 or len(mat) == 0:
        return float("nan")
    n_raters_per_item = mat.sum(axis=1)
    valid = n_raters_per_item >= 2
    mat = mat[valid]
    n_i = n_raters_per_item[valid]
    if len(mat) == 0:
        return float("nan")

    # Per-item agreement P_i = (sum_k n_{ik}^2 - n_i) / (n_i * (n_i - 1))
    p_i = (np.sum(mat * mat, axis=1) - n_i) / (n_i * (n_i - 1.0))
    p_bar = float(np.mean(p_i))

    # Category proportions p_k = sum_i n_{ik} / sum_i n_i
    total_ratings = float(np.sum(n_i))
    p_k = np.sum(mat, axis=0) / max(1.0, total_ratings)
    p_e = float(np.sum(p_k * p_k))

    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_bar - 1.0) < 1e-12 else 0.0
    return float((p_bar - p_e) / (1.0 - p_e))


def _subset_agreement(sub_df: pd.DataFrame) -> dict[str, Any]:
    """Compute percentage agreement and Fleiss' kappa on a subset of overlap label rows."""
    cats = ["Mistake", "Fine", "Good play"]
    valid = sub_df[sub_df["label"].isin(cats)].copy()
    if valid.empty:
        return {
            "n_labellers": 0,
            "n_shared_windows": 0,
            "percentage_agreement": float("nan"),
            "fleiss_kappa": float("nan"),
        }
    pivot = (
        valid.groupby(["window_id", "label"], sort=False)["labeller_name"]
        .count()
        .unstack(fill_value=0)
        .reindex(columns=cats, fill_value=0)
    )
    multi = pivot[pivot.sum(axis=1) >= 2]
    if multi.empty:
        return {
            "n_labellers": int(valid["labeller_name"].nunique()),
            "n_shared_windows": 0,
            "percentage_agreement": float("nan"),
            "fleiss_kappa": float("nan"),
        }
    mat = multi.to_numpy(dtype=float)
    n_i = mat.sum(axis=1)
    pair_agree = (np.sum(mat * mat, axis=1) - n_i) / (n_i * (n_i - 1.0))
    pct_agree = float(np.mean(pair_agree))
    kappa = fleiss_kappa(mat)
    return {
        "n_labellers": int(valid["labeller_name"].nunique()),
        "n_shared_windows": int(len(multi)),
        "percentage_agreement": round(pct_agree, 4),
        "fleiss_kappa": round(kappa, 4),
    }


def compute_label_agreement(review_dir: Path = REVIEW_DIR, pool_version: str = POOL_VERSION) -> dict[str, Any]:
    """Step N.6: On the overlap windows, report agreement between labellers
    (percentage agreement and Fleiss' kappa), overall and by rank, plus model value agreement.
    """
    files = sorted(review_dir.glob(f"labels_*{_vsuffix(pool_version)}.csv"))
    if not pool_version:  # legacy files only: skip versioned ones such as labels_x_v2.csv
        files = [f for f in files if not re.search(r"_v\d+\.csv$", f.name)]
    frames = []
    for f in files:
        try:
            df = pd.read_csv(f)
            if not df.empty:
                frames.append(df)
        except Exception:
            pass
    if not frames:
        return {
            "n_label_files": 0,
            "overall": _subset_agreement(pd.DataFrame(columns=["window_id", "label", "labeller_name", "labeller_rank"])),
            "by_rank": {},
        }

    all_labels = pd.concat(frames, ignore_index=True)
    overlap_labels = all_labels[all_labels["is_overlap"].astype(bool)].copy()

    overall = _subset_agreement(overlap_labels)

    by_rank: dict[str, Any] = {}
    if "labeller_rank" in overlap_labels.columns:
        non_empty_ranks = overlap_labels[
            overlap_labels["labeller_rank"].notna()
            & (overlap_labels["labeller_rank"].astype(str).str.strip() != "")
        ]
        for rank_val, grp in non_empty_ranks.groupby("labeller_rank", sort=False):
            by_rank[str(rank_val)] = _subset_agreement(grp)

        # Also group into High ELO (Challenger/GM/Master/Diamond) vs Other ranks if multiple ranks exist
        high_elo = {"Challenger", "Grandmaster", "Master", "Diamond"}
        he_sub = non_empty_ranks[non_empty_ranks["labeller_rank"].isin(high_elo)]
        if he_sub["labeller_name"].nunique() >= 2:
            by_rank["Diamond+_tier_group"] = _subset_agreement(he_sub)

    # Compare human labels with model 60s values from the 300-window pool
    model_comparison: dict[str, Any] = {}
    pool_path = review_dir / f"window_pool_300{_vsuffix(pool_version)}.parquet"
    if pool_path.exists():
        pool = pd.read_parquet(pool_path)
        merged = all_labels.merge(
            pool[["window_id", "value_15s_pts", "value_60s_pts", "value_obj_pts", "hidden_source"]],
            on="window_id",
            how="left",
        )
        for lbl in ("Mistake", "Fine", "Good play"):
            sub = merged[merged["label"] == lbl]
            if len(sub):
                model_comparison[lbl] = {
                    "n_labels": int(len(sub)),
                    "mean_value_15s_pts": round(float(sub["value_15s_pts"].mean()), 3),
                    "mean_value_60s_pts": round(float(sub["value_60s_pts"].mean()), 3),
                    "mean_value_obj_pts": round(float(sub["value_obj_pts"].mean()), 3),
                }

    # "Not macro (fight)" is excluded from kappa (like Skip) but its share per labeller shows filter misses.
    not_macro: dict[str, Any] = {}
    for name, grp in all_labels.groupby("labeller_name", sort=True):
        n_nm = int((grp["label"] == NOT_MACRO_LABEL).sum())
        not_macro[str(name)] = {"n_labels": int(len(grp)), "n_not_macro_fight": n_nm,
                                "share": round(n_nm / len(grp), 4)}

    out = {
        "pool_version": pool_version,
        "n_label_files": len(files),
        "not_macro_fight_by_labeller": not_macro,
        "labellers": sorted(all_labels["labeller_name"].astype(str).unique().tolist()),
        "overall": overall,
        "by_rank": by_rank,
        "model_value_by_human_label": model_comparison,
    }
    (review_dir / f"agreement_summary{_vsuffix(pool_version)}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


RULE_EXAMPLES_PATH = REVIEW_DIR / "rule_examples_nonfight.json"


def build_nonfight_rule_examples(
    wf_path: Path = WINDOW_FEATURES_PATH, out_path: Path = RULE_EXAMPLES_PATH, per_rule: int = 3,
) -> dict[str, Any]:
    """Per rule, the `per_rule` worst-60s-value non-fight-context windows from distinct games.
    Writes {pattern_id: {"examples": [...], "n_matches": int, "n_non_fight": int}} for the Rule Review tab."""
    el = prepare_eligible_windows(pd.read_parquet(wf_path))
    out: dict[str, Any] = {}
    for spec in CANDIDATE_PATTERN_SPECS:
        sub = el.loc[spec["mask_fn"](el)]
        fight = fight_context_mask(sub).to_numpy()
        ok = sub.loc[~fight].sort_values("value_60s_pts", kind="stable").drop_duplicates("game_id").head(per_rule)
        out[spec["pattern_id"]] = {
            "n_matches": int(len(sub)),
            "n_non_fight": int((~fight).sum()),
            "examples": [
                {
                    "player_name": str(r.player_name), "champion": str(r.champion), "role": str(r.role),
                    "game_id": str(r.game_id), "series_id": str(r.series_id), "t_start": int(r.t_start),
                    "value_60s_pts": round(float(r.value_60s_pts), 2),
                    "replay_link": f"?game_id={r.game_id}&t={int(r.t_start)}&series_id={r.series_id}",
                }
                for r in ok.itertuples(index=False)
            ],
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    pool = build_or_load_window_pool()
    print(f"Pool size: {len(pool)} (overlap={int(pool['is_overlap'].sum())}, unique={int((~pool['is_overlap']).sum())})")
    print("Strata counts:", pool["hidden_source"].value_counts().to_dict())
    ag = compute_label_agreement()
    print("Agreement summary:", json.dumps(ag, indent=2))
