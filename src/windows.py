"""Task 4.1: 15 s windows per player and window values from team-perspective WP.

For each player and 15 s window [t_start, t_end = t_start + 15]:
- From Blue player's team view: wp_start = wp_blue(t_start), wp_end = wp_blue(t_end)
- From Red player's team view:  wp_start = 1 - wp_blue(t_start), wp_end = 1 - wp_blue(t_end)
- value = wp_end - wp_start  (in probability units; value_pts = 100 * value in WP points)

Also computes 30 s forward WP change (delta_wp_30s = wp(t_start + 30) - wp(t_start))
for downstream value-guided discovery (Task 4.6), and reports the distribution of
window values (mean, sd, percentiles) plus the mean absolute WP change between
consecutive 3 s rows.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR

WINDOW_S = 15
HORIZON_30S = 30
DEFAULT_STRIDE_S = 15
OOF_PATH = ARTIFACTS_DIR / "wp_model" / "oof_predictions.parquet"
WINDOWS_PATH = ARTIFACTS_DIR / "windows.parquet"
SUMMARY_PATH = ARTIFACTS_DIR / "windows_summary.json"
REPORT_PATH = ARTIFACTS_DIR / "windows_report.md"


def build_series_windows(
    states_3s: pd.DataFrame,
    oof_series: pd.DataFrame,
    window_s: int = WINDOW_S,
    stride_s: int = DEFAULT_STRIDE_S,
) -> pd.DataFrame:
    """Build 15 s player windows for all games in one series."""
    if states_3s.empty or oof_series.empty:
        return pd.DataFrame()

    wp_cols = ["game_id", "t_seconds", "wp_pred", "blue_won", "series_id"]
    oof_sub = oof_series[wp_cols].drop_duplicates(["game_id", "t_seconds"]).copy()

    # Select window start timestamps on the requested stride
    if stride_s == 15:
        starts_mask = (oof_sub["t_seconds"] % 15) == 0
    elif stride_s == 3:
        starts_mask = pd.Series(True, index=oof_sub.index)
    else:
        starts_mask = ((oof_sub["t_seconds"] - 3) % stride_s) == 0

    starts = oof_sub.loc[starts_mask].rename(
        columns={"t_seconds": "t_start", "wp_pred": "wp_blue_start"}
    )
    ends = oof_sub[["game_id", "t_seconds", "wp_pred"]].rename(
        columns={"t_seconds": "t_end", "wp_pred": "wp_blue_end"}
    )
    ends_30 = oof_sub[["game_id", "t_seconds", "wp_pred"]].copy()
    ends_30["t_start"] = ends_30["t_seconds"] - HORIZON_30S
    ends_30 = ends_30[["game_id", "t_start", "wp_pred"]].rename(
        columns={"wp_pred": "wp_blue_end_30s"}
    )

    starts["t_end"] = starts["t_start"] + int(window_s)
    team_win = starts.merge(ends, on=["game_id", "t_end"], how="inner")
    if team_win.empty:
        return pd.DataFrame()
    team_win = team_win.merge(ends_30, on=["game_id", "t_start"], how="left")

    player_cols = [
        "game_id", "t_seconds", "player_id", "player_name",
        "team_id", "side", "role", "champion",
    ]
    st_sub = states_3s[player_cols].rename(columns={"t_seconds": "t_start"})
    merged = st_sub.merge(team_win, on=["game_id", "t_start"], how="inner")
    if merged.empty:
        return pd.DataFrame()

    merged = merged.sort_values(["game_id", "t_start", "side", "role", "player_id"]).reset_index(drop=True)
    is_blue = (merged["side"] == "blue").to_numpy()

    wp_b_start = merged["wp_blue_start"].to_numpy(dtype=float)
    wp_b_end = merged["wp_blue_end"].to_numpy(dtype=float)
    wp_b_30 = merged["wp_blue_end_30s"].to_numpy(dtype=float)
    blue_won = merged["blue_won"].to_numpy(dtype=int)

    wp_start = np.where(is_blue, wp_b_start, 1.0 - wp_b_start)
    wp_end = np.where(is_blue, wp_b_end, 1.0 - wp_b_end)
    value = wp_end - wp_start
    wp_end_30s = np.where(is_blue, wp_b_30, 1.0 - wp_b_30)
    delta_wp_30s = wp_end_30s - wp_start
    team_won = np.where(is_blue, blue_won, 1 - blue_won)

    out = pd.DataFrame({
        "game_id": merged["game_id"].to_numpy(),
        "series_id": merged["series_id"].astype(str).to_numpy(),
        "t_start": merged["t_start"].astype(int).to_numpy(),
        "t_end": merged["t_end"].astype(int).to_numpy(),
        "player_id": merged["player_id"].astype(str).to_numpy(),
        "player_name": merged["player_name"].astype(str).to_numpy(),
        "team_id": merged["team_id"].astype(str).to_numpy(),
        "side": merged["side"].astype(str).to_numpy(),
        "role": merged["role"].astype(str).to_numpy(),
        "champion": merged["champion"].astype(str).to_numpy(),
        "wp_start": wp_start,
        "wp_end": wp_end,
        "value": value,
        "value_pts": value * 100.0,
        "wp_end_30s": wp_end_30s,
        "delta_wp_30s": delta_wp_30s,
        "team_won": team_won,
    })
    return out


def _distribution_stats(arr: np.ndarray) -> dict[str, float]:
    clean = arr[np.isfinite(arr)]
    if len(clean) == 0:
        return {}
    pcts = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    q = np.percentile(clean, pcts)
    res: dict[str, float] = {
        "count": int(len(clean)),
        "mean": float(np.mean(clean)),
        "sd": float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0,
        "mean_abs": float(np.mean(np.abs(clean))),
        "min": float(np.min(clean)),
    }
    for p, val in zip(pcts, q):
        res[f"p{p:02d}"] = float(val)
    res["max"] = float(np.max(clean))
    return res


def compute_consecutive_3s_wp_noise(oof_df: pd.DataFrame) -> dict[str, Any]:
    """Compute consecutive 3 s WP change statistics across all games."""
    df = oof_df[["game_id", "t_seconds", "wp_pred"]].drop_duplicates(["game_id", "t_seconds"]).sort_values(
        ["game_id", "t_seconds"], kind="stable"
    )
    dt = df.groupby("game_id", sort=False)["t_seconds"].diff()
    dwp = df.groupby("game_id", sort=False)["wp_pred"].diff()
    valid = (dt == 3).to_numpy()
    diffs = dwp.to_numpy(dtype=float)[valid]
    abs_diffs = np.abs(diffs)
    return {
        "n_consecutive_3s_pairs": int(len(diffs)),
        "mean_wp_change_3s": float(np.mean(diffs)),
        "sd_wp_change_3s": float(np.std(diffs, ddof=1)),
        "mean_abs_wp_change_3s": float(np.mean(abs_diffs)),
        "mean_abs_wp_change_3s_pts": float(np.mean(abs_diffs) * 100.0),
        "sd_wp_change_3s_pts": float(np.std(diffs, ddof=1) * 100.0),
        "signed_distribution": _distribution_stats(diffs),
        "signed_distribution_pts": _distribution_stats(diffs * 100.0),
        "abs_distribution": _distribution_stats(abs_diffs),
        "abs_distribution_pts": _distribution_stats(abs_diffs * 100.0),
    }


def compute_team_window_stats(oof_df: pd.DataFrame, window_s: int = WINDOW_S) -> dict[str, Any]:
    """Compute 15 s window value distribution for both stride=15s and stride=3s on oof_df."""
    df = oof_df[["game_id", "t_seconds", "wp_pred"]].drop_duplicates(["game_id", "t_seconds"]).sort_values(
        ["game_id", "t_seconds"], kind="stable"
    )
    end_lookup = df.rename(columns={"t_seconds": "t_end", "wp_pred": "wp_end"})
    df_with_end = df.assign(t_end=df["t_seconds"] + window_s).merge(
        end_lookup, on=["game_id", "t_end"], how="inner"
    )
    delta_blue_all = (df_with_end["wp_end"] - df_with_end["wp_pred"]).to_numpy(dtype=float)
    player_sym_all = np.concatenate([delta_blue_all, -delta_blue_all])

    sub_15 = df_with_end[(df_with_end["t_seconds"] % 15) == 0]
    delta_blue_15 = (sub_15["wp_end"] - sub_15["wp_pred"]).to_numpy(dtype=float)
    player_sym_15 = np.concatenate([delta_blue_15, -delta_blue_15])

    return {
        "stride_15s_blue_team": _distribution_stats(delta_blue_15),
        "stride_15s_blue_team_pts": _distribution_stats(delta_blue_15 * 100.0),
        "stride_15s_all_players_pts": _distribution_stats(player_sym_15 * 100.0),
        "stride_3s_blue_team": _distribution_stats(delta_blue_all),
        "stride_3s_blue_team_pts": _distribution_stats(delta_blue_all * 100.0),
        "stride_3s_all_players_pts": _distribution_stats(player_sym_all * 100.0),
    }


def summarize_windows(windows_df: pd.DataFrame, oof_df: pd.DataFrame) -> dict[str, Any]:
    val = windows_df["value"].to_numpy(dtype=float)
    val_pts = windows_df["value_pts"].to_numpy(dtype=float)
    blue_val = windows_df.loc[windows_df["side"] == "blue", "value"].to_numpy(dtype=float)
    red_val = windows_df.loc[windows_df["side"] == "red", "value"].to_numpy(dtype=float)
    return {
        "n_player_windows": int(len(windows_df)),
        "n_games": int(windows_df["game_id"].nunique()),
        "n_series": int(windows_df["series_id"].nunique()),
        "n_players": int(windows_df["player_id"].nunique()),
        "mean_value": float(np.mean(val)),
        "mean_value_pts": float(np.mean(val_pts)),
        "mean_value_blue": float(np.mean(blue_val)),
        "mean_value_red": float(np.mean(red_val)),
        "mean_value_blue_pts": float(np.mean(blue_val) * 100.0),
        "mean_value_red_pts": float(np.mean(red_val) * 100.0),
        "window_value_distribution": _distribution_stats(val),
        "window_value_distribution_pts": _distribution_stats(val_pts),
        "consecutive_3s_noise": compute_consecutive_3s_wp_noise(oof_df),
        "team_window_comparison": compute_team_window_stats(oof_df),
    }


def write_windows_report(summary: dict[str, Any], path: Path = REPORT_PATH) -> None:
    d_prob = summary["window_value_distribution"]
    d_pts = summary["window_value_distribution_pts"]
    n3 = summary["consecutive_3s_noise"]
    n3_abs_pts = n3["abs_distribution_pts"]
    tw = summary["team_window_comparison"]
    s3_pts = tw["stride_3s_all_players_pts"]

    lines = [
        "# Task 4.1 — 15 s Player Windows and Value Distribution Report",
        "",
        f"- **Series:** `{summary['n_series']}` | **Games:** `{summary['n_games']}` | "
        f"**Players:** `{summary['n_players']}` | **Player windows (15 s stride):** `{summary['n_player_windows']:,}`",
        f"- **Overall mean window value:** `{summary['mean_value']:+.6f}` (`{summary['mean_value_pts']:+.4f}` WP pts)",
        f"- **Blue-side mean window value:** `{summary['mean_value_blue']:+.6f}` (`{summary['mean_value_blue_pts']:+.4f}` WP pts)",
        f"- **Red-side mean window value:** `{summary['mean_value_red']:+.6f}` (`{summary['mean_value_red_pts']:+.4f}` WP pts)",
        "",
        "## 1. Distribution of 15 s Window Values (`value = WP(end) - WP(start)`)",
        "",
        "| Metric | Probability (`[-1, 1]`) | WP Points (`× 100`, stride=15s) | WP Points (`× 100`, stride=3s) |",
        "|---|---:|---:|---:|",
        f"| Count (player-windows) | {d_prob['count']:,} | {d_pts['count']:,} | {s3_pts['count']:,} × 5 |",
        f"| Mean | {d_prob['mean']:+.6f} | {d_pts['mean']:+.4f} | {s3_pts['mean']:+.4f} |",
        f"| SD (std) | {d_prob['sd']:.6f} | {d_pts['sd']:.4f} | {s3_pts['sd']:.4f} |",
        f"| Mean `|value|` | {d_prob['mean_abs']:.6f} | {d_pts['mean_abs']:.4f} | {s3_pts['mean_abs']:.4f} |",
        f"| Min | {d_prob['min']:+.6f} | {d_pts['min']:+.4f} | {s3_pts['min']:+.4f} |",
        f"| p01 (1st pct) | {d_prob['p01']:+.6f} | {d_pts['p01']:+.4f} | {s3_pts['p01']:+.4f} |",
        f"| p05 (5th pct) | {d_prob['p05']:+.6f} | {d_pts['p05']:+.4f} | {s3_pts['p05']:+.4f} |",
        f"| p10 (10th pct) | {d_prob['p10']:+.6f} | {d_pts['p10']:+.4f} | {s3_pts['p10']:+.4f} |",
        f"| p25 (25th pct) | {d_prob['p25']:+.6f} | {d_pts['p25']:+.4f} | {s3_pts['p25']:+.4f} |",
        f"| p50 (Median) | {d_prob['p50']:+.6f} | {d_pts['p50']:+.4f} | {s3_pts['p50']:+.4f} |",
        f"| p75 (75th pct) | {d_prob['p75']:+.6f} | {d_pts['p75']:+.4f} | {s3_pts['p75']:+.4f} |",
        f"| p90 (90th pct) | {d_prob['p90']:+.6f} | {d_pts['p90']:+.4f} | {s3_pts['p90']:+.4f} |",
        f"| p95 (95th pct) | {d_prob['p95']:+.6f} | {d_pts['p95']:+.4f} | {s3_pts['p95']:+.4f} |",
        f"| p99 (99th pct) | {d_prob['p99']:+.6f} | {d_pts['p99']:+.4f} | {s3_pts['p99']:+.4f} |",
        f"| Max | {d_prob['max']:+.6f} | {d_pts['max']:+.4f} | {s3_pts['max']:+.4f} |",
        "",
        "## 2. Consecutive 3 s Row WP Change (`|WP(t+3) - WP(t)|`) — Noise Check",
        "",
        f"- **Consecutive 3 s pairs evaluated:** `{n3['n_consecutive_3s_pairs']:,}`",
        f"- **Mean `|WP(t+3) - WP(t)|`:** `{n3['mean_abs_wp_change_3s']:.6f}` (`{n3['mean_abs_wp_change_3s_pts']:.4f}` WP pts)",
        f"- **Signed SD of `WP(t+3) - WP(t)`:** `{n3['sd_wp_change_3s']:.6f}` (`{n3['sd_wp_change_3s_pts']:.4f}` WP pts)",
        f"- **Percentiles of `|WP(t+3) - WP(t)|` (WP pts):** "
        f"p50 = `{n3_abs_pts['p50']:.4f}`, p75 = `{n3_abs_pts['p75']:.4f}`, "
        f"p90 = `{n3_abs_pts['p90']:.4f}`, p95 = `{n3_abs_pts['p95']:.4f}`, "
        f"p99 = `{n3_abs_pts['p99']:.4f}`, max = `{n3_abs_pts['max']:.4f}`",
        "",
        "Values represent held-out out-of-fold win probability associations, not causal effects.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _worker_series(args: tuple[str, str, pd.DataFrame, int, int]) -> pd.DataFrame:
    sid, art_str, oof_series, window_s, stride_s = args
    st_path = Path(art_str) / "states_3s" / f"{sid}.parquet"
    if not st_path.exists():
        return pd.DataFrame()
    states_3s = pd.read_parquet(st_path)
    return build_series_windows(states_3s, oof_series, window_s=window_s, stride_s=stride_s)


def run_all(
    series_ids: list[str] | None = None,
    artifacts_dir: Path | None = None,
    oof_path: Path | None = None,
    out_path: Path | None = None,
    window_s: int = WINDOW_S,
    stride_s: int = DEFAULT_STRIDE_S,
    workers: int = 8,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    art = Path(artifacts_dir) if artifacts_dir else ARTIFACTS_DIR
    oof_file = Path(oof_path) if oof_path else OOF_PATH
    oof = pd.read_parquet(oof_file)
    oof["series_id"] = oof["series_id"].astype(str)
    if series_ids is not None:
        s_set = {str(s) for s in series_ids}
        oof = oof[oof["series_id"].isin(s_set)].reset_index(drop=True)

    by_series = {str(sid): grp for sid, grp in oof.groupby("series_id", sort=True)}
    tasks = [(sid, str(art), grp, window_s, stride_s) for sid, grp in by_series.items()]

    if len(tasks) <= 4 or workers <= 1:
        parts = [_worker_series(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_worker_series, tasks, chunksize=8))

    windows_df = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    summary = summarize_windows(windows_df, oof)

    if series_ids is None:
        target_parquet = Path(out_path) if out_path else WINDOWS_PATH
        target_parquet.parent.mkdir(parents=True, exist_ok=True)
        windows_df.to_parquet(target_parquet, index=False)
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        write_windows_report(summary, REPORT_PATH)
    elif out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        windows_df.to_parquet(out_path, index=False)

    return windows_df, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", nargs="*", help="Optional series IDs for small subset run")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    df, summary = run_all(series_ids=args.series, workers=args.workers)
    print(
        json.dumps(
            {
                "n_player_windows": len(df),
                "n_games": summary["n_games"],
                "mean_value": summary["mean_value"],
                "mean_value_pts": summary["mean_value_pts"],
                "mean_value_blue_pts": summary["mean_value_blue_pts"],
                "window_value_distribution_pts": summary["window_value_distribution_pts"],
                "mean_abs_wp_change_3s_pts": summary["consecutive_3s_noise"]["mean_abs_wp_change_3s_pts"],
                "sd_wp_change_3s_pts": summary["consecutive_3s_noise"]["sd_wp_change_3s_pts"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
