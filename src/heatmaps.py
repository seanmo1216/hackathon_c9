"""Task 4.5: Position heatmap differences per player vs role average by phase (0-14, 14-25, 25+ min).

Normalizes coordinates by reflecting Red-side coordinates across the river diagonal
`(x_norm, y_norm) = (15000 - y, 15000 - x)` so that for both Blue and Red sides:
- Own base is near `(0, 0)` and enemy base is near `(15000, 15000)`
- Top lane is `(x_norm < y_norm)`, Mid lane is `(x_norm ≈ y_norm)`, Bot lane is `(x_norm > y_norm)`.

For each `(player_id, role, game_phase)` and 15x15 grid cell `(gx, gy)` (1000x1000 units):
- Computes player occupancy share `player_freq`, role average share `role_freq`, and `freq_diff = player_freq - role_freq`
- Computes `mean_value` (`WP(end) - WP(start)`) and `mean_value_pts` per cell
- Links top cells to concrete replay moments (`?game_id=<uuid>&t=<t_start>&series_id=<series_id>`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.replay import MAP_MAX  # noqa: E402
from src.config import ARTIFACTS_DIR  # noqa: E402
from src.window_features import WINDOW_FEATURES_PATH  # noqa: E402

GRID_BINS = 15
CELL_SIZE = MAP_MAX / GRID_BINS  # 1000.0 units
HEATMAPS_DIR = ARTIFACTS_DIR / "heatmaps"
HEATMAPS_PARQUET = HEATMAPS_DIR / "player_heatmaps.parquet"
TOP_CELLS_CSV = HEATMAPS_DIR / "top_heatmap_cells.csv"
HEATMAP_REPORT_MD = HEATMAPS_DIR / "heatmap_report.md"

PHASES: tuple[str, ...] = ("early_0_14", "mid_14_25", "late_25_plus")
PHASE_LABELS: dict[str, str] = {
    "early_0_14": "0–14 min",
    "mid_14_25": "14–25 min",
    "late_25_plus": "25+ min",
}


def normalize_side_coords(x: np.ndarray, y: np.ndarray, side: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reflect Red-side coordinates across the river diagonal `x + y = 15000`.

    Preserves Top/Mid/Bot lane geometry while mapping own fountain to `(0, 0)` and
    enemy fountain to `(15000, 15000)` for both Blue and Red sides.
    """
    is_blue = side == "blue"
    x_norm = np.where(is_blue, x, MAP_MAX - y)
    y_norm = np.where(is_blue, y, MAP_MAX - x)
    return np.clip(x_norm, 0.0, MAP_MAX - 1e-3), np.clip(y_norm, 0.0, MAP_MAX - 1e-3)


def compute_player_heatmaps(
    wf_df: pd.DataFrame,
    grid_bins: int = GRID_BINS,
    min_player_phase_windows: int = 20,
    min_cell_windows: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-player vs role-average heatmap cells by phase and attach replay deep links."""
    mask = wf_df["alive"].astype(bool) & (~wf_df["position_unknown"].astype(bool))
    base_cols = [
        "game_id", "series_id", "t_start", "player_id", "player_name",
        "team_id", "side", "role", "game_phase", "x", "y",
        "map_zone", "value", "value_pts",
    ]
    for extra in ("value_60s_pts", "value_obj_pts"):
        if extra in wf_df.columns:
            base_cols.append(extra)
    df = wf_df.loc[mask, base_cols].copy()
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    if "value_60s_pts" not in df.columns:
        df["value_60s_pts"] = df["value_pts"]
    if "value_obj_pts" not in df.columns:
        df["value_obj_pts"] = df["value_pts"]
    df["player_name"] = df["player_name"].astype(str).str.strip()

    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)
    side = df["side"].astype(str).to_numpy()
    x_norm, y_norm = normalize_side_coords(x, y, side)

    cell_size = MAP_MAX / float(grid_bins)
    gx = np.clip((x_norm // cell_size).astype(int), 0, grid_bins - 1)
    gy = np.clip((y_norm // cell_size).astype(int), 0, grid_bins - 1)
    df["gx"] = gx
    df["gy"] = gy
    df["cell_x_center"] = (gx + 0.5) * cell_size
    df["cell_y_center"] = (gy + 0.5) * cell_size

    # Role-phase totals & cell averages
    role_totals = (
        df.groupby(["role", "game_phase"], as_index=False)
        .agg(role_total_windows=("value", "size"))
    )
    role_cells = (
        df.groupby(["role", "game_phase", "gx", "gy"], as_index=False)
        .agg(
            role_cell_windows=("value", "size"),
            role_mean_value=("value", "mean"),
            role_mean_value_pts=("value_pts", "mean"),
        )
        .merge(role_totals, on=["role", "game_phase"], how="left")
    )
    role_cells["role_freq"] = role_cells["role_cell_windows"] / role_cells["role_total_windows"]

    # Player-role-phase totals & cell stats
    player_totals = (
        df.groupby(["player_id", "player_name", "role", "game_phase"], as_index=False)
        .agg(
            player_total_windows=("value", "size"),
            n_games=("game_id", "nunique"),
        )
    )
    player_totals = player_totals[player_totals["player_total_windows"] >= min_player_phase_windows]

    # Pick representative replay links per (player_id, role, game_phase, gx, gy):
    # sort by value ascending so negative-value moments come first
    df_sorted = df.sort_values(["value", "game_id", "t_start"], kind="stable")
    df_sorted["replay_link"] = (
        "?game_id=" + df_sorted["game_id"].astype(str)
        + "&t=" + df_sorted["t_start"].astype(str)
        + "&series_id=" + df_sorted["series_id"].astype(str)
    )
    link_agg = (
        df_sorted.groupby(["player_id", "role", "game_phase", "gx", "gy"], as_index=False)
        .agg(
            top_replay_link=("replay_link", "first"),
            worst_window_value_pts=("value_pts", "first"),
            best_replay_link=("replay_link", "last"),
            best_window_value_pts=("value_pts", "last"),
            example_links=("replay_link", lambda s: " | ".join(list(s[:3]))),
            dominant_zone=("map_zone", lambda s: str(s.mode().iloc[0]) if len(s) else ""),
        )
    )

    player_cells = (
        df.groupby(["player_id", "player_name", "role", "game_phase", "gx", "gy"], as_index=False)
        .agg(
            player_cell_windows=("value", "size"),
            mean_value=("value", "mean"),
            mean_value_pts=("value_pts", "mean"),
            mean_value_60s_pts=("value_60s_pts", "mean"),
            mean_value_obj_pts=("value_obj_pts", "mean"),
            sd_value_pts=("value_pts", "std"),
            cell_x_center=("cell_x_center", "first"),
            cell_y_center=("cell_y_center", "first"),
        )
        .merge(player_totals, on=["player_id", "player_name", "role", "game_phase"], how="inner")
        .merge(
            role_cells[["role", "game_phase", "gx", "gy", "role_cell_windows", "role_total_windows", "role_freq", "role_mean_value_pts"]],
            on=["role", "game_phase", "gx", "gy"],
            how="left",
        )
        .merge(link_agg, on=["player_id", "role", "game_phase", "gx", "gy"], how="left")
    )

    player_cells["sd_value_pts"] = player_cells["sd_value_pts"].fillna(0.0)
    player_cells["player_freq"] = player_cells["player_cell_windows"] / player_cells["player_total_windows"]
    player_cells["freq_diff"] = player_cells["player_freq"] - player_cells["role_freq"]
    player_cells["freq_diff_pct"] = player_cells["freq_diff"] * 100.0
    player_cells["value_diff_vs_role_pts"] = player_cells["mean_value_pts"] - player_cells["role_mean_value_pts"]

    # Top actionable on-map cells: player occupies the cell more than role average (`freq_diff > 0`),
    # has enough observations (`player_cell_windows >= min_cell_windows`), and is outside own fountain/base
    not_own_base = (player_cells["dominant_zone"] != "own_base") & (
        ~((player_cells["gx"] <= 1) & (player_cells["gy"] <= 1))
    )
    top_cells = player_cells[
        not_own_base
        & (player_cells["player_cell_windows"] >= min_cell_windows)
        & (player_cells["freq_diff"] > 0.002)
    ].copy()
    # Rank by negative impact score: excess frequency * negative mean value
    top_cells["excess_windows"] = top_cells["freq_diff"] * top_cells["player_total_windows"]
    top_cells["cum_wp_cost_pts"] = top_cells["player_cell_windows"] * top_cells["mean_value_pts"]
    top_cells = top_cells.sort_values(["cum_wp_cost_pts", "freq_diff"], ascending=[True, False]).reset_index(drop=True)

    return player_cells, top_cells


def plot_player_phase_heatmaps(
    player_cells: pd.DataFrame,
    wf_df: pd.DataFrame,
    player_names: list[str] | None = None,
    out_dir: Path | None = None,
    grid_bins: int = GRID_BINS,
) -> list[Path]:
    """Render 3-panel (0-14, 14-25, 25+ min) occupancy-difference & value heatmaps for selected players."""
    plots_dir = (Path(out_dir) if out_dir else HEATMAPS_DIR) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    if not player_names:
        # Default: Cloud9 Kia players if present, else top 5 most-active players
        c9_Default = ["Thanatos", "Blaber", "Loki", "Zven", "Vulcan"]
        avail = set(player_cells["player_name"].unique())
        picked = [p for p in c9_Default if p in avail]
        if not picked:
            picked = list(
                player_cells.groupby("player_name")["player_cell_windows"]
                .sum()
                .sort_values(ascending=False)
                .head(5)
                .index
            )
        player_names = picked

    # Precompute full role grids (role, phase) -> 2D array of role_freq
    mask = wf_df["alive"].astype(bool) & (~wf_df["position_unknown"].astype(bool))
    sub = wf_df.loc[mask, ["role", "game_phase", "side", "x", "y"]].copy()
    xn, yn = normalize_side_coords(
        sub["x"].to_numpy(dtype=float),
        sub["y"].to_numpy(dtype=float),
        sub["side"].astype(str).to_numpy(),
    )
    cs = MAP_MAX / float(grid_bins)
    sub["gx"] = np.clip((xn // cs).astype(int), 0, grid_bins - 1)
    sub["gy"] = np.clip((yn // cs).astype(int), 0, grid_bins - 1)

    role_grids: dict[tuple[str, str], np.ndarray] = {}
    for (r, ph), grp in sub.groupby(["role", "game_phase"]):
        mat = np.zeros((grid_bins, grid_bins), dtype=float)
        cnts = grp.groupby(["gy", "gx"]).size()
        for (iy, ix), c in cnts.items():
            mat[int(iy), int(ix)] = float(c)
        if mat.sum() > 0:
            mat /= mat.sum()
        role_grids[(str(r), str(ph))] = mat

    paths: list[Path] = []
    for pname in player_names:
        p_df = player_cells[player_cells["player_name"] == pname]
        if p_df.empty:
            continue
        role = str(p_df.groupby("role")["player_cell_windows"].sum().idxmax())
        p_df = p_df[p_df["role"] == role]

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
        for ax, ph in zip(axes, PHASES):
            r_mat = role_grids.get((role, ph), np.zeros((grid_bins, grid_bins), dtype=float))
            p_mat = np.zeros((grid_bins, grid_bins), dtype=float)
            ph_rows = p_df[p_df["game_phase"] == ph]
            for row in ph_rows.itertuples(index=False):
                p_mat[int(row.gy), int(row.gx)] = float(row.player_freq)
            diff_pct = (p_mat - r_mat) * 100.0
            im = ax.imshow(
                diff_pct,
                origin="lower",
                extent=[0, MAP_MAX, 0, MAP_MAX],
                cmap="coolwarm",
                vmin=-3.0,
                vmax=3.0,
            )
            # Annotate top negative-value over-occupied cell in this phase
            cand = ph_rows[(ph_rows["freq_diff"] > 0.002) & (ph_rows["player_cell_windows"] >= 3)]
            if not cand.empty:
                worst = cand.sort_values("mean_value_pts").iloc[0]
                ax.scatter([worst["cell_x_center"]], [worst["cell_y_center"]], c="yellow", edgecolors="black", s=70, zorder=5)
                ax.annotate(
                    f"{worst['mean_value_pts']:+.1f} pts\n(n={int(worst['player_cell_windows'])})",
                    (worst["cell_x_center"], worst["cell_y_center"]),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                    fontsize=7.5,
                    weight="bold",
                    color="black",
                    bbox=dict(boxstyle="round,pad=0.2", fc="yellow", alpha=0.85),
                )
            ax.set_title(f"{pname} ({role.upper()}) — {PHASE_LABELS[ph]}")
            ax.set_xlabel("side-norm X (0=own base)")
            ax.set_ylabel("side-norm Y (15000=enemy base)")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="occ diff vs role (%)")

        fig.suptitle(f"Position Heatmap Diff vs {role.upper()} Role Average: {pname} (associations, not causal)", fontsize=12)
        fig.tight_layout()
        out_p = plots_dir / f"heatmap_{pname.lower()}_{role}.png"
        fig.savefig(out_p, dpi=120)
        plt.close(fig)
        paths.append(out_p)
    return paths


def write_heatmap_report(
    player_cells: pd.DataFrame,
    top_cells: pd.DataFrame,
    plot_paths: list[Path],
    path: Path = HEATMAP_REPORT_MD,
) -> None:
    lines = [
        "# Task 4.5 — Player vs Role-Average Position Heatmap Differences by Phase",
        "",
        "Coordinates are side-normalized across the river diagonal (`(x, y)` on Blue; `(15000 - y, 15000 - x)` on Red) "
        "into a `15 × 15` grid (`1,000 × 1,000` game units per cell) across three phases (`0–14 min`, `14–25 min`, `25+ min`).",
        "All values are associations with held-out 15 s win-probability changes (`WP(end) - WP(start)`), not causal claims.",
        "",
        f"- **Player-phase-cell rows:** `{len(player_cells):,}`",
        f"- **Over-occupied candidate cells (`freq_diff > +0.2%`, `n >= 3`):** `{len(top_cells):,}`",
        f"- **Generated player heatmap plots:** `{len(plot_paths)}` ({', '.join(f'`{p.name}`' for p in plot_paths)})",
        "",
        "## 1. Top 15 Over-Occupied Negative-Value Cells Across Corpus (with Replay Deep Links)",
        "",
        "| # | Player | Role | Phase | Cell `(gx, gy)` | Zone | Count (`n`) | Occ vs Role (`%`) | Mean Value (WP pts) | Worst Window Link |",
        "|---:|---|---|---|---|---|---:|---:|---:|---|",
    ]
    top15 = top_cells[top_cells["player_cell_windows"] >= 8].head(15)
    if top15.empty:
        top15 = top_cells.head(15)
    for idx, r in enumerate(top15.itertuples(index=False), 1):
        lines.append(
            f"| {idx} | **{r.player_name}** | `{r.role}` | `{PHASE_LABELS.get(r.game_phase, r.game_phase)}` | "
            f"`({int(r.gx)}, {int(r.gy)})` | `{r.dominant_zone}` | {int(r.player_cell_windows)} | "
            f"`{r.freq_diff_pct:+.2f}%` (`{r.player_freq*100:.1f}%` vs `{r.role_freq*100:.1f}%`) | "
            f"**{r.mean_value_pts:+.2f}** | `{r.top_replay_link}` |"
        )

    c9_names = ["Thanatos", "Blaber", "Loki", "Zven", "Vulcan"]
    c9_sub = top_cells[
        top_cells["player_name"].isin(c9_names) & (top_cells["player_cell_windows"] >= 5)
    ].sort_values("mean_value_pts")
    if not c9_sub.empty:
        lines += [
            "",
            "## 2. Cloud9 Kia Player Heatmap Highlights (Over-Occupied Cells Associated with Lower WP)",
            "",
            "| Player | Role | Phase | Cell `(gx, gy)` | Zone | `n` | Occ Diff vs Role | Mean Value (WP pts) | Replay Deep Link |",
            "|---|---|---|---|---|---:|---:|---:|---|",
        ]
        for pname in c9_names:
            p_rows = c9_sub[c9_sub["player_name"] == pname].head(3)
            for r in p_rows.itertuples(index=False):
                lines.append(
                    f"| **{r.player_name}** | `{r.role}` | `{PHASE_LABELS.get(r.game_phase, r.game_phase)}` | "
                    f"`({int(r.gx)}, {int(r.gy)})` | `{r.dominant_zone}` | {int(r.player_cell_windows)} | "
                    f"`{r.freq_diff_pct:+.2f}%` | **{r.mean_value_pts:+.2f}** | `{r.top_replay_link}` |"
                )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_all(
    series_ids: list[str] | None = None,
    window_features_path: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    wf_file = Path(window_features_path) if window_features_path else WINDOW_FEATURES_PATH
    out = Path(out_dir) if out_dir else HEATMAPS_DIR
    out.mkdir(parents=True, exist_ok=True)

    cols = [
        "game_id", "series_id", "t_start", "player_id", "player_name",
        "team_id", "side", "role", "game_phase", "x", "y",
        "alive", "position_unknown", "map_zone", "value", "value_pts",
        "value_60s_pts", "value_obj_pts",
    ]
    wf_df = pd.read_parquet(wf_file, columns=cols)
    if series_ids is not None:
        s_set = {str(s) for s in series_ids}
        wf_df = wf_df[wf_df["series_id"].astype(str).isin(s_set)].reset_index(drop=True)

    min_pw = 5 if series_ids is not None else 20
    min_cw = 2 if series_ids is not None else 3
    player_cells, top_cells = compute_player_heatmaps(
        wf_df, min_player_phase_windows=min_pw, min_cell_windows=min_cw
    )

    if series_ids is None:
        player_cells.to_parquet(out / "player_heatmaps.parquet", index=False)
        top_cells.to_csv(out / "top_heatmap_cells.csv", index=False)
        plots = plot_player_phase_heatmaps(player_cells, wf_df, out_dir=out)
        write_heatmap_report(player_cells, top_cells, plots, out / "heatmap_report.md")
    else:
        plots = []

    return {
        "n_player_cells": int(len(player_cells)),
        "n_top_cells": int(len(top_cells)),
        "n_players": int(player_cells["player_id"].nunique()) if not player_cells.empty else 0,
        "n_plots": len(plots),
        "sample_top_link": str(top_cells["top_replay_link"].iloc[0]) if not top_cells.empty else "",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", nargs="*", help="Optional series IDs for small subset run")
    args = ap.parse_args()
    res = run_all(series_ids=args.series)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
