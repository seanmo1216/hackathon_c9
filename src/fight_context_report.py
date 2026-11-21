"""Report-only: how much of each detected behaviour (artifacts/actions.parquet) is fight context.
Run: python -m src.fight_context_report  -> artifacts/fight_context_report.md. Does not change detectors/habits."""
from __future__ import annotations

import pandas as pd

from src.config import ARTIFACTS_DIR
from src.detectors import ACTIONS_PATH
from src.discovery import prepare_eligible_windows
from src.fight_context import LOOKBACK_S, NEAR_UNITS, WIPE_DEATHS, fight_context_mask
from src.window_features import WINDOW_FEATURES_PATH

REPORT_PATH = ARTIFACTS_DIR / "fight_context_report.md"


def build_report() -> str:
    a = pd.read_parquet(ACTIONS_PATH)
    a["fight"] = fight_context_mask(a).to_numpy()
    rows = []
    for act, g in a.groupby("action_type", sort=True):
        f, nf = g[g["fight"]], g[~g["fight"]]
        rows.append(
            f"| {act} | {len(g):,} | {len(f):,} | {len(f) / len(g):.1%} | "
            f"{f['value_60s_pts'].mean():+.2f} | {nf['value_60s_pts'].mean():+.2f} |"
        )
    el = prepare_eligible_windows(pd.read_parquet(WINDOW_FEATURES_PATH))
    el["fight"] = fight_context_mask(el).to_numpy()
    swing = (el["value_15s_pts"].abs() >= 8.0) | (el["value_60s_pts"].abs() >= 12.0)
    typical = el["value_15s_pts"].abs() < 5.0
    pool_lines = [
        f"- All eligible windows: {len(el):,}, fight context {el['fight'].mean():.1%}",
        f"- Big-swing candidates: {int(swing.sum()):,}, fight context {el.loc[swing, 'fight'].mean():.1%}",
        f"- Typical (random-stratum) candidates: {int(typical.sum()):,}, fight context {el.loc[typical, 'fight'].mean():.1%}",
    ]
    return "\n".join([
        "# Fight-context report (report only; detectors and habits unchanged)",
        "",
        f"Fight context = a champion kill within {NEAR_UNITS:.0f} map units in [t_start-{LOOKBACK_S:.0f}s, t_end], "
        f"or the player is killer/victim in that interval, or own team lost >= {WIPE_DEATHS} players to kills in it.",
        "Values are mean value_60s_pts (WP points); association only.",
        "",
        "| behaviour | n | fight-context n | fight share | mean 60s value (fight) | mean 60s value (non-fight) |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
        "## Pool candidates",
        *pool_lines,
        "",
    ])


if __name__ == "__main__":
    text = build_report()
    REPORT_PATH.write_text(text, encoding="utf-8")
    print(text)
