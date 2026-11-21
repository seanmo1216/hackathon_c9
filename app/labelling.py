"""Step N (Task 4.10 tooling): Multi-person non-technical click-only labelling & rule review page."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

import src.label_agreement as _label_agreement_mod
from app.replay import (
    PATTERN_PLAIN_TITLES,
    build_replay_component_html,
    build_replay_payload,
    to_replay_path,
    fmt_time,
    list_games,
    load_game_tables,
)
from src.config import ARTIFACTS_DIR

importlib.reload(_label_agreement_mod)
from src.label_agreement import (
    REVIEW_DIR,
    VALID_RULE_VERDICTS,
    VALID_WINDOW_LABELS,
    build_nonfight_rule_examples,
    compute_label_agreement,
    detect_network_urls,
    get_or_assign_labeller_queue,
    labels_csv_path,
    load_labeller_labels,
    load_labeller_rule_reviews,
    rule_review_csv_path,
    save_rule_review,
    save_window_label,
)


def load_rules_for_review(artifacts_dir: Path = ARTIFACTS_DIR) -> list[dict[str, Any]]:
    """Load the 12 drafted rules from candidate_patterns.json with plain-English names, n, 60s value, and 3 clips.
    Clips come from `review/rule_examples_nonfight.json` (fight-context windows skipped, built on first use);
    `examples_note` is set when a rule has no non-fight example and the raw ones are shown instead."""
    cand_path = artifacts_dir / "discovery" / "candidate_patterns.json"
    nf_path = artifacts_dir / "review" / "rule_examples_nonfight.json"
    nonfight: dict[str, Any] = {}
    if cand_path.exists():
        try:
            if not nf_path.exists():
                build_nonfight_rule_examples(out_path=nf_path)
            nonfight = json.loads(nf_path.read_text(encoding="utf-8"))
        except Exception:
            nonfight = {}
    items: list[dict[str, Any]] = []
    if cand_path.exists():
        raw = json.loads(cand_path.read_text(encoding="utf-8"))
        for r in raw:
            pid = str(r.get("pattern_id", ""))
            meta = PATTERN_PLAIN_TITLES.get(pid, {})
            nf = nonfight.get(pid, {}).get("examples", [])
            note = ""
            if nf:
                examples = nf[:3]
            else:
                examples = list(r.get("examples", []))[:3]
                note = ("No non-fight example found for this rule; clips below may be fights."
                        if nonfight else "Fight filter unavailable; clips below may be fights.")
            items.append({
                "pattern_id": pid,
                "plain_name": meta.get("title") or str(r.get("description", pid)),
                "plain_rule": meta.get("rule") or str(r.get("rule_expr", "")),
                "rule_expr": str(r.get("rule_expr", "")),
                "n_windows": int(r.get("n_windows", 0)),
                "n_games": int(r.get("n_games", 0)),
                "mean_value_60s_pts": round(float(r.get("mean_value_60s_pts", 0.0)), 2),
                "ci_60s_low_pts": round(float(r.get("ci_60s_low_pts", 0.0)), 2),
                "ci_60s_high_pts": round(float(r.get("ci_60s_high_pts", 0.0)), 2),
                "examples": examples,
                "examples_note": note,
            })
    items.sort(key=lambda x: x["mean_value_60s_pts"])
    return items


def _keyboard_shortcuts_html() -> str:
    """Bind keyboard shortcuts 1 / 2 / 3 / 4 / S (when not focused in an input/textarea) to the 5 label buttons."""
    return """<script>
(function() {
  const doc = window.parent ? window.parent.document : document;
  if (doc.__labellingShortcutsBound) return;
  doc.__labellingShortcutsBound = true;
  doc.addEventListener("keydown", function(ev) {
    const tag = (ev.target && ev.target.tagName) ? ev.target.tagName.toUpperCase() : "";
    if (tag === "INPUT" || tag === "TEXTAREA" || (ev.target && ev.target.isContentEditable)) return;
    const key = ev.key.toUpperCase();
    let targetText = null;
    if (key === "1") targetText = "1 \u2014 Mistake";
    else if (key === "2") targetText = "2 \u2014 Fine";
    else if (key === "3") targetText = "3 \u2014 Good play";
    else if (key === "4") targetText = "4 \u2014 Not macro (fight)";
    else if (key === "S") targetText = "S \u2014 Skip";
    if (!targetText) return;
    const buttons = doc.querySelectorAll("button");
    for (let i = 0; i < buttons.length; i++) {
      if ((buttons[i].innerText || "").includes(targetText)) {
        ev.preventDefault();
        buttons[i].click();
        break;
      }
    }
  });
})();
</script>"""


def render_labelling_page(review_dir: Path | None = None) -> None:
    import streamlit as st
    import streamlit.components.v1 as components

    rev_dir = Path(review_dir or os.environ.get("STL_REVIEW_DIR", str(REVIEW_DIR)))
    rev_dir.mkdir(parents=True, exist_ok=True)

    urls = detect_network_urls(port=8501)
    st.info(
        f"**Streamlit Network URL:** `{urls['network_url']}`  |  "
        f"**Tailscale URL:** `{urls['tailscale_url']}`  |  "
        f"**Local URL:** `{urls['local_url']}`"
    )

    # 1. Start screen: labeller enters their name
    if "active_labeller_name" not in st.session_state:
        st.session_state["active_labeller_name"] = ""

    with st.container():
        c1, c2 = st.columns([3.5, 1.3])
        name_in = c1.text_input(
            "Labeller Name",
            value=st.session_state["active_labeller_name"],
            placeholder="Enter your name (e.g. VeigarV2, Blaber)...",
            key="labeller_name_box",
        )
        if c2.button("Start / Resume Queue", key="start_queue_btn", type="primary"):
            if name_in.strip():
                st.session_state["active_labeller_name"] = name_in.strip()
                get_or_assign_labeller_queue(name_in.strip(), "", review_dir=rev_dir)

    active_name = st.session_state["active_labeller_name"].strip()

    if not active_name:
        st.warning("Enter your **Labeller Name** above, then click **Start / Resume Queue**.")
        return

    queue = get_or_assign_labeller_queue(active_name, "", review_dir=rev_dir)
    labels_df = load_labeller_labels(active_name, review_dir=rev_dir)
    done_ids = set(labels_df["window_id"].astype(str).tolist()) if not labels_df.empty else set()
    n_done = sum(1 for w in queue if str(w["window_id"]) in done_ids)
    n_total = len(queue)

    st.markdown(
        f"### Labeller: `{active_name}` — **{n_done} done / {n_total} in your queue**"
    )
    st.caption(
        f"Your window labels save automatically after every click to `{labels_csv_path(active_name, rev_dir).name}`; "
        f"rule reviews save to `{rule_review_csv_path(active_name, rev_dir).name}`."
    )

    tab_clips, tab_rules, tab_agree = st.tabs([
        f"1. Clip Labelling ({n_done} / {n_total})",
        "2. Rule Review (docs/behaviours.md)",
        "3. Overlap Agreement Status",
    ])

    @st.cache_data(show_spinner=False)
    def _games_by_id() -> dict[str, dict]:
        return {g["game_id"]: g for g in list_games()}

    @st.cache_data(show_spinner=False)
    def _cached_game_tables(series_id: str, game_id: str) -> dict[str, pd.DataFrame]:
        return load_game_tables(series_id, game_id)

    games_map = _games_by_id()

    with tab_clips:
        remaining = [w for w in queue if str(w["window_id"]) not in done_ids]
        if not remaining:
            st.success(f"All {n_total} clips in your queue are complete! Thank you, {active_name}.")
        else:
            current_w = remaining[0]
            wid = str(current_w["window_id"])
            gid = str(current_w["game_id"])
            sid = str(current_w["series_id"])
            t0 = int(current_w["t_start"])
            t1 = int(current_w["t_end"])
            pid = str(current_w["player_id"])
            pname = str(current_w["player_name"])
            role = str(current_w["role"]).upper()
            champ = str(current_w["champion"])
            side = str(current_w.get("side", "")).upper()
            tname = str(current_w.get("team_name", ""))

            st.markdown(
                f"#### Clip `{wid}` ({n_done + 1} of {n_total}) — Highlighted Player: "
                f"**{pname}** (`{role}` **{champ}**, {side} — {tname}) | Window `{fmt_time(t0)}–{fmt_time(t1)}`"
            )
            note_val = st.text_input(
                "Optional note for this clip (press 1 / 2 / 3 / 4 / S or click a button below)",
                value="",
                key=f"note_{active_name}_{wid}",
            )

            b1, b2, b3, b4, b5 = st.columns(5)
            clicked_label: str | None = None
            if b1.button("1 — Mistake", key=f"btn_mistake_{wid}", use_container_width=True, type="primary"):
                clicked_label = "Mistake"
            if b2.button("2 — Fine", key=f"btn_fine_{wid}", use_container_width=True):
                clicked_label = "Fine"
            if b3.button("3 — Good play", key=f"btn_good_{wid}", use_container_width=True):
                clicked_label = "Good play"
            if b4.button("4 — Not macro (fight)", key=f"btn_fight_{wid}", use_container_width=True):
                clicked_label = "Not macro (fight)"
            if b5.button("S — Skip", key=f"btn_skip_{wid}", use_container_width=True):
                clicked_label = "Skip"

            if clicked_label is not None:
                save_window_label(
                    active_name,
                    "",
                    current_w,
                    clicked_label,
                    note=note_val,
                    review_dir=rev_dir,
                )
                st.rerun()

            if gid in games_map:
                tb = _cached_game_tables(sid, gid)
                payload = build_replay_payload(
                    tb["states"],
                    tb["events"],
                    tb["objectives"],
                    games_map[gid],
                    initial_t=float(t0),
                    annotations=[],  # Hide pattern source/labels during blind labelling
                    highlight_player_id=pid,
                    clip_window=[float(t0), float(t1)],
                    auto_play=True,
                )
                html_comp = build_replay_component_html(payload) + _keyboard_shortcuts_html()
                components.html(html_comp, height=1500, scrolling=False)

    with tab_rules:
        st.markdown("#### Review the 12 Drafted Rules in `docs/behaviours.md`")
        rules = load_rules_for_review()
        existing_rr = load_labeller_rule_reviews(active_name, review_dir=rev_dir)
        rr_by_pid = (
            existing_rr.set_index("pattern_id").to_dict(orient="index")
            if not existing_rr.empty
            else {}
        )
        st.caption(
            f"Reviewed **{len(rr_by_pid)} / {len(rules)}** rules "
            f"(saved to `{rule_review_csv_path(active_name, rev_dir).name}`)."
        )

        for r in rules:
            pid = r["pattern_id"]
            prev = rr_by_pid.get(pid, {})
            prev_verdict = prev.get("verdict", "Not reviewed yet")
            with st.expander(
                f"{r['plain_name']} (`{pid}`) — n = {r['n_windows']:,} | Mean 60s: {r['mean_value_60s_pts']:+.2f} WP pts | Status: {prev_verdict}",
                expanded=(pid not in rr_by_pid),
            ):
                st.markdown(
                    f"- **Plain-English Rule:** {r['plain_rule']}\n"
                    f"- **Exact Condition:** `{r['rule_expr']}`\n"
                    f"- **Instances:** `{r['n_windows']:,}` windows across `{r['n_games']:,}` games | "
                    f"**Mean 60 s WP Change:** `{r['mean_value_60s_pts']:+.2f}` WP pts (`95% CI [{r['ci_60s_low_pts']:+.2f}, {r['ci_60s_high_pts']:+.2f}]`)"
                )
                if r["examples_note"]:
                    st.caption(r["examples_note"])
                if r["examples"]:
                    ex_lines = []
                    for i, ex in enumerate(r["examples"], 1):
                        ex_lines.append(
                            f"  {i}. **{ex.get('player_name', '?')}** (`{str(ex.get('role', '')).upper()}` {ex.get('champion', '')}) "
                            f"at `{fmt_time(ex.get('t_start', 0))}` (`60s: {float(ex.get('value_60s_pts', 0.0)):+.1f}` WP pts) — "
                            f"`{to_replay_path(ex.get('replay_link', ''))}`"
                        )
                    st.markdown("**3 Example Clips:**\n" + "\n".join(ex_lines))

                r_note = st.text_input(
                    f"Note for {pid}",
                    value=str(prev.get("note", "") or ""),
                    key=f"rule_note_{active_name}_{pid}",
                )
                rc1, rc2, rc3 = st.columns(3)
                verdict_clicked: str | None = None
                if rc1.button("Real", key=f"rule_real_{pid}", use_container_width=True):
                    verdict_clicked = "Real"
                if rc2.button("Not real", key=f"rule_notreal_{pid}", use_container_width=True):
                    verdict_clicked = "Not real"
                if rc3.button("Change it", key=f"rule_change_{pid}", use_container_width=True):
                    verdict_clicked = "Change it"
                if verdict_clicked is not None:
                    save_rule_review(
                        active_name,
                        "",
                        pid,
                        r["plain_name"],
                        verdict_clicked,
                        note=r_note,
                        review_dir=rev_dir,
                    )
                    st.rerun()

    with tab_agree:
        ag = compute_label_agreement(review_dir=rev_dir)
        st.json(ag)


def main() -> None:
    import streamlit as st
    from app.replay import set_page_config_once

    set_page_config_once(page_title="LoL Macro Labelling & Rule Review", layout="wide")
    st.title("LoL Macro Habit Scouting — Multi-Person Labelling & Rule Review")
    render_labelling_page()


if __name__ == "__main__":
    main()
