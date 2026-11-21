"""Coach-facing scouting page: team and player macro habits (associations only). Run: streamlit run app/scouting.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:  # `streamlit run app/scouting.py` only puts app/ on the path
    sys.path.insert(0, str(_ROOT))

from app.replay import set_page_config_once, to_replay_path, build_replay_component_html, build_replay_payload, fmt_time, list_games, load_game_tables  # noqa: E402
from src.config import ARTIFACTS_DIR  # noqa: E402
from src.scouting import (BEHAVIOURS, player_behaviour_table, team_behaviour_table,  # noqa: E402
                          team_cells, team_habit_callouts, watch_list, worst_instances)

OUR_TEAM = "Cloud9 Kia"


@st.cache_data(show_spinner=False)
def _habits() -> dict:
    return json.loads((ARTIFACTS_DIR / "habits.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _actions() -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS_DIR / "actions.parquet")


@st.cache_data(show_spinner=False)
def _games() -> dict[str, dict]:
    return {g["game_id"]: g for g in list_games()}


@st.cache_data(show_spinner=False)
def _tables(series_id: str, game_id: str) -> dict[str, pd.DataFrame]:
    return load_game_tables(series_id, game_id)


CONFIRMED, WATCH = ("#c62828", "CONFIRMED"), ("#b26a00", "WATCH, NOT CONFIRMED")
LABELS = {"player": "Player", "role": "Role", "action_name": "Behaviour", "n": "n",
          "freq_ratio_vs_role": "Ratio vs role avg", "shrunk_mean_60s_pts": "Shrunk 60 s WP (pts)",
          "q_value_bh": "q (BH-corrected p)"}


def _badge(kind: tuple[str, str], text: str) -> None:
    st.markdown(f"<span style='background:{kind[0]};color:#fff;padding:2px 8px;border-radius:4px;"
                f"font-size:0.8em;font-weight:600'>{kind[1]}</span> {text}", unsafe_allow_html=True)


def _watch_line(r, name: str, ratio: float) -> None:
    _badge(WATCH, f"{name}: n={r.n}, ratio {ratio:.2f}, shrunk 60 s {r.shrunk_mean_60s_pts:+.1f} WP pts "
           f"(95% CI [{r.shrunk_ci_low_pts:+.1f}, {r.shrunk_ci_high_pts:+.1f}]), "
           f"P(value < 0) = {r.prob_negative_60s:.2f}")


def _grey_small(df: pd.DataFrame):
    return df.style.apply(lambda r: ["color: #888"] * len(r) if r["Small sample"] else [""] * len(r), axis=1)


def main() -> None:
    set_page_config_once(page_title="LoL Macro Scouting", layout="wide")
    st.title("LoL Macro Habit Scouting")
    if not (ARTIFACTS_DIR / "habits.json").exists() or not (ARTIFACTS_DIR / "actions.parquet").exists():
        st.error("artifacts/habits.json or artifacts/actions.parquet is missing. Run the habits pipeline first.")
        return
    habits, actions = _habits(), _actions()
    ph = pd.DataFrame(habits["all_player_habits"])
    teams = ph.drop_duplicates("team_id").set_index("team_name")["team_id"].astype(str).to_dict()
    names = sorted(teams)

    ours = st.sidebar.radio("Mode", ["Our team (mistakes to fix)", "Opponent (patterns to punish)"]).startswith("Our")
    if ours:
        team = OUR_TEAM
        st.sidebar.markdown(f"**Team:** {OUR_TEAM}")
    else:
        team = st.sidebar.selectbox("Opponent", [n for n in names if n != OUR_TEAM])
    tid = teams[team]
    roster = ph[ph["team_id"].astype(str) == tid].drop_duplicates("player_id")
    pmap = {f"{r.player} ({r.role})": str(r.player_id) for r in roster.itertuples()}
    pick = st.sidebar.selectbox("Player", ["Whole team", *sorted(pmap)])
    pid = None if pick == "Whole team" else pmap[pick]

    st.caption("Only the 6 hand-defined behaviours are covered so far. Results are associations: a habit is "
               "associated with lower win probability than the usual choice in this state, not a proven cause.")
    with st.expander("How to read this"):
        st.markdown(
            "- **Rate**: how often the behaviour appears per 100 fifteen-second player windows. "
            "**League** is the all-team average; **Ratio** is the two divided (player view: vs role average).\n"
            "- **Verdict** (needs enough instances, else *Rare*): **Habit** = does it at least 10% more often than "
            "peers (ratio >= 1.10) and it is associated with lost WP (CI high < 0) or flagged after correction. "
            "**Costly when it happens** = associated with lost WP but not done more than peers. "
            "**Does it more** = ratio >= 1.10 but no clear WP cost. **Normal** = neither.\n"
            "- **60 s WP**: change in win probability (percentage points) over the 60 s after the moment, relative "
            "to the usual outcome from that state. Negative = associated with lower win probability. CI = 95% interval.\n"
            "- **Shrunk**: player estimates pulled toward the group mean so small samples are not over-read.\n"
            "- **q (BH)**: p-value corrected for testing many player/behaviour cells; flagged = significant after correction.\n"
            "- **Confirmed vs watch list**: *Confirmed* habits pass every check (enough instances, done more than "
            "peers, associated with lost WP after shrinkage, and significant after correction). The *watch list* "
            "holds cells that lean the same way (more often than peers, negative average) but are not proven; "
            "treat them as hypotheses for VOD review, ranked by expected WP cost.\n"
            f"- **Rare / small sample**: fewer than {habits['min_test_n']} instances, not tested.\n"
            "- Fight and fight-aftermath windows are excluded (macro only).")

    st.header(f"{team}: " + ("mistakes to fix" if ours else "patterns to punish"))
    min_n = int(habits["min_test_n"])
    tc = team_cells(habits, tid)
    team_conf = tc[tc["flagged"]] if len(tc) else tc

    st.subheader("Confirmed team habits")
    if team_conf.empty:
        st.info("No confirmed team habits for this team. See the watch list below for unconfirmed leanings.")
    for r in team_conf.itertuples():
        _badge(CONFIRMED, f"{r.action_name}: n={r.n}, {r.freq_ratio_vs_league:.2f}x league rate, "
               f"shrunk 60 s {r.shrunk_mean_60s_pts:+.1f} WP pts (95% CI [{r.shrunk_ci_low_pts:+.1f}, "
               f"{r.shrunk_ci_high_pts:+.1f}]), q={r.q_value_bh:.3f}")
    flagged_team = set(team_conf["action_type"]) if len(team_conf) else set()
    for c in team_habit_callouts(habits, tid):
        if c["action_type"] not in flagged_team:
            st.caption(f"Note: {c['behaviour']} is flagged for {', '.join(c['players'])}, but the team-level "
                       "cell is not confirmed.")

    st.subheader("Confirmed player habits")
    fl = ph[(ph["team_id"].astype(str) == tid) & ph["flagged"]]
    if fl.empty:
        st.info("No confirmed player habits for this team.")
    else:
        st.dataframe(fl[["player", "role", "action_name", "n", "freq_ratio_vs_role", "shrunk_mean_60s_pts",
                         "q_value_bh"]].sort_values("shrunk_mean_60s_pts").rename(columns=LABELS),
                     use_container_width=True, hide_index=True)

    st.subheader("Watch list (not confirmed)")
    st.caption("Leaning, not proven: more data or VOD review needed.")
    twl = watch_list(tc, "freq_ratio_vs_league", min_n)
    st.markdown("**Team**")
    if twl.empty:
        st.caption("Nothing on the team watch list.")
    for r in twl.itertuples():
        _watch_line(r, f"{r.action_name}", r.freq_ratio_vs_league)
    for p in roster.itertuples():
        pwl = watch_list(ph[ph["player_id"].astype(str) == str(p.player_id)], "freq_ratio_vs_role", min_n)
        st.markdown(f"**{p.player}** ({p.role})")
        if pwl.empty:
            st.caption("Nothing on the watch list.")
        for r in pwl.itertuples():
            _watch_line(r, r.action_name, r.freq_ratio_vs_role)

    st.subheader("Team behaviours (sorted by expected cost)")
    tt = team_behaviour_table(habits, tid)
    tv = tt.rename(columns={"Rate /100 windows": "Rate", "League /100": "League", "Mean 60 s WP (pts)": "60 s WP"})
    tv["95% CI"] = [f"[{lo:+.2f}, {hi:+.2f}]" if pd.notna(lo) else "" for lo, hi in zip(tt["CI low"], tt["CI high"])]
    tv = tv[["Behaviour", "Verdict", "n", "Rate", "League", "Ratio", "60 s WP", "95% CI"]]
    w = {"Behaviour": 250, "Verdict": 215, "n": 45, "Rate": 55, "League": 60, "Ratio": 55, "60 s WP": 70, "95% CI": 110}
    cc = {c: st.column_config.NumberColumn(c, format="%.2f", width=w[c]) for c in ["Rate", "League", "Ratio", "60 s WP"]}
    cc.update({c: st.column_config.TextColumn(c, width=w[c]) for c in ["Behaviour", "Verdict", "95% CI"]})
    cc["n"] = st.column_config.NumberColumn("n", format="%d", width=w["n"])
    st.dataframe(tv, height=250, use_container_width=True, hide_index=True, column_config=cc)

    if pid:
        st.subheader(f"{pick} vs role average")
        st.dataframe(_grey_small(player_behaviour_table(habits, pid).drop(columns="action_type")),
                     use_container_width=True, hide_index=True)

    st.subheader("Example clips (worst 5 by 60 s value)")
    opts = {v: k for k, v in BEHAVIOURS.items()}
    beh = st.selectbox("Behaviour", list(opts))
    ex = worst_instances(actions, opts[beh], team_id=tid, player_id=pid)
    if ex.empty:
        st.info("No instances.")
    for i, r in ex.iterrows():
        if st.button(f"{r.game_id[:8]} @ {fmt_time(r.t_start)} - {r.player_name} ({r.champion}) - "
                     f"60 s {r.value_60s_pts:+.1f} WP pts", key=f"clip_{i}_{r.game_id}_{r.t_start}"):
            st.session_state["clip"] = r.to_dict()
        link = to_replay_path(r.replay_link)
        st.markdown(f"[Open in Replay]({link})  \n`{link}`")
    c = st.session_state.get("clip")
    if c and str(c["team_id"]) == tid and c["game_id"] in _games():
        tb = _tables(str(c["series_id"]), str(c["game_id"]))
        payload = build_replay_payload(
            tb["states"], tb["events"], tb["objectives"], _games()[c["game_id"]],
            initial_t=float(c["t_start"]), annotations=[], highlight_player_id=str(c["player_id"]),
            clip_window=[float(c["t_start"]), float(c["t_end"])], auto_play=True)
        components.html(build_replay_component_html(payload), height=1260, scrolling=False)


if __name__ == "__main__":
    main()
