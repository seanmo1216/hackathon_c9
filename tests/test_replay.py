from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from app.replay import (  # noqa: E402
    CANVAS_SPEEDS,
    FOUNTAIN_POS,
    MAP_MAX,
    PLAYBACK_SPEEDS,
    advance_playback_t,
    build_deep_link_query,
    build_kill_log,
    build_replay_component_html,
    build_replay_payload,
    compute_objective_marker_states,
    filter_games,
    interpolate_frame,
    interpolate_player_at,
    jump_targets,
    kills_near,
    list_games,
    load_game_tables,
    objective_summary,
    playback_step_and_interval,
    prepare_player_samples,
    render_minimap_figure,
    resolve_deep_link,
    state_slice,
    team_sides,
    towers_alive_at,
)
from src.config import ARTIFACTS_DIR  # noqa: E402

SERIES = "2754338"
GAME = "a314f0ab-93ec-4567-9eaf-db1fca0067f3"
APP_PATH = Path(__file__).resolve().parent.parent / "app" / "replay.py"

pytestmark = pytest.mark.skipif(
    not (ARTIFACTS_DIR / "states_3s" / f"{SERIES}.parquet").exists(),
    reason="parsed artifacts for series 2754338 not available",
)

GAMES = [
    {"game_id": "g-other", "series_id": "1", "game_number": 1},
    {"game_id": GAME, "series_id": SERIES, "game_number": 1},
    {"game_id": "g-second", "series_id": SERIES, "game_number": 2},
]
GRID = list(range(3, 2478, 3))


@pytest.fixture(scope="module")
def tables():
    return load_game_tables(SERIES, GAME)


# ---------------------------------------------------------------- Task 2.2
def test_deep_link_snaps_841_to_840():
    assert resolve_deep_link({"game_id": GAME, "t": "841"}, GAMES, GRID) == (GAME, 840)


def test_deep_link_exact_840():
    assert resolve_deep_link({"game_id": GAME, "t": "840"}, GAMES, GRID) == (GAME, 840)
    assert resolve_deep_link({"game_id": [GAME], "t_seconds": ["840"]}, GAMES, GRID) == (GAME, 840)


def test_deep_link_fallbacks():
    assert resolve_deep_link({"game_id": GAME, "t": "839"}, GAMES, GRID) == (GAME, 840)
    assert resolve_deep_link({"game_id": GAME, "t": "99999"}, GAMES, GRID) == (GAME, GRID[-1])
    assert resolve_deep_link({"series_id": SERIES}, GAMES, GRID) == (GAME, 3)
    assert resolve_deep_link({"game_id": "nope", "t": "abc"}, GAMES, GRID) == ("g-other", 3)
    assert resolve_deep_link({}, GAMES, GRID) == ("g-other", 3)


def test_build_deep_link_query():
    assert build_deep_link_query(GAME, 840) == {"game_id": GAME, "t": "840"}
    assert build_deep_link_query(GAME, 840, SERIES) == {"game_id": GAME, "t": "840", "series_id": SERIES}
    q = build_deep_link_query(GAME, 841)
    assert resolve_deep_link(q, GAMES, GRID) == (GAME, 840)


# ---------------------------------------------------------------- Task 2.1
def test_list_games_contains_series():
    games = list_games()
    ids = {g["game_id"] for g in games}
    assert GAME in ids
    g = next(g for g in games if g["game_id"] == GAME)
    assert g["patch"] == "15.1" and g["game_number"] == 1
    assert [x["game_id"] for x in filter_games(games, GAME[:8])] == [GAME]
    assert GAME in {x["game_id"] for x in filter_games(games, "DRX")}
    assert len(list_games()) <= 1739


def test_kill_log_matches_raw_events(tables):
    ev, st = tables["events"], tables["states_3s"]
    raw = ev[ev["type"] == "player-killed-player"]
    kl = build_kill_log(ev, st, GAME, SERIES)
    assert len(kl) == len(raw) > 0
    row = kl[kl["t_seconds"] == 398]
    assert len(row) == 1
    assert row.iloc[0]["killer_id"] == "56402" and row.iloc[0]["victim_id"] == "22026"
    assert row.iloc[0]["time"] == "06:38"
    assert row.iloc[0]["link"] == f"/replay?game_id={GAME}&t=398&series_id={SERIES}"
    assert kl["t_seconds"].is_monotonic_increasing
    assert {"killer", "victim", "position", "time", "t_seconds", "link"} <= set(kl.columns)
    assert any(f"{r.time} kill" in label and t == r.t_seconds
               for r in kl.itertuples() for label, t in jump_targets(kl, tables["objectives"]))


def test_minimap_renders_10_players_hp_bars_and_kills(tables):
    st, ev, obj = tables["states_3s"], tables["events"], tables["objectives"]
    kl = build_kill_log(ev, st, GAME, SERIES)
    t = 399
    sl = state_slice(st, t)
    assert len(sl) == 10
    near = kills_near(kl, t)
    assert 398 in set(near["t_seconds"])
    fig = render_minimap_figure(sl, near, towers_alive_at(obj, t), t_seconds=t)
    assert isinstance(fig, Figure)
    ax = fig.axes[0]
    assert ax.get_xlim() == (0, MAP_MAX) and ax.get_ylim() == (0, MAP_MAX)
    assert len(ax.images) == 1
    texts = [x.get_text() for x in ax.texts]
    labels = [s for s in texts if ": " in s and "\u2192" not in s]
    expected = {f"{r.role.upper()}: {r.champion}" for r in sl.itertuples()}
    assert len(labels) == 10 and set(labels) == expected
    # border + (background + fill) HP bar per player
    assert sum(isinstance(p, Rectangle) for p in ax.patches) == 1 + 2 * 10
    arrows = [s for s in texts if "\u2192" in s]
    assert len(arrows) == len(near) >= 1
    row = kl[kl["t_seconds"] == 398].iloc[0]
    assert f"{row['killer_label']} \u2192 {row['victim_label']}" in arrows
    # names variant
    fig2 = render_minimap_figure(sl, None, None, show_player_names=True)
    assert any("(" in x.get_text() for x in fig2.axes[0].texts)


def test_minimap_handles_unknown_and_dead(tables):
    st = tables["states_3s"]
    sl = state_slice(st, 399).copy()
    sl.loc[0, "position_unknown"] = True
    sl.loc[0, "x"] = float("nan")
    sl.loc[1, "alive"] = False
    fig = render_minimap_figure(sl, None, None)
    assert "?" in [x.get_text() for x in fig.axes[0].texts]


def test_objective_summary_counts(tables):
    st, obj = tables["states_3s"], tables["objectives"]
    sides = team_sides(st)
    assert sides == {"52817": "blue", "47961": "red"}
    s = objective_summary(obj, 1700, sides)
    # verified against raw objectives rows of this game (BRION 52817 = blue)
    assert s["dragons"] == {"blue": 4, "red": 0}
    assert s["dragon_types"]["blue"] == ["oceanDrake", "hextechDrake", "mountainDrake", "mountainDrake"]
    assert s["towers"] == {"blue": 7, "red": 1}
    assert s["heralds"] == {"blue": 1, "red": 0}
    assert s["barons"] == {"blue": 1, "red": 0}
    assert s["atakhans"] == {"blue": 1, "red": 0}
    g = obj[(obj["objective_family"] == "grub") & (obj["action"] == "kill") & (obj["t_seconds"] <= 1700)]
    assert sum(s["grubs"].values()) == len(g)
    # timers: dragon spawned at 1549 and killed 1678 -> at 1700 next spawn is later or none
    assert s["next_dragon"]["status"] in ("spawns_in", "none")
    s0 = objective_summary(obj, 100, sides)
    assert s0["next_dragon"] == {"status": "spawns_in", "seconds": 193.0}
    assert s0["dragons"] == {"blue": 0, "red": 0}
    s1 = objective_summary(obj, 800, sides)
    assert s1["next_dragon"] == {"status": "spawns_in", "seconds": 12.0}
    s2 = objective_summary(obj, 830, sides)
    assert s2["next_dragon"] == {"status": "up", "seconds": 18.0}
    assert s2["dragons"]["blue"] == 1
    assert s2["next_baron"]["status"] == "spawns_in" and s2["next_baron"]["seconds"] == 1480 - 830


def test_towers_alive_at(tables):
    obj = tables["objectives"]
    assert all(towers_alive_at(obj, 100).values())
    a = towers_alive_at(obj, 1700)
    assert a["red-turret-top-1"] is False and a["blue-turret-bot-1"] is False
    assert a["blue-turret-top-1"] is True
    assert sum(not v for v in a.values()) == 8


# ---------------------------------------------------------------- Streamlit end-to-end
def test_streamlit_app_deep_link_end_to_end():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_PATH), default_timeout=180)
    at.query_params["game_id"] = GAME
    at.query_params["t"] = "840"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["game_choice"] == GAME
    assert at.session_state["t_slider"] == 840
    assert at.query_params["t"] == "840"
    captions = [c.value for c in at.caption]
    assert any("Movement between samples is interpolated." in c for c in captions)

    at2 = AppTest.from_file(str(APP_PATH), default_timeout=180)
    at2.query_params["game_id"] = GAME
    at2.query_params["t"] = "841"
    at2.run()
    assert not at2.exception, [e.value for e in at2.exception]
    assert at2.session_state["t_slider"] == 841
    assert at2.query_params["t"] == "841"


def test_playback_step_and_interval():
    assert set(CANVAS_SPEEDS) == {1, 2, 4, 8}
    assert set(PLAYBACK_SPEEDS) >= {1, 2, 4, 5, 8, 10, 20}
    for spd in PLAYBACK_SPEEDS:
        step_s, interval_s = playback_step_and_interval(spd)
        assert step_s % 3 == 0
        assert interval_s >= 0.3
        assert abs((step_s / interval_s) - spd) < 1e-3
    assert playback_step_and_interval(10) == (3, 0.3)
    assert playback_step_and_interval(20) == (6, 0.3)
    assert advance_playback_t(840, 3, GRID) == (843, True)
    assert advance_playback_t(840, 6, GRID) == (846, True)
    assert advance_playback_t(GRID[-1] - 3, 6, GRID) == (GRID[-1], False)


def test_raw_sample_interpolation_rules(tables):
    raw_states = tables["states"]
    assert len(raw_states) == 5770
    players = prepare_player_samples(raw_states)
    assert len(players) == 10
    by_pid = {p["player_id"]: p for p in players}

    # 1. Recall (>600 u/s) snaps to base instead of gliding:
    # Player 28898 (bot Miss Fortune, blue) recalls from top lane (3798, 11884) at t=233 to Blue fountain (422, 599) at t=240
    mf_samples = by_pid["28898"]["samples"]
    s_233 = interpolate_player_at(mf_samples, 233.0)
    s_236_5 = interpolate_player_at(mf_samples, 236.5)
    s_239_9 = interpolate_player_at(mf_samples, 239.9)
    s_240 = interpolate_player_at(mf_samples, 240.0)
    assert s_236_5["mode"] == "snap"
    assert (s_236_5["x"], s_236_5["y"]) == (s_233["x"], s_233["y"]) == (3798.0, 11884.0)
    assert (s_239_9["x"], s_239_9["y"]) == (3798.0, 11884.0)
    assert (s_240["x"], s_240["y"]) == (422.0, 599.0)

    # Also check 1s recall: Player 20786 (top Jayce, red) t=311 (14102, 4781) -> t=312 (14340, 14391)
    jayce_samples = by_pid["20786"]["samples"]
    j_mid = interpolate_player_at(jayce_samples, 311.5)
    j_end = interpolate_player_at(jayce_samples, 312.0)
    assert j_mid["mode"] == "snap" and (j_mid["x"], j_mid["y"]) == (14102.0, 4781.0)
    assert (j_end["x"], j_end["y"]) == (14340.0, 14391.0)

    # 2. Dead player does not glide and snaps to fountain on respawn:
    # Player 20733 (sup Leona, red) dies at t=400 at (3659, 9692) and respawns at t=412
    leona_samples = by_pid["20733"]["samples"]
    for t_dead in (400.0, 401.5, 403.0, 406.5, 411.9):
        st_d = interpolate_player_at(leona_samples, t_dead)
        assert st_d["alive"] is False
        assert st_d["mode"] == "dead"
        assert st_d["hp_pct"] == 0.0
        assert (st_d["x"], st_d["y"]) == (3659.0, 9692.0)
    st_respawn = interpolate_player_at(leona_samples, 412.0)
    assert st_respawn["alive"] is True
    assert (st_respawn["x"], st_respawn["y"]) == FOUNTAIN_POS["red"]

    # 3. Gap > 10 s fades dot (position_unknown=True) and does not interpolate:
    # Player 20733 has a 19s gap between t=3 (14055, 14493) and t=22 (9993, 11983)
    st_gap = interpolate_player_at(leona_samples, 12.0)
    assert st_gap["mode"] == "unknown"
    assert st_gap["position_unknown"] is True
    assert (st_gap["x"], st_gap["y"]) == (14055.0, 14493.0)

    # 4. Normal walking between consecutive samples linearly interpolates:
    # Player 20733 between t=28 (6714, 10095) and t=35 (6279, 10118): dt=7s, dist=435.6, speed=62.2 u/s
    st_walk = interpolate_player_at(leona_samples, 31.5)
    assert st_walk["mode"] == "interp"
    assert st_walk["position_unknown"] is False
    assert abs(st_walk["x"] - 0.5 * (6714.0 + 6279.0)) < 0.2
    assert abs(st_walk["y"] - 0.5 * (10095.0 + 10118.0)) < 0.2

    frame = interpolate_frame(players, 399.5)
    assert len(frame) == 10


def test_canvas_component_html_and_payload(tables):
    games = list_games()
    game = next(g for g in games if g["game_id"] == GAME)
    payload = build_replay_payload(
        tables["states"], tables["events"], tables["objectives"], game, initial_t=840
    )
    assert payload["game_id"] == GAME
    assert payload["initial_t"] == 840.0
    assert payload["speeds"] == [1, 2, 4, 8]
    assert len(payload["players"]) == 10
    assert len(payload["towers"]) == 22
    assert len(payload["kills"]) > 0
    assert "timelines" in payload and "wp_blue" in payload["timelines"]
    assert len(payload["timelines"]["wp_blue"]) == 580
    assert payload["timelines"]["wp_blue"][0][0] == 3.0
    assert 0.0 < payload["timelines"]["wp_blue"][0][1] < 1.0
    assert len(payload["annotations"]) > 0
    ann0 = payload["annotations"][0]
    assert len(ann0) == 5
    assert isinstance(ann0[0], int) and isinstance(ann0[1], int) and (ann0[1] - ann0[0] == 15)
    assert str(ann0[2]).startswith("P")
    assert isinstance(ann0[3], str) and len(ann0[3]) > 0
    assert isinstance(ann0[4], float)

    html = build_replay_component_html(payload)
    assert '<canvas id="minimap-canvas"' in html
    assert "data:image/png;base64," in html
    assert '<canvas id="wp-timeline-canvas" width="540" height="150"' in html
    assert '<canvas id="gold-timeline-canvas" width="540" height="145"' in html
    assert 'id="team-gold-diff-val"' in html
    assert 'id="macro-callout-banner"' in html
    assert "Blue win probability (model estimate)" in html
    assert "Team gold difference (Blue minus Red)" in html
    assert "WP change in this window" in html
    assert "requestAnimationFrame(tick)" in html
    assert 'id="play-pause-btn"' in html
    assert 'id="time-scrubber"' in html
    for spd in (1, 2, 4, 8):
        assert f'data-speed="{spd}"' in html
    assert "Movement between samples is interpolated." in html
    assert "gold_diff" in payload["timelines"]
    assert len(payload["timelines"]["gold_diff"]) > 500
    assert "pattern_labels" in payload and len(payload["pattern_labels"]) >= 12


def test_objective_marker_timers_reach_zero_across_3_real_games():
    """Step L.3: Verify Dragon, Baron, Void Grubs, Rift Herald, and Atakhan timers against 3 real games
    (timer counts down before spawn and reaches 00:00 / ALIVE when the objective actually spawns).
    """
    real_games = [
        ("2754338", "a314f0ab-93ec-4567-9eaf-db1fca0067f3"),
        ("2754338", "56103869-abdd-43b0-828d-6cbb31f1e86e"),
        ("2754338", "ab7eabbf-18e8-464e-bb5d-00048004aee1"),
    ]
    games_meta = {g["game_id"]: g for g in list_games()}
    for sid, gid in real_games:
        tb = load_game_tables(sid, gid)
        payload = build_replay_payload(tb["states"], tb["events"], tb["objectives"], games_meta[gid], initial_t=60.0)
        obj_ev = payload["objectives"]

        # Check every neutral objective family present in this game
        for key, fams in [
            ("dragon", ("dragon", "elder_dragon")),
            ("baron", ("baron",)),
            ("grub", ("grub",)),
            ("herald", ("herald",)),
            ("atakhan", ("atakhan",)),
        ]:
            spawns = sorted({float(e["t"]) for e in obj_ev if e["family"] in fams and e["action"] == "spawn"})
            assert len(spawns) >= 1, (gid, key)
            first_t = spawns[0]
            # 10s and 1s before first spawn -> not_spawned, countdown_s == 10.0 and 1.0
            s_minus10 = compute_objective_marker_states(obj_ev, first_t - 10.0)[key]
            s_minus1 = compute_objective_marker_states(obj_ev, first_t - 1.0)[key]
            s_at0 = compute_objective_marker_states(obj_ev, first_t)[key]
            assert s_minus10["state"] == "not_spawned" and abs(s_minus10["countdown_s"] - 10.0) < 1e-6
            assert s_minus10["timer_text"] == "00:10"
            assert s_minus1["state"] == "not_spawned" and abs(s_minus1["countdown_s"] - 1.0) < 1e-6
            assert s_minus1["timer_text"] == "00:01"
            assert s_at0["state"] == "alive" and s_at0["countdown_s"] == 0.0
            assert s_at0["timer_text"].startswith("ALIVE")

            # If there is a subsequent respawn after a kill, verify dead -> countdown -> 0 -> alive at respawn
            if len(spawns) >= 2:
                second_t = spawns[1]
                r_minus5 = compute_objective_marker_states(obj_ev, second_t - 5.0)[key]
                r_minus1 = compute_objective_marker_states(obj_ev, second_t - 1.0)[key]
                r_at0 = compute_objective_marker_states(obj_ev, second_t)[key]
                assert r_minus5["state"] == "dead" and abs(r_minus5["countdown_s"] - 5.0) < 1e-6
                assert r_minus5["timer_text"] == "00:05"
                assert r_minus1["state"] == "dead" and abs(r_minus1["countdown_s"] - 1.0) < 1e-6
                assert r_minus1["timer_text"] == "00:01"
                assert r_at0["state"] == "alive" and r_at0["countdown_s"] == 0.0


def test_headless_edge_browser_playback_and_wp_timeline(tables):
    import json
    import subprocess

    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not edge.exists():
        pytest.skip("Microsoft Edge not installed")

    games = list_games()
    game = next(g for g in games if g["game_id"] == GAME)
    payload = build_replay_payload(
        tables["states"], tables["events"], tables["objectives"], game, initial_t=232.0
    )
    html = build_replay_component_html(payload)
    harness = """<script>
window.addEventListener("load", function() {
  const D = window.__replayData;
  const S = window.__replayState;
  const interp = window.__interpolatePlayerAt;
  const byPid = {};
  D.players.forEach(function(p) { byPid[p.player_id] = p; });
  const mf2365 = interp(byPid["28898"].samples, 236.5);
  const mf240 = interp(byPid["28898"].samples, 240.0);
  const leo405 = interp(byPid["20733"].samples, 405.0);
  const leo412 = interp(byPid["20733"].samples, 412.0);
  const wpStart = S.currentWpBlue;
  const objNodeBefore = document.getElementById("objectives-tbody").firstElementChild;
  const plNodeBefore = document.getElementById("players-tbody").firstElementChild;

  document.querySelector('[data-speed="8"]').click();
  document.getElementById("play-pause-btn").click();
  let ts = 1000.0;
  for (let i = 0; i <= 60; i++) {
    window.__replayTick(ts);
    ts += 1000.0 / 60.0;
  }
  const objNodeAfter = document.getElementById("objectives-tbody").firstElementChild;
  const plNodeAfter = document.getElementById("players-tbody").firstElementChild;

  const tAfterPlayback = Number(S.currentT.toFixed(2));
  const clickedAnn = window.__clickAnnotationMark(0);
  const tAfterAnnClick = Number(S.currentT);
  const annInfoText = document.getElementById("wp-annotation-info").textContent;
  const macroBannerTitle = document.getElementById("macro-callout-title").textContent;
  const macroBannerBody = document.getElementById("macro-callout-body").textContent;
  const goldDiffTextAtAnn = document.getElementById("team-gold-diff-val").textContent;
  const tAfterGoldScrub = Number(window.__scrubGoldChartAtFraction(0.5).toFixed(1));
  const obj283 = window.__getObjectiveMarkerStates(283.0);
  const obj293 = window.__getObjectiveMarkerStates(293.0);
  const obj807 = window.__getObjectiveMarkerStates(807.0);
  const obj812 = window.__getObjectiveMarkerStates(812.0);

  const cv = document.getElementById("minimap-canvas");
  const r0 = cv.getBoundingClientRect();
  const rad1 = window.__aliveDotRadius();
  cv.dispatchEvent(new WheelEvent("wheel", {deltaY: -500, clientX: r0.left + 270, clientY: r0.top + 270, cancelable: true, bubbles: true}));
  const zoomAfterWheel = S.zoom;
  const radZoomed = window.__aliveDotRadius();
  const tAfterZoom = S.currentT;
  document.getElementById("zoom-reset-btn").click();

  const res = {
    zoom_after_wheel: zoomAfterWheel, zoom_after_reset: S.zoom, dot_r_1x: rad1, dot_r_zoomed: radZoomed,
    wp_series_len: D.timelines.wp_blue.length,
    gold_series_len: D.timelines.gold_diff.length,
    annotations_len: D.annotations.length,
    first_ann: clickedAnn,
    t_after_ann_click: tAfterAnnClick,
    ann_info_text: annInfoText,
    macro_banner_title: macroBannerTitle,
    macro_banner_body: macroBannerBody,
    gold_diff_text_at_ann: goldDiffTextAtAnn,
    t_after_gold_scrub: tAfterGoldScrub,
    dragon_283: obj283.dragon,
    dragon_293: obj293.dragon,
    dragon_807: obj807.dragon,
    dragon_812: obj812.dragon,
    wp_title: document.getElementById("wp-chart-title").textContent,
    wp_val_start: Number(wpStart.toFixed(4)),
    wp_val_end: Number(S.currentWpBlue.toFixed(4)),
    wp_badge_end: document.getElementById("wp-current-val").textContent,
    recall_236_5: [mf2365.x, mf2365.y, mf2365.mode],
    recall_240_0: [mf240.x, mf240.y, mf240.mode],
    dead_405_0: [leo405.x, leo405.y, leo405.alive, leo405.mode],
    respawn_412_0: [leo412.x, leo412.y, leo412.alive, leo412.mode],
    t_after_60_frames_at_8x: tAfterPlayback,
    panels_same_dom_node: (objNodeBefore === objNodeAfter) && (plNodeBefore === plNodeAfter),
    recent_box_has_text: document.getElementById("objective-timers").textContent.includes("Recent (60 s):"),
    feed_vs_players: (function() {
      const f = document.getElementById("kill-feed").getBoundingClientRect();
      const p = document.getElementById("bottom-players-card").getBoundingClientRect();
      return [f.bottom <= p.top || f.top >= p.bottom || f.right <= p.left || f.left >= p.right,
              document.documentElement.scrollHeight];
    })()
  };
  const pre = document.createElement("pre");
  pre.id = "browser-check-result";
  pre.textContent = JSON.stringify(res);
  document.body.appendChild(pre);
});
</script>"""
    out_html = ARTIFACTS_DIR / "replay_browser_check.html"
    try:
        out_html.write_text(html.replace("</body>", harness + "</body>"), encoding="utf-8")
        dom = subprocess.check_output(
            [str(edge), "--headless=new", "--disable-gpu", "--dump-dom", str(out_html.resolve())],
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    finally:
        out_html.unlink(missing_ok=True)

    tag = '<pre id="browser-check-result">'
    start = dom.find(tag)
    assert start != -1
    end = dom.find("</pre>", start)
    res = json.loads(dom[start + len(tag) : end])
    assert res["wp_series_len"] == 580
    assert res["zoom_after_wheel"] > 1.5 and res["zoom_after_reset"] == 1
    assert res["dot_r_1x"] == res["dot_r_zoomed"] == 5.5
    assert res["gold_series_len"] > 500
    assert res["annotations_len"] > 0
    assert res["t_after_ann_click"] == res["first_ann"][0]
    assert "WP change in this window" in res["ann_info_text"]
    assert "Detected Macro Idea:" in res["macro_banner_title"]
    assert "WP change in this window" in res["macro_banner_body"]
    assert "g" in res["gold_diff_text_at_ann"]
    assert res["t_after_gold_scrub"] > 800.0
    assert res["dragon_283"]["state"] == "not_spawned" and res["dragon_283"]["timer_text"] == "00:10"
    assert res["dragon_293"]["state"] == "alive" and res["dragon_293"]["countdown_s"] == 0.0
    assert res["dragon_807"]["state"] == "dead" and res["dragon_807"]["timer_text"] == "00:05"
    assert res["dragon_812"]["state"] == "alive" and res["dragon_812"]["countdown_s"] == 0.0
    assert res["wp_title"] == "Blue win probability (model estimate)"
    assert 0.0 < res["wp_val_start"] < 1.0
    assert 0.0 < res["wp_val_end"] < 1.0
    assert res["recall_236_5"] == [3798.0, 11884.0, "snap"]
    assert res["recall_240_0"][:2] == [422.0, 599.0]
    assert res["dead_405_0"] == [3659.0, 9692.0, False, "dead"]
    assert res["respawn_412_0"][:3] == [14340.0, 14391.0, True]
    assert res["t_after_60_frames_at_8x"] == 240.0
    assert res["panels_same_dom_node"] is True
    assert res["recent_box_has_text"] is True
    assert res["feed_vs_players"][0] is True  # kill feed never overlaps the Players card
