# PLAN.md — Build plan, phase by phase

Read `AGENTS.md` first (rules, data facts, method). This file is the detailed task list. Work **one phase at a time**; each phase ends with its acceptance checks passing and a short report. Do not start the next phase until a human approves.

Model column = which model runs the task in Air (see AGENTS.md §9). Owner = which team lead reviews it.

Deadline 12 Jan 2027 19:00 UK; target submit 10 Jan. Method freeze 21 Dec (Sean away from 22 Dec).

---

## Phase 0 — Setup (by 23 Nov)

| # | Task | Model | Owner | Output | Acceptance |
|---|---|---|---|---|---|
| 0.1 | Create `src/`, `tests/`, `artifacts/`, `docs/` and `pyproject.toml` (or `requirements.txt`): pandas or polars, pyarrow, zstandard, lightgbm, xgboost, scikit-learn, shap, pymc, hdbscan, matplotlib, streamlit | Junie Lite | Data | skeleton | `pip install -e .` works; `pytest` runs (0 tests ok) |
| 0.2 | Add `artifacts/`, `*.parquet`, `*.duckdb`, `*.sqlite` to `.gitignore` | Junie Lite | Data | .gitignore | AGENTS.md §2 check prints nothing |
| 0.3 | `src/config.py`: `DATA_DIR` from env `STL_DATA_DIR`, default `data/stl-hackathon-2026-grid-starter` | Junie Lite | Data | config | imports without error |
| 0.4 | `docs/workflow-log.md`: date, task, tool (IDE/Air/Junie), model, what it did, what went wrong | Junie Lite | Domain | log file | exists; one entry per day of work |

## Phase 1 — Parser (by 30 Nov)

| # | Task | Model | Owner | Output | Acceptance |
|---|---|---|---|---|---|
| 1.1 | `src/io.py`: stream envelopes from `.zst` line by line; handle `!` reversals; drop rolled-back game ids | Sonnet 5.5 | Data | reader | unit test on one series: envelope count and event-type counts match a direct count |
| 1.2 | `src/parse.py` → `states` table: one row per (game_id, t_seconds, player_id) whenever a snapshot has that player; columns: team_id, side, champion, x, y, alive, hp, max_hp, armor, gold, net_worth, xp, level, q/w/e/r ready, kills, deaths, assists, respawn_clock | Sonnet 5.5 | Data | `artifacts/states/*.parquet` | for 2 games: 10 players present; positions inside `map.bounds`; median position gap 2–3 s |
| 1.3 | `events` table: game_id, t, type, actor_id, target_id, actor x/y, item name (for item events) | Sonnet 5.5 | Data | `artifacts/events/*.parquet` | kills per team equal final box score |
| 1.4 | `objectives` table: dragon/baron/herald/grub/Atakhan spawn and kill times, towers, plates, inhibitors | Sonnet 5.5 | Data | parquet | counts equal final snapshot |
| 1.5 | Role assignment per player per game (top/jg/mid/bot/sup) from rosters + early-game position | Sonnet 5.5 | Data | role column | ≥ 98% of players get exactly one role per team |
| 1.6 | Resample `states` to a regular 3 s grid by interpolating positions; flag `gap_s` > 10 as unknown | Sonnet 5.5 | Data | `states_3s` | no NaN positions where gap ≤ 10 s |
| 1.7 | Run on all 1,739 games with a progress log; record failures | Sonnet 5.5 | Data | full tables + `artifacts/parse_report.md` | ≥ 99% of games parse; failures listed |

## Phase 2 — Replay viewer (by 7 Dec; needed for labelling)

| # | Task | Model | Owner | Output | Acceptance |
|---|---|---|---|---|---|
| 2.1 | Streamlit page: pick game, scrub time; draw 10 dots on the map (team colours, champion labels), HP bars, objective timers, kill markers | Sonnet 5.5 | Data | `app/replay.py` | domain lead can find a given kill by timestamp in < 30 s |
| 2.2 | Jump-to-timestamp from a URL query so labelling and habit reports can link to moments | Haiku 5.5 | Data | deep links | link opens at the right second |

## Phase 3 — Win probability model (by 14 Dec)

| # | Task | Model | Owner | Output | Acceptance |
|---|---|---|---|---|---|
| 3.1 | Team-state features per 3 s: game time, gold diff, xp diff, kills diff, towers, inhibitors, dragons by type, soul, baron/elder active, alive counts, respawn timers, ults ready per side, objective spawn timers, side, patch | Sonnet 5.5 | ML | `wp_features` | no leakage: no feature uses future events |
| 3.2 | LightGBM with monotonic constraints (gold, xp, towers ↑ ⇒ WP ↑) + isotonic calibration; GroupKFold by game_id | Sonnet 5.5 | ML | `artifacts/wp_model/` | log loss and Brier reported; calibration curve within ±3 pts per decile on held-out games |
| 3.3 | Baselines: gold-diff-only logistic; compare | Haiku 5.5 | ML | report | LightGBM beats baseline on held-out log loss |
| 3.4 | Optional: PyTorch set model over 10 players; keep only if better on held-out log loss | Sonnet 5.5 | ML | report | — |
| 3.5 | Plot WP curves for 5 known games; domain lead sanity-checks swings | Haiku 5.5 | ML + Domain | plots | swings line up with real turning points |

## Phase 4 — Values, behaviours, habits (by 21 Dec — method freeze)

| # | Task | Model | Owner | Output | Acceptance |
|---|---|---|---|---|---|
| 4.1 | 15 s windows per player; value = WP(end) − WP(start) from that player's team view | Sonnet 5.5 | ML | `windows` | mean value ≈ 0 overall (calibration check) |
| 4.2 | Window features: zone, dist to nearest ally/enemy, nearest objective, own tower, HP %, unspent gold, time to next objective, time since recall/death, team spread, ults ready both sides, game time | Sonnet 5.5 | ML | `window_features` | documented in `docs/features.md` |
| 4.3 | Domain lead writes 15–20 candidate behaviours using only positions, timing, objectives, HP, cooldowns (no vision) → `docs/behaviours.md` with exact rules | Argon (draft) + Domain | Domain | rule list | each rule testable from available fields |
| 4.4 | Detectors for the top 5–6 rules → `actions` table; count instances per behaviour and per player | Sonnet 5.5 | Data | `actions` + counts | domain lead confirms ≥ 80% of 20 sampled detections in the replay viewer |
| 4.5 | Heatmap difference per player vs role average by phase (0–14, 14–25, 25+ min), with mean value per cell | Sonnet 5.5 | ML | heatmaps | top cells link to replay moments |
| 4.6 | Value-guided discovery: label windows before WP drops > 5 pts in 30 s; matched controls; LightGBM + SHAP; list top candidate patterns | Sonnet 5.5 | ML | `discovery_report.md` | ≥ 10 candidate patterns with examples |
| 4.7 | Habit test: per (player, behaviour) frequency vs role average, mean value + interval; hierarchical Bayesian shrinkage (PyMC); Benjamini–Hochberg FDR | Sonnet 5.5 | ML | `habits.json` | each flagged habit has n, mean, interval, ≥ 3 example links |
| 4.8 | Replication: fit on earlier split, check habits in later split | Haiku 5.5 | ML | report | share of habits that replicate reported |
| 4.9 | Rediscovery test: hide each hand-defined behaviour, rerun 4.6, check it reappears | Sonnet 5.5 | ML | recall number | recall reported honestly |
| 4.10 | Expert labels: ~400 windows (mistake / neutral / good) via replay viewer; agreement table with model values | Domain + Haiku 5.5 | Domain | `labels.csv`, agreement table | disagreements listed with notes |

Stretch only if ahead on 14 Dec: HDBSCAN clustering of windows; sequence mining; Control Ward heatmaps per team.

## Phase 5 — Coach app and report (22 Dec – 4 Jan)

| # | Task | Model | Owner | Output | Acceptance |
|---|---|---|---|---|---|
| 5.1 | Team page: top 3–5 negative habits per player, each with n, cost in WP points, interval, clip links | Sonnet 5.5 | Data | app page | a coach reads it in < 2 min |
| 5.2 | Opponent page: same, phrased as "how to punish" (written by domain lead) | Sonnet 5.5 + Domain | Data | app page | reviewed by domain lead |
| 5.3 | Method page: calibration curve, sample sizes, rediscovery recall, expert agreement, limits (no vision data) | Haiku 5.5 | ML | app page | every number traces to a file |
| 5.4 | Cloud9 Kia + 3 LCS opponents fully populated | Sonnet 5.5 | Data | demo data | no empty sections |

## Phase 6 — Submission (5–10 Jan)

| # | Task | Model | Owner | Output | Acceptance |
|---|---|---|---|---|---|
| 6.1 | Final rerun of pipeline end to end from raw data with one command | Sonnet 5.5 | Data | `make all` or script | runs clean on a fresh clone + data |
| 6.2 | README: what it does, how to run, data not included, credits to prior work (VAEP, Maymin, Jalovaara) | Haiku 5.5 | Domain | README | judges can run it |
| 6.3 | Demo video (3–5 min) and Devpost page | — | Domain | video, page | uploaded |
| 6.4 | Best AI-Powered Workflow Story from `docs/workflow-log.md` | Argon | Domain | write-up | submitted |
| 6.5 | Final licence check (AGENTS.md §2) and submit by 10 Jan | — | All | submission | confirmation email |

---

## Report format after each task

1. What changed (files)
2. How it was tested (commands, numbers)
3. What is unverified or assumed
4. Credits or cost used, if visible
