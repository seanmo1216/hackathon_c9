# AGENTS.md — Cloud9 x JetBrains "Sky's the Limit" 2026: LoL Macro Habit Scouting

Instructions for every coding agent in this repo (Junie, Codex, Gemini, Copilot, Claude). Read this before any task.

- Detailed task list with acceptance checks: `docs/PLAN.md`. Read only the phase you are working on.
- Orchestrator prompt: `docs/ORCHESTRATOR_PROMPT.md`.
- Work one phase at a time; never try to build the whole project in one task.

## 1. What we are building

A macro scouting tool for League of Legends coaches. It finds **repeated decisions a player or team makes that lower their win probability**, for our own team (mistakes to fix) and for opponents (patterns to punish).

Hackathon category: *League of Legends Macro Scouting & Draft Management System*. Deadline: **12 Jan 2027, 11:00 PT / 19:00 UK**. Team target: submit by 10 Jan.

## 2. Hard rules (never break)

1. **Never commit GRID data or anything derived from it**: `*.zst`, `*.jsonl`, `*.parquet`, `*.sqlite`, `*.duckdb`, decompressed copies, extracts, caches. `data/` is git-ignored; keep it that way. Before any commit, check: `git ls-files | grep -Ei '\.(zst|jsonl|parquet|sqlite|duckdb)$|stl-hackathon-2026-grid-starter'` must print nothing.
2. Never `git add -A` / `git add .` without checking the list first.
3. Data is licensed for this hackathon only: no commercial use, no betting, no reuse after the hackathon.
4. Do not invent fields. If a field is not listed in section 4, verify it exists in the data before using it.
5. Never stream whole files into memory or decompress to disk; stream `.zst` line by line.
6. Ask before deleting files, rewriting git history, or adding heavy dependencies.

## 3. Repo layout

```
hackathon_c9/
├── AGENTS.md / CLAUDE.md        ← agent instructions (this file)
├── data/stl-hackathon-2026-grid-starter/   ← GRID data repo (git-ignored, never commit)
│   ├── README.md, AGENTS.md     ← official data docs: read for format details
│   ├── lol/series.csv           ← index of 745 LoL series
│   ├── lol/events_{seriesId}_grid.jsonl.zst
│   └── meta/{games,players,teams,rosters,characters,tournaments}.csv
└── src/ (to create)             ← our code
```

Point code at data via env var: `STL_DATA_DIR` (default `data/stl-hackathon-2026-grid-starter`). Use `meta/*.csv` to pick games; don't glob or open every feed to find one. IDs are strings and unique only within a title (`lol`/`val`): join on `(title, id)`.

## 4. Data facts (verified on real files)

- 745 series, 1,739 games: LCK, LEC, LTA North/South, LCS, 2025–2026. Cloud9 Kia in 142 games.
- Each line = envelope `{occurredAt, sequenceNumber, events:[...]}`; each event has `type` (`{actor}-{action}-{target}`), `actor`, `target`, `seriesState` (full snapshot after the event), `seriesStateDelta`.
- `!` in an action reverses an earlier event (e.g. `player-!purchased-item`). Undo when replaying.
- **Positions** are piggybacked on events, not a fixed clock: median gap 2–3 s, p90 8–9 s, max 50–86 s. Interpolate; treat gaps > 10 s as unknown.
- **Per player:** position, currentHealth, maxHealth, currentArmor, alive, respawnClock, money, netWorth, experiencePoints, inventory as a dict `{"items": [...]}` (read `player.get("inventory", {}).get("items", [])`; each item has id, name, quantity, equipped, stashed), abilities as a list of 4 dicts (ids like `rumble-q`) each with `ready`: true/false, kills/deaths/assists, damage stats.
- **Per game:** clock, structures, nonPlayerCharacters (with respawn timers), draftActions, map bounds.
- Events include kills, towers, plates, dragons (by type), baron, grubs, herald, Atakhan, level-ups, purchases, `player-lost-item` (consumables used), `player-used-ability` (**ultimates only**).
- **Vision is mostly missing:**
  - Control Ward placement = `player-lost-item` with item "Control Ward"; location ≈ player position at that event (approximate).
  - Trinket and support-item ward placements: **not recorded** (no charges field).
  - Ward destroyed events: none. Ward kills (`unitKills` → `ward`) and `visionScore` only refresh every few minutes.
  - Summoner spells (Flash): not present. Minion waves: not present.
  - Therefore: **no facecheck or vision-coverage features.**

## 5. Method (pipeline)

1. **Parse** → `states` table: one row per player per ~3 s snapshot (game_id, t, player_id, team, role, x, y, hp_pct, gold, xp, level, ult_ready, alive, …) + `events` table + objective timers.
2. **Win probability (WP) model**: LightGBM/XGBoost on team-state features, monotonic constraints where obvious (gold lead ↑ ⇒ WP ↑), isotonic calibration. **Split train/test by whole game (GroupKFold on game_id), never by row.** Report log loss, Brier score, calibration curve, not just accuracy. Optional challenger: PyTorch set model over 10 players.
3. **Value per window**: 15 s windows per player. Value = WP(end) − WP(start). Calibrated WP ⇒ mean value from any state ≈ 0, so value measures the choice against typical play.
4. **Window features**: map zone, distance to nearest ally/enemy, nearest objective/own tower, HP %, unspent gold, time to next objective spawn, time since recall/death, team spread, ults ready per side, game time, patch.
5. **Behaviours**: (a) hand-defined rules (5–6); (b) position heatmap difference vs role average by phase; (c) value-guided discovery: windows before sharp WP drops (> 5 pts in 30 s) vs matched windows without, classifier + SHAP. Stretch: HDBSCAN clustering, sequence mining.
6. **Habit test** per (player, behaviour): frequency vs role average + mean value with interval. Hierarchical Bayesian shrinkage (PyMC) and Benjamini–Hochberg FDR. Check habits replicate across splits.
7. **Rediscovery test**: hide each hand-defined behaviour from discovery; measure recall.
8. **Expert labels**: ~400 windows labelled by our Challenger teammate; report agreement with model values.

Rule of thumb: confirming a −2 WP-point habit needs ~60 instances (assumes per-instance SD ≈ 8 pts; re-estimate from data). Rare actions → team/league level only.

Phrase results as associations ("associated with lower WP than the usual choice in this state"), never causation.

## 6. Handoff tables (local Parquet only, never committed)

| Table | Columns |
|---|---|
| `states` | game_id, t, player_id, team_id, side, role, features… |
| `events` | game_id, t, type, actor_id, target_id, x, y |
| `actions` | game_id, t, player_id, action_type, context fields |
| `habits.json` | player, action_type, n, mean_value, ci_low, ci_high, example timestamps |

Write outputs under `artifacts/` (git-ignored). Code, charts and aggregate results may be committed.

## 7. Code conventions

- Python. Read `.zst` with `compression.zstd` (Python 3.14+) or `zstandard`.
- pandas/polars for tables, LightGBM/XGBoost, scikit-learn, PyMC, PyTorch (optional), Streamlit for the app.
- Small, testable functions; type hints; a `tests/` folder with a tiny fixture built from one game (fixture also git-ignored if it contains data).
- Set random seeds. Log every model's validation metrics to a file.
- Every task ends with: what changed, how it was tested, and anything unverified.

## 8. Team

| Lead | Owns |
|---|---|
| ML and stats (Sean) | WP model, values, habits, discovery, rediscovery test |
| Data and app (CS teammate) | parser, feature tables, action detectors, minimap replay viewer, Streamlit app |
| Domain and product (Challenger teammate) | behaviour definitions, labels, VOD checks, coach report, video, Devpost, workflow story |

Log notable uses of JetBrains IDEs / Air / Junie in `docs/workflow-log.md` (for the Best AI-Powered Workflow Story bonus).

## 9. Model routing in Air: cheapest first (Nov 2026)

JetBrains AI credits are limited (AI Ultimate: 70 per 30 days per person; All Products Pack alone: 20). Default to the cheapest option that works.

1. **Free first:** code completion, Junie Lite runs, Junie Local / local models, and any personal subscription used through Air (e.g. Claude Code in the terminal) cost no JetBrains credits.
2. **Orchestrator (planning, task breakdown, review):** Gemini 4 Argon.
3. **Coding agents (parser, WP model, habit stats, app):** Claude Sonnet 5.5.
4. **Routine work (plots, tests, small edits, renames, docstrings):** Junie Lite first (free; currently GPT-6 Luna). If it fails, Claude Haiku 5.5 (or GPT-6.1 Sol at medium effort if Haiku 5.5 is not in the picker). Never use Junie Lite for the parser, WP model or habit statistics. Avoid Gemini 3.8 Flash.
5. Do not use Opus or Fable on JetBrains credits.
6. Keep tasks small and specific, start a fresh session per task, and ask for a plan before code. Long sessions re-read context and burn credits.
