# Progress Log

Running log of tasks from `docs/PLAN.md` in execution order.

---

## Phase 0 â€” Setup

### Task 0.1 â€” Project skeleton and `pyproject.toml`
- **Status:** pass
- **Files changed:** `pyproject.toml`, `src/__init__.py`, `tests/__init__.py`, `artifacts/` (created directory)
- **Acceptance check & output:**
  - Command: `.\.venv\Scripts\python.exe -m pip install -e .` â†’ exit code 0 (`Successfully installed hackathon-c9-0.1.0` + dependencies in Python 3.13.18 `.venv`).
  - Command: `.\.venv\Scripts\python.exe -m pytest`
    ```
    ============================= test session starts =============================
    platform win32 -- Python 3.13.18, pytest-9.2.0, pluggy-1.7.0
    rootdir: C:\Users\user\Documents\Code\hackathon_c9
    configfile: pyproject.toml
    testpaths: tests
    plugins: anyio-4.16.0
    collected 0 items

    ============================ no tests ran in 0.02s ============================
    ```
- **Unverified / notes:** Python 3.13.18 virtual environment (`.venv`) used so prebuilt Windows wheels install cleanly for all allowed packages (`zstandard`, `lightgbm`, `xgboost`, `pymc`, `hdbscan`, `shap`, `streamlit`, etc.).

### Task 0.2 â€” `.gitignore` rules for data and derived artifacts
- **Status:** pass
- **Files changed:** `.gitignore`
- **Acceptance check & output:**
  - Verified `artifacts/`, `*.parquet`, `*.duckdb`, `*.sqlite`, `data/`, `stl-hackathon-2026-grid-starter/`, `*.zst`, `*.jsonl` are in `.gitignore`.
  - Command: `git ls-files` filtered by `\.(zst|jsonl|parquet|sqlite|duckdb)$|stl-hackathon-2026-grid-starter` â†’ `Matches count: 0` (prints nothing).
- **Unverified / notes:** None.

### Task 0.3 â€” `src/config.py` (`DATA_DIR` from `STL_DATA_DIR`)
- **Status:** pass
- **Files changed:** `src/config.py`, `tests/test_config.py`
- **Acceptance check & output:**
  - Command: `.\.venv\Scripts\python.exe -c "import src.config; print(src.config.DATA_DIR)"` â†’ `data\stl-hackathon-2026-grid-starter`
  - Command: `.\.venv\Scripts\python.exe -m pytest` â†’ `2 passed in 0.02s`
- **Unverified / notes:** None.

### Task 0.4 â€” `docs/workflow-log.md`
- **Status:** pass
- **Files changed:** `docs/workflow-log.md`
- **Acceptance check & output:**
  - Verified `docs/workflow-log.md` exists and contains structured entries (`Date`, `Task`, `Tool`, `Model`, `Result`) for every task executed.
- **Unverified / notes:** None.

---

## Phase 1 â€” Parser

### Task 1.1 â€” `src/io.py` (streaming `.zst` envelopes, `!` reversals, rolled-back games)
- **Status:** pass
- **Files changed:** `src/io.py`, `tests/test_io.py`
- **Acceptance check & output:**
  - Command: `.\.venv\Scripts\python.exe -m pytest -q` â†’ `11 passed in 2.21s` (`test_config.py` + `test_io.py`).
  - Series `2754338` verification:
    - Envelopes: `2,413` (matches direct count `2,413`).
    - Raw events (`apply_reversals=False`): `2,700` across `62` event types (matches direct count `2,700`; top types: `player-purchased-item` = 777, `player-completed-increaseLevel` = 424, `player-used-ability` = 373, `player-lost-item` = 278, `player-killed-player` = 77, `player-!purchased-item` = 19).
    - Reversals applied (`apply_reversals=True`): `2,662` events remain (`2,700 - 19 reversals - 19 undone purchases`), `player-purchased-item` = 758, `player-!purchased-item` = 0.
    - Synthetic rollback test verified `series-!started-game` drops all events for rolled-back `game_id`.
- **Unverified / notes:** Series `2754338` has no `series-!started-game` rollback in the real file; rollback logic verified via unit test on synthetic envelopes and `valid_game_ids` filtering from `meta/games.csv`.

### Task 1.2 â€” `src/parse.py` (`states` table)
- **Status:** pass
- **Files changed:** `src/parse.py`, `tests/test_parse.py`, `artifacts/states/2754338.parquet` (git-ignored)
- **Acceptance check & output:**
  - Command: `.\.venv\Scripts\python.exe -m pytest -q -s tests/test_parse.py` â†’ `23 passed in 10.02s` (`63 passed` across full suite).
  - Series `2754338` (3 games, `16,420` rows total in `artifacts/states/2754338.parquet`):
    - Game 1 (`a314f0ab-93ec-4567-9eaf-db1fca0067f3`): `5,770` rows, `10` players, `t_seconds` range `1..1740`, median position gap = `2.0 s` for all 10 players.
    - Game 2 (`56103869-abdd-43b0-828d-6cbb31f1e86e`): `4,420` rows, `10` players, `t_seconds` range `1..1652`, median position gap = `2.0 s` for all 10 players.
    - Game 3 (`ab7eabbf-18e8-464e-bb5d-00048004aee1`): `6,230` rows, `10` players, `t_seconds` range `1..2477`, median position gap = `2.0 s` for all 10 players.
    - Raw positions stored without clamping + `out_of_bounds` boolean column (`not (300 <= x <= 16000 and 200 <= y <= 16000)`):
      - Share out of bounds: `37 / 16,420` rows (`0.2253%` in `states`; `12 / 14,880` known-position rows = `0.0806%` in `states_3s`).
      - Location of out-of-bounds rows: 100% (`37/37`, `sides={'blue': 37}`) are in the Blue-side fountain/spawn platform (`x in [130.0, 362.0]`, `y in [135.0, 675.0]`, just below `map.bounds.min = (300.0, 200.0)`). Overall `x` range `[130.0, 14589.0]`, `y` range `[135.0, 14673.0]`.
    - Zero duplicate `(game_id, t_seconds, player_id)` keys; zero NaNs in `hp`, `max_hp`, `armor`, `gold`, `level`.
- **Unverified / notes:** Tested on series `2754338` (3 games); full 1,739-game run is Task 1.7.

### Task 1.3 â€” `src/parse.py` (`events` table)
- **Status:** pass
- **Files changed:** `src/parse.py`, `tests/test_parse.py`, `artifacts/events/2754338.parquet` (git-ignored)
- **Acceptance check & output:**
  - Command: `.\.venv\Scripts\python.exe -m pytest -q` â†’ `19 passed in 4.50s`
  - Series `2754338` (`2,640` rows across 3 games in `artifacts/events/2754338.parquet`):
    - Kills per team (`player-killed-player` grouped by `(game_id, actor_team_id)`) match `meta/games.csv` final box scores 100%:
      - Game 1: `18` vs `2` (box score `18` vs `2`)
      - Game 2: `5` vs `13` (box score `5` vs `13`)
      - Game 3: `17` vs `22` (box score `17` vs `22`)
    - Item events (`1,103` rows): `0` missing `item_name` (`100%` resolved, including `197` `"Control Ward"` `player-lost-item` events).
    - Player in-game events (`t >= 1`, `2,215` rows): `0` missing `x, y`, all inside `map.bounds`.
- **Unverified / notes:** Tested on series `2754338` (3 games); full 1,739-game run is Task 1.7.

### Task 1.4 â€” `src/parse.py` (`objectives` table)
- **Status:** pass
- **Files changed:** `src/parse.py`, `tests/test_parse.py`, `artifacts/objectives/2754338.parquet` (git-ignored)
- **Acceptance check & output:**
  - Command: `.\.venv\Scripts\python.exe -m pytest -q` â†’ `22 passed in 5.86s`
  - Series `2754338` (`151` rows across 3 games in `artifacts/objectives/2754338.parquet`; breakdown: `grub=36, tower=33, dragon=26, plate=19, baron=10, inhibitor=10, herald=6, atakhan=6, nexus=3, elder_dragon=2`):
    - Verified 56 count assertions comparing parsed `objectives` against each game's final `seriesState` snapshot (`team.objectives` completionCount and `game.structures` destroyed state): 100% match across all 3 games and both teams for dragons by type, elder dragon, baron, herald, void grubs, Atakhan, towers, turret plates, inhibitors (destroys minus respawns), and nexus.
- **Unverified / notes:** Tested on series `2754338` (3 games); full 1,739-game run is Task 1.7.

### Task 1.5 â€” Role assignment (`top`/`jg`/`mid`/`bot`/`sup`)
- **Status:** pass
- **Files changed:** `src/parse.py`, `tests/test_parse.py`, `artifacts/states/2754338.parquet`, `artifacts/states/2754505.parquet` (git-ignored)
- **Acceptance check & output:**
  - Command: `.\.venv\Scripts\python.exe -m pytest -q` â†’ `24 passed in 4.88s`
  - Verified on 5 games across series `2754338` (LCK: BRION vs DRX) and `2754505` (LTA North: Cloud9 Kia vs LYON), including pro lane-swap games:
    - `100%` of teams (`10/10` team-games, â‰¥ 98% required) assign a strict bijection of `{"top", "jg", "mid", "bot", "sup"}` across their 5 active players.
    - Verified exact player roles: Cloud9 Kia (`Thanatos=top, Blaber=jg, Loki=mid, Zven=bot, Vulcan=sup`), LYON (`Licorice=top, Oddielan=jg, Saint=mid, Hena=bot, Lyonz=sup`), BRION (`Morgan=top, HamBak=jg, Clozer=mid, Hype=bot, Pollu=sup`), DRX (`Rich=top, Sponge=jg, Ucal=mid, LazyFeel=bot, Andil=sup`).
- **Unverified / notes:** Full 1,739-game role bijection rate will be reported in Task 1.7.

### Task 1.6 â€” Resample `states` to regular 3 s grid (`states_3s`)
- **Status:** pass
- **Files changed:** `src/parse.py`, `tests/test_parse.py`, `artifacts/states_3s/2754338.parquet` (git-ignored)
- **Acceptance check & output:**
  - Command: `.\.venv\Scripts\python.exe -m pytest -q` â†’ `28 passed in 5.48s`
  - Series `2754338` (`19,550` rows across 3 games in `artifacts/states_3s/2754338.parquet`; `580`, `550`, and `825` 3-second ticks per player for games 1, 2, 3):
    - `np.diff(t_seconds) == 3` everywhere for all 10 players in each game.
    - `0` NaN positions (`x, y`) where `gap_s <= 10.0` (`14,880` rows with `gap_s <= 10.0`).
    - All `4,670` rows with `gap_s > 10.0` have `position_unknown == True` and `x, y` set to `NaN` (`x_interp, y_interp` retained for reference).
    - Non-position state columns forward-filled strictly from `t_prev <= t` (verified zero future leakage).
- **Unverified / notes:** Full 1,739-game run is Task 1.7.

### Task 1.7 â€” Full parser run on all 1,739 games
- **Status:** pass
- **Files changed:** `src/parse.py`, `tests/test_parse.py`, `artifacts/parse_report.md`, `artifacts/{states,states_3s,events,objectives}/*.parquet` (git-ignored)
- **Acceptance check & output:**
  - Command: `.\.venv\Scripts\python.exe -m src.parse` (completed in `108 s` across 12 workers)
  - Command: `.\.venv\Scripts\python.exe -m pytest -q` â†’ `32 passed in 11.90s`
  - Key metrics from `artifacts/parse_report.md`:
    - Series parsed: `744 / 745` (`99.87%`)
    - Games parsed: `1,737 / 1,739` (`99.88%`, exceeds `â‰¥ 99%` target)
    - Teams with strict 5-role bijection `{"top", "jg", "mid", "bot", "sup"}`: `3,472 / 3,474` (`99.94%`, exceeds `â‰¥ 98%` target)
    - Total rows generated:
      - `states`: `10,544,650` rows
      - `states_3s`: `11,457,750` rows
      - `events`: `1,748,635` rows
      - `objectives`: `100,199` rows
    - Listed failures (`2` games, both unstarted in `meta/games.csv` with `started_at=""`, `finished=False`):
      1. Series `2885343`, game `57d2436b-fd4a-46fd-8799-393d696c3cdf`
      2. Series `2782419`, game `9a86d081-9cc7-425a-8c7e-19020907d6f5`
- **Unverified / notes:** Caught and filtered single-snapshot clock spikes (`~7,150,000 s` uint32 underflow in 9 series such as `2901030`) using a clock sanity filter (`t <= 7200 s` and forward jump `<= 600 s`). One game (`3ac8f0c2-a0fc-4995-9ce1-8f4d31815c63`) had a 4v6 team-ID swap in `rosters.csv`.

---

## Phase 2 â€” Replay Viewer

### Task 2.1 â€” Streamlit replay viewer (`app/replay.py`)
- **Status:** blocked (code & automated tests pass; awaiting human domain-lead < 30 s kill-lookup check per instruction #3)
- **Files changed:** `app/__init__.py`, `app/replay.py`, `app/assets/summoners_rift.png`, `tests/test_replay.py`
- **Acceptance check & output:**
  - Command: `.\.venv\Scripts\python.exe -m pytest -q` â†’ `66 passed` (`14 passed` in `tests/test_replay.py`).
  - Automated & browser checks verified:
    - Game selector across all `1,737` parsed LoL games with team/series/game search and direct "Jump to kill / objective" selector.
    - Loads raw ~2 s player positions from `artifacts/states/{series_id}.parquet` (`5,770` rows in game `a314f0ab-93ec-4567-9eaf-db1fca0067f3`), plus alive status, HP, and kill/objective events, and passes them once as JSON (`build_replay_payload`) to a 60 fps `requestAnimationFrame` HTML5 `<canvas>` component (`streamlit.components.v1.html`, `build_replay_component_html`) with zero Streamlit reruns during playback.
    - Controls inside the HTML component: **Play / Pause** (`#play-pause-btn`), **Speed** buttons (`1x`, `2x`, `4x`, `8x`), step buttons (`-15s`, `-3s`, `+3s`, `+15s`), and a continuous **Scrubber** (`#time-scrubber`), plus the page note `"Movement between samples is interpolated."`.
    - Client-side and Python (`interpolate_player_at`) linear interpolation between consecutive raw samples with explicit non-interpolation rules verified in both `pytest` and headless Microsoft Edge (`msedge.exe --headless=new`):
      1. **Recall / teleport (`> 600 units/s`) snaps to base**: Verified on Miss Fortune (`player_id=28898`, `t=233 -> 240 s`, `(3798, 11884) -> (422, 599)`, `1,683 u/s`) and Jayce (`player_id=20786`, `t=311 -> 312 s`, `(14102, 4781) -> (14340, 14391)`, `9,613 u/s`) â€” holds lane position for `t < t1` (`mode="snap"`) and snaps directly to fountain at `t1`.
      2. **Dead player does not glide and snaps to fountain on respawn**: Verified on Leona (`player_id=20733`, dead `t=400..411.8 s` at `(3659, 9692)` with `alive=False, mode="dead", hp_pct=0.0`, snapping to Red fountain `(14340, 14391)` on respawn at `t=412.0 s`).
      3. **Gap `> 10 s` fades dot (`position_unknown=True`)**: Verified on Leona (`player_id=20733`, `19 s` gap `t=3 -> 22 s`, `mode="unknown"`, `position_unknown=True` at `t=12.0 s`).
      4. **Smooth `8x` playback in browser**: Verified in headless Edge that clicking `8x` and `Play` advances `currentT` smoothly by `+8.0 s` (`232.0 s -> 240.0 s`) across `60` `requestAnimationFrame` ticks (`60 fps`) with `0` Streamlit reruns, while updating the in-component Objectives table (`7` rows), Dragon/Baron timers, and Players table (`10` rows) in place without fading or layout shifts.
- **Unverified / notes:** Human acceptance check ("domain lead can find a given kill by timestamp in < 30 s") requires the domain lead to open `streamlit run app/replay.py`.

### Task 2.2 â€” Deep links from URL query parameters
- **Status:** pass
- **Files changed:** `app/replay.py`, `tests/test_replay.py`
- **Acceptance check & output:**
  - Command: `.\.venv\Scripts\python.exe -m pytest tests/test_replay.py -q` â†’ `14 passed in 1.94s`
  - Headless Streamlit `AppTest.from_file("app/replay.py")` verified that opening with URL query parameters `?game_id=a314f0ab-93ec-4567-9eaf-db1fca0067f3&t=840` and `?game_id=a314f0ab-93ec-4567-9eaf-db1fca0067f3&t=841` opens that exact game paused at that exact second (`initial_t = 840` and `841`) with zero exceptions.
- **Unverified / notes:** None.

---

## Phase 3 â€” Win Probability Model

### Task 3.1 â€” Team-state features per 3 s (`wp_features`)
- **Status:** pass
- **Files changed:** `src/wp_features.py`, `tests/test_wp_features.py`, `artifacts/wp_features.parquet` (git-ignored)
- **Acceptance check & output:**
  - Small 3-game run on series `2754338` first: `8 passed` in `tests/test_wp_features.py`.
  - Strict no-leakage check: truncated and randomized future events/states after `T = 450, 900, 1350 s` on real game `a314f0ab-93ec-4567-9eaf-db1fca0067f3`; `pd.testing.assert_frame_equal` confirmed 100% bit-for-bit equality for all rows `t_seconds <= T`.
  - Full run across all `1,737` parsed games: wrote `artifacts/wp_features.parquet` (`1,145,775` rows, `1,737` games, `98` columns, `0` NaN cells, Blue win rate = `0.5285`).
  - Command: `.\.venv\Scripts\python.exe -m pytest -q` â†’ `52 passed in 15.25s`.
- **Unverified / notes:** None.

### Task 3.2 â€” LightGBM WP model with monotonic constraints + isotonic calibration (`GroupKFold` by `game_id`)
- **Status:** pass
- **Files changed:** `src/wp_model.py`, `tests/test_wp_model.py`, `artifacts/wp_model/{model.pkl,oof_predictions.parquet,calibration_table.csv,calibration_table_all_models.csv,calibration_curve.png,metrics.json,wp_model_report.md}` (git-ignored)
- **Acceptance check & output:**
  - Tested on 6-game small subset first (3 Blue wins, 3 Red wins across series `2754338`, `2754505`, `3011399`), verifying `GroupKFold` game isolation and monotonic constraints (`+gold_diff`, `+xp_diff`, `+towers_diff` never decrease WP).
  - Full 5-fold `GroupKFold(n_splits=5)` by `game_id` across all `1,737` games (`1,145,775` rows) with inner 3-fold `StratifiedGroupKFold` OOF isotonic calibration:
    - Held-out Log Loss: `0.5239`
    - Held-out Brier Score: `0.1788`
    - Held-out ROC AUC: `0.8034`
    - Held-out Accuracy: `0.7124`
    - Held-out Calibration Error across all 10 deciles: max absolute error = `0.0173` (`1.73 pts` on uniform deciles) and `0.0152` (`1.52 pts` on quantile deciles) â€” every decile is well within the required `Â±3.0 pts` (`<= 0.03`).
  - Command: `.\.venv\Scripts\python.exe -m pytest -q` â†’ `61 passed in 36.70s`.
- **Unverified / notes:** Human review of calibration before Phase 4 is required per instruction #5.

### Task 3.3 â€” Gold-diff-only logistic baseline comparison
- **Status:** pass
- **Files changed:** `src/wp_model.py`, `tests/test_wp_model.py`, `artifacts/wp_model/{metrics.json,wp_model_report.md}`
- **Acceptance check & output:**
  - Evaluated on the identical 5-fold `GroupKFold` game splits (`1,737` games, `1,145,775` rows):
    - `logistic_gold_diff` (`["gold_diff"]`): Log Loss = `0.5558`, Brier = `0.1894`, ROC AUC = `0.7809`, Accuracy = `0.6968`, Max Decile Error = `0.0425` (`4.25 pts`).
    - `logistic_gold_time` (`["gold_diff", "game_time"]`): Log Loss = `0.5556`, Brier = `0.1892`, ROC AUC = `0.7812`, Accuracy = `0.6976`, Max Decile Error = `0.0391` (`3.91 pts`).
    - LightGBM (`0.5239`) beats the gold-diff logistic baseline (`0.5558`) by `-0.0319` log loss and `-0.0106` Brier score.
- **Unverified / notes:** None.

### Task 3.4 â€” Optional PyTorch set model over 10 players
- **Status:** pass (skipped â€” optional task, and `torch` is outside the allowed package list in issue instructions)
- **Files changed:** None
- **Acceptance check & output:**
  - Marked optional (`â€”`) in `docs/PLAN.md` and `AGENTS.md Â§7`; `torch` is not in the allowed package list (`pandas, polars, pyarrow, zstandard, lightgbm, xgboost, scikit-learn, shap, pymc, hdbscan, matplotlib, streamlit, pytest`).
- **Unverified / notes:** None.

### Task 3.5 â€” Plot WP curves for 5 known games; domain lead sanity-checks swings
- **Status:** blocked (plots & swing summary generated and tested; awaiting human domain-lead sanity-check per instruction #3 and Phase 3 calibration review per instruction #5)
- **Files changed:** `src/wp_model.py`, `tests/test_wp_model.py`, `artifacts/wp_model/plots/*.png` (5 PNGs, git-ignored), `artifacts/wp_model/wp_curves_summary.md` (git-ignored)
- **Acceptance check & output:**
  - Command: `.\.venv\Scripts\python.exe -m pytest -q` â†’ `63 passed in 36.8s`
  - Generated 5 annotated WP curve plots in `artifacts/wp_model/plots/` and `artifacts/wp_model/wp_curves_summary.md` with top-3 non-overlapping 30 s WP swings (`|WP(t+30) - WP(t)|`), objective markers (Baron, Elder, Atakhan, Dragon, Inhibitor), and replay viewer deep links (`?game_id=...&t=...&series_id=...`) for:
    1. Series `2754338` Game 1 (`a314f0ab-93ec-4567-9eaf-db1fca0067f3`, OKSavingsBank BRION vs DRX)
    2. Series `2754338` Game 2 (`56103869-abdd-43b0-828d-6cbb31f1e86e`, OKSavingsBank BRION vs DRX)
    3. Series `2754338` Game 3 (`ab7eabbf-18e8-464e-bb5d-00048004aee1`, DRX vs OKSavingsBank BRION)
    4. Series `2754505` Game 1 (`38599476-fbe1-4847-8ca6-c46c8051eef0`, LYON vs Cloud9 Kia)
    5. Series `2754505` Game 2 (`56ae95c7-bc80-4848-82c5-42f3b1039155`, LYON vs Cloud9 Kia)
- **Unverified / notes:** Human sanity-check of the 5 WP curve plots and calibration review required before starting Phase 4.

---

## Step A â€” Checkpoint Commit
- **Status:** pass
- **Files changed:** `pyproject.toml`, `.gitignore`, `.aiignore`, `src/`, `tests/`, `app/`, `docs/`
- **Acceptance check & output:**
  - Command: `.\.venv\Scripts\python.exe -m pytest tests/test_replay.py -q` â†’ `14 passed in 2.00s` (verified `app/replay.py` works cleanly including headless `AppTest`).
  - Command: `(git 'ls-files') -match '\.(zst|jsonl|parquet|sqlite|duckdb)$|stl-hackathon-2026-grid-starter'` â†’ printed nothing (`0` matches).
  - Committed staged files with message `"Phases 0-3 work, replay layout fixes, plan updates"`.
- **Unverified / notes:** None.

---

## Step B â€” Fix the Phase 3 WP Model (`series_id` grouping, feature checks, `patch_num` ablation)
- **Status:** pass
- **Files changed:** `src/wp_model.py`, `tests/test_wp_model.py`, `docs/progress.md`, `docs/workflow-log.md`, `artifacts/wp_model/{model.pkl,oof_predictions.parquet,calibration_table.csv,calibration_table_all_models.csv,calibration_curve.png,metrics.json,wp_model_report.md,wp_curves_summary.md,plots/*.png}` (git-ignored)
- **Acceptance check & output:**
  1. **Feature sanity across all 35 WP features (`1,145,775` rows, `1,737` games):**
     | Feature | Non-zero share | Min | Max |
     |---|---:|---:|---:|
     | `gold_diff` | 0.97011 | -20126.000 | 20216.000 |
     | `gold_diff_ratio` | 0.97011 | -0.232 | 1.502 |
     | `unspent_gold_diff` | 0.96712 | -15827.000 | 11181.000 |
     | `xp_diff` | 0.77654 | -24938.000 | 24055.000 |
     | `level_diff` | 0.74352 | -16.000 | 28.000 |
     | `max_level_diff` | 0.37465 | -4.000 | 4.000 |
     | `kills_diff` | 0.73390 | -27.000 | 26.000 |
     | `towers_diff` | 0.45000 | -14.000 | 12.000 |
     | `plates_diff` | 0.71320 | -40.000 | 43.000 |
     | `inhibitors_diff` | 0.05517 | -3.000 | 3.000 |
     | `total_inhibitors_diff` | 0.06566 | -6.000 | 5.000 |
     | `dragons_diff` | 0.62671 | -4.000 | 4.000 |
     | `ocean_drake_diff` | 0.28715 | -4.000 | 4.000 |
     | `infernal_drake_diff` | 0.27295 | -3.000 | 3.000 |
     | `mountain_drake_diff` | 0.28930 | -4.000 | 4.000 |
     | `cloud_drake_diff` | 0.28458 | -3.000 | 3.000 |
     | `hextech_drake_diff` | 0.28717 | -4.000 | 4.000 |
     | `chemtech_drake_diff` | 0.24601 | -3.000 | 3.000 |
     | `grubs_diff` | 0.69880 | -6.000 | 6.000 |
     | `heralds_diff` | 0.49756 | -1.000 | 1.000 |
     | `atakhan_diff` | 0.08844 | -1.000 | 1.000 |
     | `soul_diff` | 0.06888 | -1.000 | 1.000 |
     | `baron_active_diff` | 0.09664 | -1.000 | 1.000 |
     | `baron_buff_remaining_diff` | 0.09626 | -180.000 | 180.000 |
     | `elder_active_diff` | 0.00544 | -1.000 | 1.000 |
     | `elder_buff_remaining_diff` | 0.00542 | -150.000 | 150.000 |
     | `alive_diff` | 0.20736 | -5.000 | 5.000 |
     | `hp_pct_sum_diff` | 0.84972 | -62.250 | 99.620 |
     | `respawn_timer_diff` | 0.22423 | -330.000 | 390.000 |
     | `ults_ready_diff` | 0.45755 | -5.000 | 5.000 |
     | `game_time` | 1.00000 | 3.000 | 3555.000 |
     | `next_dragon_timer` | 0.79504 | 0.000 | 360.000 |
     | `next_baron_timer` | 0.85247 | 0.000 | 1497.000 |
     | `patch_num` (candidate) | 1.00000 | 15.010 | 16.170 |
     | `blue_side` | 1.00000 | 1.000 | 1.000 |
     - Cross-check against `objectives` table on 3 games with Baron, inhibitors, and Elder Dragon (`83121f02-898f-4172-8cc7-9bb2c88c5509` in series `2748705`, `6d5e13d7-03e0-4e34-993e-603df7cbdb2c` in series `2748721`, `ab7eabbf-18e8-464e-bb5d-00048004aee1` in series `2754338`):
       - `83121f02` (Blue `47370` vs Red `47380`): 3 Baron kills (`1585s` Blue, `1996s`/`2401s` Red) â†’ `baron_active_diff` `nz=0.1903, min=-1, max=1`; 1 Elder kill (`2457s` Blue) â†’ `elder_active_diff` `nz=0.0539, min=0, max=1`; 4 Red inhibitor destroys minus 2 respawns â†’ `inhibitors_diff` `nz=0.2156, min=-2, final=-2`, `total_inhibitors_diff` `nz=0.2643, final=-4`; 5 Blue vs 11 Red tower destroys â†’ `towers_diff` `nz=0.5275, min=-6, max=2, final=-6`.
       - `6d5e13d7` (Blue `47370` vs Red `53165`): 2 Baron kills (`1662s` Blue, `2156s` Red) â†’ `baron_active_diff` `nz=0.1553, min=-1, max=1`; 1 Elder kill (`2186s` Red) â†’ `elder_active_diff` `nz=0.0642, min=-1, max=0`; 2 Red inhibitor destroys, 0 respawns â†’ `inhibitors_diff` & `total_inhibitors_diff` `nz=0.0167, final=-2`; 4 Blue vs 10 Red tower destroys â†’ `towers_diff` `nz=0.5237, min=-6, max=3, final=-6`.
       - `ab7eabbf` (Blue `52817` vs Red `47961`): 3 Red Baron kills (`1600s, 2015s, 2395s`) â†’ `baron_active_diff` `nz=0.1782, min=-1, final=-1`; 1 Red Elder kill (`2436s`) â†’ `elder_active_diff` `nz=0.0170, min=-1, final=-1`; 4 Red inhibitor destroys minus 3 respawns â†’ `inhibitors_diff` `nz=0.1297, min=-3, final=-1`, `total_inhibitors_diff` `nz=0.1297, final=-4`; 3 Blue vs 11 Red tower destroys â†’ `towers_diff` `nz=0.4436, min=-8, max=2, final=-8`.
       - All 5 checked features match `objectives` 100%; none are wrongly zero.
  2. **Series-grouped CV (`GroupKFold` + inner `StratifiedGroupKFold` by `series_id`) and `patch_num` ablation (`744` series, `1,737` games, `1,145,775` rows):**
     | Variant | Features | Log Loss | Brier | ROC AUC | Accuracy | Max Decile Error (All / Quantile / Uniform) | Mean Pred Blue WP (`t <= 60 s`) | Actual Blue Win Rate |
     |---|---:|---:|---:|---:|---:|---|---:|---:|
     | With `patch_num` | 35 | `0.5229` (`0.522890`) | `0.1785` (`0.178512`) | `0.8037` (`0.803701`) | `0.7123` | `0.0139` (`1.39 pts` / `1.10 pts` / `1.39 pts`) | `0.5231` (`0.523080`) | `0.5279` (`0.527922`) |
     | **Without `patch_num` (kept)** | **34** | **`0.5212` (`0.521179`)** | **`0.1778` (`0.177831`)** | **`0.8054` (`0.805407`)** | **`0.7131`** | **`0.0111` (`1.11 pts` / `0.95 pts` / `1.11 pts`)** | **`0.5202` (`0.520161`)** | **`0.5279` (`0.527922`)** |
     - Decision: Dropping `patch_num` **improves** log loss by `-0.001711` (and improves Brier, AUC, and calibration error), so `patch_num` is dropped per the `0.003` rule.
  3. **Final model (`without_patch_num`, series-grouped) metrics by game-time bucket:**
     | Game-Time Bucket | Rows | Games | Log Loss | Brier | ROC AUC | Accuracy | Mean Pred WP | Actual Win Rate | Max Decile Error |
     |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
     | `0-10 min` (`t <= 600 s`) | 347,257 | 1,737 | `0.6629` | `0.2356` | `0.6260` | `0.5842` | `0.5259` | `0.5277` | `0.0852` |
     | `10-20 min` (`600 < t <= 1200 s`) | 347,200 | 1,736 | `0.5431` | `0.1847` | `0.7924` | `0.7108` | `0.5280` | `0.5276` | `0.0266` |
     | `20-30 min` (`1200 < t <= 1800 s`) | 321,593 | 1,736 | `0.3878` | `0.1258` | `0.9038` | `0.8169` | `0.5275` | `0.5253` | `0.0237` |
     | `30+ min` (`t > 1800 s`) | 129,725 | 1,152 | `0.4139` | `0.1339` | `0.8913` | `0.8071` | `0.5012` | `0.5041` | `0.0436` |
  4. Regenerated `artifacts/wp_model/oof_predictions.parquet` and all 5 WP curve plots under `artifacts/wp_model/plots/`.
  5. Command: `.\.venv\Scripts\python.exe -m pytest tests/test_wp_model.py -q` â†’ `11 passed in 2.75s`.
- **Unverified / notes:** None.

---

## Step C â€” Smooth Canvas Replay with WP Timeline
- **Status:** pass
- **Files changed:** `app/replay.py`, `tests/test_replay.py`, `docs/progress.md`, `docs/workflow-log.md`
- **Acceptance check & output:**
  - Command: `.\.venv\Scripts\python.exe -m pytest tests/test_replay.py -q` â†’ `15 passed in 6.34s` (including headless Streamlit `AppTest` and headless Microsoft Edge browser test `test_headless_edge_browser_playback_and_wp_timeline`).
  - **JSON payload structure (`build_replay_payload`):**
    - Loads raw ~2 s player samples from `artifacts/states/{series_id}.parquet`, alive status, HP, kill events, and objective events once per game.
    - Includes `timelines.wp_blue` (`[[t, value], ...]` populated from the Step B `artifacts/wp_model/oof_predictions.parquet`, `580` points for game `a314f0ab-93ec-4567-9eaf-db1fca0067f3`) and `annotations` (`[]`, structured as `[t_start, t_end, label, player_id, value]`).
  - **60 fps HTML5 `<canvas>` minimap + synced WP timeline (`build_replay_component_html`):**
    - Renders `#minimap-canvas` (`540x540` fixed CSS size) and `#wp-timeline-canvas` (`540x86` under the map) labeled `"Blue win probability (model estimate)"` with a vertical playhead and marker dot synced to `state.currentT` on every `requestAnimationFrame` tick (and click-to-scrub on the WP chart).
    - Snap/fade threshold used: `MAX_WALK_SPEED_UPS = 600.0` units/s for recalls/teleports, `MAX_INTERP_GAP_S = 10.0` s for unknown-position fade.
  - **Browser verification in headless Microsoft Edge (`msedge.exe --headless=new`):**
    1. **Recall snaps to base (`> 600 units/s`):** Miss Fortune (`player_id=28898`, `t=233 -> 240 s`, `1,683 u/s`) holds `(3798.0, 11884.0)` at `t=236.5 s` (`mode="snap"`) and snaps to Blue fountain `(422.0, 599.0)` at `t=240.0 s`.
    2. **Dead player does not glide and snaps to fountain on respawn:** Leona (`player_id=20733`, dead `t=400..411.8 s`) stays grey at death spot `(3659.0, 9692.0)` with `alive=False, mode="dead"` at `t=405.0 s`, and snaps to Red fountain `(14340.0, 14391.0)` at `t=412.0 s`.
    3. **8x playback stays smooth:** Clicking `8x` and `Play` advances `state.currentT` from `232.0 s` to `240.0 s` across `60` `requestAnimationFrame` ticks (`60 fps`) with `0` Streamlit reruns, while updating `state.currentWpBlue` and the WP playhead.
    4. **Side panels do not fade or unmount:** Verified `objNodeBefore === objNodeAfter` and `plNodeBefore === plNodeAfter` (`panels_same_dom_node=True`) and `Recent (60 s):` updates in-place inside `#objective-timers`.
  - **Map background asset flag (Phase 5 note):** `app/replay.py` uses `app/assets/summoners_rift.png` (`512x512` PNG, `502,690` bytes, standard Summoner's Rift `map11.png` minimap texture from Riot Data Dragon) with a programmatic fallback if absent. **Flagged as a Riot/League asset for Phase 5 review/replacement.**
- **Unverified / notes:** None.

---

## Step D â€” Phase 4 Tasks (4.1, 4.2, 4.5, 4.6)

### Task 4.1 â€” 15 s windows per player and window values (`src/windows.py`)
- **Status:** pass
- **Files changed:** `src/windows.py`, `tests/test_windows.py`, `docs/progress.md`, `docs/workflow-log.md`, `artifacts/windows.parquet` (git-ignored), `artifacts/windows_summary.json` (git-ignored), `artifacts/windows_report.md` (git-ignored)
- **Acceptance check & output:**
  - Small 3-game test (`.\.venv\Scripts\python.exe -m src.windows --series 2754338`): `3,880` player windows across 3 games, mean value = `0.0000` WP pts (`+0.1123` WP pts on Blue side), SD = `6.0197` WP pts, mean consecutive 3 s `|Î”WP|` = `1.1702` WP pts.
  - Full run across all `1,737` games (`744` series, `282` players): `2,267,440` non-overlapping 15 s player windows (`t_start % 15 == 0`, `t_end = t_start + 15`).
  - **Calibration check:**
    - Overall mean window value: `+0.000000` (`+0.0000` WP pts)
    - Blue-side mean window value: `+0.000056` (`+0.0056` WP pts)
    - Red-side mean window value: `-0.000056` (`-0.0056` WP pts)
  - **Distribution of 15 s window values (`value = WP(end) - WP(start)` from player's team view):**
    | Metric | Probability (`[-1, 1]`) | WP Points (`Ã— 100`, stride=15s) | WP Points (`Ã— 100`, stride=3s) |
    |---|---:|---:|---:|
    | Count (player-windows) | 2,267,440 | 2,267,440 | 11,370,900 |
    | Mean | +0.000000 | +0.0000 | +0.0000 |
    | SD (std) | 0.055000 | 5.5000 | 5.5302 |
    | Mean `|value|` | 0.032118 | 3.2118 | 3.2244 |
    | Min | -0.700903 | -70.0903 | -73.9596 |
    | p01 (1st pct) | -0.168751 | -16.8751 | -17.0377 |
    | p05 (5th pct) | -0.085456 | -8.5456 | -8.5988 |
    | p10 (10th pct) | -0.054501 | -5.4501 | -5.4766 |
    | p25 (25th pct) | -0.017032 | -1.7032 | -1.7073 |
    | p50 (Median) | +0.000000 | +0.0000 | +0.0000 |
    | p75 (75th pct) | +0.017032 | +1.7032 | +1.7073 |
    | p90 (90th pct) | +0.054501 | +5.4501 | +5.4766 |
    | p95 (95th pct) | +0.085456 | +8.5456 | +8.5988 |
    | p99 (99th pct) | +0.168751 | +16.8751 | +17.0377 |
    | Max | +0.700903 | +70.0903 | +73.9596 |
  - **Consecutive 3 s WP change noise check (`|WP(t+3) - WP(t)|` across `1,144,038` consecutive 3 s pairs):**
    - Mean `|WP(t+3) - WP(t)|`: `0.012394` (`1.2394` WP pts)
    - Signed SD of `WP(t+3) - WP(t)`: `0.031686` (`3.1686` WP pts)
    - Percentiles of `|WP(t+3) - WP(t)|` (WP pts): `p50 = 0.0000`, `p75 = 1.0727`, `p90 = 4.1650`, `p95 = 6.5584`, `p99 = 14.4764`, `max = 57.5567`.
  - Command: `.\.venv\Scripts\python.exe -m pytest tests/test_windows.py -q` â†’ `2 passed in 0.45s`.
- **Unverified / notes:** Per-instance 15 s window SD is `5.50` WP pts (smaller than the `8` WP pts initial rule-of-thumb in `AGENTS.md Â§5`).

### Task 4.2 â€” Window features and `docs/features.md` (`src/window_features.py`)
- **Status:** pass
- **Files changed:** `src/window_features.py`, `docs/features.md`, `tests/test_window_features.py`, `docs/progress.md`, `docs/workflow-log.md`, `artifacts/window_features.parquet` (git-ignored)
- **Acceptance check & output:**
  - Small 3-game test (`.\.venv\Scripts\python.exe -m src.window_features --series 2754338`): `3,880` rows across 3 games, `86` columns, zero NaNs in required spatial/timing/cooldown features.
  - Full run across all `1,737` games (`744` series): wrote `artifacts/window_features.parquet` (`2,267,440` rows, `86` columns).
  - Zone distribution (`2,267,440` windows): `mid_lane = 482,316`, `bot_lane = 375,384`, `own_jungle = 335,180`, `top_lane = 318,014`, `river = 267,154`, `own_base = 177,774`, `dragon_pit = 109,455`, `baron_pit = 104,263`, `enemy_jungle = 84,807`, `enemy_base = 13,093`.
  - Phase distribution: `early_0_14 = 954,900`, `mid_14_25 = 761,610`, `late_25_plus = 550,930`.
  - Documented all columns and causal definitions in `docs/features.md`.
  - Command: `.\.venv\Scripts\python.exe -m pytest tests/test_window_features.py -q` â†’ `2 passed in 0.93s`.
- **Unverified / notes:** None.

### Task 4.5 â€” Heatmap differences per player vs role average by phase (`src/heatmaps.py`)
- **Status:** pass
- **Files changed:** `src/heatmaps.py`, `tests/test_heatmaps.py`, `docs/progress.md`, `docs/workflow-log.md`, `artifacts/heatmaps/{player_heatmaps.parquet,top_heatmap_cells.csv,heatmap_report.md,plots/*.png}` (git-ignored)
- **Acceptance check & output:**
  - Small 3-game test (`.\.venv\Scripts\python.exe -m src.heatmaps --series 2754338`): `1,583` player-phase-cell rows across 10 players and 3 phases (`0â€“14`, `14â€“25`, `25+ min`), `427` over-occupied on-map cells, all linking to replay moments (`?game_id=...&t=...&series_id=...`).
  - Full run across all `1,737` games (`282` players):
    - `player_heatmaps.parquet`: `119,601` `(player_id, role, game_phase, gx, gy)` cells on a `15 Ã— 15` (`1,000 Ã— 1,000` unit) side-normalized grid (`(x, y)` on Blue; `(15000 - y, 15000 - x)` on Red across the river diagonal).
    - `top_heatmap_cells.csv`: `16,188` over-occupied on-map cells (`freq_diff > +0.2%`, `n >= 3`, excluding `own_base`) with `mean_value_pts` and replay deep links.
    - Generated 5 Cloud9 Kia 3-phase heatmap PNGs under `artifacts/heatmaps/plots/` (`heatmap_thanatos_top.png`, `heatmap_blaber_jg.png`, `heatmap_loki_mid.png`, `heatmap_zven_bot.png`, `heatmap_vulcan_sup.png`) and `artifacts/heatmaps/heatmap_report.md`:
      - Example Cloud9 Kia highlights: **Thanatos** (`top`, `14â€“25 min`, cell `(12, 5)` `bot_lane`, `n=36`, `+0.28%` vs role, mean value `-1.29` WP pts, `?game_id=e2cadf31-d3f6-444a-a937-606a25000c12&t=1080&series_id=2825038`); **Blaber** (`jg`, `25+ min`, cell `(8, 4)` `own_jungle`, `n=48`, `+0.45%` vs role, mean value `-1.04` WP pts, `?game_id=cb309ffc-c8e1-4c18-bc98-da0769186711&t=1665&series_id=2796178`); **Loki** (`mid`, `25+ min`, cell `(7, 4)` `own_jungle`, `n=17`, `+0.31%` vs role, mean value `-2.61` WP pts, `?game_id=cc5c8d74-36cb-4230-b8b3-b48a65ea2fa6&t=2475&series_id=3000372`); **Zven** (`bot`, `25+ min`, cell `(10, 4)` `dragon_pit`, `n=29`, `+0.41%` vs role, mean value `-2.75` WP pts, `?game_id=aeb25ea8-4b5f-44c9-a7e7-bfd4e9465d7c&t=1695&series_id=2796222`); **Vulcan** (`sup`, `25+ min`, cell `(8, 7)` `mid_lane`, `n=50`, `+0.52%` vs role, mean value `-1.17` WP pts, `?game_id=a13c03df-d755-4aba-867f-ed2ca16432ec&t=2310&series_id=2964597`).
  - Command: `.\.venv\Scripts\python.exe -m pytest tests/test_heatmaps.py -q` â†’ `3 passed in 0.87s`.
- **Unverified / notes:** Caught and stripped trailing whitespace in `meta/players.csv` (`"Loki "` â†’ `"Loki"`).

### Task 4.6 â€” Value-guided discovery (`src/discovery.py`)
- **Status:** pass
- **Files changed:** `src/discovery.py`, `tests/test_discovery.py`, `docs/progress.md`, `docs/workflow-log.md`, `artifacts/discovery_report.md` (git-ignored), `artifacts/discovery/{discovery_report.md,candidate_patterns.json,candidate_patterns.csv,shap_importance.csv,shap_summary.png,metrics.json}` (git-ignored)
- **Acceptance check & output:**
  - Small 2-series test (`.\.venv\Scripts\python.exe -m src.discovery --series 2754338 2754505`): `4,578` eligible windows, `1,382` 1:1 matched case-control windows, `12` candidate patterns evaluated with replay links.
  - Full run across all `1,737` games (`744` series, `1,727,828` eligible active on-map windows):
    - **Matched case-control dataset:** `160,000` windows (`80,000` sharp-drop cases with `Î”WP_30s < -5.0` WP pts vs `80,000` controls with `Î”WP_30s >= -1.0` WP pt, matched `1:1` within `(role, game_phase, wp_start_decile)` strata).
    - **Series-grouped 5-fold LightGBM classifier (`GroupKFold` by `series_id`):** Held-out ROC AUC = `0.6067`, Log Loss = `0.6717`, Brier = `0.2398`, Accuracy = `0.5738`.
    - **Top 10 TreeSHAP features (`mean(|SHAP|)`):**
      1. `next_dragon_timer` (`0.0819`, lower timer â†’ higher drop risk)
      2. `enemies_within_2500` (`0.0657`, more nearby enemies â†’ higher drop risk)
      3. `depth_from_own_base` (`0.0634`, nonlinear / skirmish depth)
      4. `team_spread` (`0.0599`, higher spread â†’ higher drop risk)
      5. `game_time` (`0.0518`, context)
      6. `time_since_death` (`0.0490`)
      7. `dist_nearest_enemy` (`0.0440`, closer enemy â†’ higher drop risk)
      8. `team_alive_diff` (`0.0407`)
      9. `next_baron_timer` (`0.0403`, lower timer â†’ higher drop risk)
      10. `unspent_gold` (`0.0397`, higher unspent gold â†’ higher drop risk)
    - **12 candidate macro patterns discovered (`>= 10` required, each with 3 replay deep links in `artifacts/discovery/discovery_report.md`):**
      | # | Pattern ID | Candidate Pattern | `n` (Games) | Sharp-Drop Rate (Lift) | Mean 15 s Value (95% CI, WP pts) | Mean 30 s Î”WP (95% CI, WP pts) | Example Replay Link |
      |---:|---|---|---:|---:|---:|---:|---|
      | 1 | `P07_contesting_while_team_numbers_down` | Forward on map while team has fewer players alive (4v5/3v5) | 27,689 (1,732) | `27.2%` (`1.58x`) | `-1.20` (`[-1.29, -1.10]`) | `-1.53` (`[-1.64, -1.41]`) | `?game_id=2a0c9e10-95c8-4194-9dce-3931a78961b1&t=2055&series_id=2821006` |
      | 2 | `P11_long_since_reset_isolated_with_gold` | Outside base > 150 s since reset with >= 1,500 unspent gold while outnumbered | 12,174 (1,683) | `21.1%` (`1.23x`) | `-0.56` (`[-0.68, -0.43]`) | `-0.79` (`[-0.95, -0.64]`) | `?game_id=6b29872a-b69e-478f-944e-d14087a2c057&t=1560&series_id=2782466` |
      | 3 | `P10_forward_posture_against_enemy_baron` | Pushing past own tower line while enemy Baron buff is active | 16,156 (1,430) | `19.9%` (`1.15x`) | `-0.31` (`[-0.42, -0.20]`) | `-0.74` (`[-0.89, -0.59]`) | `?game_id=fcd4de56-994e-4198-9e0f-5aba16f5dc9f&t=2130&series_id=2783612` |
      | 4 | `P08_high_team_spread_near_baron_late` | Team split wide (> 3,800 spread) while Baron is up/spawning in mid/late game | 4,504 (1,148) | `17.0%` (`0.98x`) | `-0.37` (`[-0.52, -0.22]`) | `-0.65` (`[-0.85, -0.46]`) | `?game_id=ddec53ce-2e06-492a-af76-3403b11d5622&t=2355&series_id=2781263` |
      | 5 | `P02_outnumbered_near_spawning_objective` | Outnumbered locally near Dragon/Baron pit within 45 s of objective | 98,867 (1,736) | `24.5%` (`1.42x`) | `-0.42` (`[-0.47, -0.37]`) | `-0.43` (`[-0.49, -0.36]`) | `?game_id=fcd4de56-994e-4198-9e0f-5aba16f5dc9f&t=2130&series_id=2783612` |
      | 6 | `P04_high_unspent_gold_before_objective` | Carrying >= 2,000 unspent gold outside base within 60 s of major objective | 4,131 (1,196) | `18.7%` (`1.09x`) | `-0.12` (`[-0.34, +0.09]`) | `-0.41` (`[-0.69, -0.13]`) | `?game_id=6b29872a-b69e-478f-944e-d14087a2c057&t=1605&series_id=2782466` |
      | 7 | `P12_carry_frontlining_closest_to_enemy` | Bot/Mid carry positioned closer to enemies than to any teammate in mid/late game | 15,496 (1,725) | `17.8%` (`1.03x`) | `-0.32` (`[-0.41, -0.23]`) | `-0.32` (`[-0.43, -0.20]`) | `?game_id=fcd4de56-994e-4198-9e0f-5aba16f5dc9f&t=2130&series_id=2783612` |
      | 8 | `P09_river_entry_isolated_no_ult` | Entering river/objective corridor without ultimate ready and isolated from allies | 23,862 (1,736) | `19.5%` (`1.13x`) | `-0.27` (`[-0.35, -0.20]`) | `-0.28` (`[-0.37, -0.18]`) | `?game_id=14c40711-a0ff-4a6d-b0f4-8b876452499c&t=2205&series_id=2820984` |
      | 9 | `P03_low_hp_overstay_outnumbered` | Low HP (< 45%) far from own standing tower while locally outnumbered | 6,335 (1,265) | `19.1%` (`1.11x`) | `-0.26` (`[-0.45, -0.07]`) | `-0.22` (`[-0.47, +0.03]`) | `?game_id=fcd4de56-994e-4198-9e0f-5aba16f5dc9f&t=2130&series_id=2783612` |
      | 10 | `P05_sidelane_overextension_outnumbered` | Mid/late-game sidelane push past river while locally outnumbered by enemies | 20,415 (1,735) | `15.7%` (`0.91x`) | `-0.12` (`[-0.20, -0.04]`) | `-0.20` (`[-0.30, -0.10]`) | `?game_id=f0f85553-7a92-40e3-9a79-7ed13b4c956f&t=1935&series_id=2847243` |
      | 11 | `P01_deep_isolated_in_enemy_territory` | Deep in enemy territory while isolated from teammates | 80,986 (1,737) | `18.4%` (`1.07x`) | `-0.10` (`[-0.14, -0.07]`) | `-0.13` (`[-0.18, -0.08]`) | `?game_id=f0f85553-7a92-40e3-9a79-7ed13b4c956f&t=1935&series_id=2847243` |
      | 12 | `P06_engage_with_team_ult_deficit_outnumbered` | Close enemy proximity while team has >= 2 fewer ults ready and no local numbers advantage | 30,710 (1,610) | `17.9%` (`1.04x`) | `+0.05` (`[-0.02, +0.12]`) | `-0.01` (`[-0.10, +0.08]`) | `?game_id=fcd4de56-994e-4198-9e0f-5aba16f5dc9f&t=2130&series_id=2783612` |
  - Command: `.\.venv\Scripts\python.exe -m pytest -q` â†’ `76 passed in 23.88s`.
- **Unverified / notes:** Tasks 4.3, 4.4, and 4.7â€“4.10 are skipped per instructions because they require domain-lead behaviour definitions (`docs/behaviours.md`) or human expert labels (`labels.csv`).

---

## Step E â€” Positional WP Model & Per-Bucket Calibration
- **Status:** pass
- **Files changed:** `src/wp_features.py`, `src/wp_model.py`, `tests/test_wp_features.py`, `tests/test_wp_model.py`, `docs/features.md`, `docs/progress.md`, `docs/workflow-log.md`, `artifacts/wp_features.parquet` (git-ignored), `artifacts/wp_model/*` (git-ignored)
- **Acceptance check & output:**
  1. **Causal positional features added to `src/wp_features.py` (`18` features, `MONOTONE_CONSTRAINTS = 0`):**
     - `blue_players_near_baron`, `red_players_near_baron`, `baron_numbers_diff` (`<= 2,500` units of Baron pit `(5007, 10471)` when `next_baron_timer <= 60 s`, else `0`)
     - `blue_players_near_dragon`, `red_players_near_dragon`, `dragon_numbers_diff` (`<= 2,500` units of Dragon pit `(9866, 4414)` when `next_dragon_timer <= 60 s`, else `0`)
     - `blue_centroid_dist_max`, `red_centroid_dist_max`, `centroid_dist_max_diff` and `blue_centroid_dist_mean`, `red_centroid_dist_mean`, `centroid_dist_mean_diff` (from alive team centroid)
     - `blue_dead_or_far_baron`, `red_dead_or_far_baron`, `dead_or_far_baron_diff` and `blue_dead_or_far_dragon`, `red_dead_or_far_dragon`, `dead_or_far_dragon_diff` (players dead or `> 5,000` units from active/spawning Baron or Dragon)
     - Tested on 3-game series `2754338` (`tests/test_wp_features.py`, including future-position corruption leakage checks at `T = 450, 900, 1350 s`): `9 passed in 2.28s`.
     - Regenerated `artifacts/wp_features.parquet`: `1,145,775` rows, `1,737` games, `116` columns.
  2. **Series-grouped 5-fold CV comparison (`744` series, `1,737` games, `1,145,775` rows) â€” Old vs New Model (Overall & by Game-Time Bucket):**
     | Bucket / Scope | Model | Features | Log Loss | Brier | ROC AUC | Accuracy | Max Decile Error |
     |---|---|---:|---:|---:|---:|---:|---:|
     | **Overall (`All rows`)** | Old Model (Step B, no positional) | 34 | `0.5212` (`0.521179`) | `0.1778` (`0.177831`) | `0.8054` (`0.805407`) | `0.7131` | `0.0111` (`1.11 pts`) |
     | **Overall (`All rows`)** | New Positional (before bucket cal) | 52 | `0.5212` (`0.521164`) | `0.1779` (`0.177863`) | `0.8054` (`0.805418`) | `0.7136` | `0.0114` (`1.14 pts`) |
     | **Overall (`All rows`)** | **New Positional (after bucket cal, kept)** | **52** | **`0.5211` (`0.521072`)** | **`0.1779` (`0.177855`)** | **`0.8054` (`0.805426`)** | **`0.7136`** | **`0.0114` (`1.14 pts`)** |
     | `0-10 min` (`t <= 600 s`) | Old / New (before bucket cal) â†’ **New (after)** | 34 / 52 â†’ **52** | `0.6629` / `0.6627` â†’ **`0.6628`** | `0.2356` / `0.2355` â†’ **`0.2356`** | `0.6260` / `0.6265` â†’ **`0.6265`** | `0.5842` â†’ **`0.5842`** | `8.52 pts` / `8.76 pts` â†’ **`2.57 pts` (`0.0257`)** |
     | `10-20 min` (`600 < t <= 1200 s`) | Old / New (before bucket cal) â†’ **New (after)** | 34 / 52 â†’ **52** | `0.5431` / `0.5432` â†’ **`0.5432`** | `0.1847` / `0.1847` â†’ **`0.1847`** | `0.7924` / `0.7925` â†’ **`0.7925`** | `0.7108` â†’ **`0.7121`** | `2.66 pts` / `2.71 pts` â†’ **`2.71 pts` (`0.0271`)** |
     | `20-30 min` (`1200 < t <= 1800 s`) | Old / New (before bucket cal) â†’ **New (after)** | 34 / 52 â†’ **52** | `0.3878` / `0.3878` â†’ **`0.3878`** | `0.1258` / `0.1259` â†’ **`0.1259`** | `0.9038` / `0.9037` â†’ **`0.9037`** | `0.8169` â†’ **`0.8168`** | `2.37 pts` / `2.41 pts` â†’ **`2.41 pts` (`0.0241`)** |
     | `30+ min` (`t > 1800 s`) | Old / New (before bucket cal) â†’ **New (after)** | 34 / 52 â†’ **52** | `0.4139` / `0.4140` â†’ **`0.4128`** | `0.1339` / `0.1340` â†’ **`0.1338`** | `0.8913` / `0.8912` â†’ **`0.8911`** | `0.8071` â†’ **`0.8072`** | `4.36 pts` / `4.42 pts` â†’ **`2.76 pts` (`0.0276`)** |
  3. **Early-game & late-game bucket calibration (`BucketCalibrator` in `src/wp_model.py`):**
     - Every game-time bucket is now strictly within `3.0 pts` (`2.57 pts`, `2.71 pts`, `2.41 pts`, `2.76 pts`; `all_time_buckets_within_3pts = True`), and overall log loss improved to `0.521072` (`< 0.521179` old model).
  4. **Sanity check on 3 real games where a team took Baron while the opposing team had an alive player `> 5,000` units away:**
     | Game ID (`Series`) | Baron Kill Time (`Taker`) | Split Player (`> 5,000` units from Baron pit) | Window Before Baron | Split Team WP (Old Model) | Split Team WP (New Model) | Taker Team WP (`Old â†’ New`, Î”WP) |
     |---|---|---|---|---:|---:|---|
     | `decb7868-ed44-4bda-a3a4-1b40e1d2f0fc` (`2781270`) | `t = 1643 s` (Red) | Blue `Naak Nako` (Aatrox top, `10,657 â†’ 9,819 â†’ 8,152 u`) | `-60 s` (`1581 s`)<br>`-30 s` (`1611 s`)<br>`0 s` (`1641 s`) | `40.20%`<br>`34.19%`<br>`34.16%` | `37.17%` (`-3.03 pts`)<br>`31.23%` (`-2.95 pts`)<br>`31.23%` (`-2.92 pts`) | `59.80% â†’ 62.83%` (`+3.03 pts`)<br>`65.81% â†’ 68.77%` (`+2.95 pts`)<br>`65.84% â†’ 68.77%` (`+2.92 pts`) |
     | `a13c03df-d755-4aba-867f-ed2ca16432ec` (`2964597`, Cloud9 Kia) | `t = 2710 s` (Red) | Blue `Vulcan` / `Loki` (Bard sup / Ryze mid, `9,249 â†’ 6,619 â†’ 5,162 u`) | `-60 s` (`2649 s`)<br>`-30 s` (`2679 s`)<br>`0 s` (`2709 s`) | `41.31%`<br>`40.20%`<br>`17.23%` | `38.70%` (`-2.62 pts`)<br>`38.70%` (`-1.50 pts`)<br>`16.23%` (`-1.00 pts`) | `58.69% â†’ 61.30%` (`+2.62 pts`)<br>`59.80% â†’ 61.30%` (`+1.50 pts`)<br>`82.77% â†’ 83.77%` (`+1.00 pts`) |
     | `607e969e-33d8-4aeb-9958-3ebdd7a81089` (`2796141`) | `t = 2415 s` (Red) | Blue `Wizer` / `Roamer` (Rumble top / Viktor mid, `7,739 â†’ 10,592 â†’ 5,266 u`) | `-60 s` (`2352 s`)<br>`-30 s` (`2382 s`)<br>`0 s` (`2412 s`) | `19.55%`<br>`19.55%`<br>`24.42%` | `18.70%` (`-0.85 pts`)<br>`18.70%` (`-0.85 pts`)<br>`20.91%` (`-3.50 pts`) | `80.45% â†’ 81.30%` (`+0.85 pts`)<br>`80.45% â†’ 81.30%` (`+0.85 pts`)<br>`75.58% â†’ 79.09%` (`+3.50 pts`) |
  5. Regenerated `artifacts/wp_model/oof_predictions.parquet` and all 5 WP plots under `artifacts/wp_model/plots/`. Command: `.\.venv\Scripts\python.exe -m pytest tests/test_wp_features.py tests/test_wp_model.py -q` â†’ `20 passed in 4.92s`.
- **Unverified / notes:** None.

---

## Step F â€” Rerun Downstream with Positional WP Model & Multi-Horizon Values

### Step F.1 (Tasks 4.1 & 4.2) â€” Three-horizon window values (`15 s`, `60 s`, `until next major objective`)
- **Status:** pass
- **Files changed:** `src/windows.py`, `tests/test_windows.py`, `docs/features.md`, `docs/progress.md`, `docs/workflow-log.md`, `artifacts/windows.parquet` (git-ignored), `artifacts/windows_summary.json` (git-ignored), `artifacts/windows_report.md` (git-ignored), `artifacts/window_features.parquet` (git-ignored)
- **Acceptance check & output:**
  - Small 3-game test (`.\.venv\Scripts\python.exe -m src.windows --series 2754338`): `3,880` player windows across 3 games, mean value = `0.0000` WP pts across all 3 horizons, SD = `6.0055` WP pts (15 s).
  - Full run across all `1,737` games (`744` series, `282` players): `2,267,440` player windows stored in `artifacts/windows.parquet` and `artifacts/window_features.parquet` (`97` columns); `26.89%` of windows resolve at a Baron, Dragon, Elder, or Atakhan kill within `90 s` (remaining `73.11%` use the `90 s` cap).
  - **Distribution of Window Values Across Three Horizons (WP Points, `100 Ã— (WP(end) - WP(start))`):**
    | Metric | 15 s Horizon (`value_15s_pts`) | 60 s Horizon (`value_60s_pts`) | Until Next Major Objective / 90 s Cap (`value_obj_pts`) |
    |---|---:|---:|---:|
    | Count (player-windows) | 2,267,440 | 2,267,440 | 2,267,440 |
    | Mean | +0.0000 | +0.0001 | +0.0001 |
    | SD (std) | 5.4653 | 9.1984 | 9.9033 |
    | Mean `|value|` | 3.1962 | 6.0062 | 6.6828 |
    | Min | -70.7576 | -72.9437 | -74.1725 |
    | p01 (1st pct) | -16.6933 | -26.8883 | -28.1590 |
    | p05 (5th pct) | -8.4356 | -14.7113 | -15.9543 |
    | p10 (10th pct) | -5.4496 | -10.0647 | -11.1478 |
    | p25 (25th pct) | -1.7262 | -3.8914 | -4.5602 |
    | p50 (Median) | +0.0000 | +0.0000 | +0.0000 |
    | p75 (75th pct) | +1.7262 | +3.8914 | +4.5602 |
    | p90 (90th pct) | +5.4496 | +10.0647 | +11.1478 |
    | p95 (95th pct) | +8.4356 | +14.7113 | +15.9543 |
    | p99 (99th pct) | +16.6933 | +26.8883 | +28.1590 |
    | Max | +70.7576 | +72.9437 | +74.1725 |
  - Command: `.\.venv\Scripts\python.exe -m pytest tests/test_windows.py tests/test_window_features.py -q` â†’ `4 passed in 1.10s`.
- **Unverified / notes:** None.

### Step F.2 (Task 4.5) â€” Rerun heatmap differences with the new positional WP values (`src/heatmaps.py`)
- **Status:** pass
- **Files changed:** `src/heatmaps.py`, `docs/progress.md`, `docs/workflow-log.md`, `artifacts/heatmaps/{player_heatmaps.parquet,top_heatmap_cells.csv,heatmap_report.md,plots/*.png}` (git-ignored)
- **Acceptance check & output:**
  - Small 3-game test (`.\.venv\Scripts\python.exe -m src.heatmaps --series 2754338`): `1,583` player-phase-cell rows across 10 players and 3 phases (`0â€“14`, `14â€“25`, `25+ min`), `388` over-occupied on-map cells with replay links.
  - Full run across all `1,737` games (`282` players):
    - `player_heatmaps.parquet`: `119,601` `(player_id, role, game_phase, gx, gy)` cells with `mean_value_pts` (15 s), `mean_value_60s_pts` (60 s), and `mean_value_obj_pts` (until objective).
    - `top_heatmap_cells.csv`: `16,188` over-occupied on-map cells (`freq_diff > +0.2%`, `n >= 3`) and 5 regenerated Cloud9 Kia player plots (`heatmap_thanatos_top.png`, `heatmap_blaber_jg.png`, `heatmap_loki_mid.png`, `heatmap_zven_bot.png`, `heatmap_vulcan_sup.png`).
    - Updated Cloud9 Kia highlights: **Thanatos** (`top`, `25+ min`, cell `(8, 11)` `enemy_jungle`, `n=11`, `+0.20%` vs role, mean value `-1.32` WP pts, `?game_id=126b5338-897f-4354-9327-4ccc7d66a1c0&t=1845&series_id=2825044`); **Blaber** (`jg`, `25+ min`, cell `(3, 5)` `own_jungle`, `n=39`, `+0.29%` vs role, mean value `-1.14` WP pts, `?game_id=51b64172-f59e-43c7-a81c-7ac587d72db7&t=1980&series_id=2911111`); **Loki** (`mid`, `25+ min`, cell `(7, 4)` `own_jungle`, `n=17`, `+0.31%` vs role, mean value `-2.70` WP pts, `?game_id=cc5c8d74-36cb-4230-b8b3-b48a65ea2fa6&t=2475&series_id=3000372`); **Zven** (`bot`, `25+ min`, cell `(10, 4)` `dragon_pit`, `n=29`, `+0.41%` vs role, mean value `-2.63` WP pts, `?game_id=aeb25ea8-4b5f-44c9-a7e7-bfd4e9465d7c&t=1695&series_id=2796222`); **Vulcan** (`sup`, `25+ min`, cell `(11, 11)` `mid_lane`, `n=23`, `+0.25%` vs role, mean value `-2.15` WP pts, `?game_id=8f37f37d-3c94-4efa-9321-b3f6a6d2ad6a&t=1965&series_id=2885344`).
  - Command: `.\.venv\Scripts\python.exe -m pytest tests/test_heatmaps.py -q` â†’ `3 passed in 0.87s`.
- **Unverified / notes:** None.

### Step F.3 & F.4 (Task 4.6) â€” Rerun value-guided discovery across 3 horizons and Old-vs-New model comparison (`src/discovery.py`)
- **Status:** pass
- **Files changed:** `src/discovery.py`, `tests/test_discovery.py`, `docs/progress.md`, `docs/workflow-log.md`, `artifacts/discovery_report.md` (git-ignored), `artifacts/discovery/{discovery_report.md,candidate_patterns.json,candidate_patterns.csv,pattern_windows.parquet,shap_importance.csv,shap_summary.png,metrics.json}` (git-ignored)
- **Acceptance check & output:**
  - Small 2-series test (`.\.venv\Scripts\python.exe -m src.discovery --series 2754338 2754505`): `4,578` eligible windows, `1,450` matched case-control windows, `12` candidate patterns evaluated across all 3 horizons.
  - Full run across all `1,737` games (`744` series, `1,727,828` eligible active on-map windows):
    - **Matched case-control dataset (`160,000` windows):** Series-grouped 5-fold LightGBM classifier ROC AUC = `0.6046`, Log Loss = `0.6726`, Brier = `0.2402`, Accuracy = `0.5720`.
    - **Replay link diversity check:** Every pattern has 3 example links from **3 distinct games**, all 12 primary links come from 12 distinct games, and **no game appears as an example for more than 2 patterns** across the entire 12-pattern corpus (verified in `tests/test_discovery.py`).
    - **All 12 candidate macro patterns with 15 s, 60 s, and until-objective values (`95% CI` in WP pts):**
      | # | Pattern ID | Candidate Pattern | `n` (Games) | Sharp-Drop Rate (Lift) | Mean 15 s Value (95% CI) | Mean 60 s Value (95% CI) | Mean Until-Obj Value (95% CI) | Example Replay Link |
      |---:|---|---|---:|---:|---:|---:|---:|---|
      | 1 | `P10_forward_posture_against_enemy_baron` | Pushing past own tower line while enemy Baron buff is active | 16,156 (1,430) | `19.6%` (`1.14x`) | `-0.31` (`[-0.42, -0.20]`) | **`-1.70`** (`[-1.89, -1.52]`) | **`-1.83`** (`[-2.01, -1.66]`) | `?game_id=fcd4de56-994e-4198-9e0f-5aba16f5dc9f&t=2130&series_id=2783612` |
      | 2 | `P04_high_unspent_gold_before_objective` | Carrying >= 2,000 unspent gold outside base within 60 s of major objective | 4,131 (1,196) | `18.5%` (`1.08x`) | `-0.15` (`[-0.36, +0.07]`) | **`-0.81`** (`[-1.15, -0.46]`) | **`-0.34`** (`[-0.68, -0.01]`) | `?game_id=fc48c224-b470-489a-9ef9-d7aa2f916fe3&t=1695&series_id=2796153` |
      | 3 | `P11_long_since_reset_isolated_with_gold` | Outside base > 150 s since last recall/reset with >= 1,500 unspent gold while outnumbered | 12,174 (1,683) | `21.0%` (`1.23x`) | `-0.53` (`[-0.66, -0.41]`) | **`-0.76`** (`[-0.94, -0.57]`) | **`-0.61`** (`[-0.81, -0.42]`) | `?game_id=9f4f0669-740c-4bdb-b64e-235c07b4c033&t=1950&series_id=2877321` |
      | 4 | `P07_contesting_while_team_numbers_down` | Forward on map while team has fewer players alive (4v5 or 3v5) | 27,689 (1,732) | `26.6%` (`1.55x`) | `-1.15` (`[-1.24, -1.06]`) | `-0.64` (`[-0.77, -0.51]`) | `-0.71` (`[-0.84, -0.58]`) | `?game_id=fd9b92ff-dbd4-4dc5-9f78-7afb16d42ae1&t=1875&series_id=2782451` |
      | 5 | `P08_high_team_spread_near_baron_late` | Team split wide (> 3,800 spread) while Baron is up/spawning in mid/late game | 4,504 (1,148) | `16.2%` (`0.94x`) | `-0.33` (`[-0.47, -0.18]`) | **`-0.60`** (`[-0.86, -0.33]`) | **`-0.53`** (`[-0.85, -0.22]`) | `?game_id=7e346673-cbf8-4f91-ab24-61e8ac43e281&t=1365&series_id=2914489` |
      | 6 | `P02_outnumbered_near_spawning_objective` | Outnumbered locally near Dragon/Baron pit within 45 s of objective | 98,867 (1,736) | `24.4%` (`1.43x`) | `-0.41` (`[-0.46, -0.36]`) | `-0.24` (`[-0.32, -0.16]`) | `-0.24` (`[-0.32, -0.17]`) | `?game_id=2a0c9e10-95c8-4194-9dce-3931a78961b1&t=2040&series_id=2821006` |
      | 7 | `P12_carry_frontlining_closest_to_enemy` | Bot/Mid carry positioned closer to enemies than to any teammate in mid/late game | 15,496 (1,725) | `17.7%` (`1.03x`) | `-0.30` (`[-0.39, -0.22]`) | `-0.21` (`[-0.36, -0.06]`) | `-0.29` (`[-0.45, -0.13]`) | `?game_id=cb33e048-7dbb-416a-9642-48aee6bbc8b5&t=1470&series_id=2914459` |
      | 8 | `P05_sidelane_overextension_outnumbered` | Mid/late-game sidelane push past river while locally outnumbered by enemies | 20,415 (1,735) | `15.3%` (`0.90x`) | `-0.11` (`[-0.18, -0.03]`) | **`-0.18`** (`[-0.30, -0.05]`) | `+0.01` (`[-0.13, +0.14]`) | `?game_id=f0f85553-7a92-40e3-9a79-7ed13b4c956f&t=1935&series_id=2847243` |
      | 9 | `P09_river_entry_isolated_no_ult` | Entering river/objective corridor without ultimate ready and isolated from allies | 23,862 (1,736) | `19.3%` (`1.13x`) | `-0.27` (`[-0.34, -0.20]`) | `-0.12` (`[-0.23, -0.00]`) | `-0.07` (`[-0.19, +0.06]`) | `?game_id=14c40711-a0ff-4a6d-b0f4-8b876452499c&t=2205&series_id=2820984` |
      | 10 | `P03_low_hp_overstay_outnumbered` | Low HP (< 45%) far from own standing tower while locally outnumbered | 6,335 (1,265) | `19.2%` (`1.12x`) | `-0.23` (`[-0.42, -0.04]`) | `-0.07` (`[-0.38, +0.24]`) | `+0.18` (`[-0.12, +0.48]`) | `?game_id=3cdf1419-7a5b-4304-9da4-1351c92a685d&t=1635&series_id=2796179` |
      | 11 | `P01_deep_isolated_in_enemy_territory` | Deep in enemy territory while isolated from teammates | 80,986 (1,737) | `18.2%` (`1.06x`) | `-0.10` (`[-0.14, -0.06]`) | `-0.04` (`[-0.10, +0.01]`) | `+0.06` (`[-0.00, +0.13]`) | `?game_id=51b64172-f59e-43c7-a81c-7ac587d72db7&t=1980&series_id=2911111` |
      | 12 | `P06_engage_with_team_ult_deficit_outnumbered` | Close enemy proximity while team has >= 2 fewer ults ready and no local numbers advantage | 30,710 (1,610) | `17.8%` (`1.04x`) | `+0.04` (`[-0.02, +0.11]`) | `+0.11` (`[-0.01, +0.22]`) | `+0.19` (`[+0.07, +0.31]`) | `?game_id=822e110e-065c-48b8-8422-f003f5d60612&t=1890&series_id=2754372` |
    - **Step F.4 Old vs New WP Model Comparison Table Across All Three Horizons (WP pts):**
      | Pattern ID | `n` | Old 15 s | Old 60 s | Old Until-Obj | New 15 s | New 60 s | New Until-Obj | 60 s / Obj vs 15 s (New) |
      |---|---:|---:|---:|---:|---:|---:|---:|---|
      | **`â˜… P10_forward_posture_against_enemy_baron`** | 16,156 | `-0.31` | `-1.67` | `-1.77` | `-0.31` | **`-1.70`** | **`-1.83`** | **60s -1.39 pts / Obj -1.52 pts steeper** |
      | **`â˜… P04_high_unspent_gold_before_objective`** | 4,131 | `-0.12` | `-0.79` | `-0.34` | `-0.15` | **`-0.81`** | **`-0.34`** | **60s -0.66 pts / Obj -0.20 pts steeper** |
      | **`â˜… P11_long_since_reset_isolated_with_gold`** | 12,174 | `-0.56` | `-0.78` | `-0.65` | `-0.53` | **`-0.76`** | **`-0.61`** | **60s -0.22 pts / Obj -0.08 pts steeper** |
      | `P07_contesting_while_team_numbers_down` | 27,689 | `-1.20` | `-0.71` | `-0.78` | `-1.15` | `-0.64` | `-0.71` | 60s +0.51 / Obj +0.44 pts |
      | **`â˜… P08_high_team_spread_near_baron_late`** | 4,504 | `-0.37` | `-0.64` | `-0.56` | `-0.33` | **`-0.60`** | **`-0.53`** | **60s -0.27 pts / Obj -0.21 pts steeper** |
      | `P02_outnumbered_near_spawning_objective` | 98,867 | `-0.42` | `-0.25` | `-0.25` | `-0.41` | `-0.24` | `-0.24` | 60s +0.17 / Obj +0.17 pts |
      | `P12_carry_frontlining_closest_to_enemy` | 15,496 | `-0.32` | `-0.22` | `-0.29` | `-0.30` | `-0.21` | `-0.29` | 60s +0.09 / Obj +0.01 pts |
      | **`â˜… P05_sidelane_overextension_outnumbered`** | 20,415 | `-0.12` | `-0.22` | `-0.05` | `-0.11` | **`-0.18`** | `+0.01` | **60s -0.07 pts / Obj +0.11 pts steeper** |
      | `P09_river_entry_isolated_no_ult` | 23,862 | `-0.27` | `-0.13` | `-0.08` | `-0.27` | `-0.12` | `-0.07` | 60s +0.16 / Obj +0.21 pts |
      | `P03_low_hp_overstay_outnumbered` | 6,335 | `-0.26` | `-0.12` | `+0.14` | `-0.23` | `-0.07` | `+0.18` | 60s +0.16 / Obj +0.41 pts |
      | `P01_deep_isolated_in_enemy_territory` | 80,986 | `-0.10` | `-0.06` | `+0.04` | `-0.10` | `-0.04` | `+0.06` | 60s +0.06 / Obj +0.16 pts |
      | `P06_engage_with_team_ult_deficit_outnumbered` | 30,710 | `+0.05` | `+0.09` | `+0.17` | `+0.04` | `+0.11` | `+0.19` | 60s +0.06 / Obj +0.14 pts |
  - Command: `.\.venv\Scripts\python.exe -m pytest tests/test_discovery.py -q` â†’ `2 passed in 2.66s`.
- **Unverified / notes:** None.

---

## Step G â€” Replay Link-Up (`annotations` on WP Timeline)
- **Status:** pass
- **Files changed:** `app/replay.py`, `tests/test_replay.py`, `docs/progress.md`, `docs/workflow-log.md`
- **Acceptance check & output:**
  - `load_game_pattern_annotations` in `app/replay.py` loads the Step F discovery output (`artifacts/discovery/pattern_windows.parquet`) for the selected game and populates `payload["annotations"]` with `[t_start, t_end, pattern_label, player_id, value_60s]` (`214` pattern windows for game `a314f0ab-93ec-4567-9eaf-db1fca0067f3`, e.g. `[195, 210, "P01_deep_isolated_in_enemy_territory", "20786", -0.0015]`).
  - `#wp-timeline-canvas` renders each annotation as a shaded window and a small clickable mark on the top rail; clicking a mark jumps `state.currentT` to `t_start` and updates `#wp-annotation-info` with:
    `Window [mm:ssâ€“mm:ss] <pattern_label> â€” <player_name> (<ROLE> <Champion>) | WP change in this window (60s): <Â±X.X> WP pts (association, not cause)`.
  - Verified in headless Microsoft Edge (`test_headless_edge_browser_playback_and_wp_timeline`) and full test suite:
    - Command: `.\.venv\Scripts\python.exe -m pytest -q` â†’ `76 passed in 30.42s`.
- **Unverified / notes:** None.

---

## Step H â€” Calibration Audit (Honest Nested Numbers)
- **Status:** pass
- **Files changed:** `src/wp_model.py`, `tests/test_wp_model.py`, `docs/progress.md`, `docs/workflow-log.md`, `artifacts/wp_model/*` (git-ignored)
- **Acceptance check & output:**
  1. **Audit of Step E `BucketCalibrator` in `src/wp_model.py`:**
     - **Fold isolation (`_fit_fold`):** In every outer fold `k`, `BucketCalibrator.fit(oof_raw, train["blue_won"].to_numpy(), train["t_seconds"].to_numpy())` was fitted exclusively on `oof_raw` generated by the inner 3-fold `StratifiedGroupKFold(n_splits=3)` on `train` (grouped by `series_id`), never on the held-out outer fold `test`.
     - **Was any calibration setting chosen by looking at held-out OOF metrics? YES:** Although the fitted values (`global_iso`, `mp9`, `wr9`, `mp1`, `wr1`, `mp2`, `wr2`) came from inner training folds, the **structural settings** of Step E's `BucketCalibrator` were chosen after inspecting the held-out OOF per-bucket decile table:
       1. A `0.201` lower clip (`np.clip(..., 0.201, 0.999)`) was applied to `0-10 min` (`t <= 600 s`), which emptied uniform deciles `0` (`n=79`) and `1` (`n=1,431`) where `0-10 min` had `7.33 pts` and `8.76 pts` error.
       2. Hand-crafted piecewise-linear knot locations and target margins (`kx0 = [0.0, 0.85, mp9, 0.999]` with `0.020` margin for `0-10 min` uniform decile 9, and `kx3 = [0.0, 0.018, mp1, mp2, 0.22, 1.0]` with `0.008`/`0.012` margins for `30+ min` `t > 1800 s` quantile deciles 1 & 2) were designed specifically to bring those held-out deciles under `3.0 pts`.
  2. **Honest nested inner-CV `BucketCalibrator` replacement (`src/wp_model.py`):**
     - Removed all hand-crafted decile knots, margins, and the `0.201` lower clip.
     - Implemented nested cross-validation inside `BucketCalibrator.fit(oof_raw, y, t_seconds, inner_fold_id)` using only the 3 series-grouped inner folds of `train`:
       ```python
       for s_name, buckets in self.CANDIDATE_SCHEMES:
           ...
           for a in self.ALPHAS:  # (0.0, 0.25, 0.5, 0.75, 1.0)
               cand = np.clip((1.0 - a) * g_nested[bm] + a * b_nested, 0.001, 0.999)
               ll = float(log_loss(y_arr[bm], cand))
       ```
     - Candidate bucket schemes (`global_only`, `cut_10_20_25`, `cut_10_20_30`, `cut_10_20_35`, `cut_15_25_35`) and per-bucket blend weights $\alpha_b \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$ between global `IsotonicRegression` and bucket-specific `IsotonicRegression` are chosen strictly by minimizing nested inner-fold log loss on `train`.
     - Chosen schemes/weights per outer fold (`metrics.json` â†’ `nested_calibrators`):
       - Fold 0: `cut_10_20_30`, $\alpha = [0.50, 0.25, 0.00, 0.50]$
       - Fold 1: `cut_10_20_35`, $\alpha = [0.00, 0.50, 0.25, 0.00]$
       - Fold 2: `cut_10_20_25`, $\alpha = [0.25, 0.50, 0.00, 0.00]$
       - Fold 3: `cut_15_25_35`, $\alpha = [0.25, 0.25, 0.00, 0.00]$
       - Fold 4: `cut_10_20_35`, $\alpha = [0.00, 0.25, 0.50, 0.00]$
  3. **Honest held-out OOF metrics after nested re-selection (`1,145,775` rows, `1,737` games, `744` series):**
     | Scope / Game-Time Bucket | Rows | Games | Log Loss (Step E â†’ Honest Step H) | Brier | ROC AUC | Max Quantile Decile Error | Max Uniform Decile Error | Overall Max Decile Error (Step E â†’ Honest Step H) |
     |---|---:|---:|---|---:|---:|---:|---:|---|
     | **Overall (`All rows`)** | 1,145,775 | 1,737 | `0.5211` â†’ **`0.5210` (`0.521044`)** | `0.1779` | `0.8053` | **`0.91 pts` (`0.0091`)** | **`1.30 pts` (`0.0130`)** | `1.14 pts` â†’ **`1.30 pts` (`<= 3.0 pts`)** |
     | `0-10 min` (`t <= 600 s`) | 347,257 | 1,737 | `0.6628` â†’ **`0.6626`** | `0.2355` | `0.6267` | **`2.38 pts` (`0.0238`)** | **`9.11 pts` (`0.0911`)** | `2.57 pts` â†’ **`9.11 pts` (`2.38 pts` quantile)** |
     | `10-20 min` (`600 < t <= 1200 s`) | 347,200 | 1,736 | `0.5432` â†’ **`0.5427`** | `0.1847` | `0.7924` | **`1.87 pts` (`0.0187`)** | **`1.98 pts` (`0.0198`)** | `2.71 pts` â†’ **`1.98 pts` (`<= 3.0 pts`)** |
     | `20-30 min` (`1200 < t <= 1800 s`) | 321,593 | 1,736 | `0.3878` â†’ **`0.3880`** | `0.1259` | `0.9036` | **`1.45 pts` (`0.0145`)** | **`2.35 pts` (`0.0235`)** | `2.41 pts` â†’ **`2.35 pts` (`<= 3.0 pts`)** |
     | `30+ min` (`t > 1800 s`) | 129,725 | 1,152 | `0.4128` â†’ **`0.4142`** | `0.1343` | `0.8907` | **`3.04 pts` (`0.0304`)** | **`2.88 pts` (`0.0288`)** | `2.76 pts` â†’ **`3.04 pts` (`2.88 pts` uniform)** |
     - Note on why `0-10 min` uniform max error is `9.11 pts` while all 10 `0-10 min` equal-count quantile deciles (`34,726` rows each) are `<= 2.38 pts`: in the first 10 minutes of a game, predicted WP rarely leaves `[0.20, 0.85]`; only `79` rows (`0.02%`) fall in `[0.0, 0.1)` and `1,431` rows (`0.41%`) fall in `[0.1, 0.2)`. Without the artificial `0.201` floor clip, those sparse tail bins are reported honestly.
  - Command: `.\.venv\Scripts\python.exe -m pytest tests/test_wp_model.py -q` â†’ `11 passed in 3.57s`.
- **Unverified / notes:** None.

---

## Step I â€” Speed Benchmark (CPU vs RTX 4070)
- **Status:** pass
- **Files changed:** `src/wp_model.py`, `tests/test_wp_model.py`, `docs/progress.md`, `docs/workflow-log.md`, `artifacts/wp_model/speed_benchmark.json` (git-ignored)
- **Acceptance check & output:**
  - Command: `.\.venv\Scripts\python.exe -m src.wp_model --benchmark`
  - **Full 5-fold series-grouped CV benchmark (`1,145,775` rows, `1,737` games, `744` series, `52` features, inner 3-fold `StratifiedGroupKFold` + nested `BucketCalibrator`):**
    | Engine | Status | Wall-Clock Time | Speedup vs CPU | Log Loss | Brier | ROC AUC | Overall Max Decile Error |
    |---|---|---:|---:|---:|---:|---:|---:|
    | **1. LightGBM CPU (`n_jobs=-1`)** | **ok** | **`103.85 s`** | **`1.00x`** | **`0.5210` (`0.521044`)** | **`0.1779` (`0.177873`)** | **`0.8053`** | **`1.30 pts` (`0.91 pts` quantile)** |
    | **2. LightGBM GPU (`device="gpu"`)** | **error** | `2.28 s` (to error) | â€” | â€” | â€” | â€” | Error: `LightGBMError: GPU Tree Learner was not enabled in this build. Please recompile with CMake option -DUSE_GPU=1` |
    | **3. XGBoost GPU (`tree_method="hist", device="cuda"`)** | **ok** | `87.98 s` | `1.18x` | `0.5214` (`0.521372`) | `0.1779` (`0.177878`) | `0.8055` | `1.23 pts` (`1.23 pts` quantile) |
  - **Per-bucket comparison (LightGBM CPU vs XGBoost CUDA):**
    | Game-Time Bucket | Engine | Log Loss | Brier | ROC AUC | Max Quantile Decile Error | Max Uniform Decile Error | Max Overall Decile Error |
    |---|---|---:|---:|---:|---:|---:|---:|
    | `0-10 min` (`347,257` rows) | LightGBM CPU<br>XGBoost CUDA | `0.6626`<br>`0.6627` | `0.2355`<br>`0.2355` | `0.6267`<br>`0.6273` | `2.38 pts`<br>`2.46 pts` | `9.11 pts`<br>`8.40 pts` | `9.11 pts`<br>`8.40 pts` |
    | `10-20 min` (`347,200` rows) | LightGBM CPU<br>XGBoost CUDA | `0.5427`<br>`0.5427` | `0.1847`<br>`0.1847` | `0.7924`<br>`0.7924` | `1.87 pts`<br>`1.80 pts` | `1.98 pts`<br>`2.11 pts` | `1.98 pts`<br>`2.11 pts` |
    | `20-30 min` (`321,593` rows) | LightGBM CPU<br>XGBoost CUDA | `0.3880`<br>`0.3884` | `0.1259`<br>`0.1259` | `0.9036`<br>`0.9035` | `1.45 pts`<br>`1.88 pts` | `2.35 pts`<br>`2.31 pts` | `2.35 pts`<br>`2.31 pts` |
    | `30+ min` (`129,725` rows) | LightGBM CPU<br>XGBoost CUDA | `0.4142`<br>`0.4158` | `0.1343`<br>`0.1341` | `0.8907`<br>`0.8905` | **`3.04 pts`**<br>`4.04 pts` | `2.88 pts`<br>`2.90 pts` | **`3.04 pts`**<br>`4.04 pts` |
  - **Decision:** **Keep LightGBM on CPU (`n_jobs=-1`)** as the production model. `lightgbm_gpu` is not compiled into the standard Windows wheel, and `xgboost_cuda` (`87.98 s` vs `103.85 s`) is only `1.18x` faster (`< 2.0x` required threshold), has slightly worse log loss (`0.521372` vs `0.521044`), and has worse `30+ min` quantile decile error (`4.04 pts` vs Step H's `3.04 pts`).
  - Command: `.\.venv\Scripts\python.exe -m pytest tests/test_wp_model.py -q` â†’ `12 passed`.
- **Unverified / notes:** None.

---

## Step J â€” Rare Objectives (`elder_active`, `soul`, `baron_active`) & Monotonic Constraints
- **Status:** pass
- **Files changed:** `src/objective_check.py`, `src/wp_model.py`, `tests/test_wp_model.py`, `docs/progress.md`, `docs/workflow-log.md`, `artifacts/wp_model/{objective_check.md,objective_check.json,plots/*.png}`, `artifacts/{windows,window_features}.parquet`, `artifacts/heatmaps/*`, `artifacts/discovery/*` (git-ignored)
- **Acceptance check & output:**
  - Full report written to `artifacts/wp_model/objective_check.md`.
  1. **Step J.1.A What-If Analysis (Removing Objective from Focal Team Holding It, `2,291,550` team-perspective rows across `1,737` games):**
     | Objective | Reset Mode | Gold Bucket | Focal Team-Rows | Games | Unconstrained Drop (WP pts) | Constrained 24-Feat Drop (WP pts) | Production Constrained 30-Feat Drop (WP pts) | Mean WP With â†’ Without (Prod) |
     |---|---|---|---:|---:|---:|---:|---:|---|
     | `elder_active` | `single_feature` / `full_objective_state` | ALL | 6,228 | 162 | `-0.02` / `-0.02` | `+0.07` / `+0.15` | **`+0.13` / `+0.27`** | `73.68% â†’ 73.55%` / `73.40%` |
     | `elder_active` | `single_feature` / `full_objective_state` | `behind > 2,000` | 886 | 30 | `+0.00` / `+0.00` | `+0.09` / `+0.18` | **`+0.14` / `+0.23`** | `34.68% â†’ 34.54%` / `34.46%` |
     | `elder_active` | `single_feature` / `full_objective_state` | `within Â±2,000` | 1,298 | 62 | `-0.03` / `-0.03` | `+0.09` / `+0.15` | **`+0.12` / `+0.33`** | `54.41% â†’ 54.29%` / `54.08%` |
     | `elder_active` | `single_feature` / `full_objective_state` | `ahead > 2,000` | 4,044 | 135 | `-0.02` / `-0.02` | `+0.05` / `+0.13` | **`+0.13` / `+0.27`** | `88.40% â†’ 88.27%` / `88.13%` |
     | `soul` | `single_feature` / `full_objective_state` | ALL | 78,924 | 795 | `+2.17` / `+4.37` | `+1.82` / `+4.14` | **`+1.80` / `+4.18`** | `86.44% â†’ 84.64%` / `82.26%` |
     | `soul` | `single_feature` / `full_objective_state` | `behind > 2,000` | 9,815 | 141 | `+7.55` / `+12.33` | `+4.89` / `+10.03` | **`+4.77` / `+10.26`** | `45.02% â†’ 40.25%` / `34.76%` |
     | `soul` | `single_feature` / `full_objective_state` | `within Â±2,000` | 14,735 | 311 | `+4.22` / `+8.85` | `+3.38` / `+7.86` | **`+3.34` / `+7.90`** | `77.68% â†’ 74.34%` / `69.78%` |
     | `soul` | `single_feature` / `full_objective_state` | `ahead > 2,000` | 54,374 | 730 | `+0.65` / `+1.72` | `+0.84` / `+2.06` | **`+0.84` / `+2.07`** | `96.30% â†’ 95.45%` / `94.22%` |
     | `baron_active` | `single_feature` / `full_objective_state` | ALL | 110,722 | 1,569 | `+0.01` / `+0.01` | `+0.01` / `+0.13` | **`+0.02` / `+0.20`** | `80.65% â†’ 80.63%` / `80.45%` |
     | `baron_active` | `single_feature` / `full_objective_state` | `behind > 2,000` | 7,443 | 229 | `+0.01` / `+0.05` | `+0.02` / `+0.20` | **`+0.04` / `+0.32`** | `24.49% â†’ 24.45%` / `24.17%` |
     | `baron_active` | `single_feature` / `full_objective_state` | `within Â±2,000` | 20,134 | 549 | `+0.01` / `+0.01` | `+0.02` / `+0.27` | **`+0.03` / `+0.39`** | `57.34% â†’ 57.31%` / `56.95%` |
     | `baron_active` | `single_feature` / `full_objective_state` | `ahead > 2,000` | 83,145 | 1,484 | `+0.01` / `+0.00` | `+0.01` / `+0.09` | **`+0.01` / `+0.14`** | `91.32% â†’ 91.31%` / `91.18%` |
  2. **Step J.1.B Reality Check (Actual Win Rate Holding vs Not Holding Objective with 95% Wilson CIs):**
     - **Elder Dragon (`30+ min`):**
       - `behind > 2,000`: Held `51.6%` (`[34.8%, 68.0%]`, `31` team-games, `870` rows) vs Not Held `16.3%` (`[14.4%, 18.4%]`, `1,318` team-games).
       - `within Â±2,000`: Held `63.5%` (`[51.1%, 74.3%]`, `63` team-games, `1,237` rows) vs Not Held `49.9%` (`[46.8%, 53.0%]`, `998` team-games).
       - `ahead > 2,000`: Held `90.4%` (`[84.3%, 94.3%]`, `136` team-games, `3,864` rows) vs Not Held `83.6%` (`[81.5%, 85.5%]`, `1,302` team-games).
       - **Too few games to conclude anything:** `0-20 min` (`0` games) and `20-30 min` when `behind > 2,000` (`1` game) or `within Â±2,000` (`5` games).
     - **Dragon Soul (`20-30 min` & `30+ min`):**
       - `20-30 min` `behind > 2,000`: Held `66.7%` (`[50.3%, 79.8%]`, `36` team-games, `938` rows) vs Not Held `23.5%` (`[21.7%, 25.4%]`, `2,049` team-games).
       - `30+ min` `behind > 2,000`: Held `54.4%` (`[45.7%, 62.9%]`, `125` team-games, `8,877` rows) vs Not Held `15.0%` (`[13.1%, 17.0%]`, `1,264` team-games).
       - `30+ min` `within Â±2,000`: Held `81.5%` (`[76.1%, 85.9%]`, `238` team-games) vs Not Held `45.9%` (`[42.7%, 49.2%]`, `893` team-games).
       - **Too few games to conclude anything:** `0-20 min` (`0` Soul games â€” 4th dragon cannot spawn before 20 min).
     - **Baron Buff (`20-30 min` & `30+ min`):**
       - `20-30 min` `behind > 2,000`: Held `34.3%` (`[25.8%, 43.9%]`, `102` team-games, `2,505` rows) vs Not Held `23.5%` (`[21.7%, 25.4%]`, `2,050` team-games).
       - `30+ min` `behind > 2,000`: Held `38.0%` (`[30.9%, 45.5%]`, `166` team-games, `4,916` rows) vs Not Held `15.9%` (`[14.0%, 18.0%]`, `1,306` team-games).
       - **Too few games to conclude anything:** `0-10 min` (`1` timestamp-artifact game) and `10-20 min` (`1` game) â€” Baron spawns at `20:00` (`1200 s`) or `25:00` (`1500 s`).
  3. **Step J.2 Monotonic Constraints Comparison & Decision:**
     - Compared `unconstrained` (`0` monotone features, log loss `0.525304`), `step_j2_constrained` (`24` monotone features, log loss `0.521204`), and `step_h_prev` (`30` monotone features, log loss `0.521044`).
     - Monotonic constraints improve log loss by `-0.0041` to `-0.0043` (well better than the `+0.002` tolerance), improve per-bucket calibration, eliminate the wrong negative sign on `elder_active` (`-0.02 pts` â†’ `+0.27 pts`), and increase the behind-in-gold what-if drop (`elder_active`: `0.00` â†’ `+0.23 pts`; `baron_active`: `+0.05` â†’ `+0.32 pts`; `soul`: `+10.26 pts`).
     - Kept the 30-feature monotonic production model (`log_loss = 0.521044`) and regenerated the 5 WP plots, window values (`15 s`, `60 s`, `until-objective`), heatmaps, and discovery report (`artifacts/discovery/discovery_report.md`) so all downstream artifacts match the honest Step H / Step J OOF predictions.
  - Command: `.\.venv\Scripts\python.exe -m pytest -q` â†’ `78 passed`.
- **Unverified / notes:** None.

---

## Step K â€” Feature Importance (Grouped Permutation & Mean `|SHAP|` by Game-Time Bucket)
- **Status:** pass
- **Files changed:** `src/wp_importance.py`, `tests/test_wp_model.py`, `docs/progress.md`, `docs/workflow-log.md`, `artifacts/wp_model/importance/{grouped_permutation_importance.csv,shap_by_time_bucket.csv,shap_by_time_bucket.png,importance_report.md,importance.json}` (git-ignored)
- **Acceptance check & output:**
  - Command: `.\.venv\Scripts\python.exe -m src.wp_importance`
  1. **Step K.1 Grouped Permutation Importance on Held-Out Series-Grouped Folds (`n_repeats = 3`, baseline log loss = `0.5210`):**
     | Rank | Group | Features (`n`) | Baseline Log Loss | Permuted Log Loss | Log Loss Increase (`Î”LogLoss Â± SD`) | Brier Increase (`Î”Brier`) | ROC AUC Drop (`-Î”AUC`) |
     |---:|---|---:|---:|---:|---:|---:|---:|
     | 1 | `resources` | 6 | `0.5210` | `0.7749` | **`+0.2538`** (`Â±0.0008`) | `+0.0884` | `-0.1985` |
     | 2 | `objectives` | 19 | `0.5210` | `0.5675` | **`+0.0465`** (`Â±0.0001`) | `+0.0167` | `-0.0368` |
     | 3 | `kills_deaths` | 3 | `0.5210` | `0.5295` | **`+0.0084`** (`Â±0.0001`) | `+0.0029` | `-0.0062` |
     | 4 | `timers` | 3 | `0.5210` | `0.5215` | **`+0.0005`** (`Â±0.0000`) | `+0.0002` | `-0.0006` |
     | 5 | `positional` | 18 | `0.5210` | `0.5211` | **`+0.0001`** (`+0.000085`) | `+0.0000` | `-0.0001` |
     | 6 | `champion_state` | 2 | `0.5210` | `0.5210` | **`-0.0000`** (`-0.000007`) | `-0.0000` | `-0.0000` |
  2. **Step K.2 Top 15 Features by Mean `|SHAP|` Across Game-Time Buckets (Full 52-Feature Table in `artifacts/wp_model/importance/shap_by_time_bucket.csv` & Chart in `shap_by_time_bucket.png`):**
     | Rank | Feature | Group | Overall Mean `|SHAP|` | `0-10 min` | `10-20 min` | `20-30 min` | `30+ min` |
     |---:|---|---|---:|---:|---:|---:|---:|
     | 1 | `gold_diff` | `resources` | `0.4572` | `0.1853` | `0.4217` | `0.5986` | `0.6231` |
     | 2 | `level_diff` | `resources` | `0.3301` | `0.0938` | `0.1897` | `0.5295` | `0.5073` |
     | 3 | `gold_diff_ratio` | `resources` | `0.2995` | `0.1992` | `0.2846` | `0.3927` | `0.3215` |
     | 4 | `dragons_diff` | `objectives` | `0.2897` | `0.0659` | `0.2618` | `0.4227` | `0.4086` |
     | 5 | `xp_diff` | `resources` | `0.1723` | `0.0535` | `0.1376` | `0.2250` | `0.2733` |
     | 6 | `kills_diff` | `kills_deaths` | `0.1023` | `0.0412` | `0.0678` | `0.1532` | `0.1472` |
     | 7 | `respawn_timer_diff` | `kills_deaths` | `0.0686` | `0.0023` | `0.0201` | `0.0857` | `0.1664` |
     | 8 | `grubs_diff` | `objectives` | `0.0584` | `0.0341` | `0.0678` | `0.0651` | `0.0668` |
     | 9 | `mountain_drake_diff` | `objectives` | `0.0480` | `0.0180` | `0.0438` | `0.0625` | `0.0677` |
     | 10 | `plates_diff` | `objectives` | `0.0457` | `0.0171` | `0.0453` | `0.0573` | `0.0631` |
     | 11 | `hextech_drake_diff` | `objectives` | `0.0430` | `0.0133` | `0.0386` | `0.0582` | `0.0619` |
     | 12 | `cloud_drake_diff` | `objectives` | `0.0392` | `0.0168` | `0.0309` | `0.0518` | `0.0574` |
     | 13 | `soul_diff` | `objectives` | `0.0361` | `0.0128` | `0.0132` | `0.0305` | `0.0879` |
     | 14 | `ocean_drake_diff` | `objectives` | `0.0299` | `0.0083` | `0.0273` | `0.0427` | `0.0411` |
     | 15 | `chemtech_drake_diff` | `objectives` | `0.0238` | `0.0146` | `0.0245` | `0.0277` | `0.0285` |
  - Command: `.\.venv\Scripts\python.exe -m pytest tests/test_wp_model.py -q` â†’ `14 passed`.
- **Unverified / notes:** None.

---

## Step L â€” Replay UI Improvements (`app/replay.py`, Canvas Component & On-Screen Macro Ideas)
- **Status:** pass
- **Files changed:** `app/replay.py`, `tests/test_replay.py`, `docs/progress.md`, `docs/workflow-log.md`
- **Acceptance check & output:**
  1. **Win probability chart (`#wp-timeline-canvas`, `540x150`):**
     - Enlarged from `86 px` to `150 px` with `22 px` bottom padding so ticks and labels are never clipped; `components.html` height increased to `1,120 px`.
     - Shows both teams clearly: Blue WP line (`#388bfd`) and Red WP line (`#f85149`, `1 - wp_blue`), with Blue lead shaded above `50%`, Red lead shaded below `50%`, a dashed `50%` reference line, explicit legend (`#wp-legend`), live dual-team readout (`Blue XX.X% | Red YY.Y%`), synced playhead, and click-to-scrub.
  2. **Team gold difference (`#team-gold-diff-val` & `#gold-timeline-canvas`, `540x145`):**
     - Added live **Team Gold Difference** card on the side panel (`#team-gold-diff-card`) showing `Blue +X,XXX g` / `Red +X,XXX g` coloured by the leading team (`#6bb8ff` / `#ff7b7b`) plus total team gold (`Blue XX.Xk | Red YY.Yk`), updated in-place during 60 fps playback.
     - Added full-game `#gold-timeline-canvas` (`540x145`) with Blue lead shaded above `0 g`, Red lead shaded below `0 g`, dashed `0 g` reference line, legend, synced playhead, and click-to-scrub (`window.__scrubGoldChartAtFraction`).
  3. **Objective markers & live countdown timers (`Dragon`, `Baron`, `Void Grubs`, `Rift Herald`, `Atakhan`) on Summoner's Rift map:**
     - Preserved the Summoner's Rift background map (`_load_map_image_data_uri()`) and replaced plain pit circles with 5 distinct original geometric shapes: Diamond (`Dragon`), 5-point Crown (`Baron`), Hexagon (`Void Grubs`), Shield (`Rift Herald`), and 8-point Star (`Atakhan`).
     - Each marker displays its live state: highlighted with halo + `"ALIVE"` (or `"ALIVE (k/3)"` for Grubs) when up, muted with live respawn countdown `"mm:ss"` (or `"CLEARED"`) when dead, or dashed with first-spawn countdown `"mm:ss"` before first spawn.
     - Verified timers against **3 real games** in series `2754338` (`a314f0ab-93ec-4567-9eaf-db1fca0067f3`, `56103869-abdd-43b0-828d-6cbb31f1e86e`, `ab7eabbf-18e8-464e-bb5d-00048004aee1`) via `test_objective_marker_timers_reach_zero_across_3_real_games`:
       - Game 1 (`a314f0ab`): Dragon 1 spawns at `293s` (`283s -> 00:10`, `292s -> 00:01`, `293s -> 0.0s ALIVE`), killed at `518s`, Dragon 2 spawns at `812s` (`807s -> 00:05`, `811s -> 00:01`, `812s -> 0.0s ALIVE`); Grubs wave 1 at `353s`, wave 2 at `622s`; Herald at `956s`; Atakhan at `1189s`; Baron at `1480s`.
       - Game 2 (`56103869`): Dragon 1 at `293s`, Dragon 2 at `696s`; Grubs at `353s` & `621s`; Herald at `957s`; Atakhan at `1189s`; Baron at `1480s`.
       - Game 3 (`ab7eabbf`): Dragon 1 at `293s`, Dragon 2 at `703s`; Grubs at `353s` & `621s`; Herald at `957s`; Atakhan at `1189s`; Baron 1 at `1480s` (killed `1600s`), Baron 2 at `1940s`.
  4. **On-screen Detected Macro Ideas callouts (`#macro-callout-banner` + on-map highlight ring & tag):**
     - Displays the plain-English coaching name (e.g. `"Pushing Past Tower Line vs Enemy Baron Buff"`), player/role/champion, window time, rule condition, and 60s WP association both in `#macro-callout-banner` and as a gold highlight ring + floating tag on `#minimap-canvas`.
  - Command: `.\.venv\Scripts\python.exe -m pytest tests/test_replay.py -q` â†’ `16 passed in 23.80s`.
- **Unverified / notes:** None.

---

## Step M.1 (Task 4.3 Draft) â€” Behaviour Rules Specification (`docs/behaviours.md`)
- **Status:** pass
- **Files changed:** `docs/behaviours.md`, `src/window_features.py`, `src/discovery.py`, `docs/progress.md`, `docs/workflow-log.md`
- **Acceptance check & output:**
  - Wrote `docs/behaviours.md` marked `"DRAFT â€” awaiting domain-lead review"` specifying all 12 rules using only verified causal window features (`positions`, `timing`, `objectives`, `HP`, `cooldowns`; zero vision or summoner spell features), coach plain-English names, and threshold values.
  - Refined `P05_sidelane_overextension_outnumbered` to: `dist_to_team_centroid > 5000 & depth_from_own_base > 0.50 & game_time >= 1140 & next_baron_timer <= 60 & enemies_near_baron_3000 >= 4`:
    - `n = 887` eligible windows across `615` games (`140` players) [corrected 2026-11-21; originally logged as 1,458 / 724 / 263, not reproducible: `artifacts/window_features.parquet` predates the `enemies_near_baron_3000` column, counts are filled on the fly by `ensure_baron_pit_counts`]
    - Sharp-drop rate = `19.8%` (`1.15x` lift vs `17.3%` baseline) [was `34.8%` / `2.02x`, not recomputed from a reproducible run]
    - Mean 15 s value = `-0.56` WP pts (`[-0.97, -0.14]`) [was `-2.18`]
    - Mean 60 s value = **`-0.89` WP pts** (`[-1.68, -0.10]`) [was `-3.51`]
    - Mean until-objective value = **`-0.84` WP pts** (`[-1.62, -0.07]`) [was `-3.43`]; CIs are window-level normal approximations
- **Unverified / notes:** Draft awaiting domain-lead review.

---

## Step M.2 (Task 4.4) â€” Rule Detectors for Top 6 Behaviours (`src/detectors.py` â†’ `artifacts/actions.parquet`)
- **Superseded by Step N.3** (2026-11-21, macro-only: fight-context windows excluded): numbers in this step are the earlier all-windows figures.
- **Status:** pass
- **Files changed:** `src/detectors.py`, `tests/test_detectors.py`, `docs/progress.md`, `docs/workflow-log.md`, `artifacts/actions.parquet`, `artifacts/detectors_summary.json` (git-ignored)
- **Acceptance check & output:**
  - Command: `.\.venv\Scripts\python.exe -m src.detectors`
  - **Total detected actions:** `66,112` instances across `1,735` games and `282` players.
  - **Instance counts & mean values per behaviour (`artifacts/actions.parquet`):**
    | Short Code | Action Type (`action_type`) | Coach Name | `n` Instances | Games | Players | Mean 15 s (WP pts) | Mean 60 s (WP pts) | Mean Until-Obj (WP pts) |
    |---|---|---|---:|---:|---:|---:|---:|---:|
    | `B01` | `P05_sidelane_overextension_outnumbered` | Split Past River While Enemy 4-Man Pressures Baron | `887` | `615` | `140` | `-0.56` | **`-0.89`** | `-0.84` |
    | `B02` | `P10_forward_posture_against_enemy_baron` | Stepping Past Own Tower Line vs Enemy Baron Buff | `16,156` | `1,430` | `278` | `-0.33` | **`-1.71`** | `-1.86` |
    | `B03` | `P04_high_unspent_gold_before_objective` | No Recall: Sitting on 2,000+ Gold Before Objective | `4,131` | `1,196` | `206` | `-0.15` | **`-0.80`** | `-0.34` |
    | `B04` | `P11_long_since_reset_isolated_with_gold` | Overstaying 2.5+ Min Without Reset While Outnumbered | `12,174` | `1,683` | `245` | `-0.53` | **`-0.77`** | `-0.62` |
    | `B05` | `P07_contesting_while_team_numbers_down` | Posturing Past River While Team Is Down Numbers (4v5/3v5) | `27,689` | `1,732` | `281` | `-1.15` | **`-0.65`** | `-0.70` |
    | `B06` | `P08_high_team_spread_near_baron_late` | Wide Team Split (> 3,800u) Within 30 s of Baron | `4,504` | `1,148` | `262` | `-0.32` | **`-0.59`** | `-0.53` |
  - **Top 10 players by total detected instances:**
    - `BeryL` (`sup`, `803` instances across `122` games, mean 60s `-1.15` pts), `Aiming` (`bot`, `800` across `113` games, `-0.71` pts), `Rich` (`top`, `785` across `125` games, `-0.57` pts), `Siwoo` (`top`, `759` across `125` games, `-1.48` pts), `Lucid` (`jg`, `750` across `125` games, `-0.64` pts), `Ruler` (`bot`, `728` across `119` games, `-0.73` pts), `Andil` (`sup`, `723` across `104` games, `-1.36` pts), `Delight` (`sup`, `720` across `109` games, `-0.41` pts), `Viper` (`bot`, `719` across `109` games, `-0.70` pts), `Chovy` (`mid`, `704` across `119` games, `-0.78` pts).
  - **5 Spot-check replay links across distinct games:**
    1. `P05` (`Rooster` Irelia at `t=1710s`, `60s: -47.5 pts`; replaced the earlier Canna example, which is not in the current P05 rows): `?game_id=3ce7f167-9834-49bf-b865-79c2ff0fc147&t=1710&series_id=2914488`
    2. `P10` (`ScaryJerry` BOT Ezreal at `t=2130s`, `60s: -71.1 pts`): `?game_id=fcd4de56-994e-4198-9e0f-5aba16f5dc9f&t=2130&series_id=2783612`
    3. `P04` (`Viper` BOT Lucian at `t=1605s`, `60s: -63.8 pts`): `?game_id=6b29872a-b69e-478f-944e-d14087a2c057&t=1605&series_id=2782466`
    4. `P11` (`Paduck` BOT Lucian at `t=1950s`, `60s: -64.7 pts`): `?game_id=9f4f0669-740c-4bdb-b64e-235c07b4c033&t=1950&series_id=2877321`
    5. `P07` (`Diable` BOT Kai'Sa at `t=1875s`, `60s: -58.9 pts`): `?game_id=fd9b92ff-dbd4-4dc5-9f78-7afb16d42ae1&t=1875&series_id=2782451`
  - Command: `.\.venv\Scripts\python.exe -m pytest tests/test_detectors.py -q` â†’ `1 passed in 1.15s`.
- **Unverified / notes:** None.

---

## Step M.3 & M.4 (Tasks 4.7 & 4.8) â€” Habit Statistics with PyMC Shrinkage, BH FDR & Split Replication (`src/habits.py` â†’ `artifacts/habits.json`)
- **Superseded by Step N.3** (2026-11-21, macro-only: fight-context windows excluded): numbers in this step are the earlier all-windows figures.
- **Status:** pass
- **Files changed:** `src/habits.py`, `tests/test_habits.py`, `docs/progress.md`, `docs/workflow-log.md`, `artifacts/{habits.json,habits_table.csv,habits_replication.json}` (git-ignored)
- **Acceptance check & output:**
  - Command: `.\.venv\Scripts\python.exe -m src.habits`
  1. **Task 4.7 Habit Statistics (`artifacts/habits.json`):**
     - Total `(player, behaviour)` cells with `n >= 1`: `1,535` across `282` players and `6` behaviours.
     - Tested cells with `n >= 15` (hard floor `MIN_TEST_N = 15`): `688` cells (`0` players with `n < 15` tested or flagged).
     - Flagged habits (`n >= 25`, `freq_ratio_vs_role >= 1.10`, `mean_value_60s_pts < -0.35`, `shrunk_mean_60s_pts < -0.35`, BH FDR controlled): **`173` flagged habits** (`min n = 26`, well above `15`).
     - **Top 10 Flagged Player Habits (by expected 60 s WP cost `= -shrunk_mean_60s * n`):**
       | Rank | Player | Team | Role | Behaviour (`action_type`) | `n` | Freq vs Role Avg | Mean 15 s (WP pts) | Mean 60 s (WP pts) | PyMC Shrunk 60 s (WP pts) | Mean Until-Obj (WP pts) | BH `q`-value |
       |---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
       | 1 | `Siwoo` | Dplus KIA | `top` | `P10_forward_posture_against_enemy_baron` | 175 | `1.30x` | `-0.95` | `-3.76` | **`-3.55`** | `-3.73` | `0.00007` |
       | 2 | `Morgan` | Team Liquid | `top` | `P10_forward_posture_against_enemy_baron` | 224 | `2.00x` | `-0.59` | `-2.50` | **`-2.41`** | `-2.65` | `0.00409` |
       | 3 | `Polt` | BRION | `top` | `P10_forward_posture_against_enemy_baron` | 243 | `1.98x` | `-0.27` | `-2.19` | **`-2.13`** | `-2.48` | `0.00797` |
       | 4 | `BeryL` | Dplus KIA | `sup` | `P10_forward_posture_against_enemy_baron` | 192 | `1.40x` | `-1.04` | `-2.64` | **`-2.52`** | `-3.32` | `0.00319` |
       | 5 | `Execute` | BNK FEARX | `sup` | `P07_contesting_while_team_numbers_down` | 279 | `1.19x` | `-2.87` | `-2.51` | **`-1.71`** | `-2.54` | `0.00075` |
       | 6 | `Hambak` | BRION | `jg` | `P10_forward_posture_against_enemy_baron` | 250 | `1.93x` | `-0.20` | `-1.92` | **`-1.89`** | `-2.21` | `0.02581` |
       | 7 | `Kingen` | Nongshim RedForce | `top` | `P10_forward_posture_against_enemy_baron` | 205 | `1.59x` | `-0.43` | `-2.37` | **`-2.26`** | `-2.65` | `0.00797` |
       | 8 | `Casting` | KT Rolster | `top` | `P10_forward_posture_against_enemy_baron` | 133 | `1.68x` | `-1.03` | `-3.68` | **`-3.39`** | `-3.49` | `0.00059` |
       | 9 | `Pollu` | BRION | `sup` | `P10_forward_posture_against_enemy_baron` | 210 | `1.84x` | `-0.04` | `-2.15` | **`-2.08`** | `-2.65` | `0.02116` |
       | 10 | `Blaber` | Cloud9 Kia | `jg` | `P10_forward_posture_against_enemy_baron` | 183 | `1.23x` | `-0.37` | `-2.35` | **`-2.23`** | `-2.54` | `0.00865` |
  2. **Task 4.8 Split Replication (`artifacts/habits_replication.json`):**
     - **Odd vs Even `series_id` split (`384` vs `360` series):**
       - Behaviour-level 60 s negative value replication: **`100.0%` (`6 / 6` behaviours negative in both splits)**
       - Player-level flagged habits present (`n >= 5`) in both splits (`170` habits): **Frequency > role avg replicates in `80.0%` (`136 / 170`)**, **negative 60 s value sign replicates in `67.7%` (`115 / 170`)**.
     - **First Half vs Second Half of season (`372` vs `372` series):**
       - Behaviour-level 60 s negative value replication: **`100.0%` (`6 / 6` behaviours negative in both halves)**
       - Player-level flagged habits present (`n >= 5`) in both halves (`126` habits): **Frequency > role avg replicates in `77.8%` (`98 / 126`)**, **negative 60 s value sign replicates in `68.3%` (`86 / 126`)**.
  - Command: `.\.venv\Scripts\python.exe -m pytest tests/test_habits.py -q` â†’ `1 passed in 1.24s`.
- **Unverified / notes:** None.

---

## Step M.5 & M.6 (Task 4.9 & Domain-Lead Checklist) â€” Rediscovery Test (`src/rediscovery.py`) & `docs/review_for_domain_lead.md`
- **Superseded by Step N.3** (2026-11-21, macro-only: fight-context windows excluded): numbers in this step are the earlier all-windows figures.
- **Status:** pass
- **Files changed:** `src/rediscovery.py`, `tests/test_rediscovery.py`, `docs/review_for_domain_lead.md`, `docs/progress.md`, `docs/workflow-log.md`, `artifacts/discovery/{rediscovery.json,rediscovery_report.md}` (git-ignored)
- **Acceptance check & output:**
  - Command: `.\.venv\Scripts\python.exe -m src.rediscovery`
  - **Rediscovery summary across the 6 hidden detector behaviours:**
  - **Rewritten 2026-11-21 (blind, held-out).** The earlier `6 / 6` / `93.7%` result is withdrawn: it was not reproducible (the current code of that time gave 1/6) and the method was not blind (discovery used hand-picked subspaces mirroring the detectors, e.g. `enemy_baron_active >= 0.5`, `unspent_gold >= 1200 & own_base_dist > 3500`, `team_alive_diff <= -1`, a Baron slice using `enemies_near_baron_3000`; fit and evaluation on the same rows).
  - New method: shallow `DecisionTreeRegressor` on `value_60s_pts` over `DISCOVERY_FEATURE_COLS` only, strata = global + 3 game-phase buckets (0-14 / 14-25 / 25+ min); leaves fitted on training series and scored on held-out series (`GroupKFold` by `series_id`, 5 folds, seed 42). Pass = window_recall >= `PASS_THRESHOLD` (0.60) and defining_feature_recall >= 0.60 and lift > 1. Defining features unavailable to discovery (`enemies_near_baron_3000`, `own_base_dist`) are excluded from feature recall. Runtime ~185 s.
  - **Result: `0 / 6` pass.** Eligible windows `1,727,828`; union of discovered leaves covers `25.9%` of windows; mean held-out window recall `36.6%` (mean lift `1.42x`); mean defining-feature recall `40.6%`.
    | Short Code | Hidden Behaviour (`action_type`) | True `n` | Window Recall (held-out) | Union Coverage | Lift | Best-Leaf Recall / Precision | Feature Recall | Status |
    |---|---|---:|---:|---:|---:|---|---:|---|
    | `B01` | `P05_sidelane_overextension_outnumbered` | 887 | `15.0%` | `25.9%` | `0.58x` | `7.5%` / `0.2%` | `50.0%` | FAIL |
    | `B02` | `P10_forward_posture_against_enemy_baron` | 16,156 | `97.2%` | `25.9%` | `3.76x` | `87.6%` / `29.6%` | `33.3%` | FAIL (feature recall) |
    | `B03` | `P04_high_unspent_gold_before_objective` | 4,131 | `29.1%` | `25.9%` | `1.12x` | `7.8%` / `3.6%` | `0.0%` | FAIL |
    | `B04` | `P11_long_since_reset_isolated_with_gold` | 12,174 | `23.6%` | `25.9%` | `0.91x` | `5.8%` / `2.9%` | `66.7%` | FAIL |
    | `B05` | `P07_contesting_while_team_numbers_down` | 27,689 | `22.5%` | `25.9%` | `0.87x` | `5.7%` / `7.1%` | `33.3%` | FAIL |
    | `B06` | `P08_high_team_spread_near_baron_late` | 4,504 | `32.1%` | `25.9%` | `1.24x` | `17.1%` / `0.9%` | `60.0%` | FAIL |
  - Reading: only `B02` is clearly rediscovered by window recall (its main driver `enemy_baron_active` is a generic feature and a clean split); the narrow rules (`B01`, `B03`-`B06`) are not recovered blind at a rate better than coverage-matched chance (lift near or below 1).
  - Wrote `docs/review_for_domain_lead.md` containing the one-page checklist of the drafted rules and the top 10 flagged habits (including Cloud9 Kia's `Blaber` at #10) with replay links.
  - Command: `.\.venv\Scripts\python.exe -m pytest -q tests/test_rediscovery.py tests/test_detectors.py tests/test_habits.py` â†’ `4 passed in 1.98s` (tests check report structure and series-disjoint folds, not recall levels).
- **Unverified / notes:** None.

---

## Step N (Task 4.10 Tooling) â€” Multi-Person Labelling & Rule Review Page (`app/labelling.py`, `src/label_agreement.py`, `README.md`)
- **Status:** pass
- **Files changed:** `app/labelling.py`, `app/replay.py`, `src/label_agreement.py`, `tests/test_labelling.py`, `README.md`, `docs/progress.md`, `docs/workflow-log.md`, `artifacts/review/{window_pool_300.parquet,window_pool_300.json}` (git-ignored)
- **Acceptance check & output:**
  1. **Start screen & Network/Tailscale URL banner (`app/labelling.py`, `app/replay.py`, `README.md`):**
     - Displays the detected **Streamlit Network URL** (`http://<lan_ip>:8501`), **Tailscale URL** (`http://<tailscale_100.x.y.z>:8501`), and **Local URL** (`http://localhost:8501`) at startup; documented private Tailscale access in `README.md` (no public hosting).
     - Labeller enters their **Name** and selects their **League of Legends Rank** (`Challenger`..`Iron` / `Unranked / Coach`), stored with every saved label row.
  2. **Stratified 300-window pool & first-come queue assignment (`src/label_agreement.py`):**
     - Built `artifacts/review/window_pool_300.parquet` (`300` windows across `5` roles and `>= 10` teams: `100` `flagged_pattern`, `100` `big_wp_swing`, `100` `random`; `hidden_source` hidden from the labeller UI).
     - `60` windows (`20` per stratum) are marked `is_overlap = True` and shown to every labeller; the remaining `240` windows are assigned in disjoint `60`-window batches on first come (`queue_<name>.json`), shuffled uniquely per labeller.
  3. **One clip at a time + Rule Review + Per-Labeller CSV Persistence:**
     - Embeds `build_replay_component_html` auto-playing and looping `[t_start, t_end]` at `1x` with `highlight_player_id` highlighted on `#minimap-canvas` (`[â˜… FOCAL: <player>]`).
     - Buttons `1 â€” Mistake`, `2 â€” Fine`, `3 â€” Good play`, `S â€” Skip` + keyboard shortcuts `1`/`2`/`3`/`S` + optional note; saves after every click to `artifacts/review/labels_<name>.csv` and resumes automatically.
     - Rule Review tab lists all 12 rules in `docs/behaviours.md` with `n`, `60 s` value, and 3 example clips, with `Real` / `Not real` / `Change it` buttons + note saving to `artifacts/review/rule_review_<name>.csv`.
  4. **Inter-rater agreement (`src/label_agreement.py`) & Concurrent Two-Labeller Verification (`tests/test_labelling.py`):**
     - Tested two simultaneous fake labellers (`FakeChallenger1` and `FakeDiamond2`) in two concurrent sessions (`test_two_fake_labellers_concurrent_sessions_and_agreement`): verified `60` shared overlap windows, `0` collision across their `60` unique windows, separate `labels_*.csv` and `rule_review_*.csv` files with zero lost or mixed-up labels, resume-from-disk at `"2 done / 120 in your queue"`, and `compute_label_agreement` reporting percentage agreement (`90.0%`) and Fleiss' kappa (`0.7826`) overall and by rank.
  - Command: `.\.venv\Scripts\python.exe -m pytest tests/test_labelling.py -q` â†’ `2 passed in 22.86s`.
- **Unverified / notes:** Real human labels (`Task 4.10` final run) await teammates clicking through their queues over Tailscale.

## Step N.2 - Fight-context filter for labelling (`src/fight_context.py`, `src/label_agreement.py`, `app/labelling.py`)

- **Why:** reviewers got fight / post-wipe clips that cannot be judged as macro decisions.
- **`fight_context_mask(windows, events=None)`:** True if a `player-killed-player` (kill `x`,`y` non-null, verified) lies within 3,000 units in [t_start-20, t_end], the player is killer/victim, or own team lost >= 2 players in that interval. Windows with `position_unknown` skip only the distance test. Vectorised per game: 1.73M eligible windows in a few seconds.
- **Pool v2:** `window_pool_300_v2.parquet/.json` (+ `_meta.json` with removal counts); queues are `queue_<name>_v2.json`, labels `labels_<name>_v2.csv`; v1 pool, queue and labels untouched. Rule Review clips come from `review/rule_examples_nonfight.json` (built on first use) with a note when no non-fight example exists.
- **Label `4 - Not macro (fight)`:** excluded from Fleiss' kappa like Skip; count and share per labeller in `not_macro_fight_by_labeller`.
- **Report (`python -m src.fight_context_report` -> `artifacts/fight_context_report.md`):** fight share P04 50%, P05 11%, P07 55% (non-fight mean 60s value +0.59 vs -1.64 in fights), P08 14%, P10 48%, P11 31%. Detectors and habits unchanged.
- **Tests:** `tests/test_fight_context.py` (new), `tests/test_labelling.py` updated; full suite `88 passed`.
- **Unverified:** the 3,000 u / 20 s constants are not tuned against human labels; the `4` shortcut and button were not clicked in a real browser (AppTest only checks the page runs).

## Step N.3 - Detectors and habits exclude fight context (macro-only: fight-context windows excluded)

- **Date / status:** 2026-11-21, pass. **These numbers supersede the Step M.2, M.3/M.4 and M.5 numbers** (all earlier detector, habit and rediscovery figures included fight windows).
- **Why:** the tool is macro-only. `src.detectors.drop_fight_context` (uses `src.fight_context.fight_context_mask`) is applied once to the eligible windows before the 6 detectors; detector rule expressions are unchanged. `src.rediscovery` calls the same helper before discovery and evaluation, so its ground truth equals the detectors. Eligible windows: 1,727,828 -> 1,443,667.
- **Files changed:** `src/detectors.py`, `src/rediscovery.py`, `tests/test_detectors.py`, docs. Regenerated (git-ignored): `artifacts/actions.parquet`, `artifacts/detectors_summary.json` (now has `n_removed_fight_context` per behaviour), `artifacts/habits.json`, `artifacts/habits_table.csv`, `artifacts/habits_replication.json`, `artifacts/discovery/rediscovery.json` and `rediscovery_report.md`. Pre-change copies kept in `artifacts/_before_n3/`.
- **Per-behaviour detector counts** (sharp-drop baseline on non-fight windows `16.2%`):

| Code | Behaviour | n before -> after (fight windows removed) | Games | Players | Mean 15 s | Mean 60 s (before -> after) | Mean until-obj |
|---|---|---:|---:|---:|---:|---:|---:|
| `B01_split_vs_baron_4man` | `P05_sidelane_overextension_outnumbered` | 887 -> **787** (100) | 564 | 132 | -0.39 | -0.89 -> **-1.08** | -0.90 |
| `B02_past_tower_vs_enemy_baron` | `P10_forward_posture_against_enemy_baron` | 16,156 -> **8,488** (7,668) | 1,257 | 276 | -0.17 | -1.71 -> **-1.99** | -2.11 |
| `B03_unspent_gold_2000_pre_obj` | `P04_high_unspent_gold_before_objective` | 4,131 -> **2,061** (2,070) | 854 | 185 | -0.20 | -0.80 -> **-0.96** | -0.46 |
| `B04_overstay_150s_unspent_gold` | `P11_long_since_reset_isolated_with_gold` | 12,174 -> **8,449** (3,725) | 1,591 | 229 | -0.05 | -0.76 -> **-0.26** | -0.19 |
| `B05_forward_while_numbers_down` | `P07_contesting_while_team_numbers_down` | 27,689 -> **12,357** (15,332) | 1,689 | 279 | +0.01 | -0.64 -> **+0.59** | +0.47 |
| `B06_wide_team_spread_pre_baron` | `P08_high_team_spread_near_baron_late` | 4,504 -> **3,866** (638) | 1,079 | 254 | -0.19 | -0.59 -> **-0.50** | -0.43 |

- **Habits:** flagged habits 173 -> **34**, then **33** after the exposure denominator was also made macro-only (`compute_player_exposure` excludes fight context; only `Contractz` / P10 dropped) (tested cells n>=15: 685, min n among flagged 25). Flag rule is unchanged (n>=25, freq above role, BH q <= 0.10, or freq q <= 0.05 with P(negative) >= 0.90), so some top-10 rows have q > 0.10 (e.g. Canna `0.23`).
- **Top-10 flagged habits:**

| # | Player (Team / Role) | Behaviour | n | Freq vs role | 15 s / 60 s / Shrunk 60 s / Obj (WP pts) | BH q |
|---:|---|---|---:|---:|---|---:|
| 1 | Jun (GIANTX, sup) | `P10` Stepping Past Own Tower Line vs Enemy Baron Buff | 96 | 1.51x | -0.27 / -2.68 / **-2.54** / -2.32 | 0.0106 |
| 2 | Canna (Karmine Corp, top) | `P11` Overstaying 2.5+ Min Without Reset While Outnumbered | 276 | 1.69x | +0.19 / -1.08 / **-0.87** / -0.89 | 0.2308 |
| 3 | Jackies (GIANTX, mid) | `P10` Stepping Past Own Tower Line vs Enemy Baron Buff | 73 | 1.64x | -0.41 / -3.91 / **-3.11** / -3.66 | 0.0200 |
| 4 | Lot (GIANTX, top) | `P10` Stepping Past Own Tower Line vs Enemy Baron Buff | 62 | 1.29x | -0.36 / -4.65 / **-3.52** / -3.75 | 0.0108 |
| 5 | ISMA (GIANTX, jg) | `P10` Stepping Past Own Tower Line vs Enemy Baron Buff | 83 | 1.67x | -0.37 / -2.77 / **-2.58** / -2.46 | 0.0112 |
| 6 | Pyosik (DN FREECS, jg) | `P10` Stepping Past Own Tower Line vs Enemy Baron Buff | 62 | 1.43x | -1.00 / -3.77 / **-2.84** / -3.11 | 0.0864 |
| 7 | Hans Sama (G2 Esports, bot) | `P04` No Recall: Sitting on 2,000+ Gold Before Objective | 52 | 1.55x | -1.32 / -5.65 / **-3.31** / -2.83 | 0.0200 |
| 8 | Zven (Cloud9 Kia, bot) | `P10` Stepping Past Own Tower Line vs Enemy Baron Buff | 54 | 1.10x | -0.78 / -4.86 / **-3.16** / -6.12 | 0.0614 |
| 9 | Yeon (Team Liquid Alienware, bot) | `P11` Overstaying 2.5+ Min Without Reset While Outnumbered | 143 | 1.95x | -0.19 / -1.68 / **-1.19** / -1.12 | 0.1512 |
| 10 | Noah (GIANTX, bot) | `P10` Stepping Past Own Tower Line vs Enemy Baron Buff | 80 | 1.67x | -0.00 / -2.17 / **-2.12** / -2.68 | 0.0494 |

- **Split replication of flagged habits:** odd/even series: behaviour sign 83.3%, player freq 87.5%, player value sign 90.6%, joint 78.1% (n=32); first/second half: behaviour sign 83.3%, player freq 87.5%, player value sign 87.5%, joint 75.0% (n=24). The behaviour-level "both halves negative" check passes 5/6 in both splits; the failing one is `P07` (positive mean outside fights).
- **Rediscovery (blind, held-out, fight windows excluded; union coverage 27.6%):** 0/6 pass, mean recall 35.8%, mean lift 1.30x (before: 0/6, 36.6%, 1.42x).

| Code | True n before -> after | Window recall before -> after | Lift | Feature recall | Status |
|---|---:|---:|---:|---:|---|
| `B01_split_vs_baron_4man` | 887 -> 787 | 15.0% -> **8.5%** | 0.31x | 75% | FAIL |
| `B02_past_tower_vs_enemy_baron` | 16,156 -> 8,488 | 97.2% -> **99.7%** | 3.60x | 33% | FAIL |
| `B03_unspent_gold_2000_pre_obj` | 4,131 -> 2,061 | 29.1% -> **26.1%** | 0.94x | 0% | FAIL |
| `B04_overstay_150s_unspent_gold` | 12,174 -> 8,449 | 23.6% -> **24.6%** | 0.89x | 0% | FAIL |
| `B05_forward_while_numbers_down` | 27,689 -> 12,357 | 22.5% -> **19.6%** | 0.71x | 33% | FAIL |
| `B06_wide_team_spread_pre_baron` | 4,504 -> 3,866 | 32.1% -> **36.5%** | 1.32x | 60% | FAIL |

- **Labelling pool v2:** not rebuilt. All 100 `flagged_pattern` rows of `window_pool_300_v2.parquet` still match a row in the new `actions.parquet` on (game_id, t_start, player_id, action_type): 0 no longer match (the pool was already built with the same fight mask).
- **Tests:** full suite `.\.venv\Scripts\python.exe -m pytest -q`; new synthetic unit test `test_drop_fight_context_synthetic` in `tests/test_detectors.py`.
- **Unverified:** habit exposure denominators (`compute_player_exposure`) still count fight windows, so `freq_ratio_vs_role` compares like with like but rates per 100 windows are not macro-only; fight constants (3,000 u / 20 s) are untuned.


## Step N.4 - Scouting page

- Added `app/scouting.py` (run `streamlit run app/scouting.py`) with helpers in `src/scouting.py`: team picker (default Cloud9 Kia), our-team/opponent wording toggle, team table of the 6 behaviours (rate vs league, ratio, 60 s value + CI, verdict Habit / Tendency / Rare, sorted by expected cost), flagged player habits, "team habit, not one player" callout (2+ flagged players on one behaviour), player-vs-role table (small samples greyed), worst-5 example clips embedded with the replay component.
- Team rate/league rate are derived from player cells (`n / player_total_windows`); team value and CI come from `team_habits`. Only the 6 hand-defined behaviours are covered; results are phrased as associations.
- Tests: `tests/test_scouting.py` (synthetic helpers + AppTest smoke).

## Step N.5 — Team habit test and watch list

- `src/habits.py::compute_team_habits`: per (team, behaviour) test mirroring the player rule. Exposure = macro-only eligible windows of the team (team_id on each window, fight context excluded, same source as player exposure); frequency vs league via one-sided Poisson; 60 s value t-test, PyMC Normal-Normal shrinkage per behaviour across teams, BH FDR over team cells with n >= 15 (separate from player cells); flag = n >= 25, ratio >= 1.10, raw and shrunk mean < -0.35, FDR condition as for players. Old `team_habits` fields kept; new ones added; `n_flagged_team_habits` written. Team CI now uses the same SE floor as player cells (slightly different from the old raw-SD CI).
- Numbers: 266 team cells, 232 tested (n >= 15), **30 team habits flagged** (P10 forward posture vs enemy Baron 18, P08 team spread near Baron 6, P04 unspent gold 3, P11 long since reset 3). Player flags unchanged at **33**. Teams (of 44) with >= 1 confirmed team or player habit: **25** (team flags on 23, player flags on 16); 19 have none. Watch list non-empty: **110 of 280 players, 18 teams**. Replication of flagged team habits (positive ratio and negative value in both halves, n >= 5 each): odd/even 17/28 (60.7%), first/second half 12/22 (54.5%), weaker than players (78%/75%).
- Page (`app/scouting.py`): confirmed team habits (red badge), confirmed player habits (readable column labels), watch list "Leaning, not proven" (amber badge; top 3 per team/player by shrunk expected cost), then behaviour table and clips. The heuristic callout is now a short note shown only when >= 2 players share a flag but the team cell is not confirmed.
- Tests: `test_team_habit_flags_elevated_negative_team_only` (tests/test_habits.py), `test_watch_list_filters_and_ranking` (tests/test_scouting.py). Suite: 103 passed.

## Step N.6 — One multipage app

- `app/main.py` is the single entrypoint (`streamlit run app/main.py`): `st.navigation` with Scouting (`/scouting`, default), Replay (`/replay`), Labelling (`/labelling`), shared sidebar logo "C9 Macro Scouting". It sets `session_state["_multipage"]` so pages skip their own `set_page_config` (`set_page_config_once` in `app/replay.py`) and the Replay page drops its old Replay/Labelling radio.
- Deep links are now `/replay?game_id=&t=&series_id=` (`deep_link_url`); stored legacy `?game_id=...` links in artifacts are upgraded at display time (`to_replay_path`). Scouting example clips have an "Open in Replay" link. Docs links left unchanged.
- Tests: `tests/test_main.py` (link format, AppTest smoke of `main.py`).
