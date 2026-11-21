# Macro Behaviour Rules Specification (Task 4.3)

> **Status: DRAFT — awaiting domain-lead review**
>
> **Data Scope & Hard Constraints:** All 12 rules below are defined strictly over verified fields in `artifacts/window_features.parquet` evaluated causally at window start `t_start` (`15 s` windows, `alive == True`, `position_unknown == False`). No vision fields (trinket wards, fog of war, facechecks) and no summoner spell fields (Flash/Teleport) are used. All values report statistical associations with subsequent win-probability changes (`WP(t_start + H) - WP(t_start)`), never causal claims. **Detector counts for the 6 selected behaviours exclude fight-context windows (macro-only, `src/fight_context.py`, 2026-11-21); the 6 candidate rows without a detector are still all-window figures.**

---

## Summary of 12 Candidate Behaviours (Ranked by Mean 60 s Value)

| Rank | Pattern ID | Coach Plain-English Name | Selected for Top-6 Detector (`src/detectors.py`) | `n` Windows (Games / Players) | Sharp-Drop Rate (Lift vs `17.3%`) | Mean 15 s Value (95% CI, WP pts) | Mean 60 s Value (95% CI, WP pts) | Mean Until-Obj Value (95% CI, WP pts) |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 1 | `P05_sidelane_overextension_outnumbered` | **Split Past River While Enemy 4-Man Pressures Baron** | **YES (`B01`)** | 787 (564 / 132) | `18.8%` (`1.16x`) | `-0.39` (`[-0.80, +0.02]`) | **`-1.08`** (`[-1.92, -0.25]`) | `-0.90` (`[-1.74, -0.07]`) |
| 2 | `P10_forward_posture_against_enemy_baron` | **Stepping Past Own Tower Line vs Enemy Baron Buff** | **YES (`B02`)** | 8,488 (1,257 / 276) | `15.0%` (`0.93x`) | `-0.17` (`[-0.26, -0.09]`) | **`-1.99`** (`[-2.21, -1.76]`) | `-2.11` (`[-2.35, -1.87]`) |
| 3 | `P04_high_unspent_gold_before_objective` | **No Recall: Sitting on 2,000+ Gold Before Objective** | **YES (`B03`)** | 2,061 (854 / 185) | `17.7%` (`1.10x`) | `-0.20` (`[-0.41, +0.02]`) | **`-0.96`** (`[-1.40, -0.51]`) | `-0.46` (`[-0.92, +0.00]`) |
| 4 | `P11_long_since_reset_isolated_with_gold` | **Overstaying 2.5+ Min Without Reset While Outnumbered** | **YES (`B04`)** | 8,449 (1,591 / 229) | `16.8%` (`1.04x`) | `-0.05` (`[-0.16, +0.06]`) | **`-0.26`** (`[-0.45, -0.07]`) | `-0.19` (`[-0.40, +0.02]`) |
| 5 | `P07_contesting_while_team_numbers_down` | **Posturing Past River While Team Is Down Numbers (4v5/3v5)** | **YES (`B05`)** | 12,357 (1,689 / 279) | `18.1%` (`1.12x`) | `+0.01` (`[-0.09, +0.10]`) | **`+0.59`** (`[+0.43, +0.75]`) | `+0.47` (`[+0.31, +0.64]`) |
| 6 | `P08_high_team_spread_near_baron_late` | **Wide Team Split (> 3,800u) Within 30 s of Baron** | **YES (`B06`)** | 3,866 (1,079 / 254) | `14.3%` (`0.89x`) | `-0.19` (`[-0.32, -0.05]`) | **`-0.50`** (`[-0.77, -0.23]`) | `-0.43` (`[-0.76, -0.09]`) |
| 7 | `P02_outnumbered_near_spawning_objective` | **Outnumbered Contest Near Dragon/Baron Pit** | Candidate | 98,867 (1,736 / 282) | `24.5%` (`1.42x`) | `-0.41` (`[-0.46, -0.36]`) | `-0.24` (`[-0.32, -0.16]`) | `-0.24` (`[-0.32, -0.17]`) |
| 8 | `P12_carry_frontlining_closest_to_enemy` | **Mid/Bot Carry Frontlining Ahead of Teammates** | Candidate | 15,496 (1,725 / 114) | `17.7%` (`1.03x`) | `-0.30` (`[-0.39, -0.21]`) | `-0.21` (`[-0.36, -0.06]`) | `-0.29` (`[-0.45, -0.12]`) |
| 9 | `P09_river_entry_isolated_no_ult` | **Isolated River Entry Without Ultimate Ready** | Candidate | 23,862 (1,736 / 281) | `19.5%` (`1.13x`) | `-0.27` (`[-0.34, -0.20]`) | `-0.12` (`[-0.24, -0.01]`) | `-0.07` (`[-0.20, +0.06]`) |
| 10 | `P03_low_hp_overstay_outnumbered` | **Low-HP (< 45%) Overstay Far From Standing Tower** | Candidate | 6,335 (1,265 / 266) | `19.3%` (`1.12x`) | `-0.23` (`[-0.42, -0.04]`) | `-0.08` (`[-0.40, +0.23]`) | `+0.18` (`[-0.13, +0.48]`) |
| 11 | `P01_deep_isolated_in_enemy_territory` | **Deep Isolation in Enemy Territory** | Candidate | 80,986 (1,737 / 280) | `18.5%` (`1.07x`) | `-0.10` (`[-0.14, -0.07]`) | `-0.05` (`[-0.11, +0.01]`) | `+0.06` (`[-0.01, +0.12]`) |
| 12 | `P06_engage_with_team_ult_deficit_outnumbered` | **Skirmish Proximity With 2+ Team Ultimate Deficit** | Candidate | 30,710 (1,610 / 281) | `17.9%` (`1.04x`) | `+0.05` (`[-0.02, +0.11]`) | `+0.11` (`[-0.00, +0.23]`) | `+0.19` (`[+0.07, +0.31]`) |

---

## Detailed Rules, Coaching Names & Thresholds

### 1. `P05_sidelane_overextension_outnumbered` (`B01` Top-6 Detector)
- **Coach plain-English name:** **Split Past River While Enemy 4-Man Pressures Baron**
- **Precise, testable rule (`t_start`):**
  ```python
  (dist_to_team_centroid > 5000.0)
  & (depth_from_own_base > 0.50)
  & (game_time >= 1140.0)
  & (next_baron_timer <= 60.0)
  & (enemies_near_baron_3000 >= 4)
  ```
- **Thresholds chosen:**
  - `dist_to_team_centroid > 5,000` units: player is more than 5,000 units away from their team's alive centroid (cannot join a Baron fight on foot within 8–10 s).
  - `depth_from_own_base > 0.50`: player is past the river line into enemy territory.
  - `game_time >= 1,140 s` (`19:00`) and `next_baron_timer <= 60 s`: Baron Nashor is currently alive (`0 s`) or spawning within `60 s`.
  - `enemies_near_baron_3000 >= 4`: at least 4 alive enemies are within `3,000` units of the Baron pit `(5007, 10471)`.
- **Empirical association:** `787` windows (`564` games, `132` players); mean 15 s = `-0.39` (`[-0.80, +0.02]`) WP pts, mean 60 s = **`-1.08`** (`[-1.92, -0.25]`) WP pts, mean until-objective = `-0.90` (`[-1.74, -0.07]`) WP pts; sharp-drop rate `18.8%` vs `16.2%` non-fight baseline (`1.16x`). Macro-only (fight-context windows excluded), recomputed 2026-11-21 (Step N.3); supersedes earlier all-window figures; intervals are normal-approximation at window level.

### 2. `P10_forward_posture_against_enemy_baron` (`B02` Top-6 Detector)
- **Coach plain-English name:** **Stepping Past Own Tower Line vs Enemy Baron Buff**
- **Precise, testable rule (`t_start`):**
  ```python
  (enemy_baron_active == 1)
  & (dist_nearest_own_tower > 2500.0)
  & (dist_nearest_enemy < 2600.0)
  ```
- **Thresholds chosen:**
  - `enemy_baron_active == 1`: opposing team currently holds active Baron Nashor buff (`baron_buff_remaining > 0`).
  - `dist_nearest_own_tower > 2,500` units: player is more than 2,500 units beyond their nearest standing friendly turret.
  - `dist_nearest_enemy < 2,600` units: within engage range of at least one alive enemy.
- **Empirical association:** `8,488` windows (`1,257` games, `276` players); mean 15 s = `-0.17` (`[-0.26, -0.09]`) WP pts, mean 60 s = **`-1.99`** (`[-2.21, -1.76]`) WP pts, mean until-objective = `-2.11` (`[-2.35, -1.87]`) WP pts; sharp-drop rate `15.0%` vs `16.2%` non-fight baseline (`0.93x`). Macro-only (fight-context windows excluded), recomputed 2026-11-21 (Step N.3); supersedes earlier all-window figures; intervals are normal-approximation at window level.

### 3. `P04_high_unspent_gold_before_objective` (`B03` Top-6 Detector)
- **Coach plain-English name:** **No Recall: Sitting on 2,000+ Gold Before Objective**
- **Precise, testable rule (`t_start`):**
  ```python
  (unspent_gold >= 2000.0)
  & (own_base_dist > 4500.0)
  & (time_to_next_objective <= 60.0)
  & (dist_nearest_enemy < 3000.0)
  ```
- **Thresholds chosen:**
  - `unspent_gold >= 2,000` gold: sitting on at least a major component / completed item spike in unspent wallet gold (`money`).
  - `own_base_dist > 4,500` units: outside own base, on the map rather than shopping in fountain.
  - `time_to_next_objective <= 60 s`: Dragon or Baron is alive (`0 s`) or spawning within `60 s`.
  - `dist_nearest_enemy < 3,000` units: contesting or posturing near an enemy without having spent gold.
- **Empirical association:** `2,061` windows (`854` games, `185` players); mean 15 s = `-0.20` (`[-0.41, +0.02]`) WP pts, mean 60 s = **`-0.96`** (`[-1.40, -0.51]`) WP pts, mean until-objective = `-0.46` (`[-0.92, +0.00]`) WP pts; sharp-drop rate `17.7%` vs `16.2%` non-fight baseline (`1.10x`). Macro-only (fight-context windows excluded), recomputed 2026-11-21 (Step N.3); supersedes earlier all-window figures; intervals are normal-approximation at window level.

### 4. `P11_long_since_reset_isolated_with_gold` (`B04` Top-6 Detector)
- **Coach plain-English name:** **Overstaying 2.5+ Min Without Reset While Outnumbered**
- **Precise, testable rule (`t_start`):**
  ```python
  (own_base_dist > 5000.0)
  & (time_since_recall_or_death > 150.0)
  & (unspent_gold >= 1500.0)
  & (local_numbers_diff <= -1.0)
  ```
- **Thresholds chosen:**
  - `time_since_recall_or_death > 150 s`: more than 2.5 minutes on the map since last fountain visit or respawn.
  - `unspent_gold >= 1,500` gold: accumulated unspent gold from waves/camps/kills.
  - `own_base_dist > 5,000` units and `local_numbers_diff <= -1`: outside own base with fewer allies than enemies within `2,500` units.
- **Empirical association:** `8,449` windows (`1,591` games, `229` players); mean 15 s = `-0.05` (`[-0.16, +0.06]`) WP pts, mean 60 s = **`-0.26`** (`[-0.45, -0.07]`) WP pts, mean until-objective = `-0.19` (`[-0.40, +0.02]`) WP pts; sharp-drop rate `16.8%` vs `16.2%` non-fight baseline (`1.04x`). Macro-only (fight-context windows excluded), recomputed 2026-11-21 (Step N.3); supersedes earlier all-window figures; intervals are normal-approximation at window level.

### 5. `P07_contesting_while_team_numbers_down` (`B05` Top-6 Detector)
- **Coach plain-English name:** **Posturing Past River While Team Is Down Numbers (4v5/3v5)**
- **Precise, testable rule (`t_start`):**
  ```python
  (team_alive_diff <= -1.0)
  & (depth_from_own_base > 0.48)
  & (dist_nearest_enemy < 2500.0)
  ```
- **Thresholds chosen:**
  - `team_alive_diff <= -1`: player's team has fewer alive champions on the map than the enemy team (`own_alive_count < enemy_alive_count`).
  - `depth_from_own_base > 0.48`: positioned at or past the river midline.
  - `dist_nearest_enemy < 2,500` units: within engage/catch range of an alive enemy.
- **Empirical association:** `12,357` windows (`1,689` games, `279` players); mean 15 s = `+0.01` (`[-0.09, +0.10]`) WP pts, mean 60 s = **`+0.59`** (`[+0.43, +0.75]`) WP pts, mean until-objective = `+0.47` (`[+0.31, +0.64]`) WP pts; sharp-drop rate `18.1%` vs `16.2%` non-fight baseline (`1.12x`). **Not associated with lower WP outside fights:** the mean 60 s value is positive, so this rule is not a mistake signal once fight windows are removed; keep it only as a context rule. Macro-only (fight-context windows excluded), recomputed 2026-11-21 (Step N.3); supersedes earlier all-window figures; intervals are normal-approximation at window level.

### 6. `P08_high_team_spread_near_baron_late` (`B06` Top-6 Detector)
- **Coach plain-English name:** **Wide Team Split (> 3,800u) Within 30 s of Baron**
- **Precise, testable rule (`t_start`):**
  ```python
  (game_time >= 1200.0)
  & (next_baron_timer <= 30.0)
  & (team_spread > 3800.0)
  & (dist_to_team_centroid > 4200.0)
  & (dist_nearest_enemy < 2800.0)
  ```
- **Thresholds chosen:**
  - `game_time >= 1,200 s` (`20:00`) and `next_baron_timer <= 30 s`: mid/late game with Baron alive or spawning within `30 s`.
  - `team_spread > 3,800` units and `dist_to_team_centroid > 4,200` units: team is spread across multiple lanes and the focal player is detached from the team centroid.
  - `dist_nearest_enemy < 2,800` units: exposed to enemy collapse.
- **Empirical association:** `3,866` windows (`1,079` games, `254` players); mean 15 s = `-0.19` (`[-0.32, -0.05]`) WP pts, mean 60 s = **`-0.50`** (`[-0.77, -0.23]`) WP pts, mean until-objective = `-0.43` (`[-0.76, -0.09]`) WP pts; sharp-drop rate `14.3%` vs `16.2%` non-fight baseline (`0.89x`). Macro-only (fight-context windows excluded), recomputed 2026-11-21 (Step N.3); supersedes earlier all-window figures; intervals are normal-approximation at window level.

### 7. `P02_outnumbered_near_spawning_objective`
- **Coach plain-English name:** **Outnumbered Contest Near Dragon/Baron Pit**
- **Precise, testable rule (`t_start`):** `dist_nearest_objective <= 3000.0 & time_to_next_objective <= 45.0 & local_numbers_diff <= -1.0`
- **Thresholds chosen:** Within `3,000` units of Dragon/Baron pit while objective is alive or spawning in `<= 45 s` and local allies within `2,500u` are fewer than local enemies (`local_numbers_diff <= -1`).
- **Empirical association:** `98,867` windows (`1,736` games); mean 15 s = `-0.41` WP pts, mean 60 s = `-0.24` WP pts (`[-0.32, -0.16]`), mean until-objective = `-0.24` WP pts.

### 8. `P12_carry_frontlining_closest_to_enemy`
- **Coach plain-English name:** **Mid/Bot Carry Frontlining Ahead of Teammates**
- **Precise, testable rule (`t_start`):** `role in {"bot", "mid"} & game_time >= 900.0 & dist_nearest_enemy < 1400.0 & dist_nearest_ally > 1600.0 & local_numbers_diff <= -1.0`
- **Thresholds chosen:** Mid or Bot carry at `15:00+` (`game_time >= 900 s`) within `1,400` units of an enemy while the nearest alive teammate is `> 1,600` units away and locally outnumbered.
- **Empirical association:** `15,496` windows (`1,725` games, `114` players); mean 15 s = `-0.30` WP pts, mean 60 s = `-0.21` WP pts (`[-0.36, -0.06]`), mean until-objective = `-0.29` WP pts.

### 9. `P09_river_entry_isolated_no_ult`
- **Coach plain-English name:** **Isolated River Entry Without Ultimate Ready**
- **Precise, testable rule (`t_start`):** `map_zone in {"river", "baron_pit", "dragon_pit"} & ult_ready == 0 & dist_nearest_ally > 2400.0 & dist_nearest_enemy < 2200.0`
- **Thresholds chosen:** Inside river or objective pit with ultimate on cooldown (`ult_ready == 0`), `> 2,400` units from nearest ally, and `< 2,200` units from nearest enemy.
- **Empirical association:** `23,862` windows (`1,736` games, `281` players); mean 15 s = `-0.27` WP pts, mean 60 s = `-0.12` WP pts (`[-0.24, -0.01]`), mean until-objective = `-0.07` WP pts.

### 10. `P03_low_hp_overstay_outnumbered`
- **Coach plain-English name:** **Low-HP (< 45%) Overstay Far From Standing Tower**
- **Precise, testable rule (`t_start`):** `hp_pct < 0.45 & dist_nearest_own_tower > 3000.0 & dist_nearest_enemy < 2500.0 & local_numbers_diff <= -1.0`
- **Thresholds chosen:** Health below `45%` of max HP, `> 3,000` units from nearest standing friendly turret, `< 2,500` units from an enemy, and locally outnumbered (`<= -1`).
- **Empirical association:** `6,335` windows (`1,265` games, `266` players); mean 15 s = `-0.23` WP pts (`[-0.42, -0.04]`), mean 60 s = `-0.08` WP pts, mean until-objective = `+0.18` WP pts.

### 11. `P01_deep_isolated_in_enemy_territory`
- **Coach plain-English name:** **Deep Isolation in Enemy Territory**
- **Precise, testable rule (`t_start`):** `in_enemy_territory == 1 & dist_nearest_ally > 3000.0 & dist_nearest_enemy < 2500.0`
- **Thresholds chosen:** Across the river diagonal in enemy territory (`in_enemy_territory == 1`), `> 3,000` units from nearest alive ally, and `< 2,500` units from nearest alive enemy.
- **Empirical association:** `80,986` windows (`1,737` games, `280` players); mean 15 s = `-0.10` WP pts (`[-0.14, -0.07]`), mean 60 s = `-0.05` WP pts, mean until-objective = `+0.06` WP pts.

### 12. `P06_engage_with_team_ult_deficit_outnumbered`
- **Coach plain-English name:** **Skirmish Proximity With 2+ Team Ultimate Deficit**
- **Precise, testable rule (`t_start`):** `ults_ready_diff <= -2.0 & dist_nearest_enemy < 2000.0 & local_numbers_diff <= -1.0 & own_base_dist > 4500.0`
- **Thresholds chosen:** Outside base (`own_base_dist > 4,500u`) within `2,000` units of an enemy while team has at least `2` fewer ultimates ready (`ults_ready_diff <= -2`) and is locally outnumbered (`<= -1`).
- **Empirical association:** `30,710` windows (`1,610` games, `281` players); mean 15 s = `+0.05` WP pts, mean 60 s = `+0.11` WP pts, mean until-objective = `+0.19` WP pts (low-cost baseline comparison pattern).
