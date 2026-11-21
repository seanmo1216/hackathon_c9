# Domain-Lead 15-Minute Review Checklist (`docs/review_for_domain_lead.md`)

> **Purpose:** Quick (~15 minute) domain-lead review of (1) our 6 primary drafted macro behaviour rules (plus 6 secondary candidate rules from `docs/behaviours.md`) and (2) the top 10 statistically flagged player habits from `artifacts/habits.json`, with direct replay links (`streamlit run app/replay.py`).
> **Framing reminder:** All model values measure *statistical association* with subsequent team win-probability change (`WP(t + 60s) - WP(t)`), never causation. **Numbers are macro-only (fight-context windows excluded, 2026-11-21, Step N.3) and supersede earlier ones.** The most negative 60 s example per rule is linked; `B05`/`P07` is no longer negative on average outside fights.

---

## Part 1 â€” Top 6 Primary Macro Behaviour Rules Checklist (~7 mins)

For each rule below, mark **[ ] Real**, **[ ] Not real**, or **[ ] Change threshold** (or use the interactive **Rule Review** tab in the labelling app):

| Check | ID / Code | Coach Plain-English Name | Exact Testable Rule (`t_start`) | `n` (Games) | Mean 15 s / 60 s / Obj (WP pts) | Example Replay Clip |
|---|---|---|---|---:|---|---|
| `[ ] Real`<br>`[ ] Change`<br>`[ ] Reject` | `B01`<br>`P05` | **Split Past River While Enemy 4-Man Pressures Baron** | `dist_to_team_centroid > 5000 & depth_from_own_base > 0.50 & game_time >= 1140 & next_baron_timer <= 60 & enemies_near_baron_3000 >= 4` | 787 (564) | `-0.39` / **`-1.08`** / `-0.90` | `?game_id=3ce7f167-9834-49bf-b865-79c2ff0fc147&t=1710&series_id=2914488` |
| `[ ] Real`<br>`[ ] Change`<br>`[ ] Reject` | `B02`<br>`P10` | **Stepping Past Own Tower Line vs Enemy Baron Buff** | `enemy_baron_active == 1 & dist_nearest_own_tower > 2500 & dist_nearest_enemy < 2600` | 8,488 (1,257) | `-0.17` / **`-1.99`** / `-2.11` | `?game_id=fcd4de56-994e-4198-9e0f-5aba16f5dc9f&t=2115&series_id=2783612` |
| `[ ] Real`<br>`[ ] Change`<br>`[ ] Reject` | `B03`<br>`P04` | **No Recall: Sitting on 2,000+ Gold Before Objective** | `unspent_gold >= 2000 & own_base_dist > 4500 & time_to_next_objective <= 60 & dist_nearest_enemy < 3000` | 2,061 (854) | `-0.20` / **`-0.96`** / `-0.46` | `?game_id=ca080031-1f8e-47d3-901a-036f5b9cca91&t=960&series_id=2901037` |
| `[ ] Real`<br>`[ ] Change`<br>`[ ] Reject` | `B04`<br>`P11` | **Overstaying 2.5+ Min Without Reset While Outnumbered** | `own_base_dist > 5000 & time_since_recall_or_death > 150 & unspent_gold >= 1500 & local_numbers_diff <= -1` | 8,449 (1,591) | `-0.05` / **`-0.26`** / `-0.19` | `?game_id=ca080031-1f8e-47d3-901a-036f5b9cca91&t=960&series_id=2901037` |
| `[ ] Real`<br>`[ ] Change`<br>`[ ] Reject` | `B05`<br>`P07` | **Posturing Past River While Team Is Down Numbers (4v5/3v5)** | `team_alive_diff <= -1 & depth_from_own_base > 0.48 & dist_nearest_enemy < 2500` | 12,357 (1,689) | `+0.01` / **`+0.59`** / `+0.47` | `?game_id=17f00a72-2749-414e-8846-4a38176e093f&t=1605&series_id=2820966` |
| `[ ] Real`<br>`[ ] Change`<br>`[ ] Reject` | `B06`<br>`P08` | **Wide Team Split (> 3,800u) Within 30 s of Baron** | `game_time >= 1200 & next_baron_timer <= 30 & team_spread > 3800 & dist_to_team_centroid > 4200 & dist_nearest_enemy < 2800` | 3,866 (1,079) | `-0.19` / **`-0.50`** / `-0.43` | `?game_id=7e346673-cbf8-4f91-ab24-61e8ac43e281&t=1365&series_id=2914489` |

### Secondary Candidate Rules (`P02`, `P12`, `P09`, `P03`, `P01`, `P06` in `docs/behaviours.md`)
- `[ ]` `P02` (**Outnumbered Contest Near Dragon/Baron Pit**, `n=98,867`, 60s `-0.24` pts): `dist_nearest_objective <= 3000 & time_to_next_objective <= 45 & local_numbers_diff <= -1`
- `[ ]` `P12` (**Mid/Bot Carry Frontlining Ahead of Teammates**, `n=15,496`, 60s `-0.21` pts): `role in {bot, mid} & game_time >= 900 & dist_nearest_enemy < 1400 & dist_nearest_ally > 1600 & local_numbers_diff <= -1`
- `[ ]` `P09` (**Isolated River Entry Without Ultimate Ready**, `n=23,862`, 60s `-0.12` pts): `map_zone in {river, baron_pit, dragon_pit} & ult_ready == 0 & dist_nearest_ally > 2400 & dist_nearest_enemy < 2200`
- `[ ]` `P03` (**Low-HP (< 45%) Overstay Far From Standing Tower**, `n=6,335`, 60s `-0.08` pts): `hp_pct < 0.45 & dist_nearest_own_tower > 3000 & dist_nearest_enemy < 2500 & local_numbers_diff <= -1`
- `[ ]` `P01` (**Deep Isolation in Enemy Territory**, `n=80,986`, 60s `-0.05` pts): `in_enemy_territory == 1 & dist_nearest_ally > 3000 & dist_nearest_enemy < 2500`
- `[ ]` `P06` (**Skirmish Proximity With 2+ Team Ultimate Deficit**, `n=30,710`, 60s `+0.11` pts): `ults_ready_diff <= -2 & dist_nearest_enemy < 2000 & local_numbers_diff <= -1 & own_base_dist > 4500`

---

## Part 2 â€” Top 10 Flagged Player Habits with Replay Links (~8 mins)

The 10 habits below are the top of the 33 flagged habits (rule: `n >= 25`, frequency above role average, PyMC shrinkage, and BH FDR `q <= 0.10` or frequency `q <= 0.05` with P(negative) >= 0.90; hence some `q` values above 0.10).

| # | Check | Player (Team / Role) | Flagged Behaviour | `n` (Freq vs Role) | 15 s / 60 s / Shrunk 60 s / Obj (WP pts) | BH `q` | Replay Link to Spot-Check |
|---:|---|---|---|---:|---|---:|---|
| 1 | `[ ] Mistake`<br>`[ ] Context` | **Jun** (GIANTX, `SUP`) | `P10` Stepping Past Own Tower Line vs Enemy Baron Buff | `96` (`1.51x`) | `-0.27` / `-2.68` / **`-2.54`** / `-2.32` | `0.0106` | `?game_id=70b39f10-5b51-42c9-b08d-1048ec1958d0&t=2205&series_id=2759868` |
| 2 | `[ ] Mistake`<br>`[ ] Context` | **Canna** (Karmine Corp, `TOP`) | `P11` Overstaying 2.5+ Min Without Reset While Outnumbered | `276` (`1.69x`) | `+0.19` / `-1.08` / **`-0.87`** / `-0.89` | `0.2308` | `?game_id=6d5e13d7-03e0-4e34-993e-603df7cbdb2c&t=615&series_id=2748721` |
| 3 | `[ ] Mistake`<br>`[ ] Context` | **Jackies** (GIANTX, `MID`) | `P10` Stepping Past Own Tower Line vs Enemy Baron Buff | `73` (`1.64x`) | `-0.41` / `-3.91` / **`-3.11`** / `-3.66` | `0.0200` | `?game_id=00ff2ec4-0f2e-440c-be56-7b5b4ec3a7f5&t=1695&series_id=2765822` |
| 4 | `[ ] Mistake`<br>`[ ] Context` | **Lot** (GIANTX, `TOP`) | `P10` Stepping Past Own Tower Line vs Enemy Baron Buff | `62` (`1.29x`) | `-0.36` / `-4.65` / **`-3.52`** / `-3.75` | `0.0108` | `?game_id=b35aa6bb-39ca-4c2c-9944-9e244e45eca2&t=2175&series_id=2914461` |
| 5 | `[ ] Mistake`<br>`[ ] Context` | **ISMA** (GIANTX, `JG`) | `P10` Stepping Past Own Tower Line vs Enemy Baron Buff | `83` (`1.67x`) | `-0.37` / `-2.77` / **`-2.58`** / `-2.46` | `0.0112` | `?game_id=b35aa6bb-39ca-4c2c-9944-9e244e45eca2&t=2190&series_id=2914461` |
| 6 | `[ ] Mistake`<br>`[ ] Context` | **Pyosik** (DN FREECS, `JG`) | `P10` Stepping Past Own Tower Line vs Enemy Baron Buff | `62` (`1.43x`) | `-1.00` / `-3.77` / **`-2.84`** / `-3.11` | `0.0864` | `?game_id=038bba42-67f3-4d28-94dc-2b6832abc4ac&t=1935&series_id=2754339` |
| 7 | `[ ] Mistake`<br>`[ ] Context` | **Hans Sama** (G2 Esports, `BOT`) | `P04` No Recall: Sitting on 2,000+ Gold Before Objective | `52` (`1.55x`) | `-1.32` / `-5.65` / **`-3.31`** / `-2.83` | `0.0200` | `?game_id=f90a13be-2210-4387-bbf1-dec4b9ea5aac&t=2520&series_id=2765820` |
| 8 | `[ ] Mistake`<br>`[ ] Context` | **Zven** (Cloud9 Kia, `BOT`) | `P10` Stepping Past Own Tower Line vs Enemy Baron Buff | `54` (`1.10x`) | `-0.78` / `-4.86` / **`-3.16`** / `-6.12` | `0.0614` | `?game_id=51b64172-f59e-43c7-a81c-7ac587d72db7&t=1965&series_id=2911111` |
| 9 | `[ ] Mistake`<br>`[ ] Context` | **Yeon** (Team Liquid Alienware, `BOT`) | `P11` Overstaying 2.5+ Min Without Reset While Outnumbered | `143` (`1.95x`) | `-0.19` / `-1.68` / **`-1.19`** / `-1.12` | `0.1512` | `?game_id=22353714-b08c-4da0-95ea-abe6b46901f2&t=1890&series_id=2893371` |
| 10 | `[ ] Mistake`<br>`[ ] Context` | **Noah** (GIANTX, `BOT`) | `P10` Stepping Past Own Tower Line vs Enemy Baron Buff | `80` (`1.67x`) | `-0.00` / `-2.17` / **`-2.12`** / `-2.68` | `0.0494` | `?game_id=b35aa6bb-39ca-4c2c-9944-9e244e45eca2&t=2190&series_id=2914461` |
