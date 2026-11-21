# Domain-Lead 15-Minute Review Checklist (`docs/review_for_domain_lead.md`)

> **Purpose:** Quick (~15 minute) domain-lead review of (1) our 6 primary drafted macro behaviour rules (plus 6 secondary candidate rules from `docs/behaviours.md`) and (2) the top 10 statistically flagged player habits from `artifacts/habits.json`, with direct replay links (`streamlit run app/replay.py`).
> **Framing reminder:** All model values measure *statistical association* with subsequent team win-probability change (`WP(t + 60s) - WP(t)`), never causation.

---

## Part 1 — Top 6 Primary Macro Behaviour Rules Checklist (~7 mins)

For each rule below, mark **[ ] Real**, **[ ] Not real**, or **[ ] Change threshold** (or use the interactive **Rule Review** tab in the labelling app):

| Check | ID / Code | Coach Plain-English Name | Exact Testable Rule (`t_start`) | `n` (Games) | Mean 15 s / 60 s / Obj (WP pts) | Example Replay Clip |
|---|---|---|---|---:|---|---|
| `[ ] Real`<br>`[ ] Change`<br>`[ ] Reject` | `B01`<br>`P05` | **Split Past River While Enemy 4-Man Pressures Baron** | `dist_to_team_centroid > 5000 & depth_from_own_base > 0.50 & game_time >= 1140 & next_baron_timer <= 60 & enemies_near_baron_3000 >= 4` | 1,458 (724) | `-2.18` / **`-3.51`** / `-3.43` | `?game_id=4a6fa017-d744-456d-92be-f1aa4541c92c&t=2475&series_id=2765808` |
| `[ ] Real`<br>`[ ] Change`<br>`[ ] Reject` | `B02`<br>`P10` | **Stepping Past Own Tower Line vs Enemy Baron Buff** | `enemy_baron_active == 1 & dist_nearest_own_tower > 2500 & dist_nearest_enemy < 2600` | 16,156 (1,430) | `-0.33` / **`-1.71`** / `-1.86` | `?game_id=fcd4de56-994e-4198-9e0f-5aba16f5dc9f&t=2130&series_id=2783612` |
| `[ ] Real`<br>`[ ] Change`<br>`[ ] Reject` | `B03`<br>`P04` | **No Recall: Sitting on 2,000+ Gold Before Objective** | `unspent_gold >= 2000 & own_base_dist > 4500 & time_to_next_objective <= 60 & dist_nearest_enemy < 3000` | 4,131 (1,196) | `-0.15` / **`-0.80`** / `-0.34` | `?game_id=6b29872a-b69e-478f-944e-d14087a2c057&t=1605&series_id=2782466` |
| `[ ] Real`<br>`[ ] Change`<br>`[ ] Reject` | `B04`<br>`P11` | **Overstaying 2.5+ Min Without Reset While Outnumbered** | `own_base_dist > 5000 & time_since_recall_or_death > 150 & unspent_gold >= 1500 & local_numbers_diff <= -1` | 12,174 (1,683) | `-0.53` / **`-0.77`** / `-0.62` | `?game_id=9f4f0669-740c-4bdb-b64e-235c07b4c033&t=1950&series_id=2877321` |
| `[ ] Real`<br>`[ ] Change`<br>`[ ] Reject` | `B05`<br>`P07` | **Posturing Past River While Team Is Down Numbers (4v5/3v5)** | `team_alive_diff <= -1 & depth_from_own_base > 0.48 & dist_nearest_enemy < 2500` | 27,689 (1,732) | `-1.15` / **`-0.65`** / `-0.70` | `?game_id=fd9b92ff-dbd4-4dc5-9f78-7afb16d42ae1&t=1875&series_id=2782451` |
| `[ ] Real`<br>`[ ] Change`<br>`[ ] Reject` | `B06`<br>`P08` | **Wide Team Split (> 3,800u) Within 30 s of Baron** | `game_time >= 1200 & next_baron_timer <= 30 & team_spread > 3800 & dist_to_team_centroid > 4200 & dist_nearest_enemy < 2800` | 4,504 (1,148) | `-0.32` / **`-0.59`** / `-0.53` | `?game_id=7e346673-cbf8-4f91-ab24-61e8ac43e281&t=1365&series_id=2914489` |

### Secondary Candidate Rules (`P02`, `P12`, `P09`, `P03`, `P01`, `P06` in `docs/behaviours.md`)
- `[ ]` `P02` (**Outnumbered Contest Near Dragon/Baron Pit**, `n=98,867`, 60s `-0.24` pts): `dist_nearest_objective <= 3000 & time_to_next_objective <= 45 & local_numbers_diff <= -1`
- `[ ]` `P12` (**Mid/Bot Carry Frontlining Ahead of Teammates**, `n=15,496`, 60s `-0.21` pts): `role in {bot, mid} & game_time >= 900 & dist_nearest_enemy < 1400 & dist_nearest_ally > 1600 & local_numbers_diff <= -1`
- `[ ]` `P09` (**Isolated River Entry Without Ultimate Ready**, `n=23,862`, 60s `-0.12` pts): `map_zone in {river, baron_pit, dragon_pit} & ult_ready == 0 & dist_nearest_ally > 2400 & dist_nearest_enemy < 2200`
- `[ ]` `P03` (**Low-HP (< 45%) Overstay Far From Standing Tower**, `n=6,335`, 60s `-0.08` pts): `hp_pct < 0.45 & dist_nearest_own_tower > 3000 & dist_nearest_enemy < 2500 & local_numbers_diff <= -1`
- `[ ]` `P01` (**Deep Isolation in Enemy Territory**, `n=80,986`, 60s `-0.05` pts): `in_enemy_territory == 1 & dist_nearest_ally > 3000 & dist_nearest_enemy < 2500`
- `[ ]` `P06` (**Skirmish Proximity With 2+ Team Ultimate Deficit**, `n=30,710`, 60s `+0.11` pts): `ults_ready_diff <= -2 & dist_nearest_enemy < 2000 & local_numbers_diff <= -1 & own_base_dist > 4500`

---

## Part 2 — Top 10 Flagged Player Habits with Replay Links (~8 mins)

All 10 habits below pass `n >= 25`, frequency above role average, PyMC hierarchical Bayesian shrinkage, and Benjamini–Hochberg FDR (`q <= 0.03`).

| # | Check | Player (Team / Role) | Flagged Behaviour | `n` (Freq vs Role) | 15 s / 60 s / Shrunk 60 s / Obj (WP pts) | BH `q` | Replay Link to Spot-Check |
|---:|---|---|---|---:|---|---:|---|
| 1 | `[ ] Mistake`<br>`[ ] Context` | **Siwoo** (Dplus KIA, `TOP`) | `P10` Stepping Past Own Tower Line vs Enemy Baron | `175` (`1.30x`) | `-0.95` / `-3.76` / **`-3.55`** / `-3.73` | `0.0001` | `?game_id=14c40711-a0ff-4a6d-b0f4-8b876452499c&t=2070&series_id=2820984` |
| 2 | `[ ] Mistake`<br>`[ ] Context` | **Morgan** (Team Liquid, `TOP`) | `P10` Stepping Past Own Tower Line vs Enemy Baron | `224` (`2.00x`) | `-0.59` / `-2.50` / **`-2.41`** / `-2.65` | `0.0041` | `?game_id=71c61cfe-37d1-42c9-a574-f2a6e13f74d5&t=1680&series_id=2782468` |
| 3 | `[ ] Mistake`<br>`[ ] Context` | **Polt** (BRION, `TOP`) | `P10` Stepping Past Own Tower Line vs Enemy Baron | `243` (`1.98x`) | `-0.27` / `-2.19` / **`-2.13`** / `-2.48` | `0.0080` | `?game_id=50615471-8c80-4fb4-bb0e-a9103f14fc82&t=2220&series_id=2754354` |
| 4 | `[ ] Mistake`<br>`[ ] Context` | **BeryL** (Dplus KIA, `SUP`) | `P10` Stepping Past Own Tower Line vs Enemy Baron | `192` (`1.40x`) | `-1.04` / `-2.64` / **`-2.52`** / `-3.32` | `0.0032` | `?game_id=14c40711-a0ff-4a6d-b0f4-8b876452499c&t=2070&series_id=2820984` |
| 5 | `[ ] Mistake`<br>`[ ] Context` | **Execute** (BNK FEARX, `SUP`) | `P07` Posturing Past River Down Numbers (4v5/3v5) | `279` (`1.19x`) | `-2.87` / `-2.51` / **`-1.71`** / `-2.54` | `0.0008` | `?game_id=fd9b92ff-dbd4-4dc5-9f78-7afb16d42ae1&t=1875&series_id=2782451` |
| 6 | `[ ] Mistake`<br>`[ ] Context` | **Hambak** (BRION, `JG`) | `P10` Stepping Past Own Tower Line vs Enemy Baron | `250` (`1.93x`) | `-0.20` / `-1.92` / **`-1.89`** / `-2.21` | `0.0258` | `?game_id=50615471-8c80-4fb4-bb0e-a9103f14fc82&t=2220&series_id=2754354` |
| 7 | `[ ] Mistake`<br>`[ ] Context` | **Kingen** (Nongshim RedForce, `TOP`) | `P10` Stepping Past Own Tower Line vs Enemy Baron | `205` (`1.59x`) | `-0.43` / `-2.37` / **`-2.26`** / `-2.65` | `0.0080` | `?game_id=5f6eb17f-596d-40f6-9e77-27cd1686b15e&t=1965&series_id=2754379` |
| 8 | `[ ] Mistake`<br>`[ ] Context` | **Casting** (KT Rolster, `TOP`) | `P10` Stepping Past Own Tower Line vs Enemy Baron | `133` (`1.68x`) | `-1.03` / `-3.68` / **`-3.39`** / `-3.49` | `0.0006` | `?game_id=8e081ff1-bfdc-4e7b-af3a-c5767879d9ce&t=1935&series_id=2914474` |
| 9 | `[ ] Mistake`<br>`[ ] Context` | **Pollu** (BRION, `SUP`) | `P10` Stepping Past Own Tower Line vs Enemy Baron | `210` (`1.84x`) | `-0.04` / `-2.15` / **`-2.08`** / `-2.65` | `0.0212` | `?game_id=50615471-8c80-4fb4-bb0e-a9103f14fc82&t=2220&series_id=2754354` |
| 10 | `[ ] Mistake`<br>`[ ] Context` | **Blaber** (Cloud9 Kia, `JG`) | `P10` Stepping Past Own Tower Line vs Enemy Baron | `183` (`1.23x`) | `-0.37` / `-2.35` / **`-2.23`** / `-2.54` | `0.0087` | `?game_id=efdd7115-cb58-4a3c-aa54-4c6f2f60db5f&t=1785&series_id=2783607` |
