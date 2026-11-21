# Window Features Documentation (`artifacts/window_features.parquet`)

Task 4.2 feature reference for 15-second player decision windows (`[t_start, t_end = t_start + 15]`).
Every feature is computed **causally at `t_start`** using only states and events at timestamp `<= t_start`.
Win probability values (`wp_start`, `wp_end`, `value`) and team-context diffs (`team_gold_diff`, `ults_ready_diff`, etc.) are oriented from **the focal player's team perspective**.

---

## 1. Identifiers & Window Value Targets

| Column | Type | Description |
|---|---|---|
| `game_id` | `str` | Unique LoL game UUID (`meta/games.csv`). |
| `series_id` | `str` | Series ID (`meta/series.csv`, CV group key). |
| `t_start` | `int` | Window start timestamp in game seconds (`15, 30, 45, ...`). |
| `t_end` | `int` | Window end timestamp (`t_start + 15` seconds). |
| `player_id` | `str` | Unique GRID player ID. |
| `player_name` | `str` | Player in-game handle (e.g. `Blaber`, `Thanatos`, `Vulcan`). |
| `team_id` | `str` | Player's team ID. |
| `side` | `str` | Team side (`"blue"` or `"red"`). |
| `role` | `str` | Assigned role (`"top"`, `"jg"`, `"mid"`, `"bot"`, `"sup"`). |
| `champion` | `str` | Champion played in this game. |
| `wp_start` | `float` | Held-out OOF calibrated win probability for the player's team at `t_start` (`[0, 1]`). |
| `wp_end` | `float` | Held-out OOF calibrated win probability for the player's team at `t_end` (`[0, 1]`). |
| `value` | `float` | 15 s window value `wp_end - wp_start` (`[-1, 1]`). |
| `value_pts` | `float` | 15 s window value in WP percentage points (`100 * value`). |
| `value_15s`, `value_15s_pts` | `float` | Explicit 15 s horizon value (`[-1, 1]` and WP percentage points). |
| `t_end_60s`, `wp_end_60s`, `value_60s`, `value_60s_pts` | `int`, `float` | 60 s horizon end timestamp (`min(t_start + 60, max_t)`), team WP at `t_end_60s`, and 60 s WP change (`[-1, 1]` and WP points). |
| `t_end_obj`, `obj_resolved_within_90s`, `wp_end_obj`, `value_obj`, `value_obj_pts` | `int`, `float` | Until-next-major-objective horizon: resolves when Baron, Dragon, Elder, or Atakhan is taken after `t_start`, or at a `90 s` cap (`min(t_start + 90, max_t)`). |
| `wp_end_30s` | `float` | Held-out OOF calibrated win probability for the player's team at `t_start + 30` (`NaN` near end of game). |
| `delta_wp_30s` | `float` | 30 s forward WP change `wp_end_30s - wp_start` (used in Task 4.6 discovery). |
| `team_won` | `int` | `1` if the player's team won the game, `0` otherwise. |

---

## 2. Spatial & Map Zone Features at `t_start`

| Column | Type | Description |
|---|---|---|
| `x`, `y` | `float` | Player coordinates at `t_start` on Summoner's Rift (`[0, 15000]`). |
| `position_unknown` | `bool` | `True` if the raw position sample gap at `t_start` exceeded `10.0 s`. |
| `out_of_bounds` | `bool` | `True` if raw coordinates were outside `map.bounds` (`[300, 16000] × [200, 16000]`, e.g. Blue fountain corner). |
| `map_zone` | `str` | Side-relative macro map zone: `own_base`, `enemy_base`, `baron_pit`, `dragon_pit`, `top_lane`, `mid_lane`, `bot_lane`, `river`, `own_jungle`, `enemy_jungle`. |
| `map_zone_id` | `int16` | Integer code (`0..9`) corresponding to `map_zone`. |
| `own_base_dist` | `float` | Euclidean distance from `(x, y)` to the player's own fountain (`(394, 461)` Blue, `(14340, 14391)` Red). |
| `enemy_base_dist` | `float` | Euclidean distance from `(x, y)` to the enemy fountain. |
| `depth_from_own_base` | `float` | Normalized map depth `own_base_dist / (own_base_dist + enemy_base_dist)` (`0.0` at own fountain, `1.0` at enemy fountain). |
| `in_enemy_territory` | `int` | `1` if closer to the enemy fountain than own fountain (`depth_from_own_base > 0.5`), `0` otherwise. |
| `dist_nearest_ally` | `float` | Euclidean distance to the nearest alive teammate at `t_start` (or own fountain if no other teammate is alive). |
| `dist_nearest_enemy` | `float` | Euclidean distance to the nearest alive enemy at `t_start` (or enemy fountain if no enemy is alive). |
| `allies_within_2500` | `float` | Count of alive teammates within `2,500` units of the player (`0..4`). |
| `enemies_within_2500` | `float` | Count of alive enemies within `2,500` units of the player (`0..5`). |
| `local_numbers_diff` | `float` | Local numbers advantage within `2,500` units (`allies_within_2500 - enemies_within_2500`). |
| `team_spread` | `float` | Mean Euclidean distance of alive players on the player's team from their team centroid. |
| `dist_to_team_centroid` | `float` | Euclidean distance from the player to the alive team centroid. |
| `dist_nearest_own_tower` | `float` | Euclidean distance to the nearest standing friendly turret at `t_start` (falls back to own fountain if all 11 destroyed). |
| `dist_nearest_enemy_tower` | `float` | Euclidean distance to the nearest standing enemy turret at `t_start`. |
| `dist_dragon_pit` | `float` | Euclidean distance to the Dragon pit `(9866, 4414)`. |
| `dist_baron_pit` | `float` | Euclidean distance to the Baron pit `(5007, 10471)`. |
| `dist_nearest_objective` | `float` | `min(dist_dragon_pit, dist_baron_pit)`. |

---

## 3. Player Status, Cooldowns & Recall/Death Timing at `t_start`

| Column | Type | Description |
|---|---|---|
| `alive` | `bool` | Whether the player is alive at `t_start`. |
| `hp`, `max_hp` | `float` | Current and maximum health points at `t_start`. |
| `hp_pct` | `float` | Player health fraction `hp / max_hp` clipped to `[0.0, 1.0]`. |
| `armor` | `float` | Player armor stat at `t_start`. |
| `unspent_gold`, `gold` | `float` | Unspent gold currently held by the player at `t_start`. |
| `net_worth` | `float` | Total player net worth (gold + inventory value) at `t_start`. |
| `xp`, `level` | `float`, `int` | Experience points and champion level (`1..18`) at `t_start`. |
| `q_ready`, `w_ready`, `e_ready`, `r_ready`, `ult_ready` | `bool` | Ability readiness flags at `t_start`. |
| `kills`, `deaths`, `assists` | `int` | Player K/D/A counts up to `t_start`. |
| `respawn_clock` | `float` | Remaining respawn timer in seconds (`0` if alive). |
| `time_since_death` | `float` | Seconds elapsed since the player was last dead (`t_start` if no prior death in the game). |
| `time_since_recall` | `float` | Seconds elapsed since the player was last alive inside their own fountain (`<= 1,350` units from spawn). |
| `time_since_recall_or_death` | `float` | `min(time_since_death, time_since_recall)` — seconds since last fountain reset or death. |

---

## 4. Objective Timers, Team State & Game Context at `t_start`

| Column | Type | Description |
|---|---|---|
| `next_dragon_timer` | `float` | Seconds until next Dragon / Elder Dragon spawn (`0.0` if spawned and alive). |
| `next_baron_timer` | `float` | Seconds until next Baron Nashor spawn (`0.0` if spawned and alive). |
| `time_to_next_objective` | `float` | `min(next_dragon_timer, next_baron_timer)`. |
| `own_ults_ready` | `float` | Count of ultimates ready on the player's team (`0..5`). |
| `enemy_ults_ready` | `float` | Count of ultimates ready on the opposing team (`0..5`). |
| `ults_ready_diff` | `float` | `own_ults_ready - enemy_ults_ready`. |
| `own_alive_count`, `enemy_alive_count`, `team_alive_diff` | `float` | Alive player counts on own team, enemy team, and difference. |
| `team_gold_diff`, `team_gold_diff_ratio` | `float` | Team net-worth lead and ratio from the player's team perspective. |
| `team_xp_diff`, `team_kills_diff`, `team_towers_diff`, `team_dragons_diff`, `team_inhibitors_diff` | `float` | Team XP, kills, towers, elemental drakes, and active inhibitor leads from the player's team perspective. |
| `own_baron_active`, `enemy_baron_active` | `float` | `1.0` if own/enemy team currently has an active Baron buff (`180 s` window), `0.0` otherwise. |
| `own_elder_active`, `enemy_elder_active` | `float` | `1.0` if own/enemy team currently has an active Elder Dragon buff (`150 s` window), `0.0` otherwise. |
| `game_time` | `float` | Game clock at `t_start` in seconds. |
| `game_phase` | `str` | Game phase bucket: `early_0_14` (`< 840 s`), `mid_14_25` (`840..1499 s`), `late_25_plus` (`>= 1500 s`). |
| `game_phase_id` | `int16` | Integer code (`0, 1, 2`) for `game_phase`. |
| `patch`, `patch_num` | `str`, `float` | Game patch string (e.g. `"15.1"`) and numeric representation (`15.01`). |

---

## 5. Team-State Positional Features in `wp_features.parquet` (Step E)

Every feature below is computed causally at each `3 s` grid timestamp `t_seconds` (`<= t_seconds` only) and included in `src/wp_features.py` and `src/wp_model.py` (`MONOTONE_CONSTRAINTS = 0`):

| Column | Type | Description |
|---|---|---|
| `blue_players_near_baron`, `red_players_near_baron` | `float` | Count of alive players on Blue/Red within `2,500` units of the Baron pit `(5007, 10471)` when Baron is alive or spawns within `60 s` (`next_baron_timer <= 60`), otherwise `0.0`. |
| `baron_numbers_diff` | `float` | `blue_players_near_baron - red_players_near_baron` (`0.0` when `next_baron_timer > 60`). |
| `blue_players_near_dragon`, `red_players_near_dragon` | `float` | Count of alive players on Blue/Red within `2,500` units of the Dragon pit `(9866, 4414)` when Dragon/Elder is alive or spawns within `60 s` (`next_dragon_timer <= 60`), otherwise `0.0`. |
| `dragon_numbers_diff` | `float` | `blue_players_near_dragon - red_players_near_dragon` (`0.0` when `next_dragon_timer > 60`). |
| `blue_centroid_dist_mean`, `red_centroid_dist_mean` | `float` | Mean Euclidean distance of alive players on Blue/Red from their team's alive centroid (`0.0` if `< 2` players alive). |
| `centroid_dist_mean_diff` | `float` | `blue_centroid_dist_mean - red_centroid_dist_mean`. |
| `blue_centroid_dist_max`, `red_centroid_dist_max` | `float` | Maximum Euclidean distance of any alive player on Blue/Red from their team's alive centroid (captures sidelane split-pushing). |
| `centroid_dist_max_diff` | `float` | `blue_centroid_dist_max - red_centroid_dist_max`. |
| `blue_dead_or_far_baron`, `red_dead_or_far_baron` | `float` | Count of players on Blue/Red who are dead or `> 5,000` units from the Baron pit when Baron is active/spawning (`next_baron_timer <= 60`), otherwise `0.0`. |
| `dead_or_far_baron_diff` | `float` | `blue_dead_or_far_baron - red_dead_or_far_baron`. |
| `blue_dead_or_far_dragon`, `red_dead_or_far_dragon` | `float` | Count of players on Blue/Red who are dead or `> 5,000` units from the Dragon pit when Dragon/Elder is active/spawning (`next_dragon_timer <= 60`), otherwise `0.0`. |
| `dead_or_far_dragon_diff` | `float` | `blue_dead_or_far_dragon - red_dead_or_far_dragon`. |
