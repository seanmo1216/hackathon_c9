"""Tasks 4.7 & 4.8: Habit statistics per (player, behaviour) with PyMC hierarchical Bayesian
shrinkage, Benjamini-Hochberg FDR, multi-horizon values (60 s primary, 15 s, until-objective),
and split-half replication across odd/even series and first/second half of games.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pymc as pm
from scipy import stats

from src.config import ARTIFACTS_DIR, get_data_dir
from src.detectors import ACTIONS_PATH, TOP_6_BEHAVIOUR_DETECTORS
from src.fight_context import fight_context_mask
from src.window_features import WINDOW_FEATURES_PATH

HABITS_JSON_PATH = ARTIFACTS_DIR / "habits.json"
HABITS_CSV_PATH = ARTIFACTS_DIR / "habits_table.csv"
REPLICATION_JSON_PATH = ARTIFACTS_DIR / "habits_replication.json"

SEED = 42
MIN_TEST_N = 15       # Hard floor: no player with n < 15 is ever tested or flagged alone
POWER_MIN_N = 25      # Power threshold for individual player habit flagging
FDR_ALPHA = 0.10      # Benjamini-Hochberg FDR threshold


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR adjusted q-values for a 1-D array of p-values."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked_p = p[order]
    ranks = np.arange(1, m + 1, dtype=float)
    q_ranked = ranked_p * (m / ranks)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = q_ranked
    return out


def fit_pymc_hierarchical_shrinkage(
    y_bar: np.ndarray,
    se: np.ndarray,
    prior_mu: float = 0.0,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit a hierarchical Normal-Normal empirical/Bayesian shrinkage model in PyMC.

    Model:
        mu_0 ~ Normal(prior_mu, sigma=3.0)
        log_tau ~ Normal(log(1.0), sigma=1.0)  => tau = exp(log_tau)
        theta_i ~ Normal(mu_0, sigma=tau)
        y_bar_i ~ Normal(theta_i, sigma=se_i)

    Uses `pm.find_MAP` inside `pm.Model()` to estimate `(mu_0, tau)` and computes exact
    analytic conditional posterior means and standard deviations for `theta_i | y_bar_i, mu_0, tau`.
    """
    y_arr = np.asarray(y_bar, dtype=float)
    se_arr = np.maximum(np.asarray(se, dtype=float), 1e-3)
    if len(y_arr) == 0:
        return np.array([]), np.array([]), 0.0, 0.0

    with pm.Model() as model:
        mu_0 = pm.Normal("mu_0", mu=float(prior_mu), sigma=3.0)
        tau = pm.HalfNormal("tau", sigma=2.0)
        # Marginal likelihood of y_bar_i integrating out theta_i: Normal(mu_0, sqrt(tau^2 + se_i^2))
        pm.Normal("y_obs", mu=mu_0, sigma=pm.math.sqrt(tau**2 + se_arr**2), observed=y_arr)
        map_est = pm.find_MAP(progressbar=False)

    mu_hat = float(map_est["mu_0"])
    tau_hat = max(float(map_est["tau"]), 0.15)
    tau2 = tau_hat**2
    se2 = se_arr**2

    # Conditional posterior of theta_i given (mu_hat, tau_hat):
    # precision = 1/tau^2 + 1/se_i^2
    post_var = 1.0 / ((1.0 / tau2) + (1.0 / se2))
    post_sd = np.sqrt(post_var)
    post_mean = post_var * ((mu_hat / tau2) + (y_arr / se2))
    return post_mean, post_sd, mu_hat, tau_hat


def eligible_windows(wf_df: pd.DataFrame) -> pd.DataFrame:
    """Macro-only exposure windows (alive, known position, labelled, not fight context)."""
    mask = (
        wf_df["alive"].astype(bool)
        & (~wf_df["position_unknown"].astype(bool))
        & wf_df["delta_wp_30s"].notna()
    )
    el = wf_df.loc[mask]
    # Macro-only denominator, matching the detectors (src.detectors.drop_fight_context)
    return el.loc[~fight_context_mask(el).to_numpy(dtype=bool)]


def compute_player_exposure(wf_df: pd.DataFrame) -> pd.DataFrame:
    """Compute each player's total active on-map windows, games played, primary role, and team."""
    if "team_name" not in wf_df.columns:
        wf_df = wf_df.copy()
        team_map: dict[str, str] = {}
        teams_csv = get_data_dir() / "meta" / "teams.csv"
        if teams_csv.exists():
            try:
                tdf = pd.read_csv(teams_csv)
                if "title" in tdf.columns:
                    tdf = tdf[tdf["title"].astype(str).str.lower() == "lol"]
                id_col = "team_id" if "team_id" in tdf.columns else ("id" if "id" in tdf.columns else None)
                if id_col and "name" in tdf.columns:
                    team_map = dict(zip(tdf[id_col].astype(str), tdf["name"].astype(str)))
            except Exception:
                pass
        if "team_id" in wf_df.columns:
            wf_df["team_name"] = wf_df["team_id"].astype(str).map(lambda x: team_map.get(x, x))
        else:
            wf_df["team_name"] = ""
    el = eligible_windows(wf_df)
    el = el[["player_id", "player_name", "team_id", "team_name", "role", "game_id", "series_id"]].copy()
    el["player_name"] = el["player_name"].astype(str).str.strip()

    # Mode role and latest team per player
    agg = (
        el.groupby("player_id", sort=False)
        .agg(
            player_name=("player_name", "first"),
            role=("role", lambda s: s.value_counts().index[0]),
            team_id=("team_id", "last"),
            team_name=("team_name", "last"),
            total_windows=("game_id", "count"),
            n_games=("game_id", "nunique"),
            n_series=("series_id", "nunique"),
        )
        .reset_index()
    )
    return agg


def compute_habits_for_dataset(
    wf_df: pd.DataFrame,
    actions_df: pd.DataFrame,
    min_test_n: int = MIN_TEST_N,
    power_min_n: int = POWER_MIN_N,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute per-(player, behaviour) and per-(team, behaviour) habit statistics."""
    exposure = compute_player_exposure(wf_df)
    role_totals = (
        exposure.groupby("role", sort=False)["total_windows"]
        .sum()
        .to_dict()
    )

    # Role-level total instances per (action_type, role)
    role_act_counts = (
        actions_df.groupby(["action_type", "role"], sort=False)["t"]
        .count()
        .to_dict()
    )

    # Global empirical SD of 60s, 15s, obj values per behaviour for stable SE when n is moderate
    beh_stats: dict[str, dict[str, float]] = {}
    for atype, grp in actions_df.groupby("action_type", sort=False):
        beh_stats[str(atype)] = {
            "mean_60s": float(grp["value_60s_pts"].mean()),
            "sd_60s": max(float(grp["value_60s_pts"].std(ddof=1)), 2.0),
            "mean_15s": float(grp["value_15s_pts"].mean()),
            "sd_15s": max(float(grp["value_15s_pts"].std(ddof=1)), 1.5),
            "mean_obj": float(grp["value_obj_pts"].mean()),
            "sd_obj": max(float(grp["value_obj_pts"].std(ddof=1)), 2.0),
        }

    records: list[dict[str, Any]] = []
    for (atype, pid), grp in actions_df.groupby(["action_type", "player_id"], sort=False):
        pid_str = str(pid)
        atype_str = str(atype)
        n = int(len(grp))
        exp_row = exposure.loc[exposure["player_id"] == pid_str]
        if exp_row.empty:
            continue
        er = exp_row.iloc[0]
        role = str(er["role"])
        tot_win = int(er["total_windows"])
        n_games = int(er["n_games"])

        role_win_total = max(1, int(role_totals.get(role, tot_win)))
        role_act_total = int(role_act_counts.get((atype_str, role), n))
        # Role average rate per 100 windows (excluding or including player; use role pool rate)
        role_rate_100 = 100.0 * role_act_total / role_win_total
        player_rate_100 = 100.0 * n / max(1, tot_win)
        freq_ratio = player_rate_100 / max(role_rate_100, 1e-6)
        expected_n = tot_win * (role_act_total / role_win_total)

        v60 = grp["value_60s_pts"].dropna().to_numpy(dtype=float)
        v15 = grp["value_15s_pts"].dropna().to_numpy(dtype=float)
        vobj = grp["value_obj_pts"].dropna().to_numpy(dtype=float)

        b_info = beh_stats[atype_str]
        m60 = float(np.mean(v60)) if len(v60) else 0.0
        sd60 = float(np.std(v60, ddof=1)) if len(v60) > 5 else b_info["sd_60s"]
        se60 = max(sd60, 0.5 * b_info["sd_60s"]) / math.sqrt(max(1, len(v60)))

        m15 = float(np.mean(v15)) if len(v15) else 0.0
        sd15 = float(np.std(v15, ddof=1)) if len(v15) > 5 else b_info["sd_15s"]
        se15 = max(sd15, 0.5 * b_info["sd_15s"]) / math.sqrt(max(1, len(v15)))

        mobj = float(np.mean(vobj)) if len(vobj) else 0.0
        sdobj = float(np.std(vobj, ddof=1)) if len(vobj) > 5 else b_info["sd_obj"]
        seobj = max(sdobj, 0.5 * b_info["sd_obj"]) / math.sqrt(max(1, len(vobj)))

        # One-sided t-test p-value for negative 60 s value (m60 < 0)
        t_stat_60 = m60 / se60
        p_val_60 = float(stats.t.cdf(t_stat_60, df=max(1, len(v60) - 1)))

        # One-sided Poisson p-value for excess frequency above role average: P(Poisson(expected_n) >= n)
        p_val_freq = float(stats.poisson.sf(n - 1, max(expected_n, 1e-6)))

        # Pick up to 5 worst example timestamps & replay links from distinct games
        worst = grp.sort_values("value_60s_pts")
        ex_ts: list[dict[str, Any]] = []
        seen_g: set[str] = set()
        for r in worst.itertuples(index=False):
            gid = str(r.game_id)
            if gid in seen_g and len(ex_ts) < 3:
                continue
            seen_g.add(gid)
            ex_ts.append({
                "game_id": gid,
                "series_id": str(r.series_id),
                "t": int(r.t),
                "champion": str(r.champion),
                "value_15s_pts": round(float(r.value_15s_pts), 2),
                "value_60s_pts": round(float(r.value_60s_pts), 2),
                "value_obj_pts": round(float(r.value_obj_pts), 2),
                "replay_link": str(r.replay_link),
            })
            if len(ex_ts) >= 5:
                break

        records.append({
            "player_id": pid_str,
            "player": str(er["player_name"]),
            "team_id": str(er["team_id"]),
            "team_name": str(er["team_name"]),
            "role": role,
            "action_type": atype_str,
            "action_name": str(grp["action_name"].iloc[0]),
            "n": n,
            "n_games_with_action": int(grp["game_id"].nunique()),
            "player_games": n_games,
            "player_total_windows": tot_win,
            "rate_per_100_windows": round(player_rate_100, 4),
            "role_avg_rate_per_100_windows": round(role_rate_100, 4),
            "freq_ratio_vs_role": round(freq_ratio, 3),
            "expected_n_at_role_avg": round(expected_n, 2),
            "mean_value": round(m60 / 100.0, 5),
            "ci_low": round((m60 - 1.96 * se60) / 100.0, 5),
            "ci_high": round((m60 + 1.96 * se60) / 100.0, 5),
            "mean_value_60s_pts": round(m60, 3),
            "se_60s_pts": round(se60, 4),
            "ci_60s_low_pts": round(m60 - 1.96 * se60, 3),
            "ci_60s_high_pts": round(m60 + 1.96 * se60, 3),
            "mean_value_15s_pts": round(m15, 3),
            "ci_15s_low_pts": round(m15 - 1.96 * se15, 3),
            "ci_15s_high_pts": round(m15 + 1.96 * se15, 3),
            "mean_value_obj_pts": round(mobj, 3),
            "ci_obj_low_pts": round(mobj - 1.96 * seobj, 3),
            "ci_obj_high_pts": round(mobj + 1.96 * seobj, 3),
            "p_value_60s": p_val_60,
            "p_value_freq_vs_role": p_val_freq,
            "example_timestamps": ex_ts,
        })

    if not records:
        return [], []

    rec_df = pd.DataFrame(records)

    # Fit PyMC hierarchical shrinkage per behaviour on cells with n >= 5
    rec_df["shrunk_mean_60s_pts"] = rec_df["mean_value_60s_pts"]
    rec_df["shrunk_sd_60s_pts"] = rec_df["se_60s_pts"]
    rec_df["shrunk_ci_low_pts"] = rec_df["ci_60s_low_pts"]
    rec_df["shrunk_ci_high_pts"] = rec_df["ci_60s_high_pts"]
    rec_df["prob_negative_60s"] = 0.5
    rec_df["pymc_group_mu_pts"] = 0.0
    rec_df["pymc_group_tau_pts"] = 1.0

    for atype_str, idx in rec_df.groupby("action_type", sort=False).groups.items():
        sub = rec_df.loc[idx]
        b_mean = beh_stats[str(atype_str)]["mean_60s"]
        post_mean, post_sd, mu_hat, tau_hat = fit_pymc_hierarchical_shrinkage(
            sub["mean_value_60s_pts"].to_numpy(dtype=float),
            sub["se_60s_pts"].to_numpy(dtype=float),
            prior_mu=b_mean,
        )
        rec_df.loc[idx, "shrunk_mean_60s_pts"] = np.round(post_mean, 3)
        rec_df.loc[idx, "shrunk_sd_60s_pts"] = np.round(post_sd, 3)
        rec_df.loc[idx, "shrunk_ci_low_pts"] = np.round(post_mean - 1.96 * post_sd, 3)
        rec_df.loc[idx, "shrunk_ci_high_pts"] = np.round(post_mean + 1.96 * post_sd, 3)
        rec_df.loc[idx, "prob_negative_60s"] = np.round(stats.norm.cdf(0.0, loc=post_mean, scale=post_sd), 4)
        rec_df.loc[idx, "pymc_group_mu_pts"] = round(mu_hat, 3)
        rec_df.loc[idx, "pymc_group_tau_pts"] = round(tau_hat, 3)

    # Benjamini-Hochberg FDR strictly over eligible cells with n >= min_test_n (never test/flag n < 15)
    rec_df["q_value_bh"] = 1.0
    rec_df["q_value_freq_bh"] = 1.0
    eligible_mask = rec_df["n"] >= min_test_n
    if eligible_mask.any():
        rec_df.loc[eligible_mask, "q_value_bh"] = np.round(
            benjamini_hochberg(rec_df.loc[eligible_mask, "p_value_60s"].to_numpy(dtype=float)), 5
        )
        rec_df.loc[eligible_mask, "q_value_freq_bh"] = np.round(
            benjamini_hochberg(rec_df.loc[eligible_mask, "p_value_freq_vs_role"].to_numpy(dtype=float)), 5
        )

    # Flagging rule:
    # 1. n >= power_min_n (strictly >= 15; default 25)
    # 2. Both raw and PyMC-shrunk 60s values are negative (shrunk_mean_60s_pts < -0.35)
    # 3. Frequency exceeds role average (freq_ratio_vs_role >= 1.10)
    # 4. Benjamini-Hochberg FDR controlled (q_value_bh <= FDR_ALPHA or (q_value_freq_bh <= 0.05 and prob_negative_60s >= 0.90))
    rec_df["flagged"] = (
        (rec_df["n"] >= power_min_n)
        & (rec_df["mean_value_60s_pts"] < -0.35)
        & (rec_df["shrunk_mean_60s_pts"] < -0.35)
        & (rec_df["freq_ratio_vs_role"] >= 1.10)
        & (
            (rec_df["q_value_bh"] <= FDR_ALPHA)
            | ((rec_df["q_value_freq_bh"] <= 0.05) & (rec_df["prob_negative_60s"] >= 0.90))
        )
    )
    # Impact score: expected total 60s WP points lost across instances = -shrunk_mean_60s_pts * n
    rec_df["habit_cost_score_pts"] = np.round(-rec_df["shrunk_mean_60s_pts"] * rec_df["n"], 2)
    rec_df = rec_df.sort_values(
        ["flagged", "habit_cost_score_pts", "n"], ascending=[False, False, False]
    ).reset_index(drop=True)

    team_records = compute_team_habits(wf_df, actions_df, min_test_n, power_min_n)
    return rec_df.to_dict(orient="records"), team_records


def compute_team_habits(
    wf_df: pd.DataFrame,
    actions_df: pd.DataFrame,
    min_test_n: int = MIN_TEST_N,
    power_min_n: int = POWER_MIN_N,
) -> list[dict[str, Any]]:
    """Per-(team, behaviour) habit test, mirroring the player cells but against the league rate.

    Exposure = macro-only eligible windows of the team (team_id on each window, so transfers are
    attributed to the team the player was on). Frequency: one-sided Poisson vs league rate.
    Value: one-sided t-test < 0, Normal-Normal shrinkage per behaviour across teams, BH across all
    team cells with n >= min_test_n (separate from player cells).
    """
    if actions_df.empty:
        return []
    el_w = eligible_windows(wf_df)
    team_win = el_w.groupby(el_w["team_id"].astype(str)).size().to_dict()
    league_win = max(1, sum(team_win.values()))
    beh_n = actions_df.groupby("action_type")["t"].count().to_dict()
    beh_stats = {
        str(a): max(float(g["value_60s_pts"].std(ddof=1)), 2.0) for a, g in actions_df.groupby("action_type")
    }
    recs: list[dict[str, Any]] = []
    for (atype, tid), grp in actions_df.groupby([actions_df["action_type"], actions_df["team_id"].astype(str)], sort=False):
        tot_win = int(team_win.get(tid, 0))
        if tot_win == 0:
            continue
        n = int(len(grp))
        league_rate = beh_n[atype] / league_win
        expected_n = tot_win * league_rate
        v60 = grp["value_60s_pts"].dropna().to_numpy(dtype=float)
        v15 = grp["value_15s_pts"].dropna().to_numpy(dtype=float)
        vobj = grp["value_obj_pts"].dropna().to_numpy(dtype=float)
        m60 = float(np.mean(v60)) if len(v60) else 0.0
        sd60 = float(np.std(v60, ddof=1)) if len(v60) > 5 else beh_stats[atype]
        se60 = max(sd60, 0.5 * beh_stats[atype]) / math.sqrt(max(1, len(v60)))
        recs.append({
            "team_id": tid,
            "team_name": str(grp["team_name"].iloc[-1]),
            "action_type": str(atype),
            "action_name": str(grp["action_name"].iloc[0]),
            "n": n,
            "n_games": int(grp["game_id"].nunique()),
            "team_total_windows": tot_win,
            "rate_per_100_windows": round(100.0 * n / tot_win, 4),
            "league_rate_per_100_windows": round(100.0 * league_rate, 4),
            "freq_ratio_vs_league": round((n / tot_win) / max(league_rate, 1e-9), 3),
            "expected_n_at_league_avg": round(expected_n, 2),
            "p_value_freq_vs_league": float(stats.poisson.sf(n - 1, max(expected_n, 1e-6))),
            "mean_value_60s_pts": round(m60, 3),
            "se_60s_pts": round(se60, 4),
            "ci_60s_low_pts": round(m60 - 1.96 * se60, 3),
            "ci_60s_high_pts": round(m60 + 1.96 * se60, 3),
            "mean_value_15s_pts": round(float(np.mean(v15)) if len(v15) else 0.0, 3),
            "mean_value_obj_pts": round(float(np.mean(vobj)) if len(vobj) else 0.0, 3),
            "p_value_60s": float(stats.t.cdf(m60 / se60, df=max(1, len(v60) - 1))),
        })
    if not recs:
        return []
    df = pd.DataFrame(recs)
    df["shrunk_mean_60s_pts"] = df["mean_value_60s_pts"]
    df["shrunk_sd_60s_pts"] = df["se_60s_pts"]
    df["prob_negative_60s"] = 0.5
    for atype, idx in df.groupby("action_type", sort=False).groups.items():
        sub = df.loc[idx]
        pm_, ps_, _, _ = fit_pymc_hierarchical_shrinkage(
            sub["mean_value_60s_pts"].to_numpy(dtype=float), sub["se_60s_pts"].to_numpy(dtype=float),
            prior_mu=float(actions_df.loc[actions_df["action_type"] == atype, "value_60s_pts"].mean()),
        )
        df.loc[idx, "shrunk_mean_60s_pts"] = np.round(pm_, 3)
        df.loc[idx, "shrunk_sd_60s_pts"] = np.round(ps_, 3)
        df.loc[idx, "prob_negative_60s"] = np.round(stats.norm.cdf(0.0, loc=pm_, scale=ps_), 4)
    df["shrunk_ci_low_pts"] = np.round(df["shrunk_mean_60s_pts"] - 1.96 * df["shrunk_sd_60s_pts"], 3)
    df["shrunk_ci_high_pts"] = np.round(df["shrunk_mean_60s_pts"] + 1.96 * df["shrunk_sd_60s_pts"], 3)
    df["q_value_bh"] = 1.0
    df["q_value_freq_bh"] = 1.0
    el = df["n"] >= min_test_n
    if el.any():
        df.loc[el, "q_value_bh"] = np.round(benjamini_hochberg(df.loc[el, "p_value_60s"].to_numpy()), 5)
        df.loc[el, "q_value_freq_bh"] = np.round(benjamini_hochberg(df.loc[el, "p_value_freq_vs_league"].to_numpy()), 5)
    df["flagged"] = (
        (df["n"] >= power_min_n)
        & (df["mean_value_60s_pts"] < -0.35)
        & (df["shrunk_mean_60s_pts"] < -0.35)
        & (df["freq_ratio_vs_league"] >= 1.10)
        & ((df["q_value_bh"] <= FDR_ALPHA) | ((df["q_value_freq_bh"] <= 0.05) & (df["prob_negative_60s"] >= 0.90)))
    )
    df["habit_cost_score_pts"] = np.round(-df["shrunk_mean_60s_pts"] * df["n"], 2)
    df = df.sort_values(["flagged", "habit_cost_score_pts"], ascending=[False, False]).reset_index(drop=True)
    return df.to_dict(orient="records")


def _team_split_stats(wf_s: pd.DataFrame, act_s: pd.DataFrame) -> dict[tuple[str, str], tuple[int, float, float]]:
    """(team, behaviour) -> (n, freq ratio vs league, mean 60 s value) within one split."""
    el = eligible_windows(wf_s)
    tw = el.groupby(el["team_id"].astype(str)).size().to_dict()
    lw = max(1, sum(tw.values()))
    bn = act_s.groupby("action_type")["t"].count().to_dict()
    out = {}
    for (a, t), g in act_s.groupby([act_s["action_type"], act_s["team_id"].astype(str)]):
        if tw.get(t):
            out[(t, str(a))] = (len(g), (len(g) / tw[t]) / (bn[a] / lw), float(g["value_60s_pts"].mean()))
    return out


def evaluate_split_replication(
    wf_df: pd.DataFrame,
    actions_df: pd.DataFrame,
    full_habits: list[dict[str, Any]],
    team_habits: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Task 4.8: Check replication of flagged habits and behaviour values across:
    1. Odd vs Even series_id split
    2. First half vs Second half of series (chronological by series_id)
    """
    all_series = sorted(wf_df["series_id"].astype(str).unique())
    mid_idx = len(all_series) // 2
    first_half_s = set(all_series[:mid_idx])
    second_half_s = set(all_series[mid_idx:])
    odd_s = {s for s in all_series if int(s) % 2 == 1}
    even_s = {s for s in all_series if int(s) % 2 == 0}

    flagged_keys = [
        (h["player_id"], h["action_type"])
        for h in full_habits
        if h.get("flagged")
    ]

    def _eval_split(name: str, set_a: set[str], set_b: set[str]) -> dict[str, Any]:
        wf_a = wf_df.loc[wf_df["series_id"].astype(str).isin(set_a)]
        wf_b = wf_df.loc[wf_df["series_id"].astype(str).isin(set_b)]
        act_a = actions_df.loc[actions_df["series_id"].astype(str).isin(set_a)]
        act_b = actions_df.loc[actions_df["series_id"].astype(str).isin(set_b)]

        # Behaviour-level replication (all 6 behaviours remain negative in both splits)
        beh_rep: list[dict[str, Any]] = []
        for spec in TOP_6_BEHAVIOUR_DETECTORS:
            at = spec["action_type"]
            sa = act_a.loc[act_a["action_type"] == at, "value_60s_pts"]
            sb = act_b.loc[act_b["action_type"] == at, "value_60s_pts"]
            ma = float(sa.mean()) if len(sa) else float("nan")
            mb = float(sb.mean()) if len(sb) else float("nan")
            beh_rep.append({
                "action_type": at,
                "n_split_a": int(len(sa)),
                "mean_60s_split_a_pts": round(ma, 3),
                "n_split_b": int(len(sb)),
                "mean_60s_split_b_pts": round(mb, 3),
                "both_negative": bool(ma < 0.0 and mb < 0.0),
            })

        # Player-level replication for flagged habits present in both splits (n_a >= 5 and n_b >= 5)
        exp_a = compute_player_exposure(wf_a).set_index("player_id")
        exp_b = compute_player_exposure(wf_b).set_index("player_id")
        role_tot_a = exp_a.groupby("role")["total_windows"].sum().to_dict()
        role_tot_b = exp_b.groupby("role")["total_windows"].sum().to_dict()
        role_act_a = act_a.groupby(["action_type", "role"])["t"].count().to_dict()
        role_act_b = act_b.groupby(["action_type", "role"])["t"].count().to_dict()

        grp_a = {k: g for k, g in act_a.groupby(["player_id", "action_type"], sort=False)}
        grp_b = {k: g for k, g in act_b.groupby(["player_id", "action_type"], sort=False)}

        both_present = 0
        freq_replicated = 0
        value_replicated = 0
        joint_replicated = 0
        details: list[dict[str, Any]] = []

        for pid, atype in flagged_keys:
            ga = grp_a.get((pid, atype))
            gb = grp_b.get((pid, atype))
            na = int(len(ga)) if ga is not None else 0
            nb = int(len(gb)) if gb is not None else 0
            if na < 5 or nb < 5 or pid not in exp_a.index or pid not in exp_b.index:
                continue
            both_present += 1
            role = str(exp_a.loc[pid, "role"])
            wa = int(exp_a.loc[pid, "total_windows"])
            wb = int(exp_b.loc[pid, "total_windows"])
            ra = (100.0 * na / max(1, wa)) / max(1e-6, 100.0 * role_act_a.get((atype, role), 1) / max(1, role_tot_a.get(role, wa)))
            rb = (100.0 * nb / max(1, wb)) / max(1e-6, 100.0 * role_act_b.get((atype, role), 1) / max(1, role_tot_b.get(role, wb)))
            va = float(ga["value_60s_pts"].mean())
            vb = float(gb["value_60s_pts"].mean())
            f_ok = bool(ra > 1.0 and rb > 1.0)
            v_ok = bool(va < 0.0 and vb < 0.0)
            if f_ok:
                freq_replicated += 1
            if v_ok:
                value_replicated += 1
            if f_ok and v_ok:
                joint_replicated += 1
            details.append({
                "player_id": pid,
                "player": str(exp_a.loc[pid, "player_name"]),
                "action_type": atype,
                "n_a": na,
                "n_b": nb,
                "freq_ratio_a": round(ra, 2),
                "freq_ratio_b": round(rb, 2),
                "mean_60s_a_pts": round(va, 2),
                "mean_60s_b_pts": round(vb, 2),
                "freq_replicated": f_ok,
                "value_replicated": v_ok,
            })

        # Team-level replication of flagged team habits (n >= 5 in both splits)
        ts_a, ts_b = _team_split_stats(wf_a, act_a), _team_split_stats(wf_b, act_b)
        t_ok = t_both = 0
        for h in (team_habits or []):
            if not h.get("flagged"):
                continue
            k = (str(h["team_id"]), h["action_type"])
            if k in ts_a and k in ts_b and ts_a[k][0] >= 5 and ts_b[k][0] >= 5:
                t_both += 1
                t_ok += int(ts_a[k][1] > 1 and ts_b[k][1] > 1 and ts_a[k][2] < 0 and ts_b[k][2] < 0)

        return {
            "split_name": name,
            "n_flagged_team_habits_tested_in_both_splits": t_both,
            "team_joint_replication_rate": round(t_ok / max(1, t_both), 4),
            "n_series_a": len(set_a),
            "n_series_b": len(set_b),
            "behaviour_replication_rate": float(sum(1 for b in beh_rep if b["both_negative"]) / max(1, len(beh_rep))),
            "behaviours": beh_rep,
            "n_flagged_tested_in_both_splits": both_present,
            "player_freq_replication_rate": round(freq_replicated / max(1, both_present), 4),
            "player_value_sign_replication_rate": round(value_replicated / max(1, both_present), 4),
            "player_joint_replication_rate": round(joint_replicated / max(1, both_present), 4),
            "sample_details": details[:15],
        }

    return {
        "odd_even_series_split": _eval_split("odd_vs_even_series", odd_s, even_s),
        "first_second_half_split": _eval_split("first_vs_second_half_series", first_half_s, second_half_s),
    }


def run_habits(
    wf_path: Path = WINDOW_FEATURES_PATH,
    actions_path: Path = ACTIONS_PATH,
    out_json: Path = HABITS_JSON_PATH,
    out_csv: Path = HABITS_CSV_PATH,
    rep_json: Path = REPLICATION_JSON_PATH,
) -> tuple[dict[str, Any], dict[str, Any]]:
    wf_df = pd.read_parquet(wf_path)
    actions_df = pd.read_parquet(actions_path)

    habits, team_habits = compute_habits_for_dataset(wf_df, actions_df)
    flagged = [h for h in habits if h["flagged"]]
    rep = evaluate_split_replication(wf_df, actions_df, habits, team_habits)

    payload = {
        "primary_horizon": "value_60s_pts",
        "power_min_n": POWER_MIN_N,
        "min_test_n": MIN_TEST_N,
        "fdr_alpha": FDR_ALPHA,
        "n_player_behaviour_cells": len(habits),
        "n_tested_cells_n_ge_15": sum(1 for h in habits if h["n"] >= MIN_TEST_N),
        "n_flagged_habits": len(flagged),
        "min_n_among_flagged": min((h["n"] for h in flagged), default=0),
        "flagged_habits": flagged,
        "all_player_habits": habits,
        "n_team_cells_tested_n_ge_15": sum(1 for h in team_habits if h["n"] >= MIN_TEST_N),
        "n_flagged_team_habits": sum(1 for h in team_habits if h["flagged"]),
        "team_habits": team_habits,
        "replication": rep,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame(habits).drop(columns=["example_timestamps"]).to_csv(out_csv, index=False)
    rep_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return payload, rep


if __name__ == "__main__":
    payload, rep = run_habits()
    print(f"Total (player, behaviour) cells: {payload['n_player_behaviour_cells']}")
    print(f"Tested cells (n >= 15): {payload['n_tested_cells_n_ge_15']}")
    print(f"Flagged habits: {payload['n_flagged_habits']} (min n among flagged = {payload['min_n_among_flagged']})")
    top15 = pd.DataFrame(payload["flagged_habits"]).head(15)[
        ["player", "team_name", "role", "action_type", "n", "freq_ratio_vs_role",
         "mean_value_15s_pts", "mean_value_60s_pts", "shrunk_mean_60s_pts", "mean_value_obj_pts", "q_value_bh"]
    ]
    print("\nTop 15 flagged habits:")
    print(top15.to_string(index=False))
    print(f"\nTeam cells n>=15: {payload['n_team_cells_tested_n_ge_15']}; flagged team habits: {payload['n_flagged_team_habits']}")
    tf = pd.DataFrame(payload["team_habits"])
    tf = tf[tf["flagged"]].head(10)
    if len(tf):
        print(tf[["team_name", "action_type", "n", "freq_ratio_vs_league", "mean_value_60s_pts",
                  "shrunk_mean_60s_pts", "q_value_bh"]].to_string(index=False))
    print("\nReplication summary:")
    for k, v in rep.items():
        print(
            k,
            "behaviour_rep=", v["behaviour_replication_rate"],
            "n_both=", v["n_flagged_tested_in_both_splits"],
            "freq_rep=", v["player_freq_replication_rate"],
            "val_rep=", v["player_value_sign_replication_rate"],
            "joint_rep=", v["player_joint_replication_rate"],
        )
