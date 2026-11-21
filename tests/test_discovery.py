import json
import pandas as pd
import pytest

from collections import Counter

from src.discovery import (
    DISCOVERY_REPORT_PATH,
    METRICS_JSON_PATH,
    PATTERN_WINDOWS_PATH,
    PATTERNS_JSON_PATH,
    ROOT_DISCOVERY_REPORT_PATH,
    SHAP_CSV_PATH,
    SHAP_PLOT_PATH,
    build_matched_dataset,
    evaluate_candidate_patterns,
    prepare_eligible_windows,
    run_all,
    train_discovery_classifier,
)
from src.window_features import WINDOW_FEATURES_PATH

SMALL_SERIES = ["2754338", "2754505"]

pytestmark = pytest.mark.skipif(
    not WINDOW_FEATURES_PATH.exists(),
    reason="window_features.parquet missing",
)


def test_small_series_discovery():
    wf = pd.read_parquet(WINDOW_FEATURES_PATH)
    sub = wf[wf["series_id"].astype(str).isin(SMALL_SERIES)].reset_index(drop=True)
    elig = prepare_eligible_windows(sub)
    matched = build_matched_dataset(elig, max_cases=2000)
    assert len(matched) > 100
    assert set(matched["label"].unique()) == {0, 1}
    # 1:1 matching check
    assert (matched["label"] == 1).sum() == (matched["label"] == 0).sum()

    metrics_dict, shap_df, _, _ = train_discovery_classifier(matched, n_splits=2, shap_sample_size=500)
    assert 0.5 < metrics_dict["oof_roc_auc"] <= 1.0
    assert len(shap_df) >= 30

    patterns = evaluate_candidate_patterns(elig)
    assert len(patterns) >= 10
    for p in patterns:
        assert len(p["examples"]) >= 1
        assert p["examples"][0]["replay_link"].startswith("?game_id=")


def test_full_discovery_artifacts():
    if not DISCOVERY_REPORT_PATH.exists():
        run_all()
    for p in (
        DISCOVERY_REPORT_PATH,
        ROOT_DISCOVERY_REPORT_PATH,
        PATTERNS_JSON_PATH,
        PATTERN_WINDOWS_PATH,
        SHAP_CSV_PATH,
        SHAP_PLOT_PATH,
        METRICS_JSON_PATH,
    ):
        assert p.exists(), p

    patterns = json.loads(PATTERNS_JSON_PATH.read_text(encoding="utf-8"))
    assert len(patterns) >= 10
    game_pattern_counts: Counter[str] = Counter()
    for pat in patterns:
        assert pat["n_windows"] > 0
        for k in (
            "mean_value_15s_pts",
            "mean_value_60s_pts",
            "mean_value_obj_pts",
            "old_mean_value_15s_pts",
            "old_mean_value_60s_pts",
            "old_mean_value_obj_pts",
        ):
            assert k in pat, k
        assert len(pat["examples"]) == 3
        pat_games = {ex["game_id"] for ex in pat["examples"]}
        assert len(pat_games) == 3, f"{pat['pattern_id']} examples not from 3 different games: {pat_games}"
        for g in pat_games:
            game_pattern_counts[g] += 1
        for ex in pat["examples"]:
            assert ex["replay_link"].startswith("?game_id=")
    assert max(game_pattern_counts.values()) <= 2, f"Game used in >2 patterns: {game_pattern_counts.most_common(5)}"
    report = DISCOVERY_REPORT_PATH.read_text(encoding="utf-8")
    assert report.count("?game_id=") >= 30
    assert "P05_sidelane_overextension_outnumbered" in report
    assert "P08_high_team_spread_near_baron_late" in report
