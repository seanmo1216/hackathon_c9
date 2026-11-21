from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT
from src.fight_context import fight_context_mask
from src.label_agreement import (
    OVERLAP_SIZE,
    POOL_SIZE,
    UNIQUE_BATCH_PER_LABELLER,
    VALID_WINDOW_LABELS,
    build_or_load_window_pool,
    compute_label_agreement,
    fleiss_kappa,
    get_or_assign_labeller_queue,
    labels_csv_path,
    load_labeller_labels,
    load_labeller_rule_reviews,
    rule_review_csv_path,
    save_rule_review,
    save_window_label,
)


def test_window_pool_300_stratification_and_hidden_source(tmp_path: Path):
    pool = build_or_load_window_pool(force_rebuild=True)
    assert len(pool) == POOL_SIZE
    assert int(pool["is_overlap"].sum()) == OVERLAP_SIZE
    assert int((~pool["is_overlap"]).sum()) == POOL_SIZE - OVERLAP_SIZE
    assert "team_name" in pool.columns
    assert not fight_context_mask(pool).any()  # no fight-context window in any stratum

    counts = pool["hidden_source"].value_counts().to_dict()
    assert counts == {"flagged_pattern": 100, "big_wp_swing": 100, "random": 100}
    # Mixed roles and teams
    assert pool["role"].nunique() == 5
    assert pool["team_name"].nunique() >= 10

    # Also verify fallback when actions_path does not exist and window_features lacks team_name
    wf_sample = pd.read_parquet("artifacts/window_features.parquet").iloc[:4000].copy()
    if "team_name" in wf_sample.columns:
        wf_sample = wf_sample.drop(columns=["team_name"])
    wf_no_team = tmp_path / "wf_no_team.parquet"
    wf_sample.to_parquet(wf_no_team, index=False)
    pool_fallback = build_or_load_window_pool(
        review_dir=tmp_path / "rev_fallback",
        wf_path=wf_no_team,
        actions_path=tmp_path / "missing_actions.parquet",
        force_rebuild=True,
    )
    assert "team_name" in pool_fallback.columns
    assert 0 < len(pool_fallback) <= POOL_SIZE


def test_two_fake_labellers_concurrent_sessions_and_agreement(tmp_path: Path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    # Copy pool files into isolated tmp_path so production review dir stays clean
    prod_pool = build_or_load_window_pool()
    prod_pool.to_parquet(tmp_path / "window_pool_300_v2.parquet", index=False)
    monkeypatch.setenv("STL_REVIEW_DIR", str(tmp_path))

    # Open two simultaneous browser/AppTest sessions for two fake labellers
    at1 = AppTest.from_file(PROJECT_ROOT / "app" / "labelling.py", default_timeout=60).run()
    at2 = AppTest.from_file(PROJECT_ROOT / "app" / "labelling.py", default_timeout=60).run()
    assert not at1.exception
    assert not at2.exception

    # Both see the Network URL banner at startup
    assert any("Streamlit Network URL:" in i.value for i in at1.info)
    assert any("Streamlit Network URL:" in i.value for i in at2.info)

    # Labeller 1 logs in with name only (no rank dropdown)
    at1.text_input(key="labeller_name_box").set_value("FakeChallenger1")
    at1.button(key="start_queue_btn").click().run()
    assert not at1.exception

    # Labeller 2 logs in simultaneously with name only
    at2.text_input(key="labeller_name_box").set_value("FakeDiamond2")
    at2.button(key="start_queue_btn").click().run()
    assert not at2.exception

    q1 = get_or_assign_labeller_queue("FakeChallenger1", review_dir=tmp_path)
    q2 = get_or_assign_labeller_queue("FakeDiamond2", review_dir=tmp_path)
    assert len(q1) == OVERLAP_SIZE + UNIQUE_BATCH_PER_LABELLER
    assert len(q2) == OVERLAP_SIZE + UNIQUE_BATCH_PER_LABELLER

    # Verify 60 overlap windows are shared and 60 unique windows have 0 overlap between the two labellers
    ov1 = {w["window_id"] for w in q1 if w["is_overlap"]}
    ov2 = {w["window_id"] for w in q2 if w["is_overlap"]}
    un1 = {w["window_id"] for w in q1 if not w["is_overlap"]}
    un2 = {w["window_id"] for w in q2 if not w["is_overlap"]}
    assert ov1 == ov2 and len(ov1) == 60
    assert len(un1) == 60 and len(un2) == 60
    assert un1.isdisjoint(un2)
    # Each labeller's queue is shuffled in a different order
    assert [w["window_id"] for w in q1] != [w["window_id"] for w in q2]

    # Interleave clicks across the two sessions simultaneously
    w1_0 = q1[0]["window_id"]
    w2_0 = q2[0]["window_id"]
    at1.text_input(key=f"note_FakeChallenger1_{w1_0}").set_value("overextended sidelane")
    at1.button(key=f"btn_mistake_{w1_0}").click().run()
    assert not at1.exception

    at2.text_input(key=f"note_FakeDiamond2_{w2_0}").set_value("acceptable trade")
    at2.button(key=f"btn_fine_{w2_0}").click().run()
    assert not at2.exception

    w1_1 = q1[1]["window_id"]
    w2_1 = q2[1]["window_id"]
    at1.button(key=f"btn_good_{w1_1}").click().run()
    at2.button(key=f"btn_mistake_{w2_1}").click().run()
    assert not at1.exception and not at2.exception

    # Also click a rule review verdict in each session
    at1.button(key="rule_real_P05_sidelane_overextension_outnumbered").click().run()
    at2.button(key="rule_change_P05_sidelane_overextension_outnumbered").click().run()
    assert not at1.exception and not at2.exception

    # Verify files are completely separate, no mixed-up or lost labels, and store labeller name
    df1 = load_labeller_labels("FakeChallenger1", review_dir=tmp_path)
    df2 = load_labeller_labels("FakeDiamond2", review_dir=tmp_path)
    assert len(df1) == 2 and len(df2) == 2
    assert set(df1["labeller_name"]) == {"FakeChallenger1"}
    assert list(df1["window_id"]) == [w1_0, w1_1]
    assert list(df1["label"]) == ["Mistake", "Good play"]

    assert set(df2["labeller_name"]) == {"FakeDiamond2"}
    assert list(df2["window_id"]) == [w2_0, w2_1]
    assert list(df2["label"]) == ["Fine", "Mistake"]

    rr1 = load_labeller_rule_reviews("FakeChallenger1", review_dir=tmp_path)
    rr2 = load_labeller_rule_reviews("FakeDiamond2", review_dir=tmp_path)
    assert len(rr1) == 1 and rr1.iloc[0]["verdict"] == "Real"
    assert len(rr2) == 1 and rr2.iloc[0]["verdict"] == "Change it"

    # Verify resuming in a brand-new browser session picks up at "2 done / 120 in your queue"
    at1_resume = AppTest.from_file(PROJECT_ROOT / "app" / "labelling.py", default_timeout=60).run()
    at1_resume.text_input(key="labeller_name_box").set_value("FakeChallenger1")
    at1_resume.button(key="start_queue_btn").click().run()
    assert any("2 done / 120 in your queue" in m.value for m in at1_resume.markdown)

    # Label 10 shared overlap windows across both labellers and verify Fleiss' kappa & percentage agreement
    shared_ov = [w for w in q1 if w["is_overlap"]][:10]
    for i, w in enumerate(shared_ov):
        lbl1 = "Mistake" if i < 7 else "Fine"
        lbl2 = "Mistake" if i < 6 else "Fine"  # 9/10 agree -> 90% agreement
        save_window_label("FakeChallenger1", "", w, lbl1, review_dir=tmp_path)
        save_window_label("FakeDiamond2", "", w, lbl2, review_dir=tmp_path)

    ag = compute_label_agreement(review_dir=tmp_path)
    assert ag["n_label_files"] == 2
    assert ag["overall"]["n_labellers"] == 2
    assert ag["overall"]["n_shared_windows"] >= 10
    assert 0.70 <= ag["overall"]["percentage_agreement"] <= 1.0
    assert ag["overall"]["fleiss_kappa"] > 0.40

    # "Not macro (fight)" is excluded from kappa like Skip, but counted per labeller
    nm_windows = [w for w in q1 if w["is_overlap"]][10:12]
    for w in nm_windows:
        save_window_label("FakeChallenger1", "", w, "Not macro (fight)", review_dir=tmp_path)
        save_window_label("FakeDiamond2", "", w, "Fine", review_dir=tmp_path)
    ag2 = compute_label_agreement(review_dir=tmp_path)
    assert ag2["overall"] == ag["overall"]
    nm = ag2["not_macro_fight_by_labeller"]
    assert nm["FakeChallenger1"]["n_not_macro_fight"] == 2 and nm["FakeDiamond2"]["n_not_macro_fight"] == 0
    assert nm["FakeChallenger1"]["share"] == round(2 / nm["FakeChallenger1"]["n_labels"], 4)
    assert "Not macro (fight)" in VALID_WINDOW_LABELS
    assert labels_csv_path("FakeChallenger1", tmp_path).name == "labels_fakechallenger1_v2.csv"

    # Also test switching back and forth between Replay Viewer and Labelling & Rule Review in app/replay.py
    at_replay = AppTest.from_file(PROJECT_ROOT / "app" / "replay.py", default_timeout=60).run()
    assert not at_replay.exception
    at_replay.radio(key="app_page_mode").set_value("Labelling & Rule Review").run()
    assert not at_replay.exception
    at_replay.radio(key="app_page_mode").set_value("Replay Viewer").run()
    assert not at_replay.exception
