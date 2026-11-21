from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from app.replay import deep_link_url, to_replay_path
from src.config import ARTIFACTS_DIR

ROOT = Path(__file__).resolve().parents[1]


def test_deep_link_url_format():
    u = urlsplit(deep_link_url("g-1", 840, "2754338"))
    assert u.path == "/replay"
    assert parse_qs(u.query) == {"game_id": ["g-1"], "t": ["840"], "series_id": ["2754338"]}
    assert to_replay_path("?game_id=g&t=1") == "/replay?game_id=g&t=1"
    assert to_replay_path("/replay?x=1") == "/replay?x=1"


def test_main_smoke():
    if not (ARTIFACTS_DIR / "habits.json").exists() or not (ARTIFACTS_DIR / "actions.parquet").exists():
        pytest.skip("artifacts missing")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "main.py"), default_timeout=120).run()
    assert not at.exception
    assert at.session_state["_multipage"]
