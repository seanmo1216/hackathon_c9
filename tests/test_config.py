from pathlib import Path
import pytest
from src.config import ARTIFACTS_DIR, DATA_DIR, PROJECT_ROOT, get_data_dir


def test_config_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STL_DATA_DIR", raising=False)
    assert DATA_DIR == Path("data/stl-hackathon-2026-grid-starter")
    assert get_data_dir() == Path("data/stl-hackathon-2026-grid-starter")
    assert ARTIFACTS_DIR == PROJECT_ROOT / "artifacts"


def test_get_data_dir_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    custom_path = "custom/data/path"
    monkeypatch.setenv("STL_DATA_DIR", custom_path)
    assert get_data_dir() == Path(custom_path)
