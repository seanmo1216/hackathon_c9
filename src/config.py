import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def get_data_dir() -> Path:
    return Path(os.environ.get("STL_DATA_DIR", "data/stl-hackathon-2026-grid-starter"))


DATA_DIR = get_data_dir()
