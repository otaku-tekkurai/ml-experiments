"""Data loading utilities."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def get_data_path(filename: str) -> Path:
    """Get the full path to a data file."""
    return DATA_DIR / filename


def ensure_data_dir() -> Path:
    """Ensure the data directory exists and return its path."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR