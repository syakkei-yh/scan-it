"""Cross-platform application data, project storage, and model cache paths for Scan It!."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def get_app_data_dir() -> Path:
    """Return the OS-appropriate per-user data directory.

    Preserves the existing macOS Application Support path so current local projects
    and cached models remain immediately accessible.
    """
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "BookPDFStudio"
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
        return base / "ScanIt"
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data) if xdg_data else (Path.home() / ".local" / "share")
    return base / "scan-it"


APP_DATA_DIR = get_app_data_dir()
DEFAULT_PROJECTS_ROOT = APP_DATA_DIR / "projects"
DEFAULT_MODELS_ROOT = APP_DATA_DIR / "models"
DEFAULT_COREML_CACHE_DIR = APP_DATA_DIR / "coreml_cache"
