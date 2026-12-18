"""Emplacements des fichiers."""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "VoxBridge"


def data_dir() -> Path:
    """Dossier des modèles, des réglages et du journal (surchargeable par VOXBRIDGE_HOME)."""
    override = os.environ.get("VOXBRIDGE_HOME")
    if override:
        base = Path(override)
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / APP_NAME
    else:
        base = Path.home() / ".local" / "share" / "voxbridge"
    base.mkdir(parents=True, exist_ok=True)
    return base


def speech_dir() -> Path:
    return data_dir() / "nemotron-en"


def translation_dir() -> Path:
    return data_dir() / "translate-en_fr"


def asset(name: str) -> Path:
    return Path(__file__).parent / "assets" / name


def log_file() -> Path:
    return data_dir() / "voxbridge.log"
