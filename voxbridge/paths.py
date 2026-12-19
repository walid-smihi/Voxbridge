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


def translation_model() -> Path:
    return data_dir() / "models" / "Hy-MT2-1.8B-Q4_K_M.gguf"


def legacy_translation_dir() -> Path:
    """Pack Argos de la version 1, supprimé une fois le nouveau modèle installé."""
    return data_dir() / "translate-en_fr"


def engine_dir() -> Path:
    """Serveurs llama.cpp livrés avec l'exécutable (sous-dossiers vulkan et cpu)."""
    override = os.environ.get("VOXBRIDGE_ENGINE")
    if override:
        return Path(override)
    bundled = getattr(sys, "_MEIPASS", None)
    return Path(bundled) / "engine" if bundled else Path(__file__).parent.parent / "packaging" / "engine"


def asset(name: str) -> Path:
    return Path(__file__).parent / "assets" / name


def log_file() -> Path:
    return data_dir() / "voxbridge.log"
