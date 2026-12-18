"""Réglages utilisateur, enregistrés en JSON."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .paths import data_dir


@dataclass
class Config:
    translate: bool = True
    source: str = "loopback"  # loopback (son du PC) | mic
    device_name: str = ""  # le nom est stable, pas l'index PortAudio
    show_original: bool = True
    overlay_font_size: int = 26


def _path() -> Path:
    return data_dir() / "config.json"


def load() -> Config:
    """Charge les réglages. Une valeur absente ou du mauvais type reprend son défaut."""
    cfg = Config()
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return cfg
    if not isinstance(data, dict):
        return cfg
    for field in fields(cfg):
        value = data.get(field.name)
        if type(value) is type(getattr(cfg, field.name)):
            setattr(cfg, field.name, value)
    if cfg.source not in ("loopback", "mic"):
        cfg.source = "loopback"
    return cfg


def save(cfg: Config) -> None:
    _path().write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding="utf-8")
