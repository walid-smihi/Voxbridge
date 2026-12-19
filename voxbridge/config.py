"""Réglages utilisateur, enregistrés en JSON."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .paths import data_dir


@dataclass
class Config:
    translate: bool = True
    source: str = "loopback"  # loopback (son du PC) | mic
    device_name: str = ""  # le nom est stable, pas l'index PortAudio
    show_original: bool = True
    use_gpu: bool = True
    # Sous-titres flottants (mode réduit)
    overlay_font_size: int = 26
    compact_on_top: bool = True
    compact_transparent: bool = False
    compact_opacity: int = 45  # opacité du fond en mode transparent, en %
    compact_geometry: list = field(default_factory=list)  # [centre x, bas, largeur maximale]


LIMITS = {"overlay_font_size": (16, 60), "compact_opacity": (0, 100)}


def _path() -> Path:
    return data_dir() / "config.json"


def load() -> Config:
    """Charge les réglages. Une valeur absente, invalide ou du mauvais type reprend son défaut."""
    cfg = Config()
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return cfg
    if not isinstance(data, dict):
        return cfg
    for item in fields(cfg):
        value = data.get(item.name)
        if type(value) is type(getattr(cfg, item.name)):
            setattr(cfg, item.name, value)
    if cfg.source not in ("loopback", "mic"):
        cfg.source = "loopback"
    for name, (low, high) in LIMITS.items():
        setattr(cfg, name, min(max(getattr(cfg, name), low), high))
    geometry = cfg.compact_geometry
    if len(geometry) != 3 or not all(type(value) is int for value in geometry) or geometry[2] < 300:
        cfg.compact_geometry = []
    return cfg


def save(cfg: Config) -> None:
    _path().write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding="utf-8")
