"""Icônes dessinées en SVG, à la couleur demandée."""

from __future__ import annotations

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

_SHAPES = {
    "play": '<path d="M8 5.5v13l11-6.5z" fill="{c}" stroke="none"/>',
    "stop": '<rect x="6.5" y="6.5" width="11" height="11" rx="2.5" fill="{c}" stroke="none"/>',
    "settings": '<path d="M4 7h9M18 7h2M4 17h3M12 17h8"/><circle cx="15.5" cy="7" r="2.5"/>'
    '<circle cx="9.5" cy="17" r="2.5"/>',
    "compact": '<rect x="3" y="4.5" width="18" height="15" rx="2.5"/>'
    '<rect x="11.5" y="12" width="7" height="5" rx="1" '
    'fill="{c}" stroke="none"/>',
    "expand": '<path d="M14 4h6v6M10 20H4v-6M20 4l-6.5 6.5M4 20l6.5-6.5"/>',
    "pin": '<path d="M9 3.5h6M10 3.5l-.5 6-3 3.5h11l-3-3.5-.5-6M12 13v7.5"/>',
    "transparent": '<circle cx="12" cy="12" r="8"/>'
    '<path d="M12 4a8 8 0 0 1 0 16z" fill="{c}" stroke="none"/>',
    "trash": '<path d="M4.5 7h15M9.5 7V4.5h5V7M6.5 7l1 12.5h9l1-12.5M10 11v5M14 11v5"/>',
    "save": '<path d="M12 4v11M7.5 10.5 12 15l4.5-4.5M5 19.5h14"/>',
    "folder": '<path d="M3.5 7.5a2 2 0 0 1 2-2h3.5l2 2h7.5a2 2 0 0 1 2 2V17'
    'a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2z"/>',
}


def pixmap(name: str, color: str, size: int = 20) -> QPixmap:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        f"{_SHAPES[name].format(c=color)}</svg>"
    )
    ratio = 3  # net sur les écrans à haute densité
    image = QPixmap(size * ratio, size * ratio)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    QSvgRenderer(QByteArray(svg.encode())).render(painter)
    painter.end()
    image.setDevicePixelRatio(ratio)
    return image


def icon(name: str, color: str, checked_color: str | None = None) -> QIcon:
    result = QIcon(pixmap(name, color))
    if checked_color:
        result.addPixmap(pixmap(name, checked_color), QIcon.Mode.Normal, QIcon.State.On)
    return result
