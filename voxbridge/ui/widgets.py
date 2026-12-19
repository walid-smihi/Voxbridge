"""Petits composants réutilisés par les fenêtres."""

from __future__ import annotations

import math
from collections import deque
from typing import ClassVar

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from . import icons, theme


def _mix(start: QColor, end: QColor, t: float) -> QColor:
    return QColor(
        round(start.red() + (end.red() - start.red()) * t),
        round(start.green() + (end.green() - start.green()) * t),
        round(start.blue() + (end.blue() - start.blue()) * t),
    )


class Waveform(QWidget):
    """Onde sonore en direct, du cyan de l'anglais à l'ambre du français.

    En arche, le son le plus récent est au centre et s'étale vers les bords,
    comme les piles d'un pont. Sans son, l'arche reste dessinée en sourdine.
    """

    def __init__(self, bars: int = 28, arch: bool = False, height: int = 28, bar: float = 3.0) -> None:
        super().__init__()
        self.setFixedHeight(height)
        self.setMinimumWidth(round(bars * bar * 2))
        self.setAccessibleName("Niveau sonore")
        self._arch = arch
        self._bar = bar
        self._levels: deque[float] = deque([0.0] * bars, maxlen=bars)
        self._progress: float | None = None

    def set_progress(self, fraction: float | None) -> None:
        """Arche statique qui se colore de gauche à droite, comme un pont qu'on termine."""
        self._progress = fraction
        self.update()

    def set_level(self, peak: float) -> None:
        # Échelle en décibels, de -50 dB à 0 dB.
        self._levels.append(max(0.0, 1.0 + 20 * math.log10(max(peak, 1e-5)) / 50))
        self.update()

    def clear(self) -> None:
        self._levels.extend([0.0] * self._levels.maxlen)
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        count = self._levels.maxlen
        step = self.width() / count
        width = min(self._bar, step * 0.6)
        start, end, quiet = QColor(theme.ENGLISH), QColor(theme.FRENCH), QColor(theme.LINE)
        levels = list(self._levels)
        for i in range(count):
            t = i / max(1, count - 1)
            if self._arch:
                envelope = 0.18 + 0.82 * math.sin(math.pi * (i + 0.5) / count)
                level = levels[-1 - round(abs(i - (count - 1) / 2))]
                if self._progress is not None:
                    level = 1.0 if (i + 1) / count <= self._progress else 0.0
                height = self.height() * envelope * (0.32 + 0.68 * min(1.0, level))
                top = self.height() - height
            else:
                level = levels[i]
                height = 3 + (self.height() - 3) * min(1.0, level)
                top = (self.height() - height) / 2
            color = _mix(start, end, t)
            if level <= 0.04:
                # Au repos : l'arche garde ses couleurs, en sourdine. La barre du bas s'efface.
                color = QColor(color) if self._arch else QColor(quiet)
                color.setAlpha(70 if self._arch else 255)
            painter.setBrush(color)
            x = i * step + (step - width) / 2
            painter.drawRoundedRect(QRectF(x, top, width, height), width / 2, width / 2)


def LevelMeter() -> Waveform:  # petit indicateur du mode réduit
    return Waveform(bars=14, height=22, bar=3)


class ElidedLabel(QLabel):
    """Texte d'une ligne, raccourci par « … » si la place manque."""

    def __init__(self, text: str = "", color: str = theme.MUTED) -> None:
        super().__init__(text)
        self._color = color
        self.setMinimumWidth(60)

    def setText(self, text: str) -> None:
        super().setText(text)
        self.setToolTip(text)

    def set_color(self, color: str) -> None:
        self._color = color
        self.update()

    def minimumSizeHint(self) -> QSize:
        return QSize(60, super().minimumSizeHint().height())

    def paintEvent(self, _event) -> None:
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self.width())
        painter = QPainter(self)
        painter.setPen(QColor(self._color))
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignVCenter, text)


class Dot(QLabel):
    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(8, 8)
        self._color = theme.MUTED

    def set_color(self, color: str) -> None:
        self._color = color
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(self._color))
        painter.drawEllipse(self.rect())


class StatusPill(QFrame):
    """État de l'écoute : point coloré et texte."""

    COLORS: ClassVar[dict[str, str]] = {
        "idle": theme.MUTED,
        "busy": theme.MUTED,
        "live": theme.AMBER,
        "error": theme.RED,
    }

    def __init__(self) -> None:
        super().__init__(objectName="pill")
        self.setFixedHeight(30)
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 0, 14, 0)
        row.setSpacing(8)
        self._dot = Dot()
        self._text = ElidedLabel()
        row.addWidget(self._dot)
        row.addWidget(self._text, 1)

    def sizeHint(self) -> QSize:
        width = self._text.fontMetrics().horizontalAdvance(self._text.text()) + 12 + 14 + 8 + 8 + 4
        return QSize(width, 30)

    def set(self, state: str, text: str) -> None:
        self._dot.set_color(self.COLORS[state])
        self._text.set_color(theme.PAPER if state == "live" else self.COLORS[state])
        self._text.setText(text)
        self.updateGeometry()

    def text(self) -> str:
        return self._text.text()


class Switch(QAbstractButton):
    """Interrupteur marche/arrêt."""

    def __init__(self, checked: bool = False, name: str = "") -> None:
        super().__init__()
        self.setCheckable(True)
        self.setChecked(checked)
        self.setAccessibleName(name)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFixedSize(42, 24)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        on = self.isChecked()
        track = QColor(theme.AMBER if on else theme.LINE)
        knob = QColor(theme.INK if on else theme.PAPER)
        if not self.isEnabled():
            track.setAlpha(80)
            knob.setAlpha(120)
        painter.setPen(QPen(QColor(theme.PAPER), 1.5) if self.hasFocus() else Qt.PenStyle.NoPen)
        painter.setBrush(track)
        painter.drawRoundedRect(QRectF(0.75, 0.75, 40.5, 22.5), 11.25, 11.25)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(knob)
        painter.drawEllipse(QRectF(21 if on else 4, 4, 16, 16))


class Segmented(QFrame):
    """Choix exclusif entre quelques options, façon onglets."""

    changed = Signal(int)

    def __init__(self, labels: list[tuple[str, str]], current: int) -> None:
        super().__init__(objectName="segment")
        row = QHBoxLayout(self)
        row.setContentsMargins(3, 3, 3, 3)
        row.setSpacing(2)
        self.group = QButtonGroup(self)
        for index, (label, tip) in enumerate(labels):
            button = QPushButton(label, checkable=True, toolTip=tip)
            # Jamais plus étroit que son texte : c'est le reste de la barre qui cède.
            button.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
            self.group.addButton(button, index)
            row.addWidget(button)
        self.group.button(current).setChecked(True)
        self.group.idClicked.connect(self.changed)

    def current(self) -> int:
        return self.group.checkedId()

    def set_current(self, index: int) -> None:
        self.group.button(index).setChecked(True)


def icon_button(name: str, tip: str, checkable: bool = False) -> QPushButton:
    button = QPushButton(objectName="icon", toolTip=tip, checkable=checkable)
    button.setAccessibleName(tip)
    button.setIcon(icons.icon(name, theme.MUTED, theme.AMBER if checkable else None))
    button.setIconSize(QSize(20, 20))
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    return button
