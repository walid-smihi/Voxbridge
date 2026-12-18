"""Petits composants : niveau sonore et sous-titres flottants."""

from __future__ import annotations

import math

from PySide6.QtCore import QPoint, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from . import theme


class LevelMeter(QWidget):
    """Montre si du son arrive, première chose à vérifier quand rien ne s'affiche."""

    BARS = 9

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(64, 26)
        self.setAccessibleName("Niveau sonore")
        self._level = 0.0

    def set_level(self, peak: float) -> None:
        # Échelle en décibels, de -50 dB à 0 dB, avec une descente progressive.
        level = max(0.0, 1.0 + 20 * math.log10(max(peak, 1e-5)) / 50)
        self._level = max(level, self._level * 0.8)
        self.update()

    def clear(self) -> None:
        self._level = 0.0
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(theme.AMBER if self._level > 0.05 else theme.LINE))
        step = self.width() / self.BARS
        for i in range(self.BARS):
            arch = math.sin(math.pi * (i + 1) / (self.BARS + 1))
            height = 4 + (self.height() - 4) * arch * min(1.0, self._level)
            painter.drawRoundedRect(QRectF(i * step, (self.height() - height) / 2, 4, height), 2, 2)


class ElidedLabel(QLabel):
    """Texte d'une ligne, raccourci par « … » si la place manque."""

    def __init__(self, text: str) -> None:
        super().__init__(text, objectName="muted")
        self.setMinimumWidth(80)

    def setText(self, text: str) -> None:
        super().setText(text)
        self.setToolTip(text)

    def minimumSizeHint(self) -> QSize:
        return QSize(80, super().minimumSizeHint().height())

    def paintEvent(self, _event) -> None:
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self.width())
        painter = QPainter(self)
        painter.setPen(QColor(theme.MUTED))
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignVCenter, text)


class Overlay(QWidget):
    """Sous-titres par-dessus les autres fenêtres. Se déplace à la souris, molette pour la taille."""

    font_size_changed = Signal(int)
    closed = Signal()

    def __init__(self, font_size: int) -> None:
        flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool
        super().__init__(None, flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setWindowTitle("VoxBridge, sous-titres")
        self.setToolTip("Glisser pour déplacer, molette pour la taille, double-clic pour fermer")
        self._font_size = font_size
        self._drag: QPoint | None = None

        self._previous, self._current = QLabel(), QLabel()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 16, 26, 18)
        layout.setSpacing(6)
        for label in (self._previous, self._current):
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            layout.addWidget(label)
        self._apply_font()
        self.set_text("", "")

    def place(self) -> None:
        screen = QGuiApplication.primaryScreen().availableGeometry()
        width = min(1000, int(screen.width() * 0.7))
        self.setFixedWidth(width)
        self._fit(bottom=screen.bottom() - 60)
        self.move(screen.center().x() - width // 2, self.y())

    def set_text(self, previous: str, current: str) -> None:
        self._previous.setText(previous)
        self._previous.setVisible(bool(previous))
        self._current.setText(current or ("" if previous else "En attente de parole"))
        self._current.setVisible(bool(self._current.text()))
        self._fit(bottom=self.geometry().bottom())

    def _fit(self, bottom: int) -> None:
        """Grandit vers le haut : la dernière ligne reste à la même place."""
        height = max(self.layout().heightForWidth(self.width()), self.minimumSizeHint().height())
        self.setFixedHeight(height)
        self.move(self.x(), bottom - height + 1)

    def _apply_font(self) -> None:
        size = self._font_size
        self._previous.setStyleSheet(f"font-size: {round(size * 0.75)}px; color: {theme.MUTED};")
        self._current.setStyleSheet(f"font-size: {size}px; font-weight: 600; color: {theme.PAPER};")

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        background = QColor(theme.INK)
        background.setAlpha(225)
        painter.setBrush(background)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(self.rect(), 16, 16)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag = event.globalPosition().toPoint() - self.pos()

    def mouseMoveEvent(self, event) -> None:
        if self._drag is not None:
            self.move(event.globalPosition().toPoint() - self._drag)

    def mouseReleaseEvent(self, _event) -> None:
        self._drag = None

    def mouseDoubleClickEvent(self, _event) -> None:
        self.close()

    def wheelEvent(self, event) -> None:
        step = 2 if event.angleDelta().y() > 0 else -2
        self._font_size = max(16, min(60, self._font_size + step))
        self._apply_font()
        self._fit(bottom=self.geometry().bottom())
        self.font_size_changed.emit(self._font_size)

    def closeEvent(self, event) -> None:
        self.closed.emit()
        super().closeEvent(event)
