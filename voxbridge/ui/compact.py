"""Mode réduit : les sous-titres et l'essentiel des commandes, par-dessus les autres fenêtres."""

from __future__ import annotations

from PySide6.QtCore import (
    QEasingCurve,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QGraphicsEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..config import Config
from . import icons, theme
from .widgets import ElidedLabel, LevelMeter, Segmented, icon_button

MODES = [
    ("EN", "Anglais seulement"),
    ("FR", "Français seulement"),
    ("EN+FR", "Le français, avec l'anglais en direct au-dessus"),
]


class Outline(QGraphicsEffect):
    """Contour sombre autour du texte : lisible sur une image claire comme sombre."""

    def __init__(self, radius: int) -> None:
        super().__init__()
        self.radius = radius

    def draw(self, painter: QPainter) -> None:
        mode = QGraphicsEffect.PixmapPadMode.PadToEffectiveBoundingRect
        image = self.sourcePixmap(Qt.CoordinateSystem.LogicalCoordinates, QPoint(), mode)
        origin = self.boundingRect().topLeft()
        mask = QPixmap(image.size())
        mask.setDevicePixelRatio(image.devicePixelRatio())
        mask.fill(Qt.GlobalColor.transparent)
        shape = QPainter(mask)
        shape.drawPixmap(0, 0, image)
        shape.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        shape.fillRect(mask.rect(), QColor(0, 0, 0, 235))
        shape.end()
        for dx in range(-self.radius, self.radius + 1):
            for dy in range(-self.radius, self.radius + 1):
                if dx * dx + dy * dy <= self.radius * self.radius + 1:
                    painter.drawPixmap(origin + QPointF(dx, dy), mask)
        painter.drawPixmap(origin, image)

    def boundingRectFor(self, rect: QRectF) -> QRectF:
        return rect.adjusted(-self.radius, -self.radius, self.radius, self.radius)


class _Ghost(QWidget):
    """Image de la phrase qui monte : déplacée et réduite sans être recomposée, elle reste
    lisible tout du long et ses retours à la ligne ne sautent pas."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.pixmap = QPixmap()
        self.opacity = 1.0
        self.hide()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setOpacity(self.opacity)
        painter.drawPixmap(self.rect(), self.pixmap)


class CompactWindow(QWidget):
    """Sous-titres flottants avec les commandes essentielles.

    Le fond épouse le texte, jusqu'à une largeur maximale réglable par les bords.
    Les commandes n'apparaissent qu'au survol, ou à l'arrêt pour pouvoir démarrer. Elles sont
    en bas, et la largeur est figée tant que la souris est dessus : la fenêtre ne grandit
    alors que vers le haut, et les boutons ne bougent pas sous le pointeur.
    Glisser pour déplacer, molette pour la taille du texte.
    """

    toggle_requested = Signal()
    expand_requested = Signal()
    changed = Signal()  # réglage modifié depuis cette fenêtre
    mode_requested = Signal(int)  # 0 anglais, 1 français, 2 les deux

    EDGE = 10
    SHIFT_MS = 420  # durée du passage de la phrase en cours à la ligne du dessus
    MIN_WIDTH = 320
    HIDE_DELAY = 1200
    MARGINS = (18, 8, 18, 10)

    def __init__(self, cfg: Config) -> None:
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setMouseTracking(True)
        self.setWindowTitle("VoxBridge, mode réduit")
        self.cfg = cfg
        self._drag: QPoint | None = None
        self._resize: tuple[str, QRect, int] | None = None
        self._running = False
        self._top_english = False
        self._max_width = 800
        self._center_x = 0
        self._frozen_width: int | None = None  # largeur gardée pendant le survol

        self._start = QPushButton(objectName="primary")
        self._start.setFixedSize(32, 32)
        self._start.setIconSize(QSize(16, 16))
        self._start.setStyleSheet("padding: 0; border-radius: 15px; min-height: 0;")
        self._start.clicked.connect(self.toggle_requested)
        self._meter = LevelMeter()
        self._status = ElidedLabel("Prêt")
        self._transparent = icon_button("transparent", "Mode transparent", checkable=True)
        self._transparent.setChecked(cfg.compact_transparent)
        self._transparent.toggled.connect(self._transparent_toggled)
        self._pin = icon_button("pin", "Toujours au premier plan", checkable=True)
        self._pin.setChecked(cfg.compact_on_top)
        self._pin.toggled.connect(self._pin_toggled)
        self._mode = Segmented(MODES, (2 if cfg.show_original else 1) if cfg.translate else 0)
        self._mode.setProperty("small", True)
        self._mode.changed.connect(self.mode_requested)
        self._expand = icon_button("expand", "Revenir à la fenêtre complète (Ctrl+M)")
        self._expand.clicked.connect(self.expand_requested)

        self._controls = QWidget()
        controls = QHBoxLayout(self._controls)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(8)
        controls.addWidget(self._start)
        controls.addWidget(self._meter)
        controls.addWidget(self._status, 1)
        controls.addWidget(self._mode)
        for button in (self._transparent, self._pin, self._expand):
            controls.addWidget(button)

        self._previous, self._current = QLabel(), QLabel()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(*self.MARGINS)
        layout.setSpacing(4)
        for label in (self._previous, self._current):
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            layout.addWidget(label)
        layout.addWidget(self._controls)

        # Une phrase coupe souvent entre les deux lignes. Quand la phrase en cours devient
        # « la phrase d'avant », elle monte d'un seul mouvement à sa nouvelle place : l'œil qui
        # la lisait la suit sans la chercher. La nouvelle phrase n'apparaît qu'ensuite.
        self._ghost = _Ghost(self)
        self._shift = QVariantAnimation(self, startValue=0.0, endValue=1.0, duration=self.SHIFT_MS)
        self._shift.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._shift.valueChanged.connect(self._shift_step)
        self._shift.finished.connect(self._shift_done)
        self._shift_from = QRect()
        self._shift_to = QRect()

        self._hide_timer = QTimer(self, singleShot=True, interval=self.HIDE_DELAY)
        self._hide_timer.timeout.connect(self._hide_controls)
        self.set_running(False)
        self.set_text("", "")
        self.apply_settings()

    # Réglages

    def apply_settings(self) -> None:
        cfg = self.cfg
        self._pin.blockSignals(True)
        self._pin.setChecked(cfg.compact_on_top)
        self._pin.blockSignals(False)
        self._transparent.blockSignals(True)
        self._transparent.setChecked(cfg.compact_transparent)
        self._transparent.blockSignals(False)
        if bool(self.windowFlags() & Qt.WindowType.WindowStaysOnTopHint) != cfg.compact_on_top:
            visible = self.isVisible()
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, cfg.compact_on_top)
            if visible:
                self.show()  # Qt recrée la fenêtre quand ses drapeaux changent
        self._style_lines()
        # Sur un fond transparent, un contour garde le texte lisible sur une image claire.
        # Les effets sont gardés en attribut : sans référence Python, ils seraient libérés aussitôt.
        self._outlines = [Outline(1), Outline(2)] if cfg.compact_transparent else []
        for label, effect in zip(
            (self._previous, self._current), self._outlines or (None, None), strict=True
        ):
            label.setGraphicsEffect(effect)
        self._controls.setVisible(self._wants_controls())
        self._fit()
        self.update()

    def _colors(self) -> tuple[QColor, QColor]:
        """Couleurs de la petite ligne du dessus et de la grande ligne."""
        # Sur fond transparent, le gris de la ligne précédente disparaît sur une image claire.
        previous = QColor(238, 240, 248, 200) if self.cfg.compact_transparent else QColor(theme.MIST)
        if self._top_english:
            previous = QColor(theme.ENGLISH)
        return previous, QColor(theme.LIGHT)

    @staticmethod
    def _css(color: QColor) -> str:
        return f"rgba({color.red()}, {color.green()}, {color.blue()}, {color.alpha()})"

    def _line_style(self, size: float, weight: int, color: QColor) -> str:
        return (
            f'font-family: "{theme.DISPLAY}"; font-size: {round(size)}px; '
            f"font-weight: {weight}; color: {self._css(color)};"
        )

    def _style_lines(self) -> None:
        size = self.cfg.overlay_font_size
        previous, current = self._colors()
        self._previous.setStyleSheet(self._line_style(size * 0.72, 400, previous))
        self._current.setStyleSheet(self._line_style(size, 600, current))

    def _transparent_toggled(self, on: bool) -> None:
        self.cfg.compact_transparent = on
        self.apply_settings()
        self.changed.emit()

    def _pin_toggled(self, on: bool) -> None:
        self.cfg.compact_on_top = on
        self.apply_settings()
        self.changed.emit()

    # Contenu

    def _wants_controls(self) -> bool:
        return not self._running or self.underMouse() or self._drag is not None or bool(self._resize)

    def set_running(self, running: bool) -> None:
        self._running = running
        if running and not self.underMouse():
            self._hide_timer.start()
        elif not running:
            self._controls.show()
        self._start.setIcon(
            icons.icon("stop" if running else "play", theme.FRENCH if running else theme.NIGHT)
        )
        self._start.setProperty("running", running)
        self._start.style().unpolish(self._start)
        self._start.style().polish(self._start)
        self._start.setToolTip("Arrêter" if running else "Démarrer")
        self._start.setAccessibleName(self._start.toolTip())

    def set_mode(self, index: int) -> None:
        self._mode.set_current(index)

    def set_enabled(self, enabled: bool) -> None:
        self._start.setEnabled(enabled)

    def set_status(self, text: str) -> None:
        self._status.setText(text)

    def set_level(self, peak: float) -> None:
        self._meter.set_level(peak)

    def clear_level(self) -> None:
        self._meter.clear()

    def set_text(self, previous: str, current: str, top_english: bool = False) -> None:
        """`previous` en petit au-dessus, `current` en grand. Avec `top_english`, la petite
        ligne est l'anglais en cours, en cyan, au-dessus de la dernière phrase traduite."""
        if top_english != self._top_english:
            self._top_english = top_english
            self._style_lines()
        shifted = (
            not top_english
            and bool(previous)
            and previous == self._current.text()
            and current != previous
            and self.isVisible()
        )
        if shifted:
            start = QRect(self.mapToGlobal(self._current.pos()), self._current.size())
            image = self._current.grab()  # avec son contour en mode transparent
        self._previous.setText(previous)
        self._previous.setVisible(bool(previous))
        waiting = "En écoute…" if self._running else "Clique sur ▶ pour démarrer"
        self._current.setText(current or ("" if previous else waiting))
        self._current.setVisible(bool(self._current.text()))
        self._fit()
        if shifted:
            self._start_shift(start, image)
        elif self._shift.state() == QVariantAnimation.State.Running and not top_english:
            self._shift.setCurrentTime(self._shift.duration())  # le texte a encore changé : on finit net

    def _start_shift(self, start: QRect, image: QPixmap) -> None:
        self._shift.stop()
        self.layout().activate()  # positions définitives des deux lignes
        self._shift_from = QRect(self.mapFromGlobal(start.topLeft()), start.size())
        # Arrivée : l'image réduite à la taille de la petite ligne, centrée sur elle.
        target = self._previous.geometry()
        scale = min(0.72, target.width() / max(1, start.width()))
        size = QSize(round(start.width() * scale), round(start.height() * scale))
        self._shift_to = QRect(QPoint(0, 0), size)
        self._shift_to.moveCenter(target.center())
        self._ghost.pixmap = image
        self._ghost.show()
        self._ghost.raise_()
        self._previous.setStyleSheet(self._previous.styleSheet() + " color: transparent;")
        self._shift_step(0.0)
        self._shift.start()

    def _shift_step(self, value: float) -> None:
        t = float(value)  # position, avec la courbe de mouvement
        # Les fondus suivent le temps écoulé, pas la courbe : sinon tout apparaît d'un coup au début.
        elapsed = self._shift.currentTime() / self._shift.duration()
        a, b = self._shift_from, self._shift_to
        self._ghost.setGeometry(
            round(a.x() + (b.x() - a.x()) * t),
            round(a.y() + (b.y() - a.y()) * t),
            round(a.width() + (b.width() - a.width()) * t),
            round(a.height() + (b.height() - a.height()) * t),
        )
        # En fin de course, l'image s'efface au profit du vrai texte de la petite ligne.
        settle = min(1.0, max(0.0, (elapsed - 0.88) / 0.12))
        self._ghost.opacity = 1.0 - settle
        self._ghost.update()
        small, big = self._colors()
        previous = QColor(small)
        previous.setAlphaF(small.alphaF() * settle)
        self._previous.setStyleSheet(self._line_style(self.cfg.overlay_font_size * 0.72, 400, previous))
        # La nouvelle phrase n'apparaît qu'une fois l'ancienne sortie de sa ligne.
        fade = QColor(big)
        fade.setAlphaF(big.alphaF() * min(1.0, max(0.0, (elapsed - 0.5) / 0.4)))
        self._current.setStyleSheet(self._line_style(self.cfg.overlay_font_size, 600, fade))

    def _shift_done(self) -> None:
        self._ghost.hide()
        self._style_lines()

    # Géométrie

    def place(self) -> None:
        screen = QGuiApplication.primaryScreen().availableGeometry()
        geometry = self.cfg.compact_geometry
        if geometry and any(
            s.availableGeometry().contains(QPoint(geometry[0], geometry[1] - 20))
            for s in QGuiApplication.screens()
        ):
            self._center_x, bottom, self._max_width = geometry
        else:
            self._center_x, bottom = screen.center().x(), screen.bottom() - 70
            self._max_width = min(900, int(screen.width() * 0.6))
        self._fit(bottom)

    def _text_width(self) -> int:
        # isHidden et non isVisible : avant le premier affichage, tout est « invisible »
        # et la fenêtre se réduisait à sa largeur minimale.
        widths = [self._controls.sizeHint().width() if not self._controls.isHidden() else 0]
        for label in (self._previous, self._current):
            label.ensurePolished()  # applique la taille de police avant de mesurer
            if not label.isHidden():
                lines = label.text().splitlines() or [""]
                widths.append(max(label.fontMetrics().horizontalAdvance(line) for line in lines) + 4)
        left, _, right, _ = self.MARGINS
        return max(widths) + left + right

    def _fit(self, bottom: int | None = None) -> None:
        """Le fond épouse le texte. Il grandit vers le haut et reste centré."""
        bottom = self.geometry().bottom() if bottom is None else bottom
        if not self._center_x:
            self._center_x = self.geometry().center().x()
        left, _, right, _ = self.MARGINS
        # Avec les commandes, jamais plus étroit qu'elles : sinon le choix du mode serait illisible.
        floor = (
            max(self.MIN_WIDTH, self._controls.minimumSizeHint().width() + left + right)
            if not self._controls.isHidden()
            else 160
        )
        width = max(floor, min(self._max_width, self._text_width()))
        if self._frozen_width and not self._resize:
            width = self._frozen_width
        self.setFixedWidth(width)
        height = max(self.layout().heightForWidth(width), self.layout().minimumSize().height())
        self.setFixedHeight(height)
        self.move(self._center_x - width // 2, bottom - height + 1)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self._fit)  # les polices sont alors chargées pour de bon

    def _remember(self) -> None:
        self.cfg.compact_geometry = [self._center_x, self.geometry().bottom(), self._max_width]
        self.changed.emit()

    # Dessin et souris

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        background = QColor(theme.INK)
        if self.cfg.compact_transparent:
            # Un alpha nul laisserait passer les clics : la fenêtre ne pourrait plus être déplacée.
            background.setAlpha(max(2, round(self.cfg.compact_opacity * 2.55)))
            painter.setPen(Qt.PenStyle.NoPen)
        else:
            background.setAlpha(225)
            painter.setPen(QPen(QColor(255, 255, 255, 18), 1))
        painter.setBrush(background)
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 18, 18)

    def _edge(self, x: int) -> str:
        if x < self.EDGE:
            return "left"
        if x > self.width() - self.EDGE:
            return "right"
        return ""

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        position = event.globalPosition().toPoint()
        edge = self._edge(event.position().toPoint().x())
        if edge:
            # On part de la largeur maximale pour que l'étirement réponde tout de suite.
            start = QRect(self.geometry())
            start.setWidth(max(self.width(), min(self._max_width, self._text_width())))
            self._resize = (edge, start, position.x())
        else:
            self._drag = position - self.pos()

    def mouseMoveEvent(self, event) -> None:
        position = event.globalPosition().toPoint()
        if self._resize:
            edge, start, origin = self._resize
            delta = position.x() - origin
            # Les deux bords s'écartent ensemble : le texte reste centré.
            grow = 2 * (delta if edge == "right" else -delta)
            screen = self.screen().availableGeometry().width()
            self._max_width = max(self.MIN_WIDTH, min(screen, start.width() + grow))
            self._fit(start.bottom())
        elif self._drag is not None:
            top_left = position - self._drag
            self.move(top_left)
            self._center_x = top_left.x() + self.width() // 2
        else:
            edge = self._edge(event.position().toPoint().x())
            self.setCursor(Qt.CursorShape.SizeHorCursor if edge else Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, _event) -> None:
        if self._drag is not None or self._resize:
            if self._resize:
                self._frozen_width = self.width()
            self._drag = self._resize = None
            self._remember()

    def wheelEvent(self, event) -> None:
        step = 2 if event.angleDelta().y() > 0 else -2
        self.cfg.overlay_font_size = max(16, min(60, self.cfg.overlay_font_size + step))
        self.apply_settings()
        self.changed.emit()

    def enterEvent(self, _event) -> None:
        self._hide_timer.stop()
        if self._frozen_width is None:
            if not self._controls.isVisible():
                self._controls.show()
            self._fit()
            self._frozen_width = self.width()

    def leaveEvent(self, _event) -> None:
        self._hide_timer.start()

    def _hide_controls(self) -> None:
        if self.underMouse() or self._drag is not None or self._resize:
            return
        self._frozen_width = None
        if self._running:
            self._controls.hide()
        self._fit()

    def closeEvent(self, event) -> None:
        # Alt+F4 ramène à la fenêtre complète au lieu de faire disparaître l'application.
        if self.isVisible():
            event.ignore()
            self.expand_requested.emit()
