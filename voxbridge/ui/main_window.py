"""Fenêtre principale."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QKeySequence,
    QPixmap,
    QShortcut,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
    QTextFormat,
    QTextOption,
)
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .. import config, downloads, paths
from ..pipeline import Event, Pipeline
from . import icons, theme
from .compact import CompactWindow
from .settings import SettingsDialog
from .setup_page import SetupPage
from .widgets import LevelMeter, Segmented, StatusPill, icon_button

SOURCES = [("Son du PC", "Vidéos, appels, jeux : tout ce qui sort du PC"), ("Micro", "Ta voix ou la pièce")]


class MainWindow(QMainWindow):
    TIME_COLUMN = 72
    _event = Signal(object)  # les événements viennent du thread de calcul

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("VoxBridge")
        self.resize(960, 680)
        self.setMinimumSize(760, 500)
        self.cfg = config.load()
        self._pipeline: Pipeline | None = None
        self._captions: list[tuple[str, str, str]] = []
        self._device = ""
        self._compact = CompactWindow(self.cfg)
        self._compact.toggle_requested.connect(self._toggle)
        self._compact.expand_requested.connect(self._leave_compact)
        self._compact.changed.connect(self._compact_changed)
        self._settings: SettingsDialog | None = None

        self._stack = QStackedWidget(objectName="root")
        self._setup = SetupPage()
        self._setup.finished.connect(self._show_ready)
        self._setup.skipped.connect(self._skip_translation)
        self._stack.addWidget(self._setup)
        self._stack.addWidget(self._build_main())
        self.setCentralWidget(self._stack)
        self._event.connect(self._handle)
        QShortcut(QKeySequence("Ctrl+M"), self, self._enter_compact)
        QShortcut(QKeySequence("Ctrl+,"), self, self._open_settings)
        QShortcut(QKeySequence("Ctrl+M"), self._compact, self._leave_compact)
        self._set_status("idle", "Prêt")
        if not downloads.missing(self.cfg.translate):
            self._show_ready()

    # Construction

    def _build_main(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._build_header())

        self._history = QTextEdit(readOnly=True)
        self._history.document().setDocumentMargin(0)
        self._following = True
        self._history.verticalScrollBar().rangeChanged.connect(self._follow)
        self._history.verticalScrollBar().valueChanged.connect(self._scrolled)
        self._body = QStackedWidget()
        self._body.addWidget(self._build_empty())
        self._body.addWidget(self._history)

        self._live = self._build_live()
        self._error = QLabel(objectName="banner", wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self._error.hide()
        body = QVBoxLayout()
        body.setContentsMargins(28, 8, 28, 20)
        body.setSpacing(14)
        body.addWidget(self._body, 1)
        body.addWidget(self._live)
        body.addWidget(self._error)
        layout.addLayout(body, 1)
        layout.addWidget(self._build_footer())
        self._refresh_controls()
        return page

    def _build_header(self) -> QWidget:
        bar = QFrame(objectName="header")
        row = QHBoxLayout(bar)
        row.setContentsMargins(28, 16, 20, 12)
        row.setSpacing(10)
        logo = QLabel()
        logo.setPixmap(_logo(26))
        row.addWidget(logo)
        row.addWidget(QLabel("VoxBridge", objectName="brand"))
        row.addSpacing(10)
        self._pill = StatusPill()
        self._pill.setMaximumWidth(420)
        row.addWidget(self._pill)
        row.addStretch()
        self._compact_button = QPushButton("Mode réduit", objectName="ghost")
        self._compact_button.setIcon(icons.icon("compact", theme.PAPER))
        self._compact_button.setIconSize(QSize(18, 18))
        self._compact_button.setStyleSheet("padding: 7px 14px 7px 11px;")
        self._compact_button.setToolTip("Sous-titres flottants par-dessus les autres fenêtres (Ctrl+M)")
        self._compact_button.clicked.connect(self._enter_compact)
        settings = icon_button("settings", "Réglages (Ctrl+,)")
        settings.clicked.connect(self._open_settings)
        row.addWidget(self._compact_button)
        row.addWidget(settings)
        return bar

    def _build_empty(self) -> QWidget:
        page = QWidget()
        column = QVBoxLayout(page)
        column.addStretch(2)
        logo = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        logo.setPixmap(_logo(64))
        column.addWidget(logo)
        column.addSpacing(10)
        column.addWidget(
            QLabel("Prêt à écouter", objectName="emptyTitle", alignment=Qt.AlignmentFlag.AlignCenter)
        )
        self._empty_hint = QLabel(objectName="muted", alignment=Qt.AlignmentFlag.AlignCenter, wordWrap=True)
        column.addWidget(self._empty_hint)
        column.addStretch(3)
        return page

    def _build_live(self) -> QWidget:
        frame = QFrame(objectName="live")
        column = QVBoxLayout(frame)
        column.setContentsMargins(20, 12, 22, 16)
        column.setSpacing(4)
        column.addWidget(QLabel("EN DIRECT", objectName="liveTag"))
        self._live_text = QLabel(objectName="liveText", wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self._live_original = QLabel(
            objectName="liveOriginal", wordWrap=True, textFormat=Qt.TextFormat.PlainText
        )
        column.addWidget(self._live_text)
        column.addWidget(self._live_original)
        frame.hide()
        return frame

    def _build_footer(self) -> QWidget:
        bar = QFrame(objectName="footer")
        row = QHBoxLayout(bar)
        row.setContentsMargins(28, 14, 20, 14)
        row.setSpacing(12)
        self._start = QPushButton("Démarrer", objectName="primary")
        self._start.setIconSize(QSize(16, 16))
        self._start.setMinimumWidth(136)
        self._start.clicked.connect(self._toggle)
        self._meter = LevelMeter()
        self._source = Segmented(SOURCES, int(self.cfg.source == "mic"))
        self._source.changed.connect(self._source_changed)
        self._clear = icon_button("trash", "Effacer l'historique")
        self._clear.clicked.connect(self._clear_history)
        self._save = icon_button("save", "Enregistrer en fichier texte")
        self._save.clicked.connect(self._save_history)
        row.addWidget(self._start)
        row.addWidget(self._meter)
        row.addStretch()
        row.addWidget(self._source)
        row.addSpacing(8)
        row.addWidget(self._clear)
        row.addWidget(self._save)
        return bar

    def _show_ready(self) -> None:
        self._stack.setCurrentIndex(1)
        self._start.setFocus()

    def _skip_translation(self) -> None:
        self.cfg.translate = False
        self._settings_changed()
        self._show_ready()

    # Réglages

    def _source_changed(self, index: int) -> None:
        self.cfg.source = "mic" if index == 1 else "loopback"
        self._settings_changed()

    def _open_settings(self) -> None:
        if self._settings is None:
            self._settings = SettingsDialog(self.cfg, self._pipeline is not None, self)
            self._settings.changed.connect(self._settings_changed)
            self._settings.finished.connect(lambda _: setattr(self, "_settings", None))
        self._settings.show()
        self._settings.raise_()
        self._settings.activateWindow()

    def _compact_changed(self) -> None:
        config.save(self.cfg)
        if self._settings:
            self._settings.sync()

    def _settings_changed(self) -> None:
        config.save(self.cfg)
        self._source.set_current(int(self.cfg.source == "mic"))
        self._compact.apply_settings()
        self._refresh_controls()
        self._render_history()
        if downloads.missing(self.cfg.translate):
            if self._settings:
                self._settings.close()
            self._setup.refresh()
            self._stack.setCurrentIndex(0)

    def _refresh_controls(self) -> None:
        idle = self._pipeline is None
        self._source.setEnabled(idle)
        self._source.setToolTip("" if idle else "La source se change à l'arrêt de l'écoute.")
        for button in (self._clear, self._save):
            button.setEnabled(bool(self._captions))
        what = "le son du PC" if self.cfg.source == "loopback" else "ton micro"
        language = "traduit en français" if self.cfg.translate else "en anglais"
        self._empty_hint.setText(
            f"Clique sur Démarrer : VoxBridge écoute {what} et affiche ce qui est dit, {language}."
        )
        self._body.setCurrentIndex(1 if self._captions else 0)
        if self._settings:
            self._settings.set_running(not idle)

    # Mode réduit

    def _enter_compact(self) -> None:
        if self._stack.currentIndex() != 1:
            return
        self._compact.place()
        self._update_compact()
        self._compact.show()
        self._compact.raise_()
        self.hide()

    def _leave_compact(self) -> None:
        self._compact.hide()
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _update_compact(self, current: str = "") -> None:
        last = (self._captions[-1][2] or self._captions[-1][1]) if self._captions else ""
        if current:
            self._compact.set_text(last, current)
        else:
            self._compact.set_text("", last)

    # Écoute

    def _toggle(self) -> None:
        if self._pipeline is None:
            self._error.hide()
            self._pipeline = Pipeline(self.cfg, self._event.emit)
            self._pipeline.start()
            self._set_running(True)
        else:
            self._pipeline.stop()
            self._start.setEnabled(False)
            self._compact.set_enabled(False)
            self._set_status("busy", "Arrêt en cours")
        self._refresh_controls()

    def _set_running(self, running: bool) -> None:
        self._start.setText("Arrêter" if running else "Démarrer")
        self._start.setIcon(icons.icon("stop" if running else "play", theme.INK))
        self._compact.set_running(running)
        self._compact.set_text("", "")

    def _set_status(self, state: str, text: str) -> None:
        self._pill.set(state, text)
        self._compact.set_status(text)

    def _handle(self, event: Event) -> None:
        match event.kind:
            case "loading":
                self._set_status("busy", "Chargement du modèle…")
            case "listening":
                self._device = event.text.replace(" [Loopback]", "")
                self._set_status("live", f"Écoute : {self._device}")
            case "level":
                self._meter.set_level(event.value)
                self._compact.set_level(event.value)
            case "partial":
                self._show_live(event.text, event.translation)
            case "caption":
                self._captions.append((datetime.now().strftime("%H:%M:%S"), event.text, event.translation))
                self._append(self._captions[-1])
                self._refresh_controls()
                self._update_compact()
            case "delay":
                late = f" · {event.value:.0f} s de retard" if event.value >= 2 else ""
                self._set_status("live", f"Écoute : {self._device}{late}")
            case "error":
                self._error.setText(event.text)
                self._error.show()
                self._compact.set_text("", event.text)
            case "stopped":
                self._pipeline = None
                self._meter.clear()
                self._compact.clear_level()
                self._live.hide()
                self._set_running(False)
                self._start.setEnabled(True)
                self._compact.set_enabled(True)
                self._refresh_controls()
                if self._error.isVisible():
                    self._set_status("error", "Écoute interrompue")
                    self._compact.set_text("", self._error.text())
                else:
                    self._set_status("idle", "Prêt")
                    self._update_compact()

    # Affichage

    def _show_live(self, text: str, translation: str) -> None:
        # La traduction peut manquer sur les premiers mots : on garde l'anglais en attendant.
        main = translation or text
        self._live_text.setText(main)
        original = text if translation and self.cfg.show_original else ""
        self._live_original.setText(original)
        self._live_original.setVisible(bool(original))
        self._live.setVisible(bool(main))
        self._update_compact(main)

    def _append(self, caption: tuple[str, str, str]) -> None:
        time, text, translation = caption
        original = text if translation and self.cfg.show_original else ""
        cursor = QTextCursor(self._history.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self._line(cursor, time, translation or text, theme.PAPER, 17, space=3 if original else 18)
        if original:
            self._line(cursor, "", original, theme.MUTED, 14, space=18)

    def _line(self, cursor: QTextCursor, time: str, text: str, color: str, size: int, space: int) -> None:
        """Une ligne avec l'heure en marge et le texte aligné sur une colonne."""
        block = QTextBlockFormat()
        block.setLeftMargin(self.TIME_COLUMN)
        block.setTextIndent(-self.TIME_COLUMN)
        block.setTabPositions([QTextOption.Tab(self.TIME_COLUMN, QTextOption.TabType.LeftTab)])
        block.setBottomMargin(space)
        if self._history.document().isEmpty():
            cursor.setBlockFormat(block)
        else:
            cursor.insertBlock(block)
        for content, content_color, content_size in ((f"{time}\t", theme.MUTED, 12), (text, color, size)):
            style = QTextCharFormat()
            style.setForeground(QColor(content_color))
            style.setProperty(QTextFormat.Property.FontPixelSize, content_size)
            cursor.insertText(content, style)

    def _follow(self, _minimum: int, maximum: int) -> None:
        if self._following:  # ne pas déranger quelqu'un qui relit plus haut
            self._history.verticalScrollBar().setValue(maximum)

    def _scrolled(self, value: int) -> None:
        self._following = value >= self._history.verticalScrollBar().maximum() - 20

    def _render_history(self) -> None:
        self._history.clear()
        for caption in self._captions:
            self._append(caption)

    def _clear_history(self) -> None:
        self._captions.clear()
        self._history.clear()
        self._refresh_controls()
        self._update_compact()

    def _save_history(self) -> None:
        name = f"voxbridge-{datetime.now():%Y-%m-%d-%Hh%M}.txt"
        path, _ = QFileDialog.getSaveFileName(self, "Enregistrer", str(Path.home() / name), "Texte (*.txt)")
        if not path:
            return
        lines = [
            "\n".join(filter(None, (f"[{time}] {translation or text}", text if translation else "")))
            for time, text, translation in self._captions
        ]
        try:
            Path(path).write_text("\n\n".join(lines) + "\n", encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(self, "VoxBridge", f"Enregistrement impossible ({exc}).")

    def closeEvent(self, event) -> None:
        self._compact.hide()
        self._compact.deleteLater()
        if self._pipeline:
            self._pipeline.stop()
            self._pipeline.join(5)
        super().closeEvent(event)


def _logo(size: int) -> QPixmap:
    image = QPixmap(str(paths.asset("icon.png"))).scaled(
        size * 2, size * 2, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
    )
    image.setDevicePixelRatio(2)
    return image
