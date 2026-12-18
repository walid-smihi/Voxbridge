"""Fenêtre principale."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import (
    QColor,
    QPalette,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
    QTextFormat,
    QTextOption,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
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

from .. import config, downloads
from ..audio import AudioError, list_microphones
from ..pipeline import Event, Pipeline
from . import theme
from .setup_page import SetupPage
from .widgets import ElidedLabel, LevelMeter, Overlay


class MainWindow(QMainWindow):
    TIME_COLUMN = 72
    _event = Signal(object)  # les événements viennent du thread de calcul

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("VoxBridge")
        self.resize(960, 680)
        self.setMinimumSize(780, 480)
        self.cfg = config.load()
        self._pipeline: Pipeline | None = None
        self._captions: list[tuple[str, str, str]] = []
        self._overlay: Overlay | None = None
        self._device = ""

        self._stack = QStackedWidget()
        self._stack.setObjectName("root")
        self._setup = SetupPage()
        self._setup.finished.connect(self._show_ready)
        self._setup.skipped.connect(self._skip_translation)
        self._stack.addWidget(self._setup)
        self._stack.addWidget(self._build_main())
        self.setCentralWidget(self._stack)
        self._event.connect(self._handle)
        if not downloads.missing(self.cfg.translate):
            self._show_ready()

    # Construction

    def _build_main(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._build_top())

        self._history = QTextEdit(readOnly=True)
        self._history.document().setDocumentMargin(0)
        self._history.setPlaceholderText(
            "Lance une vidéo, un appel ou un stream en anglais, puis clique sur Démarrer."
        )
        palette = self._history.palette()
        palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(theme.MUTED))
        self._history.setPalette(palette)
        self._following = True
        self._history.verticalScrollBar().rangeChanged.connect(self._follow)
        self._history.verticalScrollBar().valueChanged.connect(self._scrolled)
        self._live = self._build_live()
        body = QVBoxLayout()
        body.setContentsMargins(28, 20, 28, 20)
        body.setSpacing(16)
        body.addWidget(self._history, 1)
        body.addWidget(self._live)
        self._error = QLabel(objectName="error", wordWrap=True)
        self._error.hide()
        body.addWidget(self._error)
        layout.addLayout(body, 1)
        layout.addWidget(self._build_bottom())
        self._refresh_controls()
        return page

    def _build_top(self) -> QWidget:
        bar = QFrame(objectName="bar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(28, 12, 28, 12)
        row.setSpacing(8)

        self._source = QButtonGroup(self)
        for index, (label, tip) in enumerate(
            [("Son du PC", "Vidéos, appels, jeux : tout ce qui sort du PC"), ("Micro", "Ta voix ou la pièce")]
        ):
            button = QPushButton(label, checkable=True, toolTip=tip)
            self._source.addButton(button, index)
            row.addWidget(button)
        self._source.button(int(self.cfg.source == "mic")).setChecked(True)
        self._source.idClicked.connect(lambda _: self._settings_changed())

        self._mics = QComboBox()
        self._mics.setAccessibleName("Choix du micro")
        self._mics.setFixedWidth(230)
        self._mics.addItem("Micro par défaut", "")
        try:
            for device in list_microphones():
                self._mics.addItem(device.name, device.name)
        except (AudioError, OSError):
            pass  # le message utile s'affichera au démarrage de l'écoute
        self._mics.setCurrentIndex(max(0, self._mics.findData(self.cfg.device_name)))
        self._mics.currentIndexChanged.connect(lambda _: self._settings_changed())
        row.addWidget(self._mics)
        row.addStretch()

        self._translate = QPushButton("Traduire en français", checkable=True, checked=self.cfg.translate)
        self._translate.clicked.connect(lambda _: self._settings_changed())
        self._original = QPushButton("Garder l'anglais", checkable=True, checked=self.cfg.show_original)
        self._original.setToolTip("Affiche aussi la phrase d'origine")
        self._original.clicked.connect(lambda _: self._settings_changed())
        row.addWidget(self._translate)
        row.addWidget(self._original)
        return bar

    def _build_live(self) -> QWidget:
        frame = QFrame(objectName="live")
        column = QVBoxLayout(frame)
        column.setContentsMargins(22, 16, 22, 18)
        column.setSpacing(4)
        self._live_text = QLabel(objectName="liveText", wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self._live_original = QLabel(
            objectName="liveOriginal", wordWrap=True, textFormat=Qt.TextFormat.PlainText
        )
        column.addWidget(self._live_text)
        column.addWidget(self._live_original)
        frame.hide()
        return frame

    def _build_bottom(self) -> QWidget:
        bar = QFrame(objectName="bar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(28, 14, 28, 14)
        row.setSpacing(14)
        self._start = QPushButton("Démarrer", objectName="primary")
        self._start.setMinimumWidth(130)
        self._start.clicked.connect(self._toggle)
        self._meter = LevelMeter()
        self._status = ElidedLabel("Prêt")
        self._clear = QPushButton("Effacer", objectName="quiet")
        self._clear.clicked.connect(self._clear_history)
        self._save = QPushButton("Enregistrer", objectName="quiet")
        self._save.clicked.connect(self._save_history)
        self._float = QPushButton("Sous-titres flottants", checkable=True)
        self._float.setToolTip("Affiche les sous-titres par-dessus les autres fenêtres")
        self._float.toggled.connect(self._toggle_overlay)
        row.addWidget(self._start)
        row.addWidget(self._meter)
        row.addWidget(self._status, 1)
        for button in (self._clear, self._save, self._float):
            row.addWidget(button)
        return bar

    def _show_ready(self) -> None:
        self._stack.setCurrentIndex(1)
        self._start.setFocus()

    def _skip_translation(self) -> None:
        self._translate.setChecked(False)
        self._settings_changed()
        self._show_ready()

    # Réglages

    def _settings_changed(self) -> None:
        self.cfg.source = "mic" if self._source.checkedId() == 1 else "loopback"
        self.cfg.device_name = self._mics.currentData() or ""
        self.cfg.translate = self._translate.isChecked()
        self.cfg.show_original = self._original.isChecked()
        config.save(self.cfg)
        self._refresh_controls()
        self._render_history()
        if downloads.missing(self.cfg.translate):
            self._setup.refresh()
            self._stack.setCurrentIndex(0)

    def _refresh_controls(self) -> None:
        idle = self._pipeline is None
        for button in self._source.buttons():
            button.setEnabled(idle)
        self._mics.setEnabled(idle)
        self._mics.setVisible(self.cfg.source == "mic")
        self._translate.setEnabled(idle)
        self._original.setVisible(self.cfg.translate)
        for button in (self._clear, self._save):
            button.setEnabled(bool(self._captions))

    # Écoute

    def _toggle(self) -> None:
        if self._pipeline is None:
            self._error.hide()
            self._pipeline = Pipeline(self.cfg, self._event.emit)
            self._pipeline.start()
            self._start.setText("Arrêter")
        else:
            self._pipeline.stop()
            self._start.setEnabled(False)
            self._status.setText("Arrêt en cours")
        self._refresh_controls()

    def _handle(self, event: Event) -> None:
        match event.kind:
            case "loading":
                self._status.setText("Chargement du modèle")
            case "listening":
                self._device = event.text.replace(" [Loopback]", "")
                self._status.setText(f"Écoute : {self._device}")
            case "level":
                self._meter.set_level(event.value)
            case "partial":
                self._show_live(event.text, event.translation)
            case "caption":
                self._captions.append((datetime.now().strftime("%H:%M:%S"), event.text, event.translation))
                self._append(self._captions[-1])
                self._refresh_controls()
                self._update_overlay("")
            case "delay":
                late = f", {event.value:.0f} s de retard" if event.value >= 2 else ""
                self._status.setText(f"Écoute : {self._device}{late}")
            case "error":
                self._error.setText(event.text)
                self._error.show()
            case "stopped":
                self._pipeline = None
                self._meter.clear()
                self._live.hide()
                self._start.setText("Démarrer")
                self._start.setEnabled(True)
                self._refresh_controls()
                self._status.setText("Prêt")

    # Affichage

    def _show_live(self, text: str, translation: str) -> None:
        # La traduction peut manquer sur les premiers mots : on garde l'anglais en attendant.
        main = translation or text
        self._live_text.setText(main)
        original = text if translation and self.cfg.show_original else ""
        self._live_original.setText(original)
        self._live_original.setVisible(bool(original))
        self._live.setVisible(bool(main))
        self._update_overlay(main)

    def _append(self, caption: tuple[str, str, str]) -> None:
        time, text, translation = caption
        original = text if translation and self.cfg.show_original else ""
        cursor = QTextCursor(self._history.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self._line(cursor, time, translation or text, theme.PAPER, 17, space=3 if original else 16)
        if original:
            self._line(cursor, "", original, theme.MUTED, 14, space=16)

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

    def _toggle_overlay(self, visible: bool) -> None:
        if visible:
            self._overlay = Overlay(self.cfg.overlay_font_size)
            self._overlay.font_size_changed.connect(self._overlay_font_changed)
            self._overlay.closed.connect(lambda: self._float.setChecked(False))
            self._overlay.place()
            self._update_overlay(self._live_text.text() if self._live.isVisible() else "")
            self._overlay.show()
        elif self._overlay:
            overlay, self._overlay = self._overlay, None
            overlay.close()
            overlay.deleteLater()

    def _overlay_font_changed(self, size: int) -> None:
        self.cfg.overlay_font_size = size
        config.save(self.cfg)

    def _update_overlay(self, current: str) -> None:
        if self._overlay:
            last = (self._captions[-1][2] or self._captions[-1][1]) if self._captions else ""
            self._overlay.set_text(last, current) if current else self._overlay.set_text("", last)

    def closeEvent(self, event) -> None:
        if self._overlay:
            self._float.setChecked(False)
        if self._pipeline:
            self._pipeline.stop()
            self._pipeline.join(5)
        super().closeEvent(event)
