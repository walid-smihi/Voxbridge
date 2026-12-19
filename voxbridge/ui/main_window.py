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
from .widgets import Dot, Segmented, StatusPill, Waveform, icon_button

SOURCES = [("Son du PC", "Vidéos, appels, jeux : tout ce qui sort du PC"), ("Micro", "Ta voix ou la pièce")]
MODES = [
    ("Anglais", "Sous-titres en anglais, sans traduction"),
    ("Français", "La traduction seule"),
    ("Les deux", "Le français, avec l'anglais en direct au-dessus"),
]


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
        self._compact.mode_requested.connect(self._mode_changed)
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
        row.setContentsMargins(28, 18, 20, 10)
        row.setSpacing(12)
        logo = QLabel()
        logo.setPixmap(_logo(30))
        row.addWidget(logo)
        row.addWidget(QLabel("VoxBridge", objectName="brand"))
        row.addSpacing(10)
        self._pill = StatusPill()
        self._pill.setMaximumWidth(420)
        self._pill.setMinimumWidth(40)  # fenêtre étroite : l'état s'abrège, le choix du mode reste lisible
        row.addWidget(self._pill)
        row.addStretch()
        # Ce qu'on veut lire, changeable à tout moment, même pendant l'écoute.
        self._mode = Segmented(MODES, self._mode_index())
        self._mode.changed.connect(self._mode_changed)
        row.addWidget(self._mode)
        row.addSpacing(4)
        self._compact_button = QPushButton("Mode réduit", objectName="ghost")
        self._compact_button.setIcon(icons.icon("compact", theme.PAPER))
        self._compact_button.setIconSize(QSize(18, 18))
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
        column.setSpacing(0)
        column.addStretch(3)
        self._arch = Waveform(bars=31, arch=True, height=120, bar=7)
        self._arch.setFixedWidth(380)
        column.addWidget(self._arch, 0, Qt.AlignmentFlag.AlignHCenter)
        column.addSpacing(26)
        self._hero = QLabel("Prêt à écouter", objectName="hero", alignment=Qt.AlignmentFlag.AlignCenter)
        column.addWidget(self._hero)
        column.addSpacing(10)
        self._empty_hint = QLabel(objectName="muted", alignment=Qt.AlignmentFlag.AlignCenter, wordWrap=True)
        self._empty_hint.setMaximumWidth(500)
        # Centré par des ressorts : un alignement direct empêcherait le retour à la ligne de grandir.
        hint = QHBoxLayout()
        hint.addStretch()
        hint.addWidget(self._empty_hint, 1)
        hint.addStretch()
        column.addLayout(hint)
        column.addSpacing(20)

        column.addStretch(4)
        return page

    def _build_live(self) -> QWidget:
        frame = QFrame(objectName="stage")
        column = QVBoxLayout(frame)
        column.setContentsMargins(24, 16, 24, 20)
        column.setSpacing(6)
        tag = QHBoxLayout()
        tag.setSpacing(8)
        dot = Dot()
        dot.set_color(theme.FRENCH)
        tag.addWidget(dot)
        tag.addWidget(QLabel("En direct", objectName="liveTag"))
        tag.addStretch()
        column.addLayout(tag)
        self._live_text = QLabel(objectName="liveText", wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        column.addWidget(self._live_text)
        frame.hide()
        return frame

    def _build_footer(self) -> QWidget:
        bar = QFrame(objectName="footer")
        row = QHBoxLayout(bar)
        row.setContentsMargins(28, 16, 20, 18)
        row.setSpacing(16)
        self._start = QPushButton("Démarrer", objectName="primary")
        self._start.setIconSize(QSize(16, 16))
        self._start.setMinimumWidth(140)
        self._start.setCursor(Qt.CursorShape.PointingHandCursor)
        self._start.clicked.connect(self._toggle)
        self._meter = Waveform(bars=40, height=30, bar=3)
        self._meter.setFixedWidth(200)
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

    def _mode_index(self) -> int:
        if not self.cfg.translate:
            return 0
        return 2 if self.cfg.show_original else 1

    def _mode_changed(self, index: int) -> None:
        if index and self._pipeline is not None and downloads.missing(True):
            # Le modèle de traduction se télécharge depuis l'écran d'accueil, à l'arrêt.
            self._mode.set_current(self._mode_index())
            self._compact.set_mode(self._mode_index())
            self._error.setText(
                "Le modèle de traduction n'est pas installé : arrête l'écoute pour le télécharger."
            )
            self._error.show()
            return
        self.cfg.translate = index != 0
        if index:
            self.cfg.show_original = index == 2
        self._settings_changed()
        if self._settings:
            self._settings.sync()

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
        self._mode.set_current(self._mode_index())
        self._compact.set_mode(self._mode_index())
        if self._pipeline is not None:
            self._pipeline.set_translate(self.cfg.translate)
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
        language = ("en anglais", "traduit en français", "en français, avec l'anglais en direct")[
            self._mode_index()
        ]
        listening = self._pipeline is not None
        self._hero.setText("À l'écoute" if listening else "Prêt à écouter")
        self._empty_hint.setText(
            f"En attente de parole sur {what}."
            if listening
            else f"Lance une vidéo, un appel ou un stream, puis Démarrer. VoxBridge écoute {what} "
            f"et affiche ce qui est dit, {language}."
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

    def _english_live(self) -> bool:
        """L'anglais en cours s'affiche, sauf en « français seul »."""
        return not self.cfg.translate or self.cfg.show_original

    def _update_compact(self, live: str = "") -> None:
        shown = [translation or text for _, text, translation in self._captions[-2:]]
        last = shown[-1] if shown else ""
        if self.cfg.translate and self.cfg.show_original:
            # En haut, l'anglais qui est en train d'être dit ; en grand, la dernière phrase traduite.
            self._compact.set_text(live, last, top_english=True)
        elif self.cfg.translate:
            # Français seul : la phrase d'avant en petit au-dessus de la dernière.
            self._compact.set_text(shown[0] if len(shown) == 2 else "", last)
        elif live:
            self._compact.set_text(last, live)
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
        self._start.setIcon(
            icons.icon("stop" if running else "play", theme.FRENCH if running else theme.NIGHT)
        )
        self._start.setProperty("running", running)
        self._start.style().unpolish(self._start)
        self._start.style().polish(self._start)
        self._compact.set_running(running)
        self._compact.set_text("", "")

    def _set_status(self, state: str, text: str) -> None:
        self._pill.set(state, text)
        self._compact.set_status(text)

    def _handle(self, event: Event) -> None:
        match event.kind:
            case "loading":
                self._set_status("busy", "Chargement du modèle…")
            case "translator":
                if event.text == "loading":
                    self._set_status("busy", "Chargement de la traduction…")
                elif event.text == "ready":
                    self._set_status("live", f"Écoute : {self._device}")
                else:  # échec : on reste en anglais
                    self._error.setText(event.translation)
                    self._error.show()
                    self.cfg.translate = False
                    self._settings_changed()
                    self._set_status("live", f"Écoute : {self._device}")
            case "listening":
                self._device = event.text.replace(" [Loopback]", "")
                self._set_status("live", f"Écoute : {self._device}")
            case "level":
                self._meter.set_level(event.value)
                self._compact.set_level(event.value)
                if self._body.currentIndex() == 0:
                    self._arch.set_level(event.value)
            case "partial":
                self._show_live(event.text)
            case "caption":
                self._captions.append((datetime.now().strftime("%H:%M:%S"), event.text, event.translation))
                self._append(self._captions[-1])
                self._refresh_controls()
                self._update_compact()
            case "delay":
                late = f", {event.value:.0f} s de retard" if event.value >= 2 else ""
                self._set_status("live", f"Écoute : {self._device}{late}")
            case "error":
                self._error.setText(event.text)
                self._error.show()
                self._compact.set_text("", event.text)
            case "stopped":
                self._pipeline = None
                self._meter.clear()
                self._arch.clear()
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

    def _show_live(self, english: str) -> None:
        # L'anglais s'affiche pendant qu'on parle ; le français suit, phrase par phrase, dans l'historique.
        if not self._english_live():
            english = ""
        self._live_text.setText(english)
        color = theme.ENGLISH if self.cfg.translate else theme.LIGHT
        self._live_text.setStyleSheet(f"color: {color};")
        self._live.setVisible(bool(english))
        self._update_compact(english)

    def _append(self, caption: tuple[str, str, str]) -> None:
        time, text, translation = caption
        original = text if translation and self.cfg.show_original else ""
        cursor = QTextCursor(self._history.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self._line(cursor, time, translation or text, theme.LIGHT, 17, space=3 if original else 20)
        if original:
            self._line(cursor, "", original, theme.ENGLISH, 14, space=20)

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
        for content, content_color, content_size in ((f"{time}\t", theme.MIST, 12), (text, color, size)):
            style = QTextCharFormat()
            style.setForeground(QColor(content_color))
            style.setProperty(QTextFormat.Property.FontPixelSize, content_size)
            if content_size >= 17:  # phrase principale : police d'affichage
                style.setFontFamilies([theme.DISPLAY])
                style.setFontWeight(500)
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
