"""Fenêtre des réglages."""

from __future__ import annotations

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .. import __version__, paths
from ..audio import AudioError, list_microphones
from ..config import Config
from . import icons, theme
from .widgets import Segmented, Switch


class SettingsDialog(QDialog):
    """Chaque modification s'applique tout de suite."""

    changed = Signal()

    def __init__(self, cfg: Config, running: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Réglages")
        self.setMinimumWidth(520)
        self.resize(540, 680)
        self.cfg = cfg

        content = QWidget(objectName="root")
        column = QVBoxLayout(content)
        column.setContentsMargins(28, 24, 28, 24)
        column.setSpacing(10)

        # Écoute
        self.source = Segmented(
            [("Son du PC", "Vidéos, appels, jeux"), ("Micro", "Ta voix ou la pièce")],
            int(cfg.source == "mic"),
        )
        self.source.changed.connect(lambda _: self._apply())
        self.microphone = QComboBox()
        self.microphone.setAccessibleName("Micro")
        self.microphone.addItem("Micro par défaut de Windows", "")
        try:
            for device in list_microphones():
                self.microphone.addItem(device.name, device.name)
        except (AudioError, OSError):
            pass  # le message utile s'affichera au démarrage de l'écoute
        self.microphone.setCurrentIndex(max(0, self.microphone.findData(cfg.device_name)))
        self.microphone.currentIndexChanged.connect(lambda _: self._apply())
        self._mic_row = self._row("Micro", "Utilisé quand la source est « Micro ».", self.microphone)
        self._section(column, "Écoute")
        column.addWidget(
            self._card(self._row("Source", "Ce que VoxBridge écoute.", self.source), self._mic_row)
        )
        self._running_note = QLabel(
            "Source, micro, traduction et carte graphique se changent à l'arrêt de l'écoute.",
            objectName="small",
        )
        column.addWidget(self._running_note)

        # Traduction
        self.translate = Switch(cfg.translate, "Traduire en français")
        self.translate.toggled.connect(lambda _: self._apply())
        self.original = Switch(cfg.show_original, "Afficher aussi l'anglais")
        self.original.toggled.connect(lambda _: self._apply())
        self.gpu = Switch(cfg.use_gpu, "Utiliser la carte graphique")
        self.gpu.toggled.connect(lambda _: self._apply())
        self._section(column, "Traduction")
        column.addWidget(
            self._card(
                self._row("Traduire en français", "Sinon, seul l'anglais est affiché.", self.translate),
                self._row(
                    "Afficher aussi l'anglais", "En direct, et sous chaque phrase traduite.", self.original
                ),
                self._row(
                    "Utiliser la carte graphique",
                    "Traduction plus rapide. Sans carte compatible, le processeur prend le relais.",
                    self.gpu,
                ),
            )
        )

        # Sous-titres flottants
        self.on_top = Switch(cfg.compact_on_top, "Toujours au premier plan")
        self.on_top.toggled.connect(lambda _: self._apply())
        self.transparent = Switch(cfg.compact_transparent, "Mode transparent")
        self.transparent.toggled.connect(lambda _: self._apply())
        self.opacity, self._opacity_value = self._slider(0, 100, cfg.compact_opacity, "{} %")
        self.size, self._size_value = self._slider(16, 60, cfg.overlay_font_size, "{} px")
        self._opacity_row = self._row(
            "Opacité du fond",
            "En mode transparent. À 0 %, seul le texte reste visible.",
            self._with_value(self.opacity, self._opacity_value),
        )
        self._section(column, "Sous-titres flottants")
        column.addWidget(
            self._card(
                self._row(
                    "Toujours au premier plan", "Reste visible par-dessus les autres fenêtres.", self.on_top
                ),
                self._row("Mode transparent", "Fond transparent derrière les sous-titres.", self.transparent),
                self._opacity_row,
                self._row(
                    "Taille du texte",
                    "Aussi réglable avec la molette.",
                    self._with_value(self.size, self._size_value),
                ),
            )
        )

        # À propos
        folder = QPushButton("Ouvrir le dossier", objectName="ghost")
        folder.setIcon(icons.icon("folder", theme.PAPER))
        folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(paths.data_dir()))))
        self._section(column, "À propos")
        column.addWidget(
            self._card(
                self._row(
                    f"VoxBridge {__version__}",
                    "Modèles, réglages et journal. Le journal ne contient pas ce qui est dit.",
                    folder,
                )
            )
        )
        column.addStretch()

        scroll = QScrollArea(widgetResizable=True, frameShape=QFrame.Shape.NoFrame)
        scroll.setWidget(content)
        close = QPushButton("Fermer", objectName="primary")
        close.clicked.connect(self.accept)
        footer = QHBoxLayout()
        footer.setContentsMargins(28, 12, 28, 18)
        footer.addStretch()
        footer.addWidget(close)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(scroll, 1)
        layout.addLayout(footer)

        self.set_running(running)
        self._refresh()

    # Construction

    @staticmethod
    def _section(column: QVBoxLayout, title: str) -> None:
        column.addSpacing(14)
        column.addWidget(QLabel(title, objectName="section"))
        column.addSpacing(2)

    @staticmethod
    def _card(*rows: QWidget) -> QFrame:
        card = QFrame(objectName="card")
        column = QVBoxLayout(card)
        column.setContentsMargins(18, 6, 18, 6)
        column.setSpacing(0)
        for row in rows:
            column.addWidget(row)
        return card

    @staticmethod
    def _row(title: str, detail: str, control: QWidget) -> QWidget:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 10, 0, 10)
        layout.setSpacing(16)
        text = QVBoxLayout()
        text.setSpacing(2)
        text.addWidget(QLabel(title))
        description = QLabel(detail, objectName="small", wordWrap=True)
        text.addWidget(description)
        layout.addLayout(text, 1)
        layout.addWidget(control, 0, Qt.AlignmentFlag.AlignVCenter)
        return row

    @staticmethod
    def _slider(low: int, high: int, value: int, unit: str) -> tuple[QSlider, QLabel]:
        slider = QSlider(Qt.Orientation.Horizontal, minimum=low, maximum=high, value=value)
        slider.setFixedWidth(150)
        label = QLabel(unit.format(value), objectName="small")
        label.setFixedWidth(46)
        label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        slider.valueChanged.connect(lambda number: label.setText(unit.format(number)))
        return slider, label

    def _with_value(self, slider: QSlider, label: QLabel) -> QWidget:
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        row.addWidget(slider)
        row.addWidget(label)
        slider.valueChanged.connect(lambda _: self._apply())
        return box

    # Comportement

    def set_running(self, running: bool) -> None:
        for widget in (self.source, self.microphone, self.translate, self.gpu):
            widget.setEnabled(not running)
        self._running_note.setVisible(running)
        if hasattr(self, "_opacity_row"):  # pas encore construit au premier appel
            self._refresh()

    def sync(self) -> None:
        """Reprend les valeurs modifiées ailleurs (mode réduit, barre du bas)."""
        cfg = self.cfg
        for widget, value in (
            (self.on_top, cfg.compact_on_top),
            (self.transparent, cfg.compact_transparent),
            (self.size, cfg.overlay_font_size),
            (self.translate, cfg.translate),
            (self.original, cfg.show_original),
        ):
            widget.blockSignals(True)
            widget.setChecked(value) if isinstance(value, bool) else widget.setValue(value)
            widget.blockSignals(False)
        self._size_value.setText(f"{cfg.overlay_font_size} px")
        self.source.set_current(int(cfg.source == "mic"))
        self._refresh()

    def _apply(self) -> None:
        cfg = self.cfg
        cfg.source = "mic" if self.source.current() == 1 else "loopback"
        cfg.device_name = self.microphone.currentData() or ""
        cfg.translate = self.translate.isChecked()
        cfg.show_original = self.original.isChecked()
        cfg.use_gpu = self.gpu.isChecked()
        cfg.compact_on_top = self.on_top.isChecked()
        cfg.compact_transparent = self.transparent.isChecked()
        cfg.compact_opacity = self.opacity.value()
        cfg.overlay_font_size = self.size.value()
        self._refresh()
        self.changed.emit()

    def _refresh(self) -> None:
        self._mic_row.setEnabled(self.cfg.source == "mic")
        self.original.setEnabled(self.cfg.translate)
        self.gpu.setEnabled(self.cfg.translate and self.source.isEnabled())
        self._opacity_row.setEnabled(self.cfg.compact_transparent)
