"""Premier lancement : téléchargement des modèles."""

from __future__ import annotations

import logging
import threading

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from .. import downloads
from .widgets import Waveform

log = logging.getLogger(__name__)


class SetupPage(QWidget):
    finished = Signal()
    skipped = Signal()
    _progressed = Signal(str, int, int, float)
    _failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self._arch = Waveform(bars=31, arch=True, height=120, bar=7)
        self._arch.setFixedWidth(380)
        self._arch.set_progress(0.0)
        title = QLabel("Encore une étape", objectName="hero", alignment=Qt.AlignmentFlag.AlignCenter)
        self._summary = QLabel(objectName="muted", wordWrap=True, alignment=Qt.AlignmentFlag.AlignCenter)
        self._status = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self._error = QLabel(
            objectName="error",
            wordWrap=True,
            alignment=Qt.AlignmentFlag.AlignCenter,
            textFormat=Qt.TextFormat.PlainText,
        )
        self._button = QPushButton("Télécharger les modèles", objectName="primary")
        self._button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._button.clicked.connect(self._start)
        self._skip = QPushButton("Continuer en anglais seulement", objectName="quiet")
        self._skip.clicked.connect(self.skipped)

        column = QWidget()
        column.setFixedWidth(480)
        inner = QVBoxLayout(column)
        inner.setSpacing(0)
        inner.addWidget(self._arch, 0, Qt.AlignmentFlag.AlignHCenter)
        inner.addSpacing(26)
        inner.addWidget(title)
        inner.addSpacing(10)
        for widget in (self._summary, self._status, self._error):
            inner.addWidget(widget)
            inner.addSpacing(10)
        inner.addSpacing(10)
        buttons = QHBoxLayout()
        buttons.setSpacing(10)
        buttons.addStretch()
        buttons.addWidget(self._button)
        buttons.addWidget(self._skip)
        buttons.addStretch()
        inner.addLayout(buttons)
        layout = QVBoxLayout(self)
        layout.addWidget(column, alignment=Qt.AlignmentFlag.AlignCenter)

        self._progressed.connect(self._show_progress)
        self._failed.connect(self._show_error)
        self.refresh()

    def refresh(self) -> None:
        packages = downloads.missing()
        size = sum(package.size_mb for package in packages)
        self._summary.setText(
            f"VoxBridge a besoin de ses modèles, soit environ {size} Mo à télécharger. "
            "Ensuite, tout fonctionne sans Internet et le son ne quitte jamais ce PC."
        )
        for widget in (self._status, self._error):
            widget.hide()
        self._arch.set_progress(0.0)
        self._button.setText("Télécharger les modèles")
        self._button.show()
        self._skip.setVisible(downloads.SPEECH not in packages)

    def _start(self) -> None:
        self._button.hide()
        self._skip.hide()
        self._error.hide()
        threading.Thread(target=self._download, name="download", daemon=True).start()

    def _download(self) -> None:
        packages = downloads.missing()
        total_mb = sum(package.size_mb for package in packages) or 1
        done_mb = 0
        try:
            for package in packages:
                last = -1

                def progress(received: int, total: int, label=package.label, before=done_mb) -> None:
                    nonlocal last
                    percent = received * 100 // total if total else 100
                    if percent != last or not total:
                        last = percent
                        overall = (before + received / 1e6) / total_mb if total else (before + 1) / total_mb
                        self._progressed.emit(label, received // 1_000_000, total // 1_000_000, overall)

                downloads.install(package, progress)
                done_mb += package.size_mb
        except (downloads.DownloadError, OSError) as exc:
            log.error("%s", exc)
            self._failed.emit(str(exc))
        else:
            self.finished.emit()

    def _show_progress(self, label: str, received: int, total: int, overall: float) -> None:
        self._status.show()
        self._arch.set_progress(min(1.0, overall))
        detail = f"{received} sur {total} Mo" if total else "installation"
        self._status.setText(f"{label} : {detail}")
        self._arch.setAccessibleDescription(f"Téléchargement à {overall:.0%}")

    def _show_error(self, message: str) -> None:
        self._status.hide()
        self._error.setText(message)
        self._error.show()
        self._skip.setVisible(downloads.SPEECH.is_installed())
        self._button.setText("Réessayer")
        self._button.show()
