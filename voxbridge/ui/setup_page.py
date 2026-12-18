"""Premier lancement : téléchargement des modèles."""

from __future__ import annotations

import logging
import threading

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget

from .. import downloads

log = logging.getLogger(__name__)


class SetupPage(QWidget):
    finished = Signal()
    skipped = Signal()
    _progressed = Signal(str, int, int)
    _failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        title = QLabel("Encore une étape")
        title.setObjectName("title")
        self._summary = QLabel()
        self._summary.setObjectName("muted")
        self._summary.setWordWrap(True)
        self._status = QLabel()
        self._error = QLabel(objectName="error", wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self._bar = QProgressBar()
        self._bar.setTextVisible(False)
        self._button = QPushButton("Télécharger")
        self._button.setObjectName("primary")
        self._button.clicked.connect(self._start)

        column = QWidget()
        column.setFixedWidth(460)
        inner = QVBoxLayout(column)
        inner.setSpacing(14)
        for widget in (title, self._summary, self._bar, self._status, self._error):
            inner.addWidget(widget)
        self._skip = QPushButton("Continuer en anglais seulement", objectName="quiet")
        self._skip.clicked.connect(self.skipped)
        buttons = QHBoxLayout()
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
        for widget in (self._bar, self._status, self._error):
            widget.hide()
        self._button.setText("Télécharger")
        self._button.setEnabled(True)
        self._skip.setVisible(downloads.SPEECH not in packages)

    def _start(self) -> None:
        self._button.setEnabled(False)
        self._skip.hide()
        self._error.hide()
        threading.Thread(target=self._download, name="download", daemon=True).start()

    def _download(self) -> None:
        try:
            for package in downloads.missing():
                last = -1

                def progress(received: int, total: int, label=package.label) -> None:
                    nonlocal last
                    percent = received * 100 // total if total else 100
                    if percent != last or not total:
                        last = percent
                        self._progressed.emit(label, received // 1_000_000, total // 1_000_000)

                downloads.install(package, progress)
        except (downloads.DownloadError, OSError) as exc:
            log.error("%s", exc)
            self._failed.emit(str(exc))
        else:
            self.finished.emit()

    def _show_progress(self, label: str, received: int, total: int) -> None:
        self._bar.show()
        self._status.show()
        self._bar.setRange(0, total)  # un total de 0 affiche une attente animée
        self._bar.setValue(received)
        detail = f"{received} sur {total} Mo" if total else "installation"
        self._status.setText(f"{label} : {detail}")

    def _show_error(self, message: str) -> None:
        self._bar.hide()
        self._status.hide()
        self._error.setText(message)
        self._error.show()
        self._skip.setVisible(downloads.SPEECH.is_installed())
        self._button.setText("Réessayer")
        self._button.setEnabled(True)
