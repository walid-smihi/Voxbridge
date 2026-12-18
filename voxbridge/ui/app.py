"""Lancement de l'interface."""

from __future__ import annotations

import sys

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from .. import paths
from . import theme
from .main_window import MainWindow


def run() -> int:
    if sys.platform == "win32":
        import ctypes

        # Sans cet identifiant, la barre des tâches montre l'icône de Python.
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("walid-smihi.VoxBridge")
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    theme.load_fonts()
    app.setStyleSheet(theme.STYLE)
    app.setWindowIcon(QIcon(str(paths.asset("icon.png"))))
    window = MainWindow()
    window.show()
    return app.exec()
