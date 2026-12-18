import pytest
from PySide6.QtWidgets import QApplication

from voxbridge import downloads
from voxbridge.pipeline import Event
from voxbridge.ui import main_window, theme


@pytest.fixture(scope="module")
def app():
    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(theme.STYLE)
    return app


@pytest.fixture
def window(app, monkeypatch):
    monkeypatch.setattr(downloads, "missing", lambda translation=True: [])
    window = main_window.MainWindow()
    window.show()
    yield window
    window.close()


def test_first_launch_shows_setup(app):
    window = main_window.MainWindow()
    assert window._stack.currentIndex() == 0


def test_captions_are_shown_and_saved(window, tmp_path, monkeypatch):
    window._handle(Event("caption", "a < b & c", "a < b et c"))
    assert "a < b et c" in window._history.toPlainText()
    assert "a < b & c" in window._history.toPlainText()
    window._original.click()
    assert "a < b & c" not in window._history.toPlainText()

    target = tmp_path / "out.txt"
    monkeypatch.setattr(main_window.QFileDialog, "getSaveFileName", lambda *_: (str(target), ""))
    window._save.click()
    assert target.read_text(encoding="utf-8").endswith("a < b et c\na < b & c\n")


def test_error_stays_visible_after_the_stop(window):
    window._handle(Event("error", "Micro introuvable"))
    window._handle(Event("stopped"))
    assert window._error.isVisible()
    assert window._start.text() == "Démarrer"


def test_overlay_grows_upwards(window):
    window._float.setChecked(True)
    bottom = window._overlay.geometry().bottom()
    window._handle(Event("partial", "Une phrase longue " * 20))
    assert window._overlay.geometry().bottom() == bottom
    window._overlay.close()
    assert not window._float.isChecked()
