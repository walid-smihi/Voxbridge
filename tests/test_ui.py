import pytest
from PySide6.QtWidgets import QApplication

from voxbridge import config, downloads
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
    assert window._body.currentIndex() == 0  # écran d'accueil
    window._handle(Event("caption", "a < b & c", "a < b et c"))
    assert window._body.currentIndex() == 1
    assert "a < b et c" in window._history.toPlainText()
    assert "a < b & c" in window._history.toPlainText()

    window._open_settings()
    window._settings.original.click()
    assert "a < b & c" not in window._history.toPlainText()
    assert config.load().show_original is False

    target = tmp_path / "out.txt"
    monkeypatch.setattr(main_window.QFileDialog, "getSaveFileName", lambda *_: (str(target), ""))
    window._save.click()
    assert target.read_text(encoding="utf-8").endswith("a < b et c\na < b & c\n")


def test_error_stays_visible_after_the_stop(window):
    window._handle(Event("error", "Micro introuvable"))
    window._handle(Event("stopped"))
    assert window._error.isVisible()
    assert window._start.text() == "Démarrer"
    assert window._pill.text() == "Écoute interrompue"


def test_source_is_shared_between_footer_and_settings(window):
    window._source.group.button(1).click()
    assert window.cfg.source == "mic"
    window._open_settings()
    assert window._settings.source.current() == 1


def test_compact_mode_replaces_the_window(window):
    window._enter_compact()
    assert window._compact.isVisible() and not window.isVisible()
    window._compact.close()  # Alt+F4 ramène à la fenêtre complète
    assert window.isVisible() and not window._compact.isVisible()


def test_compact_hugs_the_text_and_grows_upwards(window):
    window._enter_compact()
    compact = window._compact
    compact._running = True
    compact._controls.hide()
    window._handle(Event("caption", "Yes", "Oui"))
    short, bottom = compact.width(), compact.geometry().bottom()
    window._handle(Event("caption", "A much longer sentence " * 12, "Une phrase bien plus longue " * 12))
    assert compact.width() > short
    assert compact.width() <= compact._max_width
    assert compact.geometry().bottom() == bottom


def test_transparent_mode_and_settings_stay_in_sync(window):
    window._open_settings()
    window._enter_compact()
    window._compact._transparent.click()
    assert window.cfg.compact_transparent
    assert window._settings.transparent.isChecked()
    assert window._compact._current.graphicsEffect() is not None
    window._settings.transparent.click()
    assert window._compact._current.graphicsEffect() is None
    assert config.load().compact_transparent is False


def test_compact_has_its_full_width_on_first_display(window):
    # Avant le correctif, la largeur était mesurée fenêtre cachée : 120 px, texte écrasé.
    window._enter_compact()
    QApplication.processEvents()
    compact = window._compact
    assert compact.width() >= compact.MIN_WIDTH
    assert compact.height() < 120  # une seule ligne : rien n'est replié mot par mot


def test_english_is_live_and_french_follows_per_sentence(window):
    window._enter_compact()
    window._handle(Event("partial", "It's raining cats"))
    assert window._live_text.text() == "It's raining cats"
    assert window._compact._previous.text() == "It's raining cats"
    window._handle(Event("caption", "It's raining cats and dogs.", "Il pleut à verse."))
    window._handle(Event("partial", ""))
    assert window._compact._current.text() == "Il pleut à verse."
    assert "Il pleut à verse." in window._history.toPlainText()
