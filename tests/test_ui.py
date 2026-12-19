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


def test_french_only_shows_no_english_and_keeps_the_previous_sentence(window):
    window.cfg.show_original = False
    window._enter_compact()
    compact = window._compact
    window._handle(Event("partial", "It's raining cats"))
    assert not window._live.isVisible()
    assert "raining" not in compact._previous.text() + compact._current.text()
    window._handle(Event("caption", "It's raining cats and dogs.", "Il pleut à verse."))
    window._handle(Event("partial", "Take an umbrella"))
    assert (compact._previous.text(), compact._current.text()) == ("", "Il pleut à verse.")
    window._handle(Event("caption", "Take an umbrella.", "Prends un parapluie."))
    assert compact._previous.text() == "Il pleut à verse."
    assert compact._current.text() == "Prends un parapluie."


def test_finished_sentence_slides_up_then_settles(window, app):
    window.cfg.show_original = False
    window._enter_compact()
    compact = window._compact
    window._handle(Event("caption", "One.", "Un."))
    window._handle(Event("caption", "Two.", "Deux."))
    assert compact._ghost.isVisible() and not compact._ghost.pixmap.isNull()
    compact._shift.setCurrentTime(compact.SHIFT_MS)
    app.processEvents()
    assert not compact._ghost.isVisible()
    assert "transparent" not in compact._previous.styleSheet()
    assert compact._previous.text() == "Un." and compact._current.text() == "Deux."


def test_mode_is_chosen_from_the_main_window(window):
    window._mode.group.button(0).click()
    assert (window.cfg.translate, config.load().translate) == (False, False)
    window._mode.group.button(1).click()
    assert window.cfg.translate and not window.cfg.show_original
    window._open_settings()
    assert window._settings.translate.isChecked() and not window._settings.original.isChecked()
    window._mode.group.button(2).click()
    assert window._settings.original.isChecked()


def test_mode_changes_while_listening_reach_the_pipeline(window):
    class Running:
        def __init__(self):
            self.translate = []

        def set_translate(self, on):
            self.translate.append(on)

        def stop(self):
            pass

    window._pipeline = running = Running()
    window._mode.group.button(0).click()
    window._compact._mode.group.button(1).click()  # depuis les sous-titres flottants
    assert running.translate[-2:] == [False, True]
    assert window._mode.current() == 1 and not window.cfg.show_original
    window._pipeline = None


def test_hovered_compact_keeps_its_buttons_still(window, monkeypatch):
    window.cfg.translate = False
    window._enter_compact()
    compact = window._compact
    compact._running = True
    compact.set_text("", "Short.")
    monkeypatch.setattr(compact, "underMouse", lambda: True)
    compact.enterEvent(None)
    width, button = compact.width(), compact._expand.mapToGlobal(compact._expand.rect().center())
    compact.set_text("Short.", "A much longer sentence that would normally make the window wider and wider.")
    assert compact.width() == width  # la phrase passe à la ligne au lieu d'élargir la fenêtre
    assert compact._expand.mapToGlobal(compact._expand.rect().center()) == button
    monkeypatch.setattr(compact, "underMouse", lambda: False)
    compact._hide_controls()
    assert compact._frozen_width is None and compact._controls.isHidden()
