import queue
import threading
import time

import numpy as np
import pytest

from voxbridge import pipeline
from voxbridge.audio import AudioError
from voxbridge.config import Config
from voxbridge.pipeline import Event, Pipeline


class FakeCapture:
    BLOCK_SECONDS = 0.05

    def __init__(self, failures=0):
        self.blocks = queue.Queue()
        self.active = False
        self.starts = 0
        self.failures = failures

    def start(self):
        self.starts += 1
        if self.starts > 1 and self.failures:
            self.failures -= 1
            raise AudioError("absent")
        self.active = True
        return f"sortie {self.starts}"

    def is_active(self):
        return self.active

    def stop(self):
        self.active = False


class FakeTranslator:
    def __init__(self, gpu=True, cancelled=None):
        pass

    def __call__(self, text):
        return text.upper()

    def close(self):
        pass


class FakeRecognizer:
    """Un mot par bloc sonore, rendu visible seulement après un peu de silence, comme le vrai modèle."""

    def __init__(self):
        self.heard, self.text = 0, ""

    def feed(self, samples):
        self.heard += int((samples > 0).sum())
        if samples[-1] == 0:
            self.text = " ".join(f"word{i}" for i in range(self.heard // 800))
        return self.text

    def finish(self):
        return self.feed(np.zeros(800, dtype=np.float32))

    def reset(self):
        self.heard, self.text = 0, ""


@pytest.fixture
def start(monkeypatch):
    monkeypatch.setattr(pipeline, "Recognizer", FakeRecognizer)
    monkeypatch.setattr(pipeline, "Translator", FakeTranslator)
    monkeypatch.setattr(Pipeline, "SILENCE_AFTER", 0.05)
    running = []

    def run(capture, **settings):
        events = queue.Queue()
        instance = Pipeline(Config(**settings), events.put, capture)
        instance.start()
        running.append(instance)
        return instance, events

    yield run
    for instance in running:
        instance.stop()
        instance.join(5)


def wait(events, kind) -> Event:
    while True:
        event = events.get(timeout=5)
        if event.kind == kind:
            return event


def speak(capture, words):
    for _ in range(words):
        capture.blocks.put(np.ones(800, dtype=np.float32))


def test_last_sentence_appears_even_if_windows_sends_no_more_audio(start):
    capture = FakeCapture()
    _, events = start(capture)
    speak(capture, 6)
    caption = wait(events, "caption")
    assert caption.text == "word0 word1 word2 word3 word4 word5"
    assert caption.translation == caption.text.upper()


def test_no_audio_is_lost_when_recognition_is_late(start):
    capture = FakeCapture()
    speak(capture, 300)
    instance, events = start(capture, translate=False)
    wait(events, "listening")
    instance.stop()
    words = []
    while (event := events.get(timeout=5)).kind != "stopped":
        if event.kind == "caption":
            words += event.text.split()
    assert words == [f"word{i}" for i in range(300)]


def test_stop_works_without_any_sound(start):
    instance, events = start(FakeCapture())
    wait(events, "listening")
    instance.stop()
    instance.join(2)
    wait(events, "stopped")


def test_capture_resumes_after_device_loss(start):
    capture = FakeCapture(failures=2)
    _, events = start(capture)
    wait(events, "listening")
    capture.active = False
    assert wait(events, "listening").text == "sortie 4"


def test_unplugged_device_ends_with_an_error(start, monkeypatch):
    monkeypatch.setattr(Pipeline, "RECONNECT", 0.1)
    capture = FakeCapture(failures=99)
    _, events = start(capture)
    wait(events, "listening")
    capture.active = False
    assert wait(events, "error").text == "absent"
    wait(events, "stopped")


def test_silent_output_is_reopened(start, monkeypatch):
    monkeypatch.setattr(Pipeline, "IDLE_REOPEN", 0.1)
    _, events = start(FakeCapture())
    wait(events, "listening")
    assert wait(events, "listening").text == "sortie 2"


def test_threads_are_released(start):
    instance, events = start(FakeCapture())
    wait(events, "listening")
    instance.stop()
    instance.join(5)
    assert "pipeline" not in {thread.name for thread in threading.enumerate()}


def test_each_sentence_is_translated_once_whole(start):
    capture = FakeCapture()
    _, events = start(capture)
    speak(capture, 3)
    first = wait(events, "caption")
    time.sleep(0.3)  # silence : la phrase se termine
    speak(capture, 2)
    second = wait(events, "caption")
    assert first.translation == first.text.upper()
    assert second.text != first.text


def test_translation_can_be_switched_on_and_off_while_listening(start):
    capture = FakeCapture()
    instance, events = start(capture, translate=False)
    wait(events, "listening")
    speak(capture, 3)
    assert wait(events, "caption").translation == ""
    instance.set_translate(True)
    assert wait(events, "translator").text == "loading"
    assert wait(events, "translator").text == "ready"
    time.sleep(0.3)
    speak(capture, 2)
    caption = wait(events, "caption")
    assert caption.translation == caption.text.upper()
    instance.set_translate(False)
    time.sleep(0.3)
    speak(capture, 4)
    assert wait(events, "caption").translation == ""
