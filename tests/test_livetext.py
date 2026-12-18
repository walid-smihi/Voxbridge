from itertools import pairwise

import pytest

from voxbridge.livetext import LiveTranslation, clean, settled


@pytest.mark.parametrize(
    ("heard", "expected"),
    [
        ("I I think we should go", "I think we should go"),
        ("the the the board is ready", "the board is ready"),
        ("I think I think it works", "I think it works"),
        ("so uh we, um, start now", "so we, start now"),
        ("we wh- we went home", "we went home"),
        ("It is, it is broken.", "It is broken."),
        ("the, the power drops", "the power drops"),
    ],
)
def test_accidental_repetitions_are_removed(heard, expected):
    assert clean(heard) == expected


@pytest.mark.parametrize(
    "intended",
    [
        "It is very very hot",
        "No, no, no, not that one",
        "Go go go!",
        "He had had enough",
        "I know that that is true",
        "Run! Run!",
        "Bye bye",
    ],
)
def test_intentional_repetitions_are_kept(intended):
    assert clean(intended) == intended


def test_unfinished_last_word_waits():
    assert settled("my fellow Americ", 0.0) == "my fellow"
    assert settled("my fellow Americans", 0.5) == "my fellow Americans"


def test_live_translation_only_grows():
    calls = []

    def translate(text):
        calls.append(text)
        return f"[{text.upper()}]"

    live = LiveTranslation(translate)
    sentence = "So the first thing, the controller writes everything to flash before the supply drops"
    words = sentence.split()
    shown = []
    for end in range(1, len(words) + 1):
        shown.append(live.update(" ".join(words[:end])))
    for before, after in pairwise(shown):
        assert after.startswith(before)  # jamais réécrit
    final = live.finish(sentence)
    assert final.startswith(shown[-1])
    assert " ".join(calls) == sentence  # chaque mot traduit exactement une fois


def test_fragment_keeps_lowercase_and_no_period():
    live = LiveTranslation(
        lambda text: {"So we start,": "Alors on commence,"}.get(text, "Le contrôleur écrit.")
    )
    live.update("So we start, the controller writes now")
    assert live.finish("So we start, the controller writes") == "Alors on commence, le contrôleur écrit"
