import pytest

from voxbridge.livetext import clean, settled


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
