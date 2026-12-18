import math

from voxbridge.captions import CaptionSplitter


def play(steps):
    splitter, captions = CaptionSplitter(), []
    partial = ""
    for text, quiet in steps:
        finished, partial = splitter.feed(text, quiet)
        captions += finished
    return captions, partial


def test_sentence_ends_once_the_next_one_starts():
    assert play([("It works.", 0), ("It works. Now", 0)]) == (["It works."], "Now")


def test_pause_ends_the_caption_and_late_period_is_dropped():
    text = "Ask what you can do for your country"
    assert play([(text, 0), (text, 1.0), (text + ". And", 0)]) == ([text], "And")


def test_short_fragment_waits_longer():
    assert play([("ask not", 1.0)]) == ([], "ask not")
    assert play([("ask not", 2.0)]) == (["ask not"], "")


def test_abbreviations_and_decimals_do_not_split():
    assert play([("Mr. Smith paid 3.5 dollars", 0)]) == ([], "Mr. Smith paid 3.5 dollars")


def test_long_speech_is_split_without_losing_words():
    text = " ".join(f"word{i}" for i in range(200))
    steps = [(text[:end], 0) for end in range(1, len(text), 17)] + [(text, math.inf)]
    captions, partial = play(steps)
    assert " ".join(captions) == text
    assert partial == ""
    assert max(map(len, captions)) <= CaptionSplitter.MAX_CHARS
