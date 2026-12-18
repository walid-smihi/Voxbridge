import numpy as np

from voxbridge.audio import SAMPLE_RATE, Converter


def test_stereo_48k_becomes_mono_16k_across_blocks():
    time = np.arange(48_000) / 48_000
    tone = (np.sin(2 * np.pi * 440 * time) * 16_000).astype(np.int16)
    stereo = np.repeat(tone, 2).tobytes()
    convert = Converter(48_000, 2)
    blocks = [convert(stereo[i : i + 9600]) for i in range(0, len(stereo), 9600)]
    audio = np.concatenate(blocks)

    assert abs(len(audio) - SAMPLE_RATE) < 400
    spectrum = np.abs(np.fft.rfft(audio))
    assert abs(np.argmax(spectrum) * SAMPLE_RATE / len(audio) - 440) < 3


def test_loudest_negative_sample_is_not_silent():
    audio = Converter(16_000, 1)(np.full(1600, -32768, dtype=np.int16).tobytes())
    assert np.abs(audio).max() > 0.9
