"""Reconnaissance vocale en flux continu avec Nemotron Speech Streaming."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import paths
from .audio import SAMPLE_RATE

FILES = ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")


class RecognizerError(RuntimeError):
    pass


def is_installed() -> bool:
    return all((paths.speech_dir() / name).is_file() for name in FILES)


class Recognizer:
    """Texte cumulé depuis le dernier `reset`. Il ne fait que s'allonger."""

    # Le modèle travaille par blocs de 560 ms : ce silence pousse les derniers mots.
    TAIL = np.zeros(int(SAMPLE_RATE * 1.2), dtype=np.float32)

    def __init__(self, folder: Path | None = None) -> None:
        import sherpa_onnx

        folder = folder or paths.speech_dir()
        missing = [name for name in FILES if not (folder / name).is_file()]
        if missing:
            raise RecognizerError("Le modèle de reconnaissance n'est pas installé.")
        encoder, decoder, joiner, tokens = (str(folder / name) for name in FILES)
        try:
            self._model = sherpa_onnx.OnlineRecognizer.from_transducer(
                encoder=encoder,
                decoder=decoder,
                joiner=joiner,
                tokens=tokens,
                num_threads=max(1, min(4, (os.cpu_count() or 2) // 2)),
                # Limite les mots courts oubliés après une pause.
                blank_penalty=1.0,
            )
        except RuntimeError as exc:
            raise RecognizerError(f"Modèle de reconnaissance illisible ({exc}).") from exc
        self.reset()

    def reset(self) -> None:
        """À réserver aux longs silences : le modèle y perd son contexte."""
        self._stream = self._model.create_stream()
        self._stream.accept_waveform(SAMPLE_RATE, self.TAIL[: SAMPLE_RATE // 2])

    def feed(self, samples: np.ndarray) -> str:
        self._stream.accept_waveform(SAMPLE_RATE, samples)
        while self._model.is_ready(self._stream):
            self._model.decode_stream(self._stream)
        return self._model.get_result(self._stream)

    def finish(self) -> str:
        return self.feed(self.TAIL)
