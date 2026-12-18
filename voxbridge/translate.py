"""Traduction anglais -> français hors ligne, avec un pack Argos Translate.

Le pack est lu directement avec CTranslate2. La bibliothèque argostranslate
installerait PyTorch et spaCy, inutiles pour des phrases courtes.
"""

from __future__ import annotations

import re
from pathlib import Path

from . import paths


class TranslationError(RuntimeError):
    pass


class _SentencePiece:
    def __init__(self, model: Path) -> None:
        import sentencepiece

        self._processor = sentencepiece.SentencePieceProcessor(model_file=str(model))

    def encode(self, text: str) -> list[str]:
        return self._processor.encode(text, out_type=str)

    def decode(self, tokens: list[str]) -> str:
        return self._processor.decode_pieces(tokens).replace("▁", " ")


class _Bpe:
    def __init__(self, codes: Path) -> None:
        from sacremoses import MosesDetokenizer, MosesPunctNormalizer, MosesTokenizer

        from ._apply_bpe import BPE

        self._normalizer = MosesPunctNormalizer("en")
        self._tokenizer = MosesTokenizer("en")
        self._detokenizer = MosesDetokenizer("fr")
        with open(codes, encoding="utf-8") as file:
            self._bpe = BPE(file)

    def encode(self, text: str) -> list[str]:
        return self._bpe.segment_tokens(self._tokenizer.tokenize(self._normalizer.normalize(text)))

    def decode(self, tokens: list[str]) -> str:
        return self._detokenizer.detokenize(" ".join(tokens).replace("@@ ", "").split(" "))


def split_sentences(text: str) -> list[str]:
    return [part for part in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", text.strip()) if part]


def is_installed() -> bool:
    return (paths.translation_dir() / "model" / "model.bin").is_file()


class Translator:
    def __init__(self, package: Path | None = None) -> None:
        package = package or paths.translation_dir()
        if not (package / "model" / "model.bin").is_file():
            raise TranslationError("Le pack de traduction n'est pas installé.")
        try:
            import ctranslate2

            if (package / "sentencepiece.model").is_file():
                self._tokenizer = _SentencePiece(package / "sentencepiece.model")
            else:
                self._tokenizer = _Bpe(package / "bpe.model")
            self._model = ctranslate2.Translator(str(package / "model"), device="cpu", inter_threads=1)
        except (OSError, RuntimeError, ValueError) as exc:
            raise TranslationError(f"Pack de traduction illisible ({exc}).") from exc

    def __call__(self, text: str) -> str:
        sentences = split_sentences(text)
        if not sentences:
            return ""
        results = self._model.translate_batch(
            [self._tokenizer.encode(sentence) for sentence in sentences],
            beam_size=2,
            replace_unknowns=True,
            length_penalty=0.2,
        )
        return " ".join(self._tokenizer.decode(result.hypotheses[0]).strip() for result in results)
