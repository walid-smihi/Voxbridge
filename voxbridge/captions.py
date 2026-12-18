"""Découpe le texte continu du modèle en sous-titres lisibles."""

from __future__ import annotations

import re

_SENTENCE_END = re.compile(r"[.!?][\"']?(?=\s)")
_ABBREVIATION = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|St|vs|etc|[A-Z])\.$")
_JUNK = " ,.;:!?"


class CaptionSplitter:
    """Un sous-titre se termine à la fin d'une phrase, après une pause, ou s'il est trop long.

    Le découpage porte sur le texte seul : l'audio, lui, n'est jamais coupé.
    """

    PAUSE = 1.0  # secondes sans nouveau mot
    SHORT = 25  # sous cette longueur, on attend deux fois plus : c'est rarement une phrase
    MAX_CHARS = 140

    def __init__(self) -> None:
        self._done = 0

    def reset(self) -> None:
        self._done = 0

    def feed(self, text: str, quiet: float) -> tuple[list[str], str]:
        """Renvoie les sous-titres terminés et celui en cours."""
        finished = []
        while (end := self._boundary(text[self._done :])) is not None:
            self._take(text, self._done + end, finished)
        short = len(text) - self._done < self.SHORT
        if quiet >= self.PAUSE * (2 if short else 1):
            self._take(text, len(text), finished)
        return finished, text[self._done :].lstrip(_JUNK)

    def _take(self, text: str, end: int, finished: list[str]) -> None:
        # Un point qui arrive après la pause appartient à la phrase déjà affichée.
        caption = text[self._done : end].lstrip(_JUNK).rstrip()
        self._done = end
        if caption:
            finished.append(caption)

    def _boundary(self, pending: str) -> int | None:
        for match in _SENTENCE_END.finditer(pending):
            if not _ABBREVIATION.search(pending[: match.end()]):
                return match.end()
        if len(pending) > self.MAX_CHARS:
            window = pending[: self.MAX_CHARS]
            comma = window.rfind(", ")
            if comma > self.MAX_CHARS // 2:
                return comma + 1
            space = window.rfind(" ")
            return space if space > 0 else self.MAX_CHARS
        return None
