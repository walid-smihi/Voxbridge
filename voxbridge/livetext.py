"""Texte en direct lisible : sans bégaiements, et une traduction qui ne se réécrit pas."""

from __future__ import annotations

import re
from collections.abc import Callable

FILLERS = {"uh", "um", "uhm", "umm", "erm", "er", "ah", "hmm", "mm", "mhm"}
# Mots qu'on répète exprès : insistance, onomatopées, tournures correctes (« had had »).
INTENTIONAL = {
    "very", "really", "so", "no", "yes", "yeah", "yep", "never", "bye", "ha", "haha", "go",
    "more", "much", "again", "far", "long", "over", "round", "on", "oh", "please", "hey", "wait",
    "come", "now", "had", "that", "knock", "run", "hurry", "help", "stop", "okay", "ok", "well",
    "dear", "tick", "tock", "boo", "hip", "choo", "blah", "la", "na", "da", "yo", "wow", "quick",
    "step", "little", "bit", "faster", "higher", "louder", "work", "money", "baby", "bang", "boom",
}  # fmt: skip
SENTENCE_END = (".", "!", "?")
CLAUSE_END = (",", ";", ":", *SENTENCE_END)


def _core(word: str) -> str:
    return re.sub(r"[^\w']", "", word).lower()


def clean(text: str) -> str:
    """Retire hésitations, faux départs et répétitions accidentelles.

    Une répétition est gardée si tous ses mots sont des mots d'insistance, ou si une
    fin de phrase la sépare (« Run! Run! »). Sinon (« I I think », « the, the »), elle saute.
    """
    words = []
    for word in text.split():
        core = _core(word)
        if core in FILLERS or (word.endswith("-") and len(core) <= 4):
            if words and word[-1] in CLAUSE_END and words[-1][-1] not in CLAUSE_END:
                words[-1] += word[-1]  # garder la ponctuation portée par le mot retiré
            continue
        words.append(word)

    result: list[str] = []
    i = 0
    while i < len(words):
        for size in (3, 2, 1):
            phrase, before = words[i : i + size], result[-size:]
            if len(phrase) < size or len(before) < size:
                continue
            if [_core(w) for w in phrase] != [_core(w) for w in before]:
                continue
            if before[-1].endswith(SENTENCE_END) or all(_core(w) in INTENTIONAL for w in phrase):
                continue
            # Répétition accidentelle : on garde la première, avec la ponctuation finale de la seconde.
            if phrase[-1][-1] in CLAUSE_END:
                result[-1] = result[-1].rstrip(",;:") + phrase[-1][-1]
            elif result[-1][-1] == ",":
                result[-1] = result[-1][:-1]
            i += size
            break
        else:
            result.append(words[i])
            i += 1
    return " ".join(result)


def settled(text: str, quiet: float) -> str:
    """Le dernier mot peut être incomplet (« Americ ») tant que la voix continue."""
    return text if quiet >= 0.3 else text.rpartition(" ")[0]


class LiveTranslation:
    """Traduit une phrase en cours par propositions, chacune une seule fois.

    Le français affiché ne fait que s'allonger, comme un sous-titre de télévision :
    retraduire la phrase à chaque mot changeait sans cesse le début du texte.
    """

    CHUNK = 9  # mots, quand la phrase n'a pas de ponctuation
    MIN_CLAUSE = 3

    def __init__(self, translate: Callable[[str], str]) -> None:
        self._translate = translate
        self.reset()

    def reset(self) -> None:
        self._done = 0
        self._parts: list[str] = []

    @property
    def text(self) -> str:
        return " ".join(self._parts)

    def update(self, english: str) -> str:
        words = english.split()
        while True:
            pending = words[self._done :]
            cut = next(
                (
                    i + 1
                    for i, word in enumerate(pending)
                    if word.endswith(CLAUSE_END) and i + 1 >= self.MIN_CLAUSE
                ),
                None,
            )
            if cut is None and len(pending) >= self.CHUNK + 2:
                cut = self.CHUNK  # deux mots de marge : la fin peut encore changer
            if cut is None:
                return self.text
            self._commit(pending[:cut])

    def finish(self, english: str) -> str:
        words = english.split()
        if len(words) < self._done:  # le nettoyage a raccourci la phrase : on repart de zéro
            self.reset()
        if words[self._done :]:
            self._commit(words[self._done :])
        result = self.text
        self.reset()
        return result

    def _commit(self, chunk: list[str]) -> None:
        english = " ".join(chunk)
        french = self._translate(english).strip()
        continuing = self._parts and not self._parts[-1].endswith(SENTENCE_END)
        if french and continuing and english[0].islower():
            french = french[0].lower() + french[1:]
        if french.endswith(".") and not english.endswith(SENTENCE_END):
            french = french[:-1]  # un morceau de phrase ne finit pas par un point
        self._parts.append(french)
        self._done += len(chunk)
