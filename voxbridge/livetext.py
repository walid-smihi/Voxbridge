"""Texte en direct lisible : sans hésitations ni bégaiements."""

from __future__ import annotations

import re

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
