"""Traduction anglais -> français avec Hy-MT2 1.8B (Tencent, Apache 2.0).

Un modèle de langage spécialisé en traduction : il rend le sens des expressions
(« it's raining cats and dogs » -> « il pleut à verse ») au lieu de traduire mot à
mot. Il reçoit la phrase précédente comme contexte. Les consignes sont celles
de la fiche officielle du modèle.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from . import paths
from .llama import LlamaBlocked, LlamaError, LlamaServer, find_servers

log = logging.getLogger(__name__)

PROMPT = (
    "Translate the following text into French. Note that you should only output the translated result "
    "without any additional explanation:\n\n{text}"
)
CONTEXT_PROMPT = (
    "[Background Information]\n{context}\n\nPlease translate the following text into French, taking the "
    "provided background information into consideration.\n\n[Source Text]\n{text}"
)


class TranslationError(RuntimeError):
    pass


def is_installed() -> bool:
    return paths.translation_model().is_file()


def tidy(french: str, english: str) -> str:
    """Une seule ligne, sans les guillemets que le modèle ajoute parfois autour de tout."""
    french = " ".join(french.split())
    for left, right in (('"', '"'), ("«", "»"), ("“", "”")):
        if french.startswith(left) and french.endswith(right) and not english.startswith(('"', "“")):
            french = french[len(left) : -len(right)].strip()
    return french


class Translator:
    def __init__(self, gpu: bool = True, cancelled: Callable[[], bool] = lambda: False) -> None:
        model = paths.translation_model()
        if not model.is_file():
            raise TranslationError("Le modèle de traduction n'est pas installé.")
        servers = find_servers()
        if not servers:
            raise TranslationError("Moteur de traduction absent de cette installation.")
        attempts = [(kind, exe) for kind, exe in servers.items() if gpu or kind == "cpu"]
        self.device = ""
        self._server: LlamaServer | None = None
        blocked = False
        for kind, exe in attempts:
            server = LlamaServer(exe, model, gpu=kind != "cpu")
            try:
                server.start(cancelled)
            except LlamaError as exc:
                log.warning("Traducteur %s indisponible : %s", kind, exc)
                blocked = blocked or isinstance(exc, LlamaBlocked)
                continue
            self._server = server
            self.device = "carte graphique" if kind != "cpu" else "processeur"
            log.info("Traduction sur : %s", self.device)
            return
        if cancelled():
            return
        if blocked:
            raise TranslationError(
                "Windows a bloqué le traducteur (Smart App Control ou un antivirus). "
                "Sans traduction, les sous-titres anglais fonctionnent."
            )
        raise TranslationError("Le traducteur n'a pas pu démarrer. Détails : llama.log")

    def __call__(self, text: str, context: str = "") -> str:
        if not text.strip() or self._server is None:
            return ""
        prompt = CONTEXT_PROMPT.format(context=context, text=text) if context else PROMPT.format(text=text)
        try:
            return tidy(self._server.chat(prompt, max_tokens=4 * len(text.split()) + 32), text)
        except LlamaError as exc:
            raise TranslationError(str(exc)) from exc

    def close(self) -> None:
        if self._server:
            self._server.stop()
