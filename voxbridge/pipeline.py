"""Chaîne complète : capture -> reconnaissance -> découpage -> traduction.

Trois fils d'exécution : PortAudio enregistre, `_run` reconnaît la parole et
`_translate_loop` traduit les phrases terminées. Une étape lente ne bloque
jamais la précédente : rien n'est perdu, au pire le français arrive plus tard.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .audio import SAMPLE_RATE, AudioError, Capture
from .captions import CaptionSplitter
from .config import Config
from .livetext import clean, settled
from .recognizer import Recognizer, RecognizerError
from .translate import TranslationError, Translator

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Event:
    # loading | listening | partial | caption | level | delay | error | stopped
    # | translator (chargement à la volée : text = "loading", "ready" ou "failed", avec le message)
    kind: str
    text: str = ""
    translation: str = ""
    value: float = 0.0


class Pipeline:
    SILENCE_AFTER = 0.2  # sans bloc audio pendant ce délai, on considère que c'est un silence
    RECONNECT = 6.0
    IDLE_REOPEN = 5.0
    MAX_DELAY = 1.5  # au-delà, on ne traduit plus les phrases en cours pour rattraper
    RESET_AFTER = 600.0

    def __init__(self, config: Config, emit: Callable[[Event], None], capture=None) -> None:
        self._config = config
        self._emit = emit
        self._capture = capture or Capture(config.source, config.device_name)
        self._splitter = CaptionSplitter()
        self._translator: Translator | None = None
        self._translating = config.translate  # modifiable pendant l'écoute
        self._ready = threading.Event()  # traducteur prêt, ou son chargement a échoué
        self._loading = False
        self._jobs: queue.Queue[str | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._partial = ""
        self._idle = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="pipeline", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout)

    def set_translate(self, on: bool) -> None:
        """Active ou coupe la traduction pendant l'écoute. Au premier besoin, le traducteur se
        charge en arrière-plan ; d'ici là, les phrases attendent leur traduction."""
        if on and self._translator is None and not self._loading and self._thread.is_alive():
            self._loading = True
            self._ready.clear()  # avant d'envoyer des phrases : elles attendront le traducteur
            self._translating = True
            threading.Thread(target=self._load_translator, name="translator", daemon=True).start()
        else:
            self._translating = on

    def _load_translator(self) -> None:
        self._emit(Event("translator", "loading"))
        try:
            translator = Translator(self._config.use_gpu, self._stop.is_set)
        except TranslationError as exc:
            log.error("%s", exc)
            self._translating = False
            self._emit(Event("translator", "failed", str(exc)))
        else:
            self._translator = translator
            if self._stop.is_set():
                translator.close()
            else:
                self._emit(Event("translator", "ready"))
        finally:
            self._loading = False
            self._ready.set()

    def _run(self) -> None:
        try:
            self._emit(Event("loading"))
            if self._translating:
                self._translator = Translator(self._config.use_gpu, self._stop.is_set)
            self._ready.set()
            self._worker = threading.Thread(target=self._translate_loop, name="translate", daemon=True)
            self._worker.start()
            recognizer = Recognizer()
            if not self._stop.is_set():
                self._emit(Event("listening", self._capture.start()))
                self._listen(recognizer)
        except (AudioError, RecognizerError, TranslationError) as exc:
            log.error("%s", exc)
            self._emit(Event("error", str(exc)))
        except Exception as exc:
            log.exception("Erreur inattendue")
            self._emit(Event("error", f"Erreur inattendue : {exc}"))
        finally:
            self._capture.stop()
            if self._worker:
                self._jobs.put(None)  # les phrases déjà entendues sont traduites avant l'arrêt
                self._worker.join(60)
            self._ready.wait(60)  # un chargement en cours se termine avant de tout fermer
            if self._translator:
                self._translator.close()
            self._emit(Event("stopped"))

    def _listen(self, recognizer: Recognizer) -> None:
        text, quiet, elapsed = "", 0.0, 0.0
        while not self._stop.is_set():
            block = self._next_block()
            duration = len(block) / SAMPLE_RATE
            elapsed += duration
            self._emit(Event("level", value=float(np.abs(block).max(initial=0.0))))

            updated = recognizer.feed(block)
            quiet = 0.0 if updated != text else quiet + duration
            text = updated
            self._publish(text, quiet)

            if elapsed > self.RESET_AFTER and quiet > 5.0:
                recognizer.reset()
                self._splitter.reset()
                text, elapsed = "", 0.0

        while not self._capture.blocks.empty():
            recognizer.feed(self._capture.blocks.get())
        self._publish(recognizer.finish(), math.inf)

    def _next_block(self) -> np.ndarray:
        blocks = self._capture.blocks
        try:
            first = blocks.get(timeout=self.SILENCE_AFTER)
        except queue.Empty:
            self._idle += self.SILENCE_AFTER
            if not self._capture.is_active() or self._idle >= self.IDLE_REOPEN:
                self._reopen()
            # Windows n'envoie rien quand le PC est muet. Ce silence de remplacement
            # permet au modèle de rendre les derniers mots.
            return np.zeros(int(SAMPLE_RATE * self.SILENCE_AFTER), dtype=np.float32)
        self._idle = 0.0
        waiting = [first]
        while len(waiting) < 20 and not blocks.empty():
            waiting.append(blocks.get())
        return np.concatenate(waiting)

    def _reopen(self) -> None:
        """Reprend sur la sortie audio actuelle.

        Utile si le casque est débranché, mais aussi si le son a basculé vers une
        autre sortie : l'ancienne reste alors ouverte et muette, sans erreur.
        """
        self._idle = 0.0
        deadline = time.monotonic() + self.RECONNECT
        while True:
            self._capture.stop()
            try:
                self._emit(Event("listening", self._capture.start()))
                return
            except AudioError:
                if time.monotonic() > deadline or self._stop.wait(0.5):
                    raise

    def _publish(self, text: str, quiet: float) -> None:
        finished, partial = self._splitter.feed(text, quiet)
        for caption in finished:
            english = clean(caption)
            if not english:
                continue
            if self._translating:
                self._jobs.put(english)
            else:
                self._emit(Event("caption", english))
        english = clean(settled(partial, quiet))
        if finished or english != self._partial:
            delay = self._capture.blocks.qsize() * Capture.BLOCK_SECONDS
            self._emit(Event("delay", value=delay + self._jobs.qsize()))
            self._emit(Event("partial", english))
        self._partial = english

    def _translate_loop(self) -> None:
        while (english := self._jobs.get()) is not None:
            self._ready.wait()
            if self._translator is None:  # chargement raté : la phrase reste en anglais
                self._emit(Event("caption", english))
                continue
            try:
                french = self._translator(english)
            except TranslationError as exc:
                log.warning("Phrase non traduite : %s", exc)
                french = ""  # la phrase reste affichée en anglais
            self._emit(Event("caption", english, french))
