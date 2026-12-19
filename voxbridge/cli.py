"""Ligne de commande. Sans argument, ouvre la fenêtre."""

from __future__ import annotations

import argparse
import logging
import logging.handlers
import math
import sys
import threading
import wave

from . import __version__, config, downloads, paths


def _setup_logs() -> None:
    handler = logging.handlers.RotatingFileHandler(
        paths.log_file(), maxBytes=500_000, backupCount=1, encoding="utf-8"
    )
    logging.basicConfig(
        level=logging.INFO, handlers=[handler], format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )


def _progress(received: int, total: int) -> None:
    if sys.stdout is None:  # exécutable sans console
        return
    message = f"{received / 1e6:.0f} / {total / 1e6:.0f} Mo" if total else "décompression..."
    print(f"\r  {message:<24}", end="", flush=True)


def _setup(_args) -> int:
    for package in downloads.missing():
        print(package.label)
        downloads.install(package, _progress)
        print()
    print("Tout est prêt.")
    return 0


def _listen(args) -> int:
    from .pipeline import Pipeline

    cfg = config.load()
    cfg.translate = not args.no_translation
    cfg.source = "loopback" if args.mic is None else "mic"
    cfg.device_name = args.mic or ""
    stopped = threading.Event()
    failed = threading.Event()

    def emit(event) -> None:
        if event.kind == "caption":
            print("\n  ".join(filter(None, (event.translation, event.text))), flush=True)
        elif event.kind == "listening":
            print(f"Écoute : {event.text} (Ctrl+C pour arrêter)", file=sys.stderr)
        elif event.kind == "error":
            failed.set()
            print(event.text, file=sys.stderr)
        elif event.kind == "stopped":
            stopped.set()

    pipeline = Pipeline(cfg, emit)
    pipeline.start()
    try:
        while not stopped.wait(0.2):
            pass
    except KeyboardInterrupt:
        pipeline.stop()
        stopped.wait(15)
    return int(failed.is_set())


def _devices(_args) -> int:
    from .audio import list_microphones

    for device in list_microphones():
        print(device.name)
    return 0


def _file(args) -> int:
    """Transcrit un WAV. La CI s'en sert pour tester l'exécutable avant publication."""
    from .audio import Converter
    from .captions import CaptionSplitter
    from .livetext import clean
    from .recognizer import Recognizer
    from .translate import Translator

    recognizer, splitter = Recognizer(), CaptionSplitter()
    translate = None if args.no_translation else Translator(gpu=config.load().use_gpu)
    with wave.open(args.wav) as wav:
        if wav.getsampwidth() != 2:
            print("Le fichier doit être un WAV 16 bits.", file=sys.stderr)
            return 2
        convert = Converter(wav.getframerate(), wav.getnchannels())
        while data := wav.readframes(wav.getframerate()):
            recognizer.feed(convert(data))
    captions, _ = splitter.feed(recognizer.finish(), quiet=math.inf)
    captions = [english for english in map(clean, captions) if english]
    if translate:
        try:
            lines, previous = [], ""
            for caption in captions:
                lines.append(f"{translate(caption, previous)}\n  {caption}")
                previous = caption
            captions = lines
        finally:
            translate.close()
    output = "\n".join(captions) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8") as file:
            file.write(output)
    else:
        print(output, end="")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # None dans l'exécutable sans console
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="voxbridge", description="Sous-titres et traduction en direct.")
    parser.add_argument("--version", action="version", version=f"VoxBridge {__version__}")
    commands = parser.add_subparsers(dest="command")

    setup = commands.add_parser("setup", help="télécharge les modèles")
    setup.set_defaults(run=_setup)

    listen = commands.add_parser("listen", help="sous-titre dans le terminal")
    listen.add_argument("--mic", nargs="?", const="", metavar="NOM", help="écoute un micro au lieu du PC")
    listen.set_defaults(run=_listen)

    devices = commands.add_parser("devices", help="liste les micros")
    devices.set_defaults(run=_devices)

    file = commands.add_parser("file", help="transcrit un fichier WAV")
    file.add_argument("wav")
    file.add_argument("--output", help="fichier texte de sortie")
    file.set_defaults(run=_file)

    for command in (listen, file):
        command.add_argument("--no-translation", action="store_true", help="garde seulement l'anglais")

    args = parser.parse_args(argv)
    _setup_logs()
    if args.command is None:
        from .ui.app import run

        return run()
    try:
        return args.run(args)
    except (RuntimeError, OSError) as exc:  # nos erreurs dérivent de RuntimeError
        logging.getLogger(__name__).error("%s", exc)
        print(exc, file=sys.stderr)
        return 1
