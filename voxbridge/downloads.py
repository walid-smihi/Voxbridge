"""Téléchargement du modèle de reconnaissance et du pack de traduction."""

from __future__ import annotations

import hashlib
import shutil
import ssl
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import __version__, paths, recognizer, translate

Progress = Callable[[int, int], None]


class DownloadError(RuntimeError):
    pass


def _ssl_context() -> ssl.SSLContext:
    """Certificats du système (magasin Windows), comme un navigateur.

    Python seul ne les lit pas : l'exécutable refusait alors toutes les connexions,
    et un antivirus qui inspecte le HTTPS ajoute son propre certificat à ce magasin.
    """
    try:
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return ssl.create_default_context()


def _explain(exc: OSError) -> str:
    reason = getattr(exc, "reason", exc)
    if isinstance(reason, ssl.SSLCertVerificationError):
        return "Connexion sécurisée refusée : un antivirus ou un proxy bloque peut-être le téléchargement."
    if isinstance(exc, urllib.error.HTTPError):
        return f"Le serveur a répondu {exc.code}. Réessaie plus tard."
    if isinstance(reason, TimeoutError | ConnectionError) or isinstance(exc, TimeoutError):
        return "Connexion interrompue. Vérifie ta connexion Internet et réessaie."
    return f"Téléchargement impossible ({reason})."


@dataclass(frozen=True)
class Package:
    label: str
    url: str
    size_mb: int
    target: Callable[[], Path]
    is_installed: Callable[[], bool]
    sha256: str = ""
    archive: bool = True  # sinon, le fichier téléchargé est le modèle lui-même


SPEECH = Package(
    label="Reconnaissance de l'anglais",
    url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25.tar.bz2",
    size_mb=464,
    target=paths.speech_dir,
    is_installed=recognizer.is_installed,
    sha256="78e2b79fcf7271553a74402a76b771b09ea40117a39566a79f52235b23db6358",
)
TRANSLATION = Package(
    label="Traduction anglais vers français",
    url="https://huggingface.co/tencent/Hy-MT2-1.8B-GGUF/resolve/main/Hy-MT2-1.8B-Q4_K_M.gguf",
    size_mb=1133,
    target=paths.translation_model,
    is_installed=translate.is_installed,
    sha256="dc5f44fcf1fa496ee7ad725982c0c8c553a4de00259b53af84c4b89fb0c06699",
    archive=False,
)


def missing(translation: bool = True) -> list[Package]:
    wanted = [SPEECH, TRANSLATION] if translation else [SPEECH]
    return [package for package in wanted if not package.is_installed()]


def install(package: Package, progress: Progress) -> None:
    """Télécharge, vérifie, puis met en place : une coupure ne laisse rien d'à moitié installé.

    `progress` reçoit (octets reçus, total), avec un total de 0 pendant la décompression.
    """
    target = package.target()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix="download-") as folder:
        archive, content = Path(folder) / "archive", Path(folder) / "content"
        _fetch(package, archive, progress)
        progress(0, 0)
        if not package.archive:
            archive.replace(target)
            if package is TRANSLATION:
                shutil.rmtree(paths.legacy_translation_dir(), ignore_errors=True)
            return
        try:
            if zipfile.is_zipfile(archive):
                with zipfile.ZipFile(archive) as file:
                    file.extractall(content)
            else:
                with tarfile.open(archive) as file:
                    _extract_tar(file, content)
            root = next(path for path in content.iterdir() if path.is_dir())
            shutil.rmtree(target, ignore_errors=True)
            root.replace(target)
        except (OSError, tarfile.TarError, zipfile.BadZipFile, StopIteration) as exc:
            raise DownloadError(f"Installation impossible ({exc}).") from exc
    if not package.is_installed():
        raise DownloadError(f"Contenu inattendu pour « {package.label} ».")


def _extract_tar(file: tarfile.TarFile, folder: Path) -> None:
    if hasattr(tarfile, "data_filter"):
        file.extractall(folder, filter="data")
        return
    # Python 3.10.11 et avant : on refuse soi-même les chemins qui sortent du dossier.
    root = folder.resolve()
    for member in file.getmembers():
        if not (member.isfile() or member.isdir()) or not (root / member.name).resolve().is_relative_to(root):
            raise DownloadError(f"Archive suspecte : {member.name}")
    file.extractall(folder)


def _fetch(package: Package, archive: Path, progress: Progress) -> None:
    request = urllib.request.Request(package.url, headers={"User-Agent": f"VoxBridge/{__version__}"})
    digest = hashlib.sha256()
    received = 0
    try:
        with (
            urllib.request.urlopen(request, timeout=30, context=_ssl_context()) as response,
            open(archive, "wb") as file,
        ):
            total = int(response.headers.get("Content-Length") or package.size_mb * 1_000_000)
            while chunk := response.read(1 << 18):
                file.write(chunk)
                digest.update(chunk)
                received += len(chunk)
                progress(received, total)
    except OSError as exc:
        raise DownloadError(_explain(exc)) from exc
    if package.sha256 and digest.hexdigest() != package.sha256:
        raise DownloadError("Fichier reçu incomplet ou modifié. Vérifie ta connexion et réessaie.")
