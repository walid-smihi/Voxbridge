"""Pilotage d'un llama-server (llama.cpp) local : le modèle reste chargé en mémoire."""

from __future__ import annotations

import http.client
import json
import logging
import os
import socket
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from . import paths

log = logging.getLogger(__name__)

EXE = "llama-server.exe" if os.name == "nt" else "llama-server"


class LlamaError(RuntimeError):
    pass


class LlamaBlocked(LlamaError):
    """Windows (Smart App Control, App Control, antivirus) a refusé le serveur ou une de ses DLL."""


# Lancement refusé par une stratégie de contrôle des applications ou de groupe.
BLOCKED_WINERRORS = {4551, 1260}
# STATUS_SYSTEM_INTEGRITY_POLICY_VIOLATION : une DLL refusée au chargement.
BLOCKED_EXIT_CODES = {0xC0E90002}


def find_servers() -> dict[str, Path]:
    """Serveurs disponibles : « vulkan » (carte graphique) et « cpu » (processeur).

    llama.cpp livre un seul llama-server qui charge à côté de lui les moteurs présents
    (ggml-cpu-*.dll, ggml-vulkan.dll). La carte graphique n'est proposée que si le moteur
    Vulkan est là ; le mode processeur la désactive avec --device none.
    """
    folder = paths.engine_dir()
    exe = next(folder.rglob(EXE), None) if folder.is_dir() else None
    if not exe:
        return {}
    found = {}
    if any(exe.parent.glob("*ggml-vulkan*")):
        found["vulkan"] = exe
    found["cpu"] = exe
    return found


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class LlamaServer:
    START_TIMEOUT = 180.0
    REQUEST_TIMEOUT = 60.0

    def __init__(self, exe: Path, model: Path, gpu: bool) -> None:
        self.exe, self.model, self.gpu = exe, model, gpu
        self._process: subprocess.Popen | None = None
        self._port = 0

    def start(self, cancelled: Callable[[], bool] = lambda: False) -> None:
        self._port = _free_port()
        command = [
            str(self.exe),
            "--model", str(self.model),
            "--host", "127.0.0.1",
            "--port", str(self._port),
            "--ctx-size", "2048",
            "--threads", str(max(2, min(8, (os.cpu_count() or 4) // 2))),
            *(["--n-gpu-layers", "99"] if self.gpu else ["--n-gpu-layers", "0", "--device", "none"]),
            "--jinja",
            "--no-webui",
        ]  # fmt: skip
        log.info("Démarrage du traducteur : %s", command)
        with open(paths.data_dir() / "llama.log", "wb") as output:
            try:
                self._process = subprocess.Popen(
                    command,
                    cwd=self.exe.parent,
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except OSError as exc:
                blocked = getattr(exc, "winerror", None) in BLOCKED_WINERRORS
                error = LlamaBlocked if blocked else LlamaError
                raise error(f"Impossible de lancer le traducteur ({exc}).") from exc

        deadline = time.monotonic() + self.START_TIMEOUT
        while time.monotonic() < deadline and not cancelled():
            if self._process.poll() is not None:
                code = self._process.returncode
                self.stop()
                if code & 0xFFFFFFFF in BLOCKED_EXIT_CODES:
                    raise LlamaBlocked(f"Windows a bloqué une DLL du traducteur (code {code:#x}).")
                raise LlamaError(
                    f"Le traducteur s'est arrêté au démarrage (code {code}). Détails : llama.log"
                )
            try:
                if self._request("GET", "/health", timeout=1.0)[0] == 200:
                    return
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(0.2)
        self.stop()
        if not cancelled():
            raise LlamaError("Le modèle de traduction met trop de temps à se charger.")

    def chat(self, prompt: str, max_tokens: int = 256) -> str:
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "repeat_penalty": 1.05,
            "max_tokens": max_tokens,
        }
        try:
            status, body = self._request(
                "POST",
                "/v1/chat/completions",
                json.dumps(payload).encode(),
                {"Content-Type": "application/json"},
                self.REQUEST_TIMEOUT,
            )
            answer = json.loads(body.decode("utf-8", errors="replace"))
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise LlamaError(f"Le traducteur ne répond pas ({exc}).") from exc
        if status != 200:
            raise LlamaError(f"Erreur du traducteur : {answer.get('error', status)}")
        return answer["choices"][0]["message"]["content"]

    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def stop(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        if process.poll() is None:
            process.kill()
        process.wait(timeout=10)

    def _request(self, method, path, body=None, headers=None, timeout=5.0) -> tuple[int, bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", self._port, timeout=timeout)
        try:
            connection.request(method, path, body, headers or {})
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()
