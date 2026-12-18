"""Capture audio Windows (micro ou son du PC) convertie en 16 kHz mono."""

from __future__ import annotations

import queue
from dataclasses import dataclass

import numpy as np
import soxr

SAMPLE_RATE = 16_000


class AudioError(RuntimeError):
    pass


@dataclass(frozen=True)
class Device:
    index: int
    name: str
    channels: int
    rate: int


def _backend():
    try:
        import pyaudiowpatch
    except ImportError as exc:
        raise AudioError("La capture audio nécessite Windows et le paquet PyAudioWPatch.") from exc
    return pyaudiowpatch


def _device(info: dict) -> Device:
    return Device(
        index=int(info["index"]),
        name=str(info["name"]),
        channels=max(1, int(info["maxInputChannels"])),
        rate=int(info["defaultSampleRate"]),
    )


def list_microphones() -> list[Device]:
    """Micros WASAPI. Les autres API de Windows listeraient chaque micro en double."""
    pa = _backend()
    with pa.PyAudio() as audio:
        wasapi = audio.get_host_api_info_by_type(pa.paWASAPI)["index"]
        infos = [audio.get_device_info_by_index(i) for i in range(audio.get_device_count())]
    return [
        _device(info)
        for info in infos
        if info["hostApi"] == wasapi
        and info["maxInputChannels"] > 0
        and not info.get("isLoopbackDevice", False)
    ]


class Capture:
    """Pousse des blocs mono float32 à 16 kHz dans `blocks`.

    L'enregistrement se fait dans le thread de PortAudio : rien n'est perdu
    pendant que le modèle calcule, et l'arrêt ne dépend pas de la présence de son.
    """

    BLOCK_SECONDS = 0.05

    def __init__(self, source: str, device_name: str = "") -> None:
        self.source = source
        self.device_name = device_name
        self.blocks: queue.Queue[np.ndarray] = queue.Queue()
        self._audio = None
        self._stream = None

    def _find(self, pa) -> Device:
        if self.source == "loopback":
            try:
                return _device(self._audio.get_default_wasapi_loopback())
            except (OSError, LookupError) as exc:
                raise AudioError("Aucune sortie audio Windows à écouter.") from exc
        microphones = list_microphones()
        for device in microphones:
            if device.name == self.device_name:
                return device
        if self.device_name:
            raise AudioError(f"Micro introuvable : {self.device_name}. Est-il branché ?")
        try:
            default = self._audio.get_host_api_info_by_type(pa.paWASAPI)["defaultInputDevice"]
            return _device(self._audio.get_device_info_by_index(default))
        except OSError as exc:
            raise AudioError("Aucun micro détecté.") from exc

    def start(self) -> str:
        """Ouvre le périphérique et renvoie son nom."""
        pa = _backend()
        self._audio = pa.PyAudio()
        try:
            device = self._find(pa)
            convert = Converter(device.rate, device.channels)

            def callback(data, _count, _time, _status):
                self.blocks.put(convert(data))
                return None, pa.paContinue

            self._stream = self._audio.open(
                format=pa.paInt16,
                channels=device.channels,
                rate=device.rate,
                input=True,
                input_device_index=device.index,
                frames_per_buffer=int(device.rate * self.BLOCK_SECONDS),
                stream_callback=callback,
            )
        except AudioError:
            self.stop()
            raise
        except OSError as exc:
            self.stop()
            raise AudioError(f"Impossible d'ouvrir le périphérique audio ({exc}).") from exc
        return device.name

    def is_active(self) -> bool:
        try:
            return self._stream is not None and self._stream.is_active()
        except OSError:
            return False

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        audio, self._audio = self._audio, None
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass  # périphérique débranché : il n'y a plus rien à fermer
        if audio is not None:
            audio.terminate()


class Converter:
    """PCM 16 bits entrelacé -> mono float32 à 16 kHz, en flux continu."""

    def __init__(self, rate: int, channels: int) -> None:
        self.channels = channels
        self._resampler = soxr.ResampleStream(rate, SAMPLE_RATE, 1, dtype="float32")

    def __call__(self, data: bytes) -> np.ndarray:
        samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        mono = samples.reshape(-1, self.channels).mean(axis=1)
        return self._resampler.resample_chunk(mono)
