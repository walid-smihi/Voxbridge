from pathlib import Path
from typing import ClassVar

import pytest

from voxbridge import paths, translate
from voxbridge.llama import LlamaError


def test_missing_model_is_reported_instead_of_returning_english():
    with pytest.raises(translate.TranslationError):
        translate.Translator()


def test_tidy_keeps_one_line_and_drops_wrapping_quotes():
    assert translate.tidy(' "Il pleut à verse."\n', "It's raining cats and dogs.") == "Il pleut à verse."
    assert translate.tidy("« Bonjour »", "Hello") == "Bonjour"
    assert translate.tidy('"Bonjour", dit-il', '"Hello," he said') == '"Bonjour", dit-il'


class FakeServer:
    started: ClassVar[list[bool]] = []
    fail_gpu = False

    def __init__(self, exe: Path, model: Path, gpu: bool) -> None:
        self.gpu = gpu
        self.prompts: list[str] = []

    def start(self, cancelled=lambda: False) -> None:
        FakeServer.started.append(self.gpu)
        if self.gpu and FakeServer.fail_gpu:
            raise LlamaError("pas de Vulkan")

    def chat(self, prompt: str, max_tokens: int = 256) -> str:
        self.prompts.append(prompt)
        return "Il pleut à verse."

    def stop(self) -> None:
        pass


@pytest.fixture
def installed(monkeypatch):
    paths.translation_model().parent.mkdir(parents=True, exist_ok=True)
    paths.translation_model().touch()
    servers = {"vulkan": Path("vulkan/llama-server"), "cpu": Path("cpu/llama-server")}
    monkeypatch.setattr(translate, "find_servers", lambda: servers)
    monkeypatch.setattr(translate, "LlamaServer", FakeServer)
    FakeServer.started = []
    FakeServer.fail_gpu = False


def test_graphics_card_is_tried_first(installed):
    translator = translate.Translator(gpu=True)
    assert FakeServer.started == [True]
    assert translator.device == "carte graphique"


def test_falls_back_to_processor(installed):
    FakeServer.fail_gpu = True
    translator = translate.Translator(gpu=True)
    assert FakeServer.started == [True, False]
    assert translator.device == "processeur"


def test_processor_only_when_asked(installed):
    translate.Translator(gpu=False)
    assert FakeServer.started == [False]


def test_previous_sentence_is_given_as_context(installed):
    translator = translate.Translator()
    assert translator("It's raining cats and dogs.") == "Il pleut à verse."
    translator("Take an umbrella.", context="It's raining cats and dogs.")
    first, second = translator._server.prompts
    assert "Background" not in first and "It's raining cats and dogs." in first
    assert second.index("It's raining cats and dogs.") < second.index("Take an umbrella.")


def test_gpu_is_offered_only_when_the_vulkan_engine_is_present(tmp_path, monkeypatch):
    from voxbridge import llama

    monkeypatch.setenv("VOXBRIDGE_ENGINE", str(tmp_path))
    assert llama.find_servers() == {}
    exe = tmp_path / "bin" / llama.EXE
    exe.parent.mkdir()
    exe.write_bytes(b"")
    assert list(llama.find_servers()) == ["cpu"]
    (exe.parent / "ggml-vulkan.dll").write_bytes(b"")
    assert list(llama.find_servers()) == ["vulkan", "cpu"]


def test_blocked_engine_is_reported_as_such(installed, monkeypatch):
    from voxbridge.llama import LlamaBlocked

    def refuse(self, cancelled=lambda: False):
        raise LlamaBlocked("refusé")

    monkeypatch.setattr(FakeServer, "start", refuse)
    with pytest.raises(translate.TranslationError, match="Smart App Control"):
        translate.Translator(gpu=True)
