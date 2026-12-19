# Construit dist/VoxBridge : pyinstaller packaging/voxbridge.spec
# Les serveurs llama.cpp doivent être dans packaging/engine/{vulkan,cpu} (voir le workflow Release).
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

root = Path(SPECPATH).parent
engine = root / "packaging" / "engine"
if not any(engine.glob("*/**/llama-server*")):
    raise SystemExit(f"Serveurs llama.cpp absents de {engine}")

datas = [(str(root / "voxbridge" / "assets"), "voxbridge/assets"), (str(engine), "engine")]
binaries, hidden = [], []
package_datas, package_binaries, package_hidden = collect_all("sherpa_onnx")
datas += package_datas
binaries += package_binaries
hidden += package_hidden

analysis = Analysis(
    [str(root / "packaging" / "launcher.py")],
    pathex=[str(root)],
    datas=datas,
    binaries=binaries,
    hiddenimports=hidden,
    excludes=["tkinter", "PIL", "torch", "transformers", "PySide6.QtNetwork", "PySide6.QtQml"],
)
exe = EXE(
    PYZ(analysis.pure),
    analysis.scripts,
    exclude_binaries=True,
    name="VoxBridge",
    icon=str(root / "voxbridge" / "assets" / "icon.ico"),
    console=False,
)
COLLECT(exe, analysis.binaries, analysis.datas, name="VoxBridge")
