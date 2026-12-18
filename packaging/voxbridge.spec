# Construit dist/VoxBridge : pyinstaller packaging/voxbridge.spec
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files

root = Path(SPECPATH).parent
datas = [(str(root / "voxbridge" / "assets"), "voxbridge/assets")] + collect_data_files("sacremoses")
binaries, hidden = [], []
for package in ("sherpa_onnx", "ctranslate2"):
    package_datas, package_binaries, package_hidden = collect_all(
        package, filter_submodules=lambda name: "converters" not in name and "specs" not in name
    )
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
