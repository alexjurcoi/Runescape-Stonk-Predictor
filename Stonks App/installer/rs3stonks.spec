# rs3stonks.spec - how PyInstaller builds "RS3 Stonks.exe" (used by build.ps1).
# One-folder build: dist\RS3 Stonks\RS3 Stonks.exe plus an _internal\ folder, which
# starts much faster than a one-file .exe and is what the installer copies.
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent          # the project folder (this file is in installer\)

datas = [(str(ROOT / "assets"), "assets"), (str(ROOT / "icon.ico"), ".")]
for package in ("dash", "plotly", "webview"):
    datas += collect_data_files(package)

hiddenimports = (collect_submodules("dash")            # dash loads its components by name
                 + collect_submodules("stonks")        # jobs are imported only when run
                 + ["sklearn.ensemble._hist_gradient_boosting.common",
                    "pyarrow.dataset", "joblib"])

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "matplotlib", "IPython", "notebook", "pytest"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="RS3 Stonks",
    icon=str(ROOT / "icon.ico"),
    console=False,                    # a window app: no black console box
)
coll = COLLECT(exe, a.binaries, a.datas, name="RS3 Stonks")
