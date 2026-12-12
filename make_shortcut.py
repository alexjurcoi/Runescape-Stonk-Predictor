"""
make_shortcut.py - creates "RS3 Stonks" shortcuts on the Desktop and in the Start menu,
with icon.ico and the same app ID that desktop.py uses, so the taskbar shows the
custom icon and keeps the pinned and running buttons together.

Run once (and again whenever you change icon.ico):
    python make_shortcut.py
Needs:  python -m pip install pywin32
"""

import os
import sys
from pathlib import Path

import pythoncom
from win32com.propsys import propsys, pscon
from win32com.shell import shell, shellcon

ROOT = Path(__file__).resolve().parent
ICON = ROOT / "icon.ico"
APP_ID = "AlexJurcoi.RS3Stonks.Dashboard"      # must match APP_ID in desktop.py
PYTHONW = Path(sys.executable).with_name("pythonw.exe")   # the venv's pythonw.exe


def make_shortcut(path):
    link = pythoncom.CoCreateInstance(shell.CLSID_ShellLink, None,
                                      pythoncom.CLSCTX_INPROC_SERVER, shell.IID_IShellLink)
    link.SetPath(str(PYTHONW))
    link.SetArguments(f'"{ROOT / "desktop.py"}"')
    link.SetWorkingDirectory(str(ROOT))
    link.SetDescription("RS3 Grand Exchange dashboard")
    if ICON.exists():
        link.SetIconLocation(str(ICON), 0)

    store = link.QueryInterface(propsys.IID_IPropertyStore)
    store.SetValue(pscon.PKEY_AppUserModel_ID, propsys.PROPVARIANTType(APP_ID))
    store.Commit()

    link.QueryInterface(pythoncom.IID_IPersistFile).Save(str(path), 0)
    print(f"Created {path}")


if __name__ == "__main__":
    if not ICON.exists():
        print(f"Note: {ICON} not found, shortcuts will use the Python icon.")
    desktop = shell.SHGetFolderPath(0, shellcon.CSIDL_DESKTOPDIRECTORY, None, 0)
    start_menu = shell.SHGetFolderPath(0, shellcon.CSIDL_PROGRAMS, None, 0)
    for folder in (desktop, start_menu):
        make_shortcut(Path(folder) / "RS3 Stonks.lnk")