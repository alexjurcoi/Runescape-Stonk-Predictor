"""
desktop.py - runs the dashboard in its own desktop window (no browser, no console).

Start it with pythonw.exe (the shortcut does this). Closing the window stops the app.
Needs:  python -m pip install pywebview
"""

import ctypes
import sys
import threading
import time
import urllib.request
from pathlib import Path

import webview

from app import app

URL = "http://127.0.0.1:8050"
TITLE = "RS3 Stonks"
ICON = Path(__file__).resolve().parent / "icon.ico"
# Windows groups taskbar buttons by this ID. Giving the app its own ID (the same
# one make_shortcut.py puts on the shortcut) stops it being grouped as "Python".
APP_ID = "AlexJurcoi.RS3Stonks.Dashboard"


def run_server():
    app.run(port=8050, debug=False)


def wait_for_server(timeout=20):
    """Poll the app until it answers, so the window doesn't open on an error page."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(URL, timeout=1)
            return
        except OSError:
            time.sleep(0.3)


def set_window_icon():
    """
    Put icon.ico on the window's title bar and taskbar button (Windows only).
    pywebview can't do this itself on Windows, so this calls the Win32 API directly.
    """
    if sys.platform != "win32" or not ICON.exists():
        return
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.FindWindowW.restype = wintypes.HWND
    user32.LoadImageW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT,
                                  ctypes.c_int, ctypes.c_int, wintypes.UINT]
    user32.LoadImageW.restype = wintypes.HANDLE
    user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    user32.SendMessageW.restype = wintypes.LPARAM

    IMAGE_ICON, LR_LOADFROMFILE, WM_SETICON = 1, 0x10, 0x80
    ICON_SMALL, ICON_BIG = 0, 1

    hwnd = None
    for _ in range(100):                      # the window can take a moment to appear
        hwnd = user32.FindWindowW(None, TITLE)
        if hwnd:
            break
        time.sleep(0.1)
    if not hwnd:
        return
    for which, size in ((ICON_SMALL, 16), (ICON_BIG, 32)):
        hicon = user32.LoadImageW(None, str(ICON), IMAGE_ICON, size, size, LR_LOADFROMFILE)
        if hicon:
            user32.SendMessageW(hwnd, WM_SETICON, which, hicon)


if __name__ == "__main__":
    if sys.platform == "win32":
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    # daemon=True: the server thread ends automatically when the window is closed
    threading.Thread(target=run_server, daemon=True).start()
    wait_for_server()
    webview.create_window(TITLE, URL, width=1300, height=950, min_size=(900, 600))
    webview.start(set_window_icon)            # runs set_window_icon once the window is up