"""
main.py - RS3 Stonks: the one program. With no job it opens the app; with a job it
runs that job and exits (the scheduled tasks and the app's buttons use these).

  RS3 Stonks.exe                 open the app (its own window)
  RS3 Stonks.exe --collect       hourly: newest trade prices, item names, guide prices
  RS3 Stonks.exe --update        bring all the data up to date (add --long for the
                                 2019-on dataset that --backtest --long needs)
  RS3 Stonks.exe --daily         --update, then --backtest, then --picks: the daily task
  RS3 Stonks.exe --backtest      track record: which price ranges picks may use
                                 (--long, --diagnose as before)
  RS3 Stonks.exe --picks         today's picks (--redo, --as-of YYYY-MM-DD as before)
  RS3 Stonks.exe --flips         flips from the last 24 hours of trades
  RS3 Stonks.exe --serve         the app in your web browser instead of its own window
                                 (http://127.0.0.1:8050), in case the window won't open
  RS3 Stonks.exe --version

From source, the same with "python main.py ...". Background jobs write their output to
logs/ (the --daily one to logs/daily.log, which the app reads).
"""
import sys
import time
import traceback
from datetime import datetime

from stonks import VERSION
from stonks.config import APP_DIR, APP_NAME, DATA, LOGS

# Windows groups taskbar buttons by this ID; the installer's shortcuts use the same one
APP_ID = "AlexJurcoi.RS3Stonks.Dashboard"
PORT = 8050


# ---------------------------------------------------------------- running jobs
def run_job(main_function, args=()):
    """Run a job's main() with its own command-line options, as if it were a script."""
    saved = sys.argv
    sys.argv = [main_function.__module__, *args]
    try:
        main_function()
    finally:
        sys.argv = saved


def update(long=False):
    """All the data: trade prices, guide histories, then the datasets."""
    from stonks import build_dataset, download
    steps = [
        ("trade prices", download.backfill_prices, ()),
        ("guide-price history for new items", download.guide_history, ()),
        ("dataset (2026)", lambda: run_job(build_dataset.main, ["--all-items"]), ()),
    ]
    if long:
        steps.append(("long dataset (2019 on)", lambda: run_job(
            build_dataset.main, ["--all-items", "--from", "2019-01-01",
                                 "--out", "dataset_long.parquet"]), ()))
    return steps


def run_steps(steps):
    """Run (label, function, args) steps in order; stop at the first that fails."""
    for k, (label, function, args) in enumerate(steps, 1):
        print(f"\n=== [{k}/{len(steps)}] {label} ===", flush=True)
        t0 = time.time()
        try:
            function(*args)
        except SystemExit as e:
            if e.code not in (None, 0):
                print(e.code)
                print(f"step '{label}' failed")
                return False
        except Exception:
            traceback.print_exc()
            print(f"step '{label}' failed")
            return False
        print(f"({time.time() - t0:.0f}s)", flush=True)
    print("\nall done", flush=True)
    return True


def daily():
    """The daily task: data, track record, picks. Only one runs at a time."""
    from stonks import backtest, picks
    lock = single_instance("daily")
    if lock is None:
        print("another daily run is still going; skipping this one")
        return
    print(f"\n##### {datetime.now():%Y-%m-%d %H:%M} daily run, {APP_NAME} {VERSION}", flush=True)
    run_steps(update() + [
        ("track record (which ranges to pick in)", lambda: run_job(backtest.main), ()),
        ("today's picks", lambda: run_job(picks.main), ()),
    ])


def single_instance(name):
    """A lock file that only one process can hold; None if another process has it."""
    import os
    f = open(DATA / f".{name}.lock", "a")
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f                                    # held until the process ends


# ---------------------------------------------------------------- the app window
def open_app():
    import threading
    import urllib.request

    import webview

    from stonks.dashboard import app

    if single_instance("app") is None:          # already open: don't start a second server
        webview.create_window(APP_NAME, html=f"<p style='font-family:sans-serif'>{APP_NAME} is "
                              "already open.</p>", width=360, height=120)
        webview.start()
        return
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    url = f"http://127.0.0.1:{PORT}"
    # daemon=True: the server thread ends when the window is closed
    threading.Thread(target=lambda: app.run(port=PORT, debug=False), daemon=True).start()
    deadline = time.time() + 30                 # wait for the server, so the window
    while time.time() < deadline:               # doesn't open on an error page
        try:
            urllib.request.urlopen(url, timeout=1)
            break
        except OSError:
            time.sleep(0.3)
    webview.create_window(APP_NAME, url, width=1400, height=950, min_size=(900, 600))
    webview.start(set_window_icon)


def set_window_icon():
    """Put the icon on the window's title bar and taskbar button (Windows only)."""
    icon = APP_DIR / "icon.ico"
    if sys.platform != "win32" or not icon.exists():
        return
    import ctypes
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
    hwnd = None
    for _ in range(100):                        # the window can take a moment to appear
        hwnd = user32.FindWindowW(None, APP_NAME)
        if hwnd:
            break
        time.sleep(0.1)
    if not hwnd:
        return
    for which, size in ((0, 16), (1, 32)):      # small and big icon
        hicon = user32.LoadImageW(None, str(icon), IMAGE_ICON, size, size, LR_LOADFROMFILE)
        if hicon:
            user32.SendMessageW(hwnd, WM_SETICON, which, hicon)


# ---------------------------------------------------------------- choosing the job
def send_output_to_log(name):
    """
    The installed program has no console, so print() would go nowhere. For a job,
    write its output to logs/<name>.log instead (appending).
    """
    if sys.stdout is None or not sys.stdout.isatty():
        if sys.stdout is None:
            log = open(LOGS / f"{name}.log", "a", encoding="utf-8", buffering=1)
            sys.stdout = sys.stderr = log


def main():
    args = sys.argv[1:]
    job = next((a for a in args if a.startswith("--")), None)
    rest = [a for a in args if a != job]
    if job is None:
        return open_app()
    if job == "--version":
        print(f"{APP_NAME} {VERSION}")
        return
    if job == "--serve":
        import webbrowser
        from stonks.dashboard import app
        webbrowser.open(f"http://127.0.0.1:{PORT}")
        app.run(port=PORT, debug=False)
        return
    send_output_to_log(job.lstrip("-"))
    if job == "--collect":
        from stonks import download
        download.collect()
    elif job == "--update":
        run_steps(update(long="--long" in rest))
    elif job == "--daily":
        daily()
    elif job == "--backtest":
        from stonks import backtest
        run_job(backtest.main, rest)
    elif job == "--picks":
        from stonks import picks
        run_job(picks.main, rest)
    elif job == "--flips":
        from stonks import flips
        run_job(flips.main, rest)
    else:
        sys.exit(f"unknown option {job}; see the top of main.py for the list")


if __name__ == "__main__":
    main()
