"""
config.py - where things live, the user's settings, and how to run a job.

Two folders:
  APP_DIR  the program's own files (assets, icon). Read-only once installed.
  HOME     the user's data: prices, datasets, models, picks, logs, settings.json.
           Installed app:     %LOCALAPPDATA%\\RS3 Stonks
           Run from source:   the project folder (same layout as before)
           Either can be overridden with the RS3_STONKS_HOME environment variable.
"""
import json
import os
import sys
from pathlib import Path

APP_NAME = "RS3 Stonks"
FROZEN = getattr(sys, "frozen", False)          # True inside the built .exe

# the program's own files: PyInstaller unpacks them to sys._MEIPASS
APP_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))


def _home():
    if os.environ.get("RS3_STONKS_HOME"):
        return Path(os.environ["RS3_STONKS_HOME"])
    if FROZEN:
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / APP_NAME
    return APP_DIR                              # from source: the project folder


HOME = _home()
DATA = HOME / "data"
LOGS = HOME / "logs"
MODELS = HOME / "models"
SETTINGS_FILE = HOME / "settings.json"          # written by the installer
for _folder in (DATA, LOGS, MODELS):
    _folder.mkdir(parents=True, exist_ok=True)


def settings():
    """The user's settings (empty if there are none yet)."""
    try:
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def user_agent():
    """
    The User-Agent every request to the wiki sends: who is using it, so they can get
    in touch rather than block it. Built by the installer from the user's RuneScape
    name and email; RS3_USER_AGENT (environment variable) overrides it.
    """
    ua = os.environ.get("RS3_USER_AGENT") or settings().get("user_agent")
    if not ua:
        sys.exit(f"No User-Agent set up. Reinstall {APP_NAME}, or create {SETTINGS_FILE} with "
                 '{"user_agent": "RS3 Stonks (RSN: your name; contact: your email)"}')
    return ua


def self_command(*args):
    """The command that runs this program with a job, e.g. self_command("--picks")."""
    if FROZEN:
        return [sys.executable, *args]
    return [sys.executable, str(APP_DIR / "main.py"), *args]
