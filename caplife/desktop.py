"""The desktop version: CapLife AI running on one computer, with nothing sent over the internet.

``desktop/launch.py`` starts the app with ``CAPLIFE_DESKTOP=1``. In that mode the app has no sign-in: the
computer's user is the only user, and saved datasets and models go to a SQLite file in a folder on this
computer (``CAPLIFE_DATA_DIR``, or the usual per-user application-data folder). Uploads can be larger than on
the public website, and the server stops by itself once its window has been closed.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
import time

DESKTOP_ENV = "CAPLIFE_DESKTOP"
DATA_DIR_ENV = "CAPLIFE_DATA_DIR"
WEB_UPLOAD_MB = 8
DESKTOP_UPLOAD_MB = 100
LOCAL_USER = {"id": "local", "email": "", "name": "This computer"}
# The server stops after this many checks in a row find no open window (a reload or a short sleep of the
# computer reconnects well within it).
WATCH_SECONDS = 5
IDLE_CHECKS = 6
WATCHDOG_THREAD = "caplife-desktop-watchdog"


def is_desktop() -> bool:
    return os.environ.get(DESKTOP_ENV) == "1"


def default_data_dir() -> Path:
    if sys.platform.startswith("win"):
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "CapLife AI"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "CapLife AI"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "caplife-ai"


def data_dir() -> Path:
    """The folder that holds this computer's saved datasets and models (created when first needed)."""
    folder = Path(os.environ.get(DATA_DIR_ENV) or default_data_dir())
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def database_path() -> Path:
    return data_dir() / "caplife.db"


def database_url() -> str:
    return "sqlite:///" + database_path().as_posix()


def upload_limit_mb() -> int:
    return DESKTOP_UPLOAD_MB if is_desktop() else WEB_UPLOAD_MB


def upload_limit_bytes() -> int:
    return upload_limit_mb() * 1024 * 1024


def too_large_message(name: str) -> str:
    return f"{name} exceeds the {upload_limit_mb()} MB limit."


def saved_where() -> str:
    """Where saving puts things, for the wording on the pages: "to your account" or "on this computer"."""
    return "on this computer" if is_desktop() else "to your account"


def upload_note() -> str:
    """The caption under the upload boxes: where an uploaded file goes."""
    if is_desktop():
        return "Files are read and processed on this computer only. Nothing is sent over the internet."
    return "Uploads are processed on the app server and are not stored unless you sign in and save them."


def should_stop(idle_checks: int, open_windows: int, seen_window: bool) -> tuple[int, bool, bool]:
    """One watchdog check: the new idle count, whether a window has been seen, and whether to stop now."""
    if open_windows > 0:
        return 0, True, False
    if not seen_window:  # the window has not connected yet (the first start can take a while)
        return 0, False, False
    idle_checks += 1
    return idle_checks, True, idle_checks >= IDLE_CHECKS


def _open_windows() -> int | None:
    """How many app windows (browser sessions) are connected now, or None if Streamlit cannot say."""
    try:
        from streamlit.runtime import Runtime
        manager = Runtime.instance()._session_mgr
        if hasattr(manager, "num_active_sessions"):
            return int(manager.num_active_sessions())
        return len(manager.list_active_sessions())
    except Exception:
        return None


def start_watchdog() -> None:
    """Stop the server once every window of the desktop app has been closed (once per server process)."""
    if any(thread.name == WATCHDOG_THREAD for thread in threading.enumerate()):
        return

    def watch() -> None:
        idle, seen = 0, False
        while True:
            time.sleep(WATCH_SECONDS)
            count = _open_windows()
            if count is None:  # this Streamlit version does not say: keep running, the launcher stops it
                return
            idle, seen, stop = should_stop(idle, count, seen)
            if stop:
                os._exit(0)

    threading.Thread(target=watch, name=WATCHDOG_THREAD, daemon=True).start()
