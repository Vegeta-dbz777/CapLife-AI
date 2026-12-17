"""Start CapLife AI on this computer and open it in its own window.

The desktop shortcut runs this file. It starts the app's server on this computer only (127.0.0.1, which other
computers cannot reach), with usage statistics off, and opens the app in an app window of Microsoft Edge or
Google Chrome (no address bar or tabs), or in the default browser if neither is found. Nothing is sent over the
internet. The server stops by itself shortly after the window is closed.

Run it with the Python that has the app's packages, for example ``.venv\\Scripts\\pythonw.exe desktop\\launch.py``.
Add ``--browser`` to open the default browser instead of an app window.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from caplife import desktop  # noqa: E402  (stdlib only: safe to import before Streamlit)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import update  # noqa: E402  (stdlib only)

TITLE = "CapLife AI"
START_TIMEOUT = 240  # seconds; the first start after installing loads PyTorch and can be slow
LOCK_NAME = "running.json"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def server_command(port: int) -> list[str]:
    return [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
            "--server.address", "127.0.0.1", "--server.port", str(port), "--server.headless", "true",
            "--browser.gatherUsageStats", "false", "--server.fileWatcherType", "none",
            "--server.runOnSave", "false", "--global.developmentMode", "false",
            "--client.toolbarMode", "viewer",  # the menu (needed by the Dark mode switch) without Deploy
            "--server.maxUploadSize", str(desktop.DESKTOP_UPLOAD_MB)]


def server_environment(data: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update({desktop.DESKTOP_ENV: "1", desktop.DATA_DIR_ENV: str(data),
                "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false", "PYTHONUTF8": "1"})
    return env


def healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2) as reply:
            return reply.status == 200
    except Exception:
        return False


def app_window_browser() -> str | None:
    """Microsoft Edge or Google Chrome, which can show a page as an app window."""
    names = ["msedge", "chrome", "google-chrome", "chromium", "chromium-browser"]
    places = []
    if sys.platform.startswith("win"):
        for variable in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
            base = os.environ.get(variable)
            if base:
                places += [Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
                           Path(base) / "Google" / "Chrome" / "Application" / "chrome.exe"]
    elif sys.platform == "darwin":
        places += [Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
                   Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")]
    for place in places:
        if place.is_file():
            return str(place)
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    return None


def open_window(url: str, data: Path, use_browser: bool = False) -> None:
    browser = None if use_browser else app_window_browser()
    if browser is None:
        webbrowser.open(url)
        return
    keep_window_signed_out(data / "window")
    subprocess.Popen(window_command(browser, url, data), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def window_command(browser: str, url: str, data: Path) -> list[str]:
    """An app window (no address bar or tabs) with its own browser profile in the app's data folder, with sync
    off. Not InPrivate or incognito, which Edge would add to the window's title."""
    return [browser, f"--app={url}", f"--user-data-dir={data / 'window'}", "--disable-sync",
            "--no-first-run", "--no-default-browser-check", "--window-size=1440,900"]


def keep_window_signed_out(profile: Path) -> None:
    """Turn browser sign-in off in the app window's own profile, so Edge does not sign it in with the Windows
    account (and then offer to sync). Only this profile changes: the person's own browser is untouched."""
    preferences = profile / "Default" / "Preferences"
    try:
        settings = json.loads(preferences.read_text(encoding="utf-8")) if preferences.is_file() else {}
        if not isinstance(settings, dict):
            return
        signin = settings.setdefault("signin", {})
        if signin.get("allowed") is False and signin.get("allowed_on_next_startup") is False:
            return
        # The browser copies "allowed_on_next_startup" into "allowed" each time it starts, so set both.
        signin.update({"allowed": False, "allowed_on_next_startup": False})
        settings.setdefault("browser", {})["has_seen_welcome_page"] = True
        preferences.parent.mkdir(parents=True, exist_ok=True)
        preferences.write_text(json.dumps(settings), encoding="utf-8")
    except (OSError, ValueError, AttributeError):
        pass  # the window still opens; only the sign-in setting is skipped


def message(text: str, error: bool = False) -> None:
    """Show a message box (the shortcut runs without a console), or print it."""
    print(text, file=sys.stderr if error else sys.stdout)
    try:
        import tkinter
        from tkinter import messagebox
        root = tkinter.Tk()
        root.withdraw()
        (messagebox.showerror if error else messagebox.showinfo)(TITLE, text)
        root.destroy()
    except Exception:
        pass


class Splash:
    """A small "Starting CapLife AI…" window while the server starts (none if tkinter is missing)."""

    def __init__(self) -> None:
        self.root = None
        self.status = None
        try:
            import tkinter
            root = tkinter.Tk()
            root.title(TITLE)
            root.resizable(False, False)
            tkinter.Label(root, text="Starting CapLife AI…", font=("Segoe UI", 14, "bold"), padx=36,
                          pady=14).pack()
            tkinter.Label(root, text="Everything runs on this computer. The first start can take a minute.",
                          font=("Segoe UI", 10), padx=36, pady=0).pack()
            self.status = tkinter.Label(root, text="", font=("Segoe UI", 10), fg="#0f766e", pady=6)
            self.status.pack()
            root.update_idletasks()
            x = (root.winfo_screenwidth() - root.winfo_width()) // 2
            y = (root.winfo_screenheight() - root.winfo_height()) // 3
            root.geometry(f"+{x}+{y}")
            root.update()
            self.root = root
        except Exception:
            self.root = None

    def show(self, text: str) -> None:
        if self.status is not None:
            try:
                self.status.config(text=text)
            except Exception:
                pass
        self.tick()

    def ask(self, heading: str, text: str, buttons: tuple[str, ...]) -> str | None:
        """A small dialog in front of the start-up window. Returns the button clicked (None if closed)."""
        if self.root is None:
            return None
        try:
            import tkinter
            choice: dict[str, str | None] = {"value": None}
            dialog = tkinter.Toplevel(self.root)
            dialog.title(TITLE)
            dialog.resizable(False, False)
            dialog.attributes("-topmost", True)
            tkinter.Label(dialog, text=heading, font=("Segoe UI", 13, "bold"), padx=28, pady=12,
                          anchor="w").pack(fill="x")
            tkinter.Label(dialog, text=text, font=("Segoe UI", 10), padx=28, justify="left", anchor="w",
                          wraplength=440).pack(fill="x")
            row = tkinter.Frame(dialog, pady=16)
            row.pack()

            def pick(label: str) -> None:
                choice["value"] = label
                dialog.destroy()

            for label in buttons:
                tkinter.Button(row, text=label, width=10, font=("Segoe UI", 10),
                               command=lambda label=label: pick(label)).pack(side="left", padx=6)
            dialog.update_idletasks()
            x = (dialog.winfo_screenwidth() - dialog.winfo_width()) // 2
            y = (dialog.winfo_screenheight() - dialog.winfo_height()) // 3
            dialog.geometry(f"+{x}+{y}")
            dialog.grab_set()
            dialog.focus_force()
            self.root.wait_window(dialog)
            return choice["value"]
        except Exception:
            return None

    def tick(self) -> None:
        if self.root is not None:
            try:
                self.root.update()
            except Exception:
                self.root = None

    def close(self) -> None:
        if self.root is not None:
            try:
                self.root.destroy()
            except Exception:
                pass
            self.root = None


def running_port(data: Path) -> int | None:
    """The port of a CapLife AI server already running from this computer's app folder, if any."""
    try:
        port = int(json.loads((data / LOCK_NAME).read_text(encoding="utf-8"))["port"])
    except Exception:
        return None
    return port if healthy(port) else None


UPDATE_AVAILABLE = ("Update available", "CapLife AI version {version} is available. Open the app with the "
                    "internet connection turned on to install the update.\n\nUpdate the app?")
NO_INTERNET = ("No internet connection", "The update can't be installed without an internet connection."
               "\n\nKeep using the old version?")
NOT_INSTALLED = ("Update not installed", "The update could not be installed. CapLife AI opens the version "
                 "you have, and tries again next time.")


def in_background(splash, work):
    """Run ``work(status)`` in a thread while the start-up window stays responsive and shows its status."""
    shown = {"text": ""}
    result = {}

    def run() -> None:
        result["value"] = work(lambda text: shown.update(text=text))

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    while True:
        splash.show(shown["text"])
        if not worker.is_alive():
            break
        time.sleep(0.1)
    splash.show("")
    return result.get("value")


def update_first(splash, data: Path) -> str | None:
    """Before the app starts: install a newer version if there is one. Online, that happens by itself, and
    nothing is shown when the app is up to date. Offline, a newer version seen earlier is offered: Yes tries
    again (with internet now on, it installs), No opens the version installed. Returns the version installed."""
    if update.updates_off(ROOT, data):
        return None
    state, manifest = in_background(splash, lambda status: update.check(ROOT)) or (update.OFFLINE, None)
    if state == update.CURRENT:
        update.remember(data, None)
        return None
    if state == update.OFFLINE:
        version = update.pending(ROOT, data)
        if version is None:
            return None
        heading, text = UPDATE_AVAILABLE
        if splash.ask(heading, text.format(version=version), ("Yes", "No")) != "Yes":
            return None
        state, manifest = in_background(splash, lambda status: update.check(ROOT)) or (update.OFFLINE, None)
        if state == update.OFFLINE:
            splash.ask(*NO_INTERNET, ("Yes",))
            return None
        if state == update.CURRENT:
            update.remember(data, None)
            return None
    installed = in_background(splash, lambda status: update.install(ROOT, data, manifest, status))
    if installed is None:
        splash.ask(*NOT_INSTALLED, ("OK",))
    return installed


def main() -> int:
    use_browser = "--browser" in sys.argv[1:]
    data = desktop.data_dir()
    port = running_port(data)
    if port is not None:  # already running: open another window on it
        open_window(f"http://127.0.0.1:{port}/", data, use_browser)
        return 0
    splash = Splash()
    if "--updated" not in sys.argv[1:] and update_first(splash, data):
        # Start again with the new launcher too, then let it open the app.
        try:
            subprocess.Popen([sys.executable, str(ROOT / "desktop" / "launch.py"), *sys.argv[1:], "--updated"],
                             cwd=str(ROOT))
            splash.close()
            return 0
        except OSError:
            pass  # open the updated app with this launcher instead
    port = free_port()
    log = open(data / "server.log", "w", encoding="utf-8")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    server = subprocess.Popen(server_command(port), cwd=str(ROOT), env=server_environment(data), stdout=log,
                              stderr=subprocess.STDOUT, creationflags=flags)
    started = time.time()
    while not healthy(port):
        splash.tick()
        if server.poll() is not None or time.time() - started > START_TIMEOUT:
            splash.close()
            if server.poll() is None:
                server.terminate()
            log.close()
            message("CapLife AI could not start. Details are in:\n" + str(data / "server.log"), error=True)
            return 1
        time.sleep(0.25)
    (data / LOCK_NAME).write_text(json.dumps({"port": port, "pid": server.pid}), encoding="utf-8")
    open_window(f"http://127.0.0.1:{port}/", data, use_browser)
    time.sleep(1.5)
    splash.close()
    # While the app is open, notice a new version, to install it (or offer it, if offline) at the next start.
    threading.Thread(target=update.watch, args=(ROOT, data), daemon=True).start()
    try:
        server.wait()  # the server stops by itself once its windows are closed
    except KeyboardInterrupt:
        server.terminate()
    finally:
        log.close()
        try:
            (data / LOCK_NAME).unlink()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
