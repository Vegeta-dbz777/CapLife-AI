"""Keep the desktop version of CapLife AI up to date by itself.

Each time the app is opened, the launcher asks the project's GitHub Releases page for the latest version (a
small ``manifest.json``: no data from this computer is sent). If it is newer than the installed one, the new
zip is downloaded, checked against the manifest's SHA-256, unpacked next to the app and swapped in. New
packages are installed only if ``requirements.txt`` changed. The new version must load before it is kept;
otherwise the old files are put back. Without internet the app simply opens as it is.

Updates are skipped in a developer's git checkout, and when ``no-updates.txt`` exists in the app's data
folder (or ``CAPLIFE_NO_UPDATES`` is set), for computers that must never go online. Standard library only:
this runs before the app's packages are imported.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Callable
import urllib.request
import zipfile

REPO = "Vegeta-dbz777/CapLife-AI"
MANIFEST_URL = f"https://github.com/{REPO}/releases/latest/download/manifest.json"
URL_ENV = "CAPLIFE_UPDATE_URL"           # tests point this at a local server
OFF_ENV = "CAPLIFE_NO_UPDATES"
OFF_FILE = "no-updates.txt"
TOP = "CapLife AI"                       # the zip's top folder
VERSION_FILE = Path("desktop") / "version.txt"
WORK = ".update"                         # inside the app folder: download, new files and the backup
VERSION_PATTERN = re.compile(r"^\d+(\.\d+){1,4}$")
CHECK_IMPORTS = "import streamlit, torch, caplife.six_rul, caplife.rul_workflow"
USER_AGENT = "CapLife-AI-desktop-updater"

Status = Callable[[str], None]


def installed_version(root: Path) -> str:
    try:
        return (root / VERSION_FILE).read_text(encoding="utf-8").strip() or "dev"
    except OSError:
        return "dev"


def parse_version(text: str) -> tuple[int, ...]:
    """(2026, 12, 17, 5) for "2026.12.17.5"; () for "dev" or anything else."""
    text = (text or "").strip()
    return tuple(int(part) for part in text.split(".")) if VERSION_PATTERN.match(text) else ()


def is_newer(latest: str, current: str) -> bool:
    new = parse_version(latest)
    return bool(new) and new > parse_version(current)


def updates_off(root: Path, data: Path) -> str | None:
    """Why updates are skipped on this computer, or None."""
    if os.environ.get(OFF_ENV):
        return f"{OFF_ENV} is set"
    if (data / OFF_FILE).exists():
        return f"{data / OFF_FILE} exists"
    if (root / ".git").exists():
        return "this is a developer's git checkout"
    return None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _get(url: str, timeout: float) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def fetch_manifest(timeout: float = 5.0) -> dict | None:
    """The latest release's manifest, or None (offline, not published yet, or not a valid manifest)."""
    url = os.environ.get(URL_ENV) or MANIFEST_URL
    try:
        manifest = json.loads(_get(url, timeout).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(manifest, dict):
        return None
    ok = (VERSION_PATTERN.match(str(manifest.get("version", "")))
          and re.fullmatch(r"[0-9a-f]{64}", str(manifest.get("sha256", "")))
          and re.fullmatch(r"[\w.-]+\.zip", str(manifest.get("zip", ""))))
    return manifest if ok else None


def zip_url(manifest: dict) -> str:
    base = os.environ.get(URL_ENV)
    if base:  # a test server serves the zip next to the manifest
        return base.rsplit("/", 1)[0] + "/" + manifest["zip"]
    return f"https://github.com/{REPO}/releases/download/desktop-v{manifest['version']}/{manifest['zip']}"


def _replace(source: Path, target: Path, attempts: int = 20) -> None:
    """Rename, retrying for a while: on Windows a virus scanner can hold a just-written file for a moment."""
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.25)


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def unpack(archive: Path, target: Path) -> Path:
    """Unpack the release zip into ``target`` and return its "CapLife AI" folder, refusing unsafe names."""
    target.mkdir(parents=True, exist_ok=True)
    base = target.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for name in bundle.namelist():
            parts = Path(name).parts
            if not parts or parts[0] != TOP or ".." in parts or Path(name).is_absolute() or ":" in name:
                raise ValueError(f"unexpected file in the update: {name}")
            if not (target / name).resolve().is_relative_to(base):
                raise ValueError(f"unexpected file in the update: {name}")
        bundle.extractall(target)
    folder = target / TOP
    if not (folder / "app.py").is_file() or not (folder / "desktop" / "launch.py").is_file():
        raise ValueError("the update is missing the app's files")
    return folder


def check_loads(root: Path, python: str) -> bool:
    """True if the app's code and packages load, run in a separate Python like the app itself."""
    try:
        result = subprocess.run([python, "-c", CHECK_IMPORTS], cwd=str(root), timeout=900,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def install_packages(root: Path, python: str, log: Path) -> bool:
    try:
        with open(log, "a", encoding="utf-8") as out:
            result = subprocess.run([python, "-m", "pip", "install", "-r", str(root / "requirements.txt")],
                                    cwd=str(root), timeout=3600, stdout=out, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def apply(archive: Path, root: Path, status: Status, loads: Callable[[Path], bool],
          packages: Callable[[Path], bool]) -> bool:
    """Swap the zip's files into the app folder. On any failure the old files are put back."""
    work = root / WORK
    new = unpack(archive, work / "new")
    backup = work / "old"
    backup.mkdir(parents=True, exist_ok=True)
    requirements = root / "requirements.txt"
    old_requirements = file_sha256(requirements) if requirements.is_file() else ""
    moved_old: list[str] = []
    moved_new: list[str] = []
    try:
        for item in sorted(new.iterdir(), key=lambda p: p.name):
            if (root / item.name).exists():
                _replace(root / item.name, backup / item.name)
                moved_old.append(item.name)
            _replace(item, root / item.name)
            moved_new.append(item.name)
        if file_sha256(requirements) != old_requirements:
            status("Installing new packages (this can take a few minutes)…")
            if not packages(root):
                raise RuntimeError("the new packages could not be installed")
        status("Checking the new version…")
        if not loads(root):
            raise RuntimeError("the new version did not load")
        return True
    except Exception:
        for name in reversed(moved_new):
            try:
                _remove(root / name)
            except OSError:
                pass
        for name in reversed(moved_old):
            try:
                _replace(backup / name, root / name)
            except OSError:
                pass
        return False


def record_version(version: str) -> None:
    """Show the new version in Settings > Apps > Installed apps."""
    if not sys.platform.startswith("win"):
        return
    try:
        import winreg
        key_path = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\CapLifeAI"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path, 0, winreg.KEY_SET_VALUE) as key:
            winreg.SetValueEx(key, "DisplayVersion", 0, winreg.REG_SZ, version)
    except OSError:
        pass


def console_python() -> str:
    """python.exe next to the running pythonw.exe (pip and the check need standard output)."""
    here = Path(sys.executable)
    console = here.with_name("python.exe")
    return str(console) if here.name.lower() == "pythonw.exe" and console.is_file() else sys.executable


def update(root: Path, data: Path, status: Status, log: Path | None = None) -> str | None:
    """Install the latest release if it is newer. Returns its version once installed, else None."""
    if updates_off(root, data):
        return None
    lock = data / "updating.lock"
    try:
        if lock.exists() and time.time() - lock.stat().st_mtime < 3600:
            return None  # another start is updating right now
        lock.write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        return None
    work = root / WORK
    installed = None
    try:
        status("Checking for updates…")
        manifest = fetch_manifest()
        if manifest is None or not is_newer(manifest["version"], installed_version(root)):
            return None
        version = manifest["version"]
        status(f"Updating CapLife AI to version {version}…")
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        archive = work / manifest["zip"]
        try:
            archive.write_bytes(_get(zip_url(manifest), timeout=120))
        except Exception:
            return None
        if file_sha256(archive) != manifest["sha256"]:
            return None
        python = console_python()
        log = log or data / "update.log"
        ok = apply(archive, root, status, loads=lambda folder: check_loads(folder, python),
                   packages=lambda folder: install_packages(folder, python, log))
        if not ok:
            return None
        record_version(version)
        installed = version
        return version
    except Exception:
        return None
    finally:
        # Keep the backup if putting the old files back failed half-way, so nothing is lost.
        backup = work / "old"
        if installed or not backup.is_dir() or not any(backup.iterdir()):
            shutil.rmtree(work, ignore_errors=True)
        try:
            lock.unlink()
        except OSError:
            pass
