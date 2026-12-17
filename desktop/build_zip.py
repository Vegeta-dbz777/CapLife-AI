"""Build CapLife_AI_Desktop.zip: the app's files for installing the desktop version on a Windows computer.

Run ``python desktop/build_zip.py [output.zip]``. The zip holds one folder, "CapLife AI", with the app, the
model, the installer and, at the top, "Install CapLife AI.bat" and the instructions.
"""
from __future__ import annotations

from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TOP = "CapLife AI"
FOLDERS = ("caplife", "artifacts", "assets", "static", "sample_data", "desktop")
FILES = ("app.py", "requirements.txt", ".streamlit/config.toml")
SKIP_PARTS = {"__pycache__", ".pytest_cache"}
SKIP_SUFFIXES = {".pyc", ".db", ".log", ".zip"}
# At the top of the folder, so they are the first thing seen after unzipping.
TOP_BATCH = {
    "Install CapLife AI.bat": "install.ps1",
    "Uninstall CapLife AI.bat": "uninstall.ps1",
}


def app_files() -> list[Path]:
    files = [ROOT / name for name in FILES]
    for folder in FOLDERS:
        files += sorted(p for p in (ROOT / folder).rglob("*") if p.is_file())
    return [p for p in files
            if not SKIP_PARTS & set(p.relative_to(ROOT).parts) and p.suffix not in SKIP_SUFFIXES
            and p.name not in TOP_BATCH and p.name != "secrets.toml"]


def batch(script: str) -> bytes:
    action = "Installs" if script.startswith("install") else "Removes"
    lines = ["@echo off", f"rem {action} CapLife AI on this computer.",
             f'powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0desktop\\{script}"', "echo.", "pause", ""]
    return "\r\n".join(lines).encode("ascii")


def to_crlf(content: bytes) -> bytes:
    return content.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")


def build(output: Path) -> Path:
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, script in TOP_BATCH.items():
            archive.writestr(f"{TOP}/{name}", batch(script))
        guide = (ROOT / "desktop" / "README.md").read_bytes()
        archive.writestr(f"{TOP}/HOW TO INSTALL.txt", to_crlf(guide))
        for path in app_files():
            content = path.read_bytes()
            if path.suffix == ".ps1":  # Windows PowerShell reads these best with Windows line endings
                content = to_crlf(content)
            archive.writestr(f"{TOP}/{path.relative_to(ROOT).as_posix()}", content)
    return output


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "CapLife_AI_Desktop.zip"
    print(build(target))
