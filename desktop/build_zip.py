"""Build CapLife_AI_Desktop.zip: the app's files for installing the desktop version on a Windows computer.

Run ``python desktop/build_zip.py [output.zip] [--version V] [--manifest manifest.json]``. The zip holds one folder, "CapLife AI", with the app, the
model, the installer and, at the top, "Install CapLife AI.bat" and the instructions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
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
            and p.name not in TOP_BATCH and p.name not in ("secrets.toml", "version.txt")]


def batch(script: str) -> bytes:
    action = "Installs" if script.startswith("install") else "Removes"
    lines = ["@echo off", f"rem {action} CapLife AI on this computer.",
             f'powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0desktop\\{script}"', "echo.", "pause", ""]
    return "\r\n".join(lines).encode("ascii")


def to_crlf(content: bytes) -> bytes:
    return content.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")


def build(output: Path, version: str = "dev") -> Path:
    """The zip, with ``desktop/version.txt`` saying which version it is (the updater compares it)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr(f"{TOP}/desktop/version.txt", version + "\n")
        for name, script in TOP_BATCH.items():
            archive.writestr(f"{TOP}/{name}", batch(script))
        guide = (ROOT / "desktop" / "README.md").read_bytes()
        archive.writestr(f"{TOP}/HOW TO INSTALL.txt", to_crlf(guide))
        for path in app_files():
            content = path.read_bytes()
            if path.suffix in (".ps1", ".bat"):  # Windows reads these best with Windows line endings
                content = to_crlf(content)
            archive.writestr(f"{TOP}/{path.relative_to(ROOT).as_posix()}", content)
    return output


def content_hash(archive: Path) -> str:
    """A fingerprint of the app's files, the version number left out: equal when nothing changed."""
    digest = hashlib.sha256()
    with zipfile.ZipFile(archive) as bundle:
        for name in sorted(bundle.namelist()):
            if name != f"{TOP}/desktop/version.txt":
                digest.update(name.encode("utf-8") + b"\0" + bundle.read(name) + b"\0")
    return digest.hexdigest()


def manifest(archive: Path, version: str) -> dict:
    """What the updater reads from the latest release: the version, and how to check the zip it downloads."""
    data = archive.read_bytes()
    return {"version": version, "zip": archive.name, "sha256": hashlib.sha256(data).hexdigest(),
            "content": content_hash(archive),
            "requirements": hashlib.sha256((ROOT / "requirements.txt").read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", default=str(ROOT / "CapLife_AI_Desktop.zip"))
    parser.add_argument("--version", default="dev")
    parser.add_argument("--manifest", help="also write the release manifest (JSON) here")
    args = parser.parse_args()
    target = build(Path(args.output), args.version)
    if args.manifest:
        Path(args.manifest).write_text(json.dumps(manifest(target, args.version), indent=2) + "\n",
                                       encoding="utf-8")
    print(target)
