"""Find out why the app's AI engine (PyTorch) does not load on this computer, and save a report.

"Diagnose CapLife AI.bat" runs this with the app's own Python. It prints Windows, Python, processor and
Microsoft Visual C++ runtime details, tries to load every PyTorch library file one by one and, for each that
fails, names the files it needs that cannot be found. The report is also saved as diagnose.txt in the app's
data folder (%LOCALAPPDATA%\\CapLife AI). Nothing is sent anywhere.
"""
from __future__ import annotations

import ctypes
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys

LINES: list[str] = []


def say(text: str = "") -> None:
    print(text)
    LINES.append(text)


def pe_imports(path: Path) -> list[str]:
    """The DLL names a Windows library file imports (read from its import table)."""
    data = path.read_bytes()
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    sections, optional_size = struct.unpack_from("<H", data, pe + 6)[0], struct.unpack_from("<H", data, pe + 20)[0]
    optional = pe + 24
    directories = optional + (112 if struct.unpack_from("<H", data, optional)[0] == 0x20B else 96)
    import_rva = struct.unpack_from("<I", data, directories + 8)[0]
    table = optional + optional_size
    spans = [struct.unpack_from("<IIII", data, table + 40 * i + 8) for i in range(sections)]

    def offset(rva: int) -> int:
        for size, address, _raw_size, raw in spans:
            if address <= rva < address + max(size, _raw_size):
                return rva - address + raw
        raise ValueError(rva)

    names, entry = [], offset(import_rva) if import_rva else None
    while entry is not None:
        name_rva = struct.unpack_from("<I", data, entry + 12)[0]
        if not name_rva:
            break
        start = offset(name_rva)
        names.append(data[start:data.index(b"\0", start)].decode("ascii", "replace"))
        entry += 20
    return names


def loads(name_or_path: str) -> str | None:
    """None if Windows can load it, else the error."""
    try:
        ctypes.WinDLL(name_or_path)
        return None
    except OSError as error:
        return str(error)


def file_version(path: Path) -> str:
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", f"(Get-Item '{path}').VersionInfo.FileVersion"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return out or "unknown"
    except Exception as error:  # noqa: BLE001
        return f"unknown ({error})"


def main() -> None:
    say("CapLife AI - diagnosis")
    say(f"Windows: {platform.platform()}  build {sys.getwindowsversion().build}")
    say(f"Python: {sys.version.split()[0]}  {sys.executable}  (base: {sys.base_prefix})")
    say(f"Processor: {platform.processor()}")
    feature = ctypes.windll.kernel32.IsProcessorFeaturePresent
    say(f"AVX: {bool(feature(39))}  AVX2: {bool(feature(40))}")
    system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    for dll in ("vcruntime140.dll", "vcruntime140_1.dll", "vcruntime140_threads.dll", "msvcp140.dll",
                "msvcp140_atomic_wait.dll"):
        path = system / dll
        say(f"{dll}: {file_version(path) if path.exists() else 'MISSING'}")
    try:
        say(f"torch package: {importlib.metadata.version('torch')}")
    except importlib.metadata.PackageNotFoundError:
        say("torch package: NOT INSTALLED")
        return
    torch_dir = Path(importlib.util.find_spec("torch").submodule_search_locations[0])
    lib = torch_dir / "lib"
    os.add_dll_directory(str(lib))
    os.add_dll_directory(sys.base_prefix)
    candidates = sorted(lib.glob("*.dll")) + sorted(torch_dir.glob("_C*.pyd"))
    failed = []
    for _ in range(3):  # a few passes, so files load after the ones they need
        failed = [path for path in candidates if loads(str(path))]
    say(f"PyTorch library files: {len(candidates)}, failing to load: {len(failed)}")
    for path in failed:
        say(f"  {path.name}: {loads(str(path))}")
        try:
            missing = [name for name in pe_imports(path)
                       if not name.lower().startswith(("api-ms-", "ext-ms-")) and loads(name)]
        except Exception as error:  # noqa: BLE001
            missing = [f"(could not read imports: {error})"]
        say(f"    needs, not found: {', '.join(missing) if missing else 'none (a file further down the chain)'}")
    if not failed:
        try:
            import torch  # noqa: F401
            say(f"import torch: OK ({torch.__version__})")
        except Exception as error:  # noqa: BLE001
            say(f"import torch: FAILED: {error}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001
        say(f"Diagnosis stopped: {error!r}")
    folder = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "CapLife AI"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "diagnose.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print(f"\nSaved to {folder / 'diagnose.txt'}")
