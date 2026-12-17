"""The desktop app's self-update: release zips with a version and manifest, and the updater that swaps them in."""
from __future__ import annotations

import functools
import hashlib
import http.server
import importlib.util
import json
from pathlib import Path
import sys
import threading
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"caplife_{name}", ROOT / "desktop" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_zip = load("build_zip")
update = load("update")


def tree(folder: Path) -> dict[str, str]:
    """Every file under ``folder`` and a hash of its bytes."""
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def installed(tmp_path: Path, version: str = "dev") -> Path:
    """An installed app folder, as the zip unpacks it, with its .venv and a file of the user's own."""
    archive = build_zip.build(tmp_path / "old.zip", version)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(tmp_path / "install")
    root = tmp_path / "install" / "CapLife AI"
    (root / ".venv").mkdir()
    (root / ".venv" / "marker").write_text("packages")
    (root / "my notes.txt").write_text("mine")
    return root


def newer_zip(tmp_path: Path, version: str, requirements: str | None = None) -> Path:
    """A release zip whose app.py (and optionally requirements.txt) differ from the installed one."""
    archive = build_zip.build(tmp_path / "staging.zip", version)
    target = tmp_path / "release" / "CapLife_AI_Desktop.zip"
    target.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as old, zipfile.ZipFile(target, "w") as new:
        for name in old.namelist():
            data = old.read(name)
            if name == "CapLife AI/app.py":
                data += b"\n# new version\n"
            if name == "CapLife AI/requirements.txt" and requirements is not None:
                data = requirements.encode()
            new.writestr(name, data)
    return target


def test_versions_compare_as_numbers_and_dev_is_oldest():
    assert update.parse_version("2026.12.17.5") == (2026, 12, 17, 5)
    assert update.parse_version("dev") == () and update.parse_version("1.0; rm") == ()
    assert update.is_newer("2026.12.17.10", "2026.12.17.9")
    assert update.is_newer("2026.12.17.1", "dev")
    assert not update.is_newer("2026.12.17.1", "2026.12.17.1")
    assert not update.is_newer("2026.12.1.9", "2026.12.17.1")
    assert not update.is_newer("dev", "dev")


def test_the_release_zip_says_its_version_and_the_manifest_checks_it(tmp_path):
    first = build_zip.build(tmp_path / "a" / "CapLife_AI_Desktop.zip", "2026.12.17.1")
    second = build_zip.build(tmp_path / "b" / "CapLife_AI_Desktop.zip", "2026.12.18.2")
    with zipfile.ZipFile(first) as bundle:
        assert bundle.read("CapLife AI/desktop/version.txt").decode().strip() == "2026.12.17.1"
        assert "CapLife AI/desktop/update.py" in bundle.namelist()
    manifest = build_zip.manifest(first, "2026.12.17.1")
    assert manifest["sha256"] == update.file_sha256(first) and manifest["zip"] == "CapLife_AI_Desktop.zip"
    # The same app files give the same fingerprint whatever the version, so unchanged releases are skipped.
    assert manifest["content"] == build_zip.content_hash(second)
    assert manifest["content"] != build_zip.content_hash(newer_zip(tmp_path, "2026.12.18.3"))


def test_an_update_replaces_the_app_files_and_keeps_packages_and_own_files(tmp_path):
    root = installed(tmp_path)
    archive = newer_zip(tmp_path, "2026.12.17.1")
    installs = []
    ok = update.apply(archive, root, status=lambda text: None, loads=lambda folder: True,
                      packages=lambda folder: installs.append(folder) or True)
    assert ok and installs == []  # requirements.txt unchanged: no package install
    assert (root / "app.py").read_text().endswith("# new version\n")
    assert update.installed_version(root) == "2026.12.17.1"
    assert (root / ".venv" / "marker").read_text() == "packages"
    assert (root / "my notes.txt").read_text() == "mine"


def test_new_packages_are_installed_only_when_the_requirements_change(tmp_path):
    root = installed(tmp_path)
    archive = newer_zip(tmp_path, "2026.12.17.1", requirements="streamlit\nnew-package\n")
    installs = []
    assert update.apply(archive, root, status=lambda text: None, loads=lambda folder: True,
                        packages=lambda folder: installs.append(folder) or True)
    assert installs == [root]


@pytest.mark.parametrize("fails", ["loading", "packages"])
def test_a_version_that_does_not_load_is_rolled_back(tmp_path, fails):
    root = installed(tmp_path)
    before = tree(root)
    archive = newer_zip(tmp_path, "2026.12.17.1", requirements="streamlit\nnew-package\n")
    ok = update.apply(archive, root, status=lambda text: None, loads=lambda folder: fails != "loading",
                      packages=lambda folder: fails != "packages")
    assert not ok
    assert {k: v for k, v in tree(root).items() if not k.startswith(".update/")} == before


def test_a_zip_with_files_outside_the_app_folder_is_refused(tmp_path):
    root = installed(tmp_path)
    before = tree(root)
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as bundle:
        bundle.writestr("CapLife AI/app.py", "x")
        bundle.writestr("CapLife AI/../../evil.txt", "x")
    with pytest.raises(ValueError):
        update.apply(bad, root, status=lambda text: None, loads=lambda folder: True, packages=lambda folder: True)
    assert not (tmp_path / "evil.txt").exists()
    assert {k: v for k, v in tree(root).items() if not k.startswith(".update/")} == before


class Releases:
    """A local stand-in for the GitHub Releases page: serves manifest.json and the zip."""

    def __init__(self, folder: Path):
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(folder))
        handler.log_message = lambda *args: None
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/manifest.json"

    def close(self):
        self.server.shutdown()


@pytest.fixture()
def release(tmp_path, monkeypatch):
    archive = newer_zip(tmp_path, "2026.12.17.1")
    (archive.parent / "manifest.json").write_text(json.dumps(build_zip.manifest(archive, "2026.12.17.1")))
    server = Releases(archive.parent)
    monkeypatch.setenv(update.URL_ENV, server.url)
    monkeypatch.delenv(update.OFF_ENV, raising=False)
    yield archive
    server.close()


def test_the_app_downloads_checks_and_installs_the_latest_release(tmp_path, release):
    root = installed(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    shown = []
    # The real check: the new version's code is imported by a separate Python, as on Windows.
    version = update.update(root, data, status=shown.append)
    assert version == "2026.12.17.1" and update.installed_version(root) == "2026.12.17.1"
    assert (root / "app.py").read_text().endswith("# new version\n")
    assert "Updating CapLife AI to version 2026.12.17.1…" in shown
    assert not (root / update.WORK).exists() and not (data / "updating.lock").exists()
    # Opened again: already up to date, nothing to do.
    assert update.update(root, data, status=shown.append) is None


def test_a_download_that_does_not_match_the_manifest_changes_nothing(tmp_path, release):
    root = installed(tmp_path)
    before = tree(root)
    release.write_bytes(release.read_bytes() + b"tampered")
    data = tmp_path / "data"
    data.mkdir()
    assert update.update(root, data, status=lambda text: None) is None
    assert tree(root) == before


def test_without_internet_the_app_opens_as_it_is(tmp_path, monkeypatch):
    root = installed(tmp_path)
    before = tree(root)
    monkeypatch.setenv(update.URL_ENV, "http://127.0.0.1:9/manifest.json")  # nothing listens there
    monkeypatch.delenv(update.OFF_ENV, raising=False)
    data = tmp_path / "data"
    data.mkdir()
    assert update.update(root, data, status=lambda text: None) is None
    assert tree(root) == before


def test_updates_can_be_turned_off_and_never_touch_a_git_checkout(tmp_path, release):
    root = installed(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / update.OFF_FILE).write_text("")
    assert update.updates_off(root, data) and update.update(root, data, status=lambda text: None) is None
    (data / update.OFF_FILE).unlink()
    (root / ".git").mkdir()
    assert update.updates_off(root, data) and update.update(root, data, status=lambda text: None) is None
    assert update.installed_version(root) == "dev"
    assert update.updates_off(ROOT, data)  # this repository itself


def test_the_launcher_updates_before_starting_and_then_restarts_itself(tmp_path, monkeypatch):
    launch = load("launch")
    calls = []
    monkeypatch.setattr(launch.update, "update", lambda root, data, status: (status("Updating…"),
                                                                            calls.append(root), "2026.12.17.1")[2])

    class Splash:
        shown: list[str] = []

        def show(self, text):
            self.shown.append(text)

    assert launch.update_first(Splash(), tmp_path) == "2026.12.17.1"
    assert calls == [launch.ROOT]
    source = (ROOT / "desktop" / "launch.py").read_text()
    assert '"--updated" not in sys.argv[1:] and update_first(splash, data)' in source
    assert source.index("update_first(splash, data)") < source.index("server = subprocess.Popen")


def test_releases_are_published_after_the_tests_pass_on_main(monkeypatch):
    import re
    workflow = (ROOT / ".github" / "workflows" / "desktop-release.yml").read_text()
    tests_name = re.search(r"^name: (.+)$", (ROOT / ".github" / "workflows" / "tests.yml").read_text(), re.M)
    assert re.search(r"workflow_run:\n\s+workflows: \[" + re.escape(tests_name.group(1)) + r"\]", workflow)
    assert "branches: [main]" in workflow and "contents: write" in workflow
    assert "github.event.workflow_run.conclusion == 'success'" in workflow
    assert "github.event.workflow_run.event == 'push'" in workflow  # main, not pull requests
    steps = workflow
    assert "--manifest dist/manifest.json" in steps and "dist/CapLife_AI_Desktop.zip dist/manifest.json" in steps
    # The app reads what the workflow publishes: the latest release's manifest, and the zip under its tag.
    assert '"desktop-v$VERSION"' in steps
    assert update.MANIFEST_URL == "https://github.com/Vegeta-dbz777/CapLife-AI/releases/latest/download/manifest.json"
    monkeypatch.delenv(update.URL_ENV, raising=False)
    assert update.zip_url({"version": "2026.12.17.1", "zip": "CapLife_AI_Desktop.zip"}) == (
        "https://github.com/Vegeta-dbz777/CapLife-AI/releases/download/desktop-v2026.12.17.1/CapLife_AI_Desktop.zip")
