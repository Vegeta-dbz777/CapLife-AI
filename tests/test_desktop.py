"""The desktop version: no sign-in, saving to a file on this computer, bigger uploads, and the launcher."""
import importlib.util
from pathlib import Path
import socket

import pytest
from streamlit.testing.v1 import AppTest

import caplife.accounts as accounts
from caplife import desktop
from caplife.six_rul import example_fleet
from caplife.storage import DatasetStore

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
WORKSPACE_KEY = "caplife_workflow_v07"


@pytest.fixture()
def on_desktop(tmp_path, monkeypatch):
    monkeypatch.setenv(desktop.DESKTOP_ENV, "1")
    monkeypatch.setenv(desktop.DATA_DIR_ENV, str(tmp_path / "data"))
    monkeypatch.setattr(desktop, "start_watchdog", lambda: None)
    accounts._open_store.clear()
    accounts._load_cached.clear()
    yield tmp_path / "data"
    accounts._open_store.clear()
    accounts._load_cached.clear()


def load_launcher():
    spec = importlib.util.spec_from_file_location("caplife_launch", ROOT / "desktop" / "launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_desktop_mode_is_off_unless_the_launcher_turns_it_on(monkeypatch):
    monkeypatch.delenv(desktop.DESKTOP_ENV, raising=False)
    assert not desktop.is_desktop()
    assert desktop.upload_limit_mb() == 8
    assert desktop.saved_where() == "to your account"
    monkeypatch.setenv(desktop.DESKTOP_ENV, "1")
    assert desktop.is_desktop()
    assert desktop.upload_limit_mb() == 100
    assert desktop.saved_where() == "on this computer"
    assert "this computer only" in desktop.upload_note()


def test_saved_data_goes_to_a_file_in_the_chosen_folder(on_desktop):
    assert desktop.data_dir() == on_desktop and on_desktop.is_dir()
    assert desktop.database_path() == on_desktop / "caplife.db"
    assert desktop.database_url() == "sqlite:///" + (on_desktop / "caplife.db").as_posix()
    assert accounts.storage_url() == desktop.database_url()
    assert accounts.current_user() == desktop.LOCAL_USER


def test_the_default_folder_is_the_users_application_data_folder(monkeypatch):
    monkeypatch.delenv(desktop.DATA_DIR_ENV, raising=False)
    monkeypatch.setattr(desktop.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", "C:/Users/me/AppData/Local")
    assert desktop.default_data_dir() == Path("C:/Users/me/AppData/Local") / "CapLife AI"


def test_saving_allows_bigger_files_on_the_desktop(tmp_path, monkeypatch):
    store = DatasetStore(f"sqlite:///{tmp_path / 'store.db'}")
    big = {"data.csv": b"x" * (20 * 1024 * 1024)}
    monkeypatch.delenv(desktop.DESKTOP_ENV, raising=False)
    with pytest.raises(ValueError, match="8 MB"):
        store.save("local", "six_parameter", "big", big)
    monkeypatch.setenv(desktop.DESKTOP_ENV, "1")
    dataset = store.save("local", "six_parameter", "big", big)
    assert store.load("local", dataset) == big
    with pytest.raises(ValueError, match="100 MB"):
        store.save("local", "six_parameter", "huge", {"data.csv": b"x" * (101 * 1024 * 1024)})


def test_the_watchdog_waits_for_the_window_and_stops_after_it_closes():
    idle, seen, stop = desktop.should_stop(0, 0, False)  # still starting: never stop
    assert (idle, seen, stop) == (0, False, False)
    idle, seen, stop = desktop.should_stop(idle, 1, seen)  # the window connects
    assert (idle, seen, stop) == (0, True, False)
    for check in range(1, desktop.IDLE_CHECKS):
        idle, seen, stop = desktop.should_stop(idle, 0, seen)
        assert (idle, stop) == (check, False)
    idle, seen, stop = desktop.should_stop(idle, 1, seen)  # a reload reconnects in time
    assert (idle, stop) == (0, False)
    for _ in range(desktop.IDLE_CHECKS):
        idle, seen, stop = desktop.should_stop(idle, 0, seen)
    assert stop


def test_the_launcher_serves_only_this_computer_without_usage_statistics(tmp_path):
    launch = load_launcher()
    port = launch.free_port()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", port))  # the port is free
    command = launch.server_command(port)
    flags = dict(zip(command[5::2], command[6::2]))
    assert command[1:4] == ["-m", "streamlit", "run"] and command[4] == str(ROOT / "app.py")
    assert flags["--server.address"] == "127.0.0.1"
    assert flags["--server.port"] == str(port)
    assert flags["--browser.gatherUsageStats"] == "false"
    assert flags["--server.headless"] == "true"
    assert flags["--server.maxUploadSize"] == "100"
    assert flags["--client.toolbarMode"] == "viewer"  # keeps the menu the Dark mode switch uses, hides Deploy
    env = launch.server_environment(tmp_path)
    assert env[desktop.DESKTOP_ENV] == "1" and env[desktop.DATA_DIR_ENV] == str(tmp_path)
    assert launch.running_port(tmp_path) is None  # nothing running yet


def test_the_app_window_neither_signs_in_nor_syncs_and_is_titled_by_the_app(tmp_path):
    launch = load_launcher()
    edge = launch.window_command("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "http://x/", tmp_path)
    chrome = launch.window_command("C:/Program Files/Google/Chrome/Application/chrome.exe", "http://x/", tmp_path)
    for command in (edge, chrome):
        assert "--app=http://x/" in command and "--disable-sync" in command
        assert f"--user-data-dir={tmp_path / 'window'}" in command
        assert "--inprivate" not in command and "--incognito" not in command  # Edge would add [InPrivate] to the title
    # Sign-in is off in the window's own profile, keeping what the browser saved there.
    import json
    preferences = tmp_path / "window" / "Default" / "Preferences"
    launch.keep_window_signed_out(tmp_path / "window")
    assert json.loads(preferences.read_text())["signin"] == {"allowed": False, "allowed_on_next_startup": False}
    preferences.write_text(json.dumps({"signin": {"allowed": True}, "kept": 1}))
    launch.keep_window_signed_out(tmp_path / "window")
    saved = json.loads(preferences.read_text())
    assert saved["signin"]["allowed"] is False and saved["kept"] == 1
    preferences.write_text("not json")
    launch.keep_window_signed_out(tmp_path / "window")  # a damaged file is left alone, the window still opens
    assert preferences.read_text() == "not json"


def test_the_desktop_app_has_no_sign_in_and_says_where_data_stays(on_desktop):
    app = AppTest.from_file(APP, default_timeout=120)
    app.run()
    assert not app.exception, app.exception
    assert not app.get("button") or all("Sign in" not in b.label for b in app.get("button"))
    assert "[Privacy](/?page=privacy)" in [m.value for m in app.sidebar.markdown]  # this app, not the website
    app.sidebar.radio(key=WORKSPACE_KEY).set_value("My saved datasets").run()
    assert not app.exception, app.exception
    assert any("No datasets saved yet" in i.value for i in app.info)
    measurements, _ = example_fleet()
    app.get("file_uploader")[0].upload("bench.csv", measurements.to_csv(index=False).encode(), "text/csv").run()
    app.button(key="caplife_mydata_upload_save").click().run()
    assert not app.exception, app.exception
    assert (on_desktop / "caplife.db").is_file()
    saved = DatasetStore(desktop.database_url()).list(desktop.LOCAL_USER["id"])
    assert saved["name"].tolist() == ["bench"]


def test_the_desktop_privacy_page_names_the_file_on_this_computer(on_desktop):
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params["page"] = "privacy"
    app.run()
    assert not app.exception, app.exception
    text = " ".join(m.value for m in app.markdown)
    assert "desktop version" in text and str(on_desktop / "caplife.db") in text
    assert "Google" not in text


def test_the_desktop_zip_holds_the_app_and_the_installer_but_no_secrets(tmp_path):
    import zipfile
    spec = importlib.util.spec_from_file_location("caplife_build_zip", ROOT / "desktop" / "build_zip.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    archive = zipfile.ZipFile(module.build(tmp_path / "desktop.zip"))
    names = set(archive.namelist())
    top = "CapLife AI/"
    for needed in ("Install CapLife AI.bat", "HOW TO INSTALL.txt", "app.py", "requirements.txt",
                   ".streamlit/config.toml", "desktop/launch.py", "desktop/install.ps1", "caplife/desktop.py",
                   "artifacts/six_rul/model.pt", "static/fonts/inter-latin-wght-normal.woff2"):
        assert top + needed in names
    assert not any("secrets.toml" in n or "__pycache__" in n or n.endswith(".db") for n in names)
    assert b"\r\n" in archive.read(top + "Install CapLife AI.bat")
    assert b"desktop\\install.ps1" in archive.read(top + "Install CapLife AI.bat")


def test_install_lists_the_app_in_installed_apps_and_uninstall_removes_it():
    import re
    install = (ROOT / "desktop" / "install.ps1").read_text(encoding="ascii")
    uninstall = (ROOT / "desktop" / "uninstall.ps1").read_text(encoding="ascii")
    key = r"HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\CapLifeAI"
    assert re.search(r"\$UninstallKey = '(.+)'", install).group(1) == key
    assert re.search(r"\$UninstallKey = '(.+)'", uninstall).group(1) == key
    for value in ("DisplayName", "DisplayIcon", "UninstallString", "InstallLocation", "EstimatedSize"):
        assert value in install
    assert "Remove-Item $UninstallKey" in uninstall


def test_uninstall_stops_the_app_and_says_while_it_removes_the_environment():
    uninstall = (ROOT / "desktop" / "uninstall.ps1").read_text(encoding="ascii")
    # The server's process from running.json, only if it is the app's own Python.
    assert "'running.json'" in uninstall and "taskkill.exe /PID $server.Id /T /F" in uninstall
    assert "$server.Path.StartsWith($Venv" in uninstall
    # And the app's window: only the browser started with the app's own profile folder.
    assert "$WindowProfile = '--user-data-dir=' + (Join-Path $Data 'window')" in uninstall
    assert f"--user-data-dir={Path('data') / 'window'}" in load_launcher().window_command("msedge.exe", "u", Path("data"))
    said = uninstall.index("This takes a minute or two")
    assert said < uninstall.index("rd /s /q") < uninstall.index("Remove-Item $UninstallKey")


def test_uninstall_asks_nothing_and_deletes_the_saved_data():
    uninstall = (ROOT / "desktop" / "uninstall.ps1").read_text(encoding="ascii")
    assert "Read-Host" not in uninstall
    assert "try { Remove-Item $Data -Recurse -Force;" in uninstall
    assert "$Data = Join-Path $env:LOCALAPPDATA 'CapLife AI'" in uninstall  # the folder desktop.data_dir() uses


def test_uninstall_removes_only_the_zips_own_files_from_the_app_folder(tmp_path):
    import re
    import zipfile
    spec = importlib.util.spec_from_file_location("caplife_build_zip", ROOT / "desktop" / "build_zip.py")
    build_zip = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_zip)
    uninstall = (ROOT / "desktop" / "uninstall.ps1").read_text(encoding="ascii")
    listed = re.search(r"\$AppItems = @\((.+?)\)", uninstall, re.S).group(1)
    items = set(re.findall(r"'([^']+)'", listed))
    archive = build_zip.build(tmp_path / "app.zip")
    top = {name.split("/")[1] for name in zipfile.ZipFile(archive).namelist()}
    assert top <= items and items - top == {".update", ".venv", "__pycache__"}
    # Never in a git checkout; the folder itself only once it is empty; after this window has closed.
    assert "-not (Test-Path (Join-Path $App '.git'))" in uninstall
    assert "if (-not (Get-ChildItem -LiteralPath `$app -Force))" in uninstall
    assert "Wait-Process -Id" in uninstall and "-WorkingDirectory $env:TEMP" in uninstall


def test_install_installs_python_when_none_is_found():
    install = (ROOT / "desktop" / "install.ps1").read_text(encoding="ascii")
    assert "function Install-Python" in install and "'Python.Python.3.12'" in install
    assert "--scope user" in install  # no administrator rights needed
    # Without winget (or if it fails), Python's own installer, quietly and for this user only.
    assert "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe" in install
    assert "'/quiet', 'InstallAllUsers=0'" in install
    # Nothing to type: the installer never stops to ask.
    assert "Read-Host" not in install
    # Found again right after installing, even though this window's PATH predates the install.
    assert "Programs\\Python" in install
    assert install.index("Install-Python\n    $Python = Find-Python") < install.index("Fail (\"Python 3.11 to 3.14 was not found")


def test_install_checks_for_the_visual_cpp_runtime_pytorch_needs():
    install = (ROOT / "desktop" / "install.ps1").read_text(encoding="ascii")
    assert "https://aka.ms/vs/17/release/vc_redist.x64.exe" in install  # Microsoft's own installer
    # Every runtime file the PyTorch Windows libraries import, including the newer threads and atomic_wait files.
    for dll in ("vcruntime140.dll", "vcruntime140_1.dll", "vcruntime140_threads.dll", "msvcp140.dll",
                "msvcp140_atomic_wait.dll"):
        assert dll in install
    assert "[version]'14.40'" in install
    # Checked (and offered) before the packages are installed, and named if the final check fails.
    assert install.index("Step 'Checking the Microsoft Visual C++ runtime'") < install.index("pip install -r")
    assert "Microsoft Visual C++ runtime is missing" in install


def test_the_diagnosis_reads_which_libraries_a_windows_file_needs(tmp_path):
    spec = importlib.util.spec_from_file_location("caplife_diagnose", ROOT / "desktop" / "diagnose.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # A minimal 64-bit Windows library whose import table names two DLLs.
    import struct
    data = bytearray(0x400)
    struct.pack_into("<I", data, 0x3C, 0x80)                     # where the PE header starts
    data[0x80:0x84] = b"PE\0\0"
    struct.pack_into("<HH", data, 0x84, 0x8664, 1)                # machine, one section
    struct.pack_into("<H", data, 0x94, 240)                       # optional header size
    struct.pack_into("<H", data, 0x98, 0x20B)                     # 64-bit optional header
    struct.pack_into("<I", data, 0x98 + 112 + 8, 0x1000)          # import table at RVA 0x1000
    struct.pack_into("<IIII", data, 0x98 + 240 + 8, 0x200, 0x1000, 0x200, 0x200)  # section: RVA 0x1000 -> file 0x200
    for index, name_rva in enumerate((0x1080, 0x10A0)):
        struct.pack_into("<I", data, 0x200 + 20 * index + 12, name_rva)
    data[0x280:0x280 + 13] = b"msvcp140.dll\0"
    data[0x2A0:0x2A0 + 25] = b"vcruntime140_threads.dll\0"
    library = tmp_path / "example.dll"
    library.write_bytes(bytes(data))
    assert module.pe_imports(library) == ["msvcp140.dll", "vcruntime140_threads.dll"]
