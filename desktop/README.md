# CapLife AI desktop version (Windows)

The desktop version is the same app as the website, running on one computer. It opens in its own window,
needs no sign-in, and sends nothing over the internet: files are read and processed on the computer, and
saved datasets and models stay in a file on it. It is meant for data that cannot be uploaded to a website.

The internet is needed once, to install the app's packages (about 1 GB). After that the app works offline,
and updates itself whenever it is opened with internet (see *Updates*).

Download the latest `CapLife_AI_Desktop.zip` from
<https://github.com/Vegeta-dbz777/CapLife-AI/releases/latest>.

## Install

1. Unzip `CapLife_AI_Desktop.zip` into a folder that is **not** synced by OneDrive, for example
   `C:\Users\<name>\CapLife AI`. The installer puts about 1 GB of packages inside this folder.
2. Double-click **Install CapLife AI.bat** in that folder. A black window shows the steps; it takes 5 to 15
   minutes. When it says *CapLife AI is installed*, press a key to close it.
   - Nothing needs typing: anything missing is downloaded and installed on its own.
     - **Python** (3.11 to 3.14): if the computer has none, the installer installs Python 3.12.
     - The **Microsoft Visual C++ runtime** the app's AI engine needs: if it is missing or too old, the
       installer installs Microsoft's latest. Windows then asks *Do you want to allow this app to make
       changes to your device?*: click **Yes**. This is the only click, and Windows requires it.
   - If Python cannot be installed (for example on a managed company computer), install **Python 3.12** from
     <https://www.python.org/downloads/windows/>, tick **Add python.exe to PATH** in its first screen,
     and run **Install CapLife AI.bat** again.
3. A **CapLife AI** shortcut is now on the desktop and in the Start menu, and CapLife AI is listed in
   **Settings > Apps > Installed apps**.

If Windows shows *Windows protected your PC*, click **More info**, then **Run anyway**.

## Use

- Double-click **CapLife AI** on the desktop. A small *Starting CapLife AI…* window appears, then the app
  opens in its own window (Microsoft Edge or Google Chrome in app mode, or the default browser).
  The first start can take up to a minute.
- Close the app window when done. The app stops by itself about 30 seconds later.
- Double-clicking the shortcut while the app is running opens another window on it.

## Updates

CapLife AI keeps itself up to date:

- **Opened with internet, a newer version available:** it installs by itself. The small start-up window
  says *Updating CapLife AI to version …*, then the app opens on the new version. Most updates take a few
  seconds; one that needs new packages can take a few minutes.
- **Opened with internet, already up to date:** it opens normally, with no message.
- **Opened without internet:** it opens normally, unless it saw a newer version while it was last open with
  internet (it checks about every 30 minutes while open). Then it asks *Update available … Update the app?*
  - **Yes**, with the internet now turned on: it updates, then opens the new version.
  - **Yes**, still without internet: it says the update can't be installed without internet and asks
    *Keep using the old version?* **Yes** opens the version you have, and the update is offered again next time.
  - **No**: it opens the version you have.

Nothing about you or your files is sent, saved datasets and models are kept, and if a new version does not
load, the app keeps the old one. The version is shown in **Installed apps**.

To turn updates off on a computer that must never go online, create an empty file named `no-updates.txt` in
`%LOCALAPPDATA%\CapLife AI`.

New versions are published automatically: when a change is merged into the project's main branch and its
tests pass, GitHub builds the zip and publishes it as a release, unless the app's files did not change.

## Where things are kept

| What | Where |
| --- | --- |
| Saved datasets and trained models | `%LOCALAPPDATA%\CapLife AI\caplife.db` |
| Log of the last start (for problems) | `%LOCALAPPDATA%\CapLife AI\server.log` |
| The app and its packages | the folder it was unzipped into |

Saved items can be downloaded or deleted on the **My Data** page. To open the data folder, paste
`%LOCALAPPDATA%\CapLife AI` into the address bar of File Explorer.

## Offline check

Turn off Wi-Fi (or unplug the network cable), start the app and use it as normal. Everything works,
because the app, its model and its fonts are all on the computer.

## Uninstall

Open **Settings > Apps > Installed apps**, find **CapLife AI** and click **Uninstall** (or double-click
**Uninstall CapLife AI.bat**). It closes the app if it is open and removes the shortcuts and the packages.
It also deletes the saved datasets and trained models, without asking, so download any you want to keep
from **My Data** first. When its window closes, the app folder is removed as well (any files of your own in
it are kept).

## Problems

| Problem | What to do |
| --- | --- |
| *Python 3.11 to 3.14 was not found* | Install Python 3.12 (step 1), then run the installer again. |
| *Could not install the packages* | Check the internet connection. A company network may block downloads: try another network. |
| *Microsoft Visual C++ runtime is missing* | Install it from <https://aka.ms/vs/17/release/vc_redist.x64.exe> (click **Install**), then run the installer again. |
| *The packages were installed, but the app could not be loaded* | Double-click **Diagnose CapLife AI.bat** in the `desktop` folder and send the report it shows (also saved as `%LOCALAPPDATA%\CapLife AI\diagnose.txt`). |
| *CapLife AI could not start* | Open `%LOCALAPPDATA%\CapLife AI\server.log` and send it to the developer. |
| The window does not open | Start the app again, or open the address shown in `server.log` in a browser. |

## How it works

`launch.py` starts the app's server on this computer only (address 127.0.0.1, which other computers cannot
reach) with usage statistics off and `CAPLIFE_DESKTOP=1` set. In that mode the app skips sign-in, saves to
the SQLite file above, accepts uploads up to 100 MB, and stops once its windows are closed
(`caplife/desktop.py`). Run `python desktop/build_zip.py` to build `CapLife_AI_Desktop.zip`.
