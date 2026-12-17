# Install CapLife AI on this Windows computer: a private Python environment in the app folder (.venv), the
# app's packages, and a "CapLife AI" shortcut on the desktop and in the Start menu.
# Run "Install CapLife AI.bat" in this folder; it runs this script. Installing needs the internet once
# (about 1 GB of packages). After that the app runs without it.
$ErrorActionPreference = 'Stop'
$App = Split-Path -Parent $PSScriptRoot
$Venv = Join-Path $App '.venv'
# The entry that lists CapLife AI in Settings > Apps > Installed apps (per user: no administrator rights needed).
$UninstallKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\CapLifeAI'

function Step($text) { Write-Host ''; Write-Host "== $text" -ForegroundColor Cyan }
function Fail($text) { Write-Host ''; Write-Host $text -ForegroundColor Red; exit 1 }

function Find-Python {
    # Python 3.11 to 3.14 (3.12 preferred), through the Python launcher (py) or on PATH.
    foreach ($version in '3.12', '3.11', '3.13', '3.14') {
        try {
            $exe = & py "-$version" -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $exe) { return $exe.Trim() }
        } catch {}
    }
    foreach ($name in 'python', 'python3') {
        try {
            $out = & $name -c "import sys; print((3, 11) <= sys.version_info[:2] <= (3, 14), sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $out -match '^True (.+)$') { return $Matches[1].Trim() }
        } catch {}
    }
    # Installed but not on PATH (for example just installed by Install-Python): Python's usual folders.
    foreach ($folder in @((Join-Path $env:LOCALAPPDATA 'Programs\Python'), $env:ProgramFiles)) {
        if (-not $folder) { continue }
        foreach ($version in '312', '311', '313', '314') {
            $exe = Join-Path $folder "Python$version\python.exe"
            if (Test-Path $exe) { return $exe }
        }
    }
    return $null
}

# Python's own installer, used when winget is missing or fails: 3.12.10 is the last 3.12 release with one.
$PythonUrl = 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe'

function Download($url, $file) {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor
        [Net.SecurityProtocolType]::Tls12
    $ProgressPreference = 'SilentlyContinue'  # Windows PowerShell downloads far faster without the progress bar
    Write-Host "Downloading $url"
    Invoke-WebRequest -Uri $url -OutFile $file -UseBasicParsing
}

function Install-Python {
    # Install Python 3.12 without asking: with winget, the app installer built into Windows 10 and 11, or
    # else with Python's own installer from python.org. Both for this Windows user only: no administrator rights.
    Write-Host 'CapLife AI needs Python 3.11 to 3.14, and none was found on this computer.' -ForegroundColor Yellow
    Write-Host 'Installing Python 3.12 (free, 1 to 3 minutes).'
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        $common = @('install', '--exact', '--id', 'Python.Python.3.12', '--source', 'winget', '--silent',
                    '--accept-package-agreements', '--accept-source-agreements', '--disable-interactivity')
        & winget @common --scope user
        if (Find-Python) { return }
    }
    $setup = Join-Path $env:TEMP 'python-3.12-amd64.exe'
    try {
        Download $PythonUrl $setup
        Write-Host 'Installing Python 3.12.'
        $run = Start-Process -FilePath $setup -Wait -PassThru -ArgumentList '/quiet', 'InstallAllUsers=0',
            'InstallLauncherAllUsers=0', 'PrependPath=1', 'Include_test=0', 'Include_doc=0'
        if ($run.ExitCode -ne 0) {
            Write-Host "Python's installer ended with code $($run.ExitCode)." -ForegroundColor Yellow
        }
    } catch {
        Write-Host "Could not install Python: $($_.Exception.Message)" -ForegroundColor Yellow
    } finally {
        Remove-Item $setup -ErrorAction SilentlyContinue
    }
}

# PyTorch (the app's AI engine) needs the Microsoft Visual C++ 2015-2022 runtime (x64), which not every
# Windows computer has. Microsoft's own installer adds it.
$VCRuntimeUrl = 'https://aka.ms/vs/17/release/vc_redist.x64.exe'

function Test-VCRuntime {
    # True if the runtime's files PyTorch loads are in Windows' system folder and recent enough. Older
    # runtimes lack vcruntime140_threads.dll, which PyTorch 2.16 needs, so 14.40 (Visual Studio 2022) or later.
    $folder = if ([Environment]::Is64BitProcess) { 'System32' } else { 'Sysnative' }
    foreach ($dll in 'vcruntime140.dll', 'vcruntime140_1.dll', 'vcruntime140_threads.dll', 'msvcp140.dll',
                     'msvcp140_atomic_wait.dll') {
        $file = Join-Path (Join-Path $env:SystemRoot $folder) $dll
        if (-not (Test-Path $file)) { return $false }
        $info = (Get-Item $file).VersionInfo
        if ([version]"$($info.FileMajorPart).$($info.FileMinorPart)" -lt [version]'14.40') { return $false }
    }
    return $true
}

function Install-VCRuntime {
    Write-Host 'The AI engine needs a recent Microsoft Visual C++ runtime, which this computer does not have.' `
        -ForegroundColor Yellow
    Write-Host 'Installing it from Microsoft (free, about a minute).'
    $setup = Join-Path $env:TEMP 'vc_redist.x64.exe'
    try {
        Download $VCRuntimeUrl $setup
        # It installs for the whole computer, so Windows itself asks for permission once (it cannot be skipped).
        Write-Host 'When Windows asks "Do you want to allow this app to make changes", click Yes.'
        $run = Start-Process -FilePath $setup -ArgumentList '/install', '/passive', '/norestart' `
            -Verb RunAs -Wait -PassThru
        # 0: installed; 1638: a newer version is already there; 3010: installed, a restart is recommended
        if ($run.ExitCode -eq 3010) {
            Write-Host 'Installed. Windows recommends a restart; it can wait until CapLife AI is installed.'
        } elseif ($run.ExitCode -notin 0, 1638) {
            Write-Host "The runtime installer ended with code $($run.ExitCode)." -ForegroundColor Yellow
        }
    } catch {
        Write-Host "Could not install the runtime: $($_.Exception.Message)" -ForegroundColor Yellow
    } finally {
        Remove-Item $setup -ErrorAction SilentlyContinue
    }
}

Write-Host 'CapLife AI - desktop installation' -ForegroundColor Green
Write-Host "App folder: $App"

Step 'Looking for Python 3.11 to 3.14'
$Python = Find-Python
if (-not $Python) {
    Install-Python
    $Python = Find-Python
}
if (-not $Python) {
    Fail ("Python 3.11 to 3.14 was not found.`n" +
          "Install Python 3.12 from https://www.python.org/downloads/windows/ (tick 'Add python.exe to PATH'),`n" +
          "or run:  winget install Python.Python.3.12`n" +
          "Then run 'Install CapLife AI.bat' again.")
}
Write-Host "Using $Python"

Step 'Checking the Microsoft Visual C++ runtime'
if (-not (Test-VCRuntime)) { Install-VCRuntime }
if (Test-VCRuntime) {
    Write-Host 'Found'
} else {
    Write-Host ("Not installed. The app may not start without it: install it from`n  $VCRuntimeUrl`n" +
                "and run 'Install CapLife AI.bat' again if the check at the end fails.") -ForegroundColor Yellow
}

Step 'Creating the app''s own Python environment (.venv)'
if (-not (Test-Path (Join-Path $Venv 'Scripts\python.exe'))) {
    & $Python -m venv $Venv
    if ($LASTEXITCODE -ne 0) { Fail 'Could not create the Python environment.' }
}
$VenvPython = Join-Path $Venv 'Scripts\python.exe'
$VenvPythonW = Join-Path $Venv 'Scripts\pythonw.exe'

Step 'Installing the app''s packages (this can take several minutes)'
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { Fail 'Could not update pip. Check the internet connection and try again.' }
& $VenvPython -m pip install -r (Join-Path $App 'requirements.txt')
if ($LASTEXITCODE -ne 0) { Fail 'Could not install the packages. Check the internet connection and try again.' }

Step 'Checking the app'
Push-Location $App
& $VenvPython -c "import streamlit, torch, caplife.six_rul, caplife.rul_workflow; print('OK')"
$ok = $LASTEXITCODE -eq 0
Pop-Location
if (-not $ok -and -not (Test-VCRuntime)) {
    Fail ("The app could not be loaded because the Microsoft Visual C++ runtime is missing.`n" +
          "Install it from $VCRuntimeUrl (click Install, then Yes),`n" +
          "then run 'Install CapLife AI.bat' again.")
}
if (-not $ok) { Fail 'The packages were installed, but the app could not be loaded.' }

Step 'Creating shortcuts'
$Shell = New-Object -ComObject WScript.Shell
$Places = @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))
foreach ($place in $Places) {
    if (-not $place) { continue }
    $link = $Shell.CreateShortcut((Join-Path $place 'CapLife AI.lnk'))
    $link.TargetPath = $VenvPythonW
    $link.Arguments = '"' + (Join-Path $App 'desktop\launch.py') + '"'
    $link.WorkingDirectory = $App
    $link.IconLocation = (Join-Path $App 'desktop\caplife.ico') + ',0'
    $link.Description = 'CapLife AI: capacitor health and remaining life. Runs on this computer only.'
    $link.Save()
    Write-Host "Shortcut: $(Join-Path $place 'CapLife AI.lnk')"
}

Step 'Adding CapLife AI to Installed apps'
# The version this zip holds; the app updates itself (and this number) when a newer one is published.
$VersionFile = Join-Path $PSScriptRoot 'version.txt'
$Version = if (Test-Path $VersionFile) { (Get-Content $VersionFile -Raw).Trim() } else { '' }
if (-not $Version -or $Version -eq 'dev') { $Version = '1.0' }
$Uninstaller = @((Join-Path $App 'Uninstall CapLife AI.bat'), (Join-Path $PSScriptRoot 'Uninstall CapLife AI.bat')) |
    Where-Object { Test-Path $_ } | Select-Object -First 1
try {
    if (-not $Uninstaller) { throw 'Uninstall CapLife AI.bat was not found' }
    $bytes = (Get-ChildItem $App -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum
    New-Item -Path $UninstallKey -Force | Out-Null
    $text = @{
        DisplayName     = 'CapLife AI'
        DisplayVersion  = $Version
        Publisher       = 'CapLife AI'
        Comments        = 'Capacitor health and remaining life. Runs on this computer only.'
        DisplayIcon     = (Join-Path $App 'desktop\caplife.ico')
        InstallLocation = $App
        InstallDate     = (Get-Date -Format 'yyyyMMdd')
        UninstallString = '"' + $Uninstaller + '"'
    }
    foreach ($name in $text.Keys) {
        New-ItemProperty -Path $UninstallKey -Name $name -Value $text[$name] -PropertyType String -Force | Out-Null
    }
    $numbers = @{ EstimatedSize = [int]($bytes / 1KB); NoModify = 1; NoRepair = 1 }
    foreach ($name in $numbers.Keys) {
        New-ItemProperty -Path $UninstallKey -Name $name -Value $numbers[$name] -PropertyType DWord -Force | Out-Null
    }
    Write-Host ('Listed in Settings > Apps > Installed apps ({0:N1} GB)' -f ($bytes / 1GB))
} catch {
    Write-Host "Could not add CapLife AI to Installed apps ($($_.Exception.Message)). The app still works." -ForegroundColor Yellow
}

Write-Host ''
Write-Host 'CapLife AI is installed.' -ForegroundColor Green
Write-Host 'Double-click "CapLife AI" on the desktop to start it. It runs on this computer only.'
