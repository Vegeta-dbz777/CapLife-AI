# Remove CapLife AI's shortcuts and its Python environment (.venv). Saved datasets and models are kept unless
# you choose to delete them too. "Uninstall CapLife AI.bat" runs this script, and so does Uninstall in
# Settings > Apps > Installed apps.
$ErrorActionPreference = 'Stop'
$App = Split-Path -Parent $PSScriptRoot
$Data = Join-Path $env:LOCALAPPDATA 'CapLife AI'

foreach ($place in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) {
    if (-not $place) { continue }
    $link = Join-Path $place 'CapLife AI.lnk'
    if (Test-Path $link) { Remove-Item $link; Write-Host "Removed $link" }
}
$UninstallKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\CapLifeAI'

$Venv = Join-Path $App '.venv'
# Stop the app if it is still running (its server closes itself about 30 seconds after the window), so that
# none of its files are in use.
$Lock = Join-Path $Data 'running.json'
if (Test-Path $Lock) {
    try {
        $server = Get-Process -Id (Get-Content $Lock -Raw | ConvertFrom-Json).pid -ErrorAction Stop
        if ($server.Path -and $server.Path.StartsWith($Venv, [StringComparison]::OrdinalIgnoreCase)) {
            & taskkill.exe /PID $server.Id /T /F | Out-Null
            Start-Sleep -Seconds 2
            Write-Host 'Stopped the running CapLife AI app'
        }
    } catch {}
}
# Close the app's window too (the browser started with its own profile in the data folder), whose files would
# otherwise stay in use.
$WindowProfile = '--user-data-dir=' + (Join-Path $Data 'window')
try {
    $windows = @(Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object {
        $_.CommandLine -and $_.CommandLine.IndexOf($WindowProfile, [StringComparison]::OrdinalIgnoreCase) -ge 0 })
    foreach ($window in $windows) { Stop-Process -Id $window.ProcessId -Force -ErrorAction SilentlyContinue }
    if ($windows) { Start-Sleep -Seconds 2; Write-Host 'Closed the CapLife AI window' }
} catch {}
if (Test-Path $Venv) {
    Write-Host "Removing the app's Python environment (about 1.3 GB). This takes a minute or two..."
    # rd is far faster than Remove-Item for tens of thousands of files. A file it cannot remove is reported below.
    try { & cmd.exe /c rd /s /q "`"$Venv`"" 2>$null } catch {}
    if (Test-Path $Venv) { try { Remove-Item $Venv -Recurse -Force } catch {} }  # whatever rd left behind
    if (Test-Path $Venv) {
        Write-Host 'Some files are in use. Close the CapLife AI window, wait 30 seconds and run this again.' -ForegroundColor Red
        exit 1
    }
    Write-Host "Removed $Venv"
}
if (Test-Path $UninstallKey) { Remove-Item $UninstallKey -Recurse -Force; Write-Host 'Removed CapLife AI from Installed apps' }

if (Test-Path $Data) {
    $answer = Read-Host "Also delete the saved datasets and models in '$Data'? Type YES to delete them"
    if ($answer -ceq 'YES') {
        try { Remove-Item $Data -Recurse -Force; Write-Host "Removed $Data" }
        catch { Write-Host "Some saved files are in use and were kept. Delete '$Data' after a restart." -ForegroundColor Yellow }
    }
    else { Write-Host "Kept $Data" }
}
# The app folder holds this script, so it is removed by a hidden helper once this window has closed. Only
# the names the CapLife AI zip contains are removed (never a developer's git checkout), and the folder itself
# only if nothing else is left in it.
$AppItems = @('.streamlit', '.venv', '__pycache__', 'app.py', 'artifacts', 'assets', 'caplife', 'desktop',
              'HOW TO INSTALL.txt', 'Install CapLife AI.bat', 'requirements.txt', 'sample_data', 'static',
              'Uninstall CapLife AI.bat')
$RemoveFolder = (Test-Path (Join-Path $App 'desktop\uninstall.ps1')) -and -not (Test-Path (Join-Path $App '.git'))
if ($RemoveFolder) {
    # Wait for this script and for the black window (the cmd.exe that ran the .bat), which may be using the folder.
    $waitFor = @($PID)
    try {
        $parent = Get-CimInstance Win32_Process -Filter "ProcessId = $PID" -ErrorAction Stop
        $cmd = Get-Process -Id $parent.ParentProcessId -ErrorAction Stop
        if ($cmd.ProcessName -eq 'cmd') { $waitFor += $cmd.Id }
    } catch {}
    $quoted = "'" + $App.Replace("'", "''") + "'"
    $names = ($AppItems | ForEach-Object { "'" + $_.Replace("'", "''") + "'" }) -join ','
    $helper = "Wait-Process -Id $($waitFor -join ',') -ErrorAction SilentlyContinue; Start-Sleep -Seconds 2; " +
              "`$app = $quoted; foreach (`$name in @($names)) { " +
              "Remove-Item -LiteralPath (Join-Path `$app `$name) -Recurse -Force -ErrorAction SilentlyContinue }; " +
              "if (-not (Get-ChildItem -LiteralPath `$app -Force)) { Remove-Item -LiteralPath `$app -Force }"
    $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($helper))
    try {
        Start-Process powershell.exe -WindowStyle Hidden -WorkingDirectory $env:TEMP `
            -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', $encoded
    } catch { $RemoveFolder = $false }
}
if ($RemoveFolder) {
    Write-Host "CapLife AI is uninstalled. The app folder '$App' is removed when this window closes." `
        -ForegroundColor Green
} else {
    Write-Host 'CapLife AI is uninstalled. The app folder itself can now be deleted.' -ForegroundColor Green
}
