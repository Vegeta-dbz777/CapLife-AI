# Remove CapLife AI's shortcuts and its Python environment (.venv). Saved datasets and models are kept unless
# you choose to delete them too. "Uninstall CapLife AI.bat" runs this script, and so does Uninstall in
# Settings > Apps > Installed apps.
$ErrorActionPreference = 'Stop'
$App = Split-Path -Parent $PSScriptRoot
$Data = Join-Path $env:LOCALAPPDATA 'CapLife AI'

foreach ($place in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) {
    $link = Join-Path $place 'CapLife AI.lnk'
    if ($place -and (Test-Path $link)) { Remove-Item $link; Write-Host "Removed $link" }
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
if (Test-Path $Venv) {
    Write-Host "Removing the app's Python environment (about 1.3 GB). This takes a minute or two..."
    & cmd.exe /c rd /s /q "`"$Venv`"" 2>$null  # far faster than Remove-Item for tens of thousands of files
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
    if ($answer -ceq 'YES') { Remove-Item $Data -Recurse -Force; Write-Host "Removed $Data" }
    else { Write-Host "Kept $Data" }
}
Write-Host 'CapLife AI is uninstalled. The app folder itself can now be deleted.' -ForegroundColor Green
