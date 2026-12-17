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
if (Test-Path $Venv) {
    try { Remove-Item $Venv -Recurse -Force; Write-Host "Removed $Venv" }
    catch {
        Write-Host 'Some files are in use. Close the CapLife AI window, wait 30 seconds and run this again.' -ForegroundColor Red
        exit 1
    }
}
if (Test-Path $UninstallKey) { Remove-Item $UninstallKey -Recurse -Force; Write-Host 'Removed CapLife AI from Installed apps' }

if (Test-Path $Data) {
    $answer = Read-Host "Also delete the saved datasets and models in '$Data'? Type YES to delete them"
    if ($answer -ceq 'YES') { Remove-Item $Data -Recurse -Force; Write-Host "Removed $Data" }
    else { Write-Host "Kept $Data" }
}
Write-Host 'CapLife AI is uninstalled. The app folder itself can now be deleted.' -ForegroundColor Green
