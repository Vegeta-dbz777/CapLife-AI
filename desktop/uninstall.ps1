# Remove CapLife AI's shortcuts and its Python environment (.venv). Saved datasets and models are kept unless
# you choose to delete them too. Run "Uninstall CapLife AI.bat" in this folder; it runs this script.
$ErrorActionPreference = 'Stop'
$App = Split-Path -Parent $PSScriptRoot
$Data = Join-Path $env:LOCALAPPDATA 'CapLife AI'

foreach ($place in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) {
    $link = Join-Path $place 'CapLife AI.lnk'
    if ($place -and (Test-Path $link)) { Remove-Item $link; Write-Host "Removed $link" }
}
$Venv = Join-Path $App '.venv'
if (Test-Path $Venv) { Remove-Item $Venv -Recurse -Force; Write-Host "Removed $Venv" }

if (Test-Path $Data) {
    $answer = Read-Host "Also delete the saved datasets and models in '$Data'? Type YES to delete them"
    if ($answer -ceq 'YES') { Remove-Item $Data -Recurse -Force; Write-Host "Removed $Data" }
    else { Write-Host "Kept $Data" }
}
Write-Host 'CapLife AI is uninstalled. The app folder itself can now be deleted.' -ForegroundColor Green
