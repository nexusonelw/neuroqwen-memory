# Build NeuroQwen.exe (single file, no console window).
#
# Run on Windows 10+ (x86_64/arm64); PyInstaller cannot cross-compile. The base
# mlx wheel bundles the CPU backend on Windows, so no extra backend package is needed.
$ErrorActionPreference = "Stop"

Set-Location (Join-Path $PSScriptRoot "..")
$Project = (Get-Location).Path
$Venv = if ($env:VENV) { $env:VENV } else { Join-Path $Project ".venv" }
$Py = Join-Path $Venv "Scripts\python.exe"

if (-not $IsWindows) { throw "Run this on Windows; PyInstaller cannot cross-compile." }
if ([Environment]::OSVersion.Version.Major -lt 10) {
    throw "Windows 10+ required (found $([Environment]::OSVersion.Version))."
}
$Arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
if ($Arch -notin @("X64", "Arm64")) {
    throw "Unsupported Windows architecture '$Arch'; expected X64 or Arm64."
}
if (-not (Test-Path $Py)) { throw "No interpreter at $Py (set `$env:VENV)." }

Write-Host "==> installing build dependencies"
& $Py -m pip install --upgrade "pyinstaller>=6.11"

Write-Host "==> cleaning previous output"
Remove-Item -Recurse -Force build, dist -ErrorAction SilentlyContinue

Write-Host "==> freezing"
& (Join-Path $Venv "Scripts\pyinstaller.exe") packaging\neuroqwen.spec --noconfirm --clean

$Exe = "dist\NeuroQwen.exe"
if (-not (Test-Path $Exe)) { throw "$Exe was not produced" }
Write-Host "==> result"
Write-Host ("    {0}  {1:N0} MB" -f $Exe, ((Get-Item $Exe).Length / 1MB))

Write-Host @"

Distribution notes
  * --onefile re-extracts ~200 MB to %TEMP%\_MEI* on every launch (3-6 s cold
    start). If that matters, switch the spec's EXE/COLLECT to one-dir and wrap it
    with Inno Setup so the user still gets a single installer to double-click.
  * An unsigned .exe is likely to be flagged by Windows Defender / SmartScreen.
    Sign it with a code-signing certificate for distribution.
  * No console window appears by design. Startup errors go to
    %LOCALAPPDATA%\NeuroQwen\app.log
  * Model weights are NOT bundled; the first launch opens a setup page.
"@
