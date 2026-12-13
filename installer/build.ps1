# build.ps1 - builds the installer: dist\RS3-Stonks-Setup-<version>.exe
# Run from the project folder, in the .venv:
#   powershell -ExecutionPolicy Bypass -File .\installer\build.ps1
#   ... -File .\installer\build.ps1 -InstallerOnly   (skip rebuilding the program, e.g. after
#                                                   only changing rs3stonks.iss)
# Needs (once):  python -m pip install pyinstaller
#                Inno Setup (6 or newer) from https://jrsoftware.org/isdl.php
param([switch]$InstallerOnly)
$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot
Set-Location $Root

function Find-Iscc {
    # 1. your own setting: $env:ISCC = "C:\path\to\ISCC.exe"
    if ($env:ISCC -and (Test-Path $env:ISCC)) { return $env:ISCC }
    # 2. on the PATH
    $cmd = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    # 3. where Windows recorded the install (any Inno Setup version, per-user or all users)
    $keys = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup*",
            "HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup*",
            "HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup*"
    foreach ($key in $keys) {
        foreach ($entry in Get-ItemProperty $key -ErrorAction SilentlyContinue) {
            if ($entry.InstallLocation) {
                $exe = Join-Path $entry.InstallLocation "ISCC.exe"
                if (Test-Path $exe) { return $exe }
            }
        }
    }
    # 4. the usual folders, any version (Inno Setup 6, 7, ...)
    $found = Get-ChildItem "$env:LOCALAPPDATA\Programs", ${env:ProgramFiles(x86)}, $env:ProgramFiles `
               -Filter ISCC.exe -Recurse -Depth 2 -ErrorAction SilentlyContinue |
             Where-Object { $_.FullName -like "*Inno Setup*" } |
             Sort-Object FullName -Descending | Select-Object -First 1
    if ($found) { return $found.FullName }
    return $null
}

# the version lives in one place: stonks\__init__.py
$Version = (Select-String -Path "stonks\__init__.py" -Pattern 'VERSION = "([^"]+)"').Matches[0].Groups[1].Value
Write-Host "Building RS3 Stonks $Version"

# 1. the program: dist\RS3 Stonks\RS3 Stonks.exe (+ _internal\)
if (-not $InstallerOnly) {
    python -m PyInstaller installer\rs3stonks.spec --noconfirm --clean
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
    # quick check that the built program starts (it's a window app, so wait for it explicitly)
    $check = Start-Process "dist\RS3 Stonks\RS3 Stonks.exe" -ArgumentList "--version" -Wait -PassThru
    if ($check.ExitCode -ne 0) { throw "the built program didn't start (exit code $($check.ExitCode))" }
}

# 2. the installer
$Iscc = Find-Iscc
if (-not $Iscc) { throw "Inno Setup not found. Install it from https://jrsoftware.org/isdl.php, or set `$env:ISCC to the full path of ISCC.exe" }
Write-Host "Using $Iscc"
& $Iscc "/DAppVersion=$Version" "installer\rs3stonks.iss"
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }

Write-Host "`nDone: dist\RS3-Stonks-Setup-$Version.exe"
