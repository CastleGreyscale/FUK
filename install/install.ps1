# FUK installer for Windows (no admin, no WSL).
#
#   irm https://github.com/CastleGreyscale/fuk/releases/latest/download/install.ps1 | iex
#
# Deliberately thin: it gets uv, the release and the Python environment in
# place, adds a `fuk` command and a Start Menu entry, then hands over to
# `fuk setup`, where all the real install logic lives (in Python, shared with
# Linux and the future desktop app). Re-running it updates FUK.
#
# Everything goes under your user profile:
#   %LOCALAPPDATA%\cuss\apps\fuk\versions\<version>\   the app + its .venv
#   %LOCALAPPDATA%\cuss\bin\fuk.cmd                     launcher (added to your user PATH)
#   %APPDATA%\cuss\, %LOCALAPPDATA%\cuss\fuk\           settings, outputs (kept on update)
#
# Environment overrides: FUK_VERSION, FUK_CUDA (cu132|cu126), CUSS_INSTALL_ROOT,
# FUK_NO_SETUP=1.

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest is 10x slower with the bar on

$Repo = 'CastleGreyscale/fuk'
$InstallerUrl = "https://github.com/$Repo/releases/latest/download/install.ps1"
$Root = if ($env:CUSS_INSTALL_ROOT) { $env:CUSS_INSTALL_ROOT } else { Join-Path $env:LOCALAPPDATA 'cuss\apps\fuk' }
$BinDir = Join-Path $env:LOCALAPPDATA 'cuss\bin'

function Step($m) { Write-Host "-> $m" -ForegroundColor Cyan }
function Ok($m)   { Write-Host "OK $m" -ForegroundColor Green }
function Die($m)  { Write-Host "XX $m" -ForegroundColor Red; exit 1 }

if (-not [Environment]::Is64BitOperatingSystem) { Die 'FUK needs 64-bit Windows with an NVIDIA GPU.' }

# -- torch build --------------------------------------------------------------
$Cuda = $env:FUK_CUDA
if (-not $Cuda) {
    $Cuda = 'cu132'
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        $driver = (& nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>$null | Select-Object -First 1)
        if ($driver -and [int]($driver.Split('.')[0]) -lt 580) {
            $Cuda = 'cu126'
            Write-Host "NVIDIA driver $driver is older than 580: using the CUDA 12.6 build."
        }
    } else {
        Write-Host 'nvidia-smi not found. Installing anyway; install the NVIDIA driver before rendering.'
    }
}
if ($Cuda -notin @('cu132', 'cu126')) { Die 'FUK_CUDA must be cu132 or cu126' }

# -- uv -----------------------------------------------------------------------
$uv = Get-Command uv -ErrorAction SilentlyContinue
if ($uv) { $Uv = $uv.Source } else {
    $Uv = Join-Path $env:USERPROFILE '.local\bin\uv.exe'
    if (-not (Test-Path $Uv)) {
        Step 'Installing uv (Python and package manager, astral.sh)'
        Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression | Out-Null
    }
}
Ok "uv: $(& $Uv --version)"

# -- Release ------------------------------------------------------------------
$Url = if ($env:FUK_ARCHIVE_URL) { $env:FUK_ARCHIVE_URL }   # testing: a local build
elseif ($env:FUK_VERSION) {
    "https://github.com/$Repo/releases/download/v$($env:FUK_VERSION.TrimStart('v'))/fuk.zip"
} else { "https://github.com/$Repo/releases/latest/download/fuk.zip" }
$Tmp = Join-Path ([IO.Path]::GetTempPath()) ("fuk-install-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $Tmp | Out-Null
try {
    Step 'Downloading FUK'
    if (Test-Path $Url) { Copy-Item $Url (Join-Path $Tmp 'fuk.zip') }
    else { Invoke-WebRequest -Uri $Url -OutFile (Join-Path $Tmp 'fuk.zip') -UseBasicParsing }
    Expand-Archive -Path (Join-Path $Tmp 'fuk.zip') -DestinationPath (Join-Path $Tmp 'x')
    $Src = Join-Path $Tmp 'x\fuk'
    if (-not (Test-Path (Join-Path $Src 'pyproject.toml'))) { Die 'Unexpected archive layout.' }
    $Version = (Select-String -Path (Join-Path $Src 'fuk\__init__.py') -Pattern '^__version__ = "(.*)"').Matches[0].Groups[1].Value
    if (-not $Version) { Die "Couldn't read the version from the archive." }

    $Dest = Join-Path $Root "versions\$Version"
    New-Item -ItemType Directory -Path (Join-Path $Root 'versions') -Force | Out-Null
    if (Test-Path $Dest) {
        # Same version again (a repair, or a re-test of a local build): take the
        # new files, but keep the built environment and any downloaded tools.
        Ok "FUK $Version is already installed; replacing its files, keeping its environment"
        if (Test-Path (Join-Path $Dest '.venv')) { Move-Item (Join-Path $Dest '.venv') (Join-Path $Src '.venv') }
        foreach ($keep in @('fuk\vendor\realesrgan-ncnn', 'fuk\vendor\rife-ncnn')) {
            if ((Test-Path (Join-Path $Dest $keep)) -and -not (Test-Path (Join-Path $Src $keep))) {
                Move-Item (Join-Path $Dest $keep) (Join-Path $Src $keep)
            }
        }
        Remove-Item -Recurse -Force $Dest
    }
    Move-Item $Src $Dest
} finally {
    Remove-Item -Recurse -Force $Tmp -ErrorAction SilentlyContinue
}

# -- Environment --------------------------------------------------------------
# SageAttention on Windows comes from the unofficial triton-windows build: try
# it, and fall back to standard attention (slower Wan, otherwise identical).
Step 'Building the Python environment (first install downloads ~6 GB of PyTorch/CUDA)'
Push-Location $Dest
try {
    & $Uv sync --frozen --extra $Cuda --extra sage --no-progress
    if ($LASTEXITCODE -ne 0) {
        Write-Host 'SageAttention unavailable; installing without it.'
        & $Uv sync --frozen --extra $Cuda --no-progress
        if ($LASTEXITCODE -ne 0) { Die 'Environment build failed. Re-run the installer; completed downloads are cached.' }
    }
} finally { Pop-Location }
Ok 'Environment ready'

@{ app = 'fuk'; version = $Version; install_root = $Root; cuda_extra = $Cuda; installer_url = $InstallerUrl } |
    ConvertTo-Json -Compress | Set-Content -Encoding UTF8 (Join-Path $Dest '.cuss-install.json')

# -- Launcher, PATH, Start Menu -----------------------------------------------
New-Item -ItemType Directory -Path $BinDir -Force | Out-Null
$Launcher = Join-Path $BinDir 'fuk.cmd'
@"
@echo off
rem Written by the FUK installer. Points at the current version; updates rewrite it.
rem PYTHONUTF8: FUK's JSON configs and UI text are UTF-8; without UTF-8 mode
rem Windows Python reads them as cp1252 and the UI shows mojibake.
set PYTHONUTF8=1
"$Dest\.venv\Scripts\fuk.exe" %*
"@ | Set-Content -Encoding ASCII $Launcher
Set-Content -Path (Join-Path $Root 'current') -Value $Version

$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
if (-not ($userPath -split ';' | Where-Object { $_ -eq $BinDir })) {
    [Environment]::SetEnvironmentVariable('Path', ($userPath.TrimEnd(';') + ";$BinDir"), 'User')
    Write-Host "Added $BinDir to your PATH (new terminals will see it)."
}
$env:Path = "$env:Path;$BinDir"

$Shell = New-Object -ComObject WScript.Shell
$Lnk = $Shell.CreateShortcut((Join-Path ([Environment]::GetFolderPath('Programs')) 'FUK.lnk'))
$Lnk.TargetPath = $Launcher
$Lnk.Arguments = 'run'
$Lnk.WorkingDirectory = $env:USERPROFILE
$Lnk.Description = 'FUK: local AI image and video generation (CUSS)'
# Icon copied out of the version folder so the shortcut survives updates.
$Icon = Join-Path $Root 'fuk.ico'
Copy-Item (Join-Path $Dest 'fuk\assets\icon.ico') $Icon -Force -ErrorAction SilentlyContinue
if (Test-Path $Icon) { $Lnk.IconLocation = "$Icon,0" }
$Lnk.Save()
Ok "Installed FUK $Version - command: fuk (Start Menu: FUK)"

# Keep the previous version as a fallback; remove anything older.
Get-ChildItem (Join-Path $Root 'versions') -Directory | Sort-Object LastWriteTime -Descending |
    Select-Object -Skip 2 | Where-Object { $_.Name -ne $Version } |
    ForEach-Object { Remove-Item -Recurse -Force $_.FullName -ErrorAction SilentlyContinue }

# -- Setup --------------------------------------------------------------------
if ($env:FUK_NO_SETUP -ne '1') { & $Launcher setup }
