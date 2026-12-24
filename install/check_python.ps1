# Run by the Windows launcher (install\launcher.cmd) when the app's Python
# won't start. Identical in FUK and DAMMIT; -App only changes the messages.
#
# Why: Windows Smart App Control caches its verdict on each program file. In
# December 2026 it blocked the venv's python.exe ("An Application Control
# policy has blocked this file") in installs that had run for weeks, then
# allowed the same files again about half an hour later. A fresh copy of the
# same bytes is a new file, so Windows checks it again instead of reusing the
# cached block. This rewrites the venv's python.exe and the base interpreter
# files it loads, then checks that Python starts. It never bypasses the check:
# if Windows still says no, it says so.
#
# Exit 0: Python starts. Exit 1: it still doesn't; the reason is printed.
param(
    [Parameter(Mandatory = $true)] [string] $Venv,
    [string] $App = 'FUK',
    [switch] $Force   # rewrite even when Python starts (CI exercises the rewrite)
)
$ErrorActionPreference = 'Stop'
$Py = Join-Path $Venv 'Scripts\python.exe'

function Test-Python {
    # $null when Python starts, else a one-line reason.
    if (-not (Test-Path -LiteralPath $Py)) { return "$Py is missing" }
    $psi = New-Object Diagnostics.ProcessStartInfo
    $psi.FileName = $Py
    $psi.Arguments = '-I -S -c pass'
    $psi.UseShellExecute = $false
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    try { $p = [Diagnostics.Process]::Start($psi) }
    catch {
        $e = $_.Exception
        while ($e.InnerException) { $e = $e.InnerException }
        return $e.Message.Trim()
    }
    $err = $p.StandardError.ReadToEnd()
    $p.WaitForExit()
    if ($p.ExitCode -ne 0) {
        $first = ($err -split "`r?`n" | Where-Object { $_.Trim() } | Select-Object -First 1)
        return "exit code $($p.ExitCode) $first".Trim()
    }
    return $null
}

function Write-Fresh($path) {
    # Same bytes, new file. In use (another app running on the same base
    # Python) means it's running, so it isn't blocked: skip it.
    $tmp = "$path.fresh"
    try {
        [IO.File]::WriteAllBytes($tmp, [IO.File]::ReadAllBytes($path))
        Move-Item -LiteralPath $tmp -Destination $path -Force
        return $true
    } catch {
        Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
        return $false
    }
}

$why = Test-Python
if (-not $why -and -not $Force) { exit 0 }
if ($why) {
    Write-Host "$App's Python didn't start: $why" -ForegroundColor Yellow
    Write-Host 'Asking Windows to check it again...'
}

$files = @()
foreach ($n in 'python.exe', 'pythonw.exe') { $files += Join-Path $Venv "Scripts\$n" }
$cfg = Get-Content -LiteralPath (Join-Path $Venv 'pyvenv.cfg') -ErrorAction SilentlyContinue
$base = (($cfg -match '^home\s*=') | Select-Object -First 1) -replace '^home\s*=\s*', ''
if ($base -and (Test-Path -LiteralPath $base)) {
    $files += Get-ChildItem -LiteralPath $base -File |
        Where-Object { $_.Extension -in '.exe', '.dll' } | ForEach-Object { $_.FullName }
}
$done = 0
foreach ($f in $files) {
    if ((Test-Path -LiteralPath $f) -and (Write-Fresh $f)) { $done++ }
}

$why = Test-Python
if (-not $why) {
    if ($Force) { Write-Host "Rewrote $done files; $App's Python starts." }
    else { Write-Host "OK: $App's Python starts again." -ForegroundColor Green }
    exit 0
}
Write-Host ''
Write-Host "$App's Python still won't start: $why" -ForegroundColor Red
if ($why -match 'Application Control|blocked|policy') {
    Write-Host 'Windows Smart App Control is blocking it. This has cleared on its own'
    Write-Host 'after a while, so try again later. The setting is in Windows Security,'
    Write-Host 'App & browser control, Smart App Control settings. Each block is logged'
    Write-Host 'in Event Viewer: Applications and Services Logs, Microsoft, Windows,'
    Write-Host 'CodeIntegrity, Operational.'
} else {
    Write-Host "The install looks damaged. Run the $App installer again to repair it;"
    Write-Host 'it keeps your settings, outputs and downloads.'
}
exit 1
