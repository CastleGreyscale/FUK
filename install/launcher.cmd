@echo off
rem Written by the @APP@ installer from install\launcher.cmd in @DEST@.
rem Points at the current version; updates rewrite it.
rem
rem PYTHONUTF8: the app's JSON configs and UI text are UTF-8; without UTF-8
rem mode Windows Python reads them as cp1252 and the UI shows mojibake.
rem
rem python -m, not the venv's @MODULE@.exe: Windows Smart App Control can block
rem that generated launcher (it's unique to each install, so it has no
rem reputation).
rem
rem The first command checks that Python starts at all. Smart App Control
rem caches a verdict on each program file and has blocked a venv's python.exe
rem that ran fine the day before; check_python.ps1 rewrites the files so Windows
rem checks them again, or explains why it can't start. The app runs last, on
rem its own line, so its exit code is the launcher's.
set PYTHONUTF8=1
"@DEST@\.venv\Scripts\python.exe" -I -S -c pass 2>nul || powershell -NoProfile -ExecutionPolicy Bypass -File "@DEST@\install\check_python.ps1" -Venv "@DEST@\.venv" -App @APP@ || (pause & exit /b 1)
"@DEST@\.venv\Scripts\python.exe" -m @MODULE@.cli %*
