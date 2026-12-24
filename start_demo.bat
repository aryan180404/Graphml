@echo off
rem Double-click to open the project page on this computer. It needs Python and nothing else.
cd /d "%~dp0public"
title fraud-graph-ml
set "PY="
py --version >nul 2>&1 && set "PY=py"
if not defined PY python --version >nul 2>&1 && set "PY=python"
if not defined PY goto nopython
echo The page opens in your browser. If it does not, go to http://127.0.0.1:8000
echo Keep this window open. Close it to stop.
start "" http://127.0.0.1:8000
%PY% -m http.server 8000 --bind 127.0.0.1
echo The page stopped. If port 8000 is already in use, close the other window first.
pause
exit /b 1

:nopython
echo Python was not found. Install it from https://www.python.org/downloads/ and try again.
pause
exit /b 1
