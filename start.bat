@echo off
setlocal
pushd "%~dp0" || exit /b 1
python tools\release.py --serve
if errorlevel 1 pause
popd
endlocal
