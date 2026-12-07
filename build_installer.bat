@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\build_windows_installer.ps1" %*
set EXIT_CODE=%ERRORLEVEL%
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [AutoGakumas] Windows installer build failed with exit code %EXIT_CODE%.
)
exit /b %EXIT_CODE%
