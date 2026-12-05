@echo off
setlocal
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_env.ps1" %*
set "EXIT_CODE=%ERRORLEVEL%"
echo %* | findstr /I "NonInteractive" >nul
if %ERRORLEVEL% NEQ 0 (
    echo.
    if %EXIT_CODE% EQU 0 (
        echo [AutoGakumas] 运行环境配置完成。按任意键退出...
    ) else (
        echo [AutoGakumas] 运行环境配置未完全成功 ^(退出码 %EXIT_CODE%^)，请查看 logs\env_setup.log。按任意键退出...
    )
    pause >nul
)
exit /b %EXIT_CODE%
