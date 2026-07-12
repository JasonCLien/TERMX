@echo off
setlocal

chcp 65001 >nul
set "PYTHONUTF8=1"
cd /d "%~dp0"

set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" set "PYTHON_EXE=python"

if not exist "data\index" (
    echo [ERROR] Missing data\index. Please build the term index first:
    echo %PYTHON_EXE% -m app.builder.main --papers rawPDF
    pause
    exit /b 1
)

echo Starting TERMX visual query...
"%PYTHON_EXE%" -m app.gui.main

if errorlevel 1 (
    echo.
    echo [ERROR] TERMX visual query exited with an error.
    pause
)

endlocal
