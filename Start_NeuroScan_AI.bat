@echo off
setlocal
title NeuroScan AI - Brain Tumor MRI Workstation
cd /d "%~dp0"

set "PYTHON_EXE=%~dp0venv\Scripts\python.exe"
set "APP_URL=http://127.0.0.1:5000"

echo ========================================================================
echo   NeuroScan AI - Trustworthy Brain Tumor MRI Analysis Workstation
echo   Educational project. Not for medical diagnosis.
echo ========================================================================
echo.

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Python virtual environment not found at:
    echo         %PYTHON_EXE%
    echo.
    echo Please create the virtual environment first, then double-click this file again.
    echo.
    pause
    exit /b 1
)

REM If the server is already running, just open the web page right away.
"%PYTHON_EXE%" scripts\launch_browser.py --url "%APP_URL%" --check >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo NeuroScan AI is already running at %APP_URL%
    echo Opened the workstation in your default web browser.
    echo.
    timeout /t 3 >nul
    exit /b 0
)

echo Starting local offline server (loading MRI models on CPU)...
echo Your browser will open automatically at %APP_URL% once ready.
echo Keep this window open while using the app. Close it or press Ctrl+C to stop.
echo.

REM Launch lightweight background watcher to open the browser as soon as Flask is ready
start "" /b "%PYTHON_EXE%" scripts\launch_browser.py --url "%APP_URL%" --wait-seconds 45

"%PYTHON_EXE%" app.py
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] NeuroScan AI server exited with code %EXIT_CODE%.
    pause
)

exit /b %EXIT_CODE%
