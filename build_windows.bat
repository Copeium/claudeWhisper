@echo off
title VoiceScribe — Install & Build
echo.
echo ============================================================
echo   VoiceScribe — Install ^& Build Script
echo ============================================================
echo.

REM ── Check Python ──────────────────────────────────────────────
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found.
    echo         Install it from https://python.org
    echo         Make sure to check "Add Python to PATH" during install.
    pause & exit /b 1
)
echo [OK] Found Python:
python --version
echo.

REM ── Create venv if it doesn't exist ───────────────────────────
if not exist "venv\" (
    echo [1/5] Creating virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create venv.
        pause & exit /b 1
    )
    echo [OK] venv created.
) else (
    echo [1/5] venv already exists, skipping creation.
)
echo.

REM ── Activate venv ─────────────────────────────────────────────
echo [2/5] Activating venv...
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo [ERROR] Could not activate venv.
    pause & exit /b 1
)
echo [OK] venv activated.
echo.

REM ── Upgrade pip ───────────────────────────────────────────────
echo [3/5] Upgrading pip...
python -m pip install --upgrade pip --quiet
echo.

REM ── Install dependencies ──────────────────────────────────────
echo [4/5] Installing dependencies...
pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo [ERROR] Failed to install requirements.
    pause & exit /b 1
)
pip install pyinstaller --quiet
if errorlevel 1 (
    echo [ERROR] Failed to install PyInstaller.
    pause & exit /b 1
)
echo [OK] All dependencies installed.
echo.

REM ── Build EXE ─────────────────────────────────────────────────
echo [5/5] Building EXE with PyInstaller...
echo       (This may take 5-15 minutes on first run)
echo.
pyinstaller VoiceScribe.spec --noconfirm
if errorlevel 1 (
    echo.
    echo [ERROR] Build failed. Check the output above for details.
    pause & exit /b 1
)

REM ── Done ──────────────────────────────────────────────────────
echo.
echo ============================================================
echo   Build complete!
echo ============================================================
echo.
echo   EXE location:  dist\VoiceScribe\VoiceScribe.exe
echo.
echo   To distribute: zip the entire dist\VoiceScribe\ folder.
echo   Whisper models download on first launch (75MB - 3GB).
echo.
pause
