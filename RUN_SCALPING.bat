@echo off
chcp 65001 > nul
cls
cd /d "%~dp0"

echo ========================================================================
echo Sentirax US Scalping Bot
echo ========================================================================
echo.
echo Current Time: %date% %time%
echo.
if /i "%PAPER_TRADING%"=="false" (
    echo *** LIVE MODE: REAL orders to Toss Securities ***
) else (
    echo Mode: PAPER unless .env sets PAPER_TRADING=false
)
echo TP/SL are managed only while this window is running.
echo.
echo Press any key to continue...
pause > nul

set "VENV=.venv"
if not exist "%VENV%\Scripts\python.exe" set "VENV=venv"
if not exist "%VENV%\Scripts\python.exe" (
    echo Virtual environment not found. See README.md Setup.
    pause
    exit /b 1
)

"%VENV%\Scripts\python.exe" scripts\scalping_bot.py
echo.
pause
