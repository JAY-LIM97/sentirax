@echo off
chcp 65001 > nul
cls
cd /d "%~dp0"

echo ========================================================================
echo Sentirax - Swing and Scalping
echo ========================================================================
echo.
echo Current Time: %date% %time%
echo.
if /i "%PAPER_TRADING%"=="false" (
    echo *** LIVE MODE: REAL orders to Toss Securities ***
) else (
    echo Mode: PAPER unless .env sets PAPER_TRADING=false
)
echo Both bots run in separate windows and share one account.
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

start "Sentirax - Swing" cmd /k "%VENV%\Scripts\python.exe" scripts\auto_trading_bot.py
start "Sentirax - Scalping" cmd /k "%VENV%\Scripts\python.exe" scripts\scalping_bot.py
echo Both bots launched. You can close this window.
echo.
pause
