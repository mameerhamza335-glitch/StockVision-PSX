@echo off
setlocal EnableExtensions
title StockVision AI - Full Experiment Runner

REM ============================================================
REM StockVision AI - Sequential experiment runner
REM Save this file in the project root (same folder as requirements.txt).
REM Run by double-clicking it.
REM ============================================================

cd /d "%~dp0"

set "LOGDIR=logs\full_run"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"

REM Prefer the project's virtual environment; otherwise use Python on PATH.
if exist ".venv\Scripts\python.exe" (
    set "PYTHON=.venv\Scripts\python.exe"
) else (
    set "PYTHON=python"
)

REM Create a timestamp-like log name using the current date and time.
set "RUNLOG=%LOGDIR%\run_%DATE:~-4%%DATE:~4,2%%DATE:~7,2%_%TIME:~0,2%%TIME:~3,2%%TIME:~6,2%.log"
set "RUNLOG=%RUNLOG: =0%"

echo ============================================================
echo StockVision AI - Full run
echo Project: %CD%
echo Python:  %PYTHON%
echo Log:     %RUNLOG%
echo ============================================================
echo.
echo IMPORTANT: Jobs run ONE BY ONE to avoid CPU/RAM contention
echo and possible clashes when scripts write to shared result files.
echo Do not close this window while a job is running.
echo.

"%PYTHON%" --version
if errorlevel 1 (
    echo ERROR: Python was not found. Install Python or create .venv first.
    pause
    exit /b 1
)

call :run "1 - Main pipeline" "scripts\run_pipeline.py"
if errorlevel 1 goto :failed

call :run "2 - Option B" "scripts\run_option_b.py"
if errorlevel 1 goto :failed

call :run "3 - Target experiments" "scripts\run_target_experiments.py"
if errorlevel 1 goto :failed

call :run "4 - Horizon experiments" "scripts\run_horizon_experiments.py"
if errorlevel 1 goto :failed

call :run "5 - Direction experiments" "scripts\run_direction_experiments.py"
if errorlevel 1 goto :failed

call :run "6 - New models" "scripts\run_new_models.py"
if errorlevel 1 goto :failed

call :run "7 - Sentiment experiments" "scripts\run_sentiment_experiments.py"
if errorlevel 1 goto :failed

call :run "8 - Event experiments" "scripts\run_event_experiments.py"
if errorlevel 1 goto :failed

call :run "9 - Macro experiments" "scripts\run_macro_experiments.py"
if errorlevel 1 goto :failed

call :run "10 - Risk report" "scripts\build_risk_report.py"
if errorlevel 1 goto :failed

call :run "11 - Portfolio report" "scripts\build_portfolio_report.py"
if errorlevel 1 goto :failed

call :run "12 - Dashboard data" "scripts\build_dashboard_data.py"
if errorlevel 1 goto :failed

call :run "13 - Daily news log (optional step included)" "scripts\log_daily_news.py"
if errorlevel 1 goto :failed

echo.
echo ============================================================
echo ALL 13 COMMANDS COMPLETED SUCCESSFULLY.
echo Stage 8 final holdout evaluation was NOT run.
echo Run it only after the required freeze, using its actual
echo project-specific command.
echo Log saved at: %RUNLOG%
echo ============================================================
pause
exit /b 0

:run
echo.
echo [%DATE% %TIME%] START: %~1
echo.>>"%RUNLOG%"
echo ============================================================>>"%RUNLOG%"
echo [%DATE% %TIME%] START: %~1>>"%RUNLOG%"
echo COMMAND: "%PYTHON%" "%~2">>"%RUNLOG%"

if not exist "%~2" (
    echo ERROR: Script not found: %~2
    echo ERROR: Script not found: %~2>>"%RUNLOG%"
    exit /b 1
)

"%PYTHON%" "%~2" >>"%RUNLOG%" 2>&1
set "JOB_RC=%ERRORLEVEL%"

if not "%JOB_RC%"=="0" (
    echo [%DATE% %TIME%] FAILED (exit code %JOB_RC%): %~1
    echo [%DATE% %TIME%] FAILED (exit code %JOB_RC%): %~1>>"%RUNLOG%"
    exit /b 1
)

echo [%DATE% %TIME%] SUCCESS: %~1
echo [%DATE% %TIME%] SUCCESS: %~1>>"%RUNLOG%"
exit /b 0

:failed
echo.
echo ============================================================
echo RUN STOPPED because a command failed or a script was missing.
echo Check the log file for the full error:
echo %RUNLOG%
echo Fix that error, then run this BAT file again.
echo Later scripts were NOT started, to protect result consistency.
echo ============================================================
pause
exit /b 1
