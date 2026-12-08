@echo off
setlocal EnableExtensions
title StockVision AI - Full Experiment Runner

cd /d "%~dp0"

REM Use the working System Python, not the blocked .venv.
set "PYTHON=python"

REM Verify Python and required imports before starting.
%PYTHON% -c "import pandas,numpy,sklearn,xgboost,lightgbm,catboost,statsmodels,yfinance,torch,transformers,fastapi,hmmlearn,psxdata,uvicorn,joblib; print('All required imports successful')"
if errorlevel 1 (
    echo.
    echo ERROR: System Python dependency check failed.
    pause
    exit /b 1
)

if not exist "logs\full_run" mkdir "logs\full_run"

echo.
echo ==================================================
echo StockVision AI - Full Experiment Run
echo Using System Python: %PYTHON%
echo ==================================================
echo.

call :run "13_daily_news" "scripts\log_daily_news.py"
if errorlevel 1 goto :failed

echo.
echo ==================================================
echo ALL SCRIPTS COMPLETED SUCCESSFULLY
echo Logs saved in logs\full_run
echo ==================================================
pause
exit /b 0

:run
echo.
echo --------------------------------------------------
echo Running %~2
echo --------------------------------------------------
%PYTHON% "%~2" > "logs\full_run\%~1.log" 2>&1
if errorlevel 1 (
    echo FAILED: %~2
    echo See log: logs\full_run\%~1.log
    exit /b 1
)
echo Completed: %~2
exit /b 0

:failed
echo.
echo RUN STOPPED because a script failed.
echo Check the corresponding log in logs\full_run
pause
exit /b 1
