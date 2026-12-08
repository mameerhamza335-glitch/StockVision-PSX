@echo off
cd /d "%~dp0\.."
if not exist "logs" mkdir "logs"
echo [%date% %time%] Starting StockVision Daily Update & Self-Learning >> logs\daily_update.log
python -u scripts\daily_update_and_learn.py >> logs\daily_update.log 2>&1
echo [%date% %time%] Finished (exit=%ERRORLEVEL%) >> logs\daily_update.log
