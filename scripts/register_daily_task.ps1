# Registers a Windows Task Scheduler job to run StockVision daily after PSX market close (4:15 PM, Mon-Fri).
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$BatPath = Join-Path $ProjectRoot "scripts\run_daily_update.bat"
$Action = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c `"$BatPath`"" -WorkingDirectory $ProjectRoot
$Trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At 4:15PM
$Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName "StockVision_Daily_Close_Update" -Action $Action -Trigger $Trigger -Settings $Settings -Description "Fetches PSX daily close, grades prior predictions, re-learns from mistakes, and updates dashboard." -Force
Write-Host "Scheduled task 'StockVision_Daily_Close_Update' registered for Mon-Fri at 4:15 PM."
