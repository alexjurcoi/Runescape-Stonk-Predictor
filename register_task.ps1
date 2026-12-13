# register_task.ps1 - registers the project's two scheduled tasks with Windows Task Scheduler:
#   "RS3 GE Collector"  collect.py, every hour
#   "RS3 GE Daily"      update.py --daily (new data, backtest, today's picks), once a day
# Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File .\register_task.ps1
# Re-running it replaces the existing tasks (safe to run again after changes).

# pythonw.exe = Python without a console window, so nothing pops up.
$Python = "C:\Users\alexj\Documents\.venv\Scripts\pythonw.exe"

$Settings30m = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30) `
    -MultipleInstances IgnoreNew

# ------------------------------------------------------------------ hourly collector
$TaskName = "RS3 GE Collector"
$Script   = Join-Path $PSScriptRoot "collect.py"

$Action = New-ScheduledTaskAction -Execute $Python `
                                  -Argument "`"$Script`"" `
                                  -WorkingDirectory $PSScriptRoot

# Trigger 1: when you log in (catches up on hours missed while the laptop was off).
$AtLogon = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME

# Trigger 2: every hour, at 10 past (gives the API time to finish the previous hour).
$Now   = Get-Date
$Start = $Now.Date.AddHours($Now.Hour + 1).AddMinutes(10)
$Hourly = New-ScheduledTaskTrigger -Once -At $Start -RepetitionInterval (New-TimeSpan -Hours 1)

Register-ScheduledTask -TaskName $TaskName `
                       -Action $Action `
                       -Trigger @($AtLogon, $Hourly) `
                       -Settings $Settings30m `
                       -Description "Hourly RS3 Grand Exchange price snapshot (collect.py)" `
                       -Force | Out-Null

Write-Host "Registered '$TaskName' using $Python"
Write-Host "First hourly run: $Start"

# ------------------------------------------------------------------ daily routine
$DailyName   = "RS3 GE Daily"
$DailyScript = Join-Path $PSScriptRoot "update.py"
$DailyAt     = "7:41AM"     # change and re-run this file to move it

$DailyAction = New-ScheduledTaskAction -Execute $Python `
                                       -Argument "`"$DailyScript`" --daily" `
                                       -WorkingDirectory $PSScriptRoot

# Daily at $DailyAt; StartWhenAvailable runs it as soon as the laptop is back if it was off.
$Daily = New-ScheduledTaskTrigger -Daily -At $DailyAt

# Same settings as the collector, but up to 3 hours (the backtest takes a while).
$Settings3h = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 3) `
    -MultipleInstances IgnoreNew

Register-ScheduledTask -TaskName $DailyName `
                       -Action $DailyAction `
                       -Trigger $Daily `
                       -Settings $Settings3h `
                       -Description "RS3 Stonks: update data, run the backtest, make today's picks (update.py --daily)" `
                       -Force | Out-Null

Write-Host "Registered '$DailyName' using $Python (daily at $DailyAt; log in logs\daily.log)"