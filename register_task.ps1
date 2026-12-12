# register_task.ps1 - registers collect.py with Windows Task Scheduler.
# Run from the folder that contains collect.py:
#   powershell -ExecutionPolicy Bypass -File .\register_task.ps1
# Re-running it replaces the existing task (safe to run again after changes).

$TaskName = "RS3 GE Collector"
$Script   = Join-Path $PSScriptRoot "collect.py"

# pythonw.exe = Python without a console window, so nothing pops up every hour.
# If you use a virtual environment, replace this with the full path to its pythonw.exe.
$Python = "C:\Users\alexj\Documents\.venv\Scripts\pythonw.exe"

$Action = New-ScheduledTaskAction -Execute $Python `
                                  -Argument "`"$Script`"" `
                                  -WorkingDirectory $PSScriptRoot

# Trigger 1: when you log in (catches up on hours missed while the laptop was off).
$AtLogon = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME

# Trigger 2: every hour, at 10 past (gives the API time to finish the previous hour).
$Now   = Get-Date
$Start = $Now.Date.AddHours($Now.Hour + 1).AddMinutes(10)
$Hourly = New-ScheduledTaskTrigger -Once -At $Start -RepetitionInterval (New-TimeSpan -Hours 1)

$Settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30) `
    -MultipleInstances IgnoreNew

Register-ScheduledTask -TaskName $TaskName `
                       -Action $Action `
                       -Trigger @($AtLogon, $Hourly) `
                       -Settings $Settings `
                       -Description "Hourly RS3 Grand Exchange price snapshot (collect.py)" `
                       -Force

Write-Host "Registered '$TaskName' using $Python"
Write-Host "First hourly run: $Start"