# register_task.ps1 - FOR DEVELOPMENT: runs the hourly and daily jobs from this source
# folder with the .venv's Python (the installed app sets up its own tasks instead).
#   powershell -ExecutionPolicy Bypass -File .\register_task.ps1
# Re-running it replaces the tasks. Same task names as before, so the old ones are updated.
$Python = "C:\Users\alexj\Documents\.venv\Scripts\pythonw.exe"   # pythonw: no console window
$Main   = Join-Path $PSScriptRoot "main.py"

$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries `
              -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew `
              -ExecutionTimeLimit (New-TimeSpan -Minutes 30)
$now = Get-Date
Register-ScheduledTask -TaskName "RS3 GE Collector" -Force -Settings $settings `
  -Action (New-ScheduledTaskAction -Execute $Python -Argument "`"$Main`" --collect" -WorkingDirectory $PSScriptRoot) `
  -Trigger @((New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME),
             (New-ScheduledTaskTrigger -Once -At $now.Date.AddHours($now.Hour + 1).AddMinutes(10) `
                -RepetitionInterval (New-TimeSpan -Hours 1))) | Out-Null

$settings.ExecutionTimeLimit = "PT6H"
Register-ScheduledTask -TaskName "RS3 GE Daily" -Force -Settings $settings `
  -Action (New-ScheduledTaskAction -Execute $Python -Argument "`"$Main`" --daily" -WorkingDirectory $PSScriptRoot) `
  -Trigger (New-ScheduledTaskTrigger -Daily -At "7:41AM") | Out-Null

Write-Host "Registered 'RS3 GE Collector' (hourly) and 'RS3 GE Daily' (7:41 AM) using $Python"
