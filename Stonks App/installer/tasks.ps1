# tasks.ps1 - registers (or removes) RS3 Stonks' two scheduled tasks for the current user.
# The installer runs it; you don't need to.
#   tasks.ps1 -Exe "C:\...\RS3 Stonks.exe"     register / update both tasks
#   tasks.ps1 -Remove                          remove both (the uninstaller does this)
param([string]$Exe, [switch]$Remove)

$Collector = "RS3 Stonks Collector"
$Daily     = "RS3 Stonks Daily"

if ($Remove) {
    foreach ($name in $Collector, $Daily) {
        Unregister-ScheduledTask -TaskName $name -Confirm:$false -ErrorAction SilentlyContinue
    }
    exit 0
}

$Folder = Split-Path $Exe

# ------------------------------------------------ hourly: newest prices (a few seconds)
$action  = New-ScheduledTaskAction -Execute $Exe -Argument "--collect" -WorkingDirectory $Folder
$atLogon = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME     # catch up after the PC was off
$now     = Get-Date
$hourly  = New-ScheduledTaskTrigger -Once -At $now.Date.AddHours($now.Hour + 1).AddMinutes(10) `
             -RepetitionInterval (New-TimeSpan -Hours 1)              # 10 past each hour
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries `
              -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew `
              -ExecutionTimeLimit (New-TimeSpan -Minutes 30)
Register-ScheduledTask -TaskName $Collector -Action $action -Trigger @($atLogon, $hourly) `
  -Settings $settings -Force -Description "RS3 Stonks: saves the newest Grand Exchange prices" | Out-Null

# ------------------------------------------------ daily: data, track record, picks
$action = New-ScheduledTaskAction -Execute $Exe -Argument "--daily" -WorkingDirectory $Folder
$daily  = New-ScheduledTaskTrigger -Daily -At "7:41AM"
# up to 6 hours: the very first run downloads the full price history (~2-3 hours)
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries `
              -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew `
              -ExecutionTimeLimit (New-TimeSpan -Hours 6)
Register-ScheduledTask -TaskName $Daily -Action $action -Trigger $daily `
  -Settings $settings -Force -Description "RS3 Stonks: updates the data, the track record and today's picks" | Out-Null
