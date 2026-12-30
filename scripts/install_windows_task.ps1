<#
Installs/Updates the `AlgoQuant-Live-Guardian` Windows Scheduled Task.

Triggers (IST local clock):
- Mon-Fri 14:46:00 -> Pre-Close Telegram Basket Alert + Option SL watcher
- Mon-Fri 15:25:10 -> Primary Live Market Close Rebalance (3:25-3:29 PM window)
- Mon-Fri 15:27:30 -> Pre-Close 3:30 Bell Safety Retry (idempotent skip if 15:25 succeeded)
- At Logon         -> Pulls latest cloud state & catches up any missed schedule

Power & Reliability Settings:
- Runs silently (`-WindowStyle Hidden`, zero popup console window)
- Runs even on battery power and won't stop on battery (`DisallowStartIfOnBatteries=$false`)
- Wakes PC if asleep & plugged in (`WakeToRun=$true`) + immediate catch-up (`StartWhenAvailable=$true`)
#>

$ErrorActionPreference = "Stop"
$TaskName = "AlgoQuant-Live-Guardian"
$ScriptPath = "C:\algo-quant-hub\scripts\windows_guardian.ps1"
$CurrentUser = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name

$Action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$ScriptPath`"" `
    -WorkingDirectory "C:\algo-quant-hub"

$Days = @("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
$T1 = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $Days -At "14:46:00"
$T2 = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $Days -At "15:25:10"
$T3 = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $Days -At "15:27:30"
$T4 = New-ScheduledTaskTrigger -AtLogOn -User $CurrentUser

$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -WakeToRun `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 5)

$Principal = New-ScheduledTaskPrincipal `
    -UserId $CurrentUser `
    -LogonType Interactive `
    -RunLevel Limited

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger @($T1, $T2, $T3, $T4) `
    -Settings $Settings `
    -Principal $Principal `
    -Description "Exact 15:25 IST Live Market Close FPI 150 Rebalance + 14:46 Pre-Close Telegram Alert + GitHub/Streamlit Auto-Sync" `
    -Force | Out-Null

Write-Output "REGISTERED_TASK=$TaskName"
