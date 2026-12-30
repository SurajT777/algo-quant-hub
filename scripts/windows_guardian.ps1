<#
Bulletproof Windows Live Guardian Runner for Algo Quant Hub (`C:\algo-quant-hub`).

Guarantees:
1. Waits up to 60s for network/DNS connectivity (survives sleep/wake Wi-Fi reconnect lag).
2. Pulls latest `origin/main` BEFORE executing so Cloud & Windows stay 100% synced.
3. Runs `backtests/cloud_guardian.py --rebalance-on-due` using full Python path.
4. Commits ONLY runtime ledger/holiday/order/meta CSV/JSON files and pushes with retries.
5. Writes clean timestamped logs into `logs/guardian.log` (gitignored, auto-trimmed).
#>

$ErrorActionPreference = "Continue"
$RepoRoot = "C:\algo-quant-hub"
$LogDir = Join-Path $RepoRoot "logs"
$LogFile = Join-Path $LogDir "guardian.log"

if (-not (Test-Path $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}

function Write-Log([string]$Msg) {
    $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    $line = "[$ts IST] $Msg"
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
}

# Keep log compact (last 1200 lines max)
if (Test-Path $LogFile) {
    $existing = Get-Content -Path $LogFile -ErrorAction SilentlyContinue
    if ($existing -and $existing.Count -gt 1500) {
        $existing | Select-Object -Last 1000 | Set-Content -Path $LogFile -Encoding UTF8
    }
}

Write-Log "=== WINDOWS GUARDIAN TRIGGERED ==="

Set-Location $RepoRoot

# Prevent interactive credential popups on headless runs
$env:GIT_TERMINAL_PROMPT = "0"
$env:PYTHONIOENCODING = "utf-8"

# 1. Wait up to 60s for internet / GitHub reachability after wake
$netOk = $false
for ($i = 1; $i -le 12; $i++) {
    try {
        $tcp = New-Object System.Net.Sockets.TcpClient
        $iar = $tcp.BeginConnect("github.com", 443, $null, $null)
        if ($iar.AsyncWaitHandle.WaitOne(3000, $false) -and $tcp.Connected) {
            $tcp.Close()
            $netOk = $true
            break
        }
        $tcp.Close()
    } catch {
        # Retry
    }
    Write-Log "Waiting for network readiness (attempt $i/12)..."
    Start-Sleep -Seconds 5
}

if (-not $netOk) {
    Write-Log "WARNING: Network unavailable after 60s; attempting local execution anyway."
}

# 2. Pull latest cloud state first so local repo never lags behind Cloud Guardian
if ($netOk) {
    $pullOut = cmd /c "git pull --rebase --autostash origin main 2>&1"
    $pullExit = $LASTEXITCODE
    Write-Log ("git pre-pull (exit=$pullExit): " + (($pullOut | Out-String).Trim() -replace "\r?\n", " | "))
    if ($pullExit -ne 0) {
        cmd /c "git rebase --abort 2>nul" | Out-Null
        Write-Log "Pre-pull rebase hit conflict; aborted cleanly to preserve local repo."
    }
}

# 3. Resolve exact Python interpreter
$PythonExe = "C:\Users\suraj\AppData\Local\Programs\Python\Python314\python.exe"
if (-not (Test-Path $PythonExe)) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) {
        $PythonExe = $cmd.Source
    }
}

if (-not (Test-Path $PythonExe)) {
    Write-Log "ERROR: Python executable not found."
    exit 1
}

# 4. Run Cloud Guardian (Holiday sync + Options SL/Expiry + NAV MTM + Pre-Close Alert + 15:25+ Rebalance)
$pyOut = & $PythonExe "backtests\cloud_guardian.py" "--rebalance-on-due" 2>&1 | ForEach-Object { "$_" }
$pyExit = $LASTEXITCODE
foreach ($ln in $pyOut) {
    if ($ln.Trim()) {
        Write-Log "PY: $($ln.Trim())"
    }
}
if ($pyExit -ne 0) {
    Write-Log "ERROR: cloud_guardian.py exited with code $pyExit"
}

# 5. Stage ONLY ledger/order/holiday/meta files (never touch code or secrets)
$TrackedDataFiles = @(
    "backtests/nse_holidays.json",
    "backtests/option_paper_ledger.csv",
    "backtests/nav_history.csv",
    "backtests/paper_ledger.csv",
    "backtests/order_book.csv",
    "backtests/trade_history.csv",
    "backtests/paper_meta.json",
    "backtests/live_signal_sheet.csv",
    "backtests/sector_heatmap.csv"
)

foreach ($f in $TrackedDataFiles) {
    if (Test-Path (Join-Path $RepoRoot $f)) {
        cmd /c "git add `"$f`" 2>nul" | Out-Null
    }
}

cmd /c "git diff --cached --quiet"
if ($LASTEXITCODE -eq 0) {
    Write-Log "No ledger or metadata changes to commit. Done."
    exit 0
}

$stagedList = (cmd /c "git diff --cached --name-only 2>nul") -join ", "
$commitMsg = "chore: Windows Live Guardian sync"
if ($stagedList -match "order_book\.csv|paper_ledger\.csv") {
    $commitMsg = "chore: LIVE Windows FPI 150 rebalance & ledger sync"
}

$commitOut = cmd /c "git commit -m `"$commitMsg`" 2>&1"
Write-Log ("git commit (exit=$LASTEXITCODE): " + (($commitOut | Out-String).Trim() -replace "\r?\n", " | "))

# 6. Push to origin/main with up to 3 rebase+push retries so Streamlit Cloud updates immediately
$pushed = $false
for ($attempt = 1; $attempt -le 3; $attempt++) {
    $pushOut = cmd /c "git push origin main 2>&1"
    if ($LASTEXITCODE -eq 0) {
        Write-Log "git push origin main SUCCESS (attempt $attempt)."
        $pushed = $true
        break
    }
    Write-Log ("git push retry $attempt failed: " + (($pushOut | Out-String).Trim() -replace "\r?\n", " | "))
    cmd /c "git pull --rebase origin main 2>&1" | Out-Null
    if ($LASTEXITCODE -ne 0) {
        cmd /c "git rebase --abort 2>nul" | Out-Null
    }
    Start-Sleep -Seconds 3
}

if (-not $pushed) {
    Write-Log "ERROR: Failed to push committed changes after 3 attempts."
    exit 1
}

Write-Log "=== WINDOWS GUARDIAN COMPLETE ==="
exit 0
