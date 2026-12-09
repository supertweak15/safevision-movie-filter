<#
.SYNOPSIS
    SafeVision 2.0 Live Production Dashboard (PowerShell 7).
    Reads actual checkpoints and telemetry from dashboard-telemetry.json,
    plus real-time CPU, RAM, RTX 5070 GPU/VRAM/NVDEC/NVENC, and D:/E: free space.
#>
[CmdletBinding()]
param(
    [string]$TelemetryPath = 'E:\movie-content-filter\reports\v2-full-library\dashboard-telemetry.json',
    [string]$QueueDbPath = 'E:\movie-content-filter\cache\v2-metadata\safevision-v2-full-library-queue.sqlite',
    [string]$PythonExe = 'E:\movie-content-filter\.venv\Scripts\python.exe',
    [int]$RefreshSeconds = 2
)

$Host.UI.RawUI.WindowTitle = 'SafeVision 2.0 — Live Full Library Dashboard'

function Format-Dur([double]$sec) {
    if ($sec -lt 0 -or [double]::IsNaN($sec)) { return '--:--:--' }
    $ts = [TimeSpan]::FromSeconds([math]::Floor($sec))
    return ('{0:00}:{1:00}:{2:00}' -f [int]$ts.TotalHours, $ts.Minutes, $ts.Seconds)
}

function Format-Bar([double]$pct, [int]$width = 36) {
    $clamped = [math]::Max(0.0, [math]::Min(100.0, $pct))
    $filled = [int][math]::Round($width * $clamped / 100.0)
    $empty = $width - $filled
    return ('[' + ('#' * $filled) + ('-' * $empty) + ('] {0,5:N1}%' -f $clamped))
}

$bootTime = Get-Date
$lastHistoryFetch = [DateTime]::MinValue
$completedLines = @()
$avgMinText = ''

while ($true) {
    if (((Get-Date) - $lastHistoryFetch).TotalSeconds -ge 10 -and (Test-Path -LiteralPath $QueueDbPath) -and (Test-Path -LiteralPath $PythonExe)) {
        try {
            $pyCode = @'
import json, sqlite3, sys
uri = 'file:///' + sys.argv[1].replace('\\', '/') + '?mode=ro'
c = sqlite3.connect(uri, uri=True)
rows = c.execute("SELECT title, year, processing_mode, elapsed_seconds FROM full_library_jobs WHERE status='COMPLETE' ORDER BY updated_utc ASC").fetchall()
c.close()
print(json.dumps({"rows": rows}))
'@
            $histJson = & $PythonExe -c $pyCode $QueueDbPath 2>$null
            if ($histJson) {
                $histObj = $histJson | ConvertFrom-Json
                $histRows = @($histObj.rows)
                $completedLines = @()
                $sumSec = 0.0
                $idx = 0
                foreach ($hr in $histRows) {
                    $idx++
                    $ttl = if ($hr[1]) { "$($hr[0]) ($($hr[1]))" } else { "$($hr[0])" }
                    if ($ttl.Length -gt 40) { $ttl = $ttl.Substring(0, 37) + '...' }
                    $mode = "$($hr[2])"
                    $sec = [double]($hr[3])
                    $sumSec += $sec
                    $minStr = ('{0,5:N1} min' -f ($sec / 60.0))
                    $completedLines += (' {0,3}. {1,-40} | {2,-14} | {3}' -f $idx, $ttl, $mode, $minStr)
                }
                if ($idx -gt 0) {
                    $avgMinText = ('Avg: {0:N1} min' -f (($sumSec / $idx) / 60.0))
                }
            }
            $lastHistoryFetch = Get-Date
        } catch { }
    }
    $t = $null
    if (Test-Path -LiteralPath $TelemetryPath) {
        try {
            $fs = [System.IO.File]::Open(
                $TelemetryPath,
                [System.IO.FileMode]::Open,
                [System.IO.FileAccess]::Read,
                [System.IO.FileShare]::ReadWrite -bor [System.IO.FileShare]::Delete
            )
            try {
                $sr = [System.IO.StreamReader]::new($fs, [System.Text.Encoding]::UTF8)
                $raw = $sr.ReadToEnd()
                $sr.Close()
            } finally {
                $fs.Close()
            }
            if ($raw.Trim()) { $t = $raw | ConvertFrom-Json -ErrorAction Stop }
        } catch { }
    }

    # Live Hardware Metrics
    $cpuPct = try {
        [math]::Round((Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average, 1)
    } catch { 0.0 }
    $os = try { Get-CimInstance Win32_OperatingSystem } catch { $null }
    $ramTotalGb = if ($os) { [math]::Round($os.TotalVisibleMemorySize / 1MB, 1) } else { 0.0 }
    $ramFreeGb = if ($os) { [math]::Round($os.FreePhysicalMemory / 1MB, 1) } else { 0.0 }
    $ramUsedGb = [math]::Round($ramTotalGb - $ramFreeGb, 1)

    $gpuName = 'RTX 5070'; $gpuUtil = '0%'; $decUtil = '0%'; $encUtil = '0%'; $vramUsed = '0 MiB'; $vramTot = '12227 MiB'; $gpuTemp = '--C'
    try {
        $nv = (& nvidia-smi --query-gpu=name,utilization.gpu,utilization.decoder,utilization.encoder,memory.used,memory.total,temperature.gpu --format=csv,noheader 2>$null)
        if ($nv) {
            $p = $nv.Split(',') | ForEach-Object { $_.Trim() }
            if ($p.Count -ge 7) {
                $gpuName = $p[0]; $gpuUtil = $p[1]; $decUtil = $p[2]; $encUtil = $p[3]
                $vramUsed = $p[4]; $vramTot = $p[5]; $gpuTemp = "$($p[6])C"
            }
        }
    } catch { }

    $dFree = try { [math]::Round((Get-PSDrive D).Free / 1GB, 1) } catch { 0.0 }
    $eFree = try { [math]::Round((Get-PSDrive E).Free / 1GB, 1) } catch { 0.0 }

    $state = if ($t -and $t.state) { $t.state } else { 'INITIALIZING' }
    $stage = if ($t -and $t.stage) { $t.stage } else { 'Waiting for pipeline telemetry...' }
    $curItem = if ($t -and $t.current_item) { $t.current_item } else { '(none)' }
    $curPct = if ($t -and $null -ne $t.current_item_percent) { [double]$t.current_item_percent } else { 0.0 }
    $ovrPct = if ($t -and $null -ne $t.overall_percent) { [double]$t.overall_percent } else { 0.0 }
    $compCnt = if ($t -and $null -ne $t.completed_items) { [int]$t.completed_items } else { 0 }
    $remCnt = if ($t -and $null -ne $t.remaining_items) { [int]$t.remaining_items } else { 0 }
    $failCnt = if ($t -and $null -ne $t.failed_items) { [int]$t.failed_items } else { 0 }
    $skipCnt = if ($t -and $null -ne $t.skipped_items) { [int]$t.skipped_items } else { 0 }
    $blkCnt = if ($t -and $null -ne $t.blocked_items) { [int]$t.blocked_items } else { 0 }
    $elapsed = if ($t -and $null -ne $t.elapsed_seconds) { [double]$t.elapsed_seconds } else { ((Get-Date) - $bootTime).TotalSeconds }
    $etaSec = if ($t -and $null -ne $t.eta_seconds) { [double]$t.eta_seconds } else { -1.0 }
    $etaConf = if ($t -and $t.eta_confidence) { $t.eta_confidence } else { 'LOW' }
    $latest = if ($t -and $t.latest_action) { $t.latest_action } else { 'Starting...' }
    $warnCnt = if ($t -and $null -ne $t.warnings_count) { [int]$t.warnings_count } else { 0 }
    $errCnt = if ($t -and $null -ne $t.errors_count) { [int]$t.errors_count } else { 0 }
    $plexAct = if ($t -and $null -ne $t.plex_active_sessions) { [int]$t.plex_active_sessions } else { 0 }

    Clear-Host
    Write-Host '==========================================================================' -ForegroundColor Cyan
    Write-Host '   SAFEVISION 2.0 — FULL LIBRARY PROCESSING & DEPLOYMENT DASHBOARD        ' -ForegroundColor Cyan
    Write-Host '==========================================================================' -ForegroundColor Cyan
    $stateColor = switch ($state) {
        'RUNNING' { 'Green' }
        'PAUSED_FOR_PLEX_PLAYBACK' { 'Yellow' }
        'COMPLETE' { 'Cyan' }
        'FAILED' { 'Red' }
        default { 'White' }
    }
    Write-Host (" State        : {0,-26}  Plex Active Streams : {1}" -f $state, $plexAct) -ForegroundColor $stateColor
    Write-Host (" Current Item : {0}" -f $curItem) -ForegroundColor White
    Write-Host (" Stage        : {0}" -f $stage) -ForegroundColor Yellow
    Write-Host (" Item Progress: {0}" -f (Format-Bar $curPct)) -ForegroundColor Green
    Write-Host (" Overall      : {0}" -f (Format-Bar $ovrPct)) -ForegroundColor Cyan
    Write-Host '--------------------------------------------------------------------------' -ForegroundColor DarkGray
    Write-Host (" Completed: {0,-5} | Remaining: {1,-5} | Skipped: {2,-5} | Failed: {3,-4} | Blocked: {4}" -f $compCnt, $remCnt, $skipCnt, $failCnt, $blkCnt) -ForegroundColor White
    Write-Host (" Elapsed  : {0,-10} | ETA: {1,-10} (Confidence: {2})" -f (Format-Dur $elapsed), (Format-Dur $etaSec), $etaConf) -ForegroundColor White
    Write-Host '--------------------------------------------------------------------------' -ForegroundColor DarkGray
    Write-Host (" CPU / RAM    : CPU {0,5:N1}% | RAM {1:N1} / {2:N1} GB ({3:N1} GB free)" -f $cpuPct, $ramUsedGb, $ramTotalGb, $ramFreeGb) -ForegroundColor Gray
    Write-Host (" GPU / VRAM   : {0} | GPU {1} | VRAM {2} / {3} | Temp {4}" -f $gpuName, $gpuUtil, $vramUsed, $vramTot, $gpuTemp) -ForegroundColor Gray
    Write-Host (" NVDEC / NVENC: Decoder {0,-6} | Encoder {1,-6}" -f $decUtil, $encUtil) -ForegroundColor Gray
    Write-Host (" Disk Free    : D:\Movies {0:N1} GB free | E:\TV & Backups {1:N1} GB free" -f $dFree, $eFree) -ForegroundColor Gray
    Write-Host '--------------------------------------------------------------------------' -ForegroundColor DarkGray
    Write-Host (" Latest Action: {0}" -f $latest) -ForegroundColor White
    Write-Host (" Warnings: {0,-4} | Errors: {1,-4} | Updated: {2}" -f $warnCnt, $errCnt, (Get-Date -Format 'HH:mm:ss')) -ForegroundColor $(if ($errCnt -gt 0) { 'Red' } elseif ($warnCnt -gt 0) { 'Yellow' } else { 'DarkGray' })
    if ($t -and $t.recent_warnings -and $t.recent_warnings.Count -gt 0) {
        Write-Host ' Recent Warnings:' -ForegroundColor Yellow
        foreach ($w in $t.recent_warnings) { Write-Host "  - $w" -ForegroundColor Yellow }
    }
    if ($t -and $t.recent_errors -and $t.recent_errors.Count -gt 0) {
        Write-Host ' Recent Errors:' -ForegroundColor Red
        foreach ($e in $t.recent_errors) { Write-Host "  - $e" -ForegroundColor Red }
    }
    Write-Host '==========================================================================' -ForegroundColor Cyan
    if ($completedLines.Count -gt 0) {
        Write-Host (" Processed Movies This Run ({0}) — {1}" -f $completedLines.Count, $avgMinText) -ForegroundColor Cyan
        Write-Host '--------------------------------------------------------------------------' -ForegroundColor DarkGray
        foreach ($cl in $completedLines) {
            Write-Host $cl -ForegroundColor White
        }
        Write-Host '==========================================================================' -ForegroundColor Cyan
    }

    Start-Sleep -Seconds $RefreshSeconds
}
