<#
.SYNOPSIS
    SafeVision 2.0 Unattended Full-Library Master Runner.
    1. Waits cleanly for backup consolidation (backup-consolidation-journal.json) to finish so
       there is zero race condition on E:\Unedited Movies or E:\Unedited TV Shows.
    2. Runs SafeVision 2.0 full_library_runner across all eligible Movies (D:\Movies)
       and TV Shows (E:\TV SHOWS) with C4_fp_filtered_analyze_once_nvof_fs20,
       GPU/NVENC rendering, 14-step SHA-256 verified deployment, and Plex [SafeVision Edited] labeling.
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$ConsolidationJournal = '',
    [string]$PythonExe = '',
    [string]$SrcRoot = '',
    [string]$PlexToken = $env:SAFEVISION_PLEX_TOKEN,
    [string]$KometaDir = 'C:\SafeVision\Kometa',
    [string]$KometaConfig = 'config/config.yml',
    [switch]$SkipKometa
)

if (-not $ConsolidationJournal) { $ConsolidationJournal = Join-Path $RepoRoot 'reports\v2-full-library\backup-consolidation-journal.json' }
if (-not $PythonExe) { $PythonExe = Join-Path $RepoRoot '.venv\Scripts\python.exe' }
if (-not $SrcRoot) { $SrcRoot = Join-Path $RepoRoot 'src' }

$ErrorActionPreference = 'Stop'

# Load .env from repo root if present (without overwriting already-set env vars)
$dotEnv = Join-Path $RepoRoot '.env'
if (Test-Path -LiteralPath $dotEnv) {
    foreach ($line in Get-Content -LiteralPath $dotEnv) {
        $t = $line.Trim()
        if ($t -and -not $t.StartsWith('#') -and $t.Contains('=')) {
            $kv = $t.Split('=', 2)
            $k = $kv[0].Trim()
            $v = $kv[1].Trim().Trim('"').Trim("'")
            if ($k -and -not [Environment]::GetEnvironmentVariable($k)) {
                [Environment]::SetEnvironmentVariable($k, $v, 'Process')
            }
        }
    }
    if (-not $PlexToken) { $PlexToken = $env:SAFEVISION_PLEX_TOKEN }
}

# 1. Run Kometa first so Plex has up-to-date Nudity:Severe / Nudity:Moderate classifications
if (-not $SkipKometa) {
    $kometaScript = Join-Path $KometaDir 'kometa.py'
    if (Test-Path -LiteralPath $kometaScript) {
        Write-Host "[SafeVision 2.2] Running Kometa to refresh Plex nudity classifications..."
        Push-Location $KometaDir
        try {
            & python kometa.py --run --config $KometaConfig
            if ($LASTEXITCODE -ne 0) {
                throw "Kometa exited with code $LASTEXITCODE"
            }
        } finally {
            Pop-Location
        }
        Write-Host "[SafeVision 2.2] Kometa refresh complete."
    } else {
        Write-Warning "[SafeVision 2.2] Kometa script not found at $kometaScript; continuing with existing Plex labels."
    }
}

# 2. Wait for Consolidate-SafeVisionBackups.ps1 and any active --build-queue-only pass to finish cleanly
while ($true) {
    $runningCons = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.CommandLine -and ($_.CommandLine -like '*Consolidate-SafeVisionBackups.ps1*' -or $_.CommandLine -like '*--build-queue-only*')
    }
    if (-not $runningCons) {
        if (-not (Test-Path -LiteralPath $ConsolidationJournal)) {
            Write-Host "[SafeVision 2.0] Backup consolidation journal missing and script not running; running consolidation first..."
            & "C:\Program Files\PowerShell\7\pwsh.exe" -NoProfile -ExecutionPolicy Bypass -File "E:\movie-content-filter\scripts\Consolidate-SafeVisionBackups.ps1"
        }
        break
    }
    Start-Sleep -Seconds 10
}

Write-Host "[SafeVision 2.0] Backup consolidation verified complete. Launching full-library processing & deployment..."
$env:PYTHONPATH = $SrcRoot
$env:SAFEVISION_PLEX_TOKEN = $PlexToken

& $PythonExe -u -m movie_content_filter.v2.full_library_runner
exit $LASTEXITCODE
