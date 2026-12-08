<#
.SYNOPSIS
    SafeVision 2.0 Verified Original Backup Consolidation.
    Moves verified movie originals from D:\ProfanityMute\Originals into E:\Unedited Movies
    and verified TV originals into E:\Unedited TV Shows, preserving folder structure,
    verifying SHA-256 before removing source copy, never overwriting existing backups,
    and leaving ambiguous/excluded files untouched.
#>
[CmdletBinding()]
param(
    [string]$OriginalsDir = 'D:\ProfanityMute\Originals',
    [string]$MovieRoot = 'D:\Movies',
    [string]$TvRoot = 'E:\TV SHOWS',
    [string]$MovieBackupRoot = 'E:\Unedited Movies',
    [string]$TvBackupRoot = 'E:\Unedited TV Shows',
    [string]$MainJournal = 'E:\movie-content-filter\reports\media-restoration\operation-journal.json',
    [string]$ExceptionsJournal = 'E:\movie-content-filter\reports\media-restoration\exceptions-resolution-journal.json',
    [string]$OutJournal = 'E:\movie-content-filter\reports\v2-full-library\backup-consolidation-journal.json',
    [string]$TelemetryPath = 'E:\movie-content-filter\reports\v2-full-library\dashboard-telemetry.json'
)

$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force -Path (Split-Path $OutJournal -Parent) | Out-Null
New-Item -ItemType Directory -Force -Path $MovieBackupRoot | Out-Null
New-Item -ItemType Directory -Force -Path $TvBackupRoot | Out-Null

function Get-RelativeSubDir([string]$fullFilePath, [string]$rootPath) {
    $normRoot = [System.IO.Path]::GetFullPath($rootPath).TrimEnd('\') + '\'
    $normFull = [System.IO.Path]::GetFullPath($fullFilePath)
    if ($normFull.StartsWith($normRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
        $rel = $normFull.Substring($normRoot.Length)
        $dir = Split-Path -Path $rel -Parent
        return $dir
    }
    return ''
}

function Write-Telemetry([int]$done, [int]$total, [string]$current, [string]$action, [int]$movedM, [int]$movedTv, [int]$skipped, [int]$errors) {
    $pct = if ($total -gt 0) { [math]::Round(100.0 * $done / $total, 1) } else { 100.0 }
    $payload = [ordered]@{
        timestamp_utc = (Get-Date).ToUniversalTime().ToString('o')
        operation = 'SAFEVISION_2_0_FULL_LIBRARY'
        state = if ($done -lt $total) { 'RUNNING' } else { 'COMPLETE' }
        stage = 'Backup Consolidation (SHA-256 Verified)'
        current_item = $current
        current_item_percent = $pct
        overall_percent = $pct
        completed_items = $done
        remaining_items = ($total - $done)
        total_items = $total
        failed_items = $errors
        skipped_items = $skipped
        blocked_items = 0
        latest_action = $action
        backup_movies_moved = $movedM
        backup_tv_moved = $movedTv
        warnings_count = 0
        errors_count = $errors
    }
    $tmp = "$TelemetryPath.tmp"
    $payload | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $tmp -Encoding UTF8
    Move-Item -LiteralPath $tmp -Destination $TelemetryPath -Force
}

# Build authoritative verified source -> (media_type, relative_dir, expected_sha256) map from journals
$verifiedMap = @{}

if (Test-Path -LiteralPath $MainJournal) {
    $mj = Get-Content -LiteralPath $MainJournal -Raw | ConvertFrom-Json
    if ($mj.items) {
        foreach ($prop in $mj.items.PSObject.Properties) {
            $srcPath = $prop.Name
            $e = $prop.Value
            if ($e.status -in @('RESTORED_AND_CLEANED', 'ALREADY_RESTORED', 'RESTORED') -and $e.destination_file) {
                $k = $srcPath.ToLowerInvariant()
                $isTv = ($e.media_type -eq 'tv') -or $e.destination_file.StartsWith($TvRoot, [System.StringComparison]::OrdinalIgnoreCase)
                $relDir = if ($isTv) { Get-RelativeSubDir $e.destination_file $TvRoot } else { Get-RelativeSubDir $e.destination_file $MovieRoot }
                $verifiedMap[$k] = [pscustomobject]@{
                    source_path = $srcPath
                    media_type = if ($isTv) { 'tv' } else { 'movie' }
                    rel_dir = $relDir
                    expected_sha256 = $e.sha256
                }
            }
        }
    }
}

if (Test-Path -LiteralPath $ExceptionsJournal) {
    $ej = Get-Content -LiteralPath $ExceptionsJournal -Raw | ConvertFrom-Json
    foreach ($r in $ej.results) {
        if ($r.status -eq 'RESTORED_AND_VERIFIED' -and $r.source_path -and $r.destination_file) {
            $k = $r.source_path.ToLowerInvariant()
            $isTv = $r.destination_file.StartsWith($TvRoot, [System.StringComparison]::OrdinalIgnoreCase)
            $relDir = if ($isTv) { Get-RelativeSubDir $r.destination_file $TvRoot } else { Get-RelativeSubDir $r.destination_file $MovieRoot }
            $verifiedMap[$k] = [pscustomobject]@{
                source_path = $r.source_path
                media_type = if ($isTv) { 'tv' } else { 'movie' }
                rel_dir = $relDir
                expected_sha256 = $r.sha256
            }
        }
    }
}

$allOrigFiles = @(Get-ChildItem -LiteralPath $OriginalsDir -File | Sort-Object Name)
$total = $allOrigFiles.Count
$results = [System.Collections.Generic.List[object]]::new()
$movedMovies = 0
$movedTv = 0
$alreadyVerified = 0
$leftUntouched = 0
$conflicts = 0
$errorsCount = 0
$idx = 0

foreach ($f in $allOrigFiles) {
    $idx++
    $k = $f.FullName.ToLowerInvariant()
    if (-not $verifiedMap.ContainsKey($k)) {
        $leftUntouched++
        $results.Add([pscustomobject]@{
            source_path = $f.FullName
            destination_path = $null
            media_type = 'ambiguous_or_excluded'
            status = 'LEFT_UNTOUCHED'
            reason = 'Not in verified original journal (excluded CLEAN/censored/partial or duplicate copy)'
            sha256 = $null
        })
        continue
    }

    $info = $verifiedMap[$k]
    $backupRoot = if ($info.media_type -eq 'tv') { $TvBackupRoot } else { $MovieBackupRoot }
    $destDir = if ($info.rel_dir) { Join-Path $backupRoot $info.rel_dir } else { $backupRoot }
    $destFile = Join-Path $destDir $f.Name

    Write-Telemetry -done ($idx - 1) -total $total -current $f.Name -action "Consolidating $($info.media_type): $($f.Name)" -movedM $movedMovies -movedTv $movedTv -skipped $leftUntouched -errors $errorsCount

    try {
        $srcHash = if ($info.expected_sha256) { $info.expected_sha256.ToUpperInvariant() } else { (Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash.ToUpperInvariant() }
        # Re-verify actual source hash before moving
        $actualSrcHash = (Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash.ToUpperInvariant()
        if ($actualSrcHash -ne $srcHash) {
            $conflicts++
            $results.Add([pscustomobject]@{
                source_path = $f.FullName
                destination_path = $destFile
                media_type = $info.media_type
                status = 'LEFT_UNTOUCHED_HASH_MISMATCH'
                reason = "Source hash $actualSrcHash != journal hash $srcHash"
                sha256 = $actualSrcHash
            })
            continue
        }

        if (Test-Path -LiteralPath $destFile) {
            $existingHash = (Get-FileHash -LiteralPath $destFile -Algorithm SHA256).Hash.ToUpperInvariant()
            if ($existingHash -eq $actualSrcHash) {
                # Identical verified backup already present; safe to remove duplicate from old Originals dir
                Remove-Item -LiteralPath $f.FullName -Force
                $alreadyVerified++
                $results.Add([pscustomobject]@{
                    source_path = $f.FullName
                    destination_path = $destFile
                    media_type = $info.media_type
                    status = 'ALREADY_IN_BACKUP_VERIFIED'
                    reason = 'Identical SHA-256 already existed in target backup folder; removed old copy'
                    sha256 = $actualSrcHash
                })
            } else {
                # NEVER overwrite existing backup!
                $conflicts++
                $results.Add([pscustomobject]@{
                    source_path = $f.FullName
                    destination_path = $destFile
                    media_type = $info.media_type
                    status = 'CONFLICT_NEVER_OVERWRITE'
                    reason = "Existing backup at destination has different hash ($existingHash != $actualSrcHash)"
                    sha256 = $actualSrcHash
                })
            }
            continue
        }

        New-Item -ItemType Directory -Force -Path $destDir | Out-Null
        $tmpDest = "$destFile.sv_moving"
        if (Test-Path -LiteralPath $tmpDest) { Remove-Item -LiteralPath $tmpDest -Force }
        Copy-Item -LiteralPath $f.FullName -Destination $tmpDest -Force
        $destHash = (Get-FileHash -LiteralPath $tmpDest -Algorithm SHA256).Hash.ToUpperInvariant()
        if ($destHash -ne $actualSrcHash) {
            Remove-Item -LiteralPath $tmpDest -Force -ErrorAction SilentlyContinue
            throw "Post-copy SHA-256 verification failed ($destHash != $actualSrcHash)"
        }
        Move-Item -LiteralPath $tmpDest -Destination $destFile -Force
        Remove-Item -LiteralPath $f.FullName -Force

        if ($info.media_type -eq 'tv') { $movedTv++ } else { $movedMovies++ }
        $results.Add([pscustomobject]@{
            source_path = $f.FullName
            destination_path = $destFile
            media_type = $info.media_type
            status = 'MOVED_AND_VERIFIED'
            reason = 'Copied, SHA-256 verified, and source removed from D:\ProfanityMute\Originals'
            sha256 = $actualSrcHash
            size_bytes = $f.Length
        })
    } catch {
        $errorsCount++
        $results.Add([pscustomobject]@{
            source_path = $f.FullName
            destination_path = $destFile
            media_type = $info.media_type
            status = 'ERROR'
            reason = $_.Exception.Message
            sha256 = $null
        })
    }
}

$summary = [ordered]@{
    completed_utc = (Get-Date).ToUniversalTime().ToString('o')
    originals_dir = $OriginalsDir
    movie_backup_root = $MovieBackupRoot
    tv_backup_root = $TvBackupRoot
    total_scanned = $total
    movies_moved_and_verified = $movedMovies
    tv_moved_and_verified = $movedTv
    already_in_backup_verified = $alreadyVerified
    left_untouched_ambiguous_or_excluded = $leftUntouched
    conflicts_never_overwritten = $conflicts
    errors_count = $errorsCount
    results = $results
}
$summary | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $OutJournal -Encoding UTF8
Write-Telemetry -done $total -total $total -current 'Backup Consolidation Complete' -action "Moved $movedMovies movies + $movedTv TV episodes ($leftUntouched ambiguous left untouched, $errorsCount errors)" -movedM $movedMovies -movedTv $movedTv -skipped $leftUntouched -errors $errorsCount
Write-Output "CONSOLIDATION_DONE: movies=$movedMovies | tv=$movedTv | already=$alreadyVerified | untouched=$leftUntouched | conflicts=$conflicts | errors=$errorsCount"
