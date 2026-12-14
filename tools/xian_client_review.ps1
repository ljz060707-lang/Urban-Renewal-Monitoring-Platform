param(
    [Parameter(Mandatory)][ValidateSet('monitor','install','claim','submit','status','start-export','export-status','download')]
    [string]$Action,
    [string]$Answers,
    [ValidateRange(1,8)][int]$Batches=1
)
$ErrorActionPreference='Stop'
$OutputEncoding=[System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding=$OutputEncoding
$key=$env:XIAN_REVIEW_SSH_KEY
$server=$env:XIAN_REVIEW_SSH_SERVER
if (-not $server -or -not $key) { throw 'Set XIAN_REVIEW_SSH_SERVER and XIAN_REVIEW_SSH_KEY for this legacy client.' }
$remote='/root/urban-production/xian_full_20261202'
$out="$remote/outputs/full_delivery_v6_client_review"
$binary="$remote/runtime/bin/python"
$local=Join-Path (Split-Path $PSScriptRoot -Parent) 'work/xian_client_review'
$sshOptions=@('-i',$key,'-o','BatchMode=yes','-o','ConnectTimeout=15')
$unit='xian-client-review-export.service'

function Check-Exit([string]$Operation) {
    if ($LASTEXITCODE -ne 0) { throw "$Operation failed with exit $LASTEXITCODE" }
}

function Read-Remote([string]$File,[string]$Destination) {
    & scp -q @sshOptions "${server}:$File" $Destination
    Check-Exit 'SCP'
}

if ($Action -eq 'monitor' -or $Action -eq 'install') {
    $snapshotText = Get-Content -Encoding utf8 -Raw -LiteralPath "$PSScriptRoot/xian_client_review.py" |
        & ssh @sshOptions $server "$binary - monitor"
    Check-Exit 'Read-only monitor'
    if ($Action -eq 'monitor') { $snapshotText; return }
    if (-not (($snapshotText -join "`n" | ConvertFrom-Json).delivery_ready)) { throw 'Full-area delivery is not ready' }
    & ssh @sshOptions $server "mkdir -p $out/tools"
    Check-Exit 'Create isolated tools directory'
    & scp -q @sshOptions "$PSScriptRoot/xian_client_review.py" "$PSScriptRoot/xian_client_review_export.py" "${server}:$out/tools/"
    Check-Exit 'Install isolated review tools'
    return
}

$run = "$binary $out/tools/xian_client_review.py"

if ($Action -eq 'claim') {
    $reply = & ssh @sshOptions $server "$run claim --batches $Batches"
    Check-Exit 'Claim'
    $claim = $reply -join "`n" | ConvertFrom-Json
    $sheets = if ($claim.status -eq 'claimed') { @($claim) } elseif ($claim.status -eq 'prefetched') { $claim.sheets }
    if ($sheets) {
        New-Item -ItemType Directory -Force -Path $local | Out-Null
        $remoteSheets = @(foreach ($sheet in $sheets) {
            if ($sheet.claim_id -notmatch '^[a-f0-9]{32}$' -or $sheet.sheet -ne "$out/sheets/$($sheet.claim_id).jpg") { throw 'Invalid contact sheet path' }
            "${server}:$($sheet.sheet)"
        })
        $transfer = [Diagnostics.Stopwatch]::StartNew()
        & scp -q @sshOptions @remoteSheets $local
        Check-Exit 'Contact sheet transfer'
        foreach ($sheet in $sheets) {
            $localSheet=Join-Path $local "$($sheet.claim_id).jpg"
            if ((Get-FileHash -Algorithm SHA256 -LiteralPath $localSheet).Hash -ine $sheet.image_sha256) { throw 'Contact sheet hash mismatch' }
            $sheet | Add-Member -NotePropertyName local_sheet -NotePropertyValue $localSheet
        }
        $claim | Add-Member -NotePropertyName transfer_seconds -NotePropertyValue $transfer.Elapsed.TotalSeconds
    }
    $claim | ConvertTo-Json -Depth 10
    return
}

if ($Action -eq 'submit') {
    if (-not $Answers) { throw 'Supply an absolute local answers JSON path' }
    $raw = Get-Content -Raw -Encoding utf8 -LiteralPath $Answers
    $reply = $raw | & ssh @sshOptions $server "$run submit"
    Check-Exit 'Commit verdicts'
    $reply
    $decision = $reply -join "`n" | ConvertFrom-Json
    $record = $raw | ConvertFrom-Json
    if ($decision.status -in 'accepted','rejected' -and $record.claim_id -match '^[a-f0-9]{32}$') {
        $evidence = 'F:/亚米遥感系统/06_验收与审阅/西安三期客户端视觉复审/联系图原件'
        $filename = "$($record.claim_id).jpg"
        $sourceFile = Join-Path $local $filename
        if (Test-Path -LiteralPath $sourceFile -PathType Leaf) {
            New-Item -ItemType Directory -Force -Path $evidence | Out-Null
            $archived = Join-Path $evidence $filename
            if (-not (Test-Path -LiteralPath $archived -PathType Leaf)) {
                Copy-Item -LiteralPath $sourceFile -Destination "$archived.part"
                if ((Get-FileHash -Algorithm SHA256 -LiteralPath "$archived.part").Hash -ine $record.image_sha256) { throw 'Local archive copy hash mismatch' }
                Move-Item -LiteralPath "$archived.part" -Destination $archived
            }
            if ((Get-FileHash -Algorithm SHA256 -LiteralPath $archived).Hash -ine $record.image_sha256) { throw 'Local archive hash mismatch' }
            $archive = @{claim_id=$record.claim_id;image_sha256=$record.image_sha256} | ConvertTo-Json -Compress
            $archive | & ssh @sshOptions $server "$run archive-sheet"
            Check-Exit 'Archive contact sheet'
        }
    }
    return
}

if ($Action -eq 'status') {
    & ssh @sshOptions $server "$run status"
    Check-Exit 'Review ledger status'
    return
}

if ($Action -eq 'start-export') {
    $answer = & ssh @sshOptions $server "if systemctl is-active --quiet $unit; then systemctl status $unit --no-pager -n 1; elif test -f $out/CLIENT_DELIVERY.json; then echo CLIENT_DELIVERY_READY; elif systemctl is-failed --quiet $unit; then journalctl -u $unit -n 12 --no-pager; else systemd-run --unit=$unit --working-directory=$out $run export; fi"
    Check-Exit 'Derivative export'
    $answer
    return
}

if ($Action -eq 'export-status') {
    & ssh @sshOptions $server "if test -f $out/CLIENT_DELIVERY.json; then echo CLIENT_DELIVERY_READY; else systemctl show $unit -p ActiveState -p Result; journalctl -u $unit -n 8 --no-pager; fi"
    Check-Exit 'Derivative export status'
    return
}

# Verify every product byte and hash, including files downloaded on earlier runs.
$target='F:/亚米遥感系统/06_验收与审阅/西安三期客户端视觉复审'
New-Item -ItemType Directory -Force -Path $target | Out-Null
$target=(Resolve-Path -LiteralPath $target).Path
$manifest=Join-Path $target 'CLIENT_DELIVERY.json'
Read-Remote "$out/CLIENT_DELIVERY.json" $manifest
$receipt=Get-Content -Encoding utf8 -Raw -LiteralPath $manifest | ConvertFrom-Json
if ($receipt.status -ne 'complete' -or -not $receipt.verified -or -not $receipt.files) { throw 'Invalid derivative delivery receipt' }
foreach ($file in $receipt.files) {
    if ($file.path -notmatch '\A[A-Za-z0-9_./-]+\z' -or $file.path.StartsWith('/') -or ($file.path.Split('/') -contains '..')) { throw 'Untrusted product path' }
    $destination=Join-Path $target $file.path
    if ((Test-Path -LiteralPath $destination -PathType Leaf) -and (Get-Item -LiteralPath $destination).Length -eq $file.bytes -and (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash -ieq $file.sha256) { continue }
    New-Item -ItemType Directory -Force -Path (Split-Path $destination -Parent) | Out-Null
    $partial="$destination.part"
    Read-Remote "$out/$($file.path)" $partial
    if ((Get-Item -LiteralPath $partial).Length -ne $file.bytes -or (Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash -ine $file.sha256) { throw "Product verification failed for $($file.path)" }
    Move-Item -LiteralPath $partial -Destination $destination -Force
}
$receipt | Add-Member -NotePropertyName local_transfer_verified -NotePropertyValue $true
$receipt | ConvertTo-Json -Depth 10 | Set-Content -Encoding utf8 -LiteralPath (Join-Path $target 'LOCAL_CLIENT_DELIVERY.json')
$receipt.statement
