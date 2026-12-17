param([Parameter(Mandatory=$true)][string]$Experiment,[string[]]$ExperimentArgs=@(),[switch]$MergeAfter)
$ErrorActionPreference='Stop'
$root='D:\Square\Squares'
Set-Location $root
$scope=Join-Path $root 'scratch_astra\gen_11'
$entry=(Resolve-Path -LiteralPath $Experiment).ProviderPath
if(-not $entry.StartsWith($scope+'\',[StringComparison]::OrdinalIgnoreCase) -or [IO.Path]::GetExtension($entry) -ne '.py'){throw 'Unexpected experiment path'}
$py=Join-Path $root 'runtime\python.exe'
$solver=Join-Path $root 'app\worker_runner.py'
$pidFile=Join-Path $root 'app\solver.pid';$stopFile=Join-Path $root 'STOP.txt';$live=Join-Path $root 'app\solver_live.log'
$env:OPENBLAS_NUM_THREADS='1';$env:OMP_NUM_THREADS='1';$env:SQUARES_WORKERS='18'
$stamp=Get-Date -Format 'yyyyMMdd-HHmmss'
$gpuLock=[IO.File]::Open((Join-Path $scope 'exclusive-gpu.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
function Check-Gpu {
  $lines=@(& nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader,nounits -i 0)
  if($LASTEXITCODE -ne 0 -or $lines.Count -ne 1 -or $lines[0] -notmatch '^\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*$'){throw 'No valid Nvidia telemetry'}
  $t=[double]::Parse($Matches[1],[Globalization.CultureInfo]::InvariantCulture)
  $m=[double]::Parse($Matches[2],[Globalization.CultureInfo]::InvariantCulture)
  Write-Host ("GPU check {0:F2} C, {1:F0} MiB" -f $t,$m)
  if($t -le 0 -or $t -ge 69 -or $m -ge 7500){throw 'GPU not within safe prechecks'}
}
$ownsPause=$false;$safeToResume=$true;$experimentRc=0
try {
  if(!(Test-Path -LiteralPath $pidFile) -or (Test-Path -LiteralPath $stopFile)){throw 'No healthy v16 or STOP already pending'}
  $pair=@(Get-Content -LiteralPath $pidFile)
  if($pair.Count -ne 4 -or $pair[2] -ne 'both' -or $pair[3] -ne '22.05'){throw 'Unexpected v16 mode or target'}
  $null=Get-Process -Id ([int]$pair[0]),([int]$pair[1])
  Check-Gpu
  $stopTimestamp=Get-Date
  $f=[IO.File]::Open($stopFile,'CreateNew','Write','None'); $f.Dispose()
  $ownsPause=$true
  $limit=(Get-Date).AddSeconds(120)
  do {
    Start-Sleep -Milliseconds 350
    $shutdown=!(Test-Path -LiteralPath $pidFile) -and !(Test-Path -LiteralPath $stopFile) -and ((Get-Content -LiteralPath $live -Tail 4) -match 'exit=0') -and (Get-Item -LiteralPath $live).LastWriteTime -ge $stopTimestamp
  } until($shutdown -or (Get-Date) -gt $limit)
  if(!$shutdown){$safeToResume=$false;throw 'No verified clean daemon shutdown'}
  if(Get-Process -Id ([int]$pair[0]),([int]$pair[1]) -ErrorAction SilentlyContinue){$safeToResume=$false;throw 'Old solver process still alive'}
  Check-Gpu
  $stdout=Join-Path $scope "gpu-$stamp.out.log";$stderr=Join-Path $scope "gpu-$stamp.err.log"
  Write-Host "Running guarded experiment exclusively: $entry; logs $stdout"
  $oldEap=$ErrorActionPreference
  try {
    $ErrorActionPreference='Continue'
    & $py -I -B -X utf8 -u $entry @ExperimentArgs 2> $stderr | Tee-Object -FilePath $stdout
    $experimentRc=$LASTEXITCODE
  } finally {$ErrorActionPreference=$oldEap}
  if(@(Get-ChildItem -LiteralPath $stdout,$stderr -ErrorAction SilentlyContinue | Select-String -Pattern 'GPU guard.*(STOP|blocked)|hard.?(guard|cutout)|thermal.?abort|invalid.?telemetry|SAFETY ABORT|No safe startup margin|stale GPU telemetry').Count -gt 0 -or $experimentRc -in @(2,71)){$safeToResume=$false}
  if($experimentRc -ne 0){throw "Experiment exit=$experimentRc"}
  if($MergeAfter -and $safeToResume -and !(Test-Path -LiteralPath $pidFile) -and !(Test-Path -LiteralPath $stopFile)){
    $env:SQUARES_WORKERS='4'
    & $py -I -B -X utf8 -u (Join-Path $root 'run.py') merge | Tee-Object -FilePath (Join-Path $scope "merge-$stamp.out.log")
    if($LASTEXITCODE -ne 0){throw 'Official merge failed'}
    $testLines=@(& $py -I -B -X utf8 -u (Join-Path $root 'run.py') test | Tee-Object -FilePath (Join-Path $scope "test-$stamp.out.log"))
    $testLines | Write-Host
    if($LASTEXITCODE -ne 0 -or -not ($testLines -match 'Verified 1000 x 2') -or -not ($testLines -match 'CPU and Node OK')){throw 'Official regression missing expected confirmations'}
  }
} finally {
  try {
    if($ownsPause -and $safeToResume -and !(Test-Path -LiteralPath $pidFile) -and !(Test-Path -LiteralPath $stopFile)){
      Check-Gpu
      $env:SQUARES_WORKERS='18'
      $p=Start-Process -FilePath $py -ArgumentList @('-I','-B','-X','utf8','-u',$solver,'both','22.05') -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $scope "resume-$stamp.out.log") -RedirectStandardError (Join-Path $scope "resume-$stamp.err.log") -PassThru
      $end=(Get-Date).AddSeconds(20)
      do {Start-Sleep -Milliseconds 400; $newPair=@(Get-Content -LiteralPath $pidFile -ErrorAction SilentlyContinue)} until(($newPair.Count -eq 4 -and $newPair[0] -eq $p.Id) -or (Get-Date) -gt $end)
      if($newPair.Count -ne 4 -or $newPair[0] -ne $p.Id -or $newPair[2] -ne 'both'){throw "Failed to confirm v16 restart PID $($p.Id)"}
      $null=Get-Process -Id ([int]$newPair[0]),([int]$newPair[1])
      Write-Host "Verified v16 resume $($newPair -join ' ')"
    } elseif($ownsPause){Write-Host 'v16 not restarted: unsafe telemetry, later STOP, or other supervisor already present; inspect logs.'}
  } finally {$gpuLock.Dispose()}
}

