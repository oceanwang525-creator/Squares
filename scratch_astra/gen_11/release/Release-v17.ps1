[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$Manifest)
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[Text.Encoding]::UTF8
$root='D:\Square\Squares'
Set-Location -LiteralPath $root
$g11=(Resolve-Path -LiteralPath 'scratch_astra\gen_11').ProviderPath
$mp=(Resolve-Path -LiteralPath $Manifest).ProviderPath
if(-not $mp.StartsWith($g11+'\',[StringComparison]::OrdinalIgnoreCase)){throw 'Manifest is outside Gen 11'}
$m=Get-Content -LiteralPath $mp -Raw -Encoding utf8 | ConvertFrom-Json
if($m.version -ne 'v17' -or $m.gates.fixed_budget_no_regression -ne $true -or $m.gates.real_gpu_integration -ne $true){throw 'Missing explicit v17 A/B and pipeline gate'}
$allow=@('run.py','.public-merge-inputs\corner_soc.py','.public-merge-inputs\corner_soc_sparse.py','.public-merge-inputs\long_ipm.py','.public-merge-inputs\backbone_mincut.py','.public-merge-inputs\backbone_surgery.py','.public-merge-inputs\fullspan_fault_slip.py','.public-merge-inputs\topo_niche.py','.public-merge-inputs\gpu_engine.py','.public-merge-inputs\backbone_bridge.py','.public-merge-inputs\family_gpu_trust.cu','.public-merge-inputs\self_learner.py','.public-merge-inputs\d4_cooldown.py','app\SquaresApp.ps1','app\create_shortcut.ps1','app\launch_app.pyw')
$required=@('run.py','.public-merge-inputs\corner_soc_sparse.py','.public-merge-inputs\long_ipm.py','.public-merge-inputs\backbone_mincut.py','.public-merge-inputs\backbone_surgery.py','.public-merge-inputs\topo_niche.py','.public-merge-inputs\gpu_engine.py','.public-merge-inputs\self_learner.py','app\SquaresApp.ps1','app\create_shortcut.ps1')
function Hash([string]$p) {
    if(Test-Path -LiteralPath $p -PathType Leaf) {return (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant()}
    return ''
}
function Idle {
    if((Test-Path -LiteralPath STOP.txt) -or (Test-Path -LiteralPath app\solver.pid)){throw 'Unexpected STOP or another solver'}
}
function Gpu {
    $r=@(& nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader,nounits -i 0)
    if($LASTEXITCODE -ne 0 -or $r.Count -ne 1 -or $r[0] -notmatch '^\s*(\d+(\.\d+)?)\s*,\s*(\d+)\s*$' -or [double]$Matches[1] -ge 69 -or [int]$Matches[3] -ge 7500){throw 'GPU unsafe or telemetry invalid'}
    Write-Host "GPU safe $($r[0])"
}
function Pair {
    $rec=@(Get-Content -LiteralPath app\solver.pid -ErrorAction SilentlyContinue)
    if($rec.Count -lt 4 -or $rec[2] -ne 'both' -or $rec[3] -ne '22.05'){return}
    try{$null=Get-Process -Id ([int]$rec[0]),([int]$rec[1]) -ErrorAction Stop}catch{return}
    return $rec
}
function Stop-Owned {
    param([int]$Expected)
    if(Test-Path -LiteralPath STOP.txt){throw 'User STOP already present'}
    $rec=@(Pair)
    if($rec.Count -ne 4 -or [int]$rec[0] -ne $Expected){throw 'Not the expected solver'}
    $f=[IO.File]::Open((Join-Path $root STOP.txt),'CreateNew','Write','None');$f.Dispose()
    $end=(Get-Date).AddSeconds(120)
    do{Start-Sleep -Milliseconds 350;$done=!(Test-Path app\solver.pid) -and !(Test-Path STOP.txt) -and ((Get-Content app\solver_live.log -Tail 1) -match 'exit=0')}until($done -or (Get-Date) -gt $end)
    if(!$done){throw 'Solver did not cleanly stop'}
    if(Get-Process -Id ([int]$rec[0]),([int]$rec[1]) -ErrorAction SilentlyContinue){throw 'Old solver still exists'}
}
function Native {
    param([string[]]$ArgsNative,[string]$Label)
    $o=@(& $py -I -B -X utf8 -u @ArgsNative | Tee-Object -FilePath (Join-Path $backup "$Label.log"))
    $exitCode=$LASTEXITCODE
    $o | Write-Host
    if($exitCode -ne 0){throw "$Label failed ($exitCode)"}
    return $o
}
$files=New-Object Collections.Generic.List[object];$seen=@{}
foreach($f in $m.files) {
    $dst=[string]$f.dest
    if($dst -notin $allow -or $seen.ContainsKey($dst)){throw "Invalid duplicate or unexpected destination: $dst"}
    $seen[$dst]=$true
    $s=(Resolve-Path -LiteralPath (Join-Path $g11 ([string]$f.src))).ProviderPath
    if(-not $s.StartsWith($g11+'\',[StringComparison]::OrdinalIgnoreCase)){throw "Stage source outside Gen 11: $s"}
    $d=Join-Path $root $dst
    if((Hash $s) -ne $f.sha256 -or (Hash $d) -ne [string]$f.old_sha256){throw "Unexpected file version $dst"}
    $files.Add(@{dest=$dst;s=$s;d=$d;old=[string]$f.old_sha256;new=[string]$f.sha256})
}
foreach($r in $required){if(!$seen.ContainsKey($r)){throw "Required stage missing: $r"}}
$cands=@()
foreach($entry in $m.gates.strict_candidates){
    $candidate=(Resolve-Path -LiteralPath $entry.path).ProviderPath
    if(-not $candidate.StartsWith($g11+'\',[StringComparison]::OrdinalIgnoreCase) -or (Hash $candidate) -ne $entry.sha256){throw 'Unexpected strict candidate snapshot'}
    $cands+=,$candidate
}
if($cands.Count -eq 0){throw 'No declared strictly winning candidate'}
$links=@(Get-ChildItem -LiteralPath ([Environment]::GetFolderPath('Desktop')) -Filter 'Squares*.lnk' -File)
if($links.Count -ne 1){throw 'Need exactly one Squares desktop shortcut'}
$link=$links[0].FullName
$stamp=Get-Date -Format 'yyyyMMdd-HHmmss'
$backup=Join-Path $g11 "release\backup-$stamp";$null=New-Item -ItemType Directory -Path $backup
$py=Join-Path $root 'runtime\python.exe'
$env:OMP_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1';$env:SQUARES_WORKERS='4'
$strict='scratch_astra\gen_4\short\strict_hotdrop.py'
$preMeta=$null; $groups=@{}
for($i=0;$i -lt $cands.Count;$i++){
    $proofLines=@(Native -ArgsNative @($strict,$cands[$i]) -Label "candidate-before-$i")
    $proof=$proofLines[-1]|ConvertFrom-Json
    if($groups.ContainsKey([int]$proof.n)){throw 'Keep only the strongest candidate per group'}
    $groups[[int]$proof.n]=$true
    $meta0=Get-Content -LiteralPath ([IO.Path]::ChangeExtension($proof.incumbent,'.json')) -Raw | ConvertFrom-Json
    if($preMeta -and $preMeta.sha256 -ne $meta0.sha256){throw 'Official book advanced during precheck'}
    $preMeta=$meta0
}
$inv=[Globalization.CultureInfo]::InvariantCulture
Gpu
$own=@(Pair)
if($own.Count -ne 4){throw 'Expected live v16 daemon; no stop/restart performed'}
$history=@(Get-Content app\solver_live.log -Tail 25000 -Encoding UTF8)
for($i=$history.Count-1;$i -ge 0;$i--){if($history[$i] -match '^==========.*mode=both, target=22.05'){break}}
if($i -lt 0 -or -not ($history[$i..($history.Count-1)] -match 'Async Engine v16 ready')){throw 'No fresh v16 banner'}
Copy-Item -LiteralPath $link -Destination (Join-Path $backup 'desktop-link.lnk')
foreach($f in $files) { if($f.old){Copy-Item -LiteralPath $f.d -Destination (Join-Path $backup $f.dest.Replace('\','_'))} }
$active=@();$wasStopped=$false;$trialPid=0;$blockRestart=$false;$gui=$null
try {
    Stop-Owned -Expected ([int]$own[0])
    $wasStopped=$true
    Idle
    for($i=0;$i -lt $cands.Count;$i++){
        $null=Native -ArgsNative @($strict,$cands[$i],'--publish') -Label "candidate-queued-$i"
    }
    $merged=Native -ArgsNative @('run.py','merge') -Label 'merge'
    $test0=@(Native -ArgsNative @('run.py','test') -Label 'baseline-postmerge')
    $line=($test0 | Where-Object {$_ -match '^Verified 1000 x 2:'} | Select-Object -Last 1)
    if($line -notmatch '^(?:Verified 1000 x 2:)\s+(\S+)\s+(\S+)\s+(\S+)'){throw 'No official dual result'}
    $b=[decimal]::Parse($preMeta.scores[0],$inv);$b2=[decimal]::Parse($preMeta.scores[1],$inv)
    $a=[decimal]::Parse($Matches[2],$inv);$a2=[decimal]::Parse($Matches[3],$inv)
    if(!($a -lt $b -and $a2 -lt $b2)){throw 'Official score did not strictly decrease in both modes'}
    foreach($f in $files){
        Idle
        if((Hash $f.d) -ne $f.old -or (Hash $f.s) -ne $f.new){throw "Raced staging: $($f.dest)"}
        $tmp="$($f.d).v17-$stamp.tmp";[IO.File]::Copy($f.s,$tmp)
        if($f.old){[IO.File]::Replace($tmp,$f.d,(Join-Path $backup ($f.dest.Replace('\','_')+'.swap')))}else{[IO.File]::Move($tmp,$f.d)}
        $active+=,$f
        if((Hash $f.d) -ne $f.new){throw "Failed replacement $($f.dest)"}
    }
    $comp=@($files|Where-Object {$_.dest -match '\.(py|pyw)$'}|ForEach-Object {$_.dest})
    $null=Native -ArgsNative (@('-m','py_compile')+$comp) -Label 'compile'
    $test=@(Native -ArgsNative @('run.py','test') -Label 'test-v17')
    if(($test -notmatch 'Verified 1000 x 2').Count -eq $test.Count -or ($test -notmatch 'CPU and Node OK').Count -eq $test.Count){throw 'v17 regression confirmation absent'}
    & .\app\create_shortcut.ps1
    & powershell.exe -NoProfile -STA -ExecutionPolicy Bypass -File "$g11\desktop\Build-Desktop.ps1" -Version v17 -Features '对偶主拱重构与有界稀疏 SOC-IPM' -CheckLive -Wpf
    if($LASTEXITCODE -ne 0){throw 'v17 Parser/XAML/link validation failed'}
    Idle
    $v16=@(Get-Process -Name powershell -ErrorAction SilentlyContinue | Where-Object {$_.MainWindowTitle -ceq 'Squares 离线求解器 v16'})
    if($v16.Count -gt 1){throw 'Ambiguous old Squares windows'}
    if($v16.Count -eq 1){if(!$v16[0].CloseMainWindow()){throw 'Could not close the prior Squares window for cold-open'};$null=$v16[0].WaitForExit(4000)}
    $mutex=$null
    if([Threading.Mutex]::TryOpenExisting('Local\SquaresOfflineSolverApp_v4',[ref]$mutex)){$mutex.Dispose();throw 'Prior Squares GUI still open'}
    Idle;Gpu
    $env:SQUARES_WORKERS='18'
    $beforeBytes=(Get-Item -LiteralPath app\solver_live.log).Length
    Start-Process -FilePath $link -WindowStyle Hidden
    $end=(Get-Date).AddSeconds(115);$smoke=$false
    do {
        Start-Sleep -Milliseconds 500
        if(Test-Path STOP.txt){$blockRestart=$true;throw 'STOP requested during first v17 launch'}
        $rec=@(Pair);if($rec.Count -eq 4){$trialPid=[int]$rec[0]}
        $logPath=Join-Path $root 'app\solver_live.log'
        $fs=[IO.File]::Open($logPath,'Open','Read','ReadWrite')
        try {
            $null=$fs.Seek($beforeBytes,[IO.SeekOrigin]::Begin)
            $sr=[IO.StreamReader]::new($fs,[Text.Encoding]::UTF8)
            try{$new=@($sr.ReadToEnd() -split '\r?\n')}finally{$sr.Dispose()}
        } finally {$fs.Dispose()}
        $gui=Get-Process -Name powershell -ErrorAction SilentlyContinue | Where-Object {$_.MainWindowTitle -ceq 'Squares 离线求解器 v17'} | Select-Object -First 1
        if($new -match 'GPU guard.*STOP|GPU engine startup failed|GUARD STOP|hard guard'){$blockRestart=$true;throw 'v17 GPU path failed during smoke'}
        $smoke=$rec.Count -eq 4 -and $gui -and ($new -match 'Async Engine v17 ready') -and ($new -match 'ep=\d+.*op=backbone_bridge_crush') -and ($new -match '\[bridge17\].*mode=trust')
    }until($smoke -or (Get-Date) -gt $end)
    if(!$smoke){throw 'Real desktop cold-start did not confirm v17 operator episode'}
    Gpu
    Write-Output "V17_LIVE supervisor=$($rec -join ' ') GUI=$($gui.Id) backup=$backup"
} catch {
    $err=$_
    if($trialPid -gt 0 -and (Test-Path app\solver.pid)){
        if(Test-Path STOP.txt){
            $blockRestart=$true
            $haltUntil=(Get-Date).AddSeconds(120)
            do {Start-Sleep -Milliseconds 300} until(!(Test-Path app\solver.pid) -or (Get-Date) -gt $haltUntil)
        } else {Stop-Owned -Expected $trialPid}
    }
    if($gui -and -not (Test-Path app\solver.pid)){$null=$gui.CloseMainWindow()}
    if($active.Count -gt 0){Idle}
    for($i=$active.Count-1;$i -ge 0;$i--){
        $f=$active[$i]
        if((Hash $f.d) -ne $f.new){throw "Cannot safely roll back external edit: $($f.dest)"}
        $orig=Join-Path $backup $f.dest.Replace('\','_')
        if($f.old){Copy-Item -LiteralPath $orig -Destination $f.d -Force}else{Remove-Item -LiteralPath $f.d}
    }
    Copy-Item -LiteralPath (Join-Path $backup 'desktop-link.lnk') -Destination $link -Force
    if($wasStopped -and !$blockRestart -and !(Test-Path STOP.txt) -and !(Test-Path app\solver.pid)){
        try{Gpu;$env:SQUARES_WORKERS='18';$old=Start-Process -FilePath $py -ArgumentList @('-I','-B','-X','utf8','-u',"$root\app\worker_runner.py",'both','22.05') -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput "$backup\rollback.out.log" -RedirectStandardError "$backup\rollback.err.log" -PassThru;Write-Output "V16_RESTART_REQUESTED $($old.Id)"}catch{Write-Warning "No automatic v16 restart: $_"}
    }
    throw $err
}

