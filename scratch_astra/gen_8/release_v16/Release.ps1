$ErrorActionPreference='Stop'
$root='D:\Square\Squares'
Set-Location -LiteralPath $root
$pub=Join-Path $root '.public-merge-inputs'
$g8=Join-Path $root 'scratch_astra\gen_8'
$work=Join-Path $g8 'release_v16'
$utf8=[Text.UTF8Encoding]::new($false)
function GuardIdle { if((Test-Path app\solver.pid) -or (Test-Path STOP.txt)){throw 'Release blocked by solver PID or STOP'} }
GuardIdle
$manifest=Get-Content -Raw -LiteralPath (Join-Path $g8 'thermal\manifest.json') | ConvertFrom-Json
$M=[ordered]@{'.public-merge-inputs\thermal_guard.py'= 'thermal\staged\thermal_guard.py';'.public-merge-inputs\gpu_runtime.py'='thermal\staged\gpu_runtime.py';'.public-merge-inputs\gpu_engine.py'='thermal\staged\gpu_engine.py';'.public-merge-inputs\family_gpu.py'='thermal\staged\family_gpu.py';'.public-merge-inputs\long_ipm.py'='stage_review\long_ipm.py.new';'run.py'='stage_review\run.py.new';'app\SquaresApp.ps1'='desktop\staged\SquaresApp.ps1';'app\create_shortcut.ps1'='desktop\staged\create_shortcut.ps1';'app\launch_app.pyw'='desktop\staged\launch_app.pyw';'app\worker_runner.py'='release_v16\worker_runner.py.new'}
function Hash($p) { if(Test-Path -LiteralPath $p){(Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant()}else{$null} }
foreach($entry in $manifest.PSObject.Properties){
   $f=$entry.Name
   if((Hash (Join-Path $pub $f)) -ne $entry.Value.base -or (Hash (Join-Path $g8 "thermal\staged\$f")) -ne $entry.Value.staged){throw "GPU stage stale: $f"}
}
if((Hash (Join-Path $root 'run.py')) -ne 'f33f7202b9e380db1e65a489a551d3cdb5f199cd61e87addd3af1467b398391a'){throw 'run.py changed since review'}
if(-not (Hash (Join-Path $pub 'long_ipm.py')).StartsWith('722e10c6')){throw 'long_ipm.py changed since review'}
foreach($f in @('SquaresApp.ps1','create_shortcut.ps1','launch_app.pyw')){
   if((Hash (Join-Path $root "app\$f")) -ne (Hash (Join-Path $g8 "desktop\baseline-v16\$f"))){throw "Desktop stage stale: $f"}
}
$link=(Get-ChildItem -LiteralPath ([Environment]::GetFolderPath('Desktop')) -Filter 'Squares*.lnk' | Select-Object -First 2)
if(@($link).Count -ne 1){throw 'Expected exactly one Squares shortcut'}
$link=$link.FullName
if((Hash $link) -ne (Hash (Join-Path $g8 'desktop\baseline-v16\desktop.lnk.bak'))){throw 'Shortcut changed since review'}
$path=Join-Path $g8 'stage_review\run.py.new'; $run=[IO.File]::ReadAllText($path)
$from='Self-Learning Async Engine v13.3 ready: Kink-Free 4-Corner Rigid-Body CUDA + Exact-Hessian IPM'
$to='Self-Learning Async Engine v16 ready: Guarded 4-Corner CUDA + Exact-Hessian IPM + Stage-4 Sparse SOC-IPM'
if(([regex]::Matches($run,[regex]::Escape($from))).Count -ne 1){throw 'Engine banner anchor missing'}
$run=$run.Replace($from,$to)
$runStage=Join-Path $work 'run_release.py'
[IO.File]::WriteAllText($runStage,$run,$utf8)
$M['run.py']='release_v16\run_release.py'
$runner=[IO.File]::ReadAllText((Join-Path $root 'app\worker_runner.py'))
$old=@'
                        "Get-CimInstance Win32_Process -Filter \"Name='node.exe'\" | Where-Object { $_.CommandLine -like '*cpu.cjs*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }",
'@
$new=@'
                        f"Get-CimInstance Win32_Process -Filter \"Name='node.exe' AND ParentProcessId={proc.pid}\" | "
                        "Where-Object { $_.CommandLine -like '*D:\\Square\\Squares\\.public-merge-inputs\\cpu.cjs*' } | "
                        "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }",
'@
if(([regex]::Matches($runner,[regex]::Escape($old.TrimEnd()))).Count -ne 1){throw 'Runner cleanup anchor missing'}
[IO.File]::WriteAllText((Join-Path $work 'worker_runner.py.new'),$runner.Replace($old.TrimEnd(),$new.TrimEnd()),$utf8)
$backup=Join-Path $work ("backup-"+(Get-Date -Format yyyyMMddHHmmss))
New-Item -Path $backup -ItemType Directory | Out-Null
Copy-Item -LiteralPath $link -Destination (Join-Path $backup 'desktop.lnk.bak')
$changed=New-Object 'Collections.Generic.List[string]'
$env:OPENBLAS_NUM_THREADS='1';$env:OMP_NUM_THREADS='1';$env:SQUARES_WORKERS='2'
$python=Join-Path $root 'runtime\python.exe'
try {
   foreach($dest in $M.Keys){
       GuardIdle
       $dst=Join-Path $root $dest
       $src=Join-Path $g8 $M[$dest]
       if(-not (Test-Path -LiteralPath $src -PathType Leaf)){throw "Missing $src"}
       $bk=Join-Path $backup ($dest.Replace('\','_'))
       $tmp="$dst.v16-tmp"
       if(Test-Path -LiteralPath $tmp){throw "Existing temp: $tmp"}
       if(Test-Path -LiteralPath $dst){Copy-Item -LiteralPath $dst -Destination $bk}
       [IO.File]::Copy($src,$tmp)
       if(Test-Path -LiteralPath $dst){[IO.File]::Replace($tmp,$dst,($bk+'.swap'))}else{[IO.File]::Move($tmp,$dst)}
       $changed.Add($dest)
       if((Hash $dst) -ne (Hash $src)){throw "Copy mismatch: $dest"}
   }
   GuardIdle
   & $python -I -B -X utf8 -u .\run.py merge
   if($LASTEXITCODE -ne 0){throw 'Official merge failed'}
   $compile=@($M.Keys | Where-Object { $_ -match '\.(py|pyw)$' })
   & $python -I -B -X utf8 -u -m py_compile @compile
   if($LASTEXITCODE -ne 0){throw 'Compile failed'}
   $checks=& $python -I -B -X utf8 -u .\run.py test
   $testCode=$LASTEXITCODE
   $checks|ForEach-Object { Write-Output $_ }
   if($testCode -ne 0 -or ($checks -join ' ') -notmatch 'Verified 1000 x 2' -or ($checks -join ' ') -notmatch 'CPU and Node OK'){throw 'Official test failed'}
   GuardIdle
   & .\app\create_shortcut.ps1
   & (Join-Path $g8 'desktop\Build-Desktop.ps1') -CheckLive -Wpf
   Write-Output "V16_INSTALLED backup=$backup"
} catch {
   $e=$_
   for($i=$changed.Count-1;$i -ge 0;$i--){
       $dest=$changed[$i];$dst=Join-Path $root $dest;$src=Join-Path $g8 $M[$dest]
       if((Hash $dst) -ne (Hash $src)){ Write-Warning "Changed externally, not restoring $dst";continue }
       $bk=Join-Path $backup ($dest.Replace('\','_'))
       if(Test-Path -LiteralPath $bk){Copy-Item -LiteralPath $bk -Destination $dst -Force}
       else{Remove-Item -LiteralPath $dst}
   }
   Copy-Item -LiteralPath (Join-Path $backup 'desktop.lnk.bak') -Destination $link -Force
   throw $e
}
