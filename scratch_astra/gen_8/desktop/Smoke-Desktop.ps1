[CmdletBinding()]
param(
    [ValidatePattern('^v[0-9]+(\.[0-9]+)?$')][string]$Version='v16',
    [ValidateLength(1,76)][string]$Features='四角稀疏 SOC-IPM 第四阶段自动抛光',
    [switch]$OpenLiveLink
)
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[Text.Encoding]::UTF8
$root='D:\Square\Squares'
$link=Join-Path ([Environment]::GetFolderPath('Desktop')) 'Squares 离线求解器.lnk'
$state=Join-Path $root 'app\solver.pid'
$log=Join-Path $root 'app\solver_live.log'
$stop=Join-Path $root 'STOP.txt'
$title="Squares 离线求解器 $Version"
function Check-Pair {
    if((Test-Path -LiteralPath $stop) -or -not (Test-Path -LiteralPath $state)){throw 'An existing guarded both solver is required; refusing launch'}
    $pair=@(Get-Content -LiteralPath $state -Encoding UTF8)
    if($pair.Count -lt 4 -or $pair[2] -ne 'both' -or $pair[3] -ne '22.05'){throw 'Expected a live both/22.05 pair; refusing launch'}
    foreach($i in @(0,1)) {
        $proc=Get-Process -Id ([int]$pair[$i]) -ErrorAction Stop
        if($proc.ProcessName -notin @('python','pythonw') -or $proc.HasExited){throw 'Stale process marker'}
    }
    return ($pair -join '|')
}
function Check-WorkerVersion {
    $rows=@(Get-Content -LiteralPath $log -Encoding UTF8 -Tail 5000)
    $boundary=-1;$ready=-1
    for($k=$rows.Count-1;$k -ge 0;$k--){
        if($ready -lt 0 -and $rows[$k] -match ('\b'+[regex]::Escape($Version)+'\b')){$ready=$k}
        if($rows[$k] -like '*==========*mode=both*target=22.05*'){ $boundary=$k;break }
    }
    if($ready -lt 0 -or $boundary -lt 0 -or $ready -le $boundary){throw 'No matching version banner after the latest launch; refusing smoke'}
    Write-Output ("Worker banner: "+$rows[$ready])
}
& (Join-Path $PSScriptRoot 'Build-Desktop.ps1') -Version $Version -Features $Features -CheckLive -Wpf
if (-not $OpenLiveLink) { Write-Output 'Dry check only, no launch'; return }
$pair0=Check-Pair
Check-WorkerVersion
$mutex=$null
if([Threading.Mutex]::TryOpenExisting('Local\SquaresOfflineSolverApp_v4',[ref]$mutex)){
    $mutex.Dispose()
    throw 'GUI already open. No duplicate link launch attempted.'
}
$previous=@(Get-Process -Name powershell -ErrorAction SilentlyContinue | ForEach-Object {$_.Id})
if((Check-Pair) -cne $pair0){throw 'Worker changed; not launching'}
Start-Process -FilePath $link -WindowStyle Hidden
$hit=$null
for($i=0;$i -lt 48;$i++) {
    Start-Sleep -Milliseconds 300
    $hit=Get-Process -Name powershell -ErrorAction SilentlyContinue | Where-Object { $_.Id -notin $previous -and $_.MainWindowTitle -ceq $title } | Select-Object -First 1
    if($hit){break}
}
if(-not $hit){throw 'New WPF window not confirmed; do not retry blindly'}
Start-Sleep -Milliseconds 800
if((Check-Pair) -cne $pair0){throw 'Worker PID pair changed during test'}
Write-Output "Live shortcut opened: $($hit.MainWindowTitle), GUI PID $($hit.Id), existing supervisor|solver|mode|target unchanged: $pair0"
try {
    Add-Type -AssemblyName UIAutomationClient
    Add-Type -AssemblyName UIAutomationTypes
    $ae=[Windows.Automation.AutomationElement]::FromHandle($hit.MainWindowHandle)
    $condition=[Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::AutomationIdProperty,'StatusText')
    $status=$ae.FindFirst([Windows.Automation.TreeScope]::Descendants,$condition)
    if($null -ne $status){Write-Output ("Live status: "+$status.Current.Name)}
} catch {
    Write-Warning 'Could not separately read status badge via UI Automation; window and worker were confirmed.'
}
