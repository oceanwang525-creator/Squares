[CmdletBinding()]
param(
    [ValidateRange(8, 12)][int] $Hours = 10,
    [switch] $Resume,
    [switch] $Smoke
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\..')).Path
$exe = Join-Path $root 'runtime\python.exe'
$dir = if ($Smoke) { 'smoke' } else { 'state' }
$out = Join-Path $PSScriptRoot $dir
if ($Smoke -and $Resume) { throw 'Smoke is a separate two-case test.' }
foreach ($folder in @($root, $PSScriptRoot)) {
    if (Test-Path -LiteralPath (Join-Path $folder 'STOP_CODEX.txt')) {
        throw 'STOP_CODEX.txt present; no process started.'
    }
}
$checkpoint = Join-Path $out 'checkpoint.json'
if ($Resume -and !(Test-Path -LiteralPath $checkpoint)) { throw 'No checkpoint to resume.' }
[void][IO.Directory]::CreateDirectory($out)
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$argsList = @('-I', '-B', '-X', 'utf8', '-u', 'scratch_codex\gen_12\overnight\research.py', '--hours', "$Hours")
if ($Resume) { $argsList += '--resume' }
if ($Smoke) { $argsList += '--smoke' }
$runner = Start-Process -FilePath $exe -ArgumentList $argsList -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $out "$stamp.out.log") -RedirectStandardError (Join-Path $out "$stamp.err.log")
[PSCustomObject]@{Pid = $runner.Id; Checkpoint = $checkpoint; Logs = (Join-Path $out "$stamp.*.log")}
