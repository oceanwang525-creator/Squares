[CmdletBinding()]
param(
    [ValidatePattern('^v[0-9]+(\.[0-9]+)?$')][string]$Version = 'v16',
    [ValidateLength(1,76)][string]$Features = '四角稀疏 SOC-IPM 第四阶段自动抛光',
    [switch]$CheckLive,
    [switch]$Wpf
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$root='D:\Square\Squares'
$prod=Join-Path $root 'app'
$desktop=[Environment]::GetFolderPath('Desktop')
$link=Join-Path $desktop 'Squares 离线求解器.lnk'
$target=Join-Path $root 'runtime\pythonw.exe'
$PSBom=[Text.UTF8Encoding]::new($true,$true)
$NoBom=[Text.UTF8Encoding]::new($false,$true)
if ($Features -notmatch '^[\p{L}\p{N} ()/.·+,_，、：-]+$') { throw 'Only plain feature labels are allowed' }
$files=@('SquaresApp.ps1','create_shortcut.ps1','launch_app.pyw')
$title="Squares 离线求解器 $Version"
$caption="$Version · $Features"
$desc="Squares 离线 GPU+CPU ($Version) · $Features"
$arguments='-I -B -X utf8 -u "d:\Square\Squares\app\launch_app.pyw" --start-both'
function Assert-One([string]$s,[string]$find,[string]$repl) {
    $count=([regex]::Matches($s,[regex]::Escape($find))).Count
    if($count -ne 1){throw "Expected exactly one match, got $count for $find"}
    return $s.Replace($find,$repl)
}
function Replace-One([string]$s,[string]$pattern,[string]$repl) {
    $matches0=[regex]::Matches($s,$pattern)
    if($matches0.Count -ne 1){throw "Expected one pattern: $pattern"}
    $m=$matches0[0]
    return $s.Substring(0,$m.Index)+$repl+$s.Substring($m.Index+$m.Length)
}
function MustContain([string]$s,[string]$find) {
    if(-not $s.Contains($find)){throw "Missing: $find"}
}
function Get-Utf8([string]$p){return [IO.File]::ReadAllText($p,$NoBom)}
if (-not $CheckLive) {
    $out=Join-Path $PSScriptRoot 'staged'
    $back=Join-Path $PSScriptRoot ('baseline-'+$Version)
    foreach ($dir in @($out,$back)){[void][IO.Directory]::CreateDirectory($dir)}
    foreach ($f in $files) {
        $from=Join-Path $prod $f
        $to=Join-Path $back $f
        if (-not (Test-Path -LiteralPath $to)) {[IO.File]::Copy($from,$to,$false)}
        if((Get-FileHash -LiteralPath $to).Hash -ne (Get-FileHash -LiteralPath $from).Hash){throw "Source has changed; do not overwrite: $f"}
    }
    if(Test-Path -LiteralPath $link) {
        $old=Join-Path $back 'desktop.lnk.bak'
        if(-not(Test-Path -LiteralPath $old)){[IO.File]::Copy($link,$old,$false)}
        if((Get-FileHash -LiteralPath $old).Hash -ne (Get-FileHash -LiteralPath $link).Hash){throw 'Desktop link changed; do not overwrite'}
    }
    $app=Get-Utf8 (Join-Path $back $files[0])
    $sc=Get-Utf8 (Join-Path $back $files[1])
    $py=Get-Utf8 (Join-Path $back $files[2])
    $app=Replace-One $app '(?m)Title="Squares 离线求解器 v[\d.]+"' ('Title="'+$title+'"')
    $app=Replace-One $app 'Text="v[\d.]+ · 100% 离线"' ('Text="'+$Version+' · 100% 离线"')
    $app=Replace-One $app 'Text="[^"\r\n]*SOC-IPM[^"\r\n]*"(?=\s+FontSize="12" Foreground="#8B949E" Margin="0,3,0,0")' ('Text="'+$caption+'"')
    $app=Replace-One $app '\[Squares 离线求解器 v[\d.]+ 已就绪 · [^\]\r\n]*\]' ('['+$title+' 已就绪 · '+$Features+']')
    $sc=Replace-One $sc '(?m)^\$sc\.Description[ \t]*=[^\r\n]*' ('$sc.Description      = '''+$desc+'''')
    $sc=Replace-One $sc '(?m)^\$sc\.Arguments[ \t]*=[^\r\n]*' ('$sc.Arguments        = '''+$arguments+'''')
    if(-not $app.Contains('param([switch]$StartBoth)')){
        $app="param([switch]`$StartBoth)`r`n"+$app
        $app=Assert-One $app 'function Start-Solver {' 'function Start-Solver([switch]$FromShortcut) {'
        $app=Assert-One $app '    Save-AppSettings $mode $tgtStr' '    if (-not $FromShortcut) { Save-AppSettings $mode $tgtStr }'
        $app=Assert-One $app '    Remove-Item $StopFile -ErrorAction SilentlyContinue' @'
    if ($FromShortcut) {
        if ((Test-Path -LiteralPath $StopFile) -or (Test-Path -LiteralPath $PidFile)) { return }
    } else {
        Remove-Item $StopFile -ErrorAction SilentlyContinue
    }
'@
        $app=Assert-One $app '$psi.Arguments = "`"$WorkerPy`" $mode $tgtStr"' '$psi.Arguments = "-I -B -X utf8 -u `"$WorkerPy`" $mode $tgtStr"'
        $app=Assert-One $app '# Initial render' @'
# Explicit desktop option only. Keep persisted manual mode and target untouched.
$skipAutoStart = (Test-Path -LiteralPath $PidFile) -or (Test-Path -LiteralPath $StopFile)
# Initial render
'@
        $app=Assert-One $app '$timer.Start()' @'
$timer.Start()
if ($StartBoth -and -not $skipAutoStart -and -not (Test-Path -LiteralPath $StopFile) -and -not (Test-Path -LiteralPath $PidFile)) {
    $ModeBoth.IsChecked = $true
    $TargetInput.Text = '22.05'
    Start-Solver -FromShortcut
}
'@
    }
    if(-not $py.Contains('--start-both')) {
        $py=Assert-One $py 'import subprocess' "import subprocess`nimport sys"
        $py=Assert-One $py "        '-File', str(PS1)," "        '-File', str(PS1),`n        *(['-StartBoth'] if sys.argv[1:] == ['--start-both'] else []),"
    }
    [IO.File]::WriteAllText((Join-Path $out $files[0]),($app -replace '\r?\n',"`r`n"),$PSBom)
    [IO.File]::WriteAllText((Join-Path $out $files[1]),($sc -replace '\r?\n',"`r`n"),$PSBom)
    [IO.File]::WriteAllText((Join-Path $out $files[2]),($py -replace '\r?\n',"`r`n"),$NoBom)
} else {$out=$prod}
foreach ($f in $files[0..1]) {
    $p=Join-Path $out $f
    if([BitConverter]::ToString(([IO.File]::ReadAllBytes($p))[0..2]) -ne 'EF-BB-BF'){throw "Missing BOM $f"}
    $tokens=$null; $errors=$null
    $ast=[System.Management.Automation.Language.Parser]::ParseFile($p,[ref]$tokens,[ref]$errors)
    if($errors.Count){throw ($errors | Out-String)}
    Write-Output "$f UTF-8 BOM / Parser: 0 errors"
    if($f -eq $files[0]) {
        $ts=@($tokens | Where-Object {$_.Kind -eq 'HereStringExpandable' -and $_.Value -like '<Window*'})
        if($ts.Count -ne 1){throw 'XAML here-string missing or ambiguous'}
        $xml=[xml]$ts[0].Value
        if($xml.DocumentElement.LocalName -ne 'Window' -or $xml.DocumentElement.Title -cne $title){throw 'XAML title mismatch'}
        MustContain $xml.OuterXml $caption
        MustContain $xml.OuterXml "$Version · 100% 离线"
        Write-Output "[xml] XAML: 0 errors; $title; $caption"
        if($Wpf) {
            if([Threading.Thread]::CurrentThread.ApartmentState -ne 'STA'){throw 'Use Windows PowerShell -STA'}
            Add-Type -AssemblyName PresentationFramework
            $reader=[Xml.XmlNodeReader]::new($xml)
            try{$win=[Windows.Markup.XamlReader]::Load($reader)}finally{$reader.Close()}
            try {
                foreach($ctrl in @('ModeBoth','ModeCpu','ModeGpu','TargetInput','BtnStart','BtnStop','StatusText','LogBox')){
                    if($null -eq $win.FindName($ctrl)){throw "Missing WPF control $ctrl"}
                }
                if($win.Title -cne $title -or -not $win.FindName('ModeBoth').IsChecked){throw 'WPF binding failed'}
                Write-Output 'WPF: unshown XamlReader load + 8 controls OK'
            } finally { $win.Close() }
        }
    }
}
$app=Get-Utf8 (Join-Path $out $files[0]); $sc=Get-Utf8 (Join-Path $out $files[1]); $py=Get-Utf8 (Join-Path $out $files[2])
$runner=Get-Utf8 (Join-Path $prod 'worker_runner.py')
foreach($f in @('param([switch]$StartBoth)','Start-Solver -FromShortcut','if ($StartBoth -and -not $skipAutoStart','if ($FromShortcut)','worker_runner.py','-I -B -X utf8 -u','if (-not $FromShortcut) { Save-AppSettings')){MustContain $app $f}
foreach($f in @($desc,$arguments,$target.ToLowerInvariant().Replace('\square\squares\','\Square\Squares\'),"Squares 离线求解器.lnk")){MustContain $sc $f}
foreach($f in @('SquaresApp.ps1','--start-both','-StartBoth','-STA','powershell.exe')){MustContain $py $f}
foreach($f in @('runner.lock','msvcrt.LK_NBLCK',"'run.py'","'SQUARES_TARGET'","'-I', '-B', '-X', 'utf8', '-u'")){MustContain $runner $f}
if($CheckLive) {
    $lnk=(New-Object -ComObject WScript.Shell).CreateShortcut($link)
    if((-not(Test-Path -LiteralPath $link)) -or $lnk.TargetPath -ine $target -or $lnk.Arguments -cne $arguments -or $lnk.Description -cne $desc -or $lnk.WorkingDirectory -ine $root){throw 'Live shortcut differs from intended release'}
    Write-Output "Desktop: live target, arguments, working directory and description verified"
}
Write-Output "Verified under $out"