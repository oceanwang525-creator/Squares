$repoRoot = Split-Path -Parent $PSScriptRoot
$desktop  = [Environment]::GetFolderPath('Desktop')
$lnkPath  = Join-Path $desktop 'Squares 离线求解器.lnk'
$shell    = New-Object -ComObject WScript.Shell
$sc       = $shell.CreateShortcut($lnkPath)
$sc.TargetPath       = Join-Path $repoRoot 'runtime\pythonw.exe'
$sc.Arguments        = '-I -B -X utf8 -u "' + (Join-Path $repoRoot 'app\launch_app.pyw') + '" --start-both'
$sc.WorkingDirectory = $repoRoot
$sc.IconLocation     = (Join-Path $repoRoot 'app\squares_app.ico') + ',0'
$sc.Description      = 'Squares 离线 GPU+CPU (v20) · RTX 5090 FP64 四角 ALM-LBFGS + ECMC + 分畴斜晶格接缝 + Fast Exact SOC'
$sc.Save()
Write-Output ("Created shortcut: " + $lnkPath)
Get-Item $lnkPath | Select-Object FullName, Length, LastWriteTime
