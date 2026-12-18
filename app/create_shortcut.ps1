$repoRoot = Split-Path -Parent $PSScriptRoot
$desktop  = [Environment]::GetFolderPath('Desktop')
$lnkPath  = Join-Path $desktop 'Squares 离线求解器.lnk'
$shell    = New-Object -ComObject WScript.Shell
$sc       = $shell.CreateShortcut($lnkPath)
$sc.TargetPath       = Join-Path $repoRoot 'runtime\pythonw.exe'
$sc.Arguments        = '-I -B -X utf8 -u "' + (Join-Path $repoRoot 'app\launch_app.pyw') + '" --start-both'
$sc.WorkingDirectory = $repoRoot
$sc.IconLocation     = (Join-Path $repoRoot 'app\squares_app.ico') + ',0'
$sc.Description      = 'Squares 离线求解器 v23.2 · RTX 5090 + CPU · 周期拼接、接缝搜索、FamilyForge 和双认证'
$sc.Save()
Write-Output ("Created shortcut: " + $lnkPath)
Get-Item $lnkPath | Select-Object FullName, Length, LastWriteTime
