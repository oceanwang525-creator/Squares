$desktop = [Environment]::GetFolderPath('Desktop')
$lnkPath = Join-Path $desktop 'Squares 离线求解器.lnk'
$shell   = New-Object -ComObject WScript.Shell
$sc      = $shell.CreateShortcut($lnkPath)
$sc.TargetPath       = 'd:\Square\Squares\runtime\pythonw.exe'
$sc.Arguments        = '-I -B -X utf8 -u "d:\Square\Squares\app\launch_app.pyw" --start-both'
$sc.WorkingDirectory = 'd:\Square\Squares'
$sc.IconLocation     = 'd:\Square\Squares\app\squares_app.ico,0'
$sc.Description      = 'Squares 离线 GPU+CPU (v17) · 对偶主拱重构与有界稀疏 SOC-IPM'
$sc.Save()
Write-Output ("Created shortcut: " + $lnkPath)
Get-Item $lnkPath | Select-Object FullName, Length, LastWriteTime
