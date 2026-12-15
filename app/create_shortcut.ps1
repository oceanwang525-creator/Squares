$desktop = [Environment]::GetFolderPath('Desktop')
$lnkPath = Join-Path $desktop 'Squares 离线求解器.lnk'
$shell   = New-Object -ComObject WScript.Shell
$sc      = $shell.CreateShortcut($lnkPath)
$sc.TargetPath       = 'd:\Square\Squares\runtime\pythonw.exe'
$sc.Arguments        = '"d:\Square\Squares\app\launch_app.pyw"'
$sc.WorkingDirectory = 'd:\Square\Squares'
$sc.IconLocation     = 'd:\Square\Squares\app\squares_app.ico,0'
$sc.Description      = 'Squares in Squares 离线 GPU+CPU 自学习求解器 (v7.2)'
$sc.Save()
Write-Output ("Created shortcut: " + $lnkPath)
Get-Item $lnkPath | Select-Object FullName, Length, LastWriteTime
