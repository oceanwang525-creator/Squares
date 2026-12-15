@echo off
setlocal
cd /d "%~dp0"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
"runtime\python.exe" -I -B -X utf8 -u run.py merge
set "RC=%errorlevel%"
if not "%RC%"=="0" echo Error %RC%. See output above.
if not "%~1"=="--batch" pause
exit /b %RC%
