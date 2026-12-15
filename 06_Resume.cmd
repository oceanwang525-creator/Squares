@echo off
cd /d "%~dp0"
if exist STOP.txt ren STOP.txt STOP-%RANDOM%.txt
