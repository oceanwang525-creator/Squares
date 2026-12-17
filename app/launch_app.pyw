"""Zero-console launcher for Squares Offline Solver Desktop App."""
import subprocess
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
PS1 = APP_DIR / 'SquaresApp.ps1'

subprocess.Popen(
    [
        'powershell.exe',
        '-NoProfile',
        '-ExecutionPolicy', 'Bypass',
        '-STA',
        '-WindowStyle', 'Hidden',
        '-File', str(PS1),
        *(['-StartBoth'] if sys.argv[1:] == ['--start-both'] else []),
    ],
    cwd=str(APP_DIR.parent),
    creationflags=subprocess.CREATE_NO_WINDOW,
)
