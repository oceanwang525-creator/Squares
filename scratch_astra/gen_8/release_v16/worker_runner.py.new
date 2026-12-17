"""Offline solver process supervisor for Squares Desktop App.
Runs `run.py <mode>` with CREATE_NO_WINDOW, tees UTF-8 output live to `app/solver_live.log`,
records `app/solver.pid`, and guarantees clean child cleanup.
"""
import msvcrt
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
PID_FILE = APP_DIR / 'solver.pid'
LOG_FILE = APP_DIR / 'solver_live.log'
STOP_FILE = ROOT / 'STOP.txt'


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'both'
    target = sys.argv[2] if len(sys.argv) > 2 else '22.05'

    # Single-instance guard: a duplicate launch must exit WITHOUT touching PID/STOP files or killing
    # the running instance's CPU workers (bug seen 2026-12-15 02:16: duplicate deleted solver.pid).
    guard_fp = (APP_DIR / 'runner.lock').open('a+b')
    try:
        guard_fp.seek(0)
        msvcrt.locking(guard_fp.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        print('Solver supervisor already running; duplicate launch ignored.', flush=True)
        return

    STOP_FILE.unlink(missing_ok=True)
    PID_FILE.write_text(str(os.getpid()), encoding='utf8')

    env = os.environ.copy()
    env['OPENBLAS_NUM_THREADS'] = '1'
    env['OMP_NUM_THREADS'] = '1'
    env['PYTHONUNBUFFERED'] = '1'
    env['SQUARES_TARGET'] = target

    cmd = [
        str(ROOT / 'runtime' / 'python.exe'),
        '-I', '-B', '-X', 'utf8', '-u',
        str(ROOT / 'run.py'),
        mode,
    ]

    with LOG_FILE.open('a', encoding='utf8', errors='replace') as lf:
        ts = time.strftime('%Y-%m-%d %H:%M:%S')
        lf.write(f'\n========== [{ts}] 启动离线求解器 (mode={mode}, target={target}) ==========\n')
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf8',
            errors='replace',
            bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        PID_FILE.write_text(f'{os.getpid()}\n{proc.pid}\n{mode}\n{target}\n', encoding='utf8')
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
            rc = proc.wait()
        finally:
            # Clean up any lingering node.exe cpu.cjs worker started by run.py so CPU is 100% free immediately
            try:
                subprocess.run(
                    [
                        'powershell.exe', '-NoProfile', '-Command',
                        f"Get-CimInstance Win32_Process -Filter \"Name='node.exe' AND ParentProcessId={proc.pid}\" | "
                        "Where-Object { $_.CommandLine -like '*D:\\Square\\Squares\\.public-merge-inputs\\cpu.cjs*' } | "
                        "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }",
                    ],
                    creationflags=subprocess.CREATE_NO_WINDOW,
                    timeout=5,
                )
            except Exception:
                pass
            STOP_FILE.unlink(missing_ok=True)
            ts2 = time.strftime('%Y-%m-%d %H:%M:%S')
            lf.write(f'========== [{ts2}] 求解器已安全停止 (exit={proc.returncode}) · 显卡与 CPU 已释放 ==========\n')
            lf.flush()
            try:
                if PID_FILE.exists() and PID_FILE.read_text(encoding='utf8').split()[0] == str(os.getpid()):
                    PID_FILE.unlink(missing_ok=True)
            except Exception:
                pass


if __name__ == '__main__':
    main()
