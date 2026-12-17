"""Synchronous GPU dispatch governor for the offline solver (one GPU process).

Reads board-wide WDDM memory (MiB), not per-process accounting. Only allows
a launch with fresh valid telemetry. Does not interrupt a running CUDA kernel.
"""
import math
import subprocess
import time
from pathlib import Path


class GuardStop(SystemExit):
    """Unwind the solver through its existing finally blocks; do not retry GPU."""


class ThermalGuard:
    def __init__(self, *, read=None, clock=time.monotonic, sleep=time.sleep, stopping=None):
        self._clock = clock
        self._sleep = sleep
        self._read = read or self._smi
        self._stopping = stopping or (Path(__file__).resolve().parents[1] / 'STOP.txt').exists
        self._next = float('-inf')
        self._used = 0.0
        self._pending = 0.
        self._tripped = False

    @staticmethod
    def _smi():
        b = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=temperature.gpu,memory.used',
             '--format=csv,noheader,nounits', '-i', '0'],
            timeout=2.0, creationflags=subprocess.CREATE_NO_WINDOW)
        t, used = b.decode('ascii').strip().split(',')
        return float(t), float(used)

    def _stop(self, reason, code=2):
        self._tripped = True
        print('[GPU guard] STOP: ' + reason, flush=True)
        raise GuardStop(code)

    def check(self, nbytes=0):
        if self._tripped:
            raise GuardStop(2)
        request = math.ceil(max(0, nbytes) / 65536.) / 16.
        now = self._clock()
        if now < self._next and self._used + self._pending + request < 7800:
            self._pending += request
            return
        for attempt in range(121):
            if self._stopping():
                self._stop('requested by user', 0)
            try:
                temp, used = self._read()
                if not (math.isfinite(temp) and math.isfinite(used)
                        and 0 < temp < 150 and used >= 0):
                    raise ValueError('invalid telemetry values')
            except Exception as exc:
                self._stop('no valid GPU telemetry: ' + str(exc))
            if temp >= 72.0 or used >= 8192.0:
                self._stop(f'hard guard {temp:.1f} C, {used:.0f} MiB')
            ready = temp < (69.0 if attempt == 0 else 65.0)
            ready = ready and used + request < (7800 if attempt == 0 else 7500)
            if ready:
                self._used, self._pending = used, request
                self._next = self._clock() + (0.25 if temp >= 64 or used > 7000 else 1.0)
                return
            if attempt == 0:
                print(f'[GPU guard] cooling {temp:.1f} C, {used:.0f} MiB, '
                      f'next allocation {request:.1f} MiB', flush=True)
            self._sleep(0.5)
        self._stop('no safe capacity after cooldown')


gpu_guard = ThermalGuard()
