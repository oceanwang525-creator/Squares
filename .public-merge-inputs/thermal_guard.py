"""Synchronous GPU dispatch governor for the offline solver (one GPU process).

Reads board-wide WDDM memory (MiB), not per-process accounting. Only allows
a launch with fresh valid telemetry. Does not interrupt a running CUDA kernel.
"""
import ctypes
import math
import subprocess
import time
from pathlib import Path


class GuardStop(SystemExit):
    """Unwind the solver through its existing finally blocks; do not retry GPU."""


class _NvmlReader:
    """Same telemetry as `nvidia-smi --query-gpu=temperature.gpu,memory.used -i 0`, read in-process
    through the driver's nvml.dll (~0.05 ms instead of a ~40-60 ms subprocess per check).

    memory.used comes from nvmlDeviceGetMemoryInfo_v2 (what nvidia-smi reports); if the driver lacks
    v2, the v1 figure is used, which also counts reserved memory and is therefore never lower.
    NVML reports whole degrees rounded to nearest, so every `temp >= X` / `temp < X` test at an
    integer threshold is at least as strict as with nvidia-smi's fractional reading.
    """

    class _MemV1(ctypes.Structure):
        _fields_ = [('total', ctypes.c_ulonglong), ('free', ctypes.c_ulonglong), ('used', ctypes.c_ulonglong)]

    class _MemV2(ctypes.Structure):
        _fields_ = [('version', ctypes.c_uint), ('total', ctypes.c_ulonglong), ('reserved', ctypes.c_ulonglong),
                    ('free', ctypes.c_ulonglong), ('used', ctypes.c_ulonglong)]

    def __init__(self, index=0):
        lib = ctypes.WinDLL('nvml.dll')
        if lib.nvmlInit_v2() != 0:
            raise OSError('nvmlInit_v2 failed')
        self._lib = lib
        self._dev = ctypes.c_void_p()
        if lib.nvmlDeviceGetHandleByIndex_v2(int(index), ctypes.byref(self._dev)) != 0:
            raise OSError('nvmlDeviceGetHandleByIndex_v2 failed')
        self._v2 = hasattr(lib, 'nvmlDeviceGetMemoryInfo_v2')

    def __call__(self):
        lib = self._lib
        temp = ctypes.c_uint()
        if lib.nvmlDeviceGetTemperature(self._dev, 0, ctypes.byref(temp)) != 0:  # NVML_TEMPERATURE_GPU
            raise OSError('nvmlDeviceGetTemperature failed')
        used = None
        if self._v2:
            m2 = self._MemV2()
            m2.version = ctypes.sizeof(self._MemV2) | (2 << 24)
            if lib.nvmlDeviceGetMemoryInfo_v2(self._dev, ctypes.byref(m2)) == 0:
                used = m2.used
        if used is None:
            m1 = self._MemV1()
            if lib.nvmlDeviceGetMemoryInfo(self._dev, ctypes.byref(m1)) != 0:
                raise OSError('nvmlDeviceGetMemoryInfo failed')
            used = m1.used
        return float(temp.value), used / 1048576.0


class ThermalGuard:
    def __init__(self, *, read=None, clock=time.monotonic, sleep=time.sleep, stopping=None):
        self._clock = clock
        self._sleep = sleep
        self._read = read or self._default_read
        self._nvml = None
        self._nvml_failed = False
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

    def _default_read(self):
        """NVML in-process when available; any NVML failure falls back to nvidia-smi for good."""
        if not self._nvml_failed:
            try:
                if self._nvml is None:
                    self._nvml = _NvmlReader(0)
                return self._nvml()
            except Exception:
                self._nvml_failed = True
                self._nvml = None
        return self._smi()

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
