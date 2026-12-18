"""One isolated, time-limited Windows solver session. Never retry a GPU stop."""
import argparse
import contextlib
import datetime
from decimal import Decimal
import hashlib
import json
import math
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

APP = Path(__file__).resolve().parent
ROOT = APP.parent
LOG = APP / "solver_live.log"
PID = APP / "solver.pid"
STATUS = APP / "v23_overnight.json"
STOP = ROOT / "STOP.txt"
ALT_STOP = ROOT / "STOP_CODEX.txt"
TARGET = "22.00"


def timestamp(t=None):
    return datetime.datetime.fromtimestamp(t if t is not None else time.time()).astimezone().isoformat(timespec="seconds")


def update(state, **fields):
    state.update(fields, updated=timestamp())
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf8")
    for attempt in range(5):
        try:
            os.replace(tmp, STATUS)
            return
        except PermissionError:  # A Windows reader may briefly deny replacement.
            if attempt == 4:
                raise
            time.sleep(0.1)


def book(path):
    meta = json.loads(path.with_suffix(".json").read_bytes())
    scores = [Decimal(v) for v in meta["scores"]]
    if len(scores) != 2 or not all(s.is_finite() for s in scores) or meta["valid"] != [1000, 1000]:
        raise ValueError(f"Invalid dual certification: {path.name}")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != meta["sha256"]:
        raise ValueError(f"SHA256 mismatch: {path.name}")
    return dict(file=path.name, scores=list(map(str, scores)), worse=str(max(scores)), sha256=sha, valid=meta["valid"])


def request_stop(marker):
    try:
        with STOP.open("xb") as f:
            f.write(marker)
        return True
    except FileExistsError:
        return False


def monitor(proc, state, deadline):
    marker = f"v23 deadline {os.getpid()} {time.time_ns()}".encode()
    timed = False
    heartbeat = 0
    while proc.poll() is None:
        if not timed and time.monotonic() >= deadline and not ALT_STOP.exists():
            timed = request_stop(marker)
        stopping = timed or STOP.exists() or ALT_STOP.exists()
        phase = "stopping" if stopping else "running"
        if state["status"] != phase or time.monotonic() >= heartbeat:
            update(state, status=phase, log_updated=timestamp(LOG.stat().st_mtime))
            heartbeat = time.monotonic() + 30
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
    state["solver_exit"] = proc.returncode
    if timed and STOP.exists() and STOP.read_bytes() == marker:
        STOP.unlink()
    if proc.returncode:
        raise RuntimeError(f"Solver exit {proc.returncode}. Check {LOG} for the GPU guard or error.")
    if STOP.exists() or ALT_STOP.exists():
        return "manual_stop"
    return "deadline" if timed else "target"


def finish(run, state, reason):
    # Only after the child has exited. Protect certification against direct CLI starts.
    with (ROOT / "run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        update(state, status="verifying", reason=reason)
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        if reason == "deadline" and any((ROOT / ".pending_cert_queue").glob("pending_*.npz")):
            sys.path.insert(0, str(APP))
            import hyper_desktop_engine as engine
            from cert_publish import CertifiedBookManager
            state["pending_wins"] = engine._drain_pending_cert_queue(
                CertifiedBookManager(), TARGET, gen_tag="v23_final")
        if STOP.exists() or ALT_STOP.exists():
            return "manual_stop"
        path = run.best()
        final = book(path)
        run.verified(path)
        state["final"] = final
        state["gain"] = str(Decimal(state["baseline"]["worse"]) - Decimal(final["worse"]))
        if "segment_baseline" in state:
            state["segment_gain"] = str(Decimal(state["segment_baseline"]["worse"]) - Decimal(final["worse"]))
        if Decimal(state["gain"]) < 0 or (reason == "target" and Decimal(final["worse"]) > Decimal(TARGET)):
            raise RuntimeError("Unexpected early exit or baseline regression")
        state["pending_files"] = len(list((ROOT / ".pending_cert_queue").glob("pending_*.npz")))
        return "completed"


def resume_window(status, current, now):
    """Retain the original clock and gain attribution across a controlled upgrade."""
    if status.get('status') != 'manual_stop' or status.get('solver_exit') != 0:
        raise ValueError('Only a clean stop can resume')
    deadline = datetime.datetime.fromisoformat(status['deadline'])
    if deadline.tzinfo is None or deadline.timestamp() <= now:
        raise ValueError('Overnight session expired')
    original = status['baseline']
    if Decimal(current['worse']) > Decimal(original['worse']):
        raise ValueError('Baseline regression')
    return deadline.timestamp() - now, dict(
        baseline=original, segment_baseline=current, started=status['started'],
        deadline=status['deadline'], hours=status['hours'], resumed=timestamp(now))


def session(hours, log, prior=None):
    state = dict(status="starting", supervisor_pid=os.getpid(), hours=hours, target=TARGET, started=timestamp())
    proc = None
    try:
        if not prior:
            update(state)
        if STOP.exists() or ALT_STOP.exists():
            update(state, status="manual_stop", ended=timestamp())
            return 0
        os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                          SQUARES_V23_REQUIRED="1", SQUARES_TARGET=TARGET)
        sys.path.insert(0, str(ROOT))
        import run
        baseline = book(run.best())
        now = time.time()
        if prior:
            duration, fields = resume_window(prior, baseline, now)
        else:
            duration = hours * 3600
            fields = dict(baseline=baseline, deadline=timestamp(now + duration))
        deadline = time.monotonic() + duration
        update(state, **fields)
        print(f"\n========== [{timestamp()}] 启动离线求解器 v23.2 both {duration/3600:.3f}h {baseline['file']} ==========", flush=True)
        proc = subprocess.Popen(
            [str(ROOT / "runtime/python.exe"), "-I", "-B", "-X", "utf8", "-u", str(ROOT / "run.py"), "both"],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW)
        state["solver_pid"] = proc.pid
        PID.write_text(f"{os.getpid()}\n{proc.pid}\nboth\n{TARGET}\n", encoding="utf8")
        reason = monitor(proc, state, deadline)
        outcome = "manual_stop" if reason == "manual_stop" else finish(run, state, reason)
        update(state, status=outcome, ended=timestamp())
        print(f"[v23] {json.dumps(state)}", flush=True)
        return 0
    except BaseException as exc:
        traceback.print_exc()
        if proc is not None and proc.poll() is None:
            request_stop(b"v23 supervisor failure")
            proc.wait()
        update(state, status="failed", ended=timestamp(), error=repr(exc))
        return 1
    finally:
        if PID.exists() and PID.read_text(encoding="utf8").startswith(f"{os.getpid()}\n"):
            PID.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=8)
    parser.add_argument("--resume-night", action="store_true")
    args = parser.parse_args()
    hours = args.hours
    if not math.isfinite(hours) or hours <= 0:
        parser.error("--hours must be finite and positive")
    with (APP / "runner.lock").open("a+b") as guard:
        guard.seek(0)
        msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
        prior = None
        if args.resume_night:
            prior = json.loads(STATUS.read_bytes())
            if STOP.exists() or ALT_STOP.exists():
                parser.error("stop marker active")
            resume_window(prior, prior["baseline"], time.time())
        with LOG.open("a", encoding="utf8", errors="replace") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                return session(hours, log, prior)


if __name__ == "__main__":
    sys.exit(main())
