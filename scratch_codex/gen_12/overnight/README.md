# Gen 12 offline macro search

Run in the **isolated** repository worktree with the supplied Windows runtime.
No Python installation, network call, production stop/restart, or GPU is needed.

* Two-case bounded test: `& .\scratch_codex\gen_12\overnight\launch.ps1 -Smoke`
* New 8–12 hour campaign: `& .\scratch_codex\gen_12\overnight\launch.ps1 -Hours 10`
* Interrupted campaign: same command with `-Resume`. Uses the existing deadline, not 10 extra hours. Do not resume an expired campaign.
* Stop only this runner: create `scratch_codex/gen_12/overnight/STOP_CODEX.txt`. The shared worktree-root `STOP_CODEX.txt` also stops it. The runner never removes these markers or touches production STOP.txt.
* Health from PowerShell:

```powershell
$d = '.\scratch_codex\gen_12\overnight\state'
$c = Get-Content -LiteralPath "$d\checkpoint.json" -Raw | ConvertFrom-Json
$c | Format-List status,pid,cpu,generation,cursor,groups,n,mode,score,elapsed_seconds,deadline
Get-Content -LiteralPath "$d\events.jsonl" -Tail 3
Get-Process -Id $c.pid | Select-Object Id,PriorityClass,ProcessorAffinity,CPU
```

The printed PID is not proof of startup. Require a matching fresh checkpoint and
a ready event; the shell checking a PID must be able to see the user's processes.
Every checkpoint is replaced atomically. Times are Unix seconds. Checkpoints
bracket trials, so two solver budgets (~45 s), LP construction and certification
can elapse before a trial completes. The timeout thread only exits this process;
a kill while inside a native call can leave a stale running checkpoint. The OS
releases the file lock even on abrupt process exit. Logs append across starts;
the latest start event marks a new session. Smoke data is isolated under smoke/.

One logical CPU at below-normal priority, BLAS/OpenMP=1, explicit HiGHS=1
before the first real LP, CUDA disabled. Each pass rotates high-gap and protected
topology groups through joint x/y collapse, window repacking, cross-order
blueprints, dual cuts, paired faults and indexed old defects. Where staged
operators or input files are unavailable, the CPU cut/fault fallback runs.
Different generations rotate source variants, pressure and neighbourhood.
Restoration uses a fixed-box nonlinear relaxation, staged infeasible SQP when
available, ALM recovery for residual overlaps and a capped sparse SOC finish.
No direct incumbent-only polishing job is scheduled.

**Evidence boundaries.** The baseline is a SHA-checked existing two-mode book.
A negative size deficit alone is not a result. Local state/wins/ contains only
candidate groups checked strictly shorter by the raw, solo transport and whole
500,500-row pandas transport tests, with sibling JSON proofs. A full-book
official test, merge and publication remain separate coordinator steps.
Local state/near/ contains at most three SAT-screened high-D4 exploratory
parents per board; these NPZs are not certified, do not count as score gains
and can be checked independently via the separate pool intake. The runner
does not modify the protected archive or any production code.
