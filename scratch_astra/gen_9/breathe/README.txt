Gen9 breathing ablation (experimental; no production edits)
==========================================================
Reference = optimized-22.065063716391922.csv. No negative recovered
deficit in either arm on this batch. Do NOT publish proxy records.
- gpu.jsonl: per n/stage-seed batch, with tags actually sampled.
- <tag>-<n>[-old].npz: finalist registers, q in radians, centered;
  old = 90k legacy-style SA and two anisotropic pulses as paired control.
- arms.csv, arm-summary.json: one source per row vs both controls; deficit
  is post-varL, isotropically de-overlapped extent minus incumbent extent.
  This metric is a conservative proxy, not the official judge.
- post.jsonl: four distinct n macro finalists, ALM / exact Hessian / SOC.
  SOC allowed 4 seconds each; see trace.expired for budget-limited calls.
- Runtime flags for all scripts: runtime\python.exe -I -B -X utf8 -u
  under D:\Square\Squares. Set mode dry for CPU-only input mock checks.
  Never run mode gpu without explicit GPU handoff and clean PID/STOP checks.
  Use fresh tags so archives and per-source comparisons are not overwritten.

Main jobs: saw cross rook chain7 dk motif chain enum rect
Targets: 499 804 341 303 602 449 636 401 989 981 641 758 877 654
Supplement: enum/zip341.npz enum/zip461.npz enum/zip303.npz
Targets: 341 461 303
The seed directories are active scratch workspaces. Use exact INPUT tags
in gpu.jsonl rather than assuming future glob expansion will be identical.
Each of 186 source slots received 8 chains in each arm, 2 fp64 finalists
per arm per input. Non-incumbent four rows per saw archive are intentional.
Phase A verified seam-only through hard sprob=1 and float32 core equality.
Phase B uses a soft seam preference; no hard freeze; target is T-.002.
32 Metropolis BHPT sweeps; exchanges only within same target and seed.
Two-stage FP64 (2500/8000) records whichever restored extent is shorter.
Matched seed slots, schedule-width strata and initial RNG; NOT equal cost.
The 90k control uses original-style two-pulse schedule without no-SA clone.
Arm wins on proxy do not support a claim of improved official score rate.
No coordinator intervention, merges, production code, scheduled checks or
daemon actions should be triggered by these scripts.

