# Gen 1 red-team reproduction gate

Only read-only evaluation. It never writes production, publishes a candidate, runs a GPU, or merges.

Run with the pinned interpreter:
    D:\Square\Squares\runtime\python.exe -I -B -X utf8 -u D:\Square\Squares\scratch_astra\gen_1\redteam\ab_gate.py baseline
    D:\Square\Squares\runtime\python.exe -I -B -X utf8 -u D:\Square\Squares\scratch_astra\gen_1\redteam\ab_gate.py controls
    D:\Square\Squares\runtime\python.exe -I -B -X utf8 -u D:\Square\Squares\scratch_astra\gen_1\redteam\ab_gate.py ab <A.json> <B.json>

The 30-group cohort and 10 reporting holdouts are pinned by manifest SHA-256. The holdouts must be kept out of per-method parameter tuning. Do not call them historically unseen (earlier X-rays and tests could already have touched them).
Report A/B jointly only if the same (n, seed) matrix covers all 30 groups. Flags for a candidate are only provisional until exact raw, standalone Pandas, and full-file replacement Pandas all meet the frozen >1e-9 side margin in both modes. All other groups' transported text must be unchanged. Projected totals are experimental selections, not publication.

Example run JSON fields:
    {
      "baseline_manifest_sha256": "15d11298ac692e500cc6500a648feb64609d712f106d9f623a1582dd44f2aa01",
      "treatment": "A: incumbent method",
      "engine_fingerprint": "<code hash and precise parameters>",
      "environment_fingerprint": "<device + runtime + BLAS + driver>",
      "budget_fingerprint": "<preset stopping, times, trial counts, precision and seed policy>",
      "attempts": [
         {"n": 499, "seed": 2205, "cpu_s": 1.1, "gpu_s": 0, "state": "no_candidate"}
      ]
    }
Include all 30 groups; use matched seeds. One entry per (n, seed), state one of no_candidate / failed / timed_out / produced. Produced entries require a scratch-relative candidate path containing exactly one group's canonical CSV. Charge elapsed resources for unsuccessful attempts as well as successes. Report process CPU seconds, GPU event elapsed seconds separately from end-to-end wall time and startup. If reporting CPU-only comparisons, keep gpu_s=0. Provide optional resource_log path per attempt, plus launch/cancel/drop counts if available.
 
Launch counts, lanes, opening bin counts and theoretical block-to-SM ratios are design diagnostics, not measured active occupancy. Any hardware performance claim needs comparable device and measured counters under isolated/equivalent load. The gate verifies candidate geometry and score, not self-reported telemetry. A design improvement, fewer overlapping pieces, or raw solver objective alone cannot qualify for merge; without real dual wins or independently demonstrated gain-per-GPU-second improvement, retain as a scratch pilot.

