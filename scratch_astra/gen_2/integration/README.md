v14 foreground corner SOC integration
====================================
Source: scratch_astra/gen_2/kkt/soc.py on optimized-22.065090033194635.csv.
This release is a new explicit solver mode; old GPU v13.3 remains untouched.
Do NOT describe this as an upgrade to live GPU kernels. Frozen A/B evidence
for scheduling and GPU changes is independent of this CPU solver.

Run using only runtime\python.exe -I -B -X utf8 -u, with OPENBLAS_NUM_THREADS
and OMP_NUM_THREADS=1. Nothing here requires network or installation.

    run.py soc 341 449 --steps 12               dry-run, 1..32 n, 1..48 steps
    run.py soc 341 449 --steps 12 --publish     private atomic eligible queue

This mode calls run.verified, uses run.lock, stops on PID or STOP markers, and
does not start a background task. Each accepted layout must pass official raw,
standalone pandas and full replacement pandas judges, all >1e-9 shorter in
side than the corresponding incumbent, with no unrelated pandas block change.
The old async drain threshold (5e-7) would have missed n449's 9.849e-8.
Tight restrictions remain confined to this path so no pending-merges logic,
learning state, GPU scheduler, or global acceptance thresholds are modified.

Production-safe installation and rollback (coordinator only)
------------------------------------------------------------
- Confirm no live PID, no other process owns run.lock, and no edit since
  manifest.json old_run. Confirm target .public-merge-inputs/corner_soc.py
  does NOT already exist. Preserve all original source and score file bytes.
- Check all staged SHA-256 digests. New module target: .public-merge-inputs;
  new run.py target: project root. Publish the module first, then replace run.py
  using a new unique sibling temp file and atomic rename. Retain run.py.orig.
- If tests fail, restore run.py.orig only while live run.py matches staged hash;
  remove the newly added module only while its digest matches staged digest.
  Never remove or overwrite other solver files, caches or user edits.
- For an official merge, snapshot the prior CSV+JSON and record SHA first.
  Existing merge_cycle.py scans from a historical seed; a rounded filename
  alone is not evidence of preserved groups. Confirm run.py test markers AND
  independent audit_transition.py OLD_OPTIMIZED_FILENAME --before-sha HASH
  --fresh (fresh rejudges only the changed groups, both variants). No claim of
  delivered score until both checks pass. Same-name pre-image mutation fails
  closed when --before-sha was supplied. The audit never merges or launches GPU.
- Candidate rollout is optional and separate from worker resumption; the
  foreground path is isolated to prevent GPU starvation, B/A contamination,
  and unintended substitution of temperature-limited production behavior.

Reproducibility
---------------
- build.py refuses a changed base, writes only this directory. Re-run only
  before applying v14. test_v14.py validates simulated CLI and emission in
  scratch. It rechecks 341/449 from the pre-publication baseline. On 2026-12-17
  both matched the trial CSVs byte-for-byte and gave normalized score gains
  3.42884344436836156e-7 and 4.64803925073444685e-9, respectively. This is a
  historical replay, not an assertion of further gain on newer baselines.
- The correction LP recomputes active contacts, the signed Hessian filters
  poor predictors, and the exact SAT checks reject invalid steps. The LP is
  not a new global proof, a GPU speedup or an eigenvector buckling algorithm.
