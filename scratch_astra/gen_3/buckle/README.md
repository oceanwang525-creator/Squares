# Tangent-projected buckling pilot

Offline standalone scratch experiment; no GPU, no archive/queue changes.
From D:\Square\Squares run:
    .\runtime\python.exe -I -B -X utf8 -u scratch_astra\gen_3\buckle\buckle.py
    .\runtime\python.exe -I -B -X utf8 -u scratch_astra\gen_3\buckle\advance.py

Frozen post-stop optimized-22.065090033194635.csv. The named 5 cases are a diagnostic subset, not a fully held-out benchmark. Budget = 5 CPU seconds per optimization arm (soft cap checked between whole steps), excludes reading and exact CSV validation. Measured CPU reported separately.

Take dual multipliers from bounded first-order LP at radius 2e-4. Drop noisy multipliers below 2e-7. Build exact sparse H = -sum(lambda d2g); select the projected softest mode with fixed box (origin & length), fixed inactive degrees, and pivoted QR on rows of the active contact Jacobian. Loaded-only negative curvature is misleading: the unloaded near-tight corners frequently block BOTH signs. Compare with an augmented projection that includes g<2e-7 even at zero load. Report infinity norm Jv and projected eigen residual. H comes from an approximate bounded LP, not a proof of KKT stationarity; the augmented tangent subspace is only a conservative heuristic. Two signs, new active axes on every all-variable restoration step, followed by the same adaptive SOC as control. Permit soft initial overlap, but count only after geometric checks and raw and standalone pandas judges; the coordinator owns the full transport gate.

Observed frozen baseline side improvements (not normalized score):
n     loose min   tight min  eigen+SOC (CPU s)      pure SOC (CPU s)
341   -.46768     -4.24e-5    4.508e-7   (5.83)     2.487e-6   (6.28)
449   -.17974     -.001933    9.925e-8   (5.20)     9.849e-8   (3.58)
401   -.15347     -1.93e-9    2.101e-10  (2.20)     2.513e-10  (3.58)
530   -.31416     -8.88e-6    2.645e-8   (5.38)     2.655e-8   (5.06)
491   -.18072     -1.68e-12   no gain    (2.75)     no gain    (1.16)

The eigen arm at 449 gains <1e-9 over prior merged solution. Additional threshold/radius continuation on the best 449/530 seeds yields no further >1e-9 outcome. No case supports deploying the eigensolve in place of inexpensive SOC. Optimization traces: <n>_<arm>.json. Reproduction depends on CPU speed near the budget boundaries. Consider first measuring one-sided feasibility or screening for non-negligible negative curvature after SOC instead of paying for a dense QR before it.

