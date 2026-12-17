# Free-angle hinge / H2

Offline: in project root run .\runtime\python.exe -I -B -X utf8 -u scratch_astra\gen_2\hinge\hinge.py
then the same command with dealias.py. The first command defaults to n=449,602,341,499,853;
the second requires the five matching batches.

Use **hinge_latin_{n}.npz and control_latin_{n}.npz** for B=192 and all 192 seeds,
with identical GPU random streams, per-index cooling, activation mask, and selection policy.
Keep all positions through FP64 or stratify; do not just keep the first K seeds when B=S.
Use seam_prob < .999 (e.g. .80) so the entire packing is mobile; no frozen crush step.
The centered x,y are in unit-square units; angle is in radians and equivalent modulo π/2.
NPZ keys: q [192,n,3], mask [192,n] (SA preference only), tags [192], Q [192,n] joint,
L scalar, inc [n,3], params [192,4] (mode, joint size, shear sign, amplitude level).
control retains every x/y and SA mask and resets only the initial orientation to the incumbent.
No static orientation constraints at any GPU stage for either arm. Thus this A/B assesses the
effect of retaining hinge-induced initial angle changes after warm-start, not the entire seeder.
Use original hinge_{n}.npz/control_{n}.npz only with independently scrambled GPU schedules:
each index b is tied to mode b mod 8 prior to reordering. The latin order guarantees EXACTLY
3 observations per (mode, opening) and 4 per (mode, temperature) and (mode, final-compression)
under the central B=192, S=192, opening=b%8 schedule. Within each 8 positions all modes occur.
Per chain there is one trial and no fake replication. Params define 8 x 3 x 2 x 4 distinct states.
These are overlapping seeds, not candidate solutions. Never publish without complete dual judging.

Geometry: retain Gen1 mkzip (12,20,28) AA slots and compliant neighborhood; shift positive
and negative grain shoulders in opposite crystalline tangent directions. Eight angle fields:
nearest/opposite capture, alternating zigzag, wedge with flattened tips, travelling fronts,
lane translation plus a flipping terminal, intermediate orientations, tri-state + dislocation,
and unclamping just a few critical teeth. Six full nonlinear Jacobi passes reevaluate all SAT
separators and angular derivatives including wall torque and give the hinge increased mobility.
No fixed-angle solve and no pinned core. For 960/960 preconditioned inputs the sum of squared
penetrations decreases, but this does not imply any change in the official score. Check.json
cross-checks every post-pass peak penetration with merge_contact_opt.contacts and wall corners.
Pre/post metrics columns: maximum overlap, sum of squared overlaps, maximum after 6 passes,
sum of squares after 6 passes, largest center displacement, largest absolute angular change
(unwrapped), count of angular changes >.05 rad (unwrapped). 

