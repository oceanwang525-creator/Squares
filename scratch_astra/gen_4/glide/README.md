# Gen4, load-directed lane-glide pilot
Packing: n=804 / n=853, using latest complete dual official archive at run time (see log/source).
Purpose: replace slack single-terminal flips with 2–4 nonoverlapping active support terminals.
Fit nonnegative contact multipliers to the exact corner Jacobian against horizontal/vertical
wall compression separately. Require ≥4 units between candidate terminal sites and disjoint
moved square sets. Rank exact contact-clearance credit across both support directions and
penalize full nonlinear pair/wall overlap. Compare joint lane slides + endpoint rotations
with the identical endpoint angulations but NO coordinated translations.
The origin in glide*.npz key q is centered; L is incumbent extent (square side).
Each of five matched starts per case goes through full-field all-angle ALM then exact-Hessian IPM.
For this CPU pilot there was no GPU use or live code/data mutation.

Final feasible dL = proposed L minus incumbent (positive = worse), after a tiny conservative
roundoff scale inflation. These are geometric checks, not replacement scores.

Case, group, joint, no-glide
804, 0, +0.000972837002660, +0.001099662750320
804, 1, +0.004559158886458, +0.008333983597453
804, 2, +0.029245943926984, +0.027148668556890
804, 3, +0.064911647080631, +0.075636177121297
804, 4, +0.030990123945319, +0.029321226446989
853, 0, +0.030076711179639, +0.031972260255643
853, 1, +0.056004466765551, +0.087596094068456
853, 2, +0.027030157426416, +0.029794132672787
853, 3, +0.056176254871098, +0.085369713669834
853, 4, +0.021654636615886, +0.025787702324354

Joint beats matched no-glide 8/10, but 0/10 beat incumbent. This compares slide effects,
not a new lower bound or statistically independent random successes.
q is centered; inc remains lower-corner normalized as stored by glide.py.
