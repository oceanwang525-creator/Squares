# Squares 22.05

Offline, CPU-only exploration. Baselines and results must be certified in both CSV modes.

## Wave 1
- Current snapshot: optimized-22.065097071689993.csv; incumbent SHA checked.
- Cached official score independently recomputed in 1000 raw + 1000 transport groups: 22.06509707168999338643921504 / 22.06509707168999395232629086.
- Gap vs 22.05: 0.01509707168999395232629086.
- Existing solver marker (both 22.05) present and solver log advancing. Do not invoke merge or test concurrently.
- CPU tracks: A dual-V, B single-band, C slab, contact release plus read-only audit. Publication centralized; no provisional score credits.

## Wave 1 results / Wave 2 assignments
- No candidate cleared the live hotdrop gate in wave 1. Existing solver not interrupted.
- A n499/341/602: 59 ALM, 18 IPM; no gain. Best conservative length above incumbent by +0.000518/+0.000282/+0.000273.
- B n303/804: 416 row-DP, 240 lane shifts, 304 one-sided switches, 14 ALM/IPM; best official dual length above incumbent by +0.000159456/+0.000048414.
- C n530: legal 528/530 at incumbent minus .002; n401 best 395/401 at incumbent minus .002. Incomplete constructions, not score wins.
- Contact: 256 single-switch attempts, 20 paired switches; no gain.
- Wave 2: n530 two-cap closure; paired B lane switch; multiblock DP; frontier/cliffs; a larger V seam.
- Coordinator gate: bundled Python syntax check passed; equal n1 candidate rejected; unpublished.

## Hotdrop (not a merged score)
- Reproduced the prior n=500 local improvement in the bundled Windows interpreter.
- Incumbent side 22.8384570201899067049742318427584505; candidate side 22.8384570183228812268058702967641454 in literal, group transport, and full transport.
- Potential normalized gain 8.3495917698170119e-11 in each format, not counted as a main score decrease.
- Atomic queue entry: eligible-cycle-astra-coordinator-500-c968d7e8a5724b52bcd512beec81ffdd.csv.
- No STOP, cache writes, direct merges, or GPU workloads added.

## Wave 2 and targeted cascade
- C caps n530: 382,894 evaluated mixed-angle grid candidates; 900 blocker-set checks, up to 4-for-5; no gain from the legal 528-square seed.
- B paired interfaces: 12,523 candidate pairs screened; best certified n804 and n585 remained longer by +2.90e-10 and +9.85e-10; no hotdrop.
- D bricks: all seven tested cliff cases remained 2–3 squares short; no tight directional positive-gain brick in available catalog. Cross-shell / endcap pilots did not improve any certified group.
- Engine prototypes: feasible quota-bound violations 220/227 -> 0/227 across leader-gap groups; D4 threshold decisions differed 0/648 and per-threshold runtime about 4.8–5.8x faster. Offline control-path tests only, not score gains or production deployment.
- n500 cascade to n545/592/641: legal inflated side remains longer by +.025692909/+.040550121/+.044561540. Structurally staged local insertion n501/n502 had no gain.
- Latest checked main score still 22.06509707168999395232629086 (max of raw/transport); n500 queued, not counted as an accepted score change. Solver log was advancing; sampled GPU 42.01 C.

## Targeted follow-up and checkpoint
- n804 unequal arm counts: 9,330 local trials, 21 provisional placements, zero tilted placements; both arms converge near 29 after dual certification, worse than 28.82207525338510525.
- n530/n401 incumbent phase surgery: 396 phase/angle trials, 306 feasible SAT LPs, no strictly shorter packing; closest n530 final result still +1.47e-8.
- Two batches of five native agents completed; the cascade and two follow-up pilots produced zero new queued candidates. Only the coordinator n500 candidate was hot-dropped.
- Final check: published candidate still in queue, n500 winning group not in current incumbent. Dual cached scores reverified: 22.06509707168999338643921504 / 22.06509707168999395232629086. Remaining gap 0.01509707168999395232629086.
- No merge window justified by this gain. No STOP, direct merge, GPU launch, production code edit or cache change. Existing solver log advancing, sampled GPU 42.25 C.

## Gen 1 research checkpoint
- Frozen certified source unchanged: optimized-22.065097071689993.csv, 1000x2; five-stratum 30-group manifest with fixed heldout IDs in gen_1/coord/gen1_baseline.json.
- Full 1000-group phase map and SVG saved in gen_1/phase_map. Shell-held-out topology prediction 81.12% versus 67.82% for same-S-only; geometry predictor, not a feasibility test.
- Top 30 X-Ray vs 30 matched leading layouts from our own archive: only 10/30 have true opposing tilted-domain tight contacts; CAD-style bounding box screens reject real embedded orthogonal teeth. Public reference file is scalar lengths, not competing geometry.
- 30 paired anchored-vs-exact-origin crops at L_inc-0.002: tie in occupancy across all 30, no full counts. n303,401,785,786,199,677,962 each short 1; rectangular crop alone is not enough.
- Independent two-slit n861 -> n804 seed: 802 exact nonoverlapping squares, fitted side 28.7960058022. Direct insertion failed; target coordinated changes in the two seam ends.
- Production operator audit: 144 of 144 observed eight-seed Family candidates were confined to one of eight starting opening bins by correlated indices. Balanced design reaches all eight while keeping the same 192 chains; not yet a GPU or scored A/B.

Gen 1 closing: four isolated prototypes and red-team completed; zero new dual-certified gains, no v14 deployment. Details: gen_1/RESEARCH.md.
