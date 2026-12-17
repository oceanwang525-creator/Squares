# Gen 1: morphology and candidate screen

## Frozen data and acceptance
- Source: optimized-22.065097071689993.csv. Exact raw/transport totals independently reproduced: 22.06509707168999338643921504 / 22.06509707168999395232629086.
- coord/gen1_baseline.json fixes 30 groups across five strata, 10 withheld from Gen 1 tuning. They are not historically unseen.
- redteam/ab_gate.py independently rejudged the 30 raw + full-transport groups. Invalid IDs, missing rows, NaNs, overlap and ties do not qualify. The earlier n500 file is a positive control, not a new Gen 1 win.
- Screened protocols do not replace global tests. Stage 2 explored selected real cases, not a completed 30-group head-to-head for every operator.

## Morphology
- Phase map for 1,000 groups: phase_map/phase_map.svg, CSV and model. Whole-shell test: 81.12% topology labels versus 67.82% same-S alone. This predicts a useful family, not feasibility.
- X-Ray: 10/30 top misses had opposing tilt domains actually touching, versus 16/30 matched project-leading controls. Public leader references carry lengths only. Avoid assuming every nominal dual_V should be attacked at a direct +/- interface.
- n804 is two same-sign grains. n861 is the most useful same-S seed found; 802 legal squares at L=28.7960058022. No fixed insertion in 1.67m tested poses. Need change insertion/deletion topology or slit locations.
- Precise interval slicing captures real boundary teeth lost by AABBs. At n499 two phase pockets recovered 499 rather than 479 at incumbent size, but the valid raw/Pandas result was 22.8265031803017366, worse than 22.8265031697084376. Even L-2e-8 reduced frozen-core finite-grid capacity to 476. Keep exact slice, not the frozen-core operator.
- The paired crop screen at L_inc-0.002 tied anchored crop on all 30 and generated no full candidates. Best partial seeds include n303 from 339 (302), n401 from 530 (400), and n785 from 842 (784).

## Prototype elimination
- P1 dual-tail refill: n804 retained 802 in both unadjusted and adjusted arms after 2.45 CPU seconds. 19/26-block openings also did not improve occupancy. Do not repeat fixed slit and local grid dilation.
- P2 profile over rectangular AABB: keep exact slice helper; reject the full frozen-core two-pocket proposal.
- P3 coupled phase/wedge switching: 190 full-layout MILP attempts; 103 usable geometry near-misses, 154 attempts reached their individual time limit. Best side differences above incumbent n449 +0.00000495, n602 +0.00000980, n341 +0.00042263; not official gains. Candidate for bounded search reformulation only, not for publishing.
- P4 occupied socket transfer: n401/n785 full candidates after geometric polish remained above incumbent. Positive capacitiy but not a competitive packing at target.

## Operator bottleneck
- Historical and current gate evidence: diversity alone did not produce competitive geometry; fresh replay of 160 archive poses yielded no seed through the current gate, 16 sampled SQP candidates all dual-valid but no meaningful new record. Historical n341 wins are not Gen 1.
- CPU audit of current GPU preparation: in 18 groups with eight seeds, indexing aliases 144/144 seeds to one opening. Same 192 chains can cover eight per seed using balanced indexing. No CUDA speed/score extrapolation, not eligible for production until real controlled GPU A/B.
- No STOP, direct merge, restart, GPU work, production edit, cache write, or Gen 1 hotdrop.
## Closing results and live checkpoint
- P3 adaptive hinge A/B: same 13 arrangements per n for n449/n602, 20.2 single-core seconds total. Timeouts fell from 21 to 2; best lengths were +1.25e-8 and +2.96e-8 above incumbent, and five n602 arrangements were infeasible in the narrower search. Keeps the smaller search as a prototype, not a production winner. Reproduce with proto_zipper/P3_adaptive_zipper_ab.py.
- P4 actual total 103.515 single-process seconds; repaired full candidates above incumbent by +0.01193558727 (n401) and +0.02598844164 (n785). Reproduce with proto_socket/socket_p4.py.
- Gen 1 had zero new dual-certified improvements. Latest live sidecar SHA matches its CSV; both scores unchanged. Previous n500 remains queued and differs from incumbent n500. Solver log advancing as of Windows 08:17, sampled GPU 42.09 C.
