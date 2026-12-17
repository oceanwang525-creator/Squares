# Gen 4: true near-active SAT branch switching

Pinned baseline: optimized-22.065089639636991.csv (do not replace with later file when reproducing this run). Bundled Windows runtime, OPENBLAS/OMP/HiGHS all set to one thread per invocation. For exact solution scoring use CSV raw and a separate Pandas transport; no candidate was positive, so no full-file publication test was needed.

Run under D:\Square\Squares:
    .\runtime\python.exe -I -B -X utf8 -u scratch_astra\gen_4\axes\axes.py
    .\runtime\python.exe -I -B -X utf8 -u scratch_astra\gen_4\axes\loaded.py

From 4 SAT axis gaps of each pair filter two distinct, nearly tied world normals (norm difference > 1e-4, gap delta < 2e-5), not parallel duplicated axes. Distinct true near-active alternatives in n=602,491,804: 18,30,65. Treatment changes only coordinates/angles of disjoint opposing tight square pairs. Its local perturbation ascends the difference between leading and alternate gap and projects off the average gap's gradient. Verify alternative has actually become the maximum-true-SAT gap and cap seed overlap. Try 1 contact forward and up to 3 after the isometric x reflection. Within each directional pair the matched control does not change a contact. The stronger variant ranks selected contacts by exact four-corner LP loads and targets new-leading margins of 2e-8 rather than 3e-11. Treatment temporarily keeps the selected valid four-corner branch inside initial SOC, then reselects general contact axes. Four-corner exact output + true SAT + dual official local CSV are the acceptance guards.

17 arms total; 20 verified switched targets, 168 actual branch uses in restoration/continuation, 78.828125 optimization CPU seconds excluding source parsing/official judging. n=804 stronger reflected arm skipped by budget. Every arm returned a full-size tested layout. Neither control nor treatment cleared 1e-9 anywhere. Returned local exact lengths exceeded the unchanged baseline by 9.555e-13 (602), 8.637e-13 (491), and 1.112e-12 (804), due to output inflation. No trial CSV or production change. This is a negative for the tested near-tie single/few-contact geometry, not a proof about all concerted lane moves.

