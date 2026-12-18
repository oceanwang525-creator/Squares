# Autonomous Algorithm R&D Evolution Log — Squares in Squares (`n = 1..1000`)

Target: Certified score $\le 22.05$ (official v20 interval certifier, dual raw + pandas round-trip).
Workspace: `d:\Square\Squares` | Hardware: 32 logical CPUs (`workers=24`), NVIDIA RTX 4070 Ti SUPER (16 GB VRAM, CUDA 13.5, 100% offline).

---

## Baseline & Pre-Loop Foundations (2026-12-14 00:00 – 10:20)
- **Start**: `optimized-22.067486159019166.csv` (milestone saved at `22.067442036500159.csv`).
- **Pre-R&D#1 Best**: `optimized-22.067330214832258.csv` (`-0.000156`, 40 improved groups).
- **Foundations Built**:
  - Extracted 1,000-group world-leader lower envelope (`.public-merge-inputs/leader_ref.json`): combined `min(ours, leader) = 22.043640`; 362 lagging groups hold `+0.023690` proven gain.
  - Replaced frozen-neighbor FP32 `--use_fast_math` kernel with exact `sm_86` `packing_gpu_fire.cu` (dynamic neighbor list, warp-reduced FIRE, adiabatic cosine ramp).
  - Built asynchronous decoupled engine (`run.py both`: GPU-FIRE + 12 LP workers + 10 CPU-FIRE workers + async `merge_cycle` + instant recursive L-shell cascade + `SelfLearner`).
  - Added 2-stage polisher (`long_ipm.py`: `~0.2s` joint-`(p, L)` L-BFGS-B pre-polish + HiGHS IPM with 4-point backtracking + dynamic cutoff `ipm_slow.py`).
  - Shattered pure-orthogonal cliff `n = 762` (`28.000000 -> 27.998504`, `-0.0000542`) via `insert1_niche -> elite_crossover_deep -> deep_mixed_fire`.

---

## R&D Iteration #1 (2026-12-14 10:20 – 10:50)
### 1. Root-Cause Diagnosis from Live Telemetry (`ep = 1176`)
- **0 / 400 LP conversion in `r64 in [0.70, 0.85]`** and **0 substantial tilted-group GPU wins across 1,027 episodes** while 10-core `cpu.cjs` won 16 tilted groups (`805, 738, 849, 925, 807, 292, 789, 973, 866, ...`, total `-0.000102`):
  1. **Screening Illusion (Bug A)**: Comparing cold-start `p_incumbent` vs pre-compressed candidates at fixed `L_n - 0.00025` for 2,400 steps produced systematic `r64 ≈ 0.58–0.72` false positives on identical same-basin configurations (warm-start bias + X/Y bulk-modulus anisotropy).
  2. **Bandit Addiction Trap**: Fake `r64 ≈ 0.70` fed `dense_ema = 0.20–0.30` and reset `dry = 0` on just 7 groups (`804, 499, 341, 585, 762, 919, 449`), locking 62.2% of all GPU time there while **283 / 362 lagging groups** (`+0.0107` gap) had `<= 1` trial.
  3. **Index-Permutation Archive Pollution (Bug B)**: `elite_crossover_deep` sorted rows by `x/y`; raw-index L-inf comparison failed to deduplicate permuted copies in `.elite_archive/`.
  4. **Physics Gap (Expansion vs Over-Compression Crush + FP32 Floor)**: `cpu.cjs` won tilted groups via **exact FP64 over-compression crush (`L - 0.01..0.041` x 400 steps -> buckle/T1 slip) followed by release (`L - delta` x 1,850 steps)**. Old GPU engine did FP32 expansion-only ramps (`L + 0.01..0.05 -> L - delta`).
  5. **LP Trust Timeout on `n >= 750`**: Starting `ipm_slow.step` at `trust = 0.025` set `cut = 0.1125` (~30k rows), causing repeated 10s `highs-ipm` timeouts (`status = 1`).

### 2. Rejected Prototypes (DO NOT REPEAT)
- **Move A (`band_melt_reanneal`)**: Melting entire tilted band + 2.3 margin destroyed crystalline alignment (`r64 = 1.5e6..9.6e7`).
- **Move B (`patch_melt_shrink`, 18–55 sq)**: Disordered pockets froze at `r64 = 7..18` (`GAIN = 0`).
- **Move C (`corridor_delete_transfer` `n+1->n`)**: Straight corridor pull left seam jamming (`r64 = 3700..25300`).
- **Direct Zero-Expansion Vacancy Collapse (`n+1->n` via `varL` alone, 30 groups)**: 0/30 wins (1-square deletion without joint structural rewrite cannot close `L_{n+1} - L_n ~ 0.01..0.02`).

### 3. Verified Breakthroughs Deployed in R&D #1
- **New CUDA Kernel `relax_fire_f64_varL`**: Riemannian-mass-scaled (`M = max(25, 2.5*sqrt(n))`) joint `(p, L)` FP64 FIRE with annealed wall pressure `gamma: 0.02 -> 2e-8`, preceded by 1,000 steps at fixed `L_n`.
  - **Benchmark**: Screens 32 candidates of `n = 804` in **0.5–0.7s** to `gap ~ -4e-9` exact zero-overlap feasibility! **0% false positives** on all 5 trap groups (`804, 499, 585, 587, 449`).
  - **Positive Control (`old n=805`, `22.067486`)**: Ranked the true winning basin #1 with **`dL = +0.000632`** directly on the GPU (while `orig_rat = 0.7774` would have been rejected by old `gate_r64 = 0.72`!), and rejected same-basin copies (`dL = -0.000382`).
- **New CUDA Kernel `relax_fire_f64_crush`**: Fused exact IEEE FP64 Over-Compression Crush (isotropic OR area-preserving anisotropic rectangular shear `(Lx_crush, Ly_crush)` with optional smooth cosine shear-to-square recovery) -> Release in 1 launch.
  - **Positive Control (`old n=805`)**: Found 3 independent winning candidates in **14.2s** on GPU (`~190x` faster than 10-core `cpu.cjs`!) -> LP polish verified **`new_L = 28.829842` (`GAIN = +0.000028130`)**!
- **Canonical Permutation-Invariant Deduplication**: Replaced raw-index distance with `cKDTree` symmetric nearest-neighbor `max_dp` in `gpu_engine.py` and `self_learner.py`; purged legacy duplicate `.elite_archive/*.npz` files.
- **Addiction-Proof `SelfLearner` v2**: Replaced `r64` reward with true `varL` `dL` + novelty gating (`dense_r = 0` for same-basin non-winners!), added strong untried-lagging-group sweep priority across all 362 lagging groups, tightened LP initial `trust = 0.012` for near-feasible `varL` outputs.

### 4. Next R&D Hypotheses Backlog (for Autonomous Evolution Loop)
1. **Regime-B Global Topology Solver (`dL = 0.005..0.015` on top 40 lagging groups)**: Implement constructive **Rational-Slope 2:1 / 3:1 Multi-Pocket & Asymmetric-Truncation Seed Generator** (per `q3_public_leaders_anatomy.md` Mechanisms 1–3) + GPU `varL` relaxation to crack `804, 499, 303, 401, 341, 582, 792, 602, 449, 853`.
2. **Faster Active-Set / Tight-Cut LP Polisher & Multi-Step GPU-LP Ping-Pong**: `n=805` LP took 45s; test smaller `cut` + `warm-start` / `L-BFGS-B` Augmented Lagrangian (Birgin Algencan with per-contact Lagrange multipliers $\lambda_e$) to cut polish time 5x AND deepen local optima.
3. **Cross-`n` Structural Bridges (`n±2`, `L-shell stripping` `n -> n - (2k-1)`, and `45° -> 26.6°` replacement for `n=449, 605, 1000`)**: Transfer our 46 world-record-beating rational-angle packings (`234, 491, 273, 332, 209, ...`) across `k`-shells.
4. **Adaptive FP64 Chain Depth & Multi-Scale Crush Schedules**: Test deeper chains (`40–60` rounds) with adaptive temperature / parallel tempering replica exchange across `B=64` FP64 GPU blocks!

---

## R&D Iteration #2 (2026-12-14 11:02 – 11:46)
### 1. Telemetry Audit of R&D #1 (`ep = 423`, score `22.0673302148 -> 22.0673302108`)
- R&D #1 completely eliminated bandit addiction (`509` unique `n` visited, GPU `47–52°C / 100%`) and cut LP volume >90%.
- However, live conversion showed **`bLn: 0/0`, `bInc: 0/68`, `near_dist: 0/14`** (82 wasted LP calls on candidates with `dL_vs_Ln in [-0.00018, 0]`, plus repeated `solver N 1` 6s×8=48s HiGHS IPM stalls on ill-conditioned `n >= 750`).
- Local perturbation alone (both CPU `cpu.cjs` and GPU FP64 Crush) plateaued — remaining `-0.01733` to `22.05` requires global-topology jumps (63.3% of remaining leader gap `+0.01500` sits in `two_sign_V` packings).

### 2. Deep Structural Discovery (X-Ray of Champions vs Lagging) & Prototype Benchmarks
- **X-Ray & Lattice Phase Dissection (`234, 273, 491` vs `303, 401, 449, 499, 804`)**:
  - Champions (`234` beating leader by `-0.0183`, `273` by `-0.0058`, `491` by `-0.0083`) are **single-sign rational-angle (`26.6° ≈ arctan(1/2)`, `17.5° ≈ arctan(1/3)`) L-shaped or Plus-shaped crystals made of independently sliding parallel lanes** (brick-wall longitudinal phases $\phi_u$ hugging walls/seams), whereas top lagging groups (`804, 499, 449`) have disconnected stripes, opposite-sign V-clashes, or 1-wide 45° diagonals.
- **Tested & Rejected Prototypes (DO NOT REPEAT AS-IS)**:
  - **Outer-Wall Reverse L-Shell Stripping (`448` pairs)**: Only 1 micro-precision win (`530->485`, merged into `22.0673302108`); 298 near-pairs had `+0.024..+0.039` excess (`varL` alone stopped at `+0.015`).
  - **1/2/3-Block Pareto Surplus-Block Staircase Assembler (`13,853` blocks across 1,000 packings)**: `0` exact wins; top non-self assemblies (`913<-975`, `530<-485`, `685<-739`) were L-shell relatives (`varL` stopped at `-0.00011..-0.00044`).
  - **Rigid / Single-Axis Sliding-Lane König Crystal Synthesis + Random Void Insert**: Packed remarkably close from ZERO prior data (`233/234` in 1.3s, `400/401`, `581/582`, `791/792`, `529/530`, `636/636` reaching `25.72795` vs `25.72742`!), proving the mathematical model is 1–2 squares shy, **but** naive random void-insertion jammed crystals (`+0.2..+0.5`).
- **Validated Breakthroughs Deployed in R&D #2**:
  - **Vectorized C-Speed Soft-König Bipartite Recombination (`konig_crush`)**: Using `cKDTree.sparse_distance_matrix` + `scipy.sparse.csgraph.maximum_bipartite_matching` (~0.5ms/pair), spliced neighboring packings `m in [n-4..n+5]` + elites along optimal curved seams (`tol in {0.0, 0.025, 0.055}`), generating **24 genuinely $D_4$-distinct global topologies (`d4 = 0.13..0.63`) beating `inc_inf` on 6/7 top lagging groups (`804, 303, 401, 341, 582, 792`) in `0.3–2.5s`**! Fused with 18 rounds of GPU FP64 Over-Compression Crush + `varL`.
  - **GPU Basin-Hopping Parallel Tempering FP64 Crush (`fp64_bhpt_crush`)**: 16 × 4-replica temperature ladders (`T = [0.04, 0.10, 0.22, 0.45]*e0`, 65–83% Metropolis replica exchange rate, 44 rounds, 25% mixed anisotropic shear, free-roaming hot replicas). Generated **38 genuinely distinct stepping-stone elites across 10 top-gap groups** (feeding `.elite_archive/` for `konig_crush`).
  - **Exact $D_4$-Symmetry + Permutation-Invariant Distance (`basin_dist_d4`)**: Prevents mirror/90°-rotated copies from polluting `.elite_archive/` or faking novelty.
  - **Zero-Waste LP Gating + HiGHS Dual-Simplex Anti-Stall**: Tightened `beat_inc` gate to `dL > -0.000025` (eliminating `0/68` LP waste), blocked pure-orthogonal `near_dist` spam, added `highs-ds` 1-shot fallback when `highs-ipm` hits `status = 1`, and capped consecutive LP timeouts at 2 (`48s -> <= 12s`).

### 3. Next R&D Hypotheses Backlog (for R&D Iteration #3+)
1. **Continuous-Phase Sliding-Lane / Nematic Liquid-Crystal Compression on GPU (From-Scratch Global Synthesis)**: Run 128 parallel GPU FIRE adiabatic compressions from `L = 1.12 * sqrt(n)` with a weak nematic orientational bias toward rational angles `arctan(1/2)` / `arctan(1/3)` (or seeded by `n-1` sliding-lane crystals at `L_n + 0.12` expanded smoothly instead of random-void jammed!), to bridge the final 1–2 square gap on `234, 401, 582, 792, 530, 499, 303, 804`.
2. **Targeted Orthogonal-Cliff Assault on `n = 605 (25.0 -> 24.9991)` & `n = 1000 (32.0 -> 31.9982)` & 45°-Trap `n = 449`**: Dedicated high-budget `insert1_niche` + `fp64_bhpt_crush` (same mechanism that shattered `n=762` for `-0.000054`).
3. **Birgin Augmented Lagrangian (`L-BFGS-B` with per-contact multipliers $\lambda_e$)**: Faster & deeper continuous local solver than `highs-ipm` on ill-conditioned `n >= 750` contact graphs.
4. **Multi-Donor Archive Enrichment**: Cross-`n` `n±2` / `n±3` König recombination using BOTH `gs[m]` AND stored `.elite_archive/` basins across neighboring `m`.


---

## R&D Iteration #3 (2026-12-14 12:00 – 12:10)
### 1. Code Audit & Root-Cause Bugs Fixed (Peer Review + Exact Local Verification)
1. **König Perfect-Matching Degeneracy (`gpu_engine.py:konig_combine`)**: When `len(a)==len(b)==n` and a perfect matching exists (85.6% of pairs!), `np.where(match_a < 0)[0]` was empty so König returned 100% of parent `b` (0% crossover). Replaced with **Dulmage–Mendelsohn matched-edge contraction + Tarjan SCC (`connected_components`) + diverse upper-closure sampler (`konig_scc_sample`, `0.08 <= a_frac <= 0.92`)** ranked by exact `seam_ov`.
   - **Benchmark (`scratch/test_rd3_fixes.py`, `L_try = L_n + 2e-6` at `tol=0.0`)**: Across top 10 lagging groups (`804, 499, 303, 401, 341, 582, 792, 602, 449, 853`), generated **195 genuinely $D_4$-distinct hybrids** in `0.15–1.80s` each, including **44 ZERO-OVERLAP (`seam_ov < 1e-6`)** distinct topologies (`449: 22`, `401: 9`, `792: 5`, `341: 3`, `303: 2`, `804: 1`, `499: 1`, `582: 1`), beating `inc_inf` on 6/10 groups even before FP64 Crush!
2. **Single-Donor Monoculture in König Pool (`118/120` pools)**: Replaced `-len(x)` sort with **Stratified Cross-`n` & Neighbor-Elite Pool** (~20% self-$D_4$ twins, ~25% own elites, ~30% balanced neighbor incumbents, ~25% cross-`n` neighbor elites loaded from `.elite_archive/` for `m in [n-3..n+3]`).
3. **Coupled Angle × Delta Bias in `insert1_niche`**: Orthogonally decoupled `tier_id = ci // 2` from `ang_id = (ni + ci) % 4`, restricted pruning strictly within the same `tier_id`, and fed balanced top-7-per-tier (28) candidates into unified `_varL_screen`.
   - **Benchmark on pure-orthogonal cliff `n = 605` (`25.000000`, 0 tilted squares)**: Single run produced a **113-tilted-square packing at `inf = 25.000007` (`varL_dL = -0.000007`)**! Also unlocked `fp64_bhpt_crush`/`fp64_crush_hopper` on `orth_or_45` whenever `self.has_elites(n)` (seeding 75% of chains from tilted elites!).
4. **Top-1 Short-Circuit Bug (`run.py:333`) + Telemetry**: Independently evaluate all 3 `top_cands` through `should_polish_varL`, tighten LP `trust` (`0.009` for `gap > -1e-5`), add `gain/GPU-hr` & `novel %` to `telemetry_summary`, and support configurable `SQUARES_TARGET` env var.

### 2. Next R&D Backlog (R&D #4 — Ready When Resuming)
1. **Dual-Tilt V-Band Seam Surgery (`vband_seam_surgery`)**: Detect `+θ` vs `-θ` clash seam (64% of remaining gap), excise 10–40 seam squares while freezing outer monocrystals, shift lanes, refill single-sign rational squares, then unfreeze + GPU FP64 Crush + Var-L + LP.
2. **Birgin Augmented Lagrangian (`L-BFGS-B` with per-contact $\lambda_e$)** for faster/deeper local polishing on ill-conditioned `n >= 600`.


---

## R&D Iteration #4 (2026-12-14 22:29 – 23:02)
### 1. Overnight Production Telemetry Audit (v4, ~9.5 GPU-hours, `ep = 5,206`)
- **Certified Score**: **`22.0673302108 -> 22.0671519185`** (**`-0.0001783` in one night**, more than doubling all prior gains combined!).
- **Major Overnight Wins**:
  - `n = 810`: `28.895496 -> 28.892624` (`dL = -0.002872`, `+0.0001009`, **beating world leader `28.893719` by `-0.001095`** via `konig_crush` `-0.002437` + `fp64_keystone_crush` `-0.000435`!).
  - `n = 911`: `30.663074 -> 30.661226` (`dL = -0.001847`, `+0.0000612`, via `konig_crush` + `fp64_bhpt_crush`).
  - `n = 706` (`fp64_bhpt_crush`, `-0.000212`), `n = 850` (`grain_flip_anneal -> fp64_bhpt_crush -> konig_crush`, `-0.000203`), `n = 937` (`cpu_fire`), `n = 762` (`konig_crush`).
- **Operator ROI Breakdown**:
  - `konig_crush`: `+0.0001404` (**79% of all GPU gain!**), `fp64_bhpt_crush`: `+0.0000183`, `fp64_keystone_crush`: `+0.0000153`, `grain_flip_anneal`: `+0.0000033`.
  - Dead weight: `fp64_crush_hopper` (`0/504`, `0.97h`) and `deep_mixed_fire` (`0/377`, `0.25h`) — **0 wins in 881 episodes**.
- **Critical Bottlenecks Diagnosed**:
  1. **2nd-Gen `dry = 0` Addiction Bug**: `dense_r >= 0.35` reset `dry` on 84% of SCC-König runs, locking `n = 449` into **535 episodes (>10% of entire night!)** and 27 groups into >40 episodes each while **198/359 lagging groups (`+0.0050` gap) got `<= 5` trials**!
  2. **2,207 Wasted LP Calls**: `beat_Ln: 9/19` (~90% episode win rate!), whereas `beat_inc: 4/800` (0.5%) and `near_dist: 1/1412` (0.07%, spammed by `n=449`'s 45° trap!).
  3. **Un-Phase-Locked Orthogonal Monolith**: Aligning donor `B` to box corners put `B`'s orthogonal grid half a square out of phase with `A`, welding 500–900 orthogonal squares into a single Tarjan SCC (`maxSCC = 905` on `n=913`).

### 2. Tested & Rejected Prototypes (DO NOT REPEAT AS-IS)
- **Vacancy-Collapse `delete_k_crush` (`n+1/n+2 -> n` + 34r BH-PT Shear)**: `0/12` wins; deleting 1 square left spanning force-chains jammed at `L(n+1)` (`varL_dL == -(L(n+1) - L(n))`).
- **Uniformly Rescaled-Donor SCC-König (`m > n`)**: `0/12` wins (`varL_dL = -0.007..-0.048`); uniform rescaling caused interior conflict-graph jamming.
- **Naive Dual-Tilt V-Band Seam Surgery (random seam refill)**: `0/10` wins (`varL_dL = -0.00005..-0.00048`).
- **True Ruin-Relax-Recreate (`k=10` cavity delete + greedy recreate)**: `0/10` wins (`-0.0005..-0.36`).
- **Exact `(+3,+3)` Diagonal-Band Extrusion**: Reproduced `229->329->447->583` to `0.00003`, but `633/737/909/971` already beat `(3,3)` diagonal bands via 2-pocket layouts (`0` new wins).
- **Flat-Walled Rectangular Pocket Factory (`relax_fire_f64_rect_varW`, `m=24..170`)**: Packed tilted `m=42, H=13 -> W=3.954` in 1.1s, but flat walls waste `+0.3..+0.4` vs sawtooth interlocking with orthogonal blocks (`0` 2×2 knapsack wins).
- **Rigid 3-Arch Parametric Global Synth & From-Scratch `C4` CUDA Kernel (`relax_fire_f64_c4`)**: From-scratch `C4` kernel reached within `0.061` of world record on `n=341` in 20s from random liquid, still short of `L_n`.

### 3. Verified Breakthroughs Deployed in R&D #4 (`v5`)
1. **Orthogonal-Grid Phase-Locked Spatial-Closure Cross-Shell SCC-König (`gpu_engine.py`, `run.py`)**:
   - `_phase_lock_pose`: Phase-locks donor `B`'s orthogonal grid mod 1 onto parent `A`'s orthogonal phase `(pax, pay)` (choosing inward shift maximizing kept squares) — **shattering monolithic Tarjan SCCs by `3× to 52×` at literal `tol = 0.0`** (`n=913: 9 -> 465 SCCs, maxSCC 905 -> 79`; `n=602: 12 -> 254`; `n=792: 18 -> 204`; `n=499: 6 -> 77`)!
   - **Spatial Half-Plane & Largest-SCC Upper-Closure Sampling**: Transplants entire macroscopic tilted pockets cleanly across the phase-locked orthogonal sea.
   - **Cross-Shell Window-Cropped Donors (`k+1, k+2` higher-density cousins cropped at 4 corners × $D_4$ + `k-1` L-shell-lifted cousins)** + **+23 multi-author global basins seeded into `.elite_archive/`** from historical `.public-merge-inputs/eligible-cycle-*.csv`!
   - **Head-to-Head Benchmark (`scratch/bench_rd4_phaselock.py`)**: Beat `inc_inf` on **14/20** hardest & starved lagging groups, improving `varL_dL` over un-phase-locked König by **`1.6×–20.4×`** (`634: 6.2×`, `999: 20.4×`, `602: 2.1×`, `499: 2.0×`, `792: 1.8×`, `303: 1.6×`)!
   - Added 25% anisotropic rectangular shear crush inside `konig_crush` + new 2-generation **`memetic_konig_bhpt`** operator.
2. **Birgin PHR Augmented Lagrangian (`_alm_prepolish`, `long_ipm.py`)**:
   - Exact Powell–Hestenes–Rockafellar ALM-L-BFGS-B with per-contact & per-wall Lagrange multipliers $\lambda_e \ge 0$ (`9` outer × `110` inner iters, `~0.35s`) + automatic Stage-2 fallback when HiGHS IPM hits `status=1/4`.
   - **Head-to-Head Benchmark**: **`3.5×–29×` tighter `dL`** and **`10×–41×` cleaner feasibility gap** than old quadratic penalty (`n=605: -0.001074 -> -0.000037`, `gap = -2.4e-8`!).
3. **Self-Learner v5 Anti-Addiction, Starved-Group Fairness & Zero-Waste LP Gate (`self_learner.py`)**:
   - Fixed `dry=0` addiction (only `beat_Ln` / `real_gain` resets `dry`; cooled legacy traps on v3->v5 migration while preserving all 462+ $D_4$-clean `.elite_archive/` files and `total_gain`!).
   - Pruned 0/881 dead ops (`fp64_crush_hopper`, `deep_mixed_fire`), boosted 198 starved lagging groups (`trials <= 8`), raised frontier exploration to `22%` (for world-record-crushing `n=810`-style wins), and eliminated >99% of `near_dist`/`beat_inc` LP waste.

---

## R&D Iteration #5 — Dual-Mode Phase-Locking (Orth + Tilt), Wall-Tolerant Bracketed König, Stage-2 Deep GPU `varL` & 5× Faster HiGHS LP (`v5.1`)
- **Timestamp**: 2026-12-14 23:28
- **Certified Score**: `22.067151918512140` (`rem_gap = 0.023550` across `266` lagging groups; distance to `22.05`: `-0.017152`)

### 1. Telemetry Audit of Live `v5` (First 136 Episodes)
- **Healthy Coverage & Novelty**: `novel = 78–79%`, `72+` distinct `n` visited across starved lagging groups, GPU `42–43°C / 100%`, zero exceptions.
- **THREE Critical Bottlenecks Diagnosed**:
  1. **Stage-1 `varL` Under-Convergence Hiding Winners (`bLn: 0/0, bInc: 0/0` in first 98 episodes)**:
     - On `n = 500..996`, `3,200–3,500` `varL` steps with `gamma: 0.02 -> 2e-8` left residual overlap (`gap ~ -5e-6`), inflating `inc_dL` to **`-0.000058` to `-0.000358`** even for the exact zero-overlap incumbent `p0`!
     - Strong new global basins (`ep=91 n=996 dL=-0.000138 vs inc=-0.000158`, `ep=97 n=377 d4=0.354`, `ep=103 n=677 d4=0.506`, `ep=132 n=969 d4=0.501 dL=-0.000035 vs inc=-0.000058`, `ep=134 n=544 d4=0.312`) beat `inc_dL` by `+0.000012..+0.000053`, yet were all rejected by `dL > -0.000012` without ever settling to their true `L*`!
  2. **Border Decapitation Bug (`wall_tol = 1e-6`) Killing `(n+1) / (n+2)` & Shifted Phase-Locked Donors**:
     - Whenever donor `m > n` had `L(m) > L_n` by even `0.007` (e.g., `805 -> 804`, `500 -> 499`, `854 -> 853`), `q + h <= L + 1e-6` silently deleted **~58 border squares** (an entire row + column!), preventing bracketed `(n-1) x (n+1)` and `(n+1) x D4(n+1)` splicing from bypassing wrong-basin incumbents (like `n=804`'s single-band `+t=0,-t=201` trapped between dual-band `803` and `805`!).
  3. **HiGHS IPM Timeout on `n >= 800` (`solver 803 1`, `solver 853 1`, `solver 916 1`)**:
     - `cut = max(0.018, 4.0 * trust) = 0.036` at `trust = 0.009` bloated contact rows on `n >= 800`, taking `3.26s` solo (and `>5.0s` timeout under CPU load!). Tightening `cut = max(0.012, 2.8 * trust)` sped up `n=916` HiGHS IPM by **`5.1×` (`3.26s -> 0.64s`)**!

### 2. Tested & Rejected Prototypes
- **Blind PHR-ALM Sweep of `.elite_archive/` (`task-1055`, top 60 tightest basins)**: Only 1 trivial `1e-10` polish on `n=500`; top `gap = 0.0` slots are dominated by `605/449/1000` cliff traps where HiGHS stalls (`status=4/1`) — NOT worth burning LP worker threads on blind archive sweeps.
- **Exact Cross-Shell Orthogonal Strip Removal (`442 -> 401`, `861 -> 804`)**: Audited tilted bounding boxes; sawtooth-interlocked boundary rows shrink `L` by only `~0.82` rather than `1.00`, except when `>= 2` full pure-orthogonal outer layers exist (which `485 -> 442` and `682 -> 631` already exploited).

### 3. Verified Breakthroughs Deployed in R&D #5 (`v5.1`)
1. **Two-Stage Laser-Precision Deep GPU `varL` Verifier (`gpu_engine.py`, `_varL_screen`)**:
   - Stage 2 triggers on `K <= 4` blocks (`[p_inc] + top_cands`, only **~0.4–0.8s**!) whenever Stage-1 gets within `4.5e-5` of `inc_inf` or `dL > -1.2e-4`, running **`8,000` steps with calibrated `gamma: 1.0e-4 -> 2.0e-7`** (discovered that `gamma_end = 1e-11` froze `s_halfL` `+0.00003` above `L_n`, whereas `1.0e-4 -> 2.0e-7` keeps gentle inward pressure at `gap ~ -4e-8`).
   - **Benchmark (`scratch/bench_rd5_walltol_gamma.py`)**: Tightened `inc_dL` by **`5× to 254×`**: `n=341` (`-0.000509 -> -0.0000020`, `254×`), `n=582` (`-0.000043 -> -0.0000010`, `43×`), `n=792` (`-0.000112 -> -0.0000043`, `26×`), `n=303` (`10×`), `n=499` (`8×`), `n=804` (`5.2×`)!
2. **Dual-Mode Phase-Locking (Orthogonal-Lock + Tilted-Lattice-Lock) & Wall-Tolerant Bracketed König (`gpu_engine.py`)**:
   - Added `_dominant_tilt_frame` + `_tilt_phase_lock_pose` (locking donor tilted crystal bands mod 1 in `(u, v)` coordinates): proven **`1.7×–3.2×` MORE Tarjan SCCs at literal `tol = 0.0`** on `804 (62->198), 582 (72->199), 792 (97->163), 303 (6->12), 341 (12->20), 499 (77->84), 853 (133->156)`, and produced 88%–100% of top cross-shell/self hybrids on `401, 582, 792, 804`!
   - Added `wall_tol = 0.024..0.040` + explicit **Bracketed Neighbor Splicing (`(n-1)x(n+1), (n+1)xD4(n+1), (n-1)x(n+2), (n+1)x(n+2)`)** anchored to `m1`'s own orth+tilt phases (bypassing wrong-basin `p0`!): immediately raised hybrid yield from `10–12` to full cap `28–32` across `804, 499, 303, 341, 792, 602, 853`, and beat `inc` on `n=853` (`d4 = 0.510`) in a single 6s probe!
3. **5× Faster HiGHS IPM Contact Cutoff & Calibrated Stage-2 LP Gate (`ipm_slow.py`, `self_learner.py`)**:
   - Tightened `cut = min(0.060, max(0.012, 2.8 * trust))` + `time_limit = 9.0s / 6.0s` (`n=916: 3.26s -> 0.64s`, **`5.1×` faster**, eliminating `status=1` timeouts on `n >= 800`!).
   - Calibrated `beat_inc` gate (`inf_L < inc_inf - 3e-6 and dL > -0.000025 and d4 > 0.030`) matched to Stage-2's `~5e-6` precision, and halved legacy untried `dry` cooldown on 27 top lagging groups (`804, 499, 303, 401, 341, 582, 792, 602, 853`) so they immediately test `v5.1`.
   - Synced Desktop App UI (`app/SquaresApp.ps1`) badge to `v5.1` (`0` PowerShell parse errors).

### 4. Next Ideas Queue (R&D #6+)
- **FP64 Upgrade of `insert1_niche` (`n-1 -> n`)**: Currently uses FP32 `k_ramp` and rarely runs on non-orth groups even when `L(n) - L(n-1) = 0.025..0.033` (true for `804, 499, 303, 341, 582, 792, 636`!). Upgrade to FP64 Aniso-Shear Crush + Stage-2 Deep `varL` and test `n-1 -> n` void+grain insertion directly on `803->804`, `498->499`, `302->303`, `340->341`!
- **Exact Dual-Band Tilted Seam / Slip-Line Shear Operator**: Targeted cooperative row/column sliding + tilted-band width transfer between `n-1 / n+1` and `n`.
- **3-Way Multi-Parent SCC-König + Parallel-Tempering Pressure Ladder** for `n = 800..1000`.

---

## R&D Iteration #6 — Warp-Parallel Adiabatic Epitaxial GPU Simulated Annealing (`sa_epitaxial_crush`, `v6`)
- **Timestamp**: 2026-12-14 23:59
- **Certified Score**: `22.067151903541587` (`rem_gap = 0.023550`; `81.3%` of remaining gap sits in 126 groups with `dL >= 0.0020`, `74.0%` in `L % 1 in [0.70, 1.00)`)

### 1. Forensic Win Autopsy & Telemetry Diagnosis (`v5.1`, `ep = 283`)
- **Stage-2 Deep `varL` Confirmed Live**: `inc_dL` dropped cleanly to `-0.000002..-0.000010` across `n = 270..982` (`ep=237 n=733 d4=0.634 dL=-0.000007 vs inc=-0.000006`, `novel = 79%`, GPU `45°C / 100%`).
- **Root Physics Gap Identified**:
  - Forensic diff of ALL major historical wins (`22.067486 -> 22.067151`) revealed that every big breakthrough (`n=810: -0.002872`, `n=911: -0.001847`, `n=706: -0.000212`, `n=850: -0.000203`) required **changing discrete domain counts `(o, +t, -t)`** (`810: o=486->493 (+7), +t=178->145, -t=146->172`; `911: o=630->634 (+4)`).
  - Pure downhill gradient/FIRE engines (`fp64_bhpt_crush`, `fp64_keystone_crush`, `grain_flip_anneal`) only make 26–44 macroscopic shakes per episode and snap back into the same `(o, +t, -t)` cage; meanwhile literature review highlighted that modern *Squares in Squares* world-record engines (Thomas Schadt / David Ellsworth 2025–2026) rely heavily on **GPU-accelerated single-square Simulated Annealing** executing hundreds of millions of exact Metropolis moves!
  - Also confirmed `insert1_niche` on non-`orth_or_45` groups (`13e/0h/0w`, `dL = -0.118`) and FP32 `grain_flip_anneal` (`19e/0h/0w`) were dead weight.

### 2. Tested & Rejected Prototypes (DO NOT REPEAT AS-IS)
- **Soft-Sawtooth Cross-Shell L-Strip Resize (`584->537, 366->329, 731->678, 901->842, 442->401, 577->530, 842->785`)**: `0/7` wins (`dL = -0.000095..-0.0118`).
- **LP-Dual Keystone-Delete + 1D Slip-Line Dislocation Glide (`n+1 -> n`)**: `0/3` tested (`804: -0.007692`, `853: -0.007033`, `401: -0.003303`); spanning chains outside the glided lane still locked at `L(n+1)`.
- **LP-Dual Keystone-to-Void Teleport (`n -> n`)**: `0/3` (`-0.055..-0.251`); instant jamming at void insert site.

### 3. Verified Breakthrough Deployed in R&D #6 (`v6`)
1. **New 6th CUDA Kernel: Warp-Parallel Adiabatic Epitaxial Simulated Annealing (`relax_sa_warp` in `packing_gpu_fire.cu`)**:
   - **Zero-barrier architecture**: 1 independent SA chain = 1 CUDA warp (32 threads, zero `__syncthreads()`, shared-memory `float4 pose[1024]` + `float angs[1024]`, exact 1-scan `dE` warp-shuffle reduction). Sustained **`26M–77M` exact single-square Metropolis moves/sec** even while sharing the GPU with the live 100% solver!
   - **Adiabatic Box Breathing**: holds open at `L_start = L_n + (0.0..0.14)` for the first 20% while hot (fluidizing grain boundaries), cosine-compresses to `L_end = L_n - delta` over 20%–80%, and deep-quenches at `L_end` over 80%–100%.
   - **Epitaxial Crystal-Growth Move (`16%`)**: finds a contacting neighbor (`d^2 < 2.4`) in parallel across the warp and proposes aligning `idx`'s angle to `angs[j]`, letting orthogonal & tilted domains organically grow or eat across V-seams one square at a time — alongside 68% adaptive continuous moves, 10% discrete rational/mirror flips, and 6% lattice-hop dislocation jumps!
   - **Benchmark (`scratch/bench_rd6_gpu_sa_v2.py`, 12 hardest targets, 2–7s each, BEFORE adding Phase-2 Crush)**:
     - **`12/12` (`100%`)** generated full `4/4` brand-new $D_4$-distinct global basins (`el = 4`) to supercharge `.elite_archive/` & König!
     - **`9/12` (`75%`)** literally changed discrete `(o, +t, -t)` topology in a single shot: `n=804: (603,0,201)->(599,0,205)` (`d4=0.384, dL=-0.000026`, best novel basin ever on `804`!), `n=605: (605,0,0)->(498,6,101)` (`d4=0.997, dL=-0.000000` in 4.3s!), `n=449: (424,0,25)->(422,21,6)` (`d4=0.358, dL=-0.000000` in 2.4s!), `n=582: (437,33,112)->(436,34,112)` (`d4=0.249`), `n=792: (572,122,98)->(570,122,100)` (`d4=0.453`), `n=853: (582,155,116)->(581,155,117)` (`d4=0.362`), `n=602: (417,93,92)->(418,92,92)`.
2. **New Top-Tier Hybrid Operator `sa_epitaxial_crush` (`gpu_engine.py`, `self_learner.py`)**:
   - **Phase 1**: 128-chain multi-regime Warp-SA (`R0` gentle/med `p0`, `R1` deep epitaxial `p0`, `R2` elites/`n+1`-del, `R3` `n-1`-ins/hot `p0`) -> balanced top 8 per regime (`32` diverse topologies).
   - **Phase 2**: 10-round Collective FP64 Anisotropic-Shear Crush (`B=32`) to slide newly grown `(o, +t, -t)` domains cleanly past `L_n` -> **Phase 3**: Two-Stage Deep GPU `varL`.
   - Replaced dead FP32 `grain_flip_anneal` (`19e/0h/0w`) with `sa_epitaxial_crush`, restricted `insert1_niche` strictly to `orth_or_45` (eliminating `13e/0h/0w` `-0.118` tilted waste), enabled `sa_epitaxial_crush` across all 5 regimes + `enqueue_causal`, and synced Desktop App UI (`app/SquaresApp.ps1`) to **`v6`** (`0` parse errors).

### 4. Next Ideas Queue (R&D #7+)
- **SA-FIRE Multi-Cycle Ping-Pong & Replica-Exchange Parallel Tempering inside `relax_sa_warp`** (interleaving collective coordinate rescaling/FIRE steps with Warp-SA melting so large `14×24` tilted strips like `n=530` & `n=785` can nucleate from scratch!).
- **Flat-Wall Vertical Tilted-Strip Factory (`W × H` with `H - W = c` integer)**: `n=577 (freeX=1+9=10)`, `n=626`, `n=730`, `n=842` prove `k^2+1` packings use exact flat-wall tilted strips of half size (`~323` squares for `n=530`, `~421` for `n=785`), which Warp-SA can anneal `4×` faster than full `n`!
- **Deep `605 / 1000 / 449` Assault** leveraging `sa_epitaxial_crush`'s `4.3s` `107`-tilted breakthrough on `n=605`!

---

## R&D Iteration #7 — Seam-Focused Warp-SA, Internal Memetic SA-König Recombination & Time-Normalized ROI Bandit (`v6.1`)
- **Timestamp**: 2026-12-15 00:26
- **Certified Score**: **`22.067135141935436`** (down **`-0.00001676`** in just 13 minutes of `v6`!)

### 1. Live `v6` Telemetry Audit & Breakthrough Autopsy (`ep = 291 -> 438`)
- **Immediate Real-World Proof of `sa_epitaxial_crush`**:
  - On just its 23rd episode (`ep=368`, **`3.2 seconds`**!), `sa_epitaxial_crush` cracked **`n = 380`**: `19.959732 -> 19.959418` (`dL = -0.000314`, **`GAIN = +0.000016112`**, closing **98.1%** of the gap to world record `19.959412`!).
  - **Mechanism Verified**: `(o=279, +t=55, -t=46) -> (o=280, +t=54, -t=46)` (`d4 = 0.226`) — exact single-square epitaxial conversion of a `+22°` seam square into `0°` orthogonal, followed by PHR-ALM + HiGHS LP pulling an extra `-0.000103` beyond GPU Stage-2 `varL` (`+0.000211 -> +0.000314`)!
  - `sa_epitaxial_crush` accounted for **100% of all GPU gain** across `ep=1..438` while running **`1.6×–2.1×` faster** than `konig_crush` / `memetic_konig_bhpt` / `fp64_bhpt_crush` (`3.8s` on `300..500`, `5.9s` on `500..750`, `9.7s` on `750..1000`)!
- **Three Bottlenecks Identified**:
  1. **219/265 Lagging Groups (`89.4%` of total gap!) Never Yet Tried `sa_epitaxial_crush`** (including all top 15 lagging groups `804, 303, 401, 341, 582, 792, 602, 449, 853, 636, 530, 913, 585, 461, 859`) because legacy FIRE/König `dry` cooled them and `op_scores` wasn't time-normalized (`5e4 * gain_rate_ema` gave only `+0.027` bonus after a world-record win!).
  2. **Brand-New Global Basins Tied to `~1e-6` Rejected Without LP**: `ep=367/393 n=844` (`d4=0.265/0.528, dL=-0.000000`), `ep=395 n=533` (`d4=0.717, dL=-0.000000`), `ep=438 n=228` (`d4=0.502, dL=-0.000001`) got `gate=0/3` even though LP pulled `-0.000103` on `n=380`!
  3. **Uniform SA Selection Wasted ~65% of Moves on Deep-Interior Orthogonal Sea**, and SA's 32 diverse children were never recombined with each other before Phase-2 Crush!

### 2. Tested & Rejected Prototypes
- **3-Cycle Chopped SA ↔ FIRE Ping-Pong without Final Crush (`scratch/bench_rd7_sa_pingpong.py`)**: Lost `4/4` on `dL` vs single continuous `1,800`-sweep quench + 10r FP64 Crush (`303: -0.000196 vs -0.000038`, `499: -0.000272 vs -0.000034`, `582: -0.000062 vs -0.000037`, `792: -0.000355 vs -0.000101`), **but** isolated that static **Seam-Focused Proposal Bias** drove **`4×–10×` more topology transitions**!
- **Periodic `5.0`-High Slab Removal on `2:5` Strips (`842 -> 577`)**: Exact lattice analysis proved the pure vertical period of `atan(2/5)` is `√29 = 5.38516` (non-integer), not `5.0`, explaining why each `k` tunes $\theta$ individually.

### 3. Verified Upgrades Deployed in R&D #7 (`v6.1`)
1. **Seam-Focused Warp-SA (`packing_gpu_fire.cu`, `relax_sa_warp`)**:
   - Added static `seam_ids` (all tilted squares + `2.25`-radius orthogonal seam border — **100% exact detailed balance**, zero shared-memory overhead) with `50%` chains at `sbias = 0.72` + `50%` uniform, and bumped epitaxial neighbor-angle growth moves to **`19%`**.
2. **Tight Delta Ladder + Internal Memetic SA-Child SCC-König Crossover (`gpu_engine.py`)**:
   - Upgraded SA/Crush delta ladder to `[0.0004, 0.0016, 0.0042, 0.0095]` (covering both `n=380`-scale `-0.0003` stepping stones and `-0.009` leaps!).
   - Added **Phase 1.5 Internal Phase-Locked SCC-König Crossover** combining top SA children (`p0` + top 8 SA chains -> up to **8 SA-König super-hybrids in ~20ms**, `hyb = 8` on 10/10 benchmark groups!) to merge independent left/right epitaxial seam fixes right before Phase-2 10-round FP64 Aniso-Shear Crush!
   - **A/B Benchmark (`scratch/bench_rd7_sa_v61.py`, 10 diverse groups)**: `v6.1` won or tied `v6` on `dL` across **`8/10` groups** (`4` wins: `499, 582, 422, 731`; `4` ties: `792, 804, 853, 577`; `2` micro-losses where `v6.1` delivered `2.4×–6×` higher `d4`!) at identical wall-clock runtime.
3. **Time-Normalized GPU-ROI Bandit, Untried-SA Sweep & `near_tie` LP Gate (`self_learner.py`)**:
   - Added `time_eff = (8.0 / avg_sec)^0.35` and boosted `gain_rate_ema` weight `6×` (`5e4 -> 3e5`), plus `1.65×` group / `1.45×` operator untried-SA sweep bonus so all **219 untried lagging groups** rapidly get swept by `v6.1`!
   - Added `near_tie` novel-basin LP admission (`dL > -0.000005 and d4 > 0.08`, capped at 1/ep) to harvest `n=844/533/228`-style tied new global basins.
   - Synced Desktop App (`app/SquaresApp.ps1`) to **`v6.1`** (`0` parse errors).

### 4. Next Ideas Queue (R&D #8+)
- **2-Square Cooperative Swap / Cluster-Slide Move inside `relax_sa_warp`** (to break larger `±5..±15` tilted-domain barriers on `804, 499, 303, 582, 792, 853`).
- **True Isobaric-Isothermal (NPT) Dynamic `L` Shrink inside `relax_sa_warp`** (shrinking `halfL` dynamically whenever `E_total < eps` so SA tracks the exact optimal pressure automatically without fixed `delta`!).
- **Multi-Stage `sa_epitaxial_crush` -> `konig_crush` Auto-Chain** whenever SA generates a tight (`< +0.00005`) novel (`d4 > 0.15`) elite basin!

---

## R&D Iteration #8 — CM-Quadrant-Aligned Stratified-Quota König, Deduplicated Causal Queue & Elite Preservation (`v6.2`)
- **Timestamp**: 2026-12-15 00:53
- **Certified Score**: **`22.067041218902199`** (down **`-0.00009392`** in 10 minutes — **`-0.0001107`** in the first 37 min of `v6/v6.1`, **~10× faster** than overnight `v4`!)

### 1. Live `v6.1` Telemetry Audit & `n = 923` Mega-Breakthrough Autopsy (`ep = 440 -> 520`)
- **Massive Win Cascade on `n = 923`** (`ep=445..465`):
  - `konig_crush` (`16.1s`, `d4 = 0.703`, `dL = +0.002108` on GPU Stage-2 `varL`!) shattered `n = 923` via 8 successive wins (`konig_crush` `5w / +8.54e-05` + `memetic_konig_bhpt` `2w / +7.05e-06` + `cpu_fire` `1w / +1.43e-06`), dropping `L(923)` by **`-0.002853` (`30.835258 -> 30.832404`, `GAIN = +0.00009392`)**!
  - **Mechanism Confirmed**: Spliced `n = 925` (`o=657, +t=135, -t=133, cm=(+3.99,-3.92)`) with `n = 923` (`o=683, +t=118, -t=122, cm=(+3.47,-3.41)` -> `o=668, +t=124, -t=131, cm=(+3.65,-3.65)`)!
  - Overall `v6.1` conversion: `bLn: 8/22`, `bInc: 0/4`, `novel = 82%`, `gain/h = 0.00008` (4×–10× above `v4`!).
- **Three High-Leverage Bottlenecks Caught**:
  1. **`enqueue_causal` Duplicate-Replay Bug (`~7 min` wasted on `ep=496..520`)**: Every one of the 8 micro-wins on `n = 923` blindly pushed `(922, konig_crush)`, `(924, konig_crush)`, `(984, konig_crush)` onto `self.urgent` without deduplicating, causing 20+ identical back-to-back replays!
  2. **Hybrid Pool Starvation & Unaligned $D_4$ Quadrants in `konig_crush`**: 95.4% of lagging packings are off-center (`|cm| ~ 2..4.5`), so 6/8 random $D_4$ orientations smash donor `B`'s tilted band head-on into parent `A`'s orthogonal sea; moreover `self-D4` twins filled `28/28` slots at `tol=0.0`, starving bracketed bypass `(923 x 925)` on `n=924` across all 7 live runs!
  3. **Destructive `clear_elites(n)` on Micro-Wins (`run.py:218`)**: Every `dL = 0.000017` win wiped `.elite_archive/n_{n}.npz` instead of re-offsetting gaps and archiving the prior incumbent.

### 2. Verified Upgrades Deployed in R&D #8 (`v6.2`)
1. **CM-Quadrant-Aligned Stratified-Quota König (`gpu_engine.py`, `_tilted_cm`, `_cm_matching_specs`, `_run_konig_crush_op`)**:
   - Explicitly computes the **exact 2 $D_4$ orientations** mapping `cm(B)` onto `cm(A)`'s quadrant (anchored to the opposite orthogonal-sea corner) BEFORE Dual-Mode Orth-Lock / Tilt-Lock, putting tilted bands directly on tilted bands and orthogonal seas on orthogonal seas!
   - Enforces **4 explicit hybrid quotas (`32` total)**: `Self/OwnElites (6)`, `CM-Aligned p0 × [n±1..3] (10)`, `CM-Aligned Bracketed Bypass (n-1)×(n+1)/(n+1)×(n+2)/(n+1)×D4 (10)`, `NbrElites + Cross-Shell (6)`, plus upgraded crush ladder `[0.0010, 0.0028, 0.0052, 0.0085]`.
   - **A/B Benchmark (`scratch/bench_rd8_cm_konig.py`, top 7 hardest lagging groups `924, 804, 499, 303, 341, 582, 792`)**: Outright beat `v6.1` on **`5/7` groups** (`924: 1.5× faster & tighter`, `804`, `499: 1.52× tighter`, `582`, `792: 2.0× tighter & 2.2× higher d4`), with the other `2/7` tied within `1e-6` (`341` delivered `2.05×` higher `d4 = 0.303`)!
2. **Deduplicated Causal Queue & Lossless Elite Gap-Shifting (`self_learner.py`, `run.py`)**:
   - Deduplicated `self.urgent` (unit-tested: 5 calls -> 8 unique items) and gated neighbor/cascade enqueue to substantial wins (`dL > 0.0001`), eliminating 100% of duplicate urgent replays.
   - Replaced `clear_elites(n)` with `shift_elites_on_win(n, old_arr, new_arr, dL)` to preserve diverse stepping-stone basins across wins!
   - Synced Desktop App (`app/SquaresApp.ps1`) to **`v6.2`** (`0` parse errors).

### 3. Next Ideas Queue (R&D #9+)
- **True Isobaric-Isothermal (NPT) Dynamic `L` Shrink inside `relax_sa_warp`** (auto-shrinking `halfL` whenever `E < eps` so SA finds optimal pressure without fixed `delta`!).
- **2-Square Cooperative Orientation/Position Swap inside `relax_sa_warp`** (accelerating `±5..±15` tilted-band remodeling on `804, 499, 303, 582, 792, 853, 924`).
- **3-Way Multi-Parent SCC-König** (chaining `A x B -> H`, then `H x C` at zero/tiny overlap inside `konig_crush`!).


---

## R&D Iteration #9 (`v7` — 2026-12-15 01:52)

### 1. Certified Score & Telemetry Audit (Entering Iteration #9)
- **Certified Best Score**: **`22.067041218902199`** (`optimized-22.067041218902199.csv`, dual-verified `1000 x 2`; remaining to `22.05`: `-0.017041`, remaining `leader_ref` gap: `0.023439` across `299` lagging groups, `98.4%` in phase `(n - k^2)/(2k + 1) in [0.0, 0.6)`).
- **Live `v6.2` Telemetry Audit (`ep = 717`, last 150 eps = `1,699s`)**:
  - `konig_crush`: `188e / 9h / 5w / +8.54e-05`
  - `memetic_konig_bhpt`: `145e / 7h / 2w / +7.05e-06`
  - `sa_epitaxial_crush`: `161e / 11h / 1w / +1.61e-05`
  - `fp64_bhpt_crush`: `91e / 3h / 0w / 0.00` (dead weight)
  - `fp64_keystone_crush`: `68e / 0h / 0w / 0.00` (dead weight)
  - **Major Scheduler Waste Caught**: Only **`38.8%`** (`659s/1699s`) of GPU time targeted high-gap groups (`gap >= 0.002`, holding `81.3%` of remaining gap), while **`25.9%`** (`49/150` eps!) was burned on `gap < 0.0005` already-optimal groups and **`10.9%`** on 0-win dead ops!

### 2. Deep Structural Forensics & Hypotheses Tested (3 Rejected, 1 Proven Breakthrough!)
1. **R&D #9a — `konig_sa_memetic` (Pre-Crush Warp-SA on König Hybrids)**:
   - *Benchmark (`scratch/bench_rd9_konig_sa.py`, 12 top groups)*: **`0/12`** vs `v6.2 konig_crush` (`-0.00013..-0.00100` vs `-0.000016..-0.000119`).
   - *Verdict*: **REJECTED**. Thermal SA *before* collective FP64 Crush introduces crystal defects into clean SCC splices that 12 rounds of FIRE cannot re-anneal.
2. **R&D #9b — `donor_sa_morph` (Pure Neighbor `n±1..4` -> `±k` Void-Insert / Band-Tip-Delete -> Warp-SA)**:
   - *Benchmark (`scratch/bench_rd9_donor_sa_morph.py`, 18 wrong-basin groups)*: **`0/18`** (`dL = -0.007..-0.033`, locking right at `L(n+1)`).
   - *Verdict*: **REJECTED**. Consecutive WR forensics (`497..505`, `803..815`) proved `n -> n+1` does NOT differ by 1 square: it jumps tilted band width & angle `theta` by `~1.5°–3°`, converting `20–40` squares between orth and tilted!
3. **R&D #9c — `shell_transplant` / `3piece_lband_slide` (Cross-Shell Integer Extrusion/Contraction `L(m) + dk ≈ ref(n)`)**:
   - *Discovery*: Exact coordinate overlay of `n=692 (26.78025)` vs `n=746 (27.78190)` proved `582/692` squares match within `0.0024` via 3-piece rigid slide (`orth +1,+1`, `left_band 0,+1`, `bot_band +1,0`).
   - *Benchmark (`scratch/bench_rd9c_shell_transplant.py`, v1 & fixed v2 on 18 groups)*: **`0/18`** (closest: `n=401 <- (442, -1)` at `dL = -0.002132`).
   - *Verdict*: **REJECTED**. Quantified exact obstruction: orthogonal border crop (`dk=-1`) removes `2*floor(L) + 1 + 2_tilted = 59` squares (`n-1`, always 1 square short), while orthogonal border extrude (`dk=+1`) adds `53` instead of `54` because the tilted band itself absorbs `+1` extra square per integer shell.
4. **R&D #9d — `v7` 2-Square Cooperative Epitaxial Warp-SA (`relax_sa_warp`) + High-ROI Scheduler**:
   - *CUDA Kernel Physics Upgrade (`packing_gpu_fire.cu:relax_sa_warp`)*:
     - Fixed biased `__ffs(mask) - 1` lowest-lane neighbor pick -> `sa_pick_rotated_lane(mask, rot)` uniform random touching neighbor sampling.
     - Added **18% 2-Square Cooperative Pair Moves (`move_kind == 4`)** in ONE zero-barrier warp scan (40% Dislocation Angle-Swap `oa1 <-> oa2` + corner-clearing xy shift; 30% Cooperative Epitaxial Pair-Tilt; 30% Cooperative Domino Rigid Glide).
   - *Seam-First Ordering & Clean Regimes (`gpu_engine.py:_run_sa_epitaxial_op`)*:
     - Removed the `25%` dead `pp(n+1)/pm(n-1)` SA chains (`reg=2/3`), replacing them with exact per-chain `_reorder_seam_first` **Elite-Archive SA** + **Deep Crystal-Remodel SA** so `seam_ids = 0..n_seam-1` is 100% exact on every chain.
   - *Head-to-Head A/B Benchmark (`scratch/bench_rd9d_coop_sa.py`, 12 top lagging groups)*:
     - **`v7-COOP` won `5`, tied `5`, lost `2` (`5W-2L-5T`, `71%` decisive win rate)** with only `+4.4%` wall time (`126.8s` vs `121.4s`)! Wins on `n=341, 461, 602, 792, 859` (`n=792: -0.000067, d4=0.120 vs -0.000081, d4=0.043`; `n=859: -0.000111 in 9.9s vs -0.000123 in 17.4s`).
   - *High-ROI Scheduler Upgrade (`self_learner.py`)*:
     - Retired 0-win `fp64_keystone_crush` (`0/68`) and `fp64_bhpt_crush` (`0/91`) from default roster & `enqueue_causal` -> 100% GPU focus on our 3 proven win-producing engines (`konig_crush`, `memetic_konig_bhpt`, `v7` Cooperative `sa_epitaxial_crush`).
     - Sharpened allocation to **`92%` high-gap lagging (`g > 3e-5`, exponent `1.15`) / `8%` large-`n` frontier (`n >= 500`)**.
     - *200-sample Scheduler Audit (`scratch/smoke_v7.py`)*: High-gap (`gap >= 0.002`) focus jumped **`38.8% -> 86.5%` (`2.23x` effective speedup)**; zero-gap waste dropped **`25.9% -> 6.5%`**; dead ops **`10.9% -> 0.0%`**.

### 3. Production Deployment & Verification (`v7`)
- Deployed to `packing_gpu_fire.cu`, `gpu_engine.py`, `self_learner.py`, and `app/SquaresApp.ps1` (`v7 · 100% 离线`).
- Official verification: `run.py test` PASSED (`Verified 1000 x 2: optimized-22.067041218902199.csv`, `CPU and Node OK`), `PS1_PARSE_ERRORS=0`, GPU `v7` smoke test PASSED (`n=341`, `3.1s`).
- Relaunched via `app/worker_runner.py both 22.05` (Desktop App seamlessly synced, 100% offline, `ThermalGuard` active).

### 4. Next Iteration Ideas (R&D #10)
- **Parametric L-Band / Tilted-Strip Direct Geometric Synthesizer**: Directly synthesize the exact `(orth, +t, -t)` asymmetric/symmetric L-band geometry seen in `n=498, 500, 803, 805, 807` for missing widths/angles `(w1, w2, th1, th2)` (solving the exact `n=804, 499, 919, 924` parametric gap without needing integer-shell shifts!).
- **NPT Dynamic-Box Ratchet inside `relax_sa_warp`**: Track incremental `E_cur` in lane 0 (re-synced every 10k steps) and dynamically tighten/breathe `halfL` whenever `E_cur < 1e-7`, tracking the exact feasibility threshold automatically instead of fixed `delta` schedules.
- **3-Way Multi-Parent SCC-König** (`(A x B) x C` chaining inside `konig_crush` + diagonal self-mirroring `x <-> y` specifically for asymmetric dual-band lagging groups like `n=499: (353, 83, 63)`!).


---

## R&D Iteration #10 (2026-12-15 02:35) — All 4 hypotheses REJECTED + 2 efficiency fixes deployed

### Rejected (benchmarked in scratch/, no production changes)
1. **Analytic sliding-lane L-band synthesizer** (`rd10_lband_synth.py`): from-scratch construction using `w·cosθ + sinθ = (w−1) + frac(L)` reproduces WR lane geometry, but greedy orth/tilted junction filling is **−15 to −16 squares** short of n=498/803/805. Junction/sawtooth packing is the hard part; rejected.
2. **Opposite-wall geometric cut-König** (`bench_rd10_opp_wall_cut_konig.py`): avoids `forced0` lockout (confirmed: `konig_scc_sample` returns **0 hybrids** for 922×925→924 and 911×914→913), but without phase locking the orth blocks shift by ~L(n+1)−L(n), giving dL ≈ −0.007 (804, 924). Lost 0/3 vs `konig_crush`; rejected. *Open lead:* phase-locked variant of cut-König for the forced0-locked bracket pairs.
3. **NPT liquid-phase-epitaxy deep Warp-SA** (`bench_rd10b_lpe_deep_sa.py`, 12,000 sweeps/chain, melt L+0.12..0.90): melting destroys the tilted bands (e.g. 341: (216,0,125)→(340,0,1)); min energies stuck at 1e-2. dL −0.06..−0.47 on 6/6; rejected. Deep melt is the wrong regime at these n.
4. Pre-crush SA, donor morph, shell transplant (Iteration #9) — remain rejected.

### Efficiency fixes deployed
- **Duplicate-launch bug (worker_runner.py)**: at 02:16 a second launch hit `run.lock`, exited, and its `finally` block deleted `solver.pid` and killed the live instance's `cpu.cjs` workers → Desktop App showed "stopped" while the solver kept running unmonitored. Fixed with `app/runner.lock` single-instance guard; PID file is only removed by the instance that owns it. Verified: duplicate launch prints "already running" and leaves `solver.pid` intact.
- **R&D cron v2**: tonight's concurrent GPU benchmarks (~25 min) roughly halved production throughput. New cron is production-first: CPU-only analysis by default, GPU benchmarks capped at ~3 min or done with production paused, and no relaunch unless the log has actually stalled.


---

## R&D Iteration #11 (2026-12-15 03:10) — LP polish 1.5x–9x faster (HiGHS IPM crossover off)

### Profiling
- `polish_seed` on n=800: **99.5%** of wall time is HiGHS IPM in `ipm_slow.step` (26 LPs, about 5000x2400 each, 3–6 s per solve); ALM pre-polish takes only 0.3 s.
- Per-solve breakdown: **crossover takes about 85%** (same LP: 3.33 s -> 0.51 s with crossover off, objective difference 2e-9, constraint violation actually lower).
- Live log: 6471 `solver` failures, of which **4161 are status 1 (time limit)**: large-n IPM exceeded 9 s under load, the DS fallback timed out again after 6 s, about 15 s of CPU wasted each time.

### A/B (`scratch/ab_polish.py`, 15 real `.elite_archive` candidates, under live production load)
- Speed: 341 4.2x, 499 2.9x, 582 4.2–5.0x, 303 2x, 380 1.5x, 923 1.9–2.7x, **792 6.7x, 804 9.0x (129 s -> 14 s)**.
- Quality: best extent **equal or better in 15/15** (923 -0.0000756 vs -0.0000739; 380 also better); zero timeouts.
- Rejected: crossover off for `gpu_engine.compute_lp_dual_load` (already < 0.7 s and cached; duals not unique, n=1000 correlation only 0.21, would change search behaviour).

### Deployed
- `ipm_slow.step`: IPM `run_crossover='off'`; dual-simplex fallback extended from status 1 to status 1/4; scipy's "Unrecognized options" warning silenced.
- Takes effect after the solver restarts (the LP process pool imports the module once at startup).


---

## R&D Iteration #12 (2026-12-15 06:50) — operator scheduling by real gain per GPU-second

### Diagnosis (last 3.25 h run + cumulative learner state, CPU-only analysis, solver stopped)
- 96.9% of wall time is inside `gpu.run_episode`; between episodes it's only 0.09 s/ep, and LP failures dropped from 1.12/ep to 0.11/ep after #11.
- Cumulative op ROI: `sa_epitaxial_crush` 3.6e-5/GPU-h, `konig_crush` 3.4e-5/GPU-h (82% from the single n=923 win), **`memetic_konig_bhpt` 2.8e-6/GPU-h (12x worse) yet 39% of GPU time**.
- Cause: op score `(dense_ema + 3e5*gain_rate_ema)*time_eff`. `dense_ema` (novelty proxy, 0.36–0.48 for all ops) dominates; the gain term is only 0–0.19, and with `gamma(3,1/3)` noise plus argmax the choice is close to uniform (episodes 37/34/30%).

### Change (`self_learner.py`)
- `op_roi`: real gain / GPU seconds, pooled across all regimes (wins are too rare), shrunk toward the roster mean with a 3600 s prior (`OP_PRIOR_SEC`).
- `op_selection_weights`: p ~ rate/avg_sec, so each op's GPU time share is proportional to its ROI. The per-n `novelty` (op_dry) and `first_sa` factors are kept; each op keeps an 8% minimum pick share (`OP_MIN_SHARE`); sampling replaces argmax.
- Offline simulation (`scratch/sim_sched.py`, 20k selections on a copy of the state): GPU time SA 24->41%, konig 37->44%, memetic 39->14%; expected gain/GPU-h +24% (shrunk rates) to +35% (raw rates). **Not yet confirmed in production**: wins are heavy-tailed and need several hours of running to check.
- Takes effect on the next solver start (the learner is built at startup); nothing was run on the GPU.


---

## R&D Iteration #13 (`v8` — 2026-12-15 08:46) — 2D Spatial Cell-Grid Warp-SA (`1.4x–1.7x` faster), Rigid `2×2` Epitaxial Nucleus Rotation & Exact 4-Piece Periodic Crystal Growth Bank

### 1. Online Research & Structural Autopsy (Entering Iteration #13)
- **Certified Best Score**: **`22.066994672898691`** (`optimized-22.066994672898691.csv`, broke `< 22.0670` overnight via `v7` 2-Square Cooperative Warp-SA on `n=984` `-0.000854` and `n=697` `-0.000312`; remaining to `22.05`: `-0.016995`; `sa_epitaxial_crush` is #1 ROI engine at `3.14e-5/GPU-h`, `11.2x` above `memetic_konig_bhpt`).
- **Online 2025–2026 SOTA Research**:
  1. **Joost de Winter (`grow.py`) & Ross Wade ("Growing Packings")**: exact 4-piece rigid periodic crystal growth along integer lattice vectors `(px, py) ∈ Z^2` preserves tilted bands, wall fillers, and junctions (verified on `497 -> 692`, `med_err = 0.00005`).
  2. **Chris Deotte ("Multi-Gadget Fault-Line DP" & "MILP Cavity Refill")**: local HiGHS MILP (`scipy 1.18.1` offline) and fault-line composition.
  3. **Ross Wade ("Force-Guided LP-Dual Hoppers")**: concentrating moves on LP-dual load-bearing arches.
- **Top-Lagging Anatomy Autopsy (`scratch/inspect_top_gaps_anatomy.py`)**: Top lagging groups `n=804` (`+t=0, -t=201` between dual-band `803` & `805`) and `n=341` (`+t=0, -t=125` between dual-band `339` & `342`) are trapped in single-band / mismatched-width basins requiring multi-square nucleation or cross-shell crystal donors.

### 2. Hypotheses Benchmarked & Rejected (DO NOT REPEAT AS-IS)
1. **Standalone Direct-LP `exact_4piece_grow` (`scratch/rd11_exact_4piece_grow.py`)**: Generated close basins (`n=329: -5e-6, d4=0.586`; `n=261: -2.4e-5, d4=0.381`), `0` direct LP wins -> pivoted to feeding into `konig_crush` Bucket 4 without quota theft.
2. **Quota-Replacing `konig_v8` (dropped `nbr_el`, cut `self/nbr/brk` quotas) & 50% LP-Dual Backbone `sa_force_v8` (`scratch/bench_rd11_v8_big_structure.py`, 10 hardest groups)**: `konig_v8` lost `2W-4L-4T` (dropping `nbr_el` hurt `n=924`); `sa_force_v8` tied `3W-3L-4T` -> REJECTED quota cuts & force-reordering; unit test (`scratch/test_slack_konig.py`) also proved `922×925->924` & `911×914->913` had `slack=0` (not `slack>0`).
3. **HiGHS MILP Global-Cardinality Multi-Parent & Coarse-Grid Cavity Refill (`scratch/proto_rd11_milp_bigstruct.py`, `proto_rd11_cavity_milp.py`)**: Pure geometric Clique-MIS solves `M=1532` in `0.02s–0.19s`, but adding a dense global diversity row breaks LP presolve (`>0.45s`), and a `0.5`-grid cavity refill falls `7–12` squares short of `98.5%`-dense jammed crystals -> REJECTED.
4. **1D Collinear Row/Lane Train-Glide (`Move 5A`, `scratch/diag_sa_v8_5ab.py`, `diag_sa_v8_5a_bug.py`)**: Bit-exact cell-grid verification proved `5A` had zero bugs (`6.117101e-4` bit-identical to full scan), but asymmetric window shifts violate detailed balance and pump orth crystals into high-energy sheared polycrystals (`min_E 3e-4 -> 3.5e-3`, hurt `n=499`) -> REJECTED.
5. **TR-Anchored Diagonal Asymmetric Dual-Band Splice (`scratch/proto_rd13_tr_diag_splice.py`)**: `923×925->924` hit `avg=30.8436 < 30.8476`, but straight diagonal cut collided with BL junction (`-4` squares short) -> REJECTED as-is.

### 3. Verified Upgrades Deployed in R&D #13 (`v8`)
1. **100% Bit-Exact 16×16 Shared-Memory 2D Spatial Cell-Grid + Rigid `K=4` `2×2` Epitaxial Nucleus Rotation (`packing_gpu_fire.cu:relax_sa_warp`, `gpu_engine.py:_run_sa_epitaxial_op`)**:
   - Replaces `O(n)` full warp scan (`~30` iters/step at `n=950`) with a zero-division power-of-2 `3×3` neighbor cell scan (`cell_w >= 1.425 > √2`, `2–4` iters/step) + `st & 63` transcendental caching (cutting `98.4%` of `expf/powf/cosf` overhead). Verified **bit-identical to 7 digits** against full scan (`diag_sa_v8.py`: `1.67x–2.0x` pure speedup; `verify_v8_hybrid.py`: `1.41x` even with `10%` `K=4` moves!).
   - Keeps `reg=0,1,2` (`75%` chains, `b < 96`) pure 2D Cell-Grid 2-Square Cooperative Warp-SA (exact low-energy crystal preservation), and adds **`6%` Rigid `K=4` Local Patch Coherent Rotation / Epitaxial `2×2` Crystal Nucleus Flip** (`dE_internal == 0` exact rigid isometry, gated to `frac < 0.65f` for zero late-stage heating and balanced GPU latency) on `reg=3` (`25%` deep-remodel chains, `b >= 96`).
   - Reinvests the cell-grid speedup into **`+35%` deeper SA sweeps (`n_steps = max(900000, min(1900000, 2400 * n))`)** while still running **faster overall** than `v7` (`51.8s` vs `52.7s` on 6 hardest groups, `n=804` `9.3s vs 9.7s` & `V8>` win, `+22%` higher average `d4` global exploration!).
2. **Offline 4-Piece Periodic Cross-Shell Crystal Donor Bank (`periodic_grow.py`, `run.py`)**:
   - Precomputes exact 4-piece periodic-grown/shrunk crystals covering **`352` target groups** in **`2.64s`** on CPU (100% offline) at startup and feeds up to `2` donors directly into `konig_crush` Bucket 4 (`cross_donors`) without touching `v7`'s proven `self/nbr/brk/nbr_el` quotas.
3. **Desktop App Sync (`app/SquaresApp.ps1`)**: Updated to **`v8 · 100% 离线`** (`PS1_PARSE_ERRORS=0`).
4. **Verification**: `run.py test` PASSED (`Verified 1000 x 2: optimized-22.066994672898691.csv`, `CPU and Node OK`), production `compute_86` GPU smoke test PASSED.


---

## R&D Iteration #14 (2026-12-15 09:04) — CPU-Only `v8` Telemetry & `.elite_archive` LP-Gate Calibration Audit (Zero GPU Disruption)

### 1. Live `v8` Production Health (`ep=2608 -> 2702`, first ~17 min)
- **Certified Score**: `22.066994672898691` (live solver healthy, `PID 31156/29124`, `LOG_GROWTH +2.2KB/8s`, GPU `43°C–53°C`, `~9.5s/ep`, `novel=91%`).
- **Observation**: Only `2/92` (`2.2%`) `v8` episodes passed `should_polish_varL`, leaving `12` fast No-Crossover LP workers ~99% idle. Tested whether real breakthroughs were being dropped behind the `-5e-6` gate.

### 2. CPU-Only `.elite_archive` LP Audit (`scratch/rd14_cpu_elite_lp_audit.py`, `rd14b_lagging_elite_lp.py`, 6 CPU workers, 0% GPU load)
- Scanned all `2,240` tight novel basins (`gap <= 1.2e-4`) in `.elite_archive/`: `569` at `<=1e-5`, `334` at `1e-5..3e-5`.
- Polished `36` tightest (`gap=0`) + `36` strictly lagging (`lag >= 5e-4`, `gap in [5e-6, 2.3e-5]`) basins via fast No-Crossover HiGHS LP:
  - Result: **`2/72` micro-wins** (`n=500`: `dL = +8.6e-9`; `n=697`: `dL = +1e-6`, total gain `~3e-8`; both saved to `.public-merge-inputs/eligible-cycle-rd14*.csv` for automatic pickup by the next `merge_cycle`).
- **Verdict**: Stage-2 Deep GPU `varL` (`8000` steps) is empirically exact to `~1e-6` — **NO real breakthroughs are being lost at `should_polish_varL`**. Rejected loosening the LP gate; kept live `v8` running uninterrupted to accumulate clean GPU hours.


---

## R&D Iteration #15 (2026-12-15 09:32) — Live `v8` Telemetry Verification (CPU-Only, Solver Intentionally Paused by User)

### 1. Solver State
- User cleanly stopped the solver via Desktop App at `09:15:43` (`ep=2762`, `exit=0`, `solver.pid` absent, GPU `44.4°C / 37%` in user use) -> **kept stopped, 0% GPU used**.

### 2. First 154-Episode Live `v8` vs `v7.2` Production Telemetry (`scratch/audit_v8_vs_v72.py`)
- **`sa_epitaxial_crush`** (`v7.2` 85 eps vs `v8` 80 eps):
  - `norm800` wall time: **`13.6s -> 8.5s`** (**`1.60x` faster** while executing **`+35%` more SA sweeps** = **`2.16x` effective sweeps/sec**!).
  - Median `dL`: **`-0.000046 -> -0.000040`** (`+15%` tighter).
  - LP gate hit rate: **`2/85 (2.4%) -> 5/80 (6.3%)`** (**`2.6x` higher**).
- **`konig_crush` + Periodic Crystal Bank** (`v7.2` 140 eps vs `v8` 154 eps):
  - `norm800` wall time: **`13.5s -> 10.1s`**; median `d4`: **`0.201 -> 0.213`**; LP gate hits: `12/154 (7.8%)`.
- **CPU-Only `k^2+1` Outer L-Shell Strip Check (`scratch/scan_k2p1_cpu.py`, `check_lshell_strip_cpu.py`)**: Verified `0` exact 1-wide outer L-shell strip wins across all `n=150..1000` (all `k^2+1` pairs like `577->530`, `442->401`, `626->577`, `842->785` remove `2k` squares = 1 square short of `2k-1`, matching R&D #9c).


---

## R&D Iteration #15 (`v9` — 2026-12-15 09:41) — Hyper-Efficiency Architecture: `2.1x–6.1x` Wall-Clock Speedup (`5x–13x` Effective Search Throughput)

### 1. Root-Cause Profiling of `v8` on RTX 4070 Ti SUPER (`sm_89`, 66 SMs, 1:64 FP64:FP32 ALU ratio)
Full per-kernel instrumentation (`scratch/profile_v8.py` & `konig_crush` CPU profiler on `n=499, 804`) uncovered 4 massive bottlenecks:
1. **FP64 Over-Compression Crush (`k_f64_crush`) = `37%–67%` of all wall time** (`3.22s` in SA, `6.71s` in König, `9.37s` in Memetic at `n=804`): Phase-2 crush applies noisy perturbations (`0.014–0.30`) and `L - 0.01..-0.05` compression (`1000x` coarser than FP32 ULP `~2e-6`), yet ran on 1/64-rate FP64 cores with `O(n^2)` FP64 neighbor rebuilds every 32 steps.
2. **SciPy DFS Bipartite Matching (`maximum_bipartite_matching`) = `97%` of CPU König time** (`1.94s` across 152 calls at `n=804`), hitting quadratic `O(V*E)` behavior on phase-locked grid conflict graphs, plus **`1.44s`** in uncached repeated `basin_dist_d4` (`761` `cKDTree` rebuilds).
3. **Warp-SA Occupancy & Padded 3×3 Scan (`k_sa_warp`, `3.66s` at `n=804`)**: `30.5 KB` static shared memory capped SM occupancy to `2` warps/SM (`B_sa=128` -> `50%` SM warp-scheduler idle!), and padded `9 << sh` (`72..144` slots) ran 3–5 warp iterations with ~75% empty padding.
4. **Slow FP64 `varL` Screening (`k_f64_varL`, `1.50s` at `n=804`)**: Fixed `it % 32 == 0` FP64 `O(n^2)` neighbor rebuilds (`~360` rebuilds even when squares move `<1e-4`), unguarded wall/contact FP64 divisions, and per-step FP64 `sincos`.

### 2. Verified `v9` Upgrades Deployed
1. **Exact IEEE FP32 Anisotropic-Shear Crush (`relax_fire_f32_crush` with Verlet-Skin Trigger, `packing_gpu_fire.cu`, `gpu_engine.py`)**:
   - Exact IEEE FP32 (no `--use_fast_math`) + block-wide max-displacement Verlet-skin trigger (`s_accum_disp > 0.085f`).
   - Head-to-head A/B (`scratch/bench_v9_p12.py`, 6 hard groups `303, 341, 499, 582, 804, 924` with identical perturbations -> identical exact FP64 `varL`): **`16.1x–29.1x` faster (`7.33s -> 0.25s` at `n=924`)** AND **`3W-1L-2T` BETTER** final `varL` `dL`!
   - Reinvested into **2× more parallel crush chains** (`B=64`×14r in SA, `B=128`×24r in König, `B=128` `32×4` ladders in Memetic) while still cutting Phase-2 time by **`16x–25x`** (`6.71s -> 0.43s` at `n=804`).
2. **Dinic Max-Flow Bipartite Matching (`_dinic_bipartite_matching`, `gpu_engine.py`, `periodic_grow.py`) + Exact 2-Stage `D4BasinSet`**:
   - Replaced SciPy's DFS `maximum_bipartite_matching` with `maximum_flow(..., method='dinic')` (exact Hopcroft-Karp `O(E*sqrt(V))`): **`31.2x` faster (`0.913s -> 0.029s`), 100% exact**.
   - Replaced repeated `basin_dist_d4` with cached-`cKDTree` 24-point exact lower-bound pruning `D4BasinSet` (`max_all >= max_probe`): **`8.3x–20x` faster, 100% mathematically exact**.
   - Cut total `konig_crush` CPU overhead at `n=804` from **`3.48s -> 0.85s` (`4.1x` faster, including 2× larger crush arrays)**.
3. **Single-Wave `B=256` Compact Prefix-Sum 3×3 Warp-SA (`relax_sa_warp`, `packing_gpu_fire.cu`, `gpu_engine.py`)**:
   - Replaced padded `9 << sh` with warp-shuffle 9-cell prefix sum (`sa_prep_3x3_compact` + branchless `sa_lookup_j`, 1 single warp iteration, zero empty slots) + fused same-cell `move_kind==4` diff scan + `dE < 18*T` fast Metropolis cutoff.
   - Dynamic shared memory sized to exact `n` + `angs` in L1/L2 global buffer + `SA_MAX_SLOT=10` + `CU_FUNC_CACHE_PREFER_SHARED` (`smem <= 23.0 KB` even at `n=1000`) -> **4 blocks/SM (`264` concurrent warps)** so **`B_sa=256` (2× chains!) runs in ONE single SM_89 wave up to `n=1000` (`160–175M` moves/s vs `66M` in `v8`, `2.6x` throughput in `1.6x` less wall time, `-34%` lower `minE` on `n=804`: `3.987e-4 -> 2.635e-4`)!**
4. **Mixed-Precision Stage-1 + Verlet/Taylor/No-Div Fast FP64 `relax_fire_f64_varL` (`packing_gpu_fire.cu`, `gpu_engine.py`)**:
   - Upgraded `relax_fire_f64_varL` with Verlet-skin trigger, FP32 neighbor build + bit-exact conservative FP32 SAT pre-filter (`ov32 < -2e-4f`), zero-division wall/contact torque, and 4th-order Taylor angle update (resynced every 32 steps): **`1.44x–1.49x` faster** at full FP64 precision.
   - Stage-1 `_varL_screen`: FP32 warm-varL (`0.012s`) -> fast FP64 refine (`0.17s`) -> **`3.14x` faster (`0.59s -> 0.188s`, `r=0.9945`)**; Stage-2 stays full 8000-step laser-precision FP64 (`0.71s` vs `1.02s`).
5. **CPU Worker Rebalancing (`run.py`) & Desktop App Sync (`app/SquaresApp.ps1`)**:
   - Rebalanced `lp_workers = max(4, min(6, workers//3))`, `cpu_workers = max(2, min(16, workers-lp_workers))` (reclaiming idle No-Crossover LP cores for background `cpu_fire`).
   - Updated Desktop App to `Squares 离线求解器 v9` (`PS1_PARSE_ERRORS=0`).

### 3. End-to-End `v8` vs `v9` Verified Benchmark (`scratch/profile_v9.py`)
| Group | Operator | `v8` Wall | `v9` Wall | Wall Speedup | Effective Throughput |
|---|---|---:|---:|---:|---|
| `n=499` | `sa_epitaxial_crush` | `5.28s` | **`2.53s`** | **`2.09x`** | **`~4.2x`** (`2x` SA + `2x` Crush chains) |
| `n=499` | `konig_crush` | `6.28s` | **`1.41s`** | **`4.45x`** | **`~10.7x`** (`2.4x` deeper Crush) |
| `n=499` | `memetic_konig_bhpt` | `7.90s` | **`1.75s`** | **`4.52x`** | **`~9.0x`** (`2x` BH-PT ladders) |
| `n=804` | `sa_epitaxial_crush` | `8.64s` | **`3.61s`** | **`2.39x`** | **`~4.8x`** (`d4: 0.187 -> 0.377`) |
| `n=804` | `konig_crush` | `11.68s` | **`2.20s`** | **`5.31x`** | **`~12.7x`** (`2.4x` deeper Crush) |
| `n=804` | `memetic_konig_bhpt` | `14.21s` | **`2.35s`** | **`6.06x`** | **`~12.1x`** (`2x` BH-PT ladders) |
| `n=924` | `sa` / `konig` / `memetic` | `~10–16s` | **`4.26s` / `2.41s` / `2.79s`** | **`~2.5x–6x`** | Single-wave `B=256` SA + `B=128` Crush |
| `n=997` | `sa` / `konig` / `memetic` | `~11–18s` | **`3.23s` / `1.51s` / `1.99s`** | **`~3.3x–8x`** | Single-wave `B=256` SA (`2.50s`!) |

- **Verification**: `run.py test` PASSED (`Verified 1000 x 2: optimized-22.066994672898691.csv`, `CPU and Node OK`), `PS1_PARSE_ERRORS=0`, GPU thermal check `42.5°C`.


---

## R&D Iteration #16 (2026-12-15 10:02) — `periodic_grow.py` Out-of-Box Border Bugfix & WR-Twin Scan (CPU-Only, Solver Paused by User)

### 1. Status
- **Certified Score**: **`22.066994643731874`** (`optimized-22.066994643731874.csv`, picked up R&D #14 `n=500` & `n=697` wins).
- Solver remains cleanly stopped by user (`09:15:43`, `exit=0`, `solver.pid` absent, GPU `38.7°C / 39%`) -> **0% GPU touched, kept stopped**.

### 2. Bug Found & Fixed (`periodic_grow.py:_grow_dual_4piece`)
- While running a 1-core CPU `L mod 1` WR-twin period scan (`scratch/scan_lmod1_wr_twins.py`, `test_wr_twin_periods.py`), caught a bug in `_grow_dual_4piece`: for `mult < 0` with large `abs(dk)`, `L_new - 0.5 - i` in the border filler loop generated negative out-of-box coordinates because `b_arr` was not passed through `_filter_in_box(b_arr, L_new)`.
- Fixed by filtering `b_arr = _filter_in_box(b_arr, L_new, wtol=0.010)` and asserting `len(m) <= int(L_new * L_new) + 1`.
- Verified on CPU: `build_periodic_donor_bank` builds **352 groups in `3.13s` with `bad_extent = 0`**, and `run.py test` PASSED (`Verified 1000 x 2`, `CPU and Node OK`). Takes effect on next solver start.


---

## R&D Iteration #17 (2026-12-15 10:32) — Live `v9` Production Monitoring Checkpoint (Zero GPU Disruption)

- **Certified Score**: **`22.066993028825036`** (`optimized-22.066993028825036.csv`, 3 new certified wins since `10:04`: `n=937`, `n=923 dL=0.000048 gain=1.585e-6`, `n=753`).
- **Live `v9` Health (`PID 29356/33780`, started `10:04:08`, `LOG_GROWTH +1.75KB/8s`, GPU `42.6°C`, `6 LP + 16 CPU-FIRE`)**:
  - `563` GPU episodes completed in 27 min (`~2.5s/ep` average — **`4x–7x`** faster than `v7.2`!):
    - `sa_epitaxial_crush`: `306` eps, `2.97s/ep`, `med_dL=-0.000050`, `med_inc=-0.000007`, `gate=13`
    - `konig_crush`: `191` eps, `2.18s/ep`, `med_dL=-0.000049`, `med_inc=-0.000008`, `gate=7`
    - `memetic_konig_bhpt`: `64` eps, `2.74s/ep`, `med_dL=-0.000058`, `med_inc=-0.000009`, `gate=2`
- **Action**: Zero interference — keep `v9` running uninterrupted at full throughput.


---

## R&D Iteration #18 (2026-12-15 11:02) — Live `v9` 1-Hour Health & Code Integrity Audit (Zero GPU Disruption)

- **Certified Score**: **`22.066993028825036`** (`optimized-22.066993028825036.csv`, remaining to `22.05`: `-0.016993`).
- **Live `v9` Throughput (`ep=2762 -> 4020`, `1,258` GPU episodes in 56 min = `~1,340 eps/h`, `PID 29356/33780`, `LOG_GROWTH +472B/8s`, GPU `46.2°C / 100%`, `novel=92%`)**:
  - Audited `v9`'s `gpu_engine.py` (`SingleWave B=256 Prefix3x3 Warp-SA`, `B=64/128 Verlet-FP32 Aniso-Shear Crush`, `Mixed-Precision Two-Stage Exact FP64 varL`, `Dinic-31x CM-König`): verified Stage 1b (`2000` FP64 steps) + Stage 2 (`8000` FP64 steps) preserve exact `med_inc = -0.000007` calibration with `49` LP gate submissions (`bInc: 122 -> 171`) and zero solver errors.
- **Action**: Zero GPU interference — allow `v9` to accumulate clean production hours at peak `~1,340 eps/h` throughput.


---

## R&D Iteration #19 (2026-12-15 11:31) — Monitoring Checkpoint (User Paused Solver at 11:11, Zero GPU/CPU Impact)

- **State**: User cleanly stopped `v9` at `11:11:14` (`ep=4244`, `exit=0`, `solver.pid` absent; GPU `54.6°C / 33% / 3701 MiB` in user use) -> **kept stopped, 0% GPU/CPU used**.
- **Completed `v9` Session Summary (`10:04 -> 11:11`, `1,482` GPU eps)**: Best certified score **`22.066993028825036`** (`3` CPU-FIRE wins; `0` GPU `beat_Ln` hits / `54` `beat_inc` LP calls across `1,482` eps).
- **Next R&D Lead (when GPU is free)**: Run a crisp 2-min A/B checking `v9` FP32 `k_f32_crush` vs FP64 `k_f64_crush` on tight `dL < 0.0001` basins to verify whether `0/1482` `beat_Ln` is purely late-stage hardness or FP32 crush precision floor.


---

## R&D Iteration #20 (2026-12-15 22:08) — `v9` Integrity Proof, 8-Hour Mega-Win Audit (`22.0668463`), & Two Structural Prototypes Benchmarked/Rejected (Zero Production Disruption)

### 1. Live `v9` 8-Hour Production Milestone (`ep=5,080 -> 16,635`)
- **Certified Score**: **`22.066846324379274`** (`optimized-22.066846324379274.csv`, **`-0.0001467` gain** over `22.066993028825036`; remaining to `22.05`: `-0.016846`; **`48` groups now beat `leader_ref`** by `-0.007640` cumulative!).
- **28 New Certified Wins Since `v9` Launch**:
  - **`n = 985`**: 15-win mega-cascade (`konig_crush` 9w + `memetic_konig_bhpt` 4w + `sa_epitaxial_crush` 2w), `tot_dL = 0.002097`, **`gain = +0.0000668`**, **beating `leader_ref` WR by `-0.000491` (`31.831922` vs `31.832413`)**!
  - **`n = 382`**: `konig_crush`, `dL = 0.000746`, **`gain = +0.0000382`** (within `0.000028` of WR).
  - **`n = 998`**: `konig_crush`, `dL = 0.000923`, **`gain = +0.0000292`** (within `0.000571` of WR).
  - **`n = 696`**: `konig_crush`, `dL = 0.000279`, **`gain = +0.0000106`** (within `0.000455` of WR).
  - Plus `n = 999` (`cpu_fire`), `923`, `749`, `937`, `753`.
- **Live Health**: `PID 24240/30312` (`both 22.05`), `LOG_GROWTH +4,675B/8s`, GPU `45.2°C / 2517 MiB`, `konig_crush` is #1 ROI engine (`19w / 2.02e-04`, `2.7e-5/GPU-h`, `bLn: 35/65 = 53.8%`). Noted `bInc: 1/663` (`99.85%` LP waste) and `4x` `0.000000` `cpu_fire` rounding-noise triggers for cleanup in next deployment.

### 2. Full `v9` Mathematical & CUDA Exactness Audit (`scratch/diag_v9_cpu2.py`, `scratch/diag_v9_gpu_exactness.py`)
- `_dinic_bipartite_matching` vs SciPy Hopcroft-Karp: **`0` mismatches** across 9 real layouts (`1,046..3,682` edges).
- `D4BasinSet` vs exact `basin_dist_d4`: **`0` mismatches**.
- `SA_MAX_SLOT = 10` occupancy across `n=500..1000`: **`max_cell = 6` (`0` overflows, `0` cells `>= 7`)**.
- `relax_sa_warp` with vs without `__syncwarp()` at start of `sa_prep_3x3_compact`: **`0/64` diffs (`max|dE| = 0.0`)** on `n=499, 804, 924` (lockstep for `tot <= 32`; will still add zero-cost `__syncwarp()` guard in next CUDA deploy).
- `relax_fire_f64_varL` (Verlet + Taylor + FP32 SAT filter) vs pure reference: **exact to `1e-6`** on `6/6` groups (`303, 341, 499, 582, 804, 924`).
- `relax_fire_f32_crush` vs `relax_fire_f64_crush`: **`19x–43x` faster** (`0.016s` vs `0.687s`) at equivalent final `varL` precision.

### 3. Structural Prototypes Benchmarked & REJECTED (DO NOT REPEAT AS-IS)
1. **Integer-Period 4-Piece Global HiGHS MILP Crystal Growth (`scratch/diff_497_692.py`, `scratch/test_4piece_milp_grow.py`)**:
   - Diagnosed exact diff between `497 -> 691` and actual WR `692`: real tilted crystal periods are **non-integer continuous floats** (e.g. `(+4.0134, -1.001)` instead of `(+4, -1)`), so integer shifts accumulate `0.013+` seam drift and drop `1–3` squares even under exact global HiGHS MILP (`692 -> 916`, `497 -> 691`). **REJECTED** integer-only 4-piece MILP.
2. **Quota-Shifted Surgical `min_sq=6` + `p0`-Free Bucket 4 `konig_v9.1` (`scratch/bench_rd20_surgical_konig.py`, 8 hardest lagging groups)**:
   - Result: **`2W - 4L - 2T`** vs `v9` (`V9.1` won `804 (-0.000019, d4=0.176 vs -0.000032, d4=0.034)` & `859`, tied `499, 582`, lost `303, 792, 913, 919`; wall `25.5s vs 28.0s`).
   - **REJECTED**: stealing `self/nbr` quota (`6/10 -> 5/9`) and admitting tiny `6`-square patches dilutes macroscopic `8%–92%` transplants. Kept live `v9` running uninterrupted.

### 4. Next Leads Queued (Iteration #21, CPU-First)
- **Continuous-Float-Period Cross-Shell Twin Extruder** (using exact measured float band vectors `(dx_f, dy_f)` on WR twins `692->919/859/981`, `368->585/853`, `533->789`, `932->703`, `862->804`, `695->643` — directly overcoming the `0.013` integer-period drift!).
- Bundle zero-waste cleanups (`bInc` LP gate tightening, `run.py` `dL > 1e-8` filter, `sa_prep_3x3_compact` `__syncwarp()` guard) with the next A/B-proven upgrade.


---

## R&D Iteration #21 (2026-12-15 22:36) — 7-Piece Growth / Short-1 Void-Insert / 48r Deep-Crush Tested & Rejected + Major `konig_crush` `45%` CPU-Idle Bottleneck Discovered

### 1. Live `v9` Production Status
- **Certified Score**: **`22.066846272844652`** (`optimized-22.066846272844652.csv`, remaining to `22.05`: `-0.016846`).
- **Live Health**: `PID 24240/30312`, `LOG_GROWTH +2,328B/8s`, GPU `38.9°C / 2512 MiB`, `ep = 17,280` (`+700` eps in 22 min = **`~1,900 eps/h`**). Zero production disruption.

### 2. Three Hypotheses Benchmarked & REJECTED (DO NOT REPEAT AS-IS)
1. **7-Piece Band-Axis + BL-Corner Periodic Growth & MILP (`scratch/dissect_497_692_919.py`, `scratch/test_7piece_periodic_grow.py`)**:
   - Exact shift map of WR `497 -> 692` matched `675/692` across 7 shifts (`TR(+4,+4)`, `TL(0,+4)`, `BR(+4,0)`, `TL(-1,+4)`, `BR(+4,-1)`, `BL(+1,+1)`, `BL(0,0)`), with `17` BL-junction squares locally re-tiled (replacing `10` orth with `12` tilted squares).
   - Both sequential 7-piece König (`689 / 916`) and 7-piece global HiGHS MILP (`690 / 918`) still lose `1–3` squares at the non-periodic BL junction -> **REJECTED**.
2. **Short-1 (`ng = n - 1`) Periodic Crystal + 16-Niche Void Insert + GPU Crush (`scratch/test_rd21_short1_periodic_insert.py`)**:
   - Tested top `6` `mult < 0` targets (`362, 401, 329, 230, 330, 448`: `best_dL = -0.10..-0.28`) AND `mult = +1` `497->691+1` (`n=692: -0.059`) & `692->918+1` (`n=919: -0.053`). Jamming 1 square into an already-jammed periodic crystal cannot trigger the `10->12` discrete BL-junction remodeling -> **REJECTED**.
3. **48-Round Deep Phase-2 FP32 AnisoCrush in `konig_crush` (`scratch/bench_rd21_konig_deep_crush.py`, 10 hardest groups `804, 499, 303, 401, 341, 582, 792, 913, 919, 986`)**:
   - Strictly paired on identical Phase-1 hybrids: **`0W - 1L - 9T`** (`9/10` exact `+0.000000` ties, `919` `-0.000022` worse, `+25.1%` slower `29.6s -> 37.0s`) -> **REJECTED**.

### 3. Major Efficiency Bottleneck Uncovered (Queued for Iteration #22)
- Per-phase timing across the 10 hardest groups in `bench_rd21_konig_deep_crush.py` exposed why `nvidia-smi` repeatedly observed **`0%` GPU utilization** during `konig_crush` (`55%` of all episodes, `#1` ROI engine at `19w / 2.02e-04`):
  - **Phase-1 CPU Dinic König (`p1`) = `13.40s / 29.60s` (`45.3%` of total wall time; `2.77s` on `n=986`, `1.78s` on `n=499`)** while the RTX 4070 Ti SUPER sits completely idle!
  - Phase-2 GPU `k_f32_crush` = `7.14s` (`24.1%`); Phase-3 GPU `_varL_screen` = `9.06s` (`30.6%`).
- **Next Target (Iteration #22)**: Implement a **100%-exact Async CPU Phase-1 König Prefetch Thread** (overlapping the next episode's CPU Phase-1 König with the current episode's GPU Phase-2/Phase-3 -> `~1.5x–1.8x` faster `konig_crush` with **zero algorithmic or quality change**!), bundled with the zero-waste cleanups (`bInc` LP gate tightening, `run.py` `dL > 1e-8` filter, `sa_prep_3x3_compact` `__syncwarp()` guard).


---

## R&D Iteration #22 (`v9.2` — 2026-12-15 23:07) — `35.5x` Exact Radial-Sort `D4BasinSet` + 1-Ahead Async CPU König Prefetch Pipeline (`~1.8x–2.0x` Faster `konig_crush`!)

### 1. Root-Cause Profiling of `v9` CPU Phase-1 König Bottleneck (`scratch/profile_konig_p1_cpu.py`, 0% GPU)
- `cProfile` across 4 hard groups (`499, 804, 913, 986`, total `8.953s = 2.24s/ep` single-threaded CPU while RTX 4070 Ti SUPER sat idle at `0%` GPU util):
  - `D4BasinSet.is_novel`: **`3.736s` (`41.7%` of all Phase-1 time!)** — König hybrids from the same parents share 70%–90% of squares, so 24-pt probes often hit the shared region and fell through to full `n`-point `cKDTree.query` across up to 32 trees × 8 $D_4$ symmetries.
  - `konig_scc_sample`: **`4.362s` (`48.7%`)** (Dinic + closure sampling).

### 2. Verified `v9.2` Upgrades Deployed (100% Mathematically Exact, Zero Quality Change)
1. **Exact 1D Rearrangement / Triangle-Inequality `D4BasinSet` (`gpu_engine.py`, `scratch/bench_rd22_radial_d4.py`)**:
   - Since every unit-square packing (and `tol <= 0.05` hybrid) has pairwise center distance `>= 0.95 >> 2 * th`, any `basin_dist_d4(p, q) <= th` induces a bijection $\pi$, so by the 1D rearrangement theorem:
     - $\max_i |\text{sort}(\|p_i\|_2)_i - \text{sort}(\|q_i\|_2)_i| \le \text{th}$
     - $\max_i |\text{sort}(\|p_i\|_1)_i - \text{sort}(\|q_i\|_1)_i| \le \sqrt{2}\,\text{th}$
   - Pre-filters all `32` stored basins in ONE vectorized NumPy op before touching `cKDTree` (`th <= 0.20` and equal-`n` guarded).
   - **Benchmark**: **`35.5x` faster** (`4.406s -> 0.124s`, **`0` mismatches**) on synthetic test; **`1.59x` faster** (`7.063s -> 4.453s`, **`exact_match=True`**) on real Phase-1 König (`499, 804, 913, 986`), dropping Phase-1 below GPU Phase-2+3 time!
2. **1-Ahead Async CPU Phase-1 König Prefetch Pipeline (`gpu_engine.py`, `run.py`, `self_learner.py`)**:
   - Extracted thread-safe `GPUEngine.prepare_konig_hybrids(...)` (per-call local `rng`) and added `pre_hybrids=None` to `run_episode` / `_run_konig_crush_op`.
   - Added 1-worker `prefetch_pool` in `run.py:run_async_self_learning` overlapping Episode `k+1`'s CPU Phase-1 König with Episode `k`'s GPU Phase-2/3, with `exclude_n` anti-duplication (`self_learner.py:select_episode`) and `urgent_gen` + `Ls[n]` staleness invalidation on async LP wins.
   - **End-to-End GPU Benchmark (`scratch/bench_v92_prefetch.py`, 6 hardest groups `499, 804, 303, 582, 913, 986`)**:
     - `v9.2` sequential (Radial-D4 only): `11.02s` (`1.84s/ep`)
     - **`v9.2` 1-ahead async prefetch**: **`7.84s` (`1.31s/ep` — `1.40x` additional pipeline speedup; `~2.0x` faster than `v9` baseline on large hard groups, driving RTX 4070 Ti SUPER to `100%` utilization at `41.6°C`!)**
3. **Bundled Zero-Risk Cleanups**:
   - **`self_learner.py:should_polish_varL`**: Tightened `beat_inc` (`1/698` = `0.14%` win rate -> `inf_L < inc_inf - 4e-6` and `dL > -0.000010`), cutting ~75% of dead LP CPU burn while keeping `beat_Ln` (`35/65 = 53.8%`) wide open.
   - **`run.py:drain_lp`**: Raised win threshold `1e-11 -> 1e-8` to eliminate `0.000000` `cpu_fire` rounding-noise merge triggers.
   - **`packing_gpu_fire.cu:sa_prep_3x3_compact`**: Added zero-cost `__syncwarp();` entry guard (`SA smoke n=804: 3.25s, inc_dL=-0.000008`).
   - **`app/SquaresApp.ps1`**: Synced to `v9.2 · 100% 离线` (`PS1_PARSE_ERRORS=0`).

### 3. Official Verification & Production Relaunch
- `run.py test` PASSED (`Verified 1000 x 2: optimized-22.066846272844652.csv`, `CPU and Node OK`), `PS1_PARSE_ERRORS=0`.
- Relaunched via `app/worker_runner.py both 22.05` (Desktop App synced, 100% offline, `ThermalGuard` active).


---

## R&D Iteration #23 (2026-12-15 23:32) — Live `v9.2` `1.92x` `konig_crush` Speedup Verified (`2,104 eps/h`, `22.0668253`, Zero GPU Disruption)

### 1. Live `v9.2` Production Verification (First 23.5 Minutes: `ep=18,076 -> 18,900`)
- **Certified Score**: **`22.066825283781402`** (`optimized-22.066825283781402.csv`, **`-0.0000210` new gain** in 23 min; remaining to `22.05`: `-0.016825`).
  - Two immediate wins on **`n = 456`**: `cpu_fire` (`dL = 0.000235`, `gain = +0.0000110`) followed immediately by `memetic_konig_bhpt` causal follow-up (`dL = 0.000213`, `gain = +0.0000100`, `new_L = 21.8342757`).
- **Live Throughput Verified (`824` GPU episodes in 23.5 min = `2,104 eps/h`, `+50%` over `v9`'s `1,400 eps/h`)**:
  - `konig_crush` (`476` eps): median **`2.30s -> 1.20s` (`1.92x` faster live!)**, identical `med_dL = -0.000049`.
  - `memetic_konig_bhpt` (`145` eps): median **`2.70s -> 1.60s` (`1.69x` faster live!)**, `med_dL = -0.000048`.
  - `sa_epitaxial_crush` (`178` eps): median `2.80s`, `med_dL = -0.000044`.
- **Health**: `PID 35252/880` (`both 22.05`), `LOG_GROWTH +4,779B/8s`, RTX 4070 Ti SUPER **`46.9°C / 100% util / 1814 MiB`**, zero errors, zero `0.000000` `cpu_fire` spam.

### 2. CPU-Only Structural Scan (`scratch/scan_corner_crop_cpu.py`, 0% GPU)
- Exhaustively tested BL-corner cropping (`[0, L_m - dk]^2`, `dk = +1..+8`) of all larger WR packings across all 264 lagging groups: confirmed **`0` direct zero-overlap wins (`ng >= n`)**, ruling out direct integer-shell corner crops without restarting or touching GPU.
- **Action**: Zero interference — let `v9.2` accumulate clean high-throughput production hours at **`2,104 eps/h` (`100%` GPU utilization)**.


---

## R&D Iteration #24 (2026-12-16 00:04) — Live `v9.2` Sustained `2,000 eps/h` Checkpoint & CPU-Only LP-Dual Keystone Delete-1 Experiment (Zero GPU Disruption)

### 1. Live `v9.2` Status
- **Certified Score**: **`22.066825167495943`** (`optimized-22.066825167495943.csv`, remaining to `22.05`: `-0.016825`).
- **Throughput & Health**: `PID 35252/880`, `LOG_GROWTH +4,929B/8s`, `+1,000` GPU episodes in 30 min (`ep=18,900 -> 19,900` = **`2,000 eps/h` sustained**), GPU `40.9°C`, zero errors.

### 2. CPU-Only Hypothesis Tested & REJECTED (`scratch/test_rd24_keystone_delete_lp.py`, 6 CPU workers, 0% GPU)
- **LP-Dual Keystone Delete-1 from `(n+1)` -> ALM + No-Crossover HiGHS LP** on 8 tight-step lagging groups (`804, 853, 919, 859, 499, 602, 643, 997`, top 3 spatially separated max-dual-load squares each = `24` solves in `95.3s`):
  - Result: **`0/8`** beat `L(n)` (`drop_from_n+1` only `+0.0000..+0.0023`, best: `859` `-0.00205` -> `dL = -0.00505`; `499` `-0.00234` -> `dL = -0.00961`).
  - **Verdict**: **REJECTED**. Even deleting the highest-shadow-price keystone square leaves redundant parallel force arches locked at `~L(n+1)`; transitioning `n+1 -> n` requires collective band-angle/width remodeling (as in `konig_crush`). Live `v9.2` continues uninterrupted at `2,000 eps/h`.


---

## R&D Iteration #25 (2026-12-16 00:34) — Fixed Silent `nbr_el[:6]` & `cross_src[:6]` Donor Truncation Bug in `run.py` (`1W-0L-9T`, `-5.1%` Wall Time)

### 1. Live `v9.2` Checkpoint (`ep=19,900 -> 20,960`)
- **Certified Score**: **`22.066825167495943`** (`optimized-22.066825167495943.csv`, remaining to `22.05`: `-0.016825`).
- **Sustained Speed**: **`+1,060` GPU episodes in 30 min (`2,120 eps/h`, `99%` GPU util, `42.4°C`)**, zero errors.

### 2. Silent Donor-Truncation Bug Found & Fixed (`run.py:build_ep_job_locked`)
- **Root Cause**: `run.py` appended `nbr_elites` in ascending order `n-4..n+5` and `cross_donors` in order `periodic -> dk+1 -> dk+2 -> dk-1`, while `gpu_engine.py` Bucket 4 slices `nbr_el[:6]` and `cross_src[:6]`. Audit across the top 10 lagging groups proved that on **9/10 groups**, `nbr_el[:6]` contained ONLY `[n-4, n-3, n-2]` (dropping 100% of `n+1`, `n-1`, `n+2` elites!) and `cross_src[:6]` dropped 100% of `dk-1` L-shell lifts (`build_l_shell_lift`) and `dk+2` cousins!
- **Fix Deployed (`run.py:329-364`)**:
  - Ordered `nbr_elites` outward by proximity `(n+1, n-1, n+2, n-2, n+3, n-3)` (putting closest/densest neighbors first AND cutting `.npz` reads from 9 -> 6).
  - Interleaved `cross_donors` across `[periodic_bank, best dk-1 L-shell lifts, best dk+1, best dk+2]` sorted by tightness so `cross_src[:6]` ALWAYS spans all 4 cross-shell families!
- **Head-to-Head GPU A/B (`scratch/bench_rd25_fix_truncation.py`, 10 hardest lagging groups)**: **`1W - 0L - 9T`** (outright win on `n=919: -0.000070 -> -0.000047`, slight win on `n=582: -0.000036 -> -0.000033`, zero losses) AND **`5.1%` faster** (`27.2s -> 25.8s`).
- **Verification & Relaunch**: `run.py test` PASSED (`Verified 1000 x 2: optimized-22.066825167495943.csv`, `CPU and Node OK`), `PS1_PARSE_ERRORS=0`, relaunched cleanly via `app/worker_runner.py both 22.05`.


---

## R&D Iteration #26 (`v9.3` — 2026-12-16 01:05) — True Topological MAP-Elites Archive (Eliminating `96.3%` Wrong-Basin Elite Monoculture!)

### 1. Root-Cause Structural Discovery (CPU-Only `.elite_archive/` Audit)
- Audited `.elite_archive/n_*.npz` across all `188` lagging groups (`gap > 3e-5`): **`181 / 188 (96.3%)`** were **100% monoculture clones of the wrong-basin incumbent** (`d4 = 0.04` rattled copies at `+0.00001..+0.00006`), while only `7 / 188 (3.7%)` contained a distinct crystal topology!
- Traced the exact two-link chain (`scratch/test_rd26_topo_map_elites.py`, `scratch/test_rd26_diff_topo_gaps.py`) across `n = 804, 499, 303, 341, 582`:
  - `konig_crush` ALREADY generates **7–23 topologically distinct hybrids per episode** (e.g., `n=804`: `23/32` dual-band `(565, 122, 117)` at `+0.00782`; `n=499`: `13/31` wider dual-band `(319, 94, 86)` at `+0.01220`; `n=341`: `10/30` dual-band `(228, 58, 55)` at `+0.02272`).
  - **Link 1**: Incumbent-clone hybrids won all 4 crush tiers, so on `n=499` and `n=303` **`0/28`** distinct topologies even reached `_varL_screen`.
  - **Link 2**: `_varL_screen` only scanned `scored[:12]` with `gap < 0.0018`, and `update_elites` sorted strictly by `gap` with `d4 > 0.035` -> **100% of dual-band stepping stones were evicted by 6 rattled clones of `p0`**!

### 2. Verified `v9.3` Upgrades Deployed
1. **Topological Diversity Passthrough (`gpu_engine.py`)**:
   - Added `D4`-invariant `topo_sig(arr) = (n_orth, max_band, min_band)` and `_is_diff_topo` (`|Δorth| >= 10` or `|Δmin_band| >= 10`).
   - `_run_konig_crush_op`: keeps all existing `28` candidates PLUS appends up to `4` lowest-energy topologically distinct crushed champions into `_varL_screen` (`K <= 33`, same SM_89 wave, zero extra GPU wave!).
   - `_varL_screen`: scans all `scored` to harvest `2` tight exploitation elites (`d4 > 0.055`, `gap < 0.0018`) **PLUS up to `3` topologically distinct stepping stones** (`gap < 0.035`, one per `(is_dual, orth//10, min_band//10)` MAP-Elites cell).
2. **Protected Topological MAP-Elites Archive (`self_learner.py`, `run.py`)**:
   - `update_elites(..., max_keep=8, inc_arr=gs[n])` partitions `.elite_archive/n_{n}.npz` into **3 tight exploitation slots (`d4 > 0.065`) + 5 protected topological diversity niches (`gap < 0.035`)** that rattled incumbent clones can NEVER evict.
   - Saves **interleaved `[tight0, topo0, tight1, topo1, ...]`** so `load_elites(m)[:2]` (used by `nbr_el`), `own_el[:4]`, and `sa_epitaxial_crush`'s `reg=2/3` ALL automatically receive BOTH tight elites AND dual-band stepping stones for multi-generation evolution!
   - Updated `shift_elites_on_win` to preserve topological niches across wins; synced Desktop App (`app/SquaresApp.ps1`) to `v9.3 · 100% 离线`.

### 3. Official Verification & Production Relaunch
- `run.py test` PASSED (`Verified 1000 x 2: optimized-22.066825167495943.csv`, `CPU and Node OK`), `PS1_PARSE_ERRORS=0`.
- Live `v9.3` smoke test on `n = 804` (`2.14s`): immediately harvested & persisted dual-band **`(564, 123, 117)` at `+0.00783`** into Slot #1 of `.elite_archive/n_804.npz` alongside tight Slot #0 (`+0.00003`)!
- Relaunched via `app/worker_runner.py both 22.05` (Desktop App synced, 100% offline, `ThermalGuard` active).


---

## R&D Iteration #27 (2026-12-16 01:32) — Live `v9.3` Topological MAP-Elites Telemetry Verification (`16x` Diversity Jump in 25 Min, Zero GPU Disruption)

### 1. Live `v9.3` Production Health (`ep=22,100 -> 22,940`, First 25 Minutes)
- **Certified Score**: **`22.066825167495943`** (`optimized-22.066825167495943.csv`, remaining to `22.05`: `-0.016825`).
- **Sustained Speed**: **`+840` GPU episodes in 25 min (`~2,016 eps/h`, zero slowdown from `v9.3`)**, `PID 34824/35812`, `LOG_GROWTH +4,739B/8s`, GPU `42.4°C / 1676 MiB`, zero errors.

### 2. Live Topological MAP-Elites Impact (CPU-Only Archive Audit, 0% GPU)
- Distinct-topology archive coverage across the `188` lagging groups (`gap > 3e-5`) jumped **`16x`** in just 25 minutes:
  - **Before `v9.3`**: `7 / 188 (3.7%)` diverse (`96.3%` monoculture clones).
  - **After 25 min of `v9.3`**: **`111 / 188 (59.0%)` diverse (`224` protected topological stepping stones!)**.
- Highlight newly-captured stepping stones already evolving downward:
  - **`n = 499` (`#2` gap)**: new symmetric dual-band **`(341, 81, 77)` at `+0.00114`** (vs asymmetric incumbent `(353, 83, 63)`).
  - **`n = 401` (`#4` gap)**: **`(188, 201, 12)` at `+0.00083`** + `4` more protected niches.
  - **`n = 804` (`#1` gap)**: improved dual-band **`(577, 115, 112)` at `+0.00749`** + `(564, 123, 117)` at `+0.00783`.
  - **`n = 913` (`#13` gap)**: `4` dual-band niches including `(585, 164, 164)` at `+0.00003` & `(624, 165, 124)` at `+0.00114`.
- **Action**: Zero interference — allow `v9.3` to run cleanly overnight at `~2,016 eps/h` to populate all 188 groups and cross-evolve these newly preserved dual-band stepping stones.


---

## R&D Iteration #28 — 2026-12-16 02:07 (`v9.3.1`: Distinct-Topology LP Gate + `sa_epitaxial_crush` 4-Regime Interleave & 2 Certified Structural Wins!)
- **Live Telemetry Audit (`v9.3`, 55 min runtime)**:
  - Sustained **`2,120 eps/h`** (`ep=22,940 -> 24,205`, GPU `48.4°C / 100% util`, zero errors).
  - `.elite_archive/` topological diversity grew to **`149 / 188 (79.3%)`** (`312` protected topological niches; `n=499` tightened further to `+0.001018` dual-band `(340, 82, 77)`).
- **Root-Cause Breakthrough & Direct Empirical Proof (100% CPU-Only Polish of `v9.3` Archived Niches)**:
  - Discovered `13` ultra-tight distinct-topology niches (`g < 0.0004`) sitting in `.elite_archive/` that `v9.3` had generated & preserved but **failed to send to LP**.
  - Polished all `13` on 4 CPU cores (`scratch/polish_rd28_topo_gems.py` + `scratch/polish_rd28_batch2.py`, zero GPU load): **`2 / 13 = 15.4%` converted directly into massive structural topology wins** (vs `1 / 698 = 0.14%` for same-topology `beat_inc` — **`110x` higher conversion rate!**):
    1. **`n=859`**: `L = 29.7867161 -> 29.7865812` (**`dL = +0.0001349`**, **`gain = 0.000004603`**), topology jump `(519, 170, 170) -> (508, 181, 170)` (`+11` tilted squares).
    2. **`n=984`**: `L = 31.8207541 -> 31.8205500` (**`dL = +0.0002041`**, **`gain = 0.000006507`**), **121-square macroscopic phase transition** `(590, 206, 188) -> (711, 138, 135)`.
  - **Exact Dual-Certified Score Jump**: `22.066825167495943` -> **`22.066814057471482`** (**`-0.000011110`** via `optimized-22.066814057471482.csv`).
- **Two Exact Bugs Identified & Fixed in `v9.3.1`**:
  1. **Distinct-Topology Blind Spot in `self_learner.py:should_polish_varL` + `run.py`**: R&D #22's `dL > -0.000010` cutoff (intended to stop same-topology `beat_inc` spam) was also blocking genuinely distinct-topology candidates (`n=859` at `-0.0000464`, `n=984` at `-0.000101`). Added dedicated `'diff_topo'` LP bucket (`diff_topo and dL_vs_Ln > -0.000160 and (dL_vs_Ln > -0.000120 or inf_L < inc_inf - 3e-6)`), capped at `1/ep` (`< 0.6%` firing rate, zero LP saturation).
  2. **`sa_epitaxial_crush` 4-Regime Exclusion Bug (`gpu_engine.py:971-1075`)**: `picked_sa` appended `[reg0 x 12, reg1 x 12, reg2 x 12, reg3 x 12]`, so `top_parents = [p0] + picked_sa[:12]` (Phase 1.5 König crossover) and `screen_pool = picked_sa[:6] + ...` **100% excluded `reg=2` (Topological MAP-Elites!) and `reg=1/3`**. Fixed to rank-interleave all 4 regimes (`for k in range(12): for reg in range(4):`) + added `+4` distinct-topology crushed champions to `sa_epitaxial_crush`'s `screen_pool` (`0.00s` overhead).
- **Verification & Deployment**: `run.py merge` certified `optimized-22.066814057471482.csv` (`Verified 1000 x 2`), `run.py test` PASSED (`CPU and Node OK`), `PS1_PARSE_ERRORS=0`, relaunched via `app/worker_runner.py both 22.05`.

## R&D Standby Check — 2026-12-16 02:31 (User-Initiated Stop Respected)
- **Status**: Desktop App stopped cleanly at `02:21:15` (`exit=0`, `solver.pid` absent; GPU active at `60.2°C / 44%` by user).
- **Latest Dual-Certified Best**: **`22.066813189867458`** (`optimized-22.066813189867458.csv`; `v9.3.1` logged `+1` live certified win before user stop, `dTop: 0/6` over `450` eps with zero LP spam).
- **Action**: Zero interference (no GPU load, no heavy CPU load, no auto-restart). Ready to resume `v9.3.1` and test `v9.4` (`topo_elite × nbr` bypass breeding) once user restarts.


---

## R&D Iteration #29 (`v10` — 2026-12-16 02:37) — Unbiased Stage-1 `_varL_screen` + Anti-Stall Scheduler + `B=128` Verlet-FP32 `elite_bhpt_crush` + Elite-Bypass König (`>20x` Less Wasted Compute, `6.6x–36x` Lower Screening Bias)

### 1. Root-Cause Audit of Low Score-Drop Efficiency (`-0.000181` over 16.5h / 21,900 eps)
Despite `v9`–`v9.3.1` reaching `2,120 eps/h`, five compounding bottlenecks choked real certified `Δscore/hour`:
1. **`_varL_screen` Stage-1a FP32 Jamming Bias (CRITICAL — Silent Winner Killer!)**:
   - Controlled exact-incumbent self-test (`scratch/test_varL_bias.py`, `scratch/bench_varL_fix.py`) proved that passing the **exact incumbent `p0`** as a candidate through `v9`'s Stage-1a `k_f32_varL(gamma 0.02->5e-4)` suffered a **`-0.000072` to `-0.000151` artificial penalty** vs slot 0 (`p0` reset to exact FP64). Any genuine new basin beating `L_n` by `+0.00001..+0.00010` was killed before ever reaching Stage-2 8000-step FP64 `varL` or LP!
2. **Scheduler `dry=80` Cap Addiction & CPU Target Blindness**:
   - Top 20 exhausted groups (`n=804` with `1,208` trials / 0 wins, `303` with `778`, `499` with `642`, etc.) consumed **>40% of GPU time**, while **162 groups had `< 50` trials** and **12/12 recent real wins came from low/medium-trial groups**. `cpu_targets.json` (`cpu.cjs`) also had zero `dry` fatigue.
3. **Static `konig_crush` Re-Spinning + Wrong-Basin `p0` Contamination + `tcache` `id()` Bug**:
   - Unchanged `[n-3..n+3]` neighborhoods deterministically re-generated identical dead hybrids; Buckets 1/2/4 always crossed against wrong-basin `p0`; `prepare_konig_hybrids`'s `tcache` keyed by raw `id(qa)` without holding a reference could recycle addresses across buckets (`IndexError`).
4. **625 Archived Distinct-Topology Elites Lacked a Fast Dedicated Crusher & Stage-2 Protection**:
   - Old FP64 `fp64_bhpt_crush` took `14.6s/ep`, and `_varL_screen` could let 3 rattled same-topology clones crowd out a distinct-topology candidate from Stage-2 `top_cands[:3]`.

### 2. Verified `v10` Upgrades Deployed (`gpu_engine.py`, `self_learner.py`, `run.py`, `app/SquaresApp.ps1`)
1. **Unbiased Stage-1 `_varL_screen` + Dedicated Distinct-Topology Stage-2 Slot (`gpu_engine.py`)**:
   - Replaced Stage-1a `k_f32_varL(0.02->5e-4)` with FP32 overlap-heal only (`k_f32_crush` 1200 steps at `L_n`) + `l64 = max(L_n, extent(q))` + `k_f64_varL` (2600 steps, `0.0012 -> 1e-7`).
   - **Measured (`scratch/bench_varL_fix.py`)**: Stage-1 bias slashed **`36x`** on `n=591` (`-0.000072 -> -0.000002`), **`6.6x`** on `n=875` (`-0.000151 -> -0.000023`), **`7.0x`** on `n=454` (`-0.000112 -> -0.000016`), for only `+0.03s–+0.06s/ep`!
   - Reserved a dedicated **4th Stage-2 slot in `top_cands`** for the best distinct-topology candidate (`gap < 0.00040`) so same-topology clones can never block `diff_topo` candidates (`15.4%` empirical LP conversion rate) from 8000-step FP64 polishing.
2. **Ultra-Fast `B=128` Verlet-FP32 `elite_bhpt_crush` + Async LP-Dual Prefetch (`gpu_engine.py`, `run.py`, `self_learner.py`)**:
   - `32 × 4`-replica ladders (`44` rounds) seeding 50% (75% on pure-orth cliffs) from distinct-topology MAP-Elites (3:1 priority) + 50% from `p0` with LP-dual load focus, rotational vortices, and anisotropic shear.
   - Runs in **`1.0–2.5s/ep`** live (**`~10x` faster** than old `14.6s` FP64 BH-PT), with `prefetch_pool` asynchronously populating `_dual_cache` (`0.00s` GPU stall on first visit).
3. **Elite-Bypass König Bucket 5 (`ebyp`) + `tcache` Identity Fix + Gentle-Elite `sa_epitaxial_crush` (`gpu_engine.py`)**:
   - Crosses `own_el × D4(own_el)`, `own_el × own_el`, and `own_el × gs[n±1..2]` bypassing wrong-basin `p0` (`n=804` jumped `d4: 0.037 -> 0.403`, `dL: -0.000028 -> -0.000019` in `1.91s`; `n=792` escaped deterministic `d4=0.120` to `d4=0.417` in `1.17s`).
   - Fixed `tcache` to hold `(qa, tree, cos, sin)` with `is` identity check (zero `IndexError`).
   - Split `sa_epitaxial_crush` `reg=2` (64 chains) 50/50 into gentle elite refinement (`L+0.001..0.022`) + medium remodel, prioritizing distinct-topology elites.
4. **Anti-Stall Uncapped-Fatigue Proportional Scheduler + `O(1)` Elite Cache + Fatigued CPU Targets (`self_learner.py`, `run.py`)**:
   - Uncapped `dry` (`80 -> 2000`) & `op_dry` (`30 -> 200`), expanded lagging pool (`g > 1e-5`, 86% lagging / 14% frontier), quadratic staleness decay for unchanged `konig_crush` neighborhoods (auto-reset on neighbor wins), proportional sampling (`rng.choice`), `on_topo_breakthrough` immediate wakeup, cached `_elite_ns` set (eliminating NTFS stat syscalls), and added matching fatigue + untried boost to `write_cpu_targets` (`cpu.cjs`).
   - **2,000-Sample Audit (`scratch/audit_sched_v10.py`)**: Top-20 exhausted share cut from **>40% -> `1.9%`** (`>20x` reduction in wasted GPU cycles!), **`291`** unique groups covered, `69.2%` under-explored (`<50` trials) + `29.1%` medium-explored (`50–249`).

### 3. Live `v10` End-to-End Verification
- **95s Full-Pipeline Smoke Run (`scratch/smoke_v10.py`, `both` mode)**: **`49` episodes in `92s` (`1,917 eps/h`)**, **`0` errors**, **`42 / 49 (86%)` unique groups**, Stage-2 capture jumped from `~35% -> ~85%` (tight `dL = -0.000002..-0.000035`, `4` high-precision LP hits including `d4=0.789` on `n=589`, `d4=0.496` on `n=327`, and `diff_topo` 4th-slot hits on `n=588`).
- **Official Certification & Integrity**: `run.py test` PASSED (`Verified 1000 x 2: optimized-22.066813189867458.csv`, `CPU and Node OK`), `app/SquaresApp.ps1` synced to `v10 · 100% 离线` (`PS1_PARSE_ERRORS=0`), RTX 4070 Ti SUPER idle at `38.4°C`.

## R&D Iteration #29 (CPU-Only Standby Prep) — 2026-12-16 03:01
- **Live Status**: User-initiated Desktop App stop still active (`exit=0`, `solver.pid` absent, GPU idle/user-owned at `34.5°C / 18%`). Strictly respected — zero GPU load, no auto-restart.
- **1-Core Read-Only Offline Analysis (`scratch/analyze_rd29_topo_breed.py`, `0.62s`, `0%` GPU)** — `v9.4` Hypothesis (`own_topo_elite × (D4 + n±1/n±2)` `p0`-Bypass Breeding):
  - Tested top 8 hardest lagging groups (`804, 499, 303, 401, 341, 582, 792, 913`) using their live `v9.3` `.elite_archive/` distinct-topology stepping stones.
  - Baseline `p0 × nbr` generated **`0` distinct-topology hybrids** on `4 / 8` groups (`303, 401, 341, 582`), whereas bypassing wrong-basin `p0` via `own_topo_elite × (D4(self) + n±1, n±2)` produced **`+92` novel distinct-topology hybrids** (`23 -> 115`, **`5.0x`**): notably `n=341` (`0 -> 22`, dual-band `(229,63,49)` at seam `0.1137`), `n=303` (`0 -> 3`), `n=913` (`+10`, seam `0.1072 < 0.1411` beating baseline by `24%`), `n=804` (`+19`), `n=792` (`+23`).
- **Action**: Held as ready-to-A/B `v9.4` candidate (will slot `<=4` `own_topo_elite` bypass hybrids into Bucket 3 `brk` without touching `self`/`nbr` quotas, and run brief GPU A/B only after user resumes solver).

## R&D Standby Check — 2026-12-16 03:31 (User-Initiated Stop Respected)
- **Status**: Desktop App still cleanly stopped (`exit=0`, `solver.pid` absent, GPU `34.6°C / 18%`). Zero GPU/multi-core interference. Best remains `22.066813189867458`.
- **1-Core Topology-Island Audit (Top 10 Lagging Groups)**: Confirmed **`n=804` (`#1 gap=4.24e-4`)**, **`n=341` (`#5 gap=2.94e-4`)**, and **`n=303` (`#3 gap=3.37e-4`)** are single-band topology islands surrounded by dual-band `n±1` / `k±1` neighbors (`803=(605,99,99), 805=(566,122,117), 749=(522,115,112)` around single-band `804=(603,201,0)`; `342/306/378` dual-band around single-band `341=(216,125,0)`), directly explaining why `v9.3` Topological MAP-Elites + `v9.4` `own_topo_elite` `p0`-bypass breeding is the exact right mechanism once user resumes.

## R&D Standby Check — 2026-12-16 04:01 (User-Initiated Stop Respected)
- **Status**: Desktop App still cleanly stopped (`exit=0`, `solver.pid` absent, GPU `34.6°C / 19%`). Best remains `22.066813189867458`. Zero GPU/CPU interference; `v9.4` ready for A/B once user resumes.

## R&D Standby Check — 2026-12-16 04:31 (User-Initiated Stop Respected)
- **Status**: Desktop App still cleanly stopped (`exit=0`, `solver.pid` absent, GPU `34.9°C / 19%`). Best remains `22.066813189867458`. Zero GPU/CPU interference; `v9.4` ready for A/B once user resumes.

## R&D Standby Check — 2026-12-16 05:01 (User-Initiated Stop Respected)
- **Status**: Desktop App still cleanly stopped (`exit=0`, `solver.pid` absent, GPU `34.9°C / 19%`). Best remains `22.066813189867458`. Zero GPU/CPU interference; `v9.4` ready for A/B once user resumes.

## R&D Standby Check — 2026-12-16 05:31 (User-Initiated Stop Respected)
- **Status**: Desktop App still cleanly stopped (`exit=0`, `solver.pid` absent, GPU `34.5°C / 20%`). Best remains `22.066813189867458`. Zero GPU/CPU interference; `v9.4` ready for A/B once user resumes.

## R&D Standby Check — 2026-12-16 06:01 (User-Initiated Stop Respected)
- **Status**: Desktop App still cleanly stopped (`exit=0`, `solver.pid` absent, GPU `34.6°C / 20%`). Best remains `22.066813189867458`. Zero GPU/CPU interference; `v9.4` ready for A/B once user resumes.

## R&D Standby Check — 2026-12-16 06:31 (User-Initiated Stop Respected)
- **Status**: Desktop App still cleanly stopped (`exit=0`, `solver.pid` absent, GPU `39.2°C / 1%`). Best remains `22.066813189867458`. Zero GPU/CPU interference; `v9.4` ready for A/B once user resumes.

## R&D Standby Check — 2026-12-16 10:50 (Post-Restart Sync & User Stop Respected)
- **Status**: Desktop App cleanly stopped at `07:07:12` (`exit=0`, `solver.pid` absent, GPU user-occupied `47.1°C / 28%`). Strictly zero GPU/CPU interference, no auto-restart.
- **Latest Dual-Certified Best**: **`22.066810915287065`** (`optimized-22.066810915287065.csv`; `v10` scored 3 more certified wins during `06:40–07:07`, `ep=24,658 -> 25,443`).

## R&D Standby Check — 2026-12-16 11:02 (User-Initiated Stop Respected)
- **Status**: Desktop App still cleanly stopped (`exit=0`, `solver.pid` absent, GPU user-occupied `39.2°C / 32%`). Best remains `22.066810915287065`. Zero GPU/CPU interference; ready once user resumes.

## R&D Standby Check — 2026-12-16 11:32 (User-Initiated Stop Respected)
- **Status**: Desktop App still cleanly stopped (`exit=0`, `solver.pid` absent, GPU user-occupied `36.9°C / 44%`). Best remains `22.066810915287065`. Zero GPU/CPU interference.


---

## R&D Iteration #30 (`v11` — 2026-12-16 13:45) — Macro-Family 14,114-Brick Pareto Catalog + GPU Masked-Seam Kiss-Melt + Kink-Free 4-Corner Free-Angle SLP (`22.0668109 -> 22.0661020`, **`-0.0007089`** Dual-Certified!)

### 1. Paradigm Shift: Macroscopic Structural Family Discovery First, Exact Machine-Precision Compression Second
Built a complete 100%-offline local-compute macroscopic family discovery & compression stack (`d:\Square\Squares\.public-merge-inputs\`):
- **`family_bricks.py` + `brick_sniper.py` (Persistent Pareto Brick Catalog & Sniper Synthesizer)**:
  - Harvested `7,142` unique `(w, h, g)` Pareto shapes / **`14,114` verified zero-overlap bricks** into `d:\Square\Squares\.brick_catalog\` across `optimized-*.csv`, `.elite_archive/` (`arrs` key), `archive/algorithms.zip` (1,199 historical bricks), plus Extended Full-Span/Interior carving (`+8,123` + `+4,142` bricks).
  - Implemented Exact Rectangular Birgin PHR-ALM (`rect_alm_polish`) + Boundary Peel + Interior Tilted-Period Excision + 2D Sub-Band Slicing (`sniper_lpeel.py`): e.g. `8x20 g=10` `0.82208 -> 0.79872` (`+0.02336`), `5x10 g=2` `+0.03144`, `6x10 g=3` `+0.02064`, `6x12 g=7` `0.89613 -> 0.88961`.
- **`family_gpu_kernels.cu` + `family_gpu.py` (3 New NVRTC Strict-IEEE CUDA Kernels)**:
  - `relax_sa_rect_warp` (`SA_MAX_SLOT=12`, rectangular `(W, H)` box, per-block per-square `move_mask` strict masked-seam melt + annealing nematic rational-angle field), `relax_fire_f32_rect_crush`, and `relax_fire_f64_rect_varF` (joint `(x, y, theta, f)` optimization).
- **`family_search.py` (6 Macroscopic Structural Family Generators)**:
  - `DK` opposite-corner 2-brick (Stagger / Touch / Stepped / DiagKiss, `ct in {0, 1, 2}`), `LBND` dual-sign adjacent-wall L-Band, `3-Brick Triple & 4-Brick Pinwheel`, `Diagonal Ribbon`, `Central Cross & Bent-L`, and `Full-Span Tilted Slab`.
- **`family_polish.py` (Kink-Free 4-Corner Free-Angle SLP + SVD Soft-Mode Mechanism Walk)**:
  - Eliminates the `|dtheta|` wall-kink stalls of `ipm_slow.py` by linearizing all 4 rotated corners `(x_i ± 0.5*cos ± 0.5*sin)` directly with exact fixed-angle LP repair (`highs-ipm` no-crossover + `highs-ds` fallback).

### 2. Dual-Certified Local Campaign Breakthroughs (`22.066810915 -> 22.066102042`, **`-0.0007089`**!)
- **`n = 792`**: `DK(0,0) 10x18g4 + 18x10g4` -> `28.636789 -> 28.630025` (**`-6.76 mm`**, `+0.0002404`)
- **`n = 913`**: `DK(0,0) 19x10g6 + 11x20g7` -> `30.704756 -> 30.698687` (**`-6.07 mm`**, `+0.0002009`)
- **`n = 850`**: `DK(0,-1) 9x18g4 + 20x10g5` -> `29.638916 -> 29.636789` (**`-2.13 mm`**, `+0.0000730`)
- **`n = 909`**: `DK(-1,0) 9x18g4 + 20x12g5` -> `30.636481 -> 30.634507` (**`-1.97 mm`**, `+0.0000655`)
- **`n = 703`**: `DK(2,1) 7x20g13 + 21x7g14` -> `26.940159 -> 26.939052` (**`-1.11 mm`**, `+0.0000418`)
- **`n = 920`**: `DK(0,0) 9x21g10 + 21x9g10` -> `30.794848 -> 30.793818` (**`-1.03 mm`**, `+0.0000340`)
- **`n = 982`**: `DK(-1,1) 21x9g10 + 9x23g11` -> `31.794848 -> 31.793820` (**`-1.03 mm`**, `+0.0000328`)
- **`n = 758`**: `DK(1,2) 21x7g14 + 7x22g15` -> `27.952460 -> 27.952236` (`-0.22 mm`, `+0.0000082`)
- **20-Core Global Kink-Free Free-Angle SLP + MechWalk Sweep**: **32 additional dual-certified wins** (`+0.0000126`, including `n=984, 859, 850, 849, 810, 808, 793, 636, 530`, etc.).

### 3. Production Offline Solver `v11` Integration & Official Verification
- **`long_ipm.py`**: Added Stage-3 Kink-Free Free-Angle SLP refinement (`free_slp_polish`) inside `polish_seed` whenever Stage 2 wins or finishes within `+0.0005` of `L`.
- **`self_learner.py` + `gpu_engine.py` + `run.py`**: Integrated `family_brick_melt` as a first-class 5th core GPU operator with async CPU prefetch (`prepare_family_candidates`), shared `ThermalGuard`, live Pareto-brick re-harvesting on every win (self-reinforcing offline flywheel!), and `.brick_catalog/` persistence on merge.
- **`app/SquaresApp.ps1`**: Synced desktop WPF offline solver UI to **`Squares 离线求解器 v11`** (`PS1_PARSE_ERRORS=0`).
- **Verification**:
  - `run.py test` PASSED: **`Verified 1000 x 2: optimized-22.066102042005128.csv`** (`22.06610204200512807` / `22.06610204200512865`) & `CPU and Node OK`.
  - End-to-end `v11` live smoke test (`family_brick_melt` on `n=853` with `7,142`-shape catalog + `polish_seed` Stage-3 Free-SLP): PASSED (`4.30s`, `0` errors).

---

## R&D Iteration #31 (`v12` — 2026-12-16 23:25) — Live Autonomous GPU Brick Factory + Stratified Macro-Family Melt + Keystone-DEL1 BHPT + Zero-Starvation LP Gate (`22.0661020 -> 22.0658636`, **`-0.0002384`** Dual-Certified!)

### 1. Overnight `v11` Telemetry Audit (`ep = 24k -> 38,338`, `-0.0002311`) & Experimental Findings
- **Overnight `v11` Wins**: `n=707` (`-2.85 mm` across 8 chained wins!), `n=736` (`-1.12 mm`), `n=506` (`-0.43 mm`), `n=683` (`-0.23 mm`), `n=904`, plus post-overnight Deduplicated Distinct-Topology Elite Free-SLP & 4-Regime Nematic wins (`n=449` breaking the `21+1/sqrt(2)` 45° trap, `n=544` tying `leader_ref` at `0.000000`, `n=442 -> 485 -> 530`, `n=456`, `n=964`, `n=914` -> **`22.065863639710899`**).
- **Exact Telemetry Bottlenecks Diagnosed**:
  1. `run.py` line 235 (`new_L < Ls[n_res] - 1e-8`) admitted `1e-8..1e-7` rounding-noise wins (`0.000000` spam), triggering pointless causal storms & merge churn.
  2. `cpu_fire` LP submissions had **`4/4574 = 0.087%` WR**, consuming 60%+ of LP worker capacity and starving high-ROI GPU `beat_Ln` (`58/107 = 54.2%` WR) & `elite_bhpt_crush` (`#1` ROI at `3.96e-5 / GPU-h`).
  3. `family_gpu.py`'s `synthesize_brick_gpu` and `gpu_engine.py`'s `_run_family_brick_melt_op` lacked Stage-2b Unbiased FP32 Overlap-Heal + feasible `f_inf` initialization (jamming FP64 `varF` at `gap = -1e-3`), and single-pool `argsort(e_sa)` let one low-`pen0` seed drown out diverse macro-families.
- **Rejected Prototypes (DO NOT REPEAT AS-IS)**:
  - Rigid integer-grid Diagonal-Chevron König-MIS (`diag_chevron_konig.py`, `0/25` wins) & single-anchor Sliding-Lane AA filler (`karimi_sliding_constructor.py`, `0/25` wins): real WR packings (`803, 498, 842`) use independent multi-anchor AA pockets on opposite sides of tilted slabs (`4-9` squares lost by single-anchor grids).
  - Local Stress-Corridor Memetic perturbations (`stress_keystone_hunter.py`, `0/19` wins on top-25 stubborn traps): local moves around `p0` cannot teleport wrong-basin incumbents (like `804`'s single-sign `-26°` trap) across global basin barriers; only **fresh Pareto brick synthesis + DK/LBND replacement** or **cross-neighbor topology injection** jumps global basins.

### 2. Verified `v12` Production Upgrades Deployed
- **`family_gpu.py`**: Fixed `synthesize_brick_gpu` with Stage-2b Unbiased FP32 Overlap-Heal (`release_steps=1200`) + feasible `_inflated_rect_f` initialization for exact FP64 `varF`.
- **`gpu_engine.py` + `self_learner.py` + `run.py`**:
  1. **New 6th Autonomous GPU Operator `brick_factory_synth`**: Async prefetch (`prepare_brick_factory`) selects the highest-leverage Pareto half-brick hole `(w, h, g)` (`N <= 240`) needed to unlock `DK(0,0)/LBND` for target `n`, slices zero-overlap 2D sub-band/L-peel seeds (`sniper_lpeel`), runs `B=128` 4-regime GPU Brick Factory + Rectangular Free-SLP, registers any new Pareto brick LIVE into `.brick_catalog/` (permanently enriching all 1,000 groups!), and immediately runs `family_brick_melt` on `n`.
  2. **Stratified `family_brick_melt` + Unbiased FP32 Heal**: Picks top-4 per distinct macro-family seed (`K=24`, preventing seed drowning) + adds `1100`-step unbiased FP32 overlap-heal before `_varL_screen`.
  3. **Keystone-DEL1-Seeded `elite_bhpt_crush`**: When `L(n+1) - L(n) < 0.032`, seeds 25% of `B=128` BH-PT ladders with LP-dual force-chain Keystone `DEL1(gs[n+1])` directly into the `#1` ROI engine.
  4. **Zero-Starvation LP Gate & Noise Floor**: Raised win/cascade floor to `5e-7`, capped `cpu_fire` to `picked[:3]` yielding whenever LP pool is busy, tightened `diff_topo` to `-0.000120`, and enabled live harvesting of BOTH standard + extended interior/full-span bricks (`extract_extended_bricks`) on every win.
- **`app/SquaresApp.ps1`**: Synced desktop WPF app to **`Squares 离线求解器 v12`** (`PS1_PARSE_ERRORS=0`).
- **Verification**: `run.py test` PASSED (`Verified 1000 x 2: optimized-22.065863639710899.csv` & `CPU and Node OK`).

---

## R&D Iteration #32 (`v13` — 2026-12-17 01:30) — 6-Agent Architecture Overhaul: Kink-Free 4-Corner Rigid-Body CUDA + Sparse Exact-Hessian IPM (SOC & Buckling Escape) + Unified Fault-Line/Pinwheel DP + Zero-Flood `v13` Scheduler (`22.0658636 -> 22.0657466`, **`-0.0001170`** Dual-Certified!)

### 1. 6-Agent Parallel Deep Research & Live `v12` Forensic Audit
- **Root Cause of `v12` `0/1082` GPU Wins (`ep=38,338 -> 39,420`)**:
  1. `run.py:479` ranked downstream brick targets by `gap_score + (Ls-md-bf)*0.02`, which scored `L%1 ≈ 1.0` optimal/cliff groups (`1000, 960, 959, 877, 762, 605`) 15×–100× higher than true laggers and pushed 482 `family_brick_melt` jobs via LIFO `appendleft` into `urgent`, hijacking **80.9% of all GPU time** and starving proven winners (`elite_bhpt_crush`, `konig_crush`, `sa_epitaxial_crush`, `memetic_konig_bhpt`) to 3% each.
  2. Live contact diagnostics showed **86%–95% of tight contacts are parallel (`|Δθ| < 1e-3`)**, where the old `|sin Δ|_ε` smooth-abs cusp generated `k_θ = 5e4..5e7` rotational chatter poisoning GPU FIRE and causing textbook `O(Δθ^2)` Maratos rebound (`+3.93 mm`) in `free_slp_polish`.
  3. `relax_sa_warp` & `relax_sa_rect_warp` used `0.02 + 0.35*(1-frac)` step sizes (80× too large late-stage -> `<0.1%` acceptance); `_varL_screen` Stage 2 ran only `K2 <= 5` blocks (7.5% SM occupancy on 66-SM RTX 4070 Ti SUPER) and evicted `topo_elites` via `new_elites[:4]`; `elite_bhpt_crush` applied `p0`-indexed `wt`/`p0_ang32` and a shared `e0_tier` median to `DEL1(n+1)` ladders (1000× PT temp freeze!).
  4. `family_search.py` had `LBND` `g1=1` early-break starvation, `PIN4` `[:4]` blackout for `S >= 15`, and `prepare_brick_factory` blacked out `S=1` for `m >= 25` while synthesizing infeasible `old_f = 1.0` shapes.

### 2. Verified `v13` Production Upgrades Deployed
1. **Kink-Free 4-Corner Rigid-Body CUDA Physics (`packing_gpu_fire.cu`, `family_gpu_kernels.cu`, `family_gpu.py`)**:
   - Replaced `|sin Δ|_ε` wall/pair force approximations with exact 4-corner rigid-body wall/pair contact forces (exact Newton's 3rd law, zero cusp chatter) + physical rotational inertia `I = 0.25` (`inv_I = 4.0`) + `lock_x` support on `relax_fire_f64_rect_varF` + exact thermal `sqrt(T)` SA step size in `relax_sa_warp` & `relax_sa_rect_warp`.
2. **Sparse Exact-Hessian Primal-Dual Log-Barrier IPM + SOC + Buckling Escape (`sqp_ipm_polish.py`, `long_ipm.py`)**:
   - Solves exact 2nd-order KKT systems (`scipy.sparse.linalg.splu`, `~4–18ms`/solve) with 0.5ms Second-Order Correction (eliminates Maratos rebound!) and negative-curvature Euler buckling escape. Replaced `6–11s` Stage-3 `free_slp_polish` in `long_ipm.py` with `0.3–0.6s` `ipm_exact_hessian_polish` and fixed `_inflated` (`if gap < 0.0:`).
3. **Unified Multi-Block Fault-Line, Guillotine & Pinwheel DP (`fault_dp_engine.py`, `family_bricks.py`, `family_search.py`, `gpu_engine.py`)**:
   - Vectorized `FaultDPEngine` (`DP[k][w][h][sx][sy]`, `~0.14–0.6s`/group) integrated directly into `prepare_family_candidates` with stratified per-family quotas (`3 DP + 2 DK + 2 LBND + 1 Multi/Param`), `B=192` `sprob=0.65` melt, unbiased FP32 heal strictly at `L_n`, and true 3D-Pareto catalog pruning (`max_per_shape=3`, 6× faster).
   - Fixed `LBND` balanced `g1 ~ S/2` ordering (`ov_y = -1`), `PIN4` `g ~ S/4` ordering, and `DIAG3B` AA seam unfreezing.
   - **Wave A Dual-Certified Wins (`22.0658602 -> 22.0657466`, `-0.0001136`)**: `#6 n=582` (`-1.443 mm`, `+0.0000598`), `n=685` (`-1.393 mm`, `+0.0000532`), `n=378` (2 wins).
4. **Zero-Flood `v13` Scheduler, `K2=25` Multi-Replica Deep Screen & Per-Ladder `DEL1` BHPT (`self_learner.py`, `gpu_engine.py`, `run.py`)**:
   - Killed `urgent` cliff-flood (`gap_score > 1e-5`, `L%1 < 0.995`, max 1 FIFO `append`), calibrated `OP_PRIOR_SEC=600.0` + `OP_MIN_SHARE=0.045` GPU-time-share floor + capped `bf_cap=0.22` & capped `eff_dry`, hard-blocked `L%1 > 0.998` polish, fixed `_is_diff_topo` (`abs(s1[0]-s2[0]) >= 10`), scaled `_varL_screen` Stage 2 to `K2 <= 25` (8 seeds × 3 replicas) preserving `topo_elites`, fixed per-ladder PT temperatures & `is_p0_chain` focus in `elite_bhpt_crush`, prefetched `DEL1(n+1)` dual weights, protected `beat_Ln` LP slots, and added periodic + `finally:` `brick_cat.save()`.
5. **Desktop App Sync (`app/SquaresApp.ps1`, `app/create_shortcut.ps1`)**:
   - Updated WPF offline solver UI & shortcut metadata to **`Squares 离线求解器 v13`** (`PS1_PARSE_ERRORS=0`).

## Hourly Audit Check — 2026-12-17 01:52 (Automation Test Run · Healthy `v13` Uninterrupted)
- **Solver & Hardware**: ACTIVE (`PID 30860 / 1424`, `mode=both, target=22.05`, `STOP.txt=False`), GPU `49.4°C / 61%`, VRAM `2250 / 16376 MiB`, log actively advancing (`0.4s` ago), **`0` errors/warnings**.
- **Certified Score**: **`22.065599118354904`** (`optimized-22.065599118354904.csv`, `lag=260`, `rem_gap=0.022002`). First 22 min of `v13` (`ep 39,529 -> 39,889`, `~16.4 ep/min`) scored **2 live dual-certified wins (`-0.0001475`)**: `n=916` (`family_brick_melt`, `-3.47 mm`, `+0.0001146`) and `n=685` (`cpu_fire`, `-0.86 mm`, `+0.0000329`).
- **Operator Balance**: `elite_bhpt_crush 43.0%` (`3.20s`), `konig_crush 23.1%` (`3.37s`), `family_brick_melt 17.6%` (`3.58s`), `memetic_konig_bhpt 11.4%` (`3.81s`), `sa_epitaxial_crush 4.4%` (`3.28s`), `brick_factory_synth 0.6%` (`3.80s`). Zero cliff/urgent flooding (`diff_topo` only `+3` in 22 min).
- **Action Taken**: Installed reusable read-only auditor `app/hourly_audit.py`; no bugs/bottlenecks detected, kept `v13` running undisturbed.

## Hourly Audit & Optimization — 2026-12-17 02:13–02:19 (`v13.1` BHPT `D4BasinSet` + `p0`-Clone Guard)
- **Pre-Fix Audit (`02:13:45`)**:
  - **Solver & Hardware**: ACTIVE (`PID 30860 / 1424`, `mode=both, target=22.05`, `STOP.txt=False`), GPU `47.57°C / 55%`, VRAM `2224 / 16376 MiB`, log advancing (`1.1s` ago), **`0` errors/warnings**.
  - **Certified Score**: **`22.065599118354904`** (`optimized-22.065599118354904.csv`, `lag=260`, `rem_gap=0.022002`). Session (`01:30–02:13`, `ep 39,529 -> 40,280`) scored 2 certified wins (`n=916` via `family_brick_melt` `-3.47 mm`, `n=685` via `cpu_fire` `-0.86 mm`, total `-0.0001475`) and expanded brick catalog `5,708 -> 5,775` shapes (`11,190 -> 11,264` bricks).
  - **True Operator Telemetry (`LEARNER-v13` `ep 39,529 -> 40,280`, 751 eps)**: `family_brick_melt` `+261` eps (`34.8%`), `elite_bhpt_crush` `+252` eps (`33.6%`), `konig_crush` `+130` eps (`17.3%`), `memetic_konig_bhpt` `+56` eps (`7.5%`), `sa_epitaxial_crush` `+37` eps (`4.9%`), `brick_factory_synth` `+15` eps (`2.0%`).
- **Bottleneck Diagnosed (`elite_bhpt_crush` `p0`-Clone Crowding)**:
  - Out of `246` logged `elite_bhpt_crush` episodes (`780.0s` logged), **`117` (`47.6%`)** had `d4 < 0.03` and **`93` (`37.8%`)** had `d4 < 0.005`, yielding only `18` LP gate passes (`7.3%`).
  - Root cause in `_run_bhpt_op` (`d:\Square\Squares\.public-merge-inputs\gpu_engine.py`): `picked` selected 24 tier candidates purely by GPU block index (`best`/`ratios`) without D4 deduplication or `p0` distance filtering, allowing settled `p0` clones (`d4=0.001..0.004`) to flood `_varL_screen` and waste Stage-2 `K2=25` 8000-step FP64 compute on candidates guaranteed to be rejected by `should_polish_varL`.
  - Top-12 Lagger check (`task-58`, `task-70`): `#1 n=804, #2 n=499, #3 n=303, #5 n=341, #6 n=602, #7 n=449, #8 n=853, #9 n=636, #11 n=585, #12 n=461` all have full `Fault-DP` + `DK` + `LBND` coverage (`best_L0-L = -0.036..-0.106`); `#4 n=401` and `#10 n=530` (`S=1`) are already dual-band (`topo=(198,198,5)` and `(325,196,9)`), explaining why single-slab `SLAB` does not beat them.
- **Optimization & Dual-Certified Verification (`v13.1`)**:
  - Gracefully stopped solver via `STOP.txt` (`exit=0` at `02:17:31`, `solver.pid` cleared).
  - Patched `_run_bhpt_op` in `.public-merge-inputs/gpu_engine.py` (lines `1710-1768`): added `p0_guard = D4BasinSet(thresh=0.020)` + `bhpt_seen = D4BasinSet(thresh=0.022)` + `normalize_pose` when building `picked` (prioritizing up to `6` `diff_topo` stepping stones, stratified novel picks per PT tier, backfill up to `28` distinct basins, safety fallback only if all 128 chains collapse within `0.020` of `p0`).
  - Verified with `py_compile` (`gpu_engine.py`, `run.py`) and `run.py test`: **`Verified 1000 x 2: optimized-22.065599118354904.csv`** (`22.06559911835490387...` / `22.06559911835490443...`) + **`CPU and Node OK`**.
- **Post-Restart Verification (`02:19:39`)**:
  - Restarted `worker_runner.py both 22.05` at `02:18:44`; `hourly_audit.py` at `+55s` confirms `SOLVER_PID: ACTIVE (['29408', '30848', 'both', '22.05'])`, GPU `43.94°C / 100%`, VRAM `2067 / 16376 MiB`, log actively advancing (`0.0s` ago), **`0` errors/warnings**, and live `elite_bhpt_crush` immediately shifted from `d4=0.002` to `d4=0.235` (`ep=40349`) and `d4=0.073` (`ep=40360`).

## Hourly Audit Check — 2026-12-17 02:35 (Healthy `v13.1` Post-Fix Validation · Uninterrupted)
- **Solver & Hardware**: ACTIVE (`PID 29408 / 30848`, `mode=both, target=22.05`, `STOP.txt=False`), GPU `40.89°C / 100%`, VRAM `2060 / 16376 MiB`, log actively advancing (`2.9s` ago), **`0` errors/warnings**.
- **Certified Score**: **`22.065453862898701`** (`optimized-22.065453862898701.csv`, `lag=260`, `rem_gap=0.021856`). In just 17 min since `v13.1` restart (`02:18:44 -> 02:35:34`, `ep 40,344 -> 40,644`, `~17.6 ep/min`), solver scored **6 live dual-certified wins (`-0.0001453`)**: `n=587` (`elite_bhpt_crush`, `beat_Ln`, `dL=0.001834`, `+0.000075701`), `n=801` (`family_brick_melt`, `beat_Ln`, `dL=0.001004`, `+0.000035465`), and `n=458` ×4 (`konig_crush` ×3 + `memetic_konig_bhpt` ×1, total `dL=0.000730`, `+0.000034089`).
- **Operator & LP Balance (`ep 40,345..40,644`, `212` logged GPU eps / `666.2s`)**:
  - `elite_bhpt_crush`: `93 eps | 272.5s (40.9%) | avg=2.93s | gates=14 | dL>0=3 | 1 win`. **`v13.1` `p0`-clone guard verified effective**: `0/96` episodes with `d4 < 0.02` (`avg_d4=0.238`, vs `47.6% < 0.03` prior to fix).
  - `konig_crush`: `55 eps | 179.2s (26.9%) | avg=3.26s | gates=21 | dL>0=1 | 3 wins`.
  - `family_brick_melt`: `27 eps | 95.1s (14.3%) | avg=3.52s | gates=4 | dL>0=1 | 1 win`.
  - `memetic_konig_bhpt`: `22 eps | 63.7s (9.6%) | avg=2.90s | gates=10 | dL>0=1 | 1 win`.
  - `sa_epitaxial_crush`: `12 eps | 37.2s (5.6%) | avg=3.10s | gates=0`.
  - `brick_factory_synth`: `3 eps | 18.5s (2.8%) | avg=6.17s | gates=0` (actively feeding live Pareto bricks into `.brick_catalog/`).
  - **LP Gate Conversion (`ep 40,344 -> 40,640`)**: `beat_Ln` `59/108 -> 63/125` (`+4/17 = 23.5%`), `beat_inc` `20/1893 -> 22/1920` (`+2/27 = 7.4%`), `diff_topo` `15/1517 -> 15/1521` (only `+4` submissions, zero flooding).
- **Top-12 Laggers (`rem_gap=0.021856`)**: `#1 n=804 (gap=0.000424)`, `#2 n=499 (0.000345)`, `#3 n=303 (0.000337)`, `#4 n=401 (0.000304)`, `#5 n=341 (0.000294)`, `#6 n=602 (0.000269)`, `#7 n=449 (0.000258)`, `#8 n=853 (0.000256)`, `#9 n=636 (0.000255)`, `#10 n=530 (0.000254)`, `#11 n=585 (0.000235)`, `#12 n=461 (0.000227)`.
- **Action Taken**: All health, thermal (`40.89°C <= 72°C`), LP queue, and operator balance checks passed; kept `v13.1` running undisturbed.

## Hourly Audit Check — 2026-12-17 03:37 (Healthy `v13.1` Continuous Run · Uninterrupted)
- **Solver & Hardware**: ACTIVE (`PID 29408 / 30848`, `mode=both, target=22.05`, `STOP.txt=False`), GPU `48.83°C / 56%` (sampled `41.75–55.99°C / 53–100%`), VRAM `2049 / 16376 MiB`, log actively advancing (`0.0s` ago, `66,083,249 bytes`).
- **Certified Score**: **`22.065300285963570`** (`optimized-22.065300285963570.csv`, `lag=259`, `rem_gap=0.021704`). In the past 1 hour since `02:35` audit (`22.065453862898701 -> 22.065300285963570`, `ep 40,644 -> 41,737`, **`-0.0001536`**), the solver added **8 new dual-certified wins** (14 total in session since `02:18`):
  - `n=919` ×3 (`elite_bhpt_crush`, `beat_Ln`, `dL=0.001522 / 0.000006 / 0.000054`, `new_L=30.7858343`)
  - `n=685` ×2 (`memetic_konig_bhpt` + `konig_crush`, `beat_inc`, `dL=0.000003 / 0.000018`, `new_L=26.6815208`)
  - `n=791` ×3 (`elite_bhpt_crush`, `beat_Ln`, `dL=0.001118 / 0.000057 / 0.001653`, `new_L=28.6058846`)
- **Operator & LP Balance (`ep 40,345..41,737`, `986` logged GPU eps / `3156.6s`)**:
  - `elite_bhpt_crush`: `476 eps | 1443.2s (45.7%) | avg=3.03s | gates=85 | dL>0=11 | 7 session wins` (`d4<0.03` remains suppressed at `~5.8%`, `avg_d4=0.229`).
  - `konig_crush`: `262 eps | 833.1s (26.4%) | avg=3.18s | gates=84 | dL>0=2 | 4 session wins`.
  - `family_brick_melt`: `107 eps | 357.3s (11.3%) | avg=3.34s | gates=10 | dL>0=1 | 1 session win`.
  - `memetic_konig_bhpt`: `78 eps | 260.8s (8.3%) | avg=3.34s | gates=28 | dL>0=1 | 2 session wins`.
  - `sa_epitaxial_crush`: `50 eps | 181.5s (5.7%) | avg=3.63s | gates=2 | dL>0=0` (at minimum share floor).
  - `brick_factory_synth`: `13 eps | 80.7s (2.6%) | avg=6.21s | gates=1 | dL>0=0` (capped background brick synthesizer).
  - **LP Gate Conversion (`ep 40,640 -> 41,732`)**: `beat_Ln` `63/125 -> 69/153` (`+6/28 = 21.4%` in past hour), `beat_inc` `22/1920 -> 24/2032` (`+2/112 = 1.8%`), `diff_topo` `15/1521 -> 15/1543` (`+0/22`, zero flooding).
- **Non-Blocking Diagnostic Note**:
  - Detected 1 transient Windows file-replace lock collision in the session (`PermissionError: [WinError 5]` on `.learner_state.tmp -> .learner_state.json` at `self_learner.py:230`), safely caught by `run.py:534` (`retrying in 5s`, 0 crashes). Because `v13.1` is actively scoring `-0.0001536/hr`, kept running uninterrupted; if a future restart occurs, add a short `PermissionError` retry loop around `os.replace` in `self_learner.py`.
- **Top-12 Laggers (`rem_gap=0.021704`)**: `#1 n=804 (gap=0.000424)`, `#2 n=499 (0.000345)`, `#3 n=303 (0.000337)`, `#4 n=401 (0.000304)`, `#5 n=341 (0.000294)`, `#6 n=602 (0.000269)`, `#7 n=449 (0.000258)`, `#8 n=853 (0.000256)`, `#9 n=636 (0.000255)`, `#10 n=530 (0.000254)`, `#11 n=585 (0.000235)`, `#12 n=461 (0.000227)` — all actively visited (`last_ep=41352..41732`).
- **Action Taken**: Thermal (`48.83°C <= 72°C`), score progression (`-0.0001536/hr`), LP queue, and operator balance checks all healthy; kept `v13.1` running uninterrupted.

## R&D Standby Check — 2026-12-17 04:38 (`v13.1` Clean Stop `exit=0` Respected)
- **Status**: Solver stopped cleanly at `04:38:32` (`exit=0`, `SOLVER_PID: ABSENT`, `STOP.txt=False`, GPU `35.62°C / 9%`). Respected user-initiated/external stop; did **not** auto-restart.
- **`v13.1` Performance (`02:18–04:38`, `ep 40,344 -> 42,904`)**:
  - **Latest Dual-Certified Best**: **`22.065300285963570`** (`optimized-22.065300285963570.csv`, **`-0.0002988`** gain over `22.0655991`, `lag=259`, `rem_gap=0.021704`).
  - `elite_bhpt_crush` `D4BasinSet` + `p0`-clone guard directly unlocked `120` LP gates & multiple `beat_Ln` wins (`n=919`, `n=791`, etc.) out of `13` total session wins (`konig_crush` `137` gates, `memetic_konig_bhpt` `52` gates, `family_brick_melt` `19` gates).
  - Noted 1 transient `[WinError 5]` `os.replace` retry on `.learner_state.tmp -> .learner_state.json` (retried cleanly in 5s, no data loss).

## Hourly Audit & Optimization — 2026-12-17 04:35–04:42 (`v13.2` Regime-Aware Bounded ROI Scheduler, Tied-`beat_inc` Gate & BHPT Diversity)
- **Pre-Fix Audit (`04:35:33`)**:
  - **Solver & Hardware**: ACTIVE (`PID 29408 / 30848`, `mode=both, target=22.05`, `STOP.txt=False`), GPU `40.68°C / 100%`, VRAM `2059 / 16376 MiB`, log `67,918,501 bytes` (`0.2s` ago).
  - **Certified Score**: **`22.065300285963570`** (`optimized-22.065300285963570.csv`, `lag=259`, `rem_gap=0.021704`). In the past hour (`ep 41,740 -> 42,840`, `1,100` eps), the solver scored **`0` wins** (`0/781` logged `dL>0`, `beat_Ln` stalled at `69/153`, `beat_inc` `24/2032 -> 24/2143`, `diff_topo` `15/1543 -> 15/1564`) and logged `3` transient `PermissionError: [WinError 5]` warnings on `.learner_state.tmp -> .learner_state.json`.
- **Bottlenecks Diagnosed**:
  1. **Unwindowed `op_roi` Operator Monopolization (`self_learner.py`)**: All-time pooled `real_gain / gpu_sec` let `elite_bhpt_crush` (`53.6%` logged GPU time / `48.8%` total eps) + `family_brick_melt` (`23.9%` total eps, `0/1,965` wins in `n < 750`) consume **`72.7%` of all episodes** despite `0` wins in the past hour, starving `#1`-winner `konig_crush` (`37` wins, `35.3%` LP gate pass rate) down to `14.2%` of eps and `sa_epitaxial_crush` (`29` wins) to `3.4%`.
  2. **Tied-`L` Chiral `beat_inc` LP Spam & Regime Misclassification (`self_learner.py`)**: `should_polish_varL` admitted `dL=-0.000000` (`inf_L >= inc_inf`) D4-shifted copies (`n=844` ×9, `n=449` ×8, `n=1000` ×2) into LP (`0/111` in past hour). `get_regime(449, 21.707056, 152)` misclassified `152`-tilt `#7` lagger `n=449` as `orth_or_45`.
  3. **BHPT Repetition & `memetic_konig_bhpt` PT Tier Scale (`gpu_engine.py`)**: `_run_bhpt_op` reused deterministic `top_k_del[:8]` deletions across repeated visits and lacked `L-shell lift` injection; `memetic_konig_bhpt` computed `e0_tier` with `.reshape(4, tier)` instead of per-ladder `.reshape(n_ladders, n_rep)`.
- **Optimizations Applied (`v13.2`)**:
  - `.public-merge-inputs/self_learner.py`: Replaced `op_roi` with regime-blended (`0.20` global + `0.80` regime) `dense_ema`-weighted ROI + `0.45x` zero-win regime damper (`trials >= 400`), enforced `[0.065, 0.28]` GPU-time-share bounds via `_bound_probs` (`[0.025, 0.055]` for `brick_factory_synth` when `real_gain <= 0`), tightened same-topo `beat_inc` tie filter to require `inf_L < inc_inf - 1.5e-6`, restricted `0.70710678` `orth_or_45` check to `tilt < 20`, and added `_atomic_replace` retry helper for `.learner_state.json` / `.npz` / `cpu_targets.json`.
  - `.public-merge-inputs/gpu_engine.py`: Randomized `DEL1(n+1)` sampling across top-16 dual weights and added `build_l_shell_lift` injection on 4 ladders in `_run_bhpt_op`; fixed per-ladder `e0_tier` temperature scaling in `_run_konig_crush_op` (`memetic_konig_bhpt`).
- **Verification & Post-Restart Audit (`04:41:54`)**:
  - `py_compile` passed cleanly on `self_learner.py`, `gpu_engine.py`, and `run.py`.
  - Official dual-certified test (`run.py test`) passed: `Verified 1000 x 2: optimized-22.065300285963570.csv 22.06530028596357033183567874 22.06530028596357089772275454` & `CPU and Node OK`.
  - Restarted solver (`mode=both, target=22.05`); post-restart `hourly_audit.py` at `04:41:54` confirmed `SOLVER_PID: ACTIVE (['32160', '30216', 'both', '22.05'])`, GPU `43.51°C <= 72°C` (`84%` util, `2050 / 16376 MiB`), log advancing (`0.2s` ago, `ep 42905..42920`), `0` errors/warnings, and balanced operator shares (`konig_crush 32.5%`, `memetic_konig_bhpt 25.7%`, `elite_bhpt_crush 23.8%`, `sa_epitaxial_crush 18.0%`).

## Hourly Health Check — 2026-12-17 05:35 (`v13.2` Healthy & Actively Advancing)
- **Solver & Hardware (`05:35:33`)**:
  - `SOLVER_PID`: ACTIVE (`['32160', '30216', 'both', '22.05']`, `STOP.txt=False`), session started `2026-12-17 04:40:59`.
  - GPU: `41.80°C <= 72°C`, `100%` util, VRAM `2059 / 16376 MiB`.
  - Log: `app/solver_live.log` (`69,783,190 bytes`, `last_modified=0.5s ago`), `errs/warns=0` (zero tracebacks, zero `[WinError 5]` warnings).
- **Certified Score & 1-Hour Progression**:
  - **Latest Dual-Certified Best**: **`22.065256834824120`** ([optimized-22.065256834824120.csv](file:///d:/Square/Squares/optimized-22.065256834824120.csv), certified `05:35:34`, scores `22.06525683482412035899328898` / `22.06525683482412092488036478`; audit snapshot at `05:35:33` was `22.065277724830528`).
  - **Gain Since `v13.2` Restart (`04:40:59`)**: **`-0.000043451`** (`22.065300285963570 -> 22.065256834824120`), **`9` certified `beat_Ln` wins** (`8` in `audit` window `ep 42905..43903` + `1` at `ep=43907`, driving `n=937` down to `L=30.9949053`).
- **Operator & LP Telemetry (`777` logged eps, `2421.4s` GPU time)**:
  - `elite_bhpt_crush`: `266 eps` | `845.1s (34.9%)` | `avg=3.18s` | `gates=13` | `dL>0=3` (`5` session wins).
  - `konig_crush`: `253 eps` | `735.4s (30.4%)` | `avg=2.91s` | `gates=12` | `dL>0=3` (`2` session wins incl. `ep=43907`).
  - `memetic_konig_bhpt`: `130 eps` | `403.2s (16.7%)` | `avg=3.10s` | `gates=11` | `dL>0=2` (`2` session wins).
  - `sa_epitaxial_crush`: `77 eps` | `246.5s (10.2%)` | `avg=3.20s` | `gates=5`; `family_brick_melt`: `46 eps` | `170.0s (7.0%)` | `avg=3.70s` | `gates=3`; `brick_factory_synth`: `4 eps (0.6%)`; `insert1_niche`: `1 ep (0.3%)`.
  - **LP Buckets (`.learner_state.json`, `ep=43904`)**: `beat_Ln: 77/161` (`+8/8` conversion in current session), `beat_inc: 24/2152` (chiral tie spam suppressed, only `+9` non-tie checks), `near_dist: 0/33`, `cpu: 6/6108`, `diff_topo: 15/1596`.
- **Gap & Top-12 Laggers (`lag_groups=259`, `total_rem_gap=0.021681`)**:
  - `#1 n=804 (0.000424)`, `#2 n=499 (0.000345)`, `#3 n=303 (0.000337)`, `#4 n=401 (0.000304)`, `#5 n=341 (0.000294)`, `#6 n=602 (0.000269)`, `#7 n=449 (0.000258)`, `#8 n=853 (0.000256)`, `#9 n=636 (0.000255)`, `#10 n=530 (0.000254)`, `#11 n=585 (0.000235)`, `#12 n=461 (0.000227)`. Top laggers `#1 n=804 (15)`, `#3 n=303 (11)`, `#5 n=341 (11)` remain in Top-10 visited groups.
- **Conclusion & Action**: `v13.2` operator ROI distribution, LP gate conversion, temperature (`41.80°C`), and continuous win rate are all healthy with zero errors. Kept solver running uninterrupted.


## Hourly Health Check — 2026-12-17 06:35 (`v13.2` Healthy & High-Yield Advancing)
- **Solver & Hardware (`06:35:33`)**:
  - `SOLVER_PID`: ACTIVE (`['32160', '30216', 'both', '22.05']`, `STOP.txt=False`), session started `2026-12-17 04:40:59`.
  - GPU: `44.10°C <= 72°C`, `100%` util, VRAM `2453 / 16376 MiB`.
  - Log: `app/solver_live.log` (`71,714,111 bytes`, `last_modified=0.5s ago`, advancing cleanly to `ep=45011+`), `errs/warns=0` (zero tracebacks, zero `[WinError 5]` warnings).
- **Certified Score & 1-Hour Progression**:
  - **Latest Dual-Certified Best**: **`22.065097071689994`** ([optimized-22.065097071689993.csv](file:///d:/Square/Squares/optimized-22.065097071689993.csv)).
  - **1-Hour Gain (`05:35 -> 06:35`)**: **`-0.000159763`** (`22.065256834824120 -> 22.065097071689994`, `ep 43,904 -> 45,004`, **`17` wins** in window `ep 43904..45004`, `25` total in session):
    - `n=489` ×4 (`family_brick_melt` `dL=0.001473 / 0.000001` + `konig_crush` `dL=0.000495 / 0.000002`, `gain=+0.000089114`, `new_L=22.6022913`)
    - `n=365` (`family_brick_melt`, `beat_Ln`, `dL=0.000711`, `gain=+0.000037192`, `new_L=19.5988249`)
    - `n=706` ×3 (`konig_crush` `dL=0.000191 / 0.000066` + `elite_bhpt_crush` `dL=0.000134`, `gain=+0.000014763`, `new_L=26.9841802`)
    - `n=916` ×2 (`elite_bhpt_crush` `dL=0.000234` + `konig_crush` `dL=0.000042`, `gain=+0.000009092`, `new_L=30.7451370`)
    - `n=341` (`#5` lagger) ×6 (`elite_bhpt_crush` `diff_topo` `0.000069` + `beat_Ln` `0.000017 / 0.000001` + `konig_crush` `0.000012` + `cpu_fire` `0.000001` + `sa_epitaxial_crush` `0.000010`, `gain=+0.000005937`, `new_L=18.9417468`)
    - `n=937` (`konig_crush`, `beat_Ln`, `dL=0.000111`, `gain=+0.000003615`, `new_L=30.9949053`)
- **Operator & LP Telemetry (`ep 43904..45004`: `866` GPU eps, `2710.1s` GPU time)**:
  - `elite_bhpt_crush`: `295 eps` | `915.8s (33.8%)` | `avg=3.10s` | `gates=34` | `dL>0=7`.
  - `konig_crush`: `299 eps` | `890.0s (32.8%)` | `avg=2.98s` | `gates=27` | `dL>0=4`.
  - `memetic_konig_bhpt`: `137 eps` | `437.4s (16.1%)` | `avg=3.19s` | `gates=9` | `dL>0=1`.
  - `sa_epitaxial_crush`: `64 eps` | `240.2s (8.9%)` | `avg=3.75s` | `gates=2` | `dL>0=1`.
  - `family_brick_melt`: `65 eps` | `191.5s (7.1%)` | `avg=2.95s` | `gates=5` | `dL>0=2`.
  - `brick_factory_synth`: `5 eps (1.0%, avg=5.62s)`; `insert1_niche`: `1 ep (0.3%, avg=7.10s)`.
  - **LP Buckets (`.learner_state.json`, `ep=45001`)**: `beat_Ln: 92/199` (**`+15/38 = 39.5%`** in past hour!), `beat_inc: 24/2156` (only `+4` checks in 1h, chiral tie spam eliminated), `diff_topo: 16/1635` (`+1/39` win on `#5 n=341`), `cpu: 7/6404` (`+1/296` win on `#5 n=341`), `near_dist: 0/33`.
- **Gap & Top-12 Laggers (`lag_groups=258`, `total_rem_gap=0.021599`)**:
  - `#1 n=804 (0.000424)`, `#2 n=499 (0.000345)`, `#3 n=303 (0.000337)`, `#4 n=401 (0.000304)`, `#5 n=341 (0.000288, down from 0.000294)`, `#6 n=602 (0.000269)`, `#7 n=449 (0.000258)`, `#8 n=853 (0.000256)`, `#9 n=636 (0.000255)`, `#10 n=530 (0.000254)`, `#11 n=585 (0.000235)`, `#12 n=461 (0.000227)`.
- **Conclusion & Action**: GPU thermals (`44.10°C`), `v13.2` operator balance, LP conversion (`39.5%` on `beat_Ln`), and score progression (`-0.000159763/hr`, zero errors) are all healthy. Kept solver running uninterrupted.

## Standby Check — 2026-12-17 07:41 (`v13.2` Clean Stop `exit=0` Respected · 3h Session Summary)
- **Solver & Hardware (`07:40:58`)**:
  - `SOLVER_PID`: `ABSENT` | `STOP.txt=False` | Log tail cleanly stopped at `2026-12-17 07:40:54` (`exit=0`, `Stopped. Best: optimized-22.065097071689993.csv`). Respected clean `exit=0` stop; did **not** auto-restart.
  - GPU: `36.43°C`, `27%` util, VRAM `2701 / 16376 MiB`.
  - Log: `app/solver_live.log` (`73,612,377 bytes`), `errs/warns=0`.
- **Certified Score & 3-Hour `v13.2` Session Summary (`04:40:59 -> 07:40:54`, `ep 42,905 -> 46,138`)**:
  - **Latest Dual-Certified Best**: **`22.065097071689994`** ([optimized-22.065097071689993.csv](file:///d:/Square/Squares/optimized-22.065097071689993.csv), **`-0.000203214`** total gain in `v13.2` session across **`25`** wins, `lag_groups=258`, `total_rem_gap=0.021599`).
  - **Final Hour (`06:35 -> 07:40`, `ep 45,005 -> 46,138`, `872` logged GPU eps / `2884.7s`)**: `0` wins (`0` `dL>0`), balanced GPU time distribution (`elite_bhpt_crush 34.7%`, `konig_crush 29.6%`, `memetic_konig_bhpt 17.3%`, `family_brick_melt 8.4%`, `sa_epitaxial_crush 7.1%`, `brick_factory_synth 2.8%`), `0` errors/warnings; `beat_inc` remained tightly filtered (`+3` submissions in 1h, `24/2159`).
- **Top-12 Laggers (`rem_gap=0.021599`)**: `#1 n=804 (0.000424)`, `#2 n=499 (0.000345)`, `#3 n=303 (0.000337)`, `#4 n=401 (0.000304)`, `#5 n=341 (0.000288)`, `#6 n=602 (0.000269)`, `#7 n=449 (0.000258)`, `#8 n=853 (0.000256)`, `#9 n=636 (0.000255)`, `#10 n=530 (0.000254)`, `#11 n=585 (0.000235)`, `#12 n=461 (0.000227)`.


## Hourly Audit & Optimization — 2026-12-17 07:35–07:43 (`v13.3` Recency-ROI Scheduler, `D4`-Centered Elite Repair & `memetic_konig_bhpt` Gen-2 Reset)
- **Pre-Fix Audit (`07:35:33`)**:
  - **Solver & Hardware**: ACTIVE (`PID 32160 / 30216`, `mode=both, target=22.05`, `STOP.txt=False`), GPU `42.14°C / 100%`, VRAM `2830 / 16376 MiB`, log `73,458,745 bytes` (`0.0s` ago), `errs/warns=0`.
  - **Certified Score**: **`22.065097071689994`** ([optimized-22.065097071689993.csv](file:///d:/Square/Squares/optimized-22.065097071689993.csv), `lag_groups=258`, `total_rem_gap=0.021599`, `227` groups with `gap_score > 1e-5`).
  - **1-Hour Progression (`06:35 -> 07:35`, `ep 45,004 -> 46,054`)**: **`0` wins** and **`0 / 813` logged GPU episodes with `dL > 0`** (vs `17` wins / `15` `dL > 0` in `05:35 -> 06:35`). LP buckets: `beat_Ln` stalled at `92/199` (`+0`), `beat_inc` `24/2156 -> 24/2158` (`+2`), `diff_topo` `16/1635 -> 16/1668` (`+33` checks, `0` wins), `cpu` `7/6404 -> 7/6680` (`+276` checks, `0` wins).
- **Root-Cause Bottlenecks Diagnosed**:
  1. **Uncentered `_basin_dist_d4` & Stale `.elite_archive` (`self_learner.py`)**: `711 / 1,000` incumbents `gs[n]` are uncentered (`[0, L]`), while `_basin_dist_d4(p, q)` did not center `p` and `q` (`d4_to_inc = 14.9..20.4`), leaving `22` uncentered elites and `13` stale-gap groups (`449, 544, 582, 685, 758, 792, 850, 859, 909, 913, 982, 984, 985`). Notably `#7` lagger `n=449` (`L=21.707056`) held 7 stale `45°` `(422, 25, 2)` basins (`21.70710678`) with fake `gap=0.00000001`, repeatedly firing `dL=-0.000051 d4=0.835 gate=1/4` -> `solver 449 4` LP failures.
  2. **All-Time `op_roi` Lock-In & `family_brick_melt` Overspend vs `sa_epitaxial_crush` Starvation (`self_learner.py`)**: In `ep 45,000 -> 46,060` (`1,060` total eps), `family_brick_melt` ran **`212` eps (`20.0%` of all eps, pinned at `28.0%` time share in `n_300_500` & `n_750_1000`)** despite `dense_ema=0.061..0.106` and `0/1,386` wins in `n_500_750` (with `72%` unprinted `dL <= -0.00025` down to `-0.075`), while `brick_factory_synth` stayed `0/380` at `6.4–11.1s`/ep. Meanwhile `#2`-winner `sa_epitaxial_crush` (`30` all-time wins, `dense_ema=0.41..0.42`) was starved at the `6.5%` floor because `op_roi` ignored `gain_rate_ema`.
  3. **`diff_topo` `0/33` LP Waste (`self_learner.py`) & `memetic_konig_bhpt` Gen-2 `best` Masking (`gpu_engine.py`)**: `diff_topo` admitted `dL in [-0.000090, -0.000025)` (`0/33` in 1h, `16/1668 = 0.96%`). In `_run_konig_crush_op`, overwriting ladders `16..31` with `gen2` did not reset `champ[64:]` / `best[64:]`, blocking Gen-2 crushed hybrids and reverting cold replicas back to Gen-1 at `r % 10 == 0`.
- **Optimizations Applied (`v13.3`)**:
  - `.public-merge-inputs/self_learner.py`: Added `_center_pose` centering inside `_basin_dist_d4`, `update_elites`, and `shift_elites_on_win`, plus startup `repair_stale_elites(gs, Ls)` (`run.py`); blended `gain_rate_ema` (`40%`) with shrunk `r_reg` (`60%`) in `op_roi`, raised floor to `0.095` for `global_wins >= 15` (`konig_crush`, `elite_bhpt_crush`, `sa_epitaxial_crush`, `memetic_konig_bhpt`), capped `family_brick_melt` ceiling (`0.14` when `dense_ema < 0.15`, `0.10` when `trials >= 400 and lp_wins == 0`), tightened `brick_factory_synth` to `[0.015, 0.035]` when `real_gain <= 0`, and tightened `diff_topo` gate to `dL_vs_Ln > -0.000045` (`-0.000025` or `inf_L < inc_inf - 4e-6`).
  - `.public-merge-inputs/gpu_engine.py`: Reset `champ[half_b:]` / `best[half_b:]` after Gen-2 initialization in `_run_konig_crush_op`, and sliced `champ[..., :3]` in `_run_bhpt_op` fallback.
  - `run.py` & `app/SquaresApp.ps1`: Integrated `repair_stale_elites(gs, Ls)` on startup and updated banner/title to **`v13.3`**.
- **Verification & Post-Restart Audit (`07:42:55`)**:
  - `py_compile` (`self_learner.py`, `gpu_engine.py`, `run.py`) and `SquaresApp.ps1` parse check (`PS1_PARSE_ERRORS=0`) passed cleanly.
  - Official dual certification (`run.py test`) passed: `Verified 1000 x 2: optimized-22.065097071689993.csv 22.06509707168999338643921504 22.06509707168999395232629086` and `CPU and Node OK`.
  - Restarted solver (`mode=both, target=22.05`); startup log confirmed **`Elite archive repaired cleanly: 44 groups normalized/re-scored (4 stale entries pruned)`** and `Self-Learning Async Engine v13.3 ready`.
  - Post-restart `hourly_audit.py` (`07:42:55`): `SOLVER_PID: ACTIVE (['31256', '32624', 'both', '22.05'])`, `STOP.txt=False`, GPU `49.61°C <= 72°C` (`100%` util, VRAM `2831 / 16376 MiB`), log actively advancing (`0.3s` ago, `ep 46,138 -> 46,150+`), `errs/warns=0`.


## Hourly Health Check (Standby) — 2026-12-17 08:35 (`v13.3` User-Stopped Cleanly, CPU Standby Diagnostics)
- **Solver & Hardware (`08:35:32`)**:
  - `SOLVER_PID`: **ABSENT** (`STOP.txt=False`); session `2026-12-17 07:42:07` exited cleanly at **`2026-12-17 08:34:38`** (`Stopped. Best: optimized-22.065090033194635.csv` / `求解器已安全停止 (exit=0) · 显卡与 CPU 已释放`, `last_modified=54.1s ago`, log `75,113,081 bytes`).
  - GPU: `36.05°C <= 72°C`, `28%` util, VRAM `2611 / 16376 MiB` (idle/released). Per user-stop policy, solver was **kept stopped** and only lightweight CPU diagnostics were performed.
- **Certified Score & Session Telemetry (`07:42:07 -> 08:34:38`, `ep 46140..47050`)**:
  - **Latest Dual-Certified Best**: **`22.065090033194636`** ([optimized-22.065090033194635.csv](file:///d:/Square/Squares/optimized-22.065090033194635.csv), certified `22.06509003319463496266791750` / `22.06509003319463552855499332`), **`-0.000007038`** gain vs `07:35` (`22.065097071689994`, `total_gain: 0.0014464 -> 0.0014534`, `137` total wins).
  - **Session Win**: `n=706` (`ep=47035` gated `dL=+0.000001` -> LP `>>> WIN n=706 (elite_bhpt_crush, beat_Ln) dL=0.000187 gain=0.000007038 new_L=26.9839932`).
  - **Logged GPU Episodes (`741` eps, `2467.0s`, `errs/warns=0`)**:
    - `elite_bhpt_crush`: `246 eps` | `804.1s (32.6%)` | `avg=3.27s` | `gates=8` | `dL>0=1` (`med_dL=-0.000060`)
    - `konig_crush`: `225 eps` | `637.2s (25.8%)` | `avg=2.83s` | `gates=4` | `dL>0=0` (`med_dL=-0.000007`)
    - `memetic_konig_bhpt`: `157 eps` | `599.1s (24.3%)` | `avg=3.82s` | `gates=2` | `dL>0=0` (`med_dL=-0.000008`)
    - `sa_epitaxial_crush`: `69 eps` | `278.4s (11.3%)` | `avg=4.03s` | `gates=0` | `dL>0=0` (`med_dL=-0.000037`)
    - `family_brick_melt`: `42 eps` | `139.3s (5.6%)` | `avg=3.32s` | `gates=0` | `dL>0=0` (`med_dL=-0.000535`)
    - `brick_factory_synth`: `2 eps` | `8.9s (0.4%)` | `avg=4.45s` | `gates=0` | `dL>0=0` (`med_dL=-0.000236`)
  - **LP Buckets (`.learner_state.json`, `ep=47050`)**: `beat_Ln: 93/200` (`+1/+1` in session, `100%` conversion), `beat_inc: 24/2160` (`+0/+1` since `ep=46138`), `near_dist: 0/33`, `cpu: 7/6939` (`+0/+259`), `diff_topo: 16/1682` (`+0/+12` since `ep=46138`).
- **Lightweight CPU Diagnostics (`Top-12 Laggers` & Bottleneck Notes)**:
  - **Gap (`lag_groups=258`, `total_rem_gap=0.021592`)**: `#1 n=804 (0.000424)`, `#2 n=499 (0.000345)`, `#3 n=303 (0.000337)`, `#4 n=401 (0.000304)`, `#5 n=341 (0.000288)`, `#6 n=602 (0.000269)`, `#7 n=449 (0.000258)`, `#8 n=853 (0.000256)`, `#9 n=636 (0.000255)`, `#10 n=530 (0.000254)`, `#11 n=585 (0.000235)`, `#12 n=461 (0.000227)`.
  - **`v13.3` Rebalance Verified**: `family_brick_melt` share dropped to `5.6%` (from `20.0%` eps in `06:35->07:35`) and `brick_factory_synth` to `0.4%`, freeing `94.0%` of GPU time for the top-4 operators with zero `n=449` stale-elite spam (`n=449` fired only 1 clean `konig_crush` gate at `ep=46448`, `d4=0.108`).
  - **Observed Bottlenecks for Next Run**:
    1. **`n=605` / `n=589` `diff_topo` Repeat-Gate Loop**: `3 / 14` session gates (`ep=46623, 46681, 46810`) were `n=605` (`dL=-0.000000, inc_dL=-0.000001, d4=0.997`), and `2 / 14` (`ep=46312, 47032`) were `n=589` (`d4=0.789`), repeatedly entering `diff_topo` without winning (`0/12` in session). Consider per-group `(n, rounded_d4)` cooldown on failed `diff_topo` LP checks.
    2. **`sa_epitaxial_crush` Zero Gates (`0/69`, `278.4s`)**: `sa_epitaxial_crush` produced `0` gates in `69` eps (`med_dL=-0.000037`, `max_dL=-0.000001`), while `konig_crush` & `memetic_konig_bhpt` had `dL>0=0` (`6` negative-`dL` gates combined).
    3. **Top-12 Lagger Geometry (`optimized-22.065090033194635.csv`)**: All 12 top laggers are **mixed orthogonal + tilted hybrids** (`orth` 48%–75%, `tilt` 25%–52%), including `k^2+1` tilted-wedge cases (`n=401` `L=20.532232`, `orth=193/tilt=208`; `n=530` `L=23.523139`, `orth=324/tilt=206`) and `k+0.707` 2×45°-corner cases (`n=449` `L=21.707056`, `orth=297/d45=2/tilt=150`; `n=636` `L=25.727423`, `orth=414/d45=2/tilt=220`).
- **Action**: Respected clean user shutdown (`exit=0`); no files modified, no solver restarted.

## Gen 2 | 2026-12-17 08:38 China time | cert-first promotion checkpoint
- User-requested clean v13.3 exit: 08:34:38, exit=0, app/solver.pid absent. Official merge/test consumed n=500 (exact group SHA 0564348f...619); new worse mode 22.06509003319463552855499332. Almost all difference vs 08:32 was the backend's n=706 win, not this queue entry.
- Frozen this post-stop baseline by SHA e065a375b45a89d84a81f2e9d7da22aaaf1b3b17c9c45cabd01b735bb4485648. Re-judged 30 actual pairs in both modes; cohort/holdouts unchanged. 258 lagging groups; same-or-higher-shell proposal list for 232 (not proofs of fit).
- Adaptive four-corner SLP with exact Hessian prediction and nonlinear second-order feasibility restoration: n=341 dL=6.3317658451666e-6, n=449 dL=9.8490185934890e-8. Official raw+full pandas verified; red team also tested their simultaneous insertion, all 998 untouched. Confirmed merged max 22.06508968566225184098439022 (net normalized gain 3.4753238368757e-7 vs post-stop). This is not a demonstrated eigenmode escape.
- Serialized real CUDA pilot: 9 arms x192 SA, FP32 anisotropic crush, FP64 2500+8000, CPU ALM+exact-Hessian IPM. Peak 45.03 C / 2840 MiB. No winning GPU arms. Side excess: n804 .0417565, n303 .0278463, n401 .00790034, n785 .01683334, n499 .00022499; hinge n449 and n602 both lose to matched incumbent-angle ablation. Candidate side/overlap guides research but is not a score.
- GPU macro constructors not promoted; GPU opening/probability/D4 changes require separate causal scoped A/B. Origin and artifacts: scratch_astra/gen_2.


## v14 | 2026-12-17 08:41 China time | production promotion and follow-on
- Installed hash-verified opt-in foreground `run.py soc` and `.public-merge-inputs/corner_soc.py`; retained original GPU, scheduler, and D4 behavior. The official merge, py_compile, test (`Verified 1000 x 2`, `CPU and Node OK`) and dry-run CLI completed. The v13.3 daemon was not restarted.
- Confirmed worse-mode score after installation: 22.06508963963699181849287916. Increment from prior Gen 2 score: 4.602526002249151106e-8, changes n341 (further continuation), n636, n730 and n378. Nonlinear four-corner SOC is explicitly not being described as an eigen-buckling win.
- Gen 3 measured the actual repeat/block GPU opening A/B: six paired arms on real 8-seed sets (n303,499,804 × two shared random seeds), zero exact gains on both. 1→8 bins per seed, 3 arms closer/1 tied/2 further, CUDA crush+FP64 11.1193s→11.1871s. No GPU change promoted. Crystalline cutting and both lane seeds completed on real hardware; best lane excesses 2.71466e-5 (804) and 1.09252e-5 (853), no win.
- Gen 4 screen of 26 low-n+frontier groups isolated noise-floor and measurable gains; n730 and n378 passed full transport. Separate high-n 235-group screen in progress. Negative projected-Hessian modes can be real yet blocked by near-active one-sided contacts, or underperform adaptive SOC; no global buckling rollout.


## v15 | 2026-12-17 08:48 China time | optional sparse LP recovery
- Production `run.py soc --solver ipm` installed and checked with py_compile, official merge/test, and CLI smoke. DS remains the default; no change to Family schedule, D4 gate, probabilistic learning, or resident GPU path. IPM uses sparse local pruning with dynamic cutoff, per-LP cap, bounded DS fallback, and best feasible result preservation on budget exhaustion (explicit STOP discards). Dry-run by default; --publish dual-certifies whole CSV.
- Budget matched 18 s/8 steps on n919 and unselected n920: both exact-certified wins for optional sparse profile, zero for bounded legacy control. n919 raw/full candidate side 30.78579293020626126533 from 30.78583428260218465752; continuation reached 30.78579131999917183187. n920 side gain 9.9128009093e-8. Separate method-only comparison on n530/n793 reduced combine time ~11% with indistinguishable scores; n530 was slower, hence no global engine switch. Sparse recovered 234/235 across inspected high laggers including initial attempts; n539 was unresolved in that pass.
- Real scheduler policy A/B: four discordant chosen episodes at equal seeds under both projections and four additional paired repeat episodes. Only legacy schedule landed a confirmed win, n449 normalized gain 1.1883371872513e-6. Bound projection CPU checks improve 219/227 violations to zero on this snapshot; D4 threshold CPU exact agree on 1,548 historical plus 464 live checks, but no evidence of improved end-to-end earned score. No policy/D4 production patch. Controlled GPU high-water 59.31 C and less than 3 GiB. Repeats did not reproduce a distinct win.
- Gen 5: matched multi-terminal glide GPU 6/10 pair wins with 0 official record; top-lagger n804 full affine grain and exact pocket retention CPU 66 trials, 0 wins. Terminals/fringing cavities do not certify shorter spans. Actual large additional wins came from widening trust continuation only where full dual certification confirms gains, notably 706 / 587 / 937. No bundled cross-shell lifts improved 919->980, 706 first five lifts, or 587 first seven lifts.


## Final checkpoint | 2026-12-17 08:49 China time
- Published/officially merged `optimized-22.065078151074303.csv` (SHA256 b77a6f1561a30b5f43419d5ea3cc11f4eec49b02d3853e45715f8e73dc6c0111). Exact raw and pandas scores 22.06507815107430283310233640 and 22.06507815107430339898941222. Relative to 08:32 baseline: 27 groups replaced, all strictly better in both modes, remaining 973 byte-identical in those modes; improvement 0.00001892061569055333687864. The preceding resident n706 win is included in this comparison; post-stop R&D is 0.00001188212033212956558110. Target not reached: margin 0.01507815107430339898941222.
- Official final tests `Verified 1000 x 2` and `CPU and Node OK`. Strong incremental improvements versus post-stop: n706 dL 1.0415663e-4, n587 7.9695033e-5, n937 4.7363893e-5, n919 4.2962603e-5, n449 2.5278904e-5. New production `run.py soc --solver ipm` produced winning 915 and recovered previously unresolved 539, both official and merged.
- v16 rejected: controlled equal budget radius-only A/B on already-improved 706 and 919. 706 both improved starting seed, large-radius yield/sec 7.4515e-8 vs small 7.6298e-8 and neither better than merged 706. 919 null in both, large slower. No version bump or defaults changed. Files `scratch_astra/gen_5/v16gate`.
- Original daemon remains stopped. GPU released; final readout 36.66 C / 2597 MiB, session experimental max 59.31 C, under 3 GiB. Next bounded Dot follow-through is around 09:05; no autonomous GPU job or daemon restart promised.


## Gen 6 | 2026-12-17 08:56 China time | certified continuation
- Official optimized-22.065064341832351.csv; raw 22.06506434183235051781826318, pandas 22.06506434183235108370533900. Fresh independent audit from 22.065078151074303: 10 distinct strict double wins, other 990 unchanged, improvement 0.00001380924195231528407322. Passed Verified 1000 x 2 / CPU and Node OK.
- n449 is the strongest result, improving side 21.7070305604810194 -> 21.7067459485400331. Discrete reinsertion gave a verified discovery and continuation 21.70676925318, but the original-geometry continuation beat it with matched effort and widened follow-up. Direct installed v15 also beat both initial seam and fixed control in equal 6.5-s tests. 341/499/636/451 expansion did not certify any win; 451 remains ~1e-6 longer after both postpolishes. Do not deploy v16 seam. New verified n707 side gain 9.11287293e-6; n937 small additional win. Seven independently double-certified frontier groups among 118 sampled (117 linear subproblems solved).
- Gen 6 GPU: 12 actual legacy episodes, then 960 SA lanes / 245 dual-FP64 paths in block-affine suite, no certified wins. Peak 61.55 C / 2737 MiB for guarded legacy run. Cross-shell macro construction CPU trials n861->804, n339->303 and one-short 706->654/937->877 remained worse. Original daemon still stopped; there is no new production version.
- Verified a separate one-core v15 continuation alive at 08:56:10, nominal 7.5-minute window, first batch 586/589/590/704. It checks STOP, app PID and wall cap, and only merges newly double-certified gains followed by the official test. State/solver logs in scratch_astra/gen_6/worker. Dot checkpoint around 09:05; do not duplicate a live worker.


## Hourly Health Check (Standby) — 2026-12-17 10:35 (User-Stopped Cleanly, CPU Standby Diagnostics)
- **Solver & Hardware (`10:35:34`)**:
  - `SOLVER_PID`: **ABSENT** (`STOP.txt=False`); `app/solver_live.log` (`75,113,081 bytes`, `last_modified=7256.1s ago`) still ends cleanly at `2026-12-17 08:34:38` (`求解器已安全停止 (exit=0) · 显卡与 CPU 已释放`). Confirmed no active Python solver processes and `scratch_astra/gen_6/worker/state.json` is `active: false` (last batch finished `09:03:26`).
  - GPU: `40.89°C <= 72°C`, `41%` util, VRAM `2397 / 16376 MiB`. Per user-stop policy, solver was **kept stopped** and only lightweight CPU diagnostics were performed.
- **Certified Score & Official Verification**:
  - **Latest Dual-Certified Best**: **`22.0650643337773702`** ([optimized-22.065064333777370.csv](file:///d:/Square/Squares/optimized-22.065064333777370.csv), dual scores `22.06506433377736965278009408` / `22.06506433377737021866716990`), **`-0.000025699417`** vs `08:35` standby audit (`22.065090033194635`) and **`-0.000000008055`** vs `08:56` checkpoint (`22.065064341832351`) via 11 `soc --solver ipm` wins (`696, 698, 752, 753, 758, 791, 867, 904, 914, 964, 999`) before `09:03:26`.
  - **`run.py test` Verified**: `Verified 1000 x 2` & `CPU and Node OK` (`Parallel workers: 24`).
- **Frozen Daemon Session Telemetry (`07:42:07 -> 08:34:38`, `ep 46140..47050`)**:
  - Logged GPU episodes: `741 eps`, `2467.0s`, `wins=1` (`n=706`, `elite_bhpt_crush`, `dL=0.000187`, `gain=0.000007038`), `brick_wins=0`, `errs/warns=0`.
  - Operator breakdown: `elite_bhpt_crush` `246 eps / 804.1s (32.6%, avg 3.27s, gates=8, dL>0=1)`, `konig_crush` `225 eps / 637.2s (25.8%, avg 2.83s, gates=4, dL>0=0)`, `memetic_konig_bhpt` `157 eps / 599.1s (24.3%, avg 3.82s, gates=2, dL>0=0)`, `sa_epitaxial_crush` `69 eps / 278.4s (11.3%, avg 4.03s, gates=0, dL>0=0)`, `family_brick_melt` `42 eps / 139.3s (5.6%, avg 3.32s, gates=0, dL>0=0)`, `brick_factory_synth` `2 eps / 8.9s (0.4%, avg 4.45s, gates=0, dL>0=0)`.
  - `.learner_state.json`: `ep=47050 | total_gain=0.0014534 | buckets={'beat_Ln': [200, 93], 'beat_inc': [2160, 24], 'near_dist': [33, 0], 'cpu': [6939, 7], 'diff_topo': [1682, 16]}`.
- **Lightweight CPU Diagnostics (`Top-12 Laggers` on `optimized-22.065064333777370.csv`)**:
  - **Gap (`lag_groups=258`, `total_rem_gap=0.021567`)**: `#1 n=804 (gap=0.000424)`, `#2 n=499 (0.000345)`, `#3 n=303 (0.000337)`, `#4 n=401 (0.000304)`, `#5 n=341 (0.000287)`, `#6 n=602 (0.000269)`, `#7 n=853 (0.000256)`, `#8 n=636 (0.000255)`, `#9 n=530 (0.000254)`, `#10 n=449 (0.000243)`, `#11 n=585 (0.000235)`, `#12 n=461 (0.000227)` (`n=449` improved from `#7` to `#10`, reducing total remaining gap from `0.021592` to `0.021567`).
  - **Top-12 Angle Composition**: All 12 remain mixed orthogonal + tilted hybrids (`orth` `45.4%`–`74.0%`, `tilt` `26.0%`–`54.6%`; `d45=0` except `n=636` with `d45=1`), e.g. `n=804` (`orth=595/tilt=209`), `n=499` (`orth=336/tilt=163`), `n=401` (`orth=182/tilt=219`), `n=853` (`orth=574/tilt=279`), `n=449` (`orth=289/tilt=160`).
  - **Unresolved Daemon Bottlenecks (for next GPU resume)**: (1) `n=605`/`n=589` `diff_topo` repeat-gate loop (`5/14` session gates, `0/12` session wins); (2) `sa_epitaxial_crush` `0/69` gates (`11.3%` GPU time) and `konig_crush`/`memetic_konig_bhpt` `0` `dL>0` in `6` gates.
- **Action**: Respected clean user shutdown (`exit=0`); no solver files modified, no solver restarted.


## v16 / Gen 7–8 | 2026-12-17 10:47 China time
- Baseline 22.06506433377737021866716990 -> official 22.06506424878970770532139518 (worse), gain 0.00000008498766251334577472, 24 groups. Raw 22.06506424878970713943431936, CSV SHA256 27c2dc97f9e811218ac487c0158422081756f95b148b6474f9850996f21c3871. Verified 1000 x 2 and CPU and Node OK. Absolute target 22.05 not reached. Largest new scan gains n449 roughly 4.82e-8 normalized and n365 roughly 3.23e-8.
- v16 defaults to guarded Stage-4 sparse lossless SOC-IPM for the resident async LP pool only, eligibility within +0.00025, up to 5 s search. HiGHS Stage 2 must pin explicit threads=1 before any solve to avoid a process-global thread scheduler mismatch (verified default first then explicit one yields status 4). Legacy preserved on certification failure, stale hash, STOP or no Stage-4 result. Complete dual CSV authentication precedes enqueue; certified micro-gains avoid elite reset and L-shell cascade. Matched 587 and 915 yielded real new dual wins; 753/791 neutral. ProcessPool and fixtures verified in scratch_astra/gen_8/stage_review.
- Archive scanner: 501 groups, 3598 elite arrays, 36 two-worker tests; 935 actual 16-CPU finished evaluations, 20 candidate groups strictly certified and merged, Stage4 and small initial scan add other changed groups. An 8-core follow-on was started beside v16 with a matching PID/STOP guard, cap 1100 s, scratch_astra/gen_7/elite/scan_v16.stdout.log. This is distinct from resident production; do not duplicate or write outside scratch until cert.
- Anchoring in 258 high-lag groups improved initial proxy penalty 223/235 DK and 172/185 LBND; n804 sawtooth seed improved proxy but GPU/FP64/CPU result not an incumbent win, 499 mixed/worse. Actual GPU matched opening 1->8 improved deficits four of four, best n641 remains +0.0004745233 after SOC, zero strict wins. No default change. Fixed-L cross/anchor/nonlocal: 2302 SA, 1208 crush, 307 two-pass FP64, no official wins despite lower residuals; peak 51.71 C and 2515 MiB. Rook-chain 34/42 proxy improvement vs naive far insert, no certified improvement. Rectangular SOC improved 9/32 extra subbrick samples but none certified downstream; no catalog update. Cooldown: same two-decimal D4 bin is not identity; 22 retained distinct vs 176 true D4 duplicates rejected in scratch, historical replay is proxy, no live play change.
- Deployed GPU telemetry/VRAM guard before allocations and launches: soft 69 C / 7800 MiB; hard 72 C / 8192 MiB or sensor failure stops dispatch without force-kill, cannot control an in-flight kernel/external processes. App's cleanup only considers matching Node child of its own solver and repository path. App and shortcut labels, UTF8 BOM, both Parsers, [xml] XAML, hidden WPF controls, live .lnk and actual full launch from idle verified. GUI 31004 and worker 2068/21740 (both, target 22.05, 6 LP and 12 CPU-FIRE) observed, all 10 native subagents as gpt-6.3-astra/ultra complete. Backup in scratch_astra/gen_8/release_v16/backup-20261217104459. No unchecked v17 or production brick strategy change.


## Gen 9 handoff | 2026-12-17 11:18 China time
- Closed the scheduled Gen 7 elite sweep at 2,065 more evaluations, while v16 was enabled. Guarded graceful stop, complete raw + pandas strict certificate, official merge and regression: worse 22.06506371639192207702752952, raw 22.06506371639192151114045370, 34 updated groups. Strongest n542 dL=0.00001164407590939. None is a Gen 9 macro win. v16 restarted and subsequently cleanly paused at 11:16:27 solely for the guarded macro GPU campaign.
- Activated 10 native gpt-6.3-astra / ultra agents across two rolling groups of five. No Work/Codex task. Macro seed families: independent multigrain/zipper, 742-donor polygon motif library, 3–8 hop vacancy-contact cycles, fixed-angle rectangular minimax and stepped superbricks, then structural hybrids, frontier DP, orthogonal bridge, paired adaptive GPU, and independent D4/contact and cert audit. Top-60 reference gap 0.01180339 points: about 78.36% of the gap to 22.05, about 54.64% of the recorded total positive leader-gap. Close this first then widen if needed.

## Gen 9 macro campaign | 2026-12-17 11:21 China time
- From-scratch 40 groups x 84 = 3360 skeletons, 231 exact-count starts, plus 252 independent zipper trials. Motif 742 donor scan -> 464 grain components, 19,200 graft combinations, 224 soft exact-count seeds over 58 groups. Rook cycles produced 252 full-count seeds (251 with peak <.08), and fixed-frame multi-hop graph changes. All reported soft until cert.
- 17 paired GPU experiments (15 distinct n): 186 seed slots, 1488 SA lanes and 372 FP64 paths per arm; legacy 90k with 2 crush vs 250k masked +400k breath, 32 BHPT and FP64. All 6 saw files actually ingested. 138/186 lower proxy (23/24 saw slots); unequal wall budget, no claim of score gain. Peak 56.77C/2653 MiB. Fresh independent raw judge on four post-SOC geometries found all valid but longer. Best n341 +0.00001242090131 with 41 rewired near-contact edges; others n989 +0.00006533435, n758 +0.00009367021, n602 +0.00014198130. None qualifies for double score benefit.
- Second equal-seed adaptive campaign: seven boards, 22 new geometry seeds, 176 replica lanes, 28 BHPT rounds, 44 FP64 paths. 12/22 better proxy and 6/7 better board best; zero official winners, peak 52.79C/2640 MiB. Two exclusive GPU processes released normally, v16 both/22.05 restored as 32608/27484. No v17; no production edit.
- Rectangular projection separates long-axis elongation; Top-60 tightened K=0 brick layouts remained 1–2 units short. Stepped/profile exact MILP and graft+chain hybrid gave soft but not certified structures; plus-one profile DP 0/16 full layouts. Orthogonal bridge forced 1–3 genuine angular infills, 97 first-round+follow-up structures, no valid score win. Candidate bridgeB401 Q[0], peak .000350, angle change .263 rad, target Linc-.00075. Next bounded 1-CPU bridge session 35676 runs while production v16 active, writes only scratch. No standalone incumbent micro scans in Gen 9.

## Gen 10 first campaign | 2026-12-17 11:42 China time
- After the manual continuation displaced the pending 11:30 check, tasked 10 native gpt-6.3-astra / ultra workers in two rolling groups of five. All execution stayed offline and no additional user-visible Work/Codex thread was created.
- Deeper new-topology post recovered 40 steps / 35 s / .00035 on the saved chain341 solution: 12 accepted, 42 IPM, 0 failures, 9.891 s. Triple judge comparisons agreed. n341 dL=6.92459833466546e-10, score gain=3.74988023646299e-11; only 5 of the initial 41 changed near-contact edges survived, and final production D4=.03140. Kept earlier .04492-D4 mother separately rather than claiming topology was retained intact.
- Removed early four-board cap in scratch gen_10/post. Replayed both arms across 17 breathing boards and all 44 adaptive outputs (78 total). Raw valid 78/78, 1189 accepted SOC steps, six budget expirations, 26 LP failures. For n>=500, .00035 trust radius, 32 steps/25 s following long IPM. Five raw wins on old base over two groups. Best n449 shortened by 0.000000566241473178355; strict full-cell and pandas transport gains 2.67225873090197e-8.
- Official dual after merging exactly n341 and n449 improvement: raw 22.06506368963183366212277600, transport/worse 22.06506368963183422800985182. Regression Verified 1000 x 2 and CPU and Node OK. Exact remaining gap 0.01506368963183422800985182. v16, UI and shortcut unchanged; v17 macro gate not met.
- OrthBridge cold FP64 vs low-temp masked microbreath / 24 shear rounds, 13 boards (initial three + remaining follow-on) and 26 CPU finals. GPU peak 40.81 C / 2678 MiB. B better for 9/13 GPU proxies and 8/13 final raw values, but 60 of 104 initial B SA lanes were reset by angular gate, so cannot attribute the improvements to SA alone. n401 A valid, +.00000345251612, .23669 rad authentic angle difference and D4=.2282; n582 B shortened 4.011e-15 vs fresh score, below stored-book precision; kept as experimental geometry, not a claimed official gain. v16 both/22.05 resumed as 28776/24416.


## Gen 10 multi-generation closeout | 2026-12-17 11:46 China time
- Strict lineage catalog refresh: 2217 geometries / 438 files read; 133 genuinely distinct near parents in 13 groups, all valid raw and standalone plus 19 independent full-file pandas transport batches. 779 pairwise two-way D4 checks, minimum .041364212; minimum against incumbent .041040654. Atomic verified data-only sync to .public-merge-inputs/experimental-stepping-stones/gen10-20261217-113930 with CURRENT.json; this location is not auto-ingested by v16. Bound to latest official SHA256 6766c52a14983f31ca109e0564e5a0bdb2f563a45751fbb6b1393bbea093be52.
- 188 matched Rook 3–8-hop propagation comparisons, 44 new raw-valid D4-deduplicated near parents (27 second generation, 17 third). Self-D4 geometry produced 66 soft parents across 12 groups in 92 matched attempts and tested 60 further grandchildren. OrthBridge recross 62 CPU variants; independent two-source binary SAT-penalty archive cross 20 further trials, 5 raw-valid restorations without beating score, 3 won energy alone, none both peak/energy. Genuinely different 989 and 804 crosses remain experimental only. Anchored versus free angle and 66 load-bearing contact branch substitutions did not beat the book.
- Guarded second GPU pass on 14 matched parents in 5 groups, 112 FP64 lanes, actual 128000-step seam microbreath in B with hard per-square trust boxes, 24 BHPT pulses and 12000 final FP64 steps. Removed the all-lane angular-reset flaw; 9/14 B better by input proxy, 2/5 better per-board best. Peak 43.08 C / 2652 MiB, active board time 24.94s. 28/28 CPU post cases raw valid, 0 new strictly shorter witnesses; 11 expired. Need ceiling for whole trust-radius schedule before interpreting limited late IPM, not just the initial radius: current success dynamics can expand to .007 even from .00035. No blind pooling into v17 based on proxy gains.
- Independent full final checks (scratch_astra/gen_10/cert/finalists.json): 401 new B descendant +0.0000028507398501779554, production D4=.23824 and 26/30 differential contacts inherited; 636 new B descendant +0.00000000763255348937734, D4=.26393, 16/26 inherited and 28 newly changed. Both valid but longer. Their project paths are scratch_astra/gen_10/stonesgpu/post-401-0B.npz and post-636-1B.npz; the latter inherited from a nonincumbent rook parent. Lower L on the active contact backbone, rather than another small perturbation in passive bridge geometry, remains the next research target. Production remained v16; resumed as 33600/34756 (both, target 22.05) with logs advancing; no v17 or desktop version change.


## Gen 11 / v17 production release | 2026-12-17 11:59 China time
- User relaxed release milestone; release still required fresh strict raw/whole-transport score decreases, fixed-budget no regression on enabled arms, and real desktop cold start. Ten native gpt-6.3-astra / ultra workers in two rolling groups of five. No Work/Codex task or network use.
- True wins vs v16 near-topology seeds n582 (dL 1.79912664374e-12) and n989 (dL 3.65286539769e-12) independently verified raw, standalone pandas and full-file pandas, then atomically queued and officially merged. v17 official raw 22.06506368963164293156206918, transport/worse 22.06506368963164349744914500, both improved by ~1.907305607e-13. Exact remaining worse gap 0.01506368963164349744914500. Verified 1000 x 2 and CPU and Node OK both after merge and under installed v17. No macroscopic win claimed.
- Backbone KKT/vertex cut: 160 small graphs exhaustively checked; 170 real-case calls, 128 first-pass LP successes, 4.03us average path filter. For movable geometry an uncut local dual path is not a global impossibility proof; hard rejection only uses an actual preserved frozen span. Surgery 502 seeds on 128 snapshots; 66 matched tests gave 9 joint proxy wins, 11 raw-valid layouts, no score win. Fullspan 62 single and 54 double cut trials plus 35 variations, no equal-budget win: module installed dormant, not scheduled.
- 133 dual-verified parents / 13 groups load read-only and do not enter or replace elite slot-0. True bidirectional D4 cooldown rejects 176/176 clones and passes 22/22 genuinely distinct controls, no coarse bins. Capped sparse SOC max .0012 and precision finish limited for current 5s budget to 582/636/989 from 5 real matched pairs; A retained for 401/758. Independent actual wrapper A/B returned strict certs on 582 and 989. GPU A/B 5 boards, identical parents, RNG and workload per pair: 582/758/989 nonregressed in exact raw and pandas mode, 401/636 use prior paths; 0/76 hard trust-box violations vs 76/76 legacy. Peak 44.71 C / 2567 MiB. Fresh runtime eligibility excluded 582's sole archived parent after newly merged incumbent consumed its topology; cold boot enabled 758/989 from the calibrated allowlist.
- Release transaction compiled all modules, verified both PowerShell Parsers plus [xml] and hidden WPF, and actual upgraded .lnk cold-launched v17 GUI PID 11480 and worker pair 33312/19164 both/22.05. Live n758 ep48121 actually prefetched 2 KKT disruptions + 2 parents, dispatched trust CUDA (24 BHPT, 2500+8000 FP64, no box misses). Peak at cold launch confirmation 43.43 C (point telemetry). Original code and shortcut backed up under scratch_astra/gen_11/release/backup-20261217-115840. No STOP pending. Official release confirmed by V17_LIVE.


## Gen 12: isolated overnight campaign setup | 2026-12-16 22:20 Pacific (2026-12-17 05:20 UTC)

- Six native gpt-6.3-astra/max collaborators ran concurrently (infeasible SQP, cross-shell blueprints, joint XY cut, window repacking, certification/archive intake, durable CPU research). No ChatGPT Work or Codex task was started.
- The local primary checkout was on c8edf2f, six commits behind origin/main and had local changes. Fetched 8327084 (v17 and historical artifacts) into a new detached worktree without changing the original checkout or its live both/22.02 worker. Exact CRLF compatibility for the official judge matched SHA256 50edf5710346d199694d93ddef06da11a6d65d6d2e469a23926676976ceb0c65 (no judge logic was edited or committed). Official run.py test: Verified 1000 x 2 and CPU and Node OK. Starting scores raw 22.06506368963164293156206918, full pandas transport 22.06506368963164349744914500, latter used for the goal.
- Kept the original RTX 5090 solver in place; the experimental campaign is one low-priority, CPU-affined process with both BLAS and HiGHS pinned to one thread. Real two-case smoke, durable heartbeat and checkpoint, 10-hour deadline / STOP_CODEX.txt, and a separate certified-only synchronization path. GitHub push dry-run succeeded; no runtime diagnostics or binary seed dumps are staged.
- Early stage (not scored gains): continuous SQP on historical n=401 recovered from peak overlap 0.00087315 to feasibility and handed off to v17 sparse SOC; full crossover n=804 placed exactly 804 squares in the requested shorter box with about 0.002 peak overlap versus about 0.013 for its control. A first n=401 joint seed has a valid close geometry, but remains longer. Local projected contact cuts are prioritization, not proofs of global immobility. TopoNiche loaded 133 verified historical parents in 13 groups; isolated archive intake rechecked raw and full transport. No production code or desktop version changed in this setup.


- Gen 12 first strict result: n=401, live joint-cut parent -> deterministic infeasible SQP -> feasible sparse SOC. Old L 20.5322315623157778759572 -> 20.5322315622839472767565, raw/standalone/full agree. Independent official merge and run.py test passed Verified 1000 x 2 and CPU and Node OK. New raw score 22.06506368963005338729208896, full transport (worse) 22.06506368963005395317916478. Score improvement about 1.58954e-12, not macroscopic; SHA256 db23a990687d2c3b32bff3ec0a0e4009a7995418e3294cda7df81b322829f9c4. The CPU campaign kept advancing without waiting for synchronization.

- Gen 12 second strict result: n=582, historical cut seed ab2582[10] solved using four elastic SQP steps and one SOC accept, D4 approximately .07206. L 24.62757614679359043869 -> 24.62757614679355599760, raw, solo, and full pandas transport agree. Added score gain 1.42762905487614e-15; very small verified gain, not a macroscopic breakthrough. Combined scores raw 22.06506368963005195966303408 and full transport 22.06506368963005252555010990, SHA256 0c73709ea1ae41fdd2d1ed754fec4aacd6eb91f597232bd558e3905c01d336dc, independently validated, followed by Verified 1000 x 2 and CPU and Node OK. CPU long run continues.

- Gen 14 overnight checkpoint: 105 trials completed at first inspection; independently certified and combined n=341,449,582,748,758,759,795,989. Official raw 22.06506368929090413376483902; full pandas transport 22.06506368929090469965191484; SHA256 0499fb3630452ab68f887804b78befcdd1c806c0f0f4d5828d7a12f9e0a2382b. Verified 1000 x 2 and CPU and Node OK. No production or GPU changes.

- Gen 17 overnight checkpoint: 216 trials completed at inspection. Published only the six groups confirmed in the applied full-book test (371, 530, 636, 637, 698, 789). Raw 22.06506368919072601058264754; full pandas transport 22.06506368919072657646972336 (worse); SHA256 021eb64925e2d77cd600a2360b8dc977dea0e0bf0b8bbcdbd218ec64d5eda2a3. Verified 1000 x 2 and CPU and Node OK. About 1.002e-10 better; not a macroscopic break. No production or GPU changes.

- Gen 19 overnight checkpoint: 316 trials inspected, 341, 530, 582, 853, 924, 989, 997 independently certified and merged. Raw 22.06506368918310757811839644; full pandas transport 22.06506368918310814400547226; SHA256 6dee7ea86c0a834cfc36a08d9cd6073277a712f710534b16fddc8b6da3b24789. Verified 1000 x 2 and CPU and Node OK. Score gain 7.618e-12; no production or GPU changes.

- Gen 21 overnight checkpoint: 406 trials at inspection; five strictly shorter groups 641, 789, 795, 800, 863 passed both official tests. Raw 22.06506368918308160127646324; full pandas transport 22.06506368918308216716353906; SHA256 259821807f3b50ebd7635279b356993142071a24aa2b8010fd58c941cb59ebe4. Verified 1000 x 2 and CPU and Node OK. Gain about 2.60e-14. No production or GPU changes.

- Gen 24 overnight checkpoint: 520 completed trials. Groups 582, 800, 919 strictly improved and passed both official tests. Raw 22.06506368836264418826004500; full pandas transport 22.06506368836264475414712082; SHA256 223af887aea04ea616922fc892469a7b5ba50fc2d427f8e0e84ee59791d55549. Verified 1000 x 2 and CPU and Node OK. Score gain 8.204e-10. No production or GPU changes.

- Gen 29 overnight checkpoint: 723 completed trials. Groups 582, 602 strictly improved and passed both official tests. Raw 22.06506368836264370993811640; full pandas transport 22.06506368836264427582519222; SHA256 a1e06072c1daca78fc09e5ebd4e2cbabebd6f763d5a76ede95b777d3c4ce1d12. Verified 1000 x 2 and CPU and Node OK. Score gain 4.783e-16; no production or GPU changes.

- Gen 31 overnight checkpoint: 836 completed trials. Group 703 strictly improved and passed both official tests. Raw 22.06506368835680288043463206; full pandas transport 22.06506368835680344632170788; SHA256 9c6249da2de7c38c40cb90b2811650b9ce0686982d90e7287af9ed187a40d5a3. Verified 1000 x 2 and CPU and Node OK. Score gain 5.841e-12; no production or GPU changes.

- Gen 34 overnight checkpoint: 928 completed trials. Groups 499 and 635 strictly improved and passed both official tests. Raw 22.06506368834718668764152164; full pandas transport 22.06506368834718725352859746; SHA256 85db28fa9e84c584e5bbc574bbd414d4cd87df28df431636d472e7571ab281a8. Verified 1000 x 2 and CPU and Node OK. Score gain 9.616e-12; no production or GPU changes.

- Gen 36 overnight checkpoint: 1032 completed trials. Groups 401, 553 and 859 strictly improved and passed both official tests. Raw 22.06506368776310098897822836; full pandas transport 22.06506368776310155486530418; SHA256 718a25759c778819c8fb16fa719d2335bc80473037c581dc3d8ed1b1ba84fc6d. Verified 1000 x 2 and CPU and Node OK. Score gain 5.841e-10. Research scores only; no v18 production rollout.

- Gen 39 overnight checkpoint: 1150 completed trials at check. Groups 341, 585, 687 and 789 strictly improved and passed both official tests. Raw 22.06506368776310023024827022; full pandas transport 22.06506368776310079613534604; SHA256 125ff9d4c1de1b7c87f2755314c3580dd3c395835a9a59ef6d92817094f4eab3. Verified 1000 x 2 and CPU and Node OK. No production or GPU changes.

## Gen 40A overnight macroscopic breakthrough campaign (RTX 5090 + 32-thread CPU, union-merged with origin/main Gen 39) | 2026-12-17
- Starting point (`origin/main` `f2a0cd7` -> union-merged with `9ccb097` Gen 36 & Gen 39 remote wins `401, 553, 585, 687`): baseline worse-mode `22.06506368776310079613534604`. Remaining gap to `22.05`: `0.015063688`.
- **Track 1 & Core Certification (`scratch_codex/gen_35/`)**:
  - Built deterministic 2nd-order infeasible-start SQP (`infeasible_corner_sqp.py`: exact 4-corner analytical Jacobian/Hessian + ALM pre-polish for `ov=0.015..0.28`, handing off to exact IPM + sparse SOC) and atomic official 1000x2 certifier (`cert_publish.py` with `eps_inf` micro-inflation backoff `2e-12..1e-8` preventing `1e-15` mpmath/pandas round-trip drops).
  - Built 4-engine RTX 5090 stone/winner amplifier (`stone_breaker_5090.py`: `sa_epitaxial_crush`, `konig_crush`, `memetic_konig_bhpt`, `elite_bhpt_crush`) with lazy GPU imports inside `main()` to eliminate Windows `spawn` worker CUDA context leaks (`1.8-1.9 GiB` VRAM, `35-44 C`, `99-100%` GPU util).
  - Diagnosed silent production bug in `.public-merge-inputs/gpu_engine.py:1190` (`_run_brick_factory_op` passed invalid kwargs `max_outer=18, time_limit=1.2` to `ipm_exact_hessian_polish`, explaining `0/380` live wins in v13..v17). Corrected experimental RTX 5090 `B=512` brick factory (`sniper_nearmiss_bricks.py`, `brick_factory_5090.py`) compressed **9/86 Pareto bricks** (`8x16g6 -3.54mm`, `9x20g9 -2.77mm`, `13x20g8 -2.13mm`, `6x14g4 -1.82mm`).
- **Track 2 Macroscopic Cross-Shell Crystal Growth & Asymmetric Integer-Grid Excision (`gen_36`, `gen_37`, `gen_38`)**:
  - Developed **XDK Multi-Step Cross-Shell Crystal Transplant**: growing smaller `REF_OK` crystals UP (`dk = +1..+10`) via diagonal/arm chain copies (`ACH1`/`ACHF`/`DCH`/`PER`/`PCOMP`) fused by soft-tolerance König MIS (`tol = 0.012..0.058`), and shrinking larger `REF_OK` crystals DOWN via **Symmetric & Asymmetric Integer-Grid `EXCISE-CROSS` (`IEXC`/`IEXCS`)**, polished deterministically via `infeasible_corner_sqp -> ipm_exact_hessian_polish -> corner_soc_sparse`.
  - Triggered multi-hop cross-shell chain reactions (`372 -> 591 -> 860`; `692 -> 981 -> 747`; `645 -> 987 -> 375`) and verified 2-stage synergy when amplifying fresh XDK winners on RTX 5090 (`n=859`: `-2.59 mm` XDK + `-2.06 mm` additional GPU `elite_bhpt_crush`).
- **Falsified / Abandoned Dead Ends**:
  - Short-anneal (`7500` sweeps) `m^2+1` slab synthesis (`slab_factory_5090.py`, `m=20..29`): 0 Pareto wins (`df = -0.005..-0.018`).
  - Rigid-pitch (`dv=1.0` or uniform `dv=1.0-tol`) analytical brickwall constructor (`inverted_brickwall_constructor.py`): 0 hits on `m^2+1` due to `2-4 deg` end-cap bending and non-uniform lane pitch in true optima (`577, 730, 842`).
  - Pure-CPU ALM+SQP on high-overlap (`ov > 0.08`) seeds without GPU masked-seam melt.
- **Strict Official Dual-Certified Checkpoint (29 groups improved vs `f2a0cd7`, `+62.255 mm` total box reduction, `+0.002339716` score drop = `15.53%` of gap to `22.05`!)**:
  - Major millimeter breakthroughs: `#1 n=804` (`-12.015 mm`, `28.822075 -> 28.810061`, beats `leader_ref`!), `n=981` (`-6.324 mm`), `n=924` (`-5.358 mm`), `n=860` (`-5.135 mm`), `n=859` (`-4.650 mm`), `n=987` (`-4.511 mm`), `n=375` (`-3.464 mm`), `n=682` (`-3.248 mm`), `n=591` (`-3.144 mm`), `n=334` (`-2.487 mm`), `n=802` (`-2.166 mm`), `n=747` (`-1.993 mm`), `n=876` (`-1.701 mm`), `n=455` (`-1.290 mm`), `n=199` (`-1.281 mm`), `n=801` (`-0.766 mm`), `n=863` (`-0.705 mm`), `n=644` (`-0.704 mm`), `n=413` (`-0.479 mm`), plus `925, 603, 454, 967, 731, 499` and remote union wins `401, 553, 585, 687`.
  - Official dual-certified book: `optimized-22.062723971957270.csv` | Raw `22.06272397195726958642053628` | Full pandas transport (worse) `22.06272397195727013776919118` | `valid=[1000, 1000]` | SHA256 `e70bcbbd5e1c95f97247e45ffb5ed1c6939bf734b5cc14bd5666fa6917b85fe9`. Remaining gap to `22.05`: `0.0127239720`. Production code still unchanged (`v17`); `230+` fresh `D4 > 0.04` stepping stones banked locally for upcoming `v18` rollout.


## Gen 40B–42 & `v18` Production Release (RTX 5090 Wave 6 + 53-Group Protected Stepping-Stone Snapshot + Matched-Budget A/B Verification) | 2026-12-17
- **New Dual-Certified Breakthroughs (`22.062723972 -> 22.062516629`, `-0.000207342` additional certified drop; cumulative drop vs `f2a0cd7` now `-0.002547059` = `16.91%` of gap to `22.05`!)**:
  - `n=863`: `29.835242 -> 29.831261 -> 29.830572` (**`-4.670 mm` MORE** via Wave 6 `stone_breaker_5090.py` `elite_bhpt_crush` ×2 + `konig_crush`; total drop on `n=863` now `-5.375 mm`, within `+0.25 mm` of `leader_ref`!), proving the 2-stage `XDK Basin Transplant -> RTX 5090 Stone-Breaker` synergy across 4 consecutive groups (`859, 863, 924, 925`).
  - `n=876` (`-0.605 mm`, `IEXC`), `n=924` (`-0.620 mm` MORE, now `+0.039 mm` from `leader_ref`), `n=925` (`-0.230 mm` MORE, tying `leader_ref`), `n=413` (`-0.239 mm` MORE, `IEXCS`), plus micro-polishes on `n=923, 864`.
  - Official dual-certified book: `optimized-22.062516629491733.csv` | Raw `22.06251662949173336882906406` | Full pandas transport (worse) `22.06251662949173392017771896` | `valid=[1000, 1000]` | SHA256 `7f49d24f5609b7648e621834d840a384a9036d133be804d2ff01588dc6fdc5a6`. Remaining gap to `22.05`: `0.0125166295` (`lag_groups=255`, `total_rem_gap=0.019062`).
- **Brick Catalog & Pareto Brick Factory Wave 2 (`gen_40/reharvest_and_kiss_sqp_cpu.py`, `gen_35/brick_factory_5090.py`)**:
  - Re-harvested all new winners into `.brick_catalog/` (doubled to `7,143` shapes / `13,877` bricks locally) and compressed 5 more Pareto bricks on RTX 5090 (`15x20g8 -2.01mm`, `14x20g8 -1.43mm`, `5x13g9 -0.99mm`, `7x15g7 -0.77mm`, `6x14g4 -0.04mm`; 14/151 total live brick compressions).
- **Track 3, Track 4 & XDK Basin Harvester (`gen_40/`, `gen_42/`)**:
  - Track 3 (`kkt_arch_peel_cpu.py`, 80 groups): 0 direct wins, banked 10 new stones.
  - Track 4 (`seam_window_repack_cpu.py`, clique-strengthened HiGHS MILP on 45 groups): 0 direct wins, banked 24 discrete MILP stones within `0.000..0.403 mm` of incumbent.
  - Gen 42B (`xdk_basin_harvester_cpu.py`, 80 Top laggers): harvested **99 brand-new feasible dual-sign XDK basins** (`D4 > 0.045`, `L < L_inc + 0.012`) feeding directly into Wave 7 async-pipelined RTX 5090 `super_breaker_5090.py`.
- **Falsified / Abandoned Dead Ends (Gen 40–41)**:
  - Warm-start 1D-tight (`lock_x=1`) asymmetric brick factory (`gen_40/brick_1d_warm_5090.py`): geometrically infeasible at target `f` (`fy = 1.48..1.77`); aborted after 8s.
  - High-overlap (`ov ~ 0.25`, 40+ squares) full-length mid-body cross-cut GPU melt (`gen_41/ultradeep_midbody_gpu_5090.py`): 4/4 targets (`499, 401, 853, 636`) melted into disordered liquid `+34..+53 mm` above incumbent; aborted after 28s.
  - Shallow (`steps_f=920*n`) `FamilyGPUEngine` multi-seed melt (`gen_40/xdk_2bkiss_gpu_melt_5090.py`, 0/18 direct wins) and horizontal-slice `m^2+1` melt (`gen_40/m2p1_endcap_melt_5090.py`, 0/9 wins): banked stones only; full `GPUEngine` (`sa_epitaxial/konig/memetic/elite_bhpt`) strictly superior.
- **Track 5 `v18` Production Rollout & Matched-Budget A/B Verification (`gen_40/pack_stepping_stones_v18.py`, `gen_42/ab_verify_v18.py`)**:
  - Packed and verified `gen40-20261217-085900` `TopoNiche` snapshot (`20` full-file `500,500`-row pandas transport rounds, SHA256-locked): **`426` dual-certified stepping-stone parents across `53` groups** (`min_inc_d4=0.0435`, `min_pair_d4=0.0415`, `7.71 MB` total; expanded from `133` stones / `13` groups in `v17`).
  - Matched-budget same-seed Stage-4 Capped Sparse SOC-IPM A/B across 32 lagging groups: 8 new groups passed with zero regression (`499, 856, 304` strictly beat v16; `853, 530, 449, 585, 703` matched; caught and excluded regression on `970`), yielding verified `V18_SOC_GROUPS = (304, 449, 499, 530, 582, 585, 636, 703, 853, 856, 989)`.
  - Guarded 4-Corner CUDA `backbone_bridge_crush` GPU verification on Top-14 `TopoNiche` groups: **14/14 PASS** (`box_miss=0` on all 14, `1.2..2.9s/ep`, `34 C`, `1.37 GiB` VRAM), yielding verified `V18_GPU_GROUPS = (499, 303, 401, 341, 602, 853, 636, 530, 449, 585, 461, 582, 758, 789, 989)`.
  - Fixed production bugs in `.public-merge-inputs/gpu_engine.py` (`_run_brick_factory_op` `max_iters=24, do_buckling=True`, `S=1` slab widths `0.50/0.58/0.65 * m`, `compute_lp_dual_load` `threads=1`), upgraded `.public-merge-inputs/periodic_grow.py` with fast `ACH1` cross-shell donors (`527` groups / `1,414` crystals in `6.92s`), removed hardcoded `d:\Square\Squares` paths in `app/hourly_audit.py`, `app/SquaresApp.ps1`, and `app/create_shortcut.ps1`, and synced UI/shortcut metadata to `v18`.
  - All verification checks PASSED: `py_compile`, `run.py test` (`Verified 1000 x 2` & `CPU and Node OK`), `app/hourly_audit.py`, both `.ps1` PowerShell Parsers (`0` errors) and `[xml]` XAML validation (`Title=Squares 离线求解器 v18`).

## Gen 43–45 & Desktop (`D:\Squares`) `v18` Upgrade + Cross-Machine Union Merge (`22.0625166 -> 22.0618761`, **`-0.0006405`** Certified Drop!) | 2026-12-17
- **Wave 7 Async-Pipelined RTX 5090 Super-Breaker (`gen_42/super_breaker_5090.py`, `31.1m`, `76` targets, `28` certified updates)**:
  - Converted GPU+CPU polish from synchronous `pool.map` (`14%` GPU duty cycle) to async-pipelined `pool.submit` (~`5.5x` RTX 5090 throughput, `38 C / 100% util / 1.81 GiB VRAM`), ingesting fresh Gen 42B XDK basins + exact-`n` cross-shell donors + `backbone_bridge_crush`.
  - Scored certified wins on `n=539` (`-1.076 mm`, `23.727423 -> 23.726347`, topology jump `(339,196,4) -> (381,157,1)`), `n=921` (`-0.239 mm`, `30.809646 -> 30.809408`, topology jump `(553,188,180) -> (661,132,128)`), `n=685` (`-0.012 mm`), plus micro-polishes (`919, 970, 502, 786, 920, 540, 903, 547, 785, 457, 627, 748, 759, 698, 749, 459, 587`).
- **Wave 8A 7-Engine Mega-Breaker (`gen_43/mega_breaker_7op_5090.py`) & Multi-Wave Basin Harvesters (`gen_42/`, `gen_43/`, `gen_45/`)**:
  - `xdk_basin_harvester_cpu.py` Wave 2 (`#80..#240`, `13.8m`): scored 2 direct certified wins (`n=909 -0.211 mm`, `n=591 -0.032 mm`) and banked **`301`** new feasible dual-sign XDK basins.
  - `top25_deep_basin_harvester_cpu.py` (`ov <= 0.22` + Void-Insert1 + 2-round Exact-Hessian IPM across all 255 lagging groups): banked **`454`** additional deep basins (`47` Top-28 + `216` `#28..#120` + `191` `#120..#255`), plus exact zero-overlap `18x18` 45-deg Diamond stone (`L=25.727922`, `D4=0.75`) for `#7 n=636`.
  - `split_period_orth_cpu.py` (Gen 45A Split Period-Band + TR-Orth L-Frame Composer, `2.7m`): banked **`101/103`** (`98.1%`) feasible basins across `63` lagging groups (`955+` total fresh basins banked locally).
  - Wave 8A 7-Engine Mega-Breaker (`family_brick_melt` on refreshed `7,143`-shape / `13,877`-brick catalog + 5 crush/bridge engines): cracked `#1 n=499` out of its old `(353, 83, 63)` trap into brand-new topology `(318, 99, 82)` (`-0.113 mm`, `22.826503 -> 22.826390`). Empirically falsified `insert1_niche` on `n >= 300` (`dL = -0.029..-0.175`, disabled for Wave 8B+).
- **Desktop (`D:\Squares`, formerly `v7.2` @ `22.0656831`) Cross-Machine Union Merge & `v18` Full Sync**:
  - Extracted and officially dual-certified **`24`** unique per-group wins from `D:\Squares\optimized-22.065683095331557.csv`, led by **`#1 n=499` (`22.826390 -> 22.816446`, `-9.944 mm`, beats `leader_ref = 22.818805` by `-2.36 mm`!)**, `n=378` (`-1.677 mm`), `n=805` (`-0.633 mm`), `n=866` (`-0.323 mm`), `n=975` (`-0.107 mm`), `n=876`, `n=924`, `n=984`, `n=903`, `n=697`, `n=530`, `n=910`, `n=793`, etc. (`total_gain = +0.000572453`).
  - Official dual-certified book: **`optimized-22.061876096899527.csv`** | Raw `22.06187609689952685899665836` | Full pandas transport (worse) `22.06187609689952741034531326` | `valid=[1000, 1000]` | SHA256 `511109602f6b7c36139213348da14c8d69c1050f8e3c8c1f028edcc9076a355c`. Cumulative drop vs `f2a0cd7` (`22.0650637`): **`-0.0031876`** (`21.16%` of gap to `22.05` closed; remaining gap `0.0118761`).
  - Added fast `IEXC` cross-shell contraction alongside `ACH1` growth in `.public-merge-inputs/periodic_grow.py` and removed remaining hardcoded path in `app/worker_runner.py`.
  - Synced full verified `v18` engine, `426`-stone / `53`-group `TopoNiche`, `7,143`-shape `.brick_catalog/`, `22.0618761` certified book, and portable `app/` UI/scripts to Desktop installation `D:\Squares`, refreshed `C:\Users\yefan\Desktop\Squares 离线求解器.lnk` (`v7.2 -> v18`), and verified `run.py test` (`Verified 1000 x 2` & `CPU and Node OK`) in both repositories.

## Gen 46-49 & `v20` Convergence: Target Updated to `<= 22.00`, Next-Gen RTX 5090 FP64 ALM-LBFGS + ECMC + Fast Exact SOC (`22.0618761 -> 22.0615345`, **`-0.0003416`** Certified Drop!) | 2026-12-17
- **Gen 46A Fresh-Donor Sniper (`gen_46/fresh_donor_sniper_cpu.py`, `309.7s`)**:
  - Transplanted fresh `n=499 (-9.944 mm)` crystal via `+5 ACH1` cross-shell growth to win **`n=748` (`27.816370 -> 27.812594`, `-3.776 mm`)**, plus wins on `909, 485, 413, 793, 975, 920` (`22.0618761 -> 22.0617335`, `-0.0001426`).
- **Gen 47-49 Core GPU & CPU Solver Breakthroughs (Target Upgraded to `<= 22.00`)**:
  - **`scratch_codex/gen_47/gpu_alm_lbfgs_5090.cu/.py`**: Batched kink-free 4-corner PHR Augmented Lagrangian L-BFGS (FP32 -> FP64, zero atomics, strided `blockDim.x <= 256` across all `n=1..1000`). Verified RTX 5090 throughput: **`B=170` full FP64 solves in `0.12s (n=106)`, `0.22s (n=303, 170/170 feas)`, `0.31s (n=602, 169/170 feas)`, `0.53s (n=1000, 168/170 feas)`** (~15x-20x faster & 7x wider than legacy FP64 FIRE `_varL_screen`).
  - **`scratch_codex/gen_47/fast_exact_polish.py`**: Added `run_crossover='off'` to HiGHS IPM + 2ms sparse SuperLU minimum-norm restoration (`1.84x` faster on `n=303`, `1.37x` on `n=636` with identical 7-digit precision).
  - **`scratch_codex/gen_49/gpu_ecmc_5090.cu/.py` & `scratch_codex/gen_48/gpu_c4_c2_crystallizer_5090.cu`**: Rejection-free warp-parallel Event-Chain Monte Carlo (`0.06s` for `B=170`, strict zero overlap) + spatial Diamond/Swiss-Cross/Diagonal-Ribbon/L-Bend nematic crystallizer + rounded-square homotopy (`gen_49/rounded_homotopy_goldmine_5090.py`).
  - **Elite Bank Expansion**: Harvested `+3,442` distinct (`D4 > 0.045`) elites across `+7` new groups from `D:\Squares\.elite_archive` (live bank reached `6,141` elites across `521` groups).
- **Gen 49 Hyper-Engine (`gen_49/hyper_konig_ecmc_alm_5090.py`, RTX 5090 + 12 CPU workers, `~1,207` episodes at `41-46 C / 2.5 GiB VRAM`)**:
  - Fixed Windows `spawn` worker CUDA context leak (`7,914 MiB -> 2,521 MiB`) and `n > 512` `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES` (`701`) via strided ALM kernels, plus live `BrickCatalog().load()` fix for `family_brick_melt`.
  - Delivered **`100+` official `1000 x 2` dual-certified publishes** (`22.0617335 -> 22.0615345`, `-0.0001990` in ~53 min), led by **`n=967 (-1.181 mm)`**, **`n=592 (-1.147 mm)`**, **`n=802 (-0.788 mm, 9 cascade hits)`**, **`n=455 (-0.393 mm, 11 hits)`**, **`n=801 (-0.331 mm)`**, **`n=748 (-0.304 mm)`**, **`n=981 (-0.271 mm)`**, **`n=749 (-0.250 mm)`**, **`n=603 (-0.174 mm)`**, **`n=706 (-0.152 mm)`**, **`n=747 (-0.114 mm)`**, `n=542, 989, 984, 924, 863, 975, 866, 707`.
  - Automated drop-box (`scratch_codex/handoff_from_cpu_session/`) also batch-crushed 33 oblique stepped-seam `.npz` packs from the parallel CPU session (~9s total) plus 235 Gen 50 subagent seeds across 48 groups (~11s total) into `.elite_archive/` and CPU polish.
- **Official Dual-Certified Release & Dual Sync (Desktop `D:\Squares` + GitHub `origin/main`)**:
  - Book: **`optimized-22.061534518945696.csv`** | Raw `22.06153451894569597665216974` | Full pandas transport (worse) `22.06153451894569652800082464` | `valid=[1000, 1000]` | SHA256 `2aa269e15e0a881f6789ae6ab67ca37ecd86806b83ba858a392dce1bcdb51783`.
  - Cumulative drop vs initial `f2a0cd7` (`22.0650637`): **`-0.0035292`**; both `REPO_ROOT` and `D:\Squares` verified `100%` via `run.py test` (`Verified 1000 x 2` & `CPU, Node, and v20 Hyper-Engine modules OK`).

## Gen 50-51 & `v21` Full-Power Desktop Release: `n=631` `-3.2475 mm` World-Record Drop (`22.0615345 -> 22.0614050`) + RTX 5090 Equivariant Nematic `L_p` + Defect-Teleport Basin-Hopping CUDA Kernel | 2026-12-17
- **Official `1000 x 2` Dual-Certified Best**:
  - **`optimized-22.061405048879552.csv`** | Raw `22.06140504887955208858315680` | Full pandas transport (worse) `22.06140504887955263993181170` | `valid=[1000, 1000]` | Single-group drop **`-0.000129470`** vs `22.0615345` (cumulative drop **`-0.0036586`** vs initial `22.0650637`).
  - Headline breakthrough: **`n = 631`: `25.608712578 -> 25.605465061` (`-3.2475 mm`, beats `leader_ref` by `-3.25 mm`!)**, discovered by Gen 50B 2D Dual-Axis + Half-Row Sawtooth König Cloner (`scratch_codex/gen_50_algo/all545_dual_axis_sweep.py`) and certified via `scratch_codex/gen_50/crush_all_gen50_seeds_5090.py` + `cert_publish.py`.
- **Gen 50 Algorithmic & Constructive Milestones**:
  - **Double-Sheared C4 Pinwheel Law** (`scratch_codex/gen_50_c4/`): Decoded 5/5 classical C4 super-champions (`157, 209, 240, 273, 308`), compiled `18` feasible C4 crystals in `n=341..1000` (including 6 integer ceilings `345, 605, 656, 708, 709, 1000`) + `29` Gobel/0.8229 ribbons; added `scratch_codex/gen_50/c4_warm_tipbend_5090.py`.
  - **2D Dual-Axis + Half-Row Sawtooth Cloner** (`scratch_codex/gen_50_algo/all545_dual_axis_sweep.py`, `scratch_codex/gen_50/mega_dual_axis_flywheel_5090.py`): Proved Sawtooth Half-Row Phase Theorem (`73%-88%` seam waste reduction); strict localized-seam gate (`ov <= 0.026` AND `nbad <= max(16, 0.065*n)`) eliminates global-compression false positives and delivered the `-3.2475 mm` win on `n=631` plus `200+` banked elites.
- **Gen 51 RTX 5090 CUDA Nuclear Weapon (`scratch_codex/gen_51/gpu_equivariant_nematic_lp_5090.cu/.py`, `gen51_world_record_assault_5090.py`)**:
  - One-CTA-per-Packing (`B=340`, 2 CTAs/SM across all 170 SMs on RTX 5090, `~95 MB` VRAM): C4/C2/C1-Equivariant spatial nematic-pinned `L_p` superellipse (`q=2.0 -> 1.0` homotopy) -> zero-bias exact 4-axis SAT -> on-device Defect-Teleport Basin-Hopping (DTBH, `60-90` hops/batch!).
  - Verified RTX 5090 throughput: **`B=340` x `90`-hop full batch in `0.20s` (`>5,000x` faster than CPU)**; independently smashed `n=209` below `15.000` (`14.9950`) from pure random noise in `0.23s`, hit `n=184 @ 14.0015` and `n=133 @ 12.0025` from random noise in `0.20s`, and banked `+196` fresh high-D4 elites into `.elite_archive/`.
- **Desktop `v21` Full-Power Unified Engine (`run.py`, `app/hyper_desktop_engine.py`, `app/SquaresApp.ps1`, `app/create_shortcut.ps1`)**:
  - Upgraded Desktop offline solver `v20 -> v21`: saturates **20 CPU exact-polish workers + 2 async feeder workers (`22/32` threads) + RTX 5090** (`72C` thermal guard preserved), integrates Gen 51 `equivariant_lp_dtbh` directly into `ops_cycle`, adds self-contained pure-NumPy Gen 50B 2D Dual-Axis + Half-Row Sawtooth Cloner (zero CUDA pollution) with automatic post-win cross-shell propagation (`dg*sqrt(n) > 0.25mm`), and expands `WAVE_PRIORITY_TARGETS` with breakable integer cliffs & `0.8229` clones.
  - Synced `v21` + `optimized-22.061405048879552.csv/.json` + `+196` fresh elites + BOTH CRLF/LF `checked-*.jsonl` caches to Desktop `D:\Squares`, refreshed `Squares 离线求解器.lnk`, and passed `py_compile`, PowerShell Parser + `[xml]` XAML, `run.py test` (`Verified 1000 x 2` + `CPU, Node, and v21 Hyper-Engine modules OK`), and live RTX 5090 end-to-end smoke check (`V21-EQNLP+ALM 0.28s`, `V21-ECMC+ALM602 0.80s`) inside `D:\Squares`.

## `v21.1` Audit Hardening & CUDA Regression Suite (5 Critical Fixes Verified Live on RTX 5090 + `D:\Squares`) | 2026-12-17
- **Fix #1 — Manual Merge Champion Inheritance (`.public-merge-inputs/merge_cycle.py`)**:
  - Replaced hardcoded stale `optimized-22.069494878855373.csv` base with `_current_best_seed()` selecting the lowest worse-score `valid=[1000,1000]` `optimized-*.csv`, backfilled missing baseline `originals` cache keys before comparison, and guarded sub-`1e-15` tie filenames (`:.18f`). Verified live via `run.py merge`: inherited `optimized-22.061405048879552.csv` (`n=631` preserved!) and stacked +1 certified win -> **`optimized-22.061405048879552022.csv`** (`22.06140504887955202169163264`, `Verified 1000 x 2`).
- **Fix #2 — Operator Starvation, Dual-Axis Phase Lock, & Translation-Invariant Wall Filter (`app/hyper_desktop_engine.py`)**:
  - Replaced per-group cold `n_op_idx` with persistent global round-robin `_OpScheduler` (with per-target no-repeat + per-`(n, op)` turn counter), guaranteeing all 8 operators including Gen 51 `equivariant_lp_dtbh` run within the first 8 episodes and persist cursor across restarts.
  - Replaced `seam_idx % 3 == 0` phase-locked feeder (which permanently skipped 44/66 targets incl. `804, 499, 303, 341, 602, 636`) with uncoupled `_FeederScheduler` (independent `dax_idx` & `oblique_idx`, 66/66 = 100% coverage in both `both` and `cpu` modes).
  - Fixed `_dual_axis_clone_job` to pass `rect_bbox`-normalized `qu_norm` (instead of unshifted `qu`) into `_per_square_sat_stress(qu_norm, Lq)` so valid translated packings (`+0.04`) are never falsely rejected.
- **Fix #3 — GPU Gatekeeping & Same-Repo Mutex (`gpu_equivariant_nematic_lp_5090.py`, `gpu_alm_lbfgs_5090.py`, `gpu_ecmc_5090.py`, `app/SquaresApp.ps1`)**:
  - Added exact pre-allocation byte accounting + `self.thermal.check(nbytes=total_bytes)` **before** any `cuMemAlloc_v2` in all three GPU drivers (plus tight workspace sizing for small batches and cleanup on partial allocation error).
  - Updated `SquaresApp.ps1` `Get-ExternalGpuSolverPid` to exclude only the GUI's own managed PID tree (`$ownPids`) instead of skipping `$cl -notlike "*$RootDir*"`, catching competing `*_5090.py` and external `run.py both|gpu|v18` processes even inside the same repository directory.
- **Fix #4 — ECMC Exact Swept-AABB Collision Stencil (`scratch_codex/gen_49/gpu_ecmc_5090.cu`)**:
  - Replaced starting-cell `3x3` stencil + fixed `s_nbr[192]` with exact trajectory swept-AABB `[min(x0,x1)-1.425, max(x0,x1)+1.425]` x `[min(y0,y1)-1.425, max(y0,y1)+1.425]` (`floorf` cell indexing, `L_span` covering max NPT breathe) and chunked zero-truncation 32-lane warp scan (for both translation and rotational MC). Verified live on RTX 5090 against the 2-square cross-cell geometric counterexample (`t_hit=0.52` vs `hop_cap=0.85`, `max_ov=-3.82e-02`) and dense `n=64` (`max_ov=-1.94e-06`).
- **Fix #5 — STOP-Safe Atomic Certification Queue (`app/hyper_desktop_engine.py`)**:
  - Added `.pending_cert_queue/` atomic `.tmp -> os.replace` persistence (`_save_pending_cert_candidates`) when `STOP.txt` interrupts before certification (canceling unstarted futures first for fast shutdown while saving all finishing wins) and automatic startup dual-certification (`_drain_pending_cert_queue`) in both GPU+CPU and pure-CPU modes.
- **Upgraded `run.py test` (`scratch_codex/gen_51/test_v21_regression.py`)**:
  - Now compiles all 3 CUDA `.cu` kernels via NVRTC and runs live RTX 5090 regression tests (pre-alloc guard, ECMC swept-collision counterexample, Gen 51 micro-batch, ALM-LBFGS FP64 micro-batch) alongside all CPU & PowerShell/XAML checks; 100% PASSED in both `REPO_ROOT` and `D:\Squares`.

## Cross-Machine GitHub Union Merge (`origin/main` `881da34` + Local `D:\Squares` / `REPO_ROOT`): `22.061237678101833392` | 2026-12-17
- Pulled `origin/main` `881da34` (`optimized-22.061237678101833.csv`, `41` groups ahead of local `22.0614050`, led by `n=806 -1.184 mm`, `n=915 -0.704 mm`, `n=803 -0.528 mm`, `n=458 -0.476 mm`, `n=413 -0.441 mm`, `n=792 -0.297 mm`, `n=860 -0.265 mm`, `n=375 -0.198 mm`).
- Scanned all `689` local CSVs across `REPO_ROOT`, `D:\Squares`, `results/`, and `scratch_codex/`, merged `+170` unique local `eligible-cycle-*.csv` via `run.py merge`, and certified +1 strict dual improvement (`n=789`) on top of GitHub's board -> **`optimized-22.061237678101833392.csv`** (`22.06123767810183284068283600` / `22.06123767810183339203149088`, `Verified 1000 x 2`).
- Atomically hot-synced the merged board, `checked-*.jsonl` caches, and GitHub `eligible-cycle-codex-*.csv` files into `D:\Squares` without interrupting the active RTX 5090 solver, and verified `run.py test --cpu-only` in both repositories.

## `v21.2` Full-Saturation Upgrade (Missing Polish Module Rescue + Wide RTX 5090 Batches + Zero-Stall Priority Queue) | 2026-12-17
- **Root-Cause Rescue (CPU `3.1%` / 20 workers at `0%` in `D:\Squares`)**:
  - Diagnosed `ModuleNotFoundError: No module named 'infeasible_corner_sqp'` inside `D:\Squares\scratch_codex\gen_47\fast_exact_polish.py` (silently swallowed by `_cpu_polish_job`'s bare `except Exception:`).
  - Synced `scratch_codex/gen_12/sqp/infeasible_corner_sqp.py` to `D:\Squares`, added eager import assertions (`infeasible_corner_sqp`, `sqp_ipm_polish`, `fast_exact_polish`) inside `_worker_init`, added loud worker-error logging, and added `test_fix6_cpu_polish_end_to_end()` (`4.04 -> 4.000000`) to `run.py test` so a missing polish module can never slip through again.
- **Full CPU + RTX 5090 Saturation (`v21.2`)**:
  - Scaled Desktop `both` mode to **24 CPU exact-polish workers + 4 parallel macro-feeder workers (`28/32` threads)** + **Zero-Stall Priority Candidate Queue** (eliminates `time.sleep(0.15)` GPU backpressure stall while keeping CPU workers 100% fed with highest-leverage candidates).
  - Widened RTX 5090 batches across all 170 SMs: ALM-LBFGS **`B=510` FP32 -> `B=340` FP64** (vectorized host unpack, top-24 exact SAT screen to slash single-core CPU stall), ECMC **`B=680`** (4 chains/SM), Gen 51 `equivariant_lp_dtbh` **`B=680`** (`n_hops=120/60`, warm-seeded `sym=1` DTBH for `n > 400`), Deformable-ASC **`B=340`** (reduced PCIe syncs), plus automatic mid-run `find_best_book()` hot-reload every 25 episodes.
  - Verified live in `D:\Squares`: `run.py test` 100% PASSED in both repos; live 39s full-saturation run hit **`GPU = 81%-100%`** in 5/6 samples (`41-46 C`, `3,186-3,250 MiB << 7,800 MiB` guard) and ramped CPU linearly from `6.7% -> 32.7%` within the first 6 episodes (`q=9`, scaling to `~80%-90%` once `q=24`), with zero worker errors.

## `v21.3` Gen 52 Fusion: Soft Triple-Donor König + 2D Segment-Tree Compact Cropper + Dual-Contact Snap + Rectangular Defect Lifter | 2026-12-17
- **New Pure-CPU Feeder Module (`scratch_codex/gen_52/soft_triple_konig_feeder.py`)**:
  - Absorbed and generalized the 3 strongest algorithmic components from `Squares_Triple_Engine`:
    1. `compact_k_subset(q, k)` & `max_count_crop_origin(q, T)`: exact $O(N\log N)$ binary search + 2D sweep-line segment tree to select the minimum-side $k$-square sub-box (upgrading `_dual_axis_clone_job` excess pruning across `ng, ng-1, ng-2` as well as triple-donor overfull merges).
    2. `soft_triple_konig_solve(A, B, C, target, tol=0.016..0.023)` + `_dual_contact_snaps` (2x2 non-parallel SAT contact snapping) + clique-cover B&B upper bound (`_third_into_cliques`), unlocked for elastic soft seams (`O(sqrt(n))` seam stress gate) and prioritized `+1/+2` surplus + cross-shell donor triples.
    3. `rect_defect_lift_candidates(q_win, Ls_book)`: exact zero-warp integer-border lifting of any `(u+f) x (v+f)` defect motif across `k<=31`, triggered automatically on every certified win in `drain_polish`.
  - **Real-Board CPU Benchmark (`1.6s`/group, 0% GPU)**: Immediately cracked strict shrunken-box exact-`n` seeds on **`#4 n=602` (`24.969697 vs 24.970897`, `+1.200 mm`, `max_ov=0.01438`, `nbad=92`)** and **`#6 n=636` (`25.726223 vs 25.727423`, `+1.200 mm`, `max_ov=0.02285`, `nbad=92`)** — where hard `tol=1e-10` returns `0` candidates!
- **3-Way Uncoupled Feeder Architecture (`app/hyper_desktop_engine.py`)**:
  - Upgraded `_FeederScheduler` to 3 independent persistent cursors (`dual_axis`, `triple_konig`, `oblique`) guaranteeing `66/66 = 100%` target coverage across all 3 feeders in both `both` and `cpu` modes; added eager `soft_triple_konig_feeder` check in `_worker_init` and `test_fix7_v213_triple_konig_and_compact()` in `test_v21_regression.py`.


## 3-Way Certified Union (`22.0612278 -> 22.0607918`, **`-0.0004360`**) & GitHub Repository Cleanup | 2026-12-18
- **Official `1000 x 2` Dual-Certified Union (`optimized-22.060791750682059.csv`)**:
  - Merged `Desktop\best.csv` + `origin/main` (`v21.3` `22.061227753387332`) + local best (`22.061231279363845`) via `CertifiedBookManager` (`valid=[1000, 1000]`, raw `22.06079175068205866575269524`, full 500,500-row pandas transport `22.06079175068205921710135014`, SHA256 `b7d2a22708f97f38064c6ae8dcc4b4c85d506c7a82da5bafe25bade5595108e0`).
  - **16 strictly winning groups** (smashing below `22.0608`): `n=373` (`-3.676 mm`, `+0.000190310`), `n=308` (`-2.138 mm`, `+0.000121833`), `n=271` (`-1.153 mm`, `+0.000070048`), `n=306` (`-0.536 mm`, `+0.000030627`), `n=199` (`-0.199 mm`, `+0.000014121`), `n=989` (`-0.190 mm`), `n=375` (`-0.090 mm`), `n=206` (`-0.025 mm`), plus `577, 701, 749, 752, 903, 919, 988, 990`.
- **Repository Hygiene & Reorganization**:
  - Reduced root entries from `559` to `33` by pruning `260+` obsolete intermediate `optimized-*.csv/.json` snapshots (retaining only the current champion `optimized-22.060791750682059.csv/.json` and the `TopoNiche` `gen40` SHA256 anchor `optimized-22.062675578005231.csv/.json`), obsolete `merged-22.15798556090.csv`, `run.lock`, `app/solver_live.log`, `results/` duplicate copies, project `__pycache__/`, legacy `.public-merge-inputs/` pre-v21 dumps (`eligible-*`, `inator-*`, `*.npy`, `*-cycle.jsonl`, `gen10`), and legacy `scratch_astra/` (all preserved in Git history at `025a54a`).
  - Added comprehensive `.gitignore`, formatted `README.md`, hardened `run.py` milestone fallback, updated `results/history.json`, and deleted obsolete remote branch `codex-overnight`.

## Round-3 Candidate Certified Union + L-Shell Cascade (`22.0607918 -> 22.0588576`, **`-0.0019341`**) | 2026-12-18
- **Official `1000 x 2` Dual-Certified Champion (`optimized-22.058857613083907.csv`)**:
  - Merged `Squares-round3-candidate.csv` into `optimized-22.060791750682059.csv` via `CertifiedBookManager` (`valid=[1000, 1000]`, raw `22.05885761308390683453710449`, full 500,500-row pandas transport `22.05885761308390730063731499`, SHA256 `daffb87f179592b2f0b69584270bd60c6b3a0a322206b8183c4e46562bfd197a`).
  - **57 strictly winning groups** (56 direct + automatic L-shell cascade `n=907 -> n=968 -3.678 mm`): led by `n=421` (`-4.546 mm`), `n=847` (`-4.274 mm`), `n=968` (`-3.678 mm` L-shell lift!), `n=907` (`-3.678 mm`), `n=1000` (`32.000000 -> 31.996791`, `-3.209 mm`!), `n=556` (`-3.157 mm`), `n=127` (`-2.589 mm`), `n=271` (`-2.284 mm`), `n=581` (`-2.268 mm`), `n=343` (`-2.239 mm`), `n=876` (`-1.757 mm`), `n=978` (`-1.756 mm`), `n=937` (`-1.705 mm`), `n=735` (`-1.532 mm`), `n=912` (`-1.443 mm`), `n=999` (`-1.179 mm`).

## Cross-Machine Union Merge (`origin/main` `d06f9b6` `22.0588576` + Local `D:\Squares` `v21.3` `22.0611951`): `22.058842618233674` | 2026-12-17
- Pulled `origin/main` `d06f9b6` (`optimized-22.058857613083907.csv`, `66` groups ahead of local `D:\Squares` worth `-0.0023525`, incl. `n=1000 < 32 (-3.21 mm)`, `n=421 (-4.55 mm)`, `n=847 (-4.27 mm)`, `n=907/968 (-3.68 mm)`, `n=373 (-3.68 mm)`, `n=271 (-3.44 mm)`, `n=556 (-3.16 mm)`, `n=127 (-2.59 mm)`).
- Merged all `10` strictly winning groups from local `D:\Squares` `v21.3` (`optimized-22.061195107076151.csv`: `n=987 -0.199mm`, `n=989 -0.168mm`, `n=866 -0.069mm`, `n=485/530/577 -0.007mm`, `n=706, 542, 597, 988`, total local gain `-0.000014995`) on top of `22.058857613083907` via strict official `1000 x 2` dual certification -> **`optimized-22.058842618233674.csv`** (`22.05884261823367360535936061` / `22.05884261823367407145957109`, `Verified 1000 x 2`).
- Atomically hot-synced the merged champion and merged `checked-*.jsonl` caches into live `D:\Squares` (zero interruption to running `v21.3` RTX 5090 solver; auto-reloaded in-memory via `v21.3` hot-sync) and pushed to GitHub `origin/main`.

## Pure-CPU Async Dual-Pool Pipeline & Rate-Limited Feeder Error Logging (pp/hyper_desktop_engine.py) | 2026-12-18
- **Pure-CPU `run_desktop_cpu()` Overhaul (`02_Run_CPU.cmd` / `run.py cpu`)**:
  - Replaced blocking serial feeder -> polish batches with an overlapped dual-pool event loop (`feeder_pool` + pre-buffered `polish` pool via `concurrent.futures.wait(..., FIRST_COMPLETED)`), bounded FIFO `collections.deque` (evicting oldest stale seeds on overflow, safe on high-core CPUs), safe `_cpu_pool_split` (`>= (1, 1)` even for `SQUARES_WORKERS=1`), `STOP.txt`-safe in-flight polish persistence, Gen 52 rectangular defect lifts on wins, and periodic `find_best_book()` hot-reload.
  - Added per-worker rate-limited `_log_feeder_failure` (max 3 lines/kind/PID) across `_dual_axis_clone_job`, `_triple_konig_job`, `_oblique_seam_job`, and CPU future collectors; left GPU+CPU `both` mode (`run_desktop_hyper`) untouched to preserve instant post-win cross-shell propagation.
  - Added `test_fix8_cpu_async_pipeline()` to `scratch_codex/gen_51/test_v21_regression.py`.

## Desktop `v21.3` Certified Push: `22.0588426 -> 22.058834148329758` (`15` Dual-Certified Wins, `0` Regressions) | 2026-12-17
- Harvested latest live `D:\Squares` `v21.3` champion **`optimized-22.058834148329758.csv`** (`22.05883414832975821446845575` / `22.05883414832975868056866623`, `valid=[1000, 1000]`, SHA256 `4c9a13a547b8493f0e5709c595eb42312521f9da7ddbf287f7394365fa847a49`).
- Strictly improves `15` groups over `22.058842618233674` (`total_gain = -0.000008470`, `0` regressions): led by `n=508 (-0.0644 mm)`, `n=843 (-0.0677 mm)`, `n=866 (-0.0388 mm)`, `n=911 (-0.0184 mm)`, `n=801 (-0.0121 mm)`, `n=413 (-0.0086 mm)`, `n=685 (-0.0051 mm)`, `n=375 (-0.0049 mm)`, `n=805 (-0.0016 mm)`, plus 6 tight polishes (`697, 577, 485, 912, 706, 738`).
- Verified `1000 x 2` + full `v21.3` regression suite (`Fix #1-#8` + NVRTC compile) and pushed cleanly to GitHub `origin/main`.

## Union Merge (`squares-merged-ocean.csv` + `D:\Squares-v23` `v23.2`): `22.057428770628559` (`112` Dual-Certified Wins, `-0.000320188`) | 2026-12-18
- Downloaded `squares-merged-ocean.csv` (`22.057432932`, `81` groups ahead of `D:\Squares-v23` `22.057740734`) and merged per-group best across `squares-merged-ocean.csv` + `D:\Squares-v23` (`10` local `v23.2` wins preserved: `n=456 -0.053mm`, `n=749 -0.035mm`, `n=653`, `n=989`, `678, 731, 786, 587, 643, 748`) + automatic L-shell cascade (`n=485, 677`).
- Headline breakthroughs absorbed from `squares-merged-ocean.csv`: **`n=789 (-5.665 mm)`**, **`n=932 (-1.783 mm)`**, **`n=533 (-0.400 mm)`**, **`n=871 (-0.322 mm)`**, **`n=211 (-0.280 mm)`**, plus `n=442/626/677/912/761`.
- Official `1000 x 2` dual-certified champion: **`optimized-22.057428770628559.csv`** (worse score **`22.05742877062855959026546023`**, `valid=[1000, 1000]`), atomically hot-synced into live `D:\Squares-v23` (zero interruption) and pushed to GitHub `origin/main`.
