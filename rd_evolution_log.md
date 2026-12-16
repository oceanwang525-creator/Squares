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
