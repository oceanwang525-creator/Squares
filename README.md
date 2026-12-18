# Squares in Squares — Offline Solver (v21.3)

Portable Windows x64 offline GPU + CPU solver for the **Squares in Squares** (`n = 1..1000`) packing problem, minimizing:

$$\sum_{n=1}^{1000} \left(\frac{L(n)}{\sqrt{n}} - 1\right)$$

## Current Dual-Certified Best Score

| Metric | Value |
| :--- | :--- |
| **Champion CSV** | `optimized-22.058857613083907.csv` |
| **Raw Official Score** | `22.05885761308390683453710449` |
| **Full 500,500-row Pandas Transport Score (Worse)** | **`22.05885761308390730063731499`** |
| **Validation** | `Verified 1000 x 2` (`valid == [1000, 1000]`) |
| **SHA-256** | `daffb87f179592b2f0b69584270bd60c6b3a0a322206b8183c4e46562bfd197a` |

## Quickstart (Windows 10/11 x64)

- **Verify environment & champion (`1000 x 2` + CUDA regression):** double-click `01_Check.cmd`
- **Run GPU + CPU full-power solver:** double-click `07_Run_CPU_and_GPU.cmd` (or launch desktop app via `app/create_shortcut.ps1`)
- **Run CPU-only / GPU-only:** `02_Run_CPU.cmd` / `03_Run_NVIDIA.cmd`
- **Merge new candidates:** `04_Merge.cmd`
- **Graceful stop / resume:** `05_Stop.cmd` / `06_Resume.cmd`

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| `optimized-22.058857613083907.csv/.json` | Latest official `1000 x 2` dual-certified champion packing |
| `optimized-22.062675578005231.csv/.json` | Cryptographic anchor book required by `TopoNiche` (`gen40`) |
| `run.py` | Main solver CLI (`test`, `merge`, `cpu`, `gpu`, `both`, `v18`, `soc`) |
| `app/` | Desktop WPF UI (`SquaresApp.ps1`), v21.3 Hyper-Engine (`hyper_desktop_engine.py`), worker supervisor & sync helpers |
| `.public-merge-inputs/` | Core physics/LP/GPU modules, official metric hash cache (`checked-*.jsonl`), `leader_ref.json`, and `TopoNiche` stepping stones (`gen40`) |
| `scratch_codex/` | Active Gen 12–52 CUDA kernels (`gen_47` ALM-LBFGS, `gen_49` ECMC, `gen_51` Equivariant Nematic Lp+DTBH), exact polishers, Gen 52 Triple-König feeder, and regression tests |
| `.elite_archive/` & `.brick_catalog/` | Persistent diverse elite basin bank & Pareto sub-brick catalog |
| `contribution_checkout/` | Immutable official evaluation metric (`_official_metric.py`) |
| `runtime/`, `.cert-runtime/`, `.optimization-deps/`, `.gpu-optimization/` | Bundled portable Python, SciPy/mpmath, Node.js, and NVRTC runtime |
| `results/` | Milestone tracking (`history.json`) |
| `rd_evolution_log.md` | Full R&D evolution log (v1–v21.3) |

> **Archive Note:** Historical intermediate `optimized-*.csv` snapshots (260+ prior iterations), legacy `.public-merge-inputs` dumps, and Gen 1–11 `scratch_astra/` experiments were removed from the `main` working tree to keep the repository clean and fast to browse. All historical files remain preserved in Git history at commit `025a54a`.
