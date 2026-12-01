---
title: Conformational accuracy with motif coverage, second-order fallback, and native Rust DeltaFockNet inference
date: 2026-11-30
updated: 2026-11-30
status: concluded
tags: [scf, ml, delta-learning, performance, validation]
branch: electron-configuration-acceleration
follows: [docs/research/2026-11-29-physics-informed-delta-fock-scaling-and-hybrid-dft.md]
superseded_by:
code: [src/scf.rs, src/delta_fock.rs, src/lib.rs, ml/delta_fock/export_rust.py, scripts/prep_motifs_and_conformers.py, scripts/gen_motifs_conformers_b3lyp.py, scripts/exp4_eval_motifs_and_conformers.py, scripts/exp4_newton_fallback.py, examples/07_delta_fock.rs, tests/delta_fock.rs]
results: [ml/results/delta_fock/exp4_b3lyp_motifs_conformers.json, ml/results/delta_fock/exp4_newton_fallback_b3lyp.json, ml/results/delta_fock/exp5_rust_inference_bench.json]
---

# Conformational accuracy with motif coverage, second-order fallback, and native Rust DeltaFockNet inference

## Summary

- **Step 1 (Conjugated motif coverage & relative conformer energies on `B3LYP/def2-SVP`):** Adding 8 small conjugated motifs ($\le 12$ atoms: `urea`, `n_methylformamide`, `methyl_formate`, `imidazole`, `malonaldehyde`, `2_pyridone`, `pyrimidine`, `methyl_acetate`) cuts unseen large-molecule Midpoint MAE nearly in half on `delta_b3lyp_motifs_minao` (`4.29 → 2.43 kcal/mol`; `caffeine = 0.80 kcal/mol`, `W(caffeine): 113.0 → 68.3`, `W(uracil): 126.6 → 90.5`), lowers 1-Fock `DF-JXC0` unseen RMSE from `0.0050 → 0.0042 Eh`, and cuts `W > 40` fallbacks nearly in half (`12/36 → 7/36`). On 8 unseen **`alanine_dipeptide` Ramachandran conformers** (`12.01 kcal/mol` span, 22 atoms, 200 AOs), **1-Fock-build `delta_b3lyp_motifs_dfjxc0`** achieves **`0.34 kcal/mol` relative conformer MAE** (max `0.71`) and **Spearman $\rho = 0.9762$** (beating `sto3g_proj`'s `0.51 kcal/mol` / $\rho = 0.9048$ and `minao`'s `6.64 kcal/mol` / $\rho = -0.0714$), with all 8 conformers passing `W < 40 kcal/mol`. On 6 unseen **`aspirin` ortho-disubstituted rotamers** (`3.41 kcal/mol` span), elevated bracket widths (`W = 64–75 kcal/mol`) correctly flag the missing ortho-ester/carboxyl intramolecular H-bond motif (`Rel Mid MAE = 1.91 / 2.50 kcal/mol`).
- **Step 2 (Negative result — PySCF `mf.newton()` CIAH-SOSCF vs warm-start DIIS on fallback):** Although exact `mf.newton()` converges from `P1` in **3–5 macro-iterations** across all 7 benchmark molecules (`glycine` through `caffeine`), each macro-iteration executes 3–6 inner linear-response micro-iterations (`16–40` total `veff + resp` builds vs `11–19` DIIS cycles), making exact Newton **slower in wall-clock time on every molecule** (`0.53×–1.00×` vs warm DIIS; total `427.3 s` vs `290.3 s` = `1.47×` slower). Furthermore, tight DFT gradients (`1e-7`) hit grid noise (`81` cycles on `paracetamol`), truncating micro-iterations (`max_cycle_micro = 3–4`) breaks convergence, and starting Newton from the overshot Harris density `P2` stalls at `81` cycles due to negative curvature. **Warm-start DIIS from `P1`** (reusing cached grids/ERIs from the bracket check) is strictly faster and more robust.
- **Step 3 (Pure-Rust `DeltaFockModel` + native `Rhf::harris_bracket` in `delta-fock`):** Implemented zero-ML-dependency $O(3)$-equivariant `DeltaFockModel` ([src/delta_fock.rs](../../src/delta_fock.rs)) loading compact `1.10 MB` `.dfnet` checkpoints exported by [ml/delta_fock/export_rust.py](../../ml/delta_fock/export_rust.py), plus native `Rhf::harris_bracket` and `Rhf::run_bracket_gated` ([src/scf.rs](../../src/scf.rs)). Across all 7 test molecules (`dimethyl_ether` 72 AO → `caffeine` 246 AO), pure Rust matches PyTorch to **`4.47×10⁻⁸ – 8.94×10⁻⁸ Eh`** (exact float32 precision) while running **47.5×–85.4× faster than PyTorch CPU** (`caffeine`: `694.25 ms → 9.74 ms`, `paracetamol`: `507.64 ms → 5.95 ms`, `dimethyl_ether`: `140.03 ms → 2.82 ms`). All 42 Rust tests pass with clean `cargo fmt` and zero `clippy` warnings.

## Question

1. **Motif coverage & relative conformer energies:** Do 8 small conjugated amide/lactam/urea/ester/diazine motifs ($\le 12$ atoms) shrink `uracil` and `caffeine` bracket widths below gating thresholds, and what *relative* conformational energy accuracy ($\Delta E_{\text{conf}}$) does 1-Fock-build `DF-JXC0` achieve on unseen 21–22 atom `alanine_dipeptide` and `aspirin` conformers?
2. **Second-order fallback (`mf.newton()` vs DIIS):** When the bracket gate ($W > \tau$) triggers fallback from `P1`, does PySCF's `mf.newton()` (CIAH-SOSCF) beat warm-start DIIS in real wall-clock time once inner Hessian-vector micro-iterations are counted?
3. **Native Rust integration (`src/delta_fock.rs` + `src/scf.rs`):** Can the full $O(3)$-equivariant `DeltaFockNet` run in pure Rust inside `delta-fock` with zero Python/PyTorch runtime, matching PyTorch to float32 precision at $< 15\text{ ms}$ on 24-atom molecules?

## Setup

- **8 new training motifs ($\le 12$ atoms, GFN2-xTB relaxed via [scripts/prep_motifs_and_conformers.py](../../scripts/prep_motifs_and_conformers.py)):** `urea` (8 at), `n_methylformamide` (9 at), `methyl_formate` (8 at), `imidazole` (9 at), `malonaldehyde` (9 at), `2_pyridone` (12 at), `pyrimidine` (10 at), `methyl_acetate` (11 at). Each contributed 1 equilibrium + 11 thermal distortions = 96 SCFs merged with the existing 420-entry `B3LYP/def2-SVP` dataset (`data/ml/delta_fock_b3lyp_motifs_def2svp.npz`, 32 training molecules: 416 train / 64 val, 50 strictly unseen test geometries).
- **14 new unseen conformer test geometries:**
  - **8 `alanine_dipeptide` Ramachandran conformers** (`C5`, `C7eq`, `alphaR`, `PII`, `beta2`, `alphaL`, `C7ax`, `ext_tw`; exact `B3LYP/def2-SVP` energy span = `12.01 kcal/mol`).
  - **6 `aspirin` carboxyl/ester rotamers** (`rot0_eq`, `rot1_cooh60`, `rot2_flip`, `rot3_estp`, `rot4_ohsyn`, `rot5_twist`; exact `B3LYP/def2-SVP` energy span = `3.41 kcal/mol`).
- **Models trained:** `delta_fock_b3lyp_motifs_minao.pt` (2 B3LYP Fock builds) and `delta_fock_b3lyp_motifs_dfjxc0.pt` (1 B3LYP Fock build), same 273,004-param `DeltaFockNet(cutoff=6.5, use_ln=True, use_phys_in=True)`, `full_mo` loss, 160 epochs.
- **Fallback benchmark ([scripts/exp4_newton_fallback.py](../../scripts/exp4_newton_fallback.py)):** Sequential `OMP_NUM_THREADS=4` `B3LYP/def2-SVP` timings on 7 unseen molecules (`glycine`, `pyridine`, `uracil`, `paracetamol`, `aspirin`, `alanine_dipeptide`, `caffeine`) comparing cold-start DIIS, warm-start DIIS from `P1` and `P2` (reusing cached grids/ERIs from the bracket check), and `mf.newton()` (grid-safe `conv_tol_grad = 1e-5`, `max_cycle = 12`) with exact `get_veff` and `gen_response` (`vind`) call counters.
- **Native Rust integration:**
  - [src/scf.rs](../../src/scf.rs): `HarrisBracketResult`, `BracketGatedResult`, `Rhf::harris_bracket`, `Rhf::run_bracket_gated`.
  - [src/delta_fock.rs](../../src/delta_fock.rs): pure-Rust `DeltaFockModel` (no external ML runtime; uses existing `faer`, `rayon`, `serde_json`), reading `DFNET001` binary checkpoints from [ml/delta_fock/export_rust.py](../../ml/delta_fock/export_rust.py).
  - Validated in [tests/delta_fock.rs](../../tests/delta_fock.rs) and benchmarked in [examples/07_delta_fock.rs](../../examples/07_delta_fock.rs) (median of 5 runs on 1 thread and 8 rayon threads vs PyTorch CPU).

## Results

### Step 1A: Motif coverage impact on 36 standard unseen `B3LYP/def2-SVP` geometries (32 medium + 4 large)

Sources: [exp3_b3lyp_def2svp.json](../../ml/results/delta_fock/exp3_b3lyp_def2svp.json) (24 train mols) vs [exp4_b3lyp_motifs_conformers.json](../../ml/results/delta_fock/exp4_b3lyp_motifs_conformers.json) (32 train mols).

| Model | Fock# | All-36 V1 / Mid | Large-4 Mid | `uracil` Mid ($W$) | `caffeine` Mid ($W$) | `aspirin` Mid ($W$) | `W > 100` Gated Mid (fb / Fock#) | `W > 40` Gated Mid (fb / Fock#) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_sto3g` | 2 | 21.62 / 5.92 | 11.25 | 12.81 (97.2) | 15.27 (114.2) | 10.33 (115.8) | — | — |
| `delta_rings_minao` (24 mol) | 2 | 17.73 / 5.44 | 4.29 | 18.13 (126.6) | 1.48 (113.0) | 4.26 (90.9) | 1.81 (5/36 · 4.81) | 1.52 (9/36 · 6.69) |
| **`delta_motifs_minao` (32 mol)** | **2** | **14.02 / 3.46** | **2.43** | **12.48 (90.5)** | **0.80 (68.3)** | **1.84 (69.5)** | **2.31 (1/36 · 2.58 = 6.59×)** | **1.20 (8/36 · 6.56 = 2.60×)** |
| `delta_rings_dfjxc0` (24 mol) | 1 | 22.44 / 6.95 | 5.27 | 23.93 (165.6) | 2.99 (161.1) | 2.03 (112.5) | 2.24 (6/36 · 4.36) | 1.47 (12/36 · 7.00) |
| **`delta_motifs_dfjxc0` (32 mol)** | **1** | **16.15 / 5.57** | **5.23** | **17.14 (115.9)** | **4.73 (111.3)** | **3.81 (77.7)** | **2.04 (5/36 · 3.92 = 4.35×)** | **1.86 (7/36 · 5.03 = 3.39×)** |

- Adding just 8 small motifs cut `W(caffeine)` by **40%** (`113.0 → 68.3`, now accepted with `0.80 kcal/mol` error!) and `W(uracil)` by **29%** (`126.6 → 90.5`) on `minao`, cutting `W > 100` fallbacks from `5/36 → 1/36` (`6.59×` fewer exact B3LYP Fock builds!) and `W > 80` to `1.44 kcal/mol` (max `3.89`) at `4.01×` fewer builds.
- On 1-Fock `DF-JXC0`, `W(aspirin)` dropped from `112.5 → 77.7` (no longer triggers `W > 100` fallback), `W(uracil)` and `W(caffeine)` both dropped ~30%, and `W > 40` fallbacks fell nearly in half (`12/36 → 7/36`, `3.39×` fewer exact B3LYP Fock builds).

### Step 1B: Relative conformational energies on 8 `alanine_dipeptide` and 6 `aspirin` conformers (`B3LYP/def2-SVP`)

Source: [ml/results/delta_fock/exp4_b3lyp_motifs_conformers.json](../../ml/results/delta_fock/exp4_b3lyp_motifs_conformers.json). Relative errors are mean-centered (`|(E_i - mean(E)) - (E_ref,i - mean(E_ref))|`, invariant to which conformer is chosen as zero).

| Conformer set (span) | Method | Fock# | Abs Mid MAE | Rel V1 MAE | **Rel Mid MAE (max)** | **Spearman $\rho$** | Mean $W$ | Brk% |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`alanine_dipeptide` (8, 12.01 kcal/mol)** | `baseline_minao` | 2 | 98.29 | 5.85 | 6.64 (8.50) | -0.0714 | 584.3 | 100% |
| | `baseline_sto3g` | 2 | 11.92 | 1.11 | 0.51 (1.06) | 0.9048 | 97.1 | 100% |
| | `delta_motifs_minao` | 2 | **3.94** | 1.02 | **0.38 (0.77)** | **0.9762** | **35.1** | 100% |
| | **`delta_motifs_dfjxc0`** | **1** | 6.38 | **0.86** | **0.34 (0.71)** | **0.9762** | **35.5** | **100%** |
| **`aspirin` (6, 3.41 kcal/mol)** | `baseline_minao` | 2 | 87.53 | 3.37 | 5.13 (15.38) | -0.4286 | 627.2 | 100% |
| | `baseline_sto3g` | 2 | 10.34 | 0.53 | **0.25 (0.55)** | **1.0000** | 116.4 | 100% |
| | `delta_motifs_minao` | 2 | **1.87** | 3.83 | 1.91 (5.01) | -0.0286 | 64.0 | 100% |
| | `delta_motifs_dfjxc0` | 1 | 3.54 | 3.69 | 2.50 (5.52) | -0.4286 | 75.4 | 100% |

- On `alanine_dipeptide`, the systematic ~`6.4 kcal/mol` absolute offset cancels almost completely across the 8 Ramachandran conformers, yielding **`0.34 kcal/mol` relative conformer MAE (max `0.71`) and $\rho = 0.9762$ at 1 exact B3LYP Fock build** (`11×` faster than full SCF), outperforming `sto3g_proj` (`0.51 kcal/mol`, $\rho = 0.9048$, 2 Fock builds + STO-3G SCF).
- On `aspirin`, the tighter `3.41 kcal/mol` conformational range is governed by an ortho-carboxyl/ortho-ester intramolecular H-bond (`rot2_flip` vs `rot4_ohsyn`) absent from all 32 training molecules; the sign of `E_mid - E_ref` shifts across rotamers (`-2.0` to `+5.1 kcal/mol`). Crucially, the zero-ensemble bracket width **$W$ itself distinguishes the two regimes** (`Mean W = 35.5 kcal/mol` on `alanine_dipeptide` → `0.34 kcal/mol` relative MAE vs `Mean W = 64–75 kcal/mol` on `aspirin` → needs fallback or ortho-substituted aromatic training motifs).

### Step 2: Second-order Newton-Raphson (`mf.newton()`) vs DIIS on fallback (`B3LYP/def2-SVP`, `OMP_NUM_THREADS=4`)

Source: [ml/results/delta_fock/exp4_newton_fallback_b3lyp.json](../../ml/results/delta_fock/exp4_newton_fallback_b3lyp.json).

| Molecule (AOs, $W$) | Cold DIIS (cyc / s) | Warm DIIS `P1` (cyc / s) | Warm DIIS `P2` (cyc / s) | Exact `mf.newton(P1)` (macro · `veff+resp` / s) | Newton vs Warm DIIS |
|---|---:|---:|---:|---:|---:|
| `glycine` (95, 18.5) | 14c / 8.60 s | **13c / 6.91 s** | 13c / 6.97 s | 4m · 9v+15r (24) / 9.77 s | 0.71× |
| `pyridine` (109, 9.5) | 12c / 9.74 s | **11c / 7.89 s** | 11c / 7.94 s | 3m · 6v+10r (16) / 7.90 s | 1.00× |
| `uracil` (132, 165.6) | 18c / 17.80 s | **16c / 14.59 s** | 18c / 16.34 s | 5m · 13v+27r (40) / 27.41 s | 0.53× |
| `paracetamol` (199, 54.6) | 18c / 49.48 s | 16c / 28.34 s | **16c / 23.75 s** | 4m · 10v+18r (28) / 33.92 s | 0.84× |
| `aspirin` (222, 112.5) | **19c / 82.30 s** | 18c / 92.90 s | 19c / 112.16 s | 5m · 12v+21r (33) / 134.95 s | 0.69× |
| `alanine_dipeptide` (200, 42.4) | 18c / 27.89 s | **15c / 22.13 s** | 16c / 22.22 s | 3m · 8v+18r (26) / 29.69 s | 0.75× |
| `caffeine` (246, 161.1) | **18c / 115.61 s** | 19c / 117.54 s | 19c / 120.57 s | 4m · 10v+20r (30) / 183.65 s | 0.64× |
| **Total (7 molecules)** | **311.42 s** | **290.30 s** | **309.95 s** | **427.29 s** | **0.68× (1.47× slower)** |

### Step 3: Native Rust `DeltaFockModel` parity & inference speedup vs PyTorch CPU

Source: [ml/results/delta_fock/exp5_rust_inference_bench.json](../../ml/results/delta_fock/exp5_rust_inference_bench.json) (`.dfnet` load time = `2.76 ms`, `1.10 MB`, median of 5 runs).

| Molecule | Atoms | AOs | PyTorch CPU (ms) | Rust 1 thread (ms) | Rust 8 threads (ms) | **Speedup (8T)** | Max $|\Delta F_{\text{Rust}} - \Delta F_{\text{PyTorch}}|$ | RMS diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dimethyl_ether` | 9 | 72 | 140.03 | **2.82** | 2.95 | **47.5×** | $4.47 \times 10^{-8}$ Eh | $1.31 \times 10^{-8}$ Eh |
| `benzene` | 12 | 114 | 227.61 | 5.68 | **4.12** | **55.3×** | $7.45 \times 10^{-8}$ Eh | $1.68 \times 10^{-8}$ Eh |
| `uracil` | 12 | 132 | 250.61 | 5.23 | **4.91** | **51.0×** | $7.45 \times 10^{-8}$ Eh | $1.72 \times 10^{-8}$ Eh |
| `paracetamol` | 20 | 199 | 507.64 | 8.80 | **5.95** | **85.4×** | $8.94 \times 10^{-8}$ Eh | $1.55 \times 10^{-8}$ Eh |
| `aspirin` | 21 | 222 | 590.16 | 9.10 | **8.02** | **73.6×** | $8.94 \times 10^{-8}$ Eh | $1.56 \times 10^{-8}$ Eh |
| `alanine_dipeptide` | 22 | 200 | 570.96 | **8.91** | 8.93 | **64.0×** | $8.94 \times 10^{-8}$ Eh | $1.59 \times 10^{-8}$ Eh |
| `caffeine` | 24 | 246 | 694.25 | 10.69 | **9.74** | **71.2×** | $8.94 \times 10^{-8}$ Eh | $1.59 \times 10^{-8}$ Eh |

- Replacing PyTorch CPU inference (`754 ms` on caffeine in Study 2) with pure-Rust `DeltaFockModel` (`9.74 ms`) eliminates neural inference as a bottleneck completely (`< 0.08%` of caffeine's `11.38 s` 1-Fock `DF-JXC0` B3LYP evaluation, pushing caffeine cold-start speedup from `13.49×` to **`14.37×`**).
- Inside native `delta-fock` (`benzene/6-31G*`, [examples/07_delta_fock.rs](../../examples/07_delta_fock.rs)), `Rhf::harris_bracket` runs in `167.0 ms` (1 Fock build) vs `1419.0 ms` for full 13-cycle SCF (**8.5× faster**).

## What did not work

- **PySCF exact `mf.newton()` (CIAH-SOSCF) as a wall-clock fallback accelerator:** Even when converging in 3–5 macro-iterations, exact linear-response micro-iterations (`10–27` `vind` calls) make it `1.47×` slower overall than warm-start DIIS. Three additional failure modes were observed during testing:
  1. `conv_tol_grad = 1e-7` hit DFT quadrature grid noise on 199-AO `paracetamol`, stalling for 81 iterations (`388 s`).
  2. Truncating inner micro-iterations (`max_cycle_micro = 3..4`, `ah_conv_tol = 1e-3..1e-6`) either under-converged (`1e-5 Eh` on `glycine`) or broke quadratic convergence (`81` iterations on `glycine`/`pyridine`).
  3. Starting `mf.newton()` from the overshot Harris density `P2` stalled for `81` iterations on `glycine` and `uracil` because KS-DFT charge sloshing pushes `P2` into a negative-curvature region.
- **Unseen ortho-disubstituted `aspirin` conformer ranking without ortho-aromatic training motifs:** Because the 32-molecule training set contains no ortho-disubstituted benzenes or benzoic-acid/phenyl-ester motifs, `aspirin` rotamers have `Mean W = 64–75 kcal/mol` and sign-flipping midpoint offsets (`1.91–2.50 kcal/mol` relative MAE across a `3.41 kcal/mol` span).

## Caveats

- **Small-molecule training corpus (32 organics, H/C/N/O only):** Extending beyond neutral closed-shell H/C/N/O organics (e.g., S, P, halogens, charged species, transition metals) requires adding those elements' shells and representative training motifs.
- **Native Rust `delta-fock` currently supports RHF only (not KS-DFT yet):** `src/delta_fock.rs` runs any exported RHF or DFT `DeltaFockNet` checkpoint natively in Rust, while `Rhf::harris_bracket` in `src/scf.rs` currently evaluates RHF energies. Pairing `DeltaFockModel` with a future KS-DFT module in `delta-fock` (DESIGN.md M6–M7) requires no changes to `src/delta_fock.rs`.
- **Direct-SCF vs incore ERI reuse on warm DIIS (`aspirin`, `caffeine`):** In `exp4_newton_fallback.py`, `aspirin` (`222 AO`) and `caffeine` (`246 AO`) run in direct-SCF mode (`_eri = None`), so warm DIIS from `P1` took nearly the same wall time as cold DIIS (`92.9 vs 82.3 s`, `117.5 vs 115.6 s`); on incore molecules (`paracetamol`, `199 AO`), reusing `_eri` saved `43%` (`49.5 → 28.3 s`).

## Reproduce

```sh
# 1. Relax 8 conjugated motifs + 14 conformers (GFN2-xTB)
OMP_NUM_THREADS=1 uv run --isolated --python 3.12 --with tblite==0.8.0 --with scipy \
  python scripts/prep_motifs_and_conformers.py

# 2. Compute B3LYP/def2-SVP SCFs for 8 motifs + 14 conformers and merge into 530-geom dataset
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --isolated --python 3.12 --with pyscf==2.11.0 \
  python scripts/gen_motifs_conformers_b3lyp.py \
  --base-data data/ml/delta_fock_b3lyp_rings_def2svp.npz \
  --out data/ml/delta_fock_b3lyp_motifs_def2svp.npz --workers 4

# 3. Train, predict, and export motif-augmented B3LYP models (minao & 1-Fock df_jxc0)
cd ml
for base in minao df_jxc0; do
  uv run python -m delta_fock.train \
    --data ../data/ml/delta_fock_b3lyp_motifs_def2svp.npz --base "$base" \
    --loss full_mo --w-vo 2.0 --w-oo 0.5 --w-vv 1.0 --cutoff 6.5 --use-ln --use-phys-in \
    --wd 5e-4 --epochs 160 --threads 2 --out "runs/delta_fock_b3lyp_motifs_${base}.pt"
  uv run python -m delta_fock.predict \
    --ckpt "runs/delta_fock_b3lyp_motifs_${base}.pt" \
    --data ../data/ml/delta_fock_b3lyp_motifs_def2svp.npz \
    --out "runs/pred_b3lyp_motifs_${base}.npz"
done
uv run python -m delta_fock.export_rust \
  --ckpt runs/delta_fock_b3lyp_rings_dfjxc0.pt \
  --out runs/delta_fock_b3lyp_rings_dfjxc0.dfnet \
  --parity-data ../data/ml/delta_fock_b3lyp_rings_def2svp.npz \
  --parity-out runs/parity_b3lyp_dfjxc0.json
uv run python -m delta_fock.export_rust \
  --ckpt runs/delta_fock_b3lyp_motifs_dfjxc0.pt \
  --out runs/delta_fock_b3lyp_motifs_dfjxc0.dfnet
cd ..

# 4. Evaluate motifs + 14 conformers in exact B3LYP/def2-SVP
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --isolated --python 3.12 --with pyscf==2.11.0 --with scipy \
  python scripts/exp4_eval_motifs_and_conformers.py \
  --data data/ml/delta_fock_b3lyp_motifs_def2svp.npz \
  --preds ml/runs/pred_b3lyp_motifs_minao.npz ml/runs/pred_b3lyp_motifs_dfjxc0.npz \
  --labels delta_b3lyp_motifs_minao delta_b3lyp_motifs_dfjxc0 \
  --workers 4 --out ml/results/delta_fock/exp4_b3lyp_motifs_conformers.json

# 5. Benchmark second-order Newton (mf.newton()) vs warm/cold DIIS fallback
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 uv run --isolated --python 3.12 --with pyscf==2.11.0 \
  python scripts/exp4_newton_fallback.py \
  --data data/ml/delta_fock_b3lyp_rings_def2svp.npz \
  --pred ml/runs/pred_b3lyp_rings_dfjxc0.npz \
  --out ml/results/delta_fock/exp4_newton_fallback_b3lyp.json

# 6. Verify all Rust tests (including PyTorch parity) and run native inference benchmark
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test --release
cargo run --release --example 07_delta_fock
```

## Files

| Path | What |
|---|---|
| [src/delta_fock.rs](../../src/delta_fock.rs) | Zero-dependency pure-Rust $O(3)$-equivariant `DeltaFockModel` (`load` / `predict`) |
| [src/scf.rs](../../src/scf.rs) | Native `HarrisBracketResult`, `BracketGatedResult`, `Rhf::harris_bracket`, `Rhf::run_bracket_gated` |
| [tests/delta_fock.rs](../../tests/delta_fock.rs) | Integration tests for `harris_bracket`, `run_bracket_gated`, and PyTorch-vs-Rust parity |
| [examples/07_delta_fock.rs](../../examples/07_delta_fock.rs) | Pure-Rust vs PyTorch latency benchmark + `harris_bracket` demo |
| [ml/delta_fock/export_rust.py](../../ml/delta_fock/export_rust.py) | `.pt` → `.dfnet` binary checkpoint & parity fixture exporter |
| [scripts/prep_motifs_and_conformers.py](../../scripts/prep_motifs_and_conformers.py) | GFN2-xTB generator for 8 conjugated motifs + 14 conformers |
| [scripts/gen_motifs_conformers_b3lyp.py](../../scripts/gen_motifs_conformers_b3lyp.py) | `B3LYP/def2-SVP` dataset extender (530 geometries) |
| [scripts/exp4_eval_motifs_and_conformers.py](../../scripts/exp4_eval_motifs_and_conformers.py) | Motif & relative conformer energy evaluator |
| [scripts/exp4_newton_fallback.py](../../scripts/exp4_newton_fallback.py) | `mf.newton()` vs warm/cold DIIS fallback benchmark |
| [ml/results/delta_fock/exp4_b3lyp_motifs_conformers.json](../../ml/results/delta_fock/exp4_b3lyp_motifs_conformers.json) | Raw motif & conformer benchmark results |
| [ml/results/delta_fock/exp4_newton_fallback_b3lyp.json](../../ml/results/delta_fock/exp4_newton_fallback_b3lyp.json) | Raw Newton vs DIIS fallback benchmark results |
| [ml/results/delta_fock/exp5_rust_inference_bench.json](../../ml/results/delta_fock/exp5_rust_inference_bench.json) | Raw Rust vs PyTorch parity & latency benchmark |
| [ml/results/delta_fock/delta_fock_b3lyp_motifs_dfjxc0.dfnet](../../ml/results/delta_fock/delta_fock_b3lyp_motifs_dfjxc0.dfnet) | Trained 1-Fock `B3LYP/def2-SVP` (`DF-JXC0`, 32-mol motif) checkpoint (`1.10 MB`) for native Rust inference |
| [ml/results/delta_fock/parity_b3lyp_motifs_dme.json](../../ml/results/delta_fock/parity_b3lyp_motifs_dme.json) | Compact `dimethyl_ether` PyTorch parity fixture checked by `tests/delta_fock.rs` |
| [ml/results/delta_fock/summary_final.html](../../ml/results/delta_fock/summary_final.html) | Final visual summary of conformers, Newton fallback, and Rust inference speedup |

## Next steps (suggestions for future threads)

1. **Active-learning motif discovery driven by bracket width $W$:** Instead of hand-picking training motifs, run `DeltaFockNet` + 1-Fock `DF-JXC0` across a fragment library (e.g., QM9/PubChem fragments including ortho-substituted aromatics, sulfonamides, heterocycles), select only the highest-$W$ fragments for SCF labeling, and retrain — directly targeting high-$W$ pockets like `aspirin` (`W = 64–75`) without manual curation.
2. **DF-approximate Hessian Newton (`DF-J/K` inside `gen_response`) for fallback:** Exact 4-center `vind` calls made `mf.newton()` slower than DIIS; using density-fitted Coulomb+exchange (`DF-JK`) for the *inner* Hessian-vector products while keeping exact B3LYP for the 3–4 *outer* macro Fock builds could cut fallback wall clock 2–3× without losing exact convergence.
3. **Analytic nuclear gradients from the 1-Fock Harris–Foulkes state (and MD stability):** Test whether evaluating analytic Hellmann–Feynman + Pulay forces on the 1-Fock density $P_1$ (or `P2`), gated by the commutator norm $\|X^\top(FPS-SPF)X\|_F$, enables stable geometry optimizations and Born–Oppenheimer MD with an order-of-magnitude fewer Fock builds (directly answering DESIGN.md §8).
4. **Native KS-DFT + density fitting in `delta-fock` (DESIGN.md M6–M7):** Pair the pure-Rust `DeltaFockModel` (`< 10 ms`) with a native Rust `DF-JXC0` anchor and grid-based KS-DFT Fock builder so the full 1-Fock-build `14×` hybrid-DFT pipeline runs 100% natively in `delta-fock` with zero Python overhead.
5. **Generalize to larger basis sets (`def2-TZVP`) and broader chemistry (S, P, F, Cl, charged/open-shell):** Test whether `DF-JXC0` + `DeltaFockNet` achieves even larger wall-clock speedups at `def2-TZVP` (where exact 4-center exchange dominates even more heavily) and extend `BlockHead` to $f$-functions ($l = 3$) and UHF/ROHF spin channels.
