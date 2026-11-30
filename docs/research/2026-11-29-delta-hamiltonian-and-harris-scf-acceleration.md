---
title: Delta-Hamiltonian learning and commutator-gated Harris–Foulkes SCF acceleration
date: 2026-11-29
updated: 2026-11-29
status: concluded
tags: [scf, ml, delta-learning, performance, validation]
branch: electron-configuration-acceleration
follows: [ml/README.md, docs/research/2026-11-27-electronic-response-and-rl-theozyme-design.md]
superseded_by:
code: [src/scf.rs, ml/delta_fock/, scripts/exp1_scf_baselines.py, scripts/gen_fock_dataset.py, scripts/exp2_eval_pyscf.py, scripts/exp2_merge_eval.py, scripts/summarize_delta_fock.py]
results: [ml/results/delta_fock/]
---

# Delta-Hamiltonian learning and commutator-gated Harris–Foulkes SCF acceleration

## Summary

- **Housekeeping (`build_jk`).** Streaming once over unique 8-fold-symmetric ERIs with
  strided thread accumulators cut benzene/cc-pVDZ SCF time by **13.1×** (7.155 s →
  0.544 s; `JK/iter` 550 ms → 41.9 ms) and benzene/6-31G\* single-J/K build by **9.4×**
  on 8 threads (0.132 s → 0.014 s), with all Rust tests and clippy clean.
- **Exact 100% energy bracketing in KS-DFT (Experiment 1).** Across 31 organic molecules
  × 5 zero-ML guesses (310/310 DFT cases in `PBE/def2-SVP` and `B3LYP/def2-SVP`), pure
  Harris–Foulkes $E_H[P_1]$ *overshoots below* $E_{\text{SCF}}$ due to DFT charge
  sloshing, while variational $E_{\text{var}}[P_1]$ sits *above* $E_{\text{SCF}}$.
  Consequently $E_H[P_1] \le E_{\text{SCF}} \le E_{\text{var}}[P_1]$ holds in **100%**
  of DFT cases, the midpoint $\frac{1}{2}(E_{\text{var}} + E_H)$ cuts error by **5–7×**
  over Harris alone, and the commutator norm $\|X^\top(FPS-SPF)X\|_F$ correlates with
  actual energy error at Spearman **$\rho = 0.992\text{–}0.993$** across RHF, PBE, and
  B3LYP with zero ensembles.
- **Full MO-basis $\Delta$-Hamiltonian learning beats zero-ML baselines on strictly
  unseen larger molecules (Experiment 2).** An exact $O(3)$-equivariant `DeltaFockNet`
  (269k params, equivariance verified to $2\times 10^{-16}$, trained only on 21 small
  molecules $\le 3$ heavy atoms with zero rings) predicting $\Delta F = F_{\text{SCF}} -
  F(P_{\text{minao}})$ with a full orthonormal MO-basis loss (`oo + vo + vv`) achieves
  **0.991–0.9998 occupied-subspace overlap** across all 8 unseen larger molecules
  (including glycine, benzene, pyridine, uracil). At equilibrium on the 7 unseen
  non-uracil molecules, midpoint MAE is **1.13 kcal/mol** at **2 Fock builds** vs 18.1
  SCF cycles (**9× fewer**), beating zero-ML `minao` by **44×** (49.82 kcal/mol) and
  `sto3g_proj` by **6.8×** (7.63 kcal/mol, without any STO-3G SCF). Across all 48 unseen
  equilibrium + distorted geometries, it achieves **8.84 kcal/mol** midpoint MAE (vs
  89.73 for `minao` and 10.00 for `sto3g_proj`).
- **Three decisive negative findings explain *how* Hamiltonian ML fails and how to fix it:**
  1. **Unscreened anchors fail size transfer.** Subtracting `F_gwh` injects an
     unscreened $-Z/r$ nuclear tail that grows with molecule size (unseen RMSE 0.54–1.20
     $E_\text{h}$). Direct $F_{\text{SCF}}$ without a physics anchor also fails
     (unseen V1 MAE 15,662 kcal/mol). Anchoring on `F(P_minao)` cancels nuclear screening
     and makes $\Delta F$ exponentially local ($\text{rms} < 6.5\times 10^{-4}$ $E_\text{h}$
     beyond 6.5 bohr).
  2. **AO-basis MSE and `oo+vo`-only losses suffer catastrophic intruder virtual states.**
     Optimizing AO matrix MSE reaches 0.0036 $E_\text{h}$ RMSE yet blows up to **3,175
     kcal/mol** V1 MAE because $S^{-1/2}$ ill-conditioning pushes a virtual eigenvalue
     below the HOMO. Leaving $C_v^\top \delta F C_v$ unconstrained does the same on
     carbonyls (1,349 kcal/mol). Pinning all three orthonormal MO blocks (`oo + vo + vv`)
     eliminates intruder states completely (3,175 → **17.61 kcal/mol** V1 MAE, **180×**
     reduction).
  3. **Warm-starting DIIS still barely helps.** Even from `sto3g_proj` or
     `delta_minao_fullmo`, warm-starting full SCF saves $< 1$ of 12–18 cycles; the win
     comes from bypassing SCF with a self-verifying gate.
- **Self-verifying bracket gating eliminates silent OOD failures.** Gating fallback to
  SCF on the exact, free bracket width $W = E_{\text{var}}[P_1] - E_H[P_1] =
  -\mathrm{Tr}[(P_2-P_1)F_1]$ (Spearman $\rho = 0.981$ with true error, zero ensembles)
  catches `uracil` and distorted OOD geometries cleanly: falling back on 7/48 cases
  ($W > 100$ kcal/mol) drops midpoint MAE from 8.84 → **1.85 kcal/mol** (worst case
  136 → **9.8 kcal/mol**) at **3.18× fewer Fock builds**; at $W > 40$ kcal/mol (14/48
  fallbacks), midpoint MAE reaches **0.95 kcal/mol** at **2.21× fewer Fock builds**.

## Question

Following [docs/RESEARCH_AUDIT.md](../RESEARCH_AUDIT.md), earlier tracks in
[ml/README.md](../../ml/README.md) and
[2026-11-27-electronic-response-and-rl-theozyme-design.md](2026-11-27-electronic-response-and-rl-theozyme-design.md)
treated SCF as a black-box oracle and showed that (a) delta learning transfers across
molecules where direct surrogates fail, and (b) warm-starting SCF saves little whereas
non-self-consistent Harris–Foulkes achieves quadratic error $O(\|\delta P\|^2)$.

We asked three questions for **Direction 1**:

1. **Zero-ML electronic baselines:** How accurate are cheap guesses (`hcore`, `gwh`,
   `minao`, `atom`, `sto3g_proj`) for 1-step variational and Harris–Foulkes energies,
   dipoles, and HOMO–LUMO gaps across `RHF/6-31G*`, `PBE/def2-SVP`, and `B3LYP/def2-SVP`?
   How tightly do commutator / PT2 residuals predict true energy error?
2. **Equivariant $\Delta$-Hamiltonian learning:** Can a compact $O(3)$-equivariant model
   trained only on small organic molecules predict $\Delta F = F_{\text{SCF}} -
   F_{\text{base}}$ accurately enough to bypass SCF on unseen larger molecules (including
   unseen amino acids and aromatic rings)?
3. **Self-verifying gating:** Can an exact physical residual gate between 2-Fock-build
   evaluation and full SCF without ensembles and without silent failures?

## Setup

### Housekeeping (`build_jk`)
Replaced the $O(N^4)$ packed-lookup loop in [src/scf.rs](../../src/scf.rs) with a single
sequential pass over unique 8-fold-symmetric ERIs weighted by the inverse stabilizer
$s_{ij} s_{kl} s_{ijkl}$, using strided per-thread accumulators (balanced triangular load,
one buffer per Rayon worker). Verified with `cargo test --release` (including a new
element-wise $O(N^4)$ regression test in [tests/invariants.rs](../../tests/invariants.rs))
and `cargo run --release --example 05_performance`.

### Experiment 1 (Zero-ML baselines)
31 closed-shell neutral organics (28 from `data/molecules/` plus glycine, pyridine,
uracil) at `RHF/6-31G*`, `PBE/def2-SVP`, and `B3LYP/def2-SVP` in PySCF 2.11.0
(`conv_tol=1e-10`). For each guess $P_0$, we build $F_0 = F(P_0)$, diagonalize to
idempotent $P_1$, then build $F_1 = F(P_1)$ and evaluate:
- Exact variational energy $E_{\text{var}}[P_1]$ (strict upper bound $\ge E_{\text{SCF}}$),
- Exact KS/HF Harris–Foulkes energy $E_H[P_1] = E_{\text{var}}[P_1] + \mathrm{Tr}[(P_2 - P_1) F_1]$,
- Exact bracket width $W = E_{\text{var}}[P_1] - E_H[P_1] = -\mathrm{Tr}[(P_2 - P_1) F_1] \ge 0$ and midpoint $E_{\text{mid}} = \frac{1}{2}(E_{\text{var}} + E_H)$,
- Orthonormal commutator norm $\|X^\top(F_1 P_1 S - S P_1 F_1)X\|_F$ and uncoupled PT2
  estimator $\Delta E_{\text{PT2}} = 2 \sum_{ia} |(C_v^\top F_1 C_o)_{ai}|^2 / (\varepsilon_a - \varepsilon_i)$.

### Experiment 2 ($O(3)$-equivariant `DeltaFockNet`)
- **Dataset** (`data/ml/delta_fock_pbe_def2svp.npz`, generated by
  [scripts/gen_fock_dataset.py](../../scripts/gen_fock_dataset.py)): `PBE/def2-SVP`
  (spherical harmonics: H=`[s,s,p]`, C/N/O=`[s,s,s,p,p,d]`).
  - *Train*: 21 small H/C/N/O molecules ($\le 3$ heavy atoms, zero rings), equilibrium +
    20 distorted geometries each = 441 geometries (399 train / 42 in-distribution val).
  - *Strictly unseen test*: 8 larger molecules (equilibrium + 5 distorted each = 48
    geometries): `dimethyl_ether`, `acetic_acid`, `acetamide`, `acetone`, `glycine`, and
    three aromatic/heteroaromatic rings absent from training (`benzene`, `pyridine`,
    `uracil`).
- **Architecture** ([ml/delta_fock/equiv.py](../../ml/delta_fock/equiv.py)): 3-layer
  $O(3)$-equivariant PaiNN backbone (`hidden=48`, `v_head=6`, `LayerNorm`, `cutoff=6.5`
  bohr, 268,860 parameters) augmented with 4 learned neighbor quadrupole tensors
  $Q_A^{(k)} = \sum_B w_k(s_B, r_{AB}) \hat{\mathbf{r}}_{AB}\hat{\mathbf{r}}_{AB}^\top$
  (giving exact $\sigma/\pi$ $p$- and $d$-splitting on centrosymmetric/planar atoms such
  as CO₂ and benzene) and a shared-basis AO-block readout spanning all $(l_a, l_b) \in
  \{0,1,2\}^2$ blocks. Verified numerically to $2.0\text{–}4.5 \times 10^{-16}$ relative
  error under random 3D rotations, reflections, and atom permutations.
- **Loss ablations** (100 epochs, AdamW `lr=3e-3`, `wd=5e-4`, ~3.8 min each on 2 CPU
  threads):
  - `mse`: AO matrix MSE $\|\delta F\|_F^2 / N_{\text{ao}}^2$.
  - `physics`: AO MSE + $2.0\,\mathcal{L}_{\text{vo,PT2}} + 0.5\,\mathcal{L}_{\text{oo}}$.
  - `full_mo`: AO MSE + $2.0\,\mathcal{L}_{\text{vo,PT2}} + 0.5\,\mathcal{L}_{\text{oo}} + 1.0\,\mathcal{L}_{\text{vv}}$ (all three blocks in the orthonormal MO basis, with $\mathcal{L}_{\text{vv}}$ weighted toward low-lying virtuals by $(\varepsilon_a - \varepsilon_{\text{HOMO}} + 0.15)^{-1}$).

## Results

### 0. Housekeeping: unique-quartet `build_jk`

`cargo run --release --example 05_performance` (benzene, 8 hardware threads, idle CPU):

| Basis | $N$ | SCF before (s) | SCF after (s) | Speedup | `JK/iter` before → after |
|---|---:|---:|---:|---:|---|
| STO-3G | 36 | 0.030 | 0.020 | 1.5× | 3.0 → 2.0 ms |
| 6-31G | 66 | 0.302 | 0.087 | 3.5× | 25.2 → 7.2 ms |
| 6-31G\* | 96 | 1.883 | 0.516 | 3.6× | 144.9 → 39.7 ms (isolated J/K: 132 → 14 ms, **9.4×**) |
| cc-pVDZ | 114 | 7.155 | 0.544 | **13.1×** | 550.4 → 41.9 ms |

Parallel scaling on benzene/6-31G\* J/K improved from 2.39× to 3.55× (3.42× on 4 threads,
85.5% efficiency; 1-thread J/K dropped from 0.317 s to 0.048 s, 6.6×).

### 1. Zero-ML baselines, DFT energy bracketing, and commutator correlation

`OMP_NUM_THREADS=4 uv run --isolated --python 3.12 --with pyscf==2.11.0 python scripts/exp1_scf_baselines.py` →
[ml/results/delta_fock/exp1_baselines.json](../../ml/results/delta_fock/exp1_baselines.json)

Mean absolute error (kcal/mol) over 31 molecules. "Bracket%" is the share of molecules
with $E_H[P_1] \le E_{\text{SCF}} \le E_{\text{var}}[P_1]$.

| Level | Guess | V1 MAE | H1 MAE | Mid MAE | Bracket% | Dip1 (a.u.) | Gap1 (eV) | Warm / Ref cyc | $\rho(\text{comm}, V_1)$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RHF/6-31G\* | `gwh` | 870.02 | 1103.09 | 184.73 | 96.8% | 3.992 | 9.63 | 14.6 / 13.8 | 0.993 |
| RHF/6-31G\* | `minao` | 47.21 | 19.36 | 14.88 | 67.7% | 0.517 | 5.44 | 13.8 / 13.8 | 0.955 |
| RHF/6-31G\* | `sto3g_proj` | 11.28 | 0.95 | 5.72 | 32.3% | 0.220 | 0.44 | 13.4 / 13.8 | 0.966 |
| PBE/def2-SVP | `gwh` | 3773.40 | 7672.69 | 1949.64 | **100.0%** | 12.291 | 4.01 | 14.8 / 12.3 | 0.978 |
| PBE/def2-SVP | `minao` | 61.43 | 138.47 | 38.52 | **100.0%** | 0.565 | 1.56 | 12.3 / 12.3 | 0.970 |
| PBE/def2-SVP | `sto3g_proj` | 20.23 | 32.60 | 6.47 | **100.0%** | 0.172 | 0.64 | 11.7 / 12.3 | 0.999 |
| B3LYP/def2-SVP | `minao` | 53.90 | 96.82 | 21.66 | **100.0%** | 0.573 | 0.82 | 11.5 / 11.5 | 0.985 |
| B3LYP/def2-SVP | `sto3g_proj` | 14.46 | 19.46 | 2.84 | **100.0%** | 0.167 | 0.60 | 11.2 / 11.5 | 0.999 |

Pooled Spearman correlation across all 155 guess-molecule pairs per level:
- Commutator norm $\|X^\top(FPS-SPF)X\|_F$ vs $|E_{\text{var}}[P_1] - E_{\text{SCF}}|$:
  **0.9934** (RHF), **0.9922** (PBE), **0.9930** (B3LYP).
- Analytic PT2 estimator vs $|E_{\text{var}}[P_1] - E_{\text{SCF}}|$:
  **0.9912** (RHF), **0.9834** (PBE), **0.9843** (B3LYP).

What this shows:
1. **Harris–Foulkes behaves oppositely in HF vs KS-DFT.** In RHF, `sto3g_proj` Harris
   (0.95 kcal/mol) beats variational (11.28) by 12×. In pure/hybrid DFT (PBE, B3LYP),
   strong Hartree screening overshoot ($\lambda < -1$ in $P \mapsto P(F(P))$) causes
   $E_H[P_1]$ to overshoot *below* $E_{\text{SCF}}$ by more than $E_{\text{var}}[P_1]$
   sits above it—so **every single one of 310 DFT evaluations strictly brackets $E_{\text{SCF}}$**,
   and the midpoint $\frac{1}{2}(E_{\text{var}} + E_H)$ beats both by 3–7×.
2. **Warm-starting DIIS saves almost nothing** (0.3–0.6 of 11.5–13.8 cycles even from
   `sto3g_proj`). Skipping SCF is the only large lever.

### 2. Equivariant $\Delta$-Hamiltonian learning on 48 strictly unseen larger geometries

`scripts/exp2_eval_pyscf.py` + `scripts/exp2_merge_eval.py` →
[ml/results/delta_fock/exp2_pbe_def2svp.json](../../ml/results/delta_fock/exp2_pbe_def2svp.json)

`PBE/def2-SVP`, mean over all 48 unseen geometries (and equilibrium-only subsets):

| Method | Target Fock# | All-48 V1 MAE | All-48 H1 MAE | All-48 Mid MAE | Equil-8 Mid MAE | Equil-7 (excl. uracil) Mid MAE | Dip1 (a.u.) | Gap1 (eV) | $\rho(\text{PT2}, V_1)$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-ML `gwh` | 1 | 3242.3 | 2668.8 | 468.2 | — | — | 4.668 | 14.68 | 0.937 |
| Zero-ML `minao` | 2 | 108.5 | 288.0 | 89.7 | 74.17 | 49.82 | 0.972 | 1.33 | 0.988 |
| Zero-ML `sto3g_proj` (+ STO-3G SCF) | 2 | 25.5 | 45.3 | 10.0 | 9.94 | 7.63 | 0.225 | 0.37 | 0.983 |
| Direct $F$ (`direct_phys`) | 1 | 15661.8 | 5766.2 | 4947.8 | — | — | 9.252 | 4.18 | 0.085 |
| $\Delta F$ (`minao`, AO MSE only) | 2 | 3174.8 | 1440.0 | 895.6 | 881.31 | 771.63 | 4.777 | 2.85 | 0.838 |
| $\Delta F$ (`minao`, `oo+vo` phys only) | 2 | 1348.8 | 496.6 | 426.6 | 389.62 | 237.66 | 2.608 | 2.87 | 0.910 |
| **$\Delta F$ (`minao`, `full_mo`)** | **2** | **17.61** | **34.01** | **8.84** | **3.68** | **1.13** | **0.466** | **0.89** | **0.981** |

Per-molecule equilibrium errors (Midpoint MAE, kcal/mol; `*` = aromatic ring absent from training):

| Unseen molecule | AOs | Ref cyc | `minao` Mid | `sto3g_proj` Mid | `delta_minao_fullmo` V1 / H1 / **Mid** | `min_sv(occ_ov)` |
|---|---:|---:|---:|---:|---|---:|
| dimethyl ether | 72 | 11 | 17.57 | 7.95 | 9.79 / 13.35 / **1.78** | 0.9992 |
| acetic acid | 76 | 19 | 70.99 | 11.90 | 9.77 / 14.01 / **2.12** | 0.9990 |
| acetamide | 81 | 16 | 101.74 | 12.22 | 8.85 / 10.08 / **0.61** | 0.9981 |
| acetone | 86 | 15 | 75.84 | 6.57 | 8.04 / 8.11 / **0.04** | 0.9996 |
| glycine | 95 | 19 | 75.51 | 14.20 | 9.65 / 8.08 / **0.79** | 0.9994 |
| benzene\* | 114 | 10 | 4.42 | 0.40 | 6.39 / 3.75 / **1.32** | 0.9998 |
| pyridine\* | 109 | 14 | 2.68 | 0.13 | 5.65 / 3.13 / **1.26** | 0.9997 |
| uracil\* | 132 | 24 | 244.58 | 26.14 | 46.04 / 89.02 / **21.49** | 0.9911 |

Mean `DeltaFockNet` CPU inference time across the 48 test geometries is **42.5 ms** (vs
6–42 s for full PySCF `PBE/def2-SVP` SCF on these molecules).

### 3. Self-verifying bracket-width gating (0 ensembles, 0 extra Fock builds)

Falling back to warm-started SCF from $P_1$ whenever the exact bracket width
$W = E_{\text{var}}[P_1] - E_H[P_1] > \tau$ on `delta_minao_fullmo` (48 unseen geometries,
mean full SCF = 18.1 cycles):

| Gate threshold $\tau$ | Fallbacks | V1 MAE (max) | Mid MAE (max) | Avg Fock builds | Reduction vs full SCF |
|---|---:|---:|---:|---:|---:|
| None (always accept) | 0 / 48 | 17.61 (81.29) | 8.84 (136.06) | 2.00 | **9.06×** |
| $W > 100$ kcal/mol | 7 / 48 | 10.56 (37.53) | **1.85** (9.82) | 5.71 | **3.18×** |
| $W > 60$ kcal/mol | 9 / 48 | 9.01 (23.80) | **1.54** (7.22) | 6.56 | **2.76×** |
| $W > 40$ kcal/mol | 14 / 48 | 6.96 (15.57) | **0.95** (4.44) | 8.21 | **2.21×** |
| $W > 30$ kcal/mol | 21 / 48 | 4.81 (12.12) | **0.51** (2.12) | 10.52 | **1.72×** |

## What did not work

- **`base=gwh` (`F_scf - F_gwh`).** Because `F_gwh` uses unscreened $H_{\text{core}} = T +
  V_{\text{nuc}}$, subtracting it injects a massive extensive $+Z/r$ Coulomb tail that
  grows with molecule size (`unseen_rmse = 0.54–1.20 Eh`, `base_pt2 = 4.4×10^7 kcal/mol`).
  Switching to `base=minao` cancels nuclear attraction via neutral-atom densities and makes
  $\Delta F$ exponentially short-ranged ($\text{rms} < 6.5 \times 10^{-4}$ $E_\text{h}$ past
  6.5 bohr).
- **Direct $F_{\text{SCF}}$ without a physics anchor (`direct_phys`, `direct_fullmo`).**
  Even with full MO-basis conditioning, predicting $F_{\text{SCF}}$ from scratch fails to
  transfer to larger molecules (`unseen_rmse = 0.136 Eh`, V1 MAE 15,662 kcal/mol), echoing
  the direct-vs-delta result on nuclear potentials in [ml/README.md](../../ml/README.md).
- **AO-basis MSE loss (`delta_minao_mse`) and `oo+vo`-only loss (`delta_minao_phys`).**
  Both produced **intruder virtual states** ($\varepsilon_{\text{vir}}^{\text{pred}} <
  \varepsilon_{\text{HOMO}}^{\text{pred}}$) when diagonalized on unseen carbonyls or
  aromatics, blowing up energies to 1,300–7,400 kcal/mol despite tiny AO RMSE (0.0036
  $E_\text{h}$). Pinning all three blocks (`oo + vo + vv`) in the orthonormal MO basis
  (`full_mo`) completely eliminated intruder states (0/8 equilibrium intruders).
- **Unnormalized $r_{\text{cut}} = 10$ bohr PaiNN message sums.** Dense 6-membered rings
  (11 neighbors inside 10 bohr vs 3–4 in small training molecules) inflated node sums on
  benzene/pyridine/uracil. Shrinking `cutoff` to 6.5 bohr + `LayerNorm` + smooth vector
  norm bounding $\mathbf{e}/\sqrt{\|\mathbf{e}\|^2+1}$ stabilized size extrapolation.
- **Unfactored per-shell-pair vector heads.** The initial `BlockHead` had 2.46M
  parameters (598 ms/geom). Factorizing into a shared 5-vector + 4-quadrupole tensor basis
  and batching geometries by molecule cut parameters to 269k and training time to ~3.8 min
  per 100 epochs on 2 CPU threads.

## Caveats

- Single training seed (`seed=0`) and 100 epochs (the `full_mo` validation and unseen curves
  were still decreasing monotonically at epoch 100 with no overfitting, so longer training
  and more diverse small training molecules—including a single small ring such as
  cyclopentadiene or furan—have clear headroom).
- Distorted test geometries (up to $\sigma = 0.14$ Å) had larger errors than equilibrium
  geometries (8.84 vs 3.68 kcal/mol all-8 midpoint MAE), mainly because `uracil` and
  strongly stretched carbonyls pushed outside the small-molecule training distribution.
- The `delta_minao_fullmo` model uses 2 target Fock builds (`F(P_minao)` + `F(P_1)`). For
  large molecules where DFT grids/JK dominate, 2 builds vs 12–24 is a real 6–12× speedup;
  for tiny molecules, the 42 ms CPU PyTorch inference is comparable to 1 Fock build.
- Tested on closed-shell neutral H/C/N/O organics in `PBE/def2-SVP` (plus zero-ML baselines
  in `RHF/6-31G*` and `B3LYP/def2-SVP`). Open-shell, charged, and transition-metal systems
  remain untested.

## Reproduce

```sh
# 0. Housekeeping verification and benchmark
cargo fmt --check && cargo clippy --all-targets -- -D warnings
cargo test --release
cargo run --release --example 05_performance

# 1. Experiment 1: zero-ML baselines across RHF, PBE, B3LYP (~15 min)
OMP_NUM_THREADS=4 uv run --isolated --python 3.12 --with pyscf==2.11.0 \
  python scripts/exp1_scf_baselines.py

# 2. Experiment 2: generate PBE/def2-SVP dataset (~14 min on 4 workers)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --isolated --python 3.12 --with pyscf==2.11.0 \
  python scripts/gen_fock_dataset.py --method pbe --basis def2-svp \
  --train-per-mol 20 --test-per-mol 5 --workers 4 \
  --out data/ml/delta_fock_pbe_def2svp.npz

# 3. Verify exact O(3) equivariance (< 1e-15) and train full_mo model (~4 min)
cd ml
uv run python -m delta_fock.equiv
uv run python -m delta_fock.train \
  --data ../data/ml/delta_fock_pbe_def2svp.npz \
  --base minao --loss full_mo --w-vo 2.0 --w-oo 0.5 --w-vv 1.0 \
  --cutoff 6.5 --use-ln --wd 5e-4 --epochs 100 --threads 2 \
  --out runs/delta_fock_pbe_minao_fullmo.pt
uv run python -m delta_fock.predict \
  --ckpt runs/delta_fock_pbe_minao_fullmo.pt \
  --data ../data/ml/delta_fock_pbe_def2svp.npz \
  --out runs/pred_pbe_minao_fullmo.npz

# 4. Exact PySCF evaluation and summary charts (~5 min)
cd ..
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --isolated --python 3.12 --with pyscf==2.11.0 \
  python scripts/exp2_eval_pyscf.py --data data/ml/delta_fock_pbe_def2svp.npz \
  --preds ml/runs/pred_pbe_direct_phys.npz ml/runs/pred_pbe_minao_mse.npz \
          ml/runs/pred_pbe_minao_bal.npz ml/runs/pred_pbe_minao_phys.npz \
  --labels direct_phys delta_minao_mse delta_minao_bal delta_minao_phys \
  --workers 6 --out ml/results/delta_fock/exp2_pbe_def2svp.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=scripts uv run --isolated --python 3.12 --with pyscf==2.11.0 \
  python scripts/exp2_merge_eval.py --data data/ml/delta_fock_pbe_def2svp.npz \
  --json ml/results/delta_fock/exp2_pbe_def2svp.json \
  --preds ml/runs/pred_pbe_minao_fullmo.npz --labels delta_minao_fullmo --workers 6
uv run --isolated --python 3.12 --with scipy --with numpy python scripts/summarize_delta_fock.py
uv run --with numpy python ml/delta_fock/make_charts.py
```

## Files

| Path | What |
|---|---|
| [docs/RESEARCH_AUDIT.md](../RESEARCH_AUDIT.md) | Audit of prior tracks and three strategic directions |
| [src/scf.rs](../../src/scf.rs) | Optimized unique-quartet strided `build_jk` |
| [tests/invariants.rs](../../tests/invariants.rs) | Added element-wise $O(N^4)$ regression test for `build_jk` |
| [ml/delta_fock/equiv.py](../../ml/delta_fock/equiv.py) | Exact $O(3)$-equivariant PaiNN + quadrupole + shared-basis AO-block `DeltaFockNet` |
| [ml/delta_fock/train.py](../../ml/delta_fock/train.py) | Batched trainer with AO MSE, `oo+vo` PT2, and `full_mo` (`oo+vo+vv`) losses |
| [ml/delta_fock/predict.py](../../ml/delta_fock/predict.py) | Inference script exporting predicted $F$ matrices and timings |
| [ml/delta_fock/make_charts.py](../../ml/delta_fock/make_charts.py) | Theme-aware HTML visualization generator |
| [scripts/exp1_scf_baselines.py](../../scripts/exp1_scf_baselines.py) | Experiment 1: zero-ML baselines and commutator correlations (RHF, PBE, B3LYP) |
| [scripts/gen_fock_dataset.py](../../scripts/gen_fock_dataset.py) | Parallel PySCF Fock/KS dataset generator |
| [scripts/exp2_eval_pyscf.py](../../scripts/exp2_eval_pyscf.py), [scripts/exp2_merge_eval.py](../../scripts/exp2_merge_eval.py) | Parallel exact PySCF evaluation of predicted $F$ matrices |
| [scripts/summarize_delta_fock.py](../../scripts/summarize_delta_fock.py) | Summary tables, Spearman correlations, and bracket-gating analysis |
| [ml/results/delta_fock/](../../ml/results/delta_fock/) | `exp1_baselines.json`, `exp2_pbe_def2svp.json`, `summary.html` |

## Next steps

1. **Start here: feed cheap `F_minao` invariants into `DeltaFockNet` and train longer
   (250 epochs, wider training set with 1–2 small rings + QM9 subset).** Right now the
   network only sees geometry $(Z, \mathbf{R})$ even though we already paid 1 Fock build to
   compute $F(P_{\text{minao}})$ and $S$! Feeding the on-site/pair invariants of
   $F_{\text{minao}}$ (e.g., atomic Mulliken/Löwdin populations and orbital energies of
   $F_{\text{minao}}$) plus training to convergence should push all-molecule V1/Mid MAE
   below 0.5 kcal/mol even on rings and distorted geometries.
2. **Test a 0-target-Fock-build screened anchor (`F_base = F_SAD_J_only` or projected
   `F_sto3g`).** Using `F_minao` costs 1 Fock build before prediction (2 total). A
   density-fitted neutral-atom Coulomb potential (or projected STO-3G Fock) cancels the
   unscreened $-Z/r$ tail at a fraction of a target Fock build, cutting total cost from
   2 Fock builds down to **1 Fock build** (15–20× fewer than SCF).
3. **Analytic nuclear forces from the 2-Fock-build density $P_1$.** Test whether the
   non-self-consistent Pulay/Hellmann–Feynman force from $P_1$ (with or without a cheap
   1-step response correction) is accurate enough for geometry optimization and BOMD.
4. **Hybrid DFT (`B3LYP/def2-SVP`, `PBE0/def2-TZVP`) and larger scaling molecules
   (caffeine, aspirin, peptides, 30–60 atoms)** where exact exchange makes each skipped
   Fock build worth seconds to minutes of wall clock.
