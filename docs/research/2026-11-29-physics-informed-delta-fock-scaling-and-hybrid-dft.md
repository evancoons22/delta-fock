---
title: Physics-informed delta-Hamiltonian features, 1-Fock-build screened anchors, and hybrid-DFT scaling
date: 2026-11-29
updated: 2026-11-29
status: concluded
tags: [scf, ml, delta-learning, performance, validation]
branch: electron-configuration-acceleration
follows: [docs/research/2026-11-29-delta-hamiltonian-and-harris-scf-acceleration.md]
superseded_by:
code: [ml/delta_fock/equiv.py, ml/delta_fock/train.py, ml/delta_fock/predict.py, scripts/prep_extra_molecules.py, scripts/gen_fock_dataset.py, scripts/add_dfjxc0_anchor.py, scripts/exp2_eval_pyscf.py, scripts/exp2_merge_eval.py, scripts/exp3_wallclock_large.py, scripts/summarize_delta_fock.py]
results: [ml/results/delta_fock/exp2_pbe_def2svp.json, ml/results/delta_fock/exp2_pbe_rings_def2svp.json, ml/results/delta_fock/exp3_b3lyp_def2svp.json, ml/results/delta_fock/exp3_wallclock_large_b3lyp.json]
---

# Physics-informed delta-Hamiltonian features, 1-Fock-build screened anchors, and hybrid-DFT scaling

## Summary

- **Step 1 (Exact $O(3)$ physics features + 3 small training rings):** Extending `DeltaFockNet` with exact $O(3)$-invariant/equivariant features of $(F_{\text{base}}, S)$ (verified to $4.69 \times 10^{-16}$ relative equivariance error) and adding 3 small 5-membered rings (`furan`, `pyrrole`, `cyclopentadiene`) to training cuts unseen 6-membered aromatic V1 error by **>4× at equilibrium** on `PBE/def2-SVP` (`benzene`: 16.5 → **3.67 kcal/mol**, `pyridine`: 17.4 → **4.21 kcal/mol**) and transfers cleanly with zero intruders to 20–24 atom unseen drug/peptide molecules (`paracetamol` Mid = **0.72 kcal/mol**, `alanine_dipeptide` **4.47**, `caffeine` **6.55**, `aspirin` **12.46**; 4-large mean Mid = **6.05 kcal/mol** vs 24.57 `sto3g_proj` and 162.55 `minao`).
- **Step 2 (2 target Fock builds → 1 target Fock build via screened `DF-JXC0` anchor):** Pure density-fitted Coulomb screening $F_{\text{DF-J0}} = H_{\text{core}} + J_{\text{DF}}(P_{\text{minao}})$ **failed** (`base_pt2 = 729.7 kcal/mol` on PBE, `1596.5 kcal/mol` on B3LYP caffeine; ML `V1 MAE = 1583 kcal/mol` with intruders) because omitting the entire local XC potential $V_{\text{xc}}[P_{\text{minao}}]$ leaves a huge $-0.5\text{ to }-2.0\text{ Eh}$ on-site residual. Adding only a coarse level-0 local PBE XC grid — $F_{\text{DF-JXC0}} = H_{\text{core}} + J_{\text{DF}}(P_{\text{minao}}) + V_{\text{xc}}^{\text{PBE}}(P_{\text{minao}};\ \text{grids.level}=0)$ (zero exact 4-center ERIs, zero exact HF exchange $K$, **6.45× faster** than 1 exact B3LYP Fock build on caffeine) — completely fixes the failure (`base_pt2`: 1596.5 → **69.5 kcal/mol**, lower than exact B3LYP `minao`'s 83.8 kcal/mol) and reaches **`0.0050 Eh` unseen Fock RMSE** (2.4× lower than `minao`'s `0.0121 Eh`) at **1 exact target B3LYP Fock build total**.
- **Step 3 (Hybrid DFT `B3LYP/def2-SVP`, 20–24 atom scaling, and cold-start wall clock):** Trained solely on $\le 11$-atom organics, both models transfer to 20–24 atom unseen drug/peptide molecules (`paracetamol`, `aspirin`, `alanine_dipeptide`, `caffeine`; 199–246 AOs) with **100% bracket containment** ($E_H \le E_{\text{SCF}} \le E_{\text{var}}$):
  - `delta_b3lyp_rings_minao` (2 B3LYP Fock builds vs 22.0 SCF cycles): **4.29 kcal/mol** large-molecule Mid MAE (`caffeine = 1.48`, `aspirin = 4.26`, `paracetamol = 4.77`, `alanine_dipeptide = 6.66`) and **7.58×** cold-start wall-clock speedup (`387.3 s → 51.1 s`).
  - `delta_b3lyp_rings_dfjxc0` (**1 B3LYP Fock build** vs 22.0 SCF cycles): **5.27 kcal/mol** large-molecule Mid MAE (`aspirin = 2.03`, `caffeine = 2.99`, `paracetamol = 7.36`, `alanine_dipeptide = 8.70`) and **10.86×** total cold-start wall-clock speedup (`387.3 s → 35.7 s`, reaching **13.49× on caffeine: `163.57 s → 12.13 s`**), vs `11.25 kcal/mol` and `3.77×` for `sto3g_proj`.
  - Self-verifying bracket-width gating (`W = E_var1 - E_H1 > 100 kcal`, 6/36 fallbacks, zero ensembles) on `delta_b3lyp_rings_dfjxc0` yields **2.24 kcal/mol** Mid MAE (max 8.70) across all 36 unseen geometries at **3.91× fewer exact B3LYP Fock builds** (`4.36` vs `17.1`).

## Question

Following [2026-11-29-delta-hamiltonian-and-harris-scf-acceleration.md](2026-11-29-delta-hamiltonian-and-harris-scf-acceleration.md), three concrete bottlenecks remained:

1. **Input features & ring coverage:** `DeltaFockNet` saw only $(Z, \mathbf{R})$, ignoring $(F_{\text{base}}, S)$ which already encode long-range electrostatics and orbital overlap; training had zero rings and ran for only 100 epochs. Does feeding exact $O(3)$-invariant/equivariant features of $(F_{\text{base}}, S)$ plus 3 small 5-membered training rings (`furan`, `pyrrole`, `cyclopentadiene`) improve transfer to unseen 6-membered heterocycles (`benzene`, `pyridine`, `uracil`) and distorted geometries?
2. **2 target Fock builds → 1 target Fock build:** Forming $F_{\text{minao}} = F(P_{\text{minao}})$ costs one full target Fock build (including exact 4-center ERIs, exact exchange $K$, and fine DFT grids), so variational + Harris evaluation costs 2 target Fock builds. Can a cheap 0-target-Fock-build screened anchor cut the verified pipeline to **1 exact target Fock build total** without losing accuracy or causing intruder states?
3. **Hybrid DFT (`B3LYP/def2-SVP`) & 20–24 atom cold-start wall clock:** Does the approach transfer from $\le 11$-atom training molecules to 20–24 atom unseen drug and peptide molecules (`paracetamol`, `aspirin`, `alanine_dipeptide`, `caffeine`; 199–246 AOs) in hybrid DFT with exact exchange, and what is the honest cold-start wall-clock speedup (including integral/grid setup, anchor construction, neural inference, diagonalization, and exact Fock build)?

## Setup

- **Physics-informed $O(3)$-equivariant `DeltaFockNet`** ([ml/delta_fock/equiv.py](../../ml/delta_fock/equiv.py), 273,004 params, `--use-phys-in`):
  - **Node invariants (18 dims):** per-shell isotropic traces, Frobenius norms, and traceless anisotropies of on-site $F_{\text{base},AA}$ and $S_{AA}$ (constructed strictly by subtracting block-isotropic shell traces `iso_part`, never element-wise diagonal masking).
  - **Node equivariants:** 2 $O(3)$-equivariant dipole vectors from on-site $(s, p)$ blocks and 2 $O(3)$-equivariant traceless quadrupoles from on-site $(p, p)$ blocks of $F_{\text{base},AA}$.
  - **Edge invariants (10 dims):** $\|S_{AB}\|_F$, $\|F_{\text{base},AB}\|_F$, $\mathrm{Tr}(S_{AB}^\top F_{\text{base},AB})$, and $(s,p,d)$ angular-momentum sector Frobenius norms.
  - **Equivariance verification:** random 3D rotation + reflection ($Q \in O(3)$) test gave **$4.69 \times 10^{-16}$** relative max error across all AO blocks.
- **Molecules** ([scripts/prep_extra_molecules.py](../../scripts/prep_extra_molecules.py), [data/molecules/extra_rings_and_large.json](../../data/molecules/extra_rings_and_large.json)):
  - All 7 new molecules relaxed with GFN2-xTB (`|g| < 5e-4`, closed-shell singlets, `min_d > 0.96 Å`).
  - **Training (24 small organics, $\le 11$ atoms):** the 21 acyclic molecules from the prior study + 3 small 5-membered rings (`furan` 9 at, `pyrrole` 10 at, `cyclopentadiene` 11 at), 16 geometries each (1 eq + 15 thermal distortions, 2 held out per molecule for val; 336 train / 48 val).
  - **Medium unseen test (8 molecules, 9–12 atoms):** `dimethyl_ether`, `acetic_acid`, `acetamide`, `acetone`, `glycine`, `benzene`, `pyridine`, `uracil` (6 geoms each in PBE = 48; 4 geoms each in B3LYP = 32).
  - **Large unseen test (4 equilibrium drug/peptide molecules, 20–24 atoms, 199–246 AOs):** `paracetamol` (20 at, 199 AO), `aspirin` (21 at, 222 AO), `alanine_dipeptide` (22 at, 200 AO), `caffeine` (24 at, 246 AO).
- **Training hyperparameters:** `--loss full_mo --w-vo 2.0 --w-oo 0.5 --w-vv 1.0 --cutoff 6.5 --use-ln --use-phys-in --wd 5e-4 --epochs 160` (180 for Step 1A ablation).
- **Screened anchors compared:**
  - `minao`: $H_{\text{core}} + V_{\text{eff}}^{\text{target}}(P_{\text{minao}})$ (1 target Fock build for anchor → **2 target Fock builds total**).
  - `df_j0`: $H_{\text{core}} + J_{\text{DF}}(P_{\text{minao}})$ (no XC grid, no exact $K$ → **1 target Fock build total**).
  - `df_jxc0`: $H_{\text{core}} + J_{\text{DF}}(P_{\text{minao}}) + V_{\text{xc}}^{\text{PBE}}(P_{\text{minao}};\ \text{grids.level}=0)$ (no exact 4-center ERIs, no exact HF exchange $K$, tiny level-0 grid → **1 target Fock build total**).
- **Cold-start wall-clock benchmark** ([scripts/exp3_wallclock_large.py](../../scripts/exp3_wallclock_large.py)): sequential execution with `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4` and a **fresh `gto.Mole` and fresh `dft.RKS` per method** (no pre-cached integrals or grids), summing exact cold-start anchor build + PyTorch CPU inference + diagonalization + 1 exact B3LYP Fock build + Harris–Foulkes evaluation.

## Results

### Step 1A: Pure ablation of physics-informed inputs + 180 epochs (ringless 21-mol `PBE/def2-SVP`, 48 unseen geoms)

Source: [ml/results/delta_fock/exp2_pbe_def2svp.json](../../ml/results/delta_fock/exp2_pbe_def2svp.json).

| Model | All-48 V1 MAE | All-48 V1 max | All-48 Mid MAE | Benzene V1 (6g / eq) | Pyridine V1 (6g / eq) | Eq-7 Mid (excl. uracil) | Dip1 (a.u.) | Warm cyc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `delta_minao_fullmo` (geom-only, 100 ep) | 17.61 | 81.29 | 8.84 | 18.57 / 16.51 | 10.18 / 17.44 | **1.13** | 0.466 | 17.7/18.1 |
| `delta_minao_physin_e180` (phys-in, 180 ep) | **16.91** | **68.37** | 8.84 | **13.48 / 4.65** | **8.55 / 4.95** | 1.55 | **0.444** | **17.0/18.1** |

- Even with **zero rings in training**, feeding exact $O(3)$ features of $(F_{\text{base}}, S)$ cuts unseen equilibrium aromatic V1 error by **3.5×** (`benzene`: 16.51 → 4.65; `pyridine`: 17.44 → 4.95) and lowers worst-case V1 across all 48 geometries by 16% (81.29 → 68.37 kcal/mol).
- However, on only 21 small acyclic training molecules, extra input channels + 180 epochs slightly overfit acyclic equilibrium points (`eq-7` Mid: 1.13 → 1.55 kcal/mol), while uracil still accounts for ~65% of total midpoint error without any ring training data.

### Step 1B & Step 2A: Adding 3 small rings + testing pure `DF-J0` on `PBE/def2-SVP` (52 unseen geoms: 48 medium + 4 large)

Source: [ml/results/delta_fock/exp2_pbe_rings_def2svp.json](../../ml/results/delta_fock/exp2_pbe_rings_def2svp.json).

| Method | Fock# | All-52 V1 MAE | Med-48 V1 / Mid | Large-4 V1 / Mid | Eq-8 V1 / Mid | Eq-7 V1 / Mid | Brk% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_minao` | 2 | 118.56 | 110.47 / 102.21 | 215.66 / 162.55 | 100.37 / 74.17 | 83.58 / 49.82 | 100% |
| `baseline_sto3g` | 2 | 29.40 | 27.52 / 12.47 | 51.84 / 24.57 | 24.95 / 9.94 | 21.78 / 7.63 | 100% |
| `delta_pbe_rings_minao` | 2 | **16.27** | **15.03** / 12.90 | **31.11 / 6.05** | **11.51 / 5.34** | **7.73 / 1.60** | 100% |
| `delta_pbe_rings_dfj0` (no XC) | 1 | 1583.03 | 1108.37 / 325.27 | 7278.83 / 2505.50 | 1231.81 / 397.80 | 798.28 / 260.78 | 100% |

Per-molecule equilibrium & 6-geom highlights for `delta_pbe_rings_minao` (kcal/mol):
- **Aromatics (now with 3 small 5-membered training rings):** `benzene` eq V1 = **3.67** (H1 = **0.68**, 6g Mid = **1.37**); `pyridine` eq V1 = **4.21** (H1 = **2.65**, 6g Mid = **0.88**); `uracil` eq V1 = **37.97** (down from 47.69 ringless).
- **Large 20–24 atom unseen molecules (PBE/def2-SVP, 2 Fock builds vs 22–27 SCF cycles):**
  - `paracetamol` (20 at, 199 AO, 22 cyc): V1 = 23.88, H1 = 22.44, **Mid = 0.72** (vs 14.76 `sto3g_proj`, 106.74 `minao`).
  - `alanine_dipeptide` (22 at, 200 AO, 22 cyc): V1 = 15.57, H1 = 6.63, **Mid = 4.47** (vs 28.29 `sto3g_proj`, 169.27 `minao`).
  - `caffeine` (24 at, 246 AO, 27 cyc): V1 = 41.85, H1 = 54.95, **Mid = 6.55** (vs 31.82 `sto3g_proj`, 226.91 `minao`).
  - `aspirin` (21 at, 222 AO, 24 cyc): V1 = 43.13, H1 = 68.05, **Mid = 12.46** (vs 23.42 `sto3g_proj`, 147.29 `minao`).
- **Bracket-width gating on `delta_pbe_rings_minao` (all 52 unseen geoms):** `W > 100 kcal` catches 9/52 hard geometries (including uracil and one distorted acetamide with -239.9 kcal/mol H1 overshoot), dropping Mid MAE from 12.37 → **1.56 kcal/mol (max 7.02)** at **2.99× fewer Fock builds** (`6.23` vs `18.6`). At `W > 30 kcal` (19/52 fallbacks), Mid MAE = **0.73 kcal/mol (max 4.47)** at **1.94× fewer builds**.

### Step 2B: Anchor diagnostic on `caffeine` (`B3LYP/def2-SVP`, 246 AOs) — why `DF-JXC0` fixes `DF-J0`

Measured via single-point PySCF diagnostic (`OMP_NUM_THREADS=4`, Reproduce below):

| Anchor | Exact 4c-ERIs / $K$? | Wall time | AO RMSE vs $F_{\text{SCF}}$ | Base $\Delta E_{\text{PT2}}$ |
|---|---|---:|---:|---:|
| `df_j0` ($H_{\text{core}} + J_{\text{DF}}(P_{\text{minao}})$) | No | 2.04 s | 0.0676 Eh | 1596.52 kcal/mol |
| **`df_jxc0` (`df_j0` + $V_{\text{xc}}^{\text{PBE}}(\text{level}=0)$)** | **No** | **2.45 s** (+0.41 s) | **0.0086 Eh** | **69.53 kcal/mol** |
| `minao` (1 exact B3LYP Fock build) | Yes | 15.80 s | 0.0085 Eh | 83.77 kcal/mol |

- Adding coarse level-0 local PBE XC (`+0.41 s`) reduces anchor RMSE **8×** and base PT2 **23×**, making `df_jxc0` **6.45× faster** than 1 exact B3LYP Fock build while giving a **smaller base PT2 error** than exact B3LYP `minao` (because local $V_{\text{xc}}^{\text{PBE}}[P_{\text{minao}}]$ depends only on $\rho(\mathbf{r})$ and avoids the broken off-diagonal bond-order exchange $0.20 K[P_{\text{minao}}]$ on block-diagonal atomic densities).

### Step 3A: Hybrid DFT (`B3LYP/def2-SVP`) accuracy on 36 unseen geometries (32 medium + 4 large)

Source: [ml/results/delta_fock/exp3_b3lyp_def2svp.json](../../ml/results/delta_fock/exp3_b3lyp_def2svp.json).

| Method | B3LYP Fock# | All-36 V1 / H1 / Mid | Med-32 V1 / Mid | Large-4 V1 / H1 / Mid | Eq-7 Mid (excl. uracil) | Brk% | $\rho(\text{PT2}, V_1)$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_gwh` | 1 | 6477.1 / 8502.4 / 1977.8 | 3558.0 / 699.9 | 29830 / 54231 / 12201 | — | 100% | 0.9786 |
| `baseline_minao` | 2 | 108.8 / 227.3 / 59.40 | 98.03 / 55.25 | 194.8 / 380.0 / 92.59 | 27.65 | 100% | 0.9964 |
| `baseline_sto3g` | 2 | 21.63 / 33.20 / 5.93 | 19.48 / 5.27 | 38.84 / 61.34 / 11.25 | 3.41 | 100% | 0.9928 |
| **`delta_b3lyp_rings_minao`** | **2** | **17.73 / 22.62 / 5.44** | **15.60 / 5.58** | **34.83 / 31.98 / 4.29** | **1.44** | **100%** | 0.9781 |
| **`delta_b3lyp_rings_dfjxc0`** | **1** | **22.44 / 28.02 / 6.95** | **18.93 / 7.16** | **50.58 / 42.07 / 5.27** | **1.93** | **100%** | 0.9673 |

Per-molecule equilibrium Midpoint error (`|0.5*(E_var1 + E_H1) - E_SCF|`, kcal/mol) in `B3LYP/def2-SVP`:

| Molecule | Atoms / AOs | SCF cyc | `minao` | `sto3g_proj` | `delta_minao` (2 Fock) | `delta_dfjxc0` (1 Fock) |
|---|---:|---:|---:|---:|---:|---:|
| `dimethyl_ether` | 9 / 72 | 11 | 7.94 | 3.28 | **0.32** | **0.27** |
| `acetic_acid` | 8 / 76 | 15 | 41.07 | 5.20 | **0.26** | **0.59** |
| `acetamide` | 9 / 81 | 15 | 53.54 | 5.55 | **1.29** | **0.82** |
| `acetone` | 10 / 86 | 13 | 46.56 | 3.25 | **2.43** | **3.08** |
| `glycine` | 10 / 95 | 17 | 43.57 | 5.84 | **1.75** | **2.46** |
| `benzene` | 12 / 114 | 9 | 0.60 | 0.30 | 2.27 (H1=0.32) | 3.25 (H1=0.34) |
| `pyridine` | 11 / 109 | 16 | 0.28 | 0.45 | 1.77 | 3.05 |
| `uracil` | 12 / 132 | 21 | 139.89 | 12.82 | 18.13 | 23.93 |
| **`paracetamol`** | **20 / 199** | **20** | 56.72 | 6.51 | **4.77** | **7.36** |
| **`aspirin`** | **21 / 222** | **23** | 85.60 | 10.31 | **4.26** | **2.03** |
| **`alanine_dipeptide`** | **22 / 200** | **20** | 92.26 | 12.87 | **6.66** | **8.70** |
| **`caffeine`** | **24 / 246** | **25** | 135.80 | 15.28 | **1.48** | **2.99** |

**Self-verifying bracket-width gating on `B3LYP/def2-SVP` (36 unseen geoms, fallback to warm SCF when $W = E_{\text{var1}} - E_{H1} > \tau$):**

| Model | Threshold $\tau$ | Fallbacks | V1 MAE (max) | Mid MAE (max) | Avg B3LYP Fock# (vs 17.1) |
|---|---|---:|---:|---:|---:|
| `delta_b3lyp_rings_dfjxc0` (1 Fock) | none | 0 / 36 | 22.44 (83.52) | 6.95 (92.68) | **1.00 (17.06× fewer)** |
| `delta_b3lyp_rings_dfjxc0` (1 Fock) | **100 kcal** | 6 / 36 | 11.44 (34.65) | **2.24 (8.70)** | **4.36 (3.91× fewer)** |
| `delta_b3lyp_rings_dfjxc0` (1 Fock) | **40 kcal** | 12 / 36 | 6.90 (15.49) | **1.47 (4.45)** | **7.00 (2.44× fewer)** |
| `delta_b3lyp_rings_minao` (2 Fock) | none | 0 / 36 | 17.73 (64.28) | 5.44 (76.03) | 2.00 (8.53× fewer) |
| `delta_b3lyp_rings_minao` (2 Fock) | **100 kcal** | 5 / 36 | 10.60 (41.21) | **1.81 (6.66)** | **4.81 (3.55× fewer)** |
| `delta_b3lyp_rings_minao` (2 Fock) | **20 kcal** | 15 / 36 | 4.72 (13.14) | **1.05 (3.26)** | 9.19 (1.85× fewer) |

### Step 3B: Cold-start wall-clock speedup on 4 unseen 20–24 atom drug/peptide molecules (`B3LYP/def2-SVP`, `OMP_NUM_THREADS=4`)

Source: [ml/results/delta_fock/exp3_wallclock_large_b3lyp.json](../../ml/results/delta_fock/exp3_wallclock_large_b3lyp.json). Every method builds a fresh `gto.Mole` and `dft.RKS` with no cached integrals or grids.

| Molecule (atoms / AOs / cyc) | Full SCF | `sto3g_proj` (speedup) | `delta_minao` 2 Fock (speedup) | `delta_dfjxc0` 1 Fock (speedup) | `dfjxc0` breakdown (anchor / infer / 1 Fock) |
|---|---:|---:|---:|---:|---:|
| `paracetamol` (20 / 199 / 20)* | 30.58 s | 20.56 s (1.49×) | 9.96 s (3.07×) | **7.33 s (4.17×)** | 1.01 s / 0.52 s / 5.80 s |
| `alanine_dipeptide` (22 / 200 / 20) | 78.78 s | 19.42 s (4.06×) | 7.41 s (10.63×) | **7.12 s (11.06×)** | 0.98 s / 0.60 s / 5.54 s |
| `aspirin` (21 / 222 / 23) | 114.40 s | 26.10 s (4.38×) | 13.50 s (8.48×) | **9.07 s (12.62×)** | 1.31 s / 0.58 s / 7.17 s |
| `caffeine` (24 / 246 / 25) | 163.57 s | 36.60 s (4.47×) | 20.22 s (8.09×) | **12.13 s (13.49×)** | 1.53 s / 0.75 s / 9.84 s |
| **Total (4 large molecules)** | **387.33 s** | **102.68 s (3.77×)** | **51.09 s (7.58×)** | **35.65 s (10.86×)** | — |

*\*`paracetamol` (`nao = 199`) sits just below PySCF's incore-to-direct ERI crossover (`nao >= 200`), so its reference SCF caches 4-center ERIs in RAM (`30.58 s` vs `78.8–163.6 s` in direct SCF for 200–246 AOs).*

## What did not work

- **Pure `DF-J0` anchor ($H_{\text{core}} + J_{\text{DF}}(P_{\text{minao}})$, omitting $V_{\text{xc}}$):** Despite canceling the long-range $-Z/r$ nuclear tail, omitting local exchange-correlation leaves a massive on-site error (`729.7 kcal/mol` base PT2 on PBE, `1596.5 kcal/mol` on B3LYP caffeine). After 160 epochs, `delta_pbe_rings_dfj0` still suffered `108.5 kcal/mol` unseen PT2 and catastrophic intruder states on unseen carbonyls and large molecules (`V1 MAE = 1583 kcal/mol`; `10,653 kcal/mol` on caffeine). Adding coarse level-0 local PBE XC (`DF-JXC0`, `+0.41 s`) completely resolved this failure.
- **Physics-informed inputs + longer training alone without ring coverage (Step 1A):** On the ringless 21-molecule split, adding $(F_{\text{base}}, S)$ features + 180 epochs improved unseen aromatics 3.5× (`benzene` V1: 16.5 → 4.65) and lowered worst-case V1 by 16%, but slightly regressed equilibrium acyclic Mid MAE (`1.13 → 1.55 kcal/mol`) due to mild overfitting on only 21 small molecules. Adding 3 small rings (`furan`, `pyrrole`, `cyclopentadiene`) was required to get clean simultaneous gains across aromatics and large molecules.
- **Unconverged-density distortion outlier on `acetamide` (PBE):** One heavily distorted `acetamide` test geometry produced a large negative Harris overshoot (`-239.9 kcal/mol` midpoint error) in `delta_pbe_rings_minao`; however, its bracket width $W$ immediately exceeded 100 kcal/mol and was caught cleanly by the zero-ensemble bracket gate (`Mid MAE` dropped from `12.37 → 1.56 kcal/mol`).

## Caveats

- **Total energies vs relative/chemical accuracy:** The midpoint errors reported (`1.4–5.3 kcal/mol` on 8–24 atom unseen molecules) are *absolute total-energy* errors on molecules up to 2.2× larger than the largest training molecule (`<= 11` atoms, only 24 training species). Relative conformational/isomer energies and larger training sets (e.g. 100–300 diverse small organics including 6-membered heterocycles and dicarbonyls like pyrimidinone) remain to be benchmarked.
- **`uracil` and `caffeine` bracket widths:** Because `uracil` (fused/conjugated pyrimidinedione) and `caffeine` (purinedione) have conjugated dicarbonyl rings not present in the 24-molecule training set, their un-gated bracket widths ($W = 113\text{–}161$ kcal/mol on caffeine) trigger fallback under a strict $\tau = 100$ kcal/mol gate even though their midpoint errors are already `1.48–2.99 kcal/mol`. Adding 1–2 small lactam/imide/urea motifs (e.g. urea, 2-pyridone) to training should shrink $W$ below 40 kcal/mol on nucleobases and purines.
- **Warm-start DIIS on fallback:** As in the prior study, warm-starting standard DIIS from `P1` saves only ~1 SCF cycle (`16.0–16.2` vs `17.1` in B3LYP), so when the bracket gate triggers fallback, full SCF cost is still paid; pairing fallback with a second-order Newton/TRAH solver (which converges quadratically from `P1` in 2–4 macro-iterations when $\|X^\top(FPS-SPF)X\|_F$ is small) is the cleanest path to accelerate the fallback branch too.
- **CPU PyTorch inference:** Unoptimized single-molecule PyTorch CPU inference takes `0.52–0.75 s` on 20–24 atom molecules (~6% of `DF-JXC0` total time on caffeine); compiling/exporting the small 273k-param model to Rust (`delta-fock`) or `torch.compile`/ONNX would reduce inference below `50 ms`.

## Reproduce

```sh
# 1. Relax the 3 small training rings + 4 large test molecules (GFN2-xTB)
uv run --isolated --python 3.12 --with tblite==0.8.0 --with scipy python scripts/prep_extra_molecules.py

# 2. Step 1A ablation on original 21-mol PBE dataset
cd ml && uv run python -m delta_fock.train \
  --data ../data/ml/delta_fock_pbe_def2svp.npz --base minao --loss full_mo \
  --w-vo 2.0 --w-oo 0.5 --w-vv 1.0 --cutoff 6.5 --use-ln --use-phys-in --wd 5e-4 \
  --epochs 180 --threads 2 --out runs/delta_fock_pbe_minao_physin_e180.pt
uv run python -m delta_fock.predict --ckpt runs/delta_fock_pbe_minao_physin_e180.pt \
  --data ../data/ml/delta_fock_pbe_def2svp.npz --out runs/pred_pbe_minao_physin_e180.npz
cd ..
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --isolated --python 3.12 --with pyscf==2.11.0 \
  python scripts/exp2_merge_eval.py --data data/ml/delta_fock_pbe_def2svp.npz \
  --json ml/results/delta_fock/exp2_pbe_def2svp.json \
  --preds ml/runs/pred_pbe_minao_physin_e180.npz --labels delta_minao_physin_e180 --workers 4

# 3. Generate expanded PBE and B3LYP datasets (24 train incl. 3 rings + 8 med test + 4 large test)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --isolated --python 3.12 --with pyscf==2.11.0 \
  python scripts/gen_fock_dataset.py --method pbe --basis def2-svp \
  --train-per-mol 15 --test-per-mol 5 --include-rings --include-large --workers 4 \
  --out data/ml/delta_fock_pbe_rings_def2svp.npz

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --isolated --python 3.12 --with pyscf==2.11.0 \
  python scripts/gen_fock_dataset.py --method b3lyp --basis def2-svp \
  --train-per-mol 15 --test-per-mol 3 --include-rings --include-large --workers 4 \
  --out data/ml/delta_fock_b3lyp_rings_def2svp.npz

# 4. Augment B3LYP dataset with DF-JXC0 screened anchor (no SCF rerun, ~25s)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --isolated --python 3.12 --with pyscf==2.11.0 \
  python scripts/add_dfjxc0_anchor.py --data data/ml/delta_fock_b3lyp_rings_def2svp.npz --workers 4

# 5. Train & evaluate PBE rings (minao vs df_j0) and B3LYP rings (minao vs df_jxc0)
cd ml
for cfg in \
  "../data/ml/delta_fock_pbe_rings_def2svp.npz minao pbe_rings_minao" \
  "../data/ml/delta_fock_pbe_rings_def2svp.npz df_j0 pbe_rings_dfj0" \
  "../data/ml/delta_fock_b3lyp_rings_def2svp.npz minao b3lyp_rings_minao" \
  "../data/ml/delta_fock_b3lyp_rings_def2svp.npz df_jxc0 b3lyp_rings_dfjxc0"; do
  set -- $cfg
  uv run python -m delta_fock.train --data "$1" --base "$2" --loss full_mo \
    --w-vo 2.0 --w-oo 0.5 --w-vv 1.0 --cutoff 6.5 --use-ln --use-phys-in --wd 5e-4 \
    --epochs 160 --threads 2 --out "runs/delta_fock_${3}.pt"
  uv run python -m delta_fock.predict --ckpt "runs/delta_fock_${3}.pt" \
    --data "$1" --out "runs/pred_${3}.npz"
done
cd ..

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --isolated --python 3.12 --with pyscf==2.11.0 \
  python scripts/exp2_eval_pyscf.py --data data/ml/delta_fock_pbe_rings_def2svp.npz \
  --preds ml/runs/pred_pbe_rings_minao.npz ml/runs/pred_pbe_rings_dfj0.npz \
  --labels delta_pbe_rings_minao delta_pbe_rings_dfj0 --workers 4 \
  --out ml/results/delta_fock/exp2_pbe_rings_def2svp.json

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --isolated --python 3.12 --with pyscf==2.11.0 \
  python scripts/exp2_eval_pyscf.py --data data/ml/delta_fock_b3lyp_rings_def2svp.npz \
  --preds ml/runs/pred_b3lyp_rings_minao.npz ml/runs/pred_b3lyp_rings_dfjxc0.npz \
  --labels delta_b3lyp_rings_minao delta_b3lyp_rings_dfjxc0 --workers 4 \
  --out ml/results/delta_fock/exp3_b3lyp_def2svp.json

# 6. Cold-start wall-clock benchmark on the 4 large unseen B3LYP molecules
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 uv run --isolated --python 3.12 --with pyscf==2.11.0 \
  python scripts/exp3_wallclock_large.py --data data/ml/delta_fock_b3lyp_rings_def2svp.npz \
  --pred-dfjxc0 ml/runs/pred_b3lyp_rings_dfjxc0.npz --pred-minao ml/runs/pred_b3lyp_rings_minao.npz \
  --out ml/results/delta_fock/exp3_wallclock_large_b3lyp.json

# 7. Print all summary tables
uv run --isolated --python 3.12 --with scipy --with numpy python scripts/summarize_delta_fock.py
```

## Files

| Path | What |
|---|---|
| [ml/delta_fock/equiv.py](../../ml/delta_fock/equiv.py) | Upgraded `DeltaFockNet` with exact $O(3)$ $(F_{\text{base}}, S)$ physics features (`use_phys_in=True`) |
| [ml/delta_fock/train.py](../../ml/delta_fock/train.py) | Training script supporting `minao`, `df_j0`, `df_jxc0`, `gwh`, `direct` and `--use-phys-in` |
| [ml/delta_fock/predict.py](../../ml/delta_fock/predict.py) | Inference script supporting `df_jxc0` and `use_phys_in` checkpoints |
| [scripts/prep_extra_molecules.py](../../scripts/prep_extra_molecules.py) | GFN2-xTB relaxation generator for the 3 training rings + 4 large drug/peptide test molecules |
| [data/molecules/extra_rings_and_large.json](../../data/molecules/extra_rings_and_large.json) | Relaxed geometries for `furan`, `pyrrole`, `cyclopentadiene`, `paracetamol`, `aspirin`, `alanine_dipeptide`, `caffeine` |
| [scripts/gen_fock_dataset.py](../../scripts/gen_fock_dataset.py) | Dataset generator with `--include-rings`, `--include-large`, and `f_dfj0` |
| [scripts/add_dfjxc0_anchor.py](../../scripts/add_dfjxc0_anchor.py) | Fast augmentation script adding `f_dfjxc0 = H_core + J_DF(P_minao) + V_xc^PBE(level=0)` |
| [scripts/exp3_wallclock_large.py](../../scripts/exp3_wallclock_large.py) | Cold-start single-molecule wall-clock benchmark on the 4 large unseen B3LYP molecules |
| [ml/results/delta_fock/exp2_pbe_def2svp.json](../../ml/results/delta_fock/exp2_pbe_def2svp.json) | Includes Step 1A ablation (`delta_minao_physin_e180` vs `delta_minao_fullmo`) |
| [ml/results/delta_fock/exp2_pbe_rings_def2svp.json](../../ml/results/delta_fock/exp2_pbe_rings_def2svp.json) | Step 1B & Step 2A results on 52 unseen `PBE/def2-SVP` geometries (48 med + 4 large) |
| [ml/results/delta_fock/exp3_b3lyp_def2svp.json](../../ml/results/delta_fock/exp3_b3lyp_def2svp.json) | Step 2B & Step 3A results on 36 unseen `B3LYP/def2-SVP` geometries (32 med + 4 large) |
| [ml/results/delta_fock/exp3_wallclock_large_b3lyp.json](../../ml/results/delta_fock/exp3_wallclock_large_b3lyp.json) | Step 3B cold-start wall-clock benchmark on `paracetamol`, `aspirin`, `alanine_dipeptide`, `caffeine` |
| [ml/results/delta_fock/summary_followup.html](../../ml/results/delta_fock/summary_followup.html) | Visual summary of large-molecule speedups, anchor ablation, and bracket-gating Pareto curve |

## Next steps

1. **Test relative conformational & reaction energies + expand training motifs:** Add 10–20 small conjugated carbonyl/amide/lactam motifs (e.g., urea, N-methylformamide, 2-pyridone, malonaldehyde) and evaluate *relative* conformational energy errors on `alanine_dipeptide` ($\phi/\psi$ Ramachandran surface) and `aspirin` conformers, where absolute baseline offsets cancel further.
2. **Second-order fallback (`TRAH` / Newton-Raphson):** Pair the bracket-width gate ($W > \tau$) with PySCF's `mf.newton()` instead of standard DIIS so that even fallback geometries converge quadratically from `P1` in 2–4 macro-iterations.
3. **Export `DeltaFockNet` + Harris–Foulkes bracket into Rust (`delta-fock`):** Add a single-pass `harris_bracket(F_pred)` API and Rust inference (or libtorch/ONNX bridge) to `delta-fock` for native sub-50 ms inference alongside the optimized `build_jk`.
