# chem-rs Research Summary

**Date:** 2026-11-30  
**Scope:** End-to-end summary of the quantum chemistry engine, machine-learning / reinforcement-learning investigations, $\Delta$-Hamiltonian SCF acceleration, and native Rust inference engineering in `chem-rs`.

Every numerical claim in this document traces to a logged entry in [docs/research/](research/README.md), [ml/README.md](../ml/README.md), or raw JSON/CSV artifacts in `ml/results/`.

---

## 1. Executive Summary

`chem-rs` asks a single overarching research question: **how can physics-informed machine learning and response theory dramatically reduce the cost of the two expensive searches in quantum chemistry — nuclear configuration (geometry/pathways) and electronic configuration (SCF) — without sacrificing physical guarantees or failing silently on unseen molecules?**

Across four major research tracks, the project established a consistent engineering and scientific thesis: **do not replace quantum mechanics with a black-box surrogate; anchor on cheap physics, learn the local correction ($\Delta$), and verify with exact physical residuals.**

### Headline Results

| Track | Best Method | Speedup / Call Reduction | Accuracy vs. Exact Reference | Source |
|---|---|---|---|---|
| **Core Rust Engine** | 8-fold symmetric streaming `build_jk` | **13.1×** SCF (`benzene/cc-pVDZ`: `7.16 → 0.54 s`) | $10^{-10}\ E_h$ vs. PySCF | [2026-11-29a](research/2026-11-29-delta-hamiltonian-and-harris-scf-acceleration.md) |
| **Geometry Relaxation** | Delta learning (`6-31G − STO-3G`) + BFGS | **2.2×–4.0×** fewer 6-31G evals (`6–14` vs `16–34`) | `0.1–1.0 kcal/mol` first-pass (0/12 wrong minima) | [ml/README.md](../ml/README.md) |
| **Conformational Screening** | GFN2-xTB shortlist (top-2) → cc-pVDZ rescore | **4.5×** fewer cc-pVDZ calls (`42` vs `189`) | **`0.00 kcal/mol`** grid barrier error (`7.25`) | [ml/README.md](../ml/README.md) |
| **Environment Response** | CPHF 2nd-order model ($E_0 + \phi^\top q + \frac{1}{2}q^\top \Pi q$) | **~1,000×–100,000×** (`8 µs` vs `7–874 ms` SCF) | `0.02–0.08 kcal/mol` barrier MAE (no training) | [2026-11-27](research/2026-11-27-electronic-response-and-rl-theozyme-design.md) |
| **Active-Site Design (RL)** | Physics-featured PPO meta-designer | Zero-shot on 2 unseen reactions (best of 32) | **97.0%** of optimal barrier lowering (vs 57.3% geom-only) | [2026-11-27](research/2026-11-27-electronic-response-and-rl-theozyme-design.md) |
| **1-Fock Hybrid DFT** | `DeltaFockNet` + `DF-JXC0` anchor (1 exact Fock build) | **10.9×–14.4×** cold-start on 20–24 atom drugs (`163.6 → 11.4 s` caffeine) | **`0.34 kcal/mol`** Ala-dipeptide conformer MAE ($\rho = 0.976$); `5.2–5.6` abs MAE | [2026-11-29b](research/2026-11-29-physics-informed-delta-fock-scaling-and-hybrid-dft.md), [2026-11-30a](research/2026-11-30-conformer-accuracy-newton-fallback-and-rust-inference.md) |
| **Self-Verifying Gated SCF** | Bracket-width gate ($W = E_{\text{var}} - E_H$) | **2.6×–6.6×** fewer B3LYP Fock builds | **`1.20–2.31 kcal/mol`** total MAE; 100% exact bracket containment | [2026-11-30a](research/2026-11-30-conformer-accuracy-newton-fallback-and-rust-inference.md) |
| **Pure-Rust ML Inference** | Packed & batched `DeltaFockModel` (`src/delta_fock.rs`) | **~330×–475×** vs PyTorch CPU (`694 → 1.46 ms` caffeine) | $\le 1.49 \times 10^{-7}\ E_h$ vs PyTorch (float32 exact) | [2026-11-30d](research/2026-11-30-batched-radial-message-projections.md) |

---

## 2. Foundation: Pure-Rust Quantum Chemistry Engine

`chem-rs` implements electronic structure from scratch in Rust with zero external quantum chemistry runtime dependencies:

- **Core electronic structure:** Hand-written McMurchie–Davidson one- and two-electron integrals, restricted Hartree–Fock (RHF) with DIIS, analytic nuclear gradients, and BFGS geometry optimization across `STO-3G`, `6-31G`, `6-31G*`, and `cc-pVDZ`.
- **Advanced physics modules:** Point-charge (QM/MM) embedding with analytic gradients on both atoms and external charges, coupled-perturbed Hartree–Fock (CPHF) orbital Hessian and linear response (`src/response.rs`), singlet/triplet SCF stability analysis, numerical Hessians and harmonic vibrational frequencies (`src/hessian.rs`), P-RFO transition-state search with Bofill updates (`src/saddle.rs`), and native `Rhf::harris_bracket` / `Rhf::run_bracket_gated` (`src/scf.rs`).
- **Validation & performance:** Energies and analytic gradients match PySCF 2.11.0 to **$10^{-10}\ E_h$** and **$10^{-10}\ E_h/\text{bohr}$**. Refactoring `build_jk` to stream once over unique 8-fold-symmetric ERIs with strided per-thread Rayon accumulators cut `benzene/cc-pVDZ` SCF time by **13.1×** (`7.155 s → 0.544 s`; `JK/iter` `550 ms → 41.9 ms`) and `benzene/6-31G*` single-J/K build by **9.4×** (`0.132 s → 0.014 s`).

---

## 3. Track 1 — Nuclear Configuration: Learned Potentials, RL, and Delta Learning

**Question:** Can ML surrogates or RL optimizers cut the number of Hartree–Fock evaluations required to relax geometries or map reaction pathways on unseen molecules?  
**Source:** [ml/README.md](../ml/README.md)

### Key Findings

1. **Single-molecule amortization works, but does not transfer directly.**
   - On `H2O/6-31G` (3,585 training geometries), a 62k-parameter SchNet surrogate achieves `0.02 kcal/mol` test MAE (`0.40 kcal/mol` OOD). Pre-optimizing on the surrogate and seeding BFGS with its Hessian cuts HF evaluations from **8.7–9.7 → 2.0** (100% convergence).
   - An equivariant PPO optimizer trained only on the surrogate halves real HF evaluations (**8.7 → 4.4**), but only under a `log_grad` reward; an `energy` reward fails (`4%` convergence) because energy is quadratic near the minimum.
2. **Direct ML surrogates fail dangerously on unseen larger molecules.**
   - Trained on 25 molecules (11,377 geometries) covering all functional groups of 4 held-out molecules (`dimethyl ether`, `acetic acid`, `acetamide`, `acetone`), a 3-seed direct surrogate ensemble still landed **4.7–21.8 kcal/mol** above the true minimum and caused **3 of 12 runs** to converge to a *different* stationary point (including an acetamide structure `59.9 kcal/mol` too high). Ensemble spread ranked force error well ($\rho = 0.94$) but failed to flag the worst wrong-minimum failure.
3. **Delta learning (`6-31G − STO-3G`) is both accurate and safe.**
   - Learning the smooth basis-set correction on top of cheap `STO-3G` landed within **0.1–1.0 kcal/mol** median (`< 1.4 kcal/mol` worst case) across all 12 held-out runs, cut expensive `6-31G` evaluations from **16–34 → 6–14**, and produced **zero wrong stationary points**. Because `STO-3G` is only ~4× cheaper than `6-31G` in `chem-rs`, end-to-end wall-time gain was modest (`1.2×–1.7×`), pointing directly to widening the low/high-level cost gap.
4. **Tight-binding first pass & active sampling.**
   - On an ammonia inversion 2D grid (`189` `RHF/cc-pVDZ` points), rescoring only the top-2 `GFN2-xTB` radii per height recovered the exact `7.25 kcal/mol` cc-pVDZ grid barrier using **42 of 189 calls** (`3.69 s` vs `16.47 s`).
   - Across cross-molecule stretch/bend holdouts, classical **uncertainty sampling** (linear-model leverage) consistently outperformed RL at tight budgets (8 labels) and matched or beat RL at 16 labels.

---

## 4. Track 2 — Electronic Response & RL Active-Site (Theozyme) Design

**Question:** When only a molecule's electrostatic environment changes (e.g., an enzyme active site), can response theory replace SCF entirely, and can an RL designer transfer across unseen chemical reactions?  
**Source:** [2026-11-27-electronic-response-and-rl-theozyme-design.md](research/2026-11-27-electronic-response-and-rl-theozyme-design.md)

### Key Findings

1. **Response theory beats learning when only the environment changes.**
   - Across 8 closed-shell model reactions (`HCN → HNC`, `H2CO`, `NH3` inversion, `CH2NH`, `F⁻ + CH3F` SN2, `formamide`, `vinyl alcohol`, `H2CO3` at `RHF/6-31G*`), the second-order CPHF model $E(q) \approx E_0 + \phi^\top q + \frac{1}{2}q^\top \Pi q$ matches exact embedded SCF barrier changes to **0.02–0.08 kcal/mol MAE** at **8 µs per design** (vs. `7–874 ms` per SCF), requiring **zero training data**.
   - Adding a single non-self-consistent Harris–Foulkes step from the linear-response density tightens error to **0.002–0.010 kcal/mol** at ~1/15 the cost of SCF.
2. **Warm-starting SCF is not the lever.**
   - Warm-starting SCF from the gas-phase or linear-response density saved only ~2 of ~16 cycles. In 3,200 of 3,200 cases, the electronic state never switched and no field induced an orbital instability. Skipping SCF iteration altogether is where the speedup lives.
3. **Physics features unlock zero-shot RL transfer, though search still wins when evaluation is microseconds.**
   - A PPO active-site designer trained on 6 reactions reached **97.0%** of the optimal barrier lowering on 2 unseen reactions (best of 32 rollouts) when given physics features ($\Delta \phi$, $\Delta \Pi$), versus **57.3%** with geometry-only features (worse than 1,000 random designs at `64.8%`).
   - Under exact embedded SCF + geometry relaxation at protein-like dielectric $\varepsilon = 4$ (135 designs), the response model held within **0.003 kcal/mol** (worst `0.045`), and the best designs lowered *relaxed* barriers by **8.0–13.6 kcal/mol** at enzyme-like fields (`0.85–1.42 V/Å`). Because CPHF evaluates in 8 µs, classical beam search still finds the optimum in seconds; RL is valuable mainly when evaluation is expensive or the combinatorial space is too large to search.

---

## 5. Track 3 — Accelerating SCF via Equivariant $\Delta$-Hamiltonian Learning (`DeltaFockNet`)

**Question:** Can an $O(3)$-equivariant neural network trained only on small organics predict the Fock correction $\Delta F = F_{\text{SCF}} - F_{\text{base}}$ accurately enough to bypass SCF on unseen larger molecules — with a guaranteed, ensemble-free accuracy gate?  
**Sources:** [2026-11-29a](research/2026-11-29-delta-hamiltonian-and-harris-scf-acceleration.md), [2026-11-29b](research/2026-11-29-physics-informed-delta-fock-scaling-and-hybrid-dft.md), [2026-11-30a](research/2026-11-30-conformer-accuracy-newton-fallback-and-rust-inference.md)

### 5.1 Exact 100% DFT Energy Bracketing & Self-Verifying Gating

Across 310/310 zero-ML KS-DFT evaluations (`PBE/def2-SVP` and `B3LYP/def2-SVP`) and 100% of subsequent `DeltaFockNet` evaluations, DFT charge sloshing causes the Harris–Foulkes energy $E_H[P_1]$ to overshoot *below* $E_{\text{SCF}}$ while the variational energy $E_{\text{var}}[P_1]$ sits strictly *above* $E_{\text{SCF}}$:

$$E_H[P_1] \;\le\; E_{\text{SCF}} \;\le\; E_{\text{var}}[P_1]$$

- The **midpoint** $E_{\text{mid}} = \frac{1}{2}(E_{\text{var}} + E_H)$ cuts energy error by **5×–7×** over Harris alone.
- The **bracket width** $W = E_{\text{var}}[P_1] - E_H[P_1] = -\mathrm{Tr}[(P_2 - P_1)F_1] \ge 0$ and orthonormal commutator norm $\|X^\top(F_1 P_1 S - S P_1 F_1)X\|_F$ correlate with true energy error at **Spearman $\rho = 0.981\text{–}0.993$**, providing a **free, zero-ensemble OOD detector** that triggers SCF fallback whenever $W > \tau$.

### 5.2 Three Decisive Negative Findings (How Hamiltonian ML Fails)

1. **Unscreened anchors fail size transfer:** Subtracting `F_gwh` or predicting $F_{\text{SCF}}$ directly leaves an unscreened $-Z/r$ nuclear tail that grows with molecule size (direct prediction: `15,662 kcal/mol` unseen V1 MAE). Anchoring on a screened atomic density cancels $-Z/r$ and makes $\Delta F$ exponentially local ($\text{rms} < 6.5 \times 10^{-4}\ E_h$ beyond `6.5 bohr`).
2. **AO-basis MSE and `oo+vo`-only losses cause catastrophic intruder states:** Optimizing AO matrix MSE achieves `0.0036 Eh` RMSE yet blows up to **`3,175 kcal/mol`** V1 MAE because $S^{-1/2}$ ill-conditioning pushes a virtual orbital below the HOMO. Leaving $C_v^\top \delta F C_v$ unconstrained does the same on carbonyls (`1,349 kcal/mol`). Pinning all three orthonormal MO blocks (`oo + vo + vv` in `full_mo` loss) eliminates intruders completely (**180×** V1 MAE reduction).
3. **Pure density-fitted Coulomb (`DF-J0`) fails without local XC:** Dropping $V_{\text{xc}}$ leaves a $-0.5\text{ to }-2.0\ E_h$ on-site residual (`1,596.5 kcal/mol` base PT2 on caffeine; `1,583 kcal/mol` ML V1 MAE). Adding only a coarse **level-0 local PBE XC grid** — **`DF-JXC0`** $= H_{\text{core}} + J_{\text{DF}}(P_{\text{minao}}) + V_{\text{xc}}^{\text{PBE}}(\text{level}=0)$, with **zero exact 4-center ERIs and zero exact HF exchange $K$** — cuts anchor time **6.45×** vs. 1 exact B3LYP Fock build (`2.45 s` vs `15.80 s` on caffeine) while achieving *lower* base PT2 error (`69.5` vs `83.8 kcal/mol`), cutting the entire verified pipeline to **1 exact target Fock build total**.

### 5.3 Accuracy, Motif Coverage, and Conformer Ranking (`B3LYP/def2-SVP`)

Extending `DeltaFockNet` (273k params, $O(3)$ equivariance verified to $4.69 \times 10^{-16}$) with exact $O(3)$-invariant/equivariant features of $(F_{\text{base}}, S)$ and expanding training from 21 acyclic molecules → 24 (+3 small 5-membered rings) → **32 small organics ($\le 12$ atoms, +8 conjugated amide/lactam/urea/ester/diazine motifs)** yielded strong transfer to 36 unseen geometries (including 20–24 atom drugs/peptides) and 14 unseen conformers:

| Model (32 small train mols) | Exact B3LYP Fock# | All-36 Mid MAE | Large-4 Mid MAE | `W > 100` Gated Mid (Fock# / Red.) | `W > 40` Gated Mid (Fock# / Red.) | `Ala-dipep` Rel Conf MAE ($\rho$) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_sto3g` | 2 (+STO-3G SCF) | 5.92 | 11.25 | — | — | 0.51 (0.905) |
| **`delta_motifs_minao`** | **2** | **3.46** | **2.43** (`caff 0.80`) | **2.31** (`2.58` · **6.59×**) | **1.20** (`6.56` · **2.60×**) | 0.38 (**0.976**) |
| **`delta_motifs_dfjxc0`** | **1** | **5.57** | **5.23** | **2.04** (`3.92` · **4.35×**) | **1.86** (`5.03` · **3.39×**) | **0.34** (**0.976**) |

*(All energies in kcal/mol; full SCF averages `17.1` cycles across the 36 geometries and `22.0` cycles on the 4 large molecules.)*

- **Chemical accuracy on relative conformers:** On 8 unseen 22-atom `alanine_dipeptide` Ramachandran conformers (`12.01 kcal/mol` span), 1-Fock `DF-JXC0` achieves **`0.34 kcal/mol` relative MAE** (max `0.71`, $\rho = 0.9762$) with all 8 conformers passing `W < 40 kcal/mol`.
- **Self-flagged OOD chemistry:** On 6 unseen `aspirin` ortho-carboxyl/ester rotamers (`3.41 kcal/mol` span), the missing ortho intramolecular H-bond motif causes `1.91–2.50 kcal/mol` relative MAE — cleanly flagged by elevated bracket widths (`Mean W = 64–75 kcal/mol` vs `35.5` on `alanine_dipeptide`).
- **Second-order Newton fallback negative result:** PySCF's exact `mf.newton()` (CIAH-SOSCF) converges from `P1` in 3–5 macro-iterations, but inner exact `vind` micro-iterations (`16–40` total `veff + resp` builds) make it **1.47× slower** than warm-start DIIS (`427.3 s` vs `290.3 s` across 7 molecules) and sensitive to DFT grid noise. Warm-start DIIS from `P1` remains faster and more robust.

### 5.4 Cold-Start Wall-Clock Speedup (`B3LYP/def2-SVP`, `OMP_NUM_THREADS=4`)

Measured with fresh `gto.Mole` and fresh `dft.RKS` per method (no cached integrals/grids), comparing full SCF against 1-Fock `DF-JXC0` (with PyTorch CPU inference vs. replacing inference with pure-Rust batched `DeltaFockModel`):

| Molecule | Atoms / AOs | SCF cyc | Full SCF | `sto3g_proj` | `delta_minao` (2 Fock) | `delta_dfjxc0` PyTorch (1 Fock) | `delta_dfjxc0` + Rust ML |
|---|---:|---:|---:|---:|---:|---:|---:|
| `paracetamol`* | 20 / 199 | 20 | 30.58 s | 20.56 s (1.49×) | 9.96 s (3.07×) | 7.33 s (4.17×) | **6.81 s (4.49×)** |
| `alanine_dipeptide` | 22 / 200 | 20 | 78.78 s | 19.42 s (4.06×) | 7.41 s (10.63×) | 7.12 s (11.06×) | **6.53 s (12.07×)** |
| `aspirin` | 21 / 222 | 23 | 114.40 s | 26.10 s (4.38×) | 13.50 s (8.48×) | 9.07 s (12.62×) | **8.49 s (13.48×)** |
| `caffeine` | 24 / 246 | 25 | 163.57 s | 36.60 s (4.47×) | 20.22 s (8.09×) | 12.13 s (13.49×) | **11.37 s (14.38×)** |
| **Total (4 large)** | — | — | **387.33 s** | **102.68 s (3.77×)** | **51.09 s (7.58×)** | **35.65 s (10.86×)** | **33.20 s (11.67×)** |

*\*`paracetamol` (`199 AO`) sits just below PySCF's incore-to-direct ERI crossover (`N_AO >= 200`), so its reference SCF caches 4-center ERIs in RAM. On smaller molecules (`wallclock_motifs_b3lyp.json`), Rust-assisted 1-Fock gives `3.73×` on `dimethyl_ether` (`2.38 → 0.64 s`) and `3.13×` on `benzene` (`4.02 → 1.28 s`). Inside native Rust `chem-rs`, 1-Fock RHF on `benzene/6-31G*` is **8.5× faster** (`167.0 ms` vs `1,419.0 ms`).*

---

## 6. Track 4 — Native Pure-Rust Inference Engineering (`src/delta_fock.rs`)

**Question:** Can `DeltaFockNet` run natively in pure Rust inside `chem-rs` with zero Python/PyTorch dependencies, float32 parity, and negligible latency?  
**Sources:** [2026-11-30a](research/2026-11-30-conformer-accuracy-newton-fallback-and-rust-inference.md), [2026-11-30b](research/2026-11-30-rust-inference-matrix-multiplication.md), [2026-11-30c](research/2026-11-30-delta-fock-inference-phase-profile.md), [2026-11-30d](research/2026-11-30-batched-radial-message-projections.md)

Through four systematic engineering iterations — (1) initial pure-Rust port loading `1.10 MB` `.dfnet` checkpoints, (2) 16-output tiled weight packing + buffer reuse, (3) phase profiling revealing PaiNN as `34–58%` of 4-thread time, and (4) batched radial edge and atom projections using sequential `faer` GEMM inside Rayon — inference latency dropped by **over two orders of magnitude**:

| Molecule | Atoms / AOs | PyTorch CPU | Initial Rust (8T) | Packed Rust (4T) | **Batched Rust (4T)** | Speedup vs PyTorch | Max $|\Delta F_{\text{Rust}} - \Delta F_{\text{PyTorch}}|$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dimethyl_ether` | 9 / 72 | 140.03 ms | 2.95 ms | 0.505 ms | **0.421 ms** | **333×** | $\le 1.49 \times 10^{-7}\ E_h$ |
| `benzene` | 12 / 114 | 227.61 ms | 4.12 ms | 1.050 ms | **0.942 ms** | **242×** | $\le 1.49 \times 10^{-7}\ E_h$ |
| `uracil` | 12 / 132 | 250.61 ms | 4.91 ms | 1.005 ms | **0.856 ms** | **293×** | $\le 1.49 \times 10^{-7}\ E_h$ |
| `paracetamol` | 20 / 199 | 507.64 ms | 5.95 ms | 1.484 ms | **1.175 ms** | **432×** | $\le 1.49 \times 10^{-7}\ E_h$ |
| `aspirin` | 21 / 222 | 590.16 ms | 8.02 ms | 1.396 ms | **1.146 ms** | **515×** | $\le 1.49 \times 10^{-7}\ E_h$ |
| `alanine_dipeptide` | 22 / 200 | 570.96 ms | 8.93 ms | 1.459 ms | **1.198 ms** | **477×** | $\le 1.49 \times 10^{-7}\ E_h$ |
| `caffeine` | 24 / 246 | 694.25 ms | 9.74 ms | 1.701 ms | **1.458 ms** | **476×** | $\le 1.49 \times 10^{-7}\ E_h$ |

Neural inference is now **completely eliminated as a bottleneck**: on 24-atom caffeine it takes `1.46 ms` — **`0.013%`** of the `11.37 s` 1-Fock B3LYP evaluation (`86.5%` is the single exact Fock build + diagonalization, `13.5%` is the `DF-JXC0` anchor).

---

## 7. Scaling to Larger Molecules & Open Frontiers

### Why Speedup Grows with Size
- **Full HF / hybrid-DFT SCF** scales as $N_{\text{iter}} \times O(N_{\text{AO}}^{3\text{–}4})$ in direct-SCF mode (`N_AO >= 200`), with $N_{\text{iter}}$ rising from ~10 cycles on small organics to 20–25+ on 20–24 atom drugs and 30+ on larger conjugated systems.
- **1-Fock `DeltaFockNet`** has $O(N_{\text{atom}})$ Rust inference (`< 2 ms` at 24 atoms; tens of ms at 100–200 atoms), an $O(N_{\text{AO}}^3)$ `DF-JXC0` anchor with a small prefactor, and **1** exact Fock build. Past the direct-SCF threshold, wall-clock speedup approaches **$N_{\text{iter}}$** (**15×–25×+** for 30–100 atom systems and larger basis sets like `def2-TZVP`).

### Current Limitations & Ranked Next Steps
1. **Size-normalized gating & $W$-driven active learning:** Local errors accumulate linearly with $N$, so fixed-threshold gating (`W > 40–100 kcal/mol`) must be normalized by system size ($W / N_{\text{elec}}$) for 50–100+ atom molecules. Running 1-Fock `DF-JXC0` across a fragment library and labeling only the highest-$W$ pockets (e.g., ortho-substituted aromatics, S/P/halogens, charged/open-shell species) directly closes motif gaps like `aspirin`.
2. **Cheaper fallback via DF-approximate Newton (`DF-JK` inside `gen_response`):** Exact 4-center `vind` calls made `mf.newton()` slower than warm DIIS; density-fitting the inner Hessian-vector products while keeping 3–4 exact outer macro-builds could cut fallback cost 2×–3×.
3. **1-Fock analytic gradients & MD stability:** Evaluate Hellmann–Feynman + Pulay forces on $P_1$ (gated by commutator norm) to test whether 1-Fock geometry optimization and Born–Oppenheimer MD remain stable with an order-of-magnitude fewer Fock builds.
4. **Native KS-DFT + density fitting in `chem-rs`:** Pair the existing pure-Rust `DeltaFockModel` (`< 1.5 ms`) with a native Rust `DF-JXC0` anchor and grid-based KS-DFT builder so the full `14×` hybrid-DFT pipeline runs 100% natively without Python/PySCF.

---

## 8. Research Log Index

| Date | Entry | Status |
|---|---|---|
| 2026-11-30 | [Rust-assisted PySCF response times](research/2026-11-30-rust-assisted-pyscf-response-times.md) | in-progress |
| 2026-11-30 | [Batched radial message projections](research/2026-11-30-batched-radial-message-projections.md) | concluded |
| 2026-11-30 | [DeltaFock inference phase profile](research/2026-11-30-delta-fock-inference-phase-profile.md) | concluded |
| 2026-11-30 | [Rust inference matrix multiplication](research/2026-11-30-rust-inference-matrix-multiplication.md) | concluded |
| 2026-11-30 | [Conformational accuracy, Newton fallback, and native Rust inference](research/2026-11-30-conformer-accuracy-newton-fallback-and-rust-inference.md) | concluded |
| 2026-11-29 | [Physics-informed delta-Hamiltonian features, 1-Fock `DF-JXC0`, and hybrid-DFT scaling](research/2026-11-29-physics-informed-delta-fock-scaling-and-hybrid-dft.md) | concluded |
| 2026-11-29 | [Delta-Hamiltonian learning and commutator-gated Harris–Foulkes SCF acceleration](research/2026-11-29-delta-hamiltonian-and-harris-scf-acceleration.md) | concluded |
| 2026-11-27 | [Electronic response and an RL designer for electrostatic active sites](research/2026-11-27-electronic-response-and-rl-theozyme-design.md) | concluded |
| 2026-11-19 | [Learned potentials, RL, delta learning & tight-binding inversion](../ml/README.md) | concluded |
