# Research Audit and Strategic Directions (2026-11-29)

This note audits the three machine-learning / reinforcement-learning lines explored in
`delta-fock` so far and sets out three research directions aimed at true bottlenecks in
computing electronic configurations.

---

## 1. Audit of Current Work

### Strengths

- **Exact, inspectable quantum-chemistry core.** The Rust library (`src/scf.rs`,
  `src/gradient.rs`, `src/response.rs`, `src/hessian.rs`, `src/saddle.rs`) is validated
  against PySCF to $10^{-10}\text{–}10^{-13}$ $E_\text{h}$ and exposes $H^{\text{core}},
  S, F, P, C, \varepsilon$, orbital Hessians, CPHF, stability eigenvalues, and the
  Harris–Foulkes functional directly.
- **Disciplined empirical validation.** Every investigation in
  [ml/README.md](../ml/README.md) and
  [docs/research/2026-11-27-electronic-response-and-rl-theozyme-design.md](research/2026-11-27-electronic-response-and-rl-theozyme-design.md)
  benchmarks against strong physics and search baselines (BFGS, STO-3G multi-level,
  GFN2-xTB, CPHF, Harris–Foulkes, beam search, leverage sampling) and records negative
  results.

### Four structural gaps for accelerating electron configurations

1. **None of the ML/RL models currently model electron configurations.**
   All three ML tracks treat SCF as a black-box scalar/force oracle:
   - `ml/chemrl/` learns nuclear potential energy surfaces $E(\mathbf{R})$ (invariant
     `SchNet`) and nuclear displacement policies $\Delta \mathbf{R}(\mathbf{R}, \mathbf{F})$.
   - `scripts/sampling_holdouts.py` selects nuclear sample points on 1D/2D PES grids.
   - `ml/theozyme/rl.py` places external point charges on top of an analytic CPHF model.

2. **RL consistently loses to simpler physics/search baselines across all three tracks.**

   | Track | RL result | Simpler baseline | Reference |
   |---|---|---|---|
   | Geometry opt (H₂O) | 4.44–5.74 HF evals | **2.00** (surrogate pre-opt + BFGS + Hessian seed) | [ml/README.md](../ml/README.md) |
   | Active PES sampling | Loses at 8 labels on every fold | **Leverage / uncertainty sampling** | [ml/README.md](../ml/README.md#cross-molecule-sampling-tests) |
   | Theozyme design | 93.3% (1-rollout) / 97.0% (best-of-32); 57.3% w/o physics | **100%** beam (3 s), **96.2%** greedy | [2026-11-27 entry](research/2026-11-27-electronic-response-and-rl-theozyme-design.md) |

   Computing a smooth closed-shell electron configuration is a **structured
   $SO(3)$-equivariant operator-regression / fixed-point problem**, not a delayed-reward
   sequential game. Policy gradients discard exact analytic derivatives and matrix
   structure.

3. **Warm-starting SCF alone is a weak lever.**
   In the [2026-11-27 ladder](research/2026-11-27-electronic-response-and-rl-theozyme-design.md),
   even an exact linear-response density guess only cut SCF iterations from ~16 to ~12
   (~25%), because DIIS spends most iterations tightening the last digits of
   $\|FPS - SPF\|$. By contrast, **skipping the SCF loop** with one Harris–Foulkes step
   from that same density achieved **0.002–0.010 kcal/mol** error at **1/15th** the cost.

4. **Engine and architecture limitations:**
   - **Closed-shell RHF only** (`src/scf.rs`): no UHF/ROHF and no KS-DFT yet (`M6–M7` in
     [DESIGN.md](DESIGN.md) are still open). Easy closed-shell organic RHF is not where
     SCF convergence fails in practice (cold SCF found the same stable state in
     3,200/3,200 theozyme cases).
   - **Invariant networks cannot predict AO matrices.** `SchNet` (`ml/chemrl/schnet.py`)
     uses only scalar pair distances (and already struggled to compose functional groups
     on unseen molecules in Round 2, failing silently on 3/12 runs). AO-basis matrices
     $F_{\mu\nu}, P_{\mu\nu}$ transform equivariantly under $SO(3)$ as
     $D^{(l_a)}(R) \otimes D^{(l_b)}(R)$.
   - **Unoptimized `build_jk`** (`src/scf.rs`): looping over all $N^4$ quartets instead
     of unique quartets inflates SCF iteration cost relative to integral evaluation.
     Wall-clock claims must be measured against an optimized `build_jk` or PySCF
     (`libcint` + `libxc`).

---

## 2. Promising Research Directions

### Direction 1 (Primary): $\Delta$-Hamiltonian Learning + Commutator-Gated Harris–Foulkes

- **Paradigm:** Supervised $SO(3)$-equivariant (or local-frame) operator learning — not RL.
- **Bottleneck addressed:** ML interatomic potentials predict only $E$ and forces,
  discarding orbitals, densities, dipoles, HOMO–LUMO gaps, ESPs, and response inputs;
  meanwhile full DFT/HF pays $O(N^3\text{–}N^4) \times 15\text{–}50$ iterations.
- **Core idea:** Predict the AO-basis Fock/Kohn–Sham Hamiltonian residual
  $$\Delta F = F_{\text{target}} - F_{\text{base}}$$
  on top of a cheap physics baseline ($F_{\text{base}}$ from SAD, GWH, minimal-basis
  projection, or GFN2-xTB).
  - **0-step:** One diagonalization of $F_{\text{pred}} = F_{\text{base}} + \Delta F_\theta$
    yields orthonormal orbitals $C$, eigenvalues $\varepsilon$, an idempotent density
    $P_1$, dipoles, and gaps with zero Fock builds.
  - **1-step Harris–Foulkes:** One Fock build gives $E_H[P_1]$ with **quadratic error**
    $O(\|\delta P\|^2)$ plus the **exact commutator residual**
    $\|F(P_1)P_1 S - S P_1 F(P_1)\|$.
  - **Self-verifying gate:** Unlike ensemble spreads that can miss catastrophic failures,
    the commutator residual is an exact physical alarm bell that triggers fallback SCF
    only when the prediction is out of distribution.
- **Active investigation:**
  [2026-11-29-delta-hamiltonian-and-harris-scf-acceleration.md](research/2026-11-29-delta-hamiltonian-and-harris-scf-acceleration.md).

### Direction 2 (Where RL / Search Fits): Multi-Basin & Hard-SCF Ground-State Search

- **Paradigm:** Stability-guided RL, contextual bandits, or tree search over electronic
  basins.
- **Bottleneck addressed:** Open-shell 3d transition-metal complexes, diradicals, and
  stretched bonds where DIIS oscillates or converges to false local minima (wrong spin
  state or $d$-orbital occupation).
- **Why it fits `delta-fock`:** Orbital-Hessian stability analysis (`src/response.rs`) gives
  an exact verifier ($\lambda_{\min} > 0$). Requires UHF/UKS (either in `delta-fock` or via
  PySCF) and a hard-SCF benchmark suite.

### Direction 3: Differentiable Unrolled SCF Optimizer or Neural $\Delta$-XC

- **3A — Learned Orbital-Rotation Preconditioner (Unrolled SOSCF):** Predict orbital
  rotations $\kappa_{ai}$ from $(g_{ai}, \varepsilon_a - \varepsilon_i)$ trained by
  differentiating through 3–5 unrolled SCF steps rather than model-free PPO.
- **3B — Neural $\Delta E_{xc}$ / Post-HF Correlation from Cheap Densities:** Predict
  hybrid-DFT or coupled-cluster correlation corrections (and their density derivatives)
  from cheap converged densities, targeting the accuracy bottleneck rather than SCF
  iteration count.
