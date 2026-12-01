---
title: Electronic response and an RL designer for electrostatic active sites
date: 2026-11-27
updated: 2026-11-28
status: concluded
tags: [response, scf, geometry, transition-states, rl, design, validation]
branch: rl-enzyme-chemistry
follows: [ml/README.md]
superseded_by:
code: [src/response.rs, src/hessian.rs, src/saddle.rs, src/bin/theozyme.rs, ml/theozyme/]
results: [ml/results/theozyme/]
---

# Electronic response and an RL designer for electrostatic active sites

## Summary

- **Response theory, not learning, is the cheap alternative to the SCF when only a
  molecule's environment changes.** The second-order CPHF model E₀ + φᵀq + ½qᵀΠq matches
  the embedded SCF to 0.02–0.08 kcal/mol (mean absolute error on barrier changes) at
  8 µs per design, against 7–874 ms per SCF. It needs no training data. One Harris step
  from the linear-response density is better still: 0.002–0.010 kcal/mol for about 1/15
  of an SCF.
- **Warm-starting the SCF is not the answer.** It saves 2 of about 16 iterations. Not
  iterating saves all of them. The electronic state never changed: a cold SCF found the
  same state in 3,200 of 3,200 cases, and no field created an instability.
- **The RL meta-layer transfers, because of the physics features.** A PPO designer
  trained on six reactions reaches 97.0% of the optimal barrier lowering on two reactions
  it never saw (best of 32 rollouts). With the same architecture and geometry-only
  features it reaches 57.3%, worse than 1,000 random designs (64.8%).
- **The meta-layer does not beat search here.** With the response model as the
  objective, beam search finds the optimum in seconds, and greedy gets 96.2%. The policy
  is worth having only where evaluations are expensive or the space is too large to search.
- **The designs hold up under exact checks.** Over 135 designs at ε = 4 the model is
  within 0.003 kcal/mol of the exact embedded SCF (worst 0.045). The best designs lower
  the *relaxed* barrier by 8.0–13.6 kcal/mol, with fields of 0.85–1.42 V/Å, the size
  measured in enzymes.
- **Geometry is the weak link.** The harmonic relaxation estimate is good to 0.10 kcal/mol
  at protein-like fields. It fails badly under bare charges on floppy substrates.

## Question

The project goal is a better alternative to physical-chemistry methods for the two
configurations a calculation has to find: the nuclear one (geometry) and the electronic
one (the SCF state). The earlier work in [ml/README.md](../../ml/README.md) covered
geometry, where delta learning won. This investigation asked:

1. **Electronic structure.** When a molecule's environment changes, does the SCF need
   to be re-converged, or is there a cheaper alternative that is just as accurate?
2. **The meta-layer.** Can a reinforcement-learning agent design "enzymes"? Here an
   enzyme is an arrangement of charged and dipolar residues that lowers a reaction
   barrier. Does a policy trained on some reactions design well for reactions it has
   never seen?

Everything is RHF/6-31G\* in delta-fock, validated against PySCF. Energies are in kcal/mol
unless stated.

## Setup

**Reactions** ([ml/theozyme/reactions.py](../../ml/theozyme/reactions.py)). Eight
closed-shell model reactions with H–F atoms only. Each starts from a rough guess of the
transition state. P-RFO finds the saddle point, checked to have exactly one imaginary
frequency. Minimising ±0.25 bohr along the imaginary mode gives the two minima it
connects. The reactant R is the side where `reactant_bond` is shorter. Prepared
structures are cached in `data/theozyme/<reaction>_6-31gs.json`.

| Reaction | Kind | Atoms | Basis functions | Gas barrier | ΔE | Imaginary ν (cm⁻¹) |
|---|---|---:|---:|---:|---:|---:|
| HCN → HNC | 1,2-H shift | 3 | 30 | 52.2 | 12.6 | 1227i |
| H₂CO → HCOH | 1,2-H shift | 4 | 32 | 104.6 | 52.4 | 2700i |
| NH₃ inversion | inversion | 4 | 20 | 6.5 | 0.0 | 976i |
| CH₂NH inversion | inversion | 5 | 34 | 32.5 | 0.0 | 1322i |
| F⁻ + CH₃F | SN2 (Walden) | 6 | 48 | 16.9 | 0.0 | 657i |
| H₂NCHO → HNCHOH | 1,3-proton shift | 6 | 48 | 63.5 | 14.4 | 2441i |
| CH₂CHOH → CH₃CHO | keto–enol 1,3-shift | 7 | 50 | 73.9 | −17.2 | 2569i |
| H₂CO₃ → CO₂ + H₂O | 4-centre H transfer | 6 | 60 | 62.4 | −4.0 | 2204i |

**Active sites** ([ml/theozyme/sites.py](../../ml/theozyme/sites.py)). There are 48
candidate sites around the substrate. Each is at least 2.8 Å from heavy atoms and 2.1 Å
from H atoms in *both* R and TS, and farthest-point sampling spreads them evenly. A
residue is two point charges on a 1 Å stalk pointing away from the substrate:

| Code | Mimics | Inner, outer charge |
|---|---|---|
| K | Lys/Arg | +1, 0 |
| D | Asp/Glu | −1, 0 |
| S | Ser/Thr/backbone N–H donor | +0.4, −0.4 |
| O | backbone C=O acceptor | −0.5, +0.5 |

A design has at most 4 residues, on sites at least 3 Å apart, with net charge between −1
and +1. Charges are divided by a dielectric constant ε: 4 is protein-like and is the
default, 1 is bare charges.

**The electronic-structure pieces** (all in Rust, tested against PySCF; see
[GUIDE.md §5c](../GUIDE.md#5c-embedding-response-stability-and-transition-states)):

- *Point-charge (QM/MM) embedding* in `Rhf::with_external_charges`, with analytic
  gradients on the atoms and on the charges.
- *The orbital Hessian* A_ai,bj = δ(ε_a − ε_i) + 4(ai|bj) − (ab|ij) − (aj|ib), and its
  triplet form without the 4(ai|bj) term ([src/response.rs](../../src/response.rs)).
- *The charge response model.* φ_k = ∂E/∂q_k is the electrostatic potential at site k,
  and Π = −4VᵀA⁻¹V is the CPHF polarisation. Together they give E(q) ≈ E₀ + φᵀq + ½qᵀΠq
  for any charges on the sites. Building it takes one orbital Hessian and one linear
  solve per state.
- *The Harris–Foulkes energy* of a guess density (`Rhf::harris_energy`). It is stationary
  at the SCF density, so its error is second order in the density error.
- *SCF stability analysis*: the lowest singlet (RHF → RHF) and triplet (RHF → UHF)
  eigenvalues of the orbital Hessian.
- *Numerical Hessians, harmonic frequencies, and P-RFO saddle search* with Bofill updates
  ([src/hessian.rs](../../src/hessian.rs), [src/saddle.rs](../../src/saddle.rs)).

**What "relaxed" means.** In a field of fixed charges a molecule feels a net force and
torque. The substrate is held as if in a pocket. Rigid-body motion is frozen exactly, by
projecting it out of the gradient and re-aligning every geometry with Horn's quaternion
method. A weak harmonic restraint κ = 0.005 Eh/bohr² (about 11 kcal/mol/Å² per atom)
pulls each state towards its gas-phase geometry. R is then minimised and the TS
re-optimised with P-RFO inside the field.

**The design objective** is the vertical barrier change from the second-order model, at
the gas-phase R and TS geometries. Section 3 explains why the harmonic relaxation term
was dropped from the objective.

## Results

### 1. A ladder of alternatives to the embedded SCF

`cd ml && uv run theozyme_ladder.py` → `ml/results/theozyme/ladder_<reaction>.json`

For each reaction, 200 random active sites (1–4 residues, ε = 1) were scored at the
gas-phase R and TS geometries by each rung of the ladder. Each was compared with the
converged embedded SCF on the barrier change ΔΔE‡. The rungs are:

* **first order**: E₀ + φᵀq, the frozen gas-phase density in the field.
* **second order**: adds ½qᵀΠq from CPHF. No SCF per design.
* **Harris (gas)**: one Fock build and one diagonalisation, from the gas-phase density.
* **Harris (LR)**: the same, from the linear-response density P₀ + Σ q_k ∂P/∂q_k.
* **one step**: the variational energy E[P₁] after one diagonalisation.

Mean absolute error in kcal/mol. "Spread" is the standard deviation of the exact barrier
changes. Costs are per state (R or TS). The SCF cost is from the gas-phase density, so it
is already warm-started.

| Reaction | Spread | First order | Harris (gas) | One step | Second order | Harris (LR) | SCF iterations warm / LR / cold | Model | Harris | SCF |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| HCN → HNC | 6.8 | 0.626 | 0.118 | 0.212 | 0.019 | 0.002 | 14.3 / 11.5 / 16.0 | 8 µs | 2.5 ms | 42 ms |
| H₂CO → HCOH | 6.0 | 0.545 | 0.138 | 0.147 | 0.057 | 0.010 | 15.3 / 12.4 / 16.4 | 8 µs | 3.5 ms | 55 ms |
| NH₃ inversion | 7.2 | 0.262 | 0.086 | 0.044 | 0.038 | 0.002 | 11.3 / 9.5 / 12.7 | 8 µs | 1.2 ms | 7 ms |
| CH₂NH inversion | 9.0 | 0.383 | 0.109 | 0.068 | 0.053 | 0.004 | 14.1 / 11.5 / 15.1 | 8 µs | 3.7 ms | 70 ms |
| F⁻ + CH₃F (SN2) | 15.8 | 0.262 | 0.095 | 0.066 | 0.023 | 0.003 | 12.3 / 10.3 / 14.0 | 8 µs | 17.7 ms | 268 ms |
| H₂NCHO → HNCHOH | 7.0 | 0.414 | 0.132 | 0.091 | 0.031 | 0.003 | 15.0 / 11.9 / 16.9 | 8 µs | 22.0 ms | 269 ms |
| CH₂CHOH → CH₃CHO | 7.6 | 0.683 | 0.255 | 0.116 | 0.082 | 0.010 | 14.8 / 12.1 / 17.4 | 8 µs | 21.6 ms | 339 ms |
| H₂CO₃ → CO₂ + H₂O | 7.3 | 0.345 | 0.129 | 0.066 | 0.036 | 0.002 | 14.9 / 11.8 / 17.9 | 8 µs | 54.2 ms | 874 ms |

What this shows:

1. **Second-order response is the alternative to the SCF here.** It is 0.02–0.08 kcal/mol
   from exact and 10⁴–10⁵ times faster, with no training data. For comparison, the learned
   surrogates in [ml/README.md](../../ml/README.md) needed thousands of SCFs to reach
   0.02 kcal/mol on a *single* molecule.
2. **One Harris step from the linear-response density is better still**, at 0.002–0.010
   kcal/mol for 1/15 of an SCF. That is the O(q⁴) error the theory predicts: Harris is
   stationary at the SCF density, and the linear-response density is wrong only at O(q²).
   Harris from the gas-phase density has a density error of first order, so it lands at
   0.1 kcal/mol, worse than second order.
3. **The errors are at contact distance.** In the distance scans, one charge slides
   outward along a site normal. Second-order errors fall from 0.1–0.25 kcal/mol at 2.1 Å
   to 0.01 by 3.3 Å.
4. **A better starting density barely helps the SCF.** Warm-started, it takes 14
   iterations against 16 from scratch, and the linear-response guess saves two more. Most
   iterations go to the last digits.
5. **The electronic state never changed.** A cold SCF reached the same state as a warm one
   in all 3,200 cases.

### 2. The meta-layer: designing active sites, with and without RL

`cd ml && uv run theozyme_design.py --stage baselines --epsilon 4` →
`design_baselines_eps4.json`. `--stage meta --fold F --features physics|geometry` →
`meta_fold<F>_<features>_eps4_s0.json`. `--stage single --reaction R` →
`single_<reaction>_eps4_s0.json`.

**Baselines** (no learning): greedy on the marginal gain, beam search (width 128),
simulated annealing (3 seeds × 20,000 moves), and the best of 1,000 random designs.

**The policy** ([ml/theozyme/rl.py](../../ml/theozyme/rl.py)). An episode places residues
one at a time, up to four, or stops. The reward is the barrier lowering divided by the
reaction's own scale. The policy never sees coordinates. A shared MLP scores each
candidate (site, residue) pair from features that mean the same thing for any reaction:

- the first-order gain gᵀa;
- the polarisation self-term ½aᵀMa;
- the interaction with residues already placed, aᵀMq;
- their sum, and its rank among the allowed moves;
- the separate R and TS electrostatic effects;
- bookkeeping: residue type, distance to the substrate and to placed residues, net charge.

The *geometry-only* ablation drops every response-model feature. PPO with a per-reaction
baseline is meta-trained on six reactions and evaluated on the two held out. Four
leave-two-out folds cover all eight: [HCN, formamide], [H₂CO, SN2], [NH₃, vinyl alcohol],
[CH₂NH, H₂CO₃]. "RL on itself" trains on the test reaction alone, as a ceiling for RL.

Barrier change in kcal/mol, ε = 4 unless stated (negative is catalysis). The meta-RL
columns are zero-shot.

| Reaction | Gas ΔE‡ | Beam | Anneal | Greedy | Meta-RL physics (1 rollout) | Meta-RL physics (best of 32) | Meta-RL geometry (best of 32) | RL on itself | Random (best of 1000) | Beam, ε = 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HCN → HNC | 52.2 | −10.32 | −10.30 | −9.70 | −6.58 | −8.98 | −6.04 | −10.32 | −7.93 | −43.18 |
| H₂CO → HCOH | 104.6 | −8.10 | −8.10 | −7.87 | −7.87 | −7.87 | −5.85 | −8.10 | −5.05 | −39.22 |
| NH₃ inversion | 6.5 | −10.23 | −10.23 | −9.37 | −9.37 | −9.37 | −7.43 | −10.22 | −6.50 | −39.36 |
| CH₂NH inversion | 32.5 | −14.46 | −14.46 | −13.85 | −14.46 | −14.46 | −6.12 | −14.46 | −8.47 | −53.92 |
| F⁻ + CH₃F (SN2) | 16.9 | −18.54 | −18.54 | −18.28 | −18.24 | −18.53 | −14.27 | −18.54 | −13.25 | −77.33 |
| H₂NCHO → HNCHOH | 63.5 | −10.26 | −10.26 | −9.95 | −10.26 | −10.26 | −7.65 | 0.00 | −6.76 | −43.39 |
| CH₂CHOH → CH₃CHO | 73.9 | −12.89 | −12.89 | −12.50 | −12.50 | −12.89 | −5.00 | −12.84 | −7.29 | −58.93 |
| H₂CO₃ → CO₂ + H₂O | 62.4 | −10.47 | −10.47 | −10.28 | −10.28 | −10.47 | −2.33 | −10.47 | −6.63 | −41.52 |
| **Mean share of beam optimum** | | 100% | 100% | 96.2% | 93.3% | 97.0% | 57.3% | 87.4% | 64.8% | |

What this shows:

1. **The meta-layer transfers because of the physics layer.** A policy that never saw a
   reaction reaches 97% of its optimum from 32 rollouts (worst case 87%, HCN). The same
   architecture and training with geometry-only features reaches 57%. The response-model
   features make "lower this barrier" the same task across reactions.
2. **It does not beat search, and only just beats greedy.** The response model makes
   search exact and nearly free here: beam search and annealing find the same optimum for
   every reaction in about 3 s and 1 s. Greedy, with no learning, gets 96%. In effect the
   policy has learned the greedy rule from the features it was given, plus a little
   lookahead when sampled.
3. **Meta-training made RL more reliable.** RL trained on formamide alone collapsed to
   placing nothing (0.00). Most early random designs raise that barrier, so stopping looks
   best. The meta-trained policy, which never saw formamide, found the optimum. This is
   one seed, so treat it as an indication.
4. **The optimum is simple.** Every optimal design is two cations and two anions (net
   zero), arranged to give a field along the change in dipole from R to TS. The dipolar S
   and O residues are never chosen. At ε = 4 the best designs lower barriers by 8–19
   kcal/mol, the size usually attributed to electrostatic preorganisation in enzymes. With
   bare charges the lowering is 39–77 kcal/mol, more than several of the gas barriers.

### 3. The geometry: does the substrate follow the field?

`cd ml && uv run theozyme_design.py --stage baselines --relax` adds the harmonic term;
the exact comparison is in `verify_<reaction>_eps4.json`.

The cheap model of relaxation is harmonic: −½gᵀ(H + κ)⁻¹g, where g = (∂φ/∂x)q comes from
finite differences of the potential and H is the gas-phase Hessian of each state.

* **Bare charges (ε = 1): it fails on floppy substrates.** Formamide's NH₂ wag has
  curvature 0.0008 Eh/bohr². Without the restraint the model predicts hundreds of
  kcal/mol of relaxation. With κ = 0.005 it still predicts +83 to +158 kcal/mol where exact
  relaxation gives +3 to +9 (12 designs). Stiff HCN is fine even then, within 0.4 kcal/mol
  for its strongest design. These ε = 1 numbers come from an exploratory run whose output
  was not kept. Rerun with `uv run theozyme_verify.py --epsilon 1 --reactions formamide hcn`
  (it writes `verify_<reaction>_eps1.json`).
* **Protein-like fields (ε = 4): it holds.** Against exact relaxation the mean error is
  0.10 kcal/mol over 133 designs. The worst case is 1.78 kcal/mol, again on formamide.

At ε = 4 relaxation is real but modest. The reactant relaxes into the field more than the
TS does, so catalysis erodes by +0.36 kcal/mol on average. The loss reaches +5.0 kcal/mol
for the loose F⁻···CH₃F complex, whose best design loses 5 of its 18.5 kcal/mol. For the
keto–enol shift relaxation helps, by −0.27 kcal/mol on average.

### 4. Are the designs real? Exact verification

`cd ml && uv run theozyme_verify.py --epsilon 4` → `verify_<reaction>_eps4.json`, and
`--epsilon 1 --no-relax` → `verify_<reaction>_eps1_vertical.json`.

Each distinct design that a method found, plus 8–12 random ones per reaction, was checked
with:

- the exact embedded SCF at the gas-phase geometries;
- R minimised and the TS re-optimised inside the field (κ restraint, rigid body frozen);
- a frequency check on every method-chosen TS;
- orbital-Hessian stability of both states.

| Reaction | Designs | Model vs exact, vertical (MAE / max) | Harmonic vs exact, relaxed (MAE / max) | Relaxation shift (mean, range) | Best design: exact vertical | Best design: exact relaxed | Max field (V/Å) |
|---|---:|---|---|---|---:|---:|---:|
| HCN → HNC | 20 | 0.001 / 0.004 | 0.00 / 0.01 | +0.02 (0.00 to +0.07) | −10.32 | −10.25 | 0.99 |
| H₂CO → HCOH | 17 | 0.003 / 0.018 | 0.01 / 0.03 | +0.02 (−0.20 to +0.23) | −8.08 | −7.98 | 1.29 |
| NH₃ inversion | 18 | 0.002 / 0.008 | 0.03 / 0.31 | +0.52 (0.00 to +3.11) | −10.22 | barrier removed | 1.13 |
| CH₂NH inversion | 16 | 0.003 / 0.022 | 0.01 / 0.05 | +0.15 (−0.04 to +1.02) | −14.43 | −13.53 | 1.42 |
| F⁻ + CH₃F (SN2) | 19 | 0.003 / 0.012 | 0.10 / 0.36 | +1.73 (+0.04 to +5.00) | −18.53 | −13.53 | 0.85 |
| H₂NCHO → HNCHOH | 18 | 0.003 / 0.023 | 0.47 / 1.78 | +0.49 (0.00 to +1.34) | −10.24 | −9.10 | 1.23 |
| CH₂CHOH → CH₃CHO | 14 | 0.010 / 0.045 | 0.05 / 0.21 | −0.27 (−0.87 to +0.11) | −12.88 | −13.56 | 1.21 |
| H₂CO₃ → CO₂ + H₂O | 13 | 0.001 / 0.008 | 0.07 / 0.61 | −0.07 (−1.90 to +0.83) | −10.46 | −9.75 | 1.03 |

ε = 4, kcal/mol. "Max field" is the largest field the best design puts on any substrate
atom.

1. **For design, the response model is as good as the SCF.** Over 135 designs at ε = 4
   the mean error is 0.003 kcal/mol (worst 0.045), on designs chosen for being extreme.
   With bare charges (118 designs) it is 0.16, worst 2.3, on barrier changes of −40 to −77.
2. **The designs survive relaxation.** The best active sites lower the *relaxed* barrier
   by 8.0–13.6 kcal/mol. Every method-chosen TS kept exactly one imaginary frequency.
3. **Two designs remove the barrier.** Both are NH₃ designs whose vertical lowering
   (−10.2) is larger than the 6.5 kcal/mol barrier. In their field the planar TS is no
   longer a saddle point, and P-RFO wandered 1.8 bohr to an unrelated one. A barrier
   cannot go below zero, so the objective should cap the lowering at the gas barrier.
   The verifier labels a design "barrier removed" when the re-optimised TS moves more
   than 0.5 bohr (RMSD).
4. **The fields are enzyme-sized.** The best designs put 0.85–1.42 V/Å on the most exposed
   substrate atom. Vibrational Stark spectroscopy measures about 1.4 V/Å in ketosteroid
   isomerase. Bare charges give several V/Å.
5. **The electronic state stayed right.** The lowest singlet orbital-Hessian eigenvalue
   over every design and state was positive, so the embedded SCF never sat on a wrong
   closed-shell state. The one triplet (RHF → UHF) instability is already in the gas-phase
   H₂CO → HCOH transition state (−0.0072 Eh), from its carbene character. The fields shift
   it by ±0.004 Eh and create no others (`gas_stability.json`, and the `stability` fields
   of the verify files).

## What did not work

- **The harmonic relaxation term as a design objective.** On soft modes it blows up
  (formamide's NH₂ wag, λ = 0.0008 Eh/bohr²), so designs optimised with it chase
  artefacts. The objective is the vertical model, and relaxation is checked exactly.
- **RL on a single reaction.** Formamide collapsed to the empty design; see section 2.
- **Geometry-only features.** 57% of the optimum, below random search.
- **Planar H₂CO₃ starting guess.** It converged to a second-order saddle point. Moving the
  spectator H out of plane (z = 0.45) fixed it.
- **Bugs and traps that cost time**, fixed in this branch:
  - DIIS stalled at |FPS − SPF| ≈ 10⁻¹⁰ because its B matrix (~10⁻²⁰) was declared
    singular. B is now rescaled by its largest diagonal before solving.
  - Projecting rigid-body motion out of the gradient is only first order. In a strong field
    the line search then failed. Exact re-alignment of each trial geometry fixed it. For a
    linear reference the alignment is degenerate and spun the molecule; the fix takes the
    optimal rotation closest to the identity.
  - Line searches near minima are limited by SCF noise. The optimiser now returns an
    unconverged result when the largest gradient is below 10⁻³, and relaxations use a
    gradient tolerance of 5×10⁻⁵ with SCF converged to 10⁻¹¹ / 10⁻⁹.
  - PySCF's `harmonic_analysis` uses integer mass numbers by default. Pass isotopic masses
    when comparing frequencies with `delta_fock::hessian`.

## Caveats

- One training seed per RL configuration, so the RL numbers are indications, not
  statistics. The formamide collapse in particular may depend on the seed.
- 8–12 random verification designs per reaction.
- Point-charge residues have no Pauli repulsion, charge transfer or dispersion. The
  absolute lowerings are those of an idealised electrostatic theozyme, not a real enzyme.
- RHF/6-31G\* only, gas-phase reference geometries, and a fixed pocket stiffness κ. No
  zero-point energy or entropy.
- The 48-site, 4-residue design space is small enough to search exactly. The comparison
  of RL with search applies to this space only.

## Reproduce

Set up as in [ml/README.md](../../ml/README.md): a Rust toolchain, `uv`, then
`cargo build --release` and `cd ml && uv sync` (Python below 3.14, CPU torch). The scripts
start the Rust `theozyme` server themselves.

```sh
cargo test --release --test response        # 10 tests, PySCF references in tests/reference/embedding.json

cd ml
uv run theozyme_ladder.py                   # experiment 1, ~10 min for all eight reactions
uv run theozyme_design.py --stage baselines --epsilon 4
uv run theozyme_design.py --stage baselines --epsilon 1
for f in 0 1 2 3; do for x in physics geometry; do
  uv run theozyme_design.py --stage meta --fold $f --features $x   # ~2.5 min each
done; done
for r in hcn h2co nh3 ch2nh sn2 formamide vinyl h2co3; do
  uv run theozyme_design.py --stage single --reaction $r
done
uv run theozyme_verify.py --epsilon 4       # exact relaxations: ~1 h in total, minutes per design for 6–7 atoms
uv run theozyme_verify.py --epsilon 1 --no-relax
uv run theozyme_report.py                   # writes results/theozyme/report.html and summary.html
```

The first run of each reaction prepares its R/TS/P structures (P-RFO plus frequency
checks) and caches them in `data/theozyme/`. Response models are cached as
`data/theozyme/model_*.json` (gitignored). The meta and single runs are deterministic for
a given seed. Regenerate the PySCF references with `scripts/gen_refs_response.py` in
`uv run --isolated --python 3.12 --with pyscf==2.11.0`.

## Files

| Path | What |
|---|---|
| [src/scf.rs](../../src/scf.rs) | Point-charge embedding, `energy_of_density`, `harris_energy`, DIIS rescaling |
| [src/gradient.rs](../../src/gradient.rs) | Embedding gradient terms; `external_charge_gradient` (force on the charges) |
| [src/response.rs](../../src/response.rs) | MO integrals, orbital Hessian, CPHF, `charge_response` (φ, Π), `stability` |
| [src/hessian.rs](../../src/hessian.rs) | Numerical Hessian, frequencies, rigid-body projection, `align_to`, restraint |
| [src/saddle.rs](../../src/saddle.rs) | P-RFO transition-state search with Bofill updates |
| [src/optimize.rs](../../src/optimize.rs) | Embedded optimisation with rigid-body freezing and restraint |
| [src/bin/theozyme.rs](../../src/bin/theozyme.rs) | JSON-lines server for Python: `init`, `energies`, `optimize`, `saddle`, `hessian`, `model`, `eval`, `relax`, `stability` |
| [tests/response.rs](../../tests/response.rs) | PySCF and finite-difference validation of all of the above |
| [ml/theozyme/](../../ml/theozyme/) | Reactions, sites, response model, search baselines, PPO policy, server client, SVG helpers |
| `ml/theozyme_{ladder,design,verify,report}.py` | Experiments 1–4 and the results page |
| [ml/results/theozyme/](../../ml/results/theozyme/) | Every result file behind the tables; `report.html` has the figures |
| `data/theozyme/<reaction>_6-31gs.json` | Prepared R, TS and P geometries with frequencies |

## Next steps

1. **Start here: a correction for relaxation** under strong fields on floppy substrates.
   Delta-learn the exact relaxed barrier on top of the harmonic estimate (the approach that
   won in [ml/README.md](../../ml/README.md)), or run a line search with a few exact
   energies along the predicted relaxation direction.
2. **Explicit residues.** Replace the best point-charge designs with real fragments (NH₄⁺,
   HCOO⁻, H₂O) in a cluster calculation. This measures what charge transfer and Pauli
   repulsion add, and whether point-charge theozymes rank designs correctly.
3. **Design spaces where search is expensive**: 6–8 residues, flexible scaffolds, or the
   exact relaxed barrier as the reward. That is where an amortised, transferable policy
   should beat search. Start from the physics-feature policy.
4. **A capped objective**, with no lowering beyond the gas barrier, so that
   over-catalysis like the NH₃ designs stops looking best.
5. **Response models elsewhere.** QM/MM sampling, solvent configurations and field effects
   all repeat SCFs that differ only in an external potential. The same machinery applies
   unchanged.
