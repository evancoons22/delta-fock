# Learned potentials and RL geometry optimisation

Can machine learning cut the number of Hartree–Fock evaluations needed to optimise a
geometry? This directory holds three experiments on water / 6-31G that answer it, and
the training setup for the approach that came out ahead.

Everything is in atomic units (bohr, hartree, hartree/bohr).

## Pieces

| Where | What |
|---|---|
| `src/sample.rs`, `src/bin/gen_dataset.rs` | Distorted geometries labelled with RHF energies and analytic gradients |
| `src/bin/oracle_server.rs` | Hartree–Fock over a pipe: batched energy+gradient, and the Rust BFGS (optionally seeded with an inverse Hessian) |
| `chemrl/schnet.py` | SchNet-style potential; forces by autograd |
| `chemrl/oracle.py` | `HFOracle` (Rust) and `SurrogateOracle` (network) behind one interface, both counting evaluations |
| `chemrl/env.py` | The RL environment. Runs on either oracle |
| `chemrl/policy.py` | Equivariant learned-optimiser policy and PPO |
| `chemrl/optim.py` | Surrogate relaxation and Hessian seeding for BFGS |
| `train_surrogate.py`, `train_policy.py`, `evaluate.py` | The three single-molecule experiments |
| `evaluate_transfer.py`, `scripts/gen_ml_datasets.sh` | The held-out-molecule experiment |

## Reproduce

```sh
cargo build --release
cargo run --release --bin gen_dataset -- data/molecules/h2o.xyz 6-31g --out data/ml/h2o_6-31g   # ~2 min
cd ml
uv run train_surrogate.py     # ~6 min on a laptop CPU
uv run train_policy.py --lr 1e-3   # ~17 min; trains on the surrogate, checks on HF every 25 iterations
uv run evaluate.py            # ~10 min; the benchmark table below
```

`gen_dataset` takes any molecule and basis (`--help` for the sampling options); the
scripts take `--data`. cc-pVDZ water costs ~10× more per evaluation.

## The environment

* **State**: atomic numbers, positions, and the energy and forces there.
* **Action**: a displacement for every atom, capped at 0.3 bohr per atom (the same
  trust radius as the BFGS optimiser).
* **Transition**: one oracle evaluation at the new geometry. An episode therefore
  costs `1 + steps` evaluations, directly comparable with BFGS.
* **Ends** when max |dE/dR| < 1e-5 (converged), after 15 steps, or when a geometry is
  unphysical: an interatomic distance outside 0.6–1.7× its equilibrium value, or an
  SCF failure. That costs a penalty. On the surrogate the same rule keeps the policy
  inside the region the surrogate was trained on, so it cannot exploit model errors.
* **Reward**, two variants:
  * `energy`: energy lowered this step (÷ 0.01 Eh) minus 0.2 per step.
  * `log_grad` (default): orders of magnitude of max-gradient removed this step, minus
    0.2 per step.

The policy is not a generic network emitting coordinates. It outputs rotation-invariant
coefficients for vectors that rotate with the molecule (bond directions and forces),
with the overall force magnitude factored out:

```
step_i = (rms|F| / k0) · [ c_i F̂_i + Σ_j ( w_ij r̂_ij + v_ij F̂_j ) ]
```

So it is equivariant by construction, its steps shrink as the forces do (the true
stationary point is a fixed point however imperfect the network), and it starts out as
steepest descent. What PPO learns is a geometry-dependent preconditioner.

## Single-molecule results (water, RHF/6-31G, 3585 training geometries)

**Surrogate.** 62k parameters, 400 epochs.

| Split | Energy MAE | Force MAE |
|---|---|---|
| test (σ ≤ 0.30 bohr, as in training) | 3.0e-5 Eh (0.02 kcal/mol) | 9.3e-5 Eh/bohr |
| ood (σ 0.30–0.45 bohr, never seen) | 6.4e-4 Eh (0.40 kcal/mol) | 1.8e-3 Eh/bohr |

Energy+forces take 1.7 ms against 29.5 ms for Hartree–Fock. The surrogate's own
minimum has a Hartree–Fock gradient of 4.1e-5 Eh/bohr: inside the usual 1e-4
convergence threshold, just outside 1e-5.

**Benchmark.** Mean Hartree–Fock evaluations to converge from 100 held-out starts per
split. Every method converged on every start.

| Method | test 1e-4 | test 1e-5 | ood 1e-4 | ood 1e-5 |
|---|---|---|---|---|
| BFGS (baseline) | 7.69 | 8.69 | 8.78 | 9.65 |
| BFGS, surrogate Hessian seed | 4.81 | 5.63 | 8.55 | 9.39 |
| RL policy | 3.91 | 4.44 | 5.25 | 5.74 |
| surrogate pre-opt → RL policy | 1.00 | 6.00 | 1.00 | 5.96 |
| surrogate pre-opt → BFGS | 1.00 | 4.00 | 1.00 | 4.00 |
| **surrogate pre-opt → BFGS + Hessian seed** | **1.00** | **2.00** | **1.00** | **2.00** |

"1.00" means the single evaluation that confirms the surrogate minimum already
satisfies the threshold.

**Reward comparison.** Same PPO settings, 300 iterations (2.5M surrogate steps), one
seed each.

| Reward | Training episodes converged | Steps per episode | On Hartree–Fock (24 starts) |
|---|---|---|---|
| `log_grad` | 100% | 3.9 | 100% converged, 4.33 evaluations |
| `energy` | 8% | 14.7 (limit 15) | 4% converged |

With `log_grad` the converged fraction goes from 37% at iteration 100 to 100% at 150.
With `energy` it never leaves the level of the untrained policy. Near the minimum the
energy is quadratic in the remaining error, so tightening the gradient from 1e-3 to
1e-5 is worth ~1e-6 Eh of reward: no signal. (One seed and one `energy_scale`; a
differently scaled energy reward was not tried.)

## Reading the results

1. **The surrogate is the lever, RL is not.** Minimising on the surrogate and then
   letting BFGS finish with the surrogate's Hessian needs 2 evaluations where BFGS
   needs 9–10. It is also the simplest method here.
2. **RL works, and transfers.** A policy that never saw a Hartree–Fock calculation
   during training halves the evaluation count on real Hartree–Fock (the forces it is
   fed at test time are exact, so surrogate error does not accumulate). It also
   degrades more gracefully out of distribution than the Hessian seed, which stops
   helping when taken far from the minimum.
3. **The policy is weakest where it matters least to train**: started at the surrogate
   minimum (gradient 4e-5) it needs 5 more steps to reach 1e-5, because training
   episodes end at 1e-5 and it has almost no experience below 1e-4.
4. **This benchmark is amortised, and single-molecule.** The dataset cost 4457
   evaluations; at ~7 saved per optimisation, that pays for itself after ~670 water
   optimisations, which nobody needs. Both models have effectively memorised one
   surface. The numbers show the machinery works; whether it is *useful* depends on
   transfer to molecules that were not in the training set.

## Transfer: one surrogate, unseen and larger molecules

Does a surrogate trained on small molecules give a useful *first pass* at a favourable
geometry for a molecule it has never seen, including bigger ones? This is where a
learned potential could matter most: its cost grows roughly linearly with size, while
Hartree–Fock grows as the fourth power of the basis size.

```sh
./scripts/gen_ml_datasets.sh        # 25 molecules, ~40 min
cd ml
uv run train_surrogate.py --data ../data/ml/{h2,hf,n2,co,nh3,ch4,h2o,hcn,c2h2,co2,h2o2,formaldehyde,ch2nh,ch3f,ethylene,ch3oh,n2h4,c2h6}_6-31g \
    --cutoff 7 --max-train 800 --hidden 96 --layers 4 --epochs 250 --out runs/transfer/surrogate.pt   # ~23 min
uv run evaluate_transfer.py --data ../data/ml/{ch3nh2,formic_acid,formamide,acetonitrile,acetaldehyde,ethanol,propane}_6-31g   # ~45 min
```

**Split.** Train on 18 molecules with at most two heavy atoms (CO₂ excepted), 9039
geometries. Hold out methylamine (same size as training molecules) and six larger
molecules. The model has a 7 bohr cutoff so that atomic energies are local.

**On the training molecules** (held-out geometries): energy MAE 0.01–1.5 kcal/mol,
force MAE 6e-5–3.5e-3 Eh/bohr. Good, though 3–10× worse than the single-molecule model.

**On the held-out molecules.** "First pass" is the geometry obtained by relaxing on the
surrogate alone, with no Hartree–Fock. Medians over 4 distorted starts per molecule;
energies are Hartree–Fock energies above the true minimum; the last three columns are
Hartree–Fock evaluations to converge to 1e-4.

| Molecule | Atoms | Force MAE (Eh/bohr) | Start → first pass (kcal/mol) | BFGS | First pass → BFGS | First pass → BFGS + Hessian seed |
|---|---|---|---|---|---|---|
| methylamine | 7 | 4.3e-3 | 11.1 → 0.32 | 21 | 14 | 5 |
| propane | 11 | 8.1e-3 | 32.2 → 0.62 | 31.5 | 30 | 12.5 |
| ethanol | 9 | 8.3e-3 | 41.5 → 4.3 | 25 | 24.5 | 17 |
| acetaldehyde | 7 | 1.1e-2 | 35.1 → 5.2 | 17.5 | 15 | 7 |
| formamide | 6 | 1.3e-2 | 8.0 → 6.2 | 18 | 19.5 | 13 |
| acetonitrile | 6 | 1.7e-2 | 12.4 → 14.1 | 16 | 11 | 7 |
| formic acid | 5 | 2.0e-2 | 8.3 → 13.1 | 16 | 20 | 15 |

Every optimisation, with or without the first pass, ended at the same Hartree–Fock
minimum.

What this shows:

1. **Size is not the obstacle; chemistry is.** Propane is the largest molecule and
   one of the two best: its first-pass geometry is 0.6 kcal/mol above the true minimum
   and 0.02 Å from it, from starts 6–250 kcal/mol up. It is built from environments the
   model has seen (ethane, methane). The failures are the molecules with functional
   groups absent from training: carboxylic acid, amide, a nitrile next to a methyl.
   There the first pass lands 6–14 kcal/mol up, worse than a mildly distorted start.
2. **A first pass rescues bad starts, and can spoil good ones.** From starts more than
   ~15 kcal/mol above the minimum the surrogate improved the energy in 14 of 15 cases.
   It always goes to *its own* minimum, so a start that is already better than that
   gets worse.
3. **Curvature transfers better than position.** Starting BFGS from the first-pass
   geometry alone barely helps. Adding the surrogate's Hessian cuts evaluations by
   2–4× on four of the seven molecules, even where the geometry itself was mediocre
   (acetaldehyde 17.5 → 7, acetonitrile 16 → 7).
4. **It fails silently.** One ethanol relaxation (largest distortion) wandered to a
   structure 134 kcal/mol above the minimum. Nothing in the surrogate flagged it; only
   the Hartree–Fock check did.
5. **The relaxation is not yet cheap.** It took 10–25 s per molecule here, the price of
   5–10 Hartree–Fock evaluations at this size, because `surrogate_minimum` builds a
   full autograd Hessian every iteration. A gradient-only optimiser would be far
   faster; the model itself evaluates in milliseconds.

Four starts per molecule and one training seed: these are indications, not statistics.

## Where to take it

For large molecules the realistic role is the one tested above: a cheap first pass that
hands Hartree–Fock a sensible geometry and a Hessian. The transfer experiment says what
stands in the way, in order:

1. **Cover the chemistry, not the size.** Add small molecules containing the missing
   groups (formic acid, formamide, acetonitrile, acetaldehyde, ethanol are all small
   enough to label) and hold out new larger ones. If point 1 above is right, errors on
   the larger molecules should fall to the propane level.
2. **Know when not to trust it.** Train 3–5 surrogates with different seeds and use
   their disagreement on forces as an error bar. Refuse the first pass (or fall back to
   Hartree–Fock) when it is large. This directly addresses the silent ethanol failure
   and the "spoils a good start" cases.
3. **Active learning.** `evaluate_transfer.py` already computes Hartree–Fock at every
   surrogate minimum. Feed those points back into training: they are exactly where the
   surrogate is wrong and confident.
4. **A stronger model.** This one sees only distances. An equivariant architecture
   (PaiNN) is the standard upgrade and should need less data for the same accuracy.
5. **A fast relaxer.** Replace the per-iteration Hessian in `surrogate_minimum` with
   L-BFGS, then try a genuinely large molecule (benzene is in `data/molecules/`).
6. **RL across molecules.** The policy is per-atom and per-pair, so the same weights
   apply to any molecule. Train it on the multi-molecule surrogate with a lower
   `--gtol` so it practises the end game, and compare it against the Hessian seed on
   the held-out set.
