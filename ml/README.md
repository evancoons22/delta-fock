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
| `train_surrogate.py`, `train_policy.py`, `evaluate.py` | The three experiments |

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

## Results (water, RHF/6-31G, 3585 training geometries)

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

## Where to take it

The most promising direction is the hybrid, in this order:

1. **More molecules, one surrogate.** Generate datasets for the other molecules in
   `data/molecules/` and train one model on all but one. The question becomes: how many
   evaluations does pre-opt + seeded BFGS need on the held-out molecule? The model here
   is fully connected and invariant-only, which is complete for a triatomic but not in
   general; a cutoff and an equivariant architecture (PaiNN) are the upgrades to make.
2. **Active learning instead of a fixed dataset.** `evaluate.py` already evaluates
   Hartree–Fock at each surrogate minimum. Feeding those points back into training
   targets exactly the region that decides whether one confirming evaluation is
   enough, and should cut the dataset by a large factor.
3. **RL where curvature is not enough.** The policy is per-atom and per-pair, so the
   same weights apply to any molecule. Its natural niche is far-from-equilibrium starts
   and transition-state-like regions, where a quadratic model is wrong. Train it across
   molecules on the multi-molecule surrogate, with lower `--gtol` so it practises the
   end game.
