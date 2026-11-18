"""Experiment 3: the benchmark. How many Hartree-Fock evaluations does each method
need to optimise a distorted geometry?

    uv run evaluate.py --surrogate runs/h2o_6-31g/surrogate.pt --policy runs/h2o_6-31g/policy.pt

Every method starts from the same held-out geometries (`test`: same distortion range
as training, `ood`: larger distortions than anything seen in training) and is charged
one unit per Hartree-Fock energy+gradient evaluation, including the first.

  bfgs              the chem-rs BFGS optimiser. The conventional baseline.
  bfgs+hess         BFGS, inverse Hessian seeded from the surrogate at the start point.
  preopt+bfgs       minimise on the surrogate (free), then BFGS on HF from there.
  preopt+bfgs+hess  both: surrogate minimum as start, surrogate Hessian as seed.
  rl                the PPO policy stepping directly on HF.
  preopt+rl         surrogate minimum as start, then the policy.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from chemrl import data, schnet
from chemrl.env import GeomOptEnv
from chemrl.oracle import HFOracle
from chemrl.policy import Policy, evals_to_reach, rollout


K0 = 0.5  # default force constant of the Rust BFGS, used for the modes the surrogate cannot supply


def inverse_hessian(model, z, pos, floor=0.02):
    """Positive-definite inverse of the surrogate Hessian. The six translation /
    rotation modes (and any negative curvature) are replaced by the default K0."""
    lam, vec = torch.linalg.eigh(model.hessian(z, pos))
    lam = torch.where(lam < floor, torch.full_like(lam, K0), lam)
    return (vec / lam) @ vec.T


def surrogate_minimum(model, z, pos, max_step=0.3, tol=1e-8, max_iter=100):
    """Newton's method on the surrogate surface. Costs no HF evaluations."""
    for _ in range(max_iter):
        _, g = model.energy_and_grad(z, pos[None])
        if g.abs().max() < tol:
            break
        dx = -(inverse_hessian(model, z, pos) @ g.reshape(-1)).view_as(pos)
        pos = pos + dx * min(1.0, max_step / dx.norm(dim=-1).max().item())
    return pos


def summarise(name, evals, seconds, n):
    ok = [e for e in evals if e is not None]
    row = {"method": name, "converged": len(ok) / n,
           "mean": statistics.mean(ok) if ok else float("nan"),
           "median": statistics.median(ok) if ok else float("nan"),
           "max": max(ok) if ok else None, "seconds_per_start": seconds / n}
    print(f"  {name:18s} converged {row['converged']:5.0%}   HF evals: mean {row['mean']:5.2f}  "
          f"median {row['median']:4.1f}  max {row['max']}   {1e3 * row['seconds_per_start']:7.1f} ms/start")
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="../data/ml/h2o_6-31g")
    p.add_argument("--surrogate", default="runs/h2o_6-31g/surrogate.pt")
    p.add_argument("--policy", default="runs/h2o_6-31g/policy.pt")
    p.add_argument("--n", type=int, default=100, help="start geometries per split")
    p.add_argument("--gtol", type=float, nargs="+", default=[1e-3, 1e-4, 1e-5])
    p.add_argument("--max-steps", type=int, default=30)
    p.add_argument("--out", default="runs/h2o_6-31g/benchmark.json")
    args = p.parse_args()

    splits, meta = data.load(args.data)
    z = splits["train"]["z"]
    ref_pos = torch.tensor(meta["reference_pos"], dtype=torch.float64)
    hf = HFOracle(z, meta["basis"], meta["charge"])
    model, _ = schnet.load(args.surrogate)
    policy = None
    if Path(args.policy).exists():
        ckpt = torch.load(args.policy, weights_only=False)
        policy = Policy(hidden=ckpt["hidden"])
        policy.load_state_dict(ckpt["state"])

    results = {}
    for split in ("test", "ood"):
        starts = splits[split]["pos"][: args.n]
        n = len(starts)
        t = time.time()
        pre = torch.stack([surrogate_minimum(model, z, x) for x in starts])
        preopt_seconds = time.time() - t
        _, g_pre, _ = hf(pre)
        print(f"\n=== {split}: {n} starts, sigma {splits[split]['sigma'][:n].min():.2f}-"
              f"{splits[split]['sigma'][:n].max():.2f} bohr, start max|g| median "
              f"{splits[split]['grad'][:n].abs().amax((1, 2)).median():.1e} ===")
        print(f"  surrogate minima: HF max|g| median {g_pre.abs().amax((1, 2)).median():.1e}, "
              f"worst {g_pre.abs().max():.1e} Eh/bohr  ({1e3 * preopt_seconds / n:.0f} ms each, 0 HF evals)")

        # Policy rollouts are shared by all tolerances: read the thresholds off the trace.
        traces = {}
        if policy is not None:
            for name, s in (("rl", starts), ("preopt+rl", pre)):
                env = GeomOptEnv(hf, s, ref_pos, gtol=min(args.gtol), max_steps=args.max_steps,
                                 min_ratio=meta["min_ratio"], max_ratio=meta["max_ratio"])
                t = time.time()
                trace, final, _ = rollout(env, policy, torch.arange(n))
                traces[name] = (trace, time.time() - t)

        for gtol in args.gtol:
            print(f" gtol = {gtol:g} Eh/bohr")
            rows = []
            for name, s, seed in (("bfgs", starts, False), ("bfgs+hess", starts, True),
                                  ("preopt+bfgs", pre, False), ("preopt+bfgs+hess", pre, True)):
                t, evals, worst = time.time(), [], 0.0
                for x in s:
                    hinv = inverse_hessian(model, z, x) if seed else None
                    try:
                        r = hf.optimize(x, hinv=hinv, gtol=gtol)
                    except RuntimeError:
                        evals.append(None)
                        continue
                    evals.append(r["evaluations"] if r["converged"] else None)
                    worst = max(worst, abs(r["energy"] - meta["reference_energy"]))
                rows.append(summarise(name, evals, time.time() - t, n))
                rows[-1]["worst_energy_error"] = worst
            for name, (trace, seconds) in traces.items():
                rows.append(summarise(name, [evals_to_reach(tr, gtol) for tr in trace], seconds, n))
            results[f"{split}/gtol={gtol:g}"] = rows

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
