"""Experiment 4: first-pass geometries for molecules the models have never seen.

    uv run evaluate_transfer.py --surrogate runs/transfer2/direct_s*.pt \
        --delta runs/transfer2/delta_s0.pt --data ../data/ml/{acetone,...}_6-31g

Each method produces a first-pass geometry without touching the expensive level of
theory, then hands it (and an inverse-Hessian guess) to the Rust BFGS optimiser at
that level. Compared per start geometry:

  bfgs    no first pass. The conventional baseline.
  ml      relax on the neural surrogate alone (ensemble mean if several checkpoints).
  low     relax with Hartree-Fock in a small basis. No learning: the classic
          multi-level trick, and the baseline any learned method has to beat.
  delta   relax on small-basis Hartree-Fock + a network trained on the difference
          between the two levels (delta learning).

Reported: how far above the true minimum each first pass lands, the number of
expensive evaluations BFGS then needs, and total wall time including the first pass.
With several --surrogate checkpoints it also reports whether their disagreement
predicts their error (`--pointwise` adds more molecules to that test for free).
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from chemrl import data, schnet
from chemrl.optim import bfgs, inverse_hessian
from chemrl.oracle import HFOracle
from chemrl.schnet import pair_geometry

KCAL, ANGSTROM = 627.509474, 0.52917721092


def distance_rmsd(a, b):
    """RMS difference between the interatomic distance matrices of two geometries,
    in angstrom. Zero iff the structures coincide (up to rotation / reflection)."""
    da, db = pair_geometry(a[None])[0], pair_geometry(b[None])[0]
    n = a.shape[0]
    return ((da - db).pow(2).sum() / (n * (n - 1))).sqrt().item() * ANGSTROM


def spearman(x, y):
    rank = lambda v: torch.tensor(v).argsort().argsort().double()
    return torch.corrcoef(torch.stack([rank(x), rank(y)]))[0, 1].item()


def everything(splits):
    return {k: (splits["train"][k] if k == "z" else torch.cat([s[k] for s in splits.values()]))
            for k in splits["train"]}


def pointwise(model, name, every, held_out):
    """Force error and ensemble disagreement on labelled distorted geometries."""
    z = every["z"]
    _, g = model.energy_and_grad(z, every["pos"])
    err = (g - every["grad"]).abs().mean((1, 2))
    row = {"held_out": held_out, "atoms": len(z), "force_mae": err.mean().item(),
           "force_scale": every["grad"].abs().mean().item(), "error": err.tolist()}
    line = f"  {name:14s} {'held out' if held_out else 'training':8s} force MAE {row['force_mae']:.2e} Eh/bohr"
    if isinstance(model, schnet.Ensemble) and len(model.models) > 1:
        std = model.force_std(z, every["pos"])
        row.update(force_std=std.mean().item(), std=std.tolist())
        line += f"   ensemble spread {row['force_std']:.2e}   ratio {row['force_mae'] / row['force_std']:.1f}"
    print(line, flush=True)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True, help="held-out dataset prefixes")
    p.add_argument("--surrogate", nargs="+", default=["runs/transfer/surrogate.pt"])
    p.add_argument("--delta", nargs="*", default=[], help="delta-model checkpoints")
    p.add_argument("--low-basis", default="sto-3g")
    p.add_argument("--pointwise", nargs="*", default=[],
                   help="training-molecule prefixes: test split used for the uncertainty check only")
    p.add_argument("--n", type=int, default=3, help="start geometries per molecule")
    p.add_argument("--gtol", type=float, default=1e-4)
    p.add_argument("--out", default="runs/transfer/transfer.json")
    args = p.parse_args()
    model = schnet.load_ensemble(args.surrogate)
    delta = schnet.load_ensemble(args.delta) if args.delta else None
    med = statistics.median
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # ---- 1. accuracy and uncertainty on labelled geometries (no new HF) ----------
    print("Surrogate force error on labelled geometries:")
    points = {}
    for prefix in args.pointwise:
        splits, _ = data.load(prefix)
        points[data.name(prefix)] = pointwise(model, data.name(prefix), data.subset(splits["test"], 40), False)
    for prefix in args.data:
        points[data.name(prefix)] = pointwise(model, data.name(prefix), everything(data.load(prefix)[0]), True)
    if all("std" in r for r in points.values()) and len(points) > 2:
        print(f"  does spread predict error?  Spearman rank correlation: "
              f"{spearman([r['force_std'] for r in points.values()], [r['force_mae'] for r in points.values()]):.2f} "
              f"across {len(points)} molecules, "
              f"{spearman(sum((r['std'] for r in points.values()), []), sum((r['error'] for r in points.values()), [])):.2f} "
              f"across all geometries")
    results = {"pointwise": points, "molecules": {}}

    # ---- 2. first pass + expensive optimisation ---------------------------------
    for prefix in args.data:
        name = data.name(prefix)
        splits, meta = data.load(prefix)
        every = everything(splits)
        z, e_ref = every["z"], meta["reference_energy"]
        ref_pos = torch.tensor(meta["reference_pos"], dtype=torch.float64)
        hf = HFOracle(z, meta["basis"], meta["charge"])
        low = HFOracle(z, args.low_basis, meta["charge"])

        def low_fn(x):
            e, g, ok = low(x[None], [0])
            if not ok[0]:
                raise RuntimeError("low-level SCF failed")
            return e[0], g[0]

        def ml_fn(x):
            e, g = model.energy_and_grad(z, x[None])
            return e[0], g[0]

        def delta_fn(x):
            (e, g), (de, dg) = low_fn(x), delta.energy_and_grad(z, x[None])
            return e + de[0], g + dg[0]

        def first_pass(method, start):
            """-> geometry, inverse Hessian seed, extra info. No expensive evaluations."""
            if method == "bfgs":
                return start, None, {}
            before = low.evaluations
            r = bfgs({"ml": ml_fn, "low": low_fn, "delta": delta_fn}[method], start, gtol=args.gtol)
            info = {"first_pass_steps": r["evals"], "low_evals": low.evaluations - before}
            if method == "ml":
                # The surrogate's exact Hessian is cheap, and better than the BFGS estimate.
                r["hinv"] = inverse_hessian(model, z, r["pos"])
                if len(model.models) > 1:
                    info["force_std"] = model.force_std(z, r["pos"][None]).item()
            return r["pos"], r["hinv"], info

        methods = ["bfgs", "ml", "low"] + (["delta"] if delta else [])
        print(f"\n=== {name}: {len(z)} atoms, {meta['seconds_per_evaluation']:.2f} s per {meta['basis']} evaluation ===")
        order = every["sigma"].argsort()
        picks = order[torch.linspace(len(order) // 3, len(order) - 1, args.n).long()]
        starts = []
        for i in picks.tolist():
            start = every["pos"][i]
            s = {"sigma": every["sigma"][i].item(),
                 "start_energy": (every["energy"][i].item() - e_ref) * KCAL}
            line = f"  sigma {s['sigma']:.2f}, start {s['start_energy']:6.1f} kcal/mol above the minimum"
            for method in methods:
                t = time.time()
                try:
                    x, hinv, info = first_pass(method, start)
                    t_first = time.time() - t
                    r = hf.optimize(x, hinv=hinv, gtol=args.gtol)
                    info.update(evals=r["evaluations"] if r["converged"] else None,
                                seconds=time.time() - t, first_pass_seconds=t_first,
                                final_energy=(r["energy"] - e_ref) * KCAL)
                    if method != "bfgs":
                        e, g, _ = hf(x[None])  # diagnostic only, not charged
                        info.update(energy=(e[0].item() - e_ref) * KCAL, gmax=g.abs().max().item(),
                                    rmsd=distance_rmsd(x, ref_pos))
                except RuntimeError as err:
                    info = {"evals": None, "error": str(err)}
                s[method] = info
                line += f"\n    {method:5s} "
                if "energy" in info:
                    line += f"first pass lands {info['energy']:6.2f} kcal/mol up ({info['first_pass_seconds']:5.1f} s), then "
                line += f"{info['evals']} evaluations, {info.get('seconds', float('nan')):6.1f} s total"
            print(line, flush=True)
            starts.append(s)
        results["molecules"][name] = {"atoms": len(z), "starts": starts}
        hf.close()
        low.close()
        out.write_text(json.dumps(results, indent=2))

    print(f"\nMedians over starts. 'up' = kcal/mol above the true minimum after the first pass;"
          f" 'evals' = expensive evaluations; 's' = total wall seconds.")
    cols = [m for m in ("bfgs", "ml", "low", "delta") if any(m in s for r in results["molecules"].values() for s in r["starts"])]
    print(f"{'molecule':15s} atoms  start up  " + "  ".join(f"{m:>5s}: up  evals     s" for m in cols))
    for name, row in results["molecules"].items():
        cell = lambda m, k: med([s[m][k] for s in row["starts"] if s[m].get(k) is not None] or [float("nan")])
        print(f"{name:15s} {row['atoms']:4d}  {med(s['start_energy'] for s in row['starts']):8.1f}  " + "  ".join(
            f"{'' if m == 'bfgs' else format(cell(m, 'energy'), '9.2f'):>9s} {cell(m, 'evals'):6.1f} {cell(m, 'seconds'):5.0f}"
            for m in cols))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
