"""Experiment 4: does a surrogate trained on small molecules give a useful *first
pass* on molecules it has never seen, including larger ones?

    uv run evaluate_transfer.py --surrogate runs/transfer/surrogate.pt \
        --data ../data/ml/{ch3nh2,ethanol,...}_6-31g

For each held-out molecule, starting from distorted geometries:

  1. relax on the surrogate alone (no Hartree-Fock at all), and measure with
     Hartree-Fock how good the result is: energy above the true minimum, residual
     gradient, and how far the structure is from the true minimum;
  2. count Hartree-Fock evaluations for BFGS from the raw start, from the relaxed
     structure, and from the relaxed structure with the surrogate Hessian as seed.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from chemrl import data, schnet
from chemrl.optim import inverse_hessian, surrogate_minimum
from chemrl.oracle import HFOracle
from chemrl.schnet import pair_geometry

KCAL, ANGSTROM = 627.509474, 0.52917721092


def distance_rmsd(a, b):
    """RMS difference between the interatomic distance matrices of two geometries,
    in angstrom. Zero iff the structures coincide (up to rotation / reflection)."""
    da, db = pair_geometry(a[None])[0], pair_geometry(b[None])[0]
    n = a.shape[0]
    return ((da - db).pow(2).sum() / (n * (n - 1))).sqrt().item() * ANGSTROM


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True, help="held-out dataset prefixes")
    p.add_argument("--surrogate", default="runs/transfer/surrogate.pt")
    p.add_argument("--n", type=int, default=4, help="start geometries per molecule")
    p.add_argument("--gtol", type=float, default=1e-4)
    p.add_argument("--out", default="runs/transfer/transfer.json")
    args = p.parse_args()
    model, _ = schnet.load(args.surrogate)
    med = statistics.median

    results = {}
    for prefix in args.data:
        name = data.name(prefix)
        splits, meta = data.load(prefix)
        every = {k: (splits["train"][k] if k == "z" else
                     torch.cat([s[k] for s in splits.values()])) for k in splits["train"]}
        z, e_ref = every["z"], meta["reference_energy"]
        ref_pos = torch.tensor(meta["reference_pos"], dtype=torch.float64)

        # Pointwise accuracy. A constant energy offset is irrelevant for geometry.
        e, g = model.energy_and_grad(z, every["pos"])
        de = e - every["energy"]
        row = {"atoms": len(z), "force_mae": (g - every["grad"]).abs().mean().item(),
               "force_scale": every["grad"].abs().mean().item(),
               "energy_mae_shifted": (de - de.mean()).abs().mean().item(), "starts": []}
        print(f"\n=== {name}: {len(z)} atoms, {1e3 * meta['seconds_per_evaluation']:.0f} ms per HF evaluation ===")
        print(f"  surrogate on {len(every['pos'])} distorted geometries: force MAE {row['force_mae']:.2e} Eh/bohr "
              f"(typical |force| {row['force_scale']:.2e}), energy MAE {row['energy_mae_shifted'] * KCAL:.2f} kcal/mol "
              f"after removing a constant offset")

        hf = HFOracle(z, meta["basis"], meta["charge"])
        # Spread the starts over the sampled distortion sizes.
        order = every["sigma"].argsort()
        picks = order[torch.linspace(len(order) // 3, len(order) - 1, args.n).long()]
        for i in picks.tolist():
            start = every["pos"][i]
            t = time.time()
            pre = surrogate_minimum(model, z, start)
            seconds = time.time() - t
            e_pre, g_pre, ok = hf(pre[None])
            s = {"sigma": every["sigma"][i].item(), "preopt_seconds": seconds,
                 "start_energy": (every["energy"][i].item() - e_ref) * KCAL,
                 "start_gmax": every["grad"][i].abs().max().item(),
                 "start_rmsd": distance_rmsd(start, ref_pos)}
            if not ok[0]:
                s["failed"] = "SCF failed at the surrogate minimum"
            else:
                s.update(pre_energy=(e_pre[0].item() - e_ref) * KCAL, pre_gmax=g_pre.abs().max().item(),
                         pre_rmsd=distance_rmsd(pre, ref_pos))
                for key, x, hinv in (("bfgs", start, None), ("pre_bfgs", pre, None),
                                     ("pre_bfgs_hess", pre, inverse_hessian(model, z, pre))):
                    try:
                        r = hf.optimize(x, hinv=hinv, gtol=args.gtol)
                        s[key] = r["evaluations"] if r["converged"] else None
                        s[key + "_energy"] = (r["energy"] - e_ref) * KCAL
                    except RuntimeError as err:
                        s[key] = None
                        s[key + "_error"] = str(err)
            row["starts"].append(s)
            print(f"  sigma {s['sigma']:.2f}: E-Emin {s['start_energy']:7.2f} -> {s.get('pre_energy', float('nan')):6.2f} kcal/mol, "
                  f"max|g| {s['start_gmax']:.1e} -> {s.get('pre_gmax', float('nan')):.1e}, "
                  f"dist-RMSD {s['start_rmsd']:.3f} -> {s.get('pre_rmsd', float('nan')):.3f} A | HF evals: "
                  f"bfgs {s.get('bfgs')}, pre-opt+bfgs {s.get('pre_bfgs')}, +hess {s.get('pre_bfgs_hess')}", flush=True)
        results[name] = row
        hf.close()
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))

    print(f"\n{'molecule':13s} atoms  E-Emin kcal/mol   dist-RMSD A      HF evaluations (median)")
    print(f"{'':13s}        start -> first   start -> first   bfgs  pre+bfgs  pre+bfgs+hess")
    for name, row in results.items():
        ok = [s for s in row["starts"] if "pre_energy" in s]
        cnt = lambda k: med([s[k] for s in ok if s.get(k) is not None] or [float("nan")])
        print(f"{name:13s} {row['atoms']:4d}  {med(s['start_energy'] for s in ok):6.1f} -> {med(s['pre_energy'] for s in ok):5.2f}"
              f"   {med(s['start_rmsd'] for s in ok):.3f} -> {med(s['pre_rmsd'] for s in ok):.3f}"
              f"   {cnt('bfgs'):5.1f}  {cnt('pre_bfgs'):7.1f}  {cnt('pre_bfgs_hess'):9.1f}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
