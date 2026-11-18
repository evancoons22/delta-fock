"""Experiment 1 (supervised): fit a SchNet potential to Hartree-Fock energies and forces.

One molecule (all-pairs model, as used by the RL environment):

    uv run train_surrogate.py --data ../data/ml/h2o_6-31g --out runs/h2o_6-31g/surrogate.pt

Many molecules, one model (local model with a cutoff, for transfer to unseen molecules):

    uv run train_surrogate.py --data ../data/ml/{h2,hf,...}_6-31g --cutoff 7 \
        --max-train 800 --out runs/transfer/surrogate.pt

Add --delta to learn the difference to a cheaper level of theory instead (after
`relabel.py`), and --seed to train the members of an ensemble.

Reports energy / force errors per molecule on the held-out test split, and on the
out-of-distribution split (larger distortions than anything in training) if present.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from chemrl import data, schnet

KCAL = 627.509474


def errors(model, split):
    e, g = model.energy_and_grad(split["z"], split["pos"])
    return {"energy_mae": (e - split["energy"]).abs().mean().item(),
            "force_mae": (g - split["grad"]).abs().mean().item(),
            "force_max": (g - split["grad"]).abs().max().item()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", default=["../data/ml/h2o_6-31g"])
    p.add_argument("--out", default="runs/h2o_6-31g/surrogate.pt")
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--cutoff", type=float, default=0.0, help="bohr; 0 = all pairs interact")
    p.add_argument("--force-weight", type=float, default=10.0)
    p.add_argument("--max-train", type=int, default=0, help="cap on training points per molecule")
    p.add_argument("--delta", action="store_true",
                   help="learn the correction to the cheap level written by relabel.py")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)

    names = [data.name(d) for d in args.data]
    loaded = [data.load(d, delta=args.delta) for d in args.data]
    trains = [data.subset(splits["train"], args.max_train) for splits, _ in loaded]
    sizes = [len(t["pos"]) for t in trains]

    model = schnet.SchNet(hidden=args.hidden, n_layers=args.layers, cutoff=args.cutoff or None)
    model.set_normalisation(trains)
    scale = model.scale.item()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Each batch holds geometries of one molecule, so no padding is needed.
    n_batches = sum((n + args.batch - 1) // args.batch for n in sizes)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * n_batches, eta_min=args.lr / 100)

    print(f"{len(trains)} molecules, {sum(sizes)} training geometries, "
          f"{sum(p.numel() for p in model.parameters())} parameters")
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        batches = [(m, idx) for m, n in enumerate(sizes) for idx in torch.randperm(n).split(args.batch)]
        for b in torch.randperm(len(batches)).tolist():
            m, idx = batches[b]
            t = trains[m]
            e, g = model.energy_and_grad(t["z"], t["pos"][idx], create_graph=True)
            # Energy error per sqrt(atom) and force error per component, both in units
            # of the energy spread, so molecules of different size weigh alike.
            loss = ((e - t["energy"][idx]) / scale).pow(2).mean() / len(t["z"]) \
                + args.force_weight * ((g - t["grad"][idx]) / scale).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if epoch % 25 == 0 or epoch == args.epochs:
            te = [errors(model, splits["test"]) for splits, _ in loaded]
            print(f"epoch {epoch:4d}  {time.time() - t0:6.0f} s  test energy MAE "
                  f"{sum(x['energy_mae'] for x in te) / len(te):.2e} Eh  force MAE "
                  f"{sum(x['force_mae'] for x in te) / len(te):.2e} Eh/bohr (mean over molecules)", flush=True)

    report = {"molecules": names, "n_train": sizes, "train_seconds": time.time() - t0,
              "epochs": args.epochs, "test": {}, "ood": {}}
    for name, (splits, _) in zip(names, loaded):
        for kind in ("test", "ood"):
            if kind not in splits:
                continue
            r = report[kind][name] = errors(model, splits[kind])
            print(f"{name:13s} {kind:4s} energy MAE {r['energy_mae']:.2e} Eh ({r['energy_mae'] * KCAL:6.3f} kcal/mol)"
                  f"   force MAE {r['force_mae']:.2e}  max {r['force_max']:.2e} Eh/bohr")
    splits, meta = loaded[0]
    t = time.time()
    for _ in range(20):
        model.energy_and_grad(splits["test"]["z"], splits["test"]["pos"][:1])
    report["inference_seconds"] = (time.time() - t) / 20
    report["hf_seconds"] = meta["seconds_per_evaluation"]
    print(f"{names[0]}: inference {1e3 * report['inference_seconds']:.2f} ms per energy+forces "
          f"vs {1e3 * report['hf_seconds']:.1f} ms for Hartree-Fock")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.requires_grad_(False)
    schnet.save(model, out, report=report, data=args.data, delta=args.delta)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
