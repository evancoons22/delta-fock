"""Experiment 1 (supervised): fit a SchNet potential to Hartree-Fock energies and forces.

    uv run train_surrogate.py --data ../data/ml/h2o_6-31g --out runs/h2o_6-31g/surrogate.pt

Reports energy / force errors on the in-distribution test split and on the
out-of-distribution split (larger distortions than anything in training).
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
    p.add_argument("--data", default="../data/ml/h2o_6-31g")
    p.add_argument("--out", default="runs/h2o_6-31g/surrogate.pt")
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--force-weight", type=float, default=10.0)
    p.add_argument("--n-train", type=int, default=0, help="use only the first N training points")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)

    splits, meta = data.load(args.data)
    train = splits["train"]
    if args.n_train:
        train = {k: (v if k == "z" else v[: args.n_train]) for k, v in train.items()}
    z, n = train["z"], len(train["pos"])

    model = schnet.SchNet(hidden=args.hidden, n_layers=args.layers)
    model.set_normalisation(train["energy"])
    scale = model.scale.item()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps = args.epochs * ((n + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=args.lr / 100)

    print(f"{n} training geometries, {sum(p.numel() for p in model.parameters())} parameters")
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        for idx in torch.randperm(n).split(args.batch):
            e, g = model.energy_and_grad(z, train["pos"][idx], create_graph=True)
            # Both terms in units of the energy spread, so the weights are comparable.
            loss = ((e - train["energy"][idx]) / scale).pow(2).mean() \
                + args.force_weight * ((g - train["grad"][idx]) / scale).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if epoch % 25 == 0 or epoch == args.epochs:
            te = errors(model, splits["test"])
            print(f"epoch {epoch:4d}  {time.time() - t0:6.0f} s  test energy MAE {te['energy_mae']:.2e} Eh"
                  f"  force MAE {te['force_mae']:.2e} Eh/bohr", flush=True)

    report = {"n_train": n, "train_seconds": time.time() - t0, "epochs": args.epochs}
    for name in ("test", "ood"):
        report[name] = errors(model, splits[name])
        r = report[name]
        print(f"{name:5s} energy MAE {r['energy_mae']:.2e} Eh ({r['energy_mae'] * KCAL:.3f} kcal/mol)"
              f"   force MAE {r['force_mae']:.2e}  max {r['force_max']:.2e} Eh/bohr")
    t = time.time()
    for _ in range(20):
        model.energy_and_grad(z, splits["test"]["pos"][:1])
    report["inference_seconds"] = (time.time() - t) / 20
    report["hf_seconds"] = meta["seconds_per_evaluation"]
    print(f"inference {1e3 * report['inference_seconds']:.2f} ms per energy+forces "
          f"vs {1e3 * report['hf_seconds']:.1f} ms for Hartree-Fock")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.requires_grad_(False)
    schnet.save(model, out, report=report, data=args.data)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
