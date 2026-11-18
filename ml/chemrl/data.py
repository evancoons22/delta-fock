"""Load datasets written by `cargo run --release --bin gen_dataset`."""

import json
from pathlib import Path

import torch


def load(prefix):
    """Return (splits, meta). `splits[name]` has z (N,), pos (M,N,3), energy (M,),
    grad (M,N,3) and sigma (M,) for name in train / test / ood."""
    prefix = str(prefix)
    meta = json.loads(Path(prefix + ".meta.json").read_text())
    rows = {}
    with open(prefix + ".jsonl") as f:
        for line in f:
            r = json.loads(line)
            rows.setdefault(r["split"], []).append(r)
    z = torch.tensor(meta["z"])
    splits = {
        name: {
            "z": z,
            "pos": torch.tensor([r["pos"] for r in rs], dtype=torch.float64),
            "energy": torch.tensor([r["energy"] for r in rs], dtype=torch.float64),
            "grad": torch.tensor([r["grad"] for r in rs], dtype=torch.float64),
            "sigma": torch.tensor([r["sigma"] for r in rs], dtype=torch.float64),
        }
        for name, rs in rows.items()
    }
    return splits, meta
