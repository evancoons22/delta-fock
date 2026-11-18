"""Load datasets written by `cargo run --release --bin gen_dataset`."""

import json
from pathlib import Path

import torch


def load(prefix, delta=False):
    """Return (splits, meta). `splits[name]` has z (N,), pos (M,N,3), energy (M,),
    grad (M,N,3) and sigma (M,) for name in train / test / ood.

    With `delta`, energy and grad are the *difference* between the dataset's level of
    theory and the cheap one written by `relabel.py` (high minus low). Geometries
    where the cheap calculation failed are dropped."""
    prefix = str(prefix)
    meta = json.loads(Path(prefix + ".meta.json").read_text())
    rows = {}
    low = open(prefix + ".low.jsonl") if delta else None
    with open(prefix + ".jsonl") as f:
        for line in f:
            r = json.loads(line)
            if low:
                lo = json.loads(low.readline())
                if not lo["ok"]:
                    continue
                r["energy"] -= lo["energy"]
                r["grad"] = [[a - b for a, b in zip(ga, gb)] for ga, gb in zip(r["grad"], lo["grad"])]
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


def name(prefix):
    """'../data/ml/h2o_6-31g' -> 'h2o'."""
    return str(prefix).rsplit("/", 1)[-1].rsplit("_", 1)[0]


def subset(split, n):
    """The first n geometries of a split (all of them if n is 0)."""
    return {k: (v if k == "z" or not n else v[:n]) for k, v in split.items()}
