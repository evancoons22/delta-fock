"""Label existing datasets with a second, cheaper level of theory (delta learning).

    uv run relabel.py --basis sto-3g --data ../data/ml/*_6-31g.jsonl

For every geometry in `<prefix>.jsonl` this writes one line to `<prefix>.low.jsonl`
with the RHF energy and gradient in the cheap basis. `train_surrogate.py --delta`
then learns only the *difference* between the two levels.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from chemrl.oracle import HFOracle


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True, help="dataset prefixes or .jsonl files")
    p.add_argument("--basis", default="sto-3g")
    p.add_argument("--chunk", type=int, default=64)
    args = p.parse_args()
    for prefix in args.data:
        prefix = prefix.removesuffix(".jsonl")
        if prefix.endswith(".low"):
            continue
        out = Path(prefix + ".low.jsonl")
        if out.exists():
            continue
        meta = json.loads(Path(prefix + ".meta.json").read_text())
        pos = torch.tensor([json.loads(l)["pos"] for l in open(prefix + ".jsonl")], dtype=torch.float64)
        hf = HFOracle(meta["z"], args.basis, meta["charge"])
        t, lines = time.time(), []
        for chunk in pos.split(args.chunk):
            e, g, ok = hf(chunk)
            lines += [json.dumps({"energy": e[i].item(), "grad": g[i].tolist(), "ok": bool(ok[i])})
                      for i in range(len(chunk))]
        out.write_text("\n".join(lines) + "\n")
        meta["low_basis"] = args.basis
        meta["low_seconds_per_evaluation"] = (time.time() - t) / len(pos)
        Path(prefix + ".meta.json").write_text(json.dumps(meta, indent=2))
        print(f"{prefix}: {len(pos)} geometries, {1e3 * meta['low_seconds_per_evaluation']:.1f} ms each "
              f"({args.basis}) vs {1e3 * meta['seconds_per_evaluation']:.1f} ms", flush=True)
        hf.close()


if __name__ == "__main__":
    main()
