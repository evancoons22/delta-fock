"""Run DeltaFockNet inference on all test geometries of a dataset and save predicted F matrices.

Run from ml/:
    uv run python -m delta_fock.predict \
        --ckpt runs/delta_fock_pbe_gwh_phys.pt \
        --data ../data/ml/delta_fock_pbe_def2svp.npz \
        --out runs/pred_pbe_gwh_phys.npz
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .equiv import DeltaFockNet


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, weights_only=False)
    cfg = ckpt["config"]
    shells = {int(k): v for k, v in cfg["element_shells"].items()}
    net = DeltaFockNet(
        shells,
        hidden=cfg["hidden"],
        n_layers=cfg["n_layers"],
        cutoff=cfg["cutoff"],
        v_head=cfg["v_head"],
        rank=cfg["rank"],
        use_ln=cfg.get("use_ln", False),
        use_phys_in=cfg.get("use_phys_in", False),
    ).eval()
    net.load_state_dict(ckpt["state"])

    raw = np.load(args.data, allow_pickle=False)
    meta = json.loads(str(raw["meta_json"]))
    base_key = {"gwh": "f_gwh", "minao": "f_minao", "df_j0": "f_dfj0", "df_jxc0": "f_dfjxc0", "direct": None}[cfg["base"]]

    save_dict = {
        "meta_json": np.array(json.dumps({**meta, "ckpt_config": cfg})),
    }
    test_entries = [e for e in meta["entries"] if e["split"] == "test"]
    times = {}
    if test_entries:
        # Warm-up inference
        i0 = test_entries[0]["idx"]
        fb0 = torch.from_numpy(raw[f"{base_key}_{i0}"]).float() if base_key else torch.zeros_like(torch.from_numpy(raw[f"f_scf_{i0}"]).float())
        sm0 = torch.from_numpy(raw[f"s_{i0}"]).float()
        if net.use_phys_in:
            _ = net(torch.from_numpy(raw[f"z_{i0}"]).long(), torch.from_numpy(raw[f"pos_{i0}"]).float(), fb0, sm0)
        else:
            _ = net(torch.from_numpy(raw[f"z_{i0}"]).long(), torch.from_numpy(raw[f"pos_{i0}"]).float())

        # Group test entries by molecule (name + atomic numbers) so identical-topology
        # geometries share one batched forward pass.
        groups: dict[tuple[str, tuple[int, ...]], list[int]] = {}
        for e in test_entries:
            i = e["idx"]
            key = (e.get("name", ""), tuple(int(x) for x in raw[f"z_{i}"].tolist()))
            groups.setdefault(key, []).append(i)

        for idxs in groups.values():
            z = torch.from_numpy(raw[f"z_{idxs[0]}"]).long()
            pos = torch.from_numpy(np.stack([raw[f"pos_{i}"] for i in idxs])).float()
            f_bases = [
                raw[f"{base_key}_{i}"] if base_key else np.zeros_like(raw[f"f_scf_{i}"])
                for i in idxs
            ]
            t0 = time.perf_counter()
            if net.use_phys_in:
                fb = torch.from_numpy(np.stack(f_bases)).float()
                sm = torch.from_numpy(np.stack([raw[f"s_{i}"] for i in idxs])).float()
                df_batch = net(z, pos, fb, sm).double().numpy()
            else:
                df_batch = net(z, pos).double().numpy()
            dt_per_geom = (time.perf_counter() - t0) / len(idxs)
            for k, i in enumerate(idxs):
                f_pred = f_bases[k] + df_batch[k]
                f_pred = 0.5 * (f_pred + f_pred.T)
                save_dict[f"f_pred_{i}"] = f_pred
                times[str(i)] = dt_per_geom

    save_dict["infer_times_json"] = np.array(json.dumps(times))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **save_dict)
    mean_ms = 1e3 * float(np.mean(list(times.values()))) if times else 0.0
    print(f"Predicted {len(test_entries)} test geometries -> {args.out} (mean inference {mean_ms:.2f} ms)")


if __name__ == "__main__":
    main()
