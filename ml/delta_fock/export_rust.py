"""Export a trained DeltaFockNet PyTorch checkpoint (.pt) to delta-fock native binary format (.dfnet).

Binary layout:
  [0..8]               magic b"DFNET001"
  [8..12]              u32 little-endian JSON header length
  [12..12+header_len]  UTF-8 JSON header: {"config": {...}, "tensors": [{"name", "shape", "offset", "len"}]}
  [12+header_len..]    contiguous little-endian float32 tensor payload

Run from ml/:
    uv run python -m delta_fock.export_rust \
        --ckpt runs/delta_fock_b3lyp_rings_dfjxc0.pt \
        --out runs/delta_fock_b3lyp_rings_dfjxc0.dfnet
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch

from .equiv import DeltaFockNet


def export_checkpoint(ckpt_path: Path, out_path: Path):
    ckpt = torch.load(ckpt_path, weights_only=False)
    cfg = dict(ckpt["config"])
    cfg.setdefault("n_rbf", 24)
    cfg.setdefault("r_min", 0.5)
    # Normalize element_shells keys to strings for JSON
    cfg["element_shells"] = {str(k): list(v) for k, v in cfg["element_shells"].items()}

    state = ckpt["state"]
    tensors_meta = []
    chunks = []
    offset = 0
    for name, tensor in state.items():
        arr = tensor.detach().cpu().contiguous().float().numpy().reshape(-1)
        tensors_meta.append({
            "name": name,
            "shape": list(tensor.shape),
            "offset": offset,
            "len": int(arr.size),
        })
        chunks.append(arr)
        offset += int(arr.size)

    payload = np.concatenate(chunks).astype("<f4")
    header = json.dumps({"config": cfg, "tensors": tensors_meta}, separators=(",", ":")).encode("utf-8")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"DFNET001")
        f.write(struct.pack("<I", len(header)))
        f.write(header)
        f.write(payload.tobytes())
    print(f"Exported {len(tensors_meta)} tensors ({offset:,} f32 params, {out_path.stat().st_size / 1e6:.2f} MB) -> {out_path}")


@torch.no_grad()
def export_parity_fixture(ckpt_path: Path, data_path: Path, names: list[str], out_json: Path):
    """Save reference inputs + PyTorch DeltaFockNet outputs + PyTorch inference timings for Rust parity & speed tests."""
    ckpt = torch.load(ckpt_path, weights_only=False)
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

    raw = np.load(data_path, allow_pickle=False)
    meta = json.loads(str(raw["meta_json"]))
    base_key = {"gwh": "f_gwh", "minao": "f_minao", "df_j0": "f_dfj0", "df_jxc0": "f_dfjxc0", "direct": None}[cfg["base"]]

    selected = []
    wanted = set(names)
    for e in meta["entries"]:
        if e["split"] == "test" and e["geom_idx"] == 0 and e["name"] in wanted:
            selected.append(e)
            wanted.remove(e["name"])

    # Warm-up PyTorch
    i0 = selected[0]["idx"]
    fb0 = torch.from_numpy(raw[f"{base_key}_{i0}"]).float() if base_key else None
    sm0 = torch.from_numpy(raw[f"s_{i0}"]).float()
    _ = net(torch.from_numpy(raw[f"z_{i0}"]).long(), torch.from_numpy(raw[f"pos_{i0}"]).float(), fb0, sm0)

    cases = []
    for e in selected:
        i = e["idx"]
        z = raw[f"z_{i}"]
        pos = raw[f"pos_{i}"]
        f_base = raw[f"{base_key}_{i}"] if base_key else np.zeros_like(raw[f"f_scf_{i}"])
        s_mat = raw[f"s_{i}"]
        # Time PyTorch over 3 runs (1 thread and default threads)
        zt = torch.from_numpy(z).long()
        pt = torch.from_numpy(pos).float()
        fbt = torch.from_numpy(f_base).float()
        smt = torch.from_numpy(s_mat).float()
        t0 = time.perf_counter()
        df_out = net(zt, pt, fbt, smt).double().numpy()
        t_ms = (time.perf_counter() - t0) * 1e3
        cases.append({
            "name": e["name"],
            "n_atoms": int(len(z)),
            "n_ao": int(s_mat.shape[0]),
            "pytorch_ms": round(t_ms, 3),
            "z": [int(x) for x in z],
            "pos_bohr": pos.tolist(),
            "f_base": f_base.tolist(),
            "s_mat": s_mat.tolist(),
            "df_ref": df_out.tolist(),
        })
        print(f"  fixture {e['name']:18s} ({len(z):2d} at, {s_mat.shape[0]:3d} AO): PyTorch={t_ms:6.2f} ms")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"cases": cases}))
    print(f"Wrote parity fixture ({len(cases)} molecules) -> {out_json}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--parity-data", type=Path, default=None)
    p.add_argument("--parity-out", type=Path, default=None)
    p.add_argument("--parity-mols", type=str, nargs="*",
                   default=["dimethyl_ether", "benzene", "uracil", "paracetamol", "aspirin", "alanine_dipeptide", "caffeine"])
    args = p.parse_args()
    export_checkpoint(args.ckpt, args.out)
    if args.parity_data and args.parity_out:
        export_parity_fixture(args.ckpt, args.parity_data, args.parity_mols, args.parity_out)


if __name__ == "__main__":
    main()
