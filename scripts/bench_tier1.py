"""Reproducible before/after benchmark for Tier 1 Python optimizations.

Run from ml/:
    uv run python ../scripts/bench_tier1.py --tag before
    uv run python ../scripts/bench_tier1.py --tag after
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ML_DIR = Path(__file__).resolve().parent.parent / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from delta_fock.equiv import DeltaFockNet
from theozyme.search import Actions, anneal, beam, greedy
from theozyme.sites import make_sites


def median_ms(iters: int, fn):
    times = []
    out = None
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return times[iters // 2], out


def bench_theozyme():
    # Synthetic 4-atom substrate (formaldehyde-like) with S=48 sites
    pos_r = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 2.28],
            [1.76, 0.0, -1.10],
            [-1.76, 0.0, -1.10],
        ]
    )
    pos_ts = pos_r + np.array(
        [
            [0.0, 0.0, 0.1],
            [0.0, 0.0, -0.1],
            [0.1, 0.2, 0.0],
            [-0.1, -0.2, 0.0],
        ]
    )
    z = np.array([6, 8, 1, 1])
    sites = make_sites([pos_r, pos_ts], z, n_sites=48, seed=0, epsilon=4.0)
    k = 2 * sites.n
    rng = np.random.default_rng(42)
    lin = rng.normal(0.0, 0.05, size=k)
    a = rng.normal(0.0, 0.01, size=(k, k))
    quad = 0.5 * (a + a.T)
    model = SimpleNamespace(lin=lin, quad=quad, quad_relax=quad)
    acts = Actions(sites, model)

    # Parity check on mask vs sites.allowed across 50 random designs
    for _ in range(50):
        d = []
        for _ in range(int(rng.integers(0, 5))):
            cand = (int(rng.integers(sites.n)), ["K", "D", "S", "O"][int(rng.integers(4))])
            if sites.allowed(d, *cand):
                d.append(cand)
        ref = np.array([sites.allowed(d, s, c) for s, c in acts.list])
        got = acts.mask(d)
        assert np.array_equal(ref, got), f"mask mismatch for {d}"

    sample_design = [(0, "K"), (12, "D"), (25, "S")]
    mask_ms, _ = median_ms(25, lambda: acts.mask(sample_design))
    greedy_ms, (greedy_d, greedy_v) = median_ms(5, lambda: greedy(acts))
    beam_ms, (beam_d, beam_v) = median_ms(3, lambda: beam(acts, width=128))
    anneal_ms, (anneal_d, anneal_v) = median_ms(3, lambda: anneal(acts, steps=5000, seed=0))

    return {
        "n_sites": sites.n,
        "mask_ms": mask_ms,
        "greedy_ms": greedy_ms,
        "greedy_score": greedy_v,
        "greedy_design": greedy_d,
        "beam128_ms": beam_ms,
        "beam128_score": beam_v,
        "beam128_design": beam_d,
        "anneal5000_ms": anneal_ms,
        "anneal5000_score": anneal_v,
        "anneal5000_design": anneal_d,
    }


def bench_predict():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    rng = np.random.default_rng(7)

    # Benzene-sized (12 atoms: 6 C, 6 H) with 6-31G*-like spherical shells
    shells = {1: [0, 0], 6: [0, 0, 0, 1, 1, 2]}
    cfg = {
        "element_shells": {"1": shells[1], "6": shells[6]},
        "hidden": 48,
        "n_layers": 2,
        "cutoff": 8.0,
        "v_head": 16,
        "rank": 8,
        "use_ln": True,
        "use_phys_in": True,
        "base": "gwh",
    }
    net = DeltaFockNet(
        shells,
        hidden=cfg["hidden"],
        n_layers=cfg["n_layers"],
        cutoff=cfg["cutoff"],
        v_head=cfg["v_head"],
        rank=cfg["rank"],
        use_ln=cfg["use_ln"],
        use_phys_in=cfg["use_phys_in"],
    ).eval()

    # Build synthetic dataset with 2 molecules x 12 test geometries each
    z_benz = np.array([6] * 6 + [1] * 6, dtype=np.int64)
    theta = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    pos_c = np.stack([2.63 * np.cos(theta), 2.63 * np.sin(theta), np.zeros(6)], axis=1)
    pos_h = np.stack([4.69 * np.cos(theta), 4.69 * np.sin(theta), np.zeros(6)], axis=1)
    pos_benz0 = np.concatenate([pos_c, pos_h], axis=0)
    n_ao_benz = sum(sum(2 * l + 1 for l in shells[int(zi)]) for zi in z_benz)

    z_eth = np.array([6, 6, 1, 1, 1, 1], dtype=np.int64)
    pos_eth0 = np.array(
        [
            [0.0, 0.0, -1.26],
            [0.0, 0.0, 1.26],
            [1.75, 0.0, -2.33],
            [-1.75, 0.0, -2.33],
            [1.75, 0.0, 2.33],
            [-1.75, 0.0, 2.33],
        ]
    )
    n_ao_eth = sum(sum(2 * l + 1 for l in shells[int(zi)]) for zi in z_eth)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ckpt_path = tmp / "ckpt.pt"
        data_path = tmp / "data.npz"
        out_path = tmp / "pred.npz"

        torch.save({"config": cfg, "state": net.state_dict()}, ckpt_path)

        entries = []
        arrays = {}
        idx = 0
        for name, z_arr, pos0, n_ao in [
            ("benzene", z_benz, pos_benz0, n_ao_benz),
            ("ethylene", z_eth, pos_eth0, n_ao_eth),
        ]:
            for _ in range(12):
                pos = (pos0 + rng.normal(0.0, 0.05, size=pos0.shape)).astype(np.float64)
                a = rng.normal(0.0, 0.1, size=(n_ao, n_ao))
                fb = 0.5 * (a + a.T)
                b = rng.normal(0.0, 0.05, size=(n_ao, n_ao))
                sm = np.eye(n_ao) + 0.5 * (b + b.T)
                arrays[f"z_{idx}"] = z_arr
                arrays[f"pos_{idx}"] = pos
                arrays[f"f_gwh_{idx}"] = fb
                arrays[f"s_{idx}"] = sm
                entries.append({"idx": idx, "name": name, "split": "test"})
                idx += 1
        arrays["meta_json"] = np.array(json.dumps({"entries": entries}))
        np.savez(data_path, **arrays)

        # Reference single-geometry predictions for numerical parity check
        refs = {}
        with torch.no_grad():
            for e in entries:
                i = e["idx"]
                df = net(
                    torch.from_numpy(arrays[f"z_{i}"]).long(),
                    torch.from_numpy(arrays[f"pos_{i}"]).float(),
                    torch.from_numpy(arrays[f"f_gwh_{i}"]).float(),
                    torch.from_numpy(arrays[f"s_{i}"]).float(),
                ).double().numpy()
                fp = arrays[f"f_gwh_{i}"] + df
                refs[i] = 0.5 * (fp + fp.T)

        # Time delta_fock.predict end-to-end (median of 3 runs)
        mean_infer_ms_list = []
        wall_ms_list = []
        max_diff = 0.0
        for _ in range(3):
            t0 = time.perf_counter()
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "delta_fock.predict",
                    "--ckpt",
                    str(ckpt_path),
                    "--data",
                    str(data_path),
                    "--out",
                    str(out_path),
                ],
                cwd=str(ML_DIR),
                check=True,
                capture_output=True,
                text=True,
            )
            wall_ms_list.append((time.perf_counter() - t0) * 1e3)
            pred = np.load(out_path, allow_pickle=False)
            times = json.loads(str(pred["infer_times_json"]))
            mean_infer_ms_list.append(1e3 * float(np.mean(list(times.values()))))
            for e in entries:
                i = e["idx"]
                d = float(np.max(np.abs(pred[f"f_pred_{i}"] - refs[i])))
                if d > max_diff:
                    max_diff = d

        mean_infer_ms_list.sort()
        wall_ms_list.sort()
        return {
            "n_geometries": len(entries),
            "mean_infer_ms_per_geom": mean_infer_ms_list[1],
            "total_infer_ms": mean_infer_ms_list[1] * len(entries),
            "subprocess_wall_ms": wall_ms_list[1],
            "max_abs_diff_vs_unbatched": max_diff,
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="run")
    args = p.parse_args()

    out_path = Path("results/performance") / f"tier1_python_{args.tag}.json"
    payload = {
        "tag": args.tag,
        "theozyme": bench_theozyme(),
        "predict": bench_predict(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
