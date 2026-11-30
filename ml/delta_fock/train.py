"""Train O(3)-equivariant DeltaFockNet on AO-basis Fock / Kohn-Sham residuals (batched by molecule).

Run from ml/:
    uv run python -m delta_fock.train \
        --data ../data/ml/delta_fock_pbe_def2svp.npz \
        --base gwh \
        --loss physics \
        --epochs 100 \
        --out runs/delta_fock_pbe_gwh_phys.pt
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .equiv import DeltaFockNet


def pack_group(items: list[dict]) -> dict:
    """Stack B geometries of the same molecule into contiguous batched tensors."""
    return {
        "name": items[0]["name"],
        "z": items[0]["z"],
        "n_occ": items[0]["n_occ"],
        "pos": torch.stack([it["pos"] for it in items]),
        "f_base": torch.stack([it["f_base"] for it in items]),
        "s_mat": torch.stack([it["s_mat"] for it in items]),
        "df_target": torch.stack([it["df_target"] for it in items]),
        "c_occ": torch.stack([it["c_occ"] for it in items]),
        "c_vir": torch.stack([it["c_vir"] for it in items]),
        "inv_denom": torch.stack([it["inv_denom"] for it in items]),
        "vv_weight": torch.stack([it["vv_weight"] for it in items]),
    }


def load_dataset(path: Path, base: str):
    raw = np.load(path, allow_pickle=False)
    meta = json.loads(str(raw["meta_json"]))
    base_key = {"gwh": "f_gwh", "minao": "f_minao", "df_j0": "f_dfj0", "df_jxc0": "f_dfjxc0", "direct": None}[base]
    train_by_mol = defaultdict(list)
    test_by_mol = defaultdict(list)
    for e in meta["entries"]:
        i = e["idx"]
        f_scf = torch.from_numpy(raw[f"f_scf_{i}"]).float()
        f_base = torch.from_numpy(raw[f"{base_key}_{i}"]).float() if base_key else torch.zeros_like(f_scf)
        s_mat = torch.from_numpy(raw[f"s_{i}"]).float()
        c_occ = torch.from_numpy(raw[f"c_occ_{i}"]).float()
        c_vir = torch.from_numpy(raw[f"c_vir_{i}"]).float()
        eps = torch.from_numpy(raw[f"eps_{i}"]).float()
        n_occ = int(e["n_occ"])
        denom = (eps[n_occ:, None] - eps[None, :n_occ]).clamp(min=0.05)
        e_homo = eps[n_occ - 1]
        vir_gap = (eps[n_occ:] - e_homo).clamp(min=0.05) + 0.15  # (n_vir,)
        vv_weight = 1.0 / torch.sqrt(vir_gap[:, None] * vir_gap[None, :])
        item = {
            "idx": i,
            "name": e["name"],
            "geom_idx": e["geom_idx"],
            "z": torch.from_numpy(raw[f"z_{i}"]).long(),
            "pos": torch.from_numpy(raw[f"pos_{i}"]).float(),
            "f_base": f_base,
            "s_mat": s_mat,
            "df_target": f_scf - f_base,
            "c_occ": c_occ,
            "c_vir": c_vir,
            "inv_denom": 1.0 / denom,
            "vv_weight": vv_weight,
            "n_occ": n_occ,
        }
        (train_by_mol if e["split"] == "train" else test_by_mol)[e["name"]].append(item)
    return meta, dict(train_by_mol), dict(test_by_mol)


def batch_loss(df_pred: torch.Tensor, grp: dict, loss_kind: str, w_vo: float, w_oo: float, w_vv: float):
    diff = df_pred - grp["df_target"]  # (B, M, M)
    mse = (diff * diff).mean()
    if loss_kind == "mse":
        return mse
    # Exact leading-order variational energy error from orbital rotation:
    # dE_PT2 = 2 * sum_{a,i} |(C_v^T diff C_o)_{ai}|^2 / (eps_a - eps_i)
    f_vo = torch.matmul(torch.matmul(grp["c_vir"].transpose(1, 2), diff), grp["c_occ"])
    pt2 = (2.0 * ((f_vo * f_vo) * grp["inv_denom"]).sum(dim=(1, 2)) / grp["n_occ"]).mean()

    f_oo = torch.matmul(torch.matmul(grp["c_occ"].transpose(1, 2), diff), grp["c_occ"])
    oo = ((f_oo * f_oo).sum(dim=(1, 2)) / grp["n_occ"]).mean()

    if loss_kind == "full_mo":
        # Pin virtual-virtual block in the orthonormal MO basis (weighted toward low-lying virtuals)
        # to eliminate S^{-1/2} ill-conditioning and prevent intruder virtual states below HOMO.
        f_vv = torch.matmul(torch.matmul(grp["c_vir"].transpose(1, 2), diff), grp["c_vir"])
        vv = (((f_vv * f_vv) * grp["vv_weight"]).sum(dim=(1, 2)) / grp["n_occ"]).mean()
        return mse + w_vo * pt2 + w_oo * oo + w_vv * vv
    return mse + w_vo * pt2 + w_oo * oo


@torch.no_grad()
def eval_groups(net: DeltaFockNet, groups: list[dict]) -> dict:
    net.eval()
    mses, maes, pt2s, zero_pt2s = [], [], [], []
    for grp in groups:
        df_pred = net(grp["z"], grp["pos"], grp["f_base"], grp["s_mat"]) if net.use_phys_in else net(grp["z"], grp["pos"])
        diff = df_pred - grp["df_target"]
        mses.extend((diff * diff).mean(dim=(1, 2)).tolist())
        maes.extend(diff.abs().mean(dim=(1, 2)).tolist())
        f_vo = torch.matmul(torch.matmul(grp["c_vir"].transpose(1, 2), diff), grp["c_occ"])
        pt2 = 2.0 * ((f_vo * f_vo) * grp["inv_denom"]).sum(dim=(1, 2)) * 627.5094740631
        pt2s.extend(pt2.tolist())
        f_vo0 = torch.matmul(torch.matmul(grp["c_vir"].transpose(1, 2), -grp["df_target"]), grp["c_occ"])
        pt20 = 2.0 * ((f_vo0 * f_vo0) * grp["inv_denom"]).sum(dim=(1, 2)) * 627.5094740631
        zero_pt2s.extend(pt20.tolist())
    return {
        "rmse_eh": math.sqrt(float(np.mean(mses))),
        "mae_eh": float(np.mean(maes)),
        "pt2_kcal_mean": float(np.mean(pt2s)),
        "pt2_kcal_median": float(np.median(pt2s)),
        "zero_pt2_kcal_mean": float(np.mean(zero_pt2s)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--base", choices=["gwh", "minao", "df_j0", "df_jxc0", "direct"], default="minao")
    p.add_argument("--loss", choices=["mse", "physics", "full_mo"], default="full_mo")
    p.add_argument("--w-vo", type=float, default=2.0)
    p.add_argument("--w-oo", type=float, default=0.5)
    p.add_argument("--w-vv", type=float, default=1.0)
    p.add_argument("--hidden", type=int, default=48)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--v-head", type=int, default=6)
    p.add_argument("--cutoff", type=float, default=6.5)
    p.add_argument("--use-ln", action="store_true")
    p.add_argument("--use-phys-in", action="store_true")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    meta, train_by_mol, test_by_mol = load_dataset(args.data, args.base)
    shells = {int(k): v for k, v in meta["element_shells"].items()}
    net = DeltaFockNet(
        shells, hidden=args.hidden, n_layers=args.layers,
        cutoff=args.cutoff, v_head=args.v_head, use_ln=args.use_ln,
        use_phys_in=args.use_phys_in,
    )
    n_params = sum(param.numel() for param in net.parameters())

    # Hold out 2 geometries per training molecule for validation; test_by_mol are strictly unseen molecules.
    rng = np.random.default_rng(args.seed)
    tr_groups, val_groups = [], []
    n_tr, n_val = 0, 0
    for name, items in train_by_mol.items():
        perm = rng.permutation(len(items))
        k_val = max(1, min(2, len(items) // 6))
        val_groups.append(pack_group([items[i] for i in perm[:k_val]]))
        tr_groups.append(pack_group([items[i] for i in perm[k_val:]]))
        n_val += k_val
        n_tr += len(items) - k_val
    test_groups = [pack_group(items) for items in test_by_mol.values()]
    n_test = sum(len(v) for v in test_by_mol.values())

    print(
        f"Training DeltaFockNet ({n_params:,} params) | {meta['method'].upper()}/{meta['basis']} "
        f"| base={args.base} loss={args.loss} | tr={n_tr} val={n_val} unseen_test={n_test}",
        flush=True,
    )

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

    t0 = time.perf_counter()
    best_val = float("inf")
    best_state = None
    history = []

    for ep in range(1, args.epochs + 1):
        net.train()
        order = rng.permutation(len(tr_groups))
        # Accumulate gradients over 3 molecules per optimizer step for smooth updates
        opt.zero_grad()
        acc = 0
        for j, idx in enumerate(order):
            grp = tr_groups[int(idx)]
            df_pred = net(grp["z"], grp["pos"], grp["f_base"], grp["s_mat"]) if net.use_phys_in else net(grp["z"], grp["pos"])
            loss = batch_loss(df_pred, grp, args.loss, args.w_vo, args.w_oo, args.w_vv)
            (loss / 3.0).backward()
            acc += 1
            if acc == 3 or j == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                opt.zero_grad()
                acc = 0
        sched.step()

        if ep == 1 or ep % 15 == 0 or ep == args.epochs:
            val_m = eval_groups(net, val_groups)
            test_m = eval_groups(net, test_groups)
            score = val_m["pt2_kcal_mean"]
            if score < best_val:
                best_val = score
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            history.append({"epoch": ep, "val": val_m, "test_unseen": test_m})
            print(
                f"  ep {ep:3d}/{args.epochs} ({time.perf_counter()-t0:5.1f}s) "
                f"val_rmse={val_m['rmse_eh']:.4f} val_pt2={val_m['pt2_kcal_mean']:6.2f} kcal | "
                f"unseen_rmse={test_m['rmse_eh']:.4f} unseen_pt2={test_m['pt2_kcal_mean']:6.2f} "
                f"(base={test_m['zero_pt2_kcal_mean']:.1f}) kcal",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cfg = {
        "element_shells": shells,
        "hidden": args.hidden,
        "n_layers": args.layers,
        "cutoff": args.cutoff,
        "v_head": args.v_head,
        "rank": 4,
        "use_ln": args.use_ln,
        "use_phys_in": args.use_phys_in,
        "base": args.base,
        "loss": args.loss,
        "method": meta["method"],
        "basis": meta["basis"],
    }
    torch.save({"config": cfg, "state": best_state or net.state_dict(), "history": history}, args.out)
    print(f"Saved checkpoint to {args.out}", flush=True)


if __name__ == "__main__":
    main()
