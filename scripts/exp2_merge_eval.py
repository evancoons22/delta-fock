"""Evaluate additional predicted Fock .npz file(s) on exact PySCF and merge into an existing exp2 JSON.

Run from repository root:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --isolated --python 3.12 --with pyscf==2.11.0 \
        python scripts/exp2_merge_eval.py \
        --data data/ml/delta_fock_pbe_def2svp.npz \
        --json ml/results/delta_fock/exp2_pbe_def2svp.json \
        --preds ml/runs/pred_pbe_minao_fullmo.npz \
        --labels delta_minao_fullmo \
        --workers 6
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pyscf import df, dft

from exp2_eval_pyscf import dipole_vec, eval_fock_prediction, make_mf, make_mol, sym_orth


def _worker(task):
    idx, name, gidx, method, basis, z, pos, preds_for_i = task
    mol = make_mol(z, pos, basis)
    mf = make_mf(mol, method)
    e_ref = float(mf.kernel())
    s = mf.get_ovlp()
    h1e = mf.get_hcore()
    x = sym_orth(s)
    e_nuc = float(mol.energy_nuc())
    n_occ = mol.nelectron // 2
    dm_ref = mf.make_rdm1()
    dip_ref = dipole_vec(mol, dm_ref)
    gap_ref = float(mf.mo_energy[n_occ] - mf.mo_energy[n_occ - 1])

    t_m0 = time.perf_counter()
    dm_minao = mf.init_guess_by_minao(mol)
    _ = h1e + mf.get_veff(mol, dm_minao)
    t_minao_f = time.perf_counter() - t_m0

    t_j0 = time.perf_counter()
    aux = df.make_auxbasis(mol, mp2fit=False)
    vj_df = df.DF(mol, auxbasis=aux).get_jk(dm_minao, with_j=True, with_k=False)[0]
    _ = h1e + vj_df
    t_dfj0_f = time.perf_counter() - t_j0

    t_xc0 = time.perf_counter()
    mf0 = dft.RKS(mol)
    mf0.xc = "PBE"
    mf0.grids.level = 0
    _ = h1e + vj_df + mf0._numint.nr_rks(mol, mf0.grids, "PBE", dm_minao)[2]
    t_dfjxc0_f = t_dfj0_f + (time.perf_counter() - t_xc0)

    out = {}
    for lbl, f_pred, base_kind, t_inf in preds_for_i:
        base_fb = 1 if base_kind == "minao" else 0
        extra_t = (
            t_minao_f if base_kind == "minao"
            else (t_dfj0_f if base_kind == "df_j0" else (t_dfjxc0_f if base_kind == "df_jxc0" else 0.0))
        )
        prep = t_inf + extra_t
        out[lbl] = eval_fock_prediction(
            mol, mf, method, s, h1e, x, e_nuc, e_ref, dm_ref, dip_ref, gap_ref,
            f_pred, base_fock_builds=base_fb, prep_s=prep,
        )
    return idx, name, gidx, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--json", type=Path, required=True)
    p.add_argument("--preds", type=Path, nargs="+", required=True)
    p.add_argument("--labels", type=str, nargs="+", required=True)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    assert len(args.preds) == len(args.labels)

    raw = np.load(args.data, allow_pickle=False)
    res = json.loads(args.json.read_text())
    method, basis = res["method"], res["basis"]

    pred_files = []
    for pf, lbl in zip(args.preds, args.labels):
        d = np.load(pf, allow_pickle=False)
        pmeta = json.loads(str(d["meta_json"]))
        ptimes = json.loads(str(d["infer_times_json"]))
        pred_files.append((lbl, d, pmeta["ckpt_config"], ptimes))

    tasks = []
    for rec in res["entries"]:
        i = rec["idx"]
        preds_for_i = []
        for lbl, d, cfg, ptimes in pred_files:
            preds_for_i.append((lbl, d[f"f_pred_{i}"], cfg["base"], float(ptimes[str(i)])))
        tasks.append((i, rec["name"], rec["geom_idx"], method, basis, raw[f"z_{i}"], raw[f"pos_{i}"], preds_for_i))

    t0 = time.perf_counter()
    by_idx = {r["idx"]: r for r in res["entries"]}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for idx, name, gidx, out in ex.map(_worker, tasks):
            by_idx[idx]["methods"].update(out)
            if gidx == 0:
                parts = [f"{name:14s} ({time.perf_counter()-t0:4.0f}s)"]
                for lbl in args.labels:
                    m = out[lbl]
                    parts.append(
                        f"{lbl}: V={abs(m['err_var1_kcal']):5.2f} H={abs(m['err_harris1_kcal']):5.2f} "
                        f"M={abs(m['err_mid1_kcal']):5.2f} dip={m['dip1_err_au']:.3f} cyc={m['warm_cycles']}"
                    )
                print(" | ".join(parts), flush=True)

    args.json.write_text(json.dumps(res, indent=2))
    print(f"Merged {args.labels} into {args.json} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
