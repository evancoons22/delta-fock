"""Generate B3LYP/def2-SVP SCFs (+ f_minao, f_dfj0, f_dfjxc0) for the 8 new conjugated motifs
and 14 unseen conformers (8 alanine_dipeptide + 6 aspirin), and merge with the existing
delta_fock_b3lyp_rings_def2svp.npz dataset.

Run from repository root:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --isolated --python 3.12 --with pyscf==2.11.0 \
        python scripts/gen_motifs_conformers_b3lyp.py \
        --base-data data/ml/delta_fock_b3lyp_rings_def2svp.npz \
        --out data/ml/delta_fock_b3lyp_motifs_def2svp.npz \
        --workers 4
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pyscf import df, dft, gto

BOHR = 1.0 / 0.529177210903
SYM2Z = {"H": 1, "C": 6, "N": 7, "O": 8}
ROOT = Path(__file__).resolve().parent.parent
MOTIFS_JSON = ROOT / "data" / "molecules" / "motifs_and_conformers.json"


def compute_sample_b3lyp(name: str, syms: list[str], xyz_ang: np.ndarray, basis: str, split: str, gidx: int, tag: str = ""):
    mol = gto.Mole()
    mol.atom = [(s, c) for s, c in zip(syms, xyz_ang)]
    mol.basis = basis
    mol.cart = False
    mol.verbose = 0
    mol.build()

    mf = dft.RKS(mol)
    mf.xc = "B3LYP"
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = 1e-8
    mf.max_cycle = 100
    e_ref = float(mf.kernel())
    if not mf.converged:
        return None

    s = mf.get_ovlp()
    h1e = mf.get_hcore()
    f_scf = mf.get_fock()
    n_occ = mol.nelectron // 2

    # GWH
    hd = np.diag(h1e)
    f_gwh = 0.875 * (hd[:, None] + hd[None, :]) * s
    np.fill_diagonal(f_gwh, hd)

    # Exact B3LYP minao Fock
    dm_minao = mf.init_guess_by_minao(mol)
    f_minao = h1e + mf.get_veff(mol, dm_minao)

    # DF-J0 and DF-JXC0 (zero exact 4c-ERIs, zero exact K)
    aux = df.make_auxbasis(mol, mp2fit=False)
    vj_df = df.DF(mol, auxbasis=aux).get_jk(dm_minao, with_j=True, with_k=False)[0]
    f_dfj0 = h1e + vj_df
    mf0 = dft.RKS(mol)
    mf0.xc = "PBE"
    mf0.grids.level = 0
    vxc0 = mf0._numint.nr_rks(mol, mf0.grids, "PBE", dm_minao)[2]
    f_dfjxc0 = f_dfj0 + vxc0

    return {
        "split": split,
        "name": name,
        "geom_idx": gidx,
        "tag": tag,
        "e_ref": e_ref,
        "n_occ": n_occ,
        "ref_cycles": int(mf.cycles),
        "z": np.array([SYM2Z[sym] for sym in syms], dtype=np.int32),
        "pos": (xyz_ang * BOHR).astype(np.float64),
        "f_scf": (0.5 * (f_scf + f_scf.T)).astype(np.float64),
        "f_gwh": (0.5 * (f_gwh + f_gwh.T)).astype(np.float64),
        "f_minao": (0.5 * (f_minao + f_minao.T)).astype(np.float64),
        "f_dfj0": (0.5 * (f_dfj0 + f_dfj0.T)).astype(np.float64),
        "f_dfjxc0": (0.5 * (f_dfjxc0 + f_dfjxc0.T)).astype(np.float64),
        "s": (0.5 * (s + s.T)).astype(np.float64),
        "c_occ": mf.mo_coeff[:, :n_occ].astype(np.float64),
        "c_vir": mf.mo_coeff[:, n_occ:].astype(np.float64),
        "eps": mf.mo_energy.astype(np.float64),
    }


def _worker(task):
    return compute_sample_b3lyp(*task)


def sample_distortions(xyz0: np.ndarray, n_dist: int, rng: np.random.Generator) -> list[np.ndarray]:
    geoms = [xyz0.copy()]
    n = len(xyz0)
    for k in range(n_dist):
        sigma = 0.04 if k < n_dist // 2 else 0.08
        for _ in range(30):
            cand = xyz0 + rng.normal(0.0, sigma, size=(n, 3))
            dmat = np.linalg.norm(cand[:, None, :] - cand[None, :, :], axis=-1)
            np.fill_diagonal(dmat, 99.0)
            if dmat.min() > 0.78:
                geoms.append(cand)
                break
    return geoms


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--motif-dist", type=int, default=11)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t0 = time.perf_counter()
    raw = np.load(args.base_data, allow_pickle=False)
    meta = json.loads(str(raw["meta_json"]))
    basis = meta["basis"]
    assert meta["method"] == "b3lyp"

    extra = json.loads(MOTIFS_JSON.read_text())
    rng = np.random.default_rng(args.seed)

    tasks = []
    new_train_names = []
    for name, atoms in extra["motifs"].items():
        new_train_names.append(name)
        syms = [a[0] for a in atoms]
        xyz0 = np.array([a[1] for a in atoms], dtype=np.float64)
        for gidx, xyz in enumerate(sample_distortions(xyz0, args.motif_dist, rng)):
            tasks.append((name, syms, xyz, basis, "train", gidx, "motif"))

    for mol_name, conf_list in extra["conformers"].items():
        for cidx, rec in enumerate(conf_list):
            syms = [a[0] for a in rec["atoms"]]
            xyz = np.array([a[1] for a in rec["atoms"]], dtype=np.float64)
            # geom_idx 100+ distinguishes conformer benchmark entries from equilibrium idx 0
            tasks.append((f"{mol_name}_conf", syms, xyz, basis, "test", 100 + cidx, rec["conformer_id"]))

    print(f"Running {len(tasks)} new B3LYP/{basis} SCFs ({len(new_train_names)} motifs + 14 conformers) on {args.workers} workers...", flush=True)
    save_dict = {k: raw[k] for k in raw.files if k != "meta_json"}
    entries = list(meta["entries"])
    next_idx = max(e["idx"] for e in entries) + 1

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for done_i, rec in enumerate(ex.map(_worker, tasks, chunksize=1), 1):
            if rec is None:
                print(f"  WARN: SCF failed at task {done_i}", flush=True)
                continue
            idx = next_idx
            next_idx += 1
            for k in ("z", "pos", "f_scf", "f_gwh", "f_minao", "f_dfj0", "f_dfjxc0", "s", "c_occ", "c_vir", "eps"):
                save_dict[f"{k}_{idx}"] = rec[k]
            entries.append({
                "idx": idx,
                "split": rec["split"],
                "name": rec["name"],
                "geom_idx": rec["geom_idx"],
                "tag": rec["tag"],
                "e_ref": rec["e_ref"],
                "n_occ": rec["n_occ"],
                "ref_cycles": rec["ref_cycles"],
            })
            if done_i % 20 == 0 or done_i == len(tasks):
                print(f"  progress {done_i}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    meta["train_molecules"] = list(meta["train_molecules"]) + new_train_names
    meta["test_molecules"] = list(meta["test_molecules"]) + ["alanine_dipeptide_conf", "aspirin_conf"]
    meta["entries"] = entries
    save_dict["meta_json"] = np.array(json.dumps(meta))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **save_dict)
    print(f"Saved merged dataset ({len(entries)} total geometries) to {args.out} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
