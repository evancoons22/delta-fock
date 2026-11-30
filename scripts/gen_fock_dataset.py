"""Generate AO-basis Fock / Kohn-Sham datasets for Experiment 2 (Delta-Hamiltonian learning).

Run from repository root:
    OMP_NUM_THREADS=4 uv run --isolated --python 3.12 --with pyscf==2.11.0 \
        python scripts/gen_fock_dataset.py --method pbe --basis def2-svp --out data/ml/delta_fock_pbe_def2svp.npz

Each geometry stores:
  z          (N,) int64         atomic numbers
  pos        (N, 3) float64     nuclear positions (bohr)
  f_scf      (M, M) float64     converged AO Fock / KS matrix
  f_gwh      (M, M) float64     0-Fock-build GWH guess matrix
  f_minao    (M, M) float64     1-Fock-build F(P_minao) matrix
  s          (M, M) float64     overlap matrix
  c_occ      (M, n_occ) float64 converged occupied MO coefficients
  c_vir      (M, n_vir) float64 converged virtual MO coefficients
  eps        (M,) float64       converged orbital energies (Eh)
  e_ref      float64            converged total energy (Eh)
  n_occ      int64              number of doubly occupied orbitals

Training set: 21 small H/C/N/O molecules (<= 3 heavy atoms), equilibrium + distorted geometries.
Test set:     8 strictly held-out larger/unseen molecules (including aromatic rings benzene,
              pyridine, uracil, and amino acid glycine, none seen in training).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pyscf import df, dft, gto, scf

ROOT = Path(__file__).resolve().parent.parent
MOL_DIR = ROOT / "data" / "molecules"
ANGSTROM_TO_BOHR = 1.0 / 0.529177210903

TRAIN_MOLECULES = [
    "h2o", "nh3", "ch4", "hcn", "co", "co2", "c2h2", "formaldehyde",
    "ch2nh", "ethylene", "h2o2", "ch3oh", "n2h4", "c2h6", "ch3nh2",
    "formic_acid", "formamide", "acetonitrile", "acetaldehyde", "ethanol",
    "propane",
]

SMALL_RING_MOLECULES = ["furan", "pyrrole", "cyclopentadiene"]

TEST_MOLECULES = [
    "dimethyl_ether", "acetic_acid", "acetamide", "acetone",
    "glycine", "benzene", "pyridine", "uracil",
]

LARGE_TEST_MOLECULES = ["paracetamol", "aspirin", "alanine_dipeptide", "caffeine"]

EXTRA_MOLECULES = {
    "glycine": """
        N -1.3519  0.0721  0.0000
        C -0.0566 -0.5917  0.0000
        C  1.1066  0.3718  0.0000
        O  1.0061  1.5844  0.0000
        O  2.2663 -0.2966  0.0000
        H -1.4480  0.6800  0.8065
        H -1.4480  0.6800 -0.8065
        H  0.0252 -1.2392  0.8810
        H  0.0252 -1.2392 -0.8810
        H  2.9570  0.3788  0.0000
    """,
    "pyridine": """
        N  0.0000  1.4160  0.0000
        C  1.1422  0.7204  0.0000
        C  1.1965 -0.6725  0.0000
        C  0.0000 -1.3849  0.0000
        C -1.1965 -0.6725  0.0000
        C -1.1422  0.7204  0.0000
        H  2.0604  1.2981  0.0000
        H  2.1558 -1.1802  0.0000
        H  0.0000 -2.4701  0.0000
        H -2.1558 -1.1802  0.0000
        H -2.0604  1.2981  0.0000
    """,
    "uracil": """
        N -1.2194 -0.6845  0.0000
        C -1.2587  0.6929  0.0000
        N -0.0258  1.3095  0.0000
        C  1.2367  0.6997  0.0000
        C  1.1489 -0.7510  0.0000
        C -0.0566 -1.3666  0.0000
        O -2.3093  1.3098  0.0000
        O  2.2662  1.3511  0.0000
        H -2.1038 -1.1753  0.0000
        H -0.0445  2.3227  0.0000
        H  2.0757 -1.3128  0.0000
        H -0.1570 -2.4460  0.0000
    """,
}


def load_atom_coords(name: str) -> tuple[list[str], np.ndarray]:
    extra_json = MOL_DIR / "extra_rings_and_large.json"
    if extra_json.exists():
        extra_data = json.loads(extra_json.read_text())
        if name in extra_data:
            syms = [s for s, _ in extra_data[name]]
            xyz = np.array([c for _, c in extra_data[name]], dtype=np.float64)
            return syms, xyz
    if name in EXTRA_MOLECULES:
        lines = [l.strip() for l in EXTRA_MOLECULES[name].strip().splitlines() if l.strip()]
    else:
        lines = (MOL_DIR / f"{name}.xyz").read_text().strip().splitlines()[2:]
    syms, xyz = [], []
    for line in lines:
        parts = line.split()
        syms.append(parts[0])
        xyz.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return syms, np.array(xyz, dtype=np.float64)  # Angstrom


def make_mol(syms: list[str], xyz_ang: np.ndarray, basis: str) -> gto.Mole:
    mol = gto.Mole()
    mol.atom = [(s, c) for s, c in zip(syms, xyz_ang)]
    mol.basis = basis
    mol.cart = False  # spherical everywhere (exact O(3) spherical harmonics)
    mol.verbose = 0
    mol.build()
    return mol


def make_mf(mol: gto.Mole, method: str):
    if method == "rhf":
        mf = scf.RHF(mol)
    elif method == "pbe":
        mf = dft.RKS(mol)
        mf.xc = "PBE"
    elif method == "b3lyp":
        mf = dft.RKS(mol)
        mf.xc = "B3LYP"
    else:
        raise ValueError(method)
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = 1e-8
    mf.max_cycle = 100
    return mf


def compute_sample(name: str, syms: list[str], xyz_ang: np.ndarray, method: str, basis: str) -> dict | None:
    mol = make_mol(syms, xyz_ang, basis)
    mf = make_mf(mol, method)
    e_ref = float(mf.kernel())
    if not mf.converged:
        return None
    s = mf.get_ovlp()
    h1e = mf.get_hcore()
    f_scf = mf.get_fock()
    diag_h = np.diag(h1e)
    f_gwh = 0.875 * (diag_h[:, None] + diag_h[None, :]) * s
    np.fill_diagonal(f_gwh, diag_h)

    dm_minao = mf.init_guess_by_minao(mol)
    f_minao = h1e + mf.get_veff(mol, dm_minao)

    # 0-target-Fock-build screened anchor: H_core + density-fitted neutral-atom Coulomb J_DF(P_minao)
    # (no DFT quadrature grid, no exact exchange K, cancels 100% of unscreened -Z/r nuclear tail).
    aux = df.make_auxbasis(mol, mp2fit=False)
    vj_df = df.DF(mol, auxbasis=aux).get_jk(dm_minao, with_j=True, with_k=False)[0]
    f_dfj0 = h1e + vj_df

    n_occ = mol.nelectron // 2
    return {
        "name": name,
        "z": mol.atom_charges().astype(np.int64),
        "pos": mol.atom_coords(unit="Bohr").astype(np.float64),
        "f_scf": f_scf.astype(np.float64),
        "f_gwh": f_gwh.astype(np.float64),
        "f_minao": f_minao.astype(np.float64),
        "f_dfj0": f_dfj0.astype(np.float64),
        "s": s.astype(np.float64),
        "c_occ": mf.mo_coeff[:, :n_occ].astype(np.float64),
        "c_vir": mf.mo_coeff[:, n_occ:].astype(np.float64),
        "eps": mf.mo_energy.astype(np.float64),
        "e_ref": e_ref,
        "n_occ": n_occ,
        "ref_cycles": int(mf.cycles),
    }


def sample_geometries(name: str, n_distort: int, rng: np.random.Generator,
                      sigmas=(0.04, 0.08, 0.14)) -> list[np.ndarray]:
    _, xyz0 = load_atom_coords(name)
    geoms = [xyz0.copy()]
    d0 = np.linalg.norm(xyz0[:, None] - xyz0[None, :], axis=-1)
    off = ~np.eye(len(xyz0), dtype=bool)
    tries = 0
    while len(geoms) < 1 + n_distort and tries < n_distort * 20:
        tries += 1
        sig = sigmas[(len(geoms) - 1) % len(sigmas)]
        xyz = xyz0 + rng.normal(0.0, sig, size=xyz0.shape)
        d = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
        ratio = np.where(off, d / np.where(off, d0, 1.0), 1.0)
        if (ratio >= 0.72).all() and (ratio <= 1.45).all():
            geoms.append(xyz)
    return geoms


def get_element_shells(basis: str) -> dict[int, list[int]]:
    shells = {}
    for sym, z in [("H", 1), ("C", 6), ("N", 7), ("O", 8)]:
        mol = gto.M(atom=f"{sym} 0 0 0", basis=basis, cart=False, spin=z % 2, verbose=0)
        sh_list = []
        for sh in range(mol.nbas):
            l = int(mol.bas_angular(sh))
            for _ in range(int(mol.bas_nctr(sh))):
                sh_list.append(l)
        shells[z] = sh_list
    return shells


def _worker_sample(task):
    split, name, syms, gidx, xyz, method, basis = task
    rec = compute_sample(name, syms, xyz, method, basis)
    if rec is None:
        return None
    rec["split"] = split
    rec["geom_idx"] = gidx
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="pbe", choices=["rhf", "pbe", "b3lyp"])
    p.add_argument("--basis", default="def2-svp")
    p.add_argument("--train-per-mol", type=int, default=20)
    p.add_argument("--test-per-mol", type=int, default=5)
    p.add_argument("--include-rings", action="store_true")
    p.add_argument("--include-large", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    element_shells = get_element_shells(args.basis)
    train_names = list(TRAIN_MOLECULES) + (SMALL_RING_MOLECULES if args.include_rings else [])
    test_names = list(TEST_MOLECULES)
    print(f"Generating {args.method.upper()}/{args.basis} dataset ({len(train_names)} train, {len(test_names)} med test), shells={element_shells}", flush=True)

    tasks = []
    for split, names, n_dist in [
        ("train", train_names, args.train_per_mol),
        ("test", test_names, args.test_per_mol),
    ]:
        for name in names:
            syms, _ = load_atom_coords(name)
            geoms = sample_geometries(name, n_dist, rng)
            for gidx, xyz in enumerate(geoms):
                tasks.append((split, name, syms, gidx, xyz, args.method, args.basis))
    if args.include_large:
        for name in LARGE_TEST_MOLECULES:
            syms, xyz0 = load_atom_coords(name)
            tasks.append(("test", name, syms, 0, xyz0, args.method, args.basis))

    print(f"Running {len(tasks)} SCFs across {args.workers} worker processes...", flush=True)
    samples = []
    meta = {"method": args.method, "basis": args.basis, "element_shells": element_shells,
            "train_molecules": train_names,
            "test_molecules": test_names + (LARGE_TEST_MOLECULES if args.include_large else []),
            "entries": []}

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for done_i, rec in enumerate(ex.map(_worker_sample, tasks, chunksize=2), 1):
            if rec is not None:
                samples.append(rec)
                meta["entries"].append({
                    "idx": len(samples) - 1, "split": rec["split"], "name": rec["name"],
                    "geom_idx": rec["geom_idx"], "e_ref": rec["e_ref"],
                    "n_occ": rec["n_occ"], "ref_cycles": rec["ref_cycles"],
                })
            if done_i % 50 == 0 or done_i == len(tasks):
                print(f"  progress {done_i}/{len(tasks)} ({len(samples)} ok, {time.perf_counter()-t0:.1f}s)", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Save compact arrays indexed by sample index
    save_dict = {"meta_json": np.array(json.dumps(meta))}
    for i, rec in enumerate(samples):
        for k in ("z", "pos", "f_scf", "f_gwh", "f_minao", "f_dfj0", "s", "c_occ", "c_vir", "eps"):
            save_dict[f"{k}_{i}"] = rec[k]
    np.savez_compressed(args.out, **save_dict)
    print(f"Saved {len(samples)} geometries to {args.out} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
