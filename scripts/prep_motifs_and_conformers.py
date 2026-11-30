"""Relax 8 small conjugated amide/lactam/urea/ester/diazine training motifs (<=12 atoms)
plus 8 alanine_dipeptide Ramachandran conformers and 6 aspirin rotamers with GFN2-xTB.

Run from repository root:
    OMP_NUM_THREADS=1 uv run --isolated --python 3.12 --with tblite==0.8.0 --with scipy \
        python scripts/prep_motifs_and_conformers.py
Writes data/molecules/motifs_and_conformers.json.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from tblite.interface import Calculator

BOHR = 1.0 / 0.529177210903
SYM2Z = {"H": 1, "C": 6, "N": 7, "O": 8}
ROOT = Path(__file__).resolve().parent.parent
EXTRA_JSON = ROOT / "data" / "molecules" / "extra_rings_and_large.json"
OUT = ROOT / "data" / "molecules" / "motifs_and_conformers.json"

RAW_MOTIFS = {
    "urea": """
        C  0.000  0.000  0.000
        O  0.000  1.230  0.000
        N -1.160 -0.710  0.000
        N  1.160 -0.710  0.000
        H -1.180 -1.710  0.000
        H -2.020 -0.190  0.000
        H  1.180 -1.710  0.000
        H  2.020 -0.190  0.000
    """,
    "n_methylformamide": """
        C  0.000  0.000  0.000
        O  0.000  1.220  0.000
        H -0.980 -0.510  0.000
        N  1.160 -0.720  0.000
        H  1.120 -1.730  0.000
        C  2.450 -0.050  0.000
        H  3.250 -0.790  0.000
        H  2.550  0.580  0.890
        H  2.550  0.580 -0.890
    """,
    "methyl_formate": """
        C  0.000  0.000  0.000
        O  0.000  1.210  0.000
        H -0.970 -0.520  0.000
        O  1.120 -0.740  0.000
        C  2.360 -0.020  0.000
        H  3.150 -0.770  0.000
        H  2.450  0.610  0.890
        H  2.450  0.610 -0.890
    """,
    "imidazole": """
        N  0.000  1.120  0.000
        C -1.100  0.320  0.000
        N -0.690 -0.960  0.000
        C  0.690 -0.960  0.000
        C  1.100  0.320  0.000
        H  0.000  2.130  0.000
        H -2.110  0.700  0.000
        H  1.340 -1.830  0.000
        H  2.110  0.710  0.000
    """,
    "malonaldehyde": """
        C  0.000  0.000  0.000
        C -1.210  0.680  0.000
        C  1.210  0.680  0.000
        O -1.280  1.950  0.000
        O  1.280  1.950  0.000
        H  0.000 -1.090  0.000
        H -2.140  0.100  0.000
        H  2.140  0.100  0.000
        H  0.300  2.220  0.000
    """,
    "2_pyridone": """
        N  0.000  1.220  0.000
        C  1.230  0.580  0.000
        C  1.180 -0.850  0.000
        C -0.040 -1.480  0.000
        C -1.240 -0.720  0.000
        C -1.190  0.640  0.000
        O  2.280  1.220  0.000
        H  0.000  2.230  0.000
        H  2.110 -1.410  0.000
        H -0.080 -2.560  0.000
        H -2.190 -1.250  0.000
        H -2.080  1.260  0.000
    """,
    "pyrimidine": """
        N  0.000  1.340  0.000
        C  1.180  0.680  0.000
        N  1.180 -0.680  0.000
        C  0.000 -1.340  0.000
        C -1.180 -0.680  0.000
        C -1.180  0.680  0.000
        H  2.140  1.200  0.000
        H  0.000 -2.430  0.000
        H -2.130 -1.210  0.000
        H -2.130  1.210  0.000
    """,
    "methyl_acetate": """
        C -1.450 -0.450  0.000
        C  0.000  0.000  0.000
        O  0.250  1.200  0.000
        O  0.960 -0.940  0.000
        C  2.320 -0.500  0.000
        H -2.100  0.430  0.000
        H -1.650 -1.060  0.890
        H -1.650 -1.060 -0.890
        H  2.950 -1.390  0.000
        H  2.540  0.100  0.890
        H  2.540  0.100 -0.890
    """,
}


def parse_raw(txt: str):
    syms, xyz = [], []
    for line in txt.strip().splitlines():
        parts = line.split()
        syms.append(parts[0])
        xyz.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return syms, np.array(xyz, dtype=np.float64)


def dihedral_rad(p0, p1, p2, p3):
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1_u = b1 / (np.linalg.norm(b1) + 1e-12)
    v = b0 - np.dot(b0, b1_u) * b1_u
    w = b2 - np.dot(b2, b1_u) * b1_u
    x = np.dot(v, w)
    y = np.dot(np.cross(b1_u, v), w)
    return float(np.arctan2(y, x))


def rotate_subset(xyz: np.ndarray, a: int, b: int, subset: list[int], delta_rad: float) -> np.ndarray:
    out = xyz.copy()
    axis = out[b] - out[a]
    axis /= np.linalg.norm(axis) + 1e-12
    c, s = np.cos(delta_rad), np.sin(delta_rad)
    origin = out[a]
    for idx in subset:
        v = out[idx] - origin
        v_rot = v * c + np.cross(axis, v) * s + axis * np.dot(axis, v) * (1.0 - c)
        out[idx] = origin + v_rot
    return out


def set_dihedral(xyz: np.ndarray, i: int, j: int, k: int, l: int, subset: list[int], target_deg: float) -> np.ndarray:
    cur = dihedral_rad(xyz[i], xyz[j], xyz[k], xyz[l])
    tgt = np.deg2rad(target_deg)
    return rotate_subset(xyz, j, k, subset, tgt - cur)


def relax_xtb(syms: list[str], xyz_ang: np.ndarray, restraints: list[tuple[int, int, int, int, float, float]] | None = None, maxiter: int = 160):
    z = np.array([SYM2Z[s] for s in syms], dtype=np.int32)
    x0 = (xyz_ang * BOHR).reshape(-1)
    restraints = restraints or []

    def e_and_g(x):
        pos = x.reshape(-1, 3)
        calc = Calculator("GFN2-xTB", z, pos)
        calc.set("verbosity", 0)
        res = calc.singlepoint()
        e = float(res.get("energy"))
        g = np.array(res.get("gradient"), dtype=np.float64)
        # Optional dihedral harmonic restraints: k * (1 - cos(phi - phi0))
        if restraints:
            eps = 1e-4
            for i, j, k_idx, l, tgt_deg, k_force in restraints:
                phi = dihedral_rad(pos[i], pos[j], pos[k_idx], pos[l])
                tgt = np.deg2rad(tgt_deg)
                e += k_force * (1.0 - np.cos(phi - tgt))
                # Numeric gradient on the 4 atoms (tiny overhead, exact)
                for a_idx in (i, j, k_idx, l):
                    for d in range(3):
                        pos[a_idx, d] += eps
                        ep = k_force * (1.0 - np.cos(dihedral_rad(pos[i], pos[j], pos[k_idx], pos[l]) - tgt))
                        pos[a_idx, d] -= 2 * eps
                        em = k_force * (1.0 - np.cos(dihedral_rad(pos[i], pos[j], pos[k_idx], pos[l]) - tgt))
                        pos[a_idx, d] += eps
                        g[a_idx, d] += (ep - em) / (2 * eps)
        return e, g.reshape(-1)

    opt = minimize(e_and_g, x0, method="BFGS", jac=True, options={"gtol": 5e-4, "maxiter": maxiter})
    pos_ang = opt.x.reshape(-1, 3) / BOHR
    pos_ang -= pos_ang.mean(axis=0)
    dmat = np.linalg.norm(pos_ang[:, None, :] - pos_ang[None, :, :], axis=-1)
    np.fill_diagonal(dmat, 99.0)
    return pos_ang, float(opt.fun), float(np.max(np.abs(opt.jac))), float(dmat.min())


def _worker_motif(task):
    name, syms, xyz = task
    pos, e, gmax, mind = relax_xtb(syms, xyz, maxiter=200)
    return name, syms, pos, e, gmax, mind


def _worker_conf(task):
    mol_name, cid, syms, xyz, restraints = task
    pos, e, gmax, mind = relax_xtb(syms, xyz, restraints=restraints, maxiter=140)
    return mol_name, cid, syms, pos, e, gmax, mind


def main():
    extra = json.loads(EXTRA_JSON.read_text())

    # 1. Relax the 8 new small conjugated training motifs
    motif_tasks = []
    for name, raw in RAW_MOTIFS.items():
        syms, xyz = parse_raw(raw)
        motif_tasks.append((name, syms, xyz))

    # 2. Construct 8 distinct alanine_dipeptide Ramachandran conformers
    ad_syms = [a[0] for a in extra["alanine_dipeptide"]]
    ad_xyz0 = np.array([a[1] for a in extra["alanine_dipeptide"]], dtype=np.float64)
    phi_subset = [0, 1, 2, 10, 11, 12, 13]   # rotate around N(3)-CA(4)
    psi_subset = [7, 8, 9, 18, 19, 20, 21]   # rotate around CA(4)-C(6)
    # (phi, psi) targets spanning major Ramachandran regions
    ad_targets = [
        ("C5",      -155.0,  155.0),
        ("C7eq",     -82.0,   72.0),
        ("alphaR",   -65.0,  -40.0),
        ("PII",      -70.0,  145.0),
        ("beta2",   -135.0,   25.0),
        ("alphaL",    58.0,   42.0),
        ("C7ax",      72.0,  -68.0),
        ("ext_tw",  -115.0, -145.0),
    ]
    conf_tasks = []
    for cid, phi_t, psi_t in ad_targets:
        xyz = set_dihedral(ad_xyz0, 1, 3, 4, 6, phi_subset, phi_t)
        xyz = set_dihedral(xyz, 3, 4, 6, 8, psi_subset, psi_t)
        restraints = [(1, 3, 4, 6, phi_t, 0.05), (3, 4, 6, 8, psi_t, 0.05)]
        conf_tasks.append(("alanine_dipeptide", cid, ad_syms, xyz, restraints))

    # 3. Construct 6 distinct aspirin rotamers (carboxyl C0-C6, O-H C6-O8, ester C1-O10)
    asp_syms = [a[0] for a in extra["aspirin"]]
    asp_xyz0 = np.array([a[1] for a in extra["aspirin"]], dtype=np.float64)
    cooh_sub = [7, 8, 9]
    oh_sub = [9]
    ester_sub = [11, 12, 13, 18, 19, 20]
    asp_targets = [
        ("rot0_eq",     0.0,  180.0,  -90.0),
        ("rot1_cooh60", 55.0, 180.0,  -95.0),
        ("rot2_flip",  175.0, 180.0,  -90.0),
        ("rot3_estp",   15.0, 180.0,   90.0),
        ("rot4_ohsyn",   0.0,   0.0,  -90.0),
        ("rot5_twist", -60.0, 180.0,  125.0),
    ]
    for cid, d_cooh, d_oh, d_est in asp_targets:
        xyz = set_dihedral(asp_xyz0, 1, 0, 6, 8, cooh_sub, d_cooh)
        xyz = set_dihedral(xyz, 0, 6, 8, 9, oh_sub, d_oh)
        xyz = set_dihedral(xyz, 0, 1, 10, 11, ester_sub, d_est)
        restraints = [
            (1, 0, 6, 8, d_cooh, 0.04),
            (0, 6, 8, 9, d_oh, 0.04),
            (0, 1, 10, 11, d_est, 0.04),
        ]
        conf_tasks.append(("aspirin", cid, asp_syms, xyz, restraints))

    motifs_out = {}
    confs_out = {"alanine_dipeptide": [], "aspirin": []}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for name, syms, pos, e, gmax, mind in ex.map(_worker_motif, motif_tasks):
            motifs_out[name] = [[s, [round(float(v), 5) for v in c]] for s, c in zip(syms, pos)]
            print(f"motif {name:18s}: n={len(syms):2d} E_xtb={e:9.5f} |g|={gmax:.1e} min_d={mind:.3f} A", flush=True)
        for mol_name, cid, syms, pos, e, gmax, mind in ex.map(_worker_conf, conf_tasks):
            confs_out[mol_name].append({
                "conformer_id": cid,
                "e_xtb_eh": e,
                "atoms": [[s, [round(float(v), 5) for v in c]] for s, c in zip(syms, pos)],
            })
            print(f"conf  {mol_name:17s} {cid:12s}: E_xtb={e:9.5f} |g|={gmax:.1e} min_d={mind:.3f} A", flush=True)

    OUT.write_text(json.dumps({"motifs": motifs_out, "conformers": confs_out}, indent=2))
    print(f"Wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
