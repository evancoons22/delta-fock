"""Relax 3 small 5-membered training rings and 4 large unseen drug/peptide test molecules with GFN2-xTB.

Run from repository root:
    OMP_NUM_THREADS=1 uv run --isolated --python 3.12 --with tblite==0.8.0 --with scipy python scripts/prep_extra_molecules.py
Writes data/molecules/extra_rings_and_large.json.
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
OUT = Path(__file__).resolve().parent.parent / "data" / "molecules" / "extra_rings_and_large.json"

RAW = {
    "furan": """
        O  0.000  1.160  0.000
        C -1.090  0.340  0.000
        C -0.710 -0.960  0.000
        C  0.710 -0.960  0.000
        C  1.090  0.340  0.000
        H -2.050  0.820  0.000
        H -1.360 -1.820  0.000
        H  1.360 -1.820  0.000
        H  2.050  0.820  0.000
    """,
    "pyrrole": """
        N  0.000  1.120  0.000
        C -1.120  0.330  0.000
        C -0.710 -0.980  0.000
        C  0.710 -0.980  0.000
        C  1.120  0.330  0.000
        H  0.000  2.130  0.000
        H -2.110  0.760  0.000
        H -1.360 -1.840  0.000
        H  1.360 -1.840  0.000
        H  2.110  0.760  0.000
    """,
    "cyclopentadiene": """
        C  0.000  1.210  0.000
        C -1.180  0.290  0.000
        C -0.730 -0.980  0.000
        C  0.730 -0.980  0.000
        C  1.180  0.290  0.000
        H  0.000  1.870  0.880
        H  0.000  1.870 -0.880
        H -2.200  0.650  0.000
        H -1.350 -1.870  0.000
        H  1.350 -1.870  0.000
        H  2.200  0.650  0.000
    """,
    "paracetamol": """
        C  0.000  1.390  0.000
        C  1.204  0.695  0.000
        C  1.204 -0.695  0.000
        C  0.000 -1.390  0.000
        C -1.204 -0.695  0.000
        C -1.204  0.695  0.000
        O  0.000  2.760  0.000
        H  0.900  3.100  0.000
        N  0.000 -2.790  0.000
        H -0.900 -3.260  0.000
        C  1.150 -3.550  0.000
        O  2.280 -3.050  0.000
        C  0.950 -5.050  0.000
        H  2.140  1.240  0.000
        H  2.140 -1.240  0.000
        H -2.140 -1.240  0.000
        H -2.140  1.240  0.000
        H  1.920 -5.550  0.000
        H  0.390 -5.350  0.890
        H  0.390 -5.350 -0.890
    """,
    "aspirin": """
        C  0.000  0.000  0.000
        C  1.395  0.000  0.000
        C  2.092  1.208  0.000
        C  1.395  2.416  0.000
        C  0.000  2.416  0.000
        C -0.697  1.208  0.000
        C -0.750 -1.300  0.000
        O -1.960 -1.380  0.000
        O -0.020 -2.420  0.000
        H -0.580 -3.210  0.000
        O  2.090 -1.200  0.000
        C  3.000 -1.450  1.000
        O  3.250 -0.650  1.880
        C  3.620 -2.810  0.850
        H  3.175  1.208  0.000
        H  1.937  3.354  0.000
        H -0.542  3.354  0.000
        H -1.780  1.208  0.000
        H  4.350 -2.950  1.650
        H  2.850 -3.590  0.910
        H  4.120 -2.890 -0.120
    """,
    "alanine_dipeptide": """
        C -3.300  0.500  0.000
        C -2.000 -0.250  0.000
        O -1.950 -1.470  0.000
        N -0.900  0.550  0.000
        C  0.420 -0.050  0.000
        C  0.650 -0.950  1.220
        C  1.500  1.030  0.000
        O  1.250  2.230  0.000
        N  2.760  0.520  0.000
        C  3.920  1.380  0.000
        H -4.150 -0.190  0.000
        H -3.350  1.140  0.890
        H -3.350  1.140 -0.890
        H -0.980  1.560  0.000
        H  0.500 -0.680 -0.900
        H -0.100 -1.740  1.280
        H  1.640 -1.410  1.180
        H  0.580 -0.370  2.140
        H  2.890 -0.480  0.000
        H  4.840  0.790  0.000
        H  3.910  2.020  0.890
        H  3.910  2.020 -0.890
    """,
    "caffeine": """
        N -1.3091  0.5416  0.0000
        C -1.2810 -0.8407  0.0000
        N -0.0558 -1.4660  0.0000
        C  1.1419 -0.7857  0.0000
        C  1.0315  0.5902  0.0000
        C -0.1753  1.3372  0.0000
        N  2.3137  1.0575  0.0000
        C  3.1286 -0.0156  0.0000
        N  2.4563 -1.1586  0.0000
        O -2.3186 -1.4910  0.0000
        O -0.2512  2.5596  0.0000
        C -2.6258  1.1795  0.0000
        C -0.0544 -2.9277  0.0000
        C  2.7351  2.4547  0.0000
        H  4.2054  0.0445  0.0000
        H -3.3746  0.3910  0.0000
        H -2.7429  1.8054  0.8856
        H -2.7429  1.8054 -0.8856
        H  0.9718 -3.2856  0.0000
        H -0.5761 -3.3071  0.8813
        H -0.5761 -3.3071 -0.8813
        H  1.8603  3.0978  0.0000
        H  3.3376  2.6626  0.8861
        H  3.3376  2.6626 -0.8861
    """,
}


def relax_one(item):
    name, txt = item
    lines = [l.split() for l in txt.strip().splitlines() if l.strip()]
    syms = [l[0] for l in lines]
    nums = np.array([SYM2Z[s] for s in syms], dtype=np.int32)
    x0 = np.array([[float(l[1]), float(l[2]), float(l[3])] for l in lines]) * BOHR

    def fg(x):
        calc = Calculator("GFN2-xTB", nums, x.reshape(-1, 3))
        calc.set("verbosity", 0)
        res = calc.singlepoint()
        return float(res.get("energy")), res.get("gradient").ravel()

    opt = minimize(fg, x0.ravel(), jac=True, method="L-BFGS-B", options={"gtol": 5e-4, "maxiter": 100})
    pos_ang = opt.x.reshape(-1, 3) / BOHR
    d = np.linalg.norm(pos_ang[:, None] - pos_ang[None, :], axis=-1) + np.eye(len(syms)) * 99.0
    assert nums.sum() % 2 == 0 and d.min() > 0.90, f"Invalid geom for {name}: min_d={d.min()}"
    return name, len(syms), int(nums.sum()), opt.success, float(d.min()), float(np.max(np.abs(opt.jac))), [
        (s, [round(float(v), 5) for v in c]) for s, c in zip(syms, pos_ang)
    ]


def main():
    relaxed = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for name, natm, nel, ok, mind, gmax, coords in ex.map(relax_one, RAW.items()):
            print(f"{name:18s} natm={natm:2d} nelec={nel:3d} ok={ok} min_d={mind:.3f} A |g|={gmax:.2e}", flush=True)
            relaxed[name] = coords
    OUT.write_text(json.dumps(relaxed, indent=2))
    print(f"Saved {OUT}", flush=True)


if __name__ == "__main__":
    main()
