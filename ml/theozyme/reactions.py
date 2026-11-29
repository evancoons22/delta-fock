"""Model reactions and their transition states.

Each reaction is given only by its atoms and a rough transition-state guess. `prepare`
then does the chemistry with the Rust code:

1. P-RFO from the guess to a first-order saddle point (exact Hessian at the start).
2. Check there is exactly one imaginary frequency.
3. Step ±0.25 bohr along the imaginary mode and minimise each side, which gives the
   two minima the saddle connects. The one in which `reactant_bond` is shorter is the
   reactant R. (A poor man's IRC: enough to confirm the connectivity.)
4. Rotate R onto the TS frame and compute its Hessian.

The barrier is E(TS) − E(R) with both relaxed in the gas phase.

All eight are closed-shell, H–F only, and small enough for many SCFs: 1,2- and 1,3-
hydrogen shifts (the second kind is the gas-phase skeleton of enzymatic proton
transfer), nitrogen inversions, and a symmetric SN2 reaction (the haloalkane-
dehalogenase step, with F in place of Cl).
"""

import json
from dataclasses import dataclass, field

import numpy as np

from . import ANGSTROM, KCAL
from .server import REPO, Theozyme

CACHE = REPO / "data" / "theozyme"
Z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}


@dataclass
class Reaction:
    name: str
    title: str
    symbols: list
    ts_guess: list  # ångström
    reactant_bond: tuple  # atom pair whose bond exists in R and breaks at the TS
    charge: int = 0
    notes: str = ""
    z: list = field(init=False)

    def __post_init__(self):
        self.z = [Z[s] for s in self.symbols]


REACTIONS = {
    r.name: r
    for r in [
        Reaction(
            "hcn", "HCN → HNC", ["H", "C", "N"],
            [[1.1, 0.0, 0.5], [0.0, 0.0, 0.0], [0.0, 0.0, 1.17]], (0, 1),
            notes="1,2-H shift; the dipole reverses",
        ),
        Reaction(
            "h2co", "H₂CO → HCOH", ["C", "O", "H", "H"],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.28], [-0.94, 0.0, -0.55], [1.05, 0.0, 0.62]], (3, 0),
            notes="1,2-H shift to a hydroxycarbene",
        ),
        Reaction(
            "nh3", "NH₃ inversion", ["N", "H", "H", "H"],
            [[0.0, 0.0, 0.05], [1.0, 0.0, 0.0], [-0.5, 0.866, 0.0], [-0.5, -0.866, 0.0]], (0, 1),
            notes="umbrella inversion; planar TS",
        ),
        Reaction(
            "formamide", "H₂NCHO → HNCHOH", ["C", "N", "O", "H", "H", "H"],
            [[0.0, 0.0, 0.0], [-1.08, 0.70, 0.0], [1.08, 0.70, 0.0],
             [0.0, 1.40, 0.0], [0.0, -1.09, 0.0], [-2.05, 0.35, 0.0]], (3, 1),
            notes="1,3-proton shift N → O (amide → imidic acid)",
        ),
        Reaction(
            "sn2", "F⁻ + CH₃F (SN2)", ["C", "F", "F", "H", "H", "H"],
            [[0.0, 0.0, 0.0], [0.0, 0.0, -1.85], [0.0, 0.0, 1.85],
             [1.07, 0.0, 0.0], [-0.535, 0.927, 0.0], [-0.535, -0.927, 0.0]], (0, 1),
            charge=-1, notes="symmetric Walden inversion; R is the ion–dipole complex",
        ),
        Reaction(
            "ch2nh", "CH₂NH inversion", ["C", "N", "H", "H", "H"],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.26], [0.0, 0.0, 2.25], [0.94, 0.0, -0.55], [-0.94, 0.0, -0.55]],
            (1, 2), notes="in-plane N inversion through a linear C=N–H",
        ),
        Reaction(
            "vinyl", "CH₂CHOH → CH₃CHO", ["C", "C", "O", "H", "H", "H", "H"],
            [[0.0, 0.0, 0.0], [-1.10, 0.85, 0.0], [1.15, 0.80, 0.0], [0.05, 1.55, 0.0],
             [0.0, -1.09, 0.0], [-2.10, 0.45, 0.05], [-1.05, 1.60, 0.85]], (3, 2),
            notes="keto–enol 1,3-H shift O → C",
        ),
        Reaction(
            "h2co3", "H₂CO₃ → CO₂ + H₂O", ["C", "O", "O", "O", "H", "H"],
            [[0.0, 0.0, 0.0], [0.0, -1.20, 0.0], [1.20, 0.75, 0.0], [-1.15, 0.80, 0.0],
             [0.05, 1.50, 0.0], [2.05, 0.35, 0.45]], (4, 3),
            notes="carbonic-acid decomposition (4-centre H transfer)",
        ),
    ]
}


def kabsch(mobile, target):
    """Rotate and translate `mobile` (N,3) onto `target` to minimise RMSD."""
    cm, ct = mobile.mean(0), target.mean(0)
    a, b = mobile - cm, target - ct
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    return a @ rot + ct


def prepare(name, basis="6-31g*", force=False, verbose=True):
    """Find and verify the TS and reactant of a reaction; cache the result as JSON."""
    rx = REACTIONS[name]
    path = CACHE / f"{name}_{basis.replace('*', 's')}.json"
    if path.exists() and not force:
        return json.loads(path.read_text())
    CACHE.mkdir(parents=True, exist_ok=True)
    with Theozyme(rx.z, rx.charge, basis) as srv:
        guess = np.array(rx.ts_guess) * ANGSTROM
        ts = srv.call(cmd="saddle", pos=guess, verify=True, max_steps=150)
        freqs = np.array(ts["frequencies"])
        n_imag = int((freqs < -50).sum())
        if not ts["converged"] or n_imag != 1:
            raise RuntimeError(f"{name}: TS search gave converged={ts['converged']}, "
                               f"frequencies {np.round(freqs, 1)}")
        mode = np.array(ts["mode"])
        mode /= np.linalg.norm(mode)
        ts_pos = np.array(ts["pos"])
        ends = []
        for sign in (1, -1):
            start = ts_pos + sign * 0.25 * mode.reshape(-1, 3)
            opt = srv.call(cmd="optimize", pos=start, gtol=1e-5)
            if not opt["converged"]:
                raise RuntimeError(f"{name}: downhill relaxation did not converge")
            pos = np.array(opt["pos"])
            i, j = rx.reactant_bond
            ends.append((np.linalg.norm(pos[i] - pos[j]), opt["energy"], pos))
        ends.sort(key=lambda e: e[0])
        (_, e_r, r_pos), (_, e_p, p_pos) = ends
        r_pos = kabsch(r_pos, ts_pos)
        p_pos = kabsch(p_pos, ts_pos)
        r_hess = srv.call(cmd="hessian", pos=r_pos)
        if min(r_hess["frequencies"]) < -50:
            raise RuntimeError(f"{name}: reactant is not a minimum: {r_hess['frequencies'][:3]}")
    out = {
        "name": name, "title": rx.title, "symbols": rx.symbols, "z": rx.z,
        "charge": rx.charge, "basis": basis, "notes": rx.notes,
        "R": {"pos": r_pos.tolist(), "energy": e_r, "hessian": r_hess["hessian"],
              "frequencies": r_hess["frequencies"]},
        "TS": {"pos": ts_pos.tolist(), "energy": ts["energy"], "hessian": ts["hessian"],
               "frequencies": ts["frequencies"], "mode": mode.tolist()},
        "P": {"pos": p_pos.tolist(), "energy": e_p},
        "barrier_kcal": (ts["energy"] - e_r) * KCAL,
        "reaction_kcal": (e_p - e_r) * KCAL,
    }
    path.write_text(json.dumps(out))
    if verbose:
        print(f"{name:10} barrier {out['barrier_kcal']:6.1f} kcal/mol, ΔE {out['reaction_kcal']:6.1f}, "
              f"TS imaginary {ts['frequencies'][0]:.0f} cm⁻¹, {ts['steps']} P-RFO steps")
    return out
