"""Experiment A: how cheaply can the electronic structure of an embedded molecule be
computed? A ladder of approximations to the SCF in a field of residue charges.

For every reaction, random active-site designs (1–4 residues) are scored by

  first order   E₀ + φᵀq                         electrostatics of the frozen gas density
  second order  + ½ qᵀΠq                          CPHF polarisation (no SCF per design)
  Harris(gas)   one Fock build + diagonalisation from the gas-phase density
  Harris(LR)    the same from the linear-response density P₀ + Σ q_k ∂P/∂q_k
  one step      E[P₁], the variational energy after one diagonalisation
  SCF           converged embedded SCF (the reference), from three starting densities

and compared on the barrier change ΔΔE‡ (vertical: gas-phase geometries). A distance
scan moves a single charged residue away from the substrate to show where the
perturbative rungs fail.

    uv run theozyme_ladder.py --reactions hcn h2co nh3 --designs 200
"""

import argparse
import json
import time

import numpy as np

from theozyme import ANGSTROM, KCAL
from theozyme.pipeline import Reaction, random_designs
from theozyme.reactions import REPO

OUT = REPO / "ml" / "results" / "theozyme"


def ladder(rx, designs):
    s = rx.sites
    q = np.array([s.vector(d) for d in designs])
    t = time.perf_counter()
    m1 = rx.model.change(q, order=1)
    m2 = rx.model.change(q)
    model_seconds = (time.perf_counter() - t) / len(designs)
    reply = rx.vertical(designs, ladder=True, cold=True)
    res = reply["results"]

    def barrier(key):
        return (np.array([x.get(key, np.nan) for x in res["TS"]])
                - np.array([x.get(key, np.nan) for x in res["R"]])) * KCAL - rx.model.gas

    exact = barrier("energy")
    rows = {
        "first order": m1,
        "second order": m2,
        "Harris (gas density)": barrier("harris_gas"),
        "Harris (LR density)": barrier("harris_lr"),
        "one step (gas density)": barrier("one_step_gas"),
    }
    # Per-state absolute energy errors (mEh), to separate the two states' errors.
    state_err = {}
    for st in ("R", "TS"):
        e = np.array([x["energy"] for x in res[st]])
        sm = getattr(rx.model, st)
        state_err[st] = {
            "first order": np.abs(sm.energy + sm.delta(q, order=1) - e) * 1e3,
            "second order": np.abs(sm.energy + sm.delta(q) - e) * 1e3,
            "Harris (gas density)": np.abs(np.array([x["harris_gas"] for x in res[st]]) - e) * 1e3,
            "Harris (LR density)": np.abs(np.array([x["harris_lr"] for x in res[st]]) - e) * 1e3,
        }
    iters = {k: np.array([x.get(k, np.nan) for st in ("R", "TS") for x in res[st]])
             for k in ("iterations", "iterations_lr", "iterations_cold")}
    same_state = np.array([abs(x.get("energy_cold", np.nan) - x["energy"]) < 1e-6
                           for st in ("R", "TS") for x in res[st]])
    scf_s = np.mean([x.get("seconds", np.nan) for st in ("R", "TS") for x in res[st]])
    harris_s = np.mean([x.get("harris_seconds", np.nan) for st in ("R", "TS") for x in res[st]])
    return {
        "n": len(designs),
        "exact": exact.tolist(),
        "approx": {k: v.tolist() for k, v in rows.items()},
        "mae": {k: float(np.nanmean(np.abs(v - exact))) for k, v in rows.items()},
        "max": {k: float(np.nanmax(np.abs(v - exact))) for k, v in rows.items()},
        "state_mae_mEh": {st: {k: float(np.nanmean(v)) for k, v in d.items()} for st, d in state_err.items()},
        "iterations": {k: float(np.nanmean(v)) for k, v in iters.items()},
        "cold_reaches_same_state": float(same_state.mean()),
        "seconds_per_state": {"model": model_seconds / 2, "scf_warm": scf_s, "harris": harris_s},
        "spread": float(np.std(exact)),
        "sizes": [len(d) for d in designs],
    }


def distance_scan(rx, code="K", n=14):
    """One residue on the site nearest the reacting region, slid outward along its normal."""
    s = rx.sites
    ts = np.array(rx.prep["TS"]["pos"])
    site = int(np.argmin(np.linalg.norm(s.inner[:, None] - ts[None], axis=-1).min(1)))
    d0 = np.linalg.norm(s.inner[site] - ts, axis=1).min()
    dists = np.linspace(d0, 7.0 * ANGSTROM, n)
    out = {"site": site, "code": code, "distance_A": (dists / ANGSTROM).tolist(), "rows": []}
    # The model's points are fixed, so evaluate each displaced position directly: build a
    # one-off model for the scan points and compare with exact SCF there.
    from theozyme.sites import RESIDUES

    qi, qo = RESIDUES[code]
    pts = []
    for d in dists:
        inner = s.inner[site] + (d - d0) * s.normal[site]
        pts += [inner, inner + ANGSTROM * s.normal[site]]
    pts = np.array(pts)
    states = [
        {"name": "R", "kind": "min", "pos": rx.prep["R"]["pos"]},
        {"name": "TS", "kind": "ts", "pos": rx.prep["TS"]["pos"]},
    ]
    from theozyme.model import BarrierModel

    rep = rx.srv.call(cmd="model", states=states, points=pts, geometric=False)
    bm = BarrierModel(rep)
    designs = [[[2 * i, qi]] + ([[2 * i + 1, qo]] if qo else []) for i in range(n)]
    ev = rx.srv.call(cmd="eval", designs=designs, ladder=True)["results"]
    q = np.zeros((n, len(pts)))
    for i, d in enumerate(designs):
        for k, v in d:
            q[i, k] = v

    def barrier(key):
        return (np.array([x[key] for x in ev["TS"]]) - np.array([x[key] for x in ev["R"]])) * KCAL - bm.gas

    out["exact"] = barrier("energy").tolist()
    out["first order"] = bm.change(q, order=1).tolist()
    out["second order"] = bm.change(q).tolist()
    out["Harris (gas density)"] = barrier("harris_gas").tolist()
    out["Harris (LR density)"] = barrier("harris_lr").tolist()
    # Restore the design model on the reaction's own points for later calls.
    rx._load_states(geometric=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reactions", nargs="+", default=["hcn", "h2co", "nh3", "formamide", "sn2",
                                                        "ch2nh", "vinyl", "h2co3"])
    ap.add_argument("--designs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.reactions:
        t0 = time.time()
        rx = Reaction(name)
        rng = np.random.default_rng(args.seed)
        designs = random_designs(rx.sites, args.designs, rng)
        res = ladder(rx, designs)
        res["scan_K"] = distance_scan(rx, "K")
        res["scan_D"] = distance_scan(rx, "D")
        res["reaction"] = name
        res["title"] = rx.prep["title"]
        res["gas_barrier"] = rx.model.gas
        res["n_basis"] = rx.srv.n_basis
        (OUT / f"ladder_{name}.json").write_text(json.dumps(res))
        maes = "  ".join(f"{k}: {v:.3f}" for k, v in res["mae"].items())
        print(f"{name:10} spread {res['spread']:5.2f}  MAE (kcal/mol) {maes}  "
              f"iters warm/LR/cold {res['iterations']['iterations']:.1f}/"
              f"{res['iterations']['iterations_lr']:.1f}/{res['iterations']['iterations_cold']:.1f}  "
              f"({time.time() - t0:.0f} s)", flush=True)
        rx.close()


if __name__ == "__main__":
    main()
