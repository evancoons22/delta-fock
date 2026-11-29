"""Experiment C: are the designs real? Exact embedded SCF and full relaxation.

For every reaction, the designs found by each method in theozyme_design.py are scored
four ways:

  model (vertical)    second-order response model, gas-phase geometries
  model (relaxed)     ... plus the harmonic geometric-relaxation term
  exact (vertical)    embedded SCF at the gas-phase R and TS geometries
  exact (relaxed)     R minimised and TS re-optimised (P-RFO) inside the field,
                      rigid-body motion frozen; the TS is checked for exactly one
                      imaginary frequency

The largest electric field the design puts on any substrate atom is reported in V/Å
(for scale: vibrational Stark measurements give ~1–1.5 V/Å in enzyme active sites).

    uv run theozyme_verify.py
"""

import argparse
import json
import time

import numpy as np

from theozyme import KCAL
from theozyme.pipeline import Reaction, random_designs
from theozyme.reactions import REPO
from theozyme_design import ALL, FOLDS

OUT = REPO / "ml" / "results" / "theozyme"
AU_FIELD_V_PER_A = 51.422067


def max_field(rx, design):
    pts = rx.points
    q = rx.sites.charges(design)
    worst = 0.0
    for st in ("R", "TS"):
        for a in np.array(rx.prep[st]["pos"]):
            e = np.zeros(3)
            for k, v in q:
                d = a - pts[k]
                e += v * d / np.linalg.norm(d) ** 3
            worst = max(worst, np.linalg.norm(e))
    return worst * AU_FIELD_V_PER_A


def collect(name, t):
    """Designs per method for one reaction, from the design-experiment outputs."""
    base = json.loads((OUT / f"design_baselines_{t}.json").read_text())[name]
    designs = {m: base[m][0] for m in ("greedy", "beam", "anneal", "random")}
    fold = next(i for i, f in enumerate(FOLDS) if name in f)
    for feat in ("physics", "geometry"):
        p = OUT / f"meta_fold{fold}_{feat}_{t}_s0.json"
        if p.exists():
            r = json.loads(p.read_text())["results"][name]
            designs[f"meta-RL ({feat}) greedy"] = r["greedy"][0]
            designs[f"meta-RL ({feat}) best-of-32"] = r["best_of"][0]
    p = OUT / f"single_{name}_{t}_s0.json"
    if p.exists():
        designs["single-task RL"] = json.loads(p.read_text())["best_of"][0]
    return {k: [tuple(x) for x in v] for k, v in designs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reactions", nargs="+", default=ALL)
    ap.add_argument("--random", type=int, default=12, help="extra random designs for model accuracy")
    ap.add_argument("--epsilon", type=float, default=4.0)
    ap.add_argument("--no-relax", action="store_true", help="exact vertical only (cheap)")
    ap.add_argument("--freq-all", action="store_true", help="TS frequency check for random designs too")
    args = ap.parse_args()
    t = f"eps{args.epsilon:g}"
    for name in args.reactions:
        t0 = time.time()
        rx = Reaction(name, epsilon=args.epsilon)
        designs = collect(name, t)
        rng = np.random.default_rng(7)
        extra = random_designs(rx.sites, args.random, rng)
        # Methods often agree; evaluate each distinct design once.
        unique, labels = [], []
        for lab, d in list(designs.items()) + [(f"random#{i}", d) for i, d in enumerate(extra)]:
            key = tuple(sorted(d))
            for j, u in enumerate(unique):
                if tuple(sorted(u)) == key:
                    labels[j].append(lab)
                    break
            else:
                unique.append(d)
                labels.append([lab])
        ds = unique
        q = np.array([rx.sites.vector(d) for d in ds])
        mv = rx.model.change(q)
        mr = rx.model.change(q, relax=True)
        ev = rx.vertical_barrier(ds)
        if args.no_relax:
            empty = [{"energy": None} for _ in ds]
            rel = {"R": empty, "TS": empty}
        else:
            # The TS frequency check (6N gradients each) only for the designs the methods chose;
            # random designs rely on the TS staying near the gas-phase saddle (TS_rmsd).
            chosen = [i for i, lab in enumerate(labels) if not all(x.startswith("random#") for x in lab)]
            others = [i for i in range(len(ds)) if i not in chosen]
            rel = {"R": [None] * len(ds), "TS": [None] * len(ds)}
            for idx, verify in ((chosen, True), (others, args.freq_all)):
                if not idx:
                    continue
                part = rx.relaxed([ds[i] for i in idx], verify=verify)["results"]
                for st in ("R", "TS"):
                    for j, i in enumerate(idx):
                        rel[st][i] = part[st][j]
        stab = rx.srv.call(cmd="stability", designs=[rx.sparse(d) for d in ds])["results"]
        gas_stab = rx.srv.call(cmd="stability", designs=[[]])["results"]
        rows = []
        for i, (lab, d) in enumerate(zip(labels, ds)):
            R, T = rel["R"][i], rel["TS"][i]
            ok = R.get("energy") is not None and T.get("energy") is not None
            er = (T["energy"] - R["energy"]) * KCAL - rx.model.gas if ok else None
            rows.append({
                "method": lab[0], "methods": lab, "design": d, "model_vertical": float(mv[i]), "model_relaxed": float(mr[i]),
                "exact_vertical": float(ev[i]), "exact_relaxed": er,
                "R_converged": R.get("converged"), "TS_converged": T.get("converged"),
                "TS_n_imag": T.get("n_imag"), "R_rmsd": R.get("rmsd"), "TS_rmsd": T.get("rmsd"),
                "evaluations": (R.get("evaluations", 0) or 0) + (T.get("evaluations", 0) or 0),
                "max_field_V_per_A": max_field(rx, d), "n_residues": len(d),
                "stability": {st: stab[st][i] for st in ("R", "TS")},
                "error": R.get("error") or T.get("error"),
            })
        out = {"reaction": name, "title": rx.prep["title"], "gas_barrier": rx.model.gas, "rows": rows,
               "gas_stability": {st: gas_stab[st][0] for st in ("R", "TS")}, "seconds": time.time() - t0}
        out["epsilon"] = args.epsilon
        out["relaxed"] = not args.no_relax
        (OUT / f"verify_{name}_{t}{'_vertical' if args.no_relax else ''}.json").write_text(json.dumps(out))
        print(f"== {name} ({rx.prep['title']}), gas barrier {rx.model.gas:.1f} kcal/mol, {time.time() - t0:.0f} s")
        for r in [r for r in rows if not r["method"].startswith("random#")]:
            er = "  fail" if r["exact_relaxed"] is None else f"{r['exact_relaxed']:7.2f}"
            print(f"   {'/'.join(r['methods'])[:44]:44} model {r['model_relaxed']:7.2f}  exact vert {r['exact_vertical']:7.2f}  "
                  f"exact relaxed {er}  nimag {r['TS_n_imag']}  field {r['max_field_V_per_A']:.1f} V/Å", flush=True)
        ev_err = np.array([r["model_vertical"] - r["exact_vertical"] for r in rows])
        print(f"   model vs exact (vertical): MAE {np.abs(ev_err).mean():.3f}, max {np.abs(ev_err).max():.3f}",
              flush=True)
        good = [r for r in rows if r["exact_relaxed"] is not None and r["TS_n_imag"] in (1, None)
                and (r["TS_rmsd"] or 0) <= 0.5]
        if good:
            err = np.array([r["model_relaxed"] - r["exact_relaxed"] for r in good])
            print(f"   model(relaxed) vs exact(relaxed): MAE {np.abs(err).mean():.2f}, max {np.abs(err).max():.2f} "
                  f"over {len(good)}/{len(rows)} valid", flush=True)
        lows = [min(r["stability"][st].get("singlet", 9), r["stability"][st].get("triplet", 9)) for r in rows
                for st in ("R", "TS")]
        print(f"   lowest orbital-Hessian eigenvalue over all designs and states: {min(lows):.3f}", flush=True)
        rx.close()


if __name__ == "__main__":
    main()
