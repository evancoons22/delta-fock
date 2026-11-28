"""Cross-molecule acquisition on local bond stretches. Outputs mean force and stretch errors."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "ml/results/stretch_transfer.csv"
NAMES = ["h2", "n2", "co", "hf"]
GRID = np.linspace(-1, 1, 49)
BASIS = np.polynomial.polynomial.polyvander(GRID, 5)
POOL = np.arange(0, 49, 2)
TEST = np.arange(1, 49, 2)


def generate():
    from pyscf import gto, scf
    from tblite.interface import Calculator
    numbers = {"H": 1, "N": 7, "C": 6, "O": 8, "F": 9}
    rows = []
    for name in NAMES:
        atoms = [line.split() for line in (ROOT / f"data/molecules/{name}.xyz").read_text().splitlines()[2:]]
        length = float(atoms[1][3]) - float(atoms[0][3])
        z = np.array([numbers[a[0]] for a in atoms])
        for t in GRID:
            pos = np.zeros((2, 3))
            pos[1, 2] = length * (1+.2*t) / .529177210903
            calc = Calculator("GFN2-xTB", z, pos)
            calc.set("verbosity", 0)
            low = calc.singlepoint()
            mol = gto.M(atom=list(zip(z.tolist(), pos)), basis="cc-pvdz", unit="Bohr", verbose=0)
            mf = scf.RHF(mol).run(conv_tol=1e-11)
            if not mf.converged:
                raise RuntimeError((name, t))
            rows.append([name, length, t, mf.e_tot, low.get("energy"),
                         mf.nuc_grad_method().kernel()[1, 2], low.get("gradient")[1, 2]])
    import csv
    with DATA.open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow("molecule,r0_A,t,hf_Eh,xtb_Eh,hf_grad,xtb_grad".split(","))
        writer.writerows(rows)


def episode(surface, method, weights, seed, budget=16):
    rng = np.random.default_rng(seed)
    chosen = list(rng.choice(POOL, 3, replace=False))
    delta = (surface["hf_Eh"] - surface["xtb_Eh"]) * 627.509
    trace = np.zeros_like(weights)
    for count in range(3, budget+1):
        obs = BASIS[chosen]
        cov = np.linalg.inv(obs.T @ obs + 1e-7*np.eye(6))
        fit = cov @ obs.T @ (delta[chosen] - delta[chosen[0]])
        if count == budget:
            break
        idx = np.setdiff1d(POOL, chosen)
        x = BASIS[idx]
        leverage = np.log1p(((x @ cov)*x).sum(axis=1))
        features = np.column_stack([leverage, GRID[idx], GRID[idx]**2, x @ fit])
        features -= features.mean(axis=0)
        features /= features.std(axis=0) + 1e-8
        logits = features @ weights
        prob = np.exp(logits-logits.max())
        prob /= prob.sum()
        if method == "uncertainty":
            action = leverage.argmax()
        elif method == "spaced":
            action = np.abs(GRID[idx, None]-GRID[chosen]).min(axis=1).argmax()
        elif method == "uniform":
            action = rng.integers(len(idx))
        else:
            action = rng.choice(len(idx), p=prob)
        trace += features[action] - prob @ features
        chosen.append(idx[action])
    grad = np.polynomial.polynomial.polyval(GRID[TEST], np.polynomial.polynomial.polyder(fit))
    grad /= .2*surface["r0_A"][0]
    target = (surface["hf_grad"]-surface["xtb_grad"])[TEST]*627.509/.529177210903
    pred = surface["xtb_Eh"][TEST]*627.509 + BASIS[TEST] @ fit
    truth = surface["hf_Eh"][TEST]*627.509
    stretch_error = abs((pred[-1]-pred.min())-(truth[-1]-truth.min()))
    return np.array([abs(grad-target).mean(), stretch_error]), trace


def main():
    if "--generate" in sys.argv:
        generate()
    data = np.genfromtxt(DATA, names=True, delimiter=",", dtype=None, encoding="utf8")
    surfaces = {name: data[data["molecule"] == name] for name in NAMES}
    weights = np.zeros(4)
    baseline = 0.
    for seed in range(1500):
        errors, trace = episode(surfaces[NAMES[seed % 3]], "policy", weights, seed)
        reward = -np.log1p(errors.sum())
        weights += .015*(reward-baseline)*trace
        baseline += .05*(reward-baseline)
    for method in ["uniform", "uncertainty", "policy"]:
        result = [episode(surfaces["hf"], method, weights, seed)[0] for seed in range(2000, 2100)]
        print(method, np.mean(result, axis=0))


if __name__ == "__main__":
    main()
