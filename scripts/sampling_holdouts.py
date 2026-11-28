"""Run with uv run --with numpy python scripts/sampling_holdouts.py [stretch|bend]."""
import csv
import sys
import numpy as np
from transfer_sampling import DATA, NAMES, episode

BUDGETS = [8, 12, 16]
METHODS = ["uniform","spaced","uncertainty","policy"]

def bend_episode(s, method, weights, seed, budget):
    rng = np.random.default_rng(seed)
    xy, basis, derivative, target, delta, pool, test = s
    chosen = list(rng.choice(pool,3,replace=False))
    trace = np.zeros(5)
    while True:
        obs = basis[chosen]
        cov = np.linalg.inv(obs.T@obs + 1e-6*np.eye(obs.shape[1]))
        fit = cov@obs.T@(delta[chosen]-delta[chosen[0]])
        if len(chosen) == budget:
            break
        idx = np.setdiff1d(pool,chosen)
        x = basis[idx]
        leverage = np.log1p(((x@cov)*x).sum(axis=1))
        separation = np.linalg.norm(xy[idx,None]-xy[chosen],axis=-1).min(axis=1)
        features = np.column_stack([leverage,separation,xy[idx],x@fit])
        features -= features.mean(axis=0)
        features /= features.std(axis=0)+1e-8
        logits = features@weights
        prob = np.exp(logits-logits.max())
        prob /= prob.sum()
        if method == "spaced":
            action = separation.argmax()
        elif method == "uncertainty":
            action = leverage.argmax()
        elif method == "uniform":
            action = rng.integers(len(idx))
        else:
            action = rng.choice(len(idx),p=prob)
        trace += features[action]-prob@features
        chosen.append(idx[action])
    return np.array([abs((derivative@fit-target)[test]).mean()]),trace

def prepare(s):
    u,v = s["u"],s["v"]
    powers = [(i,j) for i in range(4) for j in range(4-i)]
    basis = np.column_stack([u**i*v**j for i,j in powers])
    radial = np.column_stack([i*u**max(0,i-1)*v**j/s["du"] for i,j in powers])
    tangent = np.column_stack([j*u**i*v**max(0,j-1)/s["dv"] for i,j in powers])
    return (np.column_stack([u,v]),basis,np.stack([radial,tangent],axis=1),
            np.column_stack([s["radial"],s["tangent"]]),s["delta"],np.arange(0,49,2),np.arange(1,49,2))

def main(mode):
    stretch = mode == "stretch"
    data = np.genfromtxt(DATA if stretch else DATA.with_name("stretch_bend.csv"),
                         names=True,delimiter=",",encoding="utf8",dtype=None)
    names = data["molecule" if stretch else "mol"]
    surfaces = {n: data[names==n] if stretch else prepare(data[names==n]) for n in set(names)}
    run = episode if stretch else bend_episode
    folds = [([n for n in NAMES if n!=test],[test]) for test in NAMES] if stretch else [
        (["h2o","ch4","nh3"][:n],["formaldehyde","ch3oh"]) for n in [1,2,3]]
    with DATA.with_name(mode+"_holdouts.csv").open("w") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["training","test","budget","method","seed","force_mae"])
        for training,tests in folds:
            weights = np.zeros(4 if stretch else 5)
            baseline = 0.
            for seed in range(1500):
                # Train at 16 calls as in the original policy; also test earlier stopping.
                err,trace = run(surfaces[training[seed%len(training)]],"policy",weights,seed,16)
                reward = -np.log1p(err.sum())
                weights += .015*(reward-baseline)*trace
                baseline += .05*(reward-baseline)
            for test in tests:
                for budget in BUDGETS:
                    for method in METHODS:
                        for seed in range(2000,2100):
                            err,_ = run(surfaces[test],method,weights,seed,budget)
                            writer.writerow(["+".join(training),test,budget,method,seed,err[0]])

if __name__ == "__main__":
    main(sys.argv[1])
