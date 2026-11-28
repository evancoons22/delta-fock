"""Fixed-budget grid barrier recovery. Run with uv run --with numpy python scripts/barrier_budget.py."""
import csv
from time import perf_counter
import numpy as np
from inversion_learning import DATA, KCAL

METHODS = ["random", "uncertainty", "targeted", "RL"]
BUDGET = 8

def experiment(rows, columns):
    def read(method, key):
        points = sorted((float(r["height_A"]), float(r["radius_A"]), float(r[key]))
                        for r in rows if r["method"] == method and float(r["height_A"]) >= 0)
        return np.array(points).reshape(11,9,3)[:,columns].reshape(-1,3)
    geom = read("cc-pvdz","energy_Eh")
    h, r = geom[:,0]/.5, (geom[:,1]-.96)/.08
    hf = geom[:,2]*KCAL
    low = read("GFN2-xTB","energy_Eh")[:,2]*KCAL
    times = read("cc-pvdz","seconds")[:,2]
    low_time = read("GFN2-xTB","seconds")[:,2].sum()
    planar = h == 0
    basis = np.column_stack([np.ones(len(h)), h*h, r, h**4, r*r, h*h*r])
    def barrier(e):
        return e[planar].min()-e.min()
    def run(method,weights,seed):
        rng = np.random.default_rng(seed)
        chosen = [rng.choice(np.flatnonzero(planar)),rng.choice(np.flatnonzero(~planar))]
        trace = np.zeros_like(weights)
        start = perf_counter()
        while True:
            obs = basis[chosen]
            cov = np.linalg.inv(obs.T@obs + .01*np.eye(obs.shape[1]))
            delta = hf[chosen]-low[chosen]
            fit = cov @ obs.T @ (delta-delta[0])
            pred = low+basis@fit
            if len(chosen)==BUDGET:
                break
            idx = np.setdiff1d(np.arange(len(h)),chosen)
            var = ((basis[idx]@cov)*basis[idx]).sum(axis=1)
            # Proximity to either barrier-defining minimum in predicted kcal/mol.
            gap = pred[idx]-np.where(planar[idx],pred[planar].min(),pred.min())
            relevance = np.exp(-gap/2)
            if method=="RL":
                features = np.column_stack([np.log1p(var), relevance, relevance*np.log1p(var),planar[idx]])
                features -= features.mean(axis=0)
                features /= features.std(axis=0)+1e-8
                logits = features@weights
                prob = np.exp(logits-logits.max())
                prob /= prob.sum()
                action = rng.choice(len(idx),p=prob)
                trace += features[action]-prob@features
            elif method=="targeted":
                action = (var*relevance).argmax()
            elif method=="uncertainty":
                action = var.argmax()
            else:
                action = rng.integers(len(idx))
            chosen.append(idx[action])
        estimate = barrier(pred)
        overhead = perf_counter()-start
        return abs(estimate-barrier(hf)),trace,overhead,low_time+times[chosen].sum()
    return run, barrier(hf)

def main():
    with DATA.open() as f:
        rows = list(csv.DictReader(f))
    train,_ = experiment(rows,[1,3,5,7])
    test,reference = experiment(rows,[0,2,4,6,8])
    out = DATA.with_name("barrier_budget.csv")
    with out.open("w") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["training_seed","start_seed","method","error_kcal","decision_s","oracle_replay_s"])
        for replicate in range(3):
            weights = np.zeros(4)
            baseline = 0.
            start = perf_counter()
            for i in range(1200):
                error,trace,_,_ = train("RL",weights,i+2000*replicate)
                reward = -np.log1p(error)
                weights += .025*(reward-baseline)*trace
                baseline += .05*(reward-baseline)
            print("training seconds",perf_counter()-start)
            for method in METHODS:
                for seed in range(10000,10100):
                    error,_,overhead,oracle = test(method,weights,seed)
                    writer.writerow([replicate,seed,method,error,overhead,oracle])
    print("reference",reference)
    data = np.genfromtxt(out,names=True,delimiter=",",encoding="utf8",dtype=None)
    for method in METHODS:
        d = data[data["method"]==method]
        print(method,*[d[k].mean() for k in ["error_kcal","decision_s","oracle_replay_s"]])
if __name__=="__main__":
    main()
