"""Budgeted NH3 acquisition. Run with uv run --with numpy python scripts/adaptive_inversion.py."""
import csv
from pathlib import Path

import numpy as np

from inversion_learning import BOHR_A, DATA, KCAL


def main():
    rows = list(csv.DictReader(Path(DATA).open()))

    def values(method, key):
        return np.array([float(row[key]) for row in rows
                         if row["method"] == method and float(row["height_A"]) >= 0])

    h = values("cc-pvdz", "height_A") / .5
    r = (values("cc-pvdz", "radius_A") - .96) / .08
    powers = [(i, j) for i in range(4) for j in range(4-i)]
    x = np.stack([h**(2*i)*r**j for i, j in powers], axis=1)
    dx = np.stack([4*i*h**max(0, 2*i-1)*r**j for i, j in powers], axis=1)
    energy = values("cc-pvdz", "energy_Eh") * KCAL
    low = values("GFN2-xTB", "energy_Eh") * KCAL
    residual = energy - low
    slope = (values("cc-pvdz", "N_grad_z_Eh_per_bohr") -
             values("GFN2-xTB", "N_grad_z_Eh_per_bohr")) * KCAL / BOHR_A
    # Disjoint radius columns retain planar and pyramidal points in every split.
    col = np.arange(len(h)) % 9
    test = np.isin(col, [2, 6])
    reward_set = np.isin(col, [1, 7])
    pool = np.flatnonzero(~(test | reward_set))

    def episode(seed, method, weights, score_set):
        rng = np.random.default_rng(seed)
        chosen = list(rng.choice(pool, 3, replace=False))
        trace = np.zeros_like(weights)
        for count in range(3, 17):
            obs = x[chosen]
            cov = np.linalg.inv(obs.T @ obs + .001*np.eye(x.shape[1]))
            fit = cov @ obs.T @ (residual[chosen] - residual[chosen[0]])
            if count == 16:
                break
            candidates = np.setdiff1d(pool, chosen)
            leverage = np.log1p(((x[candidates] @ cov) * x[candidates]).sum(axis=1))
            features = np.column_stack([leverage, h[candidates], r[candidates]**2,
                                        abs(dx[candidates] @ fit)])
            features -= features.mean(axis=0)
            features /= features.std(axis=0) + 1e-8
            logits = features @ weights
            prob = np.exp(logits-logits.max())
            prob /= prob.sum()
            if method == "uncertainty":
                action = leverage.argmax()
            elif method == "uniform":
                action = rng.integers(len(candidates))
            else:
                action = rng.choice(len(candidates), p=prob)
            trace += features[action] - prob @ features
            chosen.append(candidates[action])
        def barrier(e):
            return e[score_set & (h == 0)].min() - e[score_set].min()
        force = abs((dx @ fit - slope)[score_set]).mean()
        error = abs(barrier(low + x @ fit) - barrier(energy))
        return np.array([force, error]), trace

    weights = np.zeros(4)
    baseline = 0.
    for seed in range(1000):
        scores, trace = episode(seed, "policy", weights, reward_set)
        reward = -np.log1p(scores.sum())  # equal numerical weights in the reported units
        weights += .015 * (reward-baseline) * trace
        baseline += .05 * (reward-baseline)
    for method in ["uniform", "uncertainty", "policy"]:
        results = [episode(seed, method, weights, test)[0] for seed in range(2000, 2100)]
        print(method, "mean", np.mean(results, axis=0), "median", np.median(results, axis=0))


if __name__ == "__main__":
    main()
