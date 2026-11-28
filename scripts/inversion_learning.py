"""Supervised surface fitting and one-step policy-gradient RL on the saved NH3 grid."""
import csv
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "ml/results/inversion/scan.csv"
KCAL = 627.509
BOHR_A = 0.529177210903


def main():
    rows = list(csv.DictReader(DATA.open()))
    # Mirror configurations are equivalent. Keep one sign throughout.
    def surface(method, key):
        records = sorted((float(r["height_A"]), float(r["radius_A"]), float(r[key]))
                         for r in rows if r["method"] == method and float(r["height_A"]) >= 0)
        return np.array(records)[:, 2].reshape(11, 9)

    hf = surface("cc-pvdz", "energy_Eh") * KCAL
    xtb = surface("GFN2-xTB", "energy_Eh") * KCAL
    grad = surface("cc-pvdz", "N_grad_z_Eh_per_bohr") * KCAL / BOHR_A
    low_grad = surface("GFN2-xTB", "N_grad_z_Eh_per_bohr") * KCAL / BOHR_A
    heights = np.arange(11) / 20
    h, r = np.meshgrid(heights / 0.5, np.linspace(-1, 1, 9), indexing="ij")
    test = np.array([2, 5, 8, 10])
    train = np.setdiff1d(np.arange(11), test)
    powers = [(i, j) for i in range(4) for j in range(4-i)]
    features = np.stack([h**(2*i) * r**j for i, j in powers], axis=-1)
    deriv = np.stack([4*i*h**max(2*i-1, 0)*r**j for i, j in powers], axis=-1)
    print("Held-out energy and axial gradient MAE (kcal/mol and kcal/mol/A)")
    for name, base, slope in [("direct", 0, 0), ("delta", xtb, low_grad)]:
        target = hf - base
        w = np.linalg.lstsq(features[train].reshape(-1, len(powers)),
                            target[train].ravel(), rcond=None)[0]
        prediction = features @ w + base
        actions = prediction[test].argmin(axis=1)
        print(name, "one-choice regret", (hf[test, actions] - hf[test].min(axis=1)).mean())
        print(name, np.abs((features @ w - target)[test]).mean(),
              np.abs((deriv @ w + slope - grad)[test]).mean())

    def regret(actions):
        return hf[test, actions] - hf[test].min(axis=1)

    # Contextual bandit: observe height, sample one radius, receive just its HF energy.
    # Use a moving baseline per training height to reduce policy-gradient variance.
    phi = np.stack([r, r*r, h*h*r, h**4*r], axis=-1)
    print("Mean held-out one-choice regret (kcal/mol)")
    print("uniform expectation", (hf[test] - hf[test].min(axis=1)[:, None]).mean())
    print("best constant training radius", regret(hf[train].mean(axis=0).argmin()).mean())
    print("xTB", regret(xtb[test].argmin(axis=1)).mean())
    for budget in [64, 512, 4096]:
        scores = []
        for seed in range(20):
            rng = np.random.default_rng(seed)
            weights = np.zeros(phi.shape[-1])
            baseline = {}
            for _ in range(budget):
                k = rng.choice(train)
                logits = phi[k] @ weights
                prob = np.exp(logits - logits.max())
                prob /= prob.sum()
                action = rng.choice(9, p=prob)
                reward = -hf[k, action]
                previous = baseline.get(k, reward)
                advantage = reward - previous
                baseline[k] = previous + 0.2 * advantage
                weights += 0.06 * advantage * (phi[k, action] - prob @ phi[k])
            scores.append(regret((phi[test] @ weights).argmax(axis=1)).mean())
        print("REINFORCE", budget, "mean / seed SD", np.mean(scores), np.std(scores))


if __name__ == "__main__":
    main()
