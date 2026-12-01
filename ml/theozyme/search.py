"""Design optimisers that do not learn: the baselines any RL designer must beat.

All of them score designs with the quadratic barrier model, ΔΔE‡(q) = gᵀq + ½qᵀMq,
whose marginal effect of adding one residue a (charge vector a) to a design q is

    Δ(a | q) = gᵀa + aᵀMq + ½ aᵀMa

so a full sweep over every (site, residue) action is a couple of matrix products.
"""

import numpy as np

from .sites import CODES, NET


class Actions:
    """Every (site, residue) action as a dense charge vector, plus model terms."""

    def __init__(self, sites, model, relax=False):
        self.sites = sites
        self.list = [(s, c) for s in range(sites.n) for c in CODES]
        self.A = np.array([sites.vector([a]) for a in self.list])  # (n_act, K)
        self.lin = model.lin
        self.M = model.quad_relax if relax else model.quad
        self.first = self.A @ self.lin
        self.self_term = 0.5 * np.einsum("ak,kl,al->a", self.A, self.M, self.A)
        self.net = np.array([NET[c] for _, c in self.list])
        self.site = np.array([s for s, _ in self.list])
        self.relax = relax
        self.model = model

    def score(self, q):
        """ΔΔE‡ of designs with charge vectors q (D, K)."""
        q = np.atleast_2d(q)
        return q @ self.lin + 0.5 * np.einsum("dk,kl,dl->d", q, self.M, q)

    def marginal(self, q):
        return self.first + self.self_term + self.A @ (self.M @ q)

    def mask(self, design):
        s = self.sites
        n = len(design)
        if n >= s.max_residues:
            return np.zeros(len(self.list), dtype=bool)
        left = s.max_residues - n - 1
        net = sum(NET[c] for _, c in design)
        ok = np.abs(net + self.net) <= s.max_net + left
        if n:
            used = [site for site, _ in design]
            sep = s.separation
            site_ok = np.ones(s.n, dtype=bool)
            site_ok[used] = False
            site_ok &= sep[:, used].min(axis=1) >= s.min_separation
            ok &= site_ok[self.site]
        return ok


def greedy(acts, max_residues=None):
    """Add the best allowed residue while it lowers the barrier."""
    sites = acts.sites
    max_residues = max_residues or sites.max_residues
    design, q = [], np.zeros(acts.A.shape[1])
    while len(design) < max_residues:
        m = acts.marginal(q)
        mask = acts.mask(design)
        if not mask.any():
            break
        m[~mask] = np.inf
        best = int(np.argmin(m))
        trial = design + [acts.list[best]]
        if m[best] >= 0 and sites.valid(design):
            break
        design, q = trial, q + acts.A[best]
    while not sites.valid(design):  # net charge out of range: drop the least useful residue
        drop = min(range(len(design)), key=lambda i: -acts.score(q - acts.A[acts.list.index(design[i])])[0])
        q = q - acts.A[acts.list.index(design[drop])]
        design = design[:drop] + design[drop + 1:]
    return design, float(acts.score(q)[0])


def beam(acts, width=128):
    """Breadth-first beam search over designs of up to max_residues residues."""
    sites = acts.sites
    beams = [([], np.zeros(acts.A.shape[1]), 0.0)]
    best = ([], 0.0)
    seen = set()
    for _ in range(sites.max_residues):
        cand = []
        for design, q, val in beams:
            m = acts.marginal(q)
            mask = acts.mask(design)
            idx = np.where(mask)[0]
            for i in idx[np.argsort(m[idx])[: width]]:
                d = design + [acts.list[i]]
                key = tuple(sorted(d))
                if key in seen:
                    continue
                seen.add(key)
                cand.append((d, q + acts.A[i], val + m[i]))
        if not cand:
            break
        cand.sort(key=lambda x: x[2])
        beams = cand[:width]
        for d, q, v in beams:
            if v < best[1] and sites.valid(d):
                best = (d, v)
                break
    return best[0], float(best[1])


def anneal(acts, steps=20000, t0=3.0, t1=0.02, seed=0, start=None):
    """Simulated annealing over valid designs: add / remove / mutate / move moves."""
    rng = np.random.default_rng(seed)
    sites = acts.sites
    design = list(start or [])
    val = float(acts.score(sites.vector(design))[0]) if design else 0.0
    best = (list(design), val)
    for t in range(steps):
        temp = t0 * (t1 / t0) ** (t / steps)
        move = rng.integers(4)
        d = list(design)
        if move == 0 and len(d) < sites.max_residues:
            d.append((int(rng.integers(sites.n)), str(rng.choice(CODES))))
        elif move == 1 and d:
            d.pop(int(rng.integers(len(d))))
        elif move == 2 and d:
            i = int(rng.integers(len(d)))
            d[i] = (d[i][0], str(rng.choice(CODES)))
        elif move == 3 and d:
            i = int(rng.integers(len(d)))
            d[i] = (int(rng.integers(sites.n)), d[i][1])
        else:
            continue
        if not sites.valid(d):
            continue
        v = float(acts.score(sites.vector(d))[0]) if d else 0.0
        if v <= val or rng.random() < np.exp(-(v - val) / temp):
            design, val = d, v
            if v < best[1]:
                best = (list(d), v)
    return best[0], float(best[1])


def random_search(acts, n, seed=0):
    from .pipeline import random_designs

    rng = np.random.default_rng(seed)
    ds = random_designs(acts.sites, n, rng)
    vals = acts.score(np.array([acts.sites.vector(d) for d in ds]))
    i = int(np.argmin(vals))
    return ds[i], float(vals[i]), vals
