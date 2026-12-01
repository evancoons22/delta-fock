"""Where residues can go, and what a residue is.

**Sites.** Candidate positions sit on a shell around the substrate: at least 2.8 Å from
every heavy atom and 2.1 Å from every hydrogen, in *both* the reactant and the
transition state (so a residue never sits on top of a migrating atom), and at most 1 Å
further out than that. Farthest-point sampling keeps `n_sites` of them, evenly spread.

**Residues.** Each residue is two point charges on a short stalk pointing away from
the substrate: an inner point at the site and an outer point 1 Å further out along the
outward normal. That is enough to represent the electrostatics of the side chains that
active sites actually use:

| code | mimics | inner, outer charge |
|---|---|---|
| K | Lys / Arg (cation)            | +1.0, 0.0 |
| D | Asp / Glu (anion)             | −1.0, 0.0 |
| S | Ser / Thr / backbone N–H donor | +0.4, −0.4 (positive end towards the substrate) |
| O | backbone C=O / Asn acceptor   | −0.5, +0.5 (negative end towards the substrate) |

A design is a list of (site, residue) pairs. Constraints: at most `max_residues`, sites
at least 3 Å apart, net charge between −1 and +1.

**Screening.** `epsilon` divides every residue charge, the usual way theozyme and
continuum-electrostatics models stand in for the protein around an active site
(ε ≈ 4 for a protein interior). ε = 1 is bare charges in vacuum: four of them put
4–6 V/Å on the substrate, several times the ~1–1.5 V/Å that vibrational Stark
measurements find in enzyme active sites.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from . import ANGSTROM

RESIDUES = {"K": (1.0, 0.0), "D": (-1.0, 0.0), "S": (0.4, -0.4), "O": (-0.5, 0.5)}
CODES = list(RESIDUES)
NET = {c: sum(q) for c, q in RESIDUES.items()}
MIN_DIST = {1: 2.1}  # ångström, per element of the nearby atom; default below
HEAVY_MIN = 2.8


def min_dist(z):
    return MIN_DIST.get(int(z), HEAVY_MIN) * ANGSTROM


def fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5**0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)


@dataclass
class Sites:
    inner: np.ndarray  # (S, 3) bohr
    outer: np.ndarray
    normal: np.ndarray
    nearest_atom: np.ndarray  # index of the closest substrate atom (any state)
    max_residues: int = 4
    min_separation: float = 3.0 * ANGSTROM
    max_net: float = 1.0
    epsilon: float = 1.0

    @property
    def n(self):
        return len(self.inner)

    @property
    def points(self):
        """All charge positions: inner points 0..S-1, outer points S..2S-1."""
        return np.concatenate([self.inner, self.outer])

    @cached_property
    def separation(self):
        d = self.inner[:, None] - self.inner[None]
        return np.linalg.norm(d, axis=-1)

    def charges(self, design):
        """[(site, code), ...] -> sparse [(point, q), ...]."""
        out = []
        for s, c in design:
            qi, qo = RESIDUES[c]
            if qi:
                out.append((s, qi / self.epsilon))
            if qo:
                out.append((self.n + s, qo / self.epsilon))
        return out

    def vector(self, design):
        """[(site, code), ...] -> dense charge vector over all 2S points."""
        q = np.zeros(2 * self.n)
        for k, v in self.charges(design):
            q[k] += v
        return q

    def allowed(self, design, site, code):
        if len(design) >= self.max_residues:
            return False
        if any(s == site for s, _ in design):
            return False
        sep = self.separation
        if any(sep[site, s] < self.min_separation for s, _ in design):
            return False
        net = sum(NET[c] for _, c in design) + NET[code]
        # The final design must have |net| <= max_net; allow intermediate states that can
        # still get there with the residues left.
        left = self.max_residues - len(design) - 1
        return abs(net) <= self.max_net + left

    def valid(self, design):
        if len(design) > self.max_residues or len({s for s, _ in design}) != len(design):
            return False
        sep = self.separation
        for i, (a, _) in enumerate(design):
            for b, _ in design[:i]:
                if sep[a, b] < self.min_separation:
                    return False
        return abs(sum(NET[c] for _, c in design)) <= self.max_net + 1e-9


def make_sites(states, z, n_sites=48, per_atom=240, seed=0, epsilon=1.0):
    """Sites around the union of the given geometries (list of (N,3) arrays, bohr)."""
    atoms = np.concatenate([np.asarray(s) for s in states])
    zz = np.concatenate([np.asarray(z)] * len(states))
    dmin = np.array([min_dist(x) for x in zz])
    sphere = fibonacci_sphere(per_atom)
    cand = []
    for a, d in zip(atoms, dmin):
        for extra in (0.0, 0.5 * ANGSTROM):
            cand.append(a + (d + extra) * sphere)
    cand = np.concatenate(cand)
    dist = np.linalg.norm(cand[:, None] - atoms[None], axis=-1)  # (C, A)
    ok = (dist >= dmin[None] - 1e-9).all(1) & ((dist - dmin[None]).min(1) <= 1.0 * ANGSTROM)
    cand, dist = cand[ok], dist[ok]
    # Farthest-point sampling, starting from the candidate closest to the centroid's +z side
    # (deterministic).
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(cand)))]
    d2 = np.linalg.norm(cand - cand[chosen[0]], axis=1)
    while len(chosen) < min(n_sites, len(cand)):
        nxt = int(np.argmax(d2))
        chosen.append(nxt)
        d2 = np.minimum(d2, np.linalg.norm(cand - cand[nxt], axis=1))
    inner = cand[chosen]
    near = np.argmin(dist[chosen] - dmin[None], axis=1)
    normal = inner - atoms[near]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    outer = inner + 1.0 * ANGSTROM * normal
    return Sites(inner, outer, normal, near % len(z), epsilon=epsilon)
