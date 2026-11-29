"""Glue: a prepared reaction + its sites + its response model, with caching."""

import json

import numpy as np

from .model import KAPPA, BarrierModel
from .reactions import CACHE, prepare
from .server import Theozyme
from .sites import make_sites


class Reaction:
    """Everything needed to score designs for one reaction."""

    def __init__(self, name, basis="6-31g*", n_sites=48, geometric=True, server=True, threads=None,
                 kappa=KAPPA, epsilon=1.0):
        self.prep = prepare(name, basis)
        self.name = name
        self.epsilon = epsilon
        self.sites = make_sites([self.prep["R"]["pos"], self.prep["TS"]["pos"]], self.prep["z"], n_sites,
                                epsilon=epsilon)
        self.points = self.sites.points
        self.srv = Theozyme(self.prep["z"], self.prep["charge"], basis, threads=threads) if server else None
        tag = f"{name}_{basis.replace('*', 's')}_{n_sites}{'_geo' if geometric else ''}"
        path = CACHE / f"model_{tag}.json"
        if path.exists():
            reply = json.loads(path.read_text())
            if self.srv is not None:
                self._load_states(geometric=False)
        else:
            if self.srv is None:
                raise RuntimeError("model not cached; need a server")
            reply = self._load_states(geometric)
            path.write_text(json.dumps(reply))
        self.reply = reply
        self.kappa = kappa
        self.model = BarrierModel(reply, self.prep, kappa)

    def _load_states(self, geometric):
        states = [
            {"name": "R", "kind": "min", "pos": self.prep["R"]["pos"], "hessian": self.prep["R"]["hessian"]},
            {"name": "TS", "kind": "ts", "pos": self.prep["TS"]["pos"], "hessian": self.prep["TS"]["hessian"],
             "mode": self.prep["TS"]["mode"]},
        ]
        return self.srv.call(cmd="model", states=states, points=self.points, geometric=geometric)

    def sparse(self, design):
        return [[k, q] for k, q in self.sites.charges(design)]

    def vertical(self, designs, ladder=False, cold=False):
        """Exact embedded SCF at the gas-phase R and TS geometries. Returns the reply."""
        return self.srv.call(cmd="eval", designs=[self.sparse(d) for d in designs], ladder=ladder, cold=cold)

    def vertical_barrier(self, designs):
        r = self.vertical(designs)["results"]
        e_r = np.array([x["energy"] for x in r["R"]])
        e_ts = np.array([x["energy"] for x in r["TS"]])
        return (e_ts - e_r) * 627.509474 - self.model.gas

    def relaxed(self, designs, verify=False):
        return self.srv.call(cmd="relax", designs=[self.sparse(d) for d in designs], verify=verify,
                             restraint=self.kappa)

    def close(self):
        if self.srv is not None:
            self.srv.close()


def random_designs(sites, n, rng, sizes=(1, 2, 3, 4), codes=None):
    """Uniformly random valid designs."""
    from .sites import CODES

    codes = codes or CODES
    out = []
    while len(out) < n:
        k = int(rng.choice(sizes))
        d = []
        for _ in range(200):
            if len(d) == k:
                break
            s, c = int(rng.integers(sites.n)), str(rng.choice(codes))
            if sites.allowed(d, s, c):
                d.append((s, c))
        if len(d) == k and sites.valid(d):
            out.append(d)
    return out
