"""The meta-layer: a reinforcement-learning designer of electrostatic active sites.

An episode builds one design: at each step the policy either places a residue (one of
4 codes on one of S sites) or stops; at most `max_residues` placements. The reward is
the barrier lowering, −ΔΔE‡ of the final design, divided by the reaction's own scale
so that reactions with very different sensitivities weigh equally in training.

The policy never sees coordinates. It scores each candidate action from features that
any reaction provides, so one set of weights applies to every reaction:

* physics (from the response model of *this* reaction):
  first-order gain gᵀa, polarisation self term ½aᵀMa, interaction with the residues
  already placed aᵀMq, and their sum (the marginal Δ(a|q)); the separate effects on the
  reactant and the transition state; all scaled by the reaction's scale and also given
  as ranks among the allowed actions;
* bookkeeping: residue code, distance to the substrate, distance to the nearest residue
  already placed, net charge after the move, residues left.

`physics=False` drops the physics features (an ablation: can geometry alone transfer?).

Training is PPO with a per-reaction batch-mean baseline (episodes are ≤ 5 steps, so a
learned value function buys little). Meta-training samples a batch from every training
reaction each iteration; evaluation is on reactions never seen in training.
"""

import numpy as np
import torch
from torch import nn

from . import ANGSTROM, KCAL
from .search import Actions
from .sites import CODES, NET

N_PHYS = 9
N_BOOK = len(CODES) + 4


class Task:
    """One reaction as an RL task: actions, masks and features, vectorised."""

    def __init__(self, name, sites, model, relax=False, prep=None):
        self.name = name
        self.sites = sites
        self.acts = Actions(sites, model, relax=relax)
        a = self.acts
        self.n_act = len(a.list)
        self.scale = float(np.std(a.first)) or 1.0
        self.code = np.array([CODES.index(c) for _, c in a.list])
        self.sep = sites.separation
        # Distance from each site to the nearest substrate atom (any state).
        atoms = np.concatenate([np.array(prep["R"]["pos"]), np.array(prep["TS"]["pos"])]) if prep else None
        d = np.linalg.norm(sites.inner[:, None] - atoms[None], axis=-1).min(1) if prep else np.zeros(sites.n)
        self.site_dist = d / ANGSTROM
        self.e_ts = a.A @ model.TS.phi * KCAL
        self.e_r = a.A @ model.R.phi * KCAL

    def reset(self, b):
        return {
            "q": np.zeros((b, self.acts.A.shape[1])),
            "occupied": np.zeros((b, self.sites.n), bool),
            "near": np.full((b, self.sites.n), 99.0),  # distance to nearest placed residue
            "net": np.zeros(b),
            "n": np.zeros(b, int),
            "done": np.zeros(b, bool),
            "designs": [[] for _ in range(b)],
        }

    def mask(self, st):
        s = self.sites
        site = self.acts.site
        left = s.max_residues - st["n"][:, None] - 1
        ok = ~st["occupied"][:, site]
        ok &= st["near"][:, site] >= s.min_separation
        ok &= np.abs(st["net"][:, None] + self.acts.net[None]) <= s.max_net + left
        ok &= (st["n"] < s.max_residues)[:, None]
        # Stop is allowed only when the current design is valid.
        stop_ok = np.abs(st["net"]) <= s.max_net + 1e-9
        return ok, stop_ok

    def value(self, q):
        return self.acts.score(q)

    def features(self, st, physics=True):
        a = self.acts
        q = st["q"]
        b = len(q)
        inter = (q @ a.M) @ a.A.T  # (b, n_act)
        marg = a.first[None] + a.self_term[None] + inter
        sc = self.scale
        cols = []
        if physics:
            ok, _ = self.mask(st)
            m_masked = np.where(ok, marg, np.inf)
            rank = np.argsort(np.argsort(m_masked, axis=1), axis=1) / max(self.n_act - 1, 1)
            cols += [
                np.broadcast_to(a.first / sc, (b, self.n_act)),
                np.broadcast_to(a.self_term / sc, (b, self.n_act)),
                inter / sc,
                marg / sc,
                np.broadcast_to(self.e_ts / sc, (b, self.n_act)) / 10,
                np.broadcast_to(self.e_r / sc, (b, self.n_act)) / 10,
                rank,
                np.tanh(marg / sc),
                (marg < 0).astype(float),
            ]
        code = np.eye(len(CODES))[self.code]
        cols += [np.broadcast_to(code[:, i], (b, self.n_act)) for i in range(len(CODES))]
        cols += [
            np.broadcast_to(self.site_dist[a.site] - 3.0, (b, self.n_act)),
            np.minimum(st["near"][:, a.site] / ANGSTROM, 10.0) / 10.0,
            st["net"][:, None] + a.net[None],
            np.broadcast_to((self.sites.max_residues - st["n"] - 1)[:, None], (b, self.n_act)).astype(float),
        ]
        f = np.stack(cols, -1).astype(np.float32)
        cur = self.value(q) / sc
        best = np.where(self.mask(st)[0], marg, np.inf).min(1) / sc
        best = np.where(np.isfinite(best), best, 0.0)
        g = np.stack([cur, st["n"] / self.sites.max_residues, st["net"], best if physics else 0 * best], -1)
        return f, g.astype(np.float32)

    def step(self, st, action):
        """action: index into actions, or n_act for STOP."""
        a = self.acts
        for i, act in enumerate(action):
            if st["done"][i]:
                continue
            if act == self.n_act:
                st["done"][i] = True
                continue
            s, c = a.list[act]
            st["q"][i] += a.A[act]
            st["occupied"][i, s] = True
            st["near"][i] = np.minimum(st["near"][i], self.sep[s])
            st["net"][i] += NET[c]
            st["n"][i] += 1
            st["designs"][i].append((s, c))
            if st["n"][i] >= self.sites.max_residues:
                st["done"][i] = True
        return st


class Policy(nn.Module):
    def __init__(self, n_feat, n_glob=4, hidden=64):
        super().__init__()
        self.act = nn.Sequential(nn.Linear(n_feat, hidden), nn.Tanh(), nn.Linear(hidden, hidden),
                                 nn.Tanh(), nn.Linear(hidden, 1))
        self.stop = nn.Sequential(nn.Linear(n_glob, 32), nn.Tanh(), nn.Linear(32, 1))

    def logits(self, f, g, mask, stop_ok):
        la = self.act(f).squeeze(-1)
        ls = self.stop(g)
        logits = torch.cat([la, ls], -1)
        full = torch.cat([mask, stop_ok[:, None]], -1)
        return logits.masked_fill(~full, -1e9)


def rollout(task, policy, b, physics=True, greedy=False):
    """Run b episodes; returns designs, final values and the per-step tensors for PPO."""
    st = task.reset(b)
    steps = []
    while not st["done"].all():
        f, g = task.features(st, physics)
        mask, stop_ok = task.mask(st)
        # Episodes that cannot place anything must stop; an invalid design cannot stop,
        # but a non-empty allowed set always exists then (residues left > 0).
        stop_ok = stop_ok | ~mask.any(1)
        with torch.no_grad():
            lg = policy.logits(torch.from_numpy(f), torch.from_numpy(g), torch.from_numpy(mask),
                               torch.from_numpy(stop_ok))
            dist = torch.distributions.Categorical(logits=lg)
            act = lg.argmax(-1) if greedy else dist.sample()
            logp = dist.log_prob(act)
        alive = ~st["done"]
        steps.append((f, g, mask, stop_ok, act.numpy(), logp.numpy(), alive.copy()))
        st = task.step(st, act.numpy())
    vals = task.value(st["q"])
    return st["designs"], vals, steps


def ppo_update(policy, opt, batches, clip=0.2, epochs=4, ent=0.01):
    """batches: list of (steps, advantages) per task."""
    loss_total = 0.0
    for _ in range(epochs):
        loss_total = 0.0
        opt.zero_grad()
        for steps, adv in batches:
            adv_t = torch.as_tensor(adv, dtype=torch.float32)
            for f, g, mask, stop_ok, act, logp_old, alive in steps:
                idx = np.where(alive)[0]
                if len(idx) == 0:
                    continue
                lg = policy.logits(torch.from_numpy(f[idx]), torch.from_numpy(g[idx]),
                                   torch.from_numpy(mask[idx]), torch.from_numpy(stop_ok[idx]))
                dist = torch.distributions.Categorical(logits=lg)
                lp = dist.log_prob(torch.as_tensor(act[idx]))
                ratio = torch.exp(lp - torch.as_tensor(logp_old[idx]))
                a = adv_t[idx]
                surr = torch.min(ratio * a, torch.clamp(ratio, 1 - clip, 1 + clip) * a)
                loss = -(surr.mean()) - ent * dist.entropy().mean()
                loss.backward()
                loss_total += float(loss.detach())
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
    return loss_total


def train(tasks, iters=300, batch=64, physics=True, lr=3e-3, seed=0, log=None):
    torch.manual_seed(seed)
    n_feat = tasks[0].features(tasks[0].reset(1), physics)[0].shape[-1]
    policy = Policy(n_feat)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    history = []
    for it in range(iters):
        batches, means = [], []
        for t in tasks:
            _, vals, steps = rollout(t, policy, batch, physics)
            r = -vals / t.scale
            adv = (r - r.mean()) / (r.std() + 1e-6)
            batches.append((steps, adv))
            means.append(float(-vals.mean()))
        ppo_update(policy, opt, batches)
        history.append(means)
        if log and (it % 25 == 0 or it == iters - 1):
            log(f"  iter {it:4d}  mean barrier lowering per task: "
                + " ".join(f"{t.name}={m:6.2f}" for t, m in zip(tasks, means)))
    return policy, history


def evaluate(task, policy, physics=True, samples=32, seed=0):
    """Greedy rollout and best-of-`samples` stochastic rollouts (model values)."""
    torch.manual_seed(seed)
    d_g, v_g, _ = rollout(task, policy, 1, physics, greedy=True)
    d_s, v_s, _ = rollout(task, policy, samples, physics)
    i = int(np.argmin(v_s))
    return {"greedy": (d_g[0], float(v_g[0])), "best_of": (d_s[i], float(v_s[i])),
            "sample_mean": float(v_s.mean())}
