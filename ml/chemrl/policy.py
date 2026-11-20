"""An equivariant "learned optimiser" policy, and PPO to train it.

The policy must respect two symmetries of the problem:

* Rotation/translation. Rotating the molecule must rotate the step. The policy
  therefore only ever computes rotation-invariant *scalars* (from distances and
  projections of forces onto bonds) and uses them as coefficients of vectors that
  rotate with the molecule:

      step_i = (s / k0) * [ c_i F^_i + sum_j ( w_ij r^_ij + v_ij F^_j ) ]

  r^_ij is the unit vector from atom i to j and F^ = F / s the normalised forces.

* Scale. Converging means shrinking steps from ~0.3 bohr to ~1e-5 bohr. With
  s = rms |F| factored out, the network only decides O(1) coefficients, and the step
  vanishes when the forces do, so the true stationary point is a fixed point of the
  policy no matter how imperfect the network is. With c = 1 and w = v = 0 this is
  steepest descent with step F / k0, the initialisation used here. A Newton step is the special case where the coefficients
  reproduce the inverse Hessian: the policy is a *geometry-dependent preconditioner*.

Because the coefficients are per-atom and per-pair, the same network applies to any
molecule; only the element embedding would need more data.
"""

import math

import torch
from torch import nn

from .schnet import RadialBasis, pair_geometry

# Step scale in hartree/bohr². Steepest descent x += F / K0 is only stable when K0 is
# above half the largest Hessian eigenvalue (1.43 for water), so the BFGS default of
# 0.5 would start the policy off oscillating at the trust radius with nothing to learn from.
K0 = 1.0


def mlp(n_in, hidden, n_out):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
                         nn.SiLU(), nn.Linear(hidden, n_out))


class Features(nn.Module):
    """Invariant per-pair and per-atom descriptors of (geometry, forces)."""

    def __init__(self, hidden, n_rbf=16, max_z=20):
        super().__init__()
        self.embed = nn.Embedding(max_z, 8)
        self.rbf = RadialBasis(n_rbf, 0.5, 6.0)
        self.n_pair = n_rbf + 16 + 4
        self.pair = mlp(self.n_pair, hidden, hidden)
        self.atom = mlp(hidden + 8 + 2, hidden, hidden)

    def forward(self, z, pos, force):
        b, n = pos.shape[:2]
        d, u = pair_geometry(pos)
        s = force.pow(2).sum(-1).mean(-1).sqrt().clamp_min(1e-12)  # rms |F|, (B,)
        fh = force / s[:, None, None]
        zi = self.embed(z).expand(b, n, -1)
        fi_u = (fh[:, :, None, :] * u).sum(-1)  # F^_i . r^_ij
        fj_u = (fh[:, None, :, :] * u).sum(-1)  # F^_j . r^_ij
        fi_fj = (fh[:, :, None, :] * fh[:, None, :, :]).sum(-1)
        pair = torch.cat([self.rbf(d), zi[:, :, None].expand(-1, -1, n, -1),
                          zi[:, None].expand(-1, n, -1, -1),
                          fi_u[..., None], fj_u[..., None], fi_fj[..., None],
                          (1.0 / d)[..., None]], -1)
        mask = 1.0 - torch.eye(n, dtype=pos.dtype)
        m = (self.pair(pair) * mask[..., None]).sum(2)
        logs = (torch.log10(s) / 5.0)[:, None, None].expand(b, n, 1)
        h = self.atom(torch.cat([m, zi, fh.norm(dim=-1, keepdim=True), logs], -1))
        return h, pair, u, fh, s, mask


class Policy(nn.Module):
    def __init__(self, hidden=64, init_log_std=-2.0):
        super().__init__()
        self.features = Features(hidden)
        self.pair_head = mlp(2 * hidden + self.features.n_pair, hidden, 2)
        self.atom_head = mlp(hidden, hidden, 1)
        self.value_features = Features(hidden)
        self.value_head = mlp(hidden, hidden, 1)
        # Exploration noise, in the same scaled units as the bracket above.
        self.log_std = nn.Parameter(torch.tensor(init_log_std))
        for head in (self.pair_head, self.atom_head, self.value_head):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.double()

    def mean_action(self, z, pos, force):
        """Scaled mean action a (B,N,3) and the scale (B,): step = scale * a."""
        h, pair, u, fh, s, mask = self.features(z, pos, force)
        n = pos.shape[1]
        hij = torch.cat([h[:, :, None].expand(-1, -1, n, -1),
                         h[:, None].expand(-1, n, -1, -1), pair], -1)
        wv = self.pair_head(hij) * mask[..., None]
        c = 1.0 + self.atom_head(h)  # start as steepest descent
        a = c * fh + (wv[..., 0:1] * u).sum(2) + (wv[..., 1:2] * fh[:, None]).sum(2)
        return a, s / K0

    def value(self, z, pos, force):
        h = self.value_features(z, pos, force)[0]
        return self.value_head(h.mean(1)).squeeze(-1)

    def act(self, z, obs, deterministic=False):
        """Returns (step in bohr, scaled action, log-prob)."""
        a_mean, scale = self.mean_action(z, obs["pos"], obs["force"])
        a = a_mean if deterministic else a_mean + self.log_std.exp() * torch.randn_like(a_mean)
        return scale[:, None, None] * a, a, self.log_prob(a_mean, a)

    def log_prob(self, a_mean, a):
        var = (2 * self.log_std).exp()
        return (-(a - a_mean) ** 2 / (2 * var) - self.log_std - 0.5 * math.log(2 * math.pi)).sum((1, 2))


# ---------------------------------------------------------------------------------
# PPO
# ---------------------------------------------------------------------------------

def collect(env, policy, n_steps, gamma, lam):
    """Run `n_steps` in every environment (auto-resetting finished episodes) and
    return a flat batch with GAE advantages, plus episode statistics."""
    z = env.z
    buf = {k: [] for k in ("pos", "force", "a", "logp", "value", "reward", "done")}
    stats = {"return": [], "length": [], "converged": [], "invalid": []}
    ep_return = getattr(env, "_ep_return", torch.zeros(env.n_envs, dtype=torch.float64))
    obs = env.obs()
    for _ in range(n_steps):
        with torch.no_grad():
            dx, a, logp = policy.act(z, obs)
            value = policy.value(z, obs["pos"], obs["force"])
        next_obs, reward, done, info = env.step(dx)
        for k, v in (("pos", obs["pos"]), ("force", obs["force"]), ("a", a), ("logp", logp),
                     ("value", value), ("reward", reward), ("done", done)):
            buf[k].append(v)
        ep_return = ep_return + reward
        if done.any():
            stats["return"] += ep_return[done].tolist()
            stats["length"] += next_obs["t"][done].tolist()
            stats["converged"] += info["converged"][done].tolist()
            stats["invalid"] += info["invalid"][done].tolist()
            ep_return = torch.where(done, torch.zeros_like(ep_return), ep_return)
            next_obs = env.reset(done)
        obs = next_obs
    env._ep_return = ep_return
    with torch.no_grad():
        last_value = policy.value(z, obs["pos"], obs["force"])

    # Generalised advantage estimation. Episodes are short and finite, so running
    # out of steps is treated as a real ending (no bootstrap): being slow must hurt.
    adv, gae = [], torch.zeros(env.n_envs, dtype=torch.float64)
    for t in reversed(range(n_steps)):
        nonterminal = (~buf["done"][t]).double()
        next_value = last_value if t == n_steps - 1 else buf["value"][t + 1]
        delta = buf["reward"][t] + gamma * next_value * nonterminal - buf["value"][t]
        gae = delta + gamma * lam * nonterminal * gae
        adv.append(gae)
    adv = torch.stack(adv[::-1])
    batch = {k: torch.cat(buf[k]) for k in ("pos", "force", "a", "logp")}
    batch["adv"] = adv.reshape(-1)
    batch["ret"] = (adv + torch.stack(buf["value"])).reshape(-1)
    return batch, stats


def ppo_update(policy, optimiser, batch, z, *, epochs=4, minibatch=1024, clip=0.2,
               value_coef=0.5, max_grad_norm=0.5):
    n = len(batch["adv"])
    adv = (batch["adv"] - batch["adv"].mean()) / (batch["adv"].std() + 1e-8)
    for _ in range(epochs):
        for idx in torch.randperm(n).split(minibatch):
            a_mean, _ = policy.mean_action(z, batch["pos"][idx], batch["force"][idx])
            ratio = (policy.log_prob(a_mean, batch["a"][idx]) - batch["logp"][idx]).exp()
            surrogate = torch.minimum(ratio * adv[idx], ratio.clamp(1 - clip, 1 + clip) * adv[idx])
            value = policy.value(z, batch["pos"][idx], batch["force"][idx])
            loss = -surrogate.mean() + value_coef * (value - batch["ret"][idx]).pow(2).mean()
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            optimiser.step()


@torch.no_grad()
def rollout(env, policy, index):
    """Deterministic episodes from `env.starts[index]`. Returns the per-step
    max-gradient trace (list of lists, entry 0 is the start geometry), final
    positions, and the invalid flags."""
    assert env.n_envs == len(index)
    obs = env.reset(index=index)
    trace = [[g] for g in obs["gmax"].tolist()]
    active = torch.ones(env.n_envs, dtype=torch.bool)
    invalid = torch.zeros(env.n_envs, dtype=torch.bool)
    final = obs["pos"].clone()
    # Step only the still-running episodes, so finished ones cost no evaluations.
    full_pos, full_grad, full_e, full_t = env.pos, env.grad, env.energy, env.t
    while active.any():
        ids = active.nonzero().squeeze(1)
        env.pos, env.grad, env.energy, env.t = full_pos[ids], full_grad[ids], full_e[ids], full_t[ids]
        env.slots = ids
        sub = env.obs()
        dx, _, _ = policy.act(env.z, sub, deterministic=True)
        nobs, _, done, info = env.step(dx)
        full_pos[ids], full_grad[ids], full_e[ids], full_t[ids] = env.pos, env.grad, env.energy, env.t
        for j, i in enumerate(ids.tolist()):
            if not info["invalid"][j]:
                trace[i].append(nobs["gmax"][j].item())
        invalid[ids] = info["invalid"]
        final[ids] = env.pos
        active[ids] = ~done
    env.pos, env.grad, env.energy, env.t = full_pos, full_grad, full_e, full_t
    env.slots = torch.arange(env.n_envs)
    return trace, final, invalid


def evals_to_reach(trace, tol):
    """Oracle evaluations used until max|g| < tol (None if never reached)."""
    for k, g in enumerate(trace):
        if g < tol:
            return k + 1
    return None
