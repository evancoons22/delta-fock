"""Geometry optimisation as a (batched) reinforcement-learning environment.

    state   atomic numbers, positions, and the energy + forces at those positions
    action  a displacement of every atom (bohr)
    step    move the atoms, ask the oracle for the new energy and forces
    reward  progress towards a stationary point, minus a fixed price per step
    done    converged (max |dE/dR| < gtol), unphysical geometry, or out of steps

Every step costs exactly one oracle evaluation, so "episode length + 1" (the +1 is
the evaluation at the start geometry) is directly comparable with the number of
energy+gradient evaluations a BFGS run needs.

The oracle is pluggable (see `oracle.py`): the same environment runs on real
Hartree-Fock or on a neural surrogate, which is what makes "train on the surrogate,
validate on Hartree-Fock" a one-line switch.

Two rewards are implemented, to compare:

* ``energy``    r = (E_before - E_after) / energy_scale - step_cost.
                The obvious choice. Near the minimum the energy is quadratic in the
                remaining error, so going from |g| = 1e-3 to 1e-5 changes E by
                ~1e-6 Eh: the reward carries no signal for tight convergence.
* ``log_grad``  r = log10(g_before) - log10(g_after) - step_cost, g = max |dE/dR|.
                "Orders of magnitude of gradient removed". Scale-free: the last
                factor of ten is worth as much as the first. The shaping term
                telescopes, so the return is fixed by where the episode starts and
                ends plus the step price; the policy is paid for converging fast.

"Physically unrealistic" is defined exactly as in dataset generation: some
interatomic distance outside [min_ratio, max_ratio] x its equilibrium value (or the
SCF failing). That ends the episode with a penalty. On a surrogate this also stops
the policy from wandering to where the surrogate was never trained and exploiting
its errors there.
"""

import torch

from .schnet import pair_geometry


class GeomOptEnv:
    def __init__(self, oracle, starts, ref_pos, *, gtol=1e-5, max_steps=15, max_step=0.3,
                 min_ratio=0.6, max_ratio=1.7, reward="log_grad", step_cost=0.2,
                 energy_scale=0.01, invalid_penalty=3.0, n_envs=None, seed=0):
        self.oracle, self.starts = oracle, starts
        self.z = oracle.z
        self.gtol, self.max_steps, self.max_step = gtol, max_steps, max_step
        self.reward_kind, self.step_cost = reward, step_cost
        self.energy_scale, self.invalid_penalty = energy_scale, invalid_penalty
        d0, _ = pair_geometry(ref_pos)
        self.d_lo, self.d_hi = min_ratio * d0, max_ratio * d0
        self.n_envs = n_envs or len(starts)
        self.rng = torch.Generator().manual_seed(seed)
        self.slots = torch.arange(self.n_envs)

    # -- helpers ---------------------------------------------------------------

    def _valid(self, pos):
        d, _ = pair_geometry(pos)
        off = ~torch.eye(d.shape[-1], dtype=torch.bool)
        return (((d >= self.d_lo) & (d <= self.d_hi)) | ~off).all((1, 2))

    @staticmethod
    def gmax(grad):
        return grad.abs().amax((1, 2))

    def obs(self):
        return {"pos": self.pos.clone(), "force": -self.grad, "energy": self.energy.clone(),
                "gmax": self.gmax(self.grad), "t": self.t.clone()}

    # -- API -------------------------------------------------------------------

    def reset(self, mask=None, index=None):
        """Restart the environments selected by `mask` (default: all) from random
        start geometries, or from `starts[index]` when given."""
        if mask is None:
            mask = torch.ones(self.n_envs, dtype=torch.bool)
            self.pos = torch.zeros(self.n_envs, *self.starts.shape[1:], dtype=torch.float64)
            self.grad = torch.zeros_like(self.pos)
            self.energy = torch.zeros(self.n_envs, dtype=torch.float64)
            self.t = torch.zeros(self.n_envs, dtype=torch.long)
        k = int(mask.sum())
        if k == 0:
            return self.obs()
        if index is None:
            index = torch.randint(len(self.starts), (k,), generator=self.rng)
        pos = self.starts[index]
        e, g, ok = self.oracle(pos, self.slots[mask])
        if not ok.all():
            raise RuntimeError("oracle failed on a start geometry")
        self.pos[mask], self.energy[mask], self.grad[mask], self.t[mask] = pos, e, g, 0
        return self.obs()

    def step(self, dx):
        """dx (B,N,3) bohr. Returns (obs, reward, done, info); finished environments
        are NOT auto-reset, call `reset(done)` afterwards. `info['converged']` and
        `info['invalid']` say why an episode ended."""
        # Trust radius: no atom moves further than max_step.
        biggest = dx.norm(dim=-1).amax(1).clamp_min(1e-300)
        dx = dx * (self.max_step / biggest).clamp(max=1.0)[:, None, None]
        new_pos = self.pos + dx

        valid = self._valid(new_pos)
        e, g = self.energy.clone(), self.grad.clone()
        ev, gv, ok = self.oracle(new_pos[valid], self.slots[valid])
        e[valid], g[valid] = ev, gv
        valid[valid.clone()] = ok  # SCF failure counts as an invalid geometry

        g_old, g_new = self.gmax(self.grad), self.gmax(g)
        converged = valid & (g_new < self.gtol)
        if self.reward_kind == "log_grad":
            floor = torch.full_like(g_new, self.gtol)
            progress = torch.log10(torch.maximum(g_old, floor)) - torch.log10(torch.maximum(g_new, floor))
        elif self.reward_kind == "energy":
            progress = (self.energy - e) / self.energy_scale
        else:
            raise ValueError(self.reward_kind)
        reward = torch.where(valid, progress - self.step_cost,
                             torch.full_like(progress, -self.invalid_penalty))

        # Invalid moves are not applied: the episode ends at the last good geometry.
        self.pos = torch.where(valid[:, None, None], new_pos, self.pos)
        self.energy, self.grad = e, g
        self.t = self.t + 1
        done = converged | ~valid | (self.t >= self.max_steps)
        return self.obs(), reward, done, {"converged": converged, "invalid": ~valid}
