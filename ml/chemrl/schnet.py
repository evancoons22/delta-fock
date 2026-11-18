"""A small SchNet-style potential: E(Z, R) from interatomic distances.

Atoms carry feature vectors that are refined by "interaction" layers, each of which
sums messages from all other atoms, weighted by a learned function of the distance.
The energy is a sum of per-atom contributions, so it is invariant to translation,
rotation and permutation of identical atoms by construction. Forces are the exact
negative gradient of the predicted energy (autograd), so they are conservative and
rotate with the molecule.

Molecules are small here, so every atom talks to every other atom (no cutoff or
neighbour list). That is the one thing to change before scaling to large systems.
"""

import torch
from torch import nn


def pair_geometry(pos):
    """Distances d (B,N,N) and unit vectors u (B,N,N,3) with u[b,i,j] pointing i -> j.
    The diagonal is set to distance 1 / vector 0 so nothing divides by zero."""
    n = pos.shape[-2]
    rij = pos[..., None, :, :] - pos[..., :, None, :]
    eye = torch.eye(n, dtype=pos.dtype, device=pos.device)
    d = torch.sqrt((rij * rij).sum(-1) + eye)
    return d, rij / d[..., None]


class RadialBasis(nn.Module):
    """Expand a distance into Gaussians centred on a grid (bohr)."""

    def __init__(self, n_rbf=32, r_min=0.5, r_max=8.0):
        super().__init__()
        self.register_buffer("centers", torch.linspace(r_min, r_max, n_rbf, dtype=torch.float64))
        self.gamma = 0.5 / ((r_max - r_min) / (n_rbf - 1)) ** 2

    def forward(self, d):
        return torch.exp(-self.gamma * (d[..., None] - self.centers) ** 2)


class Interaction(nn.Module):
    def __init__(self, hidden, n_rbf):
        super().__init__()
        self.filter = nn.Sequential(nn.Linear(n_rbf, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.pre = nn.Linear(hidden, hidden, bias=False)
        self.post = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def forward(self, x, rbf, mask):
        w = self.filter(rbf) * mask[..., None]  # (B,N,N,H), no self-interaction
        return x + self.post((w * self.pre(x)[:, None, :, :]).sum(2))


class SchNet(nn.Module):
    def __init__(self, hidden=64, n_rbf=32, n_layers=3, max_z=20):
        super().__init__()
        self.embed = nn.Embedding(max_z, hidden)
        self.rbf = RadialBasis(n_rbf)
        self.layers = nn.ModuleList(Interaction(hidden, n_rbf) for _ in range(n_layers))
        self.readout = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        # Energies are ~-76 Eh with ~0.01 Eh variations: learn (E - shift) / scale.
        self.register_buffer("shift", torch.zeros((), dtype=torch.float64))
        self.register_buffer("scale", torch.ones((), dtype=torch.float64))
        self.double()

    def set_normalisation(self, energies):
        self.shift.copy_(energies.mean())
        self.scale.copy_(energies.std())

    def forward(self, z, pos):
        """z (N,) or (B,N) atomic numbers, pos (B,N,3) bohr -> energy (B,) hartree."""
        d, _ = pair_geometry(pos)
        n = pos.shape[-2]
        mask = 1.0 - torch.eye(n, dtype=pos.dtype, device=pos.device)
        rbf = self.rbf(d)
        x = self.embed(z).expand(pos.shape[0], n, -1)
        for layer in self.layers:
            x = layer(x, rbf, mask)
        return self.readout(x).sum((1, 2)) * self.scale + self.shift

    def energy_and_grad(self, z, pos, create_graph=False):
        """Energy (B,) and dE/dR (B,N,3). Forces are the negative of the gradient."""
        with torch.enable_grad():
            pos = pos.detach().requires_grad_(True)
            e = self(z, pos)
            (g,) = torch.autograd.grad(e.sum(), pos, create_graph=create_graph)
        return (e, g) if create_graph else (e.detach(), g.detach())

    def hessian(self, z, pos):
        """d²E/dR² as a (3N, 3N) matrix for one geometry pos (N,3)."""
        n = pos.shape[0]
        f = lambda x: self(z, x.view(1, n, 3))[0]
        return torch.autograd.functional.hessian(f, pos.reshape(-1).detach())


def save(model, path, **extra):
    cfg = {"hidden": model.embed.embedding_dim, "n_rbf": len(model.rbf.centers),
           "n_layers": len(model.layers)}
    torch.save({"config": cfg, "state": model.state_dict(), **extra}, path)


def load(path):
    ckpt = torch.load(path, weights_only=False)
    model = SchNet(**ckpt["config"])
    model.load_state_dict(ckpt["state"])
    return model.eval().requires_grad_(False), ckpt
