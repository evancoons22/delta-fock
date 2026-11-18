"""Using a surrogate potential to help a Hartree-Fock geometry optimisation."""

import torch

K0 = 0.5  # default force constant of the Rust BFGS, used for the modes the surrogate cannot supply


def inverse_hessian(model, z, pos, floor=0.02):
    """Positive-definite inverse of the surrogate Hessian. The six translation /
    rotation modes (and any negative curvature) are replaced by the default K0."""
    lam, vec = torch.linalg.eigh(model.hessian(z, pos))
    lam = torch.where(lam < floor, torch.full_like(lam, K0), lam)
    return (vec / lam) @ vec.T


def surrogate_minimum(model, z, pos, max_step=0.3, tol=1e-8, max_iter=200):
    """Newton's method on the surrogate surface, with a trust radius and
    backtracking so the surrogate energy never rises. Costs no HF evaluations."""
    e, g = model.energy_and_grad(z, pos[None])
    for _ in range(max_iter):
        if g.abs().max() < tol:
            break
        dx = -(inverse_hessian(model, z, pos) @ g.reshape(-1)).view_as(pos)
        dx = dx * min(1.0, max_step / dx.norm(dim=-1).max().item())
        for _ in range(12):
            e_new, g_new = model.energy_and_grad(z, (pos + dx)[None])
            if e_new <= e + 1e-12:
                break
            dx = dx * 0.5
        else:
            break
        pos, e, g = pos + dx, e_new, g_new
    return pos
