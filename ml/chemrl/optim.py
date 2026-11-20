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


def bfgs(fn, pos, gtol=1e-4, max_step=0.3, max_steps=300, k0=K0):
    """Minimise fn over pos (N,3); fn(pos) -> (energy, gradient (N,3)).

    The same algorithm as the Rust optimiser (trust radius, backtracking, BFGS update
    of the inverse Hessian), usable with any energy function: a surrogate, a cheap
    Hartree-Fock, or their sum. Returns the final geometry, the inverse Hessian the
    run accumulated (a ready-made seed for a more expensive optimisation), the
    number of fn calls, and whether max |gradient| < gtol was reached."""
    n = pos.numel()
    eye = torch.eye(n, dtype=pos.dtype)
    hinv = eye / k0
    e, g = fn(pos)
    e, evals = float(e), 1
    for _ in range(max_steps):
        if g.abs().max() < gtol:
            break
        gf = g.reshape(-1)
        dx = -hinv @ gf
        if dx @ gf >= 0:
            hinv, dx = eye / k0, -gf / k0
        biggest = dx.view_as(pos).norm(dim=-1).max()
        if biggest > max_step:
            dx = dx * (max_step / biggest)
        for _ in range(10):
            e_new, g_new = fn(pos + dx.view_as(pos))
            evals += 1
            if float(e_new) <= e + 1e-10:
                break
            dx = dx * 0.5
        else:
            break
        y = g_new.reshape(-1) - gf
        sy = dx @ y
        if sy > 1e-12:
            a = eye - torch.outer(dx, y) / sy
            hinv = a @ hinv @ a.T + torch.outer(dx, dx) / sy
        pos, e, g = pos + dx.view_as(pos), float(e_new), g_new
    return {"pos": pos, "hinv": hinv, "evals": evals, "converged": bool(g.abs().max() < gtol)}
