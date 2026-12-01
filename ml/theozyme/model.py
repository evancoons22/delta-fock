"""The second-order response model of a barrier in a field of point charges.

For a state s (reactant or transition state) with charges q on fixed points:

```
E_s(q) = E_s + φ_sᵀ q + ½ qᵀ Π_s q − ½ (P B_s q)ᵀ H_s⁺ (P B_s q) + O(q³)
         gas   electro-   polarisation   geometric relaxation
               statics    (CPHF)         (rigid body frozen)
```

* φ_s: electrostatic potential of the gas-phase state at the points (∂E/∂q).
* Π_s: polarisation response ∂²E/∂q∂q, from coupled-perturbed HF.
* B_s = ∂φ_s/∂x: how the potential changes as the nuclei move. B q is then the
  first-order force the charges exert on the nuclei, and −½ gᵀH⁺g the energy gained by
  moving to the shifted stationary point (for the TS, along the negative mode it is a
  *gain* for the barrier, the Hammond shift).
* H includes a pocket restraint κ (H → H + κ): without it, very soft modes (an NH₂
  wag with curvature 0.0008 Eh/bohr², a loose ion–dipole complex) make −½gᵀH⁺g predict
  hundreds of kcal/mol of relaxation, far outside the harmonic regime. The exact
  relaxations in the Rust code use the same restraint, so the two stay comparable.

The charge–charge interaction is identical for both states, so it cancels in the
barrier ΔE‡(q) = E_TS(q) − E_R(q). One design costs O(K²): microseconds, against two
SCF calculations (vertical) or two geometry optimisations (relaxed).
"""

import numpy as np

from . import KCAL


def rigid_body_basis(pos, z):
    """Orthonormal translations + rotations about the centre of mass (3N vectors), as in
    delta_fock::hessian::rigid_body_basis (not mass-weighted)."""
    masses = np.array([{1: 1.00782503223, 6: 12.0, 7: 14.00307400443, 8: 15.99491461957,
                        9: 18.99840316273}.get(int(x), 2.0 * x) for x in z])
    com = (masses[:, None] * pos).sum(0) / masses.sum()
    n = len(pos)
    vecs = []
    for k in range(3):
        v = np.zeros((n, 3))
        v[:, k] = 1
        vecs.append(v.ravel())
    r = pos - com
    for axis in range(3):
        e = np.zeros(3)
        e[axis] = 1
        vecs.append(np.cross(e, r).ravel())
    basis = []
    for v in vecs:
        for b in basis:
            v = v - (v @ b) * b
        nv = np.linalg.norm(v)
        if nv > 1e-6:
            basis.append(v / nv)
    return np.array(basis)


KAPPA = 0.005  # pocket restraint, hartree/bohr² per atom (≈ 11 kcal/mol/Å²)


class StateModel:
    def __init__(self, entry, pos=None, z=None, kappa=KAPPA):
        self.energy = entry["energy"]
        self.phi = np.array(entry["phi"])
        self.pol = np.array(entry["pol"])
        self.relax_matrix = None
        if "hessian" in entry and pos is not None:
            h = np.array(entry["hessian"])
            b = np.array(entry["dphi_dx"])  # (3N, K)
            rb = rigid_body_basis(np.asarray(pos), z)
            p = np.eye(len(h)) - rb.T @ rb
            # The pocket restraint ½κ|x − x₀|² adds κ to every curvature.
            hp = p @ (h + kappa * np.eye(len(h))) @ p
            w, v = np.linalg.eigh(hp)
            keep = np.abs(w) > 1e-4
            hinv = (v[:, keep] / w[keep]) @ v[:, keep].T
            pb = p @ b
            # −½ qᵀ (PB)ᵀ H⁺ (PB) q: a K × K matrix, precomputed once.
            self.relax_matrix = -0.5 * pb.T @ hinv @ pb
            self.negative_modes = int((w[keep] < 0).sum())

    def delta(self, q, relax=False, order=2):
        """Energy change (hartree) for charge vectors q (D, K) or (K,)."""
        q = np.atleast_2d(q)
        e = q @ self.phi
        if order >= 2:
            e = e + 0.5 * np.einsum("dk,kl,dl->d", q, self.pol, q)
        if relax:
            e = e + np.einsum("dk,kl,dl->d", q, self.relax_matrix, q)
        return e


class BarrierModel:
    """ΔE‡(q) = E_TS(q) − E_R(q) in kcal/mol, from two `StateModel`s."""

    def __init__(self, reply, prep=None, kappa=KAPPA):
        states = {s["name"]: s for s in reply["states"]}
        pos = {k: (prep[k]["pos"] if prep else None) for k in ("R", "TS")}
        z = prep["z"] if prep else None
        self.kappa = kappa
        self.R = StateModel(states["R"], pos["R"], z, kappa)
        self.TS = StateModel(states["TS"], pos["TS"], z, kappa)
        self.gas = (self.TS.energy - self.R.energy) * KCAL
        # Quadratic form of the barrier change: ΔΔE‡ = gᵀq + ½ qᵀ M q.
        self.lin = (self.TS.phi - self.R.phi) * KCAL
        self.quad = (self.TS.pol - self.R.pol) * KCAL
        if self.R.relax_matrix is not None:
            self.quad_relax = self.quad + 2 * (self.TS.relax_matrix - self.R.relax_matrix) * KCAL

    def change(self, q, relax=False, order=2):
        """Barrier change ΔE‡(q) − ΔE‡(0), kcal/mol."""
        q = np.atleast_2d(q)
        e = q @ self.lin
        if order >= 2:
            m = self.quad_relax if relax else self.quad
            e = e + 0.5 * np.einsum("dk,kl,dl->d", q, m, q)
        return e
