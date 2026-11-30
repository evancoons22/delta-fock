"""Exact O(3)-equivariant PaiNN backbone and fast shared-basis AO-block Hamiltonian readout.

Every block F_{AB} of an AO-basis Fock / Kohn-Sham matrix transforms under any
orthogonal transformation R in O(3) (rotations and reflections/inversions) as

    F_{AB}(R r) = D_A(R) F_{AB}(r) D_B(R)^T,

where D_A(R) is block-diagonal over shells l in {0, 1, 2} (real spherical
harmonics in PySCF ordering: s; [px, py, pz]; [dxy, dyz, dz2, dxz, dx2-y2]).

Instead of local coordinate frames (which suffer from sign flips and neighbour-tie
discontinuities), this module builds smooth O(3)-equivariant scalar and vector
representations (s_A, V_A) on atoms and (s_{AB}, V_{AB}) on atom pairs, constructs
a compact shared O(3)-equivariant tensor basis once per atom/pair from 5 equivariant
3-vectors using the five orthonormal traceless symmetric 3x3 d-basis matrices T_0..T_4,
and predicts every (l_a, l_b) block as a learned scalar linear combination of that
shared basis:

    (s, s):  1   [1]
    (s, p):  5   [e_k]                                        (p, s): transpose
    (p, p):  10  [I_3, e_a e_b^T (a,b in 0..2)]
    (s, d):  6   [e_a^T T_m e_b (a <= b in 0..2)]             (d, s): transpose
    (p, d):  21  [e_a (d_q)_m (3x6), T_m e_a (3)]             (d, p): transpose
    (d, d):  27  [I_5, d_p d_q^T (5x5), Tr(T_m e_0 e_0^T T_{m'})]

Every term is C^infty smooth, spans all sigma/pi/delta symmetries even on strictly
linear diatomics, and is exact O(3)-equivariant by construction.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
from torch import nn


def make_d_tensors(dtype=torch.float64, device=None) -> torch.Tensor:
    """Five orthonormal traceless symmetric 3x3 matrices T_m (5, 3, 3) for PySCF
    real spherical d orbitals: [dxy, dyz, dz2, dxz, dx2-y2]."""
    t = torch.zeros(5, 3, 3, dtype=dtype, device=device)
    s2 = 1.0 / math.sqrt(2.0)
    s6 = 1.0 / math.sqrt(6.0)
    t[0, 0, 1] = t[0, 1, 0] = s2          # dxy
    t[1, 1, 2] = t[1, 2, 1] = s2          # dyz
    t[2, 0, 0] = t[2, 1, 1] = -s6         # dz2
    t[2, 2, 2] = 2.0 * s6
    t[3, 0, 2] = t[3, 2, 0] = s2          # dxz
    t[4, 0, 0] = s2                       # dx2-y2
    t[4, 1, 1] = -s2
    return t


def wigner_d_matrix(rot: torch.Tensor, shells: List[int]) -> torch.Tensor:
    """Block-diagonal O(3) representation D(R) for a list of shell angular momenta l in {0,1,2}."""
    t = make_d_tensors(dtype=rot.dtype, device=rot.device)
    d2 = torch.einsum("mij,ik,nkl,jl->mn", t, rot, t, rot)
    blocks = []
    for l in shells:
        if l == 0:
            blocks.append(torch.ones(1, 1, dtype=rot.dtype, device=rot.device))
        elif l == 1:
            blocks.append(rot)
        elif l == 2:
            blocks.append(d2)
        else:
            raise ValueError(f"Unsupported angular momentum l={l}")
    return torch.block_diag(*blocks)


class RadialBasis(nn.Module):
    """Gaussian radial basis with smooth cosine cutoff."""

    def __init__(self, n_rbf: int = 24, r_min: float = 0.5, cutoff: float = 10.0):
        super().__init__()
        self.cutoff = cutoff
        self.register_buffer("centers", torch.linspace(r_min, cutoff, n_rbf))
        self.gamma = 0.5 / ((cutoff - r_min) / (n_rbf - 1)) ** 2

    def forward(self, d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        env = 0.5 * (torch.cos(math.pi * d.clamp(max=self.cutoff) / self.cutoff) + 1.0)
        env = env * (d < self.cutoff).to(d.dtype)
        rbf = torch.exp(-self.gamma * (d[..., None] - self.centers) ** 2) * env[..., None]
        return rbf, env


class PaiNNLayer(nn.Module):
    """One O(3)-equivariant PaiNN message-passing + atomwise-mixing layer."""

    def __init__(self, hidden: int, n_rbf: int, use_ln: bool = False):
        super().__init__()
        self.hidden = hidden
        self.msg_node = nn.Sequential(
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 3 * hidden)
        )
        self.msg_rbf = nn.Linear(n_rbf, 3 * hidden)
        self.vec_u = nn.Linear(hidden, hidden, bias=False)
        self.vec_w = nn.Linear(hidden, hidden, bias=False)
        self.upd_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, 3 * hidden)
        )
        self.norm = nn.LayerNorm(hidden) if use_ln else nn.Identity()

    def forward(
        self,
        s: torch.Tensor,         # (N, H)
        v: torch.Tensor,         # (N, H, 3)
        src: torch.Tensor,       # (E,)
        dst: torch.Tensor,       # (E,)
        rbf: torch.Tensor,       # (E, n_rbf)
        u_vec: torch.Tensor,     # (E, 3) unit vector src -> dst
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        phi = self.msg_node(s[src]) * self.msg_rbf(rbf)
        phi_s, phi_vv, phi_vs = phi.chunk(3, dim=-1)
        dv_edge = phi_vv[..., None] * v[src] + phi_vs[..., None] * u_vec[:, None, :]

        ds = torch.zeros_like(s)
        dv = torch.zeros_like(v)
        ds.index_add_(0, dst, phi_s)
        dv.index_add_(0, dst, dv_edge)
        s = self.norm(s + ds)
        v = v + dv

        vt = v.transpose(1, 2)
        u = self.vec_u(vt).transpose(1, 2)
        w = self.vec_w(vt).transpose(1, 2)
        w_norm = torch.sqrt((w * w).sum(-1) + 1e-12)
        uw = (u * w).sum(-1)
        a_ss, a_sv, a_vv = self.upd_mlp(torch.cat([s, w_norm], dim=-1)).chunk(3, dim=-1)
        s = self.norm(s + a_ss + a_sv * uw)
        v = v + a_vv[..., None] * u
        return s, v


BASIS_DIM = {
    (0, 0): 1,
    (0, 1): 5,
    (1, 0): 5,
    (1, 1): 14,   # I_3 (1) + e_a e_b^T (9) + Q_k (4)
    (0, 2): 10,   # e_a^T T_m e_b (6) + Tr(T_m Q_k) (4)
    (2, 0): 10,
    (1, 2): 21,
    (2, 1): 21,
    (2, 2): 31,   # I_5 (1) + d_p d_q^T (25) + Tr(T_m e0 e0^T T_m') (1) + Tr(T_m Q_k T_m') (4)
}


def build_tensor_basis(
    e: torch.Tensor, d_t: torch.Tensor, need: set, q_sym: torch.Tensor | None = None
) -> Dict[Tuple[int, int], torch.Tensor]:
    """Construct shared O(3)-equivariant tensor basis once from `e` (M, 5, 3) and optional
    symmetric rank-2 tensors `q_sym` (M, 4, 3, 3) (quadrupole terms for centrosymmetric/planar atoms)."""
    m = e.shape[0]
    dtype, device = e.dtype, e.device
    if q_sym is None:
        q_sym = torch.zeros(m, 4, 3, 3, dtype=dtype, device=device)
    basis: Dict[Tuple[int, int], torch.Tensor] = {}

    if (0, 1) in need or (1, 0) in need:
        basis[(0, 1)] = e  # (M, 5, 3)

    if (1, 1) in need:
        e3 = e[:, :3, :]  # (M, 3, 3)
        outer = torch.einsum("mai,mbj->mabij", e3, e3).reshape(m, 9, 3, 3)
        eye3 = torch.eye(3, dtype=dtype, device=device).expand(m, 1, 3, 3)
        basis[(1, 1)] = torch.cat([eye3, outer, q_sym], dim=1)  # (M, 14, 3, 3)

    need_d = any(k in need for k in ((0, 2), (2, 0), (1, 2), (2, 1), (2, 2)))
    if need_d:
        idx_a = [0, 0, 0, 1, 1, 2]
        idx_b = [0, 1, 2, 1, 2, 2]
        ea = e[:, idx_a, :]  # (M, 6, 3)
        eb = e[:, idx_b, :]  # (M, 6, 3)
        d6 = torch.einsum("mqi,dij,mqj->mqd", ea, d_t, eb)  # (M, 6, 5)
        dq = torch.einsum("mkij,dij->mkd", q_sym, d_t)  # (M, 4, 5)
        d10 = torch.cat([d6, dq], dim=1)  # (M, 10, 5)
        if (0, 2) in need or (2, 0) in need:
            basis[(0, 2)] = d10

        if (1, 2) in need or (2, 1) in need:
            e3 = e[:, :3, :]  # (M, 3, 3)
            p_d = torch.einsum("mai,mqd->maqid", e3, d6).reshape(m, 18, 3, 5)
            t_e = torch.einsum("dij,maj->maid", d_t, e3)  # (M, 3, 3, 5)
            basis[(1, 2)] = torch.cat([p_d, t_e], dim=1)  # (M, 21, 3, 5)

        if (2, 2) in need:
            # Mix 3 vector-outer d-vecs + 2 quadrupole d-vecs -> 5 d-vecs spanning full 5x5 even on planar/linear atoms
            d5 = torch.cat([d6[:, :3, :], dq[:, :2, :]], dim=1)  # (M, 5, 5)
            dd = torch.einsum("mpd,mqe->mpqde", d5, d5).reshape(m, 25, 5, 5)
            eye5 = torch.eye(5, dtype=dtype, device=device).expand(m, 1, 5, 5)
            e0 = e[:, 0, :]
            te0 = torch.einsum("dij,mj->mdi", d_t, e0)
            tr_e0 = torch.einsum("mdi,mei->mde", te0, te0).unsqueeze(1)  # (M, 1, 5, 5)
            # Quadrupole contractions Tr(T_m Q_k T_{m'}) for centrosymmetric/planar d-splitting
            tr_q = torch.einsum("dij,mkjp,epi->mkde", d_t, q_sym, d_t)  # (M, 4, 5, 5)
            basis[(2, 2)] = torch.cat([eye5, dd, tr_e0, tr_q], dim=1)  # (M, 31, 5, 5)

    return basis


class BlockHead(nn.Module):
    """Predicts a (n_ao_a x n_ao_b) O(3)-equivariant AO block from scalar features + 5 equivariant vectors."""

    def __init__(
        self,
        shells_a: List[int],
        shells_b: List[int],
        h_in: int,
        v_in: int,
        symmetric: bool = False,
    ):
        super().__init__()
        self.shells_a = list(shells_a)
        self.shells_b = list(shells_b)
        self.symmetric = symmetric
        self.n_ao_a = sum(2 * l + 1 for l in shells_a)
        self.n_ao_b = sum(2 * l + 1 for l in shells_b)
        self.v_in = v_in

        # Project v_in equivariant vectors to 5 basis vectors per item (linear, bias-free, O(3)-equivariant)
        self.vec_mix = nn.Linear(v_in, 5, bias=False)

        # Group shell pairs by canonical type (la, lb) for vectorized contractions
        self.groups: Dict[Tuple[int, int], List[Tuple[int, int, int, int, int, int]]] = {}
        self.need_types: set = set()
        off_a = 0
        for ia, la in enumerate(shells_a):
            da = 2 * la + 1
            off_b = 0
            for ib, lb in enumerate(shells_b):
                db = 2 * lb + 1
                if symmetric and ib < ia:
                    off_b += db
                    continue
                key = (la, lb)
                self.groups.setdefault(key, []).append((ia, ib, off_a, da, off_b, db))
                self.need_types.add(key)
                off_b += db
            off_a += da

        self.slices: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
        total_c = 0
        for key, items in self.groups.items():
            bdim = BASIS_DIM[key]
            cnt = len(items)
            self.slices[key] = (total_c, total_c + cnt * bdim, cnt)
            total_c += cnt * bdim

        self.coeff_head = nn.Sequential(
            nn.Linear(h_in, h_in), nn.SiLU(), nn.Linear(h_in, total_c)
        )
        nn.init.zeros_(self.coeff_head[-1].weight)
        nn.init.zeros_(self.coeff_head[-1].bias)

    def forward(
        self,
        scal: torch.Tensor,
        vecs: torch.Tensor,
        d_t: torch.Tensor,
        q_sym: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """scal: (M, h_in), vecs: (M, v_in, 3), q_sym: (M, 4, 3, 3) -> (M, n_ao_a, n_ao_b)."""
        m = scal.shape[0]
        dtype, device = scal.dtype, scal.device
        out = torch.zeros(m, self.n_ao_a, self.n_ao_b, dtype=dtype, device=device)
        if m == 0:
            return out

        e5 = self.vec_mix(vecs.transpose(1, 2)).transpose(1, 2)  # (M, 5, 3)
        e5 = e5 + vecs[:, :5, :] if self.v_in >= 5 else e5
        e5 = e5 / torch.sqrt((e5 * e5).sum(-1, keepdim=True) + 1.0)
        basis = build_tensor_basis(e5, d_t, self.need_types, q_sym=q_sym)
        coeffs = self.coeff_head(scal)  # (M, total_c)

        for key, items in self.groups.items():
            c0, c1, cnt = self.slices[key]
            bdim = BASIS_DIM[key]
            w = coeffs[:, c0:c1].view(m, cnt, bdim)  # (M, cnt, bdim)

            if key == (0, 0):
                blks = w.view(m, cnt, 1, 1)
            elif key == (0, 1):
                blks = torch.einsum("mcb,mbj->mcj", w, basis[(0, 1)]).unsqueeze(2)
            elif key == (1, 0):
                blks = torch.einsum("mcb,mbi->mci", w, basis[(0, 1)]).unsqueeze(3)
            elif key == (1, 1):
                blks = torch.einsum("mcb,mbij->mcij", w, basis[(1, 1)])
            elif key == (0, 2):
                blks = torch.einsum("mcb,mbj->mcj", w, basis[(0, 2)]).unsqueeze(2)
            elif key == (2, 0):
                blks = torch.einsum("mcb,mbi->mci", w, basis[(0, 2)]).unsqueeze(3)
            elif key == (1, 2):
                blks = torch.einsum("mcb,mbij->mcij", w, basis[(1, 2)])
            elif key == (2, 1):
                blks = torch.einsum("mcb,mbji->mcij", w, basis[(1, 2)])
            elif key == (2, 2):
                blks = torch.einsum("mcb,mbij->mcij", w, basis[(2, 2)])

            for k, (ia, ib, oa, da, ob, db) in enumerate(items):
                blk = blks[:, k]
                if self.symmetric:
                    if ia == ib:
                        out[:, oa : oa + da, ob : ob + db] = 0.5 * (blk + blk.transpose(1, 2))
                    else:
                        out[:, oa : oa + da, ob : ob + db] = blk
                        out[:, ob : ob + db, oa : oa + da] = blk.transpose(1, 2)
                else:
                    out[:, oa : oa + da, ob : ob + db] = blk

        return out


class DeltaFockNet(nn.Module):
    """Exact O(3)-equivariant neural network predicting symmetric AO matrix Delta F.

    When `use_phys_in=True`, extracts exact O(3)-invariant shell traces/anisotropies/overlaps
    and exact O(3)-equivariant on-site dipole (s-p) and quadrupole (p-p) blocks from
    `(f_base, s)` — giving the local message-passing network full-molecule electrostatic
    context without breaking O(3) equivariance.
    """

    N_NODE_PHYS = 18  # 6 shell traces + 6 shell anisotropies + 6 on-site block norms
    N_EDGE_PHYS = 10  # overlap/Fock norms, Tr(S^T F), and per-l sector norms

    def __init__(
        self,
        element_shells: Dict[int, List[int]],
        hidden: int = 64,
        n_layers: int = 3,
        n_rbf: int = 24,
        cutoff: float = 10.0,
        v_head: int = 8,
        rank: int = 4,  # kept in signature for checkpoint compatibility
        use_ln: bool = False,
        use_phys_in: bool = False,
    ):
        super().__init__()
        self.element_shells = {int(z): list(sh) for z, sh in element_shells.items()}
        self.elements = sorted(self.element_shells.keys())
        self.z_to_idx = {z: i for i, z in enumerate(self.elements)}
        self.hidden = hidden
        self.cutoff = cutoff
        self.v_head = v_head
        self.rank = rank
        self.use_ln = use_ln
        self.use_phys_in = use_phys_in

        self.embed = nn.Embedding(len(self.elements), hidden)
        self.rbf = RadialBasis(n_rbf=n_rbf, r_min=0.5, cutoff=cutoff)
        if use_phys_in:
            self.node_phys_enc = nn.Sequential(
                nn.Linear(self.N_NODE_PHYS, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
            )
            self.node_phys_vec_w = nn.Linear(2, hidden, bias=False)
            self.edge_phys_rbf = nn.Linear(self.N_EDGE_PHYS, n_rbf)
        self.layers = nn.ModuleList(PaiNNLayer(hidden, n_rbf, use_ln=use_ln) for _ in range(n_layers))

        self.node_v_proj = nn.Linear(hidden, v_head, bias=False)
        self.edge_v_proj_a = nn.Linear(hidden, v_head, bias=False)
        self.edge_v_proj_b = nn.Linear(hidden, v_head, bias=False)
        # Learned neighbor quadrupole tensor Q_A^(k) = sum_B w_k(s_B, r_AB) u_AB u_AB^T (4 channels)
        # Gives exact p_z vs (p_x, p_y) and d-orbital splitting on centrosymmetric / planar atoms (CO2, benzene).
        self.quad_node = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 4))
        self.quad_rbf = nn.Linear(n_rbf, 4)

        edge_in = 2 * hidden + n_rbf + 3 * v_head + (self.N_EDGE_PHYS if use_phys_in else 0)
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU()
        )

        self.onsite_heads = nn.ModuleDict()
        for z in self.elements:
            self.onsite_heads[str(z)] = BlockHead(
                self.element_shells[z], self.element_shells[z],
                h_in=hidden, v_in=v_head + (2 if use_phys_in else 0), symmetric=True,
            )

        self.offsite_heads = nn.ModuleDict()
        for i, za in enumerate(self.elements):
            for zb in self.elements[i:]:
                self.offsite_heads[f"{za}_{zb}"] = BlockHead(
                    self.element_shells[za], self.element_shells[zb],
                    h_in=hidden, v_in=2 * v_head + 1, symmetric=False,
                )

        self.register_buffer("d_tensors", make_d_tensors(dtype=torch.float64))

    def _extract_node_phys(
        self,
        z_list: List[int],
        ao_off: List[int],
        f_base: torch.Tensor,  # (B, M, M)
        s_mat: torch.Tensor,   # (B, M, M)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract exact O(3)-invariant node scalars (B, N, 18), O(3)-equivariant on-site
        dipole vectors (B, N, 2, 3) from (s, p) blocks, and O(3)-equivariant traceless
        quadrupoles (B, N, 2, 3, 3) from (p, p) blocks of f_base."""
        b = f_base.shape[0]
        n = len(z_list)
        dtype, device = f_base.dtype, f_base.device
        node_s = torch.zeros(b, n, self.N_NODE_PHYS, dtype=dtype, device=device)
        node_v = torch.zeros(b, n, 2, 3, dtype=dtype, device=device)
        node_q = torch.zeros(b, n, 2, 3, 3, dtype=dtype, device=device)
        eye3 = torch.eye(3, dtype=dtype, device=device)

        for i, zi in enumerate(z_list):
            o0, o1 = ao_off[i], ao_off[i + 1]
            faa = f_base[:, o0:o1, o0:o1]
            saa = s_mat[:, o0:o1, o0:o1]
            shs = self.element_shells[zi]
            # Shell offsets within atom i
            soffs = [0]
            for l in shs:
                soffs.append(soffs[-1] + 2 * l + 1)
            # Per-shell trace & traceless anisotropy (up to 6 shells)
            s_idx, p_idx, d_idx = [], [], []
            iso_part = torch.zeros_like(faa)
            for k, l in enumerate(shs):
                a0, a1 = soffs[k], soffs[k + 1]
                dim = 2 * l + 1
                blk = faa[:, a0:a1, a0:a1]
                tr_mean = torch.diagonal(blk, dim1=-2, dim2=-1).mean(dim=-1)  # (B,)
                eye_d = torch.eye(dim, dtype=dtype, device=device)
                iso_part[:, a0:a1, a0:a1] = tr_mean[:, None, None] * eye_d
                aniso = torch.linalg.norm(blk - tr_mean[:, None, None] * eye_d, dim=(-2, -1))
                if k < 6:
                    node_s[:, i, k] = torch.asinh(tr_mean)
                    node_s[:, i, 6 + k] = torch.asinh(aniso)
                if l == 0:
                    s_idx.append((a0, a1))
                elif l == 1:
                    p_idx.append((a0, a1))
                elif l == 2:
                    d_idx.append((a0, a1))

            # On-site scalar norms (6 slots: 12..17) — all strictly O(3)-invariant!
            eye_atom = torch.eye(o1 - o0, dtype=dtype, device=device)
            node_s[:, i, 12] = torch.asinh(torch.linalg.norm(faa, dim=(-2, -1)))
            node_s[:, i, 13] = torch.asinh(torch.linalg.norm(faa - iso_part, dim=(-2, -1)))
            node_s[:, i, 14] = torch.asinh(torch.linalg.norm(saa - eye_atom, dim=(-2, -1)))

            def _sector_norm(la_list, lb_list):
                if not la_list or not lb_list:
                    return torch.zeros(b, dtype=dtype, device=device)
                acc = torch.zeros(b, dtype=dtype, device=device)
                for a0, a1 in la_list:
                    for b0, b1 in lb_list:
                        acc = acc + (faa[:, a0:a1, b0:b1] ** 2).sum(dim=(-2, -1))
                return torch.asinh(torch.sqrt(acc + 1e-12))

            node_s[:, i, 15] = _sector_norm(s_idx, p_idx)
            node_s[:, i, 16] = _sector_norm(s_idx, d_idx)
            node_s[:, i, 17] = _sector_norm(p_idx, d_idx)

            # Equivariant on-site polar vectors from (s, p) blocks (sum over s shells for up to 2 p shells)
            if s_idx and p_idx:
                for pk, (p0, p1) in enumerate(p_idx[:2]):
                    v_sum = torch.zeros(b, 3, dtype=dtype, device=device)
                    for s0, s1 in s_idx:
                        v_sum = v_sum + faa[:, s0, p0:p1]
                    node_v[:, i, pk, :] = v_sum / torch.sqrt((v_sum * v_sum).sum(-1, keepdim=True) + 1.0)

            # Equivariant traceless symmetric quadrupoles from diagonal (p, p) blocks (up to 2 p shells)
            for pk, (p0, p1) in enumerate(p_idx[:2]):
                bpp = 0.5 * (faa[:, p0:p1, p0:p1] + faa[:, p0:p1, p0:p1].transpose(1, 2))
                tr = torch.diagonal(bpp, dim1=-2, dim2=-1).mean(dim=-1)
                qpp = bpp - tr[:, None, None] * eye3
                qn = torch.sqrt((qpp * qpp).sum(dim=(-2, -1), keepdim=True) + 1.0)
                node_q[:, i, pk] = qpp / qn

        return node_s, node_v, node_q

    def _extract_pair_phys(
        self,
        z_list: List[int],
        ao_off: List[int],
        pairs: List[Tuple[int, int]],
        f_base: torch.Tensor,  # (B, M, M)
        s_mat: torch.Tensor,   # (B, M, M)
    ) -> torch.Tensor:
        """Exact O(3)-invariant pair features (B, P, 10) for a list of ordered pairs (a, b)."""
        b = f_base.shape[0]
        p_cnt = len(pairs)
        dtype, device = f_base.dtype, f_base.device
        out = torch.zeros(b, p_cnt, self.N_EDGE_PHYS, dtype=dtype, device=device)
        # Precompute per-element shell angular-momentum index masks
        l_masks: Dict[int, Dict[int, List[int]]] = {}
        for z_val, shs in self.element_shells.items():
            lm = {0: [], 1: [], 2: []}
            idx = 0
            for l in shs:
                d = 2 * l + 1
                lm[l].extend(range(idx, idx + d))
                idx += d
            l_masks[z_val] = lm

        for k, (a, c) in enumerate(pairs):
            oa0, oa1 = ao_off[a], ao_off[a + 1]
            oc0, oc1 = ao_off[c], ao_off[c + 1]
            fab = f_base[:, oa0:oa1, oc0:oc1]
            sab = s_mat[:, oa0:oa1, oc0:oc1]
            sn = torch.sqrt((sab * sab).sum(dim=(-2, -1)) + 1e-12)
            fn = torch.sqrt((fab * fab).sum(dim=(-2, -1)) + 1e-12)
            sf = (sab * fab).sum(dim=(-2, -1))
            ss = (sab * sab).sum(dim=(-2, -1))
            out[:, k, 0] = sn
            out[:, k, 1] = torch.log1p(sn)
            out[:, k, 2] = torch.asinh(fn)
            out[:, k, 3] = torch.asinh(sf)
            out[:, k, 4] = torch.asinh(ss)
            out[:, k, 5] = torch.asinh((fab * fab).sum(dim=(-2, -1)))

            ma = l_masks[z_list[a]]
            mc = l_masks[z_list[c]]

            def _sub(la, lc):
                if not ma[la] or not mc[lc]:
                    return torch.zeros(b, dtype=dtype, device=device)
                blk = fab[:, ma[la]][:, :, mc[lc]]
                return (blk * blk).sum(dim=(-2, -1))

            out[:, k, 6] = torch.asinh(torch.sqrt(_sub(0, 0) + 1e-12))
            out[:, k, 7] = torch.asinh(torch.sqrt(_sub(0, 1) + _sub(1, 0) + 1e-12))
            out[:, k, 8] = torch.asinh(torch.sqrt(_sub(1, 1) + 1e-12))
            d_tot = _sub(0, 2) + _sub(2, 0) + _sub(1, 2) + _sub(2, 1) + _sub(2, 2)
            out[:, k, 9] = torch.asinh(torch.sqrt(d_tot + 1e-12))
        return out

    def forward(
        self,
        z: torch.Tensor,
        pos: torch.Tensor,
        f_base: torch.Tensor | None = None,
        s_mat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict symmetric Delta F:
          pos (N, 3)    -> (n_ao, n_ao)
          pos (B, N, 3) -> (B, n_ao, n_ao)
        """
        if pos.ndim == 2:
            fb = f_base.unsqueeze(0) if f_base is not None else None
            sm = s_mat.unsqueeze(0) if s_mat is not None else None
            return self.forward_batch(z, pos.unsqueeze(0), fb, sm)[0]
        return self.forward_batch(z, pos, f_base, s_mat)

    def forward_batch(
        self,
        z: torch.Tensor,
        pos: torch.Tensor,
        f_base: torch.Tensor | None = None,
        s_mat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Batched prediction for B geometries of the same molecule: z (N,), pos (B, N, 3) -> (B, n_ao, n_ao)."""
        b, n, _ = pos.shape
        dtype, device = pos.dtype, pos.device
        d_t = self.d_tensors.to(dtype=dtype, device=device)

        z_list = [int(x) for x in z.tolist()]
        ao_sizes = [sum(2 * l + 1 for l in self.element_shells[x]) for x in z_list]
        ao_off = [0]
        for sz in ao_sizes:
            ao_off.append(ao_off[-1] + sz)
        n_ao = ao_off[-1]

        z_idx_1 = torch.tensor([self.z_to_idx[x] for x in z_list], dtype=torch.long, device=device)
        z_idx = z_idx_1.unsqueeze(0).expand(b, n).reshape(b * n)

        # Pair geometry across all B molecules simultaneously
        diff = pos[:, None, :, :] - pos[:, :, None, :]  # (B, N, N, 3), i -> j
        eye = torch.eye(n, dtype=dtype, device=device)
        dist = torch.sqrt((diff * diff).sum(-1) + eye[None])  # (B, N, N)
        adj = (dist < self.cutoff) & (~torch.eye(n, dtype=torch.bool, device=device)[None])
        be, ie, je = adj.nonzero(as_tuple=True)
        src = be * n + ie
        dst = be * n + je
        d_e = dist[be, ie, je]
        u_e = diff[be, ie, je] / d_e[:, None]
        rbf_e, _ = self.rbf(d_e)

        s = self.embed(z_idx).to(dtype)  # (B*N, H)
        v = torch.zeros(b * n, self.hidden, 3, dtype=dtype, device=device)

        node_v_phys = None
        node_q_phys = None
        if self.use_phys_in:
            assert f_base is not None and s_mat is not None, "use_phys_in=True requires f_base and s_mat"
            fb = f_base.to(dtype=dtype, device=device)
            sm = s_mat.to(dtype=dtype, device=device)
            node_s_phys, node_v_phys, node_q_phys = self._extract_node_phys(z_list, ao_off, fb, sm)
            s = s + self.node_phys_enc(node_s_phys.reshape(b * n, self.N_NODE_PHYS))
            # Seed initial vector state with exact on-site electric-field vectors from F_base
            nv_flat = node_v_phys.reshape(b * n, 2, 3)
            v = v + self.node_phys_vec_w(nv_flat.transpose(1, 2)).transpose(1, 2)

            # Inject directed pair (F_base, S) invariants into message-passing radial features
            dir_pairs = [(int(i), int(j)) for i in range(n) for j in range(n) if i != j]
            ep_mat = torch.zeros(b, n, n, self.N_EDGE_PHYS, dtype=dtype, device=device)
            if dir_pairs:
                ep_vals = self._extract_pair_phys(z_list, ao_off, dir_pairs, fb, sm)
                for k, (ii, jj) in enumerate(dir_pairs):
                    ep_mat[:, ii, jj] = ep_vals[:, k]
            rbf_e = rbf_e + self.edge_phys_rbf(ep_mat[be, ie, je])

        for layer in self.layers:
            s, v = layer(s, v, src, dst, rbf_e, u_e)

        # Learned symmetric quadrupole tensor per atom: (B, N, 4, 3, 3)
        q_w = self.quad_node(s[src]) * self.quad_rbf(rbf_e)  # (E, 4)
        uu = u_e[:, :, None] * u_e[:, None, :]  # (E, 3, 3)
        q_edge = q_w[:, :, None, None] * uu[:, None, :, :]  # (E, 4, 3, 3)
        q_flat = torch.zeros(b * n, 4, 3, 3, dtype=dtype, device=device)
        q_flat.index_add_(0, dst, q_edge)
        q_norm = torch.sqrt((q_flat * q_flat).sum(dim=(-2, -1), keepdim=True) + 1.0)
        q_node = (q_flat / q_norm).view(b, n, 4, 3, 3)
        if node_q_phys is not None:
            # Replace last 2 quadrupole slots with exact on-site F_base electric-field gradients
            q_node = torch.cat([q_node[:, :, :2], node_q_phys], dim=2)

        s = s.view(b, n, self.hidden)
        vt = v.transpose(1, 2)  # (B*N, 3, H)
        v_node = self.node_v_proj(vt).transpose(1, 2).view(b, n, self.v_head, 3)
        if node_v_phys is not None:
            v_node_in = torch.cat([v_node, node_v_phys], dim=2)
        else:
            v_node_in = v_node
        va_all = self.edge_v_proj_a(vt).transpose(1, 2).view(b, n, self.v_head, 3)
        vb_all = self.edge_v_proj_b(vt).transpose(1, 2).view(b, n, self.v_head, 3)

        out = torch.zeros(b, n_ao, n_ao, dtype=dtype, device=device)

        # 1. On-site blocks (batched across all B geometries x atoms of element z_val)
        for z_val in self.elements:
            idxs = [i for i, zi in enumerate(z_list) if zi == z_val]
            if not idxs:
                continue
            it = torch.tensor(idxs, dtype=torch.long, device=device)
            k_cnt = len(idxs)
            s_in = s[:, it, :].reshape(b * k_cnt, self.hidden)
            v_in = v_node_in[:, it, :, :].reshape(b * k_cnt, -1, 3)
            q_in = q_node[:, it, :, :, :].reshape(b * k_cnt, 4, 3, 3)
            blks = self.onsite_heads[str(z_val)](s_in, v_in, d_t, q_sym=q_in).view(
                b, k_cnt, ao_sizes[idxs[0]], ao_sizes[idxs[0]]
            )
            for k, i in enumerate(idxs):
                o0, o1 = ao_off[i], ao_off[i + 1]
                out[:, o0:o1, o0:o1] = blks[:, k]

        # 2. Off-site blocks (grouped by canonical element pair za <= zb, batched over B x pairs)
        groups: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        max_dist = dist.amin(dim=0)
        for i in range(n):
            for j in range(i + 1, n):
                if float(max_dist[i, j]) >= self.cutoff:
                    continue
                zi, zj = z_list[i], z_list[j]
                if zi <= zj:
                    groups.setdefault((zi, zj), []).append((i, j))
                else:
                    groups.setdefault((zj, zi), []).append((j, i))

        for (za, zb), plist in groups.items():
            p_cnt = len(plist)
            ia = torch.tensor([p[0] for p in plist], dtype=torch.long, device=device)
            ib = torch.tensor([p[1] for p in plist], dtype=torch.long, device=device)
            r_ab = (pos[:, ib, :] - pos[:, ia, :]).reshape(b * p_cnt, 3)
            d_ab = torch.linalg.norm(r_ab, dim=-1).clamp(min=1e-12)
            u_ab = r_ab / d_ab[:, None]
            rbf_ab, env_ab = self.rbf(d_ab)
            da_ao = ao_sizes[plist[0][0]]
            db_ao = ao_sizes[plist[0][1]]

            def _eval_dir(i1, i2, u_dir, pair_list_dir):
                s1 = s[:, i1, :].reshape(b * p_cnt, self.hidden)
                s2 = s[:, i2, :].reshape(b * p_cnt, self.hidden)
                v1 = va_all[:, i1, :, :].reshape(b * p_cnt, self.v_head, 3)
                v2 = vb_all[:, i2, :, :].reshape(b * p_cnt, self.v_head, 3)
                q1 = q_node[:, i1, :2, :, :].reshape(b * p_cnt, 2, 3, 3)
                q2 = q_node[:, i2, :2, :, :].reshape(b * p_cnt, 2, 3, 3)
                q_pair = torch.cat([q1, q2], dim=1)
                dot1 = (v1 * u_dir[:, None, :]).sum(-1)
                dot2 = (v2 * u_dir[:, None, :]).sum(-1)
                dot12 = (v1 * v2).sum(-1)
                feats = [s1, s2, rbf_ab, dot1, dot2, dot12]
                if self.use_phys_in:
                    ep = self._extract_pair_phys(z_list, ao_off, pair_list_dir, fb, sm)
                    feats.append(ep.reshape(b * p_cnt, self.N_EDGE_PHYS))
                es = self.edge_mlp(torch.cat(feats, dim=-1))
                ev = torch.cat([u_dir[:, None, :], v1, v2], dim=1)
                return self.offsite_heads[f"{za}_{zb}"](es, ev, d_t, q_sym=q_pair)

            if za == zb:
                blk_fwd = _eval_dir(ia, ib, u_ab, plist)
                blk_rev = _eval_dir(ib, ia, -u_ab, [(b_i, a_i) for a_i, b_i in plist]).transpose(1, 2)
                blks = (0.5 * (blk_fwd + blk_rev) * env_ab[:, None, None]).view(b, p_cnt, da_ao, db_ao)
            else:
                blks = (_eval_dir(ia, ib, u_ab, plist) * env_ab[:, None, None]).view(b, p_cnt, da_ao, db_ao)

            for k, (a_idx, b_idx) in enumerate(plist):
                oa0, oa1 = ao_off[a_idx], ao_off[a_idx + 1]
                ob0, ob1 = ao_off[b_idx], ao_off[b_idx + 1]
                out[:, oa0:oa1, ob0:ob1] = blks[:, k]
                out[:, ob0:ob1, oa0:oa1] = blks[:, k].transpose(1, 2)

        return out


@torch.no_grad()
def verify_o3_equivariance(seed: int = 0) -> Tuple[float, float]:
    """Numerical test: verify O(3) equivariance (random rotation AND reflection) to machine precision."""
    torch.manual_seed(seed)
    shells = {1: [0, 0, 1], 6: [0, 0, 0, 1, 1, 2], 8: [0, 0, 0, 1, 1, 2]}
    net = DeltaFockNet(shells, hidden=32, n_layers=2, v_head=8).double().eval()
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.08)
            if m.bias is not None:
                nn.init.normal_(m.bias, std=0.05)

    z = torch.tensor([8, 6, 1, 1], dtype=torch.long)
    pos = torch.tensor([
        [0.0, 0.0, 0.0],
        [2.28, 0.1, -0.05],
        [3.35, 1.75, 0.2],
        [3.25, -1.65, -0.4],
    ], dtype=torch.float64)
    f0 = net(z, pos)
    scale = float(f0.abs().max())
    all_shells = [l for zi in z.tolist() for l in shells[zi]]

    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    r_rot = q
    r_ref = -q

    d_rot = wigner_d_matrix(r_rot, all_shells)
    f_rot = net(z, pos @ r_rot.T)
    err_rot = float((f_rot - d_rot @ f0 @ d_rot.T).abs().max()) / max(scale, 1e-12)

    d_ref = wigner_d_matrix(r_ref, all_shells)
    f_ref = net(z, pos @ r_ref.T)
    err_ref = float((f_ref - d_ref @ f0 @ d_ref.T).abs().max()) / max(scale, 1e-12)
    return err_rot, err_ref


if __name__ == "__main__":
    er, ef = verify_o3_equivariance()
    print(f"O(3) equivariance relative max error: rotation={er:.3e}, reflection={ef:.3e}")
    assert er < 1e-13 and ef < 1e-13
