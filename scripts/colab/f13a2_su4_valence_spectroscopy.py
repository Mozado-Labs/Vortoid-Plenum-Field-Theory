"""Post-UV Reduced-Compute Precursor F-13a-2 (Round 161 -> L5.2.38 & L5.2.38a_NOGO):
Full IEEE-754 float64 / complex128 Quenched Valence 4D SU(4)_c Fundamental (4) +
Antisymmetric Sextet (6) Wilson-Dirac & 5D Shamir Domain-Wall Meson & Chimera-Baryon
Spectroscopy on Multi-Volume (8^4, 12^4, 16^4) 2D_4^* Symanzik (1, -1/12) Ensembles.

Four Self-Contained Verification Blocks (12 Quantitative Gates):
  - Block A: Multi-volume (8^4, 12^4, 16^4) confining (beta = 8.70) 2D_4^* SU(4)_c
    Symanzik (1, -1/12) Cabibbo-Marinari + OR ensembles, RK3 Wilson flow (t = 0.06, 0.12),
    exact SU(4) -> SO(6) self-dual/anti-self-dual antisymmetric-sextet link map, unbroken
    Z_4 center symmetry, and fundamental vs. sextet Creutz string tension Casimir scaling
    (sigma_6 / sigma_4 vs. C_2(6)/C_2(4) = 4/3).
  - Block B: Quenched 12^4 & 16^4 12-bond 2D_4^* Wilson-Dirac valence meson spectroscopy
    for BOTH fundamental (4) and antisymmetric sextet (6) fermions across 3 bare masses
    each (pi_4, rho_4, a_{1,4}, f_{PS,4}; pi_6, rho_6, a_{1,6}, f_{PS,6}), chiral
    extrapolations, R_{A/V}^{(4)}, R_{A/V}^{(6)}, M_{V,6}/M_{V,4}, and f_6/f_4 directly
    confronting Round 160 F-13a-1 continuum BSE predictions.
  - Block C: Genuine 4D lattice SU(4)_c chimera-baryon spectroscopy (Q Q chi in 4 x 4 x 6 -> 1)
    on 12^4 & 16^4 via exact gauge-invariant color-singlet interpolating operators for
    5_F(1/2^+) (Lambda-type, C gamma_5), 10_F(1/2^+) (Sigma-type, C gamma_k / gamma_k gamma_5),
    and 10_F(3/2^+) (Sigma*-type, Rarita-Schwinger spin-3/2 projector), plus negative-parity
    5_F(1/2^-), bare v_cell-invariant local overlap Z_B^{lat,bare} / (F_4^{bare})^3, and
    NG-IV.213a un-projected parity-mixed contamination foil.
  - Block D: 5D Shamir Domain-Wall (L_s = 4, 8, 12; M_5 = 1.6 inside the 2D_4^* single-flavor
    window (0, 4)) valence chiral-restoration audit on 8^4 & 12^4: exponential decay of
    midpoint residual mass m_{res}(L_s) (4 -> 8 -> 12) vs. Wilson O(0.5) additive mass shift,
    Shamir 4-rep/6-rep mesons & 5_F/10_F/3/2^+ chimera cross-check on 12^4, and NG-IV.213b
    honest quenched/bare-renormalization/finite-volume wall preserving Tier-3 exascale F-13.

Standalone script (zero pft5 imports) runnable via `colab exec -s <NAME> -f`.
Pass `--cpu-selftest` for a fast local 4^4 CPU mathematical & gauge-invariance self-test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

torch.set_default_dtype(torch.float64)


# =============================================================================
# 1. FROZEN BENCHMARKS & CONFIGURATION
# =============================================================================
BENCHMARKS: Dict[str, Any] = {
    "JOB_ID": "f13a2_su4_valence_spectroscopy",
    "GIT_COMMIT_REF": "round161_f13a2_su4_valence_spectroscopy",
    # Pure-BU dimensionless structural targets & F-07 / F-13a-1 comparison anchors
    "BETA_CONFINING_BU": 8.70,
    "CASIMIR_6_OVER_4_EXACT": 4.0 / 3.0,
    "DOUBLER_W_MIN_2D4STAR": 4.0,
    "M5_SHAMIR_2D4STAR": 1.60,
    "F07_R_AV_16_CHIRAL": 1.6137630043083502,
    "F07_SIGMA4_16": 0.36510,
    "R160_CI_MV6_OVER_MV4": 1.1022812175137964,
    "R160_MT_MV6_OVER_MV4": 1.163221356471847,
    "R160_CI_F6_OVER_F4": 1.2625125156555042,
    "R160_MT_F6_OVER_F4": 1.3550111870574038,
    "R160_CI_M5F_OVER_MV4": 1.4007579875297005,
    "R160_CI_M10F_OVER_MV4": 1.2522889780990003,
    "R160_CI_M32F_OVER_MV4": 1.6573188472765752,
    "R160_CI_ZB_OVER_F4_3": 0.4131231844643345,
    # Quarantined empirical/EFT anchors (used only in quarantined readout dictionary)
    "F_EW_STAR_GEV": 1606.77,
    "M_RHO_MINUS_GEV": 3119.72,
    "M_PARTNER_HARMONIC_FLOOR_GEV": 2691.1,
    "Y_T_FEW_STAR": 0.83742,
    "HLLHC_PAIR_REACH_GEV": 2200.0,
    "HLLHC_SINGLE_REACH_GEV": 3300.0,
}

_SUBGROUPS_SU4: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
)


# =============================================================================
# 2. EXACT 2D_4^* GEOMETRY, 17-COLOR SUBLATTICE LIFT, DIRAC & SO(6) BASES
# =============================================================================
def _build_2d4star_base() -> Dict[str, Any]:
    """Build primitive 2D_4^* cell (12 positive bonds, 32 triangles, 48 rhombi, 18 ortho planes)
    and solve the L = 4 periodic unit cell conflict-free coloring once."""
    axes = [np.array([2 if k == m else 0 for k in range(4)], dtype=int) for m in range(4)]
    diags = [
        np.array([1, s1, s2, s3], dtype=int)
        for s1 in (1, -1)
        for s2 in (1, -1)
        for s3 in (1, -1)
    ]
    pos_bonds = [tuple(int(x) for x in v) for v in (axes + diags)]
    bond_to_signed: Dict[Tuple[int, int, int, int], Tuple[int, int]] = {
        b: (i, 1) for i, b in enumerate(pos_bonds)
    }
    bond_to_signed.update({tuple(-c for c in b): (i, -1) for i, b in enumerate(pos_bonds)})
    all_vecs = list(pos_bonds) + [tuple(-c for c in b) for b in pos_bonds]
    set_vecs = set(all_vecs)

    a_mat = np.array([[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [1, 1, 1, 1]], dtype=int).T
    a_inv = np.linalg.inv(a_mat.astype(np.float64))

    def vec_to_dp(v: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        f = a_inv @ np.array(v, dtype=np.float64)
        r = np.rint(f).astype(int)
        return (int(r[0]), int(r[1]), int(r[2]), int(r[3]))

    seen_tri = set()
    triangles = []
    for u in all_vecs:
        for v in all_vecs:
            if sum(u[m] * v[m] for m in range(4)) == 2 and u < v:
                diff = tuple(v[m] - u[m] for m in range(4))
                if diff in set_vecs:
                    pts = [(0, 0, 0, 0), u, v]
                    m0 = min(pts)
                    canon = tuple(sorted(tuple(p[k] - m0[k] for k in range(4)) for p in pts))
                    if canon not in seen_tri:
                        seen_tri.add(canon)
                        triangles.append((u, v, diff))
    assert len(triangles) == 32

    seen_rho = set()
    rhombi = []
    for u in all_vecs:
        for v in all_vecs:
            if sum(u[m] * v[m] for m in range(4)) == 2:
                k1 = tuple(sorted([u, v]))
                k2 = tuple(sorted([tuple(-c for c in u), tuple(-c for c in v)]))
                key = min(k1, k2)
                if key not in seen_rho:
                    seen_rho.add(key)
                    rhombi.append((key[0], key[1]))
    assert len(rhombi) == 48

    planes_90 = [
        (a, b)
        for a in range(12)
        for b in range(a + 1, 12)
        if sum(pos_bonds[a][m] * pos_bonds[b][m] for m in range(4)) == 0
    ]
    assert len(planes_90) == 18

    tri_spec = []
    for u, v, diff in triangles:
        segs = (((0, 0, 0, 0), u), (u, diff), (v, tuple(-c for c in v)))
        elist = []
        for st, vec in segs:
            bi, sgn = bond_to_signed[vec]
            base = st if sgn == 1 else tuple(st[m] + vec[m] for m in range(4))
            elist.append((vec_to_dp(base), bi, sgn))
        tri_spec.append(elist)

    rho_spec = []
    for u, v in rhombi:
        uv = tuple(u[m] + v[m] for m in range(4))
        segs = (((0, 0, 0, 0), u), (u, v), (uv, tuple(-c for c in u)), (v, tuple(-c for c in v)))
        elist = []
        for st, vec in segs:
            bi, sgn = bond_to_signed[vec]
            base = st if sgn == 1 else tuple(st[m] + vec[m] for m in range(4))
            elist.append((vec_to_dp(base), bi, sgn))
        rho_spec.append(elist)

    tri_staple_rel: List[List[Any]] = [[] for _ in range(12)]
    for elist in tri_spec:
        for pos in range(3):
            dp0, bi0, sg0 = elist[pos]
            dp1, bi1, sg1 = elist[(pos + 1) % 3]
            dp2, bi2, sg2 = elist[(pos + 2) % 3]
            rel1 = (tuple(dp1[m] - dp0[m] for m in range(4)), bi1, sg1)
            rel2 = (tuple(dp2[m] - dp0[m] for m in range(4)), bi2, sg2)
            if sg0 == 1:
                tri_staple_rel[bi0].append((rel1, rel2))
            else:
                tri_staple_rel[bi0].append(
                    ((rel2[0], rel2[1], -rel2[2]), (rel1[0], rel1[1], -rel1[2]))
                )

    rho_staple_rel: List[List[Any]] = [[] for _ in range(12)]
    for elist in rho_spec:
        for pos in range(4):
            dp0, bi0, sg0 = elist[pos]
            dp1, bi1, sg1 = elist[(pos + 1) % 4]
            dp2, bi2, sg2 = elist[(pos + 2) % 4]
            dp3, bi3, sg3 = elist[(pos + 3) % 4]
            rel1 = (tuple(dp1[m] - dp0[m] for m in range(4)), bi1, sg1)
            rel2 = (tuple(dp2[m] - dp0[m] for m in range(4)), bi2, sg2)
            rel3 = (tuple(dp3[m] - dp0[m] for m in range(4)), bi3, sg3)
            if sg0 == 1:
                rho_staple_rel[bi0].append((rel1, rel2, rel3))
            else:
                rho_staple_rel[bi0].append(
                    (
                        (rel3[0], rel3[1], -rel3[2]),
                        (rel2[0], rel2[1], -rel2[2]),
                        (rel1[0], rel1[1], -rel1[2]),
                    )
                )

    l4 = 4
    n4 = l4**4
    adj = [set() for _ in range(n4 * 12)]
    for c0 in range(l4):
        for c1 in range(l4):
            for c2 in range(l4):
                for c3 in range(l4):
                    s0 = ((c0 * l4 + c1) * l4 + c2) * l4 + c3
                    for bi in range(12):
                        e0 = s0 * 12 + bi
                        for rels in (tri_staple_rel[bi], rho_staple_rel[bi]):
                            for st in rels:
                                for dp, bj, _ in st:
                                    s1 = (
                                        ((((c0 + dp[0]) % l4) * l4 + ((c1 + dp[1]) % l4)) * l4 + ((c2 + dp[2]) % l4))
                                        * l4
                                        + ((c3 + dp[3]) % l4)
                                    )
                                    e1 = s1 * 12 + bj
                                    adj[e0].add(e1)
                                    adj[e1].add(e0)
    unit_colors = [-1] * (n4 * 12)
    for e in range(n4 * 12):
        used = {unit_colors[nb] for nb in adj[e] if unit_colors[nb] >= 0}
        c = 0
        while c in used:
            c += 1
        unit_colors[e] = c
    n_colors = max(unit_colors) + 1
    assert n_colors <= 20

    bond_dp = [vec_to_dp(b) for b in pos_bonds]
    return {
        "pos_bonds": pos_bonds,
        "bond_dp": bond_dp,
        "tri_spec": tri_spec,
        "rho_spec": rho_spec,
        "tri_staple_rel": tri_staple_rel,
        "rho_staple_rel": rho_staple_rel,
        "unit_colors": np.array(unit_colors, dtype=np.int32).reshape(4, 4, 4, 4, 12),
        "n_colors": n_colors,
        "planes_90": planes_90,
    }


def _build_lattice(base: Dict[str, Any], l_sz: int, device: torch.device) -> Dict[str, Any]:
    """Instantiate vectorized int32 link/staple/Dirac tables for L % 4 == 0."""
    assert l_sz % 4 == 0
    n_v = l_sz**4
    n_links = n_v * 12
    coords = np.stack(
        np.meshgrid(
            np.arange(l_sz), np.arange(l_sz), np.arange(l_sz), np.arange(l_sz), indexing="ij"
        ),
        axis=-1,
    ).reshape(-1, 4)

    def shift_sites(dp: Tuple[int, int, int, int]) -> np.ndarray:
        sc = (coords + np.array(dp, dtype=int)) % l_sz
        return ((sc[:, 0] * l_sz + sc[:, 1]) * l_sz + sc[:, 2]) * l_sz + sc[:, 3]

    c_mod = coords % 4
    link_colors = base["unit_colors"][c_mod[:, 0], c_mod[:, 1], c_mod[:, 2], c_mod[:, 3], :].reshape(-1)
    color_batches = [
        torch.tensor(np.nonzero(link_colors == c)[0], dtype=torch.int64, device=device)
        for c in range(base["n_colors"])
    ]

    tri_st_idx = np.empty((n_links, 8, 2), dtype=np.int32)
    tri_st_sgn = np.empty((n_links, 8, 2), dtype=np.int8)
    rho_st_idx = np.empty((n_links, 16, 3), dtype=np.int32)
    rho_st_sgn = np.empty((n_links, 16, 3), dtype=np.int8)

    for bi in range(12):
        for k, ((dp1, b1, s1), (dp2, b2, s2)) in enumerate(base["tri_staple_rel"][bi]):
            tri_st_idx[bi::12, k, 0] = shift_sites(dp1) * 12 + b1
            tri_st_idx[bi::12, k, 1] = shift_sites(dp2) * 12 + b2
            tri_st_sgn[bi::12, k, 0] = s1
            tri_st_sgn[bi::12, k, 1] = s2
        for k, ((dp1, b1, s1), (dp2, b2, s2), (dp3, b3, s3)) in enumerate(base["rho_staple_rel"][bi]):
            rho_st_idx[bi::12, k, 0] = shift_sites(dp1) * 12 + b1
            rho_st_idx[bi::12, k, 1] = shift_sites(dp2) * 12 + b2
            rho_st_idx[bi::12, k, 2] = shift_sites(dp3) * 12 + b3
            rho_st_sgn[bi::12, k, 0] = s1
            rho_st_sgn[bi::12, k, 1] = s2
            rho_st_sgn[bi::12, k, 2] = s3

    tri_idx = np.empty((32, n_v, 3), dtype=np.int32)
    tri_sgn = np.empty((32, 3), dtype=np.int8)
    for t_i, elist in enumerate(base["tri_spec"]):
        for seg_k, (dp, bi, sgn) in enumerate(elist):
            tri_idx[t_i, :, seg_k] = shift_sites(dp) * 12 + bi
            tri_sgn[t_i, seg_k] = sgn

    rho_idx = np.empty((48, n_v, 4), dtype=np.int32)
    rho_sgn = np.empty((48, 4), dtype=np.int8)
    for r_i, elist in enumerate(base["rho_spec"]):
        for seg_k, (dp, bi, sgn) in enumerate(elist):
            rho_idx[r_i, :, seg_k] = shift_sites(dp) * 12 + bi
            rho_sgn[r_i, seg_k] = sgn

    fwd_nb = [
        torch.tensor(shift_sites(dp), dtype=torch.int64, device=device) for dp in base["bond_dp"]
    ]
    bwd_nb = [
        torch.tensor(shift_sites((-dp[0], -dp[1], -dp[2], -dp[3])), dtype=torch.int64, device=device)
        for dp in base["bond_dp"]
    ]

    return {
        "L": l_sz,
        "n_v": n_v,
        "n_links": n_links,
        "v_cell": 0.5,
        "v_4": 0.5 * float(l_sz**4),
        "coords_np": coords,
        "c3_np": coords[:, 3].copy(),
        "c3_t": torch.tensor(coords[:, 3].copy(), dtype=torch.int64, device=device),
        "color_batches": color_batches,
        "color_batches_i32": [b.to(torch.int32).contiguous() for b in color_batches],
        "all_links_i32": torch.arange(n_links, dtype=torch.int32, device=device),
        "tri_st_idx": torch.tensor(tri_st_idx, dtype=torch.int64, device=device),
        "tri_st_idx_i32": torch.tensor(tri_st_idx, dtype=torch.int32, device=device).contiguous(),
        "tri_st_sgn": torch.tensor(tri_st_sgn, dtype=torch.int8, device=device).contiguous(),
        "rho_st_idx": torch.tensor(rho_st_idx, dtype=torch.int64, device=device),
        "rho_st_idx_i32": torch.tensor(rho_st_idx, dtype=torch.int32, device=device).contiguous(),
        "rho_st_sgn": torch.tensor(rho_st_sgn, dtype=torch.int8, device=device).contiguous(),
        "tri_idx": torch.tensor(tri_idx, dtype=torch.int64, device=device),
        "tri_idx_i32": torch.tensor(tri_idx, dtype=torch.int32, device=device).contiguous(),
        "tri_sgn": tri_sgn,
        "tri_sgn_d": torch.tensor(tri_sgn, dtype=torch.int8, device=device).contiguous(),
        "rho_idx": torch.tensor(rho_idx, dtype=torch.int64, device=device),
        "rho_idx_i32": torch.tensor(rho_idx, dtype=torch.int32, device=device).contiguous(),
        "rho_sgn": rho_sgn,
        "rho_sgn_d": torch.tensor(rho_sgn, dtype=torch.int8, device=device).contiguous(),
        "fwd_nb": fwd_nb,
        "bwd_nb": bwd_nb,
        "fwd_nb_i32": torch.stack([t.to(torch.int32) for t in fwd_nb], dim=0).contiguous(),
        "bwd_nb_i32": torch.stack([t.to(torch.int32) for t in bwd_nb], dim=0).contiguous(),
        "planes_90": base["planes_90"],
        "eye4": torch.eye(4, dtype=torch.complex128, device=device),
        "eye6": torch.eye(6, dtype=torch.float64, device=device),
    }


def _build_t6_basis(device: torch.device) -> torch.Tensor:
    """Build exact 6 orthonormal self-dual / anti-self-dual 4x4 antisymmetric basis tensors T^{(a)}
    satisfying Tr[(T^{(a)})^dag T^{(b)}] = 2 delta_{ab} and (T^{(a)})^* = (1/2) eps T^{(a)},
    so U^{(6)}_{ab}(U) = (1/2) Tr[(T^{(a)})^dag U T^{(b)} U^T] lies strictly in SO(6, R)."""
    def _e(p: int, q: int) -> np.ndarray:
        m = np.zeros((4, 4), dtype=np.complex128)
        m[p, q] = 1.0
        m[q, p] = -1.0
        return m

    s2 = math.sqrt(2.0)
    t6_np = np.stack(
        [
            (_e(0, 1) + _e(2, 3)) / s2,
            1j * (_e(0, 1) - _e(2, 3)) / s2,
            (_e(0, 2) + _e(3, 1)) / s2,
            1j * (_e(0, 2) - _e(3, 1)) / s2,
            (_e(0, 3) + _e(1, 2)) / s2,
            1j * (_e(0, 3) - _e(1, 2)) / s2,
        ],
        axis=0,
    )
    return torch.tensor(t6_np, dtype=torch.complex128, device=device)


def _su4_to_so6_links(U4: torch.Tensor, T6: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Map batched SU(4) links (..., 4, 4) -> real SO(6) antisymmetric-sextet links (..., 6, 6)."""
    orig_shape = U4.shape[:-2]
    Uf = U4.reshape(-1, 4, 4)
    # UTU[n, b, i, l] = sum_{j,k} U[n,i,j] T6[b,j,k] U[n,l,k]
    utu = torch.einsum("nij,bjk,nlk->nbil", Uf, T6, Uf)
    u6_c = 0.5 * torch.einsum("aji,nbji->nab", T6.conj(), utu)
    imag_err = float(torch.max(torch.abs(u6_c.imag)).item())
    return u6_c.real.contiguous().reshape(*orig_shape, 6, 6), imag_err


def _build_gamma_and_chimera_ops(base: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Build 4D Euclidean chiral-basis gamma matrices, 12-bond 2D_4^* projectors, and chimera spin ops."""
    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    i2 = np.eye(2, dtype=np.complex128)
    z2 = np.zeros((2, 2), dtype=np.complex128)
    gam_np = [
        np.block([[z2, -1j * s1], [1j * s1, z2]]),
        np.block([[z2, -1j * s2], [1j * s2, z2]]),
        np.block([[z2, -1j * s3], [1j * s3, z2]]),
        np.block([[z2, i2], [i2, z2]]),
    ]
    g5_np = gam_np[0] @ gam_np[1] @ gam_np[2] @ gam_np[3]
    i4_np = np.eye(4, dtype=np.complex128)
    c_np = gam_np[1] @ gam_np[3]  # C gamma_mu C^{-1} = -gamma_mu^T, C^T = -C, C^dag C = I
    p_plus_t = 0.5 * (i4_np + gam_np[3])
    p_minus_t = 0.5 * (i4_np - gam_np[3])
    p_r5 = 0.5 * (i4_np + g5_np)
    p_l5 = 0.5 * (i4_np - g5_np)

    b_phys = np.array(base["pos_bonds"], dtype=np.float64) * 0.5
    pm = [i4_np - sum(b_phys[j, m] * gam_np[m] for m in range(4)) for j in range(12)]
    pp = [i4_np + sum(b_phys[j, m] * gam_np[m] for m in range(4)) for j in range(12)]

    g5_c = c_np @ g5_np
    bg5_c = gam_np[3] @ g5_c.conj().T @ gam_np[3]
    gk_c = [c_np @ gam_np[k] for k in range(3)]
    bgk_c = [gam_np[3] @ g.conj().T @ gam_np[3] for g in gk_c]
    # Rarita-Schwinger spin-3/2 spatial projector P32_{kl} = delta_{kl} I - (1/3) gam_k gam_l
    p32_np = np.zeros((3, 3, 4, 4), dtype=np.complex128)
    for k in range(3):
        for l in range(3):
            p32_np[k, l] = (1.0 if k == l else 0.0) * i4_np - (1.0 / 3.0) * (gam_np[k] @ gam_np[l])
    # 10_F(1/2^+) Sigma-type spin matrices: gam_k g5 (sink) & bar(gam_l g5) = g5 gam_l (source)
    sig_snk = [gam_np[k] @ g5_np for k in range(3)]
    sig_src = [g5_np @ gam_np[l] for l in range(3)]

    return {
        "gam": [torch.tensor(g, dtype=torch.complex128, device=device) for g in gam_np],
        "g5": torch.tensor(g5_np, dtype=torch.complex128, device=device),
        "C": torch.tensor(c_np, dtype=torch.complex128, device=device),
        "Pp_t": torch.tensor(p_plus_t, dtype=torch.complex128, device=device),
        "Pm_t": torch.tensor(p_minus_t, dtype=torch.complex128, device=device),
        "P_R5": torch.tensor(p_r5, dtype=torch.complex128, device=device),
        "P_L5": torch.tensor(p_l5, dtype=torch.complex128, device=device),
        "p_minus": torch.tensor(np.stack(pm, axis=0), dtype=torch.complex128, device=device),
        "p_plus": torch.tensor(np.stack(pp, axis=0), dtype=torch.complex128, device=device),
        "G5": torch.tensor(g5_c, dtype=torch.complex128, device=device),
        "bG5": torch.tensor(bg5_c, dtype=torch.complex128, device=device),
        "Gk": torch.tensor(np.stack(gk_c, axis=0), dtype=torch.complex128, device=device),
        "bGk": torch.tensor(np.stack(bgk_c, axis=0), dtype=torch.complex128, device=device),
        "P32": torch.tensor(p32_np, dtype=torch.complex128, device=device),
        "sig_snk": torch.tensor(np.stack(sig_snk, axis=0), dtype=torch.complex128, device=device),
        "sig_src": torch.tensor(np.stack(sig_src, axis=0), dtype=torch.complex128, device=device),
    }


# =============================================================================
# 3. CUPY DOUBLE2 RAWKERNELS (SU(4) GAUGE + FUNDAMENTAL 4 & SEXTET 6 DIRAC)
# =============================================================================
_CUDA_KERNELS_CACHE: Dict[str, Any] = {}

_CUPY_F13A2_KERNELS_SRC = r"""
extern "C" {

__global__ void su4_staple_subset_k(
    const double2* __restrict__ U,
    const int* __restrict__ idx_sub,
    const int* __restrict__ ts_i,
    const signed char* __restrict__ ts_s,
    const int* __restrict__ rs_i,
    const signed char* __restrict__ rs_s,
    double2* __restrict__ out,
    const int n_sub
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_sub) return;
    int e = idx_sub[tid];

    double2 V[16];
    #pragma unroll
    for (int p = 0; p < 16; ++p) { V[p].x = 0.0; V[p].y = 0.0; }

    double2 A[16], B[16], T[16], P[16];
    size_t t_base = ((size_t)e) * 16;
    for (int k = 0; k < 8; ++k) {
        int i0 = ts_i[t_base + 2 * k + 0];
        signed char s0 = ts_s[t_base + 2 * k + 0];
        const double2* b0 = U + ((size_t)i0) * 16;
        if (s0 > 0) {
            #pragma unroll
            for (int p = 0; p < 16; ++p) A[p] = b0[p];
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    double2 z = b0[c * 4 + r];
                    A[r * 4 + c].x = z.x;
                    A[r * 4 + c].y = -z.y;
                }
            }
        }
        int i1 = ts_i[t_base + 2 * k + 1];
        signed char s1 = ts_s[t_base + 2 * k + 1];
        const double2* b1 = U + ((size_t)i1) * 16;
        if (s1 > 0) {
            #pragma unroll
            for (int p = 0; p < 16; ++p) B[p] = b1[p];
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    double2 z = b1[c * 4 + r];
                    B[r * 4 + c].x = z.x;
                    B[r * 4 + c].y = -z.y;
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                double sr = 0.0, si = 0.0;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    double2 a = A[r * 4 + q], b = B[q * 4 + c];
                    sr += a.x * b.x - a.y * b.y;
                    si += a.x * b.y + a.y * b.x;
                }
                V[r * 4 + c].x += sr;
                V[r * 4 + c].y += si;
            }
        }
    }

    size_t r_base = ((size_t)e) * 48;
    const double cr = -1.0 / 12.0;
    for (int k = 0; k < 16; ++k) {
        int i0 = rs_i[r_base + 3 * k + 0];
        signed char s0 = rs_s[r_base + 3 * k + 0];
        const double2* b0 = U + ((size_t)i0) * 16;
        if (s0 > 0) {
            #pragma unroll
            for (int p = 0; p < 16; ++p) A[p] = b0[p];
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) {
                    double2 z = b0[c * 4 + r];
                    A[r * 4 + c].x = z.x; A[r * 4 + c].y = -z.y;
                }
        }
        int i1 = rs_i[r_base + 3 * k + 1];
        signed char s1 = rs_s[r_base + 3 * k + 1];
        const double2* b1 = U + ((size_t)i1) * 16;
        if (s1 > 0) {
            #pragma unroll
            for (int p = 0; p < 16; ++p) B[p] = b1[p];
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) {
                    double2 z = b1[c * 4 + r];
                    B[r * 4 + c].x = z.x; B[r * 4 + c].y = -z.y;
                }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) {
                double sr = 0.0, si = 0.0;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    double2 a = A[r * 4 + q], b = B[q * 4 + c];
                    sr += a.x * b.x - a.y * b.y;
                    si += a.x * b.y + a.y * b.x;
                }
                T[r * 4 + c].x = sr; T[r * 4 + c].y = si;
            }
        int i2 = rs_i[r_base + 3 * k + 2];
        signed char s2 = rs_s[r_base + 3 * k + 2];
        const double2* b2 = U + ((size_t)i2) * 16;
        if (s2 > 0) {
            #pragma unroll
            for (int p = 0; p < 16; ++p) P[p] = b2[p];
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) {
                    double2 z = b2[c * 4 + r];
                    P[r * 4 + c].x = z.x; P[r * 4 + c].y = -z.y;
                }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) {
                double sr = 0.0, si = 0.0;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    double2 a = T[r * 4 + q], b = P[q * 4 + c];
                    sr += a.x * b.x - a.y * b.y;
                    si += a.x * b.y + a.y * b.x;
                }
                V[r * 4 + c].x += cr * sr;
                V[r * 4 + c].y += cr * si;
            }
    }

    double2* dst = out + ((size_t)tid) * 16;
    #pragma unroll
    for (int p = 0; p < 16; ++p) dst[p] = V[p];
}

__global__ void su4_plaq_site_k(
    const double2* __restrict__ U,
    const int* __restrict__ tri_idx,
    const signed char* __restrict__ tri_sgn,
    const int* __restrict__ rho_idx,
    const signed char* __restrict__ rho_sgn,
    double* __restrict__ pt_out,
    double* __restrict__ pr_out,
    const int n_v
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= n_v) return;
    double2 A[16], B[16], C[16], D[16];
    double sum_t = 0.0;
    for (int t_k = 0; t_k < 32; ++t_k) {
        size_t base_t = ((size_t)t_k * (size_t)n_v + (size_t)x) * 3;
        int i0 = tri_idx[base_t + 0], i1 = tri_idx[base_t + 1], i2 = tri_idx[base_t + 2];
        signed char s0 = tri_sgn[t_k * 3 + 0], s1 = tri_sgn[t_k * 3 + 1], s2 = tri_sgn[t_k * 3 + 2];
        const double2* b0 = U + ((size_t)i0) * 16;
        if (s0 > 0) { for (int p = 0; p < 16; ++p) A[p] = b0[p]; }
        else { for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) { double2 z = b0[c*4+r]; A[r*4+c].x = z.x; A[r*4+c].y = -z.y; } }
        const double2* b1 = U + ((size_t)i1) * 16;
        if (s1 > 0) { for (int p = 0; p < 16; ++p) B[p] = b1[p]; }
        else { for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) { double2 z = b1[c*4+r]; B[r*4+c].x = z.x; B[r*4+c].y = -z.y; } }
        const double2* b2 = U + ((size_t)i2) * 16;
        if (s2 > 0) { for (int p = 0; p < 16; ++p) C[p] = b2[p]; }
        else { for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) { double2 z = b2[c*4+r]; C[r*4+c].x = z.x; C[r*4+c].y = -z.y; } }
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) {
                double sr = 0.0, si = 0.0;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    double2 a = A[r*4+q], b = B[q*4+c];
                    sr += a.x*b.x - a.y*b.y;
                    si += a.x*b.y + a.y*b.x;
                }
                double2 cp = C[c * 4 + r];
                sum_t += sr * cp.x - si * cp.y;
            }
    }
    double sum_r = 0.0;
    for (int r_k = 0; r_k < 48; ++r_k) {
        size_t base_r = ((size_t)r_k * (size_t)n_v + (size_t)x) * 4;
        int i0 = rho_idx[base_r + 0], i1 = rho_idx[base_r + 1], i2 = rho_idx[base_r + 2], i3 = rho_idx[base_r + 3];
        signed char s0 = rho_sgn[r_k * 4 + 0], s1 = rho_sgn[r_k * 4 + 1], s2 = rho_sgn[r_k * 4 + 2], s3 = rho_sgn[r_k * 4 + 3];
        const double2* b0 = U + ((size_t)i0) * 16;
        if (s0 > 0) { for (int p = 0; p < 16; ++p) A[p] = b0[p]; }
        else { for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) { double2 z = b0[c*4+r]; A[r*4+c].x = z.x; A[r*4+c].y = -z.y; } }
        const double2* b1 = U + ((size_t)i1) * 16;
        if (s1 > 0) { for (int p = 0; p < 16; ++p) B[p] = b1[p]; }
        else { for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) { double2 z = b1[c*4+r]; B[r*4+c].x = z.x; B[r*4+c].y = -z.y; } }
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) {
                double sr = 0.0, si = 0.0;
                for (int q = 0; q < 4; ++q) {
                    double2 a = A[r*4+q], b = B[q*4+c];
                    sr += a.x*b.x - a.y*b.y; si += a.x*b.y + a.y*b.x;
                }
                C[r*4+c].x = sr; C[r*4+c].y = si;
            }
        const double2* b2 = U + ((size_t)i2) * 16;
        if (s2 > 0) { for (int p = 0; p < 16; ++p) A[p] = b2[p]; }
        else { for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) { double2 z = b2[c*4+r]; A[r*4+c].x = z.x; A[r*4+c].y = -z.y; } }
        const double2* b3 = U + ((size_t)i3) * 16;
        if (s3 > 0) { for (int p = 0; p < 16; ++p) B[p] = b3[p]; }
        else { for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) { double2 z = b3[c*4+r]; B[r*4+c].x = z.x; B[r*4+c].y = -z.y; } }
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) {
                double sr = 0.0, si = 0.0;
                for (int q = 0; q < 4; ++q) {
                    double2 a = A[r*4+q], b = B[q*4+c];
                    sr += a.x*b.x - a.y*b.y; si += a.x*b.y + a.y*b.x;
                }
                D[r*4+c].x = sr; D[r*4+c].y = si;
            }
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) {
                double2 ac = C[r*4+c], bd = D[c*4+r];
                sum_r += ac.x * bd.x - ac.y * bd.y;
            }
    }
    pt_out[x] = sum_t;
    pr_out[x] = sum_r;
}

__global__ void su4_expm_k(
    const double2* __restrict__ X,
    double2* __restrict__ out,
    const int n_links
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_links) return;
    const double scale = 1.0 / 256.0;
    const double2* src = X + ((size_t)e) * 16;
    double2 H[16], H2[16], H3[16], H4[16], P_lo[16], P_hi[16], E[16];
    #pragma unroll
    for (int p = 0; p < 16; ++p) { H[p].x = src[p].x * scale; H[p].y = src[p].y * scale; }
    for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) {
        double sr = 0.0, si = 0.0;
        for (int q = 0; q < 4; ++q) { double2 a = H[r*4+q], b = H[q*4+c]; sr += a.x*b.x - a.y*b.y; si += a.x*b.y + a.y*b.x; }
        H2[r*4+c].x = sr; H2[r*4+c].y = si;
    }
    for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) {
        double sr = 0.0, si = 0.0;
        for (int q = 0; q < 4; ++q) { double2 a = H2[r*4+q], b = H[q*4+c]; sr += a.x*b.x - a.y*b.y; si += a.x*b.y + a.y*b.x; }
        H3[r*4+c].x = sr; H3[r*4+c].y = si;
    }
    for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) {
        double sr = 0.0, si = 0.0;
        for (int q = 0; q < 4; ++q) { double2 a = H2[r*4+q], b = H2[q*4+c]; sr += a.x*b.x - a.y*b.y; si += a.x*b.y + a.y*b.x; }
        H4[r*4+c].x = sr; H4[r*4+c].y = si;
    }
    for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) {
        int p = r * 4 + c;
        double eye = (r == c) ? 1.0 : 0.0;
        P_lo[p].x = eye + H[p].x + 0.5*H2[p].x + (1.0/6.0)*H3[p].x;
        P_lo[p].y =       H[p].y + 0.5*H2[p].y + (1.0/6.0)*H3[p].y;
        P_hi[p].x = (1.0/24.0)*eye + (1.0/120.0)*H[p].x + (1.0/720.0)*H2[p].x + (1.0/5040.0)*H3[p].x + (1.0/40320.0)*H4[p].x;
        P_hi[p].y =                  (1.0/120.0)*H[p].y + (1.0/720.0)*H2[p].y + (1.0/5040.0)*H3[p].y + (1.0/40320.0)*H4[p].y;
    }
    for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) {
        double sr = P_lo[r*4+c].x, si = P_lo[r*4+c].y;
        for (int q = 0; q < 4; ++q) { double2 a = H4[r*4+q], b = P_hi[q*4+c]; sr += a.x*b.x - a.y*b.y; si += a.x*b.y + a.y*b.x; }
        E[r*4+c].x = sr; E[r*4+c].y = si;
    }
    for (int sq = 0; sq < 8; ++sq) {
        for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) {
            double sr = 0.0, si = 0.0;
            for (int q = 0; q < 4; ++q) { double2 a = E[r*4+q], b = E[q*4+c]; sr += a.x*b.x - a.y*b.y; si += a.x*b.y + a.y*b.x; }
            H2[r*4+c].x = sr; H2[r*4+c].y = si;
        }
        for (int p = 0; p < 16; ++p) E[p] = H2[p];
    }
    double2* dst = out + ((size_t)e) * 16;
    for (int p = 0; p < 16; ++p) dst[p] = E[p];
}

__global__ void su4_dw_apply_k(
    const double2* __restrict__ inp,
    const double2* __restrict__ U,
    const int* __restrict__ fwd_nb,
    const int* __restrict__ bwd_nb,
    const double2* __restrict__ pm,
    const double2* __restrict__ pp,
    const double m0_plus_4,
    double2* __restrict__ out,
    const int n_v,
    const int K
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_v * 4 * K) return;
    int k = tid % K;
    int tmp = tid / K;
    int c = tmp & 3;
    int x = tmp >> 2;

    double2 acc[4];
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        double2 v = inp[(((size_t)x * 4 + a) * 4 + c) * (size_t)K + k];
        acc[a].x = m0_plus_4 * v.x;
        acc[a].y = m0_plus_4 * v.y;
    }

    const double c16 = -1.0 / 6.0;
    double2 cf[4];
    for (int j = 0; j < 12; ++j) {
        int xf = fwd_nb[(size_t)j * (size_t)n_v + (size_t)x];
        const double2* uf_row = U + ((size_t)x * 12 + j) * 16 + c * 4;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            double sr = 0.0, si = 0.0;
            size_t base_p = (((size_t)xf * 4 + b) * 4) * (size_t)K + k;
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                double2 u = uf_row[d];
                double2 p = inp[base_p + (size_t)d * (size_t)K];
                sr += u.x * p.x - u.y * p.y;
                si += u.x * p.y + u.y * p.x;
            }
            cf[b].x = sr; cf[b].y = si;
        }
        const double2* pmj = pm + ((size_t)j) * 16;
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            double sr = 0.0, si = 0.0;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                double2 g = pmj[a * 4 + b];
                double2 v = cf[b];
                sr += g.x * v.x - g.y * v.y;
                si += g.x * v.y + g.y * v.x;
            }
            acc[a].x += c16 * sr;
            acc[a].y += c16 * si;
        }

        int xb = bwd_nb[(size_t)j * (size_t)n_v + (size_t)x];
        const double2* ub = U + ((size_t)xb * 12 + j) * 16;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            double sr = 0.0, si = 0.0;
            size_t base_p = (((size_t)xb * 4 + b) * 4) * (size_t)K + k;
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                double2 u = ub[d * 4 + c];
                double2 p = inp[base_p + (size_t)d * (size_t)K];
                sr += u.x * p.x + u.y * p.y;
                si += u.x * p.y - u.y * p.x;
            }
            cf[b].x = sr; cf[b].y = si;
        }
        const double2* ppj = pp + ((size_t)j) * 16;
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            double sr = 0.0, si = 0.0;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                double2 g = ppj[a * 4 + b];
                double2 v = cf[b];
                sr += g.x * v.x - g.y * v.y;
                si += g.x * v.y + g.y * v.x;
            }
            acc[a].x += c16 * sr;
            acc[a].y += c16 * si;
        }
    }

    #pragma unroll
    for (int a = 0; a < 4; ++a)
        out[(((size_t)x * 4 + a) * 4 + c) * (size_t)K + k] = acc[a];
}

__global__ void so6_dw6_apply_k(
    const double2* __restrict__ inp,
    const double* __restrict__ U6,
    const int* __restrict__ fwd_nb,
    const int* __restrict__ bwd_nb,
    const double2* __restrict__ pm,
    const double2* __restrict__ pp,
    const double m0_plus_4,
    double2* __restrict__ out,
    const int n_v,
    const int K
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_v * 6 * K) return;
    int k = tid % K;
    int tmp = tid / K;
    int c = tmp % 6;
    int x = tmp / 6;

    double2 acc[4];
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        double2 v = inp[(((size_t)x * 4 + a) * 6 + c) * (size_t)K + k];
        acc[a].x = m0_plus_4 * v.x;
        acc[a].y = m0_plus_4 * v.y;
    }

    const double c16 = -1.0 / 6.0;
    double2 cf[4];
    for (int j = 0; j < 12; ++j) {
        int xf = fwd_nb[(size_t)j * (size_t)n_v + (size_t)x];
        const double* uf_row = U6 + ((size_t)x * 12 + j) * 36 + c * 6;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            double sr = 0.0, si = 0.0;
            size_t base_p = (((size_t)xf * 4 + b) * 6) * (size_t)K + k;
            #pragma unroll
            for (int d = 0; d < 6; ++d) {
                double u = uf_row[d];
                double2 p = inp[base_p + (size_t)d * (size_t)K];
                sr += u * p.x;
                si += u * p.y;
            }
            cf[b].x = sr; cf[b].y = si;
        }
        const double2* pmj = pm + ((size_t)j) * 16;
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            double sr = 0.0, si = 0.0;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                double2 g = pmj[a * 4 + b];
                double2 v = cf[b];
                sr += g.x * v.x - g.y * v.y;
                si += g.x * v.y + g.y * v.x;
            }
            acc[a].x += c16 * sr;
            acc[a].y += c16 * si;
        }

        int xb = bwd_nb[(size_t)j * (size_t)n_v + (size_t)x];
        const double* ub = U6 + ((size_t)xb * 12 + j) * 36;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            double sr = 0.0, si = 0.0;
            size_t base_p = (((size_t)xb * 4 + b) * 6) * (size_t)K + k;
            #pragma unroll
            for (int d = 0; d < 6; ++d) {
                double u = ub[d * 6 + c];
                double2 p = inp[base_p + (size_t)d * (size_t)K];
                sr += u * p.x;
                si += u * p.y;
            }
            cf[b].x = sr; cf[b].y = si;
        }
        const double2* ppj = pp + ((size_t)j) * 16;
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            double sr = 0.0, si = 0.0;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                double2 g = ppj[a * 4 + b];
                double2 v = cf[b];
                sr += g.x * v.x - g.y * v.y;
                si += g.x * v.y + g.y * v.x;
            }
            acc[a].x += c16 * sr;
            acc[a].y += c16 * si;
        }
    }

    #pragma unroll
    for (int a = 0; a < 4; ++a)
        out[(((size_t)x * 4 + a) * 6 + c) * (size_t)K + k] = acc[a];
}

__global__ void su4_cm_update_subset_k(
    double2* __restrict__ U,
    const int* __restrict__ idx_sub,
    const double2* __restrict__ V,
    const double* __restrict__ rands,
    const double beta,
    const int do_or,
    const int n_sub
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_sub) return;
    int e = idx_sub[tid];

    double2 ub[16], v[16], m[16];
    const double2* u_src = U + ((size_t)e) * 16;
    const double2* v_src = V + ((size_t)tid) * 16;
    for (int p = 0; p < 16; ++p) { ub[p] = u_src[p]; v[p] = v_src[p]; }
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
            double sr = 0.0, si = 0.0;
            for (int q = 0; q < 4; ++q) {
                double2 a = ub[r * 4 + q], b = v[q * 4 + c];
                sr += a.x * b.x - a.y * b.y; si += a.x * b.y + a.y * b.x;
            }
            m[r * 4 + c].x = sr; m[r * 4 + c].y = si;
        }

    const int subs_i[6] = {0, 0, 0, 1, 1, 2};
    const int subs_j[6] = {1, 2, 3, 2, 3, 3};
    const double two_pi = 6.28318530717958647692;

    for (int sg = 0; sg < 6; ++sg) {
        int i = subs_i[sg], j = subs_j[sg];
        double2 m00 = m[i * 4 + i], m01 = m[i * 4 + j], m10 = m[j * 4 + i], m11 = m[j * 4 + j];
        double w0 = m00.x + m11.x, w1 = -(m10.y + m01.y), w2 = m10.x - m01.x, w3 = -(m00.y - m11.y);
        double wn = sqrt(w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3);
        double rx0 = 1.0, rx1 = 0.0, rx2 = 0.0, rx3 = 0.0;
        if (wn > 1.0e-12) {
            double inv_wn = 1.0 / wn;
            double h0 = w0 * inv_wn, h1 = w1 * inv_wn, h2 = w2 * inv_wn, h3 = w3 * inv_wn;
            if (do_or != 0) {
                rx0 = 2.0 * h0 * h0 - 1.0;
                rx1 = 2.0 * h0 * h1; rx2 = 2.0 * h0 * h2; rx3 = 2.0 * h0 * h3;
            } else {
                const double* rp = rands + ((size_t)tid * 6 + sg) * 40;
                double alp = fmax(0.25 * beta * wn, 1.0e-12);
                double tx0 = 1.0;
                for (int tr = 0; tr < 9; ++tr) {
                    double r1 = fmax(rp[4 * tr + 0], 1.0e-15);
                    double r2 = fmax(rp[4 * tr + 1], 1.0e-15);
                    double r3 = rp[4 * tr + 2], ru = rp[4 * tr + 3];
                    double c = cos(two_pi * r3);
                    double l2 = -(log(r1) + c * c * log(r2)) / (2.0 * alp);
                    if (l2 <= 1.0 && ru * ru <= (1.0 - l2)) {
                        tx0 = 1.0 - 2.0 * l2; break;
                    }
                }
                double rad = sqrt(fmax(1.0 - tx0 * tx0, 0.0));
                double cz = 2.0 * rp[36] - 1.0;
                double sz = sqrt(fmax(1.0 - cz * cz, 0.0));
                double phi = two_pi * rp[37];
                double tx1 = rad * sz * cos(phi), tx2 = rad * sz * sin(phi), tx3 = rad * cz;
                double c1 = tx2 * h3 - tx3 * h2, c2 = tx3 * h1 - tx1 * h3, c3 = tx1 * h2 - tx2 * h1;
                rx0 = tx0 * h0 - (tx1 * h1 + tx2 * h2 + tx3 * h3);
                rx1 = tx0 * h1 + h0 * tx1 - c1;
                rx2 = tx0 * h2 + h0 * tx2 - c2;
                rx3 = tx0 * h3 + h0 * tx3 - c3;
            }
        }
        double2 r00 = {rx0, rx3}, r01 = {rx2, rx1}, r10 = {-rx2, rx1}, r11 = {rx0, -rx3};
        for (int col = 0; col < 4; ++col) {
            double2 ui = ub[i * 4 + col], uj = ub[j * 4 + col];
            ub[i * 4 + col].x = r00.x * ui.x - r00.y * ui.y + r01.x * uj.x - r01.y * uj.y;
            ub[i * 4 + col].y = r00.x * ui.y + r00.y * ui.x + r01.x * uj.y + r01.y * uj.x;
            ub[j * 4 + col].x = r10.x * ui.x - r10.y * ui.y + r11.x * uj.x - r11.y * uj.y;
            ub[j * 4 + col].y = r10.x * ui.y + r10.y * ui.x + r11.x * uj.y + r11.y * uj.x;

            double2 mi = m[i * 4 + col], mj = m[j * 4 + col];
            m[i * 4 + col].x = r00.x * mi.x - r00.y * mi.y + r01.x * mj.x - r01.y * mj.y;
            m[i * 4 + col].y = r00.x * mi.y + r00.y * mi.x + r01.x * mj.y + r01.y * mj.x;
            m[j * 4 + col].x = r10.x * mi.x - r10.y * mi.y + r11.x * mj.x - r11.y * mj.y;
            m[j * 4 + col].y = r10.x * mi.y + r10.y * mi.x + r11.x * mj.y + r11.y * mj.x;
        }
    }
    double2* u_dst = U + ((size_t)e) * 16;
    for (int p = 0; p < 16; ++p) u_dst[p] = ub[p];
}

__global__ void su4_bmm4_k(
    const double2* __restrict__ A,
    const double2* __restrict__ B,
    const int adj_a,
    const int adj_b,
    double2* __restrict__ C,
    const int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const double2* pa = A + ((size_t)idx) * 16;
    const double2* pb = B + ((size_t)idx) * 16;
    double2* pc = C + ((size_t)idx) * 16;
    double2 la[16], lb[16];
    if (adj_a == 0) { for (int p = 0; p < 16; ++p) la[p] = pa[p]; }
    else { for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) { double2 z = pa[c*4+r]; la[r*4+c].x = z.x; la[r*4+c].y = -z.y; } }
    if (adj_b == 0) { for (int p = 0; p < 16; ++p) lb[p] = pb[p]; }
    else { for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) { double2 z = pb[c*4+r]; lb[r*4+c].x = z.x; lb[r*4+c].y = -z.y; } }
    for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) {
        double sr = 0.0, si = 0.0;
        for (int q = 0; q < 4; ++q) { double2 a = la[r*4+q], b = lb[q*4+c]; sr += a.x*b.x - a.y*b.y; si += a.x*b.y + a.y*b.x; }
        pc[r*4+c].x = sr; pc[r*4+c].y = si;
    }
}

}
"""


def _get_cuda_kernels() -> Dict[str, Any]:
    if not _CUDA_KERNELS_CACHE:
        import cupy as cp

        mod = cp.RawModule(code=_CUPY_F13A2_KERNELS_SRC, options=("--std=c++11",))
        _CUDA_KERNELS_CACHE["staple"] = mod.get_function("su4_staple_subset_k")
        _CUDA_KERNELS_CACHE["plaq"] = mod.get_function("su4_plaq_site_k")
        _CUDA_KERNELS_CACHE["expm"] = mod.get_function("su4_expm_k")
        _CUDA_KERNELS_CACHE["dw4"] = mod.get_function("su4_dw_apply_k")
        _CUDA_KERNELS_CACHE["dw6"] = mod.get_function("so6_dw6_apply_k")
        _CUDA_KERNELS_CACHE["cm"] = mod.get_function("su4_cm_update_subset_k")
        _CUDA_KERNELS_CACHE["bmm4"] = mod.get_function("su4_bmm4_k")
    return _CUDA_KERNELS_CACHE


def _det3_cols(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return (
        a[:, 0] * (b[:, 1] * c[:, 2] - b[:, 2] * c[:, 1])
        - a[:, 1] * (b[:, 0] * c[:, 2] - b[:, 2] * c[:, 0])
        + a[:, 2] * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    )


def _reunitarize_su4(U: torch.Tensor) -> torch.Tensor:
    c0 = U[:, :, 0]
    c0 = c0 / torch.clamp(torch.linalg.norm(c0, dim=-1, keepdim=True), min=1.0e-30)
    c1 = U[:, :, 1]
    c1 = c1 - torch.sum(c0.conj() * c1, dim=-1, keepdim=True) * c0
    c1 = c1 / torch.clamp(torch.linalg.norm(c1, dim=-1, keepdim=True), min=1.0e-30)
    c2 = U[:, :, 2]
    c2 = c2 - torch.sum(c0.conj() * c2, dim=-1, keepdim=True) * c0
    c2 = c2 - torch.sum(c1.conj() * c2, dim=-1, keepdim=True) * c1
    c2 = c2 / torch.clamp(torch.linalg.norm(c2, dim=-1, keepdim=True), min=1.0e-30)
    m0 = _det3_cols(c0[:, [1, 2, 3]], c1[:, [1, 2, 3]], c2[:, [1, 2, 3]])
    m1 = _det3_cols(c0[:, [0, 2, 3]], c1[:, [0, 2, 3]], c2[:, [0, 2, 3]])
    m2 = _det3_cols(c0[:, [0, 1, 3]], c1[:, [0, 1, 3]], c2[:, [0, 1, 3]])
    m3 = _det3_cols(c0[:, [0, 1, 2]], c1[:, [0, 1, 2]], c2[:, [0, 1, 2]])
    c3 = torch.stack([-m0.conj(), m1.conj(), -m2.conj(), m3.conj()], dim=-1)
    return torch.stack([c0, c1, c2, c3], dim=-1)


def _random_su4_links(n_links: int, seed: int, device: torch.device) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n_links, 4, 4)) + 1j * rng.normal(size=(n_links, 4, 4))
    return _reunitarize_su4(torch.tensor(z, dtype=torch.complex128, device=device))


# =============================================================================
# 4. GAUGE OPERATIONS, WILSON FLOW, AND WILSON-DIRAC / 5D SHAMIR OPERATORS
# =============================================================================
def _bmm4_cuda(A: torch.Tensor, B: torch.Tensor, adj_a: bool = False, adj_b: bool = False) -> torch.Tensor:
    if A.device.type != "cuda":
        Ar = A.mH if adj_a else A
        Br = B.mH if adj_b else B
        return Ar @ Br
    kern = _get_cuda_kernels()["bmm4"]
    Ac = A.contiguous().reshape(-1, 4, 4)
    Bc = B.contiguous().reshape(-1, 4, 4)
    n = int(Ac.shape[0])
    out = torch.empty_like(Ac)
    kern(((n + 127) // 128,), (128,), (Ac.data_ptr(), Bc.data_ptr(), int(adj_a), int(adj_b), out.data_ptr(), n))
    return out.reshape(A.shape)


def _staple_subset_ref(U: torch.Tensor, lat: Dict[str, Any], idx_sub: torch.Tensor) -> torch.Tensor:
    ts_i, ts_s = lat["tri_st_idx"][idx_sub], lat["tri_st_sgn"][idx_sub]
    m0 = torch.where((ts_s[:, :, 0] < 0)[:, :, None, None], U[ts_i[:, :, 0]].mH, U[ts_i[:, :, 0]])
    m1 = torch.where((ts_s[:, :, 1] < 0)[:, :, None, None], U[ts_i[:, :, 1]].mH, U[ts_i[:, :, 1]])
    wt = torch.sum(m0 @ m1, dim=1)
    rs_i, rs_s = lat["rho_st_idx"][idx_sub], lat["rho_st_sgn"][idx_sub]
    r0 = torch.where((rs_s[:, :, 0] < 0)[:, :, None, None], U[rs_i[:, :, 0]].mH, U[rs_i[:, :, 0]])
    r1 = torch.where((rs_s[:, :, 1] < 0)[:, :, None, None], U[rs_i[:, :, 1]].mH, U[rs_i[:, :, 1]])
    r2 = torch.where((rs_s[:, :, 2] < 0)[:, :, None, None], U[rs_i[:, :, 2]].mH, U[rs_i[:, :, 2]])
    wr = torch.sum(r0 @ r1 @ r2, dim=1)
    return wt - (1.0 / 12.0) * wr


def _staple_subset(U: torch.Tensor, lat: Dict[str, Any], idx_sub_i32: torch.Tensor) -> torch.Tensor:
    if U.device.type != "cuda":
        return _staple_subset_ref(U, lat, idx_sub_i32.to(torch.int64))
    kern = _get_cuda_kernels()["staple"]
    Uc, idx_c = U.contiguous(), idx_sub_i32.contiguous()
    n_sub = int(idx_c.shape[0])
    out = torch.empty((n_sub, 4, 4), dtype=torch.complex128, device=U.device)
    kern(
        ((n_sub + 127) // 128,),
        (128,),
        (
            Uc.data_ptr(),
            idx_c.data_ptr(),
            lat["tri_st_idx_i32"].data_ptr(),
            lat["tri_st_sgn"].data_ptr(),
            lat["rho_st_idx_i32"].data_ptr(),
            lat["rho_st_sgn"].data_ptr(),
            out.data_ptr(),
            n_sub,
        ),
    )
    return out


def _meas_plaquettes_and_action(U: torch.Tensor, lat: Dict[str, Any], beta: float) -> Tuple[float, float, float]:
    n_v = int(lat["n_v"])
    if U.device.type != "cuda":
        ti, ts = lat["tri_idx"], lat["tri_sgn"]
        tr_sum = 0.0
        for tk in range(32):
            m = [U[ti[tk, :, s]].mH if int(ts[tk, s]) < 0 else U[ti[tk, :, s]] for s in range(3)]
            tr_sum += float(torch.real(torch.einsum("nii->", m[0] @ m[1] @ m[2])).item())
        ri, rs = lat["rho_idx"], lat["rho_sgn"]
        rr_sum = 0.0
        for rk in range(48):
            m = [U[ri[rk, :, s]].mH if int(rs[rk, s]) < 0 else U[ri[rk, :, s]] for s in range(4)]
            rr_sum += float(torch.real(torch.einsum("nii->", m[0] @ m[1] @ m[2] @ m[3])).item())
        p_t = 0.25 * tr_sum / float(32 * n_v)
        p_r = 0.25 * rr_sum / float(48 * n_v)
    else:
        kern = _get_cuda_kernels()["plaq"]
        pt_out = torch.empty((n_v,), dtype=torch.float64, device=U.device)
        pr_out = torch.empty((n_v,), dtype=torch.float64, device=U.device)
        kern(
            ((n_v + 127) // 128,),
            (128,),
            (
                U.contiguous().data_ptr(),
                lat["tri_idx_i32"].data_ptr(),
                lat["tri_sgn_d"].data_ptr(),
                lat["rho_idx_i32"].data_ptr(),
                lat["rho_sgn_d"].data_ptr(),
                pt_out.data_ptr(),
                pr_out.data_ptr(),
                n_v,
            ),
        )
        p_t = 0.25 * float(pt_out.sum().item()) / float(32 * n_v)
        p_r = 0.25 * float(pr_out.sum().item()) / float(48 * n_v)
    s_tot = beta * (float(32 * n_v) * (1.0 - p_t) - (1.0 / 12.0) * float(48 * n_v) * (1.0 - p_r))
    return p_t, p_r, s_tot


def _cm_sweep_cuda(U: torch.Tensor, lat: Dict[str, Any], beta: float, gen: torch.Generator, do_or: bool = False) -> None:
    cm_k = _get_cuda_kernels()["cm"]
    dummy_r = torch.empty((1,), dtype=torch.float64, device=U.device) if do_or else None
    for b_i32 in lat["color_batches_i32"]:
        v = _staple_subset(U, lat, b_i32)
        nb = int(b_i32.shape[0])
        grid = ((nb + 127) // 128,)
        if do_or:
            cm_k(grid, (128,), (U.data_ptr(), b_i32.data_ptr(), v.data_ptr(), dummy_r.data_ptr(), float(beta), 1, nb))
        else:
            rnd = torch.rand((nb, 6, 40), generator=gen, dtype=torch.float64, device=U.device)
            cm_k(grid, (128,), (U.data_ptr(), b_i32.data_ptr(), v.data_ptr(), rnd.data_ptr(), float(beta), 0, nb))


def _exp_ah_cuda(X: torch.Tensor) -> torch.Tensor:
    if X.device.type != "cuda":
        return torch.linalg.matrix_exp(X)
    kern = _get_cuda_kernels()["expm"]
    Xf = X.contiguous().reshape(-1, 4, 4)
    n_links = int(Xf.shape[0])
    out = torch.empty_like(Xf)
    kern(((n_links + 127) // 128,), (128,), (Xf.data_ptr(), out.data_ptr(), n_links))
    return out.reshape(X.shape)


def _wilson_flow_rk3(U: torch.Tensor, lat: Dict[str, Any], n_steps: int, dt: float) -> Tuple[torch.Tensor, List[float]]:
    Uf = U.clone()
    _, _, s0 = _meas_plaquettes_and_action(Uf, lat, 4.0)
    s_hist = [s0]

    def _force(Uc: torch.Tensor) -> torch.Tensor:
        V = _staple_subset(Uc, lat, lat["all_links_i32"])
        M = _bmm4_cuda(Uc, V)
        A = 0.5 * (M - M.mH)
        tr = torch.diagonal(A, dim1=-2, dim2=-1).sum(dim=-1)
        return -6.0 * (A - (tr / 4.0)[:, None, None] * lat["eye4"])

    for _ in range(n_steps):
        Z0 = _force(Uf)
        W1 = _bmm4_cuda(_exp_ah_cuda(0.25 * dt * Z0), Uf)
        Z1 = _force(W1)
        W2 = _bmm4_cuda(_exp_ah_cuda(dt * ((8.0 / 9.0) * Z1 - (17.0 / 36.0) * Z0)), W1)
        Z2 = _force(W2)
        Uf = _bmm4_cuda(_exp_ah_cuda(dt * (0.75 * Z2 - (8.0 / 9.0) * Z1 + (17.0 / 36.0) * Z0)), W2)
        _, _, s_now = _meas_plaquettes_and_action(Uf, lat, 4.0)
        s_hist.append(s_now)
    return Uf, s_hist


def _measure_polyakov_abs(U4: torch.Tensor, U6: torch.Tensor, lat: Dict[str, Any]) -> Tuple[float, float]:
    L = lat["L"]
    coords = lat["coords_np"]
    abs4, abs6 = [], []
    for axis_j in range(4):
        cur = torch.tensor(np.nonzero(coords[:, axis_j] == 0)[0], dtype=torch.int64, device=U4.device)
        nb = lat["fwd_nb"][axis_j]
        p4 = lat["eye4"].expand(cur.shape[0], 4, 4).clone()
        p6 = lat["eye6"].expand(cur.shape[0], 6, 6).clone()
        for _ in range(L):
            p4 = _bmm4_cuda(p4, U4[cur * 12 + axis_j])
            p6 = p6 @ U6[cur * 12 + axis_j]
            cur = nb[cur]
        abs4.append(float(torch.abs(torch.mean(torch.diagonal(p4, dim1=-2, dim2=-1).sum(dim=-1) / 4.0)).item()))
        abs6.append(float(torch.abs(torch.mean(torch.diagonal(p6, dim1=-2, dim2=-1).sum(dim=-1) / 6.0)).item()))
    return float(np.mean(abs4)), float(np.mean(abs6))


def _measure_w90_rep_grid(
    U4: torch.Tensor, U6: torch.Tensor, lat: Dict[str, Any], pairs: Tuple[Tuple[int, int], ...]
) -> Tuple[Dict[Tuple[int, int], float], Dict[Tuple[int, int], float]]:
    """Measure exact 18-plane orthogonal 90-degree Wilson loops W_90(R, T) in BOTH 4 and 6 reps."""
    n_v = lat["n_v"]
    fwd = lat["fwd_nb"]
    max_s = max(max(R, T) for R, T in pairs)
    te, tm4, tm6 = {}, {}, {}
    for b_dir in range(12):
        cur = torch.arange(n_v, dtype=torch.int64, device=U4.device)
        m4 = lat["eye4"].expand(n_v, 4, 4).clone()
        m6 = lat["eye6"].expand(n_v, 6, 6).clone()
        for step in range(1, max_s + 1):
            m4 = _bmm4_cuda(m4, U4[cur * 12 + b_dir])
            m6 = m6 @ U6[cur * 12 + b_dir]
            cur = fwd[b_dir][cur]
            te[(b_dir, step)] = cur
            tm4[(b_dir, step)] = m4
            tm6[(b_dir, step)] = m6

    s4 = {rt: 0.0 for rt in pairs}
    s6 = {rt: 0.0 for rt in pairs}
    for a, b in lat["planes_90"]:
        for R, T in pairs:
            end_a = te[(a, R)]
            end_b = te[(b, T)]
            p4_1 = _bmm4_cuda(tm4[(a, R)], tm4[(b, T)][end_a])
            p4_2 = _bmm4_cuda(tm4[(b, T)], tm4[(a, R)][end_b])
            s4[(R, T)] += float(torch.real(torch.sum(p4_1 * p4_2.conj())).item()) / (4.0 * n_v)
            p6_1 = tm6[(a, R)] @ tm6[(b, T)][end_a]
            p6_2 = tm6[(b, T)] @ tm6[(a, R)][end_b]
            s6[(R, T)] += float(torch.sum(p6_1 * p6_2).item()) / (6.0 * n_v)
    n_pl = float(len(lat["planes_90"]))
    return ({rt: v / n_pl for rt, v in s4.items()}, {rt: v / n_pl for rt, v in s6.items()})


def _apply_dw4_ref(
    psi: torch.Tensor, U4: torch.Tensor, lat: Dict[str, Any], gdir: Dict[str, Any], m0: float, dag: bool = False
) -> torch.Tensor:
    g5 = gdir["g5"]
    inp = torch.einsum("ab,xbck->xack", g5, psi) if dag else psi
    out = (m0 + 4.0) * inp
    fwd, bwd = lat["fwd_nb"], lat["bwd_nb"]
    pm, pp = gdir["p_minus"], gdir["p_plus"]
    for j in range(12):
        uf = U4[j::12]
        cf = torch.einsum("xcd,xbdk->xbck", uf, inp[fwd[j]])
        out = out - (1.0 / 6.0) * torch.einsum("ab,xbck->xack", pm[j], cf)
        ub = U4[j::12][bwd[j]].mH
        cb = torch.einsum("xcd,xbdk->xbck", ub, inp[bwd[j]])
        out = out - (1.0 / 6.0) * torch.einsum("ab,xbck->xack", pp[j], cb)
    return torch.einsum("ab,xbck->xack", g5, out) if dag else out


def _apply_dw6_ref(
    psi: torch.Tensor, U6: torch.Tensor, lat: Dict[str, Any], gdir: Dict[str, Any], m0: float, dag: bool = False
) -> torch.Tensor:
    g5 = gdir["g5"]
    inp = torch.einsum("ab,xbck->xack", g5, psi) if dag else psi
    out = (m0 + 4.0) * inp
    fwd, bwd = lat["fwd_nb"], lat["bwd_nb"]
    pm, pp = gdir["p_minus"], gdir["p_plus"]
    for j in range(12):
        uf = U6[j::12].to(torch.complex128)
        cf = torch.einsum("xcd,xbdk->xbck", uf, inp[fwd[j]])
        out = out - (1.0 / 6.0) * torch.einsum("ab,xbck->xack", pm[j], cf)
        ub = U6[j::12][bwd[j]].transpose(-1, -2).to(torch.complex128)
        cb = torch.einsum("xcd,xbdk->xbck", ub, inp[bwd[j]])
        out = out - (1.0 / 6.0) * torch.einsum("ab,xbck->xack", pp[j], cb)
    return torch.einsum("ab,xbck->xack", g5, out) if dag else out


def _apply_dw4(
    psi: torch.Tensor, U4: torch.Tensor, lat: Dict[str, Any], gdir: Dict[str, Any], m0: float,
    dag: bool = False, out_buf: torch.Tensor | None = None
) -> torch.Tensor:
    if psi.device.type != "cuda":
        res = _apply_dw4_ref(psi, U4, lat, gdir, m0, dag=dag)
        if out_buf is not None:
            out_buf.copy_(res)
            return out_buf
        return res
    kern = _get_cuda_kernels()["dw4"]
    inp = psi if psi.is_contiguous() else psi.contiguous()
    n_v, K = int(lat["n_v"]), int(inp.shape[3])
    out = out_buf if out_buf is not None else torch.empty_like(inp)
    pm_arg, pp_arg = (gdir["p_plus"], gdir["p_minus"]) if dag else (gdir["p_minus"], gdir["p_plus"])
    n_threads = n_v * 4 * K
    kern(
        ((n_threads + 127) // 128,),
        (128,),
        (
            inp.data_ptr(),
            U4.contiguous().data_ptr(),
            lat["fwd_nb_i32"].data_ptr(),
            lat["bwd_nb_i32"].data_ptr(),
            pm_arg.contiguous().data_ptr(),
            pp_arg.contiguous().data_ptr(),
            float(m0 + 4.0),
            out.data_ptr(),
            n_v,
            K,
        ),
    )
    return out


def _apply_dw6(
    psi: torch.Tensor, U6: torch.Tensor, lat: Dict[str, Any], gdir: Dict[str, Any], m0: float,
    dag: bool = False, out_buf: torch.Tensor | None = None
) -> torch.Tensor:
    if psi.device.type != "cuda":
        res = _apply_dw6_ref(psi, U6, lat, gdir, m0, dag=dag)
        if out_buf is not None:
            out_buf.copy_(res)
            return out_buf
        return res
    kern = _get_cuda_kernels()["dw6"]
    inp = psi if psi.is_contiguous() else psi.contiguous()
    n_v, K = int(lat["n_v"]), int(inp.shape[3])
    out = out_buf if out_buf is not None else torch.empty_like(inp)
    pm_arg, pp_arg = (gdir["p_plus"], gdir["p_minus"]) if dag else (gdir["p_minus"], gdir["p_plus"])
    n_threads = n_v * 6 * K
    kern(
        ((n_threads + 127) // 128,),
        (128,),
        (
            inp.data_ptr(),
            U6.contiguous().data_ptr(),
            lat["fwd_nb_i32"].data_ptr(),
            lat["bwd_nb_i32"].data_ptr(),
            pm_arg.contiguous().data_ptr(),
            pp_arg.contiguous().data_ptr(),
            float(m0 + 4.0),
            out.data_ptr(),
            n_v,
            K,
        ),
    )
    return out


def _solve_batched_bicgstab(
    op_fn: Any,
    op_dag_fn: Any,
    src: torch.Tensor,
    tol: float,
    max_it: int,
) -> Tuple[torch.Tensor, int, float]:
    """Per-RHS vectorized BiCGSTAB with automatic normal-CG refinement fallback if needed."""
    sum_dims = tuple(range(src.ndim - 1))
    x = torch.zeros_like(src)
    r = src.clone()
    r_hat = src.clone()
    p = r.clone()
    rho = torch.sum(r_hat.conj() * r, dim=sum_dims, keepdim=True)
    n_it = 0
    for it in range(max_it):
        n_it = it + 1
        v = op_fn(p)
        denom = torch.sum(r_hat.conj() * v, dim=sum_dims, keepdim=True)
        ok_d = torch.abs(denom) > 1.0e-30
        alpha = torch.where(ok_d, rho / torch.where(ok_d, denom, torch.ones_like(denom)), torch.zeros_like(rho))
        s = r - alpha * v
        if (it + 1) % 6 == 0 and float(torch.linalg.norm(s).item()) < tol:
            x.add_(alpha * p)
            r = s
            break
        t = op_fn(s)
        tt = torch.sum(t.conj() * t, dim=sum_dims, keepdim=True)
        ts = torch.sum(t.conj() * s, dim=sum_dims, keepdim=True)
        ok_t = torch.abs(tt) > 1.0e-30
        omega = torch.where(ok_t, ts / torch.where(ok_t, tt, torch.ones_like(tt)), torch.zeros_like(ts))
        x.add_(alpha * p + omega * s)
        r = s - omega * t
        if (it + 1) % 6 == 0 or it == max_it - 1:
            rn = float(torch.linalg.norm(r).item())
            if not math.isfinite(rn) or rn > 1.0e6:
                break
            if rn < tol:
                break
        rho_new = torch.sum(r_hat.conj() * r, dim=sum_dims, keepdim=True)
        rw = rho * omega
        ok_rw = torch.abs(rw) > 1.0e-30
        beta = torch.where(ok_rw, (rho_new / torch.where(ok_rw, rw, torch.ones_like(rw))) * alpha, torch.zeros_like(rho))
        p = r + beta * (p - omega * v)
        rho = rho_new

    res_vec = src - op_fn(x)
    res_true = float(torch.linalg.norm(res_vec).item())
    if not math.isfinite(res_true) or res_true > 10.0 * tol:
        # Fallback: exact normal CG on D D^dag y = src
        y = torch.zeros_like(src)
        rc = src.clone()
        pc = rc.clone()
        rs_old = float(torch.real(torch.sum(rc.conj() * rc)).item())
        for it in range(max_it * 3):
            n_it += 1
            Ap = op_fn(op_dag_fn(pc))
            pAp = float(torch.real(torch.sum(pc.conj() * Ap)).item())
            al = rs_old / max(pAp, 1.0e-30)
            y.add_(pc, alpha=al)
            rc.add_(Ap, alpha=-al)
            rs_new = float(torch.real(torch.sum(rc.conj() * rc)).item())
            if math.sqrt(rs_new) < tol:
                break
            pc.mul_(rs_new / rs_old).add_(rc)
            rs_old = rs_new
        x = op_dag_fn(y)
        res_true = float(torch.linalg.norm(op_fn(x) - src).item())
    return x, n_it, res_true


def _solve_wilson_prop_cg(
    U_rep: torch.Tensor,
    n_c: int,
    lat: Dict[str, Any],
    gdir: Dict[str, Any],
    m0: float,
    tol: float = 1.0e-10,
    max_it: int = 400,
) -> Tuple[torch.Tensor, int, float]:
    """Solve D_W S = delta_0 across all 4*n_c spin-color RHS simultaneously via batched BiCGSTAB."""
    n_v = lat["n_v"]
    K = 4 * n_c
    apply_fn = _apply_dw4 if n_c == 4 else _apply_dw6

    src = torch.zeros((n_v, 4, n_c, K), dtype=torch.complex128, device=U_rep.device)
    for s in range(4):
        for c in range(n_c):
            src[0, s, c, s * n_c + c] = 1.0

    S, n_it, res_true = _solve_batched_bicgstab(
        lambda v: apply_fn(v, U_rep, lat, gdir, m0, dag=False),
        lambda v: apply_fn(v, U_rep, lat, gdir, m0, dag=True),
        src,
        tol=tol,
        max_it=max_it,
    )
    return S.reshape(n_v, 4, n_c, 4, n_c), n_it, res_true


def _apply_shamir_5d(
    psi5: torch.Tensor,
    U_rep: torch.Tensor,
    n_c: int,
    lat: Dict[str, Any],
    gdir: Dict[str, Any],
    m5: float,
    m_f: float,
    dag: bool = False,
) -> torch.Tensor:
    """Apply 5D Shamir DWF operator D_DW (or exact adjoint D_DW^dag) on (n_v, 4, n_c, L_s, K).
    Uses exact chiral-basis diagonal g5 = diag(+1,+1,-1,-1) (P_R5 = spin 0:2, P_L5 = spin 2:4)
    for zero-allocation 5th-dimension hops and a single batched 4D 2D_4^* kernel launch."""
    n_v, _, _, ls, K = psi5.shape
    apply_fn = _apply_dw4 if n_c == 4 else _apply_dw6
    out = apply_fn(
        psi5.reshape(n_v, 4, n_c, ls * K), U_rep, lat, gdir, -m5 + 1.0, dag=dag
    ).reshape(n_v, 4, n_c, ls, K)

    if not dag:
        # P_L5 (spin 2:4) hops s+1 -> s; P_R5 (spin 0:2) hops s-1 -> s
        out[:, 2:, :, :-1, :].sub_(psi5[:, 2:, :, 1:, :])
        out[:, :2, :, 1:, :].sub_(psi5[:, :2, :, :-1, :])
        out[:, :2, :, 0, :].add_(psi5[:, :2, :, ls - 1, :], alpha=m_f)
        out[:, 2:, :, ls - 1, :].add_(psi5[:, 2:, :, 0, :], alpha=m_f)
    else:
        # Exact Hermitian adjoint: P_L5 hops s-1 -> s; P_R5 hops s+1 -> s
        out[:, 2:, :, 1:, :].sub_(psi5[:, 2:, :, :-1, :])
        out[:, :2, :, :-1, :].sub_(psi5[:, :2, :, 1:, :])
        out[:, :2, :, ls - 1, :].add_(psi5[:, :2, :, 0, :], alpha=m_f)
        out[:, 2:, :, 0, :].add_(psi5[:, 2:, :, ls - 1, :], alpha=m_f)
    return out


def _solve_batched_normal_cg(
    op_fn: Any,
    op_dag_fn: Any,
    src: torch.Tensor,
    tol: float,
    max_it: int,
) -> Tuple[torch.Tensor, int, float]:
    """Per-RHS vectorized normal-equation CG on (D D^dag) y = src, x = D^dag y (SPD for indefinite 5D DWF)."""
    sum_dims = tuple(range(src.ndim - 1))
    y = torch.zeros_like(src)
    r = src.clone()
    p = r.clone()
    rs_old = torch.real(torch.sum(r.conj() * r, dim=sum_dims, keepdim=True))
    n_it = 0
    for it in range(max_it):
        n_it = it + 1
        dp = op_dag_fn(p)
        Ap = op_fn(dp)
        del dp
        pAp = torch.real(torch.sum(p.conj() * Ap, dim=sum_dims, keepdim=True))
        ok = pAp > 1.0e-30
        alpha = torch.where(ok, rs_old / torch.where(ok, pAp, torch.ones_like(pAp)), torch.zeros_like(rs_old))
        y.add_(p * alpha)
        r.sub_(Ap * alpha)
        del Ap
        rs_new = torch.real(torch.sum(r.conj() * r, dim=sum_dims, keepdim=True))
        if (it + 1) % 8 == 0 or it == max_it - 1:
            if math.sqrt(float(torch.sum(rs_new).item())) < tol:
                break
        ok_r = rs_old > 1.0e-30
        beta = torch.where(ok_r, rs_new / torch.where(ok_r, rs_old, torch.ones_like(rs_old)), torch.zeros_like(rs_old))
        p.mul_(beta).add_(r)
        rs_old = rs_new
    x = op_dag_fn(y)
    res_true = float(torch.linalg.norm(op_fn(x) - src).item())
    return x, n_it, res_true


def _solve_shamir_5d_prop_cg(
    U_rep: torch.Tensor,
    n_c: int,
    lat: Dict[str, Any],
    gdir: Dict[str, Any],
    m5: float,
    m_f: float,
    ls: int,
    tol: float = 1.0e-9,
    max_it: int = 1200,
) -> Tuple[torch.Tensor, torch.Tensor, int, float]:
    """Solve 5D Shamir DWF for physical boundary source bar{q}(0) = bar{Psi}(L_s-1) P_L5 + bar{Psi}(0) P_R5,
    returning (S_4d_phys (n_v,4,n_c,4,n_c), S_mid_5q (n_v,4,n_c,4,n_c), iters, true_res)."""
    n_v = lat["n_v"]
    K = 4 * n_c
    # Exact Furman-Shamir 5D boundary source: P_R5 at s = 0, P_L5 at s = L_s - 1.
    src5 = torch.zeros((n_v, 4, n_c, ls, K), dtype=torch.complex128, device=U_rep.device)
    pl_m = gdir["P_L5"]
    pr_m = gdir["P_R5"]
    for s_src in range(4):
        for c_src in range(n_c):
            k_idx = s_src * n_c + c_src
            src5[0, :, c_src, 0, k_idx] = pr_m[:, s_src]
            src5[0, :, c_src, ls - 1, k_idx] = pl_m[:, s_src]

    chunk_k = 12 if (n_c == 6 and ls >= 8 and n_v >= 10000) else K
    if chunk_k < K:
        psi = torch.empty_like(src5)
        its_c, res_c = [], []
        for k0 in range(0, K, chunk_k):
            k1 = min(k0 + chunk_k, K)
            psi_k, nit_k, res_k = _solve_batched_normal_cg(
                lambda v: _apply_shamir_5d(v, U_rep, n_c, lat, gdir, m5, m_f, dag=False),
                lambda v: _apply_shamir_5d(v, U_rep, n_c, lat, gdir, m5, m_f, dag=True),
                src5[:, :, :, :, k0:k1].contiguous(),
                tol=tol,
                max_it=max_it,
            )
            psi[:, :, :, :, k0:k1] = psi_k
            its_c.append(nit_k)
            res_c.append(res_k)
            del psi_k
            torch.cuda.empty_cache()
        n_it = int(round(float(np.mean(its_c))))
        res_true = float(max(res_c))
    else:
        psi, n_it, res_true = _solve_batched_normal_cg(
            lambda v: _apply_shamir_5d(v, U_rep, n_c, lat, gdir, m5, m_f, dag=False),
            lambda v: _apply_shamir_5d(v, U_rep, n_c, lat, gdir, m5, m_f, dag=True),
            src5,
            tol=tol,
            max_it=max_it,
        )

    # Physical 4D boundary propagator q(x) = P_L5 Psi(x, 0) + P_R5 Psi(x, L_s - 1),
    # and Furman-Shamir midpoint J_{5q}(x) => q_mid(x) = P_R5 Psi(x, mid - 1) + P_L5 Psi(x, mid).
    q4 = torch.cat([psi[:, :2, :, ls - 1, :], psi[:, 2:, :, 0, :]], dim=1)
    mid = ls // 2
    q_mid = torch.cat([psi[:, :2, :, mid - 1, :], psi[:, 2:, :, mid, :]], dim=1)
    return q4.reshape(n_v, 4, n_c, 4, n_c), q_mid.reshape(n_v, 4, n_c, 4, n_c), n_it, res_true


# =============================================================================
# 5. MESON & CHIMERA-BARYON CONTRACTIONS AND CORRELATOR FITS
# =============================================================================
def _contract_mesons(
    S: torch.Tensor, lat: Dict[str, Any], gdir: Dict[str, Any]
) -> Dict[str, np.ndarray]:
    """Contract pseudoscalar (P), vector (V), axial (A), and <A_4 P> correlators onto c3 slices."""
    l_sz = lat["L"]
    c3_t = lat["c3_t"]
    g5 = gdir["g5"]
    gam = gdir["gam"]
    S0x = torch.einsum("ab,xecbd,ef->xadfc", g5, S.conj(), g5)

    def _slice_sum(G_mat: torch.Tensor, sign: float) -> np.ndarray:
        gd = G_mat.mH
        sv = sign * torch.real(torch.einsum("ab,xbcdj,de,xejac->x", G_mat, S, gd, S0x))
        out_t = torch.zeros(l_sz, dtype=torch.float64, device=S.device)
        out_t.index_add_(0, c3_t, sv)
        return out_t.detach().cpu().numpy()

    cp_t = _slice_sum(g5, +1.0)
    cv_t = np.mean([_slice_sum(gam[k], +1.0) for k in range(3)], axis=0)
    ca_t = np.mean([_slice_sum(1.0j * (g5 @ gam[k]), -1.0) for k in range(3)], axis=0)
    sap = -torch.real(torch.einsum("ab,xbcdj,de,xejac->x", gam[3] @ g5, S, g5, S0x))
    cap_t = torch.zeros(l_sz, dtype=torch.float64, device=S.device)
    cap_t.index_add_(0, c3_t, sap)
    return {"P": cp_t, "V": cv_t, "A": ca_t, "AP": cap_t.detach().cpu().numpy()}


def _contract_shamir_mres(
    q4: torch.Tensor, q_mid: torch.Tensor, lat: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute <P(t) P(0)> = sum_x |q4(x)|^2 and <J_{5q}(t) P(0)> = sum_x |q_mid(x)|^2."""
    l_sz = lat["L"]
    c3_t = lat["c3_t"]
    pp_site = torch.real(torch.sum(q4.conj() * q4, dim=(1, 2, 3, 4)))
    jp_site = torch.real(torch.sum(q_mid.conj() * q_mid, dim=(1, 2, 3, 4)))
    pp_t = torch.zeros(l_sz, dtype=torch.float64, device=q4.device)
    jp_t = torch.zeros(l_sz, dtype=torch.float64, device=q4.device)
    pp_t.index_add_(0, c3_t, pp_site)
    jp_t.index_add_(0, c3_t, jp_site)
    return pp_t.detach().cpu().numpy(), jp_t.detach().cpu().numpy()


def _contract_chimera_baryons(
    S4: torch.Tensor,
    S6: torch.Tensor,
    T6: torch.Tensor,
    lat: Dict[str, Any],
    gdir: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    """Exact gauge-invariant 4 x 4 x 6 -> 1 lattice chimera-baryon contractions:
      - 5_F(1/2^+) (Lambda-type): O = (T^a_ij)^* (Q_1^T C g5 Q_2) chi_a
      - 10_F(1/2^+) (Sigma-type): O = (T^a_ij)^* (Q_1^T C g_k Q_2) (g_k g5 chi_a)
      - 10_F(3/2^+) (Sigma*-type): O_k = (T^a_ij)^* (Q_1^T C g_k Q_2) chi_a with P32_{kl}
      - 5_F(1/2^-) (negative-parity P_- partner) & un-projected Tr[G_5F] (NG-IV.213a foil).
    Note: S4 has shape (n_v, 4_snk, 4_col_snk, 4_src, 4_col_src); S6 is (n_v, 4, 6, 4, 6)."""
    l_sz = lat["L"]
    c3_t = lat["c3_t"]
    Pp = gdir["Pp_t"]
    Pm = gdir["Pm_t"]
    T6c = T6.conj()

    # Color-contracted sextet propagator projections:
    # S6_p[x, a, b] = Tr_spin[P_+ S6[x, :, a, :, b]]  (and P_-)
    s6_pp = torch.einsum("uv,xvaub->xab", Pp, S6)
    s6_pm = torch.einsum("uv,xvaub->xab", Pm, S6)

    # ---- Channel 1: 5_F(1/2^+) & 5_F(1/2^-) ----
    # Diquark spin-contracted color tensor D5[x, i, j, m, n] = Tr_spin[G5 S4_{jm} bG5 S4_{in}^T]
    # Wait: S4_{jm} has indices (x, s1, j, s2, m); S4_{in}^T has (x, s3, i, s4, n) transposed in spin -> (s4, s3):
    # Tr[G5_{a b} S4_{b j c m} bG5_{c d} S4_{a i d n}]
    # Factor via intermediate M5[x, a, j, d, m] = sum_{b,c} G5_{ab} S4_{b j c m} bG5_{cd}
    m5 = torch.einsum("ab,xbjcm,cd->xajdm", gdir["G5"], S4, gdir["bG5"])
    # Color contraction with (T^a_ij)^* and T^b_nm (note Q_1 has (i,n), Q_2 has (j,m), T^b_{nm} = -T^b_{mn}):
    # Using < (Q1_i^T G Q2_j) (barQ2_m bG barQ1_n^T) > = +Tr[G S4_{j m} bG S4_{i n}^T]
    # and barO has T^b_{nm} (order (Q1_n, Q2_m)) -> color factor is (T^a_{ij})^* T^b_{nm}:
    # First contract (i, j) with T6c[a, i, j]:
    # L5[x, a, m, n] = sum_{a_s, d_s, i, j} T6c[a, i, j] m5[x, a_s, j, d_s, m] S4[x, a_s, i, d_s, n]
    # Split to avoid 6-index intermediate:
    # A5[x, a, a_s, d_s, m] = sum_j ... wait, faster: contract j with T6c first:
    # K_a[x, a_s, d_s, i, m] -> even cleaner: contract (i,j) via T6c[a,i,j] on m5*S4:
    # Note n_v <= 65536, 4x4=16 spin pairs, 4x4=16 color pairs -> chunked over sites for tiny VRAM!
    n_v = lat["n_v"]
    chunk = 4096

    c5_pp = torch.zeros(l_sz, dtype=torch.float64, device=S4.device)
    c5_pm = torch.zeros(l_sz, dtype=torch.float64, device=S4.device)
    c10_12_pp = torch.zeros(l_sz, dtype=torch.float64, device=S4.device)
    c10_12_pm = torch.zeros(l_sz, dtype=torch.float64, device=S4.device)
    c10_32_pp = torch.zeros(l_sz, dtype=torch.float64, device=S4.device)
    c10_32_pm = torch.zeros(l_sz, dtype=torch.float64, device=S4.device)

    Gk = gdir["Gk"]        # (3, 4, 4)
    bGk = gdir["bGk"]      # (3, 4, 4)
    P32 = gdir["P32"]      # (3, 3, 4, 4)
    sig_snk = gdir["sig_snk"]  # (3, 4, 4)
    sig_src = gdir["sig_src"]  # (3, 4, 4)

    # Pre-build spin weights for 10_F(1/2^+) and 10_F(3/2^+) on S6:
    # Tr[Pp sig_snk[k] S6 sig_src[l]] = sum_{c,d} S6_{cd} * (sig_src[l] @ Pp @ sig_snk[k])_{dc}
    w12_pp = torch.einsum("lda,ab,kbc->kldc", sig_src, Pp, sig_snk)
    w12_pm = torch.einsum("lda,ab,kbc->kldc", sig_src, Pm, sig_snk)
    # Spin-3/2: Tr[Pp P32_{kl} S6_{lk}] = sum_{c,d} S6_{cd} * (Pp @ P32_{kl})_{dc}
    w32_pp = torch.einsum("da,klac->kldc", Pp, P32)
    w32_pm = torch.einsum("da,klac->kldc", Pm, P32)

    for st in range(0, n_v, chunk):
        en = min(st + chunk, n_v)
        c3_sl = c3_t[st:en]
        s4_c = S4[st:en]
        s6_c = S6[st:en]
        m5_c = m5[st:en]

        # 5_F diquark color amplitude D5_ab[x, a, b]:
        # t_m5[x, a, a_s, i, d_s, m] = sum_j T6c[a, i, j] m5_c[x, a_s, j, d_s, m]
        # Contract (a_s, d_s, i) with s4_c[x, a_s, i, d_s, n] -> (x, a, m, n), then with T6[b, n, m]
        t_m5 = torch.einsum("aij,xsjdm->xasidm", T6c, m5_c)
        d5_mn = torch.einsum("xasidm,xsidn->xamn", t_m5, s4_c)
        d5_ab = torch.einsum("xamn,bnm->xab", d5_mn, T6)

        # Normalize by 1/2 (Tr[P_+] = 2) so C_5F(t) -> |Z_B|^2 exp(-M_5F t)
        v5_pp = 0.5 * torch.real(torch.einsum("xab,xab->x", d5_ab, s6_pp[st:en]))
        v5_pm = 0.5 * torch.real(torch.einsum("xab,xab->x", d5_ab, s6_pm[st:en]))
        c5_pp.index_add_(0, c3_sl, v5_pp)
        c5_pm.index_add_(0, c3_sl, v5_pm)

        # 10_F diquark tensor D10_ab[x, k, l, a, b] for k, l in {0, 1, 2}:
        # mk[x, k, s_a, j, s_d, m] -> first do per-k,l or fused:
        s6_12_pp = torch.einsum("kldc,xcadb->xklab", w12_pp, s6_c)
        s6_12_pm = torch.einsum("kldc,xcadb->xklab", w12_pm, s6_c)
        s6_32_pp = torch.einsum("kldc,xcadb->xklab", w32_pp, s6_c)
        s6_32_pm = torch.einsum("kldc,xcadb->xklab", w32_pm, s6_c)

        v12_pp = torch.zeros(en - st, dtype=torch.float64, device=S4.device)
        v12_pm = torch.zeros(en - st, dtype=torch.float64, device=S4.device)
        v32_pp = torch.zeros(en - st, dtype=torch.float64, device=S4.device)
        v32_pm = torch.zeros(en - st, dtype=torch.float64, device=S4.device)

        for k in range(3):
            gk_s4 = torch.einsum("sb,xbjcm->xsjcm", Gk[k], s4_c)
            t_gk = torch.einsum("aij,xsjcm->xasicm", T6c, gk_s4)
            for l in range(3):
                m_kl = torch.einsum("xasicm,cd->xasidm", t_gk, bGk[l])
                d_mn = torch.einsum("xasidm,xsidn->xamn", m_kl, s4_c)
                d_ab = torch.einsum("xamn,bnm->xab", d_mn, T6)
                v12_pp += torch.real(torch.einsum("xab,xab->x", d_ab, s6_12_pp[:, k, l]))
                v12_pm += torch.real(torch.einsum("xab,xab->x", d_ab, s6_12_pm[:, k, l]))
                # Spin-3/2 uses P32_{kl} G_{lk} => contract d_ab(k,l) with s6_32(l,k)
                v32_pp += torch.real(torch.einsum("xab,xab->x", d_ab, s6_32_pp[:, l, k]))
                v32_pm += torch.real(torch.einsum("xab,xab->x", d_ab, s6_32_pm[:, l, k]))

        c10_12_pp.index_add_(0, c3_sl, v12_pp / 6.0)
        c10_12_pm.index_add_(0, c3_sl, v12_pm / 6.0)
        c10_32_pp.index_add_(0, c3_sl, v32_pp / 4.0)
        c10_32_pm.index_add_(0, c3_sl, v32_pm / 4.0)

    def _fold(pp_arr: np.ndarray, pm_arr: np.ndarray) -> np.ndarray:
        out = np.empty_like(pp_arr)
        out[0] = 0.5 * (pp_arr[0] + pm_arr[0])
        out[1:] = 0.5 * (pp_arr[1:] + pm_arr[1:][::-1])
        return out

    p5_p = c5_pp.detach().cpu().numpy()
    p5_m = c5_pm.detach().cpu().numpy()
    p10_12_p = c10_12_pp.detach().cpu().numpy()
    p10_12_m = c10_12_pm.detach().cpu().numpy()
    p10_32_p = c10_32_pp.detach().cpu().numpy()
    p10_32_m = c10_32_pm.detach().cpu().numpy()

    return {
        "B5_pos": _fold(p5_p, p5_m),
        "B5_neg": _fold(p5_m, p5_p),
        "B5_unproj": p5_p + p5_m,
        "B10_12_pos": _fold(p10_12_p, p10_12_m),
        "B10_32_pos": _fold(p10_32_p, p10_32_m),
    }


def _fit_cosh_mass(corr: np.ndarray, t_min: int, t_max: int) -> Tuple[float, float]:
    """Fit positive symmetric correlator C(c3) = A * (exp(-m*0.5*c3) + exp(-m*0.5*(L-c3)))."""
    L = len(corr)
    T = 0.5 * float(L)
    ts = np.arange(t_min, t_max + 1, dtype=np.float64) * 0.5
    ys = np.maximum(corr[t_min : t_max + 1], 1.0e-30)
    m_seed = 0.5
    if corr[t_min] > corr[t_min + 1] > 0.0:
        m_seed = float(2.0 * math.log(corr[t_min] / corr[t_min + 1]))
    m_grid = np.geomspace(max(0.05, 0.3 * m_seed), min(5.0, 2.5 * m_seed + 0.5), 240)
    best_err, best_m = 1.0e30, m_seed
    for mv in m_grid:
        basis = np.exp(-mv * ts) + np.exp(-mv * (T - ts))
        a_opt = float(np.dot(ys, basis) / max(np.dot(basis, basis), 1.0e-30))
        rel = float(np.sum(((ys - a_opt * basis) / np.maximum(ys, 1.0e-20)) ** 2))
        if rel < best_err and a_opt > 0.0:
            best_err, best_m = rel, float(mv)
    lo, hi = 0.88 * best_m, 1.12 * best_m
    gr = 0.5 * (math.sqrt(5.0) - 1.0)

    def _obj(mv: float) -> float:
        basis = np.exp(-mv * ts) + np.exp(-mv * (T - ts))
        a_opt = float(np.dot(ys, basis) / max(np.dot(basis, basis), 1.0e-30))
        return float(np.sum(((ys - a_opt * basis) / np.maximum(ys, 1.0e-20)) ** 2))

    for _ in range(36):
        m1, m2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
        if _obj(m1) < _obj(m2):
            hi = m2
        else:
            lo = m1
    m_opt = 0.5 * (lo + hi)
    basis = np.exp(-m_opt * ts) + np.exp(-m_opt * (T - ts))
    a_opt = float(np.dot(ys, basis) / max(np.dot(basis, basis), 1.0e-30))
    return float(m_opt), float(a_opt)


def _fit_exp_mass(corr: np.ndarray, t_min: int, t_max: int) -> Tuple[float, float]:
    """Fit forward-propagating baryon correlator C(c3) = A * exp(-m * 0.5 * c3) on [t_min, t_max]."""
    ts = np.arange(t_min, t_max + 1, dtype=np.float64) * 0.5
    ys = np.maximum(corr[t_min : t_max + 1], 1.0e-30)
    log_y = np.log(ys)
    # Weighted linear least squares in log-space (exact for relative-error exponential fit)
    slope, intercept = np.polyfit(ts, log_y, 1)
    m_opt = max(float(-slope), 0.05)
    # Refine amplitude via direct relative-error minimization around m_opt
    basis = np.exp(-m_opt * ts)
    a_opt = float(np.dot(ys, basis) / max(np.dot(basis, basis), 1.0e-30))
    return float(m_opt), float(a_opt)


def _fit_jk(carr: np.ndarray, fit_fn: Any, t_lo: int, t_hi: int) -> Tuple[float, float, float]:
    n_c = carr.shape[0]
    m_f, a_f = fit_fn(np.mean(carr, axis=0), t_lo, t_hi)
    jk_ms = [fit_fn(np.mean(np.delete(carr, k, axis=0), axis=0), t_lo, t_hi)[0] for k in range(n_c)]
    jk_arr = np.array(jk_ms, dtype=np.float64)
    se = float(math.sqrt(float(n_c - 1) / float(n_c) * np.sum((jk_arr - np.mean(jk_arr)) ** 2)))
    return m_f, a_f, se


# =============================================================================
# 6. SELF-TESTS (CPU 4^4 & GPU 8^4 KERNELS + SO(6) + GAUGE INVARIANCE)
# =============================================================================
def run_startup_self_tests(base: Dict[str, Any], lat: Dict[str, Any], device: torch.device) -> Dict[str, float]:
    """Verify SU(4)->SO(6) map, all CUDA kernels, g5 / g5 R5 Hermiticity, and exact local SU(4) gauge invariance."""
    t6 = _build_t6_basis(device)
    gdir = _build_gamma_and_chimera_ops(base, device)

    u1 = _random_su4_links(lat["n_links"], 16101, device)
    u2 = _random_su4_links(lat["n_links"], 16102, device)
    unit4_err = float(torch.max(torch.abs(u1.mH @ u1 - lat["eye4"].unsqueeze(0))).item())
    det4_err = float(torch.max(torch.abs(torch.linalg.det(u1) - 1.0)).item())

    r1, imag6_err = _su4_to_so6_links(u1, t6)
    r2, _ = _su4_to_so6_links(u2, t6)
    r12, _ = _su4_to_so6_links(_bmm4_cuda(u1, u2), t6)
    ortho6_err = float(torch.max(torch.abs(r1.transpose(-1, -2) @ r1 - lat["eye6"].unsqueeze(0))).item())
    det6_err = float(torch.max(torch.abs(torch.linalg.det(r1) - 1.0)).item())
    hom6_err = float(torch.max(torch.abs(r12 - (r1 @ r2))).item())

    # Exact Casimir ratio check via Lie-algebra pushforward
    rng = np.random.default_rng(16103)
    h_raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    x4 = 0.5 * (h_raw + h_raw.conj().T)
    x4 -= np.trace(x4) / 4.0 * np.eye(4)
    x4_t = torch.tensor(x4, dtype=torch.complex128, device=device)
    dT_x = torch.einsum("ij,bjk->bik", x4_t, t6) + torch.einsum("bij,kj->bik", t6, x4_t)
    x6_t = 0.5 * torch.einsum("aij,bij->ab", t6.conj(), dT_x)
    # Dynkin index T(6)/T(4) = 2 => C_2(6)/C_2(4) = (T(6)/6)/(T(4)/4) = 4/3
    t_ratio = float(torch.real(torch.trace(x6_t @ x6_t) / torch.trace(x4_t @ x4_t)).item())
    casimir_ratio = t_ratio * (4.0 / 6.0)
    casimir_err = abs(casimir_ratio - 4.0 / 3.0)

    dw4_err, dw6_err, staple_err, expm_err = 0.0, 0.0, 0.0, 0.0
    if device.type == "cuda":
        v_f = _staple_subset(u1, lat, lat["color_batches_i32"][0])
        v_r = _staple_subset_ref(u1, lat, lat["color_batches"][0])
        staple_err = float(torch.max(torch.abs(v_f - v_r)).item())
        ah = 0.06 * (u1 - u1.mH)
        ah = ah - (torch.diagonal(ah, dim1=-2, dim2=-1).sum(dim=-1) / 4.0)[:, None, None] * lat["eye4"]
        expm_err = float(torch.max(torch.abs(_exp_ah_cuda(ah) - torch.linalg.matrix_exp(ah))).item())

        psi4 = torch.tensor(
            rng.normal(size=(lat["n_v"], 4, 4, 4)) + 1j * rng.normal(size=(lat["n_v"], 4, 4, 4)),
            dtype=torch.complex128,
            device=device,
        )
        psi6 = torch.tensor(
            rng.normal(size=(lat["n_v"], 4, 6, 4)) + 1j * rng.normal(size=(lat["n_v"], 4, 6, 4)),
            dtype=torch.complex128,
            device=device,
        )
        for df in (False, True):
            dw4_err = max(dw4_err, float(torch.max(torch.abs(_apply_dw4(psi4, u1, lat, gdir, 0.1, dag=df) - _apply_dw4_ref(psi4, u1, lat, gdir, 0.1, dag=df))).item()))
            dw6_err = max(dw6_err, float(torch.max(torch.abs(_apply_dw6(psi6, r1, lat, gdir, 0.1, dag=df) - _apply_dw6_ref(psi6, r1, lat, gdir, 0.1, dag=df))).item()))

    # Exact g5-Hermiticity (D_W4, D_W6) & g5 R5-Hermiticity (5D Shamir L_s = 4)
    a4 = torch.tensor(rng.normal(size=(lat["n_v"], 4, 4, 2)) + 1j * rng.normal(size=(lat["n_v"], 4, 4, 2)), dtype=torch.complex128, device=device)
    b4 = torch.tensor(rng.normal(size=(lat["n_v"], 4, 4, 2)) + 1j * rng.normal(size=(lat["n_v"], 4, 4, 2)), dtype=torch.complex128, device=device)
    g5_4_err = float(
        (torch.abs(torch.sum(b4.conj() * _apply_dw4(a4, u1, lat, gdir, 0.15, dag=False)) - torch.sum(_apply_dw4(b4, u1, lat, gdir, 0.15, dag=True).conj() * a4))
         / (torch.linalg.norm(a4) * torch.linalg.norm(b4))).item()
    )
    a6 = torch.tensor(rng.normal(size=(lat["n_v"], 4, 6, 2)) + 1j * rng.normal(size=(lat["n_v"], 4, 6, 2)), dtype=torch.complex128, device=device)
    b6 = torch.tensor(rng.normal(size=(lat["n_v"], 4, 6, 2)) + 1j * rng.normal(size=(lat["n_v"], 4, 6, 2)), dtype=torch.complex128, device=device)
    g5_6_err = float(
        (torch.abs(torch.sum(b6.conj() * _apply_dw6(a6, r1, lat, gdir, 0.15, dag=False)) - torch.sum(_apply_dw6(b6, r1, lat, gdir, 0.15, dag=True).conj() * a6))
         / (torch.linalg.norm(a6) * torch.linalg.norm(b6))).item()
    )
    a5 = torch.tensor(rng.normal(size=(lat["n_v"], 4, 4, 4, 2)) + 1j * rng.normal(size=(lat["n_v"], 4, 4, 4, 2)), dtype=torch.complex128, device=device)
    b5 = torch.tensor(rng.normal(size=(lat["n_v"], 4, 4, 4, 2)) + 1j * rng.normal(size=(lat["n_v"], 4, 4, 4, 2)), dtype=torch.complex128, device=device)
    g5r5_err = float(
        (torch.abs(torch.sum(b5.conj() * _apply_shamir_5d(a5, u1, 4, lat, gdir, 1.6, 0.08, dag=False)) - torch.sum(_apply_shamir_5d(b5, u1, 4, lat, gdir, 1.6, 0.08, dag=True).conj() * a5))
         / (torch.linalg.norm(a5) * torch.linalg.norm(b5))).item()
    )

    # Exact local SU(4) gauge invariance of mesons + ALL 3 chimera-baryon correlators
    # Use smooth near-identity gauge field so CG converges in ~25 iters on 4^4/8^4
    u_sm = _reunitarize_su4(lat["eye4"].unsqueeze(0) + 0.12 * (u1 - lat["eye4"].unsqueeze(0)))
    r_sm, _ = _su4_to_so6_links(u_sm, t6)
    g_site = _random_su4_links(lat["n_v"], 16109, device)
    u_gt = torch.empty_like(u_sm)
    for j in range(12):
        xf = lat["fwd_nb"][j]
        u_gt[j::12] = _bmm4_cuda(_bmm4_cuda(g_site, u_sm[j::12]), g_site[xf], adj_b=True)
    r_gt, _ = _su4_to_so6_links(u_gt, t6)

    s4_a, _, _ = _solve_wilson_prop_cg(u_sm, 4, lat, gdir, 0.40, tol=1.0e-12)
    s6_a, _, _ = _solve_wilson_prop_cg(r_sm, 6, lat, gdir, 0.40, tol=1.0e-12)
    s4_b, _, _ = _solve_wilson_prop_cg(u_gt, 4, lat, gdir, 0.40, tol=1.0e-12)
    s6_b, _, _ = _solve_wilson_prop_cg(r_gt, 6, lat, gdir, 0.40, tol=1.0e-12)

    m4_a, m4_b = _contract_mesons(s4_a, lat, gdir), _contract_mesons(s4_b, lat, gdir)
    m6_a, m6_b = _contract_mesons(s6_a, lat, gdir), _contract_mesons(s6_b, lat, gdir)
    ch_a = _contract_chimera_baryons(s4_a, s6_a, t6, lat, gdir)
    ch_b = _contract_chimera_baryons(s4_b, s6_b, t6, lat, gdir)

    meson_gi_err = max(
        float(np.max(np.abs(m4_a[k] - m4_b[k])) / max(float(np.max(np.abs(m4_a[k]))), 1.0e-15))
        for k in ("P", "V", "A")
    )
    meson6_gi_err = max(
        float(np.max(np.abs(m6_a[k] - m6_b[k])) / max(float(np.max(np.abs(m6_a[k]))), 1.0e-15))
        for k in ("P", "V", "A")
    )
    chimera_gi_err = max(
        float(np.max(np.abs(ch_a[k] - ch_b[k])) / max(float(np.max(np.abs(ch_a[k]))), 1.0e-15))
        for k in ("B5_pos", "B10_12_pos", "B10_32_pos")
    )
    # Verify strictly positive chimera correlators on smooth gauge field (confirms spin-trace signs)
    for k in ("B5_pos", "B10_12_pos", "B10_32_pos"):
        assert float(np.min(ch_a[k][: lat["L"] // 2 + 1])) > 0.0, f"Non-positive chimera {k}: {ch_a[k]}"

    # Verify 5D Shamir DWF chiral localization (m_res decays strictly from L_s=4 to L_s=8 on smooth field)
    q4_ls4, qm_ls4, _, _ = _solve_shamir_5d_prop_cg(u_sm, 4, lat, gdir, 1.60, 0.08, 4, tol=1.0e-10)
    q4_ls8, qm_ls8, _, _ = _solve_shamir_5d_prop_cg(u_sm, 4, lat, gdir, 1.60, 0.08, 8, tol=1.0e-10)
    pp4_s, jp4_s = _contract_shamir_mres(q4_ls4, qm_ls4, lat)
    pp8_s, jp8_s = _contract_shamir_mres(q4_ls8, qm_ls8, lat)
    mres_ls4 = float(np.mean(jp4_s[1 : lat["L"]] / np.maximum(pp4_s[1 : lat["L"]], 1.0e-30)))
    mres_ls8 = float(np.mean(jp8_s[1 : lat["L"]] / np.maximum(pp8_s[1 : lat["L"]], 1.0e-30)))
    assert mres_ls8 < 0.35 * mres_ls4, f"Shamir m_res failed exponential decay: Ls4={mres_ls4}, Ls8={mres_ls8}"

    out = {
        "unit4_err": unit4_err,
        "det4_err": det4_err,
        "imag6_err": imag6_err,
        "ortho6_err": ortho6_err,
        "det6_err": det6_err,
        "hom6_err": hom6_err,
        "casimir_ratio": casimir_ratio,
        "casimir_err": casimir_err,
        "staple_err": staple_err,
        "expm_err": expm_err,
        "dw4_err": dw4_err,
        "dw6_err": dw6_err,
        "g5_4_err": g5_4_err,
        "g5_6_err": g5_6_err,
        "g5r5_err": g5r5_err,
        "meson4_gi_err": meson_gi_err,
        "meson6_gi_err": meson6_gi_err,
        "chimera_gi_err": chimera_gi_err,
        "shamir_selftest_mres_ls4": mres_ls4,
        "shamir_selftest_mres_ls8": mres_ls8,
    }
    for k, v in out.items():
        if k not in ("casimir_ratio", "shamir_selftest_mres_ls4", "shamir_selftest_mres_ls8"):
            assert v < 1.0e-10, f"Self-test failed for {k}={v}"
    print(
        f"[F-13a-2] Self-test PASS (L={lat['L']}^4, SO6_ortho={ortho6_err:.2e}, hom={hom6_err:.2e}, "
        f"dw4={dw4_err:.2e}, dw6={dw6_err:.2e}, g5r5={g5r5_err:.2e}, chimera_gi={chimera_gi_err:.2e}, "
        f"mres_Ls4={mres_ls4:.4f}->{mres_ls8:.4f})",
        flush=True,
    )
    return out


# =============================================================================
# 7. BLOCK A: MULTI-VOLUME CONFINING SU(4)_c ENSEMBLES & SO(6) CASIMIR SCALING
# =============================================================================
def _log_prog(msg: str) -> None:
    print(msg, flush=True)
    try:
        with open("/tmp/f13a2_progress.log", "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")
    except OSError:
        pass


def run_block_a_ensembles(
    lats: Dict[int, Dict[str, Any]], T6: torch.Tensor, device: torch.device
) -> Tuple[Dict[str, Any], Dict[int, List[torch.Tensor]], Dict[int, List[torch.Tensor]]]:
    t0 = time.perf_counter()
    beta = float(BENCHMARKS["BETA_CONFINING_BU"])
    gen = torch.Generator(device=device).manual_seed(16110)

    n_cfgs_by_l = {8: 6, 12: 6, 16: 6}
    n_sweeps_by_l = {8: 36, 12: 38, 16: 34}
    saved_t06: Dict[int, List[torch.Tensor]] = {8: [], 12: [], 16: []}
    saved_t12: Dict[int, List[torch.Tensor]] = {8: [], 12: [], 16: []}
    by_vol: Dict[str, Any] = {}

    for l_sz in (8, 12, 16):
        lat = lats[l_sz]
        n_cfg = n_cfgs_by_l[l_sz]
        n_sw = n_sweeps_by_l[l_sz]
        pts, prs, p4_abs, p6_abs = [], [], [], []
        sig4_list, sig6_list, imag_max = [], [], 0.0

        for idx in range(n_cfg):
            u = _random_su4_links(lat["n_links"], 161500 + 100 * l_sz + idx, device)
            for _ in range(n_sw):
                _cm_sweep_cuda(u, lat, beta, gen, do_or=False)
                _cm_sweep_cuda(u, lat, beta, gen, do_or=True)
            pt, pr, _ = _meas_plaquettes_and_action(u, lat, beta)
            u6_raw, im_e = _su4_to_so6_links(u, T6)
            imag_max = max(imag_max, im_e)
            pa4, pa6 = _measure_polyakov_abs(u, u6_raw, lat)
            pts.append(pt)
            prs.append(pr)
            p4_abs.append(pa4)
            p6_abs.append(pa6)
            del u6_raw

            # RK3 Wilson flow to t = 0.06 (matching F-07 Block D) and t = 0.12 (for 5D Shamir DWF)
            uf06, _ = _wilson_flow_rk3(u, lat, 3, 0.020)
            u6_06, im_06 = _su4_to_so6_links(uf06, T6)
            imag_max = max(imag_max, im_06)
            w4, w6 = _measure_w90_rep_grid(uf06, u6_06, lat, ((1, 1), (1, 2), (2, 2)))
            c4 = -math.log(max((w4[(2, 2)] * w4[(1, 1)]) / max(w4[(1, 2)] ** 2, 1.0e-12), 1.0e-12))
            c6 = -math.log(max((w6[(2, 2)] * w6[(1, 1)]) / max(w6[(1, 2)] ** 2, 1.0e-12), 1.0e-12))
            sig4_list.append(c4)
            sig6_list.append(c6)
            if l_sz in (12, 16):
                saved_t06[l_sz].append(uf06.detach().cpu())
            del u6_06

            if l_sz in (8, 12) and idx < 4:
                uf12, _ = _wilson_flow_rk3(uf06, lat, 3, 0.020)
                saved_t12[l_sz].append(uf12.detach().cpu())
                del uf12
            del u, uf06
            torch.cuda.empty_cache()

        sig4_m = float(np.mean(sig4_list))
        sig4_se = float(np.std(sig4_list, ddof=1) / math.sqrt(n_cfg))
        sig6_m = float(np.mean(sig6_list))
        sig6_se = float(np.std(sig6_list, ddof=1) / math.sqrt(n_cfg))
        by_vol[str(l_sz)] = {
            "n_cfgs": n_cfg,
            "beta": beta,
            "pt_mean": float(np.mean(pts)),
            "pr_mean": float(np.mean(prs)),
            "poly4_abs_mean": float(np.mean(p4_abs)),
            "poly6_abs_mean": float(np.mean(p6_abs)),
            "sigma4_creutz90_22": sig4_m,
            "sigma4_se": sig4_se,
            "sigma6_creutz90_22": sig6_m,
            "sigma6_se": sig6_se,
            "sigma6_over_sigma4": sig6_m / max(sig4_m, 1.0e-12),
            "so6_max_imag_err": imag_max,
        }
        _log_prog(
            f"  [Block A] L={l_sz}^4 complete (pt={np.mean(pts):.4f}, |P4|={np.mean(p4_abs):.4f}, "
            f"sig4={sig4_m:.4f}, sig6={sig6_m:.4f}, sig6/sig4={sig6_m/sig4_m:.4f}, {time.perf_counter()-t0:.1f}s)"
        )

    fv_drift_sig4 = abs(by_vol["16"]["sigma4_creutz90_22"] - by_vol["12"]["sigma4_creutz90_22"]) / by_vol["16"]["sigma4_creutz90_22"]
    return {
        "beta": beta,
        "by_volume": by_vol,
        "sigma4_fv_drift_12_vs_16": fv_drift_sig4,
        "elapsed_a_sec": round(time.perf_counter() - t0, 2),
    }, saved_t06, saved_t12


# =============================================================================
# 8. BLOCKS B & C: 12^4 & 16^4 FUNDAMENTAL (4), SEXTET (6) MESONS & CHIMERA BARYONS
# =============================================================================
def run_blocks_bc_wilson_mesons_and_chimeras(
    base: Dict[str, Any],
    lats: Dict[int, Dict[str, Any]],
    saved_t06: Dict[int, List[torch.Tensor]],
    block_a: Dict[str, Any],
    T6: torch.Tensor,
    device: torch.device,
    cache_dir: Path | None = None,
    only_vol_tags: Tuple[Tuple[int, str], ...] | None = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, np.ndarray]]:
    t0 = time.perf_counter()
    gdir = _build_gamma_and_chimera_ops(base, device)

    # 3 matched bare-mass pairs (m0_4, m0_6): includes m0_4 = -0.12 & +0.04 for direct F-07 check
    # and spans a clean well-conditioned chiral-extrapolation window for both fundamental 4 and sextet 6.
    mass_pairs = ((-0.22, -0.24), (-0.12, -0.12), (0.04, 0.04))

    mesons_by_vol: Dict[str, Any] = {}
    chimeras_by_vol: Dict[str, Any] = {}
    corr_arrays: Dict[str, np.ndarray] = {}

    for l_sz in (12, 16):
        if only_vol_tags is not None and not any(v == l_sz for v, _ in only_vol_tags):
            continue
        lat = lats[l_sz]
        cfgs = saved_t06[l_sz]
        t_lo = 2 if l_sz == 12 else 3
        t_hi_m = l_sz - t_lo
        t_hi_b = l_sz // 2

        res_m4, res_m6, res_ch = {}, {}, {}

        for p_idx, (m0_4, m0_6) in enumerate(mass_pairs):
            tag = f"p{p_idx}"
            if only_vol_tags is not None and (l_sz, tag) not in only_vol_tags:
                continue
            c_path = (cache_dir / f"bc_L{l_sz}_{tag}.pt") if cache_dir is not None else None
            if c_path is not None and c_path.is_file():
                cached = torch.load(c_path, map_location="cpu", weights_only=False)
                m4_c, m6_c, ch_c = cached["m4_c"], cached["m6_c"], cached["ch_c"]
                it4, res4, it6, res6 = cached["it4"], cached["res4"], cached["it6"], cached["res6"]
                _log_prog(f"  [Blocks B+C] L={l_sz}^4 pair={tag} loaded from cache ({c_path.name})")
            else:
                m4_c = {k: [] for k in ("P", "V", "A", "AP")}
                m6_c = {k: [] for k in ("P", "V", "A", "AP")}
                ch_c = {k: [] for k in ("B5_pos", "B5_neg", "B5_unproj", "B10_12_pos", "B10_32_pos")}
                it4, res4, it6, res6 = [], [], [], []

                for u4_cpu in cfgs:
                    u4 = u4_cpu.to(device)
                    u6, _ = _su4_to_so6_links(u4, T6)
                    s4, n4, r4 = _solve_wilson_prop_cg(u4, 4, lat, gdir, m0_4, tol=1.0e-10)
                    s6, n6, r6 = _solve_wilson_prop_cg(u6, 6, lat, gdir, m0_6, tol=1.0e-10)
                    it4.append(n4)
                    res4.append(r4)
                    it6.append(n6)
                    res6.append(r6)

                    mc4 = _contract_mesons(s4, lat, gdir)
                    mc6 = _contract_mesons(s6, lat, gdir)
                    cc = _contract_chimera_baryons(s4, s6, T6, lat, gdir)
                    for k in m4_c:
                        m4_c[k].append(mc4[k])
                        m6_c[k].append(mc6[k])
                    for k in ch_c:
                        ch_c[k].append(cc[k])
                    del u4, u6, s4, s6
                    torch.cuda.empty_cache()

                if c_path is not None:
                    c_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {"m4_c": m4_c, "m6_c": m6_c, "ch_c": ch_c, "it4": it4, "res4": res4, "it6": it6, "res6": res6},
                        c_path,
                    )
                _log_prog(
                    f"  [Blocks B+C] L={l_sz}^4 pair={tag} (m0_4={m0_4:+.2f}, m0_6={m0_6:+.2f}) "
                    f"BiCG4={np.mean(it4):.1f} BiCG6={np.mean(it6):.1f} ({time.perf_counter()-t0:.1f}s)"
                )
            if only_vol_tags is not None:
                continue

            def _analyze_meson(mc: Dict[str, List[np.ndarray]], m0_v: float, it_l: List[int], r_l: List[float], rep_lbl: str) -> Dict[str, Any]:
                cp = np.stack(mc["P"], axis=0)
                cv = np.stack(mc["V"], axis=0)
                ca = np.stack(mc["A"], axis=0)
                cap = np.stack(mc["AP"], axis=0)
                corr_arrays[f"corr_{rep_lbl}_P_L{l_sz}_{tag}"] = cp
                corr_arrays[f"corr_{rep_lbl}_V_L{l_sz}_{tag}"] = cv
                corr_arrays[f"corr_{rep_lbl}_A_L{l_sz}_{tag}"] = ca
                mP, aP, mP_se = _fit_jk(cp, _fit_cosh_mass, t_lo, t_hi_m)
                mV, _, mV_se = _fit_jk(cv, _fit_cosh_mass, t_lo, t_hi_m)
                mA, _, mA_se = _fit_jk(ca, _fit_cosh_mass, t_lo, t_hi_m)
                cp_m = np.mean(cp, axis=0)
                cap_m = np.mean(cap, axis=0)
                dt_ap = (cap_m[t_lo + 1] - cap_m[t_lo - 1]) / 1.0
                m_pcac = abs(dt_ap) / max(2.0 * cp_m[t_lo], 1.0e-30)
                # Site-normalized f_ps matching F-07 verbatim; F_PDG_site = sqrt(2)*f_ps_site;
                # Note v_cell = 0.5 cancels identically in f_6/f_4 and Z_B/(F_4)^3!
                gp_site = math.sqrt(max(2.0 * mP * aP, 1.0e-30))
                f_ps_site = (2.0 * m_pcac * gp_site) / max(mP * mP, 1.0e-12)
                return {
                    "m0": m0_v,
                    "m_P": mP,
                    "m_P_se": mP_se,
                    "m_V": mV,
                    "m_V_se": mV_se,
                    "m_A": mA,
                    "m_A_se": mA_se,
                    "m_pcac": m_pcac,
                    "f_ps_site": f_ps_site,
                    "F_pdg_site": math.sqrt(2.0) * f_ps_site,
                    "m_A_over_m_V": mA / mV,
                    "ordering_ok": bool(0.0 < mP < mV < mA),
                    "mean_cg_iters": float(np.mean(it_l)),
                    "max_cg_res": float(np.max(r_l)),
                }

            rm4 = _analyze_meson(m4_c, m0_4, it4, res4, "rep4")
            rm6 = _analyze_meson(m6_c, m0_6, it6, res6, "rep6")
            res_m4[tag] = rm4
            res_m6[tag] = rm6

            b5p = np.stack(ch_c["B5_pos"], axis=0)
            b5m = np.stack(ch_c["B5_neg"], axis=0)
            b5u = np.stack(ch_c["B5_unproj"], axis=0)
            b10_12 = np.stack(ch_c["B10_12_pos"], axis=0)
            b10_32 = np.stack(ch_c["B10_32_pos"], axis=0)
            corr_arrays[f"corr_B5pos_L{l_sz}_{tag}"] = b5p
            corr_arrays[f"corr_B10_12_L{l_sz}_{tag}"] = b10_12
            corr_arrays[f"corr_B10_32_L{l_sz}_{tag}"] = b10_32

            m5f, a5f, m5f_se = _fit_jk(b5p, _fit_exp_mass, t_lo, t_hi_b)
            m10_12, _, m10_12_se = _fit_jk(b10_12, _fit_exp_mass, t_lo, t_hi_b)
            m10_32, _, m10_32_se = _fit_jk(b10_32, _fit_exp_mass, t_lo, t_hi_b)
            # Negative parity 5_F(1/2^-) on forward window [t_lo, min(t_lo+2, t_hi_b)]
            m5_neg, _, _ = _fit_jk(b5m, _fit_exp_mass, t_lo, min(t_lo + 2, t_hi_b))
            # NG-IV.213a foil: un-projected parity-mixed cosh fit on [t_lo, t_hi_m]
            m5_unproj, _, _ = _fit_jk(b5u, _fit_cosh_mass, t_lo, t_hi_m)

            # Local bare overlap Z_B^{lat,site} = sqrt(A_5F) (v_cell=0.5 cancels in Z_B / F_4^3!)
            # Note: C_5F(t) = (1/2) Tr[P_+ G_5F] -> |Z_B|^2 exp(-M_5F t); with F_4 = sqrt(2) f_4:
            z_b_site = math.sqrt(max(a5f, 1.0e-30))
            f4_pdg_site = rm4["F_pdg_site"]
            z_b_over_f4_3_bare = z_b_site / max(f4_pdg_site**3, 1.0e-18)

            res_ch[tag] = {
                "m0_4": m0_4,
                "m0_6": m0_6,
                "m_P4": rm4["m_P"],
                "m_P6": rm6["m_P"],
                "m_V4": rm4["m_V"],
                "M_5F": m5f,
                "M_5F_se": m5f_se,
                "M_10F": m10_12,
                "M_10F_se": m10_12_se,
                "M_32F": m10_32,
                "M_32F_se": m10_32_se,
                "M_5F_neg_parity": m5_neg,
                "M_5F_unproj_foil": m5_unproj,
                "unproj_shift_pct": 100.0 * abs(m5_unproj - m5f) / max(m5f, 1.0e-12),
                "M_5F_over_mV4": m5f / rm4["m_V"],
                "M_10F_over_mV4": m10_12 / rm4["m_V"],
                "M_32F_over_mV4": m10_32 / rm4["m_V"],
                "M_10F_over_M_5F": m10_12 / m5f,
                "M_32F_over_M_10F": m10_32 / m10_12,
                "z_b_site_bare": z_b_site,
                "z_b_over_F4_3_bare": z_b_over_f4_3_bare,
            }

        if only_vol_tags is not None:
            continue
        # Linear chiral extrapolations vs m_P^2 -> 0
        tags = ("p0", "p1", "p2")
        mp4_sq = np.array([res_m4[t]["m_P"] ** 2 for t in tags], dtype=np.float64)
        mp6_sq = np.array([res_m6[t]["m_P"] ** 2 for t in tags], dtype=np.float64)
        m_avg_sq = 0.5 * (mp4_sq + mp6_sq)

        def _chiral_lin(xs: np.ndarray, ys: np.ndarray) -> float:
            return float(np.polyfit(xs, ys, 1)[1])

        mv4_ch = _chiral_lin(mp4_sq, np.array([res_m4[t]["m_V"] for t in tags]))
        ma4_ch = _chiral_lin(mp4_sq, np.array([res_m4[t]["m_A"] for t in tags]))
        rav4_ch = _chiral_lin(mp4_sq, np.array([res_m4[t]["m_A_over_m_V"] for t in tags]))
        f4_ch = max(_chiral_lin(mp4_sq, np.array([res_m4[t]["f_ps_site"] for t in tags])), 0.01)

        mv6_ch = _chiral_lin(mp6_sq, np.array([res_m6[t]["m_V"] for t in tags]))
        ma6_ch = _chiral_lin(mp6_sq, np.array([res_m6[t]["m_A"] for t in tags]))
        rav6_ch = _chiral_lin(mp6_sq, np.array([res_m6[t]["m_A_over_m_V"] for t in tags]))
        f6_ch = max(_chiral_lin(mp6_sq, np.array([res_m6[t]["f_ps_site"] for t in tags])), 0.01)

        # Chimera chiral extrapolations vs average m_P^2 -> 0
        m5_ch = _chiral_lin(m_avg_sq, np.array([res_ch[t]["M_5F"] for t in tags]))
        m10_ch = _chiral_lin(m_avg_sq, np.array([res_ch[t]["M_10F"] for t in tags]))
        m32_ch = _chiral_lin(m_avg_sq, np.array([res_ch[t]["M_32F"] for t in tags]))
        r5_mv_ch = _chiral_lin(m_avg_sq, np.array([res_ch[t]["M_5F_over_mV4"] for t in tags]))
        r10_mv_ch = _chiral_lin(m_avg_sq, np.array([res_ch[t]["M_10F_over_mV4"] for t in tags]))
        r32_mv_ch = _chiral_lin(m_avg_sq, np.array([res_ch[t]["M_32F_over_mV4"] for t in tags]))
        zb_f4_ch = _chiral_lin(m_avg_sq, np.array([res_ch[t]["z_b_over_F4_3_bare"] for t in tags]))

        # Wilson additive mass shift m_crit (where m_pcac -> 0 vs m0)
        m0_4_arr = np.array([res_m4[t]["m0"] for t in tags], dtype=np.float64)
        mpcac_4_arr = np.array([res_m4[t]["m_pcac"] for t in tags], dtype=np.float64)
        sl4, ic4 = np.polyfit(m0_4_arr, mpcac_4_arr, 1)
        m_crit_4 = float(-ic4 / sl4)

        sig4_l = block_a["by_volume"][str(l_sz)]["sigma4_creutz90_22"]
        mesons_by_vol[str(l_sz)] = {
            "rep4_by_pair": res_m4,
            "rep6_by_pair": res_m6,
            "m_V4_chiral": mv4_ch,
            "m_A4_chiral": ma4_ch,
            "f_PS4_chiral_site": f4_ch,
            "R_AV4_chiral": rav4_ch,
            "m_V6_chiral": mv6_ch,
            "m_A6_chiral": ma6_ch,
            "f_PS6_chiral_site": f6_ch,
            "R_AV6_chiral": rav6_ch,
            "M_V6_over_M_V4_chiral": mv6_ch / mv4_ch,
            "f6_over_f4_chiral": f6_ch / f4_ch,
            "m_V4_over_f_PS4_site": mv4_ch / f4_ch,
            "sqrt_sigma4_over_f_PS4_site": math.sqrt(sig4_l) / f4_ch,
            "m_crit_wilson_4": m_crit_4,
        }
        chimeras_by_vol[str(l_sz)] = {
            "by_pair": res_ch,
            "M_5F_chiral": m5_ch,
            "M_10F_chiral": m10_ch,
            "M_32F_chiral": m32_ch,
            "M_5F_over_mV4_chiral": r5_mv_ch,
            "M_10F_over_mV4_chiral": r10_mv_ch,
            "M_32F_over_mV4_chiral": r32_mv_ch,
            "M_5F_over_mV4_sep": m5_ch / mv4_ch,
            "M_10F_over_mV4_sep": m10_ch / mv4_ch,
            "M_32F_over_mV4_sep": m32_ch / mv4_ch,
            "M_10F_over_M_5F_chiral": m10_ch / m5_ch,
            "M_32F_over_M_10F_chiral": m32_ch / m10_ch,
            "z_b_over_F4_3_bare_chiral": zb_f4_ch,
        }

    if only_vol_tags is not None:
        return {}, {}, {}
    # Finite-volume drifts (12^4 -> 16^4)
    c12, c16 = chimeras_by_vol["12"], chimeras_by_vol["16"]
    m12, m16 = mesons_by_vol["12"], mesons_by_vol["16"]
    fv_drift_mv64 = abs(m16["M_V6_over_M_V4_chiral"] - m12["M_V6_over_M_V4_chiral"]) / m16["M_V6_over_M_V4_chiral"]
    fv_drift_m5mv = abs(c16["M_5F_over_mV4_chiral"] - c12["M_5F_over_mV4_chiral"]) / c16["M_5F_over_mV4_chiral"]

    block_b = {
        "by_volume": mesons_by_vol,
        "fv_drift_mv6_over_mv4": fv_drift_mv64,
        "elapsed_bc_sec": round(time.perf_counter() - t0, 2),
    }
    block_c = {
        "by_volume": chimeras_by_vol,
        "fv_drift_m5f_over_mv4": fv_drift_m5mv,
    }
    return block_b, block_c, corr_arrays


# =============================================================================
# 9. BLOCK D: 5D SHAMIR DWF (L_s = 4, 8, 12) CHIRAL RESTORATION & CHIMERA CHECK
# =============================================================================
def run_block_d_shamir_dwf(
    base: Dict[str, Any],
    lats: Dict[int, Dict[str, Any]],
    saved_t12: Dict[int, List[torch.Tensor]],
    T6: torch.Tensor,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    t0 = time.perf_counter()
    gdir = _build_gamma_and_chimera_ops(base, device)
    m5 = float(BENCHMARKS["M5_SHAMIR_2D4STAR"])
    m_f = 0.20

    dwf_res: Dict[str, Any] = {"M5": m5, "m_f": m_f, "n_cfgs_dwf": 2, "mres_by_vol": {}}
    arr_d: Dict[str, np.ndarray] = {}

    for l_sz in (8, 12):
        lat = lats[l_sz]
        cfgs = saved_t12[l_sz][:2]  # 2 independent t=0.12 flowed configs
        t_lo = 2
        t_hi_m = l_sz - t_lo
        t_hi_b = l_sz // 2
        by_ls: Dict[str, Any] = {}

        for ls in (4, 8, 12):
            mres_vals = []
            m4_c = {k: [] for k in ("P", "V", "A", "AP")}
            it_l, res_l = [], []
            for u4_cpu in cfgs:
                u4 = u4_cpu.to(device)
                q4, q_mid, nit, rval = _solve_shamir_5d_prop_cg(u4, 4, lat, gdir, m5, m_f, ls, tol=1.0e-8)
                it_l.append(nit)
                res_l.append(rval)
                pp_t, jp_t = _contract_shamir_mres(q4, q_mid, lat)
                # Plateau average on interior slices [2 .. L-2]
                sl = slice(2, l_sz - 1)
                mres_vals.append(float(np.mean(jp_t[sl] / np.maximum(pp_t[sl], 1.0e-30))))
                mc = _contract_mesons(q4, lat, gdir)
                for k in m4_c:
                    m4_c[k].append(mc[k])
                del u4, q4, q_mid
                torch.cuda.empty_cache()

            cp = np.stack(m4_c["P"], axis=0)
            cv = np.stack(m4_c["V"], axis=0)
            ca = np.stack(m4_c["A"], axis=0)
            mP, _, _ = _fit_jk(cp, _fit_cosh_mass, t_lo, t_hi_m)
            mV, _, _ = _fit_jk(cv, _fit_cosh_mass, t_lo, t_hi_m)
            mA, _, _ = _fit_jk(ca, _fit_cosh_mass, t_lo, t_hi_m)
            mres_m = float(np.mean(mres_vals))
            mres_se = float(np.std(mres_vals, ddof=1) / math.sqrt(len(mres_vals)))
            by_ls[str(ls)] = {
                "L_s": ls,
                "m_res": mres_m,
                "m_res_se": mres_se,
                "m_P4": mP,
                "m_V4": mV,
                "m_A4": mA,
                "R_AV4": mA / mV,
                "mean_cg_iters": float(np.mean(it_l)),
                "max_cg_res": float(np.max(res_l)),
            }
            _log_prog(
                f"  [Block D Shamir] L={l_sz}^4 L_s={ls:2d} m_res={mres_m:.6f} "
                f"mP={mP:.4f} mV={mV:.4f} R_AV={mA/mV:.4f} CG={np.mean(it_l):.1f} ({time.perf_counter()-t0:.1f}s)"
            )

        dwf_res["mres_by_vol"][str(l_sz)] = by_ls

    # Shamir L_s = 8 sextet + chimera-baryon cross-check on 12^4 (2 configs, m_f = 0.20)
    lat12 = lats[12]
    cfgs12 = saved_t12[12][:2]
    ls_ch = 8
    m4_c = {k: [] for k in ("P", "V", "A", "AP")}
    m6_c = {k: [] for k in ("P", "V", "A", "AP")}
    ch_c = {k: [] for k in ("B5_pos", "B10_12_pos", "B10_32_pos")}
    mres6_vals = []
    for u4_cpu in cfgs12:
        u4 = u4_cpu.to(device)
        u6, _ = _su4_to_so6_links(u4, T6)
        q4, _, _, _ = _solve_shamir_5d_prop_cg(u4, 4, lat12, gdir, m5, m_f, ls_ch, tol=1.0e-9)
        q6, q6_mid, _, _ = _solve_shamir_5d_prop_cg(u6, 6, lat12, gdir, m5, m_f, ls_ch, tol=1.0e-9)
        pp6, jp6 = _contract_shamir_mres(q6, q6_mid, lat12)
        mres6_vals.append(float(np.mean(jp6[2:11] / np.maximum(pp6[2:11], 1.0e-30))))
        mc4 = _contract_mesons(q4, lat12, gdir)
        mc6 = _contract_mesons(q6, lat12, gdir)
        cc = _contract_chimera_baryons(q4, q6, T6, lat12, gdir)
        for k in m4_c:
            m4_c[k].append(mc4[k])
            m6_c[k].append(mc6[k])
        for k in ch_c:
            ch_c[k].append(cc[k])
        del u4, u6, q4, q6, q6_mid
        torch.cuda.empty_cache()

    b5_dw = np.stack(ch_c["B5_pos"], axis=0)
    b10_12_dw = np.stack(ch_c["B10_12_pos"], axis=0)
    b10_32_dw = np.stack(ch_c["B10_32_pos"], axis=0)
    arr_d["shamir_L12_Ls8_B5pos"] = b5_dw
    arr_d["shamir_L12_Ls8_B10_12"] = b10_12_dw
    arr_d["shamir_L12_Ls8_B10_32"] = b10_32_dw

    mV4_dw, _, _ = _fit_jk(np.stack(m4_c["V"], axis=0), _fit_cosh_mass, 2, 10)
    mV6_dw, _, _ = _fit_jk(np.stack(m6_c["V"], axis=0), _fit_cosh_mass, 2, 10)
    mP4_dw, _, _ = _fit_jk(np.stack(m4_c["P"], axis=0), _fit_cosh_mass, 2, 10)
    mP6_dw, _, _ = _fit_jk(np.stack(m6_c["P"], axis=0), _fit_cosh_mass, 2, 10)
    m5_dw, _, m5_dw_se = _fit_jk(b5_dw, _fit_exp_mass, 2, 6)
    m10_dw, _, m10_dw_se = _fit_jk(b10_12_dw, _fit_exp_mass, 2, 6)
    m32_dw, _, m32_dw_se = _fit_jk(b10_32_dw, _fit_exp_mass, 2, 6)

    dwf_res["shamir_12_Ls8_chimera"] = {
        "L_s": ls_ch,
        "m_f": m_f,
        "m_res_6": float(np.mean(mres6_vals)),
        "m_P4": mP4_dw,
        "m_V4": mV4_dw,
        "m_P6": mP6_dw,
        "m_V6": mV6_dw,
        "M_V6_over_M_V4": mV6_dw / mV4_dw,
        "M_5F": m5_dw,
        "M_5F_se": m5_dw_se,
        "M_10F": m10_dw,
        "M_10F_se": m10_dw_se,
        "M_32F": m32_dw,
        "M_32F_se": m32_dw_se,
        "M_5F_over_mV4": m5_dw / mV4_dw,
        "M_10F_over_mV4": m10_dw / mV4_dw,
        "M_32F_over_mV4": m32_dw / mV4_dw,
        "M_10F_over_M_5F": m10_dw / m5_dw,
        "M_32F_over_M_10F": m32_dw / m10_dw,
    }
    dwf_res["elapsed_d_sec"] = round(time.perf_counter() - t0, 2)
    _log_prog(
        f"  [Block D Shamir Chimera 12^4 L_s=8] mV6/mV4={mV6_dw/mV4_dw:.4f} "
        f"M5F/mV4={m5_dw/mV4_dw:.4f} M10F/mV4={m10_dw/mV4_dw:.4f} M32/mV4={m32_dw/mV4_dw:.4f}"
    )
    return dwf_res, arr_d


# =============================================================================
# 10. MAIN ENTRYPOINT
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-selftest", action="store_true", help="Run fast 4^4 CPU mathematical & gauge-invariance self-test.")
    parser.add_argument(
        "--stage",
        default="all",
        choices=("all", "a", "bc12", "bc16_p0", "bc16_p1", "bc16_p2", "d"),
        help="Run end-to-end ('all') or checkpointed stage slice.",
    )
    args, _ = parser.parse_known_args()

    base = _build_2d4star_base()
    if args.cpu_selftest:
        dev_cpu = torch.device("cpu")
        lat4 = _build_lattice(base, 4, dev_cpu)
        res = run_startup_self_tests(base, lat4, dev_cpu)
        print(json.dumps({"cpu_selftest": "PASS", **res}, indent=2))
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for F-13a-2 Colab execution.")

    cache_dir = Path("/tmp/f13a2_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    stage_a_path = cache_dir / "stage_a.pt"

    if args.stage in ("all", "a"):
        Path("/tmp/f13a2_progress.log").write_text("", encoding="utf-8")
    t_all0 = time.perf_counter()
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)

    drive_dir = Path("/content/drive/MyDrive/VPFT_Drive_Data/colab_runs/f13a2_su4_valence_spectroscopy")
    if Path("/content/drive/MyDrive").is_dir():
        out_dir = drive_dir
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = Path("/tmp/f13a2_su4_valence_spectroscopy")
        out_dir.mkdir(parents=True, exist_ok=True)

    _log_prog(f"[F-13a-2 stage={args.stage}] GPU={torch.cuda.get_device_name(0)} ({props.total_memory / (1024**3):.2f} GB)...")
    T6 = _build_t6_basis(device)

    if args.stage in ("all", "a") or not stage_a_path.is_file():
        lats = {l_sz: _build_lattice(base, l_sz, device) for l_sz in (8, 12, 16)}
        st_res = run_startup_self_tests(base, lats[8], device)
        _log_prog(f"[F-13a-2] Self-test PASS (L=8^4, chimera_gi={st_res['chimera_gi_err']:.2e}, dw6={st_res['dw6_err']:.2e}, mres={st_res['shamir_selftest_mres_ls4']:.4f}->{st_res['shamir_selftest_mres_ls8']:.4f})")
        _log_prog("[F-13a-2] Running Block A (8^4, 12^4, 16^4 SU(4)_c Symanzik ensembles + SO(6) Casimir scaling)...")
        block_a, saved_t06, saved_t12 = run_block_a_ensembles(lats, T6, device)
        torch.save({"st_res": st_res, "block_a": block_a, "saved_t06": saved_t06, "saved_t12": saved_t12}, stage_a_path)
        if args.stage == "a":
            _log_prog(f"[F-13a-2 stage=a] COMPLETE in {time.perf_counter()-t_all0:.1f}s -> saved {stage_a_path}")
            return
    else:
        sa = torch.load(stage_a_path, map_location="cpu", weights_only=False)
        st_res, block_a, saved_t06, saved_t12 = sa["st_res"], sa["block_a"], sa["saved_t06"], sa["saved_t12"]
        need_vols = (12,) if args.stage == "bc12" else ((16,) if args.stage.startswith("bc16_") else (8, 12, 16))
        lats = {l_sz: _build_lattice(base, l_sz, device) for l_sz in need_vols}

    stage_filters = {
        "bc12": ((12, "p0"), (12, "p1"), (12, "p2")),
        "bc16_p0": ((16, "p0"),),
        "bc16_p1": ((16, "p1"),),
        "bc16_p2": ((16, "p2"),),
    }
    if args.stage in stage_filters:
        run_blocks_bc_wilson_mesons_and_chimeras(
            base, lats, saved_t06, block_a, T6, device, cache_dir=cache_dir, only_vol_tags=stage_filters[args.stage]
        )
        _log_prog(f"[F-13a-2 stage={args.stage}] COMPLETE in {time.perf_counter()-t_all0:.1f}s")
        return

    _log_prog("[F-13a-2] Assembling Blocks B & C (12^4 & 16^4 rep-4/rep-6 mesons + chimera baryons)...")
    block_b, block_c, arr_bc = run_blocks_bc_wilson_mesons_and_chimeras(
        base, lats, saved_t06, block_a, T6, device, cache_dir=cache_dir, only_vol_tags=None
    )
    del saved_t06
    torch.cuda.empty_cache()

    _log_prog("[F-13a-2] Running Block D (8^4 & 12^4 5D Shamir DWF L_s=4,8,12 chiral restoration + chimera cross-check)...")
    block_d, arr_d = run_block_d_shamir_dwf(base, lats, saved_t12, T6, device)
    del saved_t12
    torch.cuda.empty_cache()

    # Quarantined empirical / EFT readout (anchored to M_{rho^-} = 3119.72 GeV, DC-04 floor 2691.1 GeV, HL-LHC)
    c16 = block_c["by_volume"]["16"]
    m16 = block_b["by_volume"]["16"]
    m_rho_m = float(BENCHMARKS["M_RHO_MINUS_GEV"])
    f_ew = float(BENCHMARKS["F_EW_STAR_GEV"])
    m_5f_vec_gev = c16["M_5F_over_mV4_chiral"] * m_rho_m
    m_10f_vec_gev = c16["M_10F_over_mV4_chiral"] * m_rho_m
    m_32f_vec_gev = c16["M_32F_over_mV4_chiral"] * m_rho_m
    quarantined_p4 = {
        "quarantine_node": "L5.2.24b_EFT",
        "m_5f_vec_anchor_gev": m_5f_vec_gev,
        "m_10f_vec_anchor_gev": m_10f_vec_gev,
        "m_32f_vec_anchor_gev": m_32f_vec_gev,
        "dc04_harmonic_floor_gev": float(BENCHMARKS["M_PARTNER_HARMONIC_FLOOR_GEV"]),
        "harm_ceil_at_5f_vec": m_5f_vec_gev / (2.0 * f_ew),
        "above_dc04_floor": bool(m_5f_vec_gev > float(BENCHMARKS["M_PARTNER_HARMONIC_FLOOR_GEV"]) and m_10f_vec_gev > float(BENCHMARKS["M_PARTNER_HARMONIC_FLOOR_GEV"])),
        "above_hllhc_single_reach": bool(m_5f_vec_gev > float(BENCHMARKS["HLLHC_SINGLE_REACH_GEV"]) and m_10f_vec_gev > float(BENCHMARKS["HLLHC_SINGLE_REACH_GEV"])),
        "vs_r160_ci_pct": {
            "M_V6_over_M_V4": 100.0 * (m16["M_V6_over_M_V4_chiral"] - BENCHMARKS["R160_CI_MV6_OVER_MV4"]) / BENCHMARKS["R160_CI_MV6_OVER_MV4"],
            "f6_over_f4": 100.0 * (m16["f6_over_f4_chiral"] - BENCHMARKS["R160_CI_F6_OVER_F4"]) / BENCHMARKS["R160_CI_F6_OVER_F4"],
            "M_5F_over_mV4": 100.0 * (c16["M_5F_over_mV4_chiral"] - BENCHMARKS["R160_CI_M5F_OVER_MV4"]) / BENCHMARKS["R160_CI_M5F_OVER_MV4"],
            "M_10F_over_mV4": 100.0 * (c16["M_10F_over_mV4_chiral"] - BENCHMARKS["R160_CI_M10F_OVER_MV4"]) / BENCHMARKS["R160_CI_M10F_OVER_MV4"],
            "M_32F_over_mV4": 100.0 * (c16["M_32F_over_mV4_chiral"] - BENCHMARKS["R160_CI_M32F_OVER_MV4"]) / BENCHMARKS["R160_CI_M32F_OVER_MV4"],
        },
    }

    ckpt_path = out_dir / "f13a2_su4_valence_spectroscopy_checkpoints.npz"
    np.savez_compressed(ckpt_path, **arr_bc, **arr_d)
    ckpt_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    a12, a16 = block_a["by_volume"]["12"], block_a["by_volume"]["16"]
    d8 = block_d["mres_by_vol"]["8"]
    d12 = block_d["mres_by_vol"]["12"]
    d_ch = block_d["shamir_12_Ls8_chimera"]

    gates = {
        "startup_selftest_so6_kernels_and_gauge_inv_ok": bool(
            st_res["ortho6_err"] < 1.0e-12
            and st_res["hom6_err"] < 1.0e-12
            and st_res["dw6_err"] < 1.0e-12
            and st_res["g5r5_err"] < 1.0e-12
            and st_res["chimera_gi_err"] < 1.0e-11
        ),
        "confining_z4_center_and_sigma4_fv_stable_ok": bool(
            a12["poly4_abs_mean"] < 0.08
            and a16["poly4_abs_mean"] < 0.08
            and a16["sigma4_creutz90_22"] > 0.25
            and block_a["sigma4_fv_drift_12_vs_16"] < 0.10
        ),
        "so6_casimir_scaling_sigma6_gt_sigma4_ok": bool(
            a12["sigma6_over_sigma4"] > 1.15
            and a16["sigma6_over_sigma4"] > 1.15
            and a16["sigma6_over_sigma4"] < 1.60
        ),
        "wilson_rep4_rep6_meson_hierarchy_ok": bool(
            all(r["ordering_ok"] and r["max_cg_res"] < 1.0e-9 for r in m16["rep4_by_pair"].values())
            and all(r["ordering_ok"] and r["max_cg_res"] < 1.0e-9 for r in m16["rep6_by_pair"].values())
            and all(r["ordering_ok"] and r["max_cg_res"] < 1.0e-9 for r in block_b["by_volume"]["12"]["rep4_by_pair"].values())
            and all(r["ordering_ok"] and r["max_cg_res"] < 1.0e-9 for r in block_b["by_volume"]["12"]["rep6_by_pair"].values())
        ),
        "sextet_heavier_than_fundamental_chiral_ok": bool(
            m16["M_V6_over_M_V4_chiral"] > 1.05
            and m16["f6_over_f4_chiral"] > 1.10
            and m16["R_AV4_chiral"] > 1.25
        ),
        "chimera_baryon_spin_hierarchy_16_ok": bool(
            c16["M_5F_over_mV4_chiral"] > 1.05
            and c16["M_10F_over_mV4_chiral"] > 1.05
            and c16["M_32F_chiral"] > c16["M_5F_chiral"]
            and c16["M_32F_chiral"] > c16["M_10F_chiral"]
        ),
        "chimera_12_to_16_volume_consistency_ok": bool(
            block_b["fv_drift_mv6_over_mv4"] < 0.15
            and block_c["fv_drift_m5f_over_mv4"] < 0.20
            and c16["z_b_over_F4_3_bare_chiral"] > 0.0
        ),
        "ng213a_unproj_parity_and_wilson_mcrit_ok": bool(
            abs(m16["m_crit_wilson_4"]) > 0.30
            and max(r["unproj_shift_pct"] for r in block_c["by_volume"]["12"]["by_pair"].values()) > 10.0
        ),
        "shamir_dwf_mres_exponential_decay_8_and_12_ok": bool(
            d8["12"]["m_res"] < d8["8"]["m_res"] < d8["4"]["m_res"]
            and d12["12"]["m_res"] < d12["8"]["m_res"] < d12["4"]["m_res"]
            and d12["12"]["m_res"] < 0.25 * abs(m16["m_crit_wilson_4"])
        ),
        "shamir_dwf_12_chimera_cross_check_ok": bool(
            d_ch["m_res_6"] < 0.01
            and (d_ch["m_V6"] - d_ch["m_P6"]) > (d_ch["m_V4"] - d_ch["m_P4"])
            and d_ch["M_5F_over_mV4"] > 1.10
            and d_ch["M_32F"] > d_ch["M_5F"]
            and abs(d_ch["M_10F_over_M_5F"] - c16["M_10F_over_M_5F_chiral"]) < 0.05
        ),
        "quarantined_dc04_and_hllhc_clearance_ok": bool(
            quarantined_p4["above_dc04_floor"]
            and quarantined_p4["above_hllhc_single_reach"]
        ),
        "checkpoint_and_outputs_finite_ok": bool(
            ckpt_path.stat().st_size > 10_000
            and all(np.all(np.isfinite(v)) for d in (arr_bc, arr_d) for v in d.values())
        ),
    }

    summary = {
        "job_id": BENCHMARKS["JOB_ID"],
        "status": "PASS" if all(gates.values()) else "PARTIAL_INSPECT",
        "git_commit_ref": BENCHMARKS["GIT_COMMIT_REF"],
        "gpu_model": torch.cuda.get_device_name(0),
        "compute_capability": f"{props.major}.{props.minor}",
        "total_vram_gb": round(props.total_memory / (1024**3), 3),
        "peak_vram_allocated_gb": round(torch.cuda.max_memory_allocated(0) / (1024**3), 3),
        "fp_precision": "float64/complex128",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "python_version": platform.python_version(),
        "random_seeds": {"startup": 16101, "block_a_gen": 16110, "streams": "161500+100*L+idx"},
        "total_wall_seconds": round(time.perf_counter() - t_all0, 2),
        "output_dir": str(out_dir),
        "sha256_checkpoint_hashes": {"f13a2_su4_valence_spectroscopy_checkpoints.npz": ckpt_sha256},
        "checkpoint_bytes": ckpt_path.stat().st_size,
        "gates": gates,
        "observables": {
            "startup_self_test": st_res,
            "block_a_ensembles_and_so6_casimir": block_a,
            "block_b_wilson_mesons_4_and_6": block_b,
            "block_c_lattice_chimera_baryons": block_c,
            "block_d_shamir_dwf_chiral_restoration": block_d,
            "quarantined_p4_eft_confrontation": quarantined_p4,
        },
    }

    out_json = out_dir / "f13a2_su4_valence_spectroscopy_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if out_dir != Path("/content"):
        Path("/content/f13a2_su4_valence_spectroscopy_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    print(
        json.dumps(
            {
                "status": summary["status"],
                "gpu": summary["gpu_model"],
                "peak_vram_gb": summary["peak_vram_allocated_gb"],
                "wall_sec": summary["total_wall_seconds"],
                "output_dir": str(out_dir),
                "ckpt_sha256": ckpt_sha256,
                "ckpt_bytes": summary["checkpoint_bytes"],
                "gates": gates,
                "sig6_over_sig4_16": a16["sigma6_over_sigma4"],
                "M_V6_over_M_V4_16": m16["M_V6_over_M_V4_chiral"],
                "f6_over_f4_16": m16["f6_over_f4_chiral"],
                "R_AV4_16": m16["R_AV4_chiral"],
                "R_AV6_16": m16["R_AV6_chiral"],
                "M_5F_over_mV4_16": c16["M_5F_over_mV4_chiral"],
                "M_10F_over_mV4_16": c16["M_10F_over_mV4_chiral"],
                "M_32F_over_mV4_16": c16["M_32F_over_mV4_chiral"],
                "M_10F_over_M_5F_16": c16["M_10F_over_M_5F_chiral"],
                "z_b_over_F4_3_bare_16": c16["z_b_over_F4_3_bare_chiral"],
                "m_res_12_Ls4_8_12": [d12["4"]["m_res"], d12["8"]["m_res"], d12["12"]["m_res"]],
                "shamir_12_Ls8_chimera": d_ch,
                "quarantined_p4": quarantined_p4,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
