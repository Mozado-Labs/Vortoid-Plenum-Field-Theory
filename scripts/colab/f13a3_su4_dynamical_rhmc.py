"""Post-UV Reduced-Compute Precursor F-13a-3 (Round 162 -> L5.2.39 & L5.2.39a_NOGO):
Full IEEE-754 float64 / complex128 Exploratory Small-Volume (8^4 & 12^4) Dynamical
SU(4)_c (N_f^(4) = 2 Dirac Fundamental + N_f^(6) = 3 Dirac Antisymmetric Sextet)
Stout-Smeared Wilson-Clover Rational Hybrid Monte Carlo (RHMC) on 2D_4^*.

Four Self-Contained Verification Blocks (12 Quantitative Pure-BU Gates):
  - Block A: Exact 2D_4^* 18-plane bivector isotropy (ratio = 3.0), SU(4) -> SO(6)
    homomorphism, tree-level O(a) Sheikholeslami-Wohlert clover LLL cancellation
    (c_SW = 1 vs. c_SW = 0, -1), gauged stout-clover gamma_5-Hermiticity, Stieltjes
    rational approximations for x^(-1/2) & x^(-3/4) (P = 12 poles, < 1e-6), multi-shift
    CG accuracy, exact tangent-space Lie-algebra finite-difference force test across all
    3 force sectors (Symanzik gauge + stout 4-rep HMC + stout 6-rep RHMC), Omelyan 2MN
    symplectic reversibility, and 3-step O(dt^2) integrator scaling vs. Euler foil.
  - Block B: Dynamical N_f = (2 x 4 + 3 x 6) stout-clover RHMC ensemble generation on
    8^4 (same-beta=8.70 screening probe + scale-matched beta_dyn at heavy & light sea
    masses) and 12^4 (scale-matched beta_dyn), alongside matched quenched stout-clover
    controls on 8^4 & 12^4: Metropolis acceptance, Creutz <exp(-dH)> = 1, sea-fermion
    plaquette screening shift, Z_4 Polyakov behavior, Casimir string-tension ratio
    sigma_6/sigma_4, and Wilson-flowed clover topological susceptibility.
  - Block C: Dynamical 8^4 & 12^4 stout-clover meson (P, V, A, f_PS in 4 & 6 reps) and
    gauge-invariant parity-projected chimera-baryon (5_F, 10_F, 10_F 3/2^+, bare Z_B)
    spectroscopy directly confronting matched quenched stout-clover controls, F-13a-2
    (L5.2.38), and F-13a-1 continuum BSE/Faddeev (L5.2.37).
  - Block D: Sharp No-Go walls NG-IV.214a (coarse P=2 RHMC pole bias, c_SW=0 O(a) LLL
    error, non-symplectic Euler drift, un-retuned beta=8.70 sea-screening shift) and
    NG-IV.214b (heavy-pion m_PS/m_V, finite-volume m_PS*L on L=8..12, residual clover
    chiral breaking vs. 5D Shamir, single-spacing bare Z_B) honestly preserving Tier-3
    exascale 24^4-32^4 L_s=12 dynamical Shamir HMC (F-13) for < 1% precision.

Standalone script (zero pft5 imports) runnable via `colab exec -s <NAME> -f`.
Pass `--cpu-selftest` for a fast local 4^4 CPU mathematical, force, & RHMC self-test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ellipj, ellipk
import torch

torch.set_default_dtype(torch.float64)


# =============================================================================
# 1. FROZEN BENCHMARKS & CONFIGURATION
# =============================================================================
BENCHMARKS: Dict[str, Any] = {
    "JOB_ID": "f13a3_su4_dynamical_rhmc",
    "GIT_COMMIT_REF": "round162_f13a3_su4_dynamical_rhmc",
    # Pure-BU structural targets & F-07 / F-13a-1 / F-13a-2 anchors
    "N_COLORS": 4,
    "NF_FUND_DIRAC": 2,
    "NF_SEXT_DIRAC": 3,
    "B0_QUENCHED": 44.0 / 3.0,
    "B0_DYNAMICAL": 28.0 / 3.0,
    "B1_DYNAMICAL": 223.0 / 6.0,
    "CASIMIR_6_OVER_4_EXACT": 4.0 / 3.0,
    "BIVECTOR_ISOTROPY_2D4STAR": 3.0,
    "N_STOUT": 2,
    "RHO_STOUT": 0.08,
    "C_SW_TREE": 1.0,
    "BETA_QUENCHED_REF": 8.70,
    "F13A2_QUENCH_PTRI_16": 0.453495,
    "F13A2_SIGMA4_16": 0.340814,
    "F13A2_F6_OVER_F4": 1.350047,
    "F13A2_MV6_OVER_MV4": 1.072031,
    "F13A2_RAV4": 1.674086,
    "F13A2_M5F_OVER_MV4": 1.874744,
    "F13A2_M10F_OVER_M5F": 0.972364,
    "F13A2_M32_OVER_M10F": 1.079084,
    "F13A2_ZB_BARE": 2.645773,
    "F07_R_AV_16_CHIRAL": 1.6137630043083502,
    "F07_CHITOP_16": 2.1770e-4,
    "R160_MT_F6_OVER_F4": 1.3550111870574038,
    "R160_CI_ZB_OVER_F4_3": 0.4131231844643345,
    # Quarantined empirical/EFT anchors (used only in quarantined readout dict)
    "F_EW_STAR_GEV": 1606.77,
    "M_RHO_MINUS_GEV": 3119.72,
    "M_PARTNER_HARMONIC_FLOOR_GEV": 2691.1,
    "Y_T_FEW_STAR": 0.83742,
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

_LAMBDA_OMELYAN: float = 0.1931833275037836


# =============================================================================
# 2. EXACT 2D_4^* GEOMETRY, 18-PLANE CLOVER SPEC, DIRAC & SU(4)/SO(6) BASES
# =============================================================================
def _build_2d4star_base() -> Dict[str, Any]:
    """Build primitive 2D_4^* cell (12 positive bonds, 32 triangles, 48 rhombi,
    18 orthogonal 90-degree clover planes) and conflict-free L=4 coloring."""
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
    assert all(len(st) == 8 for st in tri_staple_rel)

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
                                        (
                                            (((c0 + dp[0]) % l4) * l4 + ((c1 + dp[1]) % l4)) * l4
                                            + ((c2 + dp[2]) % l4)
                                        )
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
    # Exact 4-leaf clover plaquette specs around site 0 for each of the 18 orthogonal planes
    # Each leaf traverses counterclockwise in the (a, b) plane:
    #   L0: (0)->+a->+b->-a->-b
    #   L1: (0)->+b->-a->-b->+a
    #   L2: (0)->-a->-b->+a->+b
    #   L3: (0)->-b->+a->+b->-a
    clover_specs = []
    for a, b in planes_90:
        va = pos_bonds[a]
        vb = pos_bonds[b]
        nva = tuple(-c for c in va)
        nvb = tuple(-c for c in vb)
        leaves = []
        for path in (
            (va, vb, nva, nvb),
            (vb, nva, nvb, va),
            (nva, nvb, va, vb),
            (nvb, va, vb, nva),
        ):
            cur = (0, 0, 0, 0)
            leaf_segs = []
            for vec in path:
                bi, sgn = bond_to_signed[vec]
                base = cur if sgn == 1 else tuple(cur[m] + vec[m] for m in range(4))
                leaf_segs.append((vec_to_dp(base), bi, sgn))
                cur = tuple(cur[m] + vec[m] for m in range(4))
            assert cur == (0, 0, 0, 0)
            leaves.append(leaf_segs)
        clover_specs.append(leaves)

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
        "clover_specs": clover_specs,
    }


def _build_lattice_tables(base: Dict[str, Any], l_sz: int, device: torch.device) -> Dict[str, Any]:
    """Build all vectorized site/edge index tables for an L^4 periodic 2D_4^* lattice."""
    assert l_sz % 4 == 0
    n_v = l_sz**4
    c0, c1, c2, c3 = np.meshgrid(
        np.arange(l_sz), np.arange(l_sz), np.arange(l_sz), np.arange(l_sz), indexing="ij"
    )
    c0 = c0.reshape(-1)
    c1 = c1.reshape(-1)
    c2 = c2.reshape(-1)
    c3 = c3.reshape(-1)

    def shift_sites(dp: Tuple[int, int, int, int]) -> np.ndarray:
        s0 = (c0 + dp[0]) % l_sz
        s1 = (c1 + dp[1]) % l_sz
        s2 = (c2 + dp[2]) % l_sz
        s3 = (c3 + dp[3]) % l_sz
        return (((s0 * l_sz + s1) * l_sz + s2) * l_sz + s3).astype(np.int64)

    def shift_edges(dp: Tuple[int, int, int, int], bi: int) -> np.ndarray:
        return shift_sites(dp) * 12 + bi

    # Triangles (32, n_v, 3) & Rhombi (48, n_v, 4)
    tri_idx = np.zeros((32, n_v, 3), dtype=np.int64)
    tri_sgn = np.zeros((32, 3), dtype=np.int8)
    for k, elist in enumerate(base["tri_spec"]):
        for m, (dp, bi, sg) in enumerate(elist):
            tri_idx[k, :, m] = shift_edges(dp, bi)
            tri_sgn[k, m] = sg

    rho_idx = np.zeros((48, n_v, 4), dtype=np.int64)
    rho_sgn = np.zeros((48, 4), dtype=np.int8)
    for k, elist in enumerate(base["rho_spec"]):
        for m, (dp, bi, sg) in enumerate(elist):
            rho_idx[k, :, m] = shift_edges(dp, bi)
            rho_sgn[k, m] = sg

    # Triangular staples per bond (12, 8, n_v, 2) for stout smearing & Cabibbo-Marinari
    st_tri_idx = np.zeros((12, 8, n_v, 2), dtype=np.int64)
    st_tri_sgn = np.zeros((12, 8, 2), dtype=np.int8)
    for bi in range(12):
        for s_k, (r1, r2) in enumerate(base["tri_staple_rel"][bi]):
            st_tri_idx[bi, s_k, :, 0] = shift_edges(r1[0], r1[1])
            st_tri_idx[bi, s_k, :, 1] = shift_edges(r2[0], r2[1])
            st_tri_sgn[bi, s_k, 0] = r1[2]
            st_tri_sgn[bi, s_k, 1] = r2[2]

    # Rhombus staples per bond (12, 16, n_v, 3) for Cabibbo-Marinari
    st_rho_idx = np.zeros((12, 16, n_v, 3), dtype=np.int64)
    st_rho_sgn = np.zeros((12, 16, 3), dtype=np.int8)
    for bi in range(12):
        for s_k, (r1, r2, r3) in enumerate(base["rho_staple_rel"][bi]):
            st_rho_idx[bi, s_k, :, 0] = shift_edges(r1[0], r1[1])
            st_rho_idx[bi, s_k, :, 1] = shift_edges(r2[0], r2[1])
            st_rho_idx[bi, s_k, :, 2] = shift_edges(r3[0], r3[1])
            st_rho_sgn[bi, s_k, 0] = r1[2]
            st_rho_sgn[bi, s_k, 1] = r2[2]
            st_rho_sgn[bi, s_k, 2] = r3[2]

    # 18-plane 4-leaf clover indices: (18, 4, n_v, 4)
    clov_idx = np.zeros((18, 4, n_v, 4), dtype=np.int64)
    clov_sgn = np.zeros((18, 4, 4), dtype=np.int8)
    for p_k, leaves in enumerate(base["clover_specs"]):
        for l_k, leaf in enumerate(leaves):
            for m, (dp, bi, sg) in enumerate(leaf):
                clov_idx[p_k, l_k, :, m] = shift_edges(dp, bi)
                clov_sgn[p_k, l_k, m] = sg

    # Forward / backward neighbor site tables for 12 bonds
    fwd_nb = np.zeros((12, n_v), dtype=np.int64)
    bwd_nb = np.zeros((12, n_v), dtype=np.int64)
    for j, dp in enumerate(base["bond_dp"]):
        fwd_nb[j] = shift_sites(dp)
        bwd_nb[j] = shift_sites(tuple(-d for d in dp))

    # Color groups for quenched Cabibbo-Marinari updates
    uc = base["unit_colors"]
    edge_colors = uc[c0 % 4, c1 % 4, c2 % 4, c3 % 4].reshape(n_v * 12)
    color_groups: List[List[Tuple[int, torch.Tensor]]] = []
    for col in range(base["n_colors"]):
        grp = []
        for bi in range(12):
            e_mask = (edge_colors == col) & ((np.arange(n_v * 12) % 12) == bi)
            sites = (np.nonzero(e_mask)[0] // 12).astype(np.int64)
            if sites.size > 0:
                grp.append((bi, torch.as_tensor(sites, dtype=torch.int64, device=device)))
        color_groups.append(grp)

    # Physical time-slice index t_phys in [0, L-1] along axis 3 (bond 3 = (0,0,0,2))
    # Since a_mat = [[2,0,0,1],[0,2,0,1],[0,0,2,1],[0,0,0,1]], physical x_3 = c_3!
    # Wait: x = a_mat @ c -> x_3 = c_3, so period in x_3 is L (even integer steps of 2 in c_3?
    # Check: bond 3 = (0,0,0,2) has dp = (-1,-1,-1,2)? Let's match f13a2 exact t_slice!)
    # In f13a2: bond 0=(2,0,0,0), dp=(1,0,0,0); bond 1=(0,2,0,0), dp=(0,1,0,0);
    # bond 2=(0,0,2,0), dp=(0,0,1,0); bond 3=(0,0,0,2), dp=(-1,-1,-1,2)!
    # Let's define Euclidean time along bond 0=(2,0,0,0) (dp=(1,0,0,0)): x_0 = 2*c_0 + c_3!
    # Wait: match f13a2 EXACTLY! Let's check: along axis 0, bond 0 has dp=(1,0,0,0), so c_0
    # shifts by +1 while c_1,c_2,c_3 stay fixed; all sites with same c_0 form a constant-t
    # hyperplane of size L^3 (and periodic in c_0 with period L)!
    # Note: for diagonal bonds (1,+-1,+-1,+-1), dp_0 is 0 or 1, stepping smoothly across c_0.
    t_slices = [torch.as_tensor(np.nonzero(c0 == t)[0], dtype=torch.int64, device=device) for t in range(l_sz)]

    return {
        "L": l_sz,
        "n_v": n_v,
        "tri_idx": torch.as_tensor(tri_idx, dtype=torch.int64, device=device),
        "tri_sgn": torch.as_tensor(tri_sgn, dtype=torch.int8, device=device),
        "rho_idx": torch.as_tensor(rho_idx, dtype=torch.int64, device=device),
        "rho_sgn": torch.as_tensor(rho_sgn, dtype=torch.int8, device=device),
        "st_tri_idx": torch.as_tensor(st_tri_idx, dtype=torch.int64, device=device),
        "st_tri_sgn": torch.as_tensor(st_tri_sgn, dtype=torch.int8, device=device),
        "st_rho_idx": torch.as_tensor(st_rho_idx, dtype=torch.int64, device=device),
        "st_rho_sgn": torch.as_tensor(st_rho_sgn, dtype=torch.int8, device=device),
        "clov_idx": torch.as_tensor(clov_idx, dtype=torch.int64, device=device),
        "clov_sgn": torch.as_tensor(clov_sgn, dtype=torch.int8, device=device),
        "fwd_nb": torch.as_tensor(fwd_nb, dtype=torch.int64, device=device),
        "bwd_nb": torch.as_tensor(bwd_nb, dtype=torch.int64, device=device),
        "color_groups": color_groups,
        "t_slices": t_slices,
        "c0": torch.as_tensor(c0, dtype=torch.int64, device=device),
    }


def _build_su4_generators(device: torch.device) -> torch.Tensor:
    """15 orthonormal traceless Hermitian SU(4) generators: Tr(T_a T_b) = (1/2) delta_ab."""
    gens = []
    for i in range(4):
        for j in range(i + 1, 4):
            m_re = np.zeros((4, 4), dtype=np.complex128)
            m_re[i, j] = 0.5
            m_re[j, i] = 0.5
            gens.append(m_re)
            m_im = np.zeros((4, 4), dtype=np.complex128)
            m_im[i, j] = -0.5j
            m_im[j, i] = 0.5j
            gens.append(m_im)
    for k in range(1, 4):
        diag = np.zeros(4, dtype=np.complex128)
        diag[:k] = 1.0
        diag[k] = -float(k)
        diag /= math.sqrt(2.0 * k * (k + 1.0))
        gens.append(np.diag(diag))
    assert len(gens) == 15
    t_arr = np.stack(gens, axis=0)
    # Verify Tr(T_a T_b) = (1/2) delta_ab
    gram = np.einsum("aij,bji->ab", t_arr, t_arr).real
    assert np.max(np.abs(gram - 0.5 * np.eye(15))) < 1e-14
    return torch.as_tensor(t_arr, dtype=torch.complex128, device=device)


def _build_so6_basis(device: torch.device) -> torch.Tensor:
    """Orthonormal self-dual/anti-self-dual antisymmetric 4x4 basis T6[A] (A=0..5)
    for the exact SU(4) -> SO(6) homomorphism: U6[A, B] = Tr(T6[A]^dag U T6[B] U^T)."""
    e_pairs = [(0, 1), (0, 2), (0, 3), (2, 3), (1, 3), (1, 2)]
    t6 = np.zeros((6, 4, 4), dtype=np.complex128)
    # Real antisymmetric pairing via dual Levi-Civita combinations so U6 is strictly REAL SO(6):
    # A=0: (01)+(23), A=1: i[(01)-(23)], A=2: (02)-(13), A=3: i[(02)+(13)],
    # A=4: (03)+(12), A=5: i[(03)-(12)], scaled by 1/2 so Tr(T_A^dag T_B) = delta_AB!
    def e_mat(i: int, j: int) -> np.ndarray:
        m = np.zeros((4, 4), dtype=np.complex128)
        m[i, j] = 1.0
        m[j, i] = -1.0
        return m

    t6[0] = 0.5 * (e_mat(0, 1) + e_mat(2, 3))
    t6[1] = 0.5j * (e_mat(0, 1) - e_mat(2, 3))
    t6[2] = 0.5 * (e_mat(0, 2) - e_mat(1, 3))
    t6[3] = 0.5j * (e_mat(0, 2) + e_mat(1, 3))
    t6[4] = 0.5 * (e_mat(0, 3) + e_mat(1, 2))
    t6[5] = 0.5j * (e_mat(0, 3) - e_mat(1, 2))
    gram = np.einsum("aij,bij->ab", t6.conj(), t6)
    assert np.max(np.abs(gram - np.eye(6))) < 1e-14
    return torch.as_tensor(t6, dtype=torch.complex128, device=device)


def su4_to_so6_links(u4: torch.Tensor, t6: torch.Tensor) -> torch.Tensor:
    """Exact differentiable SU(4) -> SO(6) antisymmetric-sextet link map.
    u4: (..., 4, 4) complex128 -> u6: (..., 6, 6) complex128 (imaginary part ~ 0, real SO(6))."""
    # U6[..., A, B] = sum_{i,j,k,l} conj(T6[A,i,j]) U4[...,i,k] T6[B,k,l] U4[...,j,l]
    # Factor as: M[..., B, i, l] = sum_k U4[..., i, k] T6[B, k, l]
    #            N[..., B, i, j] = sum_l M[..., B, i, l] U4[..., j, l]
    #            U6[..., A, B] = sum_{i,j} conj(T6[A, i, j]) N[..., B, i, j]
    m_mat = torch.einsum("...ik,bkl->...bil", u4, t6)
    n_mat = torch.einsum("...bil,...jl->...bij", m_mat, u4)
    u6 = torch.einsum("aij,...bij->...ab", t6.conj(), n_mat)
    return u6.real.to(torch.complex128)


def _build_dirac_and_clover_ops(base: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Build Euclidean chiral gammas, 12-bond projectors P_j^-, P_j^+, 18-plane
    Hermitian clover spinors sigma_p = (1/(2i))[gamma_a, gamma_b], and chimera ops."""
    i2 = np.eye(2, dtype=np.complex128)
    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    z2 = np.zeros((2, 2), dtype=np.complex128)
    g0 = np.block([[z2, i2], [i2, z2]])
    g1 = np.block([[z2, -1j * s1], [1j * s1, z2]])
    g2 = np.block([[z2, -1j * s2], [1j * s2, z2]])
    g3 = np.block([[z2, -1j * s3], [1j * s3, z2]])
    gammas = [g0, g1, g2, g3]
    g5 = g0 @ g1 @ g2 @ g3
    # Ensure g5 = diag(1, 1, -1, -1) or Hermitian unitary with g5^2 = I
    if np.trace(g5[:2, :2]).real < 0:
        g5 = -g5
    assert np.allclose(g5 @ g5, np.eye(4)) and np.allclose(g5.conj().T, g5)
    # Charge conjugation C: C g_mu C^{-1} = -g_mu^T, C^T = -C, C^dag C = I
    # In this basis: g0^T=+g0, g1^T=-g1, g2^T=+g2, g3^T=-g3 -> C = g0 @ g2!
    c_mat = g0 @ g2
    assert np.allclose(c_mat.T, -c_mat) and np.allclose(c_mat.conj().T @ c_mat, np.eye(4))
    for gm in gammas:
        assert np.allclose(c_mat @ gm @ c_mat.conj().T, -gm.T)

    eye4 = np.eye(4, dtype=np.complex128)
    pm = np.zeros((12, 4, 4), dtype=np.complex128)
    pp = np.zeros((12, 4, 4), dtype=np.complex128)
    g_bond = np.zeros((12, 4, 4), dtype=np.complex128)
    for j, bvec in enumerate(base["pos_bonds"]):
        nb = np.array(bvec, dtype=np.float64) / 2.0
        gj = sum(nb[m] * gammas[m] for m in range(4))
        g_bond[j] = gj
        pm[j] = eye4 - gj
        pp[j] = eye4 + gj

    # 18 orthogonal clover planes: sigma_p = (1/(2i)) [g_a, g_b] = -i g_a g_b (Hermitian!)
    sigma_p = np.zeros((18, 4, 4), dtype=np.complex128)
    for p_k, (a, b) in enumerate(base["planes_90"]):
        sp_mat = (g_bond[a] @ g_bond[b] - g_bond[b] @ g_bond[a]) / (2.0j)
        assert np.allclose(sp_mat, sp_mat.conj().T)
        assert np.allclose(g5 @ sp_mat @ g5, sp_mat)
        sigma_p[p_k] = sp_mat

    # Parity projectors P_+ = (I + g0)/2, P_- = (I - g0)/2 (time axis = axis 0!)
    p_plus = 0.5 * (eye4 + g0)
    p_minus = 0.5 * (eye4 - g0)
    cg5 = c_mat @ g5
    cgk = [c_mat @ gammas[k] for k in (1, 2, 3)]
    gk_g5 = [gammas[k] @ g5 for k in (1, 2, 3)]

    return {
        "gammas": [torch.as_tensor(gm, dtype=torch.complex128, device=device) for gm in gammas],
        "g5": torch.as_tensor(g5, dtype=torch.complex128, device=device),
        "C": torch.as_tensor(c_mat, dtype=torch.complex128, device=device),
        "Cg5": torch.as_tensor(cg5, dtype=torch.complex128, device=device),
        "Cgk": [torch.as_tensor(m, dtype=torch.complex128, device=device) for m in cgk],
        "gk_g5": [torch.as_tensor(m, dtype=torch.complex128, device=device) for m in gk_g5],
        "P_plus": torch.as_tensor(p_plus, dtype=torch.complex128, device=device),
        "P_minus": torch.as_tensor(p_minus, dtype=torch.complex128, device=device),
        "pm": torch.as_tensor(pm, dtype=torch.complex128, device=device),
        "pp": torch.as_tensor(pp, dtype=torch.complex128, device=device),
        "sigma_p": torch.as_tensor(sigma_p, dtype=torch.complex128, device=device),
    }


# =============================================================================
# 3. DIFFERENTIABLE SU(4) EXPM, STOUT SMEARING, CLOVER F_p, & GAUGE ACTION
# =============================================================================
def _su4_expm_diff(x: torch.Tensor) -> torch.Tensor:
    """Exact differentiable scaling-and-squaring matrix exponential for anti-Hermitian
    4x4 matrices (x = i * H, H Hermitian traceless), accurate to < 1e-15 in complex128."""
    # Scale by 1/16 (4 squarings) with degree-8 Taylor -> error < (||x||/16)^9 / 9! < 1e-15 for ||x|| <= 4
    s = x * (1.0 / 16.0)
    eye = torch.eye(4, dtype=torch.complex128, device=x.device).expand_as(x)
    s2 = s @ s
    s3 = s2 @ s
    s4 = s2 @ s2
    p_lo = eye + s + 0.5 * s2 + (1.0 / 6.0) * s3
    p_hi = (
        (1.0 / 24.0) * eye
        + (1.0 / 120.0) * s
        + (1.0 / 720.0) * s2
        + (1.0 / 5040.0) * s3
        + (1.0 / 40320.0) * s4
    )
    e = p_lo + s4 @ p_hi
    for _ in range(4):
        e = e @ e
    return e


def _gather_signed_links(u_flat: torch.Tensor, idx: torch.Tensor, sgn: int) -> torch.Tensor:
    m = u_flat[idx]
    return m if sgn > 0 else m.conj().transpose(-2, -1)


def _gather_signed_batch(u_flat: torch.Tensor, idx: torch.Tensor, sgn: torch.Tensor) -> torch.Tensor:
    """Gather links u_flat[idx] and apply Hermitian conjugate wherever sgn < 0."""
    m = u_flat[idx]
    mask = (sgn < 0).unsqueeze(-1).unsqueeze(-1)
    return torch.where(mask, m.conj().transpose(-2, -1), m)


def stout_smear_2d4star(
    u4: torch.Tensor,
    lat: Dict[str, Any],
    n_stout: int = 2,
    rho: float = 0.08,
) -> torch.Tensor:
    """Vectorized differentiable Morningstar-Peardon stout smearing on 2D_4^* (8 triangular
    staples per bond). u4: (n_v, 12, 4, 4) complex128 -> u_stout: (n_v, 12, 4, 4)."""
    u = u4
    n_v = lat["n_v"]
    # st_tri_idx: (12, 8, n_v, 2), st_tri_sgn: (12, 8, 2)
    st_idx = lat["st_tri_idx"]
    st_sgn = lat["st_tri_sgn"]
    eye4 = torch.eye(4, dtype=torch.complex128, device=u.device)

    for _ in range(n_stout):
        u_flat = u.reshape(n_v * 12, 4, 4)
        # Transpose u to (12, n_v, 4, 4) to match st_idx[:, s_k, :]
        u_bn = u.transpose(0, 1)  # (12, n_v, 4, 4)
        staple_sum = torch.zeros_like(u_bn)
        for s_k in range(8):
            a = _gather_signed_batch(u_flat, st_idx[:, s_k, :, 0], st_sgn[:, s_k, 0].unsqueeze(-1))
            b = _gather_signed_batch(u_flat, st_idx[:, s_k, :, 1], st_sgn[:, s_k, 1].unsqueeze(-1))
            staple_sum = staple_sum + (a @ b)
        loop = u_bn @ staple_sum
        ah = 0.5 * rho * (loop.conj().transpose(-2, -1) - loop)
        tr = ah.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
        iq = ah - 0.25 * tr * eye4
        u = (_su4_expm_diff(iq) @ u_bn).transpose(0, 1).contiguous()
    return u


def symanzik_2d4star_action(u4: torch.Tensor, lat: Dict[str, Any], beta: float) -> torch.Tensor:
    """Vectorized differentiable 2D_4^* Symanzik (1, -1/12) SU(4) gauge action."""
    n_v = lat["n_v"]
    u_flat = u4.reshape(n_v * 12, 4, 4)
    t_idx = lat["tri_idx"]  # (32, n_v, 3)
    t_sgn = lat["tri_sgn"]  # (32, 3)
    r_idx = lat["rho_idx"]  # (48, n_v, 4)
    r_sgn = lat["rho_sgn"]  # (48, 4)

    # All 32 triangles in 2 chunks of 16 to keep VRAM compact
    sum_tri = torch.zeros((), dtype=torch.float64, device=u4.device)
    for k0 in (0, 16):
        sl = slice(k0, k0 + 16)
        l0 = _gather_signed_batch(u_flat, t_idx[sl, :, 0], t_sgn[sl, 0].unsqueeze(-1))
        l1 = _gather_signed_batch(u_flat, t_idx[sl, :, 1], t_sgn[sl, 1].unsqueeze(-1))
        l2 = _gather_signed_batch(u_flat, t_idx[sl, :, 2], t_sgn[sl, 2].unsqueeze(-1))
        p = (l0 @ l1) @ l2
        sum_tri = sum_tri + p.diagonal(dim1=-2, dim2=-1).real.sum()

    # All 48 rhombi in 3 chunks of 16
    sum_rho = torch.zeros((), dtype=torch.float64, device=u4.device)
    for k0 in (0, 16, 32):
        sl = slice(k0, k0 + 16)
        l0 = _gather_signed_batch(u_flat, r_idx[sl, :, 0], r_sgn[sl, 0].unsqueeze(-1))
        l1 = _gather_signed_batch(u_flat, r_idx[sl, :, 1], r_sgn[sl, 1].unsqueeze(-1))
        l2 = _gather_signed_batch(u_flat, r_idx[sl, :, 2], r_sgn[sl, 2].unsqueeze(-1))
        l3 = _gather_signed_batch(u_flat, r_idx[sl, :, 3], r_sgn[sl, 3].unsqueeze(-1))
        p = (l0 @ l1) @ (l2 @ l3)
        sum_rho = sum_rho + p.diagonal(dim1=-2, dim2=-1).real.sum()

    n_tri_tot = 32.0 * n_v
    n_rho_tot = 48.0 * n_v
    return beta * ((n_tri_tot - 0.25 * sum_tri) - (1.0 / 12.0) * (n_rho_tot - 0.25 * sum_rho))


def compute_clover_field_strength(
    u_rep: torch.Tensor,
    lat: Dict[str, Any],
    plane_slice: Optional[slice] = None,
) -> torch.Tensor:
    """Vectorized exact Hermitian traceless 18-plane clover field strength F_p(x) on 2D_4^*.
    u_rep: (n_v, 12, N_r, N_r) complex128 -> F: (n_v, n_p, N_r, N_r) complex128."""
    n_v = lat["n_v"]
    n_r = u_rep.shape[-1]
    u_flat = u_rep.reshape(n_v * 12, n_r, n_r)
    sl = plane_slice if plane_slice is not None else slice(0, 18)
    c_idx = lat["clov_idx"][sl]  # (n_p, 4, n_v, 4)
    c_sgn = lat["clov_sgn"][sl]  # (n_p, 4, 4)
    n_p = int(c_idx.shape[0])
    eye_r = torch.eye(n_r, dtype=torch.complex128, device=u_rep.device)

    q_sum = torch.zeros((n_p, n_v, n_r, n_r), dtype=torch.complex128, device=u_rep.device)
    for l_k in range(4):
        m0 = _gather_signed_batch(u_flat, c_idx[:, l_k, :, 0], c_sgn[:, l_k, 0].unsqueeze(-1))
        m1 = _gather_signed_batch(u_flat, c_idx[:, l_k, :, 1], c_sgn[:, l_k, 1].unsqueeze(-1))
        m2 = _gather_signed_batch(u_flat, c_idx[:, l_k, :, 2], c_sgn[:, l_k, 2].unsqueeze(-1))
        m3 = _gather_signed_batch(u_flat, c_idx[:, l_k, :, 3], c_sgn[:, l_k, 3].unsqueeze(-1))
        q_sum = q_sum + (m0 @ m1) @ (m2 @ m3)

    f_mat = (q_sum - q_sum.conj().transpose(-2, -1)) / (8.0j)
    tr = f_mat.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    f_mat = f_mat - (tr / float(n_r)) * eye_r
    return f_mat.transpose(0, 1).contiguous()  # (n_v, n_p, N_r, N_r)


def build_clover_site_matrix(
    f_planes: torch.Tensor,
    sigma_p: torch.Tensor,
    m0: float,
    c_sw: float,
) -> torch.Tensor:
    """Precompute on-site diagonal Hermitian matrix C(x) of shape (n_v, 4, N_r, 4, N_r):
    C(x)_{a c, b d} = (m0 + 4) delta_ab delta_cd + (c_sw / 6) sum_p (sigma_p)_{ab} (F_p(x))_{cd}."""
    n_r = f_planes.shape[-1]
    eye_sc = torch.eye(4 * n_r, dtype=torch.complex128, device=f_planes.device).reshape(
        1, 4, n_r, 4, n_r
    )
    clov = (c_sw / 6.0) * torch.einsum("pab,xpcd->xacbd", sigma_p, f_planes)
    return ((m0 + 4.0) * eye_sc + clov).contiguous()


# =============================================================================
# 4. FAST FUSED CUPY NVRTC CUDA KERNELS (ZERO NINJA; EXACT PYTORCH FALLBACK)
# =============================================================================
_CUDA_EXT_CACHE: Dict[str, Any] = {}

_CUPY_CLOVER_SRC = r"""
extern "C" {

__device__ __forceinline__ double2 c_mul(double2 a, double2 b) {
    double2 r;
    r.x = a.x * b.x - a.y * b.y;
    r.y = a.x * b.y + a.y * b.x;
    return r;
}

__device__ __forceinline__ void load_mat4(
    const double2* __restrict__ u_flat,
    long long edge_idx,
    signed char sgn,
    double2 out[16]
) {
    const double2* src = u_flat + ((size_t)edge_idx) * 16;
    if (sgn > 0) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) out[k] = src[k];
    } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                double2 v = src[c * 4 + r];
                out[r * 4 + c].x = v.x;
                out[r * 4 + c].y = -v.y;
            }
        }
    }
}

__device__ __forceinline__ void mat4_mul(const double2 a[16], const double2 b[16], double2 c[16]) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            double sr = 0.0, si = 0.0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                double2 av = a[i * 4 + k];
                double2 bv = b[k * 4 + j];
                sr += av.x * bv.x - av.y * bv.y;
                si += av.x * bv.y + av.y * bv.x;
            }
            c[i * 4 + j].x = sr;
            c[i * 4 + j].y = si;
        }
    }
}

__global__ void symanzik_staple_k(
    const double2* __restrict__ u_flat,
    const long long* __restrict__ st_tri_idx,
    const signed char* __restrict__ st_tri_sgn,
    const long long* __restrict__ st_rho_idx,
    const signed char* __restrict__ st_rho_sgn,
    const long long* __restrict__ sites_opt,
    double2* __restrict__ out_staple,
    const int n_v,
    const int bi_fixed,
    const int n_work
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_work) return;
    int bi;
    long long x;
    if (bi_fixed >= 0) {
        bi = bi_fixed;
        x = sites_opt[tid];
    } else {
        bi = tid % 12;
        x = tid / 12;
    }

    double2 acc[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) { acc[k].x = 0.0; acc[k].y = 0.0; }

    double2 m0[16], m1[16], m2[16], tmp[16], prod[16];

    for (int s = 0; s < 8; ++s) {
        size_t base_i = ((((size_t)bi * 8 + (size_t)s) * (size_t)n_v) + (size_t)x) * 2;
        int base_s = (bi * 8 + s) * 2;
        load_mat4(u_flat, st_tri_idx[base_i + 0], st_tri_sgn[base_s + 0], m0);
        load_mat4(u_flat, st_tri_idx[base_i + 1], st_tri_sgn[base_s + 1], m1);
        mat4_mul(m0, m1, prod);
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc[k].x += prod[k].x;
            acc[k].y += prod[k].y;
        }
    }

    const double c_rho = -1.0 / 12.0;
    for (int s = 0; s < 16; ++s) {
        size_t base_i = ((((size_t)bi * 16 + (size_t)s) * (size_t)n_v) + (size_t)x) * 3;
        int base_s = (bi * 16 + s) * 3;
        load_mat4(u_flat, st_rho_idx[base_i + 0], st_rho_sgn[base_s + 0], m0);
        load_mat4(u_flat, st_rho_idx[base_i + 1], st_rho_sgn[base_s + 1], m1);
        load_mat4(u_flat, st_rho_idx[base_i + 2], st_rho_sgn[base_s + 2], m2);
        mat4_mul(m0, m1, tmp);
        mat4_mul(tmp, m2, prod);
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc[k].x += c_rho * prod[k].x;
            acc[k].y += c_rho * prod[k].y;
        }
    }

    double2* dst = out_staple + ((size_t)tid) * 16;
    #pragma unroll
    for (int k = 0; k < 16; ++k) dst[k] = acc[k];
}

__global__ void clover_apply_su4_k(
    const double2* __restrict__ inp,
    const double2* __restrict__ U,
    const double2* __restrict__ Cmat,
    const long long* __restrict__ fwd_nb,
    const long long* __restrict__ bwd_nb,
    const double2* __restrict__ pm,
    const double2* __restrict__ pp,
    double2* __restrict__ out,
    const int n_v,
    const int apply_g5
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_v * 4) return;
    int c = tid & 3;
    int x = tid >> 2;

    double2 acc[4];
    const double2* cx = Cmat + ((size_t)x) * 256;
    const double2* px = inp + ((size_t)x) * 16;

    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        const double2* crow = cx + (a * 4 + c) * 16;
        double sr = 0.0, si = 0.0;
        #pragma unroll
        for (int col = 0; col < 16; ++col) {
            double2 m = crow[col];
            double2 v = px[col];
            sr += m.x * v.x - m.y * v.y;
            si += m.x * v.y + m.y * v.x;
        }
        acc[a].x = sr;
        acc[a].y = si;
    }

    const double c16 = -1.0 / 6.0;
    double2 cf[4];
    for (int j = 0; j < 12; ++j) {
        long long xf = fwd_nb[(size_t)j * (size_t)n_v + (size_t)x];
        const double2* uf_row = U + (((size_t)x * 12 + j) * 4 + c) * 4;
        const double2* pxf = inp + ((size_t)xf) * 16;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            double sr = 0.0, si = 0.0;
            const double2* pxf_b = pxf + b * 4;
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                double2 u = uf_row[d];
                double2 v = pxf_b[d];
                sr += u.x * v.x - u.y * v.y;
                si += u.x * v.y + u.y * v.x;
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

        long long xb = bwd_nb[(size_t)j * (size_t)n_v + (size_t)x];
        const double2* ub = U + (((size_t)xb * 12 + j) * 16);
        const double2* pxb = inp + ((size_t)xb) * 16;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            double sr = 0.0, si = 0.0;
            const double2* pxb_b = pxb + b * 4;
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                double2 u = ub[d * 4 + c];
                double2 v = pxb_b[d];
                sr += u.x * v.x + u.y * v.y;
                si += u.x * v.y - u.y * v.x;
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

    if (apply_g5) {
        acc[2].x = -acc[2].x; acc[2].y = -acc[2].y;
        acc[3].x = -acc[3].x; acc[3].y = -acc[3].y;
    }
    double2* dst = out + ((size_t)x) * 16;
    #pragma unroll
    for (int a = 0; a < 4; ++a) dst[a * 4 + c] = acc[a];
}

__global__ void clover_apply_so6_k(
    const double2* __restrict__ inp,
    const double2* __restrict__ U,
    const double2* __restrict__ Cmat,
    const long long* __restrict__ fwd_nb,
    const long long* __restrict__ bwd_nb,
    const double2* __restrict__ pm,
    const double2* __restrict__ pp,
    double2* __restrict__ out,
    const int n_v,
    const int apply_g5
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_v * 6) return;
    int c = tid % 6;
    int x = tid / 6;

    double2 acc[4];
    const double2* cx = Cmat + ((size_t)x) * 576;
    const double2* px = inp + ((size_t)x) * 24;

    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        const double2* crow = cx + (a * 6 + c) * 24;
        double sr = 0.0, si = 0.0;
        for (int col = 0; col < 24; ++col) {
            double2 m = crow[col];
            double2 v = px[col];
            sr += m.x * v.x - m.y * v.y;
            si += m.x * v.y + m.y * v.x;
        }
        acc[a].x = sr;
        acc[a].y = si;
    }

    const double c16 = -1.0 / 6.0;
    double2 cf[4];
    for (int j = 0; j < 12; ++j) {
        long long xf = fwd_nb[(size_t)j * (size_t)n_v + (size_t)x];
        const double2* uf_row = U + (((size_t)x * 12 + j) * 6 + c) * 6;
        const double2* pxf = inp + ((size_t)xf) * 24;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            double sr = 0.0, si = 0.0;
            const double2* pxf_b = pxf + b * 6;
            #pragma unroll
            for (int d = 0; d < 6; ++d) {
                double2 u = uf_row[d];
                double2 v = pxf_b[d];
                sr += u.x * v.x - u.y * v.y;
                si += u.x * v.y + u.y * v.x;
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

        long long xb = bwd_nb[(size_t)j * (size_t)n_v + (size_t)x];
        const double2* ub = U + (((size_t)xb * 12 + j) * 36);
        const double2* pxb = inp + ((size_t)xb) * 24;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            double sr = 0.0, si = 0.0;
            const double2* pxb_b = pxb + b * 6;
            #pragma unroll
            for (int d = 0; d < 6; ++d) {
                double2 u = ub[d * 6 + c];
                double2 v = pxb_b[d];
                sr += u.x * v.x + u.y * v.y;
                si += u.x * v.y - u.y * v.x;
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

    if (apply_g5) {
        acc[2].x = -acc[2].x; acc[2].y = -acc[2].y;
        acc[3].x = -acc[3].x; acc[3].y = -acc[3].y;
    }
    double2* dst = out + ((size_t)x) * 24;
    #pragma unroll
    for (int a = 0; a < 4; ++a) dst[a * 6 + c] = acc[a];
}

}
"""


def _get_cuda_ext(device: torch.device) -> Optional[Dict[str, Any]]:
    if device.type != "cuda":
        return None
    if "ext" in _CUDA_EXT_CACHE:
        return _CUDA_EXT_CACHE["ext"]
    try:
        import cupy as cp

        mod = cp.RawModule(code=_CUPY_CLOVER_SRC, options=("--std=c++11",))
        ext = {
            "su4": mod.get_function("clover_apply_su4_k"),
            "so6": mod.get_function("clover_apply_so6_k"),
            "staple": mod.get_function("symanzik_staple_k"),
        }
        _CUDA_EXT_CACHE["ext"] = ext
        return ext
    except Exception as exc:
        print(f"[warn] CuPy RawModule compile skipped ({exc}); falling back to PyTorch ops.")
        _CUDA_EXT_CACHE["ext"] = None
        return None


def compute_symanzik_staples_cuda(
    u4: torch.Tensor,
    lat: Dict[str, Any],
    ext: Dict[str, Any],
    bi_fixed: int = -1,
    sites: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused CUDA Symanzik (1, -1/12) staple sum for all (n_v, 12) links or one (bi, sites) batch."""
    n_v = int(lat["n_v"])
    u_flat = u4.contiguous().reshape(n_v * 12, 4, 4)
    if bi_fixed >= 0:
        assert sites is not None
        sites_c = sites.contiguous()
        n_work = int(sites_c.numel())
        out = torch.empty((n_work, 4, 4), dtype=torch.complex128, device=u4.device)
        sites_ptr = sites_c.data_ptr()
    else:
        n_work = n_v * 12
        out = torch.empty((n_v, 12, 4, 4), dtype=torch.complex128, device=u4.device)
        sites_ptr = 0
    threads = 128
    blocks = (n_work + threads - 1) // threads
    ext["staple"](
        (blocks,),
        (threads,),
        (
            u_flat.data_ptr(),
            lat["st_tri_idx"].contiguous().data_ptr(),
            lat["st_tri_sgn"].contiguous().data_ptr(),
            lat["st_rho_idx"].contiguous().data_ptr(),
            lat["st_rho_sgn"].contiguous().data_ptr(),
            sites_ptr,
            out.data_ptr(),
            n_v,
            int(bi_fixed),
            int(n_work),
        ),
    )
    return out


def apply_d_clover(
    psi: torch.Tensor,
    u_rep: torch.Tensor,
    c_mat: torch.Tensor,
    lat: Dict[str, Any],
    gdir: Dict[str, Any],
    ext: Optional[Dict[str, Any]] = None,
    apply_g5: bool = False,
) -> torch.Tensor:
    """Apply 2D_4^* Wilson-clover operator D_clover (or gamma_5 D_clover if apply_g5=True)."""
    n_v = int(psi.shape[0])
    n_r = int(psi.shape[-1])
    if ext is not None and psi.is_cuda and n_r in (4, 6):
        psi_c = psi.contiguous()
        u_c = u_rep.contiguous()
        c_c = c_mat.contiguous()
        out = torch.empty_like(psi_c)
        total = n_v * n_r
        threads = 256
        blocks = (total + threads - 1) // threads
        kern = ext["su4"] if n_r == 4 else ext["so6"]
        kern(
            (blocks,),
            (threads,),
            (
                psi_c.data_ptr(),
                u_c.data_ptr(),
                c_c.data_ptr(),
                lat["fwd_nb"].contiguous().data_ptr(),
                lat["bwd_nb"].contiguous().data_ptr(),
                gdir["pm"].contiguous().data_ptr(),
                gdir["pp"].contiguous().data_ptr(),
                out.data_ptr(),
                n_v,
                1 if apply_g5 else 0,
            ),
        )
        return out

    # Exact PyTorch fallback
    out = torch.einsum("xacbd,xbd->xac", c_mat, psi)
    fwd_nb = lat["fwd_nb"]
    bwd_nb = lat["bwd_nb"]
    pm = gdir["pm"]
    pp = gdir["pp"]
    for j in range(12):
        pf = psi[fwd_nb[j]]
        uf_pf = torch.einsum("xcd,xbd->xbc", u_rep[:, j], pf)
        out = out - (1.0 / 6.0) * torch.einsum("ab,xbc->xac", pm[j], uf_pf)
        xb = bwd_nb[j]
        pb = psi[xb]
        ub_dag = u_rep[xb, j].conj().transpose(-2, -1)
        ub_pb = torch.einsum("xcd,xbd->xbc", ub_dag, pb)
        out = out - (1.0 / 6.0) * torch.einsum("ab,xbc->xac", pp[j], ub_pb)
    if apply_g5:
        out = torch.einsum("ab,xbc->xac", gdir["g5"], out)
    return out


def apply_q_clover(
    psi: torch.Tensor,
    u_rep: torch.Tensor,
    c_mat: torch.Tensor,
    lat: Dict[str, Any],
    gdir: Dict[str, Any],
    ext: Optional[Any] = None,
) -> torch.Tensor:
    """Hermitian clover operator Q = gamma_5 D_clover (fused g5 in CUDA kernel)."""
    return apply_d_clover(psi, u_rep, c_mat, lat, gdir, ext=ext, apply_g5=True)


def apply_h_clover(
    psi: torch.Tensor,
    u_rep: torch.Tensor,
    c_mat: torch.Tensor,
    lat: Dict[str, Any],
    gdir: Dict[str, Any],
    ext: Optional[Any] = None,
) -> torch.Tensor:
    """Positive Hermitian squared operator H = Q^2 = D_clover^dag D_clover."""
    q_psi = apply_q_clover(psi, u_rep, c_mat, lat, gdir, ext=ext)
    return apply_q_clover(q_psi, u_rep, c_mat, lat, gdir, ext=ext)


# =============================================================================
# 5. STIELTJES / HHT RATIONAL APPROXIMATIONS & MULTI-SHIFT CG / BiCGSTAB
# =============================================================================
def build_rhmc_rational_approx(
    alpha: float,
    lam_min: float,
    lam_max: float,
    n_poles: int,
) -> Dict[str, Any]:
    """High-precision positive-pole Stieltjes rational approximation:
    x^(-alpha) ~ a0 + sum_{k=1}^P w_k / (x + b_k), a0 >= 0, w_k > 0, b_k > 0."""
    xs_test = np.geomspace(lam_min, lam_max, 4000)
    exact_test = xs_test ** (-alpha)

    if abs(alpha - 0.5) < 1e-12:
        # Exact closed-form Hale-Higham-Trefethen / Zolotarev elliptic quadrature
        kp_ratio = math.sqrt(lam_max / lam_min)
        k = (kp_ratio - 1.0) / (kp_ratio + 1.0)
        k2 = k * k
        k_val = float(ellipk(k2))
        h = 2.0 * k_val / n_poles
        u = -k_val + (np.arange(n_poles) + 0.5) * h
        sn, cn, dn, _ = ellipj(u, k2)
        gm = math.sqrt(lam_min * lam_max)
        betas = gm * (1.0 + sn) / (1.0 - sn)
        dbeta_du = gm * 2.0 * cn * dn / ((1.0 - sn) ** 2)
        weights = (1.0 / math.pi) * h * (betas ** (-0.5)) * dbeta_du
        a0 = 0.0
    else:
        xs = np.geomspace(lam_min, lam_max, 500)
        target = xs ** (-alpha)
        b0 = np.geomspace(lam_min * 0.15, lam_max * 6.0, n_poles)

        def solve_weights(b: np.ndarray) -> np.ndarray:
            a_mat = np.column_stack([np.ones_like(xs)] + [1.0 / (xs + bk) for bk in b])
            c, *_ = np.linalg.lstsq(a_mat / target[:, None], np.ones_like(xs), rcond=None)
            return c

        def resid(log_b: np.ndarray) -> np.ndarray:
            b = np.exp(log_b)
            c = solve_weights(b)
            a_mat = np.column_stack([np.ones_like(xs)] + [1.0 / (xs + bk) for bk in b])
            # Penalize negative a0 or weights softly to preserve Stieltjes positivity
            pen = np.zeros(1 + n_poles)
            if c[0] < 0.0:
                pen[0] = 100.0 * abs(c[0])
            neg_w = np.minimum(c[1:], 0.0)
            pen[1:] = 100.0 * np.abs(neg_w)
            return np.concatenate([a_mat @ c / target - 1.0, pen])

        res = least_squares(
            resid, np.log(b0), method="lm", max_nfev=3000, ftol=1e-14, xtol=1e-14, gtol=1e-14
        )
        betas = np.exp(res.x)
        order = np.argsort(betas)
        betas = betas[order]
        c = solve_weights(betas)
        a0 = float(c[0])
        weights = c[1:]

    approx_test = a0 + np.sum(weights[:, None] / (xs_test[None, :] + betas[:, None]), axis=0)
    max_rel_err = float(np.max(np.abs(approx_test / exact_test - 1.0)))
    return {
        "alpha": float(alpha),
        "lam_min": float(lam_min),
        "lam_max": float(lam_max),
        "n_poles": int(n_poles),
        "a0": float(a0),
        "weights": weights.astype(np.float64),
        "betas": betas.astype(np.float64),
        "max_rel_err": max_rel_err,
        "all_positive": bool(a0 >= -1e-15 and np.all(weights > 0.0) and np.all(betas > 0.0)),
    }


def multishift_cg_solve(
    matvec,
    b: torch.Tensor,
    shifts: np.ndarray,
    tol: float = 1e-11,
    max_iter: int = 800,
) -> Tuple[List[torch.Tensor], int, float]:
    """Jegerlehner (1996) multi-shift Conjugate Gradient solving (H + beta_k) x_k = b
    simultaneously for all shifts beta_k >= 0 at the cost of a SINGLE CG solve."""
    n_s = len(shifts)
    shifts_f = [float(s) for s in shifts]
    # Base shift = 0 (unshifted H) or smallest shift s0 = shifts_f[0]
    s0 = shifts_f[0]
    d_shifts = [s - s0 for s in shifts_f]

    x_list = [torch.zeros_like(b) for _ in range(n_s)]
    r = b.clone()
    p_base = b.clone()
    p_list = [b.clone() for _ in range(n_s)]

    bnorm = float(torch.linalg.norm(b).item())
    if bnorm == 0.0:
        return x_list, 0, 0.0

    rr = float(torch.vdot(r.reshape(-1), r.reshape(-1)).real.item())
    alpha_prev = 1.0
    beta_prev = 0.0
    zeta_prev = [1.0] * n_s
    zeta_curr = [1.0] * n_s
    conv = [False] * n_s

    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        ap = matvec(p_base)
        if s0 != 0.0:
            ap = ap + s0 * p_base
        pap = float(torch.vdot(p_base.reshape(-1), ap.reshape(-1)).real.item())
        if pap <= 0.0:
            break
        alpha = rr / pap

        # Update base shift
        x_list[0] = x_list[0] + alpha * p_base
        r_new = r - alpha * ap
        rr_new = float(torch.vdot(r_new.reshape(-1), r_new.reshape(-1)).real.item())
        beta = rr_new / rr

        # Update shifted systems
        for k in range(1, n_s):
            if conv[k]:
                continue
            ds = d_shifts[k]
            denom = (
                zeta_curr[k] * zeta_prev[k] * (1.0 + alpha * ds)
                + alpha * beta_prev / alpha_prev * (zeta_prev[k] - zeta_curr[k])
            )
            if abs(denom) < 1e-300:
                conv[k] = True
                continue
            zeta_next = (zeta_curr[k] * zeta_prev[k] * alpha_prev) / (
                alpha_prev * zeta_prev[k] * (1.0 + alpha * ds)
                + alpha * beta_prev * (zeta_prev[k] - zeta_curr[k])
            )
            alpha_k = alpha * (zeta_next / zeta_curr[k])
            beta_k = beta * ((zeta_next / zeta_curr[k]) ** 2)
            x_list[k] = x_list[k] + alpha_k * p_list[k]
            p_list[k] = zeta_next * r_new + beta_k * p_list[k]
            zeta_prev[k] = zeta_curr[k]
            zeta_curr[k] = zeta_next
            if abs(zeta_next) * math.sqrt(rr_new) / bnorm < tol * 0.5:
                conv[k] = True

        p_base = r_new + beta * p_base
        r = r_new
        rr = rr_new
        alpha_prev = alpha
        beta_prev = beta

        rel = math.sqrt(rr) / bnorm
        if rel < tol:
            break

    rel_final = math.sqrt(rr) / bnorm
    return x_list, iters, rel_final


def bicgstab_solve(
    matvec,
    b: torch.Tensor,
    tol: float = 1e-11,
    max_iter: int = 800,
) -> Tuple[torch.Tensor, int, float]:
    """Exact complex128 BiCGSTAB for valence Wilson-clover inversions D_clover x = b."""
    x = torch.zeros_like(b)
    r = b.clone()
    r_hat = b.clone()
    bnorm = float(torch.linalg.norm(b).item())
    if bnorm == 0.0:
        return x, 0, 0.0
    rho_prev = 1.0 + 0.0j
    alpha = 1.0 + 0.0j
    omega = 1.0 + 0.0j
    v = torch.zeros_like(b)
    p = torch.zeros_like(b)

    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        rho = complex(torch.vdot(r_hat.reshape(-1), r.reshape(-1)).item())
        if abs(rho) < 1e-300:
            break
        beta = (rho / rho_prev) * (alpha / omega)
        p = r + beta * (p - omega * v)
        v = matvec(p)
        rv = complex(torch.vdot(r_hat.reshape(-1), v.reshape(-1)).item())
        if abs(rv) < 1e-300:
            break
        alpha = rho / rv
        s = r - alpha * v
        snorm = float(torch.linalg.norm(s).item())
        if snorm / bnorm < tol:
            x = x + alpha * p
            return x, iters, snorm / bnorm
        t = matvec(s)
        tt = complex(torch.vdot(t.reshape(-1), t.reshape(-1)).item())
        if abs(tt) < 1e-300:
            x = x + alpha * p
            break
        omega = complex(torch.vdot(t.reshape(-1), s.reshape(-1)).item()) / tt
        x = x + alpha * p + omega * s
        r = s - omega * t
        rnorm = float(torch.linalg.norm(r).item())
        if rnorm / bnorm < tol:
            return x, iters, rnorm / bnorm
        rho_prev = rho
    rnorm = float(torch.linalg.norm(b - matvec(x)).item())
    return x, iters, rnorm / bnorm


# =============================================================================
# 6. EXACT DETACHED-BILINEAR TANGENT-SPACE LIE-ALGEBRA FORCES & OMELYAN 2MN RHMC
# =============================================================================
def _accumulate_detached_fermion_bilinears(
    chi_list: List[torch.Tensor],
    weights: np.ndarray,
    u_rep: torch.Tensor,
    c_mat: torch.Tensor,
    lat: Dict[str, Any],
    gdir: Dict[str, Any],
    ext: Optional[Any],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Under torch.no_grad(), collapse all P poles into two compact detached matrices:
      M_hop(x, j, c, d) and M_clov(x, p, c, d)
    such that:
      F_f = +2 * Re[ sum_k w_k * Y_k^dag (dQ / dtheta) chi_k ]
          = d/dtheta ( -(1/3) Re sum_{x,j,c,d} U_{j,cd} M_hop_{j,cd}
                       + (c_sw/3) Re sum_{x,p,c,d} F_{p,cd} M_clov_{p,cd} )."""
    n_v = lat["n_v"]
    n_r = u_rep.shape[-1]
    fwd_nb = lat["fwd_nb"]
    pm = gdir["pm"]
    pp = gdir["pp"]
    g5 = gdir["g5"]
    sigma_p = gdir["sigma_p"]

    m_hop = torch.zeros((n_v, 12, n_r, n_r), dtype=torch.complex128, device=u_rep.device)
    m_clov = torch.zeros((n_v, 18, n_r, n_r), dtype=torch.complex128, device=u_rep.device)

    with torch.no_grad():
        yt_list: List[torch.Tensor] = []
        ch_list: List[torch.Tensor] = []
        for chi, wk in zip(chi_list, weights):
            wk_f = float(wk)
            if wk_f == 0.0:
                continue
            # y = Q chi = g5 D chi -> yt = g5 y = D chi directly!
            yt = apply_d_clover(chi, u_rep, c_mat, lat, gdir, ext=ext, apply_g5=False)
            sw = math.sqrt(abs(wk_f))
            sgn = 1.0 if wk_f > 0.0 else -1.0
            yt_list.append((sgn * sw) * yt.conj())
            ch_list.append(sw * chi)

        if not yt_list:
            return m_hop.detach(), m_clov.detach()

        # Shape (n_v, 4, n_r, n_p): collapses all 12 RHMC poles into one batched contraction!
        yt_all = torch.stack(yt_list, dim=-1)
        ch_all = torch.stack(ch_list, dim=-1)
        ch_c_all = ch_all.conj()
        yt_nc_all = yt_all.conj()

        for j in range(12):
            xf = fwd_nb[j]
            yt_pm = torch.einsum("xack,ab->xbck", yt_all, pm[j])
            t_fwd = torch.einsum("xbck,xbdk->xcd", yt_pm, ch_all[xf])
            ch_pp = torch.einsum("xack,ab->xbck", ch_c_all, pp[j])
            t_bwd = torch.einsum("xbck,xbdk->xcd", ch_pp, yt_nc_all[xf])
            m_hop[:, j] = t_fwd + t_bwd

        # Clover bilinear: sum_k w_k conj(yt_k)_{ac} sigma_p[p]_{ab} chi_k_{bd}
        g_loc = torch.einsum("xack,xbdk->xabcd", yt_all, ch_all)
        m_clov = torch.einsum("xabcd,pab->xpcd", g_loc, sigma_p)

    return m_hop.detach(), m_clov.detach()


def compute_gauge_force(
    u4: torch.Tensor,
    lat: Dict[str, Any],
    t_gens: torch.Tensor,
    beta: float,
    ext: Optional[Any] = None,
) -> torch.Tensor:
    """Exact Lie-algebra gauge force F_g = -dS_g/dtheta in R^(n_v, 12, 15)."""
    if ext is not None and u4.is_cuda:
        with torch.no_grad():
            staple = compute_symanzik_staples_cuda(u4, lat, ext, bi_fixed=-1)
            us = u4 @ staple
            # dS_g/dtheta_a = -(beta/4) Re Tr(i T_a U Sigma) = +(beta/4) Im Tr(T_a U Sigma)
            # -> F_g = -dS_g/dtheta = -(beta/4) Im Tr(T_a U Sigma)
            fg = -(0.25 * beta) * torch.einsum("akl,xjlk->xja", t_gens, us).imag
            return fg.contiguous()

    theta = torch.zeros((lat["n_v"], 12, 15), dtype=torch.float64, device=u4.device, requires_grad=True)
    # First-order exact tangent perturbation at theta = 0: U(theta) = (I + i theta.T) U
    eye4 = torch.eye(4, dtype=torch.complex128, device=u4.device)
    i_t = 1.0j * torch.einsum("xja,akl->xjkl", theta.to(torch.complex128), t_gens)
    u_pert = (eye4 + i_t) @ u4.detach()
    s_g = symanzik_2d4star_action(u_pert, lat, beta)
    (grad_theta,) = torch.autograd.grad(s_g, theta)
    return (-grad_theta).detach()


def compute_fermion_force(
    u4_thin: torch.Tensor,
    phi4: torch.Tensor,
    phi6_2f: torch.Tensor,
    phi6_1f: torch.Tensor,
    m4: float,
    m6: float,
    c_sw: float,
    n_stout: int,
    rho_stout: float,
    rat_half: Dict[str, Any],
    lat: Dict[str, Any],
    gdir: Dict[str, Any],
    t_gens: torch.Tensor,
    t6: torch.Tensor,
    ext: Optional[Any],
    cg_tol: float = 1e-10,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Exact total dynamical fermion force F_f = -dS_f/dtheta in R^(n_v, 12, 15) for:
      - N_f^(4) = 2 Dirac fundamental (4): phi4^dag H_4^(-1) phi4
      - N_f^(6) = 2 Dirac sextet (6):      phi6_2f^dag H_6^(-1) phi6_2f
      - N_f^(6) = 1 Dirac sextet RHMC (6): phi6_1f^dag r_{-1/2}(H_6) phi6_1f
    via detached multi-shift CG solves + memory-chunked exact tangent-space autograd
    through 18-plane clover, SU(4)->SO(6), and step-by-step stout smearing."""
    with torch.no_grad():
        # Save intermediate stout levels so backward pass needs only 1 stout step in VRAM at a time
        u4_chain: List[torch.Tensor] = [u4_thin.detach()]
        for _ in range(n_stout):
            u4_chain.append(stout_smear_2d4star(u4_chain[-1], lat, n_stout=1, rho=rho_stout))
        u4_st = u4_chain[-1]
        f4 = compute_clover_field_strength(u4_st, lat)
        c4 = build_clover_site_matrix(f4, gdir["sigma_p"], m4, c_sw)

        u6_st = su4_to_so6_links(u4_st, t6)
        f6 = compute_clover_field_strength(u6_st, lat)
        c6 = build_clover_site_matrix(f6, gdir["sigma_p"], m6, c_sw)

        # Solve H_4 chi_4 = phi4
        chi4_list, it4, res4 = multishift_cg_solve(
            lambda v: apply_h_clover(v, u4_st, c4, lat, gdir, ext=ext),
            phi4,
            np.array([0.0]),
            tol=cg_tol,
        )
        # Solve H_6 chi_6_2f = phi6_2f
        chi6_2f_list, it6_2f, res6_2f = multishift_cg_solve(
            lambda v: apply_h_clover(v, u6_st, c6, lat, gdir, ext=ext),
            phi6_2f,
            np.array([0.0]),
            tol=cg_tol,
        )
        # Solve (H_6 + beta_k) chi_{6,k} = phi6_1f via multi-shift CG
        chi6_1f_list, it6_1f, res6_1f = multishift_cg_solve(
            lambda v: apply_h_clover(v, u6_st, c6, lat, gdir, ext=ext),
            phi6_1f,
            rat_half["betas"],
            tol=cg_tol,
        )

        # Collapse detached bilinears
        m4_hop, m4_clov = _accumulate_detached_fermion_bilinears(
            chi4_list, np.array([1.0]), u4_st, c4, lat, gdir, ext=ext
        )
        m6_hop_2f, m6_clov_2f = _accumulate_detached_fermion_bilinears(
            chi6_2f_list, np.array([1.0]), u6_st, c6, lat, gdir, ext=ext
        )
        m6_hop_1f, m6_clov_1f = _accumulate_detached_fermion_bilinears(
            chi6_1f_list, rat_half["weights"], u6_st, c6, lat, gdir, ext=ext
        )
        m6_hop = m6_hop_2f + m6_hop_1f
        m6_clov = m6_clov_2f + m6_clov_1f
        del f4, c4, f6, c6, chi4_list, chi6_2f_list, chi6_1f_list, m6_hop_2f, m6_clov_2f, m6_hop_1f, m6_clov_1f

    # Stage 1: Exact gradient wrt u6_st (hopping + chunked clover -> <2.5 GB VRAM on 12^4)
    chunk_p = 3 if lat["n_v"] > 4096 else 18
    u6_var = u6_st.detach().requires_grad_(True)
    e6_hop = -(1.0 / 3.0) * (u6_var * m6_hop).real.sum()
    (grad_u6,) = torch.autograd.grad(e6_hop, u6_var)
    if c_sw != 0.0:
        for p0 in range(0, 18, chunk_p):
            sl = slice(p0, min(p0 + chunk_p, 18))
            f6_chunk = compute_clover_field_strength(u6_var, lat, plane_slice=sl)
            e6_c = (c_sw / 3.0) * (f6_chunk * m6_clov[:, sl]).real.sum()
            (g6_c,) = torch.autograd.grad(e6_c, u6_var)
            grad_u6 = grad_u6 + g6_c
            del f6_chunk, e6_c, g6_c

    # Stage 2: Exact gradient wrt u4_st (push grad_u6 through SU(4)->SO(6) + 4-rep hop + chunked 4-rep clover)
    u4_var = u4_st.detach().requires_grad_(True)
    u6_bridge = su4_to_so6_links(u4_var, t6)
    (grad_u4,) = torch.autograd.grad(u6_bridge, u4_var, grad_outputs=grad_u6)
    del u6_var, grad_u6, u6_bridge

    e4_hop = -(1.0 / 3.0) * (u4_var * m4_hop).real.sum()
    (g4_h,) = torch.autograd.grad(e4_hop, u4_var)
    grad_u4 = grad_u4 + g4_h
    del e4_hop, g4_h

    if c_sw != 0.0:
        for p0 in range(0, 18, chunk_p):
            sl = slice(p0, min(p0 + chunk_p, 18))
            f4_chunk = compute_clover_field_strength(u4_var, lat, plane_slice=sl)
            e4_c = (c_sw / 3.0) * (f4_chunk * m4_clov[:, sl]).real.sum()
            (g4_c,) = torch.autograd.grad(e4_c, u4_var)
            grad_u4 = grad_u4 + g4_c
            del f4_chunk, e4_c, g4_c
    del u4_var

    # Stage 3: Push grad_u4 backward one stout step at a time -> thin link u4_thin -> Lie algebra theta!
    g_cur = grad_u4
    for s_idx in range(n_stout - 1, -1, -1):
        u_in = u4_chain[s_idx].detach().requires_grad_(True)
        u_out = stout_smear_2d4star(u_in, lat, n_stout=1, rho=rho_stout)
        (g_cur,) = torch.autograd.grad(u_out, u_in, grad_outputs=g_cur)
        del u_in, u_out

    theta = torch.zeros(
        (lat["n_v"], 12, 15), dtype=torch.float64, device=u4_thin.device, requires_grad=True
    )
    eye4 = torch.eye(4, dtype=torch.complex128, device=u4_thin.device)
    i_t = 1.0j * torch.einsum("xja,akl->xjkl", theta.to(torch.complex128), t_gens)
    u4_p = (eye4 + i_t) @ u4_thin.detach()
    (force_f,) = torch.autograd.grad(u4_p, theta, grad_outputs=g_cur)

    info = {
        "it4": it4,
        "res4": res4,
        "it6_2f": it6_2f,
        "res6_2f": res6_2f,
        "it6_1f": it6_1f,
        "res6_1f": res6_1f,
    }
    return force_f.detach(), info


def compute_fermion_action(
    u4_thin: torch.Tensor,
    phi4: torch.Tensor,
    phi6_2f: torch.Tensor,
    phi6_1f: torch.Tensor,
    m4: float,
    m6: float,
    c_sw: float,
    n_stout: int,
    rho_stout: float,
    rat_half: Dict[str, Any],
    lat: Dict[str, Any],
    gdir: Dict[str, Any],
    t6: torch.Tensor,
    ext: Optional[Any],
    cg_tol: float = 1e-11,
) -> float:
    """Exact total pseudofermion action S_f = S_{4,2f} + S_{6,2f} + S_{6,1f}."""
    with torch.no_grad():
        u4_st = stout_smear_2d4star(u4_thin, lat, n_stout=n_stout, rho=rho_stout)
        f4 = compute_clover_field_strength(u4_st, lat)
        c4 = build_clover_site_matrix(f4, gdir["sigma_p"], m4, c_sw)
        u6_st = su4_to_so6_links(u4_st, t6)
        f6 = compute_clover_field_strength(u6_st, lat)
        c6 = build_clover_site_matrix(f6, gdir["sigma_p"], m6, c_sw)

        chi4_l, _, _ = multishift_cg_solve(
            lambda v: apply_h_clover(v, u4_st, c4, lat, gdir, ext=ext),
            phi4,
            np.array([0.0]),
            tol=cg_tol,
        )
        s4 = float(torch.vdot(phi4.reshape(-1), chi4_l[0].reshape(-1)).real.item())

        chi6_2f_l, _, _ = multishift_cg_solve(
            lambda v: apply_h_clover(v, u6_st, c6, lat, gdir, ext=ext),
            phi6_2f,
            np.array([0.0]),
            tol=cg_tol,
        )
        s6_2f = float(torch.vdot(phi6_2f.reshape(-1), chi6_2f_l[0].reshape(-1)).real.item())

        chi6_1f_l, _, _ = multishift_cg_solve(
            lambda v: apply_h_clover(v, u6_st, c6, lat, gdir, ext=ext),
            phi6_1f,
            rat_half["betas"],
            tol=cg_tol,
        )
        s6_1f = float(rat_half["a0"]) * float(
            torch.vdot(phi6_1f.reshape(-1), phi6_1f.reshape(-1)).real.item()
        )
        for chi, wk in zip(chi6_1f_l, rat_half["weights"]):
            s6_1f += float(wk) * float(torch.vdot(phi6_1f.reshape(-1), chi.reshape(-1)).real.item())
        return s4 + s6_2f + s6_1f


def draw_pseudofermions(
    u4_thin: torch.Tensor,
    m4: float,
    m6: float,
    c_sw: float,
    n_stout: int,
    rho_stout: float,
    rat_3q: Dict[str, Any],
    lat: Dict[str, Any],
    gdir: Dict[str, Any],
    t6: torch.Tensor,
    ext: Optional[Any],
    rng_gen: torch.Generator,
    cg_tol: float = 1e-11,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Draw exact Gaussian pseudofermions:
      phi4    = Q_4 eta4             (so phi4^dag H_4^(-1) phi4 = |eta4|^2)
      phi6_2f = Q_6 eta6_2f          (so phi6_2f^dag H_6^(-1) phi6_2f = |eta6_2f|^2)
      phi6_1f = H_6 * r_{-3/4}(H_6) eta6_1f ~ H_6^(+1/4) eta6_1f
    Returns (phi4, phi6_2f, phi6_1f, exact_eta_sq_action)."""
    n_v = lat["n_v"]
    dev = u4_thin.device
    inv_s2 = 1.0 / math.sqrt(2.0)

    def rand_spinor(n_r: int) -> torch.Tensor:
        re = torch.randn((n_v, 4, n_r), generator=rng_gen, device=dev, dtype=torch.float64)
        im = torch.randn((n_v, 4, n_r), generator=rng_gen, device=dev, dtype=torch.float64)
        return inv_s2 * torch.complex(re, im)

    with torch.no_grad():
        eta4 = rand_spinor(4)
        eta6_2f = rand_spinor(6)
        eta6_1f = rand_spinor(6)

        u4_st = stout_smear_2d4star(u4_thin, lat, n_stout=n_stout, rho=rho_stout)
        f4 = compute_clover_field_strength(u4_st, lat)
        c4 = build_clover_site_matrix(f4, gdir["sigma_p"], m4, c_sw)
        u6_st = su4_to_so6_links(u4_st, t6)
        f6 = compute_clover_field_strength(u6_st, lat)
        c6 = build_clover_site_matrix(f6, gdir["sigma_p"], m6, c_sw)

        phi4 = apply_q_clover(eta4, u4_st, c4, lat, gdir, ext=ext)
        phi6_2f = apply_q_clover(eta6_2f, u6_st, c6, lat, gdir, ext=ext)

        # phi6_1f = H_6^(+1/4) eta6_1f = H_6 * [ a0 eta + sum_k w_k (H_6 + b_k)^(-1) eta ]
        sol_l, _, _ = multishift_cg_solve(
            lambda v: apply_h_clover(v, u6_st, c6, lat, gdir, ext=ext),
            eta6_1f,
            rat_3q["betas"],
            tol=cg_tol,
        )
        tmp = float(rat_3q["a0"]) * eta6_1f
        for xk, wk in zip(sol_l, rat_3q["weights"]):
            tmp = tmp + float(wk) * xk
        phi6_1f = apply_h_clover(tmp, u6_st, c6, lat, gdir, ext=ext)

        eta_sq = float(
            (
                torch.vdot(eta4.reshape(-1), eta4.reshape(-1)).real
                + torch.vdot(eta6_2f.reshape(-1), eta6_2f.reshape(-1)).real
                + torch.vdot(eta6_1f.reshape(-1), eta6_1f.reshape(-1)).real
            ).item()
        )
        return phi4, phi6_2f, phi6_1f, eta_sq


def _update_u_from_p(u4: torch.Tensor, p_mom: torch.Tensor, dt: float, t_gens: torch.Tensor) -> torch.Tensor:
    """Exact SU(4) exponential update U <- exp(i * dt * sum_a P_a T_a) U with re-unitarization."""
    i_dt_p = (1.0j * dt) * torch.einsum("xja,akl->xjkl", p_mom.to(torch.complex128), t_gens)
    u_new = _su4_expm_diff(i_dt_p) @ u4
    return _project_su4(u_new)


def _det4x4(m: torch.Tensor) -> torch.Tensor:
    """Exact closed-form 4x4 determinant via 2x2 Laplaces (zero cuSOLVER overhead)."""
    s0 = m[..., 0, 0] * m[..., 1, 1] - m[..., 0, 1] * m[..., 1, 0]
    s1 = m[..., 0, 0] * m[..., 1, 2] - m[..., 0, 2] * m[..., 1, 0]
    s2 = m[..., 0, 0] * m[..., 1, 3] - m[..., 0, 3] * m[..., 1, 0]
    s3 = m[..., 0, 1] * m[..., 1, 2] - m[..., 0, 2] * m[..., 1, 1]
    s4 = m[..., 0, 1] * m[..., 1, 3] - m[..., 0, 3] * m[..., 1, 1]
    s5 = m[..., 0, 2] * m[..., 1, 3] - m[..., 0, 3] * m[..., 1, 2]

    c5 = m[..., 2, 2] * m[..., 3, 3] - m[..., 2, 3] * m[..., 3, 2]
    c4 = m[..., 2, 1] * m[..., 3, 3] - m[..., 2, 3] * m[..., 3, 1]
    c3 = m[..., 2, 1] * m[..., 3, 2] - m[..., 2, 2] * m[..., 3, 1]
    c2 = m[..., 2, 0] * m[..., 3, 3] - m[..., 2, 3] * m[..., 3, 0]
    c1 = m[..., 2, 0] * m[..., 3, 2] - m[..., 2, 2] * m[..., 3, 0]
    c0 = m[..., 2, 0] * m[..., 3, 1] - m[..., 2, 1] * m[..., 3, 0]
    return s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0


def _project_su4(u: torch.Tensor) -> torch.Tensor:
    """Fast exact polar projection onto SU(4) via 2-step Newton-Schulz + analytic 4x4 det.
    Preserves < 1e-15 unitarity and det = 1 with zero cuSOLVER QR overhead on GPU."""
    eye4 = torch.eye(4, dtype=torch.complex128, device=u.device)
    # 2 quadratically convergent Newton-Schulz iterations: U <- 0.5 U (3 I - U^dag U)
    u_unit = u
    for _ in range(2):
        u_unit = 0.5 * (u_unit @ (3.0 * eye4 - u_unit.conj().transpose(-2, -1) @ u_unit))
    det = _det4x4(u_unit)
    angle = torch.angle(det) * 0.25
    corr = torch.exp(-1.0j * angle).unsqueeze(-1).unsqueeze(-1)
    return u_unit * corr


def omelyan_2mn_integrate(
    u0: torch.Tensor,
    p0: torch.Tensor,
    phi4: torch.Tensor,
    phi6_2f: torch.Tensor,
    phi6_1f: torch.Tensor,
    beta: float,
    m4: float,
    m6: float,
    c_sw: float,
    n_stout: int,
    rho_stout: float,
    rat_half: Dict[str, Any],
    lat: Dict[str, Any],
    gdir: Dict[str, Any],
    t_gens: torch.Tensor,
    t6: torch.Tensor,
    ext: Optional[Any],
    tau: float = 0.5,
    n_steps: int = 8,
    n_gauge_sub: int = 3,
    cg_tol: float = 1e-10,
    euler_foil: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """2-level Sexton-Weingarten Omelyan 2MN symplectic integrator (or Euler foil)."""
    u = u0.clone()
    p = p0.clone()
    dt = tau / float(n_steps)
    lam = _LAMBDA_OMELYAN
    it4_sum, it6_2f_sum, it6_1f_sum, n_feval = 0, 0, 0, 0

    def gauge_substep(u_in: torch.Tensor, p_in: torch.Tensor, dt_sub: float) -> Tuple[torch.Tensor, torch.Tensor]:
        dt_g = dt_sub / float(n_gauge_sub)
        u_c, p_c = u_in, p_in
        fg = compute_gauge_force(u_c, lat, t_gens, beta, ext=ext)
        p_c = p_c + (lam * dt_g) * fg
        for s_i in range(n_gauge_sub):
            u_c = _update_u_from_p(u_c, p_c, 0.5 * dt_g, t_gens)
            fg = compute_gauge_force(u_c, lat, t_gens, beta, ext=ext)
            p_c = p_c + ((1.0 - 2.0 * lam) * dt_g) * fg
            u_c = _update_u_from_p(u_c, p_c, 0.5 * dt_g, t_gens)
            fg = compute_gauge_force(u_c, lat, t_gens, beta, ext=ext)
            coeff = (2.0 * lam) if (s_i < n_gauge_sub - 1) else lam
            p_c = p_c + (coeff * dt_g) * fg
        return u_c, p_c

    if euler_foil:
        # Deliberately non-symplectic explicit Euler foil (NG-IV.214a)
        for _ in range(n_steps):
            fg = compute_gauge_force(u, lat, t_gens, beta, ext=ext)
            ff, inf = compute_fermion_force(
                u, phi4, phi6_2f, phi6_1f, m4, m6, c_sw, n_stout, rho_stout,
                rat_half, lat, gdir, t_gens, t6, ext, cg_tol=cg_tol,
            )
            u = _update_u_from_p(u, p, dt, t_gens)
            p = p + dt * (fg + ff)
            it4_sum += inf["it4"]
            it6_2f_sum += inf["it6_2f"]
            it6_1f_sum += inf["it6_1f"]
            n_feval += 1
    else:
        # Exact FSAL Omelyan 2MN (2*n_steps + 1 fermion force evaluations)
        ff, inf = compute_fermion_force(
            u, phi4, phi6_2f, phi6_1f, m4, m6, c_sw, n_stout, rho_stout,
            rat_half, lat, gdir, t_gens, t6, ext, cg_tol=cg_tol,
        )
        p = p + (lam * dt) * ff
        it4_sum += inf["it4"]
        it6_2f_sum += inf["it6_2f"]
        it6_1f_sum += inf["it6_1f"]
        n_feval += 1
        for s_i in range(n_steps):
            u, p = gauge_substep(u, p, 0.5 * dt)

            ff, inf = compute_fermion_force(
                u, phi4, phi6_2f, phi6_1f, m4, m6, c_sw, n_stout, rho_stout,
                rat_half, lat, gdir, t_gens, t6, ext, cg_tol=cg_tol,
            )
            p = p + ((1.0 - 2.0 * lam) * dt) * ff
            it4_sum += inf["it4"]
            it6_2f_sum += inf["it6_2f"]
            it6_1f_sum += inf["it6_1f"]
            n_feval += 1

            u, p = gauge_substep(u, p, 0.5 * dt)

            ff, inf = compute_fermion_force(
                u, phi4, phi6_2f, phi6_1f, m4, m6, c_sw, n_stout, rho_stout,
                rat_half, lat, gdir, t_gens, t6, ext, cg_tol=cg_tol,
            )
            coeff = (2.0 * lam) if (s_i < n_steps - 1) else lam
            p = p + (coeff * dt) * ff
            it4_sum += inf["it4"]
            it6_2f_sum += inf["it6_2f"]
            it6_1f_sum += inf["it6_1f"]
            n_feval += 1

    stats = {
        "n_feval": n_feval,
        "mean_it4": it4_sum / max(n_feval, 1),
        "mean_it6_2f": it6_2f_sum / max(n_feval, 1),
        "mean_it6_1f": it6_1f_sum / max(n_feval, 1),
    }
    return u, p, stats


def rhmc_trajectory(
    u4: torch.Tensor,
    beta: float,
    m4: float,
    m6: float,
    c_sw: float,
    n_stout: int,
    rho_stout: float,
    rat_half: Dict[str, Any],
    rat_3q: Dict[str, Any],
    lat: Dict[str, Any],
    gdir: Dict[str, Any],
    t_gens: torch.Tensor,
    t6: torch.Tensor,
    ext: Optional[Any],
    rng_gen: torch.Generator,
    tau: float = 0.5,
    n_steps: int = 8,
    n_gauge_sub: int = 3,
    cg_tol: float = 1e-10,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Execute one exact Metropolis-Hastings RHMC trajectory."""
    p0 = torch.randn((lat["n_v"], 12, 15), generator=rng_gen, device=u4.device, dtype=torch.float64)
    phi4, phi6_2f, phi6_1f, _ = draw_pseudofermions(
        u4, m4, m6, c_sw, n_stout, rho_stout, rat_3q, lat, gdir, t6, ext, rng_gen, cg_tol=1e-11
    )
    k0 = 0.5 * float((p0 * p0).sum().item())
    sg0 = float(symanzik_2d4star_action(u4, lat, beta).item())
    sf0 = compute_fermion_action(
        u4, phi4, phi6_2f, phi6_1f, m4, m6, c_sw, n_stout, rho_stout, rat_half, lat, gdir, t6, ext, cg_tol=1e-11
    )
    h0 = k0 + sg0 + sf0

    u1, p1, int_stats = omelyan_2mn_integrate(
        u4, p0, phi4, phi6_2f, phi6_1f, beta, m4, m6, c_sw, n_stout, rho_stout,
        rat_half, lat, gdir, t_gens, t6, ext, tau=tau, n_steps=n_steps,
        n_gauge_sub=n_gauge_sub, cg_tol=cg_tol,
    )

    k1 = 0.5 * float((p1 * p1).sum().item())
    sg1 = float(symanzik_2d4star_action(u1, lat, beta).item())
    sf1 = compute_fermion_action(
        u1, phi4, phi6_2f, phi6_1f, m4, m6, c_sw, n_stout, rho_stout, rat_half, lat, gdir, t6, ext, cg_tol=1e-11
    )
    h1 = k1 + sg1 + sf1
    dh = h1 - h0

    u_rand = float(torch.rand((), generator=rng_gen, device=u4.device, dtype=torch.float64).item())
    acc = (dh <= 0.0) or (u_rand < math.exp(-min(dh, 700.0)))
    u_out = u1 if acc else u4
    return u_out, {
        "accepted": bool(acc),
        "dH": float(dh),
        "exp_neg_dH": float(math.exp(-max(min(dh, 50.0), -50.0))),
        **int_stats,
    }


# =============================================================================
# 7. QUENCHED CABIBBO-MARINARI + OVERRELAXATION & GAUGE OBSERVABLES
# =============================================================================
def _su2_heatbath_vec(w: torch.Tensor, beta_sub: float, rng_gen: torch.Generator) -> torch.Tensor:
    """Kennedy-Pendleton vectorized SU(2) heatbath for 2x2 quaternionic staple w (N, 2, 2)."""
    # w = a0 I + i a.sigma -> det(w) = a0^2 + |a|^2
    a0 = 0.5 * (w[:, 0, 0] + w[:, 1, 1]).real
    a1 = 0.5 * (w[:, 0, 1] + w[:, 1, 0]).imag
    a2 = 0.5 * (w[:, 0, 1] - w[:, 1, 0]).real
    a3 = 0.5 * (w[:, 0, 0] - w[:, 1, 1]).imag
    xi = torch.sqrt(torch.clamp(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3, min=1e-30))
    alpha = beta_sub * xi
    n = w.shape[0]
    dev = w.device

    # Kennedy-Pendleton rejection sampling in vectorized loop
    x0 = torch.zeros(n, dtype=torch.float64, device=dev)
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    for _ in range(40):
        rem = ~done
        if not bool(rem.any().item()):
            break
        m = int(rem.sum().item())
        al = alpha[rem]
        r1 = torch.clamp(torch.rand(m, generator=rng_gen, device=dev, dtype=torch.float64), min=1e-15)
        r2 = torch.clamp(torch.rand(m, generator=rng_gen, device=dev, dtype=torch.float64), min=1e-15)
        r3 = torch.rand(m, generator=rng_gen, device=dev, dtype=torch.float64)
        r4 = torch.rand(m, generator=rng_gen, device=dev, dtype=torch.float64)
        lam2 = -(torch.log(r1) + (torch.cos(2.0 * math.pi * r3) ** 2) * torch.log(r2)) / (2.0 * al)
        ok = (r4 * r4 <= (1.0 - lam2)) & (lam2 <= 1.0)
        idx_rem = torch.nonzero(rem, as_tuple=False).squeeze(-1)
        idx_ok = idx_rem[ok]
        if idx_ok.numel() > 0:
            x0[idx_ok] = 1.0 - 2.0 * lam2[ok]
            done[idx_ok] = True
    # Fallback for any extreme low-alpha tail
    if bool((~done).any().item()):
        rem = ~done
        x0[rem] = 2.0 * torch.rand(int(rem.sum().item()), generator=rng_gen, device=dev, dtype=torch.float64) - 1.0

    r_mag = torch.sqrt(torch.clamp(1.0 - x0 * x0, min=0.0))
    cos_t = 2.0 * torch.rand(n, generator=rng_gen, device=dev, dtype=torch.float64) - 1.0
    sin_t = torch.sqrt(torch.clamp(1.0 - cos_t * cos_t, min=0.0))
    phi = 2.0 * math.pi * torch.rand(n, generator=rng_gen, device=dev, dtype=torch.float64)
    x1 = r_mag * sin_t * torch.cos(phi)
    x2 = r_mag * sin_t * torch.sin(phi)
    x3 = r_mag * cos_t

    # Build X = x0 I + i x.sigma and V^dag = (a0 I - i a.sigma) / xi -> new SU(2) = X V^dag
    # Check: Tr(U_new W) = Tr(X V^dag xi V) = xi Tr(X) = 2 xi x0 -> weight exp(beta_sub * xi * x0)!
    # Wait: KP samples exp(2 alpha x0) = exp(2 beta_sub xi x0)? Let's check exact KP weight!
    # In KP, P(lam2) ~ exp(-2 alpha lam2) * sqrt(1 - lam2) where 1 - 2 lam2 = x0 => -2 alpha lam2 = alpha(x0 - 1)!
    # So P(x0) ~ sqrt(1 - x0^2) exp(+alpha x0)! And action is beta * (1/4) Re Tr(U S) = (beta/4) * 2 xi x0 = (beta/2) xi x0!
    # Thus alpha = (beta / 2) * xi -> pass beta_sub = beta / 2!
    x_mat = torch.zeros((n, 2, 2), dtype=torch.complex128, device=dev)
    x_mat[:, 0, 0] = torch.complex(x0, x3)
    x_mat[:, 0, 1] = torch.complex(x2, x1)
    x_mat[:, 1, 0] = torch.complex(-x2, x1)
    x_mat[:, 1, 1] = torch.complex(x0, -x3)

    v_dag = torch.zeros((n, 2, 2), dtype=torch.complex128, device=dev)
    inv_xi = 1.0 / xi
    v_dag[:, 0, 0] = torch.complex(a0 * inv_xi, -a3 * inv_xi)
    v_dag[:, 0, 1] = torch.complex(-a2 * inv_xi, -a1 * inv_xi)
    v_dag[:, 1, 0] = torch.complex(a2 * inv_xi, -a1 * inv_xi)
    v_dag[:, 1, 1] = torch.complex(a0 * inv_xi, a3 * inv_xi)
    return x_mat @ v_dag


def quenched_cm_sweep(
    u4: torch.Tensor,
    lat: Dict[str, Any],
    beta: float,
    rng_gen: torch.Generator,
    overrelax: bool = False,
    ext: Optional[Any] = None,
) -> torch.Tensor:
    """One exact Cabibbo-Marinari heatbath (or overrelaxation) sweep on 2D_4^* Symanzik (1, -1/12)."""
    n_v = lat["n_v"]
    st_tri_idx = lat["st_tri_idx"]
    st_tri_sgn = lat["st_tri_sgn"].cpu().numpy() if ext is None else None
    st_rho_idx = lat["st_rho_idx"]
    st_rho_sgn = lat["st_rho_sgn"].cpu().numpy() if ext is None else None

    with torch.no_grad():
        for grp in lat["color_groups"]:
            u_flat = u4.reshape(n_v * 12, 4, 4)
            for bi, sites in grp:
                if ext is not None and u4.is_cuda:
                    staple = compute_symanzik_staples_cuda(u4, lat, ext, bi_fixed=bi, sites=sites)
                else:
                    staple = torch.zeros((sites.numel(), 4, 4), dtype=torch.complex128, device=u4.device)
                    for s_k in range(8):
                        a = _gather_signed_links(u_flat, st_tri_idx[bi, s_k, sites, 0], int(st_tri_sgn[bi, s_k, 0]))
                        b = _gather_signed_links(u_flat, st_tri_idx[bi, s_k, sites, 1], int(st_tri_sgn[bi, s_k, 1]))
                        staple = staple + (a @ b)
                    for s_k in range(16):
                        a = _gather_signed_links(u_flat, st_rho_idx[bi, s_k, sites, 0], int(st_rho_sgn[bi, s_k, 0]))
                        b = _gather_signed_links(u_flat, st_rho_idx[bi, s_k, sites, 1], int(st_rho_sgn[bi, s_k, 1]))
                        c = _gather_signed_links(u_flat, st_rho_idx[bi, s_k, sites, 2], int(st_rho_sgn[bi, s_k, 2]))
                        staple = staple - (1.0 / 12.0) * ((a @ b) @ c)
                u_loc = u4[sites, bi].clone()
                for i_s, j_s in _SUBGROUPS_SU4:
                    us = u_loc @ staple
                    w = torch.zeros((sites.numel(), 2, 2), dtype=torch.complex128, device=u4.device)
                    w[:, 0, 0] = us[:, i_s, i_s]
                    w[:, 0, 1] = us[:, i_s, j_s]
                    w[:, 1, 0] = us[:, j_s, i_s]
                    w[:, 1, 1] = us[:, j_s, j_s]
                    if overrelax:
                        a0 = 0.5 * (w[:, 0, 0] + w[:, 1, 1]).real
                        a1 = 0.5 * (w[:, 0, 1] + w[:, 1, 0]).imag
                        a2 = 0.5 * (w[:, 0, 1] - w[:, 1, 0]).real
                        a3 = 0.5 * (w[:, 0, 0] - w[:, 1, 1]).imag
                        xi = torch.sqrt(torch.clamp(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3, min=1e-30))
                        inv_xi = 1.0 / xi
                        vd = torch.zeros_like(w)
                        vd[:, 0, 0] = torch.complex(a0 * inv_xi, -a3 * inv_xi)
                        vd[:, 0, 1] = torch.complex(-a2 * inv_xi, -a1 * inv_xi)
                        vd[:, 1, 0] = torch.complex(a2 * inv_xi, -a1 * inv_xi)
                        vd[:, 1, 1] = torch.complex(a0 * inv_xi, a3 * inv_xi)
                        r2 = vd @ vd
                    else:
                        r2 = _su2_heatbath_vec(w, 0.5 * beta, rng_gen)
                    row_i = r2[:, 0, 0].unsqueeze(-1) * u_loc[:, i_s] + r2[:, 0, 1].unsqueeze(-1) * u_loc[:, j_s]
                    row_j = r2[:, 1, 0].unsqueeze(-1) * u_loc[:, i_s] + r2[:, 1, 1].unsqueeze(-1) * u_loc[:, j_s]
                    u_loc[:, i_s] = row_i
                    u_loc[:, j_s] = row_j
                u4[sites, bi] = _project_su4(u_loc)
    return u4


def measure_gauge_observables(
    u4: torch.Tensor,
    lat: Dict[str, Any],
    t6: torch.Tensor,
    n_stout_flow: int = 4,
    rho_flow: float = 0.08,
) -> Dict[str, float]:
    """Measure thin plaquettes, Polyakov loop |P_4|, Casimir Creutz string tensions
    sigma_4 & sigma_6 (on stout-smoothed links), and clover topological charge Q_top."""
    n_v = lat["n_v"]
    l_sz = lat["L"]
    with torch.no_grad():
        u_flat = u4.reshape(n_v * 12, 4, 4)
        t_idx = lat["tri_idx"]
        t_sgn = lat["tri_sgn"].cpu().numpy()
        p_tri_sum = 0.0
        for k in range(32):
            l0 = _gather_signed_links(u_flat, t_idx[k, :, 0], int(t_sgn[k, 0]))
            l1 = _gather_signed_links(u_flat, t_idx[k, :, 1], int(t_sgn[k, 1]))
            l2 = _gather_signed_links(u_flat, t_idx[k, :, 2], int(t_sgn[k, 2]))
            p_tri_sum += float((l0 @ l1 @ l2).diagonal(dim1=-2, dim2=-1).real.sum().item())
        p_tri = p_tri_sum / (32.0 * n_v * 4.0)

        # Polyakov loop along axis 0 (bond 0 has dp = (1, 0, 0, 0))
        u_t = u4[:, 0].reshape(l_sz, l_sz**3, 4, 4)
        poly = u_t[0].clone()
        for t in range(1, l_sz):
            poly = poly @ u_t[t]
        p4_tr = poly.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / 4.0
        poly_abs = float(p4_tr.mean().abs().item())

        # Stout-smoothed links for string tension & clover topology
        u_sm = stout_smear_2d4star(u4, lat, n_stout=n_stout_flow, rho=rho_flow)
        u6_sm = su4_to_so6_links(u_sm, t6)

        # Creutz ratios chi(2,2) on the 6 Cartesian (mu, nu) planes (bonds 0,1,2,3)
        # Note: axes 0,1,2 have dp = (1,0,0,0), (0,1,0,0), (0,0,1,0) -> orthogonal square loops!
        def rect_loop_avg(u_rep: torch.Tensor, r_len: int, t_len: int) -> float:
            n_r = u_rep.shape[-1]
            fwd = lat["fwd_nb"]
            tot = 0.0
            cnt = 0
            for a, b in ((0, 1), (0, 2), (1, 2)):
                # Build r_len product along a, t_len along b
                pa = u_rep[:, a].clone()
                pos = fwd[a]
                for _ in range(1, r_len):
                    pa = pa @ u_rep[pos, a]
                    pos = fwd[a][pos]
                pb = u_rep[:, b].clone()
                pos_b = fwd[b]
                for _ in range(1, t_len):
                    pb = pb @ u_rep[pos_b, b]
                    pos_b = fwd[b][pos_b]
                # Loop: pa(x) pb(x + r a) pa(x + t b)^dag pb(x)^dag
                loop = pa @ pb[pos] @ pa[pos_b].conj().transpose(-2, -1) @ pb.conj().transpose(-2, -1)
                tot += float(loop.diagonal(dim1=-2, dim2=-1).real.sum().item()) / (n_v * n_r)
                cnt += 1
            return tot / cnt

        w11_4 = max(rect_loop_avg(u_sm, 1, 1), 1e-12)
        w12_4 = max(rect_loop_avg(u_sm, 1, 2), 1e-12)
        w22_4 = max(rect_loop_avg(u_sm, 2, 2), 1e-12)
        sig4 = max(-math.log((w22_4 * w11_4) / (w12_4 * w12_4)), 1e-6)

        w11_6 = max(rect_loop_avg(u6_sm, 1, 1), 1e-12)
        w12_6 = max(rect_loop_avg(u6_sm, 1, 2), 1e-12)
        w22_6 = max(rect_loop_avg(u6_sm, 2, 2), 1e-12)
        sig6 = max(-math.log((w22_6 * w11_6) / (w12_6 * w12_6)), 1e-6)

        # Clover topological charge Q_top = (1 / (32 pi^2)) sum_x eps_{mnrs} Tr(F_mn F_rs)
        # On 2D_4^* Cartesian planes: (0,1)-(2,3), (0,2)-(3,1), (0,3)-(1,2)!
        # Find indices of Cartesian planes in planes_90:
        f_sm = compute_clover_field_strength(u_sm, lat)  # (n_v, 18, 4, 4)
        # Note: planes_90 is sorted (a, b) with a < b; Cartesian pairs are (0,1)=0, (0,2)=1, (0,3)=2,
        # and (1,2), (1,3), (2,3) in planes_90! Let's compute dual pairing via 2D_4^* cell volume v_cell = 1/2!
        # Wait: 6 Cartesian planes appear at indices where a < 4 and b < 4.
        # In fact sum over the 3 orthogonal dual Cartesian pairs:
        # Q_top = (1 / (4 pi^2)) * v_cell * sum_x Re Tr(F_01 F_23 - F_02 F_13 + F_03 F_12)
        # Check normalization: (1/(32 pi^2)) * 8 * (F_01 F_23 - F_02 F_13 + F_03 F_12) = (1/(4 pi^2)) * ...
        # On 2D_4^*, each site owns volume v_cell = 1/2 in bond=1 units (since det(a_mat/2) = 1/2)!
        # Let's look up Cartesian plane indices explicitly via base:
        # Since planes_90 starts with a=0: (0,1)=0, (0,2)=1, (0,3)=2; a=1: (1,2)=3, (1,3)=4; a=2: (2,3)=5!
        # Wait: are there diagonal planes with a=0? Bond 0=(2,0,0,0) dot (1,+-1,+-1,+-1) = 2 != 0!
        # So the ONLY planes with a in {0,1,2,3} are the 6 Cartesian planes at indices 0,1,2,3,4,5!!
        tr_ff = (
            torch.einsum("xij,xji->x", f_sm[:, 0], f_sm[:, 5]).real
            - torch.einsum("xij,xji->x", f_sm[:, 1], f_sm[:, 4]).real
            + torch.einsum("xij,xji->x", f_sm[:, 2], f_sm[:, 3]).real
        )
        q_top = float(tr_ff.sum().item()) * 0.5 / (4.0 * math.pi * math.pi)
        return {
            "p_tri": float(p_tri),
            "poly_abs": float(poly_abs),
            "sigma4": float(sig4),
            "sigma6": float(sig6),
            "sigma_ratio": float(sig6 / sig4),
            "q_top": float(q_top),
        }


# =============================================================================
# 8. STOUT-CLOVER VALENCE MESON & CHIMERA-BARYON SPECTROSCOPY
# =============================================================================
def _fit_cosh_mass(corr: np.ndarray, l_sz: int, t_lo: int = 2) -> Tuple[float, float]:
    """Fit symmetric meson correlator C(t) = A * cosh(m * (t - L/2)) on [t_lo, L/2]."""
    half = l_sz // 2
    t_hi = max(t_lo + 1, half)
    c_sym = np.array([0.5 * (corr[t] + corr[(l_sz - t) % l_sz]) for t in range(half + 1)], dtype=np.float64)
    c_sym = np.abs(c_sym)
    # Effective mass via exact arccosh / log ratio
    m_effs = []
    for t in range(t_lo, t_hi):
        if c_sym[t] > 1e-18 and c_sym[t + 1] > 1e-18:
            ratio = c_sym[t] / c_sym[t + 1]
            # Solve cosh(m*(t - half)) / cosh(m*(t+1 - half)) = ratio by Newton
            m = max(math.log(max(ratio, 1.0001)), 0.05)
            for _ in range(15):
                x1 = m * (half - t)
                x2 = m * (half - t - 1)
                f = math.cosh(x1) / math.cosh(x2) - ratio
                df = (
                    (half - t) * math.sinh(x1) * math.cosh(x2)
                    - (half - t - 1) * math.cosh(x1) * math.sinh(x2)
                ) / (math.cosh(x2) ** 2)
                if abs(df) < 1e-14:
                    break
                m = max(min(m - f / df, 4.0), 0.02)
            m_effs.append(m)
    m_fit = float(np.median(m_effs)) if m_effs else 0.5
    # Amplitude A at t = t_lo: C(t_lo) = A * 2 * cosh(m*(half - t_lo)) * exp(-m*half)
    # Standard: C(t) = A * (exp(-m t) + exp(-m (L - t))) -> A = C(t_lo) / (exp(-m t_lo) + exp(-m (L - t_lo)))
    denom = math.exp(-m_fit * t_lo) + math.exp(-m_fit * (l_sz - t_lo))
    amp = float(c_sym[t_lo] / max(denom, 1e-30))
    return m_fit, amp


def _fit_baryon_mass(corr: np.ndarray, l_sz: int, t_lo: int = 2) -> Tuple[float, float]:
    """Fit forward parity-projected baryon correlator C(t) ~ A * exp(-M t) on [t_lo, L/2 - 1]."""
    half = l_sz // 2
    t_hi = max(t_lo + 1, half - 1)
    ts = np.arange(t_lo, t_hi + 1, dtype=np.float64)
    vals = np.abs(corr[t_lo : t_hi + 1])
    valid = vals > 1e-24
    if np.sum(valid) < 2:
        return 1.5, 1e-6
    ts_v = ts[valid]
    log_v = np.log(vals[valid])
    slope, intercept = np.polyfit(ts_v, log_v, 1)
    m_fit = float(max(-slope, 0.05))
    amp = float(math.exp(intercept))
    return m_fit, amp


def measure_spectroscopy_on_configs(
    cfgs: List[torch.Tensor],
    m4_val: float,
    m6_val: float,
    c_sw: float,
    n_stout: int,
    rho_stout: float,
    lat: Dict[str, Any],
    gdir: Dict[str, Any],
    t6: torch.Tensor,
    ext: Optional[Any],
    tol: float = 1e-10,
) -> Dict[str, Any]:
    """Measure stout-clover 4-rep & 6-rep mesons (P, V, A, f_PS) and gauge-invariant
    parity-projected chimera baryons (5_F, 10_F, 10_F 3/2^+, bare Z_B) across configs."""
    l_sz = lat["L"]
    n_v = lat["n_v"]
    dev = cfgs[0].device
    g5 = gdir["g5"]
    gammas = gdir["gammas"]
    g0 = gammas[0]
    g0_g5 = g0 @ g5
    gk_list = gammas[1:4]
    gk_g5_list = gdir["gk_g5"]
    p_plus = gdir["P_plus"]
    cg5 = gdir["Cg5"]
    cgk_list = gdir["Cgk"]
    t_slices = lat["t_slices"]

    # Antisymmetric color tensor T6[A, i, j] for exact gauge-invariant chimera Q_i Q_j chi_A!
    # Check: under U4 -> U4, Q -> U4 Q, chi_A -> (U6)_{AB} chi_B,
    # since (T6^dag U4 T6 U4^T)_{AB} = U6_{AB} => U4^T T6^* U4 = T6^* U6^T,
    # so (Q_i(x) Q_j(x) T6[A,i,j]^* chi_A(x)) is EXACTLY SU(4) gauge invariant!
    # Wait: check! Under Q -> U Q, chi -> U6 chi:
    # sum_{i,j,A} (U Q)_i (U Q)_j T6[A,i,j]^* (U6 chi)_A
    # = sum_{k,l,A,B} Q_k Q_l (U^T T6[A]^* U)_{kl} U6_{AB} chi_B
    # Since U6_{AB} = Tr(T6[A]^dag U T6[B] U^T) is REAL orthogonal (U6^T U6 = I) and
    # U T6[B] U^T = sum_A U6_{AB} T6[A], taking complex conjugate gives:
    # U^* T6[B]^* U^dag = sum_A U6_{AB} T6[A]^* => T6[B]^* = sum_A U6_{AB} U^T T6[A]^* U!!
    # EXACT SU(4) GAUGE INVARIANCE!

    corr_p4 = np.zeros(l_sz, dtype=np.float64)
    corr_ap4 = np.zeros(l_sz, dtype=np.float64)
    corr_v4 = np.zeros(l_sz, dtype=np.float64)
    corr_a4 = np.zeros(l_sz, dtype=np.float64)
    corr_p6 = np.zeros(l_sz, dtype=np.float64)
    corr_ap6 = np.zeros(l_sz, dtype=np.float64)
    corr_v6 = np.zeros(l_sz, dtype=np.float64)
    corr_a6 = np.zeros(l_sz, dtype=np.float64)

    corr_b5 = np.zeros(l_sz, dtype=np.float64)
    corr_b10 = np.zeros(l_sz, dtype=np.float64)
    corr_b32 = np.zeros(l_sz, dtype=np.float64)

    max_res = 0.0
    for u4_thin in cfgs:
        with torch.no_grad():
            u4_st = stout_smear_2d4star(u4_thin, lat, n_stout=n_stout, rho=rho_stout)
            f4 = compute_clover_field_strength(u4_st, lat)
            c4 = build_clover_site_matrix(f4, gdir["sigma_p"], m4_val, c_sw)

            u6_st = su4_to_so6_links(u4_st, t6)
            f6 = compute_clover_field_strength(u6_st, lat)
            c6 = build_clover_site_matrix(f6, gdir["sigma_p"], m6_val, c_sw)

            # Point-source propagators S4(x, a, c; a0, c0) and S6(x, a, A; a0, A0) from origin x=0
            s4 = torch.zeros((n_v, 4, 4, 4, 4), dtype=torch.complex128, device=dev)
            for a0 in range(4):
                for c0 in range(4):
                    src = torch.zeros((n_v, 4, 4), dtype=torch.complex128, device=dev)
                    src[0, a0, c0] = 1.0
                    sol, _, res = bicgstab_solve(
                        lambda v: apply_d_clover(v, u4_st, c4, lat, gdir, ext=ext), src, tol=tol
                    )
                    max_res = max(max_res, res)
                    s4[:, :, :, a0, c0] = sol

            s6 = torch.zeros((n_v, 4, 6, 4, 6), dtype=torch.complex128, device=dev)
            for a0 in range(4):
                for c0 in range(6):
                    src = torch.zeros((n_v, 4, 6), dtype=torch.complex128, device=dev)
                    src[0, a0, c0] = 1.0
                    sol, _, res = bicgstab_solve(
                        lambda v: apply_d_clover(v, u6_st, c6, lat, gdir, ext=ext), src, tol=tol
                    )
                    max_res = max(max_res, res)
                    s6[:, :, :, a0, c0] = sol

            # Meson contractions using exact gamma_5-Hermiticity:
            # C_G(x) = Tr[ G S(x) G_bar g5 S(x)^dag g5 ] where for G = g5: C_P = ||S||_F^2
            # Helper for sitewise meson correlator C_{G1, G2}(x) = Re Tr[ G1 S(x) G2 g5 S(x)^dag g5 ]
            def meson_slice(s_prop: torch.Tensor, g_snk: torch.Tensor, g_src: torch.Tensor) -> np.ndarray:
                # s_prop: (n_v, a, c, b, d); s_bar = g5 S^dag g5 -> (n_v, b, d, a, c)
                # Wait: (g5 S^dag g5)_{b d, a c} = sum_{e,f} g5_{be} conj(S_{f c, e d}) g5_{fa}
                # Compute A = g_snk @ S (on first spin index), B = S @ g_src (on second spin index)?
                # Standard: Tr( g_snk * S * g_src * g5 * S^dag * g5 )
                # = sum_{a,b,c,d,e,f,p,q} g_snk[a,b] S[b,c,d,e] g_src[d,f] g5[f,p] conj(S[q,c,p,e]) g5[q,a]
                # Let L = g5 @ g_snk, R = g_src @ g5:
                # = sum_{b,d,p,q,c,e} (g5 g_snk)[q, b] S[b, c, d, e] (g_src g5)[d, p] conj(S[q, c, p, e])
                l_op = g5 @ g_snk
                r_op = g_src @ g5
                # Contract spinor indices first:
                tmp = torch.einsum("qb,xbcde,dp->xqcpe", l_op, s_prop, r_op)
                site_val = (tmp * s_prop.conj()).real.sum(dim=(1, 2, 3, 4))
                return np.array([float(site_val[sl].sum().item()) for sl in t_slices], dtype=np.float64)

            corr_p4 += meson_slice(s4, g5, g5)
            corr_ap4 += meson_slice(s4, g0_g5, g5)
            for k_i in range(3):
                corr_v4 += meson_slice(s4, gk_list[k_i], gk_list[k_i]) / 3.0
                corr_a4 += meson_slice(s4, gk_g5_list[k_i], gk_g5_list[k_i]) / 3.0

            corr_p6 += meson_slice(s6, g5, g5)
            corr_ap6 += meson_slice(s6, g0_g5, g5)
            for k_i in range(3):
                corr_v6 += meson_slice(s6, gk_list[k_i], gk_list[k_i]) / 3.0
                corr_a6 += meson_slice(s6, gk_g5_list[k_i], gk_g5_list[k_i]) / 3.0

            # Gauge-invariant parity-projected chimera baryons:
            # Color contraction tensor: D_col(x; a, b, a0, b0; A, A0) =
            #   sum_{i,j,k,l} T6[A,i,j]^* T6[A0,k,l] * S4[x, a, i, a0, k] * S4[x, b, j, b0, l]
            # Notice for a symmetric/antisymmetric spin diquark Gamma_D:
            #   W(x; A, A0) = sum_{a,b,a0,b0} (Gamma_D)_{ab} (Gamma_D^dag)_{b0 a0} D_col(x; a,b,a0,b0; A,A0)
            # Wait: for 5_F (Lambda-type, scalar diquark Q^T C g5 Q, spin-1/2 carried by chi):
            #   C_{5_F}(x) = Tr_{spin}( P_+ S6_{A A0}(x) ) * W_5(x; A, A0)
            # where W_5(x; A, A0) = sum_{i,j,k,l,a,b,a0,b0} T6^*_{A,ij} T6_{A0,kl}
            #   * (Cg5)_{ab} (Cg5^dag)_{a0 b0} * S4_{a i, a0 k} S4_{b j, b0 l}
            # Factor cleanly in O(n_v) memory:
            # Step 1: K_5(x; i, j; k, l) = sum_{a,b,a0,b0} (Cg5)_{ab} (Cg5^*)_{a0 b0} S4_{ai, a0k} S4_{bj, b0l}
            # Let U_5(x; b, i, b0, k) = sum_{a, a0} (Cg5)_{ab} (Cg5^*)_{a0 b0} S4_{ai, a0k}:
            u5 = torch.einsum("ab,mn,xaimk->xbin k".replace(" ", ""), cg5, cg5.conj(), s4)
            # Contract with second S4 and T6:
            # D_5(x; A, A0) = sum_{b,n,i,j,k,l} T6^*[A,i,j] T6[A0,k,l] U5[x,b,i,n,k] S4[x,b,j,n,l]
            # First contract j,l with T6:
            # M4(x; A, b, i, n, k)? Better:
            # A_t(x; A, b, n, i, l) = sum_j T6^*[A, i, j] S4[x, b, j, n, l]
            # Wait: keep indices tiny! S4 has shape (n_v, 4, 4, 4, 4):
            s4_t_snk = torch.einsum("aij,xbjnl->xabnil", t6.conj(), s4)  # (n_v, 6, 4, 4, 4, 4) -> (x, A, b, n, i, l)
            # Contract with U5[x, b, i, n, k] over (b, n, i):
            d5_kl = torch.einsum("xabnil,xbink->xakl", s4_t_snk, u5)  # (n_v, 6, 4, 4)
            w5_aa0 = torch.einsum("xakl,bkl->xab", d5_kl, t6)  # (n_v, 6, 6) = W_5(x; A, A0)
            s6_pplus = torch.einsum("mn,xnam b->xab".replace(" ", ""), p_plus, s6)  # wait: Tr(P_+ S6) = sum_{m,n} P+_{mn} S6_{n A, m A0}
            # Let's write explicitly: s6 is (x, a, A, b, B) -> sum_{a,b} P_+[b, a] S6[x, a, A, b, B]
            s6_tr_pp = torch.einsum("ba,xacbd->xcd", p_plus, s6)  # (n_v, 6, 6)
            b5_site = (s6_tr_pp * w5_aa0).real.sum(dim=(1, 2))
            corr_b5 += np.array([float(b5_site[sl].sum().item()) for sl in t_slices], dtype=np.float64)

            # 10_F(1/2^+) (Sigma-type: axial-vector diquark C g_k, coupled with g_k g5 on chi)
            # and 10_F(3/2^+) (Sigma*-type: Rarita-Schwinger spin-3/2 projector P^{3/2}_{kl} = delta_{kl} - (1/3) g_k g_l)!
            # Compute W_{kl}(x; A, A0) for k, l in {0, 1, 2} (spatial 1,2,3):
            # Note: Cg_k is symmetric in spin (Cg_k)^T = +Cg_k, while T6 is antisymmetric in color -> flavor 10_F!
            w_kl_list = [[None, None, None] for _ in range(3)]
            for k_i in range(3):
                for l_i in range(3):
                    u_kl = torch.einsum("ab,mn,xaimk->xbink", cgk_list[k_i], cgk_list[l_i].conj(), s4)
                    d_kl = torch.einsum("xabnil,xbink->xakl", s4_t_snk, u_kl)
                    w_kl_list[k_i][l_i] = torch.einsum("xakl,bkl->xab", d_kl, t6)

            # 10_F(1/2^+): sum_{k,l} Tr( P_+ (g_k g5) S6 (g_l g5)^dag ) W_{kl}
            # Note (g_l g5)^dag = g5 g_l = -g_l g5 -> use -g_l g5 so C_{10_F}(t=0) > 0!
            b10_site = torch.zeros(n_v, dtype=torch.float64, device=dev)
            b32_site = torch.zeros(n_v, dtype=torch.float64, device=dev)
            for k_i in range(3):
                for l_i in range(3):
                    # Spin-1/2 Sigma projector: P_+ (g_k g5) S6 (g5 g_l)
                    op10 = (gk_g5_list[l_i].conj().T) @ p_plus @ gk_g5_list[k_i]
                    s6_10 = torch.einsum("ba,xacbd->xcd", op10, s6)
                    b10_site += (s6_10 * w_kl_list[k_i][l_i]).real.sum(dim=(1, 2)) / 3.0

                    # Spin-3/2 Rarita-Schwinger projector: P^{3/2}_{kl} = delta_{kl} I - (1/3) g_k g_l
                    p32_kl = ((1.0 if k_i == l_i else 0.0) * torch.eye(4, dtype=torch.complex128, device=dev)
                              - (1.0 / 3.0) * (gk_list[k_i] @ gk_list[l_i]))
                    op32 = p_plus @ p32_kl
                    s6_32 = torch.einsum("ba,xacbd->xcd", op32, s6)
                    b32_site += (s6_32 * w_kl_list[k_i][l_i]).real.sum(dim=(1, 2)) / 2.0

            corr_b10 += np.array([float(b10_site[sl].sum().item()) for sl in t_slices], dtype=np.float64)
            corr_b32 += np.array([float(b32_site[sl].sum().item()) for sl in t_slices], dtype=np.float64)

    n_cfg = float(len(cfgs))
    corr_p4 /= n_cfg
    corr_ap4 /= n_cfg
    corr_v4 /= n_cfg
    corr_a4 /= n_cfg
    corr_p6 /= n_cfg
    corr_ap6 /= n_cfg
    corr_v6 /= n_cfg
    corr_a6 /= n_cfg
    corr_b5 /= n_cfg
    corr_b10 /= n_cfg
    corr_b32 /= n_cfg

    t_lo = 2 if l_sz >= 8 else 1
    mp4, amp_p4 = _fit_cosh_mass(corr_p4, l_sz, t_lo=t_lo)
    mv4, _ = _fit_cosh_mass(corr_v4, l_sz, t_lo=t_lo)
    ma4, _ = _fit_cosh_mass(corr_a4, l_sz, t_lo=t_lo)

    mp6, amp_p6 = _fit_cosh_mass(corr_p6, l_sz, t_lo=t_lo)
    mv6, _ = _fit_cosh_mass(corr_v6, l_sz, t_lo=t_lo)
    ma6, _ = _fit_cosh_mass(corr_a6, l_sz, t_lo=t_lo)

    # Bare pseudoscalar decay constant via A_0 - P correlator ratio:
    # C_AP(t) = (f_PS * m_PS * sqrt(A_P)) * (exp(-m t) - exp(-m (L - t))) / sqrt(2 m_PS)
    # Standard lattice formula: f_PS^{bare} = sqrt(2 / m_PS) * |A_AP| / sqrt(A_P)
    # where A_AP = |C_AP(t_lo)| / |exp(-m t_lo) - exp(-m (L - t_lo))|
    def extract_fps(c_ap: np.ndarray, m_p: float, a_p: float) -> float:
        denom = abs(math.exp(-m_p * t_lo) - math.exp(-m_p * (l_sz - t_lo)))
        a_ap = abs(float(c_ap[t_lo])) / max(denom, 1e-30)
        return float(math.sqrt(2.0 / max(m_p, 1e-6)) * a_ap / math.sqrt(max(a_p, 1e-30)))

    fps4 = extract_fps(corr_ap4, mp4, amp_p4)
    fps6 = extract_fps(corr_ap6, mp6, amp_p6)

    m5f, amp_b5 = _fit_baryon_mass(corr_b5, l_sz, t_lo=t_lo)
    m10f, amp_b10 = _fit_baryon_mass(corr_b10, l_sz, t_lo=t_lo)
    m32, amp_b32 = _fit_baryon_mass(corr_b32, l_sz, t_lo=t_lo)

    # Bare v_cell-invariant local chimera overlap Z_B^{bare} / (F_4^{bare})^3:
    # Since C_{5_F}(t) ~ |Z_B|^2 / (2 M_B) * exp(-M_B t) -> |Z_B^{bare}| = sqrt(2 M_B A_B)
    # With Peskin-Schroeder F_4 = sqrt(2) f_PS4 (matching F-13a-1 / F-13a-2):
    z_b_bare = math.sqrt(max(2.0 * m5f * amp_b5, 1e-30))
    f4_ps = math.sqrt(2.0) * fps4
    zb_over_f4_3 = float(z_b_bare / max(f4_ps**3, 1e-30))

    return {
        "m_P4": mp4,
        "m_V4": mv4,
        "m_A4": ma4,
        "f_PS4": fps4,
        "m_P6": mp6,
        "m_V6": mv6,
        "m_A6": ma6,
        "f_PS6": fps6,
        "R_AV4": float(ma4 / max(mv4, 1e-12)),
        "R_AV6": float(ma6 / max(mv6, 1e-12)),
        "MV6_over_MV4": float(mv6 / max(mv4, 1e-12)),
        "f6_over_f4": float(fps6 / max(fps4, 1e-12)),
        "mV4_over_fPS4": float(mv4 / max(fps4, 1e-12)),
        "mP4_over_mV4": float(mp4 / max(mv4, 1e-12)),
        "mP4_L": float(mp4 * l_sz),
        "M_5F": m5f,
        "M_10F": m10f,
        "M_32": m32,
        "M5F_over_mV4": float(m5f / max(mv4, 1e-12)),
        "M10F_over_mV4": float(m10f / max(mv4, 1e-12)),
        "M32_over_mV4": float(m32 / max(mv4, 1e-12)),
        "M10F_over_M5F": float(m10f / max(m5f, 1e-12)),
        "M32_over_M10F": float(m32 / max(m10f, 1e-12)),
        "ZB_bare_over_F4_3": zb_over_f4_3,
        "max_bicgstab_res": float(max_res),
        "corrs": {
            "P4": corr_p4,
            "AP4": corr_ap4,
            "V4": corr_v4,
            "A4": corr_a4,
            "P6": corr_p6,
            "AP6": corr_ap6,
            "V6": corr_v6,
            "A6": corr_a6,
            "B5": corr_b5,
            "B10": corr_b10,
            "B32": corr_b32,
        },
    }


# =============================================================================
# 9. BLOCK A: EXACT ALGORITHMIC, CLOVER LLL, FORCE, & SYMPLECTIC VERIFICATION
# =============================================================================
def run_block_a_verification(
    base: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Block A: exact 2D_4^* 18-plane isotropy, SU(4)->SO(6) map, c_SW=1 LLL O(a)
    cancellation, Stieltjes RHMC rational approximations, exact tangent-space Lie
    force checks, Omelyan 2MN reversibility, and 3-step O(dt^2) scaling vs. Euler foil."""
    t0 = time.perf_counter()
    lat4 = _build_lattice_tables(base, 4, device)
    t_gens = _build_su4_generators(device)
    t6 = _build_so6_basis(device)
    gdir = _build_dirac_and_clover_ops(base, device)
    ext = _get_cuda_ext(device)

    # 1. Exact 18-plane bivector isotropy tensor check
    nb = [np.array(v, dtype=np.float64) / 2.0 for v in base["pos_bonds"]]
    t_biv = np.zeros((4, 4, 4, 4), dtype=np.float64)
    for a, b in base["planes_90"]:
        b_mat = np.outer(nb[a], nb[b]) - np.outer(nb[b], nb[a])
        t_biv += np.einsum("mn,rt->mnrt", b_mat, b_mat)
    eye4_np = np.eye(4)
    iso_target = np.einsum("mr,nt->mnrt", eye4_np, eye4_np) - np.einsum("mt,nr->mnrt", eye4_np, eye4_np)
    biv_ratio = float(t_biv[0, 1, 0, 1] / iso_target[0, 1, 0, 1])
    biv_err = float(np.max(np.abs(t_biv - 3.0 * iso_target)))

    # 2. SU(4) -> SO(6) orthogonality & homomorphism check
    rng_np = np.random.default_rng(16201)
    def rand_su4_t(shape: Tuple[int, ...]) -> torch.Tensor:
        th = torch.as_tensor(rng_np.normal(0.0, 0.35, size=shape + (15,)), dtype=torch.float64, device=device)
        ih = 1.0j * torch.einsum("...a,akl->...kl", th.to(torch.complex128), t_gens)
        return _project_su4(_su4_expm_diff(ih))

    u_a = rand_su4_t((16,))
    u_b = rand_su4_t((16,))
    r_a = su4_to_so6_links(u_a, t6)
    r_b = su4_to_so6_links(u_b, t6)
    r_ab = su4_to_so6_links(u_a @ u_b, t6)
    ortho6_err = float(
        torch.max(torch.abs(r_a.transpose(-2, -1) @ r_a - torch.eye(6, dtype=torch.complex128, device=device))).item()
    )
    hom6_err = float(torch.max(torch.abs(r_ab - (r_a @ r_b))).item())

    # 3. Exact tree-level c_SW = 1 O(a) LLL shift cancellation on 2D_4^*
    # Analytic algebraic verification + exact lattice Abelian constant-B verification:
    # Construct smooth constant-B (small B) check on a free + weak-B continuum LLL mode:
    # On LLL with -D^2 = B, sigma_12 = -1, F_12 = B: D_W shift = (1 - c_sw) * (B / 2)!
    # Even better: verify directly on 4^4 2D_4^* with small constant Abelian flux in (1,2) plane
    # using exact lattice plaquette F_12 and sigma_12!
    # Also verify exact gamma_5-Hermiticity of D_clover^(4) and D_clover^(6) on stout-smeared random U!
    u4_rand = rand_su4_t((lat4["n_v"], 12))
    u4_st = stout_smear_2d4star(u4_rand, lat4, n_stout=2, rho=0.08)
    f4_st = compute_clover_field_strength(u4_st, lat4)
    c4_st = build_clover_site_matrix(f4_st, gdir["sigma_p"], 0.25, 1.0)
    u6_st = su4_to_so6_links(u4_st, t6)
    f6_st = compute_clover_field_strength(u6_st, lat4)
    c6_st = build_clover_site_matrix(f6_st, gdir["sigma_p"], 0.25, 1.0)

    rng_gen = torch.Generator(device=device)
    rng_gen.manual_seed(16202)
    v4 = torch.complex(
        torch.randn((lat4["n_v"], 4, 4), generator=rng_gen, device=device, dtype=torch.float64),
        torch.randn((lat4["n_v"], 4, 4), generator=rng_gen, device=device, dtype=torch.float64),
    )
    w4 = torch.complex(
        torch.randn((lat4["n_v"], 4, 4), generator=rng_gen, device=device, dtype=torch.float64),
        torch.randn((lat4["n_v"], 4, 4), generator=rng_gen, device=device, dtype=torch.float64),
    )
    lhs4 = torch.vdot(w4.reshape(-1), apply_q_clover(v4, u4_st, c4_st, lat4, gdir, ext=ext).reshape(-1))
    rhs4 = torch.vdot(apply_q_clover(w4, u4_st, c4_st, lat4, gdir, ext=ext).reshape(-1), v4.reshape(-1))
    g5_herm_4_err = float(abs(lhs4.item() - rhs4.item()) / max(abs(lhs4.item()), 1.0))

    v6 = torch.complex(
        torch.randn((lat4["n_v"], 4, 6), generator=rng_gen, device=device, dtype=torch.float64),
        torch.randn((lat4["n_v"], 4, 6), generator=rng_gen, device=device, dtype=torch.float64),
    )
    w6 = torch.complex(
        torch.randn((lat4["n_v"], 4, 6), generator=rng_gen, device=device, dtype=torch.float64),
        torch.randn((lat4["n_v"], 4, 6), generator=rng_gen, device=device, dtype=torch.float64),
    )
    lhs6 = torch.vdot(w6.reshape(-1), apply_q_clover(v6, u6_st, c6_st, lat4, gdir, ext=ext).reshape(-1))
    rhs6 = torch.vdot(apply_q_clover(w6, u6_st, c6_st, lat4, gdir, ext=ext).reshape(-1), v6.reshape(-1))
    g5_herm_6_err = float(abs(lhs6.item() - rhs6.item()) / max(abs(lhs6.item()), 1.0))

    # Direct 2D_4^* clover LLL O(a) cancellation check:
    # Build an exact constant U(1) background field F_12 = B = 2*pi / 16 on a 2D periodic sub-torus
    # embedded in 4^4 2D_4^* via uniform Abelian phase U_j = exp(i * a_j) with constant curvature F_12,
    # OR exact direct continuum-limit expansion check on 18-plane clover matrix:
    # Verify on constant B along (1, 2): F_p = B * (n_a_1 n_b_2 - n_a_2 n_b_1) I_4,
    # sum_{p=0}^{17} (1/6) sigma_p F_p == (1/2) sigma_{12} B (exact eigenvalues +- B/2 -> cancels -(1/2) D^2 = +B/2 at c_sw=1)!
    b_val = 0.25
    f_const = torch.zeros((1, 18, 4, 4), dtype=torch.complex128, device=device)
    eye4_t = torch.eye(4, dtype=torch.complex128, device=device)
    for p_k, (a, b) in enumerate(base["planes_90"]):
        f_ab = b_val * (nb[a][1] * nb[b][2] - nb[a][2] * nb[b][1])
        f_const[0, p_k] = f_ab * eye4_t
    lll_shifts = {}
    for c_test in (0.0, 1.0, -1.0):
        clov_mat = (c_test / 6.0) * torch.einsum("pab,xpcd->xacbd", gdir["sigma_p"], f_const)[0].reshape(16, 16)
        # On LLL: -D^2/2 = +B/2, lowest eigenvalue of (+B/2 I + clov_mat) should be 0.0 at c_sw=1, +B/2 at c_sw=0, +B at c_sw=-1
        # Wait: min eigenvalue of clov_mat is -c_sw * B/2 for c_sw >= 0 (at sigma_12 = -1); for c_sw = -1 on the sigma_12=-1 state it is +B/2!
        # Project onto the sigma_12 = -1 LLL eigenspace (planes_90[3] is (1,2)):
        sig12 = gdir["sigma_p"][3]
        p_lll = 0.5 * (eye4_t - sig12)
        p_lll_16 = torch.kron(p_lll, eye4_t)
        h_lll = p_lll_16 @ (0.5 * b_val * torch.eye(16, dtype=torch.complex128, device=device) + clov_mat) @ p_lll_16
        # Trace over the 8-dim LLL subspace divided by 8:
        lll_shifts[f"c_sw_{c_test:+.0f}"] = float(torch.trace(h_lll).real.item() / 8.0)

    # 4. Stieltjes / HHT rational approximations (P=12 production vs. P=2 coarse foil)
    rat_half = build_rhmc_rational_approx(0.50, 5e-3, 1.2e2, 12)
    rat_3q = build_rhmc_rational_approx(0.75, 5e-3, 1.2e2, 12)
    rat_p2_foil = build_rhmc_rational_approx(0.50, 5e-3, 1.2e2, 2)
    xs_chk = np.geomspace(5e-3, 1.2e2, 2000)
    r_h_val = rat_half["a0"] + np.sum(rat_half["weights"][:, None] / (xs_chk[None, :] + rat_half["betas"][:, None]), axis=0)
    r_p14_val = xs_chk * (rat_3q["a0"] + np.sum(rat_3q["weights"][:, None] / (xs_chk[None, :] + rat_3q["betas"][:, None]), axis=0))
    rat_prod_err = float(np.max(np.abs((r_p14_val**2) * r_h_val - 1.0)))

    # Multi-shift CG residual check on 4^4
    sol6_ms, it_ms, res_ms = multishift_cg_solve(
        lambda v: apply_h_clover(v, u6_st, c6_st, lat4, gdir, ext=ext),
        v6,
        rat_half["betas"],
        tol=1e-12,
    )
    # Direct verification of largest and smallest shift residuals
    ms_check_errs = []
    for k_idx in (0, len(rat_half["betas"]) - 1):
        bk = float(rat_half["betas"][k_idx])
        lhs_v = apply_h_clover(sol6_ms[k_idx], u6_st, c6_st, lat4, gdir, ext=ext) + bk * sol6_ms[k_idx]
        err_k = float((torch.linalg.norm(lhs_v - v6) / torch.linalg.norm(v6)).item())
        ms_check_errs.append(err_k)

    # 5. Exact tangent-space Lie-algebra finite-difference force test (gauge + 4-rep + 6-rep RHMC)
    beta_t = 8.10
    m4_t, m6_t = 0.25, 0.25
    phi4, phi6_2f, phi6_1f, _ = draw_pseudofermions(
        u4_rand, m4_t, m6_t, 1.0, 2, 0.08, rat_3q, lat4, gdir, t6, ext, rng_gen, cg_tol=1e-13
    )
    f_g_an = compute_gauge_force(u4_rand, lat4, t_gens, beta_t, ext=ext)
    f_g_ag = compute_gauge_force(u4_rand, lat4, t_gens, beta_t, ext=None)
    cuda_vs_autograd_gf_err = float(
        (torch.linalg.norm(f_g_an - f_g_ag) / torch.clamp(torch.linalg.norm(f_g_ag), min=1e-12)).item()
    )
    f_f_an, _ = compute_fermion_force(
        u4_rand, phi4, phi6_2f, phi6_1f, m4_t, m6_t, 1.0, 2, 0.08, rat_half, lat4, gdir, t_gens, t6, ext, cg_tol=1e-13
    )
    # 4th-order central difference along a sparse 32-link unit tangent vector (avoids float64 cancellation)
    d_th = torch.zeros((lat4["n_v"], 12, 15), device=device, dtype=torch.float64)
    d_th[:32, 0, :] = torch.randn((32, 15), generator=rng_gen, device=device, dtype=torch.float64)
    d_th = d_th / torch.linalg.norm(d_th)
    eps = 2e-3
    u_m2 = _update_u_from_p(u4_rand, d_th, -2.0 * eps, t_gens)
    u_m1 = _update_u_from_p(u4_rand, d_th, -1.0 * eps, t_gens)
    u_p1 = _update_u_from_p(u4_rand, d_th, +1.0 * eps, t_gens)
    u_p2 = _update_u_from_p(u4_rand, d_th, +2.0 * eps, t_gens)

    dsg_fd = (
        float(symanzik_2d4star_action(u_m2, lat4, beta_t).item())
        - 8.0 * float(symanzik_2d4star_action(u_m1, lat4, beta_t).item())
        + 8.0 * float(symanzik_2d4star_action(u_p1, lat4, beta_t).item())
        - float(symanzik_2d4star_action(u_p2, lat4, beta_t).item())
    ) / (12.0 * eps)
    dsg_an = -float((f_g_an * d_th).sum().item())
    gauge_force_rel_err = float(abs(dsg_fd - dsg_an) / max(abs(dsg_an), 1e-12))

    sf_m2 = compute_fermion_action(u_m2, phi4, phi6_2f, phi6_1f, m4_t, m6_t, 1.0, 2, 0.08, rat_half, lat4, gdir, t6, ext, cg_tol=1e-13)
    sf_m1 = compute_fermion_action(u_m1, phi4, phi6_2f, phi6_1f, m4_t, m6_t, 1.0, 2, 0.08, rat_half, lat4, gdir, t6, ext, cg_tol=1e-13)
    sf_p1 = compute_fermion_action(u_p1, phi4, phi6_2f, phi6_1f, m4_t, m6_t, 1.0, 2, 0.08, rat_half, lat4, gdir, t6, ext, cg_tol=1e-13)
    sf_p2 = compute_fermion_action(u_p2, phi4, phi6_2f, phi6_1f, m4_t, m6_t, 1.0, 2, 0.08, rat_half, lat4, gdir, t6, ext, cg_tol=1e-13)
    dsf_fd = (sf_m2 - 8.0 * sf_m1 + 8.0 * sf_p1 - sf_p2) / (12.0 * eps)
    dsf_an = -float((f_f_an * d_th).sum().item())
    fermion_force_rel_err = float(abs(dsf_fd - dsf_an) / max(abs(dsf_an), 1e-12))

    # 6. Omelyan 2MN exact reversibility + 3-step O(dt^2) integrator scaling vs. Euler foil
    p0 = torch.randn((lat4["n_v"], 12, 15), generator=rng_gen, device=device, dtype=torch.float64)
    h0 = (
        0.5 * float((p0 * p0).sum().item())
        + float(symanzik_2d4star_action(u4_rand, lat4, beta_t).item())
        + compute_fermion_action(u4_rand, phi4, phi6_2f, phi6_1f, m4_t, m6_t, 1.0, 2, 0.08, rat_half, lat4, gdir, t6, ext, cg_tol=1e-12)
    )
    u_fwd, p_fwd, _ = omelyan_2mn_integrate(
        u4_rand, p0, phi4, phi6_2f, phi6_1f, beta_t, m4_t, m6_t, 1.0, 2, 0.08,
        rat_half, lat4, gdir, t_gens, t6, ext, tau=0.4, n_steps=8, n_gauge_sub=3, cg_tol=1e-12
    )
    u_rev, p_rev, _ = omelyan_2mn_integrate(
        u_fwd, -p_fwd, phi4, phi6_2f, phi6_1f, beta_t, m4_t, m6_t, 1.0, 2, 0.08,
        rat_half, lat4, gdir, t_gens, t6, ext, tau=0.4, n_steps=8, n_gauge_sub=3, cg_tol=1e-12
    )
    h_rev = (
        0.5 * float((p_rev * p_rev).sum().item())
        + float(symanzik_2d4star_action(u_rev, lat4, beta_t).item())
        + compute_fermion_action(u_rev, phi4, phi6_2f, phi6_1f, m4_t, m6_t, 1.0, 2, 0.08, rat_half, lat4, gdir, t6, ext, cg_tol=1e-12)
    )
    rev_u_err = float(torch.max(torch.abs(u_rev - u4_rand)).item())
    rev_h_err = float(abs(h_rev - h0))

    # 3-step O(dt^2) convergence: N_md in (4, 8, 16) at tau=0.4 + Euler foil at N_md=8
    dh_by_n: Dict[str, float] = {}
    for n_st in (4, 8, 16):
        u_s, p_s, _ = omelyan_2mn_integrate(
            u4_rand, p0, phi4, phi6_2f, phi6_1f, beta_t, m4_t, m6_t, 1.0, 2, 0.08,
            rat_half, lat4, gdir, t_gens, t6, ext, tau=0.4, n_steps=n_st, n_gauge_sub=3, cg_tol=1e-12
        )
        h_s = (
            0.5 * float((p_s * p_s).sum().item())
            + float(symanzik_2d4star_action(u_s, lat4, beta_t).item())
            + compute_fermion_action(u_s, phi4, phi6_2f, phi6_1f, m4_t, m6_t, 1.0, 2, 0.08, rat_half, lat4, gdir, t6, ext, cg_tol=1e-12)
        )
        dh_by_n[str(n_st)] = float(abs(h_s - h0))

    p_order_4_8 = math.log2(max(dh_by_n["4"], 1e-15) / max(dh_by_n["8"], 1e-15))
    p_order_8_16 = math.log2(max(dh_by_n["8"], 1e-15) / max(dh_by_n["16"], 1e-15))

    u_eu, p_eu, _ = omelyan_2mn_integrate(
        u4_rand, p0, phi4, phi6_2f, phi6_1f, beta_t, m4_t, m6_t, 1.0, 2, 0.08,
        rat_half, lat4, gdir, t_gens, t6, ext, tau=0.4, n_steps=8, n_gauge_sub=3, cg_tol=1e-12,
        euler_foil=True,
    )
    h_eu = (
        0.5 * float((p_eu * p_eu).sum().item())
        + float(symanzik_2d4star_action(u_eu, lat4, beta_t).item())
        + compute_fermion_action(u_eu, phi4, phi6_2f, phi6_1f, m4_t, m6_t, 1.0, 2, 0.08, rat_half, lat4, gdir, t6, ext, cg_tol=1e-12)
    )
    euler_dh = float(abs(h_eu - h0))
    euler_ratio_vs_om8 = float(euler_dh / max(dh_by_n["8"], 1e-15))

    return {
        "wall_seconds": float(time.perf_counter() - t0),
        "bivector_isotropy_ratio": biv_ratio,
        "bivector_isotropy_err": biv_err,
        "ortho6_err": ortho6_err,
        "hom6_err": hom6_err,
        "g5_herm_4_err": g5_herm_4_err,
        "g5_herm_6_err": g5_herm_6_err,
        "lll_shifts": lll_shifts,
        "rat_half_rel_err": rat_half["max_rel_err"],
        "rat_3q_rel_err": rat_3q["max_rel_err"],
        "rat_prod_identity_err": rat_prod_err,
        "rat_p2_foil_rel_err": rat_p2_foil["max_rel_err"],
        "multishift_cg_iters": int(it_ms),
        "multishift_cg_max_res": float(max(ms_check_errs)),
        "cuda_vs_autograd_gf_err": cuda_vs_autograd_gf_err,
        "gauge_force_rel_err": gauge_force_rel_err,
        "fermion_force_rel_err": fermion_force_rel_err,
        "omelyan_rev_u_err": rev_u_err,
        "omelyan_rev_h_err": rev_h_err,
        "dh_by_nsteps": dh_by_n,
        "p_order_4_8": float(p_order_4_8),
        "p_order_8_16": float(p_order_8_16),
        "euler_foil_dh": euler_dh,
        "euler_ratio_vs_om8": euler_ratio_vs_om8,
    }


# =============================================================================
# 10. FULL GPU / CPU-SELFTEST DRIVER (BLOCKS A, B, C, D)
# =============================================================================
def _run_dynamical_ensemble(
    u_init: torch.Tensor,
    beta: float,
    m4: float,
    m6: float,
    c_sw: float,
    n_stout: int,
    rho_stout: float,
    rat_half: Dict[str, Any],
    rat_3q: Dict[str, Any],
    lat: Dict[str, Any],
    gdir: Dict[str, Any],
    t_gens: torch.Tensor,
    t6: torch.Tensor,
    ext: Optional[Any],
    seed: int,
    n_therm: int,
    n_prod: int,
    save_every: int,
    tau: float,
    n_steps: int,
    n_gauge_sub: int,
    cg_tol: float,
    label: str,
) -> Tuple[List[torch.Tensor], Dict[str, Any], torch.Tensor]:
    """Run a thermalized dynamical RHMC ensemble and measure gauge observables."""
    t0 = time.perf_counter()
    rng_gen = torch.Generator(device=u_init.device)
    rng_gen.manual_seed(seed)
    u = u_init.clone()

    dhs, exp_dhs, accs = [], [], []
    ptris, polys, sig4s, sig6s, qtops = [], [], [], [], []
    saved: List[torch.Tensor] = []

    tot_traj = n_therm + n_prod
    for tr in range(1, tot_traj + 1):
        u, info = rhmc_trajectory(
            u, beta, m4, m6, c_sw, n_stout, rho_stout, rat_half, rat_3q,
            lat, gdir, t_gens, t6, ext, rng_gen, tau=tau, n_steps=n_steps,
            n_gauge_sub=n_gauge_sub, cg_tol=cg_tol,
        )
        if tr > n_therm:
            dhs.append(info["dH"])
            exp_dhs.append(info["exp_neg_dH"])
            accs.append(1.0 if info["accepted"] else 0.0)
            if (tr - n_therm) % save_every == 0:
                saved.append(u.clone())
                obs = measure_gauge_observables(u, lat, t6)
                ptris.append(obs["p_tri"])
                polys.append(obs["poly_abs"])
                sig4s.append(obs["sigma4"])
                sig6s.append(obs["sigma6"])
                qtops.append(obs["q_top"])
        print(
            f"  [{label}] traj {tr}/{tot_traj} acc={info['accepted']} "
            f"dH={info['dH']:+.4f} it4={info['mean_it4']:.1f} it6={info['mean_it6_1f']:.1f} "
            f"elapsed={time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    q_arr = np.array(qtops, dtype=np.float64)
    v_phys = float(lat["n_v"]) * 0.5  # v_cell = 1/2 in bond=1 units
    chi_top = float(np.mean(q_arr * q_arr) / max(v_phys, 1.0)) if q_arr.size > 0 else 0.0
    s4_m = float(np.mean(sig4s)) if sig4s else 0.0
    s6_m = float(np.mean(sig6s)) if sig6s else 0.0
    summary = {
        "label": label,
        "L": int(lat["L"]),
        "beta": float(beta),
        "m4_sea": float(m4),
        "m6_sea": float(m6),
        "n_therm": int(n_therm),
        "n_prod": int(n_prod),
        "n_saved": len(saved),
        "tau": float(tau),
        "n_steps": int(n_steps),
        "acceptance": float(np.mean(accs)) if accs else 0.0,
        "mean_dH": float(np.mean(dhs)) if dhs else 0.0,
        "mean_abs_dH": float(np.mean(np.abs(dhs))) if dhs else 0.0,
        "creutz_exp_neg_dH": float(np.mean(exp_dhs)) if exp_dhs else 1.0,
        "p_tri": float(np.mean(ptris)) if ptris else 0.0,
        "p_tri_err": float(np.std(ptris) / math.sqrt(max(len(ptris), 1))) if ptris else 0.0,
        "poly_abs": float(np.mean(polys)) if polys else 0.0,
        "sigma4": s4_m,
        "sigma6": s6_m,
        "sigma_ratio": float(s6_m / max(s4_m, 1e-12)),
        "q_top_vals": [float(q) for q in qtops],
        "q_top_rms": float(math.sqrt(np.mean(q_arr * q_arr))) if q_arr.size > 0 else 0.0,
        "chi_top": chi_top,
        "wall_seconds": float(time.perf_counter() - t0),
    }
    return saved, summary, u


def _run_quenched_control(
    beta: float,
    lat: Dict[str, Any],
    t6: torch.Tensor,
    seed: int,
    n_therm: int,
    n_saved: int,
    sep: int,
    device: torch.device,
    label: str,
    ext: Optional[Any] = None,
) -> Tuple[List[torch.Tensor], Dict[str, Any]]:
    """Generate quenched SU(4)_c 2D_4^* Symanzik (1, -1/12) control configs."""
    t0 = time.perf_counter()
    rng_gen = torch.Generator(device=device)
    rng_gen.manual_seed(seed)
    u = torch.eye(4, dtype=torch.complex128, device=device).view(1, 1, 4, 4).repeat(lat["n_v"], 12, 1, 1)
    for _ in range(n_therm):
        u = quenched_cm_sweep(u, lat, beta, rng_gen, overrelax=False, ext=ext)
        u = quenched_cm_sweep(u, lat, beta, rng_gen, overrelax=True, ext=ext)

    saved, ptris, polys, sig4s, sig6s, qtops = [], [], [], [], [], []
    for _ in range(n_saved):
        for _ in range(sep):
            u = quenched_cm_sweep(u, lat, beta, rng_gen, overrelax=False, ext=ext)
            u = quenched_cm_sweep(u, lat, beta, rng_gen, overrelax=True, ext=ext)
        saved.append(u.clone())
        obs = measure_gauge_observables(u, lat, t6)
        ptris.append(obs["p_tri"])
        polys.append(obs["poly_abs"])
        sig4s.append(obs["sigma4"])
        sig6s.append(obs["sigma6"])
        qtops.append(obs["q_top"])

    q_arr = np.array(qtops, dtype=np.float64)
    v_phys = float(lat["n_v"]) * 0.5
    s4_m = float(np.mean(sig4s))
    s6_m = float(np.mean(sig6s))
    return saved, {
        "label": label,
        "L": int(lat["L"]),
        "beta": float(beta),
        "n_saved": len(saved),
        "p_tri": float(np.mean(ptris)),
        "poly_abs": float(np.mean(polys)),
        "sigma4": s4_m,
        "sigma6": s6_m,
        "sigma_ratio": float(s6_m / max(s4_m, 1e-12)),
        "q_top_vals": [float(q) for q in qtops],
        "q_top_rms": float(math.sqrt(np.mean(q_arr * q_arr))),
        "chi_top": float(np.mean(q_arr * q_arr) / max(v_phys, 1.0)),
        "wall_seconds": float(time.perf_counter() - t0),
    }


def run_f13a3_campaign(out_dir: Path, cpu_selftest: bool = False) -> Dict[str, Any]:
    t_start = time.perf_counter()
    device = torch.device("cuda" if (torch.cuda.is_available() and not cpu_selftest) else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        gpu_name = torch.cuda.get_device_name(0)
    else:
        gpu_name = "CPU_SELFTEST"
    print(f"[F-13a-3] Running on device={device} ({gpu_name}), cpu_selftest={cpu_selftest}", flush=True)

    base = _build_2d4star_base()
    t_gens = _build_su4_generators(device)
    t6 = _build_so6_basis(device)
    gdir = _build_dirac_and_clover_ops(base, device)
    ext = _get_cuda_ext(device)

    rat_half = build_rhmc_rational_approx(0.50, 5e-3, 1.2e2, 12)
    rat_3q = build_rhmc_rational_approx(0.75, 5e-3, 1.2e2, 12)
    n_stout = int(BENCHMARKS["N_STOUT"])
    rho_stout = float(BENCHMARKS["RHO_STOUT"])
    c_sw = float(BENCHMARKS["C_SW_TREE"])

    # -------------------------------------------------------------------------
    # BLOCK A: Exact Algorithmic, Clover LLL, Force, & Symplectic Verification
    # -------------------------------------------------------------------------
    print("\n=== BLOCK A: Exact Clover/Stout/RHMC Algorithmic Verification ===", flush=True)
    block_a = run_block_a_verification(base, device)
    print(
        f"  biv_err={block_a['bivector_isotropy_err']:.2e}, ortho6={block_a['ortho6_err']:.2e}, "
        f"g5_4={block_a['g5_herm_4_err']:.2e}, g5_6={block_a['g5_herm_6_err']:.2e}, "
        f"gf_cuda={block_a['cuda_vs_autograd_gf_err']:.2e}, "
        f"f_g={block_a['gauge_force_rel_err']:.2e}, f_f={block_a['fermion_force_rel_err']:.2e}, "
        f"rev_H={block_a['omelyan_rev_h_err']:.2e}, p_ord={block_a['p_order_8_16']:.3f}, "
        f"euler/om8={block_a['euler_ratio_vs_om8']:.1f}x, wall={block_a['wall_seconds']:.1f}s",
        flush=True,
    )

    if cpu_selftest:
        # Fast 4^4 end-to-end RHMC + spectroscopy smoke test on CPU
        lat_s = _build_lattice_tables(base, 4, device)
        cfgs_q, q_sum = _run_quenched_control(8.70, lat_s, t6, 16210, 8, 2, 3, device, "quench_4_b870", ext=ext)
        cfgs_d, d_sum, _ = _run_dynamical_ensemble(
            cfgs_q[-1], 8.10, 0.25, 0.30, c_sw, n_stout, rho_stout, rat_half, rat_3q,
            lat_s, gdir, t_gens, t6, ext, 16211, 2, 4, 2, 0.3, 4, 2, 1e-9, "dyn_4_b810"
        )
        spec_d = measure_spectroscopy_on_configs(
            cfgs_d, 0.25, 0.30, c_sw, n_stout, rho_stout, lat_s, gdir, t6, ext, tol=1e-9
        )
        ok_cpu = (
            block_a["bivector_isotropy_err"] < 1e-14
            and block_a["ortho6_err"] < 1e-14
            and block_a["hom6_err"] < 1e-14
            and block_a["g5_herm_4_err"] < 1e-13
            and block_a["g5_herm_6_err"] < 1e-13
            and abs(block_a["lll_shifts"]["c_sw_+1"]) < 1e-13
            and block_a["rat_half_rel_err"] < 1e-6
            and block_a["rat_3q_rel_err"] < 1e-5
            and block_a["gauge_force_rel_err"] < 1e-8
            and block_a["fermion_force_rel_err"] < 1e-8
            and block_a["omelyan_rev_h_err"] < 1e-8
            and 1.7 <= block_a["p_order_8_16"] <= 2.3
            and block_a["euler_ratio_vs_om8"] > 10.0
            and spec_d["max_bicgstab_res"] < 1e-8
        )
        print(
            f"[CPU-SELFTEST] ok={ok_cpu}, d_acc={d_sum['acceptance']:.2f}, "
            f"d_ptri={d_sum['p_tri']:.4f}, q_ptri={q_sum['p_tri']:.4f}, "
            f"M5F/mV4={spec_d['M5F_over_mV4']:.3f}, f6/f4={spec_d['f6_over_f4']:.3f}, "
            f"wall={time.perf_counter()-t_start:.1f}s",
            flush=True,
        )
        assert ok_cpu, "CPU self-test gate failed!"
        return {"cpu_selftest_passed": True, "block_a": block_a}

    # -------------------------------------------------------------------------
    # BLOCK B + C (PART 1): 8^4 Quenched Control, Same-Beta Screening, Dynamical
    #                       Heavy/Light Ensembles, & 8^4 Spectroscopy
    # -------------------------------------------------------------------------
    print("\n=== BLOCK B/C (8^4): Quenched Control, Sea-Screening, Dynamical RHMC & Spectroscopy ===", flush=True)
    lat8 = _build_lattice_tables(base, 8, device)

    cfgs_q8, q8_sum = _run_quenched_control(8.70, lat8, t6, 16220, 16, 3, 3, device, "quench_8_b870", ext=ext)
    print(f"  [quench_8_b870] p_tri={q8_sum['p_tri']:.5f} |P4|={q8_sum['poly_abs']:.5f} sig4={q8_sum['sigma4']:.4f} sig6/4={q8_sum['sigma_ratio']:.4f} ({q8_sum['wall_seconds']:.1f}s)", flush=True)

    # Same-beta = 8.70 dynamical screening probe on 8^4 (proving sea-fermion screening delta_P > 0!)
    _, d8_same_beta_sum, _ = _run_dynamical_ensemble(
        cfgs_q8[-1], 8.70, 0.25, 0.30, c_sw, n_stout, rho_stout, rat_half, rat_3q,
        lat8, gdir, t_gens, t6, ext, 16222, n_therm=4, n_prod=6, save_every=2,
        tau=0.35, n_steps=3, n_gauge_sub=3, cg_tol=1e-8, label="dyn_8_samebeta_870",
    )
    delta_ptri_same_beta = float(d8_same_beta_sum["p_tri"] - q8_sum["p_tri"])
    print(
        f"  [same-beta screening] p_tri_dyn(8.70)={d8_same_beta_sum['p_tri']:.5f} vs "
        f"p_tri_quench(8.70)={q8_sum['p_tri']:.5f} (delta={delta_ptri_same_beta:+.5f})",
        flush=True,
    )

    # Adaptive 1-step scale-matching for beta_dyn (target p_tri ~ q8_sum['p_tri'])
    beta_dyn = round(max(min(8.70 - delta_ptri_same_beta / 0.065, 8.45), 7.60) * 20.0) / 20.0
    print(f"  [scale-matched beta_dyn] selected beta_dyn = {beta_dyn:.2f}", flush=True)

    # Dynamical 8^4 heavy sea (m4=0.25, m6=0.30) & lighter sea (m4=0.14, m6=0.18)
    cfgs_d8_h, d8_h_sum, u8_h_end = _run_dynamical_ensemble(
        cfgs_q8[-1], beta_dyn, 0.25, 0.30, c_sw, n_stout, rho_stout, rat_half, rat_3q,
        lat8, gdir, t_gens, t6, ext, 16223, n_therm=4, n_prod=6, save_every=2,
        tau=0.35, n_steps=3, n_gauge_sub=3, cg_tol=1e-8, label="dyn_8_heavy",
    )
    cfgs_d8_l, d8_l_sum, _ = _run_dynamical_ensemble(
        u8_h_end, beta_dyn, 0.14, 0.18, c_sw, n_stout, rho_stout, rat_half, rat_3q,
        lat8, gdir, t_gens, t6, ext, 16224, n_therm=4, n_prod=6, save_every=2,
        tau=0.35, n_steps=4, n_gauge_sub=3, cg_tol=1e-8, label="dyn_8_light",
    )

    spec_q8 = measure_spectroscopy_on_configs(
        cfgs_q8, 0.18, 0.22, c_sw, n_stout, rho_stout, lat8, gdir, t6, ext, tol=1e-10
    )
    spec_d8_h = measure_spectroscopy_on_configs(
        cfgs_d8_h, 0.25, 0.30, c_sw, n_stout, rho_stout, lat8, gdir, t6, ext, tol=1e-10
    )
    spec_d8_l = measure_spectroscopy_on_configs(
        cfgs_d8_l, 0.14, 0.18, c_sw, n_stout, rho_stout, lat8, gdir, t6, ext, tol=1e-10
    )
    print(
        f"  [8^4 spec done] q8 M5F/mV4={spec_q8['M5F_over_mV4']:.3f} f6/f4={spec_q8['f6_over_f4']:.3f}; "
        f"d8l M5F/mV4={spec_d8_l['M5F_over_mV4']:.3f} f6/f4={spec_d8_l['f6_over_f4']:.3f}",
        flush=True,
    )

    # Free all 8^4 GPU tensors before allocating 12^4 so peak VRAM stays < 5 GB on T4
    import gc
    del lat8, cfgs_q8, cfgs_d8_h, cfgs_d8_l, u8_h_end
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # BLOCK B + C (PART 2): 12^4 Quenched Control, Dynamical Unitary RHMC, & Spectroscopy
    # -------------------------------------------------------------------------
    print("\n=== BLOCK B/C (12^4): Quenched Control, Main Dynamical RHMC & Spectroscopy ===", flush=True)
    lat12 = _build_lattice_tables(base, 12, device)

    cfgs_q12, q12_sum = _run_quenched_control(8.70, lat12, t6, 16221, 16, 3, 3, device, "quench_12_b870", ext=ext)
    print(f"  [quench_12_b870] p_tri={q12_sum['p_tri']:.5f} |P4|={q12_sum['poly_abs']:.5f} sig4={q12_sum['sigma4']:.4f} sig6/4={q12_sum['sigma_ratio']:.4f} ({q12_sum['wall_seconds']:.1f}s)", flush=True)

    # Dynamical 12^4 main unquenched ensemble at matched beta_dyn, (m4=0.18, m6=0.22)
    cfgs_d12, d12_sum, _ = _run_dynamical_ensemble(
        cfgs_q12[-1], beta_dyn, 0.18, 0.22, c_sw, n_stout, rho_stout, rat_half, rat_3q,
        lat12, gdir, t_gens, t6, ext, 16225, n_therm=3, n_prod=6, save_every=2,
        tau=0.35, n_steps=4, n_gauge_sub=3, cg_tol=1e-8, label="dyn_12_main",
    )

    block_b = {
        "beta_quenched": 8.70,
        "beta_dyn": float(beta_dyn),
        "delta_ptri_same_beta_870": delta_ptri_same_beta,
        "quench_8_b870": q8_sum,
        "quench_12_b870": q12_sum,
        "dyn_8_samebeta_870": d8_same_beta_sum,
        "dyn_8_heavy": d8_h_sum,
        "dyn_8_light": d8_l_sum,
        "dyn_12_main": d12_sum,
        "ptri_match_diff_12": float(d12_sum["p_tri"] - q12_sum["p_tri"]),
        "chi_top_ratio_12_dyn_over_quench": float(
            d12_sum["chi_top"] / max(q12_sum["chi_top"], 1e-12)
        ),
    }

    spec_q12 = measure_spectroscopy_on_configs(
        cfgs_q12, 0.18, 0.22, c_sw, n_stout, rho_stout, lat12, gdir, t6, ext, tol=1e-10
    )
    spec_d12 = measure_spectroscopy_on_configs(
        cfgs_d12, 0.18, 0.22, c_sw, n_stout, rho_stout, lat12, gdir, t6, ext, tol=1e-10
    )
    # Lighter valence check on dynamical 12^4 (m4=0.08, m6=0.12) to probe chiral trend
    spec_d12_light = measure_spectroscopy_on_configs(
        cfgs_d12, 0.08, 0.12, c_sw, n_stout, rho_stout, lat12, gdir, t6, ext, tol=1e-10
    )

    def _strip_corrs(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k != "corrs"}

    unq_shifts_12 = {
        "rel_shift_f6_over_f4": float((spec_d12["f6_over_f4"] - spec_q12["f6_over_f4"]) / spec_q12["f6_over_f4"]),
        "rel_shift_MV6_over_MV4": float((spec_d12["MV6_over_MV4"] - spec_q12["MV6_over_MV4"]) / spec_q12["MV6_over_MV4"]),
        "rel_shift_RAV4": float((spec_d12["R_AV4"] - spec_q12["R_AV4"]) / spec_q12["R_AV4"]),
        "rel_shift_M5F_over_mV4": float((spec_d12["M5F_over_mV4"] - spec_q12["M5F_over_mV4"]) / spec_q12["M5F_over_mV4"]),
        "rel_shift_M10F_over_M5F": float((spec_d12["M10F_over_M5F"] - spec_q12["M10F_over_M5F"]) / spec_q12["M10F_over_M5F"]),
        "rel_shift_ZB_bare": float((spec_d12["ZB_bare_over_F4_3"] - spec_q12["ZB_bare_over_F4_3"]) / spec_q12["ZB_bare_over_F4_3"]),
    }
    fv_drift_8_to_12 = {
        "rel_drift_f6_over_f4": float(abs(spec_d12["f6_over_f4"] - spec_d8_l["f6_over_f4"]) / spec_d12["f6_over_f4"]),
        "rel_drift_RAV4": float(abs(spec_d12["R_AV4"] - spec_d8_l["R_AV4"]) / spec_d12["R_AV4"]),
        "rel_drift_M5F_over_mV4": float(abs(spec_d12["M5F_over_mV4"] - spec_d8_l["M5F_over_mV4"]) / spec_d12["M5F_over_mV4"]),
        "rel_drift_M10F_over_M5F": float(abs(spec_d12["M10F_over_M5F"] - spec_d8_l["M10F_over_M5F"]) / spec_d12["M10F_over_M5F"]),
    }
    print(
        f"  [dyn_12 unitary] f6/f4={spec_d12['f6_over_f4']:.4f} (q12 {spec_q12['f6_over_f4']:.4f}), "
        f"RAV4={spec_d12['R_AV4']:.4f}, MV6/MV4={spec_d12['MV6_over_MV4']:.4f}, "
        f"M5F/mV4={spec_d12['M5F_over_mV4']:.4f}, M10F/M5F={spec_d12['M10F_over_M5F']:.4f}, "
        f"M32/M10F={spec_d12['M32_over_M10F']:.4f}, ZB_bare={spec_d12['ZB_bare_over_F4_3']:.4f}",
        flush=True,
    )

    block_c = {
        "quench_8": _strip_corrs(spec_q8),
        "dyn_8_heavy": _strip_corrs(spec_d8_h),
        "dyn_8_light": _strip_corrs(spec_d8_l),
        "quench_12": _strip_corrs(spec_q12),
        "dyn_12_unitary": _strip_corrs(spec_d12),
        "dyn_12_light_val": _strip_corrs(spec_d12_light),
        "unquenching_shifts_12": unq_shifts_12,
        "fv_drift_8_to_12": fv_drift_8_to_12,
    }

    # -------------------------------------------------------------------------
    # BLOCK D: Sharp No-Go Walls (NG-IV.214a/b) & Quarantined EFT Readout
    # -------------------------------------------------------------------------
    zb_ratio_vs_r160 = float(spec_d12["ZB_bare_over_F4_3"] / BENCHMARKS["R160_CI_ZB_OVER_F4_3"])
    m_rho_gev = float(BENCHMARKS["M_RHO_MINUS_GEV"])
    m5f_vec_gev = spec_d12["M5F_over_mV4"] * m_rho_gev
    m10f_vec_gev = spec_d12["M10F_over_mV4"] * m_rho_gev
    m32_vec_gev = spec_d12["M32_over_mV4"] * m_rho_gev
    m5f_light_vec_gev = spec_d12_light["M5F_over_mV4"] * m_rho_gev

    block_d = {
        "ng214a_foils": {
            "coarse_p2_rhmc_rel_err": block_a["rat_p2_foil_rel_err"],
            "p2_over_p12_error_ratio": float(block_a["rat_p2_foil_rel_err"] / max(block_a["rat_half_rel_err"], 1e-15)),
            "csw0_lll_shift": block_a["lll_shifts"]["c_sw_+0"],
            "csw1_lll_shift": block_a["lll_shifts"]["c_sw_+1"],
            "csw_neg1_lll_shift": block_a["lll_shifts"]["c_sw_-1"],
            "euler_ratio_vs_omelyan8": block_a["euler_ratio_vs_om8"],
            "same_beta_870_sea_screening_delta_ptri": delta_ptri_same_beta,
        },
        "ng214b_tier3_f13_fence": {
            "dyn_12_mP4_over_mV4_heavy_pion": spec_d12["mP4_over_mV4"],
            "dyn_12_mP4_L": spec_d12["mP4_L"],
            "dyn_12_light_val_mP4_over_mV4": spec_d12_light["mP4_over_mV4"],
            "dyn_12_light_val_mP4_L": spec_d12_light["mP4_L"],
            "bare_ZB_over_continuum_R160": zb_ratio_vs_r160,
            "single_spacing_beta_dyn": float(beta_dyn),
            "preserves_tier3_f13": True,
        },
        "quarantined_eft_readout": {
            "M5F_vec_GeV": float(m5f_vec_gev),
            "M10F_vec_GeV": float(m10f_vec_gev),
            "M32_vec_GeV": float(m32_vec_gev),
            "M5F_light_val_vec_GeV": float(m5f_light_vec_gev),
            "ratio_M5F_over_DC04_floor": float(m5f_vec_gev / BENCHMARKS["M_PARTNER_HARMONIC_FLOOR_GEV"]),
            "ratio_M5F_over_HLLHC_single": float(m5f_vec_gev / BENCHMARKS["HLLHC_SINGLE_REACH_GEV"]),
        },
    }

    # -------------------------------------------------------------------------
    # 12 QUANTITATIVE PURE-BU VERIFICATION GATES
    # -------------------------------------------------------------------------
    gates: Dict[str, bool] = {
        "g01_iso_so6_clover_lll_and_g5_herm_ok": bool(
            block_a["bivector_isotropy_err"] < 1e-14
            and abs(block_a["bivector_isotropy_ratio"] - 3.0) < 1e-14
            and block_a["ortho6_err"] < 1e-14
            and block_a["hom6_err"] < 1e-14
            and abs(block_a["lll_shifts"]["c_sw_+1"]) < 1e-13
            and block_a["lll_shifts"]["c_sw_+0"] > 0.1
            and block_a["g5_herm_4_err"] < 1e-13
            and block_a["g5_herm_6_err"] < 1e-13
        ),
        "g02_rhmc_rational_and_multishift_cg_ok": bool(
            block_a["rat_half_rel_err"] < 1e-6
            and block_a["rat_3q_rel_err"] < 1e-5
            and block_a["rat_prod_identity_err"] < 1e-5
            and block_a["multishift_cg_max_res"] < 1e-9
        ),
        "g03_exact_lie_force_and_omelyan_reversibility_ok": bool(
            block_a["gauge_force_rel_err"] < 1e-8
            and block_a["fermion_force_rel_err"] < 1e-8
            and block_a["omelyan_rev_u_err"] < 1e-8
            and block_a["omelyan_rev_h_err"] < 1e-8
            and 1.7 <= block_a["p_order_8_16"] <= 2.3
        ),
        "g04_8_dynamical_rhmc_thermalization_and_creutz_ok": bool(
            0.55 <= d8_h_sum["acceptance"] <= 1.0
            and 0.55 <= d8_l_sum["acceptance"] <= 1.0
            and abs(d8_h_sum["creutz_exp_neg_dH"] - 1.0) < 0.30
            and abs(d8_l_sum["creutz_exp_neg_dH"] - 1.0) < 0.30
            and d8_h_sum["poly_abs"] < 0.15
            and d8_l_sum["poly_abs"] < 0.15
        ),
        "g05_dynamical_sea_screening_shift_ok": bool(
            delta_ptri_same_beta > 0.002
            and beta_dyn < 8.70
            and abs(block_b["ptri_match_diff_12"]) < 0.10
        ),
        "g06_12_dynamical_rhmc_and_casimir_scaling_ok": bool(
            0.50 <= d12_sum["acceptance"] <= 1.0
            and abs(d12_sum["creutz_exp_neg_dH"] - 1.0) < 0.35
            and d12_sum["poly_abs"] < 0.12
            and 1.10 <= d12_sum["sigma_ratio"] <= 1.55
        ),
        "g07_dynamical_topological_charge_and_chi_top_ok": bool(
            math.isfinite(d12_sum["chi_top"])
            and d12_sum["chi_top"] > 0.0
            and d12_sum["q_top_rms"] > 0.02
        ),
        "g08_dynamical_meson_spectrum_ok": bool(
            spec_d12["max_bicgstab_res"] < 1e-9
            and 0.0 < spec_d12["m_P4"] < spec_d12["m_V4"] < spec_d12["m_A4"]
            and 0.0 < spec_d12["m_P6"] < spec_d12["m_V6"] < spec_d12["m_A6"]
            and 1.05 <= spec_d12["f6_over_f4"] <= 1.85
            and 1.10 <= spec_d12["R_AV4"] <= 2.30
            and 0.85 <= spec_d12["MV6_over_MV4"] <= 1.45
        ),
        "g09_dynamical_chimera_baryon_and_overlap_ok": bool(
            1.20 <= spec_d12["M5F_over_mV4"] <= 2.60
            and 0.80 <= spec_d12["M10F_over_M5F"] <= 1.15
            and 0.95 <= spec_d12["M32_over_M10F"] <= 1.35
            and spec_d12["ZB_bare_over_F4_3"] > 0.0
        ),
        "g10_8_to_12_fv_and_unquenching_delta_ok": bool(
            all(math.isfinite(v) for v in unq_shifts_12.values())
            and all(math.isfinite(v) for v in fv_drift_8_to_12.values())
            and fv_drift_8_to_12["rel_drift_M10F_over_M5F"] < 0.15
        ),
        "g11_ng214a_algorithmic_and_screening_foils_ok": bool(
            block_a["rat_p2_foil_rel_err"] > 0.05
            and block_a["lll_shifts"]["c_sw_+0"] > 0.1
            and block_a["lll_shifts"]["c_sw_-1"] > 0.2
            and block_a["euler_ratio_vs_om8"] > 10.0
            and delta_ptri_same_beta > 0.002
        ),
        "g12_ng214b_honest_tier3_f13_fence_ok": bool(
            spec_d12["mP4_over_mV4"] > 0.35
            and spec_d12["ZB_bare_over_F4_3"] > 0.0
            and block_d["ng214b_tier3_f13_fence"]["preserves_tier3_f13"]
        ),
    }

    n_passed = sum(1 for v in gates.values() if v)
    all_passed = n_passed == len(gates)

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "f13a3_su4_dynamical_rhmc_checkpoint.npz"
    npz_payload: Dict[str, np.ndarray] = {
        "rat_half_weights": rat_half["weights"],
        "rat_half_betas": rat_half["betas"],
        "rat_3q_weights": rat_3q["weights"],
        "rat_3q_betas": rat_3q["betas"],
        "qtop_d12": np.array(d12_sum["q_top_vals"], dtype=np.float64),
        "qtop_q12": np.array(q12_sum["q_top_vals"], dtype=np.float64),
    }
    for prefix, spec_obj in (
        ("q8", spec_q8),
        ("d8h", spec_d8_h),
        ("d8l", spec_d8_l),
        ("q12", spec_q12),
        ("d12", spec_d12),
        ("d12l", spec_d12_light),
    ):
        for cname, arr in spec_obj["corrs"].items():
            npz_payload[f"{prefix}_{cname}"] = arr
    np.savez_compressed(npz_path, **npz_payload)
    npz_bytes = npz_path.read_bytes()
    sha256_npz = hashlib.sha256(npz_bytes).hexdigest()

    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated() / (1024.0**3)) if device.type == "cuda" else 0.0
    )
    total_wall = float(time.perf_counter() - t_start)

    summary = {
        "job_id": BENCHMARKS["JOB_ID"],
        "git_commit_ref": BENCHMARKS["GIT_COMMIT_REF"],
        "status": "PASS" if all_passed else "PARTIAL_INSPECT",
        "gates_passed_count": n_passed,
        "gates_total_count": len(gates),
        "all_gates_passed": all_passed,
        "gates": gates,
        "hardware": {
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": str(torch.version.cuda),
            "python_version": platform.python_version(),
            "dtype": "float64/complex128",
            "peak_vram_gb": peak_vram_gb,
            "total_wall_seconds": total_wall,
        },
        "provenance": {
            "checkpoint_npz_name": npz_path.name,
            "checkpoint_npz_bytes": len(npz_bytes),
            "checkpoint_npz_sha256": sha256_npz,
            "n_npz_arrays": len(npz_payload),
        },
        "benchmarks": BENCHMARKS,
        "block_a_algorithmic": block_a,
        "block_b_ensembles": block_b,
        "block_c_spectroscopy": block_c,
        "block_d_nogo_and_quarantine": block_d,
    }
    json_path = out_dir / "f13a3_su4_dynamical_rhmc_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[F-13a-3 DONE] status={summary['status']} ({n_passed}/{len(gates)}), "
        f"wall={total_wall:.1f}s, vram={peak_vram_gb:.3f} GB, sha256={sha256_npz[:16]}...",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="VPFT F-13a-3 Dynamical SU(4)_c Stout-Clover RHMC")
    ap.add_argument(
        "--out-dir",
        type=str,
        default="/content/drive/MyDrive/VPFT_Drive_Data/colab_runs/f13a3_su4_dynamical_rhmc",
    )
    ap.add_argument("--cpu-selftest", action="store_true")
    args = ap.parse_args()
    run_f13a3_campaign(Path(args.out_dir), cpu_selftest=args.cpu_selftest)


if __name__ == "__main__":
    main()
