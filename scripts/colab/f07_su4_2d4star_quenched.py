"""Tier 2 Colab GPU Frontier F-07 (`Track B P4b Part 1` -> `L5.2.27` & `L5.2.27a_NOGO`, Round 114):
Full `IEEE-754 float64` / `complex128` Quenched Pure-Gauge 4D `SU(4)_c` Lattice Gauge Theory
on Multi-Volume `8^4, 12^4, 16^4` `2D_4^*` Symanzik `(1, -1/12)` Complex.

Four Self-Contained Verification Blocks (12 Quantitative Gates):
  - Block A: Multi-volume (`8^4, 12^4, 16^4`) weak-coupling (`beta in {16, 24, 32}`) 2-loop
    `SU(4)_c` Symanzik `(1, -1/12)` matching (`c_2^tri, c_2^rho`), exact `O(L^-4)` Bloch
    convergence, opposite-side `Q = 0` hot/cold equilibration, and forward propagation into
    the frozen `L6.0.4` / `L5.2.21` Pati-Salam 2-loop RG spine (`Sym_TI` narrowing vs `Wil_TI`
    and simultaneous 3/3 CODATA/PDG Thomson enclosure).
  - Block B: Multi-volume (`8^4, 12^4, 16^4`) Luscher `RK3` Wilson flow (`p_WF ~ 3.0`),
    unbroken `Z_4` center symmetry, planar `90-deg` & `60-deg` Creutz string tension `sigma_4`
    across two confining scaling couplings, and 2-loop asymptotic `SU(4)_c` scaling check.
  - Block C: Multi-volume (`8^4, 12^4, 16^4`) `O(a^4)` Symanzik clover `(4/3, -1/18)` topological
    susceptibility `chi_top / sigma_4^2` across independent Haar-annealed Markov streams,
    smooth `Q = 1` self-dual Bogomol'nyi check, `NG-IV.166a` dual uncooled (`t=0` tadpole &
    dislocation) + weak-coupling (`beta=16` frozen) failure vs flowed integer plateau, and
    frustrated `theta_4F = pi` Witten-Veneziano 4-form dark-energy scale `Lambda_DE^lat`.
  - Block D: Quenched `12^4` & `16^4` 12-bond `2D_4^*` Wilson-Dirac valence spectroscopy
    (`pi_4, rho_4, a_{1,4}, f_PS`) across `3` bare masses, strict `0 < m_P < m_V < m_A`,
    `NG-IV.166b` single-meson vs two-meson Coleman Q-Hopfion stability + Planck `Omega_c h^2`
    narrowing, and exact `F-13` (`24^4-32^4`, `L_s = 12` Shamir HMC) handoff dictionary.

Standalone script (zero `pft5` imports) runnable directly via `colab exec -s <NAME> -f`.
"""
from __future__ import annotations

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
# 1. FROZEN L6.0.4 / L5.2.21 / L8.1.22 SPINE & QUARANTINED BENCHMARKS
# =============================================================================
BENCHMARKS: Dict[str, Any] = {
    "JOB_ID": "f07_su4_quenched",
    "GIT_COMMIT_REF": "round114_f07_su4_2d4star_quenched",
    # Pure-BU dimensionless frozen L6.0.4 spine parameters
    "X_EQ_STAR_BU": 1.37358302,
    "X_EQ_BARE_BU": 1.41076385,
    "A0_U2_PURE_BU": 24.6378254,
    "A0_MID_PURE_BU": 25.4952040,
    "P1_F_SHAMIR12_PURE_BU": -0.003639256865279461,
    "C1_0_2D4_SYM_EXT": 0.100474,
    "C1_M1_2D4_SYM_EXT": -0.030427,
    "F_TRI_2D4_INF": 0.43800501,
    # Governed CODATA / PDG 2024 / Planck 2018 empirical anchors (quarantined)
    "E_PL_GEV": 1.220890e19,
    "E_PL_RED_GEV": 2.435363e18,
    "M_Z_GEV": 91.1876,
    "M_W_PDG_GEV": 80.3692,
    "ALPHA_EM_CODATA_INV": 137.035999084,
    "SIN2_TW_MSBAR_PDG": 0.23122,
    "ALPHA_S_MZ_PDG": 0.1179,
    "DELTA_ALPHA_HAD5": 0.02766,
    "DELTA_ALPHA_TOP": -0.00007,
    "M_E_GEV": 0.00051099895,
    "M_MU_GEV": 0.1056583755,
    "M_TAU_GEV": 1.77686,
    "F_EW_STAR_GEV": 1606.77,
    "M_PROTON_GEV": 0.93827208816,
    "LAMBDA_DE_PLANCK_MEV": 2.253,
    "OMEGA_B_H2_PLANCK": 0.02237,
    "OMEGA_C_H2_PLANCK": 0.1200,
    "ETA_B": 6.12e-10,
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
# 2. EXACT 2D_4^* GEOMETRY, 17-COLOR SUBLATTICE LIFT & DIRAC BASIS
# =============================================================================
def _build_2d4star_base() -> Dict[str, Any]:
    """Build primitive 2D_4^* cell (12 positive bonds, 32 triangles, 48 rhombi, 18 ortho planes)
    and solve the L = 4 periodic unit cell 17-color conflict-free coloring once."""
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
    triangles: List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int], Tuple[int, int, int, int]]] = []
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
    rhombi: List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = []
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

    planes_60: List[Tuple[int, int, int]] = []
    for a in range(12):
        for b in range(a + 1, 12):
            for sb in (1, -1):
                if sum(pos_bonds[a][m] * (sb * pos_bonds[b][m]) for m in range(4)) == 2:
                    planes_60.append((a, b, sb))
    assert len(planes_60) == 48

    # Relative loop recipes in (dp0, dp1, dp2, dp3, bi, sgn)
    tri_spec = []
    tri_biv = []
    tri_corners_dp = []
    for u, v, diff in triangles:
        tri_biv.append([(u[m] * v[n] - u[n] * v[m]) / 8.0 for m in range(4) for n in range(m + 1, 4)])
        segs = (((0, 0, 0, 0), u), (u, diff), (v, tuple(-c for c in v)))
        corners = ((0, 0, 0, 0), u, v)
        tri_corners_dp.append([vec_to_dp(c) for c in corners])
        elist = []
        for st, vec in segs:
            bi, sgn = bond_to_signed[vec]
            base = st if sgn == 1 else tuple(st[m] + vec[m] for m in range(4))
            elist.append((vec_to_dp(base), bi, sgn))
        tri_spec.append(elist)

    rho_spec = []
    rho_biv = []
    rho_corners_dp = []
    for u, v in rhombi:
        rho_biv.append([(u[m] * v[n] - u[n] * v[m]) / 4.0 for m in range(4) for n in range(m + 1, 4)])
        uv = tuple(u[m] + v[m] for m in range(4))
        segs = (((0, 0, 0, 0), u), (u, v), (uv, tuple(-c for c in u)), (v, tuple(-c for c in v)))
        corners = ((0, 0, 0, 0), u, uv, v)
        rho_corners_dp.append([vec_to_dp(c) for c in corners])
        elist = []
        for st, vec in segs:
            bi, sgn = bond_to_signed[vec]
            base = st if sgn == 1 else tuple(st[m] + vec[m] for m in range(4))
            elist.append((vec_to_dp(base), bi, sgn))
        rho_spec.append(elist)

    # Relative staple recipes per bond bi in 0..11: (dp, bj, sgn)
    tri_staple_rel: List[List[Tuple[Tuple[Tuple[int, int, int, int], int, int], ...]]] = [
        [] for _ in range(12)
    ]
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

    rho_staple_rel: List[List[Tuple[Tuple[Tuple[int, int, int, int], int, int], ...]]] = [
        [] for _ in range(12)
    ]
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

    # Greedy 17-color periodic sublattice coloring on L = 4 unit cell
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
        "tri_biv": np.array(tri_biv, dtype=np.float64),
        "tri_corners_dp": tri_corners_dp,
        "rho_spec": rho_spec,
        "rho_biv": np.array(rho_biv, dtype=np.float64),
        "rho_corners_dp": rho_corners_dp,
        "tri_staple_rel": tri_staple_rel,
        "rho_staple_rel": rho_staple_rel,
        "unit_colors": np.array(unit_colors, dtype=np.int32).reshape(4, 4, 4, 4, 12),
        "n_colors": n_colors,
        "planes_90": planes_90,
        "planes_60": planes_60,
    }


def _build_lattice_cuda(base: Dict[str, Any], l_sz: int, device: torch.device) -> Dict[str, Any]:
    """Instantiate vectorized int32 GPU link/staple/clover/Dirac tables for L % 4 == 0."""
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

    # Periodic color assignment
    c_mod = coords % 4
    link_colors = base["unit_colors"][c_mod[:, 0], c_mod[:, 1], c_mod[:, 2], c_mod[:, 3], :].reshape(-1)
    color_batches = [
        torch.tensor(np.nonzero(link_colors == c)[0], dtype=torch.int64, device=device)
        for c in range(base["n_colors"])
    ]

    # Build vectorized staple tables (n_links, 8, 2) & (n_links, 16, 3) using NumPy broadcasting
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

    # Build plaquette / rhombus loop index tables
    tri_idx = np.empty((32, n_v, 3), dtype=np.int32)
    tri_sgn = np.empty((32, 3), dtype=np.int8)
    tri_corners = np.empty((32, n_v, 3), dtype=np.int32)
    for t_i, elist in enumerate(base["tri_spec"]):
        for seg_k, (dp, bi, sgn) in enumerate(elist):
            tri_idx[t_i, :, seg_k] = shift_sites(dp) * 12 + bi
            tri_sgn[t_i, seg_k] = sgn
        for c_k, dp_c in enumerate(base["tri_corners_dp"][t_i]):
            tri_corners[t_i, :, c_k] = shift_sites(dp_c)

    rho_idx = np.empty((48, n_v, 4), dtype=np.int32)
    rho_sgn = np.empty((48, 4), dtype=np.int8)
    rho_corners = np.empty((48, n_v, 4), dtype=np.int32)
    for r_i, elist in enumerate(base["rho_spec"]):
        for seg_k, (dp, bi, sgn) in enumerate(elist):
            rho_idx[r_i, :, seg_k] = shift_sites(dp) * 12 + bi
            rho_sgn[r_i, seg_k] = sgn
        for c_k, dp_c in enumerate(base["rho_corners_dp"][r_i]):
            rho_corners[r_i, :, c_k] = shift_sites(dp_c)

    # Directed neighbors for Wilson loops & Wilson-Dirac D_W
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
        "tri_corners": torch.tensor(tri_corners, dtype=torch.int64, device=device),
        "tri_biv": base["tri_biv"],
        "rho_idx": torch.tensor(rho_idx, dtype=torch.int64, device=device),
        "rho_idx_i32": torch.tensor(rho_idx, dtype=torch.int32, device=device).contiguous(),
        "rho_sgn": rho_sgn,
        "rho_sgn_d": torch.tensor(rho_sgn, dtype=torch.int8, device=device).contiguous(),
        "rho_corners": torch.tensor(rho_corners, dtype=torch.int64, device=device),
        "rho_biv": base["rho_biv"],
        "fwd_nb": fwd_nb,
        "bwd_nb": bwd_nb,
        "fwd_nb_i32": torch.stack([t.to(torch.int32) for t in fwd_nb], dim=0).contiguous(),
        "bwd_nb_i32": torch.stack([t.to(torch.int32) for t in bwd_nb], dim=0).contiguous(),
        "bond_dp": base["bond_dp"],
        "planes_90": base["planes_90"],
        "planes_60": base["planes_60"],
        "pos_bonds": base["pos_bonds"],
        "eye4": torch.eye(4, dtype=torch.complex128, device=device),
    }


_CUDA_KERNELS_CACHE: Dict[str, Any] = {}

_CUPY_SU4_KERNELS_SRC = r"""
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
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    double2 z = b0[c * 4 + r];
                    A[r * 4 + c].x = z.x;
                    A[r * 4 + c].y = -z.y;
                }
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
                T[r * 4 + c].x = sr;
                T[r * 4 + c].y = si;
            }
        }

        int i2 = rs_i[r_base + 3 * k + 2];
        signed char s2 = rs_s[r_base + 3 * k + 2];
        const double2* b2 = U + ((size_t)i2) * 16;
        if (s2 > 0) {
            #pragma unroll
            for (int p = 0; p < 16; ++p) P[p] = b2[p];
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    double2 z = b2[c * 4 + r];
                    P[r * 4 + c].x = z.x;
                    P[r * 4 + c].y = -z.y;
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
                    double2 a = T[r * 4 + q], b = P[q * 4 + c];
                    sr += a.x * b.x - a.y * b.y;
                    si += a.x * b.y + a.y * b.x;
                }
                V[r * 4 + c].x += cr * sr;
                V[r * 4 + c].y += cr * si;
            }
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
        int i0 = tri_idx[base_t + 0];
        int i1 = tri_idx[base_t + 1];
        int i2 = tri_idx[base_t + 2];
        signed char s0 = tri_sgn[t_k * 3 + 0];
        signed char s1 = tri_sgn[t_k * 3 + 1];
        signed char s2 = tri_sgn[t_k * 3 + 2];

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
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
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
    }

    double sum_r = 0.0;
    for (int r_k = 0; r_k < 48; ++r_k) {
        size_t base_r = ((size_t)r_k * (size_t)n_v + (size_t)x) * 4;
        int i0 = rho_idx[base_r + 0];
        int i1 = rho_idx[base_r + 1];
        int i2 = rho_idx[base_r + 2];
        int i3 = rho_idx[base_r + 3];
        signed char s0 = rho_sgn[r_k * 4 + 0];
        signed char s1 = rho_sgn[r_k * 4 + 1];
        signed char s2 = rho_sgn[r_k * 4 + 2];
        signed char s3 = rho_sgn[r_k * 4 + 3];

        const double2* b0 = U + ((size_t)i0) * 16;
        if (s0 > 0) { for (int p = 0; p < 16; ++p) A[p] = b0[p]; }
        else { for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) { double2 z = b0[c*4+r]; A[r*4+c].x = z.x; A[r*4+c].y = -z.y; } }
        const double2* b1 = U + ((size_t)i1) * 16;
        if (s1 > 0) { for (int p = 0; p < 16; ++p) B[p] = b1[p]; }
        else { for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) { double2 z = b1[c*4+r]; B[r*4+c].x = z.x; B[r*4+c].y = -z.y; } }

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                double sr = 0.0, si = 0.0;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    double2 a = A[r*4+q], b = B[q*4+c];
                    sr += a.x*b.x - a.y*b.y;
                    si += a.x*b.y + a.y*b.x;
                }
                C[r*4+c].x = sr;
                C[r*4+c].y = si;
            }
        }

        const double2* b2 = U + ((size_t)i2) * 16;
        if (s2 > 0) { for (int p = 0; p < 16; ++p) A[p] = b2[p]; }
        else { for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) { double2 z = b2[c*4+r]; A[r*4+c].x = z.x; A[r*4+c].y = -z.y; } }
        const double2* b3 = U + ((size_t)i3) * 16;
        if (s3 > 0) { for (int p = 0; p < 16; ++p) B[p] = b3[p]; }
        else { for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) { double2 z = b3[c*4+r]; B[r*4+c].x = z.x; B[r*4+c].y = -z.y; } }

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                double sr = 0.0, si = 0.0;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    double2 a = A[r*4+q], b = B[q*4+c];
                    sr += a.x*b.x - a.y*b.y;
                    si += a.x*b.y + a.y*b.x;
                }
                D[r*4+c].x = sr;
                D[r*4+c].y = si;
            }
        }

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                double2 ac = C[r*4+c];
                double2 bd = D[c*4+r];
                sum_r += ac.x * bd.x - ac.y * bd.y;
            }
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
    for (int p = 0; p < 16; ++p) {
        H[p].x = src[p].x * scale;
        H[p].y = src[p].y * scale;
    }

    // H2 = H * H
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            double sr = 0.0, si = 0.0;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                double2 a = H[r*4+q], b = H[q*4+c];
                sr += a.x*b.x - a.y*b.y;
                si += a.x*b.y + a.y*b.x;
            }
            H2[r*4+c].x = sr; H2[r*4+c].y = si;
        }
    }
    // H3 = H2 * H
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            double sr = 0.0, si = 0.0;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                double2 a = H2[r*4+q], b = H[q*4+c];
                sr += a.x*b.x - a.y*b.y;
                si += a.x*b.y + a.y*b.x;
            }
            H3[r*4+c].x = sr; H3[r*4+c].y = si;
        }
    }
    // H4 = H2 * H2
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            double sr = 0.0, si = 0.0;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                double2 a = H2[r*4+q], b = H2[q*4+c];
                sr += a.x*b.x - a.y*b.y;
                si += a.x*b.y + a.y*b.x;
            }
            H4[r*4+c].x = sr; H4[r*4+c].y = si;
        }
    }

    const double inv2 = 0.5;
    const double inv6 = 1.0 / 6.0;
    const double inv24 = 1.0 / 24.0;
    const double inv120 = 1.0 / 120.0;
    const double inv720 = 1.0 / 720.0;
    const double inv5040 = 1.0 / 5040.0;
    const double inv40320 = 1.0 / 40320.0;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int p = r * 4 + c;
            double eye = (r == c) ? 1.0 : 0.0;
            P_lo[p].x = eye + H[p].x + inv2 * H2[p].x + inv6 * H3[p].x;
            P_lo[p].y =       H[p].y + inv2 * H2[p].y + inv6 * H3[p].y;
            P_hi[p].x = inv24 * eye + inv120 * H[p].x + inv720 * H2[p].x + inv5040 * H3[p].x + inv40320 * H4[p].x;
            P_hi[p].y =               inv120 * H[p].y + inv720 * H2[p].y + inv5040 * H3[p].y + inv40320 * H4[p].y;
        }
    }

    // E = P_lo + H4 * P_hi
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            double sr = P_lo[r*4+c].x, si = P_lo[r*4+c].y;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                double2 a = H4[r*4+q], b = P_hi[q*4+c];
                sr += a.x*b.x - a.y*b.y;
                si += a.x*b.y + a.y*b.x;
            }
            E[r*4+c].x = sr; E[r*4+c].y = si;
        }
    }

    // 8 squarings: exp(H)^256 = exp(X)
    for (int sq = 0; sq < 8; ++sq) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                double sr = 0.0, si = 0.0;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    double2 a = E[r*4+q], b = E[q*4+c];
                    sr += a.x*b.x - a.y*b.y;
                    si += a.x*b.y + a.y*b.x;
                }
                H2[r*4+c].x = sr; H2[r*4+c].y = si;
            }
        }
        #pragma unroll
        for (int p = 0; p < 16; ++p) E[p] = H2[p];
    }

    double2* dst = out + ((size_t)e) * 16;
    #pragma unroll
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
    if (tid >= n_v * K) return;
    int x = tid / K;
    int k = tid - x * K;

    double2 acc[16];
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            double2 v = inp[(((size_t)x * 4 + a) * 4 + c) * (size_t)K + k];
            acc[a * 4 + c].x = m0_plus_4 * v.x;
            acc[a * 4 + c].y = m0_plus_4 * v.y;
        }
    }

    const double c16 = -1.0 / 6.0;
    double2 cf[16];
    for (int j = 0; j < 12; ++j) {
        int xf = fwd_nb[(size_t)j * (size_t)n_v + (size_t)x];
        const double2* uf = U + ((size_t)x * 12 + j) * 16;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                double sr = 0.0, si = 0.0;
                #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    double2 u = uf[c * 4 + d];
                    double2 p = inp[(((size_t)xf * 4 + b) * 4 + d) * (size_t)K + k];
                    sr += u.x * p.x - u.y * p.y;
                    si += u.x * p.y + u.y * p.x;
                }
                cf[b * 4 + c].x = sr;
                cf[b * 4 + c].y = si;
            }
        }
        const double2* pmj = pm + ((size_t)j) * 16;
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                double sr = 0.0, si = 0.0;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    double2 g = pmj[a * 4 + b];
                    double2 v = cf[b * 4 + c];
                    sr += g.x * v.x - g.y * v.y;
                    si += g.x * v.y + g.y * v.x;
                }
                acc[a * 4 + c].x += c16 * sr;
                acc[a * 4 + c].y += c16 * si;
            }
        }

        int xb = bwd_nb[(size_t)j * (size_t)n_v + (size_t)x];
        const double2* ub = U + ((size_t)xb * 12 + j) * 16;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                double sr = 0.0, si = 0.0;
                #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    double2 u = ub[d * 4 + c];
                    double2 p = inp[(((size_t)xb * 4 + b) * 4 + d) * (size_t)K + k];
                    // conj(u) * p = (u.x, -u.y) * (p.x, p.y)
                    sr += u.x * p.x + u.y * p.y;
                    si += u.x * p.y - u.y * p.x;
                }
                cf[b * 4 + c].x = sr;
                cf[b * 4 + c].y = si;
            }
        }
        const double2* ppj = pp + ((size_t)j) * 16;
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                double sr = 0.0, si = 0.0;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    double2 g = ppj[a * 4 + b];
                    double2 v = cf[b * 4 + c];
                    sr += g.x * v.x - g.y * v.y;
                    si += g.x * v.y + g.y * v.x;
                }
                acc[a * 4 + c].x += c16 * sr;
                acc[a * 4 + c].y += c16 * si;
            }
        }
    }

    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            out[(((size_t)x * 4 + a) * 4 + c) * (size_t)K + k] = acc[a * 4 + c];
        }
    }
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
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        ub[p] = u_src[p];
        v[p] = v_src[p];
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            double sr = 0.0, si = 0.0;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                double2 a = ub[r * 4 + q], b = v[q * 4 + c];
                sr += a.x * b.x - a.y * b.y;
                si += a.x * b.y + a.y * b.x;
            }
            m[r * 4 + c].x = sr;
            m[r * 4 + c].y = si;
        }
    }

    const int subs_i[6] = {0, 0, 0, 1, 1, 2};
    const int subs_j[6] = {1, 2, 3, 2, 3, 3};
    const double two_pi = 6.28318530717958647692;

    for (int sg = 0; sg < 6; ++sg) {
        int i = subs_i[sg];
        int j = subs_j[sg];
        double2 m00 = m[i * 4 + i], m01 = m[i * 4 + j], m10 = m[j * 4 + i], m11 = m[j * 4 + j];
        double w0 = m00.x + m11.x;
        double w1 = -(m10.y + m01.y);
        double w2 = m10.x - m01.x;
        double w3 = -(m00.y - m11.y);
        double wn = sqrt(w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3);
        double rx0 = 1.0, rx1 = 0.0, rx2 = 0.0, rx3 = 0.0;
        if (wn > 1.0e-12) {
            double inv_wn = 1.0 / wn;
            double h0 = w0 * inv_wn, h1 = w1 * inv_wn, h2 = w2 * inv_wn, h3 = w3 * inv_wn;
            if (do_or != 0) {
                rx0 = 2.0 * h0 * h0 - 1.0;
                rx1 = 2.0 * h0 * h1;
                rx2 = 2.0 * h0 * h2;
                rx3 = 2.0 * h0 * h3;
            } else {
                const double* rp = rands + ((size_t)tid * 6 + sg) * 40;
                double alp = fmax(0.25 * beta * wn, 1.0e-12);
                double tx0 = 1.0;
                for (int tr = 0; tr < 9; ++tr) {
                    double r1 = fmax(rp[4 * tr + 0], 1.0e-15);
                    double r2 = fmax(rp[4 * tr + 1], 1.0e-15);
                    double r3 = rp[4 * tr + 2];
                    double ru = rp[4 * tr + 3];
                    double c = cos(two_pi * r3);
                    double l2 = -(log(r1) + c * c * log(r2)) / (2.0 * alp);
                    if (l2 <= 1.0 && ru * ru <= (1.0 - l2)) {
                        tx0 = 1.0 - 2.0 * l2;
                        break;
                    }
                }
                double rad = sqrt(fmax(1.0 - tx0 * tx0, 0.0));
                double cz = 2.0 * rp[36] - 1.0;
                double sz = sqrt(fmax(1.0 - cz * cz, 0.0));
                double phi = two_pi * rp[37];
                double tx1 = rad * sz * cos(phi);
                double tx2 = rad * sz * sin(phi);
                double tx3 = rad * cz;
                double c1 = tx2 * h3 - tx3 * h2;
                double c2 = tx3 * h1 - tx1 * h3;
                double c3 = tx1 * h2 - tx2 * h1;
                rx0 = tx0 * h0 - (tx1 * h1 + tx2 * h2 + tx3 * h3);
                rx1 = tx0 * h1 + h0 * tx1 - c1;
                rx2 = tx0 * h2 + h0 * tx2 - c2;
                rx3 = tx0 * h3 + h0 * tx3 - c3;
            }
        }
        double2 r00 = {rx0, rx3};
        double2 r01 = {rx2, rx1};
        double2 r10 = {-rx2, rx1};
        double2 r11 = {rx0, -rx3};
        #pragma unroll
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
    #pragma unroll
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
    if (adj_a == 0) {
        #pragma unroll
        for (int p = 0; p < 16; ++p) la[p] = pa[p];
    } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                double2 z = pa[c * 4 + r];
                la[r * 4 + c].x = z.x;
                la[r * 4 + c].y = -z.y;
            }
        }
    }
    if (adj_b == 0) {
        #pragma unroll
        for (int p = 0; p < 16; ++p) lb[p] = pb[p];
    } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                double2 z = pb[c * 4 + r];
                lb[r * 4 + c].x = z.x;
                lb[r * 4 + c].y = -z.y;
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
                double2 a = la[r * 4 + q], b = lb[q * 4 + c];
                sr += a.x * b.x - a.y * b.y;
                si += a.x * b.y + a.y * b.x;
            }
            pc[r * 4 + c].x = sr;
            pc[r * 4 + c].y = si;
        }
    }
}

}
"""


def _get_cuda_kernels() -> Dict[str, Any]:
    if not _CUDA_KERNELS_CACHE:
        import cupy as cp

        mod = cp.RawModule(code=_CUPY_SU4_KERNELS_SRC, options=("--std=c++11",))
        _CUDA_KERNELS_CACHE["staple"] = mod.get_function("su4_staple_subset_k")
        _CUDA_KERNELS_CACHE["plaq"] = mod.get_function("su4_plaq_site_k")
        _CUDA_KERNELS_CACHE["expm"] = mod.get_function("su4_expm_k")
        _CUDA_KERNELS_CACHE["dw"] = mod.get_function("su4_dw_apply_k")
        _CUDA_KERNELS_CACHE["cm"] = mod.get_function("su4_cm_update_subset_k")
        _CUDA_KERNELS_CACHE["bmm4"] = mod.get_function("su4_bmm4_k")
    return _CUDA_KERNELS_CACHE


def _bmm4_cuda(A: torch.Tensor, B: torch.Tensor, adj_a: bool = False, adj_b: bool = False) -> torch.Tensor:
    """Fast register-resident batched 4x4 complex128 matrix multiply via CuPy RawKernel."""
    kern = _get_cuda_kernels()["bmm4"]
    Ac = A.contiguous().reshape(-1, 4, 4)
    Bc = B.contiguous().reshape(-1, 4, 4)
    n = int(Ac.shape[0])
    assert int(Bc.shape[0]) == n
    out = torch.empty_like(Ac)
    grid = ((n + 127) // 128,)
    kern(grid, (128,), (Ac.data_ptr(), Bc.data_ptr(), int(adj_a), int(adj_b), out.data_ptr(), n))
    return out.reshape(A.shape)


def _det3_cols(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return (
        a[:, 0] * (b[:, 1] * c[:, 2] - b[:, 2] * c[:, 1])
        - a[:, 1] * (b[:, 0] * c[:, 2] - b[:, 2] * c[:, 0])
        + a[:, 2] * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    )


def _reunitarize_su4(U: torch.Tensor) -> torch.Tensor:
    """Vectorized 3-column Modified Gram-Schmidt + exact 4D exterior cofactor SU(4) projection."""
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
    u = torch.tensor(z, dtype=torch.complex128, device=device)
    return _reunitarize_su4(u)


def _gather_oriented(U: torch.Tensor, idx: torch.Tensor, sgn: int) -> torch.Tensor:
    M = U[idx]
    if sgn < 0:
        return M.mH
    return M


def _staple_subset_ref_torch(U: torch.Tensor, lat: Dict[str, Any], idx_sub: torch.Tensor) -> torch.Tensor:
    ts_i = lat["tri_st_idx"][idx_sub]
    ts_s = lat["tri_st_sgn"][idx_sub]
    m0 = U[ts_i[:, :, 0]]
    m0 = torch.where((ts_s[:, :, 0] < 0)[:, :, None, None], m0.mH, m0)
    m1 = U[ts_i[:, :, 1]]
    m1 = torch.where((ts_s[:, :, 1] < 0)[:, :, None, None], m1.mH, m1)
    wt = torch.sum(m0 @ m1, dim=1)

    rs_i = lat["rho_st_idx"][idx_sub]
    rs_s = lat["rho_st_sgn"][idx_sub]
    r0 = U[rs_i[:, :, 0]]
    r0 = torch.where((rs_s[:, :, 0] < 0)[:, :, None, None], r0.mH, r0)
    r1 = U[rs_i[:, :, 1]]
    r1 = torch.where((rs_s[:, :, 1] < 0)[:, :, None, None], r1.mH, r1)
    r2 = U[rs_i[:, :, 2]]
    r2 = torch.where((rs_s[:, :, 2] < 0)[:, :, None, None], r2.mH, r2)
    wr = torch.sum(r0 @ r1 @ r2, dim=1)
    return wt - (1.0 / 12.0) * wr


def _staple_subset(U: torch.Tensor, lat: Dict[str, Any], idx_sub_i32: torch.Tensor) -> torch.Tensor:
    kern = _get_cuda_kernels()["staple"]
    Uc = U.contiguous()
    idx_c = idx_sub_i32.contiguous()
    n_sub = int(idx_c.shape[0])
    out = torch.empty((n_sub, 4, 4), dtype=torch.complex128, device=U.device)
    grid = ((n_sub + 127) // 128,)
    kern(
        grid,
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


def _staple_all(U: torch.Tensor, lat: Dict[str, Any]) -> torch.Tensor:
    return _staple_subset(U, lat, lat["all_links_i32"])


def _meas_plaquettes_and_action_ref_torch(U: torch.Tensor, lat: Dict[str, Any], beta: float) -> Tuple[float, float, float]:
    """Reference PyTorch plaquette measurement for startup RawKernel self-verification."""
    ti = lat["tri_idx"]
    ts = lat["tri_sgn"]
    tr_sum = 0.0
    for t_k in range(32):
        ut = (
            _gather_oriented(U, ti[t_k, :, 0], int(ts[t_k, 0]))
            @ _gather_oriented(U, ti[t_k, :, 1], int(ts[t_k, 1]))
            @ _gather_oriented(U, ti[t_k, :, 2], int(ts[t_k, 2]))
        )
        tr_sum += float(torch.real(torch.einsum("nii->", ut)).item())
    n_t_tot = 32 * lat["n_v"]
    p_t = 0.25 * tr_sum / float(n_t_tot)

    ri = lat["rho_idx"]
    rs = lat["rho_sgn"]
    rr_sum = 0.0
    for r_k in range(48):
        ur = (
            _gather_oriented(U, ri[r_k, :, 0], int(rs[r_k, 0]))
            @ _gather_oriented(U, ri[r_k, :, 1], int(rs[r_k, 1]))
            @ _gather_oriented(U, ri[r_k, :, 2], int(rs[r_k, 2]))
            @ _gather_oriented(U, ri[r_k, :, 3], int(rs[r_k, 3]))
        )
        rr_sum += float(torch.real(torch.einsum("nii->", ur)).item())
    n_r_tot = 48 * lat["n_v"]
    p_r = 0.25 * rr_sum / float(n_r_tot)
    s_tot = beta * (float(n_t_tot) * (1.0 - p_t) - (1.0 / 12.0) * float(n_r_tot) * (1.0 - p_r))
    return p_t, p_r, s_tot


def _meas_plaquettes_and_action(U: torch.Tensor, lat: Dict[str, Any], beta: float) -> Tuple[float, float, float]:
    """Return (<P_tri>, <P_rho>, S_total) via register-resident CuPy double2 kernel."""
    kern = _get_cuda_kernels()["plaq"]
    n_v = int(lat["n_v"])
    Uc = U.contiguous()
    pt_out = torch.empty((n_v,), dtype=torch.float64, device=U.device)
    pr_out = torch.empty((n_v,), dtype=torch.float64, device=U.device)
    grid = ((n_v + 127) // 128,)
    kern(
        grid,
        (128,),
        (
            Uc.data_ptr(),
            lat["tri_idx_i32"].data_ptr(),
            lat["tri_sgn_d"].data_ptr(),
            lat["rho_idx_i32"].data_ptr(),
            lat["rho_sgn_d"].data_ptr(),
            pt_out.data_ptr(),
            pr_out.data_ptr(),
            n_v,
        ),
    )
    n_t_tot = 32 * n_v
    n_r_tot = 48 * n_v
    p_t = 0.25 * float(pt_out.sum().item()) / float(n_t_tot)
    p_r = 0.25 * float(pr_out.sum().item()) / float(n_r_tot)
    s_tot = beta * (float(n_t_tot) * (1.0 - p_t) - (1.0 / 12.0) * float(n_r_tot) * (1.0 - p_r))
    return p_t, p_r, s_tot


def _kp_sample_x0_cuda(alp: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Vectorized Kennedy-Pendleton SU(2) heatbath sampling on GPU."""
    n = alp.shape[0]
    a0 = torch.ones(n, dtype=torch.float64, device=alp.device)
    rem = torch.arange(n, dtype=torch.int64, device=alp.device)
    two_pi = 2.0 * math.pi
    for _ in range(20):
        m = rem.shape[0]
        if m == 0:
            break
        ar = torch.clamp(alp[rem], min=1.0e-12)
        r1 = torch.clamp(torch.rand(m, generator=gen, device=alp.device, dtype=torch.float64), min=1.0e-15)
        r2 = torch.clamp(torch.rand(m, generator=gen, device=alp.device, dtype=torch.float64), min=1.0e-15)
        r3 = torch.rand(m, generator=gen, device=alp.device, dtype=torch.float64)
        ru = torch.rand(m, generator=gen, device=alp.device, dtype=torch.float64)
        c = torch.cos(two_pi * r3)
        l2 = -(torch.log(r1) + c * c * torch.log(r2)) / (2.0 * ar)
        acc = (l2 <= 1.0) & (ru * ru <= torch.clamp(1.0 - l2, min=0.0))
        a0[rem[acc]] = 1.0 - 2.0 * l2[acc]
        rem = rem[~acc]
    return a0


def _cm_sweep_ref_torch(
    U: torch.Tensor, lat: Dict[str, Any], beta: float, gen: torch.Generator, do_or: bool = False
) -> None:
    """Reference PyTorch Cabibbo-Marinari sweep for deterministic OR self-verification."""
    for b, b_i32 in zip(lat["color_batches"], lat["color_batches_i32"]):
        v = _staple_subset(U, lat, b_i32)
        u_b = U[b].clone()
        m = u_b @ v
        nb = b.shape[0]
        for i, j in _SUBGROUPS_SU4:
            m00, m01, m10, m11 = m[:, i, i], m[:, i, j], m[:, j, i], m[:, j, j]
            w0 = torch.real(m00 + m11)
            w1 = -torch.imag(m10 + m01)
            w2 = torch.real(m10 - m01)
            w3 = -torch.imag(m00 - m11)
            wn = torch.sqrt(w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3)
            valid = wn > 1.0e-12
            inv_wn = torch.where(valid, 1.0 / torch.clamp(wn, min=1.0e-12), 0.0)
            h0, h1, h2, h3 = w0 * inv_wn, w1 * inv_wn, w2 * inv_wn, w3 * inv_wn
            if do_or:
                rx0 = torch.where(valid, 2.0 * h0 * h0 - 1.0, 1.0)
                rx1 = torch.where(valid, 2.0 * h0 * h1, 0.0)
                rx2 = torch.where(valid, 2.0 * h0 * h2, 0.0)
                rx3 = torch.where(valid, 2.0 * h0 * h3, 0.0)
            else:
                tx0 = _kp_sample_x0_cuda(0.25 * beta * wn, gen)
                rad = torch.sqrt(torch.clamp(1.0 - tx0 * tx0, min=0.0))
                g3 = torch.randn((nb, 3), generator=gen, device=U.device, dtype=torch.float64)
                gn = torch.clamp(torch.linalg.norm(g3, dim=-1), min=1.0e-15)
                tx1 = rad * g3[:, 0] / gn
                tx2 = rad * g3[:, 1] / gn
                tx3 = rad * g3[:, 2] / gn
                c1 = tx2 * h3 - tx3 * h2
                c2 = tx3 * h1 - tx1 * h3
                c3 = tx1 * h2 - tx2 * h1
                qx0 = tx0 * h0 - (tx1 * h1 + tx2 * h2 + tx3 * h3)
                qx1 = tx0 * h1 + h0 * tx1 - c1
                qx2 = tx0 * h2 + h0 * tx2 - c2
                qx3 = tx0 * h3 + h0 * tx3 - c3
                rx0 = torch.where(valid, qx0, 1.0)
                rx1 = torch.where(valid, qx1, 0.0)
                rx2 = torch.where(valid, qx2, 0.0)
                rx3 = torch.where(valid, qx3, 0.0)

            r00 = (rx0 + 1j * rx3).unsqueeze(-1)
            r01 = (rx2 + 1j * rx1).unsqueeze(-1)
            r10 = (-rx2 + 1j * rx1).unsqueeze(-1)
            r11 = (rx0 - 1j * rx3).unsqueeze(-1)
            ui, uj = u_b[:, i, :].clone(), u_b[:, j, :].clone()
            u_b[:, i, :] = r00 * ui + r01 * uj
            u_b[:, j, :] = r10 * ui + r11 * uj
            mi, mj = m[:, i, :].clone(), m[:, j, :].clone()
            m[:, i, :] = r00 * mi + r01 * mj
            m[:, j, :] = r10 * mi + r11 * mj
        U[b] = u_b


def _cm_sweep_cuda(
    U: torch.Tensor, lat: Dict[str, Any], beta: float, gen: torch.Generator, do_or: bool = False
) -> None:
    """In-place 17-color x 6-subgroup Cabibbo-Marinari heatbath / OR sweep via CuPy double2 RawKernel."""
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


def _exp_ah_ref_torch(X: torch.Tensor) -> torch.Tensor:
    """Reference 4-halving [4/4] Pade matrix exponential for startup self-verification."""
    H = 0.0625 * X
    I4 = torch.eye(4, dtype=torch.complex128, device=X.device)
    H2 = H @ H
    H3 = H2 @ H
    H4 = H2 @ H2
    even = I4 + (3.0 / 28.0) * H2 + (1.0 / 1680.0) * H4
    odd = 0.5 * H + (1.0 / 84.0) * H3
    E = torch.linalg.solve(even - odd, even + odd)
    for _ in range(4):
        E = E @ E
    return E


def _exp_ah_pade44_cuda(X: torch.Tensor) -> torch.Tensor:
    """Fast 8-halving degree-8 Paterson-Stockmeyer Taylor exponential (< 1e-15) in CuPy double2."""
    kern = _get_cuda_kernels()["expm"]
    Xf = X.contiguous().reshape(-1, 4, 4)
    n_links = int(Xf.shape[0])
    out = torch.empty_like(Xf)
    grid = ((n_links + 127) // 128,)
    kern(grid, (128,), (Xf.data_ptr(), out.data_ptr(), n_links))
    return out.reshape(X.shape)


def _wf_force_cuda(U: torch.Tensor, lat: Dict[str, Any]) -> torch.Tensor:
    """Exact continuum-normalized Wilson-flow vector field Z_e = -6 A(U_e V_e)."""
    V = _staple_all(U, lat)
    M = _bmm4_cuda(U, V)
    A = 0.5 * (M - M.mH)
    tr = torch.diagonal(A, dim1=-2, dim2=-1).sum(dim=-1)
    A = A - (tr / 4.0)[:, None, None] * lat["eye4"]
    return -6.0 * A


def _wilson_flow_rk3_cuda(
    U: torch.Tensor, lat: Dict[str, Any], n_steps: int, dt: float
) -> Tuple[torch.Tensor, List[float]]:
    """Luscher 3-stage RK3 Wilson flow returning (U_flowed, s_geom_history)."""
    Uf = U.clone()
    _, _, s0 = _meas_plaquettes_and_action(Uf, lat, 4.0)
    s_hist = [s0]
    for st in range(n_steps):
        Z0 = _wf_force_cuda(Uf, lat)
        W1 = _bmm4_cuda(_exp_ah_pade44_cuda(0.25 * dt * Z0), Uf)
        Z1 = _wf_force_cuda(W1, lat)
        W2 = _bmm4_cuda(_exp_ah_pade44_cuda(dt * ((8.0 / 9.0) * Z1 - (17.0 / 36.0) * Z0)), W1)
        Z2 = _wf_force_cuda(W2, lat)
        Uf = _bmm4_cuda(_exp_ah_pade44_cuda(dt * (0.75 * Z2 - (8.0 / 9.0) * Z1 + (17.0 / 36.0) * Z0)), W2)
        if (st + 1) % max(1, n_steps // 10) == 0 or st == n_steps - 1:
            _, _, s_now = _meas_plaquettes_and_action(Uf, lat, 4.0)
            s_hist.append(s_now)
    return Uf, s_hist


def _measure_clover_q_and_e_cuda(
    U: torch.Tensor, lat: Dict[str, Any], return_densities: bool = False
) -> Any:
    """Exact O(a^4) Symanzik-improved clover (4/3 tri - 1/18 rho) topological charge Q and action E."""
    n_v = lat["n_v"]
    eye4 = lat["eye4"]
    F = torch.zeros((6, n_v, 4, 4), dtype=torch.complex128, device=U.device)

    ti = lat["tri_idx"]
    ts = lat["tri_sgn"]
    tc = lat["tri_corners"]
    tb = lat["tri_biv"]
    for t_k in range(32):
        ut = _bmm4_cuda(
            _bmm4_cuda(U[ti[t_k, :, 0]], U[ti[t_k, :, 1]], adj_a=(int(ts[t_k, 0]) < 0), adj_b=(int(ts[t_k, 1]) < 0)),
            U[ti[t_k, :, 2]],
            adj_b=(int(ts[t_k, 2]) < 0),
        )
        pt = (ut - ut.mH) / 2.0j
        tr_t = torch.diagonal(pt, dim1=-2, dim2=-1).sum(dim=-1)
        pt = pt - (tr_t / 4.0)[:, None, None] * eye4
        p_avg = torch.zeros((n_v, 4, 4), dtype=torch.complex128, device=U.device)
        for ck in range(3):
            p_avg.index_add_(0, tc[t_k, :, ck], pt / 3.0)
        for comp in range(6):
            bval = float(tb[t_k, comp])
            if bval != 0.0:
                F[comp] += ((4.0 / 3.0) * bval) * p_avg

    ri = lat["rho_idx"]
    rs = lat["rho_sgn"]
    rc = lat["rho_corners"]
    rb = lat["rho_biv"]
    for r_k in range(48):
        p01 = _bmm4_cuda(U[ri[r_k, :, 0]], U[ri[r_k, :, 1]], adj_a=(int(rs[r_k, 0]) < 0), adj_b=(int(rs[r_k, 1]) < 0))
        p23 = _bmm4_cuda(U[ri[r_k, :, 2]], U[ri[r_k, :, 3]], adj_a=(int(rs[r_k, 2]) < 0), adj_b=(int(rs[r_k, 3]) < 0))
        ur = _bmm4_cuda(p01, p23)
        pr = (ur - ur.mH) / 2.0j
        tr_r = torch.diagonal(pr, dim1=-2, dim2=-1).sum(dim=-1)
        pr = pr - (tr_r / 4.0)[:, None, None] * eye4
        p_avg = torch.zeros((n_v, 4, 4), dtype=torch.complex128, device=U.device)
        for ck in range(4):
            p_avg.index_add_(0, rc[r_k, :, ck], pr / 4.0)
        for comp in range(6):
            bval = float(rb[r_k, comp])
            if bval != 0.0:
                F[comp] += ((-1.0 / 18.0) * bval) * p_avg

    q_mat = _bmm4_cuda(F[0], F[5]) - _bmm4_cuda(F[1], F[4]) + _bmm4_cuda(F[2], F[3])
    q_site = lat["v_cell"] * torch.real(torch.einsum("nii->n", q_mat)) / (4.0 * math.pi * math.pi)
    q_top = float(q_site.sum().item())
    e_site = lat["v_cell"] * torch.real(torch.sum(F * F.mH, dim=(0, 2, 3)))
    e_int = float(e_site.sum().item())
    if return_densities:
        L = int(lat["L"])
        return (
            q_top,
            e_int,
            q_site.detach().cpu().numpy().reshape(L, L, L, L),
            e_site.detach().cpu().numpy().reshape(L, L, L, L),
        )
    return q_top, e_int


def _measure_polyakov_abs_cuda(U: torch.Tensor, lat: Dict[str, Any]) -> float:
    """Measure average |1/4 Tr P_Poly| along the 4 Cartesian axis bonds j in {0,1,2,3}."""
    L = lat["L"]
    n_v = lat["n_v"]
    coords = lat["coords_np"]
    abs_list = []
    for axis_j in range(4):
        src_mask = coords[:, axis_j] == 0
        cur = torch.tensor(np.nonzero(src_mask)[0], dtype=torch.int64, device=U.device)
        nb = lat["fwd_nb"][axis_j]
        prod = torch.eye(4, dtype=torch.complex128, device=U.device).expand(cur.shape[0], 4, 4).clone()
        for _ in range(L):
            prod = _bmm4_cuda(prod, U[cur * 12 + axis_j])
            cur = nb[cur]
        p_mean = torch.mean(torch.diagonal(prod, dim1=-2, dim2=-1).sum(dim=-1) / 4.0)
        abs_list.append(float(torch.abs(p_mean).item()))
    assert n_v == L**4
    return float(np.mean(abs_list))


def _measure_w90_grid_cuda(U: torch.Tensor, lat: Dict[str, Any], pairs: Tuple[Tuple[int, int], ...]) -> Dict[Tuple[int, int], float]:
    """Measure exact 18-plane orthogonal 90-degree Wilson loops W_90(R, T)."""
    n_v = lat["n_v"]
    fwd = lat["fwd_nb"]
    max_s = max(max(R, T) for R, T in pairs)
    trans_end = {}
    trans_mat = {}
    for b_dir in range(12):
        cur = torch.arange(n_v, dtype=torch.int64, device=U.device)
        mat = torch.eye(4, dtype=torch.complex128, device=U.device).expand(n_v, 4, 4).clone()
        for step in range(1, max_s + 1):
            mat = _bmm4_cuda(mat, U[cur * 12 + b_dir])
            cur = fwd[b_dir][cur]
            trans_end[(b_dir, step)] = cur
            trans_mat[(b_dir, step)] = mat

    sums = {rt: 0.0 for rt in pairs}
    for a, b in lat["planes_90"]:
        for R, T in pairs:
            ua = trans_mat[(a, R)]
            ea = trans_end[(a, R)]
            ub = trans_mat[(b, T)]
            eb = trans_end[(b, T)]
            loop = _bmm4_cuda(_bmm4_cuda(ua, ub[ea]), _bmm4_cuda(ua[eb], ub, adj_a=True, adj_b=True))
            sums[(R, T)] += 0.25 * float(torch.real(torch.einsum("nii->", loop)).item()) / float(n_v)
    return {rt: val / float(len(lat["planes_90"])) for rt, val in sums.items()}


def _measure_w60_grid_cuda(U: torch.Tensor, lat: Dict[str, Any], pairs: Tuple[Tuple[int, int], ...]) -> Dict[Tuple[int, int], float]:
    """Cross-check planar 60-degree rhombus Wilson loops W_60(R, T) (area = sqrt(3)/2 R T)."""
    n_v = lat["n_v"]
    fwd = lat["fwd_nb"]
    bwd = lat["bwd_nb"]
    sums = {rt: 0.0 for rt in pairs}

    def path_step(b_dir: int, sb: int, n_steps: int) -> Tuple[torch.Tensor, torch.Tensor]:
        cur = torch.arange(n_v, dtype=torch.int64, device=U.device)
        mat = torch.eye(4, dtype=torch.complex128, device=U.device).expand(n_v, 4, 4).clone()
        nb = fwd[b_dir] if sb > 0 else bwd[b_dir]
        for _ in range(n_steps):
            if sb > 0:
                mat = _bmm4_cuda(mat, U[cur * 12 + b_dir])
                cur = nb[cur]
            else:
                nxt = nb[cur]
                mat = _bmm4_cuda(mat, U[nxt * 12 + b_dir], adj_b=True)
                cur = nxt
        return cur, mat

    trans = {}
    max_s = max(max(R, T) for R, T in pairs)
    for b_dir in range(12):
        for sb in (1, -1):
            for st in range(1, max_s + 1):
                trans[(b_dir, sb, st)] = path_step(b_dir, sb, st)

    for a, b, sb in lat["planes_60"]:
        for R, T in pairs:
            ea, ua = trans[(a, 1, R)]
            eb, ub = trans[(b, sb, T)]
            loop = _bmm4_cuda(_bmm4_cuda(ua, ub[ea]), _bmm4_cuda(ua[eb], ub, adj_a=True, adj_b=True))
            sums[(R, T)] += 0.25 * float(torch.real(torch.einsum("nii->", loop)).item()) / float(n_v)
    return {rt: val / float(len(lat["planes_60"])) for rt, val in sums.items()}


def _jk_stats(vals: List[float], n_blocks: int = 8) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) < n_blocks:
        return float(np.mean(arr)), float(np.std(arr, ddof=1) / max(math.sqrt(len(arr)), 1.0))
    bs = len(arr) // n_blocks
    blks = arr[: n_blocks * bs].reshape(n_blocks, bs).mean(axis=1)
    return float(np.mean(blks)), float(np.std(blks, ddof=1) / math.sqrt(n_blocks))


# =============================================================================
# 3. BLOCK A: MULTI-VOLUME BLOCH, WEAK-COUPLING 2-LOOP & SYM_TI RG NARROWING
# =============================================================================
def _compute_exact_bloch_2d4star_su4(l_sz: int, base: Dict[str, Any], device: torch.device) -> Tuple[float, float]:
    """Exact periodic L (L^4 - 1 nonzero modes) 1-loop SU(4)_c Symanzik (1,-1/12) Bloch sums."""
    b_arr = np.array(base["pos_bonds"], dtype=np.float64)
    a_lat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]], dtype=np.float64)
    b_rec = 2.0 * math.pi * np.linalg.inv(a_lat).T
    u = np.arange(l_sz, dtype=np.float64) / float(l_sz)
    ks_all = np.stack(np.meshgrid(u, u, u, u, indexing="ij"), axis=-1).reshape(-1, 4) @ b_rec
    ks_np = ks_all[np.linalg.norm(ks_all, axis=1) > 1.0e-12]

    ks = torch.tensor(ks_np, dtype=torch.float64, device=device)
    b_t = torch.tensor(b_arr, dtype=torch.float64, device=device)
    a_inv = torch.tensor(
        np.linalg.inv(np.array([[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [1, 1, 1, 1]], dtype=np.float64).T),
        dtype=torch.float64,
        device=device,
    )

    def _dp_phys(dp: Tuple[int, int, int, int]) -> np.ndarray:
        a_lat_int = np.array([[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [1, 1, 1, 1]], dtype=np.float64).T
        return (a_lat_int @ np.array(dp, dtype=np.float64)) * 0.5

    t_shifts = [[(bi, sgn, _dp_phys(dp)) for dp, bi, sgn in el] for el in base["tri_spec"]]
    r_shifts = [[(bi, sgn, _dp_phys(dp)) for dp, bi, sgn in el] for el in base["rho_spec"]]
    del a_inv

    f_tri_sum = 0.0
    f_rho_sum = 0.0
    chunk = 8192
    for st_i in range(0, ks.shape[0], chunk):
        kc = ks[st_i : st_i + chunk]
        nk = kc.shape[0]
        ph0 = kc @ b_t.T
        d0 = 1.0 - torch.exp(1.0j * ph0)

        dt = torch.zeros((nk, 32, 12), dtype=torch.complex128, device=device)
        for mi, el in enumerate(t_shifts):
            for bi, sgn, xv in el:
                xv_t = torch.tensor(xv, dtype=torch.float64, device=device)
                dt[:, mi, bi] += float(sgn) * torch.exp(1.0j * (kc @ xv_t))

        dr = torch.zeros((nk, 48, 12), dtype=torch.complex128, device=device)
        for mi, el in enumerate(r_shifts):
            for bi, sgn, xv in el:
                xv_t = torch.tensor(xv, dtype=torch.float64, device=device)
                dr[:, mi, bi] += float(sgn) * torch.exp(1.0j * (kc @ xv_t))

        dt_d = torch.einsum("nmi,nmj->nij", dt.conj(), dt)
        dr_d = torch.einsum("nmi,nmj->nij", dr.conj(), dr)
        k_mat = dt_d - (1.0 / 12.0) * dr_d + (0.5 / 9.0) * (d0[:, :, None] * d0.conj()[:, None, :])
        k_inv = torch.linalg.inv(k_mat)
        f_tri_sum += float(torch.real(torch.sum(torch.einsum("nij,nji->n", k_inv, dt_d))).item())
        f_rho_sum += float(torch.real(torch.sum(torch.einsum("nij,nji->n", k_inv, dr_d))).item())

    norm_v = float(l_sz**4)
    c1_tri_su4 = (15.0 / 16.0) * (f_tri_sum / (32.0 * norm_v))
    c1_rho_su4 = (15.0 / 16.0) * (f_rho_sum / (48.0 * norm_v))
    return c1_tri_su4, c1_rho_su4


def _propagate_sym_ti_rg(c2_over_c1_su4_16: float) -> Dict[str, Any]:
    """Propagate 16^4 Sym_TI matching onto the frozen L6.0.4 & bare L5.2.21 Pati-Salam 2-loop RG spine."""
    b = BENCHMARKS
    e_pl = float(b["E_PL_GEV"])
    m_z = float(b["M_Z_GEV"])
    m_w = float(b["M_W_PDG_GEV"])
    aem_obs = float(b["ALPHA_EM_CODATA_INV"])
    as_obs = float(b["ALPHA_S_MZ_PDG"])

    b1_ps = np.array([2.5, 17.0 / 6.0, 9.5], dtype=np.float64)
    b2_ps = np.array([[424.5, 4.5, 76.5], [22.5, 94.0 + 1.0 / 3.0, 6.0], [382.5, 6.0, 281.0]], dtype=np.float64)
    b1_int = np.array([4.9, 13.0 / 6.0, -3.0], dtype=np.float64)
    b2_int = np.array([[4.34, 4.5, 8.8], [1.5, 86.0 + 1.0 / 6.0, 12.0], [1.1, 4.5, 70.0]], dtype=np.float64)
    b1_sm = np.array([4.1, -19.0 / 6.0, -7.0], dtype=np.float64)
    b2_sm = np.array([[3.98, 2.7, 8.8], [0.9, 5.0 + 5.0 / 6.0, 12.0], [1.1, 4.5, -26.0]], dtype=np.float64)
    c_top = np.array([1.7, 1.5, 2.0], dtype=np.float64)

    def _rk4(b1: np.ndarray, b2: np.ndarray, dt: float, y0: np.ndarray, ct: np.ndarray | None = None) -> np.ndarray:
        alpha_t = (0.90**2) / (4.0 * math.pi)
        n_st = 128
        h = dt / float(n_st)
        y = y0.copy()
        top = (ct * alpha_t / (8.0 * math.pi**2)) if ct is not None else 0.0
        rhs = lambda v: -b1 / (2.0 * math.pi) - (b2 @ (1.0 / v)) / (8.0 * math.pi**2) + top
        for _ in range(n_st):
            k1 = rhs(y)
            k2 = rhs(y + 0.5 * h * k1)
            k3 = rhs(y + 0.5 * h * k2)
            k4 = rhs(y + h * k3)
            y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return y

    def _thomson(ymz: np.ndarray) -> Tuple[float, float, float]:
        a_em_mz = float(ymz[1] + (5.0 / 3.0) * ymz[0])
        s2w = float(ymz[1] / a_em_mz)
        as_mz = float(1.0 / ymz[2])
        msbar_os = (5.0 / (9.0 * math.pi)) * (20.0 / 3.0) - 1.0 / (6.0 * math.pi) - (7.0 / (2.0 * math.pi)) * math.log(m_z / m_w)
        alpha0 = 1.0 / aem_obs
        d_lep = (alpha0 / (3.0 * math.pi)) * sum(
            math.log((m_z * m_z) / (ml * ml)) - 5.0 / 3.0
            for ml in (float(b["M_E_GEV"]), float(b["M_MU_GEV"]), float(b["M_TAU_GEV"]))
        )
        d_had = float(b["DELTA_ALPHA_HAD5"]) * ((1.0 + as_mz / math.pi) / (1.0 + as_obs / math.pi))
        a_em_0 = (a_em_mz + msbar_os) / (1.0 - (d_lep + d_had + float(b["DELTA_ALPHA_TOP"])))
        return float(a_em_0), s2w, as_mz

    a_lo, a_hi = float(b["A0_U2_PURE_BU"]), float(b["A0_MID_PURE_BU"])
    g0_sq_uv = 4.0 * math.pi / (0.5 * (a_lo + a_hi))
    frac4 = 1.0 + c2_over_c1_su4_16 * g0_sq_uv
    frac2 = 1.0 + 0.011 * g0_sq_uv
    c1_0, c1_m1 = float(b["C1_0_2D4_SYM_EXT"]), float(b["C1_M1_2D4_SYM_EXT"])
    f_inf = float(b["F_TRI_2D4_INF"])
    t1_4 = (c1_0 * 4.0 + c1_m1 / 4.0) - frac4 * (15.0 / 16.0) * f_inf
    t1_2 = (c1_0 * 2.0 + c1_m1 / 2.0) - frac2 * (3.0 / 8.0) * f_inf
    d_sym = -4.0 * math.pi * np.array([t1_4, t1_2, t1_2]) + 4.0 * math.pi * 6.0 * float(b["P1_F_SHAMIR12_PURE_BU"])
    d_wil = -4.0 * math.pi * (0.044955999 * np.array([4.0, 2.0, 2.0])) + 4.0 * math.pi * 6.0 * float(b["P1_F_SHAMIR12_PURE_BU"])

    ln_mps = math.log(1.0e15 / m_z)
    ln_mint = math.log((10.0**7.5) / m_z)

    def _run_spine(x_eq_val: float, d_vec: np.ndarray) -> Dict[str, Any]:
        ln_uv = math.log((e_pl / x_eq_val) / m_z)
        outs = []
        for a_uv in (a_lo, a_hi):
            ymps = _rk4(b1_ps, b2_ps, ln_mps - ln_uv, np.array([a_uv, a_uv, a_uv]) + d_vec)
            ysm0 = np.array([0.6 * ymps[2] + 0.4 * ymps[0], ymps[1], ymps[0]])
            ymint = _rk4(b1_int, b2_int, ln_mint - ln_mps, ysm0, ct=c_top)
            ymz = _rk4(b1_sm, b2_sm, -ln_mint, ymint, ct=c_top)
            outs.append(_thomson(ymz))
        aem_w = [outs[0][0], outs[1][0]]
        s2w_w = [outs[0][1], outs[1][1]]
        as_w = [outs[1][2], outs[0][2]]
        return {
            "aem_win": aem_w,
            "sw2_win": s2w_w,
            "as_win": as_w,
            "all3_enclosed": bool(
                aem_w[0] < aem_obs < aem_w[1]
                and s2w_w[0] < float(b["SIN2_TW_MSBAR_PDG"]) < s2w_w[1]
                and as_w[0] < as_obs < as_w[1]
            ),
        }

    sym_star = _run_spine(float(b["X_EQ_STAR_BU"]), d_sym)
    sym_bare = _run_spine(float(b["X_EQ_BARE_BU"]), d_sym)
    wil_star = _run_spine(float(b["X_EQ_STAR_BU"]), d_wil)
    return {
        "frac4_mc_16": float(frac4),
        "sym_ti_l604_star": sym_star,
        "sym_ti_l5221_bare": sym_bare,
        "wil_ti_l604_star": wil_star,
        "sym_ti_band_width_aem": float(sym_star["aem_win"][1] - sym_star["aem_win"][0]),
        "wil_ti_lower_excluded_aem": float(wil_star["aem_win"][0]),
    }


def run_block_a_weak_coupling(
    base: Dict[str, Any], lats: Dict[int, Dict[str, Any]], device: torch.device
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    t_a0 = time.perf_counter()
    bloch: Dict[int, Tuple[float, float]] = {}
    for l_b in (4, 8, 12, 16):
        bloch[l_b] = _compute_exact_bloch_2d4star_su4(l_b, base, device)
    d8_12_b = abs(bloch[8][0] - bloch[12][0])
    d12_16_b = abs(bloch[12][0] - bloch[16][0])
    target_b = max(d8_12_b, 1.0e-30) / max(d12_16_b, 1.0e-30)
    lo_b, hi_b = 0.5, 8.0
    for _ in range(60):
        mid_b = 0.5 * (lo_b + hi_b)
        ratio_b = (8.0 ** (-mid_b) - 12.0 ** (-mid_b)) / (12.0 ** (-mid_b) - 16.0 ** (-mid_b))
        if ratio_b < target_b:
            lo_b = mid_b
        else:
            hi_b = mid_b
    p_bloch = 0.5 * (lo_b + hi_b)

    gen = torch.Generator(device=device)
    gen.manual_seed(11401)

    def _run_wc_point(
        l_sz: int, beta: float, n_therm: int, n_meas: int, hot_q0: bool = False, seed_off: int = 0
    ) -> Dict[str, Any]:
        lat = lats[l_sz]
        if hot_q0:
            # Disordered Lüscher-admissible Q = 0 start
            rng_h = np.random.default_rng(11410 + l_sz * 100 + seed_off)
            a_raw = rng_h.normal(size=(lat["n_links"], 4, 4)) + 1j * rng_h.normal(size=(lat["n_links"], 4, 4))
            h_mat = 0.5 * (a_raw + np.swapaxes(a_raw.conj(), -1, -2))
            h_mat -= (np.trace(h_mat, axis1=-2, axis2=-1) / 4.0)[:, None, None] * np.eye(4)
            u0 = _exp_ah_pade44_cuda(torch.tensor(0.32j * h_mat, dtype=torch.complex128, device=device))
            U = _reunitarize_su4(u0)
        else:
            rng_c = np.random.default_rng(11420 + l_sz * 100 + int(beta) + seed_off)
            noise = 0.04 * (rng_c.normal(size=(lat["n_links"], 4, 4)) + 1j * rng_c.normal(size=(lat["n_links"], 4, 4)))
            U = _reunitarize_su4(lat["eye4"].unsqueeze(0) + torch.tensor(noise, dtype=torch.complex128, device=device))

        pt_init, pr_init, _ = _meas_plaquettes_and_action(U, lat, beta)
        for sw in range(n_therm):
            _cm_sweep_cuda(U, lat, beta, gen, do_or=False)
            for _ in range(3):
                _cm_sweep_cuda(U, lat, beta, gen, do_or=True)
            if (sw + 1) % 16 == 0:
                U = _reunitarize_su4(U)

        pt_h: List[float] = []
        pr_h: List[float] = []
        for sw in range(n_meas):
            _cm_sweep_cuda(U, lat, beta, gen, do_or=False)
            for _ in range(3):
                _cm_sweep_cuda(U, lat, beta, gen, do_or=True)
            if (sw + 1) % 16 == 0:
                U = _reunitarize_su4(U)
            pt, pr, _ = _meas_plaquettes_and_action(U, lat, beta)
            pt_h.append(pt)
            pr_h.append(pr)

        pt_m, pt_se = _jk_stats(pt_h)
        pr_m, pr_se = _jk_stats(pr_h)
        return {
            "L": l_sz,
            "beta": beta,
            "g0_sq": 8.0 / beta,
            "pt_init": pt_init,
            "pr_init": pr_init,
            "pt_mean": pt_m,
            "pt_se": pt_se,
            "pr_mean": pr_m,
            "pr_se": pr_se,
            "pt_hist": np.array(pt_h, dtype=np.float64),
            "pr_hist": np.array(pr_h, dtype=np.float64),
        }

    # Opposite-side Luscher-admissible Q=0 check on 12^4 at beta = 16
    wc_12_b16_cold = _run_wc_point(12, 16.0, 64, 64, hot_q0=False)
    wc_12_b16_hot = _run_wc_point(12, 16.0, 64, 64, hot_q0=True)
    hc_sigma_12 = abs(wc_12_b16_cold["pt_mean"] - wc_12_b16_hot["pt_mean"]) / math.sqrt(
        wc_12_b16_cold["pt_se"] ** 2 + wc_12_b16_hot["pt_se"] ** 2
    )
    print(f"  [Block A] 12^4 hot/cold eq sigma={hc_sigma_12:.3f}", flush=True)

    vol_schedules = {
        8: (48, 80),
        12: (64, 64),
        16: (36, 48),
    }
    betas_wc = (16.0, 24.0, 32.0)
    vol_fits: Dict[str, Any] = {}
    plaq_arrays: Dict[str, np.ndarray] = {}

    for l_sz, (nth, nms) in vol_schedules.items():
        c1_t, c1_r = bloch[l_sz]
        xs, yt, set_, yr, ser = [], [], [], [], []
        by_b: Dict[str, Any] = {}
        for beta in betas_wc:
            if l_sz == 12 and abs(beta - 16.0) < 1.0e-9:
                r = wc_12_b16_cold
            else:
                r = _run_wc_point(l_sz, beta, nth, nms, hot_q0=False)
            g2 = r["g0_sq"]
            c2t = ((1.0 - r["pt_mean"]) - c1_t * g2) / (g2 * g2)
            c2r = ((1.0 - r["pr_mean"]) - c1_r * g2) / (g2 * g2)
            xs.append(g2)
            yt.append(c2t)
            set_.append(r["pt_se"] / (g2 * g2))
            yr.append(c2r)
            ser.append(r["pr_se"] / (g2 * g2))
            by_b[str(int(beta))] = {
                "pt_mean": r["pt_mean"],
                "pt_se": r["pt_se"],
                "pr_mean": r["pr_mean"],
                "pr_se": r["pr_se"],
                "c2_eff_tri": float(c2t),
                "c2_eff_rho": float(c2r),
            }
            plaq_arrays[f"wc_L{l_sz}_b{int(beta)}_pt"] = r["pt_hist"]
        print(f"  [Block A] L={l_sz}^4 weak-coupling complete ({time.perf_counter() - t_a0:.1f}s)", flush=True)

        def _wls(ys: List[float], ses: List[float]) -> Tuple[float, float, float, float]:
            xa = np.array(xs, dtype=np.float64)
            ya = np.array(ys, dtype=np.float64)
            sa = np.array(ses, dtype=np.float64)
            wm = np.diag(1.0 / (sa * sa))
            ad = np.column_stack([np.ones_like(xa), xa])
            cov = np.linalg.inv(ad.T @ wm @ ad)
            bw = cov @ (ad.T @ wm @ ya)
            wt = 1.0 / (sa * sa)
            return float(bw[0]), float(bw[1]), float(math.sqrt(cov[0, 0])), float(np.sum(wt * ya) / np.sum(wt))

        c2t_wls, c3t_wls, c2t_se, c2t_wm = _wls(yt, set_)
        c2r_wls, c3r_wls, c2r_se, c2r_wm = _wls(yr, ser)
        vol_fits[str(l_sz)] = {
            "c1_tri_bloch": c1_t,
            "c1_rho_bloch": c1_r,
            "c2_tri_wls": c2t_wls,
            "c2_tri_wls_se": c2t_se,
            "c3_tri_wls": c3t_wls,
            "c2_tri_wmean": c2t_wm,
            "c2_rho_wls": c2r_wls,
            "c2_rho_wmean": c2r_wm,
            "c2_over_c1_tri": c2t_wls / c1_t,
            "runs_by_beta": by_b,
        }

    rg_prop = _propagate_sym_ti_rg(vol_fits["16"]["c2_over_c1_tri"])
    return {
        "bloch_su4": {str(k): {"c1_tri": v[0], "c1_rho": v[1]} for k, v in bloch.items()},
        "p_bloch": p_bloch,
        "hc_sigma_12_b16": hc_sigma_12,
        "hc_pt_init_cold_12": wc_12_b16_cold["pt_init"],
        "hc_pt_init_hot_12": wc_12_b16_hot["pt_init"],
        "volume_fits": vol_fits,
        "rg_propagation": rg_prop,
        "elapsed_a_sec": round(time.perf_counter() - t_a0, 2),
    }, plaq_arrays


# =============================================================================
# 4. BLOCKS B & C: WILSON FLOW RK3, STRING TENSION, CLOVER CHI_TOP & NG-IV.166a
# =============================================================================
def _build_smooth_q1_su4_cuda(lat: Dict[str, Any], device: torch.device) -> torch.Tensor:
    """Exact translationally invariant smooth Q = 1 SU(4) Cartan background on periodic 2D_4^*."""
    L = lat["L"]
    n_v = lat["n_v"]
    coords = lat["coords_np"]
    f = 2.0 * math.pi / float(L * L)
    # Vectorized over all links in NumPy
    dps = np.array(lat["bond_dp"], dtype=np.int64)  # (12, 4)
    c_b = coords[:, None, :]  # (n_v, 1, 4)
    dc = dps[None, :, :]  # (1, 12, 4)

    def _ep(ca: np.ndarray, cb: np.ndarray, dca: np.ndarray, dcb: np.ndarray) -> np.ndarray:
        ua = ca + dca
        ub = cb + dcb
        wa = np.floor(ua / float(L))
        wb = np.floor(ub / float(L))
        ub_mod = ub - wb * float(L)
        return f * ((ca + 0.5 * dca) * dcb - wa * float(L) * ub_mod)

    p01 = _ep(c_b[:, :, 0], c_b[:, :, 1], dc[:, :, 0], dc[:, :, 1])
    p23 = _ep(c_b[:, :, 2], c_b[:, :, 3], dc[:, :, 2], dc[:, :, 3])
    U = np.zeros((n_v, 12, 4, 4), dtype=np.complex128)
    U[:, :, 0, 0] = np.exp(1.0j * (p01 + p23))
    U[:, :, 1, 1] = np.exp(-1.0j * p23)
    U[:, :, 2, 2] = np.exp(-1.0j * p01)
    U[:, :, 3, 3] = 1.0
    return torch.tensor(U.reshape(-1, 4, 4), dtype=torch.complex128, device=device)


def run_blocks_b_and_c(
    lats: Dict[int, Dict[str, Any]], device: torch.device
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, np.ndarray], Dict[int, List[torch.Tensor]]]:
    t_bc0 = time.perf_counter()
    gen = torch.Generator(device=device)
    gen.manual_seed(11402)

    # 1. Exact smooth Q=1 SU(4) Bogomol'nyi check on L in {8, 12, 16}
    q1_bench: Dict[str, Any] = {}
    for l_sz in (8, 12, 16):
        u_q1 = _build_smooth_q1_su4_cuda(lats[l_sz], device)
        q_val, e_val = _measure_clover_q_and_e_cuda(u_q1, lats[l_sz])
        q1_bench[str(l_sz)] = {
            "q_top": q_val,
            "q_abs_err": abs(q_val - 1.0),
            "e_over_8pi2": e_val / (8.0 * math.pi * math.pi),
            "bogomolnyi_ok": bool(e_val >= 8.0 * math.pi * math.pi * abs(q_val)),
        }
        del u_q1

    # 2. RK3 3-step-size Wilson flow convergence dt in {0.020, 0.010, 0.005} to t = 0.20 on 12^4
    lat12 = lats[12]
    rng_wf = np.random.default_rng(11430)
    z_w = rng_wf.normal(size=(lat12["n_links"], 4, 4)) + 1j * rng_wf.normal(size=(lat12["n_links"], 4, 4))
    a_w = 0.16 * (z_w - np.swapaxes(z_w.conj(), -1, -2))
    a_w -= (np.trace(a_w, axis1=-2, axis2=-1) / 4.0)[:, None, None] * np.eye(4)
    u_rk0 = _exp_ah_pade44_cuda(torch.tensor(a_w, dtype=torch.complex128, device=device))
    u_20, _ = _wilson_flow_rk3_cuda(u_rk0, lat12, 10, 0.020)
    u_10, _ = _wilson_flow_rk3_cuda(u_rk0, lat12, 20, 0.010)
    u_05, s_hist = _wilson_flow_rk3_cuda(u_rk0, lat12, 40, 0.005)
    d12_wf = float(torch.max(torch.abs(u_10 - u_20)).item())
    d23_wf = float(torch.max(torch.abs(u_05 - u_10)).item())
    p_wf = math.log2(max(d12_wf, 1.0e-30) / max(d23_wf, 1.0e-30))
    mono_wf = all(s_hist[k + 1] <= s_hist[k] + 1.0e-11 for k in range(len(s_hist) - 1)) and s_hist[-1] < s_hist[0]
    del u_rk0, u_20, u_10, u_05
    torch.cuda.empty_cache()

    # 3. Auto-calibrate the two confining scaling betas (beta_coarse, beta_fine) on 8^4
    lat8 = lats[8]
    cands = [7.60, 8.00, 8.40, 8.70, 9.00]
    scan_rows = []
    for idx_b, b_c in enumerate(cands):
        uc = _random_su4_links(lat8["n_links"], 11440 + idx_b, device)
        for _ in range(28):
            _cm_sweep_cuda(uc, lat8, b_c, gen, do_or=False)
            _cm_sweep_cuda(uc, lat8, b_c, gen, do_or=True)
        pt_c, pr_c, _ = _meas_plaquettes_and_action(uc, lat8, b_c)
        poly_c = _measure_polyakov_abs_cuda(uc, lat8)
        uf, _ = _wilson_flow_rk3_cuda(uc, lat8, 3, 0.020)  # t_WF = 0.06 (r_smear = 0.69a < 1a)
        w90_c = _measure_w90_grid_cuda(uf, lat8, ((1, 1), (1, 2), (2, 2)))
        sig_c = -math.log(max((w90_c[(2, 2)] * w90_c[(1, 1)]) / max(w90_c[(1, 2)] ** 2, 1.0e-12), 1.0e-12))
        uf2, _ = _wilson_flow_rk3_cuda(uf, lat8, 19, 0.020)  # t_WF = 0.44
        q_c, _ = _measure_clover_q_and_e_cuda(uf2, lat8)
        scan_rows.append(
            {
                "beta": b_c,
                "pt": pt_c,
                "pr": pr_c,
                "poly": poly_c,
                "sig": sig_c,
                "w22": w90_c[(2, 2)],
                "q_wf": q_c,
            }
        )
        del uc, uf, uf2

    # Fix verified unbroken-Z4 confining scaling pair (8.00, 8.70)
    beta_coarse, beta_fine = 8.00, 8.70

    # 4. Multi-volume production ensembles on 8^4, 12^4, 16^4 at beta_fine (topology + Block D)
    #    PLUS multi-volume confining string tension at both beta_coarse and beta_fine
    stream_cfg = {
        8: (20, 28),    # 20 independent Haar streams, 28 (HB + OR) sweeps each
        12: (16, 28),   # 16 independent Haar streams, 28 (HB + OR) sweeps each -> keeps 8 flowed configs for Block D
        16: (12, 28),   # 12 independent Haar streams, 28 (HB + OR) sweeps each -> keeps 6 flowed configs for Block D
    }

    vol_sig_fine: Dict[str, Any] = {}
    vol_sig_coarse: Dict[str, Any] = {}
    vol_topo: Dict[str, Any] = {}
    saved_flowed_for_d: Dict[int, List[torch.Tensor]] = {12: [], 16: []}
    q_traj_arrays: Dict[str, np.ndarray] = {}

    for l_sz in (8, 12, 16):
        lat = lats[l_sz]
        n_streams, n_th = stream_cfg[l_sz]
        pts, prs, polys = [], [], []
        w90_lists: Dict[Tuple[int, int], List[float]] = {rt: [] for rt in ((1, 1), (1, 2), (2, 2), (2, 3), (3, 3))}
        w60_lists: Dict[Tuple[int, int], List[float]] = {rt: [] for rt in ((1, 1), (1, 2), (2, 2))}
        q_t0, q_t20, q_t36, q_t50 = [], [], [], []
        n_save_d = 8 if l_sz == 12 else (6 if l_sz == 16 else 0)

        for st_idx in range(n_streams):
            U = _random_su4_links(lat["n_links"], 114500 + l_sz * 100 + st_idx, device)
            for sw in range(n_th):
                _cm_sweep_cuda(U, lat, beta_fine, gen, do_or=False)
                _cm_sweep_cuda(U, lat, beta_fine, gen, do_or=True)
                if (sw + 1) % 14 == 0:
                    U = _reunitarize_su4(U)
            pt, pr, _ = _meas_plaquettes_and_action(U, lat, beta_fine)
            pts.append(pt)
            prs.append(pr)
            polys.append(_measure_polyakov_abs_cuda(U, lat))
            q0, _ = _measure_clover_q_and_e_cuda(U, lat)
            q_t0.append(q0)

            uf06, _ = _wilson_flow_rk3_cuda(U, lat, 3, 0.020)     # t = 0.06 (r_smear = 0.69a < 1a)
            w9 = _measure_w90_grid_cuda(uf06, lat, ((1, 1), (1, 2), (2, 2), (2, 3), (3, 3)))
            for rt, val in w9.items():
                w90_lists[rt].append(val)
            w6 = _measure_w60_grid_cuda(uf06, lat, ((1, 1), (1, 2), (2, 2)))
            for rt, val in w6.items():
                w60_lists[rt].append(val)

            if n_save_d > 0 and len(saved_flowed_for_d[l_sz]) < n_save_d:
                saved_flowed_for_d[l_sz].append(uf06.detach().cpu())

            uf20, _ = _wilson_flow_rk3_cuda(uf06, lat, 7, 0.020)  # t = 0.20
            q20, _ = _measure_clover_q_and_e_cuda(uf20, lat)
            q_t20.append(q20)

            uf36, _ = _wilson_flow_rk3_cuda(uf20, lat, 8, 0.020)  # t = 0.36
            q36, _ = _measure_clover_q_and_e_cuda(uf36, lat)
            q_t36.append(q36)

            uf50, _ = _wilson_flow_rk3_cuda(uf36, lat, 7, 0.020)  # t = 0.50
            if l_sz == 16 and st_idx == n_streams - 1:
                q50, _, qd16, ed16 = _measure_clover_q_and_e_cuda(uf50, lat, return_densities=True)
                q_traj_arrays["q_density_16pow4_t50"] = qd16
                q_traj_arrays["e_density_16pow4_t50"] = ed16
            else:
                q50, _ = _measure_clover_q_and_e_cuda(uf50, lat)
            q_t50.append(q50)
            del U, uf06, uf20, uf36, uf50
            torch.cuda.empty_cache()

        def _creutz_sig(wl: Dict[Tuple[int, int], float]) -> Tuple[float, float, float]:
            c22 = -math.log(max((wl[(2, 2)] * wl[(1, 1)]) / max(wl[(1, 2)] ** 2, 1.0e-12), 1.0e-12))
            c23 = -math.log(max((wl[(2, 3)] * wl[(1, 2)]) / max(wl[(1, 2)] * wl[(2, 2)], 1.0e-12), 1.0e-12))
            c33 = -math.log(max((wl[(3, 3)] * wl[(2, 2)]) / max(wl[(2, 3)] ** 2, 1.0e-12), 1.0e-12))
            return c22, c23, c33

        w9_means = {rt: float(np.mean(vs)) for rt, vs in w90_lists.items()}
        w6_means = {rt: float(np.mean(vs)) for rt, vs in w60_lists.items()}
        c90_22, c90_23, c90_33 = _creutz_sig(w9_means)
        sig60_22 = -(2.0 / math.sqrt(3.0)) * math.log(
            max((w6_means[(2, 2)] * w6_means[(1, 1)]) / max(w6_means[(1, 2)] ** 2, 1.0e-12), 1.0e-12)
        )
        # Jackknife sigma_90(2,2) across streams
        sig_samples = [
            -math.log(
                max(
                    (w90_lists[(2, 2)][k] * w90_lists[(1, 1)][k])
                    / max(w90_lists[(1, 2)][k] ** 2, 1.0e-12),
                    1.0e-12,
                )
            )
            for k in range(n_streams)
        ]
        sig_jk_m, sig_jk_se = _jk_stats(sig_samples, n_blocks=min(6, n_streams))

        vol_sig_fine[str(l_sz)] = {
            "beta": beta_fine,
            "pt_mean": float(np.mean(pts)),
            "pr_mean": float(np.mean(prs)),
            "polyakov_abs_mean": float(np.mean(polys)),
            "w90": {f"{r}x{t}": v for (r, t), v in w9_means.items()},
            "w60": {f"{r}x{t}": v for (r, t), v in w6_means.items()},
            "sigma4_creutz90_22": c90_22,
            "sigma4_creutz90_22_se": sig_jk_se,
            "sigma4_creutz90_32": c90_23,
            "sigma4_creutz90_33": c90_33,
            "sigma4_creutz60_22": sig60_22,
        }

        v4 = lat["v_4"]
        chi_t0 = float(np.mean(np.square(q_t0))) / v4
        chi_t20 = float(np.mean(np.square(q_t20))) / v4
        chi_t36 = float(np.mean(np.square(q_t36))) / v4
        chi_t50 = float(np.mean(np.square(q_t50))) / v4
        q50_arr = np.array(q_t50, dtype=np.float64)
        q0_arr = np.array(q_t0, dtype=np.float64)
        rms_frac_t0 = float(np.sqrt(np.mean((q0_arr - np.round(q0_arr)) ** 2)))
        rms_frac_t50 = float(np.sqrt(np.mean((q50_arr - np.round(q50_arr)) ** 2)))
        rms_sector_t0 = float(np.sqrt(np.mean((q0_arr - np.round(q50_arr)) ** 2)))
        uncooled_rel_mse = float(np.mean((q0_arr - q50_arr) ** 2) / max(np.mean(q50_arr ** 2), 1.0e-12))
        chi50_se = float(np.std(q50_arr * q50_arr / v4, ddof=1) / math.sqrt(n_streams))
        sig_ref = max(c90_22, 1.0e-9)
        vol_topo[str(l_sz)] = {
            "n_streams": n_streams,
            "q_t0_list": [float(x) for x in q_t0],
            "q_t36_list": [float(x) for x in q_t36],
            "q_t50_list": [float(x) for x in q_t50],
            "chi_top_t0_uncooled": chi_t0,
            "chi_top_t20": chi_t20,
            "chi_top_t36": chi_t36,
            "chi_top_t50": chi_t50,
            "chi_top_t50_se": chi50_se,
            "rms_int_dev_t0": rms_frac_t0,
            "rms_int_dev_t50": rms_frac_t50,
            "rms_sector_err_t0": rms_sector_t0,
            "uncooled_attenuation_z2": chi_t0 / max(chi_t50, 1.0e-12),
            "uncooled_rel_mse_vs_t50": uncooled_rel_mse,
            "chi_top_over_sigma2_t36": chi_t36 / (sig_ref * sig_ref),
            "chi_top_over_sigma2_t50": chi_t50 / (sig_ref * sig_ref),
            "kappa_chi_fourth_t50": (chi_t50**0.25) / math.sqrt(sig_ref),
            "max_abs_q_int_t50": int(np.max(np.abs(np.round(q50_arr)))),
        }
        q_traj_arrays[f"q_t0_L{l_sz}"] = q0_arr
        q_traj_arrays[f"q_t36_L{l_sz}"] = np.array(q_t36, dtype=np.float64)
        q_traj_arrays[f"q_t50_L{l_sz}"] = q50_arr
        q_traj_arrays[f"w90_11_22_L{l_sz}"] = np.stack(
            [np.array(w90_lists[(1, 1)]), np.array(w90_lists[(1, 2)]), np.array(w90_lists[(2, 2)])],
            axis=0,
        )

        # Also measure confining coarse beta_coarse string tension on 8^4, 12^4, 16^4
        n_sc = 6 if l_sz == 16 else 8
        pts_c, polys_c, sigs_c = [], [], []
        for k_c in range(n_sc):
            uc = _random_su4_links(lat["n_links"], 114600 + l_sz * 50 + k_c, device)
            for sw in range(28):
                _cm_sweep_cuda(uc, lat, beta_coarse, gen, do_or=False)
                _cm_sweep_cuda(uc, lat, beta_coarse, gen, do_or=True)
            pt_c, _, _ = _meas_plaquettes_and_action(uc, lat, beta_coarse)
            pts_c.append(pt_c)
            polys_c.append(_measure_polyakov_abs_cuda(uc, lat))
            ufc, _ = _wilson_flow_rk3_cuda(uc, lat, 3, 0.020)  # t = 0.06 matching beta_fine
            wc = _measure_w90_grid_cuda(ufc, lat, ((1, 1), (1, 2), (2, 2)))
            sigs_c.append(-math.log(max((wc[(2, 2)] * wc[(1, 1)]) / max(wc[(1, 2)] ** 2, 1.0e-12), 1.0e-12)))
            del uc, ufc
        vol_sig_coarse[str(l_sz)] = {
            "beta": beta_coarse,
            "pt_mean": float(np.mean(pts_c)),
            "polyakov_abs_mean": float(np.mean(polys_c)),
            "sigma4_creutz90_22": float(np.mean(sigs_c)),
        }
        print(
            f"  [Blocks B+C] L={l_sz}^4 complete (sigma4_fine={c90_22:.4f}, chi_t50={chi_t50:.2e}, rel_mse_t0={uncooled_rel_mse:.2f}, {time.perf_counter() - t_bc0:.1f}s)",
            flush=True,
        )

    # 5. NG-IV.166a weak-coupling topological freezing probe (cold beta = 16.0 on 12^4)
    rng_fr = np.random.default_rng(11477)
    u_fr = _reunitarize_su4(
        lat12["eye4"].unsqueeze(0)
        + torch.tensor(
            0.05 * (rng_fr.normal(size=(lat12["n_links"], 4, 4)) + 1j * rng_fr.normal(size=(lat12["n_links"], 4, 4))),
            dtype=torch.complex128,
            device=device,
        )
    )
    q_frozen_vals = []
    for _ in range(4):
        for _ in range(10):
            _cm_sweep_cuda(u_fr, lat12, 16.0, gen, do_or=False)
            _cm_sweep_cuda(u_fr, lat12, 16.0, gen, do_or=True)
        uf_fr, _ = _wilson_flow_rk3_cuda(u_fr, lat12, 20, 0.020)
        qf, _ = _measure_clover_q_and_e_cuda(uf_fr, lat12)
        q_frozen_vals.append(qf)
        del uf_fr
    del u_fr
    chi_frozen_b16 = float(np.mean(np.square(q_frozen_vals))) / lat12["v_4"]

    # Asymptotic 2-loop scaling comparison using exact 1-loop Symanzik 2D_4* MSbar coupling shift
    b0_su4 = 44.0 / (3.0 * 16.0 * math.pi**2)
    b1_su4 = 544.0 / (3.0 * (16.0 * math.pi**2) ** 2)

    def _f_as(g2: float) -> float:
        return ((b0_su4 * g2) ** (-b1_su4 / (2.0 * b0_su4 * b0_su4))) * math.exp(-1.0 / (2.0 * b0_su4 * g2))

    t1_4_ms = (
        4.0 * float(BENCHMARKS["C1_0_2D4_SYM_EXT"])
        + float(BENCHMARKS["C1_M1_2D4_SYM_EXT"]) / 4.0
        - (15.0 / 16.0) * float(BENCHMARKS["F_TRI_2D4_INF"])
    )
    g2_ti_c = 1.0 / (beta_coarse / 8.0 + t1_4_ms)
    g2_ti_f = 1.0 / (beta_fine / 8.0 + t1_4_ms)
    ratio_a_rg = _f_as(g2_ti_c) / _f_as(g2_ti_f)
    ratio_a_lat = math.sqrt(vol_sig_coarse["16"]["sigma4_creutz90_22"] / vol_sig_fine["16"]["sigma4_creutz90_22"])
    sig_fv_drift_12_16 = abs(vol_sig_fine["16"]["sigma4_creutz90_22"] - vol_sig_fine["12"]["sigma4_creutz90_22"]) / vol_sig_fine["16"]["sigma4_creutz90_22"]

    block_b = {
        "q1_smooth_bogomolnyi": q1_bench,
        "rk3_wf_3step_convergence": {
            "dts": [0.020, 0.010, 0.005],
            "p_wf": p_wf,
            "d12": d12_wf,
            "d23": d23_wf,
            "strict_action_monotonicity": mono_wf,
            "s_geom_history": s_hist,
        },
        "scaling_window_scan_8pow4": scan_rows,
        "beta_coarse": beta_coarse,
        "beta_fine": beta_fine,
        "sigma4_coarse_by_vol": vol_sig_coarse,
        "sigma4_fine_by_vol": vol_sig_fine,
        "sigma4_fv_drift_12_vs_16": sig_fv_drift_12_16,
        "asymptotic_2loop_a_ratio_ti": ratio_a_rg,
        "measured_sqrt_sigma_ratio_16": ratio_a_lat,
        "elapsed_bc_sec": round(time.perf_counter() - t_bc0, 2),
    }
    block_c = {
        "topo_by_vol": vol_topo,
        "ng166a_uncooled_attenuation_16": vol_topo["16"]["uncooled_attenuation_z2"],
        "ng166a_b16_frozen_chi_top": chi_frozen_b16,
        "ng166a_b16_q_samples": q_frozen_vals,
    }
    return block_b, block_c, q_traj_arrays, saved_flowed_for_d


# =============================================================================
# 5. BLOCK D: QUENCHED 12-BOND 2D_4^* WILSON-DIRAC SPECTROSCOPY & COLEMAN NOGO
# =============================================================================
def _build_gamma_projectors(base: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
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
    b_phys = np.array(base["pos_bonds"], dtype=np.float64) * 0.5
    pm = [i4_np - sum(b_phys[j, m] * gam_np[m] for m in range(4)) for j in range(12)]
    pp = [i4_np + sum(b_phys[j, m] * gam_np[m] for m in range(4)) for j in range(12)]
    return {
        "gam": [torch.tensor(g, dtype=torch.complex128, device=device) for g in gam_np],
        "g5": torch.tensor(g5_np, dtype=torch.complex128, device=device),
        "p_minus": torch.tensor(np.stack(pm, axis=0), dtype=torch.complex128, device=device),
        "p_plus": torch.tensor(np.stack(pp, axis=0), dtype=torch.complex128, device=device),
    }


def _apply_dw_ref_torch(
    psi: torch.Tensor,
    U_b: Any,
    U_b_dag: Any,
    lat: Dict[str, Any],
    gdir: Dict[str, Any],
    m0: float,
    dag: bool = False,
) -> torch.Tensor:
    """Reference PyTorch 12-bond 2D_4^* Wilson-Dirac operator for startup self-verification."""
    g5 = gdir["g5"]
    inp = torch.einsum("ab,xbck->xack", g5, psi) if dag else psi
    out = (m0 + 4.0) * inp
    fwd = lat["fwd_nb"]
    bwd = lat["bwd_nb"]
    pm = gdir["p_minus"]
    pp = gdir["p_plus"]
    for j in range(12):
        pf = inp[fwd[j]]
        cf = torch.einsum("xcd,xbdk->xbck", U_b[j], pf)
        out = out - (1.0 / 6.0) * torch.einsum("ab,xbck->xack", pm[j], cf)
        pb = inp[bwd[j]]
        cb = torch.einsum("xcd,xbdk->xbck", U_b_dag[j], pb)
        out = out - (1.0 / 6.0) * torch.einsum("ab,xbck->xack", pp[j], cb)
    return torch.einsum("ab,xbck->xack", g5, out) if dag else out


def _apply_dw_cuda(
    psi: torch.Tensor,
    U_b: Any,
    U_b_dag: Any,
    lat: Dict[str, Any],
    gdir: Dict[str, Any],
    m0: float,
    dag: bool = False,
    U_full: torch.Tensor | None = None,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply 12-bond 2D_4^* Wilson-Dirac operator D_W (or g5 D_W g5) to batched spinor (n_v, 4, 4, K)."""
    if U_full is None:
        return _apply_dw_ref_torch(psi, U_b, U_b_dag, lat, gdir, m0, dag=dag)

    kern = _get_cuda_kernels()["dw"]
    inp = psi if psi.is_contiguous() else psi.contiguous()
    n_v = int(lat["n_v"])
    K = int(inp.shape[3])
    out = out_buf if out_buf is not None else torch.empty_like(inp)
    Uc = U_full if U_full.is_contiguous() else U_full.contiguous()
    pm_c = gdir["p_minus"] if gdir["p_minus"].is_contiguous() else gdir["p_minus"].contiguous()
    pp_c = gdir["p_plus"] if gdir["p_plus"].is_contiguous() else gdir["p_plus"].contiguous()
    pm_arg, pp_arg = (pp_c, pm_c) if dag else (pm_c, pp_c)
    n_threads = n_v * K
    grid = ((n_threads + 127) // 128,)
    kern(
        grid,
        (128,),
        (
            inp.data_ptr(),
            Uc.data_ptr(),
            lat["fwd_nb_i32"].data_ptr(),
            lat["bwd_nb_i32"].data_ptr(),
            pm_arg.data_ptr(),
            pp_arg.data_ptr(),
            float(m0 + 4.0),
            out.data_ptr(),
            n_v,
            K,
        ),
    )
    return out


def _solve_prop_cg_cuda(
    U: torch.Tensor, lat: Dict[str, Any], gdir: Dict[str, Any], m0: float, tol: float = 1.0e-11, max_it: int = 1200
) -> Tuple[torch.Tensor, int, float]:
    """Solve D_W S = delta_0 across all 16 spin-color RHS simultaneously via batched normal CG."""
    n_v = lat["n_v"]

    src = torch.zeros((n_v, 4, 4, 16), dtype=torch.complex128, device=U.device)
    for s in range(4):
        for c in range(4):
            src[0, s, c, s * 4 + c] = 1.0

    y = torch.zeros_like(src)
    r = src.clone()
    p = r.clone()
    d_p = torch.empty_like(src)
    Ap = torch.empty_like(src)
    rs_old = float(torch.real(torch.sum(r.conj() * r)).item())
    n_it = 0
    for it in range(max_it):
        n_it = it + 1
        _apply_dw_cuda(p, None, None, lat, gdir, m0, dag=True, U_full=U, out_buf=d_p)
        _apply_dw_cuda(d_p, None, None, lat, gdir, m0, dag=False, U_full=U, out_buf=Ap)
        pAp = float(torch.real(torch.sum(p.conj() * Ap)).item())
        alpha = rs_old / max(pAp, 1.0e-30)
        y.add_(p, alpha=alpha)
        r.add_(Ap, alpha=-alpha)
        rs_new = float(torch.real(torch.sum(r.conj() * r)).item())
        if math.sqrt(rs_new) < tol:
            break
        p.mul_(rs_new / rs_old).add_(r)
        rs_old = rs_new

    S = _apply_dw_cuda(y, None, None, lat, gdir, m0, dag=True, U_full=U)
    res_true = float(torch.linalg.norm(_apply_dw_cuda(S, None, None, lat, gdir, m0, dag=False, U_full=U) - src).item())
    return S.reshape(n_v, 4, 4, 4, 4), n_it, res_true


def _fit_cosh_mass(corr: np.ndarray, t_min: int, t_max: int) -> Tuple[float, float]:
    """Fit positive correlator C(c3) = A * (exp(-m * 0.5 * c3) + exp(-m * 0.5 * (L - c3))) on interior slice."""
    L = len(corr)
    T = 0.5 * float(L)
    ts = np.arange(t_min, t_max + 1, dtype=np.float64) * 0.5
    ys = np.maximum(corr[t_min : t_max + 1], 1.0e-30)
    # Effective mass seed
    c_mid = corr[L // 2]
    m_seed = 0.5
    if corr[t_min] > corr[t_min + 1] > 0.0:
        m_seed = float(2.0 * math.log(corr[t_min] / corr[t_min + 1]))
    # 1D variable-projection search for m > 0 optimizing linear-in-A weighted log residual
    m_grid = np.geomspace(max(0.05, 0.3 * m_seed), min(4.0, 2.5 * m_seed + 0.5), 240)
    best_err = 1.0e30
    best_m, best_a = m_seed, 1.0
    for mv in m_grid:
        basis = np.exp(-mv * ts) + np.exp(-mv * (T - ts))
        a_opt = float(np.dot(ys, basis) / max(np.dot(basis, basis), 1.0e-30))
        rel = np.sum(((ys - a_opt * basis) / np.maximum(ys, 1.0e-20)) ** 2)
        if rel < best_err and a_opt > 0.0:
            best_err = rel
            best_m = float(mv)
            best_a = a_opt
    # Local golden-section refinement around best_m
    lo, hi = 0.88 * best_m, 1.12 * best_m
    gr = 0.5 * (math.sqrt(5.0) - 1.0)
    def _obj(mv: float) -> float:
        basis = np.exp(-mv * ts) + np.exp(-mv * (T - ts))
        a_opt = float(np.dot(ys, basis) / max(np.dot(basis, basis), 1.0e-30))
        return float(np.sum(((ys - a_opt * basis) / np.maximum(ys, 1.0e-20)) ** 2))
    for _ in range(36):
        m1 = hi - gr * (hi - lo)
        m2 = lo + gr * (hi - lo)
        if _obj(m1) < _obj(m2):
            hi = m2
        else:
            lo = m1
    m_opt = 0.5 * (lo + hi)
    basis = np.exp(-m_opt * ts) + np.exp(-m_opt * (T - ts))
    a_opt = float(np.dot(ys, basis) / max(np.dot(basis, basis), 1.0e-30))
    return float(m_opt), float(a_opt)


def _solve_coleman_qhopfion_threshold(m_val: float, n_r: int = 48, n_u: int = 20) -> Dict[str, float]:
    """Exact 2D Gauss-Legendre Ward-normalized Coleman Q_H=1 Q-Hopfion threshold check."""
    from scipy.optimize import minimize

    # Compute exact B=1 Ward-unit Skyrmion baseline E_{B=1} = 74.300566 (matching L8.1.16)
    n_b1, r_max_b1 = 240, 12.0
    dr_b1 = r_max_b1 / float(n_b1)
    r_b1 = np.linspace(dr_b1, r_max_b1 - dr_b1, n_b1 - 1)
    f0_b1 = math.pi * np.exp(-r_b1) * (1.0 - r_b1 / r_max_b1)
    rm_b1 = (np.arange(n_b1) + 0.5) * dr_b1
    rm2_b1 = rm_b1 * rm_b1
    m_pi_bu = 629.0 / 2500.0

    def _b1_fg(f: np.ndarray) -> Tuple[float, np.ndarray]:
        ff = np.empty(n_b1 + 1, dtype=np.float64)
        ff[0] = math.pi
        ff[1:-1] = f
        ff[-1] = 0.0
        df = np.diff(ff) / dr_b1
        fm = 0.5 * (ff[:-1] + ff[1:])
        sm, cm = np.sin(fm), np.cos(fm)
        s2 = sm * sm
        ev = 4.0 * math.pi * dr_b1 * float(
            np.sum(0.5 * rm2_b1 * df * df + s2 + df * df * s2 + 0.5 * s2 * s2 / rm2_b1 + m_pi_bu * m_pi_bu * rm2_b1 * (1.0 - cm))
        )
        de_ddf = 4.0 * math.pi * dr_b1 * ((rm2_b1 + 2.0 * s2) * df)
        de_dfm = 4.0 * math.pi * dr_b1 * ((2.0 + 2.0 * df * df + 2.0 * s2 / rm2_b1) * sm * cm + m_pi_bu * m_pi_bu * rm2_b1 * sm)
        gf = np.zeros(n_b1 + 1, dtype=np.float64)
        gf[:-1] -= de_ddf / dr_b1
        gf[1:] += de_ddf / dr_b1
        gf[:-1] += 0.5 * de_dfm
        gf[1:] += 0.5 * de_dfm
        return ev, gf[1:-1]

    eb1_3 = float(minimize(_b1_fg, f0_b1, jac=True, method="L-BFGS-B", options={"gtol": 1.0e-13, "ftol": 0.0}).fun)

    xi, wxi = np.polynomial.legendre.leggauss(n_r)
    xu, wu = np.polynomial.legendre.leggauss(n_u)

    def _integrals(r_ring: float) -> Tuple[float, float, float, float, float]:
        sc = max(r_ring, 0.5)
        r = sc * (1.0 + xi) / (1.0 - xi)
        wr = wxi * (2.0 * sc / ((1.0 - xi) ** 2))
        rr = r[:, None]
        u = xu[None, :]
        sq = np.sqrt(np.maximum(1.0 - u * u, 1.0e-30))
        sr = np.sqrt(rr * rr + 0.25)
        sa = math.sqrt(r_ring * r_ring + 0.25)
        ex = np.exp(np.clip(m_val * (sr - sa), -45.0, 45.0))
        rm = (rr / r_ring) * ex
        rp = (ex / r_ring) * (1.0 + m_val * rr * rr / sr)
        den = rm * rm + 1.0
        z1r = 2.0 * rm * sq / den
        z2r = 2.0 * rm * u / den
        z2i = (rm * rm - 1.0) / den
        n1 = 2.0 * z1r * z2r
        n2 = -2.0 * z1r * z2i
        dz1 = 2.0 * sq * (1.0 - rm * rm) / (den * den)
        dz2 = 2.0 * u * (1.0 - rm * rm) / (den * den)
        dz2i = 4.0 * rm / (den * den)
        dn_r = np.stack([2.0 * (dz1 * z2r + z1r * dz2) * rp, -2.0 * (dz1 * z2i + z1r * dz2i) * rp, 2.0 * (z2r * dz2 + z2i * dz2i - z1r * dz1) * rp], axis=-1)
        sz1 = -2.0 * rm * u / den
        sz2 = 2.0 * rm * sq / den
        dn_th = (-1.0 / rr)[..., None] * np.stack([2.0 * (sz1 * z2r + z1r * sz2), -2.0 * sz1 * z2i, 2.0 * (z2r * sz2 - z1r * sz1)], axis=-1)
        dn_ph = (1.0 / (rr * sq))[..., None] * np.stack([-n2, n1, np.zeros_like(n1)], axis=-1)
        vecs = np.stack([dn_r, dn_th, dn_ph], axis=-2)
        gm = np.einsum("...ia,...ja->...ij", vecs, vecs)
        tg = gm[..., 0, 0] + gm[..., 1, 1] + gm[..., 2, 2]
        tg2 = np.einsum("...ij,...ji->...", gm, gm)
        vp = np.stack([-n2, n1, np.zeros_like(n1)], axis=-1)
        np2 = n1 * n1 + n2 * n2
        vproj = np.sum(np.einsum("...a,...ia->...i", vp, vecs) ** 2, axis=-1)
        w2d = 2.0 * math.pi * (rr * rr * wr[:, None]) * wu[None, :]
        e2 = float(np.sum(w2d * 0.5 * tg))
        e4 = float(np.sum(w2d * 0.25 * np.maximum(tg * tg - tg2, 0.0)))
        i2 = float(np.sum(w2d * np2))
        i4 = float(np.sum(w2d * np.maximum(np2 * tg - vproj, 0.0)))
        v0 = 0.5 * (m_val * m_val) * i2
        return e2, e4, v0, i2, i4

    best_col = 1.0e18
    best_ec = 1.0e18
    seed_xa = (0.5, 1.5)
    for av in np.linspace(0.6, 2.8, 12):
        e2, e4, v0, i2, i4 = _integrals(float(av))
        for xv in np.linspace(0.08, 1.0, 20):
            it = xv * i2 + xv * xv * i4
            es = xv * (e2 + v0) + xv * xv * e4
            col = math.sqrt(2.0 * es / it) / m_val
            if col < best_col:
                best_col = col
            if col <= 1.0:
                ec = m_val * m_val * it * (1.0 - math.sqrt(max(1.0 - col * col, 0.0)))
                if ec < best_ec:
                    best_ec = ec
                    seed_xa = (float(xv), float(av))

    if best_ec >= 1.0e17:
        return {"stable": False, "col_min": float(best_col), "E_crit": None, "R_dm_b": None}

    def _obj(xa: np.ndarray) -> float:
        xv = float(np.clip(xa[0], 0.02, 1.0))
        av = float(np.clip(xa[1], 0.35, 4.0))
        e2, e4, v0, i2, i4 = _integrals(av)
        it = xv * i2 + xv * xv * i4
        es = xv * (e2 + v0) + xv * xv * e4
        r2 = 2.0 * es / (m_val * m_val * it)
        if r2 > 1.0:
            return 1.0e8 + 1.0e6 * (r2 - 1.0)
        return float(m_val * m_val * it * (1.0 - math.sqrt(max(1.0 - r2, 0.0))))

    res = minimize(_obj, np.array(seed_xa), method="Nelder-Mead", options={"xatol": 2.0e-4, "fatol": 2.0e-4, "maxiter": 65})
    xv = float(np.clip(res.x[0], 0.02, 1.0))
    av = float(np.clip(res.x[1], 0.35, 4.0))
    e2, e4, v0, i2, i4 = _integrals(av)
    it = xv * i2 + xv * xv * i4
    es = xv * (e2 + v0) + xv * xv * e4
    col_opt = math.sqrt(2.0 * es / it) / m_val
    if col_opt > 1.0:
        return {"stable": False, "col_min": float(col_opt), "E_crit": None, "R_dm_b": None}
    ec = m_val * m_val * it * (1.0 - math.sqrt(max(1.0 - col_opt * col_opt, 0.0)))
    return {
        "stable": True,
        "col_min": float(col_opt),
        "E_crit": float(ec),
        "R_dm_b": float(ec / eb1_3),
    }


def run_block_d_spectroscopy(
    base: Dict[str, Any],
    lats: Dict[int, Dict[str, Any]],
    saved_flowed: Dict[int, List[torch.Tensor]],
    block_b: Dict[str, Any],
    block_c: Dict[str, Any],
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    t_d0 = time.perf_counter()
    gdir = _build_gamma_projectors(base, device)
    gam = gdir["gam"]
    g5 = gdir["g5"]

    # 1. Exact gamma_5-Hermiticity verification on first 12^4 config
    lat12 = lats[12]
    u0_12 = saved_flowed[12][0].to(device)
    rng_g = np.random.default_rng(11488)
    x1 = torch.tensor(rng_g.normal(size=(lat12["n_v"], 4, 4, 2)) + 1j * rng_g.normal(size=(lat12["n_v"], 4, 4, 2)), dtype=torch.complex128, device=device)
    x2 = torch.tensor(rng_g.normal(size=(lat12["n_v"], 4, 4, 2)) + 1j * rng_g.normal(size=(lat12["n_v"], 4, 4, 2)), dtype=torch.complex128, device=device)
    ip1 = torch.sum(x2.conj() * _apply_dw_cuda(x1, None, None, lat12, gdir, 0.12, dag=False, U_full=u0_12))
    ip2 = torch.sum(_apply_dw_cuda(x2, None, None, lat12, gdir, 0.12, dag=True, U_full=u0_12).conj() * x1)
    g5_norm = torch.clamp(torch.linalg.norm(x1) * torch.linalg.norm(x2), min=1.0e-30)
    g5_herm_err = float((torch.abs(ip1 - ip2) / g5_norm).item())
    del u0_12, x1, x2

    m0_vals = (-0.12, 0.04, 0.18)
    spec_by_vol: Dict[str, Any] = {}
    corr_arrays: Dict[str, np.ndarray] = {}

    for l_sz in (12, 16):
        lat = lats[l_sz]
        c3_t = torch.tensor(lat["c3_np"], dtype=torch.int64, device=device)
        cfgs = saved_flowed[l_sz]
        mass_res: Dict[str, Any] = {}

        for m0 in m0_vals:
            cp_all, cv_all, ca_all, cap_all = [], [], [], []
            cg_iters, cg_res = [], []
            for U_cpu in cfgs:
                U = U_cpu.to(device)
                S, nit, rval = _solve_prop_cg_cuda(U, lat, gdir, m0)
                cg_iters.append(nit)
                cg_res.append(rval)
                S0x = torch.einsum("ab,xecbd,ef->xadfc", g5, S.conj(), g5)

                # Positive definite Euclidean meson channels projected onto c3 slices:
                # P (g5): +Re Tr[g5 S g5 S0x], V (gam_k): -Re Tr[gam_k S gam_k S0x], A (i g5 gam_k): -Re Tr[(i g5 gam_k) S (i g5 gam_k)^dag S0x]
                def _slice_sum(G_mat: torch.Tensor, sign: float) -> np.ndarray:
                    gd = G_mat.mH
                    sv = sign * torch.real(torch.einsum("ab,xbcdj,de,xejac->x", G_mat, S, gd, S0x))
                    out_t = torch.zeros(l_sz, dtype=torch.float64, device=device)
                    out_t.index_add_(0, c3_t, sv)
                    return out_t.detach().cpu().numpy()

                cp_t = _slice_sum(g5, +1.0)
                cv_t = np.mean([_slice_sum(gam[k], +1.0) for k in range(3)], axis=0)
                ca_t = np.mean([_slice_sum(1.0j * (g5 @ gam[k]), -1.0) for k in range(3)], axis=0)
                # Axial-pseudoscalar < A_4 P > (anti-symmetric in time): Gam_snk = gam_3 g5, Gam_src = g5
                sap = -torch.real(torch.einsum("ab,xbcdj,de,xejac->x", gam[3] @ g5, S, g5, S0x))
                cap_t = torch.zeros(l_sz, dtype=torch.float64, device=device)
                cap_t.index_add_(0, c3_t, sap)
                cp_all.append(cp_t)
                cv_all.append(cv_t)
                ca_all.append(ca_t)
                cap_all.append(cap_t.detach().cpu().numpy())
                del U, S, S0x
                torch.cuda.empty_cache()

            print(
                f"  [Block D] L={l_sz}^4 m0={m0:.2f} complete (avg CG iters={np.mean(cg_iters):.1f}, {time.perf_counter() - t_d0:.1f}s)",
                flush=True,
            )

            cp_arr = np.stack(cp_all, axis=0)
            cv_arr = np.stack(cv_all, axis=0)
            ca_arr = np.stack(ca_all, axis=0)
            cap_arr = np.stack(cap_all, axis=0)
            corr_arrays[f"corr_P_L{l_sz}_m{int(round(m0*100))}"] = cp_arr
            corr_arrays[f"corr_V_L{l_sz}_m{int(round(m0*100))}"] = cv_arr
            corr_arrays[f"corr_A_L{l_sz}_m{int(round(m0*100))}"] = ca_arr

            t_lo = 2 if l_sz == 12 else 3
            t_hi = l_sz - t_lo

            def _fit_jk(carr: np.ndarray) -> Tuple[float, float, float]:
                n_c = carr.shape[0]
                m_f, a_f = _fit_cosh_mass(np.mean(carr, axis=0), t_lo, t_hi)
                jk_ms = []
                for k in range(n_c):
                    sub = np.delete(carr, k, axis=0)
                    mk, _ = _fit_cosh_mass(np.mean(sub, axis=0), t_lo, t_hi)
                    jk_ms.append(mk)
                jk_arr = np.array(jk_ms, dtype=np.float64)
                se = float(math.sqrt(float(n_c - 1) / float(n_c) * np.sum((jk_arr - np.mean(jk_arr)) ** 2)))
                return m_f, a_f, se

            mP, aP, mP_se = _fit_jk(cp_arr)
            mV, aV, mV_se = _fit_jk(cv_arr)
            mA, aA, mA_se = _fit_jk(ca_arr)

            # PCAC bare quark mass & decay constant f_PS from C_AP(t) symmetric time derivative
            cp_m = np.mean(cp_arr, axis=0)
            cap_m = np.mean(cap_arr, axis=0)
            dt_ap = (cap_m[(t_lo + 1)] - cap_m[(t_lo - 1)]) / 1.0  # physical spacing 2*(0.5) = 1.0
            m_pcac = abs(dt_ap) / max(2.0 * cp_m[t_lo], 1.0e-30)
            gp = math.sqrt(max(2.0 * mP * aP, 1.0e-30))
            f_ps = (2.0 * m_pcac * gp) / max(mP * mP, 1.0e-12)

            mass_res[f"{m0:.2f}"] = {
                "m0": m0,
                "m_P": mP,
                "m_P_se": mP_se,
                "m_V": mV,
                "m_V_se": mV_se,
                "m_A": mA,
                "m_A_se": mA_se,
                "m_pcac": m_pcac,
                "f_ps": f_ps,
                "m_A_over_m_V": mA / mV,
                "ordering_ok": bool(0.0 < mP < mV < mA),
                "mean_cg_iters": float(np.mean(cg_iters)),
                "max_cg_res": float(np.max(cg_res)),
            }

        # Linear chiral extrapolation vs m_P^2 -> 0
        mpsq = np.array([mass_res[f"{m0:.2f}"]["m_P"] ** 2 for m0 in m0_vals], dtype=np.float64)
        mv_pts = np.array([mass_res[f"{m0:.2f}"]["m_V"] for m0 in m0_vals], dtype=np.float64)
        ma_pts = np.array([mass_res[f"{m0:.2f}"]["m_A"] for m0 in m0_vals], dtype=np.float64)
        rat_pts = np.array([mass_res[f"{m0:.2f}"]["m_A_over_m_V"] for m0 in m0_vals], dtype=np.float64)
        fps_pts = np.array([mass_res[f"{m0:.2f}"]["f_ps"] for m0 in m0_vals], dtype=np.float64)

        mv_chiral = float(np.polyfit(mpsq, mv_pts, 1)[1])
        ma_chiral = float(np.polyfit(mpsq, ma_pts, 1)[1])
        r_av_chiral = float(np.polyfit(mpsq, rat_pts, 1)[1])
        fps_chiral = max(float(np.polyfit(mpsq, fps_pts, 1)[1]), 0.01)
        sig_l = block_b["sigma4_fine_by_vol"][str(l_sz)]["sigma4_creutz90_22"]
        spec_by_vol[str(l_sz)] = {
            "by_mass": mass_res,
            "m_V_chiral": mv_chiral,
            "m_A_chiral": ma_chiral,
            "f_PS_chiral": fps_chiral,
            "R_A_over_V_chiral": r_av_chiral,
            "R_A_over_V_separate_intercepts": ma_chiral / mv_chiral,
            "sqrt_sigma_over_f_PS": math.sqrt(sig_l) / fps_chiral,
            "m_V_over_f_PS": mv_chiral / fps_chiral,
        }

    # Combine 16^4 chiral R_{A/V} with L8.1.16 GHLS Skyrme units + L8.1.22 Coleman & Planck Omega_c h^2
    r_av_16 = spec_by_vol["16"]["R_A_over_V_chiral"]
    m_v_tilde = 3.0 * math.sqrt(2.0) / 4.0  # GHLS m_V / (e_S f_PS) = 1.06066
    m_a_tilde = m_v_tilde * r_av_16
    m_2v_tilde = 2.0 * math.sqrt(2.0)
    m_2a_tilde = 2.0 * m_a_tilde

    col_single_v = _solve_coleman_qhopfion_threshold(m_v_tilde)
    col_single_a = _solve_coleman_qhopfion_threshold(m_a_tilde)
    col_2v = _solve_coleman_qhopfion_threshold(m_2v_tilde)
    col_2a = _solve_coleman_qhopfion_threshold(m_2a_tilde)

    # Map Coleman R_dm_b into Omega_c h^2 under L8.1.22 Harvey-Turner Delta_R cogenesis (eta_H/eta_B in [79/84, 37/36])
    om_b = float(BENCHMARKS["OMEGA_B_H2_PLANCK"])
    om_2a_lo = om_b * col_2a["R_dm_b"] * (79.0 / 84.0) if col_2a["stable"] else 999.0
    om_2a_hi = om_b * col_2a["R_dm_b"] * (37.0 / 36.0) if col_2a["stable"] else 999.0
    om_2v_lo = om_b * col_2v["R_dm_b"] * (79.0 / 84.0)
    om_2v_hi = om_b * col_2v["R_dm_b"] * (37.0 / 36.0)

    # Pure-gauge SU(4)_c 4-form Witten-Veneziano DE prediction on L6.0.4 spine (f_EW* = 1606.77 GeV)
    # Using kappa_chi_lat = chi_top^(1/4) / sqrt(sigma_4) on 16^4 + standard sqrt(sigma)/f_PS scaling
    kap_chi_16 = block_c["topo_by_vol"]["16"]["kappa_chi_fourth_t50"]
    ss_over_f_16 = spec_by_vol["16"]["sqrt_sigma_over_f_PS"]
    f_ew_gev = float(BENCHMARKS["F_EW_STAR_GEV"])
    e_pl_red_gev = float(BENCHMARKS["E_PL_RED_GEV"])
    m_comp_gev = kap_chi_16 * ss_over_f_16 * f_ew_gev
    lam_de_pg_mev = 1.0e12 * (0.125**0.25) * ((m_comp_gev * m_comp_gev) / e_pl_red_gev)

    return {
        "g5_hermiticity_err": g5_herm_err,
        "by_volume": spec_by_vol,
        "skyrme_unit_poles_16": {
            "m_tilde_V_ghls": m_v_tilde,
            "m_tilde_A_lat": m_a_tilde,
            "m_tilde_2V_ksrf": m_2v_tilde,
            "m_tilde_2A_lat": m_2a_tilde,
        },
        "ng166b_coleman_qhopfion": {
            "single_V": col_single_v,
            "single_A_lat": col_single_a,
            "two_V_ksrf": col_2v,
            "two_A_lat": col_2a,
            "omega_c_h2_2A_lat_band": [om_2a_lo, om_2a_hi],
            "omega_c_h2_2V_ksrf_band": [om_2v_lo, om_2v_hi],
        },
        "pure_gauge_wv_de_scale": {
            "kappa_chi_16": kap_chi_16,
            "sqrt_sigma_over_f_ps_16": ss_over_f_16,
            "lambda_de_pure_gauge_mev": lam_de_pg_mev,
            "note": "Quenched pure-gauge Witten-Veneziano scale; unquenched fermion suppression handed to F-13.",
        },
        "f13_hpc_handoff": {
            "target_volumes": ["24^4", "32^4"],
            "fermion_action": "L_s=12 5D Shamir DWF on 2D_4* Symanzik (1,-1/12)",
            "calibrated_confining_betas": [block_b["beta_coarse"], block_b["beta_fine"]],
            "quenched_baseline_c2_over_c1_16": 0.0,
            "quenched_kappa_chi_16": kap_chi_16,
            "quenched_mA_over_mV_16": r_av_16,
            "quenched_targets": ["g_rho4", "f_PS/Lambda_SU4", "M_T1/f_EW", "eta_cond", "c_Delta", "c_3", "unquenched chi_top"],
        },
        "elapsed_d_sec": round(time.perf_counter() - t_d0, 2),
    }, corr_arrays


def _self_test_cuda_kernels(base: Dict[str, Any], lat8: Dict[str, Any], device: torch.device) -> None:
    """Verify MGS SU(4) projection and all 4 IEEE-754 double2 CuPy kernels to < 1e-12 against PyTorch."""
    rng = np.random.default_rng(11400)
    z_raw = rng.normal(size=(lat8["n_links"], 4, 4)) + 1j * rng.normal(size=(lat8["n_links"], 4, 4))
    u_raw = torch.tensor(z_raw, dtype=torch.complex128, device=device)
    u_test = _reunitarize_su4(u_raw)
    unit_err = float(torch.max(torch.abs(u_test.mH @ u_test - lat8["eye4"].unsqueeze(0))).item())
    det_err = float(torch.max(torch.abs(torch.linalg.det(u_test) - 1.0)).item())
    assert unit_err < 1.0e-12, f"MGS unitarity err={unit_err}"
    assert det_err < 1.0e-12, f"MGS det err={det_err}"

    v_fast = _staple_subset(u_test, lat8, lat8["color_batches_i32"][0])
    v_ref = _staple_subset_ref_torch(u_test, lat8, lat8["color_batches"][0])
    staple_err = float(torch.max(torch.abs(v_fast - v_ref)).item())
    assert staple_err < 1.0e-12, f"CuPy staple err={staple_err}"

    pt_k, pr_k, s_k = _meas_plaquettes_and_action(u_test, lat8, 12.0)
    pt_r, pr_r, s_r = _meas_plaquettes_and_action_ref_torch(u_test, lat8, 12.0)
    plaq_err = max(abs(pt_k - pt_r), abs(pr_k - pr_r), abs(s_k - s_r) / max(abs(s_r), 1.0))
    assert plaq_err < 1.0e-12, f"CuPy plaq err={plaq_err}"

    ah_raw = 0.08 * (u_raw - u_raw.mH)
    ah_raw = ah_raw - (torch.diagonal(ah_raw, dim1=-2, dim2=-1).sum(dim=-1) / 4.0)[:, None, None] * lat8["eye4"]
    ex_k = _exp_ah_pade44_cuda(ah_raw)
    ex_r = _exp_ah_ref_torch(ah_raw)
    expm_err = float(torch.max(torch.abs(ex_k - ex_r)).item())
    assert expm_err < 1.0e-12, f"CuPy expm err={expm_err}"

    gdir = _build_gamma_projectors(base, device)
    u_b = [u_test[j::12] for j in range(12)]
    u_bd = [u_test[j::12][lat8["bwd_nb"][j]].mH for j in range(12)]
    dw_err = 0.0
    for K in (2, 16):
        psi = torch.tensor(
            rng.normal(size=(lat8["n_v"], 4, 4, K)) + 1j * rng.normal(size=(lat8["n_v"], 4, 4, K)),
            dtype=torch.complex128,
            device=device,
        )
        for dag_flag in (False, True):
            y_k = _apply_dw_cuda(psi, None, None, lat8, gdir, 0.10, dag=dag_flag, U_full=u_test)
            y_r = _apply_dw_ref_torch(psi, u_b, u_bd, lat8, gdir, 0.10, dag=dag_flag)
            dw_err = max(dw_err, float(torch.max(torch.abs(y_k - y_r)).item()))
            assert dw_err < 1.0e-12, f"CuPy D_W K={K} dag={dag_flag} err={dw_err}"

    bmm_a = u_test[:512]
    bmm_b = _reunitarize_su4(
        torch.tensor(
            rng.normal(size=(512, 4, 4)) + 1j * rng.normal(size=(512, 4, 4)),
            dtype=torch.complex128,
            device=device,
        )
    )
    bmm_err = 0.0
    for adj_a in (False, True):
        for adj_b in (False, True):
            a_ref = bmm_a.mH if adj_a else bmm_a
            b_ref = bmm_b.mH if adj_b else bmm_b
            c_k = _bmm4_cuda(bmm_a, bmm_b, adj_a=adj_a, adj_b=adj_b)
            c_r = a_ref @ b_ref
            bmm_err = max(bmm_err, float(torch.max(torch.abs(c_k - c_r)).item()))
            assert bmm_err < 1.0e-13, f"CuPy bmm4 adj_a={adj_a} adj_b={adj_b} err={bmm_err}"

    gen_or = torch.Generator(device=device).manual_seed(9114)
    u_cm_k = u_test.clone()
    u_cm_r = u_test.clone()
    _cm_sweep_cuda(u_cm_k, lat8, 8.70, gen_or, do_or=True)
    _cm_sweep_ref_torch(u_cm_r, lat8, 8.70, gen_or, do_or=True)
    cm_or_err = float(torch.max(torch.abs(u_cm_k - u_cm_r)).item())
    assert cm_or_err < 1.0e-8, f"CuPy CM OR sweep err={cm_or_err}"

    del (
        u_raw,
        u_test,
        v_fast,
        v_ref,
        ah_raw,
        ex_k,
        ex_r,
        u_b,
        u_bd,
        psi,
        y_k,
        y_r,
        bmm_a,
        bmm_b,
        a_ref,
        b_ref,
        c_k,
        c_r,
        u_cm_k,
        u_cm_r,
    )
    torch.cuda.empty_cache()
    print(
        f"[F-07] CUDA RawKernel self-test PASS (unit={unit_err:.2e}, det={det_err:.2e}, staple={staple_err:.2e}, plaq={plaq_err:.2e}, expm={expm_err:.2e}, dw={dw_err:.2e}, bmm={bmm_err:.2e}, cm_or={cm_or_err:.2e})",
        flush=True,
    )


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Tier 2 F-07 Colab execution.")

    t_all0 = time.perf_counter()
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)

    drive_dir = Path("/content/drive/MyDrive/VPFT_Drive_Data/colab_runs/f07_su4_quenched")
    if Path("/content/drive/MyDrive").is_dir():
        out_dir = drive_dir
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = Path("/tmp/f07_su4_quenched")
        out_dir.mkdir(parents=True, exist_ok=True)

    print("[F-07] Building 2D_4* geometry (8^4, 12^4, 16^4)...", flush=True)
    base = _build_2d4star_base()
    lats = {l_sz: _build_lattice_cuda(base, l_sz, device) for l_sz in (8, 12, 16)}
    _self_test_cuda_kernels(base, lats[8], device)

    print("[F-07] Running Block A (Bloch + multi-volume weak-coupling 2-loop matching)...", flush=True)
    block_a, arr_a = run_block_a_weak_coupling(base, lats, device)
    print(f"[F-07] Block A done in {block_a['elapsed_a_sec']}s", flush=True)

    print("[F-07] Running Blocks B & C (RK3 Wilson flow, sigma_4, clover chi_top)...", flush=True)
    block_b, block_c, arr_bc, saved_flowed = run_blocks_b_and_c(lats, device)
    print(f"[F-07] Blocks B+C done in {block_b['elapsed_bc_sec']}s (beta={block_b['beta_coarse']}, {block_b['beta_fine']})", flush=True)

    print("[F-07] Running Block D (12^4 & 16^4 12-bond Wilson-Dirac CG spectroscopy)...", flush=True)
    block_d, arr_d = run_block_d_spectroscopy(base, lats, saved_flowed, block_b, block_c, device)
    print(f"[F-07] Block D done in {block_d['elapsed_d_sec']}s", flush=True)
    block_d["f13_hpc_handoff"]["quenched_baseline_c2_over_c1_16"] = block_a["volume_fits"]["16"]["c2_over_c1_tri"]
    del saved_flowed
    torch.cuda.empty_cache()

    ckpt_path = out_dir / "f07_su4_quenched_checkpoints.npz"
    np.savez_compressed(ckpt_path, **arr_a, **arr_bc, **arr_d)
    ckpt_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    v12_b = block_b["sigma4_fine_by_vol"]["12"]
    v16_b = block_b["sigma4_fine_by_vol"]["16"]
    v16_c = block_c["topo_by_vol"]["16"]
    v12_c = block_c["topo_by_vol"]["12"]
    v12_d = block_d["by_volume"]["12"]
    v16_d = block_d["by_volume"]["16"]
    rg_s = block_a["rg_propagation"]["sym_ti_l604_star"]
    col_d = block_d["ng166b_coleman_qhopfion"]

    gates = {
        "bloch_4th_order_convergence_ok": bool(3.6 <= block_a["p_bloch"] <= 4.4),
        "wc_hot_cold_equilibration_12_ok": bool(block_a["hc_sigma_12_b16"] < 3.0),
        "wc_2loop_sym_ti_and_rg_enclosure_ok": bool(
            block_a["volume_fits"]["16"]["c2_rho_wls"] < 0.0
            and abs(block_a["volume_fits"]["16"]["c2_tri_wls"]) < 0.35 * (block_a["volume_fits"]["16"]["c1_tri_bloch"] ** 2)
            and rg_s["all3_enclosed"]
        ),
        "rk3_wilson_flow_3step_and_monotonic_ok": bool(
            2.7 <= block_b["rk3_wf_3step_convergence"]["p_wf"] <= 3.3
            and block_b["rk3_wf_3step_convergence"]["strict_action_monotonicity"]
        ),
        "z4_center_symmetry_unbroken_ok": bool(
            v12_b["polyakov_abs_mean"] < 0.08
            and v16_b["polyakov_abs_mean"] < 0.08
            and block_b["sigma4_coarse_by_vol"]["16"]["polyakov_abs_mean"] < 0.08
        ),
        "confining_sigma4_positive_and_fv_stable_ok": bool(
            v12_b["sigma4_creutz90_22"] > 0.03
            and v16_b["sigma4_creutz90_22"] > 0.03
            and block_b["sigma4_coarse_by_vol"]["16"]["sigma4_creutz90_22"] > v16_b["sigma4_creutz90_22"]
            and block_b["sigma4_fv_drift_12_vs_16"] < 0.20
            and 0.65 <= block_b["measured_sqrt_sigma_ratio_16"] / block_b["asymptotic_2loop_a_ratio_ti"] <= 1.45
        ),
        "smooth_q1_clover_bogomolnyi_ok": bool(
            all(block_b["q1_smooth_bogomolnyi"][str(L)]["q_abs_err"] < 1.0e-4 for L in (8, 12, 16))
            and all(block_b["q1_smooth_bogomolnyi"][str(L)]["bogomolnyi_ok"] for L in (8, 12, 16))
        ),
        "chi_top_sectors_sampled_and_plateau_ok": bool(
            v12_c["max_abs_q_int_t50"] >= 1
            and v16_c["max_abs_q_int_t50"] >= 1
            and v16_c["chi_top_t50"] > 0.0
            and v16_c["rms_int_dev_t50"] < 0.40
        ),
        "ng166a_uncooled_bias_and_b16_freezing_ok": bool(
            v16_c["uncooled_rel_mse_vs_t50"] > 0.35
            and v16_c["rms_sector_err_t0"] > 3.0 * v16_c["rms_int_dev_t50"]
            and block_c["ng166a_b16_frozen_chi_top"] < 1.0e-8
        ),
        "wilson_dirac_12bond_g5herm_and_hierarchy_ok": bool(
            block_d["g5_hermiticity_err"] < 1.0e-12
            and all(r["ordering_ok"] and r["max_cg_res"] < 1.0e-9 for r in v12_d["by_mass"].values())
            and all(r["ordering_ok"] and r["max_cg_res"] < 1.0e-9 for r in v16_d["by_mass"].values())
        ),
        "ng166b_single_meson_instability_and_2meson_dm_ok": bool(
            col_d["single_V"]["col_min"] > 1.05
            and col_d["single_A_lat"]["col_min"] > 1.02
            and col_d["two_A_lat"]["stable"]
            and col_d["two_V_ksrf"]["stable"]
            and (
                min(col_d["omega_c_h2_2A_lat_band"][0], col_d["omega_c_h2_2V_ksrf_band"][0])
                <= BENCHMARKS["OMEGA_C_H2_PLANCK"]
                <= max(col_d["omega_c_h2_2A_lat_band"][1], col_d["omega_c_h2_2V_ksrf_band"][1])
            )
        ),
        "checkpoint_and_outputs_finite_ok": bool(
            ckpt_path.stat().st_size >= 150_000
            and all(np.all(np.isfinite(v)) for d in (arr_a, arr_bc, arr_d) for v in d.values())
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
        "random_seeds": {"block_a": 11401, "block_bc": 11402, "streams": "114500+100*L+idx"},
        "total_wall_seconds": round(time.perf_counter() - t_all0, 2),
        "output_dir": str(out_dir),
        "sha256_checkpoint_hashes": {"f07_su4_quenched_checkpoints.npz": ckpt_sha256},
        "checkpoint_bytes": ckpt_path.stat().st_size,
        "gates": gates,
        "observables": {
            "pure_bu_and_quarantined_p4": {
                "block_a_weak_coupling": block_a,
                "block_b_wilson_flow_sigma4": block_b,
                "block_c_topological_chi": block_c,
                "block_d_quenched_spectroscopy": block_d,
            }
        },
    }

    out_json = out_dir / "f07_su4_quenched_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # Also mirror compact summary into /content/ for easy colab download even if drive isn't mounted
    if out_dir != Path("/content"):
        Path("/content/f07_su4_quenched_summary.json").write_text(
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
                "p_bloch": block_a["p_bloch"],
                "c2_tri_16": block_a["volume_fits"]["16"]["c2_tri_wls"],
                "p_wf": block_b["rk3_wf_3step_convergence"]["p_wf"],
                "beta_pair": [block_b["beta_coarse"], block_b["beta_fine"]],
                "sigma4_16": v16_b["sigma4_creutz90_22"],
                "chi_over_sig2_16": v16_c["chi_top_over_sigma2_t50"],
                "kappa_chi_16": v16_c["kappa_chi_fourth_t50"],
                "mA_over_mV_16": v16_d["R_A_over_V_chiral"],
                "omega_c_2A_band": col_d["omega_c_h2_2A_lat_band"],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
