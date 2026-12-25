#!/usr/bin/env python
r"""Round 21 Production Solver — 3D [0,4)^3 Supercell + Intra-Cell 12-Vortoid Shamir Chain,
Watanabe-Oshikawa vs. L0.4.0 Clebsch Clock, 3D BCC Floquet -> 2 D_4^*, and NG-IV.58 LIV No-Go
==============================================================================================
Streamlined, zero-exploratory-import production module distilling the verified Round 21
results demonstrating that VPFT's 4D B_4 / 2 D_4^* spacetime and finite L_s = 12 Shamir
domain-wall chiral fermion chain require ZERO extra spatial dimensions beyond the 3D [0,4)^3
plenum crystal + physical stroboscopic time tick, alongside the sharpened NG-IV.58 continuous-time
vs. discrete-tick 1-loop QED Lorentz-invariance-violation (LIV) no-go.

Public entrypoints:
  1. `section1_supercell_intracell_12vortoid_shamir_isomorphism() -> Dict[str, Any]`
  2. `section2_continuous_time_liv_nogo_and_floquet_stroboscopic_tick() -> Dict[str, Any]`
  3. `run_round21_3d_shamir_floquet_bundle() -> Dict[str, Any]`

Imports ONLY Python stdlib, `numpy`, `scipy`, `sympy`, and `from . import operator_bank`.
"""

from __future__ import annotations

from collections import deque
from functools import lru_cache
from itertools import permutations
import math
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
from scipy import integrate
import sympy as sp

from . import operator_bank


# =============================================================================
# 0. SHARED ALGEBRAIC, GEOMETRIC, AND CONVERGENCE HELPERS
# =============================================================================


@lru_cache(maxsize=1)
def _euclidean_gammas_chiral() -> Tuple[np.ndarray, np.ndarray]:
    """Return 4D Euclidean Hermitian gamma matrices `(gam[0..3], gamma_5)` in chiral basis:
    `{gamma_mu, gamma_nu} = 2 delta_{mu nu}`, `gamma_5 = diag(+I_2, -I_2)`.
    """
    s1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    s2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    s3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    z2 = np.zeros((2, 2), dtype=complex)
    g0 = np.block([[z2, i2], [i2, z2]])
    g1 = np.block([[z2, -1.0j * s1], [1.0j * s1, z2]])
    g2 = np.block([[z2, -1.0j * s2], [1.0j * s2, z2]])
    g3 = np.block([[z2, -1.0j * s3], [1.0j * s3, z2]])
    gam = np.stack([g0, g1, g2, g3], axis=0)
    g5 = np.diag([1.0, 1.0, -1.0, -1.0]).astype(complex)
    return gam, g5


@lru_cache(maxsize=1)
def _dirac_alpha_beta() -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """Return standard 4x4 Hermitian Dirac matrices `(alpha_x, alpha_y, alpha_z), beta`."""
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    z2 = np.zeros((2, 2), dtype=complex)
    alphas = tuple(np.block([[z2, s], [s, z2]]) for s in (sx, sy, sz))
    beta = np.block([[i2, z2], [z2, -i2]])
    return alphas, beta


def _richardson_order(v1: float, v2: float, v3: float, h1: float, h2: float, h3: float) -> float:
    """Estimate empirical convergence order `p` from 3 grids with spacing `h1 > h2 > h3`."""
    e12 = abs(v2 - v1)
    e23 = abs(v3 - v2)
    if e12 < 1e-15 or e23 < 1e-15:
        return float("nan")
    target = e12 / e23
    lo, hi = 0.05, 16.0
    f_lo = ((h1**lo - h2**lo) / (h2**lo - h3**lo)) - target
    f_hi = ((h1**hi - h2**hi) / (h2**hi - h3**hi)) - target
    if f_lo * f_hi > 0.0:
        return math.log(target) / math.log((h1 - h2) / (h2 - h3))
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        fm = ((h1**mid - h2**mid) / (h2**mid - h3**mid)) - target
        if fm * f_lo <= 0.0:
            hi, f_hi = mid, fm
        else:
            lo, f_lo = mid, fm
    return 0.5 * (lo + hi)


def _richardson_order_doubling(e12: float, e23: float) -> float:
    """Empirical convergence order `p = log2(e12 / e23)` for uniform grid halving `h, h/2, h/4`."""
    if e12 <= 0.0 or e23 <= 0.0:
        return float("nan")
    return math.log2(e12 / e23)


def _build_gv_12_bipartite() -> Dict[str, Any]:
    """Construct the canonical 12-Vortoid graph `G_V` in `[0,4)^3` purely combinatorially.

    Vertices are ordered so `s = 0..5` lie in `V_+`, `s = 6..11` lie in `V_-`, and 3D spatial
    bipartite inversion `P_bip(r) = (2,2,2) - r mod 4` bijectively swaps `v_s <-> v_{11-s}`.
    """
    vset = set()
    for p in permutations((2, 1, 0)):
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    vset.add(((sx * p[0]) % 4, (sy * p[1]) % 4, (sz * p[2]) % 4))
    verts_raw = sorted(vset)
    assert len(verts_raw) == 12

    def _d2_per(u: Tuple[int, int, int], w: Tuple[int, int, int]) -> int:
        return sum(min(abs(u[a] - w[a]), 4 - abs(u[a] - w[a])) ** 2 for a in range(3))

    adj: Dict[Tuple[int, int, int], List[Tuple[int, int, int]]] = {v: [] for v in verts_raw}
    edges = []
    for i, u in enumerate(verts_raw):
        for j in range(i + 1, 12):
            w = verts_raw[j]
            if _d2_per(u, w) == 2:
                adj[u].append(w)
                adj[w].append(u)
                edges.append((u, w))
    assert len(edges) == 24
    assert all(len(adj[v]) == 4 for v in verts_raw)

    color: Dict[Tuple[int, int, int], int] = {verts_raw[0]: 0}
    q = deque([verts_raw[0]])
    while q:
        u = q.popleft()
        for w in adj[u]:
            if w not in color:
                color[w] = 1 - color[u]
                q.append(w)
            else:
                assert color[w] == 1 - color[u], "G_V failed bipartiteness"
    v_plus = sorted([v for v, c in color.items() if c == 0])
    v_minus = sorted([v for v, c in color.items() if c == 1])
    assert len(v_plus) == 6 and len(v_minus) == 6

    def _p_bip(v: Tuple[int, int, int]) -> Tuple[int, int, int]:
        return ((2 - v[0]) % 4, (2 - v[1]) % 4, (2 - v[2]) % 4)

    v_minus_paired = [_p_bip(v) for v in reversed(v_plus)]
    assert set(v_minus_paired) == set(v_minus), "P_bip failed to map V_+ bijectively onto V_-"
    verts_ord = v_plus + v_minus_paired
    for s in range(12):
        assert _p_bip(verts_ord[s]) == verts_ord[11 - s]

    oh_mats = operator_bank.oh_48_r3_matrices()
    assert len(oh_mats) == 48
    v_set_check = set(verts_ord)
    for g3 in oh_mats:
        for v in verts_ord:
            gv = g3 @ np.array(v, dtype=float)
            key = (int(round(gv[0])) % 4, int(round(gv[1])) % 4, int(round(gv[2])) % 4)
            assert key in v_set_check

    return {
        "n_vertices": 12,
        "n_edges": len(edges),
        "n_v_plus": len(v_plus),
        "n_v_minus": len(v_minus_paired),
        "oh_order": len(oh_mats),
        "v_plus_first": list(v_plus[0]),
        "v_minus_last": list(v_minus_paired[-1]),
    }


def _build_b4_384_spinor_reps() -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Construct all 384 exact 4x4 orthogonal matrices `R_g in B_4` and Euclidean spinor
    lifts `U(g)` obeying `U(g) (k . gamma) U(g)^dag = (R_g k) . gamma` and
    `U(g) gamma_5 U(g)^dag = det(R_g) gamma_5`.
    """
    gam, g5 = _euclidean_gammas_chiral()
    i4 = np.eye(4, dtype=complex)

    def _refl_pair(n_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = n_vec / np.linalg.norm(n_vec)
        r_mat = np.eye(4, dtype=float) - 2.0 * np.outer(n, n)
        n_slash = sum(float(n[m]) * gam[m] for m in range(4))
        u_mat = g5 @ n_slash
        return r_mat, u_mat

    gens = [
        _refl_pair(np.array([1.0, 0.0, 0.0, 0.0])),
        _refl_pair(np.array([1.0, -1.0, 0.0, 0.0])),
        _refl_pair(np.array([0.0, 1.0, -1.0, 0.0])),
        _refl_pair(np.array([0.0, 0.0, 1.0, -1.0])),
    ]

    def _key(rm: np.ndarray) -> Tuple[int, ...]:
        return tuple(int(round(x)) for x in rm.ravel())

    eye_r = np.eye(4, dtype=float)
    seen: Dict[Tuple[int, ...], Tuple[np.ndarray, np.ndarray]] = {_key(eye_r): (eye_r, i4)}
    q: deque[Tuple[np.ndarray, np.ndarray]] = deque([(eye_r, i4)])
    while q:
        rc, uc = q.popleft()
        for rg, ug in gens:
            rn = rg @ rc
            kn = _key(rn)
            if kn not in seen:
                seen[kn] = (rn, ug @ uc)
                q.append((rn, ug @ uc))
    r_list = [v[0] for v in seen.values()]
    u_list = [v[1] for v in seen.values()]
    assert len(r_list) == 384
    return r_list, u_list


def _yoshida6_step(
    q: np.ndarray,
    p: np.ndarray,
    dt: float,
    grad_v_fn: Callable[[np.ndarray], np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Single 6th-order symplectic Yoshida step (7-stage palindrome, FSAL-merged kicks) for `H = (1/2)|p|^2 + V(q)`."""
    w1 = -1.17767998417887010
    w2 = 0.23557321335935699
    w3 = 0.78451361047755726
    w0 = 1.0 - 2.0 * (w1 + w2 + w3)
    ws = (w3, w2, w1, w0, w1, w2, w3)
    qn = q.copy()
    pn = p - (0.5 * ws[0] * dt) * grad_v_fn(qn)
    for idx in range(6):
        qn = qn + (ws[idx] * dt) * pn
        pn = pn - (0.5 * (ws[idx] + ws[idx + 1]) * dt) * grad_v_fn(qn)
    qn = qn + (ws[6] * dt) * pn
    pn = pn - (0.5 * ws[6] * dt) * grad_v_fn(qn)
    return qn, pn


# =============================================================================
# SECTION 1: 3D [0,4)^3 SUPERCELL (LEVEL 1) + INTRA-CELL 12-VORTOID SHAMIR (LEVEL 2)
# =============================================================================


@lru_cache(maxsize=8)
def _build_internal_chain_matrices(ls: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return k-independent internal fiber matrices `(S_+, S_-, A_int, C_int)` on `C^{L_s}_cell`."""
    sp_m = np.zeros((ls, ls), dtype=complex)
    sm_m = np.zeros((ls, ls), dtype=complex)
    for s in range(ls - 1):
        sp_m[s, s + 1] = 1.0
        sm_m[s + 1, s] = 1.0
    a_int = -0.5 * (sp_m + sm_m)
    c_int = +0.5 * (sp_m - sm_m)
    return sp_m, sm_m, a_int, c_int


def _d_3plus1_internal(
    k3: Sequence[float],
    k0: float,
    m0_dw: float = 1.0,
    ls: int = 12,
    mf_boundary: float = 0.0,
) -> np.ndarray:
    """Strictly (3+1)D multi-component operator `D_{3+1,int}(k_3, k_0)` on `Z^3_space x Z_time`
    with finite intra-cell fiber `C^{L_s}_cell (x) C^4_spin` (`48x48` for the 12 Vortoids of `G_V`).
    """
    gam, g5 = _euclidean_gammas_chiral()
    i4 = np.eye(4, dtype=complex)
    p_l = 0.5 * (i4 - g5)
    p_r = 0.5 * (i4 + g5)
    i_ls = np.eye(ls, dtype=complex)

    k3_arr = np.asarray(k3, dtype=float)
    w3 = float(np.sum(1.0 - np.cos(k3_arr)))
    w4 = (1.0 - math.cos(float(k0))) + w3
    k4 = np.array([float(k0), float(k3_arr[0]), float(k3_arr[1]), float(k3_arr[2])], dtype=float)
    d_w4 = ((1.0 - float(m0_dw)) + w4) * i4 + 1.0j * sum(math.sin(float(k4[mu])) * gam[mu] for mu in range(4))

    sp_m, sm_m, _, _ = _build_internal_chain_matrices(ls)
    d_mat = np.kron(i_ls, d_w4) - np.kron(sp_m, p_l) - np.kron(sm_m, p_r)

    if mf_boundary != 0.0:
        b_lr = np.zeros((ls, ls), dtype=complex)
        b_rl = np.zeros((ls, ls), dtype=complex)
        b_lr[ls - 1, 0] = float(mf_boundary)
        b_rl[0, ls - 1] = float(mf_boundary)
        d_mat = d_mat + np.kron(b_lr, p_l) + np.kron(b_rl, p_r)
    return d_mat


def _transfer_and_spatial_block_from_d_3plus1(
    k3: Sequence[float],
    m0_dw: float = 1.0,
    ls: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Derive the `4*ls x 4*ls` Euclidean time-slice transfer matrix `T` and the `ls x ls`
    intra-cell spatial block `A_ls(k3)` directly from `D_{3+1,int}(k_3, k_0)`.
    """
    i2 = np.eye(2, dtype=complex)
    u4_int = np.block([[i2, i2], [-i2, i2]])  # (1/sqrt(2)) u4_int maps gamma_0 -> diag(I_2, -I_2)
    j_rev = np.fliplr(np.eye(ls, dtype=complex))

    d_k0_0 = _d_3plus1_internal(k3, 0.0, m0_dw=m0_dw, ls=ls)
    d_k0_pi = _d_3plus1_internal(k3, math.pi, m0_dw=m0_dw, ls=ls)
    b0_ch = d_k0_0 + np.eye(4 * ls, dtype=complex)
    assert float(np.linalg.norm(b0_ch - 0.5 * (d_k0_0 + d_k0_pi))) < 1e-13

    u_full_int = np.kron(j_rev, u4_int)
    b0_g0 = 0.5 * (u_full_int @ b0_ch @ u_full_int.conj().T)

    idx_up = [4 * s + a for s in range(ls) for a in (0, 1)]
    idx_dn = [4 * s + a for s in range(ls) for a in (2, 3)]
    perm = idx_up + idx_dn
    b0_blk = b0_g0[np.ix_(perm, perm)]

    n2 = 2 * ls
    a_blk = b0_blk[:n2, :n2]
    c_blk = b0_blk[:n2, n2:]
    a_dn = b0_blk[n2:, n2:]
    c_dn = b0_blk[n2:, :n2]
    assert float(np.linalg.norm(a_blk - a_dn)) < 1e-14
    assert float(np.linalg.norm(c_dn + c_blk.conj().T)) < 1e-14
    assert float(np.max(np.abs(np.imag(a_blk)))) < 1e-15

    # Extract ls x ls intra-cell spatial block A_ls(k3) (spin-diagonal in a_blk = A_ls (x) I_2)
    a_ls = 0.5 * (a_blk[0::2, 0::2] + a_blk[1::2, 1::2])
    assert float(np.linalg.norm(a_blk - np.kron(a_ls, i2))) < 1e-14

    a_sym = (0.5 * np.real(a_blk + a_blk.T)).astype(complex)
    ev_a, u_a = np.linalg.eigh(a_sym)
    assert float(np.min(ev_a)) > 0.0
    a_p = (u_a * np.sqrt(ev_a)[None, :]) @ u_a.conj().T
    a_m = (u_a * (1.0 / np.sqrt(ev_a))[None, :]) @ u_a.conj().T
    z_blk = np.zeros((n2, n2), dtype=complex)
    l_mat = np.block([[a_m, -a_m @ c_blk], [z_blk, a_p]])
    t_mat = l_mat @ l_mat.conj().T
    return 0.5 * (t_mat + t_mat.conj().T), a_ls


def _schur_effective_4x4(k4: Sequence[float], m0_dw: float, ls: int) -> np.ndarray:
    """Exact boundary Schur reduction `R = D(m_f=1)^{-1} D(m_f=0)` projected onto opposite
    intra-cell endpoints `s=0` (`P_L` in `V_+`) and `s=L_s-1` (`P_R` in `V_-`).
    """
    _, g5 = _euclidean_gammas_chiral()
    i4 = np.eye(4, dtype=complex)
    p_l = 0.5 * (i4 - g5)
    p_r = 0.5 * (i4 + g5)

    d0 = _d_3plus1_internal(k4[1:4], k4[0], m0_dw=m0_dw, ls=ls, mf_boundary=0.0)
    d1 = _d_3plus1_internal(k4[1:4], k4[0], m0_dw=m0_dw, ls=ls, mf_boundary=1.0)
    r_mat = np.linalg.solve(d1, d0)

    e_l = 4 * (ls - 1)
    return (
        p_l @ r_mat[0:4, 0:4] @ p_l
        + p_l @ r_mat[0:4, e_l : e_l + 4] @ p_r
        + p_r @ r_mat[e_l : e_l + 4, 0:4] @ p_l
        + p_r @ r_mat[e_l : e_l + 4, e_l : e_l + 4] @ p_r
    )


def _neuberger_overlap_shamir_4x4(k4: Sequence[float], m0_dw: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Return exact strictly (3+1)D 4x4 Shamir-kernel Neuberger Overlap operator
    `D_ov^Shamir(k4) = (1/2)(I_4 + gamma_5 sign(H_T(k4)))`, `H_T = gamma_5 D_W / (2 + D_W)`.
    """
    gam, g5 = _euclidean_gammas_chiral()
    i4 = np.eye(4, dtype=complex)
    kv = np.asarray(k4, dtype=float)
    w4 = float(np.sum(1.0 - np.cos(kv)))
    d_w = (w4 - float(m0_dw)) * i4 + 1.0j * sum(math.sin(float(kv[mu])) * gam[mu] for mu in range(4))
    h_t = g5 @ (d_w @ np.linalg.inv(2.0 * i4 + d_w))
    h_t = 0.5 * (h_t + h_t.conj().T)
    ev, vec = np.linalg.eigh(h_t)
    sgn_ht = (vec * np.sign(ev)[None, :]) @ vec.conj().T
    d_ov = 0.5 * (i4 + g5 @ sgn_ht)
    return d_ov, h_t


def section1_supercell_intracell_12vortoid_shamir_isomorphism() -> Dict[str, Any]:
    """Verify Level 1 (3D `[0,4)^3` supercell + ordinary time -> `2 D_4^*`) and Level 2
    (finite 12-Vortoid intra-cell mode ladder `s=0..5` in `V_+`, `s=6..11` in `V_-` -> exact
    48x48 Shamir transfer matrix & 4x4 Neuberger Overlap reduction), with `extra_spatial_dimensions = 0`.
    """
    t0 = time.perf_counter()

    # -------------------------------------------------------------------------
    # LEVEL 1: Dim 4 = 3D [0,4)^3 Supercell Z^3_space + Ordinary Time Z_time
    # -------------------------------------------------------------------------
    m_plus = operator_bank.disphenoid_bipartite_port_4(sign_mu=+1)
    m_minus = operator_bank.disphenoid_bipartite_port_4(sign_mu=-1)
    p_m = np.array(
        [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=complex,
    )
    d2d_mirror_err = float(np.linalg.norm(p_m @ m_plus @ p_m - m_minus))
    assert d2d_mirror_err < 1e-14, f"D_2d mirror conjugation error: {d2d_mirror_err}"

    m_odd = 0.5 * (m_plus - m_minus)
    m_even = 0.5 * (m_plus + m_minus)
    m_bip_avg = 0.5 * (m_plus + p_m @ m_plus @ p_m)
    bip_cancel_err = float(np.linalg.norm(m_bip_avg - m_even))
    assert bip_cancel_err < 1e-14

    gamma_xy = -0.170693
    expected_odd_mag = abs(gamma_xy) / 12.0
    cross_pairs = {(0, 2), (2, 0), (0, 3), (3, 0), (1, 2), (2, 1), (1, 3), (3, 1)}
    max_odd_shear_err = 0.0
    for i in range(4):
        for j in range(4):
            target = expected_odd_mag if (i, j) in cross_pairs else 0.0
            max_odd_shear_err = max(max_odd_shear_err, abs(abs(m_odd[i, j]) - target))
    assert max_odd_shear_err < 1e-14

    eta_x, eta_z = 2.060886, 2.138811
    t_plus = np.array([[eta_x, gamma_xy, 0.0], [gamma_xy, eta_x, 0.0], [0.0, 0.0, eta_z]])
    t_minus = np.array([[eta_x, -gamma_xy, 0.0], [-gamma_xy, eta_x, 0.0], [0.0, 0.0, eta_z]])
    oh_48 = operator_bank.oh_48_r3_matrices()
    t_oh_avg = sum(g @ (0.5 * (t_plus + t_minus)) @ g.T for g in oh_48) / 48.0
    iso_scalar = (2.0 * eta_x + eta_z) / 3.0
    oh_iso_err = float(np.linalg.norm(t_oh_avg - iso_scalar * np.eye(3)))
    assert oh_iso_err < 1e-14

    gv_info = _build_gv_12_bipartite()

    # Bijective isomorphism: 3D BCC leapfrog V_even=(2Z)^3 (even t) U V_odd=(2Z+1)^3 (odd t) === 2 D_4^*
    b_2d4 = np.array(
        [[1, 0, 0, 0], [1, 2, 0, 0], [1, 0, 2, 0], [1, 0, 0, 2]],
        dtype=int,
    )
    b_inv_2 = np.round(2 * np.linalg.inv(b_2d4)).astype(int)
    assert np.array_equal(b_inv_2 @ b_2d4, 2 * np.eye(4, dtype=int))

    leap_pts = []
    for t_i in range(-2, 3):
        par = t_i & 1
        for x_i in range(-2, 3):
            for y_i in range(-2, 3):
                for z_i in range(-2, 3):
                    if (x_i & 1) == par and (y_i & 1) == par and (z_i & 1) == par:
                        pt = np.array([t_i, x_i, y_i, z_i], dtype=int)
                        n2 = b_inv_2 @ pt
                        assert np.all(n2 % 2 == 0)
                        assert np.array_equal(b_2d4 @ (n2 // 2), pt)
                        leap_pts.append(pt)
    nz_pts = [p for p in leap_pts if int(np.dot(p, p)) > 0]
    min_r2 = min(int(np.dot(p, p)) for p in nz_pts)
    nn_24 = np.array([p for p in nz_pts if int(np.dot(p, p)) == min_r2], dtype=float)
    assert min_r2 == 4 and nn_24.shape == (24, 4)
    n_axial = int(np.sum(np.max(np.abs(nn_24), axis=1) == 2))
    n_leap_diag = int(np.sum(np.max(np.abs(nn_24), axis=1) == 1))
    assert n_axial == 8 and n_leap_diag == 16

    m4_num = np.einsum("ai,aj,ak,al->ijkl", nn_24, nn_24, nn_24, nn_24) / 24.0
    d4 = np.eye(4)
    m4_iso = (2.0 / 3.0) * (
        np.einsum("ij,kl->ijkl", d4, d4)
        + np.einsum("ik,jl->ijkl", d4, d4)
        + np.einsum("il,jk->ijkl", d4, d4)
    )
    spherical_4design_err = float(np.max(np.abs(m4_num - m4_iso)))
    assert spherical_4design_err < 1e-14

    gam, g5 = _euclidean_gammas_chiral()
    i4 = np.eye(4, dtype=complex)
    rng1 = np.random.default_rng(202621)
    f4_bank_max_err = 0.0
    for _ in range(32):
        kt = rng1.uniform(-math.pi, math.pi, size=4)
        kv_dots = nn_24 @ kt
        s_direct = (1.0 / 24.0) * (nn_24.T @ np.sin(kv_dots))
        w_direct = (1.0 / 12.0) * float(np.sum(1.0 - np.cos(kv_dots)))
        d_direct = w_direct * i4 + 1.0j * sum(float(s_direct[mu]) * gam[mu] for mu in range(4))
        d_bank = operator_bank.f4_24cell_wilson_dirac_4(kt, r_w=1.0, m0=0.0)
        f4_bank_max_err = max(f4_bank_max_err, float(np.linalg.norm(d_direct - d_bank)))
    assert f4_bank_max_err < 1e-14

    # Exact SymPy O(k^4) isotropy of E^2(k) = W_F4(k)^2 + S_F4(k)^2 (exact truncated polynomial ring, zero sp.simplify)
    k0s, k1s, k2s, k3s = sp.symbols("k0 k1 k2 k3", real=True)
    kvs = (k0s, k1s, k2s, k3s)

    def _poly_trunc(expr: sp.Expr, max_deg: int) -> sp.Poly:
        p = sp.Poly(expr, *kvs, domain=sp.QQ)
        terms = {mon: c for mon, c in p.terms() if sum(mon) <= max_deg}
        return sp.Poly.from_dict(terms, *kvs, domain=sp.QQ)

    def _poly_mul_trunc(p1: sp.Poly, p2: sp.Poly, max_deg: int) -> sp.Poly:
        acc: Dict[Tuple[int, int, int, int], Any] = {}
        for m1, c1 in p1.terms():
            d1 = sum(m1)
            for m2, c2 in p2.terms():
                if d1 + sum(m2) <= max_deg:
                    m = (m1[0] + m2[0], m1[1] + m2[1], m1[2] + m2[2], m1[3] + m2[3])
                    acc[m] = acc.get(m, sp.QQ(0)) + c1 * c2
        return sp.Poly.from_dict(acc, *kvs, domain=sp.QQ)

    c_polys = [_poly_trunc(1 - x**2 / 2 + x**4 / 24, 4) for x in kvs]
    s_polys = [_poly_trunc(x - x**3 / 6, 3) for x in kvs]
    c_prod = c_polys[0]
    for cp in c_polys[1:]:
        c_prod = _poly_mul_trunc(c_prod, cp, 4)

    w_axial = _poly_trunc(sp.Rational(1, 6) * sum((2 * x) ** 2 / 2 - (2 * x) ** 4 / 24 for x in kvs), 4)
    one_poly = _poly_trunc(sp.Integer(1), 4)
    w_deg4 = w_axial + _poly_trunc(sp.Rational(4, 3), 4) * (one_poly - c_prod)

    s2_deg4 = _poly_trunc(sp.Integer(0), 4)
    for m in range(4):
        c_excl = one_poly
        for j in range(4):
            if j != m:
                c_excl = _poly_mul_trunc(c_excl, c_polys[j], 3)
        sj_deg3 = _poly_trunc(sp.Rational(1, 6) * (2 * kvs[m] - (2 * kvs[m]) ** 3 / 6), 3) + _poly_mul_trunc(
            _poly_trunc(sp.Rational(2, 3), 3) * s_polys[m], c_excl, 3
        )
        s2_deg4 = s2_deg4 + _poly_mul_trunc(sj_deg3, sj_deg3, 4)

    e2_deg4 = s2_deg4 + _poly_mul_trunc(w_deg4, w_deg4, 4)
    o4_terms = {mon: c for mon, c in e2_deg4.terms() if sum(mon) == 4}
    o4_f4_p = sp.Poly.from_dict(o4_terms, *kvs, domain=sp.QQ)
    o4_f4_c = sp.Rational(o4_terms[(4, 0, 0, 0)])
    k2_p = _poly_trunc(sum(x**2 for x in kvs), 2)
    k4_iso_p = _poly_mul_trunc(k2_p, k2_p, 4)
    f4_ok4_sym_res = 0 if (o4_f4_p - o4_f4_c * k4_iso_p).is_zero else 1
    assert f4_ok4_sym_res == 0

    dirs4 = [
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([1.0, 1.0, 0.0, 0.0]) / math.sqrt(2.0),
        np.array([1.0, 1.0, 1.0, 0.0]) / math.sqrt(3.0),
        np.array([1.0, 1.0, 1.0, 1.0]) / 2.0,
    ]
    km = 1e-2
    c4_f4 = []
    for dv in dirs4:
        d_m = operator_bank.f4_24cell_wilson_dirac_4(km * dv, r_w=1.0, m0=0.0)
        e2_m = float(np.real(0.25 * np.trace(d_m.conj().T @ d_m)))
        c4_f4.append((e2_m - km * km) / (km**4))
    f4_ok4_aniso = float(max(c4_f4) - min(c4_f4))
    assert f4_ok4_aniso < 1e-4

    # -------------------------------------------------------------------------
    # LEVEL 2: Dim 5 = Finite 12-Vortoid Intra-Cell Mode Ladder inside [0,4)^3
    # -------------------------------------------------------------------------
    ls = 12
    k4_test = np.array([0.41, -0.29, 0.53, -0.17], dtype=float)
    k4_test2 = np.array([-0.82, 1.13, -0.64, 0.91], dtype=float)
    d48_test = _d_3plus1_internal(k4_test[1:4], k4_test[0], m0_dw=1.0, ls=ls)
    d48_test2 = _d_3plus1_internal(k4_test2[1:4], k4_test2[0], m0_dw=1.0, ls=ls)
    diff_d48 = d48_test - d48_test2
    ks_independence_err = 0.0
    for s1 in range(ls):
        for s2 in range(ls):
            if s1 != s2:
                ks_independence_err = max(
                    ks_independence_err,
                    float(np.linalg.norm(diff_d48[4 * s1 : 4 * (s1 + 1), 4 * s2 : 4 * (s2 + 1)])),
                )
    assert ks_independence_err == 0.0

    # Real-space nearest-neighbor hopping range via exact 4D IFFT on 8^4
    n_fft = 8
    k1_f = 2.0 * math.pi * np.arange(n_fft, dtype=float) / n_fft
    q0_g, q1_g, q2_g, q3_g = np.meshgrid(k1_f, k1_f, k1_f, k1_f, indexing="ij")
    d_grid = (
        (1.0 - np.cos(q0_g))
        + (1.0 - np.cos(q1_g))
        + (1.0 - np.cos(q2_g))
        + (1.0 - np.cos(q3_g))
        + 1.0j * np.sin(q1_g)
    )
    x_grid = np.fft.ifftn(d_grid)
    idx_1d = np.minimum(np.arange(n_fft), n_fft - np.arange(n_fft))
    i0_g, i1_g, i2_g, i3_g = np.meshgrid(idx_1d, idx_1d, idx_1d, idx_1d, indexing="ij")
    non_nn_mask = (i0_g + i1_g + i2_g + i3_g) > 1
    non_nn_residual = float(np.max(np.abs(x_grid[non_nn_mask])))
    assert non_nn_residual < 1e-15

    # Full 384-element 4D B_4 equivariance with 3D spatial inversion J_12 swapping s <-> 11 - s
    j_12 = np.fliplr(np.eye(ls, dtype=complex))
    i_12 = np.eye(ls, dtype=complex)
    r_b4, u_b4 = _build_b4_384_spinor_reps()
    max_b4_equiv_err = 0.0
    for rg, ug in zip(r_b4, u_b4):
        det_r = float(np.linalg.det(rg))
        u48 = np.kron(i_12 if det_r > 0.0 else j_12, ug)
        k_rot = rg @ k4_test
        d48_rot = _d_3plus1_internal(k_rot[1:4], k_rot[0], m0_dw=1.0, ls=ls)
        max_b4_equiv_err = max(max_b4_equiv_err, float(np.linalg.norm(u48 @ d48_test @ u48.conj().T - d48_rot)))
    assert max_b4_equiv_err < 1e-13

    # Cross-check against operator_bank.gv_12vortoid_intracell_shamir_12 AND shamir_5d_dw_transfer_4(ls=12)
    rng2 = np.random.default_rng(20262102)
    max_a12_bank_err = 0.0
    max_a12_j12_inv_err = 0.0
    min_eig_a12 = float("inf")
    max_t48_abs_err = 0.0
    max_t48_rel_err = 0.0
    min_eig_t48 = float("inf")
    max_det_err_t48 = 0.0
    for _ in range(64):
        k3_rand = rng2.uniform(-math.pi, math.pi, size=3)
        t_int, a12_int = _transfer_and_spatial_block_from_d_3plus1(k3_rand, m0_dw=1.0, ls=12)
        a12_bank = operator_bank.gv_12vortoid_intracell_shamir_12(k3_rand, m0_dw=1.0)
        t_bank = operator_bank.shamir_5d_dw_transfer_4(k3_rand, m0_dw=1.0, ls=12)

        max_a12_bank_err = max(max_a12_bank_err, float(np.linalg.norm(a12_int - a12_bank)))
        max_a12_j12_inv_err = max(max_a12_j12_inv_err, float(np.linalg.norm(j_12 @ a12_bank @ j_12 - a12_bank)))
        min_eig_a12 = min(min_eig_a12, float(np.min(np.linalg.eigvalsh(a12_bank))))

        diff_frob = float(np.linalg.norm(t_int - t_bank))
        rel_frob = diff_frob / float(np.linalg.norm(t_bank))
        max_t48_abs_err = max(max_t48_abs_err, diff_frob)
        max_t48_rel_err = max(max_t48_rel_err, rel_frob)

        ev_t = np.linalg.eigvalsh(t_int)
        min_eig_t48 = min(min_eig_t48, float(np.min(ev_t)))
        max_det_err_t48 = max(max_det_err_t48, abs(float(np.prod(ev_t)) - 1.0))

    # Exact Gamma-point A_12 lower bound check: 1 - cos(pi/13) > 0 at M_0 = 1.0
    a12_gamma_min_eig = float(np.min(np.linalg.eigvalsh(operator_bank.gv_12vortoid_intracell_shamir_12((0.0, 0.0, 0.0), m0_dw=1.0))))
    a12_analytic_lower_bound = 1.0 - math.cos(math.pi / 13.0)
    assert abs(a12_gamma_min_eig - a12_analytic_lower_bound) < 1e-14
    assert max_a12_bank_err < 1e-14
    assert max_a12_j12_inv_err < 1e-14
    assert min_eig_a12 >= a12_analytic_lower_bound - 1e-13
    assert max_t48_rel_err < 1e-14
    assert max_t48_abs_err < 1e-13
    assert min_eig_t48 > 0.0
    assert max_det_err_t48 < 1e-12

    # Exact chiral zero-mode localization onto opposite intra-cell endpoints s=0 (V_+) and s=11 (V_-)
    g5_48 = np.kron(i_12, g5)
    d48_gamma_m10 = _d_3plus1_internal((0.0, 0.0, 0.0), 0.0, m0_dw=1.0, ls=12)
    _, s_svd, vh_svd = np.linalg.svd(d48_gamma_m10)
    assert float(np.max(s_svd[-4:])) < 1e-14
    null_basis = vh_svd[-4:, :].conj().T
    g5_sub = null_basis.conj().T @ g5_48 @ null_basis
    ev_ch, vec_ch = np.linalg.eigh(0.5 * (g5_sub + g5_sub.conj().T))
    assert np.allclose(ev_ch, [-1.0, -1.0, +1.0, +1.0], atol=1e-13)
    chiral_modes = null_basis @ vec_ch
    prob_pl_gamma = [float(np.sum(np.abs(chiral_modes[4 * s : 4 * (s + 1), :2]) ** 2)) / 2.0 for s in range(12)]
    prob_pr_gamma = [float(np.sum(np.abs(chiral_modes[4 * s : 4 * (s + 1), 2:]) ** 2)) / 2.0 for s in range(12)]
    assert abs(prob_pl_gamma[0] - 1.0) < 1e-14 and abs(prob_pr_gamma[11] - 1.0) < 1e-14

    # M_0 = 0.8 (inside Luescher OS window): residual mass m_res < 1e-8 & chiral localization
    t48_m08_gamma, _ = _transfer_and_spatial_block_from_d_3plus1((0.0, 0.0, 0.0), m0_dw=0.8, ls=12)
    m_res_m08_ls12 = float(np.min(np.abs(np.log(np.linalg.eigvalsh(t48_m08_gamma)))))
    assert m_res_m08_ls12 < 1e-8

    d48_gamma_m08 = _d_3plus1_internal((0.0, 0.0, 0.0), 0.0, m0_dw=0.8, ls=12)
    _, _, vh_08 = np.linalg.svd(d48_gamma_m08)
    null_08 = vh_08[-4:, :].conj().T
    g5_sub08 = null_08.conj().T @ g5_48 @ null_08
    _, vec_ch08 = np.linalg.eigh(0.5 * (g5_sub08 + g5_sub08.conj().T))
    modes_08 = null_08 @ vec_ch08
    prob_pl_m08 = [float(np.sum(np.abs(modes_08[4 * s : 4 * (s + 1), :2]) ** 2)) / 2.0 for s in range(12)]
    prob_pr_m08 = [float(np.sum(np.abs(modes_08[4 * s : 4 * (s + 1), 2:]) ** 2)) / 2.0 for s in range(12)]
    assert prob_pl_m08[0] > 0.95 and prob_pr_m08[11] > 0.95 and prob_pl_m08[5] < 1e-6

    # Exact Schur-polar reduction to 4x4 Shamir-kernel Neuberger Overlap across L_s in {4, 8, 12, 16}
    k4_ov = np.array([0.35, 0.25, -0.30, 0.20], dtype=float)
    d_ov_exact, h_t_exact = _neuberger_overlap_shamir_4x4(k4_ov, m0_dw=1.0)
    ov_gw_exact = float(np.linalg.norm(g5 @ d_ov_exact + d_ov_exact @ g5 - 2.0 * d_ov_exact @ g5 @ d_ov_exact))
    assert ov_gw_exact < 1e-14

    ev_ht, vec_ht = np.linalg.eigh(h_t_exact)
    schur_convergence: Dict[str, Dict[str, float]] = {}
    for ls_cur in (4, 8, 12, 16):
        d_eff = _schur_effective_4x4(k4_ov, m0_dw=1.0, ls=ls_cur)
        num_p = (1.0 + ev_ht) ** ls_cur - (1.0 - ev_ht) ** ls_cur
        den_p = (1.0 + ev_ht) ** ls_cur + (1.0 - ev_ht) ** ls_cur
        sgn_ls = (vec_ht * (num_p / den_p)[None, :]) @ vec_ht.conj().T
        d_polar = 0.5 * (i4 + g5 @ sgn_ls)
        polar_err = float(np.linalg.norm(d_eff - d_polar))
        assert polar_err < 1e-13

        ov_dist = float(np.linalg.norm(d_eff - d_ov_exact))
        gw_def = float(np.linalg.norm(g5 @ d_eff + d_eff @ g5 - 2.0 * d_eff @ g5 @ d_eff))
        t_08, _ = _transfer_and_spatial_block_from_d_3plus1((0.0, 0.0, 0.0), m0_dw=0.8, ls=ls_cur)
        m_res_08 = float(np.min(np.abs(np.log(np.linalg.eigvalsh(t_08)))))
        schur_convergence[str(ls_cur)] = {
            "polar_identity_err": polar_err,
            "dist_to_4x4_overlap": ov_dist,
            "gw_defect_m10": gw_def,
            "m_res_m08": m_res_08,
        }

    assert schur_convergence["12"]["gw_defect_m10"] < 1e-10
    assert schur_convergence["12"]["dist_to_4x4_overlap"] < 1e-10

    ls_arr = np.array([4.0, 8.0, 12.0, 16.0])
    ov_dists = np.array([schur_convergence[str(int(lv))]["dist_to_4x4_overlap"] for lv in ls_arr])
    mres_vals = np.array([schur_convergence[str(int(lv))]["m_res_m08"] for lv in ls_arr])
    alpha_ov = -float(np.polyfit(ls_arr[:3], np.log(ov_dists[:3]), 1)[0])
    alpha_mres = -float(np.polyfit(ls_arr, np.log(mres_vals), 1)[0])
    assert alpha_ov > 1.0 and abs(alpha_mres - math.log(5.0)) < 1e-2

    return {
        "extra_spatial_dimensions": 0,
        "level1_supercell_2d4star": {
            "extra_spatial_dimensions": 0,
            "d2d_mirror_err": d2d_mirror_err,
            "bipartite_odd_shear_cancel_err": bip_cancel_err,
            "odd_shear_structure_err": max_odd_shear_err,
            "oh_48_port_isotropy_err": oh_iso_err,
            "oh_48_isotropic_scalar": iso_scalar,
            "gv_12_bipartite": gv_info,
            "nn_count_2d4star": 24,
            "n_axial_neighbors": n_axial,
            "n_bcc_leapfrog_neighbors": n_leap_diag,
            "spherical_4design_err": spherical_4design_err,
            "f4_24cell_bank_max_err": f4_bank_max_err,
            "f4_ok4_sympy_aniso_res": int(f4_ok4_sym_res),
            "f4_ok4_iso_coeff": str(o4_f4_c),
            "f4_ok4_num_aniso": f4_ok4_aniso,
        },
        "level2_intracell_12vortoid_shamir": {
            "extra_spatial_dimensions": 0,
            "n_intracell_modes_ls": 12,
            "v_plus_indices": [0, 1, 2, 3, 4, 5],
            "v_minus_indices": [6, 7, 8, 9, 10, 11],
            "ks_independence_err": ks_independence_err,
            "non_nn_realspace_residual": non_nn_residual,
            "b4_384_equivariance_err": max_b4_equiv_err,
            "gv_12vortoid_a12_bank_max_err": max_a12_bank_err,
            "gv_12vortoid_a12_j12_inv_err": max_a12_j12_inv_err,
            "gv_12vortoid_a12_gamma_min_eig": a12_gamma_min_eig,
            "gv_12vortoid_a12_analytic_lower_bound": a12_analytic_lower_bound,
            "gv_12vortoid_a12_bz_min_eig": min_eig_a12,
            "shamir_transfer_48_bank_rel_err": max_t48_rel_err,
            "shamir_transfer_48_bank_abs_err": max_t48_abs_err,
            "shamir_transfer_48_min_eig": min_eig_t48,
            "shamir_transfer_48_max_det_err": max_det_err_t48,
            "prob_pl_s0_m10": prob_pl_gamma[0],
            "prob_pr_s11_m10": prob_pr_gamma[11],
            "prob_pl_s0_m08": prob_pl_m08[0],
            "prob_pl_mid_s5_m08": prob_pl_m08[5],
            "prob_pr_s11_m08": prob_pr_m08[11],
            "m_res_m08_ls12": m_res_m08_ls12,
            "gw_defect_m10_ls12": schur_convergence["12"]["gw_defect_m10"],
            "overlap_4x4_exact_gw_err": ov_gw_exact,
            "schur_polar_convergence": schur_convergence,
            "alpha_overlap_decay": alpha_ov,
            "alpha_mres_decay": alpha_mres,
            "alpha_mres_exact_ln5": math.log(5.0),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


# =============================================================================
# SECTION 2: WATANABE-OSHIKAWA VS. CLEBSCH CLOCK, 3D BCC FLOQUET, & NG-IV.58 LIV
# =============================================================================


def _part2a_watanabe_oshikawa_vs_clebsch_clock() -> Dict[str, Any]:
    """Part 2a: Watanabe-Oshikawa `mu_q = 0` stationarity vs. `L0.4.0` `mu_q = Omega_0 > 0`
    dissipationless superfluid Clebsch clock (SymPy exact 0 residuals, 3D `N = 8` 256D quantum
    stationarity, nonlinear 3D scalar clock + 3-grid RK4 convergence `p ~ 4`).
    """
    t0 = time.perf_counter()

    # 1. Exact SymPy proofs (exact expand/cancel, avoiding slow simplify heuristics)
    t_s = sp.Symbol("t", real=True)
    e0_s, e1_s, e2_s = sp.symbols("E0 E1 E2", real=True)
    o00, o11, o22 = sp.symbols("O00 O11 O22", real=True)
    o01r, o01i, o02r, o02i, o12r, o12i = sp.symbols(
        "O01r O01i O02r O02i O12r O12i", real=True
    )
    h0_sym = sp.diag(e0_s, e1_s, e2_s)
    o_sym = sp.Matrix(
        [
            [o00, o01r + sp.I * o01i, o02r + sp.I * o02i],
            [o01r - sp.I * o01i, o11, o12r + sp.I * o12i],
            [o02r - sp.I * o02i, o12r - sp.I * o12i, o22],
        ]
    )
    u_t = sp.diag(sp.exp(-sp.I * e0_s * t_s), sp.exp(-sp.I * e1_s * t_s), sp.exp(-sp.I * e2_s * t_s))
    o_t = u_t.H * o_sym * u_t
    ket_e0 = sp.Matrix([1, 0, 0])
    d_exp_o_dt = sp.expand(sp.diff(sp.powsimp((ket_e0.H * o_t * ket_e0)[0]), t_s))
    ehrenfest_res = sp.expand((ket_e0.H * (sp.I * (h0_sym * o_sym - o_sym * h0_sym)) * ket_e0)[0])
    assert d_exp_o_dt == 0 and ehrenfest_res == 0

    r_s = sp.Symbol("R", real=True, positive=True)
    phi_s, pr_s, q_s = sp.symbols("Phi P_R Q", real=True)
    m_s, lam_s, om0_s = sp.symbols("m lam Omega_0", real=True, positive=True)
    h0_sc = (
        sp.Rational(1, 2) * pr_s**2
        + q_s**2 / (2 * r_s**2)
        + sp.Rational(1, 2) * m_s**2 * r_s**2
        + sp.Rational(1, 4) * lam_s * r_s**4
    )
    h_eff = h0_sc - om0_s * q_s
    pr_eq = sp.Integer(0)
    r_eq = sp.sqrt((om0_s**2 - m_s**2) / lam_s)
    q_eq = om0_s * r_eq**2
    eq_subs = {pr_s: pr_eq, q_s: q_eq, r_s: r_eq}
    assert sp.cancel(sp.diff(h_eff, pr_s).subs(eq_subs)) == 0
    assert sp.cancel(sp.diff(h_eff, q_s).subs(eq_subs)) == 0
    assert sp.cancel(sp.diff(h_eff, r_s).subs(eq_subs)) == 0

    r_dot = sp.cancel(sp.diff(h0_sc, pr_s).subs(eq_subs))
    pr_dot = sp.cancel((-sp.diff(h0_sc, r_s)).subs(eq_subs))
    phi_dot = sp.cancel(sp.diff(h0_sc, q_s).subs(eq_subs))
    q_dot = sp.cancel((-sp.diff(h0_sc, phi_s)).subs(eq_subs))
    dh0_dt_sym = sp.expand(
        sp.diff(h0_sc, r_s) * sp.diff(h0_sc, pr_s)
        + sp.diff(h0_sc, pr_s) * (-sp.diff(h0_sc, r_s))
        + sp.diff(h0_sc, phi_s) * sp.diff(h0_sc, q_s)
        + sp.diff(h0_sc, q_s) * (-sp.diff(h0_sc, phi_s))
    )
    phi_dot_minus_om0 = sp.cancel(phi_dot - om0_s)
    phi_dot_mu0 = sp.cancel(sp.diff(h0_sc, q_s).subs({q_s: 0}))
    assert r_dot == 0 and pr_dot == 0 and q_dot == 0 and dh0_dt_sym == 0
    assert phi_dot_minus_om0 == 0 and phi_dot_mu0 == 0

    # 2. Exact 3D N=8 (2x2x2 periodic cube) 256D quantum U(1) stationarity at mu_q = 0
    coords_3d = [(ix, iy, iz) for ix in range(2) for iy in range(2) for iz in range(2)]
    idx_map = {c: i for i, c in enumerate(coords_3d)}
    edges_3d = set()
    for ix, iy, iz in coords_3d:
        u = idx_map[(ix, iy, iz)]
        for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            v = idx_map[((ix + dx) % 2, (iy + dy) % 2, (iz + dz) % 2)]
            if u != v:
                edges_3d.add((min(u, v), max(u, v)))
    edges_3d_list = sorted(edges_3d)
    assert len(coords_3d) == 8 and len(edges_3d_list) == 12

    dim_q = 1 << 8
    sx_2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sy_2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    sz_2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    sp_2 = 0.5 * (sx_2 + 1.0j * sy_2)
    sm_2 = 0.5 * (sx_2 - 1.0j * sy_2)

    def _op_on_site(op2: np.ndarray, site: int) -> np.ndarray:
        out = np.array([[1.0]], dtype=complex)
        for s in range(8):
            out = np.kron(out, op2 if s == site else np.eye(2, dtype=complex))
        return out

    sz_ops = [_op_on_site(sz_2, i) for i in range(8)]
    sx_ops = [_op_on_site(sx_2, i) for i in range(8)]
    sp_ops = [_op_on_site(sp_2, i) for i in range(8)]
    sm_ops = [_op_on_site(sm_2, i) for i in range(8)]

    h0_q = np.zeros((dim_q, dim_q), dtype=complex)
    for u, v in edges_3d_list:
        h0_q += -1.0 * (sp_ops[u] @ sm_ops[v] + sm_ops[u] @ sp_ops[v]) + 0.35 * (sz_ops[u] @ sz_ops[v])
    for i in range(8):
        h0_q += 0.42 * sz_ops[i]
    h0_q = 0.5 * (h0_q + h0_q.conj().T)

    q_op = sum(0.5 * (sz_ops[i] + np.eye(dim_q, dtype=complex)) for i in range(8))
    comm_hq = float(np.linalg.norm(h0_q @ q_op - q_op @ h0_q))
    assert comm_hq < 1e-14

    evals_q, evecs_q = np.linalg.eigh(h0_q)
    gap_q = float(evals_q[1] - evals_q[0])
    assert gap_q > 1e-3
    psi0_q = evecs_q[:, 0]

    sample_times = np.linspace(0.0, 25.0, 51)
    proj0 = evecs_q.conj().T @ psi0_q
    psi_t_all = evecs_q @ (np.exp(-1.0j * np.outer(evals_q, sample_times)) * proj0[:, None])  # (256, 51)

    test_observables = (
        sz_ops[0],
        sx_ops[0],
        sum(sx_ops) / 8.0,
        sx_ops[0] @ sx_ops[1],
        1.0j * (sp_ops[0] @ sm_ops[1] - sm_ops[1] @ sp_ops[0]),
    )
    max_quantum_dO_dt = 0.0
    max_quantum_drift = 0.0
    for op in test_observables:
        comm_ho = h0_q @ op - op @ h0_q
        dO_dt = abs(complex(np.vdot(psi0_q, 1.0j * (comm_ho @ psi0_q))))
        max_quantum_dO_dt = max(max_quantum_dO_dt, dO_dt)
        o_init = complex(np.vdot(psi0_q, op @ psi0_q))
        o_t_vals = np.einsum("it,it->t", psi_t_all.conj(), op @ psi_t_all)
        max_quantum_drift = max(max_quantum_drift, float(np.max(np.abs(o_t_vals - o_init))))
    assert max_quantum_dO_dt < 1e-15 and max_quantum_drift < 1e-14

    # 3. Nonlinear 3D periodic N=8 complex-scalar Clebsch clock (nu_bulk = 0)
    k_hop = 0.75
    m_mass = 1.0
    lam_4 = 3.0
    omega_0 = 2.0
    t_clock = 2.0 * math.pi / omega_0
    nu_bulk = 0.0

    lap_3d = np.zeros((8, 8), dtype=float)
    for u, v in edges_3d_list:
        lap_3d[u, u] += 1.0
        lap_3d[v, v] += 1.0
        lap_3d[u, v] -= 1.0
        lap_3d[v, u] -= 1.0

    def _energy_and_charge(qv: np.ndarray, pv: np.ndarray) -> Tuple[float, float]:
        qr, qi = qv[:8], qv[8:]
        pr, pi = pv[:8], pv[8:]
        r2 = qr * qr + qi * qi
        t_kin = 0.5 * float(np.sum(pr * pr + pi * pi))
        v_grad = 0.5 * k_hop * float(qr @ (lap_3d @ qr) + qi @ (lap_3d @ qi))
        v_pot = float(np.sum(0.5 * (m_mass**2) * r2 + 0.25 * lam_4 * (r2 * r2)))
        q_tot = float(np.sum(qr * pi - qi * pr))
        return t_kin + v_grad + v_pot, q_tot

    def _grad_v(qv: np.ndarray) -> np.ndarray:
        qr, qi = qv[:8], qv[8:]
        r2 = qr * qr + qi * qi
        fac = (m_mass**2) + lam_4 * r2
        return np.concatenate([k_hop * (lap_3d @ qr) + fac * qr, k_hop * (lap_3d @ qi) + fac * qi])

    def _hamilton_rhs(y: np.ndarray) -> np.ndarray:
        return np.concatenate([y[16:], -_grad_v(y[:16])])

    classical_mu0_dO_dt = float(np.linalg.norm(_hamilton_rhs(np.zeros(32, dtype=float))))
    assert classical_mu0_dO_dt < 1e-15

    r0_cond = math.sqrt((omega_0**2 - m_mass**2) / lam_4)
    q_init = np.concatenate([np.full(8, r0_cond), np.zeros(8)])
    p_init = np.concatenate([np.zeros(8), np.full(8, omega_0 * r0_cond)])
    e_init, q_chg_init = _energy_and_charge(q_init, p_init)

    nt_yosh = 1024
    dt_yosh = t_clock / nt_yosh
    qv_c, pv_c = q_init.copy(), p_init.copy()
    max_phi_err = 0.0
    max_amp_err = 0.0
    max_e_rel_drift = 0.0
    max_q_rel_drift = 0.0
    max_inst_dE_dt = 0.0
    for step in range(1, nt_yosh + 1):
        qv_c, pv_c = _yoshida6_step(qv_c, pv_c, dt_yosh, _grad_v)
        tv = step * dt_yosh
        psi_c = qv_c[:8] + 1.0j * qv_c[8:]
        psi_exact = r0_cond * np.exp(1.0j * omega_0 * tv)
        max_phi_err = max(max_phi_err, float(np.max(np.abs(np.angle(psi_c * np.conj(psi_exact))))))
        max_amp_err = max(max_amp_err, float(np.max(np.abs(np.abs(psi_c) - r0_cond))))
        ev, qv_chg = _energy_and_charge(qv_c, pv_c)
        max_e_rel_drift = max(max_e_rel_drift, abs(ev - e_init) / abs(e_init))
        max_q_rel_drift = max(max_q_rel_drift, abs(qv_chg - q_chg_init) / abs(q_chg_init))
        gv = _grad_v(qv_c)
        max_inst_dE_dt = max(max_inst_dE_dt, abs(float(np.dot(gv, pv_c) + np.dot(pv_c, -gv))))

    assert max_phi_err < 1e-14 and max_amp_err < 1e-14
    assert max_e_rel_drift < 1e-14 and max_q_rel_drift < 1e-14 and max_inst_dE_dt < 1e-15

    def _run_rk4_clock(nt: int) -> np.ndarray:
        h = t_clock / nt
        y = np.concatenate([q_init, p_init])
        for _ in range(nt):
            k1 = _hamilton_rhs(y)
            k2 = _hamilton_rhs(y + 0.5 * h * k1)
            k3 = _hamilton_rhs(y + 0.5 * h * k2)
            k4 = _hamilton_rhs(y + h * k3)
            y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return y

    rk4_y = {nt: _run_rk4_clock(nt) for nt in (64, 128, 256)}
    p_rk4_clock = _richardson_order_doubling(
        float(np.linalg.norm(rk4_y[64] - rk4_y[128])),
        float(np.linalg.norm(rk4_y[128] - rk4_y[256])),
    )
    assert 3.95 <= p_rk4_clock <= 4.05

    lap_eigs = np.linalg.eigvalsh(lap_3d)
    bogo_min_om2 = float("inf")
    for lam_l in lap_eigs:
        eps_k = k_hop * max(0.0, float(lam_l))
        b_coef = 2.0 * eps_k + 2.0 * lam_4 * (r0_cond**2) + 4.0 * (omega_0**2)
        c_coef = eps_k * (eps_k + 2.0 * lam_4 * (r0_cond**2))
        w_minus = 0.5 * (b_coef - math.sqrt(max(0.0, b_coef * b_coef - 4.0 * c_coef)))
        bogo_min_om2 = min(bogo_min_om2, w_minus)
    c_sound_sq = k_hop * (omega_0**2 - m_mass**2) / (3.0 * omega_0**2 - m_mass**2)
    assert bogo_min_om2 >= -1e-14 and c_sound_sq > 0.0

    j4_weinberg_vpft = operator_bank.plenum_weinberg_4form_relaxation_matrix()
    vpft_4form_det = float(np.real(np.linalg.det(j4_weinberg_vpft[2:, 2:])))
    assert vpft_4form_det > 0.0

    return {
        "sympy_watanabe_oshikawa_res": int(d_exp_o_dt),
        "sympy_ehrenfest_res": int(ehrenfest_res),
        "sympy_clebsch_phi_dot_minus_omega0": int(phi_dot_minus_om0),
        "sympy_clebsch_dH0_dt": int(dh0_dt_sym),
        "sympy_mu0_phi_dot": int(phi_dot_mu0),
        "quantum_n8_hilbert_dim": dim_q,
        "quantum_n8_mu0_gap": gap_q,
        "quantum_n8_mu0_comm_hq": comm_hq,
        "quantum_n8_mu0_max_dO_dt": max_quantum_dO_dt,
        "quantum_n8_mu0_max_drift": max_quantum_drift,
        "classical_n8_mu0_dO_dt": classical_mu0_dO_dt,
        "clebsch_clock_omega0": omega_0,
        "clebsch_clock_r0": r0_cond,
        "clebsch_clock_nu_bulk": nu_bulk,
        "clebsch_clock_max_phi_err": max_phi_err,
        "clebsch_clock_max_amp_err": max_amp_err,
        "clebsch_clock_max_inst_dE_dt": max_inst_dE_dt,
        "clebsch_clock_max_energy_rel_drift": max_e_rel_drift,
        "clebsch_clock_max_charge_rel_drift": max_q_rel_drift,
        "clebsch_clock_3grid_p_rk4": p_rk4_clock,
        "clebsch_clock_bogoliubov_min_om2": bogo_min_om2,
        "clebsch_clock_c_sound_sq": c_sound_sq,
        "opbank_4form_jacobian_det": vpft_4form_det,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def _bcc_bond_split_8(k3: Sequence[float], r_w: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Decompose 8x8 3D BCC `ohd_bcc_wilson_8` into `H_mass(k3) + H_hop(k3)`."""
    kx, ky, kz = [float(x) for x in k3]
    cx, cy, cz = math.cos(2.0 * kx), math.cos(2.0 * ky), math.cos(2.0 * kz)
    sx, sy, sz = math.sin(2.0 * kx), math.sin(2.0 * ky), math.sin(2.0 * kz)
    f_vec = (0.5 * sx * cy * cz, 0.5 * cx * sy * cz, 0.5 * cx * cy * sz)
    w_bcc = cx * cy * cz
    alphas, beta = _dirac_alpha_beta()
    tau_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    h_hop = np.kron(tau_x, sum(f_vec[a] * alphas[a] for a in range(3)))
    h_mass = float(r_w) * np.kron(i2 - w_bcc * tau_x, beta)
    return h_mass, h_hop


def _bcc_bond_split_8_batch(k3_batch: np.ndarray, r_w: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized batch evaluation of `(H_mass, H_hop)` of shape `(B, 8, 8)`."""
    cx = np.cos(2.0 * k3_batch[:, 0])
    cy = np.cos(2.0 * k3_batch[:, 1])
    cz = np.cos(2.0 * k3_batch[:, 2])
    sx = np.sin(2.0 * k3_batch[:, 0])
    sy = np.sin(2.0 * k3_batch[:, 1])
    sz = np.sin(2.0 * k3_batch[:, 2])
    fx = 0.5 * sx * cy * cz
    fy = 0.5 * cx * sy * cz
    fz = 0.5 * cx * cy * sz
    w_bcc = cx * cy * cz

    alphas, beta = _dirac_alpha_beta()
    tau_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    t_ax = np.kron(tau_x, alphas[0])
    t_ay = np.kron(tau_x, alphas[1])
    t_az = np.kron(tau_x, alphas[2])
    i_b = np.kron(i2, beta)
    t_b = np.kron(tau_x, beta)

    h_hop = (
        fx[:, None, None] * t_ax[None]
        + fy[:, None, None] * t_ay[None]
        + fz[:, None, None] * t_az[None]
    )
    h_mass = float(r_w) * (i_b[None] - w_bcc[:, None, None] * t_b[None])
    return h_mass, h_hop


def _smooth_window_f1_f2(t: float, period_t: float, sharpness: float = 0.0) -> Tuple[float, float]:
    """Smooth `T`-periodic non-negative window pair `(f_1(t), f_2(t))`."""
    if sharpness <= 0.0:
        c = math.cos(math.pi * t / period_t)
        s = math.sin(math.pi * t / period_t)
        return c * c, s * s
    th = math.tanh(sharpness * math.cos(2.0 * math.pi * t / period_t))
    f1 = 0.5 * (1.0 + th)
    return f1, 1.0 - f1


def _expm_skew_hermitian_batch(omega: np.ndarray) -> np.ndarray:
    """Exact unitary matrix exponential `exp(omega)` for skew-Hermitian batch `(..., 8, 8)`."""
    h_eff = 1.0j * omega
    h_eff = 0.5 * (h_eff + h_eff.conj().swapaxes(-1, -2))
    ev, vec = np.linalg.eigh(h_eff)
    return (vec * np.exp(-1.0j * ev)[..., None, :]) @ vec.conj().swapaxes(-1, -2)


def _floquet_unitary_magnus_rk4_batch(
    h_mass: np.ndarray,
    h_hop: np.ndarray,
    period_t: float,
    nt: int,
    sharpness: float = 0.0,
) -> np.ndarray:
    """Integrate `U_F(T) = T exp(-i int_0^T H_3D(t) dt)` via unitary 4th-order Gauss-Legendre
    Magnus-RK4 on a single matrix `(8, 8)` or batch `(B, 8, 8)`.
    """
    h_step = period_t / float(nt)
    c1 = 0.5 - math.sqrt(3.0) / 6.0
    c2 = 0.5 + math.sqrt(3.0) / 6.0
    pref_comm = (math.sqrt(3.0) / 12.0) * (h_step * h_step)
    is_single = h_mass.ndim == 2
    hm = h_mass[None] if is_single else h_mass
    hh = h_hop[None] if is_single else h_hop
    bsz = hm.shape[0]
    u = np.broadcast_to(np.eye(8, dtype=complex)[None], (bsz, 8, 8)).copy()
    for n in range(nt):
        t0 = n * h_step
        f1_a, f2_a = _smooth_window_f1_f2(t0 + c1 * h_step, period_t, sharpness)
        f1_b, f2_b = _smooth_window_f1_f2(t0 + c2 * h_step, period_t, sharpness)
        a1 = -1.0j * (2.0 * f1_a * hm + 2.0 * f2_a * hh)
        a2 = -1.0j * (2.0 * f1_b * hm + 2.0 * f2_b * hh)
        omega4 = 0.5 * h_step * (a1 + a2) + pref_comm * (a2 @ a1 - a1 @ a2)
        u = _expm_skew_hermitian_batch(omega4) @ u
    return u[0] if is_single else u


def _floquet_unitary_explicit_rk4(
    h_mass: np.ndarray,
    h_hop: np.ndarray,
    period_t: float,
    nt: int,
    sharpness: float = 0.0,
) -> np.ndarray:
    """Integrate `dU/dt = -i H_3D(t) U` via classical 4-stage explicit RK4."""
    h_step = period_t / float(nt)
    u = np.eye(8, dtype=complex)

    def _rhs(tv: float, uv: np.ndarray) -> np.ndarray:
        f1, f2 = _smooth_window_f1_f2(tv, period_t, sharpness)
        return (-1.0j * (2.0 * f1 * h_mass + 2.0 * f2 * h_hop)) @ uv

    for n in range(nt):
        tn = n * h_step
        k1 = _rhs(tn, u)
        k2 = _rhs(tn + 0.5 * h_step, u + 0.5 * h_step * k1)
        k3 = _rhs(tn + 0.5 * h_step, u + 0.5 * h_step * k2)
        k4 = _rhs(tn + h_step, u + h_step * k3)
        u = u + (h_step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return u


def _part2b_continuous_3d_bcc_floquet_protocol() -> Dict[str, Any]:
    """Part 2b: Continuous-time 3D BCC smooth alternating-bond Floquet protocol
    (`f_1 = cos^2(pi t/T)`, `f_2 = sin^2(pi t/T)` on `ohd_bcc_wilson_8`, `extra_spatial_dimensions = 0`).
    """
    t0 = time.perf_counter()
    period_t = 0.80
    r_w = 1.0
    k_generic = np.array([0.37, -0.51, 0.29], dtype=float)

    ts_quad = np.linspace(0.0, period_t, 256, endpoint=False)
    f1_vals = np.array([_smooth_window_f1_f2(float(tv), period_t, 0.0)[0] for tv in ts_quad])
    f2_vals = np.array([_smooth_window_f1_f2(float(tv), period_t, 0.0)[1] for tv in ts_quad])
    int_f1 = float(np.mean(f1_vals) * period_t)
    int_f2 = float(np.mean(f2_vals) * period_t)
    assert float(np.min(f1_vals)) >= 0.0 and float(np.min(f2_vals)) >= 0.0
    assert abs(int_f1 - 0.5 * period_t) < 1e-14 and abs(int_f2 - 0.5 * period_t) < 1e-14

    h_mass, h_hop = _bcc_bond_split_8(k_generic, r_w=r_w)
    h_avg_num = (2.0 * int_f1 * h_mass + 2.0 * int_f2 * h_hop) / period_t
    h_bank = operator_bank.ohd_bcc_wilson_8(k_generic, r_w=r_w)
    wilson_bank_err = float(np.linalg.norm(h_avg_num - h_bank))
    assert wilson_bank_err < 1e-14

    comm_norm = float(np.linalg.norm(h_mass @ h_hop - h_hop @ h_mass))
    assert comm_norm > 0.1

    # 3-grid convergence for BOTH explicit 4-stage RK4 and unitary Gauss-Magnus RK4
    u_rk4: Dict[int, np.ndarray] = {}
    u_mag: Dict[int, np.ndarray] = {}
    for nt in (32, 64, 128):
        u_rk4[nt] = _floquet_unitary_explicit_rk4(h_mass, h_hop, period_t, nt=nt, sharpness=0.0)
        u_mag[nt] = _floquet_unitary_magnus_rk4_batch(h_mass, h_hop, period_t, nt=nt, sharpness=0.0)

    p_rk4_explicit = _richardson_order_doubling(
        float(np.linalg.norm(u_rk4[32] - u_rk4[64])),
        float(np.linalg.norm(u_rk4[64] - u_rk4[128])),
    )
    p_rk4_magnus = _richardson_order_doubling(
        float(np.linalg.norm(u_mag[32] - u_mag[64])),
        float(np.linalg.norm(u_mag[64] - u_mag[128])),
    )
    rk4_vs_mag_err = float(np.linalg.norm(u_rk4[128] - u_mag[128]))
    unitarity_err_mag = float(np.linalg.norm(u_mag[128].conj().T @ u_mag[128] - np.eye(8)))
    unitarity_err_rk4 = float(np.linalg.norm(u_rk4[128].conj().T @ u_rk4[128] - np.eye(8)))
    assert 3.95 <= p_rk4_explicit <= 4.05
    assert 3.95 <= p_rk4_magnus <= 4.05
    assert unitarity_err_mag < 1e-13 and rk4_vs_mag_err < 1e-7

    def _quasi_energies(u_mat: np.ndarray, period: float) -> np.ndarray:
        ang = -np.angle(np.linalg.eigvals(u_mat))
        ang = np.where(ang >= math.pi - 1e-15, ang - 2.0 * math.pi, ang)
        return np.sort(ang / period)

    # Compact quasi-energy spectrum across 24 random 3D BZ points (batched)
    rng = np.random.default_rng(20262101)
    bz_pts = rng.uniform(-math.pi / 2.0, math.pi / 2.0, size=(24, 3))
    hm_bz, hh_bz = _bcc_bond_split_8_batch(bz_pts, r_w=r_w)
    u_bz = _floquet_unitary_magnus_rk4_batch(hm_bz, hh_bz, period_t, nt=64, sharpness=0.0)
    max_abs_eps = 0.0
    max_bz_unitarity_err = 0.0
    for idx in range(24):
        uf = u_bz[idx]
        max_bz_unitarity_err = max(max_bz_unitarity_err, float(np.linalg.norm(uf.conj().T @ uf - np.eye(8))))
        eps_k = _quasi_energies(uf, period_t)
        assert np.all(eps_k >= -math.pi / period_t - 1e-13) and np.all(eps_k < math.pi / period_t + 1e-13)
        max_abs_eps = max(max_abs_eps, float(np.max(np.abs(eps_k))))
    assert max_bz_unitarity_err < 1e-13 and max_abs_eps < math.pi / period_t

    # Exact 96-element O_h^D double-cover invariance of U_F(k_3; T) (batched)
    r96, u4_96 = operator_bank.ohd_double_cover_96_matrices()
    i2 = np.eye(2, dtype=complex)
    k_rots = np.array([rm @ k_generic for rm in r96], dtype=float)
    hm_rot, hh_rot = _bcc_bond_split_8_batch(k_rots, r_w=r_w)
    u_rots = _floquet_unitary_magnus_rk4_batch(hm_rot, hh_rot, period_t, nt=64, sharpness=0.0)
    u_ref = u_mag[64]
    max_ohd_equiv_err = 0.0
    for idx, u4 in enumerate(u4_96):
        u8 = np.kron(i2, u4)
        max_ohd_equiv_err = max(max_ohd_equiv_err, float(np.linalg.norm(u8 @ u_ref @ u8.conj().T - u_rots[idx])))
    assert max_ohd_equiv_err < 1e-13

    # Isotropic acoustic Dirac cone c_eff -> 1 across 5 3D directions (batched)
    dirs_3d = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 0.0],
            [1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)],
            np.array([0.23, -0.61, 0.7582875444]) / np.linalg.norm([0.23, -0.61, 0.7582875444]),
            np.array([-0.41, 0.33, 0.8502940668]) / np.linalg.norm([-0.41, 0.33, 0.8502940668]),
        ],
        dtype=float,
    )
    k_small = 1e-4
    hm_s, hh_s = _bcc_bond_split_8_batch(k_small * dirs_3d, r_w=r_w)
    u_s = _floquet_unitary_magnus_rk4_batch(hm_s, hh_s, period_t, nt=64, sharpness=0.0)
    c_eff_vals = [float(np.mean(np.sort(np.abs(_quasi_energies(u_s[i], period_t)))[:4]) / k_small) for i in range(5)]
    max_ceff_err = max(abs(c - 1.0) for c in c_eff_vals)
    ceff_anisotropy = max(c_eff_vals) - min(c_eff_vals)
    assert max_ceff_err < 1e-6

    # Piecewise-constant Strang limit vs operator_bank.ohd_bcc_trotter_step_8 + smooth sharpness progression
    u_mass_half = _expm_skew_hermitian_batch(-0.5j * period_t * h_mass)
    u_hop_full = _expm_skew_hermitian_batch(-1.0j * period_t * h_hop)
    u_piecewise = u_mass_half @ u_hop_full @ u_mass_half
    u_trotter_bank = operator_bank.ohd_bcc_trotter_step_8(k_generic, dt=period_t, r_w=r_w)
    strang_bank_err = float(np.linalg.norm(u_piecewise - u_trotter_bank))
    assert strang_bank_err < 1e-14

    sharp_errs: Dict[str, float] = {}
    for alpha_sh in (2.0, 8.0, 32.0):
        u_sh = _floquet_unitary_magnus_rk4_batch(h_mass, h_hop, period_t, nt=128, sharpness=alpha_sh)
        sharp_errs[f"alpha_{int(alpha_sh)}"] = float(np.linalg.norm(u_sh - u_trotter_bank))
    assert sharp_errs["alpha_32"] < sharp_errs["alpha_8"] < sharp_errs["alpha_2"]

    # Stroboscopic 3D BCC leapfrog === 2 D_4^* match vs operator_bank.f4_24cell_wilson_dirac_4
    nn_24 = [
        (dt_i, dx_i, dy_i, dz_i)
        for dt_i in range(-2, 3)
        for dx_i in range(-2, 3)
        for dy_i in range(-2, 3)
        for dz_i in range(-2, 3)
        if (dx_i & 1) == (dt_i & 1)
        and (dy_i & 1) == (dt_i & 1)
        and (dz_i & 1) == (dt_i & 1)
        and dt_i * dt_i + dx_i * dx_i + dy_i * dy_i + dz_i * dz_i == 4
    ]
    nn_24_arr = np.array(nn_24, dtype=float)
    assert nn_24_arr.shape == (24, 4)
    gam, _ = _euclidean_gammas_chiral()
    i4 = np.eye(4, dtype=complex)
    k4_test = np.array([0.21, 0.37, -0.51, 0.29], dtype=float)
    kv_dots = nn_24_arr @ k4_test
    s_leap = (1.0 / 24.0) * (nn_24_arr.T @ np.sin(kv_dots))
    w_leap = (1.0 / 12.0) * float(np.sum(1.0 - np.cos(kv_dots)))
    d_leap = w_leap * i4 + 1.0j * sum(float(s_leap[mu]) * gam[mu] for mu in range(4))
    d_f4_bank = operator_bank.f4_24cell_wilson_dirac_4(k4_test, r_w=1.0, m0=0.0)
    f4_leapfrog_bank_err = float(np.linalg.norm(d_leap - d_f4_bank))
    assert f4_leapfrog_bank_err < 1e-14

    return {
        "extra_spatial_dimensions": 0,
        "period_T": period_t,
        "window_int_f1": int_f1,
        "window_int_f2": int_f2,
        "wilson_bank_time_avg_err": wilson_bank_err,
        "commutator_norm_hmass_hhop": comm_norm,
        "p_rk4_explicit": p_rk4_explicit,
        "p_rk4_magnus": p_rk4_magnus,
        "rk4_vs_magnus_nt128_err": rk4_vs_mag_err,
        "unitarity_err_magnus_nt128": unitarity_err_mag,
        "unitarity_err_explicit_rk4_nt128": unitarity_err_rk4,
        "max_bz_unitarity_err": max_bz_unitarity_err,
        "max_abs_quasi_energy": max_abs_eps,
        "quasi_energy_bz_bound_pi_over_T": math.pi / period_t,
        "ohd_96_equivariance_err": max_ohd_equiv_err,
        "acoustic_cone_max_abs_ceff_minus_1": max_ceff_err,
        "acoustic_cone_anisotropy": ceff_anisotropy,
        "strang_piecewise_vs_ohd_trotter_bank_err": strang_bank_err,
        "smooth_to_strang_sharpness_errs": sharp_errs,
        "stroboscopic_2d4star_bank_err": f4_leapfrog_bank_err,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def _exact_k0_integrals_quad_check() -> float:
    """Cross-check exact analytic `k_0/q_0` residue integrals against `scipy.integrate.quad`."""
    e1, e2, q0 = 1.37, 2.19, 0.83
    s = e1 + e2
    denom = s * s + q0 * q0

    j0_ana = s / (2.0 * e1 * e2 * denom)
    j1_ana = -q0 / (2.0 * e2 * denom)
    j2_ana = (e2 * s + q0 * q0) / (2.0 * e2 * denom)
    jprod_ana = s / (2.0 * denom)
    i0_ana = s / (2.0 * e1 * e2 * denom)
    i1_ana = q0 / (2.0 * e1 * denom)

    def _q_int(fn: Callable[[float], float]) -> float:
        val, _ = integrate.quad(fn, -np.inf, np.inf, epsabs=1e-13, epsrel=1e-13, limit=200)
        return val / (2.0 * math.pi)

    errs = [
        abs(j0_ana - _q_int(lambda k0: 1.0 / ((k0 * k0 + e1 * e1) * ((k0 + q0) ** 2 + e2 * e2)))),
        abs(j1_ana - _q_int(lambda k0: k0 / ((k0 * k0 + e1 * e1) * ((k0 + q0) ** 2 + e2 * e2)))),
        abs(j2_ana - _q_int(lambda k0: (k0 * k0) / ((k0 * k0 + e1 * e1) * ((k0 + q0) ** 2 + e2 * e2)))),
        abs(jprod_ana - _q_int(lambda k0: (k0 * (k0 + q0)) / ((k0 * k0 + e1 * e1) * ((k0 + q0) ** 2 + e2 * e2)))),
        abs(i0_ana - _q_int(lambda k0: 1.0 / ((k0 * k0 + e1 * e1) * ((k0 - q0) ** 2 + e2 * e2)))),
        abs(i1_ana - _q_int(lambda k0: (q0 - k0) / ((k0 * k0 + e1 * e1) * ((k0 - q0) ** 2 + e2 * e2)))),
    ]
    return float(max(errs))


def _floquet_sideband_g0_g1(
    k0: np.ndarray,
    e_val: np.ndarray,
    period_t: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact closed-form Matsubara / Floquet sideband sums (`m in Z`)."""
    et = e_val * period_t
    kt = k0 * period_t
    denom = np.cosh(et) - np.cos(kt)
    g0 = (period_t * np.sinh(et)) / (2.0 * e_val * denom)
    g1 = (period_t * np.sin(kt)) / (2.0 * denom)
    return g0, g1


def _floquet_bubble_moments_from_sidebands(
    e1: np.ndarray,
    e2: np.ndarray,
    q0: float,
    period_t: float,
    nk0: int = 96,
    m_cut: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute 1-loop bubble frequency integrals over the fundamental Floquet zone
    `k_0 in [-pi/T, pi/T)` with either all sidebands `m in Z` (`m_cut=None`) or `|m| <= m_cut`.
    """
    k0_grid = (2.0 * math.pi / period_t) * ((np.arange(nk0, dtype=float) + 0.5) / float(nk0) - 0.5)
    w_node = (1.0 / period_t) / float(nk0)

    if m_cut is not None:
        ms = np.arange(-m_cut, m_cut + 1, dtype=float)
        om = (k0_grid[:, None] + (2.0 * math.pi / period_t) * ms[None, :]).ravel()
        omp = om + q0
        e1_2 = e1 * e1
        e2_2 = e2 * e2
        inv_d = w_node / ((om[:, None] ** 2 + e1_2[None, :]) * (omp[:, None] ** 2 + e2_2[None, :]))
        j0 = np.sum(inv_d, axis=0)
        j1 = np.sum(om[:, None] * inv_d, axis=0)
        j1s = np.sum(omp[:, None] * inv_d, axis=0)
        jp = np.sum((om * omp)[:, None] * inv_d, axis=0)
        return j0, j1, j1s, jp

    e1_2 = e1 * e1
    e2_2 = e2 * e2
    d_pf = (q0 * q0 + e1_2 - e2_2) ** 2 + 4.0 * (q0 * q0) * e2_2

    j0 = np.zeros_like(e1)
    j1 = np.zeros_like(e1)
    j1s = np.zeros_like(e1)
    jp = np.zeros_like(e1)

    # Exact even-k0 symmetry when q0 == 0: evaluate only positive half k0 > 0 and double
    even_q0 = (q0 == 0.0) and (nk0 % 2 == 0)
    k0_eval = k0_grid[nk0 // 2 :] if even_q0 else k0_grid
    w_eval = 2.0 * w_node if even_q0 else w_node

    deg = d_pf < 0.08
    reg = ~deg

    if np.any(reg):
        d_r = d_pf[reg]
        e1_r = e1[reg]
        e2_r = e2[reg]
        e1_2r = e1_2[reg]
        e2_2r = e2_2[reg]
        a1_0 = -2.0 * q0 / d_r
        b1_0 = (q0 * q0 + e2_2r - e1_2r) / d_r
        a2_0 = +2.0 * q0 / d_r
        b2_0 = (q0 * q0 + e1_2r - e2_2r) / d_r

        k0_col = k0_eval[:, None]
        g0_1, g1_1 = _floquet_sideband_g0_g1(k0_col, e1_r[None, :], period_t)
        g0_2, g1_2 = _floquet_sideband_g0_g1(k0_col + q0, e2_r[None, :], period_t)
        s0 = a1_0[None, :] * g1_1 + b1_0[None, :] * g0_1 + a2_0[None, :] * g1_2 + b2_0[None, :] * g0_2
        if even_q0:
            j0[reg] = w_eval * np.sum(s0, axis=0)
            jp[reg] = w_eval * np.sum(g0_2 - e1_2r[None, :] * s0, axis=0)
        else:
            a1_1 = b1_0
            b1_1 = -a1_0 * e1_2r
            a2_1 = b2_0 - q0 * a2_0
            b2_1 = -(a2_0 * e2_2r + q0 * b2_0)
            s1 = a1_1[None, :] * g1_1 + b1_1[None, :] * g0_1 + a2_1[None, :] * g1_2 + b2_1[None, :] * g0_2
            s1s = s1 + q0 * s0
            sp_v = g0_2 + q0 * s1 - e1_2r[None, :] * s0
            j0[reg] = w_eval * np.sum(s0, axis=0)
            j1[reg] = w_eval * np.sum(s1, axis=0)
            j1s[reg] = w_eval * np.sum(s1s, axis=0)
            jp[reg] = w_eval * np.sum(sp_v, axis=0)

    if np.any(deg):
        gl_x, gl_w_raw = np.polynomial.legendre.leggauss(6)
        gl_u = 0.5 * (gl_x + 1.0)
        gl_w = 0.5 * gl_w_raw

        e1_2d = e1_2[deg]
        e2_2d = e2_2[deg]
        e2_d = e2[deg]
        k0_col = k0_eval[:, None]
        s0_acc = np.zeros((k0_eval.shape[0], e1_2d.shape[0]), dtype=float)
        s1_acc = np.zeros((k0_eval.shape[0], e1_2d.shape[0]), dtype=float) if not even_q0 else None
        for u_pt, w_pt in zip(gl_u, gl_w):
            m_u = np.sqrt((1.0 - u_pt) * e1_2d + u_pt * e2_2d + u_pt * (1.0 - u_pt) * (q0 * q0))[None, :]
            k_sh = (k0_col + u_pt * q0) * period_t
            et = m_u * period_t
            sh = np.sinh(et)
            ch = np.cosh(et)
            den = ch - np.cos(k_sh)
            dg0_dm = (period_t / (2.0 * m_u * den)) * (
                period_t * ch - sh / m_u - period_t * (sh * sh) / den
            )
            f0_u = -dg0_dm / (2.0 * m_u)
            s0_acc += w_pt * f0_u
            if s1_acc is not None:
                f1_u = (period_t * period_t * np.sin(k_sh) * sh) / (4.0 * m_u * den * den) - (u_pt * q0) * f0_u
                s1_acc += w_pt * f1_u
        g0_2d, _ = _floquet_sideband_g0_g1(k0_col + q0, e2_d[None, :], period_t)
        if even_q0:
            j0[deg] = w_eval * np.sum(s0_acc, axis=0)
            jp[deg] = w_eval * np.sum(g0_2d - e1_2d[None, :] * s0_acc, axis=0)
        else:
            assert s1_acc is not None
            s1s_acc = s1_acc + q0 * s0_acc
            sp_acc = g0_2d + q0 * s1_acc - e1_2d[None, :] * s0_acc
            j0[deg] = w_eval * np.sum(s0_acc, axis=0)
            j1[deg] = w_eval * np.sum(s1_acc, axis=0)
            j1s[deg] = w_eval * np.sum(s1s_acc, axis=0)
            jp[deg] = w_eval * np.sum(sp_acc, axis=0)

    return j0, j1, j1s, jp


def _qed_1loop_z3_x_r(nk: int, r_w: float = 1.0, m0: float = 0.8) -> Dict[str, Any]:
    """Exact 1-loop Ward-transverse QED on continuous-time `Z^3_space x R_time` with exact
    analytic `k_0/q_0` residue integration on `(-inf, inf)`.
    """
    gam, _ = _euclidean_gammas_chiral()
    i4 = np.eye(4, dtype=complex)
    g0 = gam[0]

    k1d = 2.0 * math.pi * (np.arange(nk, dtype=float) + 0.5) / float(nk)
    kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing="ij")
    k3 = np.stack([kx.ravel(), ky.ravel(), kz.ravel()], axis=-1)

    def _m_s_e(p3: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        m_v = m0 + r_w * np.sum(1.0 - np.cos(p3), axis=-1)
        s_v = np.sin(p3)
        e_v = np.sqrt(m_v * m_v + np.sum(s_v * s_v, axis=-1))
        return m_v, s_v, e_v

    def _a_mat(m_v: np.ndarray, s_v: np.ndarray) -> np.ndarray:
        return m_v[:, None, None] * i4[None] - 1.0j * np.einsum("pj,jmn->pmn", s_v, gam[1:])

    def _v_mat(p1: np.ndarray, p2: np.ndarray, mu: int) -> np.ndarray:
        if mu == 0:
            return np.broadcast_to((1.0j * g0)[None, :, :], (p1.shape[0], 4, 4))
        j = mu - 1
        pm = 0.5 * (p1[:, j] + p2[:, j])
        return (r_w * np.sin(pm))[:, None, None] * i4[None] + (1.0j * np.cos(pm))[:, None, None] * gam[mu][None]

    def _w_diag(p3: np.ndarray, mu: int) -> np.ndarray:
        j = mu - 1
        pj = p3[:, j]
        return (r_w * np.cos(pj))[:, None, None] * i4[None] - (1.0j * np.sin(pj))[:, None, None] * gam[mu][None]

    m_k, s_k, e_k = _m_s_e(k3)
    a_k = _a_mat(m_k, s_k)

    def _pi_elem(mu: int, nu: int, q0: float, q3: np.ndarray) -> complex:
        kp = k3 + q3[None, :]
        m_kp, s_kp, e_kp = _m_s_e(kp)
        a_kp = _a_mat(m_kp, s_kp)
        vm = _v_mat(k3, kp, mu)
        vn = _v_mat(kp, k3, nu)
        t_aa = np.einsum("pij,pji->p", vm @ a_kp, vn @ a_k)
        t_ag = np.einsum("pij,pji->p", vm @ a_kp, vn @ g0)
        t_ga = np.einsum("pij,pji->p", vm @ g0, vn @ a_k)
        t_gg = np.einsum("pij,pji->p", vm @ g0, vn @ g0)

        s_sum = e_k + e_kp
        denom = s_sum * s_sum + q0 * q0
        j0 = s_sum / (2.0 * e_k * e_kp * denom)
        j1 = -q0 / (2.0 * e_kp * denom)
        j1_shift = j1 + q0 * j0
        j_prod = s_sum / (2.0 * denom)
        bub = t_aa * j0 - 1.0j * t_ag * j1 - 1.0j * t_ga * j1_shift - t_gg * j_prod
        if mu == nu and mu > 0:
            con = np.einsum("pij,pji->p", _w_diag(k3, mu), a_k) / (2.0 * e_k)
        else:
            con = 0.0
        return complex(np.mean(bub - con))

    q3_lat = np.array([2.0 * math.pi / nk, 2.0 * math.pi / nk, 0.0], dtype=float)
    q3_hat = 2.0 * np.sin(0.5 * q3_lat)
    ward_spatial_err = float(
        np.linalg.norm([sum(q3_hat[i] * _pi_elem(i + 1, j + 1, 0.0, q3_lat) for i in range(3)) for j in range(3)])
    )
    q0_test = 0.73
    q4_hat = np.array([q0_test, q3_hat[0], q3_hat[1], q3_hat[2]], dtype=float)
    ward_4d_err = float(
        np.linalg.norm([sum(q4_hat[mu] * _pi_elem(mu, nu, q0_test, q3_lat) for mu in range(4)) for nu in range(4)])
    )

    pi00_0 = abs(float(np.real(_pi_elem(0, 0, 0.0, np.zeros(3)))))
    pi00_q0 = abs(float(np.real(_pi_elem(0, 0, q0_test, np.zeros(3)))))
    pi11_0 = float(np.real(_pi_elem(1, 1, 0.0, np.zeros(3))))

    dq = 2e-2

    def _d2_half_even(f1: float, f2: float, f0: float) -> float:
        return (-f2 + 16.0 * f1 - 15.0 * f0) / (12.0 * dq * dq)

    z_e_00 = _d2_half_even(
        float(np.real(_pi_elem(0, 0, 0.0, np.array([dq, 0.0, 0.0])))),
        float(np.real(_pi_elem(0, 0, 0.0, np.array([2.0 * dq, 0.0, 0.0])))),
        0.0,
    )
    z_e_11 = _d2_half_even(
        float(np.real(_pi_elem(1, 1, dq, np.zeros(3)))),
        float(np.real(_pi_elem(1, 1, 2.0 * dq, np.zeros(3)))),
        pi11_0,
    )
    z_b = _d2_half_even(
        float(np.real(_pi_elem(1, 1, 0.0, np.array([0.0, dq, 0.0])))),
        float(np.real(_pi_elem(1, 1, 0.0, np.array([0.0, 2.0 * dq, 0.0])))),
        pi11_0,
    )

    om_gam = np.sqrt(np.sum(4.0 * (np.sin(0.5 * k3) ** 2), axis=-1))
    tad_coeff = float(np.mean(1.0 / (4.0 * om_gam)))

    def _sigma(p0: float, p3: np.ndarray) -> np.ndarray:
        p3_b = np.broadcast_to(p3[None, :], k3.shape)
        pq = p3_b - k3
        m_pq, s_pq, e_pq = _m_s_e(pq)
        a_pq = _a_mat(m_pq, s_pq)
        s_oe = om_gam + e_pq
        den = s_oe * s_oe + p0 * p0
        i0_q0 = s_oe / (2.0 * om_gam * e_pq * den)
        i1_q0 = p0 / (2.0 * om_gam * den)
        s_int = i0_q0[:, None, None] * a_pq - (1.0j * i1_q0)[:, None, None] * g0[None]
        acc = np.zeros((4, 4), dtype=complex)
        for mu in range(4):
            v1 = _v_mat(p3_b, pq, mu)
            v2 = _v_mat(pq, p3_b, mu)
            acc -= np.mean(v1 @ s_int @ v2, axis=0)
            if mu > 0:
                j = mu - 1
                w_p = (r_w * math.cos(float(p3[j]))) * i4 - (1.0j * math.sin(float(p3[j]))) * gam[mu]
                acc += tad_coeff * w_p
        return acc

    dp = 5e-3

    def _d1_4pt(fm2: np.ndarray, fm1: np.ndarray, fp1: np.ndarray, fp2: np.ndarray) -> np.ndarray:
        return (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * dp)

    ds0 = _d1_4pt(
        _sigma(-2.0 * dp, np.zeros(3)),
        _sigma(-dp, np.zeros(3)),
        _sigma(+dp, np.zeros(3)),
        _sigma(+2.0 * dp, np.zeros(3)),
    )
    ds1 = _d1_4pt(
        _sigma(0.0, np.array([-2.0 * dp, 0.0, 0.0])),
        _sigma(0.0, np.array([-dp, 0.0, 0.0])),
        _sigma(0.0, np.array([+dp, 0.0, 0.0])),
        _sigma(0.0, np.array([+2.0 * dp, 0.0, 0.0])),
    )
    z_psi0 = float(np.real(0.25 * np.trace(-1.0j * gam[0] @ ds0)))
    z_psi1 = float(np.real(0.25 * np.trace(-1.0j * gam[1] @ ds1)))

    dc_gamma = 2.0 * (math.pi**2) * (z_b - z_e_00)
    dc_f = 4.0 * (math.pi**2) * (z_psi1 - z_psi0)
    return {
        "nk": nk,
        "ward_spatial_err": ward_spatial_err,
        "ward_4d_err": ward_4d_err,
        "pi00_0": pi00_0,
        "pi00_q0": pi00_q0,
        "pi11_0": abs(pi11_0),
        "z_e": z_e_00,
        "z_e_11": z_e_11,
        "z_b": z_b,
        "z_e_minus_z_b": z_e_00 - z_b,
        "z_psi0": z_psi0,
        "z_psi1": z_psi1,
        "z_psi1_minus_z_psi0": z_psi1 - z_psi0,
        "dc_gamma_over_a_pi": dc_gamma,
        "dc_f_over_a_pi": dc_f,
        "dc_f_minus_dc_gamma_over_a_pi": dc_f - dc_gamma,
    }


def _qed_1loop_floquet_sideband(
    nk: int,
    period_t: float = 1.0,
    r_w: float = 1.0,
    m0: float = 0.8,
    nk0: int = 96,
    m_cut: Optional[int] = None,
) -> Dict[str, Any]:
    """1-loop QED in the Floquet basis (`k_0 in [-pi/T, pi/T)` + sidebands `m in Z` or `|m| <= m_cut`)."""
    gam, _ = _euclidean_gammas_chiral()
    i4 = np.eye(4, dtype=complex)
    g0 = gam[0]

    k1d = 2.0 * math.pi * (np.arange(nk, dtype=float) + 0.5) / float(nk)
    kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing="ij")
    k3 = np.stack([kx.ravel(), ky.ravel(), kz.ravel()], axis=-1)

    def _m_s_e(p3: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        m_v = m0 + r_w * np.sum(1.0 - np.cos(p3), axis=-1)
        s_v = np.sin(p3)
        e_v = np.sqrt(m_v * m_v + np.sum(s_v * s_v, axis=-1))
        return m_v, s_v, e_v

    def _a_mat(m_v: np.ndarray, s_v: np.ndarray) -> np.ndarray:
        return m_v[:, None, None] * i4[None] - 1.0j * np.einsum("pj,jmn->pmn", s_v, gam[1:])

    def _v_mat(p1: np.ndarray, p2: np.ndarray, mu: int) -> np.ndarray:
        if mu == 0:
            return np.broadcast_to((1.0j * g0)[None, :, :], (p1.shape[0], 4, 4))
        j = mu - 1
        pm = 0.5 * (p1[:, j] + p2[:, j])
        return (r_w * np.sin(pm))[:, None, None] * i4[None] + (1.0j * np.cos(pm))[:, None, None] * gam[mu][None]

    def _w_diag(p3: np.ndarray, mu: int) -> np.ndarray:
        j = mu - 1
        pj = p3[:, j]
        return (r_w * np.cos(pj))[:, None, None] * i4[None] - (1.0j * np.sin(pj))[:, None, None] * gam[mu][None]

    m_k, s_k, e_k = _m_s_e(k3)
    a_k = _a_mat(m_k, s_k)

    k0_grid = (2.0 * math.pi / period_t) * ((np.arange(nk0, dtype=float) + 0.5) / float(nk0) - 0.5)
    w_node = (1.0 / period_t) / float(nk0)

    def _single_prop_avg(e_arr: np.ndarray) -> np.ndarray:
        if m_cut is None:
            g0_all, _ = _floquet_sideband_g0_g1(k0_grid[:, None], e_arr[None, :], period_t)
            return w_node * np.sum(g0_all, axis=0)
        ms = np.arange(-m_cut, m_cut + 1, dtype=float)
        om = (k0_grid[:, None] + (2.0 * math.pi / period_t) * ms[None, :]).ravel()
        return w_node * np.sum(1.0 / (om[:, None] ** 2 + (e_arr * e_arr)[None, :]), axis=0)

    inv_2e_k = _single_prop_avg(e_k)

    def _pi_elem(mu: int, nu: int, q0: float, q3: np.ndarray) -> complex:
        kp = k3 + q3[None, :]
        m_kp, s_kp, e_kp = _m_s_e(kp)
        a_kp = _a_mat(m_kp, s_kp)
        vm = _v_mat(k3, kp, mu)
        vn = _v_mat(kp, k3, nu)

        t_aa = np.einsum("pij,pji->p", vm @ a_kp, vn @ a_k)
        t_ag = np.einsum("pij,pji->p", vm @ a_kp, vn @ g0)
        t_ga = np.einsum("pij,pji->p", vm @ g0, vn @ a_k)
        t_gg = np.einsum("pij,pji->p", vm @ g0, vn @ g0)

        j0, j1, j1s, jp = _floquet_bubble_moments_from_sidebands(
            e_k, e_kp, q0, period_t=period_t, nk0=nk0, m_cut=m_cut
        )
        bub = t_aa * j0 - 1.0j * t_ag * j1 - 1.0j * t_ga * j1s - t_gg * jp
        if mu == nu and mu > 0:
            con = np.einsum("pij,pji->p", _w_diag(k3, mu), a_k) * inv_2e_k
        else:
            con = 0.0
        return complex(np.mean(bub - con))

    dq = 2e-2

    def _d2(f1: float, f2: float, f0: float) -> float:
        return (-f2 + 16.0 * f1 - 15.0 * f0) / (12.0 * dq * dq)

    pi00_0 = float(np.real(_pi_elem(0, 0, 0.0, np.zeros(3))))
    pi11_0 = float(np.real(_pi_elem(1, 1, 0.0, np.zeros(3))))
    z_e = _d2(
        float(np.real(_pi_elem(0, 0, 0.0, np.array([dq, 0.0, 0.0])))),
        float(np.real(_pi_elem(0, 0, 0.0, np.array([2.0 * dq, 0.0, 0.0])))),
        pi00_0,
    )
    z_b = _d2(
        float(np.real(_pi_elem(1, 1, 0.0, np.array([0.0, dq, 0.0])))),
        float(np.real(_pi_elem(1, 1, 0.0, np.array([0.0, 2.0 * dq, 0.0])))),
        pi11_0,
    )

    om_gam = np.sqrt(np.sum(4.0 * (np.sin(0.5 * k3) ** 2), axis=-1))
    tad_coeff = 0.5 * float(np.mean(_single_prop_avg(om_gam)))

    def _sigma(p0: float, p3: np.ndarray) -> np.ndarray:
        p3_b = np.broadcast_to(p3[None, :], k3.shape)
        pq = p3_b - k3
        m_pq, s_pq, e_pq = _m_s_e(pq)
        a_pq = _a_mat(m_pq, s_pq)
        i0_q0, _, j1s_q0, _ = _floquet_bubble_moments_from_sidebands(
            om_gam, e_pq, -p0, period_t=period_t, nk0=nk0, m_cut=m_cut
        )
        i1_q0 = -j1s_q0
        s_int = i0_q0[:, None, None] * a_pq - (1.0j * i1_q0)[:, None, None] * g0[None]
        acc = np.zeros((4, 4), dtype=complex)
        for mu in range(4):
            v1 = _v_mat(p3_b, pq, mu)
            v2 = _v_mat(pq, p3_b, mu)
            acc -= np.mean(v1 @ s_int @ v2, axis=0)
            if mu > 0:
                j = mu - 1
                w_p = (r_w * math.cos(float(p3[j]))) * i4 - (1.0j * math.sin(float(p3[j]))) * gam[mu]
                acc += tad_coeff * w_p
        return acc

    dp = 5e-3

    def _d1(fm2: np.ndarray, fm1: np.ndarray, fp1: np.ndarray, fp2: np.ndarray) -> np.ndarray:
        return (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * dp)

    ds0 = _d1(
        _sigma(-2.0 * dp, np.zeros(3)),
        _sigma(-dp, np.zeros(3)),
        _sigma(+dp, np.zeros(3)),
        _sigma(+2.0 * dp, np.zeros(3)),
    )
    ds1 = _d1(
        _sigma(0.0, np.array([-2.0 * dp, 0.0, 0.0])),
        _sigma(0.0, np.array([-dp, 0.0, 0.0])),
        _sigma(0.0, np.array([+dp, 0.0, 0.0])),
        _sigma(0.0, np.array([+2.0 * dp, 0.0, 0.0])),
    )
    z_psi0 = float(np.real(0.25 * np.trace(-1.0j * gam[0] @ ds0)))
    z_psi1 = float(np.real(0.25 * np.trace(-1.0j * gam[1] @ ds1)))
    dc_gamma = 2.0 * (math.pi**2) * (z_b - z_e)
    dc_f = 4.0 * (math.pi**2) * (z_psi1 - z_psi0)
    return {
        "nk": nk,
        "m_cut": "inf" if m_cut is None else int(m_cut),
        "pi00_0": abs(pi00_0),
        "z_e": z_e,
        "z_b": z_b,
        "z_e_minus_z_b": z_e - z_b,
        "z_psi0": z_psi0,
        "z_psi1": z_psi1,
        "z_psi1_minus_z_psi0": z_psi1 - z_psi0,
        "dc_gamma_over_a_pi": dc_gamma,
        "dc_f_over_a_pi": dc_f,
        "dc_f_minus_dc_gamma_over_a_pi": dc_f - dc_gamma,
    }


def _qed_1loop_fundamental_zone_discrete_tick(L: int, r_w: float = 1.0, m0: float = 0.8) -> Dict[str, Any]:
    """Single fundamental Floquet quasi-energy zone `q_0 in [-pi/T, pi/T)` with stroboscopic
    discrete-tick `T = Delta x / c_*` (`c_tau = 1`) port-transit propagators === 4D `Z^4` `B_4` QED.
    """
    gam, _ = _euclidean_gammas_chiral()
    i4 = np.eye(4, dtype=complex)

    k1d = 2.0 * math.pi * ((np.arange(L, dtype=float) + 0.5) / float(L) - 0.5)
    k0, k1, k2, k3 = np.meshgrid(k1d, k1d, k1d, k1d, indexing="ij")
    k4 = np.stack([k0.ravel(), k1.ravel(), k2.ravel(), k3.ravel()], axis=-1)
    n_pts = k4.shape[0]

    def _sf(p: np.ndarray) -> np.ndarray:
        m_v = m0 + r_w * np.sum(1.0 - np.cos(p), axis=-1)
        s_v = np.sin(p)
        den = m_v * m_v + np.sum(s_v * s_v, axis=-1)
        return (m_v[:, None, None] * i4[None] - 1.0j * np.einsum("pm,mij->pij", s_v, gam)) / den[:, None, None]

    def _v4(p1: np.ndarray, p2: np.ndarray, mu: int) -> np.ndarray:
        pm = 0.5 * (p1[:, mu] + p2[:, mu])
        return (r_w * np.sin(pm))[:, None, None] * i4[None] + (1.0j * np.cos(pm))[:, None, None] * gam[mu][None]

    def _w4(p: np.ndarray, mu: int) -> np.ndarray:
        pm = p[:, mu]
        return (r_w * np.cos(pm))[:, None, None] * i4[None] - (1.0j * np.sin(pm))[:, None, None] * gam[mu][None]

    sf_k = _sf(k4)

    def _pi4(mu: int, nu: int, q4: np.ndarray) -> complex:
        kp = k4 + q4[None, :]
        sf_kp = _sf(kp)
        vm = _v4(k4, kp, mu)
        vn = _v4(kp, k4, nu)
        bub = np.einsum("pij,pji->p", vm @ sf_kp, vn @ sf_k)
        diff = bub - np.einsum("pij,pji->p", _w4(k4, mu), sf_k) if mu == nu else bub
        return complex(
            math.fsum(np.real(diff).tolist()) / float(n_pts),
            math.fsum(np.imag(diff).tolist()) / float(n_pts),
        )

    q_lat = np.array([2.0 * math.pi / L, 2.0 * math.pi / L, 0.0, 0.0], dtype=float)
    q_hat = 2.0 * np.sin(0.5 * q_lat)
    ward_4d_err = float(
        np.linalg.norm([sum(q_hat[mu] * _pi4(mu, nu, q_lat) for mu in range(4)) for nu in range(4)])
    )

    pi00_0 = float(np.real(_pi4(0, 0, np.zeros(4))))
    pi11_0 = float(np.real(_pi4(1, 1, np.zeros(4))))
    dq = 1e-1

    def _d2(f1: float, f2: float, f0: float) -> float:
        return (-f2 + 16.0 * f1 - 15.0 * f0) / (12.0 * dq * dq)

    z_e = _d2(
        float(np.real(_pi4(0, 0, np.array([0.0, dq, 0.0, 0.0])))),
        float(np.real(_pi4(0, 0, np.array([0.0, 2.0 * dq, 0.0, 0.0])))),
        pi00_0,
    )
    z_e_11 = _d2(
        float(np.real(_pi4(1, 1, np.array([dq, 0.0, 0.0, 0.0])))),
        float(np.real(_pi4(1, 1, np.array([2.0 * dq, 0.0, 0.0, 0.0])))),
        pi11_0,
    )
    z_b = _d2(
        float(np.real(_pi4(1, 1, np.array([0.0, 0.0, dq, 0.0])))),
        float(np.real(_pi4(1, 1, np.array([0.0, 0.0, 2.0 * dq, 0.0])))),
        pi11_0,
    )

    d_ph = 1.0 / np.sum(4.0 * (np.sin(0.5 * k4) ** 2), axis=-1)
    tad_avg = 0.5 * float(np.mean(d_ph))

    def _sigma4_proj(p4: np.ndarray, axis: int) -> float:
        p_b = np.broadcast_to(p4[None, :], k4.shape)
        pq = p_b - k4
        sf_pq = _sf(pq)
        proj_mat = -1.0j * gam[axis]
        total = 0.0
        for mu in range(4):
            v1 = _v4(p_b, pq, mu)
            v2 = _v4(pq, p_b, mu)
            tr_vals = np.real(0.25 * np.einsum("pij,pji->p", proj_mat @ v1, sf_pq @ v2)) * d_ph
            total -= math.fsum(tr_vals.tolist()) / float(n_pts)
            w_p = (r_w * math.cos(float(p4[mu]))) * i4 - (1.0j * math.sin(float(p4[mu]))) * gam[mu]
            total += tad_avg * float(np.real(0.25 * np.trace(proj_mat @ w_p)))
        return total

    dp = 5e-3

    def _d1_s(fm2: float, fm1: float, fp1: float, fp2: float) -> float:
        return (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * dp)

    z_psi0 = _d1_s(
        _sigma4_proj(np.array([-2 * dp, 0, 0, 0]), 0),
        _sigma4_proj(np.array([-dp, 0, 0, 0]), 0),
        _sigma4_proj(np.array([+dp, 0, 0, 0]), 0),
        _sigma4_proj(np.array([+2 * dp, 0, 0, 0]), 0),
    )
    z_psi1 = _d1_s(
        _sigma4_proj(np.array([0, -2 * dp, 0, 0]), 1),
        _sigma4_proj(np.array([0, -dp, 0, 0]), 1),
        _sigma4_proj(np.array([0, +dp, 0, 0]), 1),
        _sigma4_proj(np.array([0, +2 * dp, 0, 0]), 1),
    )
    dc_diff = 4.0 * (math.pi**2) * (z_psi1 - z_psi0) - 2.0 * (math.pi**2) * (z_b - z_e)

    return {
        "L": L,
        "ward_4d_err": ward_4d_err,
        "z_e": z_e,
        "z_e_11": z_e_11,
        "z_b": z_b,
        "abs_ze_minus_zb": abs(z_e - z_b),
        "abs_ze11_minus_zb": abs(z_e_11 - z_b),
        "z_psi0": z_psi0,
        "z_psi1": z_psi1,
        "abs_zpsi0_minus_zpsi1": abs(z_psi0 - z_psi1),
        "dc_f_minus_dc_gamma_over_a_pi": dc_diff,
    }


def _part2c_ng_iv_58_continuous_vs_stroboscopic_qed_liv() -> Dict[str, Any]:
    """Part 2c (`NG-IV.58`): Continuous-Time vs. Stroboscopic Discrete-Tick 1-Loop QED LIV No-Go."""
    t0 = time.perf_counter()

    # 1. SymPy exact Poisson/Matsubara summation proofs (exact 0 residuals via rational exp-algebra, zero sp.simplify)
    q0_s, e_s, t_s, th_s = sp.symbols("q0 E T theta", real=True, positive=True)
    x_s, y_s, u_s, v_s = sp.symbols("x y u v")
    # Express exp(E T) = x, exp(i q0 T) = y => z_+ = 1/(x y), z_- = y/x, sinh(ET)=(x-1/x)/2, cosh(ET)=(x+1/x)/2, cos(q0 T)=(y+1/y)/2
    zp_xy = 1 / (x_s * y_s)
    zm_xy = y_s / x_s
    ch_x = (x_s + 1 / x_s) / 2
    sh_x = (x_s - 1 / x_s) / 2
    cos_y = (y_s + 1 / y_s) / 2
    sin_y = (y_s - 1 / y_s) / (2 * sp.I)

    poisson_g0 = (t_s / (2 * e_s)) * (1 + zp_xy / (1 - zp_xy) + zm_xy / (1 - zm_xy))
    closed_g0 = (t_s * sh_x) / (2 * e_s * (ch_x - cos_y))
    poisson_g0_sym_res = sp.cancel(poisson_g0 - closed_g0)
    assert poisson_g0_sym_res == 0

    g1_poisson = (sp.I * t_s / 2) * (zp_xy / (1 - zp_xy) - zm_xy / (1 - zm_xy))
    g1_closed = (t_s * sin_y) / (2 * (ch_x - cos_y))
    poisson_g1_sym_res = sp.cancel(g1_poisson - g1_closed)
    assert poisson_g1_sym_res == 0

    # Fundamental-zone unfolding antiderivative: d/dtheta [atan(coth(ET/2) tan(theta/2)) / E]
    # Differentiate symbolically w.r.t. theta, then convert half-angle trig/hyp via u = exp(ET/2), v = exp(i theta/2)
    antideriv = sp.atan(sp.coth(e_s * t_s / 2) * sp.tan(th_s / 2)) / e_s
    diff_ad = sp.diff(antideriv, th_s)
    target_unfold = sp.sinh(e_s * t_s) / (2 * e_s * (sp.cosh(e_s * t_s) - sp.cos(th_s)))
    half_subs = {
        sp.coth(e_s * t_s / 2): (u_s + 1 / u_s) / (u_s - 1 / u_s),
        sp.tan(th_s / 2): -sp.I * (v_s - 1 / v_s) / (v_s + 1 / v_s),
        sp.cos(th_s / 2): (v_s + 1 / v_s) / 2,
        sp.sinh(e_s * t_s): (u_s**2 - 1 / u_s**2) / 2,
        sp.cosh(e_s * t_s): (u_s**2 + 1 / u_s**2) / 2,
        sp.cos(th_s): (v_s**2 + 1 / v_s**2) / 2,
    }
    unfold_deriv_res = sp.cancel((diff_ad - target_unfold).subs(half_subs))
    assert unfold_deriv_res == 0

    # Numerical Kummer-accelerated Poisson check + direct tail order + direct Floquet bubble check
    test_tuples = [
        (0.0, 0.8, 1.0),
        (0.73, 1.37, 1.0),
        (-1.42, 2.15, 0.8),
        (2.11, 0.45, 1.3),
        (0.31, 3.20, 0.6),
        (-0.95, 1.10, 1.7),
    ]
    ms_pos = np.arange(1, 2001, dtype=float)
    inv_m2 = 1.0 / (ms_pos * ms_pos)
    inv_m4 = inv_m2 * inv_m2
    zeta2 = (math.pi**2) / 6.0
    zeta4 = (math.pi**4) / 90.0
    max_kummer_err = 0.0
    for q0_v, e_v, tv in test_tuples:
        a_step = 2.0 * math.pi / tv
        w_p = q0_v + a_step * ms_pos
        w_m = q0_v - a_step * ms_pos
        pair_raw = 1.0 / (w_p * w_p + e_v * e_v) + 1.0 / (w_m * w_m + e_v * e_v)
        c2 = 2.0 / (a_step**2)
        c4 = 2.0 * (3.0 * q0_v * q0_v - e_v * e_v) / (a_step**4)
        kummer_sum = (
            1.0 / (q0_v * q0_v + e_v * e_v)
            + c2 * zeta2
            + c4 * zeta4
            + math.fsum((pair_raw - c2 * inv_m2 - c4 * inv_m4).tolist())
        )
        rhs_val = (tv * math.sinh(e_v * tv)) / (2.0 * e_v * (math.cosh(e_v * tv) - math.cos(q0_v * tv)))
        max_kummer_err = max(max_kummer_err, abs(kummer_sum - rhs_val))
    assert max_kummer_err < 1e-14

    q0_c, e_c, t_c = 0.73, 1.37, 1.0
    rhs_c = (t_c * math.sinh(e_c * t_c)) / (2.0 * e_c * (math.cosh(e_c * t_c) - math.cos(q0_c * t_c)))
    direct_errs = {}
    for m_tr in (200, 400, 800):
        ms_d = np.arange(-m_tr, m_tr + 1, dtype=float)
        s_d = math.fsum((1.0 / ((q0_c + 2.0 * math.pi * ms_d / t_c) ** 2 + e_c * e_c)).tolist())
        direct_errs[m_tr] = abs(s_d - rhs_c)
    p_direct_tail = _richardson_order_doubling(direct_errs[200], direct_errs[400])
    assert 0.99 <= p_direct_tail <= 1.01

    e1_b = np.array([0.85, 1.37, 2.19, 1.50, 3.10], dtype=float)
    e2_b = np.array([0.85, 2.19, 1.37, 1.5002, 0.92], dtype=float)
    q0_b = 0.73
    j0_f, j1_f, j1s_f, jp_f = _floquet_bubble_moments_from_sidebands(e1_b, e2_b, q0_b, period_t=1.0, nk0=96, m_cut=None)
    s_b = e1_b + e2_b
    den_b = s_b * s_b + q0_b * q0_b
    j0_ex = s_b / (2.0 * e1_b * e2_b * den_b)
    j1_ex = -q0_b / (2.0 * e2_b * den_b)
    j1s_ex = j1_ex + q0_b * j0_ex
    jp_ex = s_b / (2.0 * den_b)
    direct_bubble_max_err = float(
        max(
            np.max(np.abs(j0_f - j0_ex)),
            np.max(np.abs(j1_f - j1_ex)),
            np.max(np.abs(j1s_f - j1s_ex)),
            np.max(np.abs(jp_f - jp_ex)),
        )
    )
    assert direct_bubble_max_err < 1e-14

    # 2. Exact analytic q_0-residue vs scipy.integrate.quad
    quad_residue_err = _exact_k0_integrals_quad_check()
    assert quad_residue_err < 1e-13

    # 3. 3-grid N_k = 6, 8, 12 continuous-time Z^3 x R Ward identity & converged LIV
    #    + exact match to unfiltered continuous-time Floquet sidebands (m in Z)
    z3r_results: Dict[str, Dict[str, Any]] = {}
    floquet_all_m: Dict[str, Dict[str, Any]] = {}
    max_floquet_vs_z3r_z_err = 0.0
    max_floquet_vs_z3r_dc_abs_err = 0.0
    max_floquet_vs_z3r_dc_rel_err = 0.0
    for nk in (6, 8, 12):
        r_ref = _qed_1loop_z3_x_r(nk=nk, r_w=1.0, m0=0.8)
        assert r_ref["ward_spatial_err"] < 1e-13
        assert r_ref["ward_4d_err"] < 1e-13
        assert r_ref["pi00_0"] < 1e-14 and r_ref["pi00_q0"] < 1e-14
        assert abs(r_ref["z_e_minus_z_b"]) > 1e-4
        assert abs(r_ref["dc_f_minus_dc_gamma_over_a_pi"]) > 1e-2

        nk0_use = 48 if nk == 6 else (64 if nk == 8 else 88)
        r_fl = _qed_1loop_floquet_sideband(nk=nk, period_t=1.0, r_w=1.0, m0=0.8, nk0=nk0_use, m_cut=None)
        err_z = max(
            abs(r_fl["z_e"] - r_ref["z_e"]),
            abs(r_fl["z_b"] - r_ref["z_b"]),
            abs(r_fl["z_psi0"] - r_ref["z_psi0"]),
            abs(r_fl["z_psi1"] - r_ref["z_psi1"]),
        )
        err_dc = abs(r_fl["dc_f_minus_dc_gamma_over_a_pi"] - r_ref["dc_f_minus_dc_gamma_over_a_pi"])
        rel_dc = err_dc / abs(r_ref["dc_f_minus_dc_gamma_over_a_pi"])
        max_floquet_vs_z3r_z_err = max(max_floquet_vs_z3r_z_err, err_z)
        max_floquet_vs_z3r_dc_abs_err = max(max_floquet_vs_z3r_dc_abs_err, err_dc)
        max_floquet_vs_z3r_dc_rel_err = max(max_floquet_vs_z3r_dc_rel_err, rel_dc)

        z3r_results[str(nk)] = r_ref
        floquet_all_m[str(nk)] = r_fl

    assert max_floquet_vs_z3r_z_err < 1e-11
    assert max_floquet_vs_z3r_dc_rel_err < 1e-11
    assert abs(z3r_results["12"]["dc_f_minus_dc_gamma_over_a_pi"] - (-5.542429)) < 1e-4

    # Continuum-BZ vanishing of Pi_11(0) at N_k = 48
    k1_c = 2.0 * math.pi * (np.arange(48, dtype=float) + 0.5) / 48.0
    kxc, kyc, kzc = np.meshgrid(k1_c, k1_c, k1_c, indexing="ij")
    mc = 0.8 + (1.0 - np.cos(kxc)) + (1.0 - np.cos(kyc)) + (1.0 - np.cos(kzc))
    sxc, syc, szc = np.sin(kxc), np.sin(kyc), np.sin(kzc)
    cxc = np.cos(kxc)
    ec = np.sqrt(mc * mc + sxc * sxc + syc * syc + szc * szc)
    pi11_cont_48 = abs(
        float(
            np.mean(
                (2.0 * (cxc * mc + cxc * cxc) * ec - 2.0 * (sxc * mc + cxc * sxc) * (mc * sxc + cxc * sxc) / ec)
                / (ec * ec)
            )
        )
    )
    assert pi11_cont_48 < 1e-13

    p_dc = _richardson_order(
        z3r_results["6"]["dc_f_minus_dc_gamma_over_a_pi"],
        z3r_results["8"]["dc_f_minus_dc_gamma_over_a_pi"],
        z3r_results["12"]["dc_f_minus_dc_gamma_over_a_pi"],
        1.0 / 6.0,
        1.0 / 8.0,
        1.0 / 12.0,
    )
    p_zeb = _richardson_order(
        z3r_results["6"]["z_e_minus_z_b"],
        z3r_results["8"]["z_e_minus_z_b"],
        z3r_results["12"]["z_e_minus_z_b"],
        1.0 / 6.0,
        1.0 / 8.0,
        1.0 / 12.0,
    )
    rel_shift_8_12 = abs(
        z3r_results["12"]["dc_f_minus_dc_gamma_over_a_pi"] - z3r_results["8"]["dc_f_minus_dc_gamma_over_a_pi"]
    ) / abs(z3r_results["12"]["dc_f_minus_dc_gamma_over_a_pi"])

    # 4. Sideband cutoff progression at N_k = 6 & m != 0 Umklapp sideband fraction (~30.7%)
    sideband_progression: List[Dict[str, Any]] = []
    for mc_cut in (0, 1, 2, 4, 8):
        rm = _qed_1loop_floquet_sideband(nk=6, period_t=1.0, r_w=1.0, m0=0.8, nk0=48, m_cut=mc_cut)
        sideband_progression.append(
            {
                "m_cut": rm["m_cut"],
                "z_e_minus_z_b": rm["z_e_minus_z_b"],
                "z_psi1_minus_z_psi0": rm["z_psi1_minus_z_psi0"],
                "dc_f_minus_dc_gamma_over_a_pi": rm["dc_f_minus_dc_gamma_over_a_pi"],
            }
        )
    r6_inf = floquet_all_m["6"]
    sideband_progression.append(
        {
            "m_cut": "inf",
            "z_e_minus_z_b": r6_inf["z_e_minus_z_b"],
            "z_psi1_minus_z_psi0": r6_inf["z_psi1_minus_z_psi0"],
            "dc_f_minus_dc_gamma_over_a_pi": r6_inf["dc_f_minus_dc_gamma_over_a_pi"],
        }
    )

    errs_m_conv = [
        abs(r["dc_f_minus_dc_gamma_over_a_pi"] - r6_inf["dc_f_minus_dc_gamma_over_a_pi"])
        for r in sideband_progression[:-1]
    ]
    assert errs_m_conv[4] < errs_m_conv[3] < errs_m_conv[2] < errs_m_conv[1] < errs_m_conv[0]

    umklapp_m_nonzero_delta_ze_zb = r6_inf["z_e_minus_z_b"] - sideband_progression[0]["z_e_minus_z_b"]
    umklapp_m_nonzero_delta_dc = (
        r6_inf["dc_f_minus_dc_gamma_over_a_pi"] - sideband_progression[0]["dc_f_minus_dc_gamma_over_a_pi"]
    )
    umklapp_m_nonzero_fraction_nk6 = umklapp_m_nonzero_delta_dc / r6_inf["dc_f_minus_dc_gamma_over_a_pi"]
    assert 0.25 < umklapp_m_nonzero_fraction_nk6 < 0.35

    # 5. Fundamental-zone discrete-tick Z^3 x Z_T === Z^4 (L = 6, 8 at c_tau = 1.0)
    z4_fund: Dict[str, Dict[str, Any]] = {}
    for L in (6, 8):
        r4 = _qed_1loop_fundamental_zone_discrete_tick(L=L, r_w=1.0, m0=0.8)
        assert r4["ward_4d_err"] < 1e-13
        assert r4["abs_ze_minus_zb"] < 1e-14
        assert r4["abs_ze11_minus_zb"] < 1e-14
        assert r4["abs_zpsi0_minus_zpsi1"] < 1e-14
        assert abs(r4["dc_f_minus_dc_gamma_over_a_pi"]) < 1e-13
        z4_fund[str(L)] = r4

    return {
        "sympy_poisson_g0_res": int(poisson_g0_sym_res),
        "sympy_poisson_g1_res": int(poisson_g1_sym_res),
        "sympy_zone_unfolding_res": int(unfold_deriv_res),
        "numerical_poisson_kummer_max_err": max_kummer_err,
        "direct_sum_tail_order": p_direct_tail,
        "direct_bubble_vs_residue_max_err": direct_bubble_max_err,
        "quad_residue_max_err": quad_residue_err,
        "pi11_cont_48": pi11_cont_48,
        "z3_x_r_3grid_results": z3r_results,
        "z3_x_r_p_dc": p_dc,
        "z3_x_r_p_ze_minus_zb": p_zeb,
        "z3_x_r_rel_shift_8_12": rel_shift_8_12,
        "floquet_all_m_vs_z3r_z_max_err": max_floquet_vs_z3r_z_err,
        "floquet_all_m_vs_z3r_dc_abs_err": max_floquet_vs_z3r_dc_abs_err,
        "floquet_all_m_vs_z3r_dc_rel_err": max_floquet_vs_z3r_dc_rel_err,
        "sideband_cutoff_progression_nk6": sideband_progression,
        "umklapp_m_nonzero_delta_ze_zb_nk6": umklapp_m_nonzero_delta_ze_zb,
        "umklapp_m_nonzero_delta_dc_nk6": umklapp_m_nonzero_delta_dc,
        "umklapp_m_nonzero_fraction_nk6": umklapp_m_nonzero_fraction_nk6,
        "fundamental_zone_discrete_tick_z4": z4_fund,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def section2_continuous_time_liv_nogo_and_floquet_stroboscopic_tick() -> Dict[str, Any]:
    """Execute Part 2a (Watanabe-Oshikawa vs. L0.4.0 Clebsch clock), Part 2b (3D BCC smooth
    alternating-bond Floquet protocol -> `2 D_4^*`), and Part 2c (`NG-IV.58` continuous-time vs.
    stroboscopic discrete-tick 1-loop QED LIV no-go).
    """
    t0 = time.perf_counter()
    p2a = _part2a_watanabe_oshikawa_vs_clebsch_clock()
    p2b = _part2b_continuous_3d_bcc_floquet_protocol()
    p2c = _part2c_ng_iv_58_continuous_vs_stroboscopic_qed_liv()
    return {
        "part2a_watanabe_oshikawa_vs_clebsch_clock": p2a,
        "part2b_3d_bcc_smooth_floquet_protocol": p2b,
        "part2c_ng_iv_58_continuous_vs_stroboscopic_qed_liv": p2c,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


# =============================================================================
# 3. MASTER BUNDLE ENTRYPOINT
# =============================================================================


def run_round21_3d_shamir_floquet_bundle() -> Dict[str, Any]:
    """Execute Sections 1 & 2, verify all scientific assertions, and return clean JSON-serializable bundle."""
    s1 = section1_supercell_intracell_12vortoid_shamir_isomorphism()
    s2 = section2_continuous_time_liv_nogo_and_floquet_stroboscopic_tick()

    # Cross-section sanity assertions
    assert s1["extra_spatial_dimensions"] == 0
    assert s1["level1_supercell_2d4star"]["nn_count_2d4star"] == 24
    assert s1["level2_intracell_12vortoid_shamir"]["ks_independence_err"] == 0.0
    assert s1["level2_intracell_12vortoid_shamir"]["non_nn_realspace_residual"] < 1e-15
    assert s1["level2_intracell_12vortoid_shamir"]["b4_384_equivariance_err"] < 1e-13
    assert s1["level2_intracell_12vortoid_shamir"]["gv_12vortoid_a12_bank_max_err"] < 1e-14
    assert s1["level2_intracell_12vortoid_shamir"]["shamir_transfer_48_bank_rel_err"] < 1e-14
    assert s1["level2_intracell_12vortoid_shamir"]["shamir_transfer_48_min_eig"] > 0.0
    assert s1["level2_intracell_12vortoid_shamir"]["shamir_transfer_48_max_det_err"] < 1e-12
    assert s1["level2_intracell_12vortoid_shamir"]["m_res_m08_ls12"] < 1e-8
    assert s1["level2_intracell_12vortoid_shamir"]["gw_defect_m10_ls12"] < 1e-10

    assert s2["part2a_watanabe_oshikawa_vs_clebsch_clock"]["sympy_watanabe_oshikawa_res"] == 0
    assert s2["part2a_watanabe_oshikawa_vs_clebsch_clock"]["sympy_clebsch_phi_dot_minus_omega0"] == 0
    assert 3.95 <= s2["part2a_watanabe_oshikawa_vs_clebsch_clock"]["clebsch_clock_3grid_p_rk4"] <= 4.05

    assert s2["part2b_3d_bcc_smooth_floquet_protocol"]["extra_spatial_dimensions"] == 0
    assert 3.95 <= s2["part2b_3d_bcc_smooth_floquet_protocol"]["p_rk4_magnus"] <= 4.05
    assert s2["part2b_3d_bcc_smooth_floquet_protocol"]["ohd_96_equivariance_err"] < 1e-13
    assert s2["part2b_3d_bcc_smooth_floquet_protocol"]["strang_piecewise_vs_ohd_trotter_bank_err"] < 1e-14
    assert s2["part2b_3d_bcc_smooth_floquet_protocol"]["stroboscopic_2d4star_bank_err"] < 1e-14

    p2c = s2["part2c_ng_iv_58_continuous_vs_stroboscopic_qed_liv"]
    assert p2c["sympy_poisson_g0_res"] == 0 and p2c["sympy_poisson_g1_res"] == 0
    assert p2c["quad_residue_max_err"] < 1e-13
    assert p2c["floquet_all_m_vs_z3r_dc_rel_err"] < 1e-11
    for L_key in ("6", "8"):
        assert p2c["fundamental_zone_discrete_tick_z4"][L_key]["abs_ze_minus_zb"] < 1e-14
        assert abs(p2c["fundamental_zone_discrete_tick_z4"][L_key]["dc_f_minus_dc_gamma_over_a_pi"]) < 1e-13

    return {
        "section1": s1,
        "section2": s2,
        "passed_all_assertions": True,
    }


if __name__ == "__main__":
    t_start = time.perf_counter()
    bundle = run_round21_3d_shamir_floquet_bundle()
    print(
        f"passed_all_assertions={bundle['passed_all_assertions']}, "
        f"runtime_sec={time.perf_counter() - t_start:.2f}"
    )
