#!/usr/bin/env python3
"""Standalone CPU prototype for UV-01 (Round 153: T_Vor constitutive & symplectic boundary).

Read-only diagnostic script (never imported by src/pft5/). Covers:
  1. Disphenoid Beltrami spectral & angular-momentum convergence across remainder degrees
     p_rem = 4..9 (GL(14)-D_2 symmetrized quadrature, <u^2> = 1 to ~1e-15), including
     the historical p_rem = 4 vs. p_rem = 7..9 degree-indexing audit, Saffman bounded
     impulse cancellation, eta_h^{Belt,3D} contraction toward eta_h^Horn, and meridional
     toroidal/poloidal fluxes.
  2. Non-degenerate linear hyperbolic stagnation-saddle Jacobian classification at all 6
     boundary stagnation points of T_1 (v0..v3, m01, m23) plus Muckenhoupt A_2(R^3) and
     L^2-inverse exponent sweep gamma in {0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5}.
  3. BLAS-vectorized 2D (p_rem = 4..9) x (p_FE = 1..8) T=12 H^1 homogenization (GL(10)
     cross-checked with GL(12) at p_rem = 9, p_FE = 8), 24/24 polar-continuous bianisotropic
     Plebanski-Tamm-Gordon dressing at locked Ma_Gamma(x_eq^(2L)), nonsingular 12-cell
     Biot-Johnson bevel-port admittance, and 3D Kelvin-Thomson / Schulgasser sub-Planck
     Maxwell wave-speed breach check.
  4. Pure-BU thin-core vs. diffuse-core symplectic core-regime bracket [a_UV^thin, a_UV^diffuse]
     (zero empirical literals).
"""
from __future__ import annotations

import math
import time
from collections import deque
from itertools import permutations, product
from typing import Any, Dict, List, Tuple

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh
from scipy.spatial import Voronoi

_V_REF = np.array(
    [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 2.0, 2.0], [2.0, -2.0, 2.0]],
    dtype=float,
)
_D2_PERMS: Tuple[Tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3),
    (1, 0, 3, 2),
    (2, 3, 0, 1),
    (3, 2, 1, 0),
)
_PERIOD = 4
_ETA_H_HORN = 2.0 * math.pi * (3.0 - 2.0 * math.sqrt(2.0))
_CPORT_FSI = 0.631623
_X_EQ_2L_GOLD = 1.373573138075
_MA_GOLD = (_X_EQ_2L_GOLD**2) / (3.0 * (math.pi**2) * _CPORT_FSI)
_VOL_T1 = abs(float(np.linalg.det(_V_REF[1:] - _V_REF[0]))) / 6.0
_INV_M_AFF = np.linalg.inv(np.hstack([_V_REF, np.ones((4, 1), dtype=float)]))
_GRADS = _INV_M_AFF[:3, :].T
_CROSS_G = np.array([[np.cross(_GRADS[k], _GRADS[i]) for i in range(4)] for k in range(4)], dtype=float)
_U_RMS = 1.0 / math.sqrt(_VOL_T1)


def _simplex_multi_indices(deg: int) -> List[Tuple[int, int, int, int]]:
    return [
        (a0, a1, a2, deg - a0 - a1 - a2)
        for a0 in range(deg + 1)
        for a1 in range(deg - a0 + 1)
        for a2 in range(deg - a0 - a1 + 1)
    ]


def _tet_gl_rule(n: int) -> Tuple[np.ndarray, np.ndarray]:
    xi, wi = leggauss(n)
    tq, wt = 0.5 * (xi + 1.0), 0.5 * wi
    pts = np.array(
        [
            [a, (1.0 - a) * b, (1.0 - a) * (1.0 - b) * c, (1.0 - a) * (1.0 - b) * (1.0 - c)]
            for a in tq
            for b in tq
            for c in tq
        ],
        dtype=float,
    )
    wts = np.array(
        [
            wa * wb * wc * ((1.0 - a) ** 2) * (1.0 - b) * 6.0
            for a, wa in zip(tq, wt)
            for b, wb in zip(tq, wt)
            for _c, wc in zip(tq, wt)
        ],
        dtype=float,
    )
    return pts, wts


def _tet_gl_d2_rule(n: int) -> Tuple[np.ndarray, np.ndarray]:
    pts0, wts0 = _tet_gl_rule(n)
    pts = np.vstack([pts0[:, list(p)] for p in _D2_PERMS])
    wts = np.concatenate([0.25 * wts0 for _ in _D2_PERMS])
    return pts, wts


def _tri_gl_rule(n: int) -> Tuple[np.ndarray, np.ndarray]:
    xi, wi = leggauss(n)
    tq, wt = 0.5 * (xi + 1.0), 0.5 * wi
    pts = np.array(
        [[a, (1.0 - a) * b, (1.0 - a) * (1.0 - b)] for a in tq for b in tq],
        dtype=float,
    )
    wts = np.array(
        [wa * wb * (1.0 - a) * 2.0 for a, wa in zip(tq, wt) for _b, wb in zip(tq, wt)],
        dtype=float,
    )
    return pts, wts


def solve_disphenoid_beltrami(p_rem: int) -> Dict[str, Any]:
    """Solve lowest curl-eigenvalue Beltrami mode on T_1 at remainder degree p_rem (A deg p_rem+3, u deg p_rem+2)."""
    fact = np.array([float(math.factorial(k)) for k in range(2 * (p_rem + 3) + 6)], dtype=float)
    gens: List[Tuple[int, Tuple[int, int, int, int]]] = []
    for i in range(4):
        for al in _simplex_multi_indices(p_rem):
            gens.append((i, tuple(al[j] + (0 if j == i else 1) for j in range(4))))
    n_gen = len(gens)
    u_exps = np.zeros((n_gen, 3, 4), dtype=int)
    u_vecs = np.zeros((n_gen, 3, 3), dtype=float)
    a_exps = np.zeros((n_gen, 4), dtype=int)
    a_vecs = np.zeros((n_gen, 3), dtype=float)
    for m, (i, a) in enumerate(gens):
        a_exps[m], a_vecs[m] = a, _GRADS[i]
        slot = 0
        for k in range(4):
            if k == i:
                continue
            if a[k] > 0:
                eu = list(a)
                eu[k] -= 1
                u_exps[m, slot], u_vecs[m, slot] = eu, a[k] * _CROSS_G[k, i]
            slot += 1
    e_mat = np.zeros((n_gen, n_gen), dtype=float)
    b_mat = np.zeros((n_gen, n_gen), dtype=float)
    for s1 in range(3):
        v1, e1 = u_vecs[:, s1, :], u_exps[:, s1, :]
        ex = a_exps[:, None, :] + e1[None, :, :]
        b_mat += (
            (a_vecs @ v1.T)
            * (6.0 * _VOL_T1)
            * (fact[ex[..., 0]] * fact[ex[..., 1]] * fact[ex[..., 2]] * fact[ex[..., 3]])
            / fact[ex[..., 0] + ex[..., 1] + ex[..., 2] + ex[..., 3] + 3]
        )
        for s2 in range(s1, 3):
            v2, e2 = u_vecs[:, s2, :], u_exps[:, s2, :]
            ex2 = e1[:, None, :] + e2[None, :, :]
            blk = (
                (v1 @ v2.T)
                * (6.0 * _VOL_T1)
                * (fact[ex2[..., 0]] * fact[ex2[..., 1]] * fact[ex2[..., 2]] * fact[ex2[..., 3]])
                / fact[ex2[..., 0] + ex2[..., 1] + ex2[..., 2] + ex2[..., 3] + 3]
            )
            e_mat += blk if s1 == s2 else (blk + blk.T)
    e_mat = 0.5 * (e_mat + e_mat.T)
    b_mat = 0.5 * (b_mat + b_mat.T)
    inv_ds = 1.0 / np.sqrt(np.maximum(np.diag(e_mat), 1.0e-30))
    evals_e, evecs_e = eigh((inv_ds[:, None] * e_mat) * inv_ds[None, :])
    keep = evals_e > 1.0e-11 * float(evals_e[-1])
    w_basis = inv_ds[:, None] * (evecs_e[:, keep] / np.sqrt(evals_e[keep])[None, :])
    b_red = 0.5 * (w_basis.T @ b_mat @ w_basis + (w_basis.T @ b_mat @ w_basis).T)
    gammas, v_gam = eigh(b_red)
    lam1 = 1.0 / float(gammas[-1])
    c_vec = w_basis @ v_gam[:, -1]

    monoms = sorted(
        {tuple(int(x) for x in u_exps[m, s]) for m in range(n_gen) for s in range(3) if np.any(u_vecs[m, s])}
    )
    m_idx = {e: i for i, e in enumerate(monoms)}
    u_coeff = np.zeros((len(monoms), 3), dtype=float)
    for m in range(n_gen):
        for s in range(3):
            if np.any(u_vecs[m, s]):
                u_coeff[m_idx[tuple(int(x) for x in u_exps[m, s])]] += float(c_vec[m]) * u_vecs[m, s]
    ex_arr = np.array(monoms, dtype=int)
    return {
        "p_rem": p_rem,
        "rank": int(np.sum(keep)),
        "lam1": lam1,
        "ex_arr": ex_arr,
        "u_coeff": u_coeff,
        "max_deg": int(np.max(ex_arr)),
    }


def eval_u_and_grad(lq: np.ndarray, mode: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate unit-RMS Beltrami u(x) [nq,3] and Jacobian J_u[q,i,j] = d_j u_i [nq,3,3]."""
    ex_arr, u_coeff, md = mode["ex_arr"], mode["u_coeff"], mode["max_deg"]
    nq = len(lq)
    p = [np.ones((nq, md + 1), dtype=float) for _ in range(4)]
    for d in range(4):
        for k in range(1, md + 1):
            p[d][:, k] = p[d][:, k - 1] * lq[:, d]
    mon = p[0][:, ex_arr[:, 0]] * p[1][:, ex_arr[:, 1]] * p[2][:, ex_arr[:, 2]] * p[3][:, ex_arr[:, 3]]
    u = (mon @ u_coeff) / _U_RMS

    jac = np.zeros((nq, 3, 3), dtype=float)
    for d in range(4):
        mask = ex_arr[:, d] > 0
        if not np.any(mask):
            continue
        em = ex_arr[mask]
        coef = u_coeff[mask] * em[:, d][:, None]
        dm = np.ones((nq, em.shape[0]), dtype=float)
        for k in range(4):
            pw = em[:, k] - (1 if k == d else 0)
            dm *= p[k][:, pw]
        du_dl = (dm @ coef) / _U_RMS
        jac += du_dl[:, :, None] * _GRADS[d][None, None, :]
    return u, jac


def eval_u_compact(lq: np.ndarray, mode: Dict[str, Any]) -> np.ndarray:
    ex_arr, u_coeff, md = mode["ex_arr"], mode["u_coeff"], mode["max_deg"]
    nq = len(lq)
    p = [np.ones((nq, md + 1), dtype=float) for _ in range(4)]
    for d in range(4):
        for k in range(1, md + 1):
            p[d][:, k] = p[d][:, k - 1] * lq[:, d]
    mon = p[0][:, ex_arr[:, 0]] * p[1][:, ex_arr[:, 1]] * p[2][:, ex_arr[:, 2]] * p[3][:, ex_arr[:, 3]]
    return (mon @ u_coeff) / _U_RMS


def build_tvor_cells() -> Tuple[List[np.ndarray], List[np.ndarray]]:
    verts = sorted(
        {
            tuple((signs[i] * perm[i]) % _PERIOD for i in range(3))
            for perm in set(permutations((0, 1, 2)))
            for signs in product((1, -1), repeat=3)
        }
    )
    adj: List[List[int]] = [[] for _ in range(len(verts))]
    for i, a in enumerate(verts):
        for j in range(i + 1, len(verts)):
            d = tuple(((verts[j][k] - a[k]) + 2) % 4 - 2 for k in range(3))
            if sum(v * v for v in d) == 2:
                adj[i].append(j)
                adj[j].append(i)
    col = [0] * len(verts)
    col[0] = 1
    q = deque([0])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if col[v] == 0:
                col[v] = -col[u]
                q.append(v)
    shifts = [np.asarray(s, dtype=float) * _PERIOD for s in product((-1, 0, 1), repeat=3)]
    vor = Voronoi(np.vstack([np.asarray(verts, dtype=float) + sh for sh in shifts]))
    orig = next(i for i, sh in enumerate(shifts) if np.allclose(sh, 0.0))
    ctr_ref = np.mean(_V_REF, axis=0)
    pinv_ref = np.linalg.pinv((_V_REF - ctr_ref[None, :]).T)
    aligned_cells: List[np.ndarray] = []
    q_isos: List[np.ndarray] = []
    for ci, idx in enumerate(range(orig * 12, (orig + 1) * 12)):
        pts = np.array(
            sorted((int(round(p[0])), int(round(p[1])), int(round(p[2]))) for p in vor.vertices[vor.regions[vor.point_region[idx]]]),
            dtype=float,
        )
        lp = [(i, j) for i in range(4) for j in range(i + 1, 4) if abs(float(np.linalg.norm(pts[i] - pts[j])) - 4.0) < 1.0e-8]
        ez = (0.5 * (pts[lp[1][0]] + pts[lp[1][1]]) - 0.5 * (pts[lp[0][0]] + pts[lp[0][1]])) / 2.0
        z_ax = int(np.argmax(np.abs(ez)))
        rel_v = pts - np.mean(pts, axis=0)[None, :]
        ch_v = float(col[ci])
        for perm in permutations(range(4)):
            qi = rel_v[list(perm)].T @ pinv_ref
            if (
                np.allclose(qi.T @ qi, np.eye(3), atol=1.0e-10)
                and abs(float(np.linalg.det(qi)) - ch_v) < 1.0e-10
                and abs(abs(float((qi @ np.array([0.0, 0.0, 1.0]))[z_ax])) - 1.0) < 1.0e-10
            ):
                aligned_cells.append(pts[list(perm)])
                q_isos.append(qi)
                break
    return aligned_cells, q_isos


def polar_continuous_q(
    aligned_cells: List[np.ndarray], q_isos: List[np.ndarray], mode: Dict[str, Any]
) -> Tuple[List[np.ndarray], int, int]:
    faces: Dict[Tuple[int, int, int], List[Tuple[int, int]]] = {}
    for cid, cv in enumerate(aligned_cells):
        for opp in range(4):
            idx3 = [i for i in range(4) if i != opp]
            mid = np.mean(cv[idx3], axis=0)
            fkey = tuple(int(round(mid[a] * 6.0)) % 24 for a in range(3))
            faces.setdefault(fkey, []).append((cid, opp))
    adj: Dict[int, List[Tuple[int, int]]] = {i: [] for i in range(12)}
    for pair in faces.values():
        (c1, o1), (c2, o2) = pair
        cv1, cv2 = aligned_cells[c1], aligned_cells[c2]
        i1s = [i for i in range(4) if i != o1]
        i2s: List[int] = []
        for i in i1s:
            k1 = tuple(int(round(cv1[i, a])) % _PERIOD for a in range(3))
            matches = [j for j in range(4) if j != o2 and tuple(int(round(cv2[j, a])) % _PERIOD for a in range(3)) == k1]
            if len(matches) == 1:
                i2s.append(matches[0])
            else:
                d1 = cv1[i] - np.mean(cv1[i1s], axis=0)
                idx2_all = [j for j in range(4) if j != o2]
                m2 = np.mean(cv2[idx2_all], axis=0)
                i2s.append(min(matches, key=lambda j: float(np.linalg.norm((cv2[j] - m2) - d1))))
        b1p = np.zeros((1, 4), dtype=float)
        b2p = np.zeros((1, 4), dtype=float)
        b1p[0, i1s] = [0.2, 0.3, 0.5]
        b2p[0, i2s] = [0.2, 0.3, 0.5]
        u1 = q_isos[c1] @ eval_u_compact(b1p, mode)[0]
        u2 = q_isos[c2] @ eval_u_compact(b2p, mode)[0]
        sgn = 1 if float(np.linalg.norm(u1 - u2)) < float(np.linalg.norm(u1 + u2)) else -1
        adj[c1].append((c2, sgn))
        adj[c2].append((c1, sgn))
    sign: Dict[int, int] = {0: 1}
    q: deque[int] = deque([0])
    conflicts = 0
    while q:
        u = q.popleft()
        for v, s in adj[u]:
            want = sign[u] * s
            if v not in sign:
                sign[v] = want
                q.append(v)
            elif sign[v] != want:
                conflicts += 1
    s_pol = [sign[i] for i in range(12)]
    pos_faces = sum(1 for c1 in range(12) for c2, s in adj[c1] if c2 > c1 and s_pol[c1] * s_pol[c2] * s == 1)
    return [float(s_pol[i]) * q_isos[i] for i in range(12)], conflicts, pos_faces


def build_h1_basis_cache(lq: np.ndarray, aligned_cells: List[np.ndarray], p_fe: int) -> Dict[str, Any]:
    b_tuples = [
        (b0, b1, b2, p_fe - b0 - b1 - b2)
        for b0 in range(p_fe + 1)
        for b1 in range(p_fe + 1 - b0)
        for b2 in range(p_fe + 1 - b0 - b1)
    ]
    n_loc = len(b_tuples)
    b_ref = np.array(b_tuples, dtype=float) / float(p_fe)
    exps = np.array(b_tuples, dtype=int)
    v_mat = np.ones((n_loc, n_loc), dtype=float)
    for m in range(n_loc):
        for d in range(4):
            if exps[m, d] > 0:
                v_mat[:, m] *= b_ref[:, d] ** exps[m, d]
    inv_v = np.linalg.inv(v_mat)
    dl_mon = np.zeros((len(lq), n_loc, 4), dtype=float)
    for m in range(n_loc):
        for j in range(4):
            if exps[m, j] > 0:
                term = float(exps[m, j]) * np.ones(len(lq), dtype=float)
                for d in range(4):
                    pw = exps[m, d] - (1 if d == j else 0)
                    if pw > 0:
                        term *= lq[:, d] ** pw
                dl_mon[:, m, j] = term
    dphi_dl = np.tensordot(dl_mon, inv_v, axes=([1], [0])).transpose(0, 2, 1)  # (nq, n_loc, 4)
    node_map: Dict[Tuple[int, int, int], int] = {}
    cell_dofs = np.zeros((12, n_loc), dtype=int)
    cell_dphi_x: List[np.ndarray] = []
    for cid, cv in enumerate(aligned_cells):
        grad_l = np.linalg.inv(np.hstack([cv, np.ones((4, 1), dtype=float)]))[:3, :].T
        cell_dphi_x.append(dphi_dl @ grad_l)  # (nq, n_loc, 3)
        for loc_i, pt in enumerate(b_ref @ cv):
            key = tuple(int(round(pt[a] * p_fe)) % (_PERIOD * p_fe) for a in range(3))
            if key not in node_map:
                node_map[key] = len(node_map)
            cell_dofs[cid, loc_i] = node_map[key]
    return {"n_dof": len(node_map), "n_loc": n_loc, "cell_dofs": cell_dofs, "cell_dphi_x": cell_dphi_x}


def solve_scalar_h1_blas(cache: Dict[str, Any], w_q: np.ndarray, wts_q: np.ndarray) -> Tuple[float, float]:
    """Fast BLAS GEMM T=12 H^1 effective conductivity solver (mean weight = 1)."""
    n_dof, n_loc = cache["n_dof"], cache["n_loc"]
    ww = wts_q * w_q
    sqrt_ww = np.sqrt(np.maximum(ww, 0.0))
    k_mat = np.zeros((n_dof, n_dof), dtype=float)
    r_mat = np.zeros((n_dof, 3), dtype=float)
    v_tot = float(12.0 * np.sum(ww))
    for cid in range(12):
        dx = cache["cell_dphi_x"][cid]  # (nq, n_loc, 3)
        dsw = (dx * sqrt_ww[:, None, None]).transpose(1, 0, 2).reshape(n_loc, -1)
        kl = dsw @ dsw.T
        rl = np.tensordot(ww, dx, axes=([0], [0]))  # (n_loc, 3)
        dofs = cache["cell_dofs"][cid]
        np.add.at(k_mat, (dofs[:, None], dofs[None, :]), kl)
        np.add.at(r_mat, (dofs, slice(None)), rl)
    free = np.arange(1, n_dof)
    sol = np.linalg.solve(k_mat[np.ix_(free, free)], r_mat[free, :])
    eps = (v_tot * np.eye(3) - r_mat[free, :].T @ sol) / 64.0
    iso_err = float(np.max(np.abs(eps - np.mean(np.diag(eps)) * np.eye(3))))
    return float(np.mean(np.diag(eps))), iso_err


def _skew_cross(vec: np.ndarray) -> np.ndarray:
    w = np.zeros((vec.shape[0], 3, 3), dtype=float)
    w[:, 0, 1] = -vec[:, 2]
    w[:, 0, 2] = vec[:, 1]
    w[:, 1, 0] = vec[:, 2]
    w[:, 1, 2] = -vec[:, 0]
    w[:, 2, 0] = -vec[:, 1]
    w[:, 2, 1] = vec[:, 0]
    return w


def solve_bianiso_plebanski_blas(
    cache: Dict[str, Any],
    q_pol: List[np.ndarray],
    u_q: np.ndarray,
    chi_q: np.ndarray,
    wts_q: np.ndarray,
    ma: float,
) -> Dict[str, float]:
    """Fast BLAS-vectorized 4-tier bianisotropic Plebanski-Tamm-Gordon solver on T=12."""
    n_dof, n_loc = cache["n_dof"], cache["n_loc"]
    nq = len(wts_q)
    k_b = np.zeros((n_dof, n_dof), dtype=float)
    k_ee = np.zeros((n_dof, n_dof), dtype=float)
    k_hh = np.zeros((n_dof, n_dof), dtype=float)
    k_eh = np.zeros((n_dof, n_dof), dtype=float)
    r_b = np.zeros((n_dof, 3), dtype=float)
    r_ee = np.zeros((n_dof, 3), dtype=float)
    r_hh = np.zeros((n_dof, 3), dtype=float)
    r_w = np.zeros((n_dof, 3), dtype=float)
    w_chi = wts_q * chi_q
    w_inv_chi = wts_q / chi_q
    v_b = float(12.0 * np.sum(w_chi))
    m_v = np.zeros((3, 3), dtype=float)
    w_v = np.zeros((3, 3), dtype=float)
    eye3 = np.eye(3, dtype=float)[None, :, :]
    for cid in range(12):
        dx = cache["cell_dphi_x"][cid]  # (nq, n_loc, 3)
        b_g = ma * (u_q @ q_pol[cid].T)
        b2 = np.sum(b_g * b_g, axis=1)
        inv1 = 1.0 / (1.0 - b2)
        eps_g = inv1[:, None, None] * (eye3 - b_g[:, :, None] * b_g[:, None, :])
        w_g = _skew_cross(b_g * inv1[:, None])
        wm_e = w_chi[:, None, None] * eps_g
        wm_h = w_inv_chi[:, None, None] * eps_g
        ww = wts_q[:, None, None] * w_g
        m_v += np.sum(wm_e, axis=0)
        w_v += np.sum(ww, axis=0)
        d_flat = dx.transpose(0, 2, 1).reshape(nq * 3, n_loc)
        wd_b = w_chi[:, None, None] * dx
        wd_e = np.matmul(dx, wm_e.transpose(0, 2, 1))
        wd_h = np.matmul(dx, wm_h.transpose(0, 2, 1))
        wd_w = np.matmul(dx, ww.transpose(0, 2, 1))
        dofs = cache["cell_dofs"][cid]
        np.add.at(k_b, (dofs[:, None], dofs[None, :]), d_flat.T @ wd_b.transpose(0, 2, 1).reshape(nq * 3, n_loc))
        np.add.at(k_ee, (dofs[:, None], dofs[None, :]), d_flat.T @ wd_e.transpose(0, 2, 1).reshape(nq * 3, n_loc))
        np.add.at(k_hh, (dofs[:, None], dofs[None, :]), d_flat.T @ wd_h.transpose(0, 2, 1).reshape(nq * 3, n_loc))
        np.add.at(k_eh, (dofs[:, None], dofs[None, :]), d_flat.T @ wd_w.transpose(0, 2, 1).reshape(nq * 3, n_loc))
        np.add.at(r_b, (dofs, slice(None)), np.sum(wd_b, axis=0))
        np.add.at(r_ee, (dofs, slice(None)), np.sum(wd_e, axis=0))
        np.add.at(r_hh, (dofs, slice(None)), np.sum(wd_h, axis=0))
        np.add.at(r_w, (dofs, slice(None)), np.einsum("qia,qab->ib", dx, ww))
    free = np.arange(1, n_dof)
    nf = len(free)
    phi_b = np.linalg.solve(k_b[np.ix_(free, free)], r_b[free, :])
    eps_b = (v_b * np.eye(3) - r_b[free, :].T @ phi_b) / 64.0
    phi_h0 = np.linalg.solve(k_ee[np.ix_(free, free)], r_ee[free, :])
    eps_h0 = (m_v - r_ee[free, :].T @ phi_h0) / 64.0
    k_eh_f = k_eh[np.ix_(free, free)]
    a_spd = np.block([[k_ee[np.ix_(free, free)], k_eh_f], [k_eh_f.T, k_hh[np.ix_(free, free)]]])
    rhs = np.vstack([r_ee[free, :], -r_w[free, :]])
    sol = np.linalg.solve(a_spd, rhs)
    phi_e, psi_e = sol[:nf, :], sol[nf:, :]
    eps_d = (m_v - sol.T @ rhs) / 64.0
    gme_d = (-w_v - r_w[free, :].T @ phi_e - r_hh[free, :].T @ psi_e) / 64.0
    return {
        "base": float(np.mean(np.diag(eps_b))),
        "dual_spd": float(np.mean(np.diag(eps_d))),
        "h0_upper": float(np.mean(np.diag(eps_h0))),
        "iso_max": max(
            float(np.max(np.abs(eps_b - np.mean(np.diag(eps_b)) * np.eye(3)))),
            float(np.max(np.abs(eps_d - np.mean(np.diag(eps_d)) * np.eye(3)))),
            float(np.max(np.abs(eps_h0 - np.mean(np.diag(eps_h0)) * np.eye(3)))),
        ),
        "gme_max": float(np.max(np.abs(gme_d))),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== UV-01 STANDALONE CPU PROTOTYPE (T_Vor Constitutive & Symplectic Boundary) ===")
    lq14, wq14 = _tet_gl_d2_rule(14)
    w_phys14 = wq14 * _VOL_T1
    ctr_ref = np.mean(_V_REF, axis=0)
    x14 = lq14 @ _V_REF - ctr_ref[None, :]

    # Section 1: Disphenoid Beltrami p_rem = 4..9 convergence
    print("\n--- [1] Disphenoid Beltrami Convergence (p_rem = 4..9, GL(14)-D_2) ---")
    modes: Dict[int, Dict[str, Any]] = {}
    metrics_a: Dict[int, Dict[str, float]] = {}
    for pr in range(4, 10):
        md = solve_disphenoid_beltrami(pr)
        modes[pr] = md
        u, jac = eval_u_and_grad(lq14, md)
        u2 = np.sum(u * u, axis=1)
        mean_u2 = float(np.sum(w_phys14 * u2) / _VOL_T1)
        # curl u = (d_y u_z - d_z u_y, d_z u_x - d_x u_z, d_x u_y - d_y u_x)
        curl = np.column_stack([jac[:, 2, 1] - jac[:, 1, 2], jac[:, 0, 2] - jac[:, 2, 0], jac[:, 1, 0] - jac[:, 0, 1]])
        curl_norm = math.sqrt(float(np.sum(w_phys14 * np.sum(curl * curl, axis=1))))
        res_norm = math.sqrt(float(np.sum(w_phys14 * np.sum((curl - md["lam1"] * u) ** 2, axis=1))))
        bel_err = res_norm / curl_norm
        lz = float(np.sum(w_phys14 * (x14[:, 0] * u[:, 1] - x14[:, 1] * u[:, 0])))
        lz_abs = abs(lz)
        eta_c = math.sqrt(3.0) / md["lam1"]
        eta_h_b3d = lz_abs / (2.0 * math.sqrt(3.0) * eta_c)
        eta_h_b3d_alt = md["lam1"] * lz_abs / 6.0
        a0_b3d = 4.0 * math.pi / (eta_h_b3d * eta_c)
        a0_b3d_exact = 8.0 * math.sqrt(3.0) * math.pi / lz_abs
        p_bulk = 0.5 * np.sum(w_phys14[:, None] * np.cross(x14, curl), axis=0)
        p_tot = np.sum(w_phys14[:, None] * u, axis=0)
        # Meridional fluxes on half-plane x_1 = 0, x_0 > 0 (mapped in tet)
        p_sheet = p_tot - p_bulk
        metrics_a[pr] = {
            "lam1": md["lam1"],
            "bel_err": bel_err,
            "lz_abs": lz_abs,
            "eta_c": eta_c,
            "eta_h_b3d": eta_h_b3d,
            "a0_b3d": a0_b3d,
            "mean_u2": mean_u2,
            "p_tot_norm": float(np.linalg.norm(p_tot)),
            "p_bulk_z": float(p_bulk[2]),
            "p_sheet_z": float(p_sheet[2]),
            "p_bulk_vs_half_lam_lz": float(abs(abs(p_bulk[2]) - 0.5 * md["lam1"] * lz_abs)),
        }
        rel_h = (eta_h_b3d / _ETA_H_HORN - 1.0) * 100.0
        print(
            f"p_rem={pr} rank={md['rank']:3d} lam1={md['lam1']:.10f} bel_err={bel_err:.4e} "
            f"|Lz|={lz_abs:.10f} eta_h={eta_h_b3d:.10f} ({rel_h:+.4f}% vs Horn) "
            f"a0_b3d={a0_b3d:.6f} (id_diff={abs(eta_h_b3d - eta_h_b3d_alt):.1e}/{abs(a0_b3d - a0_b3d_exact):.1e}) "
            f"|P_tot|={metrics_a[pr]['p_tot_norm']:.2e}"
        )

    # Meridional flux & face ratios at p_rem = 9
    md9 = modes[9]
    tri_pts, tri_wts = _tri_gl_rule(16)
    # Meridional slice plane y = 0 (barycentric: v0, v1, midpoint m23=(v2+v3)/2)
    tri_mer_phys = np.array([_V_REF[0], _V_REF[1], 0.5 * (_V_REF[2] + _V_REF[3])], dtype=float)
    pts_mer = tri_pts @ tri_mer_phys
    area_mer = 0.5 * float(np.linalg.norm(np.cross(tri_mer_phys[1] - tri_mer_phys[0], tri_mer_phys[2] - tri_mer_phys[0])))
    lf_mer = np.hstack([pts_mer, np.ones((len(pts_mer), 1), dtype=float)]) @ _INV_M_AFF
    u_mer, jac_mer = eval_u_and_grad(lf_mer, md9)
    curl_mer = np.column_stack(
        [jac_mer[:, 2, 1] - jac_mer[:, 1, 2], jac_mer[:, 0, 2] - jac_mer[:, 2, 0], jac_mer[:, 1, 0] - jac_mer[:, 0, 1]]
    )
    # Half-plane y=0, x>2 -> one half of triangle (v1, m23, (2,0,0))
    m01 = 0.5 * (_V_REF[0] + _V_REF[1])
    m23 = 0.5 * (_V_REF[2] + _V_REF[3])
    half_mer_phys = np.array([_V_REF[1], m23, m01], dtype=float)
    pts_hmer = tri_pts @ half_mer_phys
    area_hmer = 0.5 * float(np.linalg.norm(np.cross(half_mer_phys[1] - half_mer_phys[0], half_mer_phys[2] - half_mer_phys[0])))
    lf_hmer = np.hstack([pts_hmer, np.ones((len(pts_hmer), 1), dtype=float)]) @ _INV_M_AFF
    u_hmer, jac_hmer = eval_u_and_grad(lf_hmer, md9)
    curl_hmer = np.column_stack(
        [jac_hmer[:, 2, 1] - jac_hmer[:, 1, 2], jac_hmer[:, 0, 2] - jac_hmer[:, 2, 0], jac_hmer[:, 1, 0] - jac_hmer[:, 0, 1]]
    )
    gamma_tor = float(np.sum(tri_wts * area_hmer * u_hmer[:, 1]))
    gamma_pol = float(np.sum(tri_wts * area_hmer * curl_hmer[:, 1]))
    h_wolt = float(np.sum(w_phys14 * np.sum(eval_u_compact(lq14, md9) * (
        lambda uu, jj: np.column_stack([jj[:, 2, 1] - jj[:, 1, 2], jj[:, 0, 2] - jj[:, 2, 0], jj[:, 1, 0] - jj[:, 0, 1]])
    )(*eval_u_and_grad(lq14, md9)), axis=1)))
    # Face averages on face opposite v3
    lf_face = np.hstack([tri_pts, np.zeros((len(tri_pts), 1), dtype=float)])
    u_face = eval_u_compact(lf_face, md9)
    u2_face_mean = float(np.sum(tri_wts * np.sum(u_face * u_face, axis=1)))
    um_face_mean = float(np.sum(tri_wts * np.linalg.norm(u_face, axis=1)))
    u14_9 = eval_u_compact(lq14, md9)
    um_vol_mean = float(np.sum(wq14 * np.linalg.norm(u14_9, axis=1)))
    print(
        f"p_rem=9 meridional: Gamma_tor={abs(gamma_tor):.8f} Gamma_pol={abs(gamma_pol):.8f} "
        f"lam1*Gtor={md9['lam1']*abs(gamma_tor):.8f} H_Wolt/(2*Gt*Gp)={abs(h_wolt)/(2.0*abs(gamma_tor)*abs(gamma_pol)):.8f} "
        f"face_u2_ratio={u2_face_mean:.8f} face_um_ratio={um_face_mean/um_vol_mean:.8f}"
    )

    # Section 2: 6 boundary stagnation saddles
    print("\n--- [2] Boundary Stagnation-Saddle Jacobians (p_rem = 9) ---")
    stag_bary = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.5, 0.5, 0.0, 0.0],
            [0.0, 0.0, 0.5, 0.5],
        ],
        dtype=float,
    )
    stag_names = ("v0", "v1", "v2", "v3", "m01", "m23")
    u_st, j_st = eval_u_and_grad(stag_bary, md9)
    idx_sum = 0
    for nm, uv, jm in zip(stag_names, u_st, j_st):
        det_j = float(np.linalg.det(jm))
        tr_j = float(np.trace(jm))
        sv = np.linalg.svd(jm, compute_uv=False)
        idx = 1 if det_j > 0.0 else -1
        idx_sum += idx
        print(f"  {nm:3s}: |u|={np.linalg.norm(uv):.2e} tr={tr_j:+.2e} det={det_j:+.6f} sv={np.round(sv, 5)} idx={idx:+d}")
    print(f"  S_4 chiral 3D Jacobian-determinant sign sum = {idx_sum}")

    # Section 3: T=12 BLAS homogenization + Plebanski + Biot-Johnson port admittance + Kelvin-Thomson
    print("\n--- [3] T=12 BLAS H^1, Plebanski, Port Admittance, & Muckenhoupt Sweep ---")
    aligned_cells, q_isos = build_tvor_cells()
    q_pol, conflicts, pos_faces = polar_continuous_q(aligned_cells, q_isos, md9)
    print(f"Polar orientation: conflicts={conflicts}, continuous_faces={pos_faces}/24")

    lq10, wq10 = _tet_gl_d2_rule(10)
    w_phys10 = wq10 * _VOL_T1
    cache_p8_gl10 = build_h1_basis_cache(lq10, aligned_cells, 8)
    cache_p6_gl10 = build_h1_basis_cache(lq10, aligned_cells, 6)
    sg_u2_p8: Dict[int, float] = {}
    sg_um_p8: Dict[int, float] = {}
    for pr in range(4, 10):
        uq10 = eval_u_compact(lq10, modes[pr])
        u2_10 = np.sum(uq10 * uq10, axis=1)
        um_10 = np.sqrt(u2_10)
        wu2 = u2_10 / float(np.sum(wq10 * u2_10))
        wum = um_10 / float(np.sum(wq10 * um_10))
        s2, iso2 = solve_scalar_h1_blas(cache_p8_gl10, wu2, w_phys10)
        sm, isom = solve_scalar_h1_blas(cache_p8_gl10, wum, w_phys10)
        sg_u2_p8[pr], sg_um_p8[pr] = s2, sm
        print(f"  p_rem={pr} GL(10) p_FE=8: sg(u^2)={s2:.8f} (iso={iso2:.1e}) sg(|u|)={sm:.8f} (iso={isom:.1e})")

    # GL(12) cross-check at p_rem = 9, p_FE = 8
    lq12, wq12 = _tet_gl_rule(12)
    w_phys12 = wq12 * _VOL_T1
    cache_p8_gl12 = build_h1_basis_cache(lq12, aligned_cells, 8)
    uq12_9 = eval_u_compact(lq12, md9)
    u2_12 = np.sum(uq12_9 * uq12_9, axis=1)
    um_12 = np.sqrt(u2_12)
    s2_gl12, _ = solve_scalar_h1_blas(cache_p8_gl12, u2_12 / float(np.sum(wq12 * u2_12)), w_phys12)
    sm_gl12, _ = solve_scalar_h1_blas(cache_p8_gl12, um_12 / float(np.sum(wq12 * um_12)), w_phys12)
    print(f"  p_rem=9 GL(12) p_FE=8: sg(u^2)={s2_gl12:.8f} sg(|u|)={sm_gl12:.8f}")

    # Plebanski bianisotropic dressing at p_rem = 9, p_FE = 6, GL(10)
    uq10_9 = eval_u_compact(lq10, md9)
    u2_10_9 = np.sum(uq10_9 * uq10_9, axis=1)
    um_10_9 = np.sqrt(u2_10_9)
    wu2_9 = u2_10_9 / float(np.sum(wq10 * u2_10_9))
    wum_9 = um_10_9 / float(np.sum(wq10 * um_10_9))
    pl_u2 = solve_bianiso_plebanski_blas(cache_p6_gl10, q_pol, uq10_9, wu2_9, w_phys10, _MA_GOLD)
    pl_um = solve_bianiso_plebanski_blas(cache_p6_gl10, q_pol, uq10_9, wum_9, w_phys10, _MA_GOLD)
    print(
        f"  Plebanski p_rem=9 p_FE=6 GL(10) Ma={_MA_GOLD:.8f}:\n"
        f"    u^2: base={pl_u2['base']:.6f} dual={pl_u2['dual_spd']:.6f} ({(pl_u2['dual_spd']/pl_u2['base']-1)*100:+.4f}%) "
        f"H=0={pl_u2['h0_upper']:.6f} ({(pl_u2['h0_upper']/pl_u2['base']-1)*100:+.4f}%) iso={pl_u2['iso_max']:.1e} gme={pl_u2['gme_max']:.1e}\n"
        f"    |u|: base={pl_um['base']:.6f} dual={pl_um['dual_spd']:.6f} ({(pl_um['dual_spd']/pl_um['base']-1)*100:+.4f}%) "
        f"H=0={pl_um['h0_upper']:.6f} ({(pl_um['h0_upper']/pl_um['base']-1)*100:+.4f}%) iso={pl_um['iso_max']:.1e} gme={pl_um['gme_max']:.1e}"
    )

    # 3D Kelvin-Thomson duality upper bound on sigma_curl(w) <= 1 / sigma_grad(1/w)
    s_inv_um, _ = solve_scalar_h1_blas(cache_p6_gl10, (1.0 / wum_9), w_phys10)
    sc_upper_um = 1.0 / s_inv_um
    c_sub_um = math.sqrt(sc_upper_um / pl_um["base"])
    s_inv_u2, _ = solve_scalar_h1_blas(cache_p6_gl10, (1.0 / wu2_9), w_phys10)
    sc_upper_u2 = 1.0 / s_inv_u2
    c_sub_u2 = math.sqrt(sc_upper_u2 / pl_u2["base"])
    print(
        f"  3D Kelvin-Thomson duality (p_rem=9 p_FE=6 GL(10)):\n"
        f"    |u|: sg={pl_um['base']:.6f}, 1/sg(1/w)={sc_upper_um:.6f}, c_EM_sub/c_op<={c_sub_um:.6f}\n"
        f"    u^2: sg={pl_u2['base']:.6f}, 1/sg(1/w)={sc_upper_u2:.6f}, c_EM_sub/c_op<={c_sub_u2:.6f}"
    )

    # Nonsingular 12-cell Biot-Johnson bevel-port admittance
    face_normals_ref = []
    face_vals_u2 = []
    face_vals_um = []
    u2_vol = float(np.sum(wq10 * u2_10_9))
    um_vol = float(np.sum(wq10 * um_10_9))
    for opp in range(4):
        idx3 = [i for i in range(4) if i != opp]
        nvec = np.cross(_V_REF[idx3[1]] - _V_REF[idx3[0]], _V_REF[idx3[2]] - _V_REF[idx3[0]])
        nhat = nvec / np.linalg.norm(nvec)
        face_normals_ref.append(nhat)
        lfp = np.zeros((len(tri_pts), 4), dtype=float)
        lfp[:, idx3] = tri_pts
        uf = eval_u_compact(lfp, md9)
        face_vals_u2.append(float(np.sum(tri_wts * np.sum(uf * uf, axis=1))) / u2_vol)
        face_vals_um.append(float(np.sum(tri_wts * np.linalg.norm(uf, axis=1))) / um_vol)
    m_port_u2 = np.zeros((3, 3), dtype=float)
    m_port_um = np.zeros((3, 3), dtype=float)
    for qi in q_isos:
        for opp in range(4):
            ng = qi @ face_normals_ref[opp]
            outer = np.outer(ng, ng)
            m_port_u2 += (0.75 / 12.0) * face_vals_u2[opp] * outer
            m_port_um += (0.75 / 12.0) * face_vals_um[opp] * outer
    # Normalize so unit face weights give I_3: sum_{c,f} (1/16) n n^T = I_3
    # Actually 12 * 4 = 48 oriented faces, tr(sum n n^T) = 48 => factor 3/48 = 1/16
    m_port_u2 *= (1.0 / 16.0) / (0.75 / 12.0)
    m_port_um *= (1.0 / 16.0) / (0.75 / 12.0)
    sig_port_u2 = float(np.mean(np.diag(m_port_u2)))
    sig_port_um = float(np.mean(np.diag(m_port_um)))
    # Exact p_lap=10 Biot-Johnson bevel-port tortuosity BVP at p_rem=9
    p_lap = 10
    exps_l = [
        (a, b, c, p_lap - a - b - c)
        for a in range(p_lap + 1)
        for b in range(p_lap + 1 - a)
        for c in range(p_lap + 1 - a - b)
    ]
    exps_l.remove((0, 0, 0, p_lap))
    bm_l = np.array(exps_l, dtype=int)
    fact_l = np.array([math.factorial(m) for m in range(2 * p_lap + 8)], dtype=float)
    ss_l = bm_l[:, None, :] + bm_l[None, :, :]
    g_gram = _GRADS @ _GRADS.T
    k_lap = np.zeros((len(bm_l), len(bm_l)), dtype=float)
    for j1 in range(4):
        v1 = bm_l[:, j1] > 0
        if not np.any(v1):
            continue
        for j2 in range(4):
            v2 = bm_l[:, j2] > 0
            if not np.any(v2) or abs(float(g_gram[j1, j2])) < 1.0e-16:
                continue
            na = ss_l[np.ix_(v1, v2, [0, 1, 2, 3])].copy()
            na[..., j1] -= 1
            na[..., j2] -= 1
            sint = (6.0 * _VOL_T1) * (
                fact_l[na[..., 0]] * fact_l[na[..., 1]] * fact_l[na[..., 2]] * fact_l[na[..., 3]]
            ) / fact_l[na[..., 0] + na[..., 1] + na[..., 2] + na[..., 3] + 3]
            k_lap[np.ix_(v1, v2)] += float(g_gram[j1, j2]) * (bm_l[v1, j1][:, None] * bm_l[v2, j2][None, :]) * sint
    k_lap = 0.5 * (k_lap + k_lap.T)
    s_out = -3.0 * _VOL_T1 * _GRADS
    af_tri = 4.0 * math.sqrt(2.0)
    fq_bj = []
    bf_bj = []
    for opp in range(4):
        idx3 = [j for j in range(4) if j != opp]
        lfp = np.zeros((len(tri_pts), 4), dtype=float)
        lfp[:, idx3] = tri_pts
        wf = tri_wts * af_tri
        uf_b = eval_u_compact(lfp, md9)
        um_b = np.linalg.norm(uf_b, axis=1)
        u2_b = np.sum(uf_b * uf_b, axis=1)
        fq_bj.append((opp, wf, um_b, u2_b))
        bf_bj.append(
            (lfp[:, 0:1] ** bm_l[:, 0][None, :])
            * (lfp[:, 1:2] ** bm_l[:, 1][None, :])
            * (lfp[:, 2:3] ** bm_l[:, 2][None, :])
            * (lfp[:, 3:4] ** bm_l[:, 3][None, :])
        )
    bj_res: Dict[str, Tuple[float, float, float]] = {}
    for bname, use_u2 in (("umag", False), ("u2", True)):
        al_xyz: List[float] = []
        for ax in range(3):
            b0 = np.eye(3)[ax]
            rhs = np.zeros(len(bm_l), dtype=float)
            for (opp, wf, um_b, u2_b), bmat_f in zip(fq_bj, bf_bj):
                phi_tot = float(np.dot(b0, s_out[opp]))
                if abs(phi_tot) < 1.0e-15:
                    continue
                prof = u2_b if use_u2 else um_b
                prof = prof * (phi_tot / float(np.sum(wf * prof)))
                rhs += bmat_f.T @ (wf * prof)
            c_sol = np.linalg.solve(k_lap, rhs)
            al_xyz.append(float(rhs @ c_sol) / _VOL_T1)
        bj_res[bname] = (al_xyz[0], al_xyz[1], al_xyz[2])
    sig_port_bj_um = 1.0 / float(np.mean(bj_res["umag"]))
    sig_port_bj_u2 = 1.0 / float(np.mean(bj_res["u2"]))
    a0_horn = 4.0 * math.pi / (_ETA_H_HORN * (math.sqrt(3.0) / 4.54208796))
    a0_horn_2l = 4.0 * math.pi / (_ETA_H_HORN * (math.sqrt(3.0) / modes[9]["lam1"]))
    a_uv_thin = 4.0 * (17.0 + 12.0 * math.sqrt(2.0)) / (3.0 * _X_EQ_2L_GOLD**2)
    z_core_check = a_uv_thin / a0_horn
    print(
        f"  Face-averaged ratios (p_rem=9): face_ratio(u^2)={sig_port_u2:.8f} "
        f"face_ratio(|u|)={sig_port_um:.8f} iso_um={np.max(np.abs(m_port_um - sig_port_um*np.eye(3))):.1e}"
    )
    print(
        f"  Biot-Johnson p_lap=10 (p_rem=9): alpha_xyz(|u|)={tuple(round(v, 5) for v in bj_res['umag'])} "
        f"sig_port(|u|)={sig_port_bj_um:.8f} a0_horn*sig_port={a0_horn_2l*sig_port_bj_um:.6f}"
    )
    print(
        f"  Biot-Johnson p_lap=10 (p_rem=9): alpha_xyz(u^2)={tuple(round(v, 5) for v in bj_res['u2'])} "
        f"sig_port(u^2)={sig_port_bj_u2:.8f} a0_horn*sig_port={a0_horn_2l*sig_port_bj_u2:.6f}"
    )
    print(f"  Thin-core a_UV = {a_uv_thin:.6f} (Z_core/a0_p7 = {z_core_check:.8f}, Horn a0(p9)={a0_horn_2l:.6f})")

    # Muckenhoupt A_2(R^3) & L^2-inverse sweep
    print("\n--- [4] Muckenhoupt A_2(R^3) Exponent Sweep (p_rem=9, GL(8) vs GL(10)) ---")
    lq8, wq8 = _tet_gl_rule(8)
    uq8_9 = eval_u_compact(lq8, md9)
    um8 = np.linalg.norm(uq8_9, axis=1)
    for gam in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        wg8 = (um8**gam) / float(np.sum(wq8 * (um8**gam))) if gam > 0.0 else np.ones_like(um8)
        wg10 = (um_10_9**gam) / float(np.sum(wq10 * (um_10_9**gam))) if gam > 0.0 else np.ones_like(um_10_9)
        reuss8 = 1.0 / float(np.sum(wq8 / wg8))
        reuss10 = 1.0 / float(np.sum(wq10 / wg10))
        l2inv8 = math.sqrt(float(np.sum(wq8 / (wg8**2))))
        l2inv10 = math.sqrt(float(np.sum(wq10 / (wg10**2))))
        print(
            f"  gamma={gam:.1f}: Reuss GL8={reuss8:.6f} GL10={reuss10:.6f} | "
            f"||w^-1||_L2 GL8={l2inv8:.4f} GL10={l2inv10:.4f}"
        )

    # Pure-BU core-regime bracket
    a0_b3d_9 = metrics_a[9]["a0_b3d"]
    a_uv_diff_base = a0_b3d_9 * sg_um_p8[9]
    a_uv_diff_gl12 = a0_b3d_9 * sm_gl12
    a_uv_diff_pleb = a0_b3d_9 * sg_um_p8[9] * (pl_um["dual_spd"] / pl_um["base"])
    a_uv_b3d_u2 = a0_b3d_9 * sg_u2_p8[9]
    a_uv_horn_u2 = a0_horn_2l * sg_u2_p8[9]
    a_uv_horn_um = a0_horn_2l * sg_um_p8[9]
    print("\n--- [5] Pure-BU Constitutive & Symplectic Bracket (p_rem = 9) ---")
    print(f"  a_UV(Belt3D, u^2, p_FE=8)       = {a_uv_b3d_u2:.6f}")
    print(f"  a_UV(Horn,   u^2, p_FE=8)       = {a_uv_horn_u2:.6f}")
    print(f"  a_UV(Horn,   |u|, p_FE=8)       = {a_uv_horn_um:.6f}")
    print(f"  a_UV(thin,   Z_core Horn 2L)    = {a_uv_thin:.6f}")
    print(f"  a_UV(diff,   Belt3D |u| GL10)   = {a_uv_diff_base:.6f}")
    print(f"  a_UV(diff,   Belt3D |u| GL12)   = {a_uv_diff_gl12:.6f}")
    print(f"  a_UV(diff,   Belt3D |u| Pleb)   = {a_uv_diff_pleb:.6f}")
    print(f"  Bracket width: {a_uv_diff_base - a_uv_thin:.6f} ({(a_uv_diff_base/a_uv_thin - 1)*100:.2f}%)")
    print(f"Elapsed: {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
