#!/usr/bin/env python3
"""Standalone CPU Prototype — Pathway C: Coupled Gauge-Gravity Spectral Lock &
Full Bianisotropic Plebanski-Tamm-Gordon Curved Acoustic-Metric Homogenization on 2D_4^* / T_Vor.

Read-only exploratory prototype (zero pft5/__init__.py or _round* imports,
portable REPO_ROOT, < 30 s CPU runtime). Prints the complete Pathway C analysis:
  1. Three-way pure 1-loop spectral-action / single-operator induced a_UV no-go (NG-IV.203a):
       (i)   4D T_Vor x Z_2 104-cochain Hodge-Witten supertrace annihilation (STr == 0)
       (ii)  Asymptotic-freedom sign inversion (b_0 > 0 => a_UV^ind < 0 ghost) & G_PS split
             (scalar-free N_0=0: 32/3 vs 10/3, 3.2x; scalar-dressed: 9.5 vs 2.5 vs 17/6, 3.8x)
             + Sakharov N_W - 4 N_V = 48 - 84 = -36 < 0 unless N_0 >= 37
       (iii) Fermionic Chamseddine-Connes spectral action (single-copy 1/2 Tr: 2/pi = 0.636620,
             38.701x shortfall; J-doubled: 4/pi = 1.273240, 19.351x shortfall)
  2. Exact infinite-volume 2D_4^* intrinsic a_1 vs a_2 heat-kernel cutoff ratios:
     matched proper-time 4.174048, matched 4D momentum 5.156605, mixed MSbar 3.127639
  3. 4D classical Weyl decoupling, exact eta_c-cancellation identity, 24/24 polar-continuous
     T_Vor orientation, full bianisotropic 4-tier variational sandwich
     (B=0 <= primal N1_1 <= dual SPD <= H=0), and pure-Plebanski no-go (NG-IV.203b)
  4. Bidirectional 2-loop (x_eq, a_UV) coupled feedback Banach contraction
"""
from __future__ import annotations

import math
import time
from collections import Counter, deque
from itertools import permutations, product
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.linalg import eigh
from scipy.sparse import bmat, csc_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import Voronoi
from scipy.special import exp1, ive
import sympy as sp

REPO_ROOT = Path(__file__).resolve().parents[2]
_SQRT8 = math.sqrt(8.0)
_A_COEFF = _SQRT8 / 6.0
_B_COEFF = 4.0 * _SQRT8 / 3.0
_LAM1_DISP = 4.54208796
_CPORT_FSI = 0.631623
_PERIOD = 4
_V_REF = np.array(
    [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 2.0, 2.0], [2.0, -2.0, 2.0]],
    dtype=float,
)
_D2_PERMS = ((0, 1, 2, 3), (1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0))


# ---------------------------------------------------------------------------
# Part 1: 4D T_Vor x Z_T 104-cochain Hodge-Witten supertrace annihilation
# ---------------------------------------------------------------------------
def build_tvor_52_complex() -> Tuple[
    List[Tuple[int, int, Tuple[int, int, int]]],
    List[List[Tuple[int, int, Tuple[int, int, int]]]],
    List[List[Tuple[int, int, Tuple[int, int, int]]]],
]:
    verts = [(0, 0, 0), (2, 2, 2)]
    edges: List[Tuple[int, int, Tuple[int, int, int]]] = []
    for sx in (-1, 0):
        for sy in (-1, 0):
            for sz in (-1, 0):
                edges.append((0, 1, (sx, sy, sz)))
    for vid in (0, 1):
        for ax in range(3):
            sh = [0, 0, 0]
            sh[ax] = 1
            edges.append((vid, vid, (sh[0], sh[1], sh[2])))

    edge_lookup: Dict[Tuple[int, int, Tuple[int, int, int]], Tuple[int, int]] = {}
    for eid, (u, v, sh) in enumerate(edges):
        edge_lookup[(u, v, sh)] = (eid, +1)
        edge_lookup[(v, u, (-sh[0], -sh[1], -sh[2]))] = (eid, -1)

    faces: List[List[Tuple[int, int, Tuple[int, int, int]]]] = []
    for vid in (0, 1):
        other = 1 - vid
        for ax in range(3):
            t_axes = [a for a in range(3) if a != ax]
            e_ax = [0, 0, 0]
            e_ax[ax] = 1
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    d_ab = [0, 0, 0]
                    d_ab[ax] = 2
                    d_ab[t_axes[0]] = 2 * s1
                    d_ab[t_axes[1]] = 2 * s2
                    va, vb = verts[vid], verts[other]
                    sh_b = tuple(int((d_ab[k] + va[k] - vb[k]) // 4) for k in range(3))
                    e1_id, e1_sgn = edge_lookup[(vid, other, sh_b)]
                    d_bc = tuple(e_ax[k] - sh_b[k] for k in range(3))
                    e2_id, e2_sgn = edge_lookup[(other, vid, d_bc)]
                    e3_id, e3_sgn = edge_lookup[(vid, vid, tuple(e_ax))]
                    faces.append(
                        [
                            (e1_id, e1_sgn, (0, 0, 0) if e1_sgn == 1 else sh_b),
                            (e2_id, e2_sgn, sh_b if e2_sgn == 1 else tuple(e_ax)),
                            (e3_id, -e3_sgn, (0, 0, 0)),
                        ]
                    )

    def _canon_tri(pts: Tuple[Tuple[int, int, int], ...]):
        pts_s = tuple(sorted(pts))
        p0 = pts_s[0]
        sh = ((p0[0] // 4) * 4, (p0[1] // 4) * 4, (p0[2] // 4) * 4)
        return tuple((p[0] - sh[0], p[1] - sh[1], p[2] - sh[2]) for p in pts_s), sh

    tri_map: Dict[Any, Tuple[int, int, Tuple[int, int, int]]] = {}
    fid = 0
    for vid in (0, 1):
        va_t = (0, 0, 0) if vid == 0 else (2, 2, 2)
        for ax in range(3):
            t_axes = [a for a in range(3) if a != ax]
            e_ax = [0, 0, 0]
            e_ax[ax] = 4
            vc_t = (va_t[0] + e_ax[0], va_t[1] + e_ax[1], va_t[2] + e_ax[2])
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    dab = [0, 0, 0]
                    dab[ax] = 2
                    dab[t_axes[0]] = 2 * s1
                    dab[t_axes[1]] = 2 * s2
                    vb_t = (va_t[0] + dab[0], va_t[1] + dab[1], va_t[2] + dab[2])
                    ct, sh_f = _canon_tri((va_t, vb_t, vc_t))
                    pts_sh = tuple((p[0] - sh_f[0], p[1] - sh_f[1], p[2] - sh_f[2]) for p in (va_t, vb_t, vc_t))
                    idx_perm = [pts_sh.index(q_pt) for q_pt in ct]
                    invs = sum(1 for i in range(3) for j in range(i + 1, 3) if idx_perm[i] > idx_perm[j])
                    tri_map[ct] = (fid, 1 if invs % 2 == 0 else -1, sh_f)
                    fid += 1

    tets: List[List[Tuple[int, int, Tuple[int, int, int]]]] = []
    for ax0 in range(3):
        for ax1 in range(3):
            if ax1 == ax0:
                continue
            ax2 = 3 - ax0 - ax1
            p0 = [0, 0, 0]
            p1 = [0, 0, 0]
            p1[ax0] = 4
            for s2 in (-2, 2):
                q0 = [0, 0, 0]
                q0[ax0], q0[ax1], q0[ax2] = 2, -2, s2
                q1 = [0, 0, 0]
                q1[ax0], q1[ax1], q1[ax2] = 2, 2, s2
                tet_pts = [tuple(p0), tuple(p1), tuple(q0), tuple(q1)]
                m_det = np.array([np.array(tet_pts[k]) - np.array(tet_pts[0]) for k in (1, 2, 3)], dtype=float)
                if np.linalg.det(m_det) < 0.0:
                    tet_pts[2], tet_pts[3] = tet_pts[3], tet_pts[2]
                b_terms = []
                for drop in range(4):
                    sub = tuple(tet_pts[j] for j in range(4) if j != drop)
                    ct, sh_s = _canon_tri(sub)
                    pts_sh = tuple((p[0] - sh_s[0], p[1] - sh_s[1], p[2] - sh_s[2]) for p in sub)
                    idx_perm = [pts_sh.index(q_pt) for q_pt in ct]
                    invs = sum(1 for i in range(3) for j in range(i + 1, 3) if idx_perm[i] > idx_perm[j])
                    sgn_sub = (1 if drop % 2 == 0 else -1) * (1 if invs % 2 == 0 else -1)
                    f_idx, f_sgn, sh_f = tri_map[ct]
                    sh_rel = ((sh_s[0] - sh_f[0]) // 4, (sh_s[1] - sh_f[1]) // 4, (sh_s[2] - sh_f[2]) // 4)
                    b_terms.append((f_idx, sgn_sub * f_sgn, sh_rel))
                tets.append(b_terms)
    return edges, faces, tets


def check_4d_tvor_supertrace() -> Dict[str, Any]:
    edges, faces, tets = build_tvor_52_complex()
    kvec = np.array([0.31, -0.17, 0.23], dtype=float)
    d0 = np.zeros((14, 2), dtype=complex)
    for eid, (u_i, v_i, sh) in enumerate(edges):
        ph = np.exp(1j * float(np.dot(kvec, 4.0 * np.array(sh, dtype=float))))
        d0[eid, u_i] -= 1.0
        d0[eid, v_i] += ph
    d1 = np.zeros((24, 14), dtype=complex)
    for fid_i, f_terms in enumerate(faces):
        for eid, sgn, sh in f_terms:
            ph = np.exp(1j * float(np.dot(kvec, 4.0 * np.array(sh, dtype=float))))
            d1[fid_i, eid] += float(sgn) * ph
    d2 = np.zeros((12, 24), dtype=complex)
    for cid_i, b_terms in enumerate(tets):
        for f_idx, sgn, sh in b_terms:
            ph = np.exp(1j * float(np.dot(kvec, 4.0 * np.array(sh, dtype=float))))
            d2[cid_i, f_idx] += float(sgn) * ph

    # Product complex (T_Vor) x (S^1_1cell) at non-zero Euclidean phase kt = 0.29
    # C^p = C^p(T_Vor) oplus C^{p-1}(T_Vor) -> dimensions (2, 16, 38, 36, 12) = 104
    kt = 0.29
    dt = np.array([[np.exp(1j * kt) - 1.0]], dtype=complex)
    # Build 104x104 coboundary matrix d_4D with Koszul sign (-1)^p on spatial factor
    # Order blocks: C0(2), C1=[14, 2](16), C2=[24, 14](38), C3=[12, 24](36), C4=[12](12)
    offsets = [0, 2, 18, 56, 92, 104]
    d4 = np.zeros((104, 104), dtype=complex)
    # d_4D: C0 -> C1
    d4[2:16, 0:2] = d0
    d4[16:18, 0:2] = dt[0, 0] * np.eye(2)
    # d_4D: C1 -> C2
    d4[18:42, 2:16] = d1
    d4[42:56, 2:16] = -dt[0, 0] * np.eye(14)
    d4[42:56, 16:18] = d0
    # d_4D: C2 -> C3
    d4[56:68, 18:42] = d2
    d4[68:92, 18:42] = dt[0, 0] * np.eye(24)
    d4[68:92, 42:56] = d1
    # d_4D: C3 -> C4
    d4[92:104, 56:68] = -dt[0, 0] * np.eye(12)
    d4[92:104, 68:92] = d2

    nilpot = float(np.max(np.abs(d4 @ d4)))
    dd = d4 + d4.conj().T
    lap = dd @ dd
    gamma = np.zeros(104, dtype=float)
    for p, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
        gamma[lo:hi] = 1.0 if p % 2 == 0 else -1.0
    str_vals = {}
    for tv in (0.1, 1.0, 5.0):
        # Compute per-grade trace from Hermitian block eigenvalues
        tr_alt = 0.0
        for p, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
            evals = eigh(lap[lo:hi, lo:hi], eigvals_only=True)
            tr_alt += ((-1.0) ** p) * float(np.sum(np.exp(-tv * evals)))
        str_vals[str(tv)] = tr_alt
    return {
        "nilpot": nilpot,
        "dims": [hi - lo for lo, hi in zip(offsets[:-1], offsets[1:])],
        "euler": int(np.sum(gamma)),
        "str_vals": str_vals,
    }


# ---------------------------------------------------------------------------
# Part 2: Exact infinite-volume 2D_4^* a_1 vs a_2 heat-kernel cutoff ratio
# ---------------------------------------------------------------------------
def c_nm_table(n_max: int, m_vals: Tuple[int, ...], s: float) -> np.ndarray:
    max_m = max(m_vals)
    m_bound = n_max + max_m + 1
    iv_arr = ive(np.arange(m_bound // 2 + 2), s)
    row = np.zeros(m_bound + 2, dtype=np.float64)
    for k in range(0, m_bound + 1, 2):
        row[k] = iv_arr[k // 2]
    m_arr = np.array(m_vals, dtype=np.int64)
    out = np.zeros((n_max + 1, len(m_vals)), dtype=np.float64)
    out[0, :] = row[m_arr]
    for n in range(1, n_max + 1):
        new_lim = m_bound - n
        nxt = np.empty(new_lim + 2, dtype=np.float64)
        nxt[0] = row[1]
        nxt[1 : new_lim + 1] = 0.5 * (row[0:new_lim] + row[2 : new_lim + 2])
        nxt[new_lim + 1] = 0.0
        row = nxt
        out[n, :] = row[m_arr]
    return out


def hk_origin_bessel(t: float) -> float:
    if t == 0.0:
        return 1.0
    lam = _B_COEFF * t
    n_hi = int(lam + 10.5 * math.sqrt(lam) + 32)
    c_tab = c_nm_table(n_hi, (0,), _A_COEFF * t)[:, 0]
    ns = np.arange(n_hi + 1, dtype=np.float64)
    p = np.exp(-lam + ns * math.log(lam) - np.array([math.lgamma(n + 1.0) for n in ns]))
    mask = (np.arange(n_hi + 1) & 1) == 0
    return float(np.sum(p[mask] * (c_tab[mask] ** 4)))


def hk_origin_asymp(t: float, c1: float = 1.0, c2: float = 4.0 / 3.0, c3: float = 83.0 / 36.0) -> float:
    tau = _SQRT8 * t
    return (1.0 / (16.0 * (math.pi**2) * t * t)) * (1.0 + c1 / tau + c2 / (tau**2) + c3 / (tau**3))


def integral_origin(mu2: float, t_cut: float = 36.0) -> float:
    acc = 0.0
    for a, b, nq in ((0.0, 2.0, 48), (2.0, 8.0, 64), (8.0, t_cut, 64)):
        xi, wi = leggauss(nq)
        ts = 0.5 * (b - a) * xi + 0.5 * (a + b)
        ws = 0.5 * (b - a) * wi
        for t, w in zip(ts, ws):
            acc += float(w) * hk_origin_bessel(float(t)) * (math.exp(-mu2 * float(t)) if mu2 else 1.0)
    if mu2 == 0.0:
        tau_c = _SQRT8 * t_cut
        tail = (1.0 / (16.0 * math.pi**2 * t_cut)) * (
            1.0 + 1.0 / (2.0 * tau_c) + (4.0 / 3.0) / (3.0 * tau_c**2) + (83.0 / 36.0) / (4.0 * tau_c**3)
        )
        return acc + tail
    tail, _ = quad(lambda t: math.exp(-mu2 * t) * hk_origin_asymp(t), t_cut, 250.0, epsabs=1e-16, epsrel=1e-14)
    return acc + float(tail)


def compute_clog_2d4star(t_cut: float = 36.0) -> float:
    # C_log = lim_{mu->0+} [16 pi^2 int_0^inf t e^{-mu^2 t} K(0;t) dt + ln(mu^2)]
    # Split at t_cut: int_0^{t_cut} 16 pi^2 t K(t) dt + int_{t_cut}^inf (1/t + sum c_j/(tau^j t)) e^{-mu^2 t} dt + ln(mu^2)
    # Since int_{t_cut}^inf e^{-mu^2 t}/t dt = -gamma_E - ln(mu^2 t_cut) + O(mu^2 t_cut), ln(mu^2) cancels exactly!
    gamma_e = 0.5772156649015329
    acc = 0.0
    for a, b, nq in ((0.0, 2.0, 48), (2.0, 8.0, 64), (8.0, t_cut, 64)):
        xi, wi = leggauss(nq)
        ts = 0.5 * (b - a) * xi + 0.5 * (a + b)
        ws = 0.5 * (b - a) * wi
        for t, w in zip(ts, ws):
            acc += float(w) * (16.0 * math.pi**2 * float(t) * hk_origin_bessel(float(t)))
    tau_c = _SQRT8 * t_cut
    tail_sub = (
        -gamma_e
        - math.log(t_cut)
        + 1.0 / tau_c
        + (4.0 / 3.0) / (2.0 * tau_c**2)
        + (83.0 / 36.0) / (3.0 * tau_c**3)
    )
    return acc + tail_sub


def compute_i4_massive(m2: float, t_cut: float = 36.0) -> float:
    acc = 0.0
    for a, b, nq in ((0.0, 2.0, 48), (2.0, 8.0, 64), (8.0, t_cut, 64)):
        xi, wi = leggauss(nq)
        ts = 0.5 * (b - a) * xi + 0.5 * (a + b)
        ws = 0.5 * (b - a) * wi
        for t, w in zip(ts, ws):
            acc += float(w) * float(t) * hk_origin_bessel(float(t)) * math.exp(-m2 * float(t))
    t_lead = float(exp1(m2 * t_cut)) / (16.0 * math.pi**2)
    t_rem, _ = quad(
        lambda t: t * math.exp(-m2 * t) * (hk_origin_asymp(t) - 1.0 / (16.0 * math.pi**2 * t * t)),
        t_cut,
        math.inf,
        epsabs=1.0e-16,
        epsrel=1.0e-13,
    )
    return acc + t_lead + float(t_rem)


# ---------------------------------------------------------------------------
# Part 3: T_Vor Plebanski-Tamm-Gordon curved acoustic-metric homogenization
# ---------------------------------------------------------------------------
def _simplex_multi_indices(deg: int) -> List[Tuple[int, int, int, int]]:
    return [
        (a0, a1, a2, deg - a0 - a1 - a2)
        for a0 in range(deg + 1)
        for a1 in range(deg - a0 + 1)
        for a2 in range(deg - a0 - a1 + 1)
    ]


class DisphenoidCurlSolver:
    def __init__(self, verts: np.ndarray, p_deg: int) -> None:
        self.verts = np.asarray(verts, dtype=float)
        self.p_deg = p_deg
        self.vol = abs(float(np.linalg.det(self.verts[1:] - self.verts[0]))) / 6.0
        inv_mat = np.linalg.inv(np.hstack([self.verts, np.ones((4, 1), dtype=float)]))
        self.grads = inv_mat[:3, :].T
        self.cross_g = np.array([[np.cross(self.grads[k], self.grads[i]) for i in range(4)] for k in range(4)])
        self.fact = np.array([float(math.factorial(k)) for k in range(2 * p_deg + 6)], dtype=float)
        gens = []
        for i in range(4):
            for al in _simplex_multi_indices(p_deg - 3):
                gens.append((i, tuple(al[j] + (0 if j == i else 1) for j in range(4))))
        self.n_gen = len(gens)
        self.u_exps = np.zeros((self.n_gen, 3, 4), dtype=int)
        self.u_vecs = np.zeros((self.n_gen, 3, 3), dtype=float)
        self.a_exps = np.zeros((self.n_gen, 4), dtype=int)
        self.a_vecs = np.zeros((self.n_gen, 3), dtype=float)
        for m, (i, a) in enumerate(gens):
            self.a_exps[m], self.a_vecs[m] = a, self.grads[i]
            slot = 0
            for k in range(4):
                if k == i:
                    continue
                if a[k] > 0:
                    eu = list(a)
                    eu[k] -= 1
                    self.u_exps[m, slot], self.u_vecs[m, slot] = eu, a[k] * self.cross_g[k, i]
                slot += 1
        f = self.fact
        e_mat = np.zeros((self.n_gen, self.n_gen))
        b_mat = np.zeros((self.n_gen, self.n_gen))
        for s1 in range(3):
            v1, e1 = self.u_vecs[:, s1, :], self.u_exps[:, s1, :]
            ex = self.a_exps[:, None, :] + e1[None, :, :]
            b_mat += (self.a_vecs @ v1.T) * (6.0 * self.vol) * (f[ex[..., 0]] * f[ex[..., 1]] * f[ex[..., 2]] * f[ex[..., 3]]) / f[ex[..., 0] + ex[..., 1] + ex[..., 2] + ex[..., 3] + 3]
            for s2 in range(s1, 3):
                v2, e2 = self.u_vecs[:, s2, :], self.u_exps[:, s2, :]
                ex2 = e1[:, None, :] + e2[None, :, :]
                blk = (v1 @ v2.T) * (6.0 * self.vol) * (f[ex2[..., 0]] * f[ex2[..., 1]] * f[ex2[..., 2]] * f[ex2[..., 3]]) / f[ex2[..., 0] + ex2[..., 1] + ex2[..., 2] + ex2[..., 3] + 3]
                e_mat += blk if s1 == s2 else (blk + blk.T)
        e_mat = 0.5 * (e_mat + e_mat.T)
        b_mat = 0.5 * (b_mat + b_mat.T)
        inv_ds = 1.0 / np.sqrt(np.maximum(np.diag(e_mat), 1e-30))
        evals_e, evecs_e = eigh((inv_ds[:, None] * e_mat) * inv_ds[None, :])
        keep = evals_e > 1e-11 * float(evals_e[-1])
        self.W = inv_ds[:, None] * (evecs_e[:, keep] / np.sqrt(evals_e[keep])[None, :])
        b_red = 0.5 * (self.W.T @ b_mat @ self.W + (self.W.T @ b_mat @ self.W).T)
        self.gammas, self.v_gam = eigh(b_red)


def tet_gl_rule(n: int) -> Tuple[np.ndarray, np.ndarray]:
    xi, wi = leggauss(n)
    tq, wt = 0.5 * (xi + 1.0), 0.5 * wi
    pts = np.array([[a, (1 - a) * b, (1 - a) * (1 - b) * c, (1 - a) * (1 - b) * (1 - c)] for a in tq for b in tq for c in tq])
    wts = np.array([wa * wb * wc * ((1 - a) ** 2) * (1 - b) * 6.0 for a, wa in zip(tq, wt) for b, wb in zip(tq, wt) for _c, wc in zip(tq, wt)])
    return pts, wts


def build_tvor_bundle() -> Dict[str, Any]:
    sol7 = DisphenoidCurlSolver(_V_REF, 7)
    c7 = sol7.W @ sol7.v_gam[:, -1]
    monoms = sorted({tuple(int(x) for x in sol7.u_exps[m, s]) for m in range(sol7.n_gen) for s in range(3) if np.any(sol7.u_vecs[m, s])})
    m_idx = {e: i for i, e in enumerate(monoms)}
    u_coeff = np.zeros((len(monoms), 3))
    for m in range(sol7.n_gen):
        for s in range(3):
            if np.any(sol7.u_vecs[m, s]):
                u_coeff[m_idx[tuple(int(x) for x in sol7.u_exps[m, s])]] += float(c7[m]) * sol7.u_vecs[m, s]
    ex_arr = np.array(monoms, dtype=int)
    max_deg = int(np.max(ex_arr))
    u_rms = 1.0 / math.sqrt(sol7.vol)

    verts = sorted({tuple((signs[i] * perm[i]) % _PERIOD for i in range(3)) for perm in set(permutations((0, 1, 2))) for signs in product((1, -1), repeat=3)})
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
    aligned_cells, q_isos, tets_lvl0 = [], [], []
    for ci, idx in enumerate(range(orig * 12, (orig + 1) * 12)):
        pts = np.array(sorted((int(round(p[0])), int(round(p[1])), int(round(p[2]))) for p in vor.vertices[vor.regions[vor.point_region[idx]]]), dtype=float)
        lp = [(i, j) for i in range(4) for j in range(i + 1, 4) if abs(float(np.linalg.norm(pts[i] - pts[j])) - 4.0) < 1e-8]
        ez = (0.5 * (pts[lp[1][0]] + pts[lp[1][1]]) - 0.5 * (pts[lp[0][0]] + pts[lp[0][1]])) / 2.0
        z_ax = int(np.argmax(np.abs(ez)))
        rel_v = pts - np.mean(pts, axis=0)[None, :]
        ch_v = float(col[ci])
        for perm in permutations(range(4)):
            qi = rel_v[list(perm)].T @ pinv_ref
            if np.allclose(qi.T @ qi, np.eye(3), atol=1e-10) and abs(float(np.linalg.det(qi)) - ch_v) < 1e-10 and abs(abs(float((qi @ np.array([0, 0, 1]))[z_ax])) - 1.0) < 1e-10:
                mv = pts[list(perm)]
                aligned_cells.append(mv)
                q_isos.append(qi)
                tets_lvl0.append((np.rint(mv).astype(np.int64), np.eye(4), ci))
                break
    return {"sol7": sol7, "ex_arr": ex_arr, "u_coeff": u_coeff, "max_deg": max_deg, "u_rms": u_rms, "aligned_cells": aligned_cells, "q_isos": q_isos, "tets_lvl0": tets_lvl0}


def eval_u(lq_pts: np.ndarray, bundle: Dict[str, Any]) -> np.ndarray:
    ex_arr, u_coeff, md = bundle["ex_arr"], bundle["u_coeff"], bundle["max_deg"]
    p = [np.ones((len(lq_pts), md + 1)) for _ in range(4)]
    for d in range(4):
        for k in range(1, md + 1):
            p[d][:, k] = p[d][:, k - 1] * lq_pts[:, d]
    mon = p[0][:, ex_arr[:, 0]] * p[1][:, ex_arr[:, 1]] * p[2][:, ex_arr[:, 2]] * p[3][:, ex_arr[:, 3]]
    return (mon @ u_coeff) / bundle["u_rms"]


def polar_continuous_q(bundle: Dict[str, Any]) -> Tuple[List[np.ndarray], List[int], int]:
    cells, q_isos = bundle["aligned_cells"], bundle["q_isos"]
    faces: Dict[Tuple[int, int, int], List[Tuple[int, int]]] = {}
    for cid, cv in enumerate(cells):
        for opp in range(4):
            idx3 = [i for i in range(4) if i != opp]
            mid = np.mean(cv[idx3], axis=0)
            fkey = tuple(int(round(mid[a] * 6.0)) % 24 for a in range(3))
            faces.setdefault(fkey, []).append((cid, opp))
    adj: Dict[int, List[Tuple[int, int]]] = {i: [] for i in range(12)}
    for pair in faces.values():
        (c1, o1), (c2, o2) = pair
        cv1, cv2 = cells[c1], cells[c2]
        i1s = [i for i in range(4) if i != o1]
        i2s = []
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
        b1p, b2p = np.zeros((1, 4)), np.zeros((1, 4))
        b1p[0, i1s] = [0.2, 0.3, 0.5]
        b2p[0, i2s] = [0.2, 0.3, 0.5]
        u1 = q_isos[c1] @ eval_u(b1p, bundle)[0]
        u2 = q_isos[c2] @ eval_u(b2p, bundle)[0]
        sgn = 1 if float(np.linalg.norm(u1 - u2)) < float(np.linalg.norm(u1 + u2)) else -1
        adj[c1].append((c2, sgn))
        adj[c2].append((c1, sgn))
    sign: Dict[int, int] = {0: 1}
    q = deque([0])
    conflicts = 0
    while q:
        u = q.popleft()
        for v, s in adj[u]:
            if v not in sign:
                sign[v] = sign[u] * s
                q.append(v)
            elif sign[v] != sign[u] * s:
                conflicts += 1
    assert conflicts == 0
    s_pol = [sign[i] for i in range(12)]
    pos = sum(1 for c1 in range(12) for c2, s in adj[c1] if c2 > c1 and s_pol[c1] * s_pol[c2] * s == 1)
    assert pos == 24
    return [float(s_pol[i]) * q_isos[i] for i in range(12)], s_pol, pos


def skew_cross_mat(vec: np.ndarray) -> np.ndarray:
    w = np.zeros((vec.shape[0], 3, 3), dtype=float)
    w[:, 0, 1] = -vec[:, 2]
    w[:, 0, 2] = vec[:, 1]
    w[:, 1, 0] = vec[:, 2]
    w[:, 1, 2] = -vec[:, 0]
    w[:, 2, 0] = -vec[:, 1]
    w[:, 2, 1] = vec[:, 0]
    return w


def solve_spd_bianiso_dense(lq: np.ndarray, wq: np.ndarray, aligned_cells: List[np.ndarray], q_pol: List[np.ndarray], p_fe: int, u_q: np.ndarray, chi_q: np.ndarray, ma: float) -> Tuple[float, float, float, float, float, int]:
    b_tuples = [(b0, b1, b2, p_fe - b0 - b1 - b2) for b0 in range(p_fe + 1) for b1 in range(p_fe + 1 - b0) for b2 in range(p_fe + 1 - b0 - b1)]
    n_loc = len(b_tuples)
    b_ref = np.array(b_tuples, dtype=float) / float(p_fe)
    exps = np.array(b_tuples, dtype=int)
    v_mat = np.ones((n_loc, n_loc))
    for m in range(n_loc):
        for d in range(4):
            if exps[m, d] > 0:
                v_mat[:, m] *= b_ref[:, d] ** exps[m, d]
    inv_v = np.linalg.inv(v_mat)
    dl_mon = np.zeros((len(lq), n_loc, 4))
    for m in range(n_loc):
        for j in range(4):
            if exps[m, j] > 0:
                term = float(exps[m, j]) * np.ones(len(lq))
                for d in range(4):
                    pw = exps[m, d] - (1 if d == j else 0)
                    if pw > 0:
                        term *= lq[:, d] ** pw
                dl_mon[:, m, j] = term
    dphi_dl = np.einsum("qmj,mk->qkj", dl_mon, inv_v)
    node_map: Dict[Tuple[int, int, int], int] = {}
    cell_dofs = np.zeros((12, n_loc), dtype=int)
    cell_grad_l = np.zeros((12, 4, 3))
    for cid, cv in enumerate(aligned_cells):
        cell_grad_l[cid] = np.linalg.inv(np.hstack([cv, np.ones((4, 1))]))[:3, :].T
        for loc_i, pt in enumerate(b_ref @ cv):
            key = tuple(int(round(pt[a] * p_fe)) % (_PERIOD * p_fe) for a in range(3))
            if key not in node_map:
                node_map[key] = len(node_map)
            cell_dofs[cid, loc_i] = node_map[key]
    n_dof = len(node_map)
    k_b, k_ee, k_hh, k_eh = (np.zeros((n_dof, n_dof)) for _ in range(4))
    r_b, r_ee, r_hh, r_w = (np.zeros((n_dof, 3)) for _ in range(4))
    v_b = 0.0
    m_v, w_v = np.zeros((3, 3)), np.zeros((3, 3))
    w_chi, w_inv_chi = wq * chi_q, wq / chi_q
    eye3 = np.eye(3)[None, :, :]
    for cid in range(12):
        dphi_x = np.einsum("qkj,ja->qka", dphi_dl, cell_grad_l[cid], optimize=True)
        b_g = ma * (u_q @ q_pol[cid].T)
        b2 = np.sum(b_g * b_g, axis=1)
        assert float(np.max(b2)) < 1.0
        inv1 = 1.0 / (1.0 - b2)
        eps_g = inv1[:, None, None] * (eye3 - b_g[:, :, None] * b_g[:, None, :])
        ww = wq[:, None, None] * skew_cross_mat(b_g * inv1[:, None])
        wm_e = w_chi[:, None, None] * eps_g
        wm_h = w_inv_chi[:, None, None] * eps_g
        v_b += float(np.sum(w_chi))
        m_v += np.sum(wm_e, axis=0)
        w_v += np.sum(ww, axis=0)
        dofs = cell_dofs[cid]
        d_flat = dphi_x.transpose(0, 2, 1).reshape(len(lq) * 3, n_loc)
        wd_b = w_chi[:, None, None] * dphi_x
        wd_e = np.einsum("qab,qjb->qja", wm_e, dphi_x, optimize=True)
        wd_h = np.einsum("qab,qjb->qja", wm_h, dphi_x, optimize=True)
        wd_w = np.einsum("qab,qjb->qja", ww, dphi_x, optimize=True)
        np.add.at(k_b, (dofs[:, None], dofs[None, :]), d_flat.T @ wd_b.transpose(0, 2, 1).reshape(len(lq) * 3, n_loc))
        np.add.at(k_ee, (dofs[:, None], dofs[None, :]), d_flat.T @ wd_e.transpose(0, 2, 1).reshape(len(lq) * 3, n_loc))
        np.add.at(k_hh, (dofs[:, None], dofs[None, :]), d_flat.T @ wd_h.transpose(0, 2, 1).reshape(len(lq) * 3, n_loc))
        np.add.at(k_eh, (dofs[:, None], dofs[None, :]), d_flat.T @ wd_w.transpose(0, 2, 1).reshape(len(lq) * 3, n_loc))
        np.add.at(r_b, (dofs, slice(None)), np.sum(wd_b, axis=0))
        np.add.at(r_ee, (dofs, slice(None)), np.einsum("qia,qab->ib", dphi_x, wm_e, optimize=True))
        np.add.at(r_hh, (dofs, slice(None)), np.einsum("qia,qab->ib", dphi_x, wm_h, optimize=True))
        np.add.at(r_w, (dofs, slice(None)), np.einsum("qia,qab->ib", dphi_x, ww, optimize=True))
    free = np.arange(1, n_dof)
    nf = len(free)
    eps_b = (v_b * np.eye(3) - r_b[free, :].T @ np.linalg.solve(k_b[np.ix_(free, free)], r_b[free, :])) / 64.0
    eps_h0 = (m_v - r_ee[free, :].T @ np.linalg.solve(k_ee[np.ix_(free, free)], r_ee[free, :])) / 64.0
    k_eh_f = k_eh[np.ix_(free, free)]
    rhs = np.vstack([r_ee[free, :], -r_w[free, :]])
    sol = np.linalg.solve(np.block([[k_ee[np.ix_(free, free)], k_eh_f], [k_eh_f.T, k_hh[np.ix_(free, free)]]]), rhs)
    eps_d = (m_v - sol.T @ rhs) / 64.0
    gme_d = (-w_v - r_w[free, :].T @ sol[:nf, :] - r_hh[free, :].T @ sol[nf:, :]) / 64.0
    vb, vd, vh = (float(np.trace(x) / 3.0) for x in (eps_b, eps_d, eps_h0))
    return vb, vd, vh, float(np.max(np.abs(eps_d - vd * np.eye(3)))), float(np.max(np.abs(gme_d))), n_dof


def bey_subdivide(tets, period: int):
    new_period = period * 2
    diags = (
        ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)),
        ((0, 2), (1, 3), (0, 1), (2, 3), (0, 3), (1, 2)),
        ((0, 3), (1, 2), (0, 1), (2, 3), (0, 2), (1, 3)),
    )
    out = []
    for iv, bmat_t, cid in tets:
        v = iv * 2
        m = {(i, j): (v[i] + v[j]) // 2 for i in range(4) for j in range(i + 1, 4)}
        bm = {(i, j): 0.5 * (bmat_t[i] + bmat_t[j]) for i in range(4) for j in range(i + 1, 4)}
        for cv, cb in (
            ((v[0], m[(0, 1)], m[(0, 2)], m[(0, 3)]), (bmat_t[0], bm[(0, 1)], bm[(0, 2)], bm[(0, 3)])),
            ((m[(0, 1)], v[1], m[(1, 2)], m[(1, 3)]), (bm[(0, 1)], bmat_t[1], bm[(1, 2)], bm[(1, 3)])),
            ((m[(0, 2)], m[(1, 2)], v[2], m[(2, 3)]), (bm[(0, 2)], bm[(1, 2)], bmat_t[2], bm[(2, 3)])),
            ((m[(0, 3)], m[(1, 3)], m[(2, 3)], v[3]), (bm[(0, 3)], bm[(1, 3)], bm[(2, 3)], bmat_t[3])),
        ):
            out.append((np.stack(cv), np.stack(cb), cid))
        best = None
        for d_idx, (a, b, c, d, e, f) in enumerate(diags):
            pa, pb = m[a], m[b]
            ka = tuple(int(x % new_period) for x in pa)
            kb = tuple(int(x % new_period) for x in pb)
            key = (int(np.sum((pa - pb) ** 2)), min(ka, kb), max(ka, kb), d_idx)
            if best is None or key < best[0]:
                best = (key, (a, b, c, d, e, f))
        a, b, c, d, e, f = best[1]
        eq = (c, e, d, f)
        for k in range(4):
            out.append((np.stack([m[a], m[b], m[eq[k]], m[eq[(k + 1) % 4]]]), np.stack([bm[a], bm[b], bm[eq[k]], bm[eq[(k + 1) % 4]]]), cid))
    return out, new_period


def solve_bey_4tier(tets, period: int, bundle: Dict[str, Any], q_pol: List[np.ndarray], ma: float, ngl: int = 8, pure: bool = False) -> Tuple[float, float, float, float, float, float]:
    scale = 4.0 / float(period)
    vmap: Dict[Tuple[int, int, int], int] = {}
    emap: Dict[Any, int] = {}
    c_verts, c_edges = [], []
    for iv, _, _ in tets:
        vkeys = [tuple(int(x % period) for x in iv[i]) for i in range(4)]
        vids = [vmap.setdefault(vk, len(vmap)) for vk in vkeys]
        c_verts.append(vids)
        el = []
        for i in range(4):
            for j in range(i + 1, 4):
                da = tuple(int(iv[j, k] - iv[i, k]) for k in range(3))
                db = tuple(-x for x in da)
                k1, k2 = (vkeys[i], da), (vkeys[j], db)
                ek, la, lb = (k1, i, j) if k1 < k2 else (k2, j, i)
                el.append((emap.setdefault(ek, len(emap)), la, lb))
        c_edges.append(el)
    n_v, n_e = len(vmap), len(emap)
    n_h1 = n_v + n_e
    lqb, wqb = tet_gl_rule(ngl)
    q_n = len(lqb)
    dphi_dl = np.zeros((q_n, 10, 4))
    for i in range(4):
        dphi_dl[:, i, i] = 4.0 * lqb[:, i] - 1.0
    edge_pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    for eloc, (a, b) in enumerate(edge_pairs):
        dphi_dl[:, 4 + eloc, a] = 4.0 * lqb[:, b]
        dphi_dl[:, 4 + eloc, b] = 4.0 * lqb[:, a]
    b_int = (np.ones((4, 4)) + np.eye(4)) / 20.0
    eye3 = np.eye(3)[None, :, :]
    r_h1, c_h1, v_base, v_ee, v_hh, v_eh = [], [], [], [], [], []
    r_cc, c_cc, v_cc, r_pa, c_pa, v_pa = [], [], [], [], [], []
    r_base, r_ee, r_w = (np.zeros((n_h1, 3)) for _ in range(3))
    r_curlb = np.zeros((n_e, 3))
    v_b = u2_sum = 0.0
    m_v = np.zeros((3, 3))
    for tid, (iv, bmat_t, cid) in enumerate(tets):
        pts_f = iv.astype(float) * scale
        gl = np.linalg.inv(np.hstack([pts_f, np.ones((4, 1))]))[:3, :].T
        vol_t = abs(float(np.linalg.det(pts_f[1:] - pts_f[0]))) / 6.0
        wt = vol_t * wqb
        u_loc = eval_u(lqb @ bmat_t, bundle)
        u2_loc = np.sum(u_loc * u_loc, axis=1)
        u2_sum += float(np.sum(wt * u2_loc))
        chi = np.ones(q_n) if pure else u2_loc
        b_g = ma * (u_loc @ q_pol[cid].T)
        b2 = np.sum(b_g * b_g, axis=1)
        inv1 = 1.0 / (1.0 - b2)
        eps_g = inv1[:, None, None] * (eye3 - b_g[:, :, None] * b_g[:, None, :])
        n_g = (1.0 - b2)[:, None, None] * eye3 + b_g[:, :, None] * b_g[:, None, :]
        b_mat = skew_cross_mat(b_g)
        w_g = inv1[:, None, None] * b_mat
        dphi_x = np.einsum("qkj,ja->qka", dphi_dl, gl, optimize=True)
        em_loc = {(min(la, lb), max(la, lb)): n_v + eid for eid, la, lb in c_edges[tid]}
        dofs_h1 = np.array(c_verts[tid] + [em_loc[p] for p in edge_pairs], dtype=np.int32)
        el = c_edges[tid]
        dofs_e = np.array([e[0] for e in el], dtype=np.int32)
        la = np.array([e[1] for e in el], dtype=np.int32)
        lb = np.array([e[2] for e in el], dtype=np.int32)
        curls = 2.0 * np.cross(gl[la], gl[lb])
        w_chi = wt * chi
        v_b += float(np.sum(w_chi))
        wm_e = w_chi[:, None, None] * eps_g
        wm_h = (wt / chi)[:, None, None] * eps_g
        ww = wt[:, None, None] * w_g
        m_v += np.sum(wm_e, axis=0)
        r_h1.append(np.repeat(dofs_h1, 10))
        c_h1.append(np.tile(dofs_h1, 10))
        v_base.append(np.einsum("q,qia,qja->ij", w_chi, dphi_x, dphi_x, optimize=True).ravel())
        v_ee.append(np.einsum("qia,qab,qjb->ij", dphi_x, wm_e, dphi_x, optimize=True).ravel())
        v_hh.append(np.einsum("qia,qab,qjb->ij", dphi_x, wm_h, dphi_x, optimize=True).ravel())
        v_eh.append(np.einsum("qia,qab,qjb->ij", dphi_x, ww, dphi_x, optimize=True).ravel())
        np.add.at(r_base, (dofs_h1, slice(None)), np.einsum("q,qia->ia", w_chi, dphi_x, optimize=True))
        np.add.at(r_ee, (dofs_h1, slice(None)), np.einsum("qia,qab->ib", dphi_x, wm_e, optimize=True))
        np.add.at(r_w, (dofs_h1, slice(None)), np.einsum("qia,qab->ib", dphi_x, ww, optimize=True))
        n_int = np.einsum("q,qab->ab", w_chi, n_g)
        gg = gl @ gl.T
        m_l2 = vol_t * (b_int[la[:, None], la[None, :]] * gg[lb[:, None], lb[None, :]] - b_int[la[:, None], lb[None, :]] * gg[lb[:, None], la[None, :]] - b_int[lb[:, None], la[None, :]] * gg[la[:, None], lb[None, :]] + b_int[lb[:, None], lb[None, :]] * gg[la[:, None], la[None, :]])
        r_cc.append(np.repeat(dofs_e, 6))
        c_cc.append(np.tile(dofs_e, 6))
        v_cc.append((curls @ n_int @ curls.T + 1.0e-10 * m_l2).ravel())
        r_pa.append(np.repeat(dofs_h1, 6))
        c_pa.append(np.tile(dofs_e, 10))
        v_pa.append((np.einsum("q,qia,qab->ib", w_chi, dphi_x, b_mat, optimize=True) @ curls.T).ravel())
        np.add.at(r_curlb, (dofs_e, slice(None)), curls @ np.einsum("q,qab->ab", w_chi, b_mat).T)
    rr_h1, cc_h1 = np.concatenate(r_h1), np.concatenate(c_h1)
    k_base = csc_matrix((np.concatenate(v_base), (rr_h1, cc_h1)), shape=(n_h1, n_h1))
    k_ee = csc_matrix((np.concatenate(v_ee), (rr_h1, cc_h1)), shape=(n_h1, n_h1))
    k_hh = csc_matrix((np.concatenate(v_hh), (rr_h1, cc_h1)), shape=(n_h1, n_h1))
    k_eh = csc_matrix((np.concatenate(v_eh), (rr_h1, cc_h1)), shape=(n_h1, n_h1))
    k_cc = csc_matrix((np.concatenate(v_cc), (np.concatenate(r_cc), np.concatenate(c_cc))), shape=(n_e, n_e))
    c_pa = csc_matrix((np.concatenate(v_pa), (np.concatenate(r_pa), np.concatenate(c_pa))), shape=(n_h1, n_e))
    free = np.arange(1, n_h1)
    nf = len(free)
    eps_b = (v_b * np.eye(3) - r_base[free, :].T @ spsolve(k_base[free, :][:, free], r_base[free, :])) / 64.0
    c_f = c_pa[free, :]
    sol_p = spsolve(bmat([[k_base[free, :][:, free], -c_f], [-c_f.T, -k_cc]], format="csc"), np.vstack([r_base[free, :], -r_curlb]))
    eps_p = (v_b * np.eye(3) - r_base[free, :].T @ sol_p[:nf, :] + r_curlb.T @ sol_p[nf:, :]) / 64.0
    rhs_d = np.vstack([r_ee[free, :], -r_w[free, :]])
    sol_d = spsolve(bmat([[k_ee[free, :][:, free], k_eh[free, :][:, free]], [k_eh[free, :][:, free].T, k_hh[free, :][:, free]]], format="csc"), rhs_d)
    eps_d = (m_v - sol_d.T @ rhs_d) / 64.0
    eps_h0 = (m_v - r_ee[free, :].T @ spsolve(k_ee[free, :][:, free], r_ee[free, :])) / 64.0
    vb, vp, vd, vh = (float(np.trace(x) / 3.0) for x in (eps_b, eps_p, eps_d, eps_h0))
    return vb, vp, vd, vh, float(np.max(np.abs(eps_d - vd * np.eye(3)))), abs(u2_sum / 64.0 - 1.0)


def solve_coupled_pitch_2l(i_eff: float) -> float:
    rhs_scale = 1.0 / (1.0 + i_eff / 6.0)
    lo, hi = 0.8, 2.2
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        ma = (mid * mid) / (3.0 * (math.pi**2) * _CPORT_FSI)
        val = (mid / math.pi) * (1.0 - (1.0 / 24.0) * ma * ma - (math.sqrt(2.0) / (3.0 * math.pi)) * ma) - (4.0 / 9.0) * rhs_scale
        if val < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main() -> None:
    t0 = time.perf_counter()
    print("=== Pathway C Prototype: Coupled Gauge-Gravity Spectral Lock & Bianisotropic Plebanski-Gordon Coframe ===")

    # 1. NG-IV.203a: 3-way pure spectral-action no-go
    st4 = check_4d_tvor_supertrace()
    b0_su4 = (11.0 / 3.0) * 4.0 - (2.0 / 3.0) * 12.0 * 0.5
    b0_su2 = (11.0 / 3.0) * 2.0 - (2.0 / 3.0) * 12.0 * 0.5
    c_ind_12_ps = 48 - 4 * 21
    a_cc_f0_1 = 2.0 / math.pi
    print(f"[NG-IV.203a-i]   4D T_Vor x Z_2 dims={st4['dims']} euler={st4['euler']} ||d^2||={st4['nilpot']:.2e} STr={st4['str_vals']}")
    print(f"[NG-IV.203a-ii]  G_PS N0=0 b0(SU4)={b0_su4:.6f}, b0(SU2)={b0_su2:.6f} (3.2x); dressed 9.5 vs 2.5 vs 17/6 (3.8x); 12*c_ind(N0=0)={c_ind_12_ps}")
    print(f"[NG-IV.203a-iii] Chamseddine-Connes single-copy (1/2 Tr) a_UV(f0=1) = 2/pi = {a_cc_f0_1:.12f} ({24.637825375410787/a_cc_f0_1:.4f}x shortfall); J-doubled = 4/pi = {2*a_cc_f0_1:.12f}")

    # 2. Exact infinite-volume 2D_4^* a_1 vs a_2 matched-scheme ratios
    gam_e = 0.5772156649015329
    i1_inf = integral_origin(0.0, 36.0)
    lam_a1 = 4.0 * math.pi * math.sqrt(i1_inf)
    clog_28 = compute_clog_2d4star(28.0)
    clog_36 = compute_clog_2d4star(36.0)
    lam_a2_msbar = math.exp(0.5 * clog_36)
    lam_a2_pt = math.exp(0.5 * (clog_36 + gam_e))
    lam_a2_mom = math.exp(0.5 * (clog_36 + 1.0))
    i4_m1 = compute_i4_massive(1.0, 36.0)
    print(f"[2D_4^* a1/a2]   I1_inf={i1_inf:.12f} (t_cut=36), Lam_a1*dK={lam_a1:.12f}")
    print(f"                 C_log(28)={clog_28:.12f}, C_log(36)={clog_36:.12f}, |diff|={abs(clog_36-clog_28):.2e}")
    print(f"                 PT matched: {lam_a2_pt:.12f} ({lam_a2_pt/lam_a1:.6f}x) | Mom matched: {lam_a2_mom:.12f} ({lam_a2_mom/lam_a1:.6f}x) | MSbar mixed: {lam_a2_msbar:.12f} ({lam_a2_msbar/lam_a1:.6f}x)")
    print(f"                 I4(1.0)={i4_m1:.12f}")

    # 3. Exact eta_c cancellation
    eta_h_horn = 2.0 * math.pi * (3.0 - 2.0 * math.sqrt(2.0))
    eta_c = math.sqrt(3.0) / _LAM1_DISP
    a0_horn = 4.0 * math.pi / (eta_h_horn * eta_c)
    dk_horn_sq = 4.0 * math.pi * eta_c / (3.0 * eta_h_horn)
    exact_horn_prod = 4.0 * (17.0 + 12.0 * math.sqrt(2.0)) / 3.0
    x_gold = 1.373573138075
    z_core_2l = dk_horn_sq / (x_gold**2)
    print(f"[eta_c cancel]   a0_Horn={a0_horn:.12f}, a0*dk^2={a0_horn*dk_horn_sq:.12f} (exact={exact_horn_prod:.12f})")
    print(f"                 Z_core(2L)={z_core_2l:.9f}, a_UV(Z_core,Horn)={a0_horn*z_core_2l:.9f}")

    # 4. Full bianisotropic Plebanski-Tamm-Gordon T_Vor homogenization (24/24 polar-continuous)
    bundle = build_tvor_bundle()
    q_pol, _, pos_faces = polar_continuous_q(bundle)
    ma_gold = (x_gold**2) / (3.0 * (math.pi**2) * _CPORT_FSI)
    lqb, wqb = tet_gl_rule(8)
    lq = np.vstack([lqb[:, list(perm)] for perm in _D2_PERMS])
    wq = np.concatenate([0.25 * wqb * bundle["sol7"].vol for _ in _D2_PERMS])
    u_q = eval_u(lq, bundle)
    u2_q = np.sum(u_q * u_q, axis=1)
    print(f"[T=12 GL(8)]     polar_cont={pos_faces}/24, <u2>={float(np.sum(wq*u2_q)/bundle['sol7'].vol):.15f}, Ma_gold={ma_gold:.12f}, max(beta^2)={float(np.max((ma_gold**2)*u2_q)):.7f}")
    sb8 = sd8 = 0.0
    for p_fe in (4, 8):
        vb, vd, vh, iso_d, gme_d, nd = solve_spd_bianiso_dense(lq, wq, bundle["aligned_cells"], q_pol, p_fe, u_q, u2_q, ma_gold)
        print(f"  p={p_fe} (ndof={nd:4d}): B=0:{vb:.9f} <= dual_SPD:{vd:.9f} ({(vd/vb-1)*100:+.4f}%, iso={iso_d:.1e}, gme={gme_d:.1e}) <= H=0:{vh:.9f} ({(vh/vb-1)*100:+.4f}%)")
        if p_fe == 8:
            sb8, sd8 = vb, vd
    _, p_dual, p_h0, p_iso, p_gme, _ = solve_spd_bianiso_dense(lq, wq, bundle["aligned_cells"], q_pol, 8, u_q, np.ones(len(lq)), ma_gold)
    print(f"  pure_Pleb(p=8): dual_SPD={p_dual:.9f} (iso={p_iso:.1e}, gme={p_gme:.1e}, a_UV={a0_horn*p_dual:.6f}) <= H=0={p_h0:.9f}")
    gap_b, gap_d = sb8 / z_core_2l - 1.0, sd8 / z_core_2l - 1.0
    print(f"  Z_core gap contraction (dual SPD): {gap_b*100:+.3f}% -> {gap_d*100:+.3f}% (factor={abs(gap_b/gap_d):.3f}x)")

    tets, period = bundle["tets_lvl0"], 4
    l2_base = l2_mid = 0.0
    for lvl in (0, 1, 2):
        vb, vp, vd, vh, iso_d, u2e = solve_bey_4tier(tets, period, bundle, q_pol, ma_gold, ngl=8, pure=False)
        _, pp, pd, ph, _, _ = solve_bey_4tier(tets, period, bundle, q_pol, ma_gold, ngl=8, pure=True)
        print(f"  Bey L={lvl} (u2_err={u2e:.1e}): B=0:{vb:.9f} <= primal:{vp:.9f} <= dual:{vd:.9f} (iso={iso_d:.1e}) <= H=0:{vh:.9f} | pure:[{pp:.6f},{pd:.6f},{ph:.6f}]")
        if lvl == 2:
            l2_base, l2_mid = vb, 0.5 * (vp + vd)
        else:
            tets, period = bey_subdivide(tets, period)

    # 5. Bidirectional 2-loop (x_eq, a_UV) fixed point (sensitivity surrogate around Bey L=2 midpoint)
    i_eff_gold = 0.195530192294
    delta_i2_gold = i_eff_gold - i1_inf
    c2_sum_ps = 15.0 / 8.0 + 3.0 / 4.0 + 3.0 / 4.0
    c_pleb_l2 = (l2_mid - l2_base) / (ma_gold**2)

    def x_of_auv(av: float) -> float:
        g0_sq = 4.0 * math.pi / av
        i_eff = i1_inf + (1.0 + (c2_sum_ps * g0_sq) / (16.0 * math.pi**2)) * delta_i2_gold
        return solve_coupled_pitch_2l(i_eff)

    def a_of_x(xv: float) -> float:
        ma = (xv * xv) / (3.0 * (math.pi**2) * _CPORT_FSI)
        return a0_horn * (l2_base + c_pleb_l2 * ma * ma)

    xc, ac = 1.41, a0_horn
    for it in range(5):
        xn = x_of_auv(ac)
        an = a_of_x(xn)
        print(f"  [2L FP iter {it}] x={xn:.15f}, a_UV={an:.12f}, dx={abs(xn-xc):.2e}, da={abs(an-ac):.2e}")
        xc, ac = xn, an
    print(f"Elapsed: {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
