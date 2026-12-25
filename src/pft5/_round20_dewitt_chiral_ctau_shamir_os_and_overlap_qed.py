#!/usr/bin/env python
r"""Round 20 Track 20B Production Solver (`L4.4.9_OPEN_BOOST_CPS`, `L5.3.1_OPEN_CHIRAL_SMG_INTERNAL_FIBER`)
=============================================================================================================
Streamlined, zero-exploratory-import production module distilling the verified Round 20 Track 20B
zero-proxy gauge-fixed spin-1/spin-2/KR `c_tau = 1` stabilization, 108x chiral unification
breakthrough, 4D Neuberger Overlap vs. 5D Shamir Domain-Wall Osterwalder-Schrader audit,
exact Kikukawa-Yamada 1-loop Overlap QED speed lock, and 51.5-e-fold (22.4-decade) Planck-to-IR Lorentz RG.

Public entrypoints:
  1. `section1_zero_proxy_dewitt_and_chiral_ctau_unification() -> Dict[str, Any]`
  2. `section2_overlap_shamir_os_and_1loop_qed_rg() -> Dict[str, Any]`
  3. `run_round20_chiral_ctau_bundle() -> Dict[str, Any]`

Imports ONLY standard library, `numpy`, `scipy`, `sympy`, and `from . import operator_bank`.
"""

from __future__ import annotations

from collections import deque
import math
import os
import time
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import sympy as sp

from . import operator_bank


# =============================================================================
# 0. SHARED ALGEBRAIC, SYMMETRY, AND CONVERGENCE HELPERS
# =============================================================================


def _euclidean_gammas() -> Tuple[np.ndarray, np.ndarray]:
    """Return `(gam[0..3], gamma_5)` in 4D Euclidean chiral representation:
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


def _stencil_5pt_d1_d2(vals: Sequence[float], h: float) -> Tuple[float, float]:
    """4th-order 5-point central finite difference for `f'(1)` and `f''(1)` at `1 + {-2,-1,0,1,2}*h`."""
    fm2, fm1, f0, fp1, fp2 = [float(x) for x in vals]
    df = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * h)
    d2f = (-fp2 + 16.0 * fp1 - 30.0 * f0 + 16.0 * fm1 - fm2) / (12.0 * h * h)
    return df, d2f


def _richardson_order(v1: float, v2: float, v3: float, h1: float, h2: float, h3: float) -> float:
    """Estimate observed convergence order `p` from 3 grids with spacing `h1 > h2 > h3`."""
    e12 = abs(v2 - v1)
    e23 = abs(v3 - v2)
    if e12 < 1e-15 or e23 < 1e-15:
        return float("nan")
    target = e12 / e23
    lo, hi = 0.05, 14.0
    f_lo = ((h1**lo - h2**lo) / (h2**lo - h3**lo)) - target
    f_hi = ((h1**hi - h2**hi) / (h2**hi - h3**hi)) - target
    if f_lo * f_hi > 0.0:
        return math.log(target) / math.log((h1 - h2) / (h2 - h3))
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        fm = ((h1**mid - h2**mid) / (h2**mid - h3**mid)) - target
        if fm * f_lo <= 0.0:
            hi, f_hi = mid, fm
        else:
            lo, f_lo = mid, fm
    return 0.5 * (lo + hi)


def _primitive_basis_2d4star() -> Tuple[np.ndarray, np.ndarray]:
    """Return primitive basis `B` and reciprocal `B^* = 2 pi (B^{-1})^T` for `2 D_4^*`."""
    b_mat = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 2.0, 0.0, 0.0],
            [1.0, 0.0, 2.0, 0.0],
            [1.0, 0.0, 0.0, 2.0],
        ],
        dtype=float,
    )
    b_star = 2.0 * math.pi * np.linalg.inv(b_mat).T
    return b_mat, b_star


def _build_b4_384_spinor_reps() -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Construct all 384 exact 4x4 orthogonal matrices `R_g in B_4` and Euclidean spinor
    lifts `U(g)` satisfying `U(g) (k . gamma) U(g)^dag = (R_g k) . gamma`.
    """
    gam, g5 = _euclidean_gammas()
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
                un = ug @ uc
                seen[kn] = (rn, un)
                q.append((rn, un))
    r_list = [v[0] for v in seen.values()]
    u_list = [v[1] for v in seen.values()]
    assert len(r_list) == 384
    return r_list, u_list


# =============================================================================
# SECTION 1: ZERO-PROXY DEWITT SPIN-2, SPIN-1/KR, PRISM NO-GO & CHIRAL UNIFICATION
# =============================================================================


def _kuhn_b4_cm_batch(k4: np.ndarray, c_tau: float) -> np.ndarray:
    """Vectorized 4x4 Kuhn `B_4` metric-gradient matrix `C_{mn}(k; c_tau)` under exact `L0.4.0`
    volume-preserving shear `w_0 = c_tau^{+3/4}, w_i = c_tau^{-1/4}` (`det(e) === 1`).
    """
    w = np.array([c_tau**0.75, c_tau ** (-0.25), c_tau ** (-0.25), c_tau ** (-0.25)], dtype=float)
    n_pts = k4.shape[0]
    cm = np.empty((n_pts, 4, 4), dtype=float)
    sin_h = np.sin(0.5 * k4)
    sin_k = np.sin(k4)
    op_cos = 1.0 + np.cos(k4)
    for m in range(4):
        cm[:, m, m] = (w[m] ** 2) * 4.0 * (sin_h[:, m] ** 2)
        for n in range(m + 1, 4):
            a, b = [c for c in range(4) if c not in (m, n)]
            val = (w[m] * w[n] / 6.0) * sin_k[:, m] * sin_k[:, n] * (2.0 + op_cos[:, a] * op_cos[:, b])
            cm[:, m, n] = val
            cm[:, n, m] = val
    return cm


def _build_spin2_projector_and_dedonder() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(m_mn, m_lor, p_sym, d_mn, m10, d10)` from `operator_bank._kuhn4d_tensors()`."""
    m_mn, m_lor = operator_bank._kuhn4d_tensors()
    q_full, _ = np.linalg.qr(m_lor, mode="complete")
    p_sym = q_full[:, 6:]
    assert np.linalg.norm(m_lor.T @ p_sym) < 1e-14
    g_m = np.zeros((4, 4, 16), dtype=float)
    for m in range(4):
        for nu in range(4):
            g_m[m, nu, 4 * m + nu] += 0.5
            g_m[m, nu, 4 * nu + m] += 0.5
            if m == nu:
                for a in range(4):
                    g_m[m, nu, 4 * a + a] -= 0.5
    assert np.linalg.norm(np.einsum("mni,ik->mnk", g_m, m_lor)) < 1e-14
    d_mn = np.einsum("mri,nrj->mnij", g_m, g_m)
    m10 = np.einsum("ai,mnab,bj->mnij", p_sym, m_mn, p_sym)
    d10 = np.einsum("ai,mnab,bj->mnij", p_sym, d_mn, p_sym)
    return m_mn, m_lor, p_sym, d_mn, m10, d10


def _z4_spin1_kr_and_fermions_grid(L: int, h: float = 3e-3) -> Dict[str, Any]:
    """Compute exact `L0.4.0` volume-preserving shear free-energy derivatives on `Z^4 (L^4)` for:
    0-form scalar, 4x4 spin-1 Maxwell + 2 FP ghosts (`xi=1.0, 0.25`), 6x6 2-form Kalb-Ramond + BV ghosts,
    Wilson Dirac (`W_cov`, `W_os`), and 4D Neuberger Overlap Dirac (`m_0 = 0.0` and `0.05`).
    """
    u1d = np.arange(L, dtype=float) / L
    u0, u1, u2, u3 = np.meshgrid(u1d, u1d, u1d, u1d, indexing="ij")
    k_all = 2.0 * math.pi * np.stack([u0.ravel(), u1.ravel(), u2.ravel(), u3.ravel()], axis=-1)
    nz = np.sum(k_all**2, axis=-1) > 1e-12
    k_nz = k_all[nz]
    n_tot = float(L**4)

    omc_nz = 1.0 - np.cos(k_nz)
    omc_all = 1.0 - np.cos(k_all)
    sin_all = np.sin(k_all)
    sin_nz = np.sin(k_nz)
    em1_nz = np.exp(1j * k_nz) - 1.0

    c_pts = [1.0 + j * h for j in (-2, -1, 0, 1, 2)]
    i4 = np.eye(4, dtype=complex)[None, :, :]
    pairs6 = [(m, n) for m in range(4) for n in range(m + 1, 4)]
    pair_idx = {p: i for i, p in enumerate(pairs6)}
    n_nz = k_nz.shape[0]

    def _eval_at_ct(ct: float) -> Dict[str, float]:
        w = np.array([ct**0.75, ct ** (-0.25), ct ** (-0.25), ct ** (-0.25)], dtype=float)
        w2 = w**2
        k_hat = em1_nz * w[None, :]
        d0_nz = np.sum(np.abs(k_hat) ** 2, axis=-1)

        f_scal = 0.5 * float(np.sum(np.log(d0_nz))) / n_tot

        # Exact 4x4 spin-1 Maxwell + 2 real FP ghosts
        kk = k_hat[:, :, None] * np.conj(k_hat[:, None, :])
        f_vec: Dict[float, float] = {}
        for xi in (1.0, 0.25):
            d1_mat = d0_nz[:, None, None] * i4 - (1.0 - 1.0 / xi) * kk
            _, ld1 = np.linalg.slogdet(d1_mat)
            f_vec[xi] = float(np.sum(0.5 * ld1 - np.log(d0_nz))) / n_tot

        # Exact 6x6 2-form Kalb-Ramond Hodge Laplacian + BV ghosts
        d1_op = np.zeros((n_nz, 6, 4), dtype=complex)
        for pi, (m, n) in enumerate(pairs6):
            d1_op[:, pi, n] = k_hat[:, m]
            d1_op[:, pi, m] = -k_hat[:, n]
        d2_op = np.zeros((n_nz, 4, 6), dtype=complex)
        for a in range(4):
            i_r, j_r, l_r = [c for c in range(4) if c != a]
            d2_op[:, a, pair_idx[(j_r, l_r)]] = k_hat[:, i_r]
            d2_op[:, a, pair_idx[(i_r, l_r)]] = -k_hat[:, j_r]
            d2_op[:, a, pair_idx[(i_r, j_r)]] = k_hat[:, l_r]
        lap2 = np.matmul(d1_op, np.swapaxes(d1_op.conj(), -1, -2)) + np.matmul(
            np.swapaxes(d2_op.conj(), -1, -2), d2_op
        )
        _, ld2 = np.linalg.slogdet(lap2)
        f_kr = float(np.sum(0.5 * ld2 - 2.5 * np.log(d0_nz))) / n_tot

        # Wilson Dirac (m_0 = 0.05) and 4D Neuberger Overlap Dirac (M_0 = 1.0, m_0 = 0.0 and 0.05)
        m0 = 0.05
        M0 = 1.0
        s2_all = np.sum((sin_all * w[None, :]) ** 2, axis=-1)
        w_cov_all = omc_all @ w2
        w_os_all = omc_all @ w
        f_wcov = -2.0 * float(np.mean(np.log((m0 + w_cov_all) ** 2 + s2_all)))
        f_wos = -2.0 * float(np.mean(np.log((m0 + w_os_all) ** 2 + s2_all)))

        s2_nz = np.sum((sin_nz * w[None, :]) ** 2, axis=-1)
        w_cov_nz = omc_nz @ w2
        r_cov0 = np.sqrt((w_cov_nz - M0) ** 2 + s2_nz)
        a_cov0 = M0 * (1.0 + (w_cov_nz - M0) / r_cov0)
        b2_cov0 = ((M0 / r_cov0) ** 2) * s2_nz
        f_ov_cov_m0 = -2.0 * float(np.sum(np.log(a_cov0**2 + b2_cov0))) / n_tot

        r_cov = np.sqrt((w_cov_all - M0) ** 2 + s2_all)
        fac = (1.0 - m0 / (2.0 * M0)) * M0
        a_cov = fac * (1.0 + (w_cov_all - M0) / r_cov) + m0
        b2_cov = ((fac / r_cov) ** 2) * s2_all
        f_ov_cov = -2.0 * float(np.mean(np.log(a_cov**2 + b2_cov)))

        r_os = np.sqrt((w_os_all - M0) ** 2 + s2_all)
        a_os = fac * (1.0 + (w_os_all - M0) / r_os) + m0
        b2_os = ((fac / r_os) ** 2) * s2_all
        f_ov_os = -2.0 * float(np.mean(np.log(a_os**2 + b2_os)))

        return {
            "scal": f_scal,
            "vec_xi1": f_vec[1.0],
            "vec_xi025": f_vec[0.25],
            "kr_2form": f_kr,
            "w_cov": f_wcov,
            "w_os": f_wos,
            "ov_cov_m0": f_ov_cov_m0,
            "ov_cov": f_ov_cov,
            "ov_os": f_ov_os,
        }

    st_vals = [_eval_at_ct(ct) for ct in c_pts]
    xi_const = -0.5 * math.log(0.25) * ((n_tot - 1.0) / n_tot)
    f_xi_err = max(abs((v["vec_xi025"] - v["vec_xi1"]) - xi_const) for v in st_vals)
    out: Dict[str, Any] = {"L": L, "f_xi_err": f_xi_err}
    for key in st_vals[0]:
        df, d2f = _stencil_5pt_d1_d2([v[key] for v in st_vals], h)
        out[key] = {"df": df, "d2f": d2f}
    return out


def _kuhn_spin2_grid(L: int, m10: np.ndarray, d10: np.ndarray, h: float = 3e-3) -> Dict[str, Any]:
    """Compute exact 4D Kuhn `B_4` simplicial Cartan-Regge spin-2 graviton + GHP + 8 diffeo FP ghosts
    on `L^4` at `xi_g in {1.0, 0.5, 2.0}`, using exact `S_3 x Z_2^4` spectral orbit reduction.
    """
    orbits: Dict[Tuple[int, int, int, int], List[Any]] = {}
    for n0 in range(L):
        r0 = min(n0, L - n0)
        for n1 in range(L):
            r1 = min(n1, L - n1)
            for n2 in range(L):
                r2 = min(n2, L - n2)
                for n3 in range(L):
                    if n0 == 0 and n1 == 0 and n2 == 0 and n3 == 0:
                        continue
                    r3 = min(n3, L - n3)
                    s1, s2, s3 = sorted((r1, r2, r3))
                    key = (r0, s1, s2, s3)
                    if key in orbits:
                        orbits[key][1] += 1
                    else:
                        orbits[key] = [(n0, n1, n2, n3), 1]

    k_nz = (2.0 * math.pi / L) * np.array([v[0] for v in orbits.values()], dtype=float)
    mult = np.array([v[1] for v in orbits.values()], dtype=float)
    n_nz = int(round(float(np.sum(mult))))
    assert n_nz == L**4 - 1
    n_tot = float(L**4)

    c_pts = [1.0 + j * h for j in (-2, -1, 0, 1, 2)]
    results_xi: Dict[float, List[float]] = {1.0: [], 0.5: [], 2.0: []}
    n_ghp_unique = 0
    max_dewitt_err = 0.0

    for idx_ct, ct in enumerate(c_pts):
        cm = _kuhn_b4_cm_batch(k_nz, ct)
        tr_c = cm[:, 0, 0] + cm[:, 1, 1] + cm[:, 2, 2] + cm[:, 3, 3]
        for xi_g in (1.0, 0.5, 2.0):
            alpha = 1.0 / xi_g
            h10 = np.einsum("pmn,mnij->pij", cm, m10 + alpha * d10)
            h10 = 0.5 * (h10 + np.swapaxes(h10, -1, -2))
            ev = np.linalg.eigvalsh(h10)
            if idx_ct == 2 and xi_g == 1.0:
                n_ghp_unique = int(round(float(np.sum(mult[(ev[:, 0] < -1e-12) & (ev[:, 1] > 1e-12)]))))
                target_ev = np.outer(0.5 * tr_c, np.array([-1.0] + [1.0] * 9))
                max_dewitt_err = float(np.max(np.abs(ev - target_ev)))
            f_g = float(np.sum(mult * (0.5 * np.sum(np.log(np.abs(ev)), axis=-1) - 4.0 * np.log(tr_c)))) / n_tot
            results_xi[xi_g].append(f_g)

    out: Dict[str, Any] = {
        "L": L,
        "n_nz": n_nz,
        "n_orbits": int(k_nz.shape[0]),
        "n_ghp_unique": n_ghp_unique,
        "max_dewitt_err": max_dewitt_err,
    }
    for xi_g in (1.0, 0.5, 2.0):
        df, d2f = _stencil_5pt_d1_d2(results_xi[xi_g], h)
        out[f"xi_{xi_g}"] = {"df": df, "d2f": d2f}
    return out


def _tvor4d_prism_gauge_and_spin2_grid(
    L: int,
    m_mn: np.ndarray,
    m10: np.ndarray,
    d10: np.ndarray,
    h: float = 5e-3,
) -> Dict[str, Any]:
    """Compute exact 4D `T_Vor x Z_T` prism determinants under `L0.4.0` volume-preserving shear
    on `L^4` for 0-form, 1-form + FP ghosts, 2-form KR + BV ghosts, and 48-simplex Cartan-Regge
    spin-2 graviton + GHP - 8 ghosts, cross-checked against `operator_bank.tvor4d_grade_laplacians`
    and `operator_bank.tvor4d_h16_prism_ecr`.
    """
    dec = operator_bank._lazy_dec_bundle()
    is_sq = np.isclose(dec.star1, 0.5)
    s0_v, s1_sq, s1_hex, s2_v, s3_v = operator_bank.tvor_single_lightcone_stars(2.0)
    s0_3 = np.full(2, s0_v)
    s1_3 = np.where(is_sq, s1_sq, s1_hex)
    s2_3 = np.full(24, s2_v)
    s3_3 = np.full(12, s3_v)

    u1d = np.arange(L, dtype=float) / L
    k3_list = [
        (0.5 * math.pi * u1d[i1], 0.5 * math.pi * u1d[i2], 0.5 * math.pi * u1d[i3])
        for i1 in range(L)
        for i2 in range(L)
        for i3 in range(L)
    ]
    n3 = len(k3_list)
    d0s_arr = np.empty((n3, 14, 2), dtype=complex)
    d1s_arr = np.empty((n3, 24, 14), dtype=complex)
    d2s_arr = np.empty((n3, 12, 24), dtype=complex)
    for idx, k3 in enumerate(k3_list):
        d0s, d1s, d2s = dec.build_mats(np.array(k3, dtype=float))
        d0s_arr[idx] = d0s
        d1s_arr[idx] = d1s
        d2s_arr[idx] = d2s

    k0_arr = 2.0 * math.pi * u1d
    dt_k0_arr = np.exp(1j * k0_arr) - 1.0
    test_k4 = (k0_arr[1], *k3_list[1])
    l0_ref, l1_ref, l2_ref, _, _ = operator_bank.tvor4d_grade_laplacians(
        test_k4, r1=2.0, c_tau=1.05, single_lc=True
    )

    c_pts = [1.0 + j * h for j in (-2, -1, 0, 1, 2)]
    i2 = np.eye(2, dtype=complex)
    i14 = np.eye(14, dtype=complex)
    i24 = np.eye(24, dtype=complex)
    n_tot = float(L**4)

    f0_pts, f1_xi1_pts, f1_xi025_pts, f2_pts = [], [], [], []
    for ct in c_pts:
        scale_vol = ct ** (-0.5)
        inv_ct = 1.0 / ct
        st0 = s0_3 * inv_ct
        st1 = np.concatenate([s1_3 * inv_ct, s0_3 * ct])
        st2 = np.concatenate([s2_3 * inv_ct, s1_3 * ct])
        st3 = np.concatenate([s3_3 * inv_ct, s2_3 * ct])

        sq_st0_inv = 1.0 / np.sqrt(st0)
        sq_st1 = np.sqrt(st1)
        sq_st1_inv = 1.0 / sq_st1
        sq_st2 = np.sqrt(st2)
        sq_st2_inv = 1.0 / sq_st2
        sq_st3 = np.sqrt(st3)

        acc0 = acc1_1 = acc1_025 = acc2 = 0.0
        for i0 in range(L):
            dt0 = dt_k0_arr[i0]
            idx_start = 1 if i0 == 0 else 0
            m_n = n3 - idx_start
            d0s_sl = d0s_arr[idx_start:]
            d1s_sl = d1s_arr[idx_start:]
            d2s_sl = d2s_arr[idx_start:]

            d0_4 = np.empty((m_n, 16, 2), dtype=complex)
            d0_4[:, :14, :] = d0s_sl
            d0_4[:, 14:, :] = dt0 * i2[None, :, :]

            d1_4 = np.zeros((m_n, 38, 16), dtype=complex)
            d1_4[:, :24, :14] = d1s_sl
            d1_4[:, 24:, :14] = -dt0 * i14[None, :, :]
            d1_4[:, 24:, 14:] = d0s_sl

            d2_4 = np.zeros((m_n, 36, 38), dtype=complex)
            d2_4[:, :12, :24] = d2s_sl
            d2_4[:, 12:, :24] = dt0 * i24[None, :, :]
            d2_4[:, 12:, 24:] = d1s_sl

            b0 = (sq_st1[None, :, None] * d0_4) * sq_st0_inv[None, None, :]
            b1 = (sq_st2[None, :, None] * d1_4) * sq_st1_inv[None, None, :]
            b2 = (sq_st3[None, :, None] * d2_4) * sq_st2_inv[None, None, :]

            b0_h = np.swapaxes(b0.conj(), -1, -2)
            b1_h = np.swapaxes(b1.conj(), -1, -2)
            b2_h = np.swapaxes(b2.conj(), -1, -2)

            l0 = scale_vol * np.matmul(b0_h, b0)
            b0b0h = np.matmul(b0, b0_h)
            b1hb1 = np.matmul(b1_h, b1)
            l1_xi1 = scale_vol * (b1hb1 + b0b0h)
            l1_xi025 = scale_vol * (b1hb1 + 4.0 * b0b0h)
            l2 = scale_vol * (np.matmul(b1, b1_h) + np.matmul(b2_h, b2))

            _, ld0 = np.linalg.slogdet(l0)
            _, ld1_1 = np.linalg.slogdet(l1_xi1)
            _, ld1_025 = np.linalg.slogdet(l1_xi025)
            _, ld2 = np.linalg.slogdet(l2)

            acc0 += float(np.sum(0.5 * ld0))
            acc1_1 += float(np.sum(0.5 * ld1_1 - ld0))
            acc1_025 += float(np.sum(0.5 * ld1_025 - ld0))
            acc2 += float(np.sum(0.5 * ld2 - ld1_1 + 1.5 * ld0))

        f0_pts.append(acc0 / n_tot)
        f1_xi1_pts.append(acc1_1 / n_tot)
        f1_xi025_pts.append(acc1_025 / n_tot)
        f2_pts.append(acc2 / n_tot)

    # Cross-check against operator_bank.tvor4d_grade_laplacians at c_tau = 1.05
    dt_t = dt_k0_arr[1]
    d0s_t, d1s_t, d2s_t = d0s_arr[1], d1s_arr[1], d2s_arr[1]
    st0_t, st1_t, st2_t, st3_t, _ = operator_bank.tvor4d_hodge_stars(r1=2.0, c_tau=1.05, single_lc=True)
    d0_4t = np.vstack([d0s_t, dt_t * i2])
    d1_4t = np.block([[d1s_t, np.zeros((24, 2), complex)], [-dt_t * i14, d0s_t]])
    d2_4t = np.block([[d2s_t, np.zeros((12, 14), complex)], [dt_t * i24, d1s_t]])
    b0_t = np.diag(np.sqrt(st1_t)) @ d0_4t @ np.diag(1.0 / np.sqrt(st0_t))
    b1_t = np.diag(np.sqrt(st2_t)) @ d1_4t @ np.diag(1.0 / np.sqrt(st1_t))
    b2_t = np.diag(np.sqrt(st3_t)) @ d2_4t @ np.diag(1.0 / np.sqrt(st2_t))
    max_dec_bank_err = max(
        float(np.linalg.norm(b0_t.conj().T @ b0_t - l0_ref)),
        float(np.linalg.norm(b0_t @ b0_t.conj().T + b1_t.conj().T @ b1_t - l1_ref)),
        float(np.linalg.norm(b1_t @ b1_t.conj().T + b2_t.conj().T @ b2_t - l2_ref)),
    )
    assert max_dec_bank_err < 1e-13

    # 48-simplex T_Vor x Z_T Cartan-Regge Spin-2 (cross-checked against tvor4d_h16_prism_ecr)
    simplices, tot_v = operator_bank._tvor4d_48simplex_geom_cache(1.0)
    k4_list = [
        (k0_arr[i0], k3[0], k3[1], k3[2])
        for i0 in range(L)
        for idx3, k3 in enumerate(k3_list)
        if not (i0 == 0 and idx3 == 0)
    ]
    k4_nz = np.array(k4_list, dtype=float)
    cm_base = np.zeros((k4_nz.shape[0], 4, 4), dtype=float)
    for verts5, inv_e_t, vol4 in simplices:
        ph = np.exp(1j * (k4_nz @ verts5.T))
        dph = ph[:, 1:] - ph[:, 0:1]
        grad = dph @ inv_e_t.T
        cm_base += (vol4 / tot_v) * np.real(grad[:, :, None].conj() * grad[:, None, :])
    cm_base = 0.5 * (cm_base + np.swapaxes(cm_base, -1, -2))

    h16_ref = operator_bank.tvor4d_h16_prism_ecr(test_k4, c_tau=1.0)
    idx_test = L**3 - 1 + 1
    h16_vec = np.einsum("mn,mnij->ij", cm_base[idx_test], m_mn)
    prism_bank_err = float(np.linalg.norm(h16_vec - h16_ref))
    assert prism_bank_err < 1e-13

    f_grav_xi1, f_grav_xi05 = [], []
    n_ghp_prism = 0
    for idx_ct, ct in enumerate(c_pts):
        w = np.array([ct**0.75, ct ** (-0.25), ct ** (-0.25), ct ** (-0.25)], dtype=float)
        cm = cm_base * (w[None, :, None] * w[None, None, :])
        tr_c = cm[:, 0, 0] + cm[:, 1, 1] + cm[:, 2, 2] + cm[:, 3, 3]
        for xi_g, store in ((1.0, f_grav_xi1), (0.5, f_grav_xi05)):
            h10 = np.einsum("pmn,mnij->pij", cm, m10 + (1.0 / xi_g) * d10)
            h10 = 0.5 * (h10 + np.swapaxes(h10, -1, -2))
            ev = np.linalg.eigvalsh(h10)
            if idx_ct == 2 and xi_g == 1.0:
                n_ghp_prism = int(np.sum((ev[:, 0] < -1e-12) & (ev[:, 1] > 1e-12)))
            store.append(
                float(np.sum(0.5 * np.sum(np.log(np.abs(ev)), axis=-1) - 4.0 * np.log(tr_c))) / n_tot
            )

    res: Dict[str, Any] = {
        "L": L,
        "max_dec_bank_err": max_dec_bank_err,
        "prism_bank_err": prism_bank_err,
        "n_ghp_prism": n_ghp_prism,
        "n_nz": int(k4_nz.shape[0]),
    }
    for key, arr in [
        ("form0", f0_pts),
        ("form1_xi1", f1_xi1_pts),
        ("form1_xi025", f1_xi025_pts),
        ("form2_kr_bv", f2_pts),
        ("grav_xi1", f_grav_xi1),
        ("grav_xi05", f_grav_xi05),
    ]:
        df, d2f = _stencil_5pt_d1_d2(arr, h)
        res[key] = {"df": df, "d2f": d2f}
    return res


def _shamir_dw_pv_curv_grid(
    L: int,
    Ls: int = 8,
    M0: float = 1.0,
    mf: float = 0.05,
    h: float = 4e-3,
) -> Dict[str, Any]:
    """Compute exact 5D Shamir Domain-Wall PV-subtracted (and un-subtracted bulk diagnostic)
    `c_tau = 1` shear curvature on `Z^4 x {1..L_s}` under `L0.4.0` volume-preserving shear,
    exploiting exact `S_3 x Z_2^4` determinant invariance of `det(D_5D(k))`.
    """
    gam, g5 = _euclidean_gammas()
    i4 = np.eye(4, dtype=complex)
    p_l = 0.5 * (i4 - g5)
    p_r = 0.5 * (i4 + g5)

    # Exact S_3 x Z_2^4 orbit reduction on L^4 (multiplicity sums strictly to L^4)
    orbits: Dict[Tuple[int, int, int, int], List[Any]] = {}
    for n0 in range(L):
        r0 = min(n0, L - n0)
        for n1 in range(L):
            r1 = min(n1, L - n1)
            for n2 in range(L):
                r2 = min(n2, L - n2)
                for n3 in range(L):
                    r3 = min(n3, L - n3)
                    s1, s2, s3 = sorted((r1, r2, r3))
                    key = (r0, s1, s2, s3)
                    if key in orbits:
                        orbits[key][1] += 1
                    else:
                        orbits[key] = [(n0, n1, n2, n3), 1]

    k_rep = (2.0 * math.pi / L) * np.array([v[0] for v in orbits.values()], dtype=float)
    mult = np.array([v[1] for v in orbits.values()], dtype=float)
    n_tot = float(L**4)
    assert int(round(float(np.sum(mult)))) == L**4

    omc = 1.0 - np.cos(k_rep)
    sin_k = np.sin(k_rep)
    n_orb = k_rep.shape[0]

    off_mat = np.zeros((4 * Ls, 4 * Ls), dtype=complex)
    for s in range(Ls - 1):
        off_mat[4 * s : 4 * (s + 1), 4 * (s + 1) : 4 * (s + 2)] = -p_l
        off_mat[4 * (s + 1) : 4 * (s + 2), 4 * s : 4 * (s + 1)] = -p_r
    bdy_mat = np.zeros((4 * Ls, 4 * Ls), dtype=complex)
    bdy_mat[4 * (Ls - 1) : 4 * Ls, 0:4] = p_l
    bdy_mat[0:4, 4 * (Ls - 1) : 4 * Ls] = p_r

    c_pts = [1.0 + j * h for j in (-2, -1, 0, 1, 2)]
    out: Dict[str, Any] = {"L": L, "Ls": Ls, "M0": M0, "mf": mf, "n_orbits": n_orb}
    for w_mode in ("cov", "os"):
        f_pv, f_raw = [], []
        for ct in c_pts:
            w = np.array([ct**0.75, ct ** (-0.25), ct ** (-0.25), ct ** (-0.25)], dtype=float)
            s_all = sin_k * w[None, :]
            w_all = (omc @ (w**2)) if w_mode == "cov" else (omc @ w)
            d4 = (w_all - M0 + 1.0)[:, None, None] * i4[None] + 1j * np.einsum(
                "pm,mij->pij", s_all, gam
            )
            mat_base = np.zeros((n_orb, 4 * Ls, 4 * Ls), dtype=complex)
            for s in range(Ls):
                mat_base[:, 4 * s : 4 * (s + 1), 4 * s : 4 * (s + 1)] = d4
            mat_base += off_mat[None, :, :]
            _, ld_f = np.linalg.slogdet(mat_base + mf * bdy_mat[None, :, :])
            _, ld_pv = np.linalg.slogdet(mat_base + 1.0 * bdy_mat[None, :, :])
            f_pv.append(float(np.sum(mult * (-(ld_f - ld_pv)))) / n_tot)
            f_raw.append(float(np.sum(mult * (-ld_f))) / n_tot)
        df_pv, d2_pv = _stencil_5pt_d1_d2(f_pv, h)
        df_raw, d2_raw = _stencil_5pt_d1_d2(f_raw, h)
        out[f"pv_{w_mode}"] = {"df": df_pv, "d2f": d2_pv}
        out[f"raw_{w_mode}"] = {"df": df_raw, "d2f": d2_raw}
    return out


def section1_zero_proxy_dewitt_and_chiral_ctau_unification() -> Dict[str, Any]:
    """Section 1: Zero-proxy DeWitt spin-2 factorization, gauge-fixed spin-1/KR/spin-2
    `c_tau = 1` shear curvatures (3-grid refinement), `T_Vor x Z_T` prism non-stationarity
    no-go `NG-IV.56`, and 108x chiral unification breakthrough (Wilson vs Overlap vs 5D Shamir DW-PV).
    """
    t0 = time.perf_counter()
    m_mn, _, _, _, m10, d10 = _build_spin2_projector_and_dedonder()

    # 1.1 Direct cross-check against operator_bank.kuhn4d_dewitt_dd_10 (< 1e-14)
    rng = np.random.default_rng(2026201)
    max_dewitt_bank_err = 0.0
    for xi_g in (1.0, 0.5, 2.0):
        for ct in (1.0, 1.07):
            k_samp = rng.uniform(-math.pi, math.pi, size=(4, 4))
            cm_s = _kuhn_b4_cm_batch(k_samp, ct)
            h10_vec = np.einsum("pmn,mnij->pij", cm_s, m10 + (1.0 / xi_g) * d10)
            h10_vec = 0.5 * (h10_vec + np.swapaxes(h10_vec, -1, -2))
            for idx in range(4):
                h10_ref = operator_bank.kuhn4d_dewitt_dd_10(k_samp[idx], xi_g=xi_g, c_tau=ct)
                max_dewitt_bank_err = max(max_dewitt_bank_err, float(np.linalg.norm(h10_vec[idx] - h10_ref)))
    assert max_dewitt_bank_err < 1e-14

    # 1.2 3-grid Z^4 (L = 6, 8, 10) zero-proxy Spin-1, KR 2-form, Wilson, Overlap
    z4_grids = {L: _z4_spin1_kr_and_fermions_grid(L) for L in (6, 8, 10)}
    for L in (6, 8, 10):
        g = z4_grids[L]
        assert abs(g["vec_xi1"]["df"]) < 1e-10
        assert g["f_xi_err"] < 1e-14
        assert abs(g["vec_xi1"]["d2f"] - g["vec_xi025"]["d2f"]) < 1e-9
        assert abs(g["vec_xi1"]["d2f"] - 2.0 * g["scal"]["d2f"]) < 1e-9
        assert abs(g["kr_2form"]["d2f"] - g["scal"]["d2f"]) < 1e-9

    p_scal = _richardson_order(
        z4_grids[6]["scal"]["d2f"],
        z4_grids[8]["scal"]["d2f"],
        z4_grids[10]["scal"]["d2f"],
        1.0 / 6.0,
        1.0 / 8.0,
        1.0 / 10.0,
    )

    # 1.3 3-grid 4D Kuhn B_4 Spin-2 + GHP + 8 diffeo FP ghosts (L = 6, 8, 10)
    kuhn_grids = {L: _kuhn_spin2_grid(L, m10, d10) for L in (6, 8, 10)}
    for L in (6, 8, 10):
        kg = kuhn_grids[L]
        assert kg["n_ghp_unique"] == kg["n_nz"]
        assert kg["max_dewitt_err"] < 1e-13
        assert abs(kg["xi_1.0"]["df"]) < 1e-10
        assert abs(kg["xi_1.0"]["d2f"] - 2.0 * z4_grids[L]["scal"]["d2f"]) < 1e-9

    p_grav_xi05 = _richardson_order(
        kuhn_grids[6]["xi_0.5"]["d2f"],
        kuhn_grids[8]["xi_0.5"]["d2f"],
        kuhn_grids[10]["xi_0.5"]["d2f"],
        1.0 / 6.0,
        1.0 / 8.0,
        1.0 / 10.0,
    )

    # 1.4 3D+1D T_Vor x Z_T prism (L = 2, 4) non-stationarity no-go NG-IV.56
    tvor_grids = {L: _tvor4d_prism_gauge_and_spin2_grid(L, m_mn, m10, d10) for L in (2, 4)}
    for L in (2, 4):
        tg = tvor_grids[L]
        assert tg["max_dec_bank_err"] < 1e-13
        assert tg["prism_bank_err"] < 1e-13
        assert tg["n_ghp_prism"] == tg["n_nz"]
        assert abs(tg["form1_xi1"]["d2f"] - tg["form1_xi025"]["d2f"]) < 1e-9
    tg4 = tvor_grids[4]
    prism_min_abs_df = min(
        abs(tg4["form0"]["df"]),
        abs(tg4["form1_xi1"]["df"]),
        abs(tg4["form2_kr_bv"]["df"]),
        abs(tg4["grav_xi1"]["df"]),
        abs(tg4["grav_xi05"]["df"]),
    )
    assert prism_min_abs_df > 0.5

    # 1.5 3-grid 5D Shamir DW-PV (Ls = 8, L = 4, 6, 8) + 108x Chiral Unification Breakthrough
    dw_grids = {L: _shamir_dw_pv_curv_grid(L, Ls=8, M0=1.0, mf=0.05, h=3e-3) for L in (4, 6, 8)}
    for L in (4, 6, 8):
        assert abs(dw_grids[L]["pv_cov"]["df"]) < 1e-9
        assert abs(dw_grids[L]["pv_os"]["df"]) < 1e-9

    g10 = z4_grids[10]
    k10 = kuhn_grids[10]
    dw8 = dw_grids[8]

    d2_scal = g10["scal"]["d2f"]
    d2_vec_xi1 = g10["vec_xi1"]["d2f"]
    d2_kr = g10["kr_2form"]["d2f"]
    d2_grav_xi1 = k10["xi_1.0"]["d2f"]
    d2_grav_xi05 = k10["xi_0.5"]["d2f"]
    d2_grav_xi20 = k10["xi_2.0"]["d2f"]

    d2_wilson_cov = g10["w_cov"]["d2f"]
    d2_wilson_os = g10["w_os"]["d2f"]
    d2_overlap_m0 = g10["ov_cov_m0"]["d2f"]
    d2_overlap_m005 = g10["ov_cov"]["d2f"]
    d2_shamir_pv_cov = dw8["pv_cov"]["d2f"]
    d2_shamir_pv_os = dw8["pv_os"]["d2f"]

    chiral_reduction_ratio = abs(d2_wilson_cov / d2_overlap_m0)
    assert chiral_reduction_ratio > 100.0
    assert d2_shamir_pv_cov > 0.0

    # Full Zero-Proxy Assemblies:
    # SM+Grav (30 phys bos DOFs): 12 spin-1 (24) + 4 Higgs (4) + 1 spin-2 (2)
    # PS+Grav+KR (69 phys bos DOFs): 21 spin-1 (42) + 24 Higgs (24) + 1 spin-2 (2) + 1 KR (1)
    bos_sm_grav = 12.0 * d2_vec_xi1 + 4.0 * d2_scal + 1.0 * d2_grav_xi1
    bos_ps_grav_kr = 21.0 * d2_vec_xi1 + 24.0 * d2_scal + 1.0 * d2_grav_xi1 + 1.0 * d2_kr

    sm_grav_wilson_cov = bos_sm_grav + 22.5 * d2_wilson_cov
    sm_grav_overlap_m0 = bos_sm_grav + 22.5 * d2_overlap_m0
    sm_grav_overlap_24d = bos_sm_grav + 24.0 * d2_overlap_m005
    sm_grav_shamir_pv = bos_sm_grav + 24.0 * d2_shamir_pv_cov
    ps_grav_kr_overlap = bos_ps_grav_kr + 24.0 * d2_overlap_m0
    ps_grav_kr_shamir_pv = bos_ps_grav_kr + 24.0 * d2_shamir_pv_cov

    assert sm_grav_wilson_cov < 0.0
    assert sm_grav_overlap_m0 > 8.5
    assert sm_grav_shamir_pv > 9.0
    assert ps_grav_kr_overlap > 20.0
    assert ps_grav_kr_shamir_pv > 20.0

    return {
        "max_dewitt_bank_err": max_dewitt_bank_err,
        "max_dewitt_factorization_err": k10["max_dewitt_err"],
        "ghp_unique_count_L10": k10["n_ghp_unique"],
        "ghp_total_nz_L10": k10["n_nz"],
        "z4_spin1_xi_inv_err_L10": g10["f_xi_err"],
        "z4_spin1_d2f_xi1": d2_vec_xi1,
        "z4_spin1_d2f_xi025": g10["vec_xi025"]["d2f"],
        "z4_spin1_abs_df_L10": abs(g10["vec_xi1"]["df"]),
        "z4_kr_2form_d2f": d2_kr,
        "z4_scalar_d2f": d2_scal,
        "kuhn_spin2_d2f_xi1": d2_grav_xi1,
        "kuhn_spin2_d2f_xi05": d2_grav_xi05,
        "kuhn_spin2_d2f_xi20": d2_grav_xi20,
        "kuhn_spin2_abs_df_L10": abs(k10["xi_1.0"]["df"]),
        "p_obs_scal_L6_8_10": p_scal,
        "p_obs_grav_xi05_L6_8_10": p_grav_xi05,
        "z4_grids": z4_grids,
        "kuhn_grids": kuhn_grids,
        "tvor_prism_max_dec_bank_err": tg4["max_dec_bank_err"],
        "tvor_prism_max_ecr_bank_err": tg4["prism_bank_err"],
        "tvor_prism_df_form0_L4": tg4["form0"]["df"],
        "tvor_prism_df_form1_L4": tg4["form1_xi1"]["df"],
        "tvor_prism_df_form2_L4": tg4["form2_kr_bv"]["df"],
        "tvor_prism_df_grav_xi1_L4": tg4["grav_xi1"]["df"],
        "tvor_prism_df_grav_xi05_L4": tg4["grav_xi05"]["df"],
        "tvor_prism_min_abs_df_L4": prism_min_abs_df,
        "tvor_prism_grids": tvor_grids,
        "d2f_wilson_cov": d2_wilson_cov,
        "d2f_wilson_os": d2_wilson_os,
        "d2f_overlap_m0": d2_overlap_m0,
        "d2f_overlap_m005": d2_overlap_m005,
        "d2f_shamir_pv_cov_Ls8": d2_shamir_pv_cov,
        "d2f_shamir_pv_os_Ls8": d2_shamir_pv_os,
        "chiral_reduction_ratio": chiral_reduction_ratio,
        "shamir_dw_pv_grids": dw_grids,
        "bos_sm_grav_30dof": bos_sm_grav,
        "bos_ps_grav_kr_69dof": bos_ps_grav_kr,
        "sm_grav_wilson_cov": sm_grav_wilson_cov,
        "sm_grav_overlap_m0": sm_grav_overlap_m0,
        "sm_grav_overlap_24d": sm_grav_overlap_24d,
        "sm_grav_shamir_pv": sm_grav_shamir_pv,
        "ps_grav_kr_overlap": ps_grav_kr_overlap,
        "ps_grav_kr_shamir_pv": ps_grav_kr_shamir_pv,
        "elapsed_s": time.perf_counter() - t0,
    }


# =============================================================================
# SECTION 2: 4D OVERLAP / 5D SHAMIR DW OS AUDIT & 1-LOOP OVERLAP QED + RG
# =============================================================================


def _wilson_components(k4: np.ndarray, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(W(k), S_mu(k))` for `Z^4` (`'z4'`) or 24-cell `2 D_4^*` (`'f4'`)."""
    if mode == "z4":
        return np.sum(1.0 - np.cos(k4), axis=-1), np.sin(k4)
    if mode == "f4":
        c = np.cos(k4)
        s = np.sin(k4)
        s_diag = np.stack(
            [
                s[..., 0] * c[..., 1] * c[..., 2] * c[..., 3],
                c[..., 0] * s[..., 1] * c[..., 2] * c[..., 3],
                c[..., 0] * c[..., 1] * s[..., 2] * c[..., 3],
                c[..., 0] * c[..., 1] * c[..., 2] * s[..., 3],
            ],
            axis=-1,
        )
        sv = (1.0 / 6.0) * np.sin(2.0 * k4) + (2.0 / 3.0) * s_diag
        wv = (1.0 / 6.0) * np.sum(1.0 - np.cos(2.0 * k4), axis=-1) + (4.0 / 3.0) * (1.0 - np.prod(c, axis=-1))
        return wv, sv
    raise ValueError(f"Unknown mode: {mode}")


def _overlap_os_gram_audit(
    mode: str,
    M0: float,
    m0: float = 0.2,
    n3: int = 10,
    n_t: int = 6,
    n_quad: int = 256,
) -> Dict[str, Any]:
    """Exact `n3^3` 3D BZ Osterwalder-Schrader temporal reflection-positivity Gram audit
    for 4D Neuberger Overlap, using exact spatial `S_3` permutation orbit reduction.
    """
    gam, _ = _euclidean_gammas()
    basis_mats = np.empty((5, 4, 4), dtype=complex)
    basis_mats[0] = gam[0]
    for mu in range(4):
        basis_mats[mu + 1] = gam[0] @ gam[mu]

    k1d = np.linspace(0.0, math.pi, n3, endpoint=False)
    # Exact S_3 spatial permutation orbits (eigenvalues of H(k_3) are strictly S_3-invariant)
    orbits: Dict[Tuple[int, int, int], int] = {}
    for i1 in range(n3):
        for i2 in range(n3):
            for i3 in range(n3):
                key = tuple(sorted((i1, i2, i3)))
                orbits[key] = orbits.get(key, 0) + 1
    keys_sorted = sorted(orbits.keys())  # (0, 0, 0) is strictly at index 0 (Gamma)
    k3 = np.array([[k1d[a], k1d[b], k1d[c]] for (a, b, c) in keys_sorted], dtype=float)
    mult = np.array([orbits[k] for k in keys_sorted], dtype=int)
    n_orb = k3.shape[0]
    n_pts = int(np.sum(mult))
    assert n_pts == n3**3

    k0 = np.linspace(0.0, 2.0 * math.pi, n_quad, endpoint=False)
    k4 = np.empty((n_orb, n_quad, 4), dtype=float)
    k4[:, :, 0] = k0[None, :]
    k4[:, :, 1:] = k3[:, None, :]

    wv, sv = _wilson_components(k4, mode)
    r_val = np.sqrt((wv - M0) ** 2 + np.sum(sv**2, axis=-1))
    fac = (1.0 - m0 / (2.0 * M0)) * M0
    a_re = fac * (1.0 + (wv - M0) / r_val) + m0
    b_vec = (fac / r_val)[..., None] * sv
    denom = a_re**2 + np.sum(b_vec**2, axis=-1)

    comp = np.empty((n_orb, n_quad, 5), dtype=complex)
    comp[:, :, 0] = a_re / denom
    comp[:, :, 1:] = -1.0j * b_vec / denom[..., None]
    gt = np.fft.ifft(comp, axis=1)[:, : 4 * n_t + 3, :]
    g0_gt = np.einsum("ptc,cij->ptij", gt, basis_mats)

    res: Dict[str, Any] = {"n_pts": n_pts, "n_orbits": n_orb}
    for nm, off, step in (("site", 2, 1), ("link", 1, 1), ("even", 4, 2)):
        h_mat = np.empty((n_orb, 4 * n_t, 4 * n_t), dtype=complex)
        for a in range(n_t):
            for b in range(n_t):
                h_mat[:, 4 * a : 4 * (a + 1), 4 * b : 4 * (b + 1)] = g0_gt[:, step * (a + b) + off]
        h_mat = 0.5 * (h_mat + np.swapaxes(h_mat.conj(), -1, -2))
        min_eigs = np.min(np.linalg.eigvalsh(h_mat), axis=-1)
        n_fail = int(np.sum(mult[min_eigs < -1e-12]))
        res[nm] = {
            "min_eig": float(np.min(min_eigs)),
            "gamma_eig": float(min_eigs[0]),
            "pct_pass": 100.0 * float(n_pts - n_fail) / float(n_pts),
            "n_fail": n_fail,
        }
    return res


def _overlap_locality_l12(mode: str, M0: float = 1.0, L: int = 12) -> Dict[str, Any]:
    """Compute exact real-space exponential locality `||D_ov(x, 0)||_F ~ exp(-gamma |x|)` on `L^4`."""
    u1d = np.arange(L, dtype=float) / L
    u0, u1, u2, u3 = np.meshgrid(u1d, u1d, u1d, u1d, indexing="ij")
    u_all = np.stack([u0.ravel(), u1.ravel(), u2.ravel(), u3.ravel()], axis=-1)
    if mode == "z4":
        k4 = 2.0 * math.pi * u_all
        b_mat = np.eye(4, dtype=float)
    else:
        b_mat, b_star = _primitive_basis_2d4star()
        k4 = u_all @ b_star.T

    wv, sv = _wilson_components(k4, mode)
    r_val = np.sqrt((wv - M0) ** 2 + np.sum(sv**2, axis=-1))
    a_re = M0 * (1.0 + (wv - M0) / r_val)
    b_vec = (M0 / r_val)[:, None] * sv

    comp_k = np.empty((L, L, L, L, 5), dtype=complex)
    comp_k[..., 0] = a_re.reshape((L, L, L, L))
    comp_k[..., 1:] = (1.0j * b_vec).reshape((L, L, L, L, 4))
    comp_x = np.fft.ifftn(comp_k, axes=(0, 1, 2, 3))
    norm_x = 2.0 * np.sqrt(np.sum(np.abs(comp_x) ** 2, axis=-1))

    idx1d = np.arange(L, dtype=int)
    n0, n1, n2, n3 = np.meshgrid(idx1d, idx1d, idx1d, idx1d, indexing="ij")
    n_wrap = np.stack([n0, n1, n2, n3], axis=-1)
    n_wrap = np.where(n_wrap > L // 2, n_wrap - L, n_wrap).astype(float)
    if mode == "z4":
        dist = np.linalg.norm(n_wrap, axis=-1)
    else:
        x_phys = n_wrap @ b_mat.T
        dist = np.linalg.norm(x_phys, axis=-1) / 2.0

    r_flat = dist.ravel()
    nf_flat = norm_x.ravel()
    shells: List[Tuple[float, float]] = []
    for r_int in (1, 2, 3, 4, 5):
        mask = np.abs(r_flat - float(r_int)) < 0.25
        if np.any(mask):
            shells.append((float(r_int), float(np.max(nf_flat[mask]))))
    rs = np.array([s[0] for s in shells])
    lns = np.array([math.log(max(s[1], 1e-30)) for s in shells])
    slope, intercept = np.polyfit(rs, lns, 1)
    r2 = 1.0 - float(np.sum((lns - (slope * rs + intercept)) ** 2) / np.sum((lns - np.mean(lns)) ** 2))
    return {
        "gamma_decay": -float(slope),
        "r2_exp_fit": r2,
        "shells": shells,
        "norm_r0": float(norm_x[0, 0, 0, 0]),
    }


def _shamir_5d_transfer_and_audit(
    Ls_list: Sequence[int] = (4, 6, 8, 12),
    M0: float = 1.0,
    n3: int = 12,
) -> Dict[str, Any]:
    """Exact 5D Shamir Domain-Wall transfer matrix audit across `n3^3` 3D BZ points
    using exact `O_h` spectral orbit reduction, cross-checked against
    `operator_bank.shamir_5d_dw_transfer_4`.
    """
    s1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    s2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    s3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    gam4, g5 = _euclidean_gammas()
    i4 = np.eye(4, dtype=complex)
    p_l, p_r = 0.5 * (i4 - g5), 0.5 * (i4 + g5)

    # Exact O_h orbit reduction on n3^3 periodic 3D BZ
    orbits: Dict[Tuple[int, int, int], List[Any]] = {}
    for n1 in range(n3):
        r1 = min(n1, n3 - n1)
        for n2 in range(n3):
            r2 = min(n2, n3 - n2)
            for n3i in range(n3):
                r3 = min(n3i, n3 - n3i)
                key = tuple(sorted((r1, r2, r3)))
                if key in orbits:
                    orbits[key][1] += 1
                else:
                    orbits[key] = [(n1, n2, n3i), 1]
    keys_sorted = sorted(orbits.keys())  # (0, 0, 0) strictly at index 0
    k3_rep = (2.0 * math.pi / n3) * np.array([orbits[k][0] for k in keys_sorted], dtype=float)
    mult = np.array([orbits[k][1] for k in keys_sorted], dtype=int)
    n_orb = k3_rep.shape[0]
    n3_pts = int(np.sum(mult))
    assert n3_pts == n3**3

    w3_all = np.sum(1.0 - np.cos(k3_rep), axis=-1)
    s_sig_all = (
        np.sin(k3_rep[:, 0])[:, None, None] * s1[None]
        + np.sin(k3_rep[:, 1])[:, None, None] * s2[None]
        + np.sin(k3_rep[:, 2])[:, None, None] * s3[None]
    )

    # Direct cross-check against operator_bank.shamir_5d_dw_transfer_4 (< 1e-14)
    max_shamir_bank_err = 0.0
    k3_chk = np.array([0.19, -0.27, 0.31], dtype=float)
    for ls_chk in (1, 4):
        sp_c = np.zeros((ls_chk, ls_chk), dtype=complex)
        sm_c = np.zeros((ls_chk, ls_chk), dtype=complex)
        for s in range(ls_chk - 1):
            sp_c[s, s + 1] = 1.0
            sm_c[s + 1, s] = 1.0
        a_hc = -0.5 * (sp_c + sm_c)
        c_hc = 0.5 * (sp_c - sm_c)
        i_lsc = np.eye(ls_chk, dtype=complex)
        w3_c = float(np.sum(1.0 - np.cos(k3_chk)))
        a_c = np.kron((2.0 - M0 + w3_c) * i_lsc + a_hc, i2)
        c_c = np.kron(i_lsc, math.sin(k3_chk[0]) * s1 + math.sin(k3_chk[1]) * s2 + math.sin(k3_chk[2]) * s3) + np.kron(c_hc, i2)
        ev_ac, u_ac = np.linalg.eigh(a_c)
        ap_c = (u_ac * np.sqrt(ev_ac)[None, :]) @ u_ac.conj().T
        am_c = (u_ac * (1.0 / np.sqrt(ev_ac))[None, :]) @ u_ac.conj().T
        l_c = np.block([[am_c, -am_c @ c_c], [np.zeros((2 * ls_chk, 2 * ls_chk), complex), ap_c]])
        t_loc = 0.5 * (l_c @ l_c.conj().T + (l_c @ l_c.conj().T).conj().T)
        t_ref = operator_bank.shamir_5d_dw_transfer_4(k3_chk, m0_dw=M0, ls=ls_chk)
        max_shamir_bank_err = max(max_shamir_bank_err, float(np.linalg.norm(t_loc - t_ref)))
    assert max_shamir_bank_err < 1e-14

    per_ls: Dict[int, Dict[str, Any]] = {}
    for Ls in Ls_list:
        sp_m = np.zeros((Ls, Ls), dtype=complex)
        sm_m = np.zeros((Ls, Ls), dtype=complex)
        for s in range(Ls - 1):
            sp_m[s, s + 1] = 1.0
            sm_m[s + 1, s] = 1.0
        a_hop = -0.5 * (sp_m + sm_m)
        c_hop = 0.5 * (sp_m - sm_m)
        i_ls = np.eye(Ls, dtype=complex)

        ev_ah, u_ah = np.linalg.eigh(a_hop)
        c_hop_eig = u_ah.conj().T @ c_hop @ u_ah
        min_a_global = float(np.min((2.0 - M0 + w3_all)[:, None] + ev_ah[None, :]))
        assert min_a_global > 0.0

        c_hop_2ls = np.kron(c_hop_eig, i2)
        ev_a = (2.0 - M0 + w3_all)[:, None] + ev_ah[None, :]
        a_p = np.repeat(np.sqrt(ev_a), 2, axis=1)
        a_m = 1.0 / a_p
        c_mat = np.broadcast_to(c_hop_2ls[None, :, :], (n_orb, 2 * Ls, 2 * Ls)).copy()
        for s in range(Ls):
            c_mat[:, 2 * s : 2 * (s + 1), 2 * s : 2 * (s + 1)] += s_sig_all

        am_c = a_m[:, :, None] * c_mat
        t11 = np.matmul(am_c, np.swapaxes(am_c.conj(), -1, -2))
        idx_d = np.arange(2 * Ls)
        t11[:, idx_d, idx_d] += a_m * a_m
        t12 = -am_c * a_p[:, None, :]
        t21 = np.swapaxes(t12.conj(), -1, -2)
        t22 = np.zeros((n_orb, 2 * Ls, 2 * Ls), dtype=complex)
        t22[:, idx_d, idx_d] = a_p * a_p

        t_full = np.empty((n_orb, 4 * Ls, 4 * Ls), dtype=complex)
        t_full[:, : 2 * Ls, : 2 * Ls] = t11
        t_full[:, : 2 * Ls, 2 * Ls :] = t12
        t_full[:, 2 * Ls :, : 2 * Ls] = t21
        t_full[:, 2 * Ls :, 2 * Ls :] = t22
        t_full = 0.5 * (t_full + np.swapaxes(t_full.conj(), -1, -2))

        ev_t = np.linalg.eigvalsh(t_full)
        n_neg_t = int(np.sum(mult[np.any(ev_t <= 0.0, axis=-1)]))
        min_t_eig = float(np.min(ev_t))
        max_det_err = float(np.max(np.abs(np.prod(ev_t, axis=-1) - 1.0)))
        en_min = np.min(np.abs(np.log(ev_t)), axis=-1)
        e_gamma_min = float(en_min[0])
        min_far_gap = float(np.min(en_min[1:]))

        # Chiral wall localization at finite k3 = (0.35, 0.35, 0.35)
        k_loc = np.array([0.35, 0.35, 0.35])
        w3_l = float(np.sum(1.0 - np.cos(k_loc)))
        a_loc = np.kron((2.0 - M0 + w3_l) * i_ls + a_hop, i2)
        c_loc = np.kron(i_ls, math.sin(0.35) * (s1 + s2 + s3)) + np.kron(c_hop, i2)
        ev_al, u_al = np.linalg.eigh(a_loc)
        ap_l = (u_al * np.sqrt(ev_al)[None, :]) @ u_al.conj().T
        am_l = (u_al * (1.0 / np.sqrt(ev_al))[None, :]) @ u_al.conj().T
        l_loc = np.block([[am_l, -am_l @ c_loc], [np.zeros((2 * Ls, 2 * Ls), complex), ap_l]])
        t_loc = l_loc @ l_loc.conj().T
        ev_tl, vec_tl = np.linalg.eigh(0.5 * (t_loc + t_loc.conj().T))
        idx_zero = int(np.argmin(np.abs(np.log(ev_tl))))
        v_raw = vec_tl[:, idx_zero]
        v_orig = np.concatenate([am_l @ v_raw[: 2 * Ls], am_l @ v_raw[2 * Ls :]])
        v_orig /= np.linalg.norm(v_orig)
        p_s = np.array(
            [
                float(
                    np.sum(np.abs(v_orig[2 * s : 2 * (s + 1)]) ** 2)
                    + np.sum(np.abs(v_orig[2 * Ls + 2 * s : 2 * Ls + 2 * (s + 1)]) ** 2)
                )
                for s in range(Ls)
            ]
        )

        # Dirac cone slope at Gamma (eps = 1e-3 along x)
        eps_k = 1e-3
        a_e = np.kron((2.0 - M0 + (1.0 - math.cos(eps_k))) * i_ls + a_hop, i2)
        c_e = np.kron(i_ls, math.sin(eps_k) * s1) + np.kron(c_hop, i2)
        ev_ae, u_ae = np.linalg.eigh(a_e)
        ap_e = (u_ae * np.sqrt(ev_ae)[None, :]) @ u_ae.conj().T
        am_e = (u_ae * (1.0 / np.sqrt(ev_ae))[None, :]) @ u_ae.conj().T
        l_e = np.block([[am_e, -am_e @ c_e], [np.zeros((2 * Ls, 2 * Ls), complex), ap_e]])
        ev_te = np.linalg.eigvalsh(0.5 * (l_e @ l_e.conj().T + (l_e @ l_e.conj().T).conj().T))
        slope_err = abs(float(np.min(np.abs(np.log(ev_te)))) / eps_k - 1.0)

        # Residual mass m_res(L_s) at M_0 = 0.8 (inside Luescher OS window)
        a_08 = np.kron((2.0 - 0.8) * i_ls + a_hop, i2)
        c_08 = np.kron(c_hop, i2)
        ev_a08, u_a08 = np.linalg.eigh(a_08)
        ap_08 = (u_a08 * np.sqrt(ev_a08)[None, :]) @ u_a08.conj().T
        am_08 = (u_a08 * (1.0 / np.sqrt(ev_a08))[None, :]) @ u_a08.conj().T
        l_08 = np.block([[am_08, -am_08 @ c_08], [np.zeros((2 * Ls, 2 * Ls), complex), ap_08]])
        ev_t08 = np.linalg.eigvalsh(0.5 * (l_08 @ l_08.conj().T + (l_08 @ l_08.conj().T).conj().T))
        m_res_m08 = float(np.min(np.abs(np.log(ev_t08))))

        # Exact 4D effective GW operator defect at k4 = (0.35, 0.25, -0.30, 0.20) for M_0 = 1.0
        k4_gw = np.array([0.35, 0.25, -0.30, 0.20])
        w4_gw = float(np.sum(1.0 - np.cos(k4_gw)))
        d4_gw = (w4_gw - M0 + 1.0) * i4 + 1j * sum(math.sin(k4_gw[m]) * gam4[m] for m in range(4))
        m5_0 = np.zeros((4 * Ls, 4 * Ls), dtype=complex)
        for s in range(Ls):
            m5_0[4 * s : 4 * (s + 1), 4 * s : 4 * (s + 1)] = d4_gw
            if s + 1 < Ls:
                m5_0[4 * s : 4 * (s + 1), 4 * (s + 1) : 4 * (s + 2)] = -p_l
                m5_0[4 * (s + 1) : 4 * (s + 2), 4 * s : 4 * (s + 1)] = -p_r
        m5_1 = m5_0.copy()
        m5_1[4 * (Ls - 1) : 4 * Ls, 0:4] += p_l
        m5_1[0:4, 4 * (Ls - 1) : 4 * Ls] += p_r
        r_mat = np.linalg.solve(m5_1, m5_0)
        d_eff = (
            p_l @ r_mat[0:4, 0:4] @ p_l
            + p_l @ r_mat[0:4, 4 * (Ls - 1) : 4 * Ls] @ p_r
            + p_r @ r_mat[4 * (Ls - 1) : 4 * Ls, 0:4] @ p_l
            + p_r @ r_mat[4 * (Ls - 1) : 4 * Ls, 4 * (Ls - 1) : 4 * Ls] @ p_r
        )
        gw_defect = float(np.linalg.norm(g5 @ d_eff + d_eff @ g5 - 2.0 * d_eff @ g5 @ d_eff))

        per_ls[Ls] = {
            "min_a_global": min_a_global,
            "n_neg_t": n_neg_t,
            "min_t_eig": min_t_eig,
            "max_det_err": max_det_err,
            "e_gamma_min": e_gamma_min,
            "min_far_gap": min_far_gap,
            "slope_err": slope_err,
            "wall_prob_s0": float(p_s[0]),
            "wall_prob_sL": float(p_s[-1]),
            "mid_prob": float(p_s[Ls // 2]),
            "m_res_m08": m_res_m08,
            "gw_defect_m10": gw_defect,
        }

    return {
        "max_shamir_bank_err": max_shamir_bank_err,
        "per_ls": per_ls,
        "n3_pts": n3_pts,
        "n3_orbits": n_orb,
    }


def _overlap_qed_1loop(
    L: int,
    M0: float = 1.0,
    m0: float = 0.0,
    c_tau: float = 1.0,
) -> Dict[str, float]:
    """Exact Kikukawa-Yamada Peierls U(1)-gauged 4D Neuberger Overlap 1-loop QED on `Z^4 (L^4)`."""
    gam, g5 = _euclidean_gammas()
    g5_col = np.array([1.0, 1.0, -1.0, -1.0], dtype=complex)[None, :, None]
    i4 = np.eye(4, dtype=complex)
    w_an = np.array([c_tau, 1.0, 1.0, 1.0], dtype=float)
    w2_an = w_an**2
    fac_m = 1.0 - m0 / (2.0 * M0)

    u1d = (np.arange(L, dtype=float) + 0.5) / L
    u0, u1, u2, u3 = np.meshgrid(u1d, u1d, u1d, u1d, indexing="ij")
    k = 2.0 * math.pi * np.stack([u0.ravel(), u1.ravel(), u2.ravel(), u3.ravel()], axis=-1)

    def _hw_eps_om(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        w_val = np.sum(w2_an[None, :] * (1.0 - np.cos(p)), axis=-1)
        s_vec = np.sin(p) * w_an[None, :]
        om = np.sqrt((w_val - M0) ** 2 + np.sum(s_vec**2, axis=-1))
        dw_m = (w_val - M0)[:, None, None] * i4[None] + 1j * np.einsum("pm,mij->pij", s_vec, gam)
        hw = g5_col * dw_m
        return om, hw / om[:, None, None]

    def _sf_ov(p: np.ndarray) -> np.ndarray:
        w_val = np.sum(w2_an[None, :] * (1.0 - np.cos(p)), axis=-1)
        s_vec = np.sin(p) * w_an[None, :]
        om = np.sqrt((w_val - M0) ** 2 + np.sum(s_vec**2, axis=-1))
        a = fac_m * M0 * (1.0 + (w_val - M0) / om) + m0
        b = (fac_m * M0 / om)[:, None] * s_vec
        denom = a**2 + np.sum(b**2, axis=-1)
        return (a[:, None, None] * i4[None] - 1j * np.einsum("pm,mij->pij", b, gam)) / denom[:, None, None]

    def _x1(p1: np.ndarray, p2: np.ndarray, mu: int) -> np.ndarray:
        pm = 0.5 * (p1[:, mu] + p2[:, mu])
        vw = (w2_an[mu] * np.sin(pm))[:, None, None] * i4[None] + (
            1j * w_an[mu] * np.cos(pm)
        )[:, None, None] * gam[mu][None]
        return g5_col * vw

    def _x2(p: np.ndarray, mu: int, nu: int) -> np.ndarray:
        if mu != nu:
            return np.zeros((p.shape[0], 4, 4), dtype=complex)
        pm = p[:, mu]
        tw = (w2_an[mu] * np.cos(pm))[:, None, None] * i4[None] - (
            1j * w_an[mu] * np.sin(pm)
        )[:, None, None] * gam[mu][None]
        return g5_col * tw

    def _v_ov(
        p1: np.ndarray,
        p2: np.ndarray,
        mu: int,
        om1: np.ndarray,
        eps1: np.ndarray,
        om2: np.ndarray,
        eps2: np.ndarray,
    ) -> np.ndarray:
        x1 = _x1(p1, p2, mu)
        e1 = (x1 - eps1 @ x1 @ eps2) / (om1 + om2)[:, None, None]
        return (fac_m * M0) * (g5_col * e1)

    def _w_ov_pre(
        p: np.ndarray,
        mu: int,
        nu: int,
        pm: np.ndarray,
        pp: np.ndarray,
        om0: np.ndarray,
        eps0: np.ndarray,
        omm: np.ndarray,
        epsm: np.ndarray,
        omp: np.ndarray,
        epsp: np.ndarray,
    ) -> np.ndarray:
        x1_ml = _x1(p, pm, mu)
        x1_nr = _x1(pm, p, nu)
        e1_ml = (x1_ml - eps0 @ x1_ml @ epsm) / (om0 + omm)[:, None, None]
        e1_nr = (x1_nr - epsm @ x1_nr @ eps0) / (omm + om0)[:, None, None]

        x1_nl = _x1(p, pp, nu)
        x1_mr = _x1(pp, p, mu)
        e1_nl = (x1_nl - eps0 @ x1_nl @ epsp) / (om0 + omp)[:, None, None]
        e1_mr = (x1_mr - epsp @ x1_mr @ eps0) / (omp + om0)[:, None, None]

        x2 = _x2(p, mu, nu)
        s_mn = e1_ml @ e1_nr + e1_nl @ e1_mr
        r_mn = (
            eps0 @ x2
            - x2 @ eps0
            + e1_ml @ x1_nr
            - x1_ml @ e1_nr
            + e1_nl @ x1_mr
            - x1_nl @ e1_mr
        )
        eps2 = -0.5 * (eps0 @ s_mn) + (0.5 / om0)[:, None, None] * (eps0 @ r_mn)
        return (fac_m * M0) * (g5_col * eps2)

    om_k, eps_k = _hw_eps_om(k)
    sf_k = _sf_ov(k)

    def _pi_precomp(q_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if float(np.linalg.norm(q_vec)) == 0.0:
            return k, k, om_k, eps_k, sf_k, om_k, eps_k
        q_a = q_vec[None, :]
        kp = k + q_a
        km = k - q_a
        om_kp, eps_kp = _hw_eps_om(kp)
        sf_kp = _sf_ov(kp)
        om_km, eps_km = _hw_eps_om(km)
        return kp, km, om_kp, eps_kp, sf_kp, om_km, eps_km

    def _pi_elem_pre(
        mu: int,
        nu: int,
        kp: np.ndarray,
        km: np.ndarray,
        om_kp: np.ndarray,
        eps_kp: np.ndarray,
        sf_kp: np.ndarray,
        om_km: np.ndarray,
        eps_km: np.ndarray,
    ) -> complex:
        vm = _v_ov(k, kp, mu, om_k, eps_k, om_kp, eps_kp)
        vn = _v_ov(kp, k, nu, om_kp, eps_kp, om_k, eps_k)
        bub = np.einsum("pij,pji->p", vm @ sf_kp, vn @ sf_k)
        wmn = _w_ov_pre(k, mu, nu, km, kp, om_k, eps_k, om_km, eps_km, om_kp, eps_kp)
        con = np.einsum("pij,pji->p", wmn, sf_k)
        return complex(np.mean(-bub + con))

    # 1. Exact lattice Ward transversality at q_lat = (2pi/L, 0, 2pi/L, 0)
    q_lat = np.array([2.0 * math.pi / L, 0.0, 2.0 * math.pi / L, 0.0])
    q_hat = 2.0 * np.sin(0.5 * q_lat)
    nz_mu = [mu for mu in range(4) if abs(q_hat[mu]) > 1e-15]
    pre_qlat = _pi_precomp(q_lat)
    ward_vec = [sum(q_hat[mu] * _pi_elem_pre(mu, nu, *pre_qlat) for mu in nz_mu) for nu in range(4)]
    ward_err = float(np.linalg.norm(ward_vec))

    pre_q0 = _pi_precomp(np.zeros(4))
    pi00_0 = float(np.real(_pi_elem_pre(0, 0, *pre_q0)))
    pi11_0 = float(np.real(_pi_elem_pre(1, 1, *pre_q0)))

    # 2. Vacuum polarization speed lock Z_E vs Z_B
    dq = 5e-2
    pre_qe = _pi_precomp(np.array([dq, 0.0, 0.0, 0.0]))
    pre_qb = _pi_precomp(np.array([0.0, 0.0, dq, 0.0]))
    z_e = float(np.real(_pi_elem_pre(1, 1, *pre_qe) - pi11_0)) / (dq * dq)
    z_b = float(np.real(_pi_elem_pre(1, 1, *pre_qb) - pi11_0)) / (dq * dq)

    # 3. 1-loop fermion self-energy Sigma(p)
    d_ph = 1.0 / (4.0 * np.sum(w2_an[None, :] * (np.sin(0.5 * k) ** 2), axis=-1) + 0.05)

    def _sigma(p_ext: np.ndarray) -> np.ndarray:
        p_arr = np.broadcast_to(p_ext[None, :], k.shape)
        pq = p_arr - k
        pp = p_arr + k
        om_p0, eps_p0 = _hw_eps_om(p_ext[None, :])
        om_pq, eps_pq = _hw_eps_om(pq)
        om_pp = om_pq[::-1]
        eps_pp = eps_pq[::-1]
        sf_pq = _sf_ov(pq)
        inv_om_m = (1.0 / (om_p0 + om_pq))[:, None, None]
        inv_om_p = (1.0 / (om_p0 + om_pp))[:, None, None]
        inv_2om0 = 0.5 / float(om_p0[0])
        scale = fac_m * M0
        acc = np.zeros((4, 4), dtype=complex)
        for mu in range(4):
            x1_m = _x1(p_arr, pq, mu)
            e1_ml = (x1_m - eps_p0 @ x1_m @ eps_pq) * inv_om_m
            e1_nr = (x1_m - eps_pq @ x1_m @ eps_p0) * inv_om_m

            x1_p = _x1(p_arr, pp, mu)
            e1_nl = (x1_p - eps_p0 @ x1_p @ eps_pp) * inv_om_p
            e1_mr = (x1_p - eps_pp @ x1_p @ eps_p0) * inv_om_p

            x2_0 = _x2(p_ext[None, :], mu, mu)
            s_mn = e1_ml @ e1_nr + e1_nl @ e1_mr
            r_mn = (
                (eps_p0 @ x2_0 - x2_0 @ eps_p0)
                + e1_ml @ x1_m
                - x1_m @ e1_nr
                + e1_nl @ x1_p
                - x1_p @ e1_mr
            )
            eps2 = -0.5 * (eps_p0 @ s_mn) + inv_2om0 * (eps_p0 @ r_mn)
            wmm = scale * (g5_col * eps2)
            v1 = scale * (g5_col * e1_ml)
            v2 = scale * (g5_col * e1_nr)
            term = (v1 @ sf_pq @ v2) - 0.5 * wmm
            acc += np.einsum("p,pij->ij", d_ph, term) / k.shape[0]
        return acc

    sig0 = _sigma(np.zeros(4))
    sig0_norm = float(np.linalg.norm(sig0))
    sig0_scalar = float(np.real(0.25 * np.trace(sig0)))

    dp = 5e-3
    sp0 = (_sigma(np.array([dp, 0.0, 0.0, 0.0])) - _sigma(np.array([-dp, 0.0, 0.0, 0.0]))) / (2.0 * dp)
    sp1 = (_sigma(np.array([0.0, dp, 0.0, 0.0])) - _sigma(np.array([0.0, -dp, 0.0, 0.0]))) / (2.0 * dp)
    z_psi0 = float(np.real(0.25 * np.trace(-1j * gam[0] @ sp0)))
    z_psi1 = float(np.real(0.25 * np.trace(-1j * gam[1] @ sp1)))

    # 4. Direct finite-difference cross-check of Frechet vertices V_0 and W_{00}
    p_chk = np.array([[0.41, -0.73, 0.29, 0.62]])
    om_c, eps_c = _hw_eps_om(p_chk)
    v0_ana = _v_ov(p_chk, p_chk, 0, om_c, eps_c, om_c, eps_c)[0]
    w00_ana = _w_ov_pre(p_chk, 0, 0, p_chk, p_chk, om_c, eps_c, om_c, eps_c, om_c, eps_c)[0]

    def _d_ov_exact_eigh(p_in: np.ndarray) -> np.ndarray:
        w_v = float(np.sum(w2_an * (1.0 - np.cos(p_in))))
        s_v = np.sin(p_in) * w_an
        dw = (w_v - M0) * i4 + 1j * sum(float(s_v[m]) * gam[m] for m in range(4))
        hw = g5 @ dw
        ev, vc = np.linalg.eigh(0.5 * (hw + hw.conj().T))
        sgn = (vc * np.sign(ev)[None, :]) @ vc.conj().T
        return fac_m * M0 * (i4 + g5 @ sgn) + m0 * i4

    da = 1e-4
    d_p = _d_ov_exact_eigh(p_chk[0] + np.array([da, 0, 0, 0]))
    d_0 = _d_ov_exact_eigh(p_chk[0])
    d_m = _d_ov_exact_eigh(p_chk[0] - np.array([da, 0, 0, 0]))
    frechet_v_err = float(np.linalg.norm(v0_ana - (d_p - d_m) / (2.0 * da)))
    frechet_w_err = float(np.linalg.norm(w00_ana - (d_p - 2.0 * d_0 + d_m) / (da * da)))

    return {
        "L": L,
        "m0": m0,
        "c_tau": c_tau,
        "ward_err": ward_err,
        "pi00_0": abs(pi00_0),
        "pi11_0": abs(pi11_0),
        "z_e": z_e,
        "z_b": z_b,
        "dz_eb": abs(z_e - z_b),
        "sig0_norm": sig0_norm,
        "sig0_scalar": sig0_scalar,
        "z_psi0": z_psi0,
        "z_psi1": z_psi1,
        "dz_psi": abs(z_psi0 - z_psi1),
        "frechet_v_err": frechet_v_err,
        "frechet_w_err": frechet_w_err,
    }


def _wilson_additive_mass_control(L: int = 6) -> float:
    """[DIAGNOSTIC CONTROL] 1-loop Wilson fermion additive mass renormalization `|Sigma_W(0)|` at `m_0 = 0.0`."""
    gam, _ = _euclidean_gammas()
    i4 = np.eye(4, dtype=complex)
    u1d = (np.arange(L, dtype=float) + 0.5) / L
    u0, u1, u2, u3 = np.meshgrid(u1d, u1d, u1d, u1d, indexing="ij")
    k = 2.0 * math.pi * np.stack([u0.ravel(), u1.ravel(), u2.ravel(), u3.ravel()], axis=-1)
    d_ph = 1.0 / (4.0 * np.sum(np.sin(0.5 * k) ** 2, axis=-1) + 0.05)

    pq = -k
    w_pq = np.sum(1.0 - np.cos(pq), axis=-1)
    s_pq = np.sin(pq)
    denom = w_pq**2 + np.sum(s_pq**2, axis=-1)
    sf_pq = (w_pq[:, None, None] * i4[None] - 1j * np.einsum("pm,mij->pij", s_pq, gam)) / denom[:, None, None]

    acc = np.zeros((4, 4), dtype=complex)
    for mu in range(4):
        pm = 0.5 * pq[:, mu]
        v_w = np.sin(pm)[:, None, None] * i4[None] + 1j * np.cos(pm)[:, None, None] * gam[mu][None]
        term = (v_w @ sf_pq @ v_w) - 0.5 * i4[None]
        acc += np.einsum("p,pij->ij", d_ph, term) / k.shape[0]
    return float(np.linalg.norm(acc))


def _rk4_integrate(rhs, y0: np.ndarray, t_start: float, t_end: float, n_steps: int) -> np.ndarray:
    """Classic 4th-order Runge-Kutta integrator from `t_start` to `t_end`."""
    y = y0.astype(float).copy()
    dt = (t_end - t_start) / float(n_steps)
    t = t_start
    for _ in range(n_steps):
        k1 = rhs(t, y)
        k2 = rhs(t + 0.5 * dt, y + 0.5 * dt * k1)
        k3 = rhs(t + 0.5 * dt, y + 0.5 * dt * k2)
        k4 = rhs(t + dt, y + dt * k3)
        y += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t += dt
    return y


def _run_planck_to_ir_rg() -> Dict[str, Any]:
    """Integrate coupled 1-loop Lorentz-violating speed mismatch `eta(mu)` and dim-6
    hypercubic operator `c_6(mu)` from `M_Pl` down to `M_Z` and `m_e` via 3-grid RK4.
    """
    m_pl = 1.22089e19
    m_ps = 1.0e15
    m_z = 91.1876
    m_e = 5.1099895e-4

    t_pl = math.log(m_pl)
    t_ps = math.log(m_ps)
    t_z = math.log(m_z)
    t_e = math.log(m_e)
    n_efolds_e = t_pl - t_e
    n_decades_e = math.log10(m_pl / m_e)

    alpha_em_me = 1.0 / 137.035999
    alpha_em_mz = 1.0 / 127.951
    sin2_tw = 0.23122
    alpha_1_mz = (5.0 / 3.0) * alpha_em_mz / (1.0 - sin2_tw)
    alpha_2_mz = alpha_em_mz / sin2_tw
    alpha_3_mz = 0.1179

    alpha_qed_pl = 1.0 / (1.0 / alpha_em_me - (2.0 / (3.0 * math.pi)) * (t_pl - t_e))
    ng34_coeff = abs(float(np.real(operator_bank.tvor_polycrystalline_so3_liv_3()[0, 0])))
    eta_pl_3d_qed = ng34_coeff * (alpha_qed_pl / math.pi)

    def _rhs_qed(t: float, y: np.ndarray) -> np.ndarray:
        alp, eta, c6 = y
        return np.array(
            [
                (2.0 / (3.0 * math.pi)) * alp * alp,
                (2.0 / math.pi) * alp * eta,
                (8.0 / (3.0 * math.pi)) * alp * c6,
            ],
            dtype=float,
        )

    qed_runs = {
        n_st: _rk4_integrate(_rhs_qed, np.array([alpha_qed_pl, eta_pl_3d_qed, 1.0]), t_pl, t_e, n_st)
        for n_st in (20, 40, 80, 1000)
    }
    eta_qed_exact = eta_pl_3d_qed * ((alpha_em_me / alpha_qed_pl) ** 3)
    qed_err_4k = abs(float(qed_runs[1000][1]) - eta_qed_exact)
    p_rk4_qed = _richardson_order(
        float(qed_runs[20][1]),
        float(qed_runs[40][1]),
        float(qed_runs[80][1]),
        1.0 / 20.0,
        1.0 / 40.0,
        1.0 / 80.0,
    )
    assert qed_err_4k < 1e-13 and 3.9 < p_rk4_qed < 4.1

    y_b4_qed = _rk4_integrate(_rhs_qed, np.array([alpha_qed_pl, 0.0, 1.0]), t_pl, t_e, 500)
    assert abs(float(y_b4_qed[1])) == 0.0

    b1_sm, b2_sm, b3_sm = 41.0 / 10.0, -19.0 / 6.0, -7.0
    alpha_1_pl = 1.0 / (1.0 / alpha_1_mz - (b1_sm / (2.0 * math.pi)) * (t_pl - t_z))
    alpha_2_pl = 1.0 / (1.0 / alpha_2_mz - (b2_sm / (2.0 * math.pi)) * (t_pl - t_z))
    alpha_3_pl = 1.0 / (1.0 / alpha_3_mz - (b3_sm / (2.0 * math.pi)) * (t_pl - t_z))

    alpha_em_pl = 1.0 / ((5.0 / 3.0) / alpha_1_pl + 1.0 / alpha_2_pl)
    eta_e_pl_3d = ng34_coeff * (alpha_em_pl / math.pi)
    eta_q_pl_3d = ng34_coeff * (alpha_3_pl / math.pi)

    def _rhs_sm_hi(t: float, y: np.ndarray) -> np.ndarray:
        a1, a2, a3, eta_e, eta_q, c6 = y
        return np.array(
            [
                (b1_sm / (2.0 * math.pi)) * a1 * a1,
                (b2_sm / (2.0 * math.pi)) * a2 * a2,
                (b3_sm / (2.0 * math.pi)) * a3 * a3,
                (32.0 / (15.0 * math.pi)) * a1 * eta_e,
                (34.0 / (9.0 * math.pi)) * a3 * eta_q,
                ((8.0 / (3.0 * math.pi)) * a3 + (4.0 / (3.0 * math.pi)) * a1) * c6,
            ],
            dtype=float,
        )

    def _rhs_sm_lo(t: float, y: np.ndarray) -> np.ndarray:
        alp, eta_e, c6 = y
        mu = math.exp(t)
        n_eff = 1.0
        if mu > 0.10566:
            n_eff += 1.0
        if mu > 1.0:
            n_eff += 2.0
        if mu > 1.27:
            n_eff += 4.0 / 3.0
        if mu > 1.777:
            n_eff += 1.0
        if mu > 4.18:
            n_eff += 1.0 / 3.0
        return np.array(
            [
                (2.0 * n_eff / (3.0 * math.pi)) * alp * alp,
                ((4.0 / 3.0 + 2.0 * n_eff / 3.0) / math.pi) * alp * eta_e,
                (8.0 / (3.0 * math.pi)) * alp * c6,
            ],
            dtype=float,
        )

    sm_runs: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for n_st in (80, 160, 320, 1000):
        y0_sm = np.array([alpha_1_pl, alpha_2_pl, alpha_3_pl, eta_e_pl_3d, eta_q_pl_3d, 1.0], dtype=float)
        y_mz = _rk4_integrate(_rhs_sm_hi, y0_sm, t_pl, t_z, n_st)
        y_me = _rk4_integrate(_rhs_sm_lo, np.array([alpha_em_mz, y_mz[3], y_mz[5]]), t_z, t_e, n_st)
        sm_runs[n_st] = (y_mz, y_me)

    p_rk4_sm = _richardson_order(
        float(sm_runs[80][0][4]),
        float(sm_runs[160][0][4]),
        float(sm_runs[320][0][4]),
        1.0 / 80.0,
        1.0 / 160.0,
        1.0 / 320.0,
    )
    assert 3.9 < p_rk4_sm < 4.1

    a1_ps = 1.0 / (1.0 / alpha_1_mz - (b1_sm / (2.0 * math.pi)) * (t_ps - t_z))
    a2_ps = 1.0 / (1.0 / alpha_2_mz - (b2_sm / (2.0 * math.pi)) * (t_ps - t_z))
    a3_ps = 1.0 / (1.0 / alpha_3_mz - (b3_sm / (2.0 * math.pi)) * (t_ps - t_z))
    b4_ps = -32.0 / 3.0
    a4_pl = 1.0 / (1.0 / a3_ps - (b4_ps / (2.0 * math.pi)) * (t_pl - t_ps))
    eta_ps_pl_3d = ng34_coeff * (a4_pl / math.pi)
    ps_supp_hi = (a4_pl / a3_ps) ** ((4.5 * 2.0) / abs(b4_ps))
    y_mz_ps = _rk4_integrate(
        _rhs_sm_hi,
        np.array([a1_ps, a2_ps, a3_ps, eta_ps_pl_3d * ps_supp_hi, eta_ps_pl_3d * ps_supp_hi, 1.0]),
        t_ps,
        t_z,
        1000,
    )
    y_me_ps = _rk4_integrate(_rhs_sm_lo, np.array([alpha_em_mz, y_mz_ps[3], y_mz_ps[5]]), t_z, t_e, 1000)

    y_mz_b4 = _rk4_integrate(_rhs_sm_hi, np.array([alpha_1_pl, alpha_2_pl, alpha_3_pl, 0.0, 0.0, 1.0]), t_pl, t_z, 1000)
    y_me_b4 = _rk4_integrate(_rhs_sm_lo, np.array([alpha_em_mz, y_mz_b4[3], y_mz_b4[5]]), t_z, t_e, 1000)
    assert float(y_mz_b4[3]) == 0.0 and float(y_mz_b4[4]) == 0.0 and float(y_me_b4[1]) == 0.0

    c6_mz = float(y_mz_b4[5])
    c6_me = float(y_me_b4[2])
    dim6_1pev = c6_mz * ((1.0e6 / m_pl) ** 2)
    dim6_mz = c6_mz * ((m_z / m_pl) ** 2)
    dim6_me = c6_me * ((m_e / m_pl) ** 2)

    eta_e_me_3d = float(sm_runs[1000][1][1])
    eta_e_me_ps_3d = float(y_me_ps[1])
    decades_above_1e15_sm = math.log10(eta_e_me_3d / 1e-15)
    decades_above_1e15_ps = math.log10(eta_e_me_ps_3d / 1e-15)
    assert decades_above_1e15_sm > 11.0 and decades_above_1e15_ps > 11.0
    assert dim6_1pev < 1e-26

    return {
        "n_efolds_e": n_efolds_e,
        "n_decades_e": n_decades_e,
        "ng34_coeff": ng34_coeff,
        "alpha_qed_pl": alpha_qed_pl,
        "eta_pl_3d_qed": eta_pl_3d_qed,
        "eta_me_3d_qed": float(qed_runs[1000][1]),
        "eta_qed_exact": eta_qed_exact,
        "qed_err_4k": qed_err_4k,
        "p_rk4_qed": p_rk4_qed,
        "alpha_sm_pl": (alpha_1_pl, alpha_2_pl, alpha_3_pl),
        "eta_e_pl_3d": eta_e_pl_3d,
        "eta_q_pl_3d": eta_q_pl_3d,
        "eta_e_mz_3d": float(sm_runs[1000][0][3]),
        "eta_q_mz_3d": float(sm_runs[1000][0][4]),
        "eta_e_me_3d": eta_e_me_3d,
        "p_rk4_sm": p_rk4_sm,
        "eta_ps_pl_3d": eta_ps_pl_3d,
        "eta_e_me_ps_3d": eta_e_me_ps_3d,
        "eta_q_mz_ps_3d": float(y_mz_ps[4]),
        "decades_above_1e15_sm": decades_above_1e15_sm,
        "decades_above_1e15_ps": decades_above_1e15_ps,
        "eta_b4_me": float(y_me_b4[1]),
        "c6_mz": c6_mz,
        "c6_me": c6_me,
        "dim6_1pev": dim6_1pev,
        "dim6_mz": dim6_mz,
        "dim6_me": dim6_me,
    }


def section2_overlap_shamir_os_and_1loop_qed_rg() -> Dict[str, Any]:
    """Section 2: 4D Neuberger Overlap (`Z^4` vs `2 D_4^*`) GW/isotropy/locality/OS audit,
    5D Shamir DW (`L_s in {4,6,8,12}`) global 4D OS & 384-element `B_4` equivariance audit,
    exact Kikukawa-Yamada 1-loop Overlap QED (`L = 4, 6`), and Planck-to-IR 1-loop Lorentz RG.
    """
    t0 = time.perf_counter()
    gam, g5 = _euclidean_gammas()
    i4 = np.eye(4, dtype=complex)

    # 2.1A Cross-check 2 D_4^* Wilson kernel against operator_bank.f4_24cell_wilson_dirac_4 (< 1e-14)
    rng = np.random.default_rng(202620)
    max_f4_bank_err = 0.0
    for _ in range(16):
        kt = rng.uniform(-math.pi, math.pi, size=4)
        wv, sv = _wilson_components(kt[None, :], "f4")
        d_loc = float(wv[0]) * i4 + 1j * sum(float(sv[0, m]) * gam[m] for m in range(4))
        d_ref = operator_bank.f4_24cell_wilson_dirac_4(kt, r_w=1.0, m0=0.0)
        max_f4_bank_err = max(max_f4_bank_err, float(np.linalg.norm(d_loc - d_ref)))
    assert max_f4_bank_err < 1e-14

    # 2.1B Exact GW identity + single taste + 15/15 (Z^4) & 71/71 (2 D_4^*) doubler gapping
    _, b_star_d4 = _primitive_basis_2d4star()
    u12 = np.arange(12, dtype=float) / 12.0
    u0, u1, u2, u3 = np.meshgrid(u12, u12, u12, u12, indexing="ij")
    u_all12 = np.stack([u0.ravel(), u1.ravel(), u2.ravel(), u3.ravel()], axis=-1)
    k_z4_12 = 2.0 * math.pi * u_all12
    k_f4_12 = u_all12 @ b_star_d4.T

    gw_max_err: Dict[str, float] = {}
    doubler_audit: Dict[str, Dict[str, Any]] = {}
    for mode, k_grid, M0 in (
        ("z4", k_z4_12, 0.8),
        ("z4", k_z4_12, 1.0),
        ("z4", k_z4_12, 1.4),
        ("f4", k_f4_12, 1.0),
        ("f4", k_f4_12, 1.4),
    ):
        lbl = f"{mode}_M{M0:.1f}"
        wv, sv = _wilson_components(k_grid, mode)
        r_val = np.sqrt((wv - M0) ** 2 + np.sum(sv**2, axis=-1))
        idx_samp = np.linspace(0, k_grid.shape[0] - 1, 64, dtype=int)
        merr = 0.0
        for ii in idx_samp:
            dw = float(wv[ii]) * i4 + 1j * sum(float(sv[ii, m]) * gam[m] for m in range(4))
            hw = g5 @ (dw - M0 * i4)
            ev_h, vec_h = np.linalg.eigh(0.5 * (hw + hw.conj().T))
            sgn_eigh = (vec_h * np.sign(ev_h)[None, :]) @ vec_h.conj().T
            assert np.linalg.norm(sgn_eigh - hw / float(r_val[ii])) < 1e-13
            d_ov = M0 * (i4 + g5 @ sgn_eigh)
            gw_res = g5 @ d_ov + d_ov @ g5 - (1.0 / M0) * (d_ov @ g5 @ d_ov)
            merr = max(merr, float(np.linalg.norm(gw_res)))
        gw_max_err[lbl] = merr
        assert merr < 1e-13

        s_zeros = np.where(np.linalg.norm(sv, axis=-1) < 1e-10)[0]
        lam_ov = M0 * np.sqrt(2.0 * np.maximum(0.0, 1.0 + (wv - M0) / r_val))
        n_phys_zero = int(np.sum(lam_ov < 1e-12))
        doub_idx = [i for i in s_zeros if i != 0]
        n_doub_gapped = int(np.sum(lam_ov[doub_idx] > 1.5 * M0))
        doubler_audit[lbl] = {
            "n_taste": n_phys_zero,
            "n_doub_gapped": n_doub_gapped,
            "n_doub_tot": len(doub_idx),
            "min_doub_gap": float(np.min(lam_ov[doub_idx])),
        }
        assert n_phys_zero == 1 and n_doub_gapped == len(doub_idx)

    assert doubler_audit["z4_M1.0"]["n_doub_tot"] == 15
    assert doubler_audit["f4_M1.0"]["n_doub_tot"] == 71

    # 2.1C Exact SymPy O(k^4) isotropy on 2 D_4^* vs hypercubic anisotropy on Z^4
    k0s, k1s, k2s, k3s, eps_s = sp.symbols("k0 k1 k2 k3 eps", real=True)
    kvs = [k0s, k1s, k2s, k3s]
    k2_sym = sum(x**2 for x in kvs)

    # Exact 4th-order Taylor polynomials of 1-variable cos/sin for fast polynomial O(eps^4) algebra
    c1 = [sp.series(sp.cos(eps_s * x), eps_s, 0, 5).removeO() for x in kvs]
    s1 = [sp.series(sp.sin(eps_s * x), eps_s, 0, 5).removeO() for x in kvs]
    c2 = [sp.series(sp.cos(2 * eps_s * x), eps_s, 0, 5).removeO() for x in kvs]
    s2_1 = [sp.series(sp.sin(2 * eps_s * x), eps_s, 0, 5).removeO() for x in kvs]

    def _trunc4(expr: sp.Expr) -> sp.Expr:
        p = sp.Poly(sp.expand(expr), eps_s)
        return sum(c * eps_s**d for (d,), c in p.terms() if d <= 4)

    def _e2_o4_from_ws(w_poly: sp.Expr, s2_poly: sp.Expr) -> sp.Expr:
        # E^2 = 2 * (1 + (W - 1) / sqrt((W - 1)^2 + S^2)) = 2 * (1 - 1 / sqrt(1 + u))
        # where u = S^2 / (1 - W)^2 = O(eps^2), so 1 - (1 + u)^{-1/2} = u/2 - 3 u^2 / 8 + O(eps^6)
        # Expanding (1 - W)^{-2} = 1 + 2 W + O(eps^4) gives exact O(eps^4) coefficient!
        inv_1mw2 = _trunc4(1 + 2 * w_poly + 3 * w_poly**2)
        u_poly = _trunc4(s2_poly * inv_1mw2)
        e2_poly = _trunc4(u_poly - sp.Rational(3, 4) * u_poly**2)
        return sp.expand(sp.Poly(e2_poly, eps_s).nth(4))

    w_z4_t = _trunc4(sum(1 - ci for ci in c1))
    s2_z4_t = _trunc4(sum(si**2 for si in s1))
    o4_z4 = _e2_o4_from_ws(w_z4_t, s2_z4_t)
    aniso_ov_z4_o4 = abs(
        float(o4_z4.subs({k0s: 1, k1s: 0, k2s: 0, k3s: 0}))
        - float(o4_z4.subs({k0s: 0.5, k1s: 0.5, k2s: 0.5, k3s: 0.5}))
    )

    prod_c = c1[0]
    for ci in c1[1:]:
        prod_c = _trunc4(prod_c * ci)
    w_f4_t = _trunc4(sp.Rational(1, 6) * sum(1 - ci2 for ci2 in c2) + sp.Rational(4, 3) * (1 - prod_c))
    s2_f4_acc = sp.Integer(0)
    for m in range(4):
        pc_m = sp.Integer(1)
        for j in range(4):
            if j != m:
                pc_m = _trunc4(pc_m * c1[j])
        sm_poly = _trunc4(sp.Rational(1, 6) * s2_1[m] + sp.Rational(2, 3) * _trunc4(s1[m] * pc_m))
        s2_f4_acc = _trunc4(s2_f4_acc + _trunc4(sm_poly**2))
    o4_f4 = _e2_o4_from_ws(w_f4_t, s2_f4_acc)
    o4_f4_iso_coeff = o4_f4.subs({k0s: 1, k1s: 0, k2s: 0, k3s: 0})
    o4_f4_aniso_res = sp.simplify(o4_f4 - o4_f4_iso_coeff * k2_sym**2)
    assert o4_f4_aniso_res == 0 and aniso_ov_z4_o4 > 0.2

    # 2.1D Real-space exponential locality (L = 12^4)
    loc_z4 = _overlap_locality_l12("z4", M0=1.0, L=12)
    loc_f4 = _overlap_locality_l12("f4", M0=1.0, L=12)
    assert loc_z4["r2_exp_fit"] > 0.99 and loc_f4["r2_exp_fit"] > 0.94

    # 2.1E Exact 10^3 = 1,000 3D BZ Osterwalder-Schrader Gram Audit
    os_ov: Dict[str, Dict[str, Any]] = {}
    for mode, M0 in (("z4", 0.8), ("z4", 1.0), ("z4", 1.4), ("f4", 1.0), ("f4", 1.4)):
        os_ov[f"{mode}_M{M0:.1f}"] = _overlap_os_gram_audit(mode, M0=M0, m0=0.2, n3=10, n_t=6, n_quad=256)
    assert os_ov["z4_M0.8"]["site"]["n_fail"] == 0 and os_ov["z4_M0.8"]["link"]["n_fail"] == 0
    assert os_ov["z4_M1.0"]["site"]["n_fail"] == 0 and os_ov["z4_M1.0"]["link"]["n_fail"] == 0
    assert os_ov["z4_M1.4"]["site"]["n_fail"] > 0 and os_ov["z4_M1.4"]["link"]["n_fail"] == 0
    assert os_ov["f4_M1.0"]["link"]["pct_pass"] == 0.0 and os_ov["f4_M1.4"]["link"]["pct_pass"] == 0.0

    # 2.2 5D Shamir DW on Z^4 x {1..L_s} (L_s in {4, 6, 8, 12}, 12^3 = 1,728 3D BZ pts)
    dw_audit = _shamir_5d_transfer_and_audit(Ls_list=(4, 6, 8, 12), M0=1.0, n3=12)
    for Ls in (4, 6, 8, 12):
        d = dw_audit["per_ls"][Ls]
        assert d["n_neg_t"] == 0 and d["min_t_eig"] > 0.0 and d["max_det_err"] < 1e-12
        assert d["e_gamma_min"] < 1e-13 and d["min_far_gap"] > 0.3 and d["slope_err"] < 1e-4

    ls_arr = np.array([4.0, 6.0, 8.0, 12.0])
    gw_defs = np.array([dw_audit["per_ls"][int(ls)]["gw_defect_m10"] for ls in ls_arr])
    mres_08 = np.array([dw_audit["per_ls"][int(ls)]["m_res_m08"] for ls in ls_arr])
    alpha_gw = -float(np.polyfit(ls_arr, np.log(gw_defs), 1)[0])
    alpha_mres08 = -float(np.polyfit(ls_arr, np.log(mres_08), 1)[0])
    assert alpha_gw > 0.3 and alpha_mres08 > 1.5

    # Full 384-element 4D B_4 equivariance of 5D Shamir D_5D(k) (< 1e-13)
    r_b4, u_b4 = _build_b4_384_spinor_reps()
    k4_sym = np.array([0.37, -0.51, 0.83, -0.29])
    Ls_sym = 4
    p_l, p_r = 0.5 * (i4 - g5), 0.5 * (i4 + g5)

    def _build_d5d(kv: np.ndarray) -> np.ndarray:
        w4 = float(np.sum(1.0 - np.cos(kv)))
        d4 = w4 * i4 + 1j * sum(math.sin(kv[m]) * gam[m] for m in range(4))
        m5 = np.zeros((4 * Ls_sym, 4 * Ls_sym), dtype=complex)
        for s in range(Ls_sym):
            m5[4 * s : 4 * (s + 1), 4 * s : 4 * (s + 1)] = d4
            if s + 1 < Ls_sym:
                m5[4 * s : 4 * (s + 1), 4 * (s + 1) : 4 * (s + 2)] = -p_l
                m5[4 * (s + 1) : 4 * (s + 2), 4 * s : 4 * (s + 1)] = -p_r
        return m5

    d5_base = _build_d5d(k4_sym)
    j_rev = np.fliplr(np.eye(Ls_sym, dtype=complex))
    i_ls_s = np.eye(Ls_sym, dtype=complex)
    max_b4_err = 0.0
    for rg, ug in zip(r_b4, u_b4):
        u5 = np.kron(i_ls_s if float(np.linalg.det(rg)) > 0.0 else j_rev, ug)
        d5_rot = _build_d5d(rg @ k4_sym)
        max_b4_err = max(max_b4_err, float(np.linalg.norm(u5 @ d5_base @ u5.conj().T - d5_rot)))
    assert max_b4_err < 1e-13

    # 2.3 Exact Kikukawa-Yamada 1-loop Overlap QED (L = 4, 6 at m_0 = 0.0; L = 4 at m_0 = 0.2)
    ov_qed: Dict[str, Dict[str, float]] = {}
    for L in (4, 6):
        r = _overlap_qed_1loop(L=L, M0=1.0, m0=0.0, c_tau=1.0)
        assert r["ward_err"] < 1e-14
        assert r["sig0_norm"] < 1e-14
        assert r["dz_eb"] < 1e-13
        assert r["dz_psi"] < 1e-13
        assert r["frechet_v_err"] < 1e-7 and r["frechet_w_err"] < 1e-5
        ov_qed[f"L{L}_m0.0"] = r

    r_m02 = _overlap_qed_1loop(L=4, M0=1.0, m0=0.2, c_tau=1.0)
    assert r_m02["ward_err"] < 1e-14 and r_m02["sig0_norm"] > 1e-3
    assert r_m02["dz_eb"] < 1e-13 and r_m02["dz_psi"] < 1e-13
    ov_qed["L4_m0.2"] = r_m02

    ctrl_aniso = _overlap_qed_1loop(L=4, M0=1.0, m0=0.0, c_tau=1.2)
    ctrl_wilson_madd = _wilson_additive_mass_control(L=6)
    assert ctrl_wilson_madd > 0.5
    assert ctrl_aniso["dz_eb"] > 1e-4 and ctrl_aniso["dz_psi"] > 1e-3 and ctrl_aniso["sig0_norm"] < 1e-14

    pi00_decay_ratio = ov_qed["L6_m0.0"]["pi00_0"] / ov_qed["L4_m0.0"]["pi00_0"]
    assert pi00_decay_ratio < 0.75

    # 2.4 Planck-to-IR 1-loop Lorentz RG (3-grid RK4)
    rg = _run_planck_to_ir_rg()

    return {
        "max_f4_bank_err": max_f4_bank_err,
        "gw_max_err": gw_max_err,
        "doubler_audit": doubler_audit,
        "o4_f4_aniso_sympy_res": str(o4_f4_aniso_res),
        "o4_f4_iso_coeff": str(o4_f4_iso_coeff),
        "o4_z4_aniso_magnitude": aniso_ov_z4_o4,
        "locality_z4_L12": loc_z4,
        "locality_f4_L12": loc_f4,
        "os_overlap_audit": os_ov,
        "max_shamir_bank_err": dw_audit["max_shamir_bank_err"],
        "shamir_5d_n3_pts": dw_audit["n3_pts"],
        "shamir_5d_per_ls": dw_audit["per_ls"],
        "shamir_5d_alpha_gw": alpha_gw,
        "shamir_5d_alpha_mres08": alpha_mres08,
        "shamir_5d_b4_384_max_err": max_b4_err,
        "overlap_qed_1loop": ov_qed,
        "overlap_qed_pi00_decay_ratio_L6_over_L4": pi00_decay_ratio,
        "ctrl_wilson_additive_mass_L6": ctrl_wilson_madd,
        "ctrl_aniso_ctau1p2_L4": ctrl_aniso,
        "planck_to_ir_rg": rg,
        "elapsed_s": time.perf_counter() - t0,
    }


def run_round20_chiral_ctau_bundle() -> Dict[str, Any]:
    """Execute Sections 1 & 2, verify all assertions, and return the complete bundle."""
    t0 = time.perf_counter()
    s1 = section1_zero_proxy_dewitt_and_chiral_ctau_unification()
    s2 = section2_overlap_shamir_os_and_1loop_qed_rg()
    return {
        "section1": s1,
        "section2": s2,
        "passed_all_assertions": True,
        "runtime_sec": time.perf_counter() - t0,
    }


if __name__ == "__main__":
    bundle = run_round20_chiral_ctau_bundle()
    print(f"passed_all_assertions={bundle['passed_all_assertions']}, runtime_sec={bundle['runtime_sec']:.2f}")
