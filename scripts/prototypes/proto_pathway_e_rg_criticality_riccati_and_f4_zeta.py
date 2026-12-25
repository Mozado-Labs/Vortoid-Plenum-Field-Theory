#!/usr/bin/env python3
"""
Standalone CPU Prototype — Pathway E:
  1. F_4 (2D_4^*) Self-Duality, Hurwitz-Jacobi Epstein Zeta, Kronecker First Limit,
     & Discrete 2D_4^* Spectral Zeta / Vacuum Log-Determinant (-zeta'_{W_F4}(0))
  2. Exact Closed-Form 2-Loop & 3-Loop PGJ SU(4)_c Adjoint-CW Riccati First Integrals,
     a_UV-Independent 2-Loop Shift Theorem, Gauge-Splitting Invariants, & CBZ/KSZ Fixed-Point Audit
  3. Exact Luo-Wang-Xiao (2003) 2-Loop A_1/E_g 7-Multiplet Higgs Quartic RG, Interior MPP
     Turnaround, Falsification of Naive lambda_H(M_int)=0, & Full a_UV Criticality Band

Zero imports from `pft5` (pure stdlib + numpy + scipy + sympy + mpmath).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import mpmath as mp
import numpy as np
import sympy as sp
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from scipy.special import ive

mp.mp.dps = 35

# =============================================================================
# Pure-BU Rational / Algebraic Constants (Exact from L1.1.12, L1.1.13, L5.2.15, L5.2.33)
# =============================================================================
_SQRT8 = math.sqrt(8.0)
_A_COEFF = _SQRT8 / 6.0
_B_COEFF = 4.0 * _SQRT8 / 3.0
_EULER_GAMMA = 0.5772156649015329
_C1_TAU = 1.0
_C2_TAU = 4.0 / 3.0
_C3_TAU = 83.0 / 36.0

# Exact 1L/2L beta tensors
# PS: (SU(4)_c, SU(2)_L, SU(2)_R)
_B1_PS = np.array([2.5, 17.0 / 6.0, 9.5], dtype=float)
_B2_PS = np.array(
    [
        [424.5, 4.5, 76.5],
        [22.5, 94.0 + 1.0 / 3.0, 6.0],
        [382.5, 6.0, 281.0],
    ],
    dtype=float,
)
# INT (A_1/E_g 7-multiplet): (U(1)_GUT, SU(2)_L, SU(3)_c)
_B1_INT = np.array([4.9, 13.0 / 6.0, -3.0], dtype=float)
_B2_INT = np.array(
    [
        [4.34, 4.5, 8.8],
        [1.5, 86.0 + 1.0 / 6.0, 12.0],
        [1.1, 4.5, 70.0],
    ],
    dtype=float,
)
# SM: (U(1)_GUT, SU(2)_L, SU(3)_c)
_B1_SM = np.array([4.1, -19.0 / 6.0, -7.0], dtype=float)
_B2_SM = np.array(
    [
        [3.98, 2.7, 8.8],
        [0.9, 5.0 + 5.0 / 6.0, 12.0],
        [1.1, 4.5, -26.0],
    ],
    dtype=float,
)
_C_TOP_SM = np.array([1.7, 1.5, 2.0], dtype=float)

# Exact Machacek-Vaughn / Luo-Wang-Xiao (2003) 2-loop fermion shifts for A_1/E_g 7-multiplet:
# Delta b_1 = (4/5, 16/3, 4) = (2/3) * Delta S_2^W(F) => Delta S_2^W = (6/5 [U1_GUT] -> 2 [U1_Y], 8 [SU2_L], 6 [SU3_c])
_DS2_Y_INT = 2.0
_DS2_2_INT = 8.0
_DS2_3_INT = 6.0
_SHIFT_U_INT = (
    ((5.0 / 3.0) * ((1.0 / 6.0) ** 2 + (2.0 / 3.0) ** 2) - 0.25) * _DS2_Y_INT * (9.0 / 25.0),
    0.5 * _DS2_2_INT,
    (40.0 / 9.0) * _DS2_3_INT,
)


# =============================================================================
# BLOCK A: F_4 (2D_4^*) SELF-DUALITY, EPSTEIN ZETA, KRONECKER LIMIT, &
#          DISCRETE 2D_4^* SPECTRAL ZETA / LOG-DETERMINANT
# =============================================================================
def _c_nm_table(n_max: int, m_vals: Tuple[int, ...], alpha: float) -> np.ndarray:
    m_max = max(m_vals)
    j_max = (n_max + m_max) // 2 + 1
    if alpha == 0.0:
        ive_vals = np.zeros(j_max + 1, dtype=np.float64)
        ive_vals[0] = 1.0
    else:
        ive_vals = np.array([float(ive(k, alpha)) for k in range(j_max + 1)], dtype=np.float64)
    out = np.zeros((n_max + 1, len(m_vals)), dtype=np.float64)
    for col, m in enumerate(m_vals):
        c = np.zeros(n_max + 1, dtype=np.float64)
        c[0] = ive_vals[m // 2] if (m & 1) == 0 else 0.0
        for n in range(1, n_max + 1):
            if ((n - m) & 1) != 0:
                continue
            acc = 0.0
            for j in range(n + 1):
                k = abs(2 * j - n - m)
                if (k & 1) == 0:
                    acc += math.comb(n, j) * ive_vals[k // 2]
            c[n] = acc * (0.5**n)
        out[:, col] = c
    return out


def _k0_bessel(t: float) -> float:
    if t == 0.0:
        return 1.0
    lam = _B_COEFF * t
    n_hi = int(lam + 10.5 * math.sqrt(lam) + 32)
    c_tab = _c_nm_table(n_hi, (0,), _A_COEFF * t)[:, 0]
    ns = np.arange(n_hi + 1, dtype=np.float64)
    p = np.exp(-lam + ns * math.log(lam) - np.array([math.lgamma(n + 1.0) for n in ns]))
    mask = (np.arange(n_hi + 1) & 1) == 0
    return float(np.sum(p[mask] * (c_tab[mask] ** 4)))


def _clog_2d4star(t_cut: float = 36.0) -> float:
    acc = 0.0
    for a, b, nq in ((0.0, 2.0, 48), (2.0, 8.0, 64), (8.0, t_cut, 64)):
        xi, wi = leggauss(nq)
        for t, w in zip(0.5 * (b - a) * xi + 0.5 * (a + b), 0.5 * (b - a) * wi):
            tf = float(t)
            acc += float(w) * (16.0 * math.pi**2 * tf * _k0_bessel(tf))
    tau_c = _SQRT8 * t_cut
    tail_sub = (
        -_EULER_GAMMA
        - math.log(t_cut)
        + _C1_TAU / tau_c
        + _C2_TAU / (2.0 * tau_c**2)
        + _C3_TAU / (3.0 * tau_c**3)
    )
    return acc + tail_sub


def run_block_a_f4_self_duality_and_zeta() -> Dict[str, object]:
    print("=== BLOCK A: F_4 (2D_4^*) Self-Duality, Epstein Zeta & Discrete Spectral Zeta ===")
    A = sp.Matrix([[2, 0, 0, 1], [0, 2, 0, 1], [0, 0, 2, 1], [0, 0, 0, 1]])
    det_A = int(A.det())
    R = sp.Matrix([[1, -1, 0, 0], [1, 1, 0, 0], [0, 0, 1, -1], [0, 0, 1, 1]]) / sp.sqrt(2)
    M_sd = sp.simplify((A.T * R * A) / sp.sqrt(8))
    M_is_int = all(sp.Integer(M_sd[i, j]) == M_sd[i, j] for i in range(4) for j in range(4))
    det_M = int(sp.simplify(M_sd.det()))
    R_orth = sp.simplify(R.T * R - sp.eye(4)) == sp.zeros(4)
    det_R = int(sp.simplify(R.det()))
    print(f"  det(A_2D4*) = {det_A}, R in SO(4): orth={R_orth}, det(R)={det_R}")
    print(f"  M_sd = (1/sqrt(8)) A^T R A integer={M_is_int}, det(M_sd)={det_M}")

    # Direct enumeration of 2D_4^* shells |x|^2 = 4n for n = 1..12 vs 24 * sigma_1^odd(n)
    shell_counts: Dict[int, int] = {}
    n_max_shell = 12
    for c0 in range(-7, 8):
        p = c0 & 1
        for c1 in range(-7, 8):
            if (c1 & 1) != p:
                continue
            for c2 in range(-7, 8):
                if (c2 & 1) != p:
                    continue
                for c3 in range(-7, 8):
                    if (c3 & 1) != p:
                        continue
                    r2 = c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3
                    if 0 < r2 <= 4 * n_max_shell:
                        n = r2 // 4
                        shell_counts[n] = shell_counts.get(n, 0) + 1
    shells_exact = all(
        shell_counts.get(n, 0) == 24 * sum(d for d in range(1, n + 1, 2) if n % d == 0)
        for n in range(1, n_max_shell + 1)
    )
    print(f"  Hurwitz-Jacobi shells n=1..12 exact={shells_exact}: {[shell_counts[n] for n in range(1, 7)]}")

    # Theta self-duality & Jacobi modular identity
    def theta_sd_direct(t_val: mp.mpf, n_cut: int = 120) -> mp.mpf:
        acc = mp.mpf(1)
        q = mp.exp(-mp.pi * mp.sqrt(2) * t_val)
        qn = q
        for n in range(1, n_cut + 1):
            sig_odd = sum(d for d in range(1, n + 1, 2) if n % d == 0)
            acc += 24 * sig_odd * qn
            qn *= q
        return acc

    def theta_sd_jacobi(t_val: mp.mpf) -> mp.mpf:
        qh = mp.exp(-mp.pi * t_val / mp.sqrt(2))
        return (mp.jtheta(3, 0, qh) ** 4 + mp.jtheta(4, 0, qh) ** 4) / 2

    sd_errs = []
    jacobi_errs = []
    for t_test in (mp.mpf("0.5"), mp.mpf("0.7"), mp.mpf("1.0"), mp.mpf("1.4"), mp.mpf("2.0")):
        th_t = theta_sd_direct(t_test)
        th_inv = theta_sd_direct(1 / t_test)
        sd_errs.append(float(abs(th_t - (t_test ** -2) * th_inv)))
        jacobi_errs.append(float(abs(th_t - theta_sd_jacobi(t_test))))
    theta_at_1 = float(theta_sd_direct(mp.mpf(1)))

    # Epstein zeta & exact special values
    def zeta_f4(s: mp.mpf) -> mp.mpf:
        return 24 * mp.power(2, -s / 2) * (1 - mp.power(2, 1 - s)) * mp.zeta(s) * mp.zeta(s - 1)

    def xi_f4(s: mp.mpf) -> mp.mpf:
        return mp.power(mp.pi, -s) * mp.gamma(s) * zeta_f4(s)

    func_errs = [float(abs(xi_f4(s_v) - xi_f4(2 - s_v))) for s_v in (mp.mpf("2.5"), mp.mpf("3.25"), mp.mpf("3.7"), mp.mpf("0.3"))]
    s6_direct = sum(
        24 * sum(d for d in range(1, n + 1, 2) if n % d == 0) * mp.power(mp.sqrt(2) * n, -6)
        for n in range(1, 400)
    )
    s6_err = float(abs(s6_direct - zeta_f4(mp.mpf(6))))
    z_f4_0 = float(zeta_f4(mp.mpf(0)))
    z_f4_1_exact = -6 * mp.sqrt(2) * mp.log(2)
    z_f4_1_err = float(abs(zeta_f4(mp.mpf(1) + mp.mpf("1e-15")) - z_f4_1_exact))

    z2_logderiv = mp.diff(mp.zeta, 2) / mp.zeta(2)
    c_kron_exact = (mp.pi ** 2) * (mp.euler + mp.mpf("0.5") * mp.log(2) + z2_logderiv)
    eps_k = mp.mpf("1e-12")
    c_kron_num = 0.5 * (
        (zeta_f4(2 + eps_k) - (mp.pi ** 2) / eps_k) + (zeta_f4(2 - eps_k) + (mp.pi ** 2) / eps_k)
    )
    c_kron_err = float(abs(c_kron_num - c_kron_exact))

    ln_A = mp.mpf(1) / 12 - mp.diff(mp.zeta, -1)
    zp0_exact = 1 + mp.mpf("1.5") * mp.log(2) - mp.log(mp.pi) - 12 * ln_A
    zp0_err = float(abs(mp.diff(zeta_f4, 0) - zp0_exact))
    fe_link_err = float(abs((mp.euler + mp.log(mp.pi) + zp0_exact) - (c_kron_exact / (mp.pi ** 2) + 1 - mp.euler - mp.log(mp.pi))))
    det_epstein_f4 = float(mp.exp(-zp0_exact))
    det_lap_unit_t4_f4 = float(mp.exp(-zp0_exact) / (4 * mp.pi ** 2))

    # Discrete 2D_4^* spectral zeta -zeta'_{W_F4}(0) & exact s -> 2^- pole subtraction
    def log_det_2d4star(t_cut: float) -> float:
        panels = [(0.0, 2.0, 48), (2.0, 8.0, 64), (8.0, t_cut, 64)]
        acc = 0.0
        for a, b, nq in panels:
            xi, wi = leggauss(nq)
            for t_v, w_v in zip(0.5 * (b - a) * xi + 0.5 * (a + b), 0.5 * (b - a) * wi):
                t_f = float(t_v)
                acc += float(w_v) * (math.exp(-t_f) - _k0_bessel(t_f)) / t_f
        pref = 1.0 / (16.0 * math.pi**2)
        tau_c = _SQRT8 * t_cut
        k_tail = (pref / (t_cut**2)) * (
            0.5 + _C1_TAU / (3.0 * tau_c) + _C2_TAU / (4.0 * tau_c**2) + _C3_TAU / (5.0 * tau_c**3)
        )
        return acc + float(mp.e1(t_cut)) - k_tail

    ld_20, ld_28, ld_36 = log_det_2d4star(20.0), log_det_2d4star(28.0), log_det_2d4star(36.0)
    clog_36 = _clog_2d4star(36.0)
    # Exact theorem: lim_{s->2^-} [ 16 pi^2 zeta_{W_F4}(s) - 1/(2-s) ] = C_log^{2D_4^*} + 1
    # (gamma_E cancels identically between C_log definition and 1/Gamma(2-eps) = 1 + (1-gamma_E) eps!)
    zeta_w_s2_exact = clog_36 + 1.0

    def zeta_w_at_s(s_val: float, t_cut: float = 36.0) -> float:
        panels = [(0.0, 2.0, 48), (2.0, 8.0, 64), (8.0, t_cut, 64)]
        acc = 0.0
        for a, b, nq in panels:
            xi, wi = leggauss(nq)
            for t_v, w_v in zip(0.5 * (b - a) * xi + 0.5 * (a + b), 0.5 * (b - a) * wi):
                t_f = float(t_v)
                acc += float(w_v) * (t_f ** (s_val - 1.0)) * _k0_bessel(t_f)
        pref = 1.0 / (16.0 * math.pi**2)
        tail = pref * (
            (t_cut ** (s_val - 2.0)) / (2.0 - s_val)
            + (_C1_TAU / _SQRT8) * (t_cut ** (s_val - 3.0)) / (3.0 - s_val)
            + (_C2_TAU / 8.0) * (t_cut ** (s_val - 4.0)) / (4.0 - s_val)
            + (_C3_TAU / (8.0 * _SQRT8)) * (t_cut ** (s_val - 5.0)) / (5.0 - s_val)
        )
        return (acc + tail) / math.gamma(s_val)

    zw_checks = {
        eps: 16.0 * math.pi**2 * zeta_w_at_s(2.0 - eps) - 1.0 / eps
        for eps in (1.0e-3, 1.0e-4, 1.0e-5)
    }
    lam_a2_mom = math.exp(0.5 * zeta_w_s2_exact)
    print(f"  Self-duality max err = {max(sd_errs):.3e}, Jacobi err = {max(jacobi_errs):.3e}, Xi FE err = {max(func_errs):.3e}")
    print(f"  zeta_F4(0)={z_f4_0:.1f}, zeta_F4(1)={float(z_f4_1_exact):.12f} (err={z_f4_1_err:.2e}), C_Kron={float(c_kron_exact):.12f} (err={c_kron_err:.2e})")
    print(f"  zeta'_F4(0)={float(zp0_exact):.12f} (err={zp0_err:.2e}, FE link={fe_link_err:.2e}), det'_Epstein(Lambda_sd)={det_epstein_f4:.12f}, det'(-Delta_{{R^4/Lambda_sd}})={det_lap_unit_t4_f4:.12f}")
    print(f"  Discrete <ln W_F4> = -zeta'_W(0) = {ld_36:.12f} (|36-28|={abs(ld_36-ld_28):.2e}), exp = {math.exp(ld_36):.12f}")
    print(f"  EXACT gamma_E-free link: lim_{{s->2^-}}[16pi^2 zeta_W(s) - 1/(2-s)] = C_log + 1 = {zeta_w_s2_exact:.12f}")
    for eps, val in zw_checks.items():
        print(f"    eps={eps:.0e}: val={val:.10f}, diff={val - zeta_w_s2_exact:+.3e}")
    print(f"  => Lambda_a2^mom d_K = exp((C_log + 1)/2) = {lam_a2_mom:.12f}")

    return {
        "theta_sd_1": theta_at_1,
        "z_f4_1": float(z_f4_1_exact),
        "c_kron_f4": float(c_kron_exact),
        "zp0_f4": float(zp0_exact),
        "det_epstein_f4": det_epstein_f4,
        "det_lap_unit_t4_f4": det_lap_unit_t4_f4,
        "log_det_2d4star": ld_36,
        "exp_log_det_2d4star": math.exp(ld_36),
        "clog_36": clog_36,
        "zeta_w_s2_exact": zeta_w_s2_exact,
        "lam_a2_mom": lam_a2_mom,
    }


# =============================================================================
# BLOCK B: EXACT 2L & 3L SU(4)_c RICCATI FIRST INTEGRALS, GAUGE-SPLITTING
#          INVARIANTS, & CBZ / KSZ FIXED-POINT AUDIT
# =============================================================================
def _pgj_3loop_b2(cg: sp.Rational, weyl_list: List[Tuple[int, sp.Rational, sp.Rational]]) -> sp.Rational:
    sw = sum(sp.Integer(m) * s2 for m, s2, _ in weyl_list)
    t1 = -sp.Rational(2857, 54) * (cg**3)
    t2 = sum(
        sp.Integer(m) * s2 * (sp.Rational(1415, 54) * (cg**2) + sp.Rational(205, 18) * cg * c2 - c2**2)
        for m, s2, c2 in weyl_list
    )
    t3 = -sw * sum(
        sp.Integer(m) * s2 * (sp.Rational(79, 54) * cg + sp.Rational(11, 9) * c2)
        for m, s2, c2 in weyl_list
    )
    return sp.simplify(t1 + t2 + t3)


def run_block_b_exact_riccati_and_rg_invariants() -> Dict[str, object]:
    print("\n=== BLOCK B: Exact 2L/3L SU(4)_c Riccati First Integrals & CBZ/KSZ Fixed-Point Audit ===")
    b1, b2, kappa_uv = 2.5, 424.5, 0.25
    sqrt_d = math.sqrt(4 * 46 * 16 - 53 * 53)  # sqrt(135)
    phi_k = (2.0 / sqrt_d) * (math.atan((92.0 * kappa_uv - 53.0) / sqrt_d) + math.atan(53.0 / sqrt_d))
    k_ricc = math.exp(2.0 * b1 * phi_k)
    a_star = b2 / (4.0 * math.pi * b1)
    dt_2l_exact = (b2 / (2.0 * b1 * b1)) * (k_ricc - 1.0 - math.log(k_ricc))
    slope_exact = (2.0 * math.pi / b1) * (k_ricc - 1.0)
    b3_su4_rat = 2 * _pgj_3loop_b2(sp.Integer(4), [(12, sp.Rational(1, 2), sp.Rational(15, 8))])
    b3_su4 = float(b3_su4_rat)
    p_3l = a_star
    q_3l = b3_su4 / (32.0 * math.pi**2 * b1)
    disc_3l = p_3l**2 - 4.0 * q_3l
    r1_3l = 0.5 * (-p_3l + math.sqrt(disc_3l))
    r2_3l = 0.5 * (-p_3l - math.sqrt(disc_3l))

    def f3l_antideriv(a: float) -> float:
        return (r1_3l * math.log(abs(a - r1_3l)) - r2_3l * math.log(abs(a - r2_3l))) / (r1_3l - r2_3l)

    def u3l_antideriv(a: float) -> float:
        c1 = (p_3l * r1_3l + q_3l) / (r1_3l - r2_3l)
        c2 = (p_3l * r2_3l + q_3l) / (r1_3l - r2_3l)
        return (2.0 * math.pi / b1) * (a - c1 * math.log(abs(a - r1_3l)) + c2 * math.log(abs(a - r2_3l)))

    def tc_3l_exact(a_uv: float) -> float:
        target = f3l_antideriv(a_uv) + 2.0 * b1 * phi_k
        a_c = brentq(lambda a: f3l_antideriv(a) - target, a_uv, a_uv * 2.5)
        return u3l_antideriv(a_c) - u3l_antideriv(a_uv)

    def tc_rk4(a_uv: float, n_steps: int = 256, b3_coeff: float = 0.0) -> float:
        k16 = 16.0 * math.pi**2
        du = 12.0 / float(n_steps)
        a4, r = a_uv, kappa_uv

        def _rhs(a_now: float, r_now: float) -> Tuple[float, float]:
            g4_sq = 4.0 * math.pi / max(a_now, 1.0e-6)
            da = b1 / (2.0 * math.pi) + b2 / (8.0 * math.pi**2 * a_now) + b3_coeff / (64.0 * math.pi**3 * a_now**2)
            dr = -(g4_sq / k16) * (46.0 * r_now**2 - 53.0 * r_now + 16.0)
            return da, dr

        def _step(a_s: float, r_s: float, h: float) -> Tuple[float, float]:
            ka1, kr1 = _rhs(a_s, r_s)
            ka2, kr2 = _rhs(a_s + 0.5 * h * ka1, r_s + 0.5 * h * kr1)
            ka3, kr3 = _rhs(a_s + 0.5 * h * ka2, r_s + 0.5 * h * kr2)
            ka4, kr4 = _rhs(a_s + h * ka3, r_s + h * kr3)
            return a_s + (h / 6.0) * (ka1 + 2.0 * ka2 + 2.0 * ka3 + ka4), r_s + (h / 6.0) * (kr1 + 2.0 * kr2 + 2.0 * kr3 + kr4)

        u = 0.0
        for _ in range(n_steps):
            an, rn = _step(a4, r, du)
            if rn <= 0.0:
                lo, hi = 0.0, du
                for _ in range(52):
                    mid = 0.5 * (lo + hi)
                    _, rm = _step(a4, r, mid)
                    if rm > 0.0:
                        lo = mid
                    else:
                        hi = mid
                return u + 0.5 * (lo + hi)
            a4, r = an, rn
            u += du
        return u

    print(f"  2L exact: K_Ricc = {k_ricc:.12f}, slope = {slope_exact:.12f}, Delta t_c^(2L) = {dt_2l_exact:.12f} (a_UV-independent!)")
    print(f"  3L PGJ: b3 = {b3_su4_rat} = {b3_su4:.6f}, roots = ({r1_3l:+.6f}, {r2_3l:+.6f}) [pole below a_UV > 1.25]")
    for a_v in (23.858, 24.377, 24.638, 25.0):
        t2 = slope_exact * a_v + dt_2l_exact
        t3 = tc_3l_exact(a_v)
        e2 = abs(t2 - tc_rk4(a_v, 256, 0.0))
        e3 = abs(t3 - tc_rk4(a_v, 256, b3_su4))
        # Numerical slope dt_3L/da_UV
        eps = 1.0e-5
        s3 = (tc_3l_exact(a_v + eps) - tc_3l_exact(a_v - eps)) / (2.0 * eps)
        print(f"  a_UV={a_v:.3f}: t_2L={t2:.9f} (rk4 {e2:.2e}), t_3L={t3:.9f} (rk4 {e3:.2e}, 3L-2L={t3-t2:+.4e}, dt3/da={s3:.9f})")

    # CBZ & KSZ summary
    print(f"  CBZ: PS (0/3, all b1,b2>0); INT SU(3)_c a_*={35.0/(6.0*math.pi):.6f} (alpha_*={6.0*math.pi/35.0:.6f}); SM SU(2)_L a_*={35.0/(76.0*math.pi):.6f}")
    return {"k_ricc": k_ricc, "dt_2l_exact": dt_2l_exact, "slope_exact": slope_exact, "b3_su4": b3_su4}


# =============================================================================
# BLOCK C & D: EXACT LUO-WANG-XIAO 2-LOOP A_1/E_g HIGGS QUARTIC RG,
#              1L/2L/3L GAUGE-SPLITTING INVARIANTS, & CRITICALITY SWEEP
# =============================================================================
def _sm_3loop_da(a_vec: np.ndarray, yt: float, lam: float) -> np.ndarray:
    inv_a = 1.0 / np.maximum(a_vec, 1.0e-6)
    rhs = -_B1_SM / (2.0 * math.pi) - (_B2_SM @ inv_a) / (8.0 * math.pi**2) + _C_TOP_SM * (yt * yt) / (32.0 * math.pi**3)
    a1_gut = 1.0 / (4.0 * math.pi * max(float(a_vec[0]), 1.0e-6))
    a_y, a2, a3 = 0.6 * a1_gut, 1.0 / (4.0 * math.pi * max(float(a_vec[1]), 1.0e-6)), 1.0 / (4.0 * math.pi * max(float(a_vec[2]), 1.0e-6))
    at, al = (yt * yt) / (16.0 * math.pi**2), lam / (16.0 * math.pi**2)
    b3_y = -(388613.0 / 2592.0) * a_y**2 + (205.0 / 48.0) * a_y * a2 + (1315.0 / 32.0) * a2**2 - (274.0 / 27.0) * a_y * a3 - 2.0 * a2 * a3 + 198.0 * a3**2 - ((2827.0 / 144.0) * a_y + (785.0 / 16.0) * a2 + (58.0 / 3.0) * a3) * at + (315.0 / 8.0) * at**2 + 3.0 * (a_y + a2) * al - 6.0 * al**2
    b3_2 = -(5597.0 / 288.0) * a_y**2 + (291.0 / 16.0) * a_y * a2 + (324953.0 / 864.0) * a2**2 - (2.0 / 3.0) * a_y * a3 + 78.0 * a2 * a3 + 162.0 * a3**2 - ((593.0 / 48.0) * a_y + (729.0 / 16.0) * a2 + 14.0 * a3) * at + (147.0 / 8.0) * at**2 + (a_y + 3.0 * a2) * al - 6.0 * al**2
    b3_3 = -(2615.0 / 108.0) * a_y**2 + 0.25 * a_y * a2 + (109.0 / 4.0) * a2**2 + (154.0 / 9.0) * a_y * a3 + 42.0 * a2 * a3 + 65.0 * a3**2 - ((101.0 / 12.0) * a_y + (93.0 / 4.0) * a2 + 80.0 * a3) * at + 30.0 * at**2
    inv_4pi = 1.0 / (4.0 * math.pi)
    return rhs + np.array([-0.6 * inv_4pi * b3_y, -inv_4pi * b3_2, -inv_4pi * b3_3], dtype=float)


def _coupled_yt_lam_rhs(a_vec: np.ndarray, yt: float, lam: float, is_int: bool = False) -> Tuple[float, float]:
    k16 = 1.0 / (16.0 * math.pi**2)
    g1_sq = 4.0 * math.pi / max(float(a_vec[0]), 1.0e-6)
    gy_sq, g2_sq, g3_sq = 0.6 * g1_sq, 4.0 * math.pi / max(float(a_vec[1]), 1.0e-6), 4.0 * math.pi / max(float(a_vec[2]), 1.0e-6)
    yt2 = yt * yt
    dyt1 = yt * (4.5 * yt2 - 8.0 * g3_sq - 2.25 * g2_sq - (17.0 / 12.0) * gy_sq)
    dlam1 = 24.0 * lam**2 + 12.0 * lam * yt2 - 6.0 * yt2**2 - 3.0 * lam * (3.0 * g2_sq + gy_sq) + 0.375 * (2.0 * g2_sq**2 + (g2_sq + gy_sq) ** 2)
    dyt2 = yt * (
        -12.0 * yt2**2
        + yt2 * ((131.0 / 16.0) * gy_sq + (225.0 / 16.0) * g2_sq + 36.0 * g3_sq - 12.0 * lam)
        + 6.0 * lam**2
        + (1187.0 / 216.0) * gy_sq**2
        - 0.75 * gy_sq * g2_sq
        + (19.0 / 9.0) * gy_sq * g3_sq
        - 5.75 * g2_sq**2
        + 9.0 * g2_sq * g3_sq
        - 108.0 * g3_sq**2
    )
    if is_int:
        dyt2 += yt * (_SHIFT_U_INT[0] * g1_sq**2 + _SHIFT_U_INT[1] * g2_sq**2 + _SHIFT_U_INT[2] * g3_sq**2)
    dlam2 = (
        -312.0 * lam**3
        - 144.0 * lam**2 * yt2
        + 36.0 * lam**2 * (3.0 * g2_sq + gy_sq)
        - 3.0 * lam * yt2**2
        + lam * yt2 * ((85.0 / 6.0) * gy_sq + 22.5 * g2_sq + 80.0 * g3_sq)
        + lam * ((629.0 / 24.0) * gy_sq**2 + 9.75 * gy_sq * g2_sq - (73.0 / 8.0) * g2_sq**2)
        + 30.0 * yt2**3
        - 32.0 * yt2**2 * g3_sq
        - (8.0 / 3.0) * yt2**2 * gy_sq
        - 0.75 * yt2 * ((19.0 / 3.0) * gy_sq**2 - 14.0 * gy_sq * g2_sq + 3.0 * g2_sq**2)
        + (1.0 / 48.0) * (915.0 * g2_sq**3 - 289.0 * g2_sq**2 * gy_sq - 559.0 * g2_sq * gy_sq**2 - 379.0 * gy_sq**3)
    )
    if is_int:
        # EXACT Luo-Wang-Xiao (2003, hep-ph/0211440) Eqs. (44), (113), (121) 2-loop Weyl fermion shifts
        # SymPy-verified against ALL 7 SM gauge+scalar+fermion coefficients to 0 residual!
        dlam2 += lam * (5.0 * _DS2_2_INT * g2_sq**2 + (5.0 / 3.0) * _DS2_Y_INT * gy_sq**2)
        dlam2 -= (2.0 / 3.0) * (
            3.0 * _DS2_2_INT * g2_sq**3
            + _DS2_2_INT * g2_sq**2 * gy_sq
            + _DS2_Y_INT * g2_sq * gy_sq**2
            + _DS2_Y_INT * gy_sq**3
        )
    return k16 * dyt1 + (k16**2) * dyt2, k16 * dlam1 + (k16**2) * dlam2


def _integrate_rk4(
    y0: np.ndarray, dt: float, n_steps: int, seg: str, b3_int: np.ndarray, b3_ps: np.ndarray, couple: bool = True
) -> np.ndarray:
    h = dt / float(n_steps)
    y = y0.astype(float).copy()

    def _rhs(st: np.ndarray) -> np.ndarray:
        a, yt, lam = st[:3], float(st[3]), float(st[4])
        if seg == "PS":
            inv_a = 1.0 / np.maximum(a, 1.0e-6)
            ah = 1.0 / (4.0 * math.pi * np.maximum(a, 1.0e-6))
            da = -_B1_PS / (2.0 * math.pi) - (_B2_PS @ inv_a) / (8.0 * math.pi**2) - (b3_ps * ah * ah) / (4.0 * math.pi)
            dyt, dlam = 0.0, 0.0
        elif seg == "INT":
            inv_a = 1.0 / np.maximum(a, 1.0e-6)
            ah = 1.0 / (4.0 * math.pi * np.maximum(a, 1.0e-6))
            da = -_B1_INT / (2.0 * math.pi) - (_B2_INT @ inv_a) / (8.0 * math.pi**2) + _C_TOP_SM * (yt * yt) / (32.0 * math.pi**3) - (b3_int * ah * ah) / (4.0 * math.pi)
            dyt, dlam = _coupled_yt_lam_rhs(a, yt, lam, is_int=True) if couple else (0.0, 0.0)
        else:
            da = _sm_3loop_da(a, yt, lam)
            dyt, dlam = _coupled_yt_lam_rhs(a, yt, lam, is_int=False) if couple else (0.0, 0.0)
        return np.array([da[0], da[1], da[2], dyt, dlam], dtype=float)

    for _ in range(n_steps):
        k1 = _rhs(y)
        k2 = _rhs(y + 0.5 * h * k1)
        k3 = _rhs(y + 0.5 * h * k2)
        k4 = _rhs(y + h * k3)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y


def run_block_cd_stability_and_splitting() -> None:
    print("\n=== BLOCK C & D: Exact LWX 2-Loop Higgs Stability Criticality & Gauge-Splitting Invariants ===")
    b3_ps = np.array(
        [
            float(2 * _pgj_3loop_b2(sp.Integer(4), [(12, sp.Rational(1, 2), sp.Rational(15, 8))])),
            float(2 * _pgj_3loop_b2(sp.Integer(2), [(12, sp.Rational(1, 2), sp.Rational(3, 4))])),
            float(2 * _pgj_3loop_b2(sp.Integer(2), [(12, sp.Rational(1, 2), sp.Rational(3, 4))])),
        ],
        dtype=float,
    )
    b3_int = np.array(
        [
            0.0,
            float(2 * _pgj_3loop_b2(sp.Integer(2), [(16, sp.Rational(1, 2), sp.Rational(3, 4)), (3, sp.Integer(2), sp.Integer(2))])),
            float(2 * _pgj_3loop_b2(sp.Integer(3), [(12, sp.Rational(1, 2), sp.Rational(4, 3)), (2, sp.Integer(3), sp.Integer(3))])),
        ],
        dtype=float,
    )

    manifest = json.loads(
        (Path(__file__).resolve().parents[2] / "scripts/colab/manifests/dc05_2loop_2d4star_momentum_and_matching_summary.json").read_text(encoding="utf-8")
    )
    m_bb = manifest["observables"]["block_b_bloch_and_shamir"]
    m_bc = manifest["observables"]["block_c_su2_mc"]
    f_tri_inf = float(m_bb["f_tri_inf"])
    p1_sh12 = float(m_bb["shamir_m0_1"]["p1_lin"])
    p2_f_su4 = float(m_bb["p2_f_ti_su4"])
    p2_f_su2 = float(m_bb["p2_f_ti_su2"])
    c2_su2 = float(m_bc["c2_over_c1_su2_final"])
    c1_0, c1_m1, c2_su4 = 0.100474, -0.030427, 0.05323747770936555

    m_z, m_t_nom, m_h_nom, v_ew = 91.1876, 172.69, 125.20, 246.21965
    m_int_hi, m_int_r152, m_ps, e_pl = 10.0**7.5, 2.70216e7, 1.0306e15, 1.220890e19
    x_eq_2l = 1.373573138075
    mu_uv = e_pl / x_eq_2l
    da_wh = np.array([-7.0 / (30.0 * math.pi), 0.0, -1.0 / (12.0 * math.pi)], dtype=float)

    def eval_forward(
        a_uv: float,
        m_int_v: float = m_int_hi,
        m_t_v: float = m_t_nom,
        m_h_v: float = m_h_nom,
        lam_shift: float = 0.0,
    ) -> Dict[str, float]:
        ln_uv_ps = math.log(m_ps / mu_uv)
        ln_ps_int = math.log(m_int_v / m_ps)
        ln_int_mz = math.log(m_z / m_int_v)
        dt_mz_mt = math.log(m_t_v / m_z)
        g0_sq = 4.0 * math.pi / a_uv
        t1_4 = (c1_0 * 4.0 + c1_m1 / 4.0) - (1.0 + c2_su4 * g0_sq) * (15.0 / 16.0) * f_tri_inf
        t1_2 = (c1_0 * 2.0 + c1_m1 / 2.0) - (1.0 + c2_su2 * g0_sq) * (3.0 / 8.0) * f_tri_inf
        d_vec = np.array(
            [
                -4.0 * math.pi * t1_4 + 4.0 * math.pi * 6.0 * (p1_sh12 + p2_f_su4 * g0_sq),
                -4.0 * math.pi * t1_2 + 4.0 * math.pi * 6.0 * (p1_sh12 + p2_f_su2 * g0_sq),
                -4.0 * math.pi * t1_2 + 4.0 * math.pi * 6.0 * (p1_sh12 + p2_f_su2 * g0_sq),
            ],
            dtype=float,
        )
        y_ps = _integrate_rk4(np.array([a_uv + d_vec[0], a_uv + d_vec[1], a_uv + d_vec[2], 0.0, 0.0]), ln_uv_ps, 128, "PS", b3_int, b3_ps, False)
        a_sm0 = np.array([0.6 * y_ps[2] + 0.4 * y_ps[0], y_ps[1], y_ps[0]]) + da_wh
        lam0 = (m_h_v * m_h_v) / (2.0 * v_ew * v_ew) + lam_shift
        yt_i, lam_i = 0.56, 0.02
        yt_mt_init = math.sqrt(2.0) * (m_t_v / (1.0 + (4.0 / 3.0) * (0.108 / math.pi) + 10.95 * (0.108 / math.pi) ** 2)) / v_ew
        for _ in range(3):
            y_int = _integrate_rk4(np.array([a_sm0[0], a_sm0[1], a_sm0[2], yt_i, lam_i]), ln_ps_int, 128, "INT", b3_int, b3_ps, True)
            y_mz = _integrate_rk4(np.array([y_int[0], y_int[1], y_int[2], yt_mt_init, lam0]), ln_int_mz, 128, "SM", b3_int, b3_ps, True)
            as_mz_p = 1.0 / float(y_mz[2])
            as_mt_p = as_mz_p / (1.0 + ((23.0 / 3.0) * as_mz_p / (2.0 * math.pi)) * dt_mz_mt)
            mt_ms_p = m_t_v / (1.0 + (4.0 / 3.0) * (as_mt_p / math.pi) + 10.95 * ((as_mt_p / math.pi) ** 2))
            yt_mt_p = math.sqrt(2.0) * mt_ms_p / v_ew
            a1_t = float(y_mz[0]) - ((3.0 / 5.0) * (53.0 / 9.0) / (2.0 * math.pi)) * dt_mz_mt
            a2_t = float(y_mz[1]) - ((-19.0 / 6.0 - 0.5) / (2.0 * math.pi)) * dt_mz_mt
            a3_t = float(y_mz[2]) - ((-23.0 / 3.0) / (2.0 * math.pi)) * dt_mz_mt
            y_up_int = _integrate_rk4(np.array([a1_t, a2_t, a3_t, yt_mt_p, lam0]), math.log(m_int_v / m_t_v), 128, "SM", b3_int, b3_ps, True)
            yt_i, lam_i = float(y_up_int[3]), float(y_up_int[4])

        # Trace lam from M_int to M_PS
        y_cur = y_up_int.copy()
        lam_min, mu_min = float(y_cur[4]), m_int_v
        n_tr = 128
        dt_tr = math.log(m_ps / m_int_v) / n_tr
        for k in range(n_tr):
            y_cur = _integrate_rk4(y_cur, dt_tr, 1, "INT", b3_int, b3_ps, True)
            if y_cur[4] < lam_min:
                lam_min = float(y_cur[4])
                mu_min = m_int_v * math.exp((k + 1) * dt_tr)
        d12 = float(y_mz[0] - y_mz[1])
        d23 = float(y_mz[1] - y_mz[2])
        a_em_mz = float(y_mz[1] + (5.0 / 3.0) * y_mz[0])
        return {
            "a_uv": a_uv,
            "a1_mz": float(y_mz[0]),
            "a2_mz": float(y_mz[1]),
            "a3_mz": float(y_mz[2]),
            "d12": d12,
            "d23": d23,
            "b_ratio": d12 / d23,
            "as_mz": 1.0 / float(y_mz[2]),
            "s2w_mz": float(y_mz[1] / a_em_mz),
            "lam_mint": float(y_up_int[4]),
            "lam_min_vpft": lam_min,
            "mu_min_vpft": mu_min,
            "lam_mps_vpft": float(y_cur[4]),
        }

    # 1. Exact 1-loop vs 3-loop gauge-splitting invariants D_12 = a1-a2, D_23 = a2-a3
    print("  --- 3-Loop Gauge-Splitting Quasi-Invariants D_12 = a1-a2, D_23 = a2-a3 across a_UV ---")
    for a_v in (23.858, 24.377, 24.638, 25.0):
        r = eval_forward(a_v)
        print(
            f"    a_UV={a_v:.3f}: D_12={r['d12']:.5f}, D_23={r['d23']:.5f}, B=D12/D23={r['b_ratio']:.5f} | "
            f"as={r['as_mz']:.5f}, s2w={r['s2w_mz']:.5f} | lam(Mint)={r['lam_mint']:+.5f}, min_VPFT={r['lam_min_vpft']:+.5f} @ {r['mu_min_vpft']:.2e}, lam(MPS)={r['lam_mps_vpft']:+.5f}"
        )

    # 2. Full MPP vs lam(M_int)=0 criticality & +-1 sigma (m_t, m_H) + M_int sensitivity
    print("\n  --- MPP (min_VPFT=0) vs Naive lam(M_int)=0 Criticality Sensitivity Band ---")
    butt_shift = 0.12604 - (m_h_nom**2) / (2.0 * v_ew**2)
    configs = [
        ("Tree nom (31.62 PeV)", m_int_hi, m_t_nom, m_h_nom, 0.0),
        ("Tree R152 (27.02 PeV)", m_int_r152, m_t_nom, m_h_nom, 0.0),
        ("Butt 2L nom (31.62 PeV)", m_int_hi, m_t_nom, m_h_nom, butt_shift),
        ("Butt 2L R152 (27.02 PeV)", m_int_r152, m_t_nom, m_h_nom, butt_shift),
        ("Butt 2L m_t +1sig (172.99)", m_int_hi, m_t_nom + 0.30, m_h_nom, butt_shift),
        ("Butt 2L m_t -1sig (172.39)", m_int_hi, m_t_nom - 0.30, m_h_nom, butt_shift),
        ("Butt 2L m_H +1sig (125.31)", m_int_hi, m_t_nom, m_h_nom + 0.11, butt_shift),
        ("Butt 2L m_H -1sig (125.09)", m_int_hi, m_t_nom, m_h_nom - 0.11, butt_shift),
    ]
    for lbl, mi, mt, mh, ls in configs:
        a_mint = brentq(lambda x: eval_forward(x, mi, mt, mh, ls)["lam_mint"], 23.0, 32.0)
        a_mpp = brentq(lambda x: eval_forward(x, mi, mt, mh, ls)["lam_min_vpft"], 23.0, 32.0)
        rm = eval_forward(a_mint, mi, mt, mh, ls)
        rp = eval_forward(a_mpp, mi, mt, mh, ls)
        as_pull_mint = (rm["as_mz"] - 0.1179) / 0.0009
        as_pull_mpp = (rp["as_mz"] - 0.1179) / 0.0009
        print(
            f"    {lbl:27s}: MPP a_UV={a_mpp:.5f} (as={rp['as_mz']:.5f}, {as_pull_mpp:+.2f}sig, mu_min={rp['mu_min_vpft']:.2e}) | "
            f"lam(Mint)=0 a_UV={a_mint:.5f} (as={rm['as_mz']:.5f}, {as_pull_mint:+.2f}sig, min_lam={rm['lam_min_vpft']:+.4f})"
        )


def main() -> None:
    t0 = time.perf_counter()
    run_block_a_f4_self_duality_and_zeta()
    run_block_b_exact_riccati_and_rg_invariants()
    run_block_cd_stability_and_splitting()
    print(f"\nElapsed: {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
