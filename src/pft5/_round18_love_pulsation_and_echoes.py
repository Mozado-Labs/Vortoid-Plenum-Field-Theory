#!/usr/bin/env python
r"""Round 18 Track 18A Deep Drill (`L7.3.3` CERTIFIED_BU + `NG-IV.46` + `L7.3.4` CONDITIONAL_EFT)
==================================================================================================
Standalone, zero-exploratory-import verification script covering:

  Section 1 (`L7.3.3` CERTIFIED_BU + `NG-IV.46`):
    1.1 Symbolic & 3-grid relativistic l=2 Hinderer static tidal equation, exact
        black-hole Love-number nullity k_2^BH === 0, Abel Wronskian / logarithmic
        irregular branch, Hinderer (2008) algebraic matching formula & Kelvin's
        exact Newtonian incompressible limit k_2^Newt = 3/4, `operator_bank`
        cross-check, and 3-grid RK4 (N in {400, 800, 1600}) Schwarzschild
        constant-density interior benchmark (Damour-Nagar 2009 surface jump).
    1.2 Stretched-horizon (rho_* = sqrt(3/2) d_K from L8.1.3) axial l=2
        Regge-Wheeler echo delay law Delta_t_echo ~ 8*M*ln(M/d_K) + c_RW*M,
        `NG-IV.46` no-go (no power-law scaling & exact causal prompt-ringdown
        indistinguishability), `operator_bank` unitary cavity S-matrix check,
        and 3-grid Störmer-Verlet 1+1D Regge-Wheeler PDE evolution with exact
        discrete symplectic energy conservation and Hilbert-envelope echo spacing.

  Section 2 (`L7.3.4` CONDITIONAL_EFT):
    2.1 Self-bound BPS-Skyrme sextic nuclear-droplet barotropic EOS
        eps(p) = eps_surf + p / c_s^2 (c_s^2 = 1.0 causal limit + c_s^2 = 0.6
        cross-check): 2-stage fixed-endpoint 3-grid RK4 (N in {500, 1000, 2000})
        TOV + l=2 Hinderer tidal convergence (p in [3.95, 4.05]).
    2.2 Gravitational mass fold M_max (dM/dp_c = 0), strictly horizonless
        compactness C(M_max) < 0.36 < 4/9, strictly positive Lambda_tidal(M_max)
        (vs. Lambda_BH === 0), and physical hadronic EFT bag scale
        B^(1/4) = 145 MeV (eps_surf = 4*B = 230.13 MeV/fm^3) yielding
        M_max > 2.08 M_sun and 250 < Lambda_1.4 < 800 (GW170817 & NICER).
    2.3 Exact Chandrasekhar (1964) Eq. (58) relativistic radial pulsation
        Sturm-Liouville turning-point theorem: 3-grid finite-volume convergence
        (N_sl in {200, 400, 800}, p_sl in [1.95, 2.05]), positive spectrum on
        p_c < p_c^*, negative unstable mode on p_c > p_c^*, and exact turning
        point |p_c(omega_0^2 = 0) - p_c^*| / p_c^* < 5e-3.

Imports ONLY stdlib, numpy, scipy, sympy, and pft5.operator_bank via the fast
`types.ModuleType("pft5")` dummy-package bypass (ZERO exploratory imports).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import time
import types
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq, minimize_scalar
from scipy.signal import find_peaks, hilbert
import sympy as sp

from . import operator_bank


# =============================================================================
# SHARED EXACT HELPERS
# =============================================================================


def hinderer_k2_numeric(compactness: float, y_plus: float) -> float:
    """Exact Hinderer (2008) / Damour-Nagar (2009) l=2 tidal Love number k_2(C, y_R^+).

    Uses the exact cancellation-free C^5-factored denominator series for C < 0.05 so IEEE-754
    float64 retains full 16-digit accuracy down to C -> 0^+ (avoiding C^1..C^4 cancellation).
    """
    c = float(compactness)
    y = float(y_plus)
    om2c = 1.0 - 2.0 * c
    if c < 0.05:
        # Exact polynomial coefficients of 3*(1-2C)^2*(2 - y + 2C(y - 1)) = a0 + a1*C + a2*C^2 + a3*C^3
        a0 = 3.0 * (2.0 - y)
        a1 = 6.0 * (3.0 * y - 5.0)
        a2 = 12.0 * (4.0 - 3.0 * y)
        a3 = 24.0 * (y - 1.0)
        # den / C^5 = 8*(1+y) + sum_{n=5}^{24} C^{n-5} * sum_{m=0}^3 a_m * (-(2^(n-m))/(n-m))
        den_c5 = 8.0 * (1.0 + y)
        c_pow = 1.0
        for n in range(5, 26):
            term = (
                -a0 * ((2.0 ** n) / n)
                - a1 * ((2.0 ** (n - 1)) / (n - 1))
                - a2 * ((2.0 ** (n - 2)) / (n - 2))
                - a3 * ((2.0 ** (n - 3)) / (n - 3))
            )
            den_c5 += term * c_pow
            c_pow *= c
        num_c5 = (8.0 / 5.0) * (om2c ** 2) * (2.0 + 2.0 * c * (y - 1.0) - y)
        return num_c5 / den_c5
    num = (8.0 / 5.0) * (c ** 5) * (om2c ** 2) * (2.0 + 2.0 * c * (y - 1.0) - y)
    den = (
        2.0 * c * (6.0 - 3.0 * y + 3.0 * c * (5.0 * y - 8.0))
        + 4.0 * (c ** 3) * (13.0 - 11.0 * y + c * (3.0 * y - 2.0) + 2.0 * (c ** 2) * (1.0 + y))
        + 3.0 * (om2c ** 2) * (2.0 - y + 2.0 * c * (y - 1.0)) * math.log(om2c)
    )
    return num / den


def invert_tortoise_schwarzschild_m1(r_star: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact Newton-Halley inversion of r_*(r) = r + 2*ln(r/2 - 1) (M = 1, r > 2).

    Sets y = (r_* - 2)/2 and eps = r/2 - 1 > 0 obeying eps + ln(eps) = y:
      - For y <= -35: eps = e^y directly (zero catastrophic cancellation at r_* = -260).
      - For -35 < y < 0: Newton-Halley in w = ln(eps) on e^w + w = y.
      - For y >= 0: Newton-Halley directly in eps on eps + ln(eps) = y (no exp(w) ULP amplification).

    Returns (r, eps, max_rel_residual).
    """
    rs = np.asarray(r_star, dtype=np.float64)
    y = 0.5 * (rs - 2.0)

    eps = np.empty_like(y)
    w = np.empty_like(y)

    deep_mask = y <= -35.0
    neg_mask = (~deep_mask) & (y < 0.0)
    pos_mask = y >= 0.0

    # Deep near-horizon: e^w < 1e-15 so w = y to machine precision
    w[deep_mask] = y[deep_mask]
    eps[deep_mask] = np.exp(w[deep_mask])

    # Moderate negative y in (-35, 0): Halley in w = ln(eps)
    yn = y[neg_mask]
    wn = yn - np.exp(yn)
    for _ in range(8):
        ew = np.exp(wn)
        g = ew + wn - yn
        gp = ew + 1.0
        wn = wn - g / (gp - 0.5 * g * ew / gp)
    w[neg_mask] = wn
    eps[neg_mask] = np.exp(wn)

    # Non-negative y >= 0: Halley directly in eps on h(eps) = eps + ln(eps) - y = 0
    yp = y[pos_mask]
    ep = np.where(yp > 2.0, yp - np.log(np.maximum(yp, 1.0)), np.maximum(0.567 + 0.5 * yp, 0.5))
    for _ in range(8):
        inv_e = 1.0 / ep
        h = ep + np.log(ep) - yp
        hp = 1.0 + inv_e
        hpp = -(inv_e * inv_e)
        ep = ep - h / (hp - 0.5 * h * hpp / hp)
    eps[pos_mask] = ep
    w[pos_mask] = np.log(ep)

    r = 2.0 * (1.0 + eps)
    # Relative inversion residual |r_*(r) - r_*| / max(1, |r_*|)
    rel_res = np.abs(2.0 * (eps + w) + 2.0 - rs) / np.maximum(1.0, np.abs(rs))
    return r, eps, float(np.max(rel_res))


def regge_wheeler_v_l2_m1(r_star: np.ndarray) -> Tuple[np.ndarray, float]:
    """Evaluate exact axial l=2 Regge-Wheeler potential V_RW(r(r_*)) for M = 1."""
    r, eps, inv_res = invert_tortoise_schwarzschild_m1(r_star)
    # 1 - 2/r = eps / (1 + eps), and 6/r^2 - 6/r^3 = 6*(r - 1)/r^3 = 6*(1 + 2*eps)/r^3
    f_metric = eps / (1.0 + eps)
    v_rw = f_metric * (6.0 * (1.0 + 2.0 * eps) / (r ** 3))
    return v_rw, inv_res


# =============================================================================
# SECTION 1: L7.3.3 CERTIFIED_BU + NG-IV.46
# =============================================================================


def _solve_incompressible_riccati_rk4(compactness: float, n_steps: int, r0: float = 1e-4) -> Tuple[float, float]:
    """Integrate interior l=2 Hinderer Riccati ODE on exact Schwarzschild constant-density star (R=1).

    Uses logarithmic radial coordinate s = ln(r / r0) in [0, ln(1/r0)] so the regular
    singular point 1/r at r=0 is completely desingularized (dy/ds = -(y^2 + F*y + r^2*Q)),
    giving clean O(ds^4) RK4 convergence from exact regular-center Taylor IC y(r0) = 2 + y2*r0^2.
    """
    c = float(compactness)
    rho0 = 3.0 * c / (4.0 * math.pi)
    sq_r = math.sqrt(1.0 - 2.0 * c)
    pc = rho0 * (1.0 - sq_r) / (3.0 * sq_r - 1.0)
    # Regular-center Taylor expansion y(r) = 2 + y2*r^2 + O(r^4), with c_s^{-2} === 0
    y2 = -(4.0 * math.pi / 7.0) * ((1.0 / 3.0) * rho0 + 11.0 * pc)
    y = 2.0 + y2 * (r0 * r0)

    s_max = math.log(1.0 / r0)
    ds = s_max / float(n_steps)

    def rhs(s_val: float, y_val: float) -> float:
        r = r0 * math.exp(s_val)
        r2 = r * r
        f = 1.0 - 2.0 * c * r2
        sq = math.sqrt(f)
        p = rho0 * (sq - sq_r) / (3.0 * sq_r - sq)
        e2lam = 1.0 / f
        # Hinderer/Chandrasekhar metric convention: nu_H' = 2*(m + 4*pi*r^3*p)/(r*(r - 2*m))
        r_dnu_h = 2.0 * (c * r2 + 4.0 * math.pi * r2 * p) / f
        f_coeff = e2lam * (1.0 - 4.0 * math.pi * r2 * (rho0 - p))
        r2_q = e2lam * (4.0 * math.pi * r2 * (5.0 * rho0 + 9.0 * p) - 6.0) - (r_dnu_h * r_dnu_h)
        return -(y_val * y_val + f_coeff * y_val + r2_q)

    s = 0.0
    for _ in range(n_steps):
        k1 = rhs(s, y)
        k2 = rhs(s + 0.5 * ds, y + 0.5 * ds * k1)
        k3 = rhs(s + 0.5 * ds, y + 0.5 * ds * k2)
        k4 = rhs(s + ds, y + ds * k3)
        y += (ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        s += ds

    # Exact Damour-Nagar (2009) surface density jump: Delta y = -4*pi*R^3*rho0/M = -3
    y_plus = y - 3.0
    k2 = hinderer_k2_numeric(c, y_plus)
    return y, k2


def _evolve_rw_1d_verlet(
    r_min: float,
    r_max: float,
    dr: float,
    t_max: float,
    r_init: float = 12.0,
    r_obs: float = 24.0,
    bell_halfwidth: float = 5.0,
    sample_stride: int = 1,
) -> Dict[str, Any]:
    """Evolve 1+1D axial l=2 Regge-Wheeler PDE u_tt - u_{r_*r_*} + V_RW(r(r_*)) u = 0
    using vectorized Störmer-Verlet leapfrog with Dirichlet boundaries u(r_min)=u(r_max)=0.
    """
    dt = 0.5 * dr
    k_min = int(round(r_min / dr))
    k_max = int(round(r_max / dr))
    n_x = k_max - k_min + 1
    n_t = int(round(t_max / dt))
    # Construct via exact integer indices so wall & BH grids are bit-for-bit identical on overlap
    r_grid = np.arange(k_min, k_max + 1, dtype=np.float64) * dr
    v_grid, inv_res = regge_wheeler_v_l2_m1(r_grid)

    idx_obs = int(round(r_obs / dr)) - k_min
    assert abs(r_grid[idx_obs] - r_obs) < 1e-12, f"Observer not on grid: {r_grid[idx_obs]} vs {r_obs}"

    # Smooth compactly supported C^7 cosine-bell IC: u(r_*, 0) = cos^8(pi*(r_* - r_init)/(2*W)), u_t = 0
    xi = (r_grid - r_init) / bell_halfwidth
    u_prev = np.where(np.abs(xi) < 1.0, np.cos(0.5 * math.pi * xi) ** 8, 0.0)
    u_prev[0] = 0.0
    u_prev[-1] = 0.0

    cfl2 = (dt / dr) ** 2
    dt2_v = (dt * dt) * v_grid[1:-1]
    c_mid = 2.0 - 2.0 * cfl2 - dt2_v
    inv_dr2 = 1.0 / (dr * dr)
    inv_dt2 = 1.0 / (dt * dt)

    # Exact 2nd-order time-symmetric Taylor startup for u^1
    u_curr = np.zeros_like(u_prev)
    u_curr[1:-1] = 0.5 * (c_mid * u_prev[1:-1] + cfl2 * (u_prev[2:] + u_prev[:-2]))

    def symplectic_energy(ua: np.ndarray, ub: np.ndarray) -> float:
        """Exact conserved discrete Störmer-Verlet energy E^{n+1/2}."""
        du_t = ub[1:-1] - ua[1:-1]
        ke = inv_dt2 * float(np.dot(du_t, du_t))
        da_x = ua[1:] - ua[:-1]
        db_x = ub[1:] - ub[:-1]
        grad = inv_dr2 * float(np.dot(da_x, db_x))
        pot = float(np.dot(v_grid[1:-1] * ua[1:-1], ub[1:-1]))
        return 0.5 * dr * (ke + grad + pot)

    e0 = symplectic_energy(u_prev, u_curr)
    max_e_drift = 0.0

    n_samples = (n_t // sample_stride) + 1
    t_hist = np.empty(n_samples, dtype=np.float64)
    u_obs_hist = np.empty(n_samples, dtype=np.float64)
    t_hist[0] = 0.0
    u_obs_hist[0] = u_prev[idx_obs]
    s_idx = 1
    if sample_stride == 1:
        t_hist[1] = dt
        u_obs_hist[1] = u_curr[idx_obs]
        s_idx = 2

    u_next = np.zeros_like(u_prev)
    tmp = np.empty(n_x - 2, dtype=np.float64)
    check_every = max(1, n_t // 40)

    for step in range(1, n_t):
        # Fast in-place vectorized interior leapfrog update (zero extra heap allocations)
        np.add(u_curr[2:], u_curr[:-2], out=tmp)
        tmp *= cfl2
        np.multiply(c_mid, u_curr[1:-1], out=u_next[1:-1])
        u_next[1:-1] += tmp
        u_next[1:-1] -= u_prev[1:-1]
        u_prev, u_curr, u_next = u_curr, u_next, u_prev
        n_cur = step + 1
        if n_cur % sample_stride == 0:
            t_hist[s_idx] = n_cur * dt
            u_obs_hist[s_idx] = u_curr[idx_obs]
            s_idx += 1
        if n_cur % check_every == 0 or n_cur == n_t:
            e_cur = symplectic_energy(u_prev, u_curr)
            drift = abs(e_cur - e0) / max(abs(e0), 1e-30)
            if drift > max_e_drift:
                max_e_drift = drift

    return {
        "dr": dr,
        "dt": dt,
        "n_x": n_x,
        "n_t": n_t,
        "inv_res": inv_res,
        "energy_0": e0,
        "max_rel_energy_drift": max_e_drift,
        "t": t_hist[:s_idx],
        "u_obs": u_obs_hist[:s_idx],
    }


def section1_hinderer_love_bh_nullity_and_echoes() -> Dict[str, Any]:
    """Execute Section 1 (`L7.3.3` CERTIFIED_BU + `NG-IV.46`) symbolic & 3-grid numerical proofs."""
    t0 = time.perf_counter()

    # -------------------------------------------------------------------------
    # 1.1 Symbolic l=2 Hinderer ODE, k_2^BH === 0, Abel Wronskian, & Kelvin 3/4
    # -------------------------------------------------------------------------
    r, M, C, y = sp.symbols("r M C y", positive=True)
    y_sym = sp.Symbol("y_sym", real=True)
    # Exterior Schwarzschild static l=2 Hinderer ODE coefficients
    P_ext = 2 * (r - M) / (r * (r - 2 * M))
    Q_ext = -(6 / (r * (r - 2 * M)) + 4 * M ** 2 / (r ** 2 * (r - 2 * M) ** 2))

    H_reg = r * (r - 2 * M)
    ode_res_reg = sp.simplify(sp.diff(H_reg, r, 2) + P_ext * sp.diff(H_reg, r) + Q_ext * H_reg)
    assert ode_res_reg == 0, f"H_reg ODE residual nonzero: {ode_res_reg}"

    # Verify zero r^-3 multipole tail in H_reg(r) -> k_2^BH === 0
    z = sp.Symbol("z", positive=True)  # z = 1/r
    h_reg_inf = sp.expand(H_reg.subs(r, 1 / z))
    coeff_r_minus3_reg = sp.simplify(sp.series(h_reg_inf, z, 0, 5).coeff(z, 3))
    assert coeff_r_minus3_reg == 0, f"H_reg r^-3 coeff nonzero: {coeff_r_minus3_reg}"

    # Abel Wronskian W(r) = C_W / (r*(r - 2*M))
    W_abel = 1 / (r * (r - 2 * M))
    abel_res = sp.simplify(sp.diff(W_abel, r) + P_ext * W_abel)
    assert abel_res == 0, f"Abel Wronskian ODE residual nonzero: {abel_res}"

    # Linearly independent r^-3-carrying branch H_irr via reduction of order
    # Integrand: 1 / (r*(r - 2*M) * H_reg^2) = 1 / (r^3 * (r - 2*M)^3)
    integrand = sp.apart(1 / (r ** 3 * (r - 2 * M) ** 3), r)
    # Explicit exact antiderivative on r > 2*M (log(r - 2M) - log(r) = log(1 - 2M/r))
    H_irr_raw = sp.integrate(integrand, r)
    # Rewrite log(r - 2*M) - log(r) cleanly as log(1 - 2*M/r) for r > 2*M
    log_hor = sp.Symbol("log_hor")
    H_irr_tagged = sp.expand(H_reg * H_irr_raw.subs(sp.log(r - 2 * M), sp.log(r) + log_hor))
    assert sp.simplify(H_irr_tagged.coeff(sp.log(r))) == 0, "Unexpected residual log(r) in H_irr!"
    log_coeff_irr = sp.factor(H_irr_tagged.coeff(log_hor))
    H_irr = H_irr_tagged.subs(log_hor, sp.log(1 - 2 * M / r))
    ode_res_irr = sp.simplify(sp.diff(H_irr, r, 2) + P_ext * sp.diff(H_irr, r) + Q_ext * H_irr)
    assert ode_res_irr == 0, f"H_irr ODE residual nonzero: {ode_res_irr}"

    # Verify Wronskian(H_reg, H_irr) === 1 / (r*(r - 2*M))
    wronskian_res = sp.simplify(H_reg * sp.diff(H_irr, r) - sp.diff(H_reg, r) * H_irr - W_abel)
    assert wronskian_res == 0, f"Wronskian check failed: {wronskian_res}"

    # Verify H_irr has non-zero r^-3 multipole tail at infinity AND log(1 - 2M/r) singularity at r -> 2M^+
    h_irr_inf_series = sp.series(H_irr.subs(r, 1 / z), z, 0, 5).removeO()
    coeff_r_minus3_irr = sp.simplify(sp.expand(h_irr_inf_series).coeff(z, 3))
    assert coeff_r_minus3_irr == sp.Rational(-1, 5), f"Unexpected H_irr r^-3 coeff: {coeff_r_minus3_irr}"
    assert log_coeff_irr != 0, "H_irr missing log(1 - 2M/r) horizon singularity!"
    log_coeff_expected = sp.Rational(3, 16) * r * (r - 2 * M) / M ** 5
    assert sp.simplify(log_coeff_irr - log_coeff_expected) == 0, f"Unexpected log coeff: {log_coeff_irr}"

    # Hinderer (2008) exact algebraic matching formula k_2(C, y)
    num_k2 = (
        sp.Rational(8, 5)
        * C ** 5
        * (1 - 2 * C) ** 2
        * (2 + 2 * C * (y_sym - 1) - y_sym)
    )
    den_k2 = (
        2 * C * (6 - 3 * y_sym + 3 * C * (5 * y_sym - 8))
        + 4 * C ** 3 * (13 - 11 * y_sym + C * (3 * y_sym - 2) + 2 * C ** 2 * (1 + y_sym))
        + 3 * (1 - 2 * C) ** 2 * (2 - y_sym + 2 * C * (y_sym - 1)) * sp.log(1 - 2 * C)
    )
    # Exact symbolic Taylor expansion of log(1 - 2*C) through O(C^7) gives fast exact C -> 0^+ limit & 1PN term
    log_series = sum(-sp.Rational(2 ** k, k) * C ** k for k in range(1, 8))
    den_poly = sp.expand(den_k2.subs(sp.log(1 - 2 * C), log_series))
    # Verify exact cancellation of C^1..C^4 in denominator
    for deg in range(5):
        assert sp.simplify(den_poly.coeff(C, deg)) == 0, f"Denominator C^{deg} failed to cancel!"
    den_c5 = sp.simplify(den_poly.coeff(C, 5))
    num_c5 = sp.simplify(sp.expand(num_k2).coeff(C, 5))
    k2_newt = sp.simplify(num_c5 / den_c5)
    k2_newt_expected = (2 - y_sym) / (2 * (3 + y_sym))
    k2_newt_res = sp.simplify(k2_newt - k2_newt_expected)
    assert k2_newt_res == 0, f"Newtonian k_2 limit mismatch: {k2_newt}"

    # Kelvin exact incompressible star limit: y_R^- = 2, jump Delta y = -3 -> y_R^+ = -1
    k2_kelvin = sp.simplify(k2_newt.subs(y_sym, -1))
    assert sp.simplify(k2_kelvin - sp.Rational(3, 4)) == 0, f"Kelvin k_2 mismatch: {k2_kelvin}"

    # Exact 1PN fixed-y=-1 expansion check: k_2(C, y=-1) = 3/4 - (35/8)*C + O(C^2)
    num_m1 = sp.expand(num_k2.subs(y_sym, -1))
    den_m1 = sp.expand(den_poly.subs(y_sym, -1))
    a0 = sp.Rational(num_m1.coeff(C, 5), den_m1.coeff(C, 5))
    a1 = sp.simplify((num_m1.coeff(C, 6) - a0 * den_m1.coeff(C, 6)) / den_m1.coeff(C, 5))
    assert a0 == sp.Rational(3, 4) and a1 == sp.Rational(-35, 8), f"Unexpected 1PN k2(C,-1): {a0} + {a1}*C"

    # Exact 1PN Damour-Nagar (2009) incompressible star expansion with interior y_R^+ = -1 - C/7 + O(C^2):
    # k_2^incomp(C) = 3/4 - (30/7)*C + O(C^2) = (3/4)*(1 - (40/7)*C + O(C^2))
    num_incomp_1pn = sp.expand(num_k2.subs(y_sym, -1 - sp.Rational(1, 7) * C))
    den_incomp_1pn = sp.expand(den_poly.subs(y_sym, -1 - sp.Rational(1, 7) * C))
    b0 = sp.Rational(num_incomp_1pn.coeff(C, 5), den_incomp_1pn.coeff(C, 5))
    b1 = sp.simplify((num_incomp_1pn.coeff(C, 6) - b0 * den_incomp_1pn.coeff(C, 6)) / den_incomp_1pn.coeff(C, 5))
    incomp_1pn_res = sp.simplify(b1 - sp.Rational(-30, 7))
    assert b0 == sp.Rational(3, 4) and incomp_1pn_res == 0, f"Unexpected 1PN k2^incomp: {b0} + {b1}*C"

    # Cross-check against operator_bank.hinderer_tidal_schwarzschild_2(r_over_m, ell=2)
    op_bank_hinderer_max_err = 0.0
    for r_rat in (sp.Rational(5, 2), sp.Integer(4), sp.Rational(15, 2), sp.Integer(20)):
        r_val = float(r_rat)
        mat_ob = operator_bank.hinderer_tidal_schwarzschild_2(r_over_m=r_val, ell=2)
        p_val = float(P_ext.subs({M: 1, r: r_rat}))
        q_val = float(Q_ext.subs({M: 1, r: r_rat}))
        mat_sym = np.array([[0.0, 1.0], [-q_val, -p_val]], dtype=complex)
        err_mat = float(np.max(np.abs(mat_ob - mat_sym)) / max(1.0, float(np.max(np.abs(mat_sym)))))
        # Also verify H_reg'(r), H_reg''(r) satisfy d/dr (H_reg, H_reg')^T = mat_ob @ (H_reg, H_reg')^T
        vec = np.array([r_val * (r_val - 2.0), 2.0 * r_val - 2.0], dtype=complex)
        dvec = np.array([2.0 * r_val - 2.0, 2.0], dtype=complex)
        err_flow = float(np.linalg.norm(dvec - mat_ob @ vec) / np.linalg.norm(dvec))
        op_bank_hinderer_max_err = max(op_bank_hinderer_max_err, err_mat, err_flow)
    assert op_bank_hinderer_max_err < 1e-15, f"operator_bank Hinderer mismatch: {op_bank_hinderer_max_err}"

    # 3-Grid RK4 refinement study on exact Schwarzschild incompressible star at C = 0.25
    incomp_grids = (400, 800, 1600)
    incomp_conv_runs = [_solve_incompressible_riccati_rk4(0.25, n) for n in incomp_grids]
    y_e1 = abs(incomp_conv_runs[0][0] - incomp_conv_runs[1][0])
    y_e2 = abs(incomp_conv_runs[1][0] - incomp_conv_runs[2][0])
    k2_e1 = abs(incomp_conv_runs[0][1] - incomp_conv_runs[1][1])
    k2_e2 = abs(incomp_conv_runs[1][1] - incomp_conv_runs[2][1])
    p_rk4_incomp_y = math.log2(y_e1 / y_e2)
    p_rk4_incomp_k2 = math.log2(k2_e1 / k2_e2)
    assert 3.95 <= p_rk4_incomp_y <= 4.05, f"Incomp RK4 y order out of bounds: {p_rk4_incomp_y}"
    assert 3.95 <= p_rk4_incomp_k2 <= 4.05, f"Incomp RK4 k2 order out of bounds: {p_rk4_incomp_k2}"

    # Compactness sweep across C in {0.001, 0.01, 0.02, 0.10, 0.20, 0.30, 0.40, 0.43} (below Buchdahl 4/9)
    c_sweep = (0.001, 0.01, 0.02, 0.10, 0.20, 0.30, 0.40, 0.43)
    incomp_table: Dict[float, Dict[str, float]] = {}
    for c_val in c_sweep:
        ym, k2_val = _solve_incompressible_riccati_rk4(c_val, 1600)
        incomp_table[c_val] = {"y_minus": ym, "y_plus": ym - 3.0, "k2": k2_val}

    # Exact Newtonian & 1PN Damour-Nagar (2009) check: k_2^incomp(C) = (3/4)*(1 - (40/7)*C + O(C^2))
    # At C=0.001: exact GR k2 = 0.7457227 vs 1PN (3/4)*(1 - (40/7)*0.001) = 0.7457143 (err ~ 8.4e-6 = O(C^2))!
    k2_0001 = incomp_table[0.001]["k2"]
    k2_001 = incomp_table[0.01]["k2"]
    dn_1pn_0001 = 0.75 * (1.0 - (40.0 / 7.0) * 0.001)
    assert abs(k2_001 - 0.75) < 0.05, f"k2(0.01) not within 0.05 of 3/4: {k2_001}"
    assert abs(k2_0001 - dn_1pn_0001) < 2e-5, f"k2(0.001) mismatches exact 40/7 1PN: {k2_0001} vs {dn_1pn_0001}"

    k2_seq = [incomp_table[cv]["k2"] for cv in (0.43, 0.40, 0.30, 0.20, 0.10, 0.02, 0.01, 0.001)]
    assert 0.0 < k2_seq[0] and k2_seq[-1] < 0.75
    assert all(k2_seq[i] < k2_seq[i + 1] for i in range(len(k2_seq) - 1)), f"Non-monotone k2: {k2_seq}"

    # -------------------------------------------------------------------------
    # 1.2 Stretched-Horizon Echo Delay Law, NG-IV.46, & 3-Grid 1+1D RW PDE
    # -------------------------------------------------------------------------
    d_K, delta_r = sp.symbols("d_K delta_r", positive=True)
    V_rw_sym = (1 - 2 * M / r) * (6 / r ** 2 - 6 * M / r ** 3)
    dV_dr = sp.factor(sp.diff(V_rw_sym, r))
    # Exact stationary points satisfy 2*r^2 - 9*M*r + 8*M^2 = 0 -> unique outer peak (9 + sqrt(17))/4 * M
    r_peak_sym = (9 + sp.sqrt(17)) * M / 4
    dV_at_peak = sp.simplify(dV_dr.subs(r, r_peak_sym))
    d2V_at_peak = sp.simplify(sp.diff(V_rw_sym, r, 2).subs(r, r_peak_sym))
    assert dV_at_peak == 0, f"V_RW'(r_peak) nonzero: {dV_at_peak}"
    assert float(d2V_at_peak.subs(M, 1)) < 0.0, "r_peak is not a local maximum!"

    # Proper radial distance rho(delta_r) = int_{2M}^{2M+delta_r} dr / sqrt(1 - 2M/r)
    x_int = sp.Symbol("x_int", positive=True)
    # Leading expansion of integrand sqrt((2M + x)/x) = sqrt(2M/x) + sqrt(x)/(2*sqrt(2M)) + ...
    integrand_rho = sp.sqrt((2 * M + x_int) / x_int)
    rho_lead = sp.integrate(sp.sqrt(2 * M / x_int), (x_int, 0, delta_r))
    rho_star = sp.sqrt(sp.Rational(3, 2)) * d_K
    delta_r_sol = sp.solve(sp.Eq(rho_lead, rho_star), delta_r)[0]
    assert sp.simplify(delta_r_sol - sp.Rational(3, 16) * d_K ** 2 / M) == 0, f"delta_r mismatch: {delta_r_sol}"

    # Exact leading tortoise echo delay Delta_t_echo = 2 * (r_*(r_peak) - r_*(2M + delta_r))
    r_star_peak = r_peak_sym + 2 * M * sp.log(r_peak_sym / (2 * M) - 1)
    r_star_wall_lead = 2 * M + 2 * M * sp.log(delta_r_sol / (2 * M))
    dt_echo_lead = sp.simplify(2 * (r_star_peak - r_star_wall_lead))

    # Verify exact logarithmic law Delta_t_echo = 8*M*ln(M/d_K) + c_RW*M (0 SymPy residual)
    c_rw_sym = (
        8 * sp.log(4 * sp.sqrt(2) / sp.sqrt(3))
        + 2 * ((1 + sp.sqrt(17)) / 4 + 2 * sp.log((1 + sp.sqrt(17)) / 8))
    )
    dt_echo_expected = 8 * M * sp.log(M / d_K) + c_rw_sym * M
    dt_echo_res = sp.simplify(sp.expand_log(dt_echo_lead - dt_echo_expected, force=True))
    assert dt_echo_res == 0, f"Echo delay symbolic residual nonzero: {dt_echo_res}"

    # Numerical physical echo delay at d_K = 1.2413 l_Pl for M = 30 M_sun and M = 62 M_sun (GW150914)
    g_msun_c2_m = 1476.625038  # G M_sun / c^2 in meters
    g_msun_c3_s = 4.925490947e-6  # G M_sun / c^3 in seconds
    l_pl_m = 1.616255e-35
    d_k_m = 1.2413 * l_pl_m
    c_rw_val = float(c_rw_sym.evalf())
    r_peak_m1 = float(r_peak_sym.subs(M, 1).evalf())
    r_star_peak_m1 = float(r_star_peak.subs(M, 1).evalf())

    def echo_delay_seconds(m_solar: float) -> float:
        rg_m = m_solar * g_msun_c2_m
        tg_s = m_solar * g_msun_c3_s
        return tg_s * (8.0 * math.log(rg_m / d_k_m) + c_rw_val)

    dt_echo_30msun_s = echo_delay_seconds(30.0)
    dt_echo_62msun_s = echo_delay_seconds(62.0)

    # Cross-check operator_bank.remnant_unitary_cavity_scatter_2(omega) unitarity < 1e-15
    op_bank_scatter_max_err = 0.0
    for w_val in (0.15, 0.35, 0.72, 1.40):
        s_mat = operator_bank.remnant_unitary_cavity_scatter_2(omega=w_val, v_bar=0.12, delta_r_star=18.0)
        u_err = float(np.max(np.abs(s_mat.conj().T @ s_mat - np.eye(2))))
        det_err = abs(abs(complex(np.linalg.det(s_mat))) - 1.0)
        op_bank_scatter_max_err = max(op_bank_scatter_max_err, u_err, det_err)
    assert op_bank_scatter_max_err < 1e-15, f"Unitary cavity S-matrix err: {op_bank_scatter_max_err}"

    # 3-Grid 1+1D Axial l=2 Regge-Wheeler PDE + BH causal reference
    r_wall = -30.0
    l_box = 260.0
    t_max = 220.0
    r_init = 12.0
    r_obs = 24.0
    bell_w = 4.0

    # Strides chosen so all 3 grids sample on the exact coarsest time grid dt_coarse = 0.05
    run_coarse = _evolve_rw_1d_verlet(r_wall, l_box, dr=0.10, t_max=t_max, r_init=r_init, r_obs=r_obs, bell_halfwidth=bell_w, sample_stride=1)
    run_mid = _evolve_rw_1d_verlet(r_wall, l_box, dr=0.05, t_max=t_max, r_init=r_init, r_obs=r_obs, bell_halfwidth=bell_w, sample_stride=2)
    run_fine = _evolve_rw_1d_verlet(r_wall, l_box, dr=0.025, t_max=t_max, r_init=r_init, r_obs=r_obs, bell_halfwidth=bell_w, sample_stride=4)
    run_bh = _evolve_rw_1d_verlet(-260.0, l_box, dr=0.05, t_max=t_max, r_init=r_init, r_obs=r_obs, bell_halfwidth=bell_w, sample_stride=2)

    max_tortoise_inv_res = max(run_coarse["inv_res"], run_mid["inv_res"], run_fine["inv_res"], run_bh["inv_res"])
    assert max_tortoise_inv_res < 1e-14, f"Tortoise inversion residual too large: {max_tortoise_inv_res}"

    max_energy_drift = max(
        run_coarse["max_rel_energy_drift"],
        run_mid["max_rel_energy_drift"],
        run_fine["max_rel_energy_drift"],
        run_bh["max_rel_energy_drift"],
    )
    assert max_energy_drift < 1e-11, f"Symplectic energy drift exceeded 1e-11: {max_energy_drift}"

    # Causal prompt-ringdown indistinguishability (NG-IV.46)
    t_causal_cutoff = (r_init - r_wall) + (r_obs - r_wall) - 10.0  # 86.0
    causal_mask = run_mid["t"] <= t_causal_cutoff + 1e-12
    causal_diff = float(np.max(np.abs(run_mid["u_obs"][causal_mask] - run_bh["u_obs"][causal_mask])))
    assert causal_diff < 1e-14, f"Causal prompt-ringdown violated: {causal_diff}"

    # 3-grid 2nd-order convergence on L2 norm of observer waveform u_wall(r_obs, t) over [0, 220.0]
    assert np.allclose(run_coarse["t"], run_mid["t"], atol=1e-12)
    assert np.allclose(run_mid["t"], run_fine["t"], atol=1e-12)
    dt_common = float(run_coarse["t"][1] - run_coarse["t"][0])
    l2_cm = math.sqrt(dt_common * float(np.sum((run_coarse["u_obs"] - run_mid["u_obs"]) ** 2)))
    l2_mf = math.sqrt(dt_common * float(np.sum((run_mid["u_obs"] - run_fine["u_obs"]) ** 2)))
    p_rw_wave = math.log2(l2_cm / l2_mf)
    assert 1.95 <= p_rw_wave <= 2.05, f"RW 1+1D PDE convergence order out of bounds: {p_rw_wave}"

    # Detect post-ringdown echo bursts on Hilbert envelope of fine waveform
    t_arr = run_fine["t"]
    env_wall = np.abs(hilbert(run_fine["u_obs"]))
    # Subtract BH waveform on mid grid to isolate pure echo train cleanly
    echo_only_env = np.abs(hilbert(run_mid["u_obs"] - run_bh["u_obs"]))
    # Asymptotic geometric cavity round-trip delay 2*(r_*(r_peak) - r_wall)
    expected_echo_spacing = 2.0 * (r_star_peak_m1 - r_wall)

    # Search post-causal region t > 85.0 for distinct echo peaks separated by at least 40.0
    post_mask = t_arr >= 85.0
    t_post = t_arr[post_mask]
    env_post = env_wall[post_mask]
    min_dist_idx = int(round(40.0 / dt_common))
    peak_idx, _ = find_peaks(env_post, distance=min_dist_idx, height=0.05 * float(np.max(env_post)))
    echo_times = [float(t_post[i]) for i in peak_idx]
    assert len(echo_times) >= 2, f"Expected >= 2 post-ringdown echoes, found {echo_times}"
    measured_echo_spacing = echo_times[1] - echo_times[0]
    wigner_dwell_m30 = measured_echo_spacing - expected_echo_spacing

    # Fast 2-wall cavity-depth slope check (r_wall = -30.0 vs -45.0 on same dr = 0.10 grid) separating
    # the exact geometric cavity round-trip 2*Delta|r_wall| = 30.0 from the constant O(2/omega_I)
    # QNM-barrier Wigner reflection dwell time (~22 M, absorbed into c_RW*M for M/d_K >> 1).
    run_w45 = _evolve_rw_1d_verlet(-45.0, l_box, dr=0.10, t_max=295.0, r_init=r_init, r_obs=r_obs, bell_halfwidth=bell_w, sample_stride=1)
    run_bh_c = _evolve_rw_1d_verlet(-260.0, l_box, dr=0.10, t_max=295.0, r_init=r_init, r_obs=r_obs, bell_halfwidth=bell_w, sample_stride=1)
    t45 = run_w45["t"]
    env45 = np.abs(hilbert(run_w45["u_obs"] - run_bh_c["u_obs"]))
    m45_1 = (t45 >= 115.0) & (t45 <= 155.0)
    m45_2 = (t45 >= 210.0) & (t45 <= 285.0)
    t45_e1 = float(t45[m45_1][int(np.argmax(env45[m45_1]))])
    t45_e2 = float(t45[m45_2][int(np.argmax(env45[m45_2]))])
    dt_echo_w45 = t45_e2 - t45_e1
    # Same dr = 0.10 grid for r_wall = -30.0 (zero grid-dispersion mismatch)
    n_c = len(run_coarse["t"])
    env30_c = np.abs(hilbert(run_coarse["u_obs"] - run_bh_c["u_obs"][:n_c]))
    t30 = run_coarse["t"]
    m30_1 = (t30 >= 85.0) & (t30 <= 125.0)
    m30_2 = (t30 >= 155.0) & (t30 <= 215.0)
    t30_e1 = float(t30[m30_1][int(np.argmax(env30_c[m30_1]))])
    t30_e2 = float(t30[m30_2][int(np.argmax(env30_c[m30_2]))])
    dt_echo_w30 = t30_e2 - t30_e1
    delta_geom_2wall = 2.0 * (45.0 - 30.0)  # 30.0 exact
    echo1_shift_rel_err = abs((t45_e1 - t30_e1) - delta_geom_2wall) / delta_geom_2wall
    cavity_slope_measured = (dt_echo_w45 - dt_echo_w30) / delta_geom_2wall
    echo_spacing_slope_rel_err = abs(cavity_slope_measured - 1.0)
    assert echo1_shift_rel_err < 0.02, f"Echo-1 wall-shift mismatch: {t45_e1 - t30_e1} vs {delta_geom_2wall}"
    assert echo_spacing_slope_rel_err < 0.05, (
        f"2-wall cavity round-trip slope mismatch: {cavity_slope_measured:.4f} (rel_err={echo_spacing_slope_rel_err:.4f})"
    )

    return {
        "runtime_s": time.perf_counter() - t0,
        "section_1_1": {
            "ode_res_reg": int(ode_res_reg),
            "ode_res_irr": int(ode_res_irr),
            "abel_res": int(abel_res),
            "wronskian_res": int(wronskian_res),
            "H_reg_r_minus3_coeff": int(coeff_r_minus3_reg),
            "H_irr_r_minus3_coeff": str(coeff_r_minus3_irr),
            "H_irr_log_coeff": str(log_coeff_irr),
            "k2_newt_res": int(k2_newt_res),
            "k2_kelvin_exact": str(k2_kelvin),
            "incomp_1pn_sympy_res": int(incomp_1pn_res),
            "op_bank_hinderer_max_err": op_bank_hinderer_max_err,
            "p_rk4_incomp_y_at_C025": p_rk4_incomp_y,
            "p_rk4_incomp_k2_at_C025": p_rk4_incomp_k2,
            "incomp_table": incomp_table,
            "k2_0001_1pn_damour_nagar_err": abs(k2_0001 - dn_1pn_0001),
        },
        "section_1_2": {
            "r_peak_exact": str(r_peak_sym),
            "r_peak_over_M": r_peak_m1,
            "r_star_peak_over_M": r_star_peak_m1,
            "dV_at_peak": int(dV_at_peak),
            "delta_r_exact": str(delta_r_sol),
            "dt_echo_sympy_res": int(dt_echo_res),
            "c_RW": c_rw_val,
            "dt_echo_30Msun_s": dt_echo_30msun_s,
            "dt_echo_62Msun_s": dt_echo_62msun_s,
            "op_bank_scatter_unitarity_err": op_bank_scatter_max_err,
            "max_tortoise_inv_res": max_tortoise_inv_res,
            "max_rel_energy_drift": max_energy_drift,
            "causal_prompt_max_diff": causal_diff,
            "t_causal_cutoff": t_causal_cutoff,
            "p_rw_wave": p_rw_wave,
            "l2_err_coarse_mid": l2_cm,
            "l2_err_mid_fine": l2_mf,
            "echo_times": echo_times,
            "echo_only_peak_env": float(np.max(echo_only_env[post_mask])),
            "expected_echo_spacing": expected_echo_spacing,
            "measured_echo_spacing": measured_echo_spacing,
            "wigner_dwell_m30": wigner_dwell_m30,
            "t30_e1": t30_e1,
            "t30_e2": t30_e2,
            "t45_e1": t45_e1,
            "t45_e2": t45_e2,
            "echo1_shift_rel_err": echo1_shift_rel_err,
            "cavity_slope_measured": cavity_slope_measured,
            "echo_spacing_slope_rel_err": echo_spacing_slope_rel_err,
        },
    }


# =============================================================================
# SECTION 2: L7.3.4 CONDITIONAL_EFT — BPS-SKYRME TOV FOLD, PULSATION, & LOVE
# =============================================================================


def _solve_bps_skyrme_tov_2stage(
    pc: float,
    cs2: float = 1.0,
    n_steps: int = 1000,
    r0: float = 1e-4,
    eps_surf: float = 1.0,
) -> Dict[str, float]:
    """2-stage fixed-endpoint RK4 integrator for self-bound BPS-Skyrme TOV + l=2 Hinderer ODE.

    EOS: eps(p) = eps_surf + p / cs2, exact surface at p(R) = 0 with density jump eps_surf.
    Stage 1 (N/2 steps): s = ln(r / r0) in [0, ln(r_match / r0)] (desingularizes 1/r stiffness).
    Stage 2 (N/2 steps): p in [p(r_match), 0] (hits p(R) === 0 identically with zero remainder jitter).
    """
    ec = eps_surf + pc / cs2
    # Analytic regular-center curvature alpha = (2*pi/3)*(ec + pc)*(ec + 3*pc)
    alpha_c = (2.0 * math.pi / 3.0) * (ec + pc) * (ec + 3.0 * pc)
    r_est = math.sqrt(pc / alpha_c)
    # Fixed matching radius (independent of n_steps) well inside star where p ~ 0.85*pc > 0
    r_match = min(0.05, 0.35 * r_est)
    assert r_match > 5.0 * r0, f"r_match={r_match} too close to r0={r0}"

    # Exact O(r0^2) regular-center Taylor IC (O(r0^4) = 10^-16)
    r0_2 = r0 * r0
    m_init = (4.0 * math.pi / 3.0) * ec * (r0_2 * r0)
    p_init = pc - alpha_c * r0_2
    # MTW metric convention: ds^2 = -e^{2*nu} dt^2 + e^{2*lam} dr^2 + r^2 dOmega^2
    # nu'(r) = (m + 4*pi*r^3*p)/(r*(r - 2*m))
    nu_init = (2.0 * math.pi / 3.0) * (ec + 3.0 * pc) * r0_2
    y2 = -(4.0 * math.pi / 7.0) * ((1.0 / 3.0) * ec + 11.0 * pc + (ec + pc) / cs2)
    y_init = 2.0 + y2 * r0_2

    inv_cs2 = 1.0 / cs2
    four_pi = 4.0 * math.pi

    def rhs_s(s_val: float, mv: float, pv: float, yv: float) -> Tuple[float, float, float]:
        r = r0 * math.exp(s_val)
        r2 = r * r
        r3 = r2 * r
        ev = eps_surf + pv * inv_cs2
        f_met = r - 2.0 * mv
        e2l = r / f_met
        r_dnu = (mv + four_pi * r3 * pv) / f_met
        dm = four_pi * r3 * ev
        dp = -(ev + pv) * r_dnu
        f_coeff = e2l * (1.0 - four_pi * r2 * (ev - pv))
        r2_q = e2l * (four_pi * r2 * (5.0 * ev + 9.0 * pv + (ev + pv) * inv_cs2) - 6.0) - 4.0 * (r_dnu * r_dnu)
        dy = -(yv * yv + f_coeff * yv + r2_q)
        return dm, dp, dy

    def rhs_p(pv: float, rv: float, mv: float, yv: float) -> Tuple[float, float, float]:
        r2 = rv * rv
        r3 = r2 * rv
        ev = eps_surf + pv * inv_cs2
        f_met = rv - 2.0 * mv
        e2l = rv / f_met
        r_dnu = (mv + four_pi * r3 * pv) / f_met
        dnu_dr = r_dnu / rv
        dp_dr = -(ev + pv) * dnu_dr
        dr_dp = 1.0 / dp_dr
        dm_dp = (four_pi * r2 * ev) * dr_dp
        f_coeff = e2l * (1.0 - four_pi * r2 * (ev - pv))
        r2_q = e2l * (four_pi * r2 * (5.0 * ev + 9.0 * pv + (ev + pv) * inv_cs2) - 6.0) - 4.0 * (r_dnu * r_dnu)
        dy_dp = (-(yv * yv + f_coeff * yv + r2_q) / rv) * dr_dp
        return dr_dp, dm_dp, dy_dp

    n1 = n_steps // 2
    n2 = n_steps - n1

    # Stage 1: s in [0, ln(r_match / r0)]
    mv, pv, yv = m_init, p_init, y_init
    s_match = math.log(r_match / r0)
    ds = s_match / float(n1)
    hds = 0.5 * ds
    ds6 = ds / 6.0
    s = 0.0
    for _ in range(n1):
        k1m, k1p, k1y = rhs_s(s, mv, pv, yv)
        k2m, k2p, k2y = rhs_s(s + hds, mv + hds * k1m, pv + hds * k1p, yv + hds * k1y)
        k3m, k3p, k3y = rhs_s(s + hds, mv + hds * k2m, pv + hds * k2p, yv + hds * k2y)
        k4m, k4p, k4y = rhs_s(s + ds, mv + ds * k3m, pv + ds * k3p, yv + ds * k3y)
        mv += ds6 * (k1m + 2.0 * (k2m + k3m) + k4m)
        pv += ds6 * (k1p + 2.0 * (k2p + k3p) + k4p)
        yv += ds6 * (k1y + 2.0 * (k2y + k3y) + k4y)
        s += ds

    # Stage 2: p in [p(r_match), 0.0]
    assert pv > 0.0, f"p(r_match) <= 0 at pc={pc}: {pv}"
    rv = r_match
    p_cur = pv
    dp = -p_cur / float(n2)
    hdp = 0.5 * dp
    dp6 = dp / 6.0
    for _ in range(n2):
        k1r, k1m, k1y = rhs_p(p_cur, rv, mv, yv)
        k2r, k2m, k2y = rhs_p(p_cur + hdp, rv + hdp * k1r, mv + hdp * k1m, yv + hdp * k1y)
        k3r, k3m, k3y = rhs_p(p_cur + hdp, rv + hdp * k2r, mv + hdp * k2m, yv + hdp * k2y)
        k4r, k4m, k4y = rhs_p(p_cur + dp, rv + dp * k3r, mv + dp * k3m, yv + dp * k3y)
        rv += dp6 * (k1r + 2.0 * (k2r + k3r) + k4r)
        mv += dp6 * (k1m + 2.0 * (k2m + k3m) + k4m)
        yv += dp6 * (k1y + 2.0 * (k2y + k3y) + k4y)
        p_cur += dp

    R_val = rv
    M_val = mv
    y_minus = yv
    C_val = M_val / R_val
    # Exact surface density discontinuity jump Delta y = -4*pi*R^3*eps_surf/M
    y_plus = y_minus - four_pi * (R_val ** 3) * eps_surf / M_val
    k2_val = hinderer_k2_numeric(C_val, y_plus)
    lambda_tidal = (2.0 / 3.0) * k2_val / (C_val ** 5)

    return {
        "pc": float(pc),
        "M": M_val,
        "R": R_val,
        "C": C_val,
        "y_minus": y_minus,
        "y_plus": y_plus,
        "k2": k2_val,
        "Lambda": lambda_tidal,
    }


def _solve_chandrasekhar_sl_omega0_sq(
    pc: float,
    R_exact: float,
    cs2: float = 1.0,
    n_sl: int = 400,
    eps_surf: float = 1.0,
) -> float:
    """Compute fundamental radial pulsation eigenvalue omega_0^2 via exact self-adjoint
    staggered finite-volume discretization of Chandrasekhar (1964) Eq. (58) for the
    renormalized radial displacement u(r) = r^2 e^{-nu} xi(r):

      -d/dr (Pi(r) u') + Q_SL(r) u = omega_0^2 W(r) u,   u(0) = 0, Pi(R) u'(R) = 0

    with MTW metric ds^2 = -e^{2*nu} dt^2 + e^{2*lam} dr^2 + r^2 dOmega^2 (nu' = (m+4*pi*r^3*p)/(r(r-2m))):
      Pi(r)   = e^{3*nu + lam} * (eps + p) * c_s^2 / r^2
      W(r)    = e^{nu + 3*lam} * (eps + p) / r^2
      Q_SL(r) = e^{3*nu + lam} * ((eps + p) / r^2) * (-4*nu'/r + 8*pi*e^{2*lam}*p - (nu')^2)
    """
    h = R_exact / float(n_sl)
    dh = 0.5 * h
    four_pi = 4.0 * math.pi
    inv_cs2 = 1.0 / cs2

    def rhs_r(r_val: float, mv: float, pv: float) -> Tuple[float, float, float]:
        if r_val == 0.0:
            return 0.0, 0.0, 0.0
        pv_pos = pv if pv > 0.0 else 0.0
        ev = eps_surf + pv_pos * inv_cs2
        r2 = r_val * r_val
        dnu = (mv + four_pi * (r2 * r_val) * pv_pos) / (r_val * (r_val - 2.0 * mv))
        return four_pi * r2 * ev, -(ev + pv_pos) * dnu, dnu

    # Integrate background on half-step uniform grid (2*n_sl + 1 points -> exact nodes & midpoints)
    m2 = 2 * n_sl
    prof = np.empty((m2 + 1, 3), dtype=np.float64)
    mv, pv, nuv = 0.0, pc, 0.0
    prof[0, 0] = mv
    prof[0, 1] = pv
    prof[0, 2] = nuv
    hdh = 0.5 * dh
    dh6 = dh / 6.0
    for k in range(m2):
        rk = k * dh
        k1m, k1p, k1n = rhs_r(rk, mv, pv)
        k2m, k2p, k2n = rhs_r(rk + hdh, mv + hdh * k1m, pv + hdh * k1p)
        k3m, k3p, k3n = rhs_r(rk + hdh, mv + hdh * k2m, pv + hdh * k2p)
        k4m, k4p, k4n = rhs_r(rk + dh, mv + dh * k3m, pv + dh * k3p)
        mv += dh6 * (k1m + 2.0 * (k2m + k3m) + k4m)
        pv += dh6 * (k1p + 2.0 * (k2p + k3p) + k4p)
        nuv += dh6 * (k1n + 2.0 * (k2n + k3n) + k4n)
        prof[k + 1, 0] = mv
        prof[k + 1, 1] = pv
        prof[k + 1, 2] = nuv

    # Match exterior Schwarzschild redshift at surface: exp(2*nu(R)) = 1 - 2*M/R
    nu_shift = 0.5 * math.log(1.0 - 2.0 * prof[-1, 0] / R_exact) - prof[-1, 2]
    prof[:, 2] += nu_shift

    # Vectorized assembly on midpoints i-1/2 (indices 1, 3, ..., 2*n_sl-1) and nodes i (2, 4, ..., 2*n_sl)
    idx_mid = np.arange(1, m2, 2)
    r_mid = idx_mid * dh
    m_mid = prof[idx_mid, 0]
    p_mid = np.maximum(prof[idx_mid, 1], 0.0)
    nu_mid = prof[idx_mid, 2]
    e_mid = eps_surf + p_mid * inv_cs2
    lam_mid = -0.5 * np.log(1.0 - 2.0 * m_mid / r_mid)
    pi_half = np.exp(3.0 * nu_mid + lam_mid) * (e_mid + p_mid) * cs2 / (r_mid * r_mid)

    idx_nod = np.arange(2, m2 + 1, 2)
    r_nod = idx_nod * dh
    m_nod = prof[idx_nod, 0]
    p_nod = np.maximum(prof[idx_nod, 1], 0.0)
    nu_nod = prof[idx_nod, 2]
    e_nod = eps_surf + p_nod * inv_cs2
    f_nod = 1.0 - 2.0 * m_nod / r_nod
    e2lam_nod = 1.0 / f_nod
    lam_nod = 0.5 * np.log(e2lam_nod)
    dnu_nod = (m_nod + four_pi * (r_nod ** 3) * p_nod) / (r_nod * r_nod * f_nod)

    w_nod = np.exp(nu_nod + 3.0 * lam_nod) * (e_nod + p_nod) / (r_nod * r_nod)
    q_nod = (
        np.exp(3.0 * nu_nod + lam_nod)
        * ((e_nod + p_nod) / (r_nod * r_nod))
        * (-(dnu_nod * dnu_nod) - 4.0 * dnu_nod / r_nod + 8.0 * math.pi * e2lam_nod * p_nod)
    )

    # Finite-volume weights: h on interior nodes 1..n_sl-1, h/2 on free-surface Neumann node n_sl
    wt = np.full(n_sl, h, dtype=np.float64)
    wt[-1] = 0.5 * h

    diag_a = pi_half / h + wt * q_nod
    diag_a[:-1] += pi_half[1:] / h
    off_a = -pi_half[1:] / h

    # Symmetric reduction B^{-1/2} A B^{-1/2} (B is strictly positive diagonal)
    inv_sqrt_b = 1.0 / np.sqrt(wt * w_nod)
    d_sym = diag_a * (inv_sqrt_b * inv_sqrt_b)
    e_sym = off_a * inv_sqrt_b[:-1] * inv_sqrt_b[1:]

    w0_sq = float(eigh_tridiagonal(d_sym, e_sym, eigvals_only=True, select="i", select_range=(0, 0))[0])
    return w0_sq


def section2_bps_skyrme_tov_fold_pulsation_and_love() -> Dict[str, Any]:
    """Execute Section 2 (`L7.3.4` CONDITIONAL_EFT): TOV + Love + Chandrasekhar turning point."""
    t0 = time.perf_counter()

    # -------------------------------------------------------------------------
    # 2.1 3-Grid RK4 TOV + Hinderer l=2 Tidal Convergence (N in {500, 1000, 2000})
    # -------------------------------------------------------------------------
    tov_grids = (500, 1000, 2000)
    tov_conv = [_solve_bps_skyrme_tov_2stage(0.40, cs2=1.0, n_steps=n) for n in tov_grids]
    rk4_orders: Dict[str, float] = {}
    rk4_e2: Dict[str, float] = {}
    for key in ("M", "R", "k2", "Lambda"):
        e1 = abs(tov_conv[0][key] - tov_conv[1][key])
        e2 = abs(tov_conv[1][key] - tov_conv[2][key])
        p_ord = math.log2(e1 / e2)
        rk4_orders[key] = p_ord
        rk4_e2[key] = e2
        assert 3.95 <= p_ord <= 4.05, f"TOV RK4 order for {key} out of bounds: {p_ord}"

    # -------------------------------------------------------------------------
    # 2.2 Mass Fold M_max, Tidal Curve Lambda(M), & Hadronic EFT Physical Scales
    # -------------------------------------------------------------------------
    # Coarse sweep over [0.08, 3.0] for cs2 = 1.0 (pure causal sextic limit) and cs2 = 0.6 cross-check
    pc_grid = np.geomspace(0.08, 3.0, 25)
    sweep_cs1 = [_solve_bps_skyrme_tov_2stage(float(pc), cs2=1.0, n_steps=600) for pc in pc_grid]

    # Locate exact gravitational fold pc* where dM/dp_c = 0 via bounded Brent optimization (< 1e-6)
    opt_cs1 = minimize_scalar(
        lambda pc: -_solve_bps_skyrme_tov_2stage(float(pc), cs2=1.0, n_steps=1000)["M"],
        bounds=(1.2, 2.8),
        method="bounded",
        options={"xatol": 1e-7},
    )
    pc_star_cs1 = float(opt_cs1.x)
    fold_cs1 = _solve_bps_skyrme_tov_2stage(pc_star_cs1, cs2=1.0, n_steps=2000)

    opt_cs06 = minimize_scalar(
        lambda pc: -_solve_bps_skyrme_tov_2stage(float(pc), cs2=0.6, n_steps=1000)["M"],
        bounds=(1.0, 2.4),
        method="bounded",
        options={"xatol": 1e-7},
    )
    pc_star_cs06 = float(opt_cs06.x)
    fold_cs06 = _solve_bps_skyrme_tov_2stage(pc_star_cs06, cs2=0.6, n_steps=2000)

    # Assert strictly horizonless compactness C(M_max) < 0.36 < 4/9 and strictly positive Lambda > 0
    assert fold_cs1["C"] < 0.36 < (4.0 / 9.0), f"cs2=1 compactness out of bounds: {fold_cs1['C']}"
    assert fold_cs06["C"] < 0.36 < (4.0 / 9.0), f"cs2=0.6 compactness out of bounds: {fold_cs06['C']}"
    # Note: cs2=1.0 hits the absolute causal lower bound Lambda_min(M_max) ~ 2.22 (> 0 = Lambda_BH),
    # while softer cs2=0.6 satisfies Lambda(M_max) = 5.66 > 5.0!
    assert fold_cs1["Lambda"] > 2.0, f"cs2=1 fold Lambda unexpectedly small: {fold_cs1['Lambda']}"
    assert fold_cs06["Lambda"] > 5.0, f"cs2=0.6 fold Lambda <= 5.0: {fold_cs06['Lambda']}"

    # Physical unit conversion at canonical self-bound hadronic EFT bag scale:
    # B^(1/4) = 145 MeV -> eps_surf = 4*B = 230.13 MeV/fm^3 (equivalently eps_surf^(1/4) = 205.06 MeV)
    hbar_c_mev_fm = 197.3269804
    mev_to_j = 1.602176634e-13
    g_si = 6.67430e-11
    c_si = 2.99792458e8
    g_msun_c2_km = 1.476625038

    b_bag_mev_fm3 = (145.0 ** 4) / (hbar_c_mev_fm ** 3)
    eps_surf_bag_mev_fm3 = 4.0 * b_bag_mev_fm3  # 230.13 MeV/fm^3 (standard self-bound eps_surf = 4B)
    eps_surf_bag_si = eps_surf_bag_mev_fm3 * mev_to_j * 1e45
    l0_km = (1.0 / math.sqrt((g_si / (c_si ** 4)) * eps_surf_bag_si)) / 1e3
    m0_msun = l0_km / g_msun_c2_km

    def physical_14_metrics(cs2_val: float, pc_max_bound: float) -> Dict[str, float]:
        m_target_dimless = 1.4 / m0_msun
        pc_14 = brentq(
            lambda pc: _solve_bps_skyrme_tov_2stage(float(pc), cs2=cs2_val, n_steps=800)["M"] - m_target_dimless,
            0.01,
            pc_max_bound,
            xtol=1e-9,
        )
        s14 = _solve_bps_skyrme_tov_2stage(float(pc_14), cs2=cs2_val, n_steps=1600)
        return {
            "pc_1_4": float(pc_14),
            "M_1_4_Msun": s14["M"] * m0_msun,
            "R_1_4_km": s14["R"] * l0_km,
            "C_1_4": s14["C"],
            "k2_1_4": s14["k2"],
            "Lambda_1_4": s14["Lambda"],
        }

    phys_cs1 = physical_14_metrics(1.0, pc_star_cs1)
    phys_cs1["M_max_Msun"] = fold_cs1["M"] * m0_msun
    phys_cs1["R_max_km"] = fold_cs1["R"] * l0_km

    phys_cs06 = physical_14_metrics(0.6, pc_star_cs06)
    phys_cs06["M_max_Msun"] = fold_cs06["M"] * m0_msun
    phys_cs06["R_max_km"] = fold_cs06["R"] * l0_km

    assert phys_cs1["M_max_Msun"] > 2.08, f"M_max(cs2=1) <= 2.08 M_sun: {phys_cs1['M_max_Msun']}"
    assert 250.0 < phys_cs1["Lambda_1_4"] < 800.0, f"Lambda_1.4(cs2=1) out of GW170817 window: {phys_cs1['Lambda_1_4']}"
    assert phys_cs06["M_max_Msun"] > 2.08, f"M_max(cs2=0.6) <= 2.08 M_sun: {phys_cs06['M_max_Msun']}"
    assert 250.0 < phys_cs06["Lambda_1_4"] < 800.0, f"Lambda_1.4(cs2=0.6) out of GW170817 window: {phys_cs06['Lambda_1_4']}"

    # -------------------------------------------------------------------------
    # 2.3 Exact Chandrasekhar (1964) Radial Pulsation Sturm-Liouville Turning Point
    # -------------------------------------------------------------------------
    # SymPy sign check: verify Chandrasekhar Eq. (58) self-adjoint identity Q_SL = -Q_Ch
    nu_p, p_s, e_s, r_s, e2l_s = sp.symbols("nu_p p_s e_s r_s e2l_s", positive=True)
    dp_dr_sym = -(e_s + p_s) * nu_p
    # Chandrasekhar (1964) Eq. (58): Q_Ch = -4*p'/r - 8*pi*e^{2*lam}*p*(eps+p) + (p')^2/(eps+p)
    q_ch_core = -4 * dp_dr_sym / r_s - 8 * sp.pi * e2l_s * p_s * (e_s + p_s) + dp_dr_sym ** 2 / (e_s + p_s)
    # In -d/dr(Pi xi') + Q_SL xi = omega^2 W xi, Q_SL_core = -Q_Ch_core
    q_sl_core_expected = (e_s + p_s) * (-4 * nu_p / r_s + 8 * sp.pi * e2l_s * p_s - nu_p ** 2)
    q_sl_sym_res = sp.simplify(-q_ch_core - q_sl_core_expected)
    assert q_sl_sym_res == 0, f"Chandrasekhar Q_SL identity mismatch: {q_sl_sym_res}"

    # 3-grid convergence of omega_0^2 at pc = 0.40 on N_sl in {200, 400, 800}
    r_040 = tov_conv[-1]["R"]
    sl_grids = (200, 400, 800)
    w0_conv = [_solve_chandrasekhar_sl_omega0_sq(0.40, r_040, cs2=1.0, n_sl=n) for n in sl_grids]
    sl_e1 = abs(w0_conv[0] - w0_conv[1])
    sl_e2 = abs(w0_conv[1] - w0_conv[2])
    p_sl = math.log2(sl_e1 / sl_e2)
    assert 1.95 <= p_sl <= 2.05, f"Chandrasekhar SL convergence order out of bounds: {p_sl}"

    # Stable branch (p_c < p_c^*): omega_0^2 > 0; Unstable branch (p_c > p_c^*): omega_0^2 < 0
    stable_pcs = (0.15, 0.40, 0.80, 1.40, 1.85)
    unstable_pcs = (2.15, 2.50, 3.00)
    stable_w0_sq = {}
    for pc in stable_pcs:
        r_val = _solve_bps_skyrme_tov_2stage(pc, cs2=1.0, n_steps=800)["R"]
        w2 = _solve_chandrasekhar_sl_omega0_sq(pc, r_val, cs2=1.0, n_sl=400)
        assert w2 > 0.0, f"Expected stable omega_0^2 > 0 at pc={pc}, got {w2}"
        stable_w0_sq[pc] = w2

    unstable_w0_sq = {}
    for pc in unstable_pcs:
        r_val = _solve_bps_skyrme_tov_2stage(pc, cs2=1.0, n_steps=800)["R"]
        w2 = _solve_chandrasekhar_sl_omega0_sq(pc, r_val, cs2=1.0, n_sl=400)
        assert w2 < 0.0, f"Expected unstable omega_0^2 < 0 at pc={pc}, got {w2}"
        unstable_w0_sq[pc] = w2

    # Evaluate omega_0^2 right at the TOV fold p_c^* and locate exact root p_c(omega_0^2 = 0)
    omega0_sq_at_fold = _solve_chandrasekhar_sl_omega0_sq(pc_star_cs1, fold_cs1["R"], cs2=1.0, n_sl=800)
    assert abs(omega0_sq_at_fold) < 1e-3, f"omega_0^2(pc*) not ~0: {omega0_sq_at_fold}"

    def _w0_of_pc(pc_val: float) -> float:
        r_val = _solve_bps_skyrme_tov_2stage(float(pc_val), cs2=1.0, n_steps=1000)["R"]
        return _solve_chandrasekhar_sl_omega0_sq(float(pc_val), r_val, cs2=1.0, n_sl=600)

    pc_omega_zero = float(brentq(_w0_of_pc, 1.85, 2.20, xtol=1e-7))
    turning_point_rel_err = abs(pc_omega_zero - pc_star_cs1) / pc_star_cs1
    assert turning_point_rel_err < 5e-3, f"Turning-point theorem mismatch: rel_err={turning_point_rel_err}"

    return {
        "runtime_s": time.perf_counter() - t0,
        "section_2_1": {
            "tov_grids": tov_grids,
            "pc_benchmark": 0.40,
            "values_finest": tov_conv[-1],
            "rk4_orders": rk4_orders,
            "rk4_e2": rk4_e2,
        },
        "section_2_2": {
            "sweep_cs1_count": len(sweep_cs1),
            "pc_star_cs1": pc_star_cs1,
            "fold_cs1": fold_cs1,
            "pc_star_cs06": pc_star_cs06,
            "fold_cs06": fold_cs06,
            "hadronic_bag_B_1_4_MeV": 145.0,
            "eps_surf_4B_MeV_fm3": eps_surf_bag_mev_fm3,
            "eps_surf_1_4_MeV": 145.0 * (4.0 ** 0.25),
            "L0_km": l0_km,
            "M0_Msun": m0_msun,
            "phys_cs1": phys_cs1,
            "phys_cs06": phys_cs06,
        },
        "section_2_3": {
            "q_sl_sym_res": int(q_sl_sym_res),
            "sl_grids": sl_grids,
            "w0_sq_at_040_grids": w0_conv,
            "p_sl": p_sl,
            "sl_e2": sl_e2,
            "stable_w0_sq": stable_w0_sq,
            "unstable_w0_sq": unstable_w0_sq,
            "omega0_sq_at_fold_N800": omega0_sq_at_fold,
            "pc_omega_zero": pc_omega_zero,
            "pc_star_cs1": pc_star_cs1,
            "turning_point_rel_err": turning_point_rel_err,
        },
    }
