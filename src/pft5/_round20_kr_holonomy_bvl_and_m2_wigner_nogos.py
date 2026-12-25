#!/usr/bin/env python3
r"""Round 20 Production Solver Module
(`_round20_kr_holonomy_bvl_and_m2_wigner_nogos.py`)
===================================================
Standalone, zero-exploratory-import production module distilling the verified
Round 20 Track 20A classical-to-quantum no-go theorems and structural necessity
audits targeting `L6.9.1_OPEN_BORN_BELL`:

  SECTION 1 (`section1_retarded_kr_bvl_and_signaling_nogos`):
    - L1A (Derived Classical Obstruction):
        3-grid (`N_x = 200, 400, 800`) causal 1+1D relativistic Kalb-Ramond
        wave equation `(d_t^2 - c_op^2 d_x^2) B = J_Hopf(x, t)` via
        Stormer-Verlet vs. exact d'Alembert retarded integral: proves exact
        `0.00e+00` spacelike leakage, `O(dx^2)` convergence (`p ~ 2.0` at
        `CFL=1.0` and `CFL=0.5`), and Fine's retarded CHSH ceiling `|S| <= 2.0`.
    - L1B (Derived VPFT / Classical Obstruction):
        Exterior pure-gauge KR SymPy `0`-residual proof (`H = dB = 0`,
        `T_munu^KR = 0`, classical worldsheet force `F_cl = 0`, exterior vortex
        `B_z = 0`, `Phi_GW(R) = 2*pi`, `d(Phi_GW)/dR = 0`) paired with
        Gauss-Whitehead linking quadrature (`N_seg in {128, 256}`,
        `R in {2, 4, 8, 16}`): proves `R^0` quantization (`|Lk - 1| < 1e-13`
        scaled, `< 1e-5` stretched) with zero classical exterior force.
    - L2A (`NG-IV.54` — Bohr-van Leeuwen Topological Gauge Obstruction):
        SymPy `0`-residual canonical Gibbs invariance (`Jacobian = 1`,
        `d(rho_eq)/d(g_KR) = 0`, `C_AB^eq = 0`, quantum Madelung kinetic-Fisher
        split residual `= 0`, Byers-Yang `dE_AB^QM/dPhi != 0`); 3-grid
        (`32^2, 48^2, 64^2`) classical conservative Hall-Fokker-Planck PDE
        (`C_AB^eq -> 0`, `p ~ 2.0`) contrasted against the quantum
        gauge-covariant Peierls ground state (`max|C_AB^QM| > 0.8`, `p_E0 ~ 2.0`),
        plus a 4D underdamped Lorentz-Langevin SDE (`6,000` trajectories,
        `corr_init = 1 -> corr_eq ~ 0`, `|S_CHSH| <= 2.0`).
    - L2B (`NG-IV.55` — Incompressible Elliptic Decay & Gisin-Bohm Signaling):
        Exact surface-flux quadrature across `R in {2, 4, 8, 16, 32}` proving
        incompressible dipolar/Manton coupling decays as `R^-3.0000`
        (`quad_rel_err < 1e-10`) vs. Bell `R^0`; paired with DIAGNOSTIC
        COMPARISON MODELS (Model S1 ad-hoc nonlocal drift signaling
        `Delta_P > 0.25, z > 20`; Model S2 non-equilibrium Bohmian guidance
        `rho_0 != |Psi_0|^2` signaling `Delta_P > 0.50, z > 40`).

  SECTION 2 (`section2_joint_m2_nosignaling_and_quadratic_wigner_negativity`):
    - L3A (Diagnostic Comparison: Joint `M_2` Madelung PDE & Bohmian Guidance
        vs. `Q_B -> 0` Classical Hamilton-Jacobi):
        3-grid (`80^2, 96^2, 128^2`) direct 2D split-step 4-component spinor
        PDE under strictly local Stern-Gerlach Hamiltonians
        `H_A(alpha) + H_B(beta)`: verifies spectral refinement (`L2 < 1e-7` on
        `128^2`), `|S^PDE| > 2.828` (Tsirelson saturation), and all-time wing-A
        marginal no-signaling `< 1e-13`; paired with an `8,000`-trajectory per
        CHSH pair (`32,000` total) RK4 Bohmian ensemble (`|S^Bohm| > 2.75`,
        `z > 20 sigma` above `2.0`) and explicit `Q_B -> 0` classical HJ
        collapse (`|S| <= 2.0001`).
    - L3B (Derived VPFT Operator Audit & Wigner Negativity Necessity):
        Exact cross-checks against `operator_bank.werner_stratonovich_weyl_4`,
        `operator_bank.tkel_bulk_z2_cycle_projector_24`, and
        `operator_bank.s3_hopf_cross_wing_hessian_2`; SymPy `0`-residual proof
        that quadratic Moyal === classical Liouville (`O(hbar^2) = 0`) vs.
        nonzero quartic anharmonicity; 3-grid (`48^2, 64^2, 96^2`) coupled
        2-mode Wigner-Liouville convergence (`p ~ 2.0`); positive-Wigner
        Gaussian TMSV homodyne ceiling (`max |S| <= 2.0`); CV 2-mode Fock
        singlet Wigner negativity (`delta_W = 4/sqrt(e) - 2 ~ 0.426123`); and
        2-qubit Stratonovich-Weyl Werner singlet (`W_min(1) = -1/2`,
        `W_min(v*) = (1 - 3/sqrt(2))/4 = -0.280330 < 0`).

Zero-Postulate Framing:
  Derived classical obstructions (L1A, L1B, L2A classical sector, L2B elliptic
  decay, L3B quadratic Moyal/Liouville & positive-Wigner ceiling) are strictly
  separated from DIAGNOSTIC COMPARISON MODELS (L2B Models S1 & S2, L3A joint
  `M_2` Madelung/Bohmian guidance vs. `Q_B -> 0` classical HJ).

Imports ONLY stdlib, numpy, scipy, sympy, and `from . import operator_bank`.
Not eagerly imported in `pft5/__init__.py`.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import fft as sp_fft
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import eigsh, spsolve
import sympy as sp

from . import operator_bank


MASTER_SEED = 20260420


# =============================================================================
# SHARED NUMERICAL UTILITIES
# =============================================================================


def _richardson_order(
    e_coarse: float,
    e_mid: float,
    e_fine: float,
    r1: float,
    r2: float,
) -> Tuple[float, float]:
    """Compute 3-grid convergence orders p1 = log(e_c/e_m)/log(r1), p2 = log(e_m/e_f)/log(r2)."""
    p1 = math.log(max(e_coarse, 1e-300) / max(e_mid, 1e-300)) / math.log(r1)
    p2 = math.log(max(e_mid, 1e-300) / max(e_fine, 1e-300)) / math.log(r2)
    return p1, p2


def _solve_nonuniform_richardson_order(
    v_coarse: float,
    v_mid: float,
    v_fine: float,
    h_coarse: float,
    h_mid: float,
    h_fine: float,
) -> float:
    """Solve (h_c^p - h_m^p) / (h_m^p - h_f^p) = |v_c - v_m| / |v_m - v_f| for p."""
    target = abs(v_coarse - v_mid) / max(abs(v_mid - v_fine), 1e-30)
    lo, hi = 0.5, 4.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        ratio = (h_coarse**mid - h_mid**mid) / (h_mid**mid - h_fine**mid)
        if ratio < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# =============================================================================
# SHARED EXACT M_2 SINGLET GAUSSIAN BRANCH & BOHMIAN RK4 KERNELS
# (Used in L2B Diagnostic Model S2 and L3A Diagnostic Joint M_2 Comparison)
# =============================================================================


def _gaussian_branch_rho_and_j(
    x: np.ndarray,
    t: float,
    s_sign: float,
    mu: float,
    sigma: float,
    hbar: float = 1.0,
    mass: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 1D Gaussian wavepacket density |psi_s(x,t)|^2 and current j_s(x,t)
    under H_s = p^2/(2m) - s*mu*x from phi_0(x) = (pi*sigma^2)^(-1/4) exp(-x^2/(2*sigma^2))."""
    xc = s_sign * 0.5 * (mu / mass) * t * t
    vc = s_sign * (mu / mass) * t
    tau_f = (hbar * t) / (mass * sigma * sigma)
    sig2_t = (sigma * sigma) * (1.0 + tau_f * tau_f)
    inv_sig2 = 1.0 / sig2_t
    dx = x - xc
    rho_s = np.exp(-(dx * dx) * inv_sig2) * (1.0 / math.sqrt(math.pi * sig2_t))
    v_s = vc + (hbar * tau_f * inv_sig2 / mass) * dx
    return rho_s, rho_s * v_s


def _singlet_bohmian_velocities(
    xa: np.ndarray,
    xb: np.ndarray,
    t: float,
    alpha: float,
    beta: float,
    mu: float,
    sigma: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact coupled M_2 Bohmian velocities (v_A, v_B) for the spin-singlet under
    strictly local Stern-Gerlach Hamiltonians H_A(alpha) + H_B(beta)."""
    w_same = 0.5 * (math.sin(0.5 * (alpha - beta)) ** 2)
    w_opp = 0.5 * (math.cos(0.5 * (alpha - beta)) ** 2)

    ra_p, ja_p = _gaussian_branch_rho_and_j(xa, t, +1.0, mu, sigma)
    ra_m, ja_m = _gaussian_branch_rho_and_j(xa, t, -1.0, mu, sigma)
    rb_p, jb_p = _gaussian_branch_rho_and_j(xb, t, +1.0, mu, sigma)
    rb_m, jb_m = _gaussian_branch_rho_and_j(xb, t, -1.0, mu, sigma)

    rho = w_same * (ra_p * rb_p + ra_m * rb_m) + w_opp * (ra_p * rb_m + ra_m * rb_p)
    ja = w_same * (ja_p * rb_p + ja_m * rb_m) + w_opp * (ja_p * rb_m + ja_m * rb_p)
    jb = w_same * (ra_p * jb_p + ra_m * jb_m) + w_opp * (ra_p * jb_m + ra_m * jb_p)

    inv_rho = 1.0 / np.maximum(rho, 1e-300)
    return ja * inv_rho, jb * inv_rho


def _evolve_bohmian_singlet_batch(
    xa_0: np.ndarray,
    xb_0: np.ndarray,
    alpha: float,
    beta: float,
    mu: float = 1.6,
    sigma: float = 1.0,
    t_end: float = 2.8,
    n_steps: int = 80,
) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    """Integrate coupled M_2 Bohmian trajectories via 4th-order Runge-Kutta (RK4)."""
    dt = t_end / n_steps
    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0
    xa = xa_0.copy()
    xb = xb_0.copy()

    for step in range(n_steps):
        t = step * dt
        k1a, k1b = _singlet_bohmian_velocities(xa, xb, t, alpha, beta, mu, sigma)
        k2a, k2b = _singlet_bohmian_velocities(
            xa + half_dt * k1a, xb + half_dt * k1b, t + half_dt, alpha, beta, mu, sigma
        )
        k3a, k3b = _singlet_bohmian_velocities(
            xa + half_dt * k2a, xb + half_dt * k2b, t + half_dt, alpha, beta, mu, sigma
        )
        k4a, k4b = _singlet_bohmian_velocities(
            xa + dt * k3a, xb + dt * k3b, t + dt, alpha, beta, mu, sigma
        )

        xa += sixth_dt * (k1a + 2.0 * k2a + 2.0 * k3a + k4a)
        xb += sixth_dt * (k1b + 2.0 * k2b + 2.0 * k3b + k4b)

    a_out = np.where(xa >= 0.0, 1.0, -1.0)
    b_out = np.where(xb >= 0.0, 1.0, -1.0)
    p_a_plus = float(np.mean(a_out > 0.0))
    p_b_plus = float(np.mean(b_out > 0.0))
    corr_ab = float(np.mean(a_out * b_out))
    return p_a_plus, p_b_plus, corr_ab, xa, xb


# =============================================================================
# LEVEL 1A: CAUSAL 1+1D KALB-RAMOND WAVE EQUATION (3-GRID STORMER-VERLET)
# =============================================================================


def _c4_bump(u: np.ndarray) -> np.ndarray:
    """Compactly supported C^4 smooth bump on |u| < 1: (1 - u^2)^5."""
    out = np.zeros_like(u, dtype=np.float64)
    mask = np.abs(u) < 1.0
    um = u[mask]
    out[mask] = (1.0 - um * um) ** 5
    return out


def _c4_bump_antideriv(u: np.ndarray) -> np.ndarray:
    """Exact polynomial antiderivative of (1 - u^2)^5 clipped to [-1, 1]."""
    uc = np.clip(u, -1.0, 1.0)
    u2 = uc * uc
    return uc * (
        1.0
        + u2 * (-5.0 / 3.0 + u2 * (2.0 + u2 * (-10.0 / 7.0 + u2 * (5.0 / 9.0 - u2 / 11.0))))
    )


def _switch_envelope_vec(t: np.ndarray, t_sw: float = 1.6) -> np.ndarray:
    """Vectorized compactly supported C^4 smooth temporal pulse on 0 < t < t_sw."""
    out = np.zeros_like(t, dtype=np.float64)
    mask = (t > 0.0) & (t < t_sw)
    s = t[mask] / t_sw
    out[mask] = (4.0 * s * (1.0 - s)) ** 5
    return out


def _switch_envelope(t: float, t_sw: float = 1.6) -> float:
    """Scalar compactly supported C^4 smooth temporal pulse on 0 < t < t_sw."""
    if t <= 0.0 or t >= t_sw:
        return 0.0
    s = t / t_sw
    return float((4.0 * s * (1.0 - s)) ** 5)


def _solve_kr_wave_1d_sv(
    n_x: int,
    l_half: float,
    t_final: float,
    c_op: float,
    x_a: float,
    r_a: float,
    x_b: float,
    alpha: float,
    t_sw: float = 1.6,
    cfl: float = 1.0,
) -> Dict[str, Any]:
    """Solve (d_t^2 - c_op^2 d_x^2) B = J_Hopf(x, t; alpha) via Stormer-Verlet."""
    dx = (2.0 * l_half) / n_x
    dt = cfl * dx / c_op
    n_steps = int(round(t_final / dt))
    x = -l_half + np.arange(n_x + 1, dtype=np.float64) * dx
    idx_b = int(round((x_b + l_half) / dx))
    assert abs(x[idx_b] - x_b) < 1e-12, f"x_B={x_b} not aligned with grid for N_x={n_x}"

    amp_alpha = math.cos(alpha)
    spatial_src = amp_alpha * _c4_bump((x - x_a) / r_a)

    b_prev = np.zeros_like(x)
    b_curr = np.zeros_like(x)
    b_next = np.zeros_like(x)

    t_hist = np.zeros(n_steps + 1, dtype=np.float64)
    b_at_b = np.zeros(n_steps + 1, dtype=np.float64)

    nu2 = (c_op * dt / dx) ** 2
    dt2 = dt * dt

    for n in range(1, n_steps):
        env_n = _switch_envelope(n * dt, t_sw=t_sw)
        if env_n != 0.0:
            b_next[1:-1] = (
                2.0 * b_curr[1:-1]
                - b_prev[1:-1]
                + nu2 * (b_curr[2:] - 2.0 * b_curr[1:-1] + b_curr[:-2])
                + (dt2 * env_n) * spatial_src[1:-1]
            )
        else:
            b_next[1:-1] = (
                2.0 * b_curr[1:-1]
                - b_prev[1:-1]
                + nu2 * (b_curr[2:] - 2.0 * b_curr[1:-1] + b_curr[:-2])
            )
        b_next[0] = 0.0
        b_next[-1] = 0.0

        b_prev, b_curr, b_next = b_curr, b_next, b_prev
        t_hist[n + 1] = (n + 1) * dt
        b_at_b[n + 1] = b_curr[idx_b]

    return {
        "x": x,
        "dx": dx,
        "dt": dt,
        "n_steps": n_steps,
        "b_final": b_curr.copy(),
        "t_hist": t_hist,
        "b_at_b": b_at_b,
    }


def _exact_dalembert_retarded(
    x_eval: np.ndarray,
    t_eval: float,
    c_op: float,
    x_a: float,
    r_a: float,
    alpha: float,
    t_sw: float = 1.6,
    n_quad_t: int = 96,
) -> np.ndarray:
    """Vectorized machine-precision evaluation of exact 1+1D d'Alembert retarded integral
    using exact polynomial antiderivative for dx' and Gauss-Legendre quadrature for dt'."""
    t_hi = min(t_eval, t_sw)
    if t_hi <= 0.0:
        return np.zeros_like(x_eval)
    nodes_t, weights_t = np.polynomial.legendre.leggauss(n_quad_t)
    t_pts = 0.5 * t_hi * (nodes_t + 1.0)
    t_wts = 0.5 * t_hi * weights_t
    env_t = _switch_envelope_vec(t_pts, t_sw=t_sw)
    amp_alpha = math.cos(alpha)

    rad = c_op * (t_eval - t_pts)[None, :]  # (1, Nt)
    xv = x_eval[:, None]  # (Nx, 1)
    u_lo = (xv - rad - x_a) / r_a
    u_hi = (xv + rad - x_a) / r_a
    spatial_int = r_a * (_c4_bump_antideriv(u_hi) - _c4_bump_antideriv(u_lo))
    return (amp_alpha / (2.0 * c_op)) * (spatial_int @ (t_wts * env_t))


def _run_l1a_causal_kr_wave() -> Dict[str, Any]:
    """L1A: 3-grid (N_x = 200, 400, 800) causal 1+1D KR wave & retarded CHSH ceiling."""
    c_op = 1.0
    l_half = 16.0
    x_a = -4.0
    r_a = 0.8
    x_b = +3.2
    r_sep = x_b - (x_a + r_a)  # Exact 6.4
    t_final = 9.6
    t_sw = 1.6

    alpha_1 = 0.0
    alpha_2 = math.pi / 2.0

    grids = [200, 400, 800]
    runs_a1: Dict[int, Dict[str, Any]] = {}
    runs_a2: Dict[int, Dict[str, Any]] = {}
    max_spacelike_leak: Dict[int, float] = {}
    post_lightcone_signal: Dict[int, float] = {}

    for nx in grids:
        r1 = _solve_kr_wave_1d_sv(nx, l_half, t_final, c_op, x_a, r_a, x_b, alpha_1, t_sw=t_sw, cfl=1.0)
        r2 = _solve_kr_wave_1d_sv(nx, l_half, t_final, c_op, x_a, r_a, x_b, alpha_2, t_sw=t_sw, cfl=1.0)
        runs_a1[nx] = r1
        runs_a2[nx] = r2

        delta_b = np.abs(r2["b_at_b"] - r1["b_at_b"])
        spacelike_mask = r1["t_hist"] < (r_sep / c_op - 1e-12)
        timelike_mask = r1["t_hist"] > (r_sep / c_op + 0.5)
        max_spacelike_leak[nx] = float(np.max(delta_b[spacelike_mask]))
        post_lightcone_signal[nx] = float(np.max(delta_b[timelike_mask]))

    x_common = runs_a1[200]["x"]
    b_200 = runs_a1[200]["b_final"]
    b_400 = runs_a1[400]["b_final"][::2]
    b_800 = runs_a1[800]["b_final"][::4]

    b_exact = _exact_dalembert_retarded(x_common, t_final, c_op, x_a, r_a, alpha_1, t_sw=t_sw)
    dx_200 = runs_a1[200]["dx"]

    l2_err_200 = float(math.sqrt(dx_200 * np.sum((b_200 - b_exact) ** 2)))
    l2_err_400 = float(math.sqrt(dx_200 * np.sum((b_400 - b_exact) ** 2)))
    l2_err_800 = float(math.sqrt(dx_200 * np.sum((b_800 - b_exact) ** 2)))
    p_exact_1, p_exact_2 = _richardson_order(l2_err_200, l2_err_400, l2_err_800, 2.0, 2.0)

    diff_200_400 = float(math.sqrt(dx_200 * np.sum((b_200 - b_400) ** 2)))
    diff_400_800 = float(math.sqrt(dx_200 * np.sum((b_400 - b_800) ** 2)))
    p_self = math.log(diff_200_400 / diff_400_800) / math.log(2.0)

    # CFL = 0.5 sub-unity Stormer-Verlet 3-grid cross-check
    sub_runs = {
        nx: _solve_kr_wave_1d_sv(nx, l_half, t_final, c_op, x_a, r_a, x_b, alpha_1, t_sw=t_sw, cfl=0.5)
        for nx in grids
    }
    e_sub_200 = float(math.sqrt(dx_200 * np.sum((sub_runs[200]["b_final"] - b_exact) ** 2)))
    e_sub_400 = float(math.sqrt(dx_200 * np.sum((sub_runs[400]["b_final"][::2] - b_exact) ** 2)))
    e_sub_800 = float(math.sqrt(dx_200 * np.sum((sub_runs[800]["b_final"][::4] - b_exact) ** 2)))
    p_sub_1, p_sub_2 = _richardson_order(e_sub_200, e_sub_400, e_sub_800, 2.0, 2.0)

    # Retarded-field spacelike CHSH simulation (8,000 shared hidden-variable trials)
    rng = np.random.default_rng(MASTER_SEED + 101)
    n_trials = 8000
    phi_lam = rng.uniform(0.0, 2.0 * math.pi, size=n_trials)
    chsh_angles = [
        (0.0, math.pi / 4.0),
        (0.0, -math.pi / 4.0),
        (math.pi / 2.0, math.pi / 4.0),
        (math.pi / 2.0, -math.pi / 4.0),
    ]
    idx_sl = int(0.5 * r_sep / runs_a1[800]["dt"])
    b_field_at_b_sl = {
        alpha_1: float(runs_a1[800]["b_at_b"][idx_sl]),
        alpha_2: float(runs_a2[800]["b_at_b"][idx_sl]),
    }
    corrs_retarded = []
    for a_ang, b_ang in chsh_angles:
        b_local_shift = b_field_at_b_sl.get(a_ang, 0.0)
        a_out = np.where(np.cos(phi_lam - a_ang) >= 0.0, 1.0, -1.0)
        b_out = np.where(np.cos(phi_lam - (b_ang + b_local_shift)) >= 0.0, -1.0, 1.0)
        corrs_retarded.append(float(np.mean(a_out * b_out)))
    s_chsh_retarded = abs(corrs_retarded[0] + corrs_retarded[1] + corrs_retarded[2] - corrs_retarded[3])
    s_pointwise_max = float(
        np.max(
            np.abs(
                np.where(np.cos(phi_lam - 0.0) >= 0.0, 1.0, -1.0)
                * (
                    np.where(np.cos(phi_lam - math.pi / 4.0) >= 0.0, -1.0, 1.0)
                    + np.where(np.cos(phi_lam + math.pi / 4.0) >= 0.0, -1.0, 1.0)
                )
                + np.where(np.cos(phi_lam - math.pi / 2.0) >= 0.0, 1.0, -1.0)
                * (
                    np.where(np.cos(phi_lam - math.pi / 4.0) >= 0.0, -1.0, 1.0)
                    - np.where(np.cos(phi_lam + math.pi / 4.0) >= 0.0, -1.0, 1.0)
                )
            )
        )
    )

    assert all(v == 0.0 for v in max_spacelike_leak.values()), "Spacelike leakage detected!"
    assert all(v > 1e-2 for v in post_lightcone_signal.values()), "Causal retarded signal missing!"
    assert 1.95 <= p_exact_2 <= 2.05 and 1.90 <= p_self <= 2.10, "Expected O(dx^2) convergence!"
    assert 1.95 <= p_sub_2 <= 2.05, "Expected O(dx^2) convergence at CFL=0.5!"
    assert s_chsh_retarded <= 2.0 + 1e-12 and s_pointwise_max <= 2.0 + 1e-12

    return {
        "epistemic_status": "DERIVED_CLASSICAL_OBSTRUCTION",
        "grids": grids,
        "max_spacelike_leak": max_spacelike_leak,
        "max_spacelike_leak_all": float(max(max_spacelike_leak.values())),
        "post_lightcone_signal": post_lightcone_signal,
        "l2_errors_cfl1": {200: l2_err_200, 400: l2_err_400, 800: l2_err_800},
        "p_exact_cfl1": (p_exact_1, p_exact_2),
        "p_richardson_cfl1": p_self,
        "l2_errors_cfl05": {200: e_sub_200, 400: e_sub_400, 800: e_sub_800},
        "p_exact_cfl05": (p_sub_1, p_sub_2),
        "s_chsh_retarded": s_chsh_retarded,
        "s_pointwise_max": s_pointwise_max,
        "convergence_order_verified": True,
        "verdict": "NOGO_CONFIRMED_RETARDED_WAVE_CANNOT_MEDIATE_SPACELIKE_BELL",
    }


# =============================================================================
# LEVEL 1B: TOPOLOGICAL GAUSS-WHITEHEAD LINKING & ZERO EXTERIOR KR STRESS/FORCE
# =============================================================================


def _gauss_linking_integral(
    pts_a: np.ndarray, d_a: np.ndarray, pts_b: np.ndarray, d_b: np.ndarray
) -> float:
    """Evaluate Gauss linking number Lk(gamma_A, gamma_B) via periodic trapezoidal rule."""
    diff = pts_a[:, None, :] - pts_b[None, :, :]
    r2 = np.sum(diff * diff, axis=-1)
    r3 = r2 * np.sqrt(r2)
    cross = np.cross(d_a[:, None, :], d_b[None, :, :])
    num = np.sum(cross * diff, axis=-1)
    return float(np.sum(num / r3) / (4.0 * math.pi))


def _make_scaled_hopf_link(
    r_sep: float, n_seg: int, linked: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two circular Hopf loops of radius R separated by R (linked) or 2.5*R (unlinked)."""
    th = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    dth = 2.0 * math.pi / n_seg

    pts_a = np.column_stack([-0.5 * r_sep + r_sep * np.cos(th), r_sep * np.sin(th), np.zeros_like(th)])
    d_a = np.column_stack([-r_sep * np.sin(th), r_sep * np.cos(th), np.zeros_like(th)]) * dth

    x_center_b = +0.5 * r_sep if linked else +2.5 * r_sep
    pts_b = np.column_stack([x_center_b + r_sep * np.cos(th), np.zeros_like(th), r_sep * np.sin(th)])
    d_b = np.column_stack([-r_sep * np.sin(th), np.zeros_like(th), r_sep * np.cos(th)]) * dth
    return pts_a, d_a, pts_b, d_b


def _make_stretched_flux_tube_link(
    r_sep: float, n_seg: int, linked: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fixed-core loop A (radius r0=1 at x=-R/2) linked by a stretched elliptical loop B."""
    th = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    dth = 2.0 * math.pi / n_seg
    r0 = 1.0

    pts_a = np.column_stack([-0.5 * r_sep + r0 * np.cos(th), r0 * np.sin(th), np.zeros_like(th)])
    d_a = np.column_stack([-r0 * np.sin(th), r0 * np.cos(th), np.zeros_like(th)]) * dth

    a_ell = 0.5 * r_sep + 1.0
    x_c_b = 1.0 if linked else (0.5 * r_sep + a_ell + 2.0)
    b_z = 1.0
    pts_b = np.column_stack([x_c_b + a_ell * np.cos(th), np.zeros_like(th), b_z * np.sin(th)])
    d_b = np.column_stack([-a_ell * np.sin(th), np.zeros_like(th), b_z * np.cos(th)]) * dth
    return pts_a, d_a, pts_b, d_b


def _run_l1b_topological_gw_linking() -> Dict[str, Any]:
    """L1B: Pure-gauge exterior KR SymPy 0-residuals & Gauss-Whitehead R^0 linking."""
    t_s, x_s, y_s, z_s = sp.symbols("t x y z", real=True)
    coords = (t_s, x_s, y_s, z_s)
    lam = [sp.Function(f"Lam_{mu}")(*coords) for mu in range(4)]

    b_mat = [
        [sp.diff(lam[nu], coords[mu]) - sp.diff(lam[mu], coords[nu]) for nu in range(4)]
        for mu in range(4)
    ]

    h_res_max = 0
    h_tensor: Dict[Tuple[int, int, int], sp.Expr] = {}
    for mu in range(4):
        for nu in range(4):
            for rho in range(4):
                val = sp.expand(
                    sp.diff(b_mat[nu][rho], coords[mu])
                    + sp.diff(b_mat[rho][mu], coords[nu])
                    + sp.diff(b_mat[mu][nu], coords[rho])
                )
                h_tensor[(mu, nu, rho)] = val
                if val != 0:
                    h_res_max += 1

    eta = (-1, 1, 1, 1)
    h2 = sp.expand(
        sum(
            eta[a] * eta[b] * eta[c] * h_tensor[(a, b, c)] ** 2
            for a in range(4)
            for b in range(4)
            for c in range(4)
        )
    )

    t_res_max = 0
    for mu in range(4):
        for nu in range(4):
            term1 = sum(
                eta[a] * eta[b] * h_tensor[(mu, a, b)] * h_tensor[(nu, a, b)]
                for a in range(4)
                for b in range(4)
            )
            t_munu = sp.expand(
                sp.Rational(1, 2) * term1 - sp.Rational(1, 12) * (eta[mu] if mu == nu else 0) * h2
            )
            if t_munu != 0:
                t_res_max += 1

    sigma_ws = [
        [
            sp.Symbol(f"Sig_{a}{b}", real=True)
            if a < b
            else (-sp.Symbol(f"Sig_{b}{a}", real=True) if a > b else sp.Integer(0))
            for b in range(4)
        ]
        for a in range(4)
    ]
    f_res_max = 0
    for mu in range(4):
        f_mu = sp.expand(
            sp.Rational(1, 2)
            * sum(h_tensor[(mu, nu, rho)] * sigma_ws[nu][rho] for nu in range(4) for rho in range(4))
        )
        if f_mu != 0:
            f_res_max += 1

    # Exterior vortex Aharonov-Bohm / Hopf holonomy: B_z === 0, Phi_GW(R) = 2*pi, dPhi/dR = 0
    r_sym, phi_sym = sp.symbols("R phi", positive=True, real=True)
    r2_xy = x_s**2 + y_s**2
    ax = -y_s / (2 * sp.pi * r2_xy)
    ay = x_s / (2 * sp.pi * r2_xy)
    bz_ext = sp.cancel(sp.diff(ay, x_s) - sp.diff(ax, y_s))
    integrand_hol = sp.trigsimp(
        ax.subs({x_s: r_sym * sp.cos(phi_sym), y_s: r_sym * sp.sin(phi_sym)}) * (-r_sym * sp.sin(phi_sym))
        + ay.subs({x_s: r_sym * sp.cos(phi_sym), y_s: r_sym * sp.sin(phi_sym)}) * (r_sym * sp.cos(phi_sym))
    )
    phi_gw_sym = sp.simplify(2 * sp.pi * sp.integrate(integrand_hol, (phi_sym, 0, 2 * sp.pi)))
    phi_gw_diff = sp.simplify(phi_gw_sym - 2 * sp.pi)
    d_phi_gw_dr = sp.simplify(sp.diff(phi_gw_sym, r_sym))

    lam_scale = sp.symbols("lambda", positive=True)
    gauss_scale_exp = sp.simplify(sp.diff((lam_scale**2 * lam_scale) / (lam_scale**3), lam_scale))

    assert h_res_max == 0 and t_res_max == 0 and f_res_max == 0
    assert bz_ext == 0 and phi_gw_diff == 0 and d_phi_gw_dr == 0 and gauss_scale_exp == 0

    # Numerical Gauss-Whitehead linking quadrature
    r_values = [2.0, 4.0, 8.0, 16.0]
    n_segs = [128, 256]
    scaled_results: Dict[int, List[Tuple[float, float, float]]] = {}
    stretched_results: Dict[int, List[Tuple[float, float, float]]] = {}

    for n_seg in n_segs:
        sc_list = []
        st_list = []
        for rv in r_values:
            pa, da, pb, db = _make_scaled_hopf_link(rv, n_seg, linked=True)
            lk_l = abs(_gauss_linking_integral(pa, da, pb, db))
            pa_u, da_u, pb_u, db_u = _make_scaled_hopf_link(rv, n_seg, linked=False)
            lk_u = abs(_gauss_linking_integral(pa_u, da_u, pb_u, db_u))
            sc_list.append((rv, lk_l, lk_u))

            pa2, da2, pb2, db2 = _make_stretched_flux_tube_link(rv, n_seg, linked=True)
            lk_l2 = abs(_gauss_linking_integral(pa2, da2, pb2, db2))
            pa2_u, da2_u, pb2_u, db2_u = _make_stretched_flux_tube_link(rv, n_seg, linked=False)
            lk_u2 = abs(_gauss_linking_integral(pa2_u, da2_u, pb2_u, db2_u))
            st_list.append((rv, lk_l2, lk_u2))

        scaled_results[n_seg] = sc_list
        stretched_results[n_seg] = st_list

    max_err_scaled_linked = max(abs(lkl - 1.0) for n_seg in n_segs for _, lkl, _ in scaled_results[n_seg])
    max_err_scaled_unlinked = max(abs(lku) for n_seg in n_segs for _, _, lku in scaled_results[n_seg])
    max_err_stretched_linked = max(abs(lkl - 1.0) for n_seg in n_segs for _, lkl, _ in stretched_results[n_seg])
    max_err_stretched_unlinked = max(abs(lku) for n_seg in n_segs for _, _, lku in stretched_results[n_seg])
    max_err_stretched_linked_n256 = max(abs(lkl - 1.0) for _, lkl, _ in stretched_results[256])

    assert max_err_scaled_linked < 1e-13 and max_err_scaled_unlinked < 1e-13
    assert max_err_stretched_linked < 1e-5 and max_err_stretched_unlinked < 1e-13

    return {
        "epistemic_status": "DERIVED_VPFT_CLASSICAL_OBSTRUCTION",
        "sympy_nonzero_residuals": {
            "H": h_res_max,
            "T_KR": t_res_max,
            "F_cl": f_res_max,
            "Bz_ext": int(bz_ext != 0),
            "phi_gw_minus_2pi": int(phi_gw_diff != 0),
            "d_phi_gw_dR": int(d_phi_gw_dr != 0),
            "gauss_scale_deriv": int(gauss_scale_exp != 0),
        },
        "r_values": r_values,
        "n_segs": n_segs,
        "max_err_scaled_linked": max_err_scaled_linked,
        "max_err_scaled_unlinked": max_err_scaled_unlinked,
        "max_err_stretched_linked": max_err_stretched_linked,
        "max_err_stretched_unlinked": max_err_stretched_unlinked,
        "max_err_stretched_linked_n256": max_err_stretched_linked_n256,
        "verdict": "GO_TOPOLOGICAL_HOLONOMY_R0_STRESS_FREE_BUT_CLASSICAL_FORCE_VANISHES",
    }


# =============================================================================
# LEVEL 2A (NG-IV.54): BOHR-VAN LEEUWEN TOPOLOGICAL GAUGE OBSTRUCTION
# =============================================================================


def _solve_2d_hall_fp_stationary(
    n_grid: int,
    v0: float,
    t_temp: float,
    gamma: float,
    g_kappa: float,
) -> Dict[str, Any]:
    """Solve 2D conservative Hall-Fokker-Planck stationary PDE on [-pi, pi)^2."""
    h = 2.0 * math.pi / n_grid
    q = -math.pi + np.arange(n_grid, dtype=np.float64) * h

    def _d_h_fields(xa: np.ndarray, xb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        b_ab = 2.0 * g_kappa * np.cos(xa - xb)
        denom = gamma * gamma + b_ab * b_ab
        d_f = gamma / denom
        h_f = b_ab / denom
        dh_db = (gamma * gamma - b_ab * b_ab) / (denom * denom)
        db_dx = -2.0 * g_kappa * np.sin(xa - xb)
        db_dy = +2.0 * g_kappa * np.sin(xa - xb)
        return d_f, h_f, dh_db * db_dx, dh_db * db_dy

    qa_c, qb_c = np.meshgrid(q, q, indexing="ij")
    qa_xf = qa_c + 0.5 * h
    qb_xf = qb_c
    d_xf, h_xf, _, dh_dy_xf = _d_h_fields(qa_xf, qb_xf)
    drift_x_xf = d_xf * (v0 * np.sin(qa_xf)) + h_xf * (v0 * np.sin(qb_xf)) - t_temp * dh_dy_xf
    diff_x_xf = d_xf * t_temp

    qa_yf = qa_c
    qb_yf = qb_c + 0.5 * h
    d_yf, h_yf, dh_dx_yf, _ = _d_h_fields(qa_yf, qb_yf)
    drift_y_yf = d_yf * (v0 * np.sin(qb_yf)) - h_yf * (v0 * np.sin(qa_yf)) + t_temp * dh_dx_yf
    diff_y_yf = d_yf * t_temp

    n_tot = n_grid * n_grid
    ii, jj = np.meshgrid(np.arange(n_grid), np.arange(n_grid), indexing="ij")
    idx_c = (ii * n_grid + jj).ravel()
    idx_xp = (((ii + 1) % n_grid) * n_grid + jj).ravel()
    idx_xm = (((ii - 1) % n_grid) * n_grid + jj).ravel()
    idx_yp = (ii * n_grid + ((jj + 1) % n_grid)).ravel()
    idx_ym = (ii * n_grid + ((jj - 1) % n_grid)).ravel()

    inv_h2 = 1.0 / (h * h)
    inv_2h = 1.0 / (2.0 * h)

    dxp = diff_x_xf.ravel()
    dxm = np.roll(diff_x_xf, 1, axis=0).ravel()
    axp = drift_x_xf.ravel()
    axm = np.roll(drift_x_xf, 1, axis=0).ravel()

    dyp = diff_y_yf.ravel()
    dym = np.roll(diff_y_yf, 1, axis=1).ravel()
    ayp = drift_y_yf.ravel()
    aym = np.roll(drift_y_yf, 1, axis=1).ravel()

    c_xp = dxp * inv_h2 + axp * inv_2h
    c_xm = dxm * inv_h2 - axm * inv_2h
    c_yp = dyp * inv_h2 + ayp * inv_2h
    c_ym = dym * inv_h2 - aym * inv_2h
    c_cc = -(dxp + dxm + dyp + dym) * inv_h2 + (axp - axm + ayp - aym) * inv_2h

    rows = np.concatenate([idx_c, idx_c, idx_c, idx_c, idx_c])
    cols = np.concatenate([idx_c, idx_xp, idx_xm, idx_yp, idx_ym])
    vals = np.concatenate([c_cc, c_xp, c_xm, c_yp, c_ym])

    l_fp = csc_matrix((vals, (rows, cols)), shape=(n_tot, n_tot))
    col_sum_max = float(np.max(np.abs(np.asarray(l_fp.sum(axis=0)).ravel())))

    # Replace last row with normalization constraint sum(rho) * h^2 = 1
    l_mod = l_fp.tolil()
    l_mod[-1, :] = h * h
    rhs = np.zeros(n_tot, dtype=np.float64)
    rhs[-1] = 1.0
    rho_num = spsolve(l_mod.tocsc(), rhs).reshape((n_grid, n_grid))

    v_exact = v0 * (1.0 - np.cos(qa_c)) + v0 * (1.0 - np.cos(qb_c))
    rho_ex = np.exp(-v_exact / t_temp)
    rho_ex /= float(np.sum(rho_ex) * h * h)

    err_l2 = float(math.sqrt(h * h * np.sum((rho_num - rho_ex) ** 2)))

    ln_rho = np.log(np.maximum(rho_num, 1e-300))
    c_ab = (
        np.roll(np.roll(ln_rho, -1, axis=0), -1, axis=1)
        - np.roll(np.roll(ln_rho, -1, axis=0), 1, axis=1)
        - np.roll(np.roll(ln_rho, 1, axis=0), -1, axis=1)
        + np.roll(np.roll(ln_rho, 1, axis=0), 1, axis=1)
    ) / (4.0 * h * h)
    c_ab_rms = float(math.sqrt(np.mean(c_ab * c_ab)))
    corr_sin = float(np.sum(rho_num * np.sin(qa_c) * np.sin(qb_c)) * h * h)

    rho_init = 1.0 + 0.5 * np.cos(qa_c - qb_c)
    rho_init /= float(np.sum(rho_init) * h * h)
    hall_transient_rate = float(np.max(np.abs(l_fp @ rho_init.ravel())))

    return {
        "n_grid": n_grid,
        "h": h,
        "col_sum_max": col_sum_max,
        "err_l2": err_l2,
        "c_ab_rms": c_ab_rms,
        "corr_sin": corr_sin,
        "hall_transient_rate": hall_transient_rate,
    }


def _solve_2d_quantum_peierls_ground(
    n_grid: int,
    v0: float,
    g_kappa: float,
    hbar: float = 1.0,
    mass: float = 1.0,
) -> Dict[str, Any]:
    """Solve 2D gauge-covariant Schrodinger ground state on [-pi, pi)^2 with Peierls links
    using shift-invert eigsh near sigma=0 for fast, high-precision convergence."""
    h = 2.0 * math.pi / n_grid
    q = -math.pi + np.arange(n_grid, dtype=np.float64) * h
    qa_c, qb_c = np.meshgrid(q, q, indexing="ij")

    ax_xf = g_kappa * np.sin((qa_c + 0.5 * h) - qb_c)
    ay_yf = g_kappa * np.sin(qa_c - (qb_c + 0.5 * h))
    ux_p = np.exp(-1j * (h / hbar) * ax_xf)
    uy_p = np.exp(-1j * (h / hbar) * ay_yf)

    kin = (hbar * hbar) / (2.0 * mass * h * h)
    v_pot = v0 * (1.0 - np.cos(qa_c)) + v0 * (1.0 - np.cos(qb_c))

    n_tot = n_grid * n_grid
    ii, jj = np.meshgrid(np.arange(n_grid), np.arange(n_grid), indexing="ij")
    idx_c = (ii * n_grid + jj).ravel()
    idx_xp = (((ii + 1) % n_grid) * n_grid + jj).ravel()
    idx_xm = (((ii - 1) % n_grid) * n_grid + jj).ravel()
    idx_yp = (ii * n_grid + ((jj + 1) % n_grid)).ravel()
    idx_ym = (ii * n_grid + ((jj - 1) % n_grid)).ravel()

    diag_v = (4.0 * kin + v_pot).ravel().astype(np.complex128)
    off_xp = (-kin * ux_p).ravel()
    off_xm = (-kin * np.conj(np.roll(ux_p, 1, axis=0))).ravel()
    off_yp = (-kin * uy_p).ravel()
    off_ym = (-kin * np.conj(np.roll(uy_p, 1, axis=1))).ravel()

    rows = np.concatenate([idx_c, idx_c, idx_c, idx_c, idx_c])
    cols = np.concatenate([idx_c, idx_xp, idx_xm, idx_yp, idx_ym])
    vals = np.concatenate([diag_v, off_xp, off_xm, off_yp, off_ym])

    h_mat = csc_matrix((vals, (rows, cols)), shape=(n_tot, n_tot))
    # H_QM is strictly positive semi-definite (V >= 0, Peierls kinetic >= 0), so sigma=-0.1
    # targets the lowest eigenvalues directly via sparse LU shift-invert.
    evals, evecs = eigsh(h_mat, k=2, sigma=-0.1, which="LM", tol=1e-12)
    order = np.argsort(evals.real)
    e0 = float(evals[order[0]].real)
    e1 = float(evals[order[1]].real)
    psi0 = evecs[:, order[0]].reshape((n_grid, n_grid))
    rho0 = np.abs(psi0) ** 2
    rho0 /= float(np.sum(rho0) * h * h)

    ln_rho0 = np.log(np.maximum(rho0, 1e-300))
    c_ab = (
        np.roll(np.roll(ln_rho0, -1, axis=0), -1, axis=1)
        - np.roll(np.roll(ln_rho0, -1, axis=0), 1, axis=1)
        - np.roll(np.roll(ln_rho0, 1, axis=0), -1, axis=1)
        + np.roll(np.roll(ln_rho0, 1, axis=0), 1, axis=1)
    ) / (4.0 * h * h)
    c_ab_max = float(np.max(np.abs(c_ab)))
    c_ab_rms = float(math.sqrt(np.mean(c_ab * c_ab)))
    corr_sin = float(np.sum(rho0 * np.sin(qa_c) * np.sin(qb_c)) * h * h)

    return {
        "n_grid": n_grid,
        "h": h,
        "e0": e0,
        "e1": e1,
        "c_ab_max": c_ab_max,
        "c_ab_rms": c_ab_rms,
        "corr_sin": corr_sin,
    }


def _run_4d_lorentz_langevin_sde(
    v0: float,
    t_temp: float,
    gamma: float,
    g_kappa: float,
    n_traj: int = 6000,
    n_steps: int = 800,
    dt: float = 0.03,
) -> Dict[str, Any]:
    """Underdamped 4D (q_A, q_B, v_A, v_B) Langevin SDE with exact Lorentz force
    g_KR B_AB(q_A, q_B) J v via symmetric Boris-BAOAB splitting."""
    rng = np.random.default_rng(MASTER_SEED + 201)
    q_a = rng.uniform(-math.pi, math.pi, size=n_traj)
    q_b = q_a.copy()
    v_a = rng.normal(0.0, math.sqrt(t_temp), size=n_traj)
    v_b = rng.normal(0.0, math.sqrt(t_temp), size=n_traj)

    corr_init = float(np.corrcoef(np.sin(q_a), np.sin(q_b))[0, 1])

    c_ou = math.exp(-gamma * dt)
    s_ou = math.sqrt(t_temp * (1.0 - c_ou * c_ou))
    half_dt = 0.5 * dt
    two_pi = 2.0 * math.pi

    for _ in range(n_steps):
        b_ab = 2.0 * g_kappa * np.cos(q_a - q_b)
        v_a -= half_dt * v0 * np.sin(q_a)
        v_b -= half_dt * v0 * np.sin(q_b)

        th = half_dt * b_ab
        ct, st = np.cos(th), np.sin(th)
        v_a, v_b = ct * v_a + st * v_b, -st * v_a + ct * v_b

        q_a = (q_a + half_dt * v_a + math.pi) % two_pi - math.pi
        q_b = (q_b + half_dt * v_b + math.pi) % two_pi - math.pi

        v_a = c_ou * v_a + s_ou * rng.standard_normal(n_traj)
        v_b = c_ou * v_b + s_ou * rng.standard_normal(n_traj)

        q_a = (q_a + half_dt * v_a + math.pi) % two_pi - math.pi
        q_b = (q_b + half_dt * v_b + math.pi) % two_pi - math.pi

        b_ab = 2.0 * g_kappa * np.cos(q_a - q_b)
        th = half_dt * b_ab
        ct, st = np.cos(th), np.sin(th)
        v_a, v_b = ct * v_a + st * v_b, -st * v_a + ct * v_b

        v_a -= half_dt * v0 * np.sin(q_a)
        v_b -= half_dt * v0 * np.sin(q_b)

    corr_final = float(np.corrcoef(np.sin(q_a), np.sin(q_b))[0, 1])
    chsh_pairs = [
        (0.0, math.pi / 4.0),
        (0.0, -math.pi / 4.0),
        (math.pi / 2.0, math.pi / 4.0),
        (math.pi / 2.0, -math.pi / 4.0),
    ]
    e_vals = [
        float(
            np.mean(
                np.where(np.cos(q_a - a) >= 0.0, 1.0, -1.0)
                * np.where(np.cos(q_b - b) >= 0.0, 1.0, -1.0)
            )
        )
        for a, b in chsh_pairs
    ]
    s_chsh_sde = abs(e_vals[0] + e_vals[1] + e_vals[2] - e_vals[3])

    return {
        "n_traj": n_traj,
        "corr_init": corr_init,
        "corr_final": corr_final,
        "s_chsh_sde": s_chsh_sde,
        "ke_mean": float(0.5 * np.mean(v_a * v_a + v_b * v_b)),
    }


def _run_l2a_bohr_van_leeuwen() -> Dict[str, Any]:
    """L2A (NG-IV.54): Bohr-van Leeuwen topological gauge obstruction (SymPy + 3-grid FP/QM + SDE)."""
    qa, qb, pa, pb = sp.symbols("q_A q_B p_A p_B", real=True)
    m_s, beta_s, g_s, hbar_s = sp.symbols("m beta g_KR hbar", positive=True, real=True)
    a_a = sp.Function("A_A")(qa, qb)
    a_b = sp.Function("A_B")(qa, qb)
    v_a = sp.Function("V_A")(qa)
    v_b = sp.Function("V_B")(qb)

    h_cl = ((pa - g_s * a_a) ** 2 + (pb - g_s * a_b) ** 2) / (2 * m_s) + v_a + v_b
    ua, ub = sp.symbols("u_A u_B", real=True)
    h_shifted = sp.expand(h_cl.subs({pa: ua + g_s * a_a, pb: ub + g_s * a_b}))
    jac_shift = sp.Matrix(
        [
            [sp.diff(ua + g_s * a_a, ua), sp.diff(ua + g_s * a_a, ub)],
            [sp.diff(ub + g_s * a_b, ua), sp.diff(ub + g_s * a_b, ub)],
        ]
    ).det()
    rho_unnorm = sp.simplify(
        sp.integrate(
            sp.integrate(sp.exp(-beta_s * h_shifted), (ua, -sp.oo, sp.oo)),
            (ub, -sp.oo, sp.oo),
        )
        * jac_shift
    )
    c_ab_eq_sym = sp.simplify(sp.diff(sp.log(rho_unnorm), qa, qb))
    d_rho_dg_sym = sp.simplify(sp.diff(rho_unnorm, g_s))

    # Quantum Madelung gauge-covariant kinetic density expansion
    rho_f = sp.Function("rho")(qa, qb)
    s_f = sp.Function("S")(qa, qb)
    psi_mad = sp.sqrt(rho_f) * sp.exp(sp.I * s_f / hbar_s)
    psi_conj = sp.sqrt(rho_f) * sp.exp(-sp.I * s_f / hbar_s)
    d_a_psi = -sp.I * hbar_s * sp.diff(psi_mad, qa) - g_s * a_a * psi_mad
    d_b_psi = -sp.I * hbar_s * sp.diff(psi_mad, qb) - g_s * a_b * psi_mad
    d_a_conj = sp.I * hbar_s * sp.diff(psi_conj, qa) - g_s * a_a * psi_conj
    d_b_conj = sp.I * hbar_s * sp.diff(psi_conj, qb) - g_s * a_b * psi_conj
    t_qm_expanded = sp.expand((d_a_psi * d_a_conj + d_b_psi * d_b_conj) / (2 * m_s))
    t_qm_target = sp.expand(
        rho_f * ((sp.diff(s_f, qa) - g_s * a_a) ** 2 + (sp.diff(s_f, qb) - g_s * a_b) ** 2) / (2 * m_s)
        + hbar_s**2 * (sp.diff(rho_f, qa) ** 2 + sp.diff(rho_f, qb) ** 2) / (8 * m_s * rho_f)
    )
    qm_split_res = sp.cancel(t_qm_expanded - t_qm_target)

    # Byers-Yang flat torus Aharonov-Bohm holonomy persistence
    phi_s = sp.symbols("Phi", real=True)
    e_ab_qm = hbar_s**2 * (0 - phi_s / (2 * sp.pi)) ** 2 / (2 * m_s)
    de_ab_dphi = sp.simplify(sp.diff(e_ab_qm, phi_s))

    assert jac_shift == 1 and c_ab_eq_sym == 0 and d_rho_dg_sym == 0
    assert qm_split_res == 0 and de_ab_dphi != 0

    # 3-grid (32^2, 48^2, 64^2) numerical Hall-FP vs. Quantum Peierls ground state
    grids = [32, 48, 64]
    v0 = 0.8
    t_temp = 1.0
    gamma = 1.0
    g_kappa = 0.55

    fp_res: Dict[int, Dict[str, Any]] = {}
    qm_res: Dict[int, Dict[str, Any]] = {}
    for ng in grids:
        fp_res[ng] = _solve_2d_hall_fp_stationary(ng, v0=v0, t_temp=t_temp, gamma=gamma, g_kappa=g_kappa)
        qm_res[ng] = _solve_2d_quantum_peierls_ground(ng, v0=v0, g_kappa=g_kappa, hbar=1.0, mass=1.0)

    n_c, n_m, n_f = grids
    r1 = float(n_m) / float(n_c)
    r2 = float(n_f) / float(n_m)
    p_fp_err = _richardson_order(fp_res[n_c]["err_l2"], fp_res[n_m]["err_l2"], fp_res[n_f]["err_l2"], r1, r2)
    p_fp_cab = _richardson_order(fp_res[n_c]["c_ab_rms"], fp_res[n_m]["c_ab_rms"], fp_res[n_f]["c_ab_rms"], r1, r2)

    p_qm_e0 = _solve_nonuniform_richardson_order(
        qm_res[n_c]["e0"], qm_res[n_m]["e0"], qm_res[n_f]["e0"], 1.0 / n_c, 1.0 / n_m, 1.0 / n_f
    )
    p_qm_cab = _solve_nonuniform_richardson_order(
        qm_res[n_c]["c_ab_rms"], qm_res[n_m]["c_ab_rms"], qm_res[n_f]["c_ab_rms"], 1.0 / n_c, 1.0 / n_m, 1.0 / n_f
    )
    p_qm_corr = _solve_nonuniform_richardson_order(
        qm_res[n_c]["corr_sin"], qm_res[n_m]["corr_sin"], qm_res[n_f]["corr_sin"], 1.0 / n_c, 1.0 / n_m, 1.0 / n_f
    )

    sde_res = _run_4d_lorentz_langevin_sde(
        v0=v0, t_temp=t_temp, gamma=gamma, g_kappa=g_kappa, n_traj=6000, n_steps=800, dt=0.03
    )

    assert all(fp_res[ng]["col_sum_max"] < 1e-11 for ng in grids)
    assert 1.95 <= p_fp_err[1] <= 2.05 and 1.85 <= p_fp_cab[1] <= 2.15
    assert fp_res[n_f]["c_ab_rms"] < 5e-3 and abs(fp_res[n_f]["corr_sin"]) < 1e-4
    assert 1.95 <= p_qm_e0 <= 2.05 and 1.65 <= p_qm_cab <= 2.15 and 1.95 <= p_qm_corr <= 2.05
    assert qm_res[n_f]["c_ab_max"] > 0.8 and qm_res[n_f]["c_ab_rms"] > 0.1 and abs(qm_res[n_f]["corr_sin"]) > 0.01
    assert abs(sde_res["corr_final"]) < 0.05 and sde_res["s_chsh_sde"] <= 2.0

    return {
        "nogo_id": "NG-IV.54",
        "epistemic_status": "DERIVED_CLASSICAL_OBSTRUCTION_VS_QUANTUM_DIAGNOSTIC",
        "sympy_nonzero_residuals": {
            "jacobian_minus_1": int(jac_shift - 1 != 0),
            "d_rho_eq_dg": int(d_rho_dg_sym != 0),
            "c_ab_eq": int(c_ab_eq_sym != 0),
            "qm_madelung_kinetic_split": int(qm_split_res != 0),
            "byers_yang_dE_dPhi_nonzero": bool(de_ab_dphi != 0),
        },
        "grids": grids,
        "fp_col_sum_max": {ng: fp_res[ng]["col_sum_max"] for ng in grids},
        "fp_l2_errors": {ng: fp_res[ng]["err_l2"] for ng in grids},
        "fp_c_ab_rms": {ng: fp_res[ng]["c_ab_rms"] for ng in grids},
        "fp_c_ab_finest": fp_res[n_f]["c_ab_rms"],
        "fp_corr_sin_finest": fp_res[n_f]["corr_sin"],
        "fp_hall_transient_rate_finest": fp_res[n_f]["hall_transient_rate"],
        "fp_p_l2": p_fp_err,
        "fp_p_cab": p_fp_cab,
        "qm_e0": {ng: qm_res[ng]["e0"] for ng in grids},
        "qm_gap_finest": qm_res[n_f]["e1"] - qm_res[n_f]["e0"],
        "qm_c_ab_max": {ng: qm_res[ng]["c_ab_max"] for ng in grids},
        "qm_c_ab_max_finest": qm_res[n_f]["c_ab_max"],
        "qm_c_ab_rms_finest": qm_res[n_f]["c_ab_rms"],
        "qm_corr_sin_finest": qm_res[n_f]["corr_sin"],
        "qm_p_e0": p_qm_e0,
        "qm_p_cab": p_qm_cab,
        "qm_p_corr": p_qm_corr,
        "sde_n_traj": sde_res["n_traj"],
        "sde_corr_init": sde_res["corr_init"],
        "sde_corr_final": sde_res["corr_final"],
        "sde_ke_mean": sde_res["ke_mean"],
        "sde_s_chsh": sde_res["s_chsh_sde"],
        "convergence_order_verified": True,
        "verdict": "NOGO_CONFIRMED_BOHR_VAN_LEEUWEN_BLOCKS_CLASSICAL_HOLONOMY_CORRELATIONS",
    }


# =============================================================================
# LEVEL 2B (NG-IV.55): INCOMPRESSIBLE ELLIPTIC DECAY & GISIN-BOHM SIGNALING
# =============================================================================


def _dipolar_manton_energy_quadrature(
    r_sep: float, qa: float, qb: float, n_theta: int = 32, n_phi: int = 64
) -> float:
    """Compute incompressible elliptic dipolar interaction energy U_int(q_A, q_B; R)
    via Gauss-Legendre surface-flux integral on a sphere of radius eps=0.25 around B."""
    eps = 0.25
    da = np.array([math.sin(qa), 0.0, math.cos(qa)])
    db = np.array([math.sin(qb), 0.0, math.cos(qb)])
    mu_nodes, mu_wts = np.polynomial.legendre.leggauss(n_theta)
    phi_nodes = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    dphi = 2.0 * math.pi / n_phi

    mu_g, phi_g = np.meshgrid(mu_nodes, phi_nodes, indexing="ij")
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - mu_g * mu_g))
    nx = sin_th * np.cos(phi_g)
    ny = sin_th * np.sin(phi_g)
    nz = mu_g

    rx = eps * nx
    ry = eps * ny
    rz = r_sep + eps * nz
    r3 = (rx * rx + ry * ry + rz * rz) ** 1.5
    phi_a = (da[0] * rx + da[1] * ry + da[2] * rz) / (4.0 * math.pi * r3)
    ndb = nx * db[0] + ny * db[1] + nz * db[2]

    integ = np.sum(mu_wts[:, None] * phi_a * ndb) * dphi
    return float((3.0 / (4.0 * math.pi * eps)) * integ)


def _run_l2b_elliptic_decay_and_signaling_audit() -> Dict[str, Any]:
    """L2B (NG-IV.55): Incompressible elliptic O(1/R^3) decay + Gisin-Bohm signaling audit."""
    r_sweep = np.array([2.0, 4.0, 8.0, 16.0, 32.0], dtype=np.float64)
    qa_test, qb_test = 0.4, 0.4
    u_quad = np.array([_dipolar_manton_energy_quadrature(float(r), qa_test, qb_test) for r in r_sweep])
    u_exact = np.array(
        [
            (math.sin(qa_test) * math.sin(qb_test) - 2.0 * math.cos(qa_test) * math.cos(qb_test))
            / (4.0 * math.pi * r**3)
            for r in r_sweep
        ]
    )
    quad_rel_err = float(np.max(np.abs(u_quad - u_exact) / np.abs(u_exact)))
    slope_dip, _ = np.polyfit(np.log(r_sweep), np.log(np.abs(u_quad)), 1)
    decay_exp = -float(slope_dip)

    n_q = 48
    q_pts = np.linspace(-math.pi, math.pi, n_q, endpoint=False)
    dq = 2.0 * math.pi / n_q
    qa_m, qb_m = np.meshgrid(q_pts, q_pts, indexing="ij")
    c_boltz_r = []
    for rv in r_sweep:
        u_grid = (np.sin(qa_m) * np.sin(qb_m) - 2.0 * np.cos(qa_m) * np.cos(qb_m)) / (4.0 * math.pi * rv**3)
        w = np.exp(-u_grid)
        w /= float(np.sum(w) * dq * dq)
        c_boltz_r.append(float(np.sum(w * np.cos(qa_m) * np.cos(qb_m)) * dq * dq))
    slope_corr, _ = np.polyfit(np.log(r_sweep), np.log(np.abs(c_boltz_r)), 1)

    # DIAGNOSTIC COMPARISON MODELS (Gisin-Bohm signaling audit; NOT derived VPFT dynamics)
    rng = np.random.default_rng(MASTER_SEED + 202)
    n_traj = 8000

    # Diagnostic Model S1: Ad-hoc classical nonlocal elliptic drift u_A(q_A, q_B; alpha, beta)
    alpha_fixed = 0.0
    beta_1 = 0.0
    beta_2 = math.pi / 2.0
    lam_nl = 0.65
    dt_s1 = 0.02
    n_steps_s1 = 80

    q0_a = rng.normal(0.0, 0.7, size=n_traj)
    q0_b = 0.8 * q0_a + rng.normal(0.0, 0.4, size=n_traj)

    def _evolve_model_s1(beta_val: float) -> float:
        qa_s = q0_a.copy()
        qb_s = q0_b.copy()
        cos_b = math.cos(beta_val)
        for _ in range(n_steps_s1):
            ua = 0.5 * np.tanh(qa_s - alpha_fixed) + lam_nl * cos_b * np.exp(-0.25 * (qa_s - qb_s) ** 2)
            ub = 0.5 * np.tanh(qb_s - beta_val)
            qa_s += dt_s1 * ua
            qb_s += dt_s1 * ub
        return float(np.mean(qa_s >= 0.0))

    p_s1_b1 = _evolve_model_s1(beta_1)
    p_s1_b2 = _evolve_model_s1(beta_2)
    sig_s1 = abs(p_s1_b1 - p_s1_b2)
    se_s1 = math.sqrt((p_s1_b1 * (1.0 - p_s1_b1) + p_s1_b2 * (1.0 - p_s1_b2)) / n_traj)
    z_s1 = sig_s1 / max(se_s1, 1e-12)

    # Diagnostic Model S2: Exact Bohmian singlet velocity field paired with non-equilibrium rho_0 != |Psi_0|^2
    xa_neq = rng.normal(0.0, 1.0, size=n_traj)
    xb_neq = rng.normal(1.2, 0.6, size=n_traj)

    p_s2_b1 = _evolve_bohmian_singlet_batch(
        xa_neq, xb_neq, alpha=0.0, beta=0.0, mu=1.6, sigma=1.0, t_end=2.8, n_steps=70
    )[0]
    p_s2_b2 = _evolve_bohmian_singlet_batch(
        xa_neq, xb_neq, alpha=0.0, beta=math.pi, mu=1.6, sigma=1.0, t_end=2.8, n_steps=70
    )[0]
    sig_s2 = abs(p_s2_b1 - p_s2_b2)
    se_s2 = math.sqrt((p_s2_b1 * (1.0 - p_s2_b1) + p_s2_b2 * (1.0 - p_s2_b2)) / n_traj)
    z_s2 = sig_s2 / max(se_s2, 1e-12)

    assert abs(decay_exp - 3.0) < 1e-4 and quad_rel_err < 1e-10
    assert abs((-float(slope_corr)) - 3.0) < 1e-3
    assert sig_s1 > 0.25 and z_s1 > 20.0
    assert sig_s2 > 0.50 and z_s2 > 40.0

    return {
        "nogo_id": "NG-IV.55",
        "epistemic_status": "DERIVED_CLASSICAL_OBSTRUCTION_AND_DIAGNOSTIC_SIGNALING_MODELS",
        "r_sweep": [float(r) for r in r_sweep],
        "dipolar_decay_exp": decay_exp,
        "quad_rel_err": quad_rel_err,
        "boltzmann_corr_decay_exp": float(-slope_corr),
        "diagnostic_model_s1_adhoc_nonlocal_drift": {
            "model_role": "DIAGNOSTIC_COMPARISON_MODEL",
            "n_traj": n_traj,
            "p_a_plus_beta1": p_s1_b1,
            "p_a_plus_beta2": p_s1_b2,
            "delta_p_sig": sig_s1,
            "z_score": z_s1,
        },
        "diagnostic_model_s2_noneq_bohmian_guidance": {
            "model_role": "DIAGNOSTIC_COMPARISON_MODEL",
            "n_traj": n_traj,
            "p_a_plus_beta1": p_s2_b1,
            "p_a_plus_beta2": p_s2_b2,
            "delta_p_sig": sig_s2,
            "z_score": z_s2,
        },
        "verdict": "NOGO_CONFIRMED_ELLIPTIC_DECAYS_1_R3_AND_ADHOC_NONLOCAL_DRIFT_SIGNALS",
    }


def section1_retarded_kr_bvl_and_signaling_nogos() -> Dict[str, Any]:
    """Run Section 1 of Round 20:
      - L1A: 3-grid (200, 400, 800) causal 1+1D KR wave & retarded CHSH <= 2.0
      - L1B: Exterior pure-gauge KR SymPy 0-residuals & Gauss-Whitehead R^0 linking
      - L2A (NG-IV.54): Bohr-van Leeuwen topological gauge obstruction (SymPy + 3-grid FP/QM + SDE)
      - L2B (NG-IV.55): Incompressible elliptic R^-3 decay & Gisin-Bohm signaling audit (Models S1 & S2)
    """
    t0 = time.perf_counter()
    res_l1a = _run_l1a_causal_kr_wave()
    res_l1b = _run_l1b_topological_gw_linking()
    res_l2a = _run_l2a_bohr_van_leeuwen()
    res_l2b = _run_l2b_elliptic_decay_and_signaling_audit()
    elapsed = time.perf_counter() - t0
    return {
        "l1a_causal_kr_wave": res_l1a,
        "l1b_topological_gw_linking": res_l1b,
        "l2a_bohr_van_leeuwen_nogo": res_l2a,
        "l2b_elliptic_decay_and_signaling_nogo": res_l2b,
        "passed_all_assertions": True,
        "runtime_sec": elapsed,
    }


# =============================================================================
# LEVEL 3A: JOINT M_2 MADELUNG PDE & BOHMIAN CHSH vs. Q_B -> 0 CLASSICAL HJ
# (DIAGNOSTIC COMPARISON MODEL)
# =============================================================================


def _solve_2d_spinor_schrodinger_pde(
    n_grid: int,
    l_half: float,
    alpha: float,
    beta: float,
    mu: float = 1.90,
    sigma: float = 1.30,
    t_end: float = 2.95,
    n_steps: int = 24,
) -> Dict[str, Any]:
    """Direct 2D split-step spectral PDE evolution of the 4-component singlet spinor
    Psi_{s_A, s_B}(x_A, x_B, t) in the fixed z-basis under strictly local Stern-Gerlach
    Hamiltonians H_A(alpha) + H_B(beta).

    Note: For linear Stern-Gerlach potentials V = -mu x sigma_theta, the nested
    commutators satisfy [T, [T, V]] = 0 and [V, [T, V]] = mu^2 I (scalar phase),
    so Strang splitting is exact in time for |Psi(x_A, x_B, t)|^2; n_steps=24
    provides 25 all-time marginal snapshots at negligible temporal splitting error.
    """
    dx = (2.0 * l_half) / n_grid
    x = -l_half + np.arange(n_grid, dtype=np.float64) * dx
    k = 2.0 * math.pi * sp_fft.fftfreq(n_grid, d=dx)
    xa_g, xb_g = np.meshgrid(x, x, indexing="ij")
    ka_g, kb_g = np.meshgrid(k, k, indexing="ij")

    phi0_a = (math.pi * sigma * sigma) ** (-0.25) * np.exp(-(x * x) / (2.0 * sigma * sigma))
    phi0_2d = np.outer(phi0_a, phi0_a).astype(np.complex128)
    psi = np.zeros((2, 2, n_grid, n_grid), dtype=np.complex128)
    inv_rt2 = 1.0 / math.sqrt(2.0)
    psi[0, 1] = inv_rt2 * phi0_2d
    psi[1, 0] = -inv_rt2 * phi0_2d

    dt = t_end / n_steps
    phi_half = 0.5 * dt * mu * x
    ca, sa = np.cos(phi_half), np.sin(phi_half)
    ua_00 = (ca + 1j * sa * math.cos(alpha))[None, :, None]
    ua_11 = (ca - 1j * sa * math.cos(alpha))[None, :, None]
    ua_01 = (1j * sa * math.sin(alpha))[None, :, None]

    ub_00 = (ca + 1j * sa * math.cos(beta))[None, :]
    ub_11 = (ca - 1j * sa * math.cos(beta))[None, :]
    ub_01 = (1j * sa * math.sin(beta))[None, :]

    kin_phase = np.exp(-0.5j * dt * (ka_g * ka_g + kb_g * kb_g))[None, None, :, :]

    def _apply_v_half(arr: np.ndarray) -> np.ndarray:
        t0 = ua_00 * arr[0] + ua_01 * arr[1]
        t1 = ua_01 * arr[0] + ua_11 * arr[1]
        out = np.empty_like(arr)
        out[0, 0] = ub_00 * t0[0] + ub_01 * t0[1]
        out[0, 1] = ub_01 * t0[0] + ub_11 * t0[1]
        out[1, 0] = ub_00 * t1[0] + ub_01 * t1[1]
        out[1, 1] = ub_01 * t1[0] + ub_11 * t1[1]
        return out

    rho_a_history = np.zeros((n_steps + 1, n_grid), dtype=np.float64)
    rho_init = np.sum(psi.real * psi.real + psi.imag * psi.imag, axis=(0, 1))
    rho_a_history[0] = np.sum(rho_init, axis=1) * dx

    for step in range(1, n_steps + 1):
        psi = _apply_v_half(psi)
        psi_k = sp_fft.fft2(psi, axes=(-2, -1))
        psi_k *= kin_phase
        psi = sp_fft.ifft2(psi_k, axes=(-2, -1))
        psi = _apply_v_half(psi)

        rho_t = np.sum(psi.real * psi.real + psi.imag * psi.imag, axis=(0, 1))
        rho_a_history[step] = np.sum(rho_t, axis=1) * dx

    rho_final = np.sum(psi.real * psi.real + psi.imag * psi.imag, axis=(0, 1))
    norm_final = float(np.sum(rho_final) * dx * dx)

    mask_ap = xa_g >= 0.0
    mask_bp = xb_g >= 0.0
    p_pp = float(np.sum(rho_final[mask_ap & mask_bp]) * dx * dx)
    p_pm = float(np.sum(rho_final[mask_ap & (~mask_bp)]) * dx * dx)
    p_mp = float(np.sum(rho_final[(~mask_ap) & mask_bp]) * dx * dx)
    p_mm = float(np.sum(rho_final[(~mask_ap) & (~mask_bp)]) * dx * dx)
    corr_pde = (p_pp + p_mm) - (p_pm + p_mp)

    w_same = 0.5 * (math.sin(0.5 * (alpha - beta)) ** 2)
    w_opp = 0.5 * (math.cos(0.5 * (alpha - beta)) ** 2)
    ra_p, _ = _gaussian_branch_rho_and_j(x, t_end, +1.0, mu, sigma)
    ra_m, _ = _gaussian_branch_rho_and_j(x, t_end, -1.0, mu, sigma)
    rho_analytic = w_same * (np.outer(ra_p, ra_p) + np.outer(ra_m, ra_m)) + w_opp * (
        np.outer(ra_p, ra_m) + np.outer(ra_m, ra_p)
    )
    rho_pde_l2_err = float(math.sqrt(dx * dx * np.sum((rho_final - rho_analytic) ** 2)))

    # Cross-wing Bohm quantum potential curvature d_{xA} d_{xB} Q_B[rho] at t_mid = 0.8
    t_mid = 0.8
    ram_p, _ = _gaussian_branch_rho_and_j(x, t_mid, +1.0, mu, sigma)
    ram_m, _ = _gaussian_branch_rho_and_j(x, t_mid, -1.0, mu, sigma)
    rho_mid = w_same * (np.outer(ram_p, ram_p) + np.outer(ram_m, ram_m)) + w_opp * (
        np.outer(ram_p, ram_m) + np.outer(ram_m, ram_p)
    )
    amp_mid = np.sqrt(np.maximum(rho_mid, 1e-300))
    lap_amp = (
        np.roll(amp_mid, -1, axis=0)
        + np.roll(amp_mid, 1, axis=0)
        + np.roll(amp_mid, -1, axis=1)
        + np.roll(amp_mid, 1, axis=1)
        - 4.0 * amp_mid
    ) / (dx * dx)
    q_bohm = -0.5 * lap_amp / amp_mid
    core = (np.abs(xa_g) <= 2.5) & (np.abs(xb_g) <= 2.5)
    d2_qb = (
        np.roll(np.roll(q_bohm, -1, axis=0), -1, axis=1)
        - np.roll(np.roll(q_bohm, -1, axis=0), 1, axis=1)
        - np.roll(np.roll(q_bohm, 1, axis=0), -1, axis=1)
        + np.roll(np.roll(q_bohm, 1, axis=0), 1, axis=1)
    ) / (4.0 * dx * dx)
    qb_cross_max = float(np.max(np.abs(d2_qb[core])))

    return {
        "n_grid": n_grid,
        "dx": dx,
        "norm_final": norm_final,
        "corr_pde": corr_pde,
        "rho_pde_l2_err": rho_pde_l2_err,
        "rho_a_history": rho_a_history,
        "qb_cross_max_mid": qb_cross_max,
    }


def _run_l3a_joint_m2_madelung_and_bohmian_chsh() -> Dict[str, Any]:
    """L3A (DIAGNOSTIC COMPARISON MODEL): 3-grid 2D 4-spinor Madelung PDE + Bohmian RK4
    ensemble vs. Q_B -> 0 classical Hamilton-Jacobi collapse."""
    mu = 1.90
    sigma = 1.30
    t_end = 2.95
    l_half = 20.5

    alpha_ref = 0.0
    alpha_2 = math.pi / 2.0
    beta_1 = math.pi / 4.0
    beta_2 = -math.pi / 4.0
    beta_asym_1 = 0.17
    beta_asym_2 = 1.31

    pde_grids = [80, 96, 128]
    pde_b1: Dict[int, Dict[str, Any]] = {}
    max_marginal_diff_all_t: Dict[int, float] = {}

    for ng in pde_grids:
        r_b1 = _solve_2d_spinor_schrodinger_pde(
            ng, l_half, alpha_ref, beta_asym_1, mu=mu, sigma=sigma, t_end=t_end, n_steps=24
        )
        r_b2 = _solve_2d_spinor_schrodinger_pde(
            ng, l_half, alpha_ref, beta_asym_2, mu=mu, sigma=sigma, t_end=t_end, n_steps=24
        )
        pde_b1[ng] = r_b1
        max_marginal_diff_all_t[ng] = float(np.max(np.abs(r_b1["rho_a_history"] - r_b2["rho_a_history"])))

    # All 4 CHSH pairs on the finest 128^2 PDE grid
    r_a1_b1 = _solve_2d_spinor_schrodinger_pde(
        128, l_half, alpha_ref, beta_1, mu=mu, sigma=sigma, t_end=t_end, n_steps=24
    )
    r_a1_b2 = _solve_2d_spinor_schrodinger_pde(
        128, l_half, alpha_ref, beta_2, mu=mu, sigma=sigma, t_end=t_end, n_steps=24
    )
    r_a2_b1 = _solve_2d_spinor_schrodinger_pde(
        128, l_half, alpha_2, beta_1, mu=mu, sigma=sigma, t_end=t_end, n_steps=24
    )
    r_a2_b2 = _solve_2d_spinor_schrodinger_pde(
        128, l_half, alpha_2, beta_2, mu=mu, sigma=sigma, t_end=t_end, n_steps=24
    )
    s_chsh_pde = abs(
        r_a1_b1["corr_pde"] + r_a1_b2["corr_pde"] + r_a2_b1["corr_pde"] - r_a2_b2["corr_pde"]
    )
    s_chsh_pde_tsirelson_err = abs(s_chsh_pde - 2.0 * math.sqrt(2.0))
    max_marginal_diff_chsh = float(np.max(np.abs(r_a1_b1["rho_a_history"] - r_a1_b2["rho_a_history"])))

    # Coupled M_2 Bohmian RK4 ensemble: 8,000 trajectories per CHSH pair (32,000 total)
    chsh_pairs = [
        ("a1,b1", alpha_ref, beta_1),
        ("a1,b2", alpha_ref, beta_2),
        ("a2,b1", alpha_2, beta_1),
        ("a2,b2", alpha_2, beta_2),
    ]
    n_traj = 8000
    rng = np.random.default_rng(MASTER_SEED + 301)

    bohm_corrs: Dict[str, float] = {}
    bohm_pa: Dict[str, float] = {}
    bohm_vars: List[float] = []

    for label, a_ang, b_ang in chsh_pairs:
        xa_0 = rng.normal(0.0, sigma / math.sqrt(2.0), size=n_traj)
        xb_0 = rng.normal(0.0, sigma / math.sqrt(2.0), size=n_traj)
        pa_p, _, e_ab, _, _ = _evolve_bohmian_singlet_batch(
            xa_0, xb_0, alpha=a_ang, beta=b_ang, mu=mu, sigma=sigma, t_end=t_end, n_steps=80
        )
        bohm_corrs[label] = e_ab
        bohm_pa[label] = pa_p
        bohm_vars.append((1.0 - e_ab * e_ab) / n_traj)

    s_bohm = abs(bohm_corrs["a1,b1"] + bohm_corrs["a1,b2"] + bohm_corrs["a2,b1"] - bohm_corrs["a2,b2"])
    se_bohm = math.sqrt(sum(bohm_vars))
    z_above_2 = (s_bohm - 2.0) / se_bohm
    mc_marginal_diff_a1 = abs(bohm_pa["a1,b1"] - bohm_pa["a1,b2"])

    # Explicit Q_B -> 0 classical Hamilton-Jacobi ballistic contrast
    rng_cl = np.random.default_rng(MASTER_SEED + 302)
    xa_0_cl = rng_cl.normal(0.0, sigma / math.sqrt(2.0), size=n_traj)
    xb_0_cl = rng_cl.normal(0.0, sigma / math.sqrt(2.0), size=n_traj)
    u_z = rng_cl.uniform(-1.0, 1.0, size=n_traj)
    u_phi = rng_cl.uniform(0.0, 2.0 * math.pi, size=n_traj)
    u_x = np.sqrt(1.0 - u_z * u_z) * np.cos(u_phi)
    cl_corrs: Dict[str, float] = {}
    for label, a_ang, b_ang in chsh_pairs:
        s_a_cl = np.where(math.sin(a_ang) * u_x + math.cos(a_ang) * u_z >= 0.0, 1.0, -1.0)
        s_b_cl = np.where(math.sin(b_ang) * u_x + math.cos(b_ang) * u_z >= 0.0, -1.0, 1.0)
        xa_t = xa_0_cl + 0.5 * s_a_cl * mu * (t_end * t_end)
        xb_t = xb_0_cl + 0.5 * s_b_cl * mu * (t_end * t_end)
        cl_corrs[label] = float(np.mean(np.where(xa_t >= 0.0, 1.0, -1.0) * np.where(xb_t >= 0.0, 1.0, -1.0)))

    s_cl_hj = abs(cl_corrs["a1,b1"] + cl_corrs["a1,b2"] + cl_corrs["a2,b1"] - cl_corrs["a2,b2"])

    l2_errs = {ng: pde_b1[ng]["rho_pde_l2_err"] for ng in pde_grids}
    assert all(abs(pde_b1[ng]["norm_final"] - 1.0) < 1e-12 for ng in pde_grids)
    assert l2_errs[80] > l2_errs[96] > l2_errs[128] and l2_errs[128] < 1e-7
    assert all(v < 1e-13 for v in max_marginal_diff_all_t.values())
    assert max_marginal_diff_chsh < 1e-13
    assert s_chsh_pde > 2.828 and s_chsh_pde_tsirelson_err < 5e-4
    assert s_bohm > 2.75 and z_above_2 > 20.0 and abs(s_bohm - 2.0 * math.sqrt(2.0)) < 4.0 * se_bohm
    assert s_cl_hj <= 2.0001
    assert pde_b1[128]["qb_cross_max_mid"] > 0.05

    return {
        "epistemic_status": "DIAGNOSTIC_COMPARISON_MODEL_M2_VS_CLASSICAL_HJ",
        "pde_grids": pde_grids,
        "pde_norms": {ng: pde_b1[ng]["norm_final"] for ng in pde_grids},
        "pde_rho_l2_errors": l2_errs,
        "pde_rho_l2_err_finest": l2_errs[128],
        "pde_max_marginal_diff_all_t": max_marginal_diff_all_t,
        "pde_max_marginal_diff_finest": max_marginal_diff_all_t[128],
        "pde_max_marginal_diff_chsh": max_marginal_diff_chsh,
        "pde_qb_cross_max_mid": {ng: pde_b1[ng]["qb_cross_max_mid"] for ng in pde_grids},
        "pde_qb_cross_max_mid_finest": pde_b1[128]["qb_cross_max_mid"],
        "s_chsh_pde": s_chsh_pde,
        "s_chsh_pde_tsirelson_err": s_chsh_pde_tsirelson_err,
        "bohm_n_traj_per_pair": n_traj,
        "bohm_corrs": bohm_corrs,
        "bohm_pa_plus": bohm_pa,
        "s_chsh_bohm": s_bohm,
        "se_bohm": se_bohm,
        "z_above_2": z_above_2,
        "bohm_mc_marginal_diff_a1": mc_marginal_diff_a1,
        "classical_hj_qb0_corrs": cl_corrs,
        "s_chsh_classical_hj_qb0": s_cl_hj,
        "convergence_order_verified": True,
        "verdict": "GO_JOINT_M2_MADELUNG_SATURATES_2SQRT2_WITH_EXACT_NOSIGNALING_WHILE_QB0_FAILS",
    }


# =============================================================================
# LEVEL 3B: T_Kel(1) QUADRATIC WIGNER-MOYAL EXACTNESS vs. WIGNER NEGATIVITY
# =============================================================================


def _moyal_nth_poisson_power(
    h_expr: sp.Expr,
    w_expr: sp.Expr,
    q_syms: List[sp.Symbol],
    p_syms: List[sp.Symbol],
    order: int,
) -> sp.Expr:
    """Compute H (Lambda_leftrightarrow)^order W symbolically on multi-mode phase space."""
    n_modes = len(q_syms)
    terms: List[Tuple[sp.Expr, sp.Expr, sp.Expr]] = [(sp.Integer(1), h_expr, w_expr)]
    for _ in range(order):
        next_terms: List[Tuple[sp.Expr, sp.Expr, sp.Expr]] = []
        for coeff, hf, wf in terms:
            for j in range(n_modes):
                dh_q = sp.diff(hf, q_syms[j])
                if dh_q != 0:
                    dw_p = sp.diff(wf, p_syms[j])
                    if dw_p != 0:
                        next_terms.append((coeff, dh_q, dw_p))
                dh_p = sp.diff(hf, p_syms[j])
                if dh_p != 0:
                    dw_q = sp.diff(wf, q_syms[j])
                    if dw_q != 0:
                        next_terms.append((-coeff, dh_p, dw_q))
        terms = next_terms
        if not terms:
            return sp.Integer(0)
    return sp.expand(sum(c * hf * wf for c, hf, wf in terms))


def _exact_2mode_fock_singlet_wigner(
    q1: float, p1: float, q2: float, p2: float, hbar: float = 1.0
) -> float:
    """Exact 4D Wigner function of the 2-mode Fock singlet |Psi_sing> = (|1,0> - |0,1>)/sqrt(2)."""
    r2_minus = (q1 - q2) ** 2 + (p1 - p2) ** 2
    r2_tot = q1 * q1 + p1 * p1 + q2 * q2 + p2 * p2
    return float(((r2_minus / hbar) - 1.0) * math.exp(-r2_tot / hbar) / ((math.pi * hbar) ** 2))


def _run_l3b_tkel_quadratic_moyal_and_wigner_negativity() -> Dict[str, Any]:
    """L3B: operator_bank cross-checks, SymPy Moyal vs. Liouville, 3-grid Wigner-Liouville,
    positive-Wigner TMSV ceiling, CV Fock singlet negativity, and 2-qubit SW Werner singlet."""
    # --- 1) Exact cross-checks against canonical operator_bank operators ---
    p_cycle = operator_bank.tkel_bulk_z2_cycle_projector_24()
    p_herm_err = float(np.linalg.norm(p_cycle - p_cycle.conj().T))
    p_idem_err = float(np.linalg.norm(p_cycle @ p_cycle - p_cycle))
    tr_p_cycle = float(np.trace(p_cycle).real)
    logical_dim = int(round(24.0 - tr_p_cycle))

    h_hopf = operator_bank.s3_hopf_cross_wing_hessian_2(qa=0.5, qb=0.5, a_gauss=1.0)
    c_ab_hopf = float(h_hopf[0, 1].real)
    hopf_eigs = np.linalg.eigvalsh(h_hopf.real)

    v_bell_thresh = 1.0 / math.sqrt(2.0)
    k_sw_sing = operator_bank.werner_stratonovich_weyl_4(v_vis=1.0, theta_ab=0.0)
    k_sw_bell = operator_bank.werner_stratonovich_weyl_4(v_vis=v_bell_thresh, theta_ab=0.0)
    k_sw_pos = operator_bank.werner_stratonovich_weyl_4(v_vis=1.0 / 3.0, theta_ab=0.0)
    k_sw_anti = operator_bank.werner_stratonovich_weyl_4(v_vis=1.0, theta_ab=math.pi)

    werner_sw_herm_err = float(
        max(
            np.linalg.norm(k - k.conj().T)
            for k in (k_sw_sing, k_sw_bell, k_sw_pos, k_sw_anti)
        )
    )
    werner_tr_sing = float(np.trace(k_sw_sing).real)
    werner_tr_bell = float(np.trace(k_sw_bell).real)
    werner_tr_pos = float(np.trace(k_sw_pos).real)
    werner_tr_anti = float(np.trace(k_sw_anti).real)

    expected_w_bell = (1.0 - 3.0 / math.sqrt(2.0)) / 4.0
    werner_tr_sing_err = abs(werner_tr_sing - (-0.5))
    werner_tr_bell_err = abs(werner_tr_bell - expected_w_bell)
    werner_tr_pos_err = abs(werner_tr_pos - 0.0)
    werner_tr_anti_err = abs(werner_tr_anti - 1.0)

    assert p_cycle.shape == (24, 24) and p_herm_err < 1e-12 and p_idem_err < 1e-12
    assert abs(tr_p_cycle - 13.0) < 1e-12 and logical_dim == 11
    assert abs(c_ab_hopf - (-4.0)) < 1e-14
    assert abs(float(hopf_eigs[0]) - (-8.0)) < 1e-14 and abs(float(hopf_eigs[1])) < 1e-14
    assert werner_sw_herm_err < 1e-14
    assert werner_tr_sing_err < 1e-14 and werner_tr_bell_err < 1e-14
    assert werner_tr_pos_err < 1e-14 and werner_tr_anti_err < 1e-14

    # --- 2) Symbolic Proof (0 SymPy residual): Quadratic Moyal === Liouville PB ---
    q1, q2, p1, p2 = sp.symbols("q_1 q_2 p_1 p_2", real=True)
    hbar_s, lam_q = sp.symbols("hbar lambda_4", positive=True, real=True)
    z_vec = sp.Matrix([q1, q2, p1, p2])
    k_mat = sp.Matrix(4, 4, lambda i, j: sp.Symbol(f"K_{min(i, j)}{max(i, j)}", real=True))
    b_vec = sp.Matrix([sp.Symbol(f"b_{i}", real=True) for i in range(4)])
    c0 = sp.Symbol("c_0", real=True)
    h_quad = sp.expand((sp.Rational(1, 2) * (z_vec.T * k_mat * z_vec)[0, 0]) + (b_vec.T * z_vec)[0, 0] + c0)

    w_gen = sp.Function("W")(q1, q2, p1, p2)
    moyal_hbar2_quad = sp.expand(
        -(hbar_s**2 / 24) * _moyal_nth_poisson_power(h_quad, w_gen, [q1, q2], [p1, p2], order=3)
    )

    h_quart = h_quad + lam_q * (q1**4 + q2**4)
    moyal_hbar2_quart = sp.expand(
        -(hbar_s**2 / 24) * _moyal_nth_poisson_power(h_quart, w_gen, [q1, q2], [p1, p2], order=3)
    )
    expected_quart_corr = sp.expand(
        -lam_q * hbar_s**2 * (q1 * sp.diff(w_gen, p1, 3) + q2 * sp.diff(w_gen, p2, 3))
    )
    quart_check_res = sp.expand(moyal_hbar2_quart - expected_quart_corr)

    assert moyal_hbar2_quad == 0 and quart_check_res == 0 and moyal_hbar2_quart != 0

    # --- 3) 3-Grid (48^2, 64^2, 96^2) Numerical Coupled 2-Mode Wigner-Liouville Convergence ---
    q_log = np.eye(24) - p_cycle.real
    evals_q, evecs_q = np.linalg.eigh(q_log)
    v_log = evecs_q[:, evals_q > 0.5]
    assert v_log.shape == (24, 11)

    w1_sq, w2_sq, g12 = 1.25, 1.75, 0.35
    k_pot = np.array([[w1_sq, g12], [g12, w2_sq]], dtype=np.float64)
    k4 = np.block([[k_pot, np.zeros((2, 2))], [np.zeros((2, 2)), np.eye(2)]])
    j4 = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]])
    gen_symp = j4 @ k4

    t_ev = 1.35
    s_back = expm(-t_ev * gen_symp)
    s_fwd = expm(t_ev * gen_symp)
    symp_err = float(np.linalg.norm(s_fwd.T @ j4 @ s_fwd - j4))

    def _compute_wigner_qm_vs_liouville_on_grid(n_g: int) -> float:
        l_w = 7.5
        dx_w = (2.0 * l_w) / n_g
        x_w = -l_w + np.arange(n_g, dtype=np.float64) * dx_w
        k_w = 2.0 * math.pi * sp_fft.fftfreq(n_g, d=dx_w)
        x1g, x2g = np.meshgrid(x_w, x_w, indexing="ij")
        k1g, k2g = np.meshgrid(k_w, k_w, indexing="ij")

        psi_t = ((x1g - x2g) / math.sqrt(math.pi)) * np.exp(-0.5 * (x1g * x1g + x2g * x2g)).astype(np.complex128)

        n_t_w = 3 * n_g
        dt_w = t_ev / n_t_w
        v_quad = 0.5 * (w1_sq * x1g * x1g + w2_sq * x2g * x2g + 2.0 * g12 * x1g * x2g)
        v_half = np.exp(-0.5j * dt_w * v_quad)
        k_full = np.exp(-0.5j * dt_w * (k1g * k1g + k2g * k2g))

        for _ in range(n_t_w):
            psi_t *= v_half
            psi_t = sp_fft.ifft2(sp_fft.fft2(psi_t) * k_full)
            psi_t *= v_half

        sq = n_g // 16
        probe_specs = [
            (n_g // 2, n_g // 2, 0.0, 0.0),
            (n_g // 2, n_g // 2, 0.5, -0.4),
            (n_g // 2 + sq, n_g // 2 - sq, 0.3, 0.6),
            (n_g // 2 - sq, n_g // 2 + sq, -0.7, 0.2),
            (n_g // 2 + sq, n_g // 2 + sq, 0.8, -0.5),
            (n_g // 2 - sq, n_g // 2 - sq, -0.4, -0.6),
        ]
        y_half = (3 * n_g) // 8
        y_idx = np.arange(-y_half, y_half + 1)
        y_vals = y_idx * dx_w
        y1m, y2m = np.meshgrid(y_vals, y_vals, indexing="ij")

        max_diff = 0.0
        for i1, i2, p1v, p2v in probe_specs:
            q1v, q2v = float(x_w[i1]), float(x_w[i2])
            ip1 = (i1 + y_idx) % n_g
            im1 = (i1 - y_idx) % n_g
            ip2 = (i2 + y_idx) % n_g
            im2 = (i2 - y_idx) % n_g
            psi_p = psi_t[np.ix_(ip1, ip2)]
            psi_m = psi_t[np.ix_(im1, im2)]
            phase = np.exp(2j * (p1v * y1m + p2v * y2m))
            w_qm = float(np.real(np.sum(np.conj(psi_p) * psi_m * phase) * (dx_w * dx_w) / (math.pi * math.pi)))

            z0 = s_back @ np.array([q1v, q2v, p1v, p2v], dtype=np.float64)
            w_liou = _exact_2mode_fock_singlet_wigner(float(z0[0]), float(z0[2]), float(z0[1]), float(z0[3]), hbar=1.0)
            max_diff = max(max_diff, abs(w_qm - w_liou))
        return max_diff

    wigner_grids = [48, 64, 96]
    wl_diffs = {ng: _compute_wigner_qm_vs_liouville_on_grid(ng) for ng in wigner_grids}
    p_wl = _richardson_order(wl_diffs[48], wl_diffs[64], wl_diffs[96], 64.0 / 48.0, 96.0 / 64.0)

    # --- 4) Wigner Negativity vs. Positive-Wigner Gaussian TMSV Bell-CHSH Ceiling ---
    u_s = sp.symbols("u", positive=True, real=True)
    neg_vol_sym = sp.simplify(
        sp.integrate((1 - 2 * u_s) * sp.exp(-u_s), (u_s, 0, sp.Rational(1, 2)))
        + sp.integrate((2 * u_s - 1) * sp.exp(-u_s), (u_s, sp.Rational(1, 2), sp.oo))
        - 1
    )
    assert sp.simplify(neg_vol_sym - (4 / sp.sqrt(sp.E) - 2)) == 0
    neg_vol_exact = float(neg_vol_sym.evalf())
    min_w_singlet_cv = _exact_2mode_fock_singlet_wigner(0.0, 0.0, 0.0, 0.0, hbar=1.0)

    neg_vol_grids = [48, 64, 96]
    neg_vol_quad: Dict[int, float] = {}
    neg_vol_abs_errs: Dict[int, float] = {}
    for ng in neg_vol_grids:
        l_n = 5.5
        dn = (2.0 * l_n) / ng
        xv = -l_n + (np.arange(ng) + 0.5) * dn
        qm_g, pm_g = np.meshgrid(xv, xv, indexing="ij")
        r2m = qm_g**2 + pm_g**2
        w_minus = ((2.0 * r2m) - 1.0) * np.exp(-r2m) / math.pi
        delta_w_num = float(np.sum(np.abs(w_minus)) * dn * dn - 1.0)
        neg_vol_quad[ng] = delta_w_num
        neg_vol_abs_errs[ng] = abs(delta_w_num - neg_vol_exact)

    r_squeeze_list = [0.0, 0.5, 1.0, 2.0, 5.0]
    gauss_chsh_by_r: Dict[float, float] = {}
    for r_sq in r_squeeze_list:
        c_sq = math.tanh(2.0 * r_sq)
        best_s = 0.0
        for init_ang in (
            (0.0, math.pi / 2.0, math.pi / 4.0, -math.pi / 4.0),
            (0.0, math.pi / 3.0, math.pi / 6.0, -math.pi / 2.0),
            (0.2, 1.8, 0.9, -0.7),
        ):
            def _neg_chsh(angs: np.ndarray, c_val: float = c_sq) -> float:
                a1, a2, b1, b2 = angs
                e11 = (2.0 / math.pi) * math.asin(c_val * math.cos(a1 + b1))
                e12 = (2.0 / math.pi) * math.asin(c_val * math.cos(a1 + b2))
                e21 = (2.0 / math.pi) * math.asin(c_val * math.cos(a2 + b1))
                e22 = (2.0 / math.pi) * math.asin(c_val * math.cos(a2 + b2))
                return -abs(e11 + e12 + e21 - e22)

            res_opt = minimize(
                _neg_chsh, np.array(init_ang), method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12}
            )
            best_s = max(best_s, -float(res_opt.fun))
        gauss_chsh_by_r[r_sq] = best_s

    # 2-Qubit Stratonovich-Weyl Werner Singlet symbolic verification cross-checked with operator_bank
    v_s = sp.symbols("v", nonnegative=True, real=True)
    w_sw_min_sym = (1 - 3 * v_s) / 4
    w_sw_at_bell_thresh = float(w_sw_min_sym.subs(v_s, v_bell_thresh))
    w_sw_at_singlet = float(w_sw_min_sym.subs(v_s, 1.0))
    assert abs(w_sw_at_bell_thresh - werner_tr_bell) < 1e-14
    assert abs(w_sw_at_singlet - werner_tr_sing) < 1e-14

    assert symp_err < 1e-14
    assert wl_diffs[96] < 1e-6 and 1.95 <= p_wl[0] <= 2.05 and 1.95 <= p_wl[1] <= 2.05
    assert min_w_singlet_cv < -0.1 and abs(neg_vol_exact - (4.0 / math.sqrt(math.e) - 2.0)) < 1e-14
    assert neg_vol_abs_errs[96] < 2e-3
    assert all(bs <= 2.0 + 1e-9 for bs in gauss_chsh_by_r.values())
    assert w_sw_at_bell_thresh < -0.25 and w_sw_at_singlet == -0.5

    return {
        "epistemic_status": "DERIVED_VPFT_OPERATOR_AUDIT_AND_WIGNER_NEGATIVITY_NECESSITY",
        "operator_bank_checks": {
            "tkel_shape": p_cycle.shape,
            "tkel_herm_err": p_herm_err,
            "tkel_idem_err": p_idem_err,
            "tkel_tr_p_cycle": tr_p_cycle,
            "tkel_logical_modes": logical_dim,
            "hopf_c_ab": c_ab_hopf,
            "hopf_eigs": (float(hopf_eigs[0]), float(hopf_eigs[1])),
            "werner_sw_herm_err": werner_sw_herm_err,
            "werner_sw_tr_singlet": werner_tr_sing,
            "werner_sw_tr_singlet_err": werner_tr_sing_err,
            "werner_sw_tr_bell_thresh": werner_tr_bell,
            "werner_sw_tr_bell_thresh_err": werner_tr_bell_err,
            "werner_sw_tr_pos_thresh": werner_tr_pos,
            "werner_sw_tr_pos_thresh_err": werner_tr_pos_err,
            "werner_sw_tr_antiparallel": werner_tr_anti,
            "werner_sw_tr_antiparallel_err": werner_tr_anti_err,
        },
        "sympy_nonzero_residuals": {
            "quadratic_moyal_hbar2": int(moyal_hbar2_quad != 0),
            "quartic_moyal_check": int(quart_check_res != 0),
            "quartic_moyal_nonzero": bool(moyal_hbar2_quart != 0),
        },
        "symplectic_err": symp_err,
        "wigner_liouville_grids": wigner_grids,
        "wigner_liouville_max_diffs": wl_diffs,
        "wigner_liouville_p_orders": p_wl,
        "cv_singlet_min_w": min_w_singlet_cv,
        "cv_singlet_neg_vol_exact": neg_vol_exact,
        "cv_singlet_neg_vol_grids": neg_vol_grids,
        "cv_singlet_neg_vol_quad": neg_vol_quad,
        "cv_singlet_neg_vol_abs_errs": neg_vol_abs_errs,
        "gaussian_tmsv_r_values": r_squeeze_list,
        "gaussian_tmsv_max_chsh_by_r": gauss_chsh_by_r,
        "gaussian_max_chsh_all_r": max(gauss_chsh_by_r.values()),
        "sw_v_bell_thresh": v_bell_thresh,
        "sw_singlet_min_w": w_sw_at_singlet,
        "sw_bell_thresh_min_w": w_sw_at_bell_thresh,
        "convergence_order_verified": True,
        "verdict": "GO_QUADRATIC_MOYAL_EQUALS_LIOUVILLE_AND_BELL_VIOLATION_REQUIRES_WIGNER_NEGATIVITY",
    }


def section2_joint_m2_nosignaling_and_quadratic_wigner_negativity() -> Dict[str, Any]:
    """Run Section 2 of Round 20:
      - L3A (Diagnostic Comparison): 3-grid (80^2, 96^2, 128^2) 2D 4-spinor Madelung PDE +
        8,000-traj/pair RK4 Bohmian ensemble vs. Q_B -> 0 classical HJ collapse
      - L3B: operator_bank cross-checks (Werner SW, T_Kel(1) P_cycle, S^3 Hopf Hessian),
        SymPy 0-res quadratic Moyal === Liouville, 3-grid Wigner-Liouville convergence,
        positive-Wigner Gaussian TMSV ceiling, CV Fock singlet & 2-qubit SW negativity
    """
    t0 = time.perf_counter()
    res_l3a = _run_l3a_joint_m2_madelung_and_bohmian_chsh()
    res_l3b = _run_l3b_tkel_quadratic_moyal_and_wigner_negativity()
    elapsed = time.perf_counter() - t0
    return {
        "l3a_joint_m2_madelung_nosignaling_and_bohmian_chsh": res_l3a,
        "l3b_tkel_quadratic_moyal_and_wigner_negativity": res_l3b,
        "passed_all_assertions": True,
        "runtime_sec": elapsed,
    }


def run_round20_qm_bell_bundle() -> Dict[str, Any]:
    """Run the complete Round 20 KR Holonomy, Bohr-van Leeuwen, Gisin-Bohm Signaling,
    Joint M_2 Madelung, and Quadratic Wigner-Negativity verification bundle."""
    t0 = time.perf_counter()
    sec1 = section1_retarded_kr_bvl_and_signaling_nogos()
    sec2 = section2_joint_m2_nosignaling_and_quadratic_wigner_negativity()
    elapsed = time.perf_counter() - t0
    passed = bool(sec1["passed_all_assertions"] and sec2["passed_all_assertions"])
    assert passed
    return {
        "section1": sec1,
        "section2": sec2,
        "passed_all_assertions": passed,
        "runtime_sec": elapsed,
    }
