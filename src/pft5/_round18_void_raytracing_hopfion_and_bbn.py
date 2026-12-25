#!/usr/bin/env python
r"""Round 18 Track 18B Deep Drill (`L8.1.4`, `L8.1.5`, `NG-IV.47`, `NG-IV.48`, & `L3.2.4` A=7 BBN Bridge)
===========================================================================================================
Standalone, zero-exploratory-import verification script covering two frontier tracks:

  SECTION 1 (`L8.1.4` CERTIFIED_BU + `NG-IV.47`):
    1.1 Exact SymPy proof of Buchert (2000) 3D volume averaging integrability
        `d/dt(a_D^6 Q_D) + a_D^4 d/dt(a_D^2 R_D) === 0`, the exact 3D total-divergence
        identity `(Lap Phi)^2 - (d_i d_j Phi)^2 === div(Lap(Phi) grad(Phi) - (1/2) grad(|grad Phi|^2))`
        under the Ellis/Buchert shear convention `2 sigma^2 = sigma_{ij} sigma^{ij}`, and
        3-grid periodic `T^3` spectral verification (`N in {16, 24, 32}`) showing global
        `|Q_{T^3}| < 1e-14` while void (`delta < 0`) and overdense (`delta > 0`) subdomains
        carry nonzero opposite-signed kinematic backreaction canceling to `< 1e-14`.
    1.2 Exact SymPy + 2-grid Gauss-Legendre (`64 -> 96`) proof of `NG-IV.47` (zero-Lambda
        NEC-focusing + SEC-compliant Copernican non-accelerating `w >= -1/3` Sachs optical
        ceiling `D_L^Milne(z) = z(1+z/2)/H_0`), cross-checked against
        `operator_bank.sachs_optical_focusing_2`, plus 3-grid
        (`16^3, 24^3, 32^3` spatial x `N_z in {100, 200, 400}` RK4) 3D periodic cosmic-web
        relativistic Sachs optical ray-tracing over 26 cubic-symmetric sightlines on top of
        VPFT's `L8.1.1` flat 4-form + dust FRW background (`Omega_m = 0.315, Omega_4F = 0.685`).

  SECTION 2 (`L8.1.5` CERTIFIED_BU + `NG-IV.48` + `L3.2.4` A=7 BBN Bridge):
    2.1 Exact SymPy proof of Kalb-Ramond stiff `w_KR = +1` (`a^-6`) BBN non-contamination
        bound (`Delta N_eff^KR < 1e-22` at `T_reh = 10^9 GeV`, `< 0.17` for all `T_reh >= 15 MeV`).
    2.2 Exact SymPy + 3D `24^3` stereographic `Q_H = 1` Hopfion numerical proof of `NG-IV.48`
        (unstabilized bare `S^3` equatorial Hopfion barrierless cap-unwinding: `B_0 === 0`,
        `E_6 === 0`, `e_2(alpha) = cos^2(alpha) e_2(0)`, `e_4(alpha) = cos^4(alpha) e_4(0)`,
        `dE/dalpha < 0`), plus 3-grid RK4 stabilized thermal relic Lee-Weinberg freeze-out ODE
        (`Omega_DM h^2 ~ 0.120`) and Griest-Kamionkowski s-wave partial-wave unitarity mass
        ceiling (`M_GK ~ 100-140 TeV`).
    2.3 Cross-check of `operator_bank.wildermuth_ls_6()` (`{3/2^-, 1/2^-}` splitting `3/2`),
        2-grid Gauss-Legendre (`64 -> 96`) BBN `3He(alpha, gamma)7Be` Gamow-window rate
        integral vs. Gaussian steepest-descent approximation across `T_9 in {0.3, 0.5, 0.8, 1.0}`,
        and resonant `7Be + n <-> p + 7Li*` Boltzmann/Saha cluster-threshold sensitivity.

Imports ONLY stdlib, numpy, scipy, sympy, and pft5.operator_bank via dummy-package
bypass (ZERO exploratory imports).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
import types
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import brentq
import sympy as sp

from . import operator_bank


# =============================================================================
# SHARED HELPERS (BAND-LIMITED COSMIC WEB, GAUSS-LEGENDRE, LINEAR GROWTH)
# =============================================================================


def _cosmic_web_modes() -> List[Tuple[Tuple[int, int, int], float, float]]:
    """Deterministic band-limited (1 <= |n| <= 3) 3D periodic cosmic-web Fourier modes.

    Defines delta(x) = sum_m c_m cos(n_m . x + phi_m) on [0, 2*pi)^3 with exact <delta> = 0,
    realistic underdense voids (delta_min ~ -0.70) and overdense filaments/halos (delta_max ~ +1.60),
    and peculiar velocity potential Phi_v(x) = sum_m (c_m / |n_m|^2) cos(n_m . x + phi_m)
    satisfying Lap(Phi_v) = -delta.
    """
    # Constructive phases near (0,0,0) produce sharp positive filaments/halos and broad shallow voids.
    raw_modes: List[Tuple[Tuple[int, int, int], float, float]] = [
        ((1, 0, 0), 0.24, 0.10),
        ((0, 1, 0), 0.23, -0.15),
        ((0, 0, 1), 0.25, 0.08),
        ((1, 1, 0), 0.16, 0.22),
        ((1, 0, 1), 0.15, -0.18),
        ((0, 1, 1), 0.14, 0.12),
        ((1, -1, 0), 0.11, -0.35),
        ((1, 0, -1), 0.10, 0.28),
        ((0, 1, -1), 0.11, -0.20),
        ((1, 1, 1), 0.12, 0.05),
        ((2, 1, 0), 0.08, -0.12),
        ((0, 2, 1), 0.08, 0.16),
        ((1, 0, 2), 0.07, -0.09),
        ((2, 1, 1), 0.06, 0.14),
        ((2, 2, 1), 0.05, -0.11),
    ]
    # Verify strict band-limit |n| <= 3
    for nvec, _, _ in raw_modes:
        assert nvec[0] ** 2 + nvec[1] ** 2 + nvec[2] ** 2 <= 9
    # Overall scale chosen so delta_min ~ -0.70, delta_max ~ +1.60
    scale = 0.85
    return [(nvec, scale * amp, phi) for (nvec, amp, phi) in raw_modes]


def _eval_web_grid(n_grid: int, modes: List[Tuple[Tuple[int, int, int], float, float]]) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate exact band-limited Phi_v and delta = -Lap(Phi_v) on N^3 periodic [0, 2*pi)^3."""
    lin = np.linspace(0.0, 2.0 * math.pi, n_grid, endpoint=False)
    xg, yg, zg = np.meshgrid(lin, lin, lin, indexing="ij")
    phi_v = np.zeros((n_grid, n_grid, n_grid), dtype=float)
    delta = np.zeros((n_grid, n_grid, n_grid), dtype=float)
    for (nx, ny, nz), amp, phase in modes:
        n2 = float(nx * nx + ny * ny + nz * nz)
        arg = nx * xg + ny * yg + nz * zg + phase
        c = np.cos(arg)
        delta += amp * c
        phi_v += (amp / n2) * c
    return phi_v, delta


def _extract_spectral_modes(delta_grid: np.ndarray, tol: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Extract nonzero Fourier wavevectors k (shape M x 3) and complex amplitudes c_k from N^3 grid."""
    n = delta_grid.shape[0]
    d_hat = np.fft.fftn(delta_grid) / float(n ** 3)
    freqs = np.fft.fftfreq(n, d=1.0 / n)  # exact integers 0..N/2-1, -N/2..-1
    idx = np.argwhere(np.abs(d_hat) > tol)
    k_vecs = np.column_stack([freqs[idx[:, 0]], freqs[idx[:, 1]], freqs[idx[:, 2]]])
    coeffs = d_hat[idx[:, 0], idx[:, 1], idx[:, 2]]
    return k_vecs, coeffs


def _gl_quad(func, a: float, b: float, n_nodes: int) -> float:
    """Gauss-Legendre quadrature on [a, b] with n_nodes."""
    xi, wi = np.polynomial.legendre.leggauss(n_nodes)
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    x = mid + half * xi
    vals = np.asarray(func(x), dtype=float)
    return float(half * np.dot(wi, vals))


def _flat_lcdm_E(z: np.ndarray | float, omega_m: float, omega_lam: float) -> np.ndarray | float:
    return np.sqrt(omega_m * (1.0 + z) ** 3 + omega_lam)


def _linear_growth_ratio_array(z_arr: np.ndarray, omega_m: float, omega_lam: float) -> np.ndarray:
    """Exact Heath (1977) linear growth factor ratio D_+(z) / D_+(0) in flat LambdaCDM via 48-pt GL."""
    xi, wi = np.polynomial.legendre.leggauss(48)

    def _d_plus_scalar(a_val: float) -> float:
        # Substitute a' = a_val * t^2 to remove integrable t -> 0 singularity gracefully (integrand ~ t^3 -> 0)
        t = 0.5 * (xi + 1.0)
        w = 0.5 * wi
        ap = a_val * (t ** 2)
        e_ap = np.sqrt(omega_m / (ap ** 3) + omega_lam)
        # int_0^a da' / (a' E(a'))^3 = int_0^1 2 a t dt / (a t^2 E)^3
        # Using a' E(a') = sqrt(omega_m / a' + omega_lam * a'^2) -> integrand = a'^(3/2) / (omega_m + omega_lam a'^3)^(3/2)
        integrand = (2.0 * a_val * t) * (ap ** 1.5) / ((omega_m + omega_lam * (ap ** 3)) ** 1.5)
        integral = float(np.dot(w, integrand))
        e_a = math.sqrt(omega_m / (a_val ** 3) + omega_lam)
        return 2.5 * omega_m * e_a * integral

    d0 = _d_plus_scalar(1.0)
    out = np.empty_like(z_arr, dtype=float)
    for i, zv in enumerate(z_arr):
        out[i] = _d_plus_scalar(1.0 / (1.0 + float(zv))) / d0
    return out


def _cubic_26_directions() -> np.ndarray:
    """Return 26 unit direction vectors on the cube: 6 faces, 12 edges, 8 corners."""
    dirs: List[np.ndarray] = []
    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            for iz in (-1, 0, 1):
                if ix == 0 and iy == 0 and iz == 0:
                    continue
                v = np.array([float(ix), float(iy), float(iz)], dtype=float)
                dirs.append(v / np.linalg.norm(v))
    assert len(dirs) == 26
    return np.vstack(dirs)


# =============================================================================
# SECTION 1: BUCHERT AVERAGING, NG-IV.47 SACHS CEILING, & 3D RAY-TRACING
# =============================================================================


def section1_buchert_sachs_nogo_and_3d_raytracing() -> Dict[str, Any]:
    """Verify L8.1.4 (Buchert 3D averaging + 3-grid 3D cosmic-web ray-tracing) and NG-IV.47."""
    # -------------------------------------------------------------------------
    # 1.1 Symbolic Buchert (2000) Integrability & 3D Total-Divergence Nullity
    # -------------------------------------------------------------------------
    t, G, Lam = sp.symbols("t G Lambda", real=True)
    a_D = sp.Function("a_D")(t)
    rho_D = sp.Function("rho_D")(t)
    Q_D = sp.Function("Q_D")(t)
    R_D = sp.Function("R_D")(t)

    # Averaged Friedmann constraint F(t) = 0
    F_fried = (
        3 * sp.diff(a_D, t) ** 2
        - a_D ** 2 * (8 * sp.pi * G * rho_D + Lam - sp.Rational(1, 2) * R_D - sp.Rational(1, 2) * Q_D)
    )
    a_dd_ray = (a_D / 3) * (-4 * sp.pi * G * rho_D + Lam + Q_D)
    rho_d_cons = -3 * (sp.diff(a_D, t) / a_D) * rho_D

    dF_dt = sp.diff(F_fried, t).subs(
        {sp.diff(a_D, t, 2): a_dd_ray, sp.diff(rho_D, t): rho_d_cons}
    )
    buchert_integrability_lhs = sp.diff(a_D ** 6 * Q_D, t) + a_D ** 4 * sp.diff(a_D ** 2 * R_D, t)
    buchert_integrability_res = sp.simplify(2 * a_D ** 4 * dF_dt - buchert_integrability_lhs)
    assert buchert_integrability_res == 0, f"Buchert integrability residual != 0: {buchert_integrability_res}"

    # 3D vector-calculus identity for scalar velocity potential Phi(x,y,z)
    x, y, z = sp.symbols("x y z", real=True)
    coords = (x, y, z)
    Phi = sp.Function("Phi")(x, y, z)
    grad_Phi = [sp.diff(Phi, c) for c in coords]
    lap_Phi = sum(sp.diff(Phi, c, 2) for c in coords)
    hess_Phi = [[sp.diff(Phi, c1, c2) for c2 in coords] for c1 in coords]

    # Standard Ellis/Buchert shear convention: 2*sigma^2 === sigma_{ij} sigma^{ij}
    sigma_mat = [
        [hess_Phi[i][j] - (sp.Rational(1, 3) * lap_Phi if i == j else 0) for j in range(3)]
        for i in range(3)
    ]
    two_sigma_sq = sum(sigma_mat[i][j] ** 2 for i in range(3) for j in range(3))
    q_pec_integrand = sp.Rational(2, 3) * lap_Phi ** 2 - two_sigma_sq
    hess_sq = sum(hess_Phi[i][j] ** 2 for i in range(3) for j in range(3))
    q_to_lap_hess_res = sp.simplify(q_pec_integrand - (lap_Phi ** 2 - hess_sq))
    assert q_to_lap_hess_res == 0

    grad_sq = sum(g ** 2 for g in grad_Phi)
    vec_V = [lap_Phi * grad_Phi[i] - sp.Rational(1, 2) * sp.diff(grad_sq, coords[i]) for i in range(3)]
    div_V = sum(sp.diff(vec_V[i], coords[i]) for i in range(3))
    total_div_res = sp.simplify(q_pec_integrand - div_V)
    assert total_div_res == 0, f"3D total-divergence identity residual != 0: {total_div_res}"

    # Numerical 3-grid periodic T^3 verification (N in {16, 24, 32})
    modes = _cosmic_web_modes()
    buchert_grids: Dict[int, Dict[str, float]] = {}
    web_grids: Dict[int, np.ndarray] = {}

    for n_grid in (16, 24, 32):
        phi_v, delta_analytic = _eval_web_grid(n_grid, modes)
        web_grids[n_grid] = delta_analytic
        phi_hat = np.fft.fftn(phi_v)
        k1 = np.fft.fftfreq(n_grid, d=1.0 / n_grid)  # exact integer wavenumbers for [0, 2*pi)
        kx, ky, kz = np.meshgrid(k1, k1, k1, indexing="ij")
        k_arr = (kx, ky, kz)

        # Spectral Hessian H_{ij} = d_i d_j Phi_v
        hess = [[None] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(i, 3):
                hij = np.fft.ifftn((-k_arr[i] * k_arr[j]) * phi_hat).real
                hess[i][j] = hij
                hess[j][i] = hij

        theta = hess[0][0] + hess[1][1] + hess[2][2]
        delta_spec = -theta
        lap_err = float(np.max(np.abs(delta_spec - delta_analytic)))
        assert lap_err < 1e-12, f"Spectral Laplacian error {lap_err} >= 1e-12 on N={n_grid}"

        two_sig2_num = np.zeros_like(theta)
        for i in range(3):
            for j in range(3):
                s_ij = hess[i][j] - ((theta / 3.0) if i == j else 0.0)
                two_sig2_num += s_ij * s_ij

        theta_mean = float(np.mean(theta))
        q_loc = (2.0 / 3.0) * (theta ** 2 - theta_mean ** 2) - two_sig2_num
        q_t3 = float(np.mean(q_loc))
        assert abs(theta_mean) < 1e-14
        assert abs(q_t3) < 1e-14, f"Q_T3 = {q_t3} >= 1e-14 on N={n_grid}"

        mask_void = delta_spec < 0.0
        mask_over = delta_spec >= 0.0
        f_void = float(np.mean(mask_void))
        f_over = float(np.mean(mask_over))
        q_void_div = float(np.mean(q_loc[mask_void]))
        q_over_div = float(np.mean(q_loc[mask_over]))
        weighted_cancel = f_void * q_void_div + f_over * q_over_div
        assert q_void_div * q_over_div < 0.0, "Void and overdense Q must be opposite-signed"
        assert abs(weighted_cancel) < 1e-14

        # Also check exact Buchert-Wiegand subdomain partitioning identity
        th_v = float(np.mean(theta[mask_void]))
        th_o = float(np.mean(theta[mask_over]))
        q_d_void = (2.0 / 3.0) * float(np.mean((theta[mask_void] - th_v) ** 2)) - float(
            np.mean(two_sig2_num[mask_void])
        )
        q_d_over = (2.0 / 3.0) * float(np.mean((theta[mask_over] - th_o) ** 2)) - float(
            np.mean(two_sig2_num[mask_over])
        )
        partition_res = abs(
            f_void * q_d_void + f_over * q_d_over + (2.0 / 3.0) * f_void * f_over * (th_v - th_o) ** 2 - q_t3
        )
        assert partition_res < 1e-14

        buchert_grids[n_grid] = {
            "delta_min": float(np.min(delta_spec)),
            "delta_max": float(np.max(delta_spec)),
            "delta_mean": float(np.mean(delta_spec)),
            "f_void": f_void,
            "Q_T3": q_t3,
            "Q_void": q_void_div,
            "Q_overdense": q_over_div,
            "weighted_cancel": float(abs(weighted_cancel)),
            "partition_identity_res": float(partition_res),
        }

    # Check realistic void/filament contrast on finest grid
    assert -0.95 < buchert_grids[32]["delta_min"] < -0.50
    assert 1.20 < buchert_grids[32]["delta_max"] < 2.20

    # -------------------------------------------------------------------------
    # 1.2 Symbolic & Numerical Proof of NG-IV.47 (Zero-Lambda Sachs Ceiling)
    # -------------------------------------------------------------------------
    om_sym, z_sym, H0_sym = sp.symbols("Omega_m z H_0", positive=True)
    # Cross-check operator_bank.sachs_optical_focusing_2
    max_opbank_sachs_err = 0.0
    for om_val in (0.30, 0.315, 1.0):
        for z_val in (0.0, 0.5, 1.0):
            m_bank = operator_bank.sachs_optical_focusing_2(omega_m=om_val, z=z_val)
            m_ref = np.array([[0.0, 1.0], [-1.5 * om_val * (1.0 + z_val) ** 5, 0.0]], dtype=complex)
            max_opbank_sachs_err = max(max_opbank_sachs_err, float(np.max(np.abs(m_bank - m_ref))))
            assert abs(np.trace(m_bank)) < 1e-15
            assert m_bank[1, 0].real < 0.0
    assert max_opbank_sachs_err < 1e-15

    # Exact SymPy derivation of Milne empty-beam Sachs solution
    D_A_fn = sp.Function("D_A")(z_sym)
    # dlambda/dz = -1 / (H_0 * (1 + z)^3) => d/dlambda = -H_0 (1+z)^3 d/dz
    d2DA_dlam2_milne = H0_sym * (1 + z_sym) ** 3 * sp.diff(H0_sym * (1 + z_sym) ** 3 * sp.diff(D_A_fn, z_sym), z_sym)
    sol_milne = sp.dsolve(sp.Eq(d2DA_dlam2_milne, 0), D_A_fn)
    c1, c2 = sorted(sol_milne.free_symbols - {z_sym, H0_sym}, key=lambda s: s.name)
    expr_gen = sol_milne.rhs
    ic_sol = sp.solve(
        [
            sp.Eq(expr_gen.subs(z_sym, 0), 0),
            sp.Eq(sp.diff(expr_gen, z_sym).subs(z_sym, 0), 1 / H0_sym),
        ],
        (c1, c2),
    )
    D_A_milne = sp.simplify(expr_gen.subs(ic_sol))
    D_A_milne_target = z_sym * (1 + z_sym / 2) / (H0_sym * (1 + z_sym) ** 2)
    milne_da_res = sp.simplify(D_A_milne - D_A_milne_target)
    D_L_milne = sp.simplify((1 + z_sym) ** 2 * D_A_milne)
    milne_dl_res = sp.simplify(D_L_milne - z_sym * (1 + z_sym / 2) / H0_sym)
    assert milne_da_res == 0
    assert milne_dl_res == 0

    # Also prove homogeneous flat LambdaCDM satisfies the transformed Sachs ODE identically
    ol_sym = sp.symbols("Omega_Lambda", positive=True)
    E_sym = sp.sqrt(om_sym * (1 + z_sym) ** 3 + ol_sym)
    chi_fn = sp.Function("chi")(z_sym)
    u_bar = chi_fn / (1 + z_sym)
    v_bar = (1 + z_sym) ** 2 * E_sym * sp.diff(u_bar, z_sym)
    v_bar_sub = sp.simplify(v_bar.subs(sp.diff(chi_fn, z_sym), 1 / E_sym))
    dv_dz_sub = sp.simplify(
        sp.diff(v_bar_sub, z_sym).subs(sp.diff(chi_fn, z_sym), 1 / E_sym)
        + sp.Rational(3, 2) * om_sym * (1 + z_sym) ** 3 * u_bar / E_sym
    )
    assert dv_dz_sub == 0, f"Homogeneous flat FRW Sachs ODE residual != 0: {dv_dz_sub}"

    # 2-grid Gauss-Legendre (64 -> 96) comparison: flat LambdaCDM vs Milne vs EdS
    omega_m = 0.315
    omega_4f = 0.685
    z_check_list = (0.3, 0.5, 0.6, 0.8, 1.0, 1.5)
    dl_table: Dict[float, Dict[str, float]] = {}
    max_gl_drift_dl = 0.0

    for zv in z_check_list:
        chi_64 = _gl_quad(lambda zq: 1.0 / _flat_lcdm_E(zq, omega_m, omega_4f), 0.0, zv, 64)
        chi_96 = _gl_quad(lambda zq: 1.0 / _flat_lcdm_E(zq, omega_m, omega_4f), 0.0, zv, 96)
        drift = abs(chi_96 - chi_64) / chi_96
        max_gl_drift_dl = max(max_gl_drift_dl, drift)

        dl_lcdm = (1.0 + zv) * chi_96
        dl_milne = zv * (1.0 + 0.5 * zv)
        dl_eds = (1.0 + zv) * 2.0 * (1.0 - 1.0 / math.sqrt(1.0 + zv))

        dmu_vs_milne = 5.0 * math.log10(dl_lcdm / dl_milne)
        dmu_vs_eds = 5.0 * math.log10(dl_lcdm / dl_eds)
        # Across the SNe Ia accelerating window z <= 1.0, flat LambdaCDM strictly exceeds both Milne and EdS;
        # at z = 1.5 (> z_cross ~ 1.18), high-z matter deceleration causes LCDM to dip below coasting Milne while remaining >> EdS.
        assert dl_lcdm > dl_eds
        if zv <= 1.0:
            assert dl_lcdm > dl_milne > dl_eds
        else:
            assert dl_milne > dl_lcdm > dl_eds
        dl_table[zv] = {
            "H0_DL_LCDM": dl_lcdm,
            "H0_DL_Milne": dl_milne,
            "H0_DL_EdS": dl_eds,
            "dmu_vs_Milne_mag": dmu_vs_milne,
            "dmu_vs_EdS_mag": dmu_vs_eds,
        }

    assert max_gl_drift_dl < 1e-14
    assert dl_table[0.5]["dmu_vs_Milne_mag"] > 0.11
    assert dl_table[0.6]["dmu_vs_Milne_mag"] > 0.10
    assert dl_table[0.6]["dmu_vs_EdS_mag"] > 0.28

    # -------------------------------------------------------------------------
    # 1.3 3-Grid (16^3, 24^3, 32^3) x 3-Grid RK4 (N_z in {100, 200, 400})
    #     3D Periodic Cosmic-Web Relativistic Sachs Optical Ray-Tracing
    # -------------------------------------------------------------------------
    z_src = 0.80
    l_box = 300.0  # Mpc/h
    c_over_h0 = 2997.92  # Mpc/h
    dirs_26 = _cubic_26_directions()  # shape (26, 3)
    # Generic mean-density observer offset inside [0, 2*pi)^3
    x_obs = np.array([1.73, 2.41, 4.19], dtype=float)

    # Pre-extract exact Fourier modes from each N^3 grid (N in {16, 24, 32})
    spectral_by_grid = {n_g: _extract_spectral_modes(web_grids[n_g]) for n_g in (16, 24, 32)}

    # Homogeneous flat VPFT L8.1.1 background D_A_bar(z_src) via 96-pt GL
    chi_bar_src = _gl_quad(lambda zq: 1.0 / _flat_lcdm_E(zq, omega_m, omega_4f), 0.0, z_src, 96)
    da_bar_src = chi_bar_src / (1.0 + z_src)
    dl_bar_src = (1.0 + z_src) * chi_bar_src

    def _trace_26_rays_rk4(n_grid: int, n_z: int) -> np.ndarray:
        """Integrate coupled relativistic Sachs ODE along 26 rays to z_src via RK4."""
        k_vecs, coeffs = spectral_by_grid[n_grid]  # (M, 3), (M,)
        dz = z_src / float(n_z)
        # Precompute z, E(z), D_+(z)/D_+(0) at all 2*n_z + 1 half-step nodes
        z_half_grid = np.linspace(0.0, z_src, 2 * n_z + 1)
        e_half = _flat_lcdm_E(z_half_grid, omega_m, omega_4f)
        dplus_half = _linear_growth_ratio_array(z_half_grid, omega_m, omega_4f)

        # Precompute k . n_hat (M x 26) and k . x_obs (M,)
        k_dot_n = k_vecs @ dirs_26.T  # (M, 26)
        k_dot_x0 = k_vecs @ x_obs  # (M,)
        scale_box = (2.0 * math.pi / l_box) * c_over_h0

        def _delta_along_rays(chi_scalar: float, growth_factor: float) -> np.ndarray:
            # phases shape (M, 26)
            phases = k_dot_x0[:, None] + (scale_box * chi_scalar) * k_dot_n
            d_vals = (coeffs[:, None] * np.exp(1j * phases)).sum(axis=0).real
            return growth_factor * d_vals

        # State vectors across 26 rays: u = H_0 D_A, v = (1+z)^2 E du/dz, scalar chi
        u = np.zeros(26, dtype=float)
        v = np.ones(26, dtype=float)
        chi = 0.0

        def _rhs(z_idx: int, u_st: np.ndarray, v_st: np.ndarray, chi_st: float) -> Tuple[np.ndarray, np.ndarray, float]:
            zv = float(z_half_grid[z_idx])
            ev = float(e_half[z_idx])
            gv = float(dplus_half[z_idx])
            delta_v = _delta_along_rays(chi_st, gv)
            du = v_st / (((1.0 + zv) ** 2) * ev)
            dv = -1.5 * omega_m * ((1.0 + zv) ** 3) * (1.0 + delta_v) * u_st / ev
            dchi = 1.0 / ev
            return du, dv, dchi

        for step in range(n_z):
            i0 = 2 * step
            im = i0 + 1
            i1 = i0 + 2
            du1, dv1, dc1 = _rhs(i0, u, v, chi)
            du2, dv2, dc2 = _rhs(im, u + 0.5 * dz * du1, v + 0.5 * dz * dv1, chi + 0.5 * dz * dc1)
            du3, dv3, dc3 = _rhs(im, u + 0.5 * dz * du2, v + 0.5 * dz * dv2, chi + 0.5 * dz * dc2)
            du4, dv4, dc4 = _rhs(i1, u + dz * du3, v + dz * dv3, chi + dz * dc3)
            u = u + (dz / 6.0) * (du1 + 2.0 * du2 + 2.0 * du3 + du4)
            v = v + (dz / 6.0) * (dv1 + 2.0 * dv2 + 2.0 * dv3 + dv4)
            chi = chi + (dz / 6.0) * (dc1 + 2.0 * dc2 + 2.0 * dc3 + dc4)

        return u  # H_0 D_A(z_src) for all 26 sightlines

    # 3-grid RK4 convergence study on finest 32^3 spectral box
    da_32_100 = _trace_26_rays_rk4(32, 100)
    da_32_200 = _trace_26_rays_rk4(32, 200)
    da_32_400 = _trace_26_rays_rk4(32, 400)
    err_100_200 = float(np.linalg.norm(da_32_100 - da_32_200, ord=np.inf))
    err_200_400 = float(np.linalg.norm(da_32_200 - da_32_400, ord=np.inf))
    p_rk4_sachs = math.log2(err_100_200 / err_200_400)
    assert 3.95 <= p_rk4_sachs <= 4.05, f"Sachs RK4 order {p_rk4_sachs} outside [3.95, 4.05]"

    # 3-grid spatial spectral invariance check across 16^3, 24^3, 32^3 at N_z = 200
    da_16_200 = _trace_26_rays_rk4(16, 200)
    da_24_200 = _trace_26_rays_rk4(24, 200)
    drift_16_32 = float(np.max(np.abs(da_16_200 - da_32_200)))
    drift_24_32 = float(np.max(np.abs(da_24_200 - da_32_200)))
    assert drift_16_32 < 1e-11
    assert drift_24_32 < 1e-11

    # Physical weak-lensing flux conservation & distance-modulus bias across 26 sightlines
    ratio_da = da_32_400 / da_bar_src
    flux_mean = float(np.mean(ratio_da ** (-2)))
    flux_cons_err = abs(flux_mean - 1.0)
    dl_26 = ((1.0 + z_src) ** 2) * da_32_400
    dl_bias_rel = abs(float(np.mean(dl_26)) / dl_bar_src - 1.0)
    dmu_26 = 5.0 * np.log10(dl_26 / dl_bar_src)
    dmu_mean_mag = float(np.mean(dmu_26))
    dmu_std_mag = float(np.std(dmu_26))

    assert flux_cons_err < 5e-3, f"Photon flux conservation error {flux_cons_err} >= 5e-3"
    assert dl_bias_rel < 1e-2, f"Mean D_L bias {dl_bias_rel} >= 1e-2"

    return {
        "buchert_integrability_sympy_res": int(buchert_integrability_res),
        "buchert_q_to_lap_hess_sympy_res": int(q_to_lap_hess_res),
        "buchert_total_div_sympy_res": int(total_div_res),
        "buchert_3grid": buchert_grids,
        "opbank_sachs_max_err": max_opbank_sachs_err,
        "milne_da_sympy_res": int(milne_da_res),
        "milne_dl_sympy_res": int(milne_dl_res),
        "homogeneous_frw_sachs_sympy_res": int(dv_dz_sub),
        "gl_64_96_dl_max_drift": max_gl_drift_dl,
        "ng_iv_47_dl_table": dl_table,
        "raytrace_z_src": z_src,
        "raytrace_p_rk4": p_rk4_sachs,
        "raytrace_err_100_200": err_100_200,
        "raytrace_err_200_400": err_200_400,
        "raytrace_spatial_drift_16_32": drift_16_32,
        "raytrace_spatial_drift_24_32": drift_24_32,
        "raytrace_flux_cons_err": flux_cons_err,
        "raytrace_dl_bias_rel": dl_bias_rel,
        "raytrace_dmu_mean_mag": dmu_mean_mag,
        "raytrace_dmu_std_mag": dmu_std_mag,
    }


# =============================================================================
# SECTION 2: KR STIFF BBN BOUND, NG-IV.48 HOPFION UNWINDING, RELIC & A=7 BBN
# =============================================================================


def _stereographic_hopf_field(
    x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact stereographic Q_H = 1 Hopf map n(x) in S^2 and exact analytic derivatives dn_i/dx_j.

    Returns:
      n: shape (3, Nx, Ny, Nz)
      dn: shape (3, 3, Nx, Ny, Nz) where dn[j, a] = d(n_a)/d(x_j)
    """
    r2 = x * x + y * y + z * z
    denom = r2 + 1.0
    inv_d = 1.0 / denom
    inv_d2 = inv_d * inv_d

    # z_1 = (r^2 - 1 + 2 i z) / (r^2 + 1), z_2 = 2 (x + i y) / (r^2 + 1)
    z1 = ((r2 - 1.0) + 2.0j * z) * inv_d
    z2 = (2.0 * (x + 1.0j * y)) * inv_d

    # Exact analytic derivatives of z_1 and z_2 w.r.t. (x, y, z)
    # d(z_1)/dx_j = ((2 x_j + 2 i delta_{j,z}) (r^2 + 1) - (r^2 - 1 + 2 i z) (2 x_j)) / (r^2 + 1)^2
    #             = (4 x_j (1 - i z) + 2 i delta_{j,z} (r^2 + 1)) / (r^2 + 1)^2
    coords = (x, y, z)
    dz1 = [
        (4.0 * coords[j] * (1.0 - 1.0j * z) + (2.0j * denom if j == 2 else 0.0)) * inv_d2
        for j in range(3)
    ]
    dz2_num_deriv = (2.0, 2.0j, 0.0)
    dz2 = [
        (dz2_num_deriv[j] * denom - 4.0 * (x + 1.0j * y) * coords[j]) * inv_d2
        for j in range(3)
    ]

    # n = z^dag sigma z: n1 = 2 Re(z1* z2), n2 = 2 Im(z1* z2), n3 = |z1|^2 - |z2|^2
    p12 = np.conj(z1) * z2
    n1 = 2.0 * p12.real
    n2 = 2.0 * p12.imag
    n3 = (z1.real ** 2 + z1.imag ** 2) - (z2.real ** 2 + z2.imag ** 2)
    n = np.stack([n1, n2, n3], axis=0)

    dn = np.empty((3, 3) + x.shape, dtype=float)
    for j in range(3):
        dp = np.conj(dz1[j]) * z2 + np.conj(z1) * dz2[j]
        dn[j, 0] = 2.0 * dp.real
        dn[j, 1] = 2.0 * dp.imag
        dn[j, 2] = 2.0 * ((np.conj(z1) * dz1[j]).real - (np.conj(z2) * dz2[j]).real)
    return n, dn


def _rk4_lee_weinberg(
    lam_lw: float,
    g_dm: float,
    g_star_s: float,
    x0: float,
    x1: float,
    h: float,
) -> float:
    """Integrate dY/dx = -(lam_lw / x^2) * (Y^2 - Y_eq(x)^2) via fixed-step RK4 on [x0, x1]."""
    c_eq = (45.0 / (2.0 * (math.pi ** 4))) * math.sqrt(math.pi / 8.0) * (g_dm / g_star_s)

    def _y_eq(xv: float) -> float:
        return c_eq * (xv ** 1.5) * math.exp(-xv)

    def _rhs(xv: float, yv: float) -> float:
        ye = _y_eq(xv)
        return -(lam_lw / (xv * xv)) * (yv * yv - ye * ye)

    n_steps = int(round((x1 - x0) / h))
    assert abs(n_steps * h - (x1 - x0)) < 1e-12
    x = x0
    y = _y_eq(x0)
    for _ in range(n_steps):
        k1 = _rhs(x, y)
        k2 = _rhs(x + 0.5 * h, y + 0.5 * h * k1)
        k3 = _rhs(x + 0.5 * h, y + 0.5 * h * k2)
        k4 = _rhs(x + h, y + h * k3)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        x = x + h
    return y


def section2_kr_bbn_hopfion_unwinding_and_a7_wildermuth() -> Dict[str, Any]:
    """Verify L8.1.5 (KR stiff BBN bound + thermal relic), NG-IV.48 (Hopfion unwinding), & A=7 BBN."""
    # -------------------------------------------------------------------------
    # 2.1 Kalb-Ramond Stiff w_KR = +1 (a^-6) BBN Non-Contamination Bound
    # -------------------------------------------------------------------------
    a_reh, a_bbn, T_reh, T_bbn = sp.symbols("a_reh a_BBN T_reh T_BBN", positive=True)
    gs_reh, gs_bbn, gr_reh, gr_bbn = sp.symbols("g_s_reh g_s_BBN g_r_reh g_r_BBN", positive=True)
    r_init = sp.symbols("r_KR_reh", positive=True)

    # Entropy conservation: g_{*,s} a^3 T^3 = const => (a_reh/a_BBN)^3 = (gs_bbn/gs_reh)*(T_bbn/T_reh)^3
    a_ratio_cubed = (gs_bbn / gs_reh) * (T_bbn / T_reh) ** 3
    rho_kr_ratio = a_ratio_cubed ** 2  # stiff w_KR = +1 => rho_KR ~ a^-6
    rho_r_ratio = (gr_bbn / gr_reh) * (T_bbn / T_reh) ** 4
    kr_over_r_bbn = sp.simplify(r_init * rho_kr_ratio / rho_r_ratio)
    kr_over_r_target = r_init * (gs_bbn / gs_reh) ** 2 * (gr_reh / gr_bbn) * (T_bbn / T_reh) ** 2
    kr_ratio_sympy_res = sp.simplify(kr_over_r_bbn - kr_over_r_target)
    assert kr_ratio_sympy_res == 0

    # When g_{*,s} = g_{*,rho} = g_* at both epochs, simplifies to r_init * (g_*_BBN / g_*_reh) * (T_BBN / T_reh)^2
    g_reh, g_bbn = sp.symbols("g_reh g_BBN", positive=True)
    kr_equal_g_res = sp.simplify(
        kr_over_r_bbn.subs({gs_reh: g_reh, gr_reh: g_reh, gs_bbn: g_bbn, gr_bbn: g_bbn})
        - r_init * (g_bbn / g_reh) * (T_bbn / T_reh) ** 2
    )
    assert kr_equal_g_res == 0

    # Numeric evaluation: T_BBN = 1 MeV, g_{*,rho}(BBN) = g_{*,s}(BBN) = 10.75
    g_bbn_val = 10.75
    g_sm_val = 106.75
    t_bbn_mev = 1.0
    # Conservative post-e+e- normalization factor (8/7)*(11/4)^(4/3)*(g_*/2) vs exact T=1 MeV factor (4/7)*g_*
    neff_pref_cons = (8.0 / 7.0) * ((11.0 / 4.0) ** (4.0 / 3.0)) * (g_bbn_val / 2.0)
    neff_pref_exact_1mev = (4.0 / 7.0) * g_bbn_val

    # High reheat T_reh = 10^9 GeV = 10^12 MeV at equipartition r_init = 1
    t_reh_high_mev = 1.0e12
    ratio_high = (g_bbn_val / g_sm_val) * ((t_bbn_mev / t_reh_high_mev) ** 2)
    dneff_high_cons = neff_pref_cons * ratio_high
    dneff_high_exact = neff_pref_exact_1mev * ratio_high
    assert dneff_high_cons < 1e-22

    # Low reheat T_reh = 15 MeV at equipartition r_init = 1 (both g_reh = 10.75 physical at 15 MeV and g_reh = 106.75)
    t_reh_low_mev = 15.0
    ratio_low_same_g = 1.0 * ((t_bbn_mev / t_reh_low_mev) ** 2)
    dneff_low_cons_same_g = neff_pref_cons * ratio_low_same_g
    dneff_low_exact_same_g = neff_pref_exact_1mev * ratio_low_same_g
    dneff_low_cons_high_g = neff_pref_cons * (g_bbn_val / g_sm_val) * ((t_bbn_mev / t_reh_low_mev) ** 2)
    assert dneff_low_cons_same_g < 0.17
    assert dneff_low_exact_same_g < 0.17
    assert dneff_low_cons_high_g < 0.17

    # -------------------------------------------------------------------------
    # 2.2 Symbolic & Numerical Proof of NG-IV.48 (Bare S^3 Hopfion Unwinding)
    # -------------------------------------------------------------------------
    x, y, z, alpha = sp.symbols("x y z alpha", real=True)
    th = sp.Function("theta")(x, y, z)
    ph = sp.Function("phi")(x, y, z)

    n_sym = [sp.sin(th) * sp.cos(ph), sp.sin(th) * sp.sin(ph), sp.cos(th)]
    q_sym = [sp.sin(alpha), sp.cos(alpha) * n_sym[0], sp.cos(alpha) * n_sym[1], sp.cos(alpha) * n_sym[2]]

    s3_norm_res = sp.simplify(sum(qi ** 2 for qi in q_sym) - 1)
    assert s3_norm_res == 0

    # Baryon density B_0 ~ det([q, d_x q, d_y q, d_z q])
    coords = (x, y, z)
    b0_mat = sp.Matrix([[q_sym[a]] + [sp.diff(q_sym[a], c) for c in coords] for a in range(4)])
    b0_sympy_res = sp.simplify(b0_mat.det())
    assert b0_sympy_res == 0

    # Exact fast polynomial-ring reduction for full SU(2) Skyrme current L_i = U^dag d_i U
    # Substitute trig functions and partial derivatives by commuting symbols modulo sin^2 + cos^2 = 1.
    sa_s, ca_s, st_s, ct_s, sp_s, cp_s = sp.symbols("s_a c_a s_t c_t s_p c_p", real=True)
    dth_syms = sp.symbols("th_x th_y th_z", real=True)
    dph_syms = sp.symbols("ph_x ph_y ph_z", real=True)
    trig_sub = {
        sp.sin(alpha): sa_s,
        sp.cos(alpha): ca_s,
        sp.sin(th): st_s,
        sp.cos(th): ct_s,
        sp.sin(ph): sp_s,
        sp.cos(ph): cp_s,
        sp.diff(th, x): dth_syms[0],
        sp.diff(th, y): dth_syms[1],
        sp.diff(th, z): dth_syms[2],
        sp.diff(ph, x): dph_syms[0],
        sp.diff(ph, y): dph_syms[1],
        sp.diff(ph, z): dph_syms[2],
    }

    def _trig_poly_reduce(expr: sp.Expr) -> sp.Expr:
        """Exact polynomial reduction modulo s^2 + c^2 = 1 for (alpha, theta, phi)."""
        e = sp.expand(expr.subs(trig_sub))
        for s_v, c_v in ((sa_s, ca_s), (st_s, ct_s), (sp_s, cp_s)):
            p = sp.Poly(e, s_v)
            # Replace s_v^(2k) -> (1 - c_v^2)^k and s_v^(2k+1) -> s_v*(1 - c_v^2)^k
            acc = sp.Integer(0)
            for (deg,), coeff in p.terms():
                q_deg, r_deg = divmod(deg, 2)
                acc += coeff * ((1 - c_v ** 2) ** q_deg) * (s_v if r_deg else 1)
            e = sp.expand(acc)
        return e

    # Full SU(2) Skyrme current L_i = U^dag d_i U
    I2 = sp.eye(2)
    s1 = sp.Matrix([[0, 1], [1, 0]])
    s2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    s3 = sp.Matrix([[1, 0], [0, -1]])
    U = q_sym[0] * I2 + sp.I * (q_sym[1] * s1 + q_sym[2] * s2 + q_sym[3] * s3)
    Udag = q_sym[0] * I2 - sp.I * (q_sym[1] * s1 + q_sym[2] * s2 + q_sym[3] * s3)
    L_list = [(Udag * sp.diff(U, c)).applyfunc(_trig_poly_reduce) for c in coords]

    e2_alpha = _trig_poly_reduce(sum(-sp.Rational(1, 2) * (Li * Li).trace() for Li in L_list))
    e2_zero = _trig_poly_reduce(e2_alpha.subs({sa_s: 0, ca_s: 1}))
    e2_scale_res = _trig_poly_reduce(e2_alpha - ca_s ** 2 * e2_zero)
    assert e2_scale_res == 0

    e4_terms = []
    for i in range(3):
        for j in range(i + 1, 3):
            comm_ij = (L_list[i] * L_list[j] - L_list[j] * L_list[i]).applyfunc(_trig_poly_reduce)
            e4_terms.append(_trig_poly_reduce(-sp.Rational(1, 4) * (comm_ij * comm_ij).trace()))
    e4_alpha = _trig_poly_reduce(sum(e4_terms))
    e4_zero = _trig_poly_reduce(e4_alpha.subs({sa_s: 0, ca_s: 1}))
    e4_scale_res = _trig_poly_reduce(e4_alpha - ca_s ** 4 * e4_zero)
    assert e4_scale_res == 0

    E2_0, E4_0 = sp.symbols("E2_0 E4_0", positive=True)
    E_skyrme = sp.cos(alpha) ** 2 * E2_0 + sp.cos(alpha) ** 4 * E4_0
    dE_dalpha_res = sp.simplify(
        sp.diff(E_skyrme, alpha) + sp.sin(2 * alpha) * (E2_0 + 2 * sp.cos(alpha) ** 2 * E4_0)
    )
    assert dE_dalpha_res == 0

    # Numerical 3D 24^3 box verification on [-4, 4]^3 for stereographic Q_H = 1 Hopfion
    n_hopf = 24
    l_hopf = 8.0
    dx = l_hopf / float(n_hopf)
    lin_h = -4.0 + (np.arange(n_hopf) + 0.5) * dx
    xh, yh, zh = np.meshgrid(lin_h, lin_h, lin_h, indexing="ij")
    n_fld, dn_fld = _stereographic_hopf_field(xh, yh, zh)
    assert float(np.max(np.abs(np.sum(n_fld * n_fld, axis=0) - 1.0))) < 1e-14

    # Faddeev magnetic/vorticity field B_i = (1/2) eps_{ijk} n . (d_j n x d_k n)
    b_fld = np.empty((3, n_hopf, n_hopf, n_hopf), dtype=float)
    b_fld[0] = np.sum(n_fld * np.cross(dn_fld[1], dn_fld[2], axis=0), axis=0)
    b_fld[1] = np.sum(n_fld * np.cross(dn_fld[2], dn_fld[0], axis=0), axis=0)
    b_fld[2] = np.sum(n_fld * np.cross(dn_fld[0], dn_fld[1], axis=0), axis=0)

    # 3D spectral Biot-Savart: A_hat(k) = (i k x B_hat(k)) / |k|^2
    kf = 2.0 * math.pi * np.fft.fftfreq(n_hopf, d=dx)
    kxh, kyh, kzh = np.meshgrid(kf, kf, kf, indexing="ij")
    k2 = kxh * kxh + kyh * kyh + kzh * kzh
    b_hat = np.stack([np.fft.fftn(b_fld[c]) for c in range(3)], axis=0)
    k_stack = np.stack([kxh, kyh, kzh], axis=0)
    k_cross_b = np.cross(k_stack, b_hat, axis=0)
    a_hat = np.zeros_like(b_hat)
    nz_mask = k2 > 0.0
    for c in range(3):
        a_hat[c, nz_mask] = 1.0j * k_cross_b[c, nz_mask] / k2[nz_mask]
    a_fld = np.stack([np.fft.ifftn(a_hat[c]).real for c in range(3)], axis=0)
    q_h_box = abs(float(np.sum(a_fld * b_fld) * (dx ** 3) / ((4.0 * math.pi) ** 2)))
    assert q_h_box > 0.90, f"Box Whitehead helicity Q_H = {q_h_box} <= 0.90"

    # Exact stereographic S^3 Hopf-connection helicity integral:
    # A_i = -2 i (z^dag d_i z) obeys curl A = B and A . B = -64 / (1 + r^2)^3 pointwise on R^3,
    # integrating via r = tan(t) to (1/(4*pi)^2) int_0^inf 4*pi r^2 (64 / (1 + r^2)^3) dr === 1.
    q_h_exact_s3 = _gl_quad(
        lambda tq: (
            4.0 * math.pi * (np.tan(tq) ** 2) * (1.0 / (np.cos(tq) ** 2))
            * (64.0 / ((1.0 + np.tan(tq) ** 2) ** 3))
            / ((4.0 * math.pi) ** 2)
        ),
        0.0,
        0.5 * math.pi,
        64,
    )
    assert abs(q_h_exact_s3 - 1.0) < 1e-14

    # Evaluate E_2(alpha), E_4(alpha), max|B_0(alpha)| on 24^3 box via SU(2) currents L_i
    # L_i = i cos(alpha) (v_i . sigma), v_i = sin(alpha) d_i n + cos(alpha) (n x d_i n)
    # Check directly using explicit 2x2 SU(2) matrices on every grid site!
    alphas = (0.0, math.pi / 6.0, math.pi / 4.0, math.pi / 3.0, 0.5 * math.pi)
    e2_vals: List[float] = []
    e4_vals: List[float] = []
    max_b0_all = 0.0
    dvol = dx ** 3

    for alp in alphas:
        ca, sa = math.cos(alp), math.sin(alp)
        # Vector v_i (shape 3, 3, N, N, N): v_i = sa * d_i n + ca * (n x d_i n)
        # Exact identity verified by building L_i = i ca (v_i . sigma) directly from U^dag d_i U
        u0 = sa
        uv = ca * n_fld  # (3, N, N, N)
        # L_i = U^dag d_i U = (u0 - i uv.sigma)(i ca d_i n . sigma)
        #     = ca * (uv . d_i n) I + i ca (u0 d_i n + uv x d_i n) . sigma
        l_scalar = [ca * np.sum(uv * dn_fld[j], axis=0) for j in range(3)]
        l_vec = [ca * (u0 * dn_fld[j] + np.cross(uv, dn_fld[j], axis=0)) for j in range(3)]
        for j in range(3):
            assert float(np.max(np.abs(l_scalar[j]))) < 1e-14

        # B_0 = (1/(2*pi^2)) * l_vec[0] . (l_vec[1] x l_vec[2]) (since Tr(L_0 [L_1, L_2]) = -4 l0.(l1 x l2))
        b0_field = (1.0 / (2.0 * math.pi ** 2)) * np.sum(
            l_vec[0] * np.cross(l_vec[1], l_vec[2], axis=0), axis=0
        )
        max_b0_all = max(max_b0_all, float(np.max(np.abs(b0_field))))

        # e_2 = sum_i |l_vec[i]|^2, e_4 = 2 * sum_{i<j} |l_vec[i] x l_vec[j]|^2
        e2_a = float(sum(np.sum(l_vec[i] ** 2) for i in range(3)) * dvol)
        e4_a = float(
            2.0
            * sum(
                np.sum(np.cross(l_vec[i], l_vec[j], axis=0) ** 2)
                for i in range(3)
                for j in range(i + 1, 3)
            )
            * dvol
        )
        e2_vals.append(e2_a)
        e4_vals.append(e4_a)

    assert max_b0_all < 1e-14
    max_e2_scale_err = max(abs(e2_vals[k] / e2_vals[0] - math.cos(alphas[k]) ** 2) for k in range(len(alphas)))
    max_e4_scale_err = max(abs(e4_vals[k] / e4_vals[0] - math.cos(alphas[k]) ** 4) for k in range(len(alphas)))
    assert max_e2_scale_err < 1e-14
    assert max_e4_scale_err < 1e-14

    # -------------------------------------------------------------------------
    # 2.3 3-Grid RK4 Lee-Weinberg Freeze-Out & Griest-Kamionkowski Unitarity Bound
    # -------------------------------------------------------------------------
    m_pl_gev = 1.22091e19  # Full Planck mass G^(-1/2) in GeV
    hbar_c_gev_cm = 1.973269804e-14
    c_cm_s = 2.99792458e10
    gev_m2_to_cm3_s = (hbar_c_gev_cm ** 2) * c_cm_s  # 1.167330e-17 cm^3 / s
    s0_over_rhoc_h2 = 2891.2 / 1.05375e-5  # 2.743725e8 GeV^-1

    m_dm_ref = 100.0  # GeV
    g_dm_ref = 2.0
    g_star_ref = 86.25
    sigv_ref_cm3s = 2.2e-26
    sigv_ref_gev2 = sigv_ref_cm3s / gev_m2_to_cm3_s
    lam_ref = (
        math.sqrt(math.pi / 45.0)
        * m_pl_gev
        * m_dm_ref
        * math.sqrt(g_star_ref)
        * sigv_ref_gev2
    )

    # Start on post-shoulder non-stiff window x0 = 20.0 -> 120.0 with h in {0.02, 0.01, 0.005}
    x0_lw, x1_lw = 20.0, 120.0
    y_h1 = _rk4_lee_weinberg(lam_ref, g_dm_ref, g_star_ref, x0_lw, x1_lw, 0.02)
    y_h2 = _rk4_lee_weinberg(lam_ref, g_dm_ref, g_star_ref, x0_lw, x1_lw, 0.01)
    y_h3 = _rk4_lee_weinberg(lam_ref, g_dm_ref, g_star_ref, x0_lw, x1_lw, 0.005)
    err_lw_12 = abs(y_h1 - y_h2)
    err_lw_23 = abs(y_h2 - y_h3)
    p_lw_rk4 = math.log2(err_lw_12 / err_lw_23)
    assert 3.95 <= p_lw_rk4 <= 4.05, f"Lee-Weinberg RK4 order {p_lw_rk4} outside [3.95, 4.05]"

    omega_dm_h2_ref = m_dm_ref * y_h3 * s0_over_rhoc_h2
    assert 0.10 <= omega_dm_h2_ref <= 0.14, f"Omega_DM h^2 = {omega_dm_h2_ref} outside [0.10, 0.14]"

    # Griest-Kamionkowski (1990) s-wave partial-wave unitarity bound:
    # <sigma v>_max = 4*pi / (M_DM^2 * v_rel), v_rel = sqrt(6 / x_f), g_* = 106.75 (T_f >> TeV)
    g_star_gk = 106.75
    c_eq_gk = (45.0 / (2.0 * (math.pi ** 4))) * math.sqrt(math.pi / 8.0) * (g_dm_ref / g_star_gk)
    x_f_gk = 26.0
    v_rel_gk = math.sqrt(6.0 / x_f_gk)

    def _gk_omega_residual(m_dm_gev: float) -> float:
        sigv_max = 4.0 * math.pi / ((m_dm_gev ** 2) * v_rel_gk)
        lam_m = math.sqrt(math.pi / 45.0) * m_pl_gev * m_dm_gev * math.sqrt(g_star_gk) * sigv_max
        # Place x0_m safely before freeze-out where stiffness J(x0) = 2*lam_m*Y_eq(x0)/x0^2 ~ 10 (h*J ~ 0.2 << 2.78)
        arg_log = max(0.2 * lam_m * c_eq_gk, 10.0)
        x0_m = round((math.log(arg_log) - 0.5 * math.log(math.log(arg_log))) / 0.02) * 0.02
        y_inf = _rk4_lee_weinberg(lam_m, g_dm_ref, g_star_gk, x0_m, x0_m + 100.0, 0.02)
        return m_dm_gev * y_inf * s0_over_rhoc_h2 - 0.120

    m_gk_gev = float(brentq(_gk_omega_residual, 2.0e4, 3.0e5, xtol=1.0))
    m_gk_tev = m_gk_gev / 1.0e3
    assert 80.0 <= m_gk_tev <= 150.0, f"M_GK = {m_gk_tev} TeV outside [80, 150]"

    # -------------------------------------------------------------------------
    # 2.4 A=7 Wildermuth Spin-Orbit Doublet & 2-Grid BBN Gamow-Window Sensitivity
    # -------------------------------------------------------------------------
    ls6 = operator_bank.wildermuth_ls_6()
    evals_ls = np.sort(np.linalg.eigvalsh(ls6))
    expected_ls = np.array([-1.0, -1.0, 0.5, 0.5, 0.5, 0.5])
    ls_eval_err = float(np.max(np.abs(evals_ls - expected_ls)))
    ls_tr_err = float(abs(np.trace(ls6)))
    i6 = np.eye(6, dtype=complex)
    ls_minpoly_err = float(np.max(np.abs((ls6 - 0.5 * i6) @ (ls6 + i6))))
    ls_split = float(evals_ls[-1] - evals_ls[0])
    assert ls_eval_err < 1e-15
    assert ls_tr_err < 1e-15
    assert ls_minpoly_err < 1e-15
    assert abs(ls_split - 1.5) < 1e-15

    # 2-grid Gauss-Legendre (64 -> 96) BBN 3He(alpha, gamma)7Be Gamow-window integral
    z1_he, z2_he = 2.0, 2.0
    m_u_kev = 931494.10242  # keV
    mu_34_kev = (3.0 * 4.0 / 7.0) * m_u_kev
    alpha_em = 1.0 / 137.035999084
    e_gamow_kev = 2.0 * mu_34_kev * ((math.pi * alpha_em * z1_he * z2_he) ** 2)
    s0_kevb = 0.56  # keV * b
    kb_t9_kev = 86.17333262  # k_B * 10^9 K in keV

    gamow_table: Dict[float, Dict[str, float]] = {}
    max_gamow_gl_drift = 0.0
    for t9 in (0.3, 0.5, 0.8, 1.0):
        kt = kb_t9_kev * t9
        e0 = ((e_gamow_kev * (kt ** 2)) / 4.0) ** (1.0 / 3.0)
        # Canonical thermonuclear Gamow integral int_0^inf S(0) exp(-E/kT - sqrt(E_G/E)) dE
        # Substitute E = E_0 * exp(u) on u in [-4.5, 4.5] (integrand < 1e-40 at endpoints)
        def _gamow_u_integrand(u_arr: np.ndarray, kt_val: float = kt, e0_val: float = e0) -> np.ndarray:
            e_arr = e0_val * np.exp(u_arr)
            return s0_kevb * e_arr * np.exp(-e_arr / kt_val - np.sqrt(e_gamow_kev / e_arr))

        i_64 = _gl_quad(_gamow_u_integrand, -4.5, 4.5, 64)
        i_96 = _gl_quad(_gamow_u_integrand, -4.5, 4.5, 96)
        drift_g = abs(i_96 - i_64) / i_96
        max_gamow_gl_drift = max(max_gamow_gl_drift, drift_g)

        # Analytic Gaussian steepest-descent approximation
        delta_g = 4.0 * math.sqrt(e0 * kt / 3.0)
        i_gauss = s0_kevb * (0.5 * math.sqrt(math.pi) * delta_g) * math.exp(-3.0 * e0 / kt)
        ratio_g = i_96 / i_gauss
        assert 1.00 <= ratio_g <= 1.08, f"Gamow exact/Gauss ratio {ratio_g} outside [1.00, 1.08] at T9={t9}"

        gamow_table[t9] = {
            "kT_keV": kt,
            "E0_keV": e0,
            "Delta_keV": delta_g,
            "I_Gamow_96": i_96,
            "I_Gauss": i_gauss,
            "ratio_exact_over_gauss": ratio_g,
            "gl_64_96_drift": drift_g,
        }

    assert max_gamow_gl_drift < 1e-13

    # Resonant 7Be + n <-> p + 7Li* Boltzmann/Saha cluster-threshold sensitivity at T_9 = 0.5
    kt_05_mev = (kb_t9_kev * 0.5) / 1000.0  # 0.0430867 MeV
    delta_b7_grid = (-0.2, -0.1, 0.0, 0.1, 0.2)
    saha_factors = {db: math.exp(-db / kt_05_mev) for db in delta_b7_grid}
    assert 9.5 < saha_factors[-0.1] < 11.0
    assert 0.09 < saha_factors[+0.1] < 0.105

    return {
        "kr_ratio_sympy_res": int(kr_ratio_sympy_res),
        "kr_equal_g_sympy_res": int(kr_equal_g_res),
        "kr_dneff_high_1e9GeV_cons": dneff_high_cons,
        "kr_dneff_high_1e9GeV_exact": dneff_high_exact,
        "kr_dneff_low_15MeV_cons_same_g": dneff_low_cons_same_g,
        "kr_dneff_low_15MeV_exact_same_g": dneff_low_exact_same_g,
        "kr_dneff_low_15MeV_cons_high_g": dneff_low_cons_high_g,
        "hopf_s3_norm_sympy_res": int(s3_norm_res),
        "hopf_b0_sympy_res": int(b0_sympy_res),
        "hopf_e2_scale_sympy_res": int(e2_scale_res),
        "hopf_e4_scale_sympy_res": int(e4_scale_res),
        "hopf_dE_dalpha_sympy_res": int(dE_dalpha_res),
        "hopf_24cube_Q_H_box": q_h_box,
        "hopf_exact_S3_Q_H": q_h_exact_s3,
        "hopf_24cube_max_B0": max_b0_all,
        "hopf_24cube_max_e2_scale_err": max_e2_scale_err,
        "hopf_24cube_max_e4_scale_err": max_e4_scale_err,
        "lw_p_rk4": p_lw_rk4,
        "lw_err_12": err_lw_12,
        "lw_err_23": err_lw_23,
        "lw_omega_dm_h2_ref": omega_dm_h2_ref,
        "gk_M_max_TeV": m_gk_tev,
        "wildermuth_ls_eval_err": ls_eval_err,
        "wildermuth_ls_tr_err": ls_tr_err,
        "wildermuth_ls_minpoly_err": ls_minpoly_err,
        "wildermuth_ls_split": ls_split,
        "gamow_E_G_MeV": e_gamow_kev / 1000.0,
        "gamow_max_gl_64_96_drift": max_gamow_gl_drift,
        "gamow_table": gamow_table,
        "saha_kT_T9_0p5_keV": kt_05_mev * 1000.0,
        "saha_factors_delta_B7_MeV": saha_factors,
    }
