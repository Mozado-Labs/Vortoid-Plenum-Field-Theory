"""Module 29: Compact shadow / soliton strong-field lensing, atomic Coulomb softening & Kelvin circulation scaling."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
import sympy as sp

from pft5.observational_bounds_and_uv import HBAR_C_GEV_M
from pft5.unified_coupled_action import solve_self_consistent_gravitating_soliton_bvp


@dataclass(frozen=True)
class ShadowAndLensingResult:
    schwarzschild_photon_sphere_r_over_m: sp.Expr
    schwarzschild_shadow_b_crit_over_m: sp.Expr
    remnant_inner_stable_ring_r_over_m: float
    remnant_inner_ring_b_max_over_m: float
    remnant_outer_photon_sphere_r_over_m: float
    remnant_shadow_radius_over_m: float
    remnant_shadow_rel_diff_from_schw: float
    eht_bounds_ok: bool
    bvp_m_N: float
    far_lensing_b120_numerical_rad: float
    far_lensing_b120_einstein_rad: float
    far_lensing_rel_err: float
    core_lensing_b0p05_rad: float
    core_lensing_b0p20_rad: float


def analyze_compact_shadow_and_soliton_lensing() -> ShadowAndLensingResult:
    """Prove Schwarzschild photon sphere = 3*sqrt(3) M, EHT shadow for Poloidal-Hill remnant & core-regular lensing."""
    # 1. Exact symbolic Schwarzschild isotropic photon sphere: B_eff(r) = r * Psi(r) / N(r)
    r, m = sp.symbols("r m", positive=True)
    N_s = (1 - m / (2 * r)) / (1 + m / (2 * r))
    Psi_s = (1 + m / (2 * r)) ** 2
    B_eff_s = sp.simplify(r * Psi_s / N_s)
    dB_dr = sp.factor(sp.diff(B_eff_s, r))
    r_ph_sols = sp.solve(dB_dr, r)
    r_ph = [s for s in r_ph_sols if sp.simplify(s / m) > sp.Rational(1, 2)][0]
    expected_r_ph = m * (2 + sp.sqrt(3)) / 2
    assert sp.simplify(r_ph - expected_r_ph) == 0

    b_crit = sp.simplify(B_eff_s.subs(r, r_ph))
    assert sp.simplify(b_crit - 3 * sp.sqrt(3) * m) == 0

    # 2. Horizonless Poloidal-Hill compact remnant metric (eta_core = 0.015, r_core_reg = 0.35, M = 1)
    r_d = np.linspace(1e-4, 30.0, 30000)
    N_rem = np.sqrt(((r_d - 0.5) ** 2 + 0.015**2) / ((r_d + 0.5) ** 2))
    Psi_rem = (1.0 + 0.5 / np.sqrt(r_d**2 + 0.35**2)) ** 2
    B_rem = r_d * Psi_rem / N_rem

    dB = np.diff(B_rem)
    ext_idx = np.where(dB[:-1] * dB[1:] < 0)[0] + 1
    assert len(ext_idx) == 2  # Cunha-Berti-Herdeiro inner stable + outer unstable photon-sphere pairing
    r_in, b_in = float(r_d[ext_idx[0]]), float(B_rem[ext_idx[0]])
    r_out, b_out = float(r_d[ext_idx[1]]), float(B_rem[ext_idx[1]])
    assert b_in > 50.0  # Inner stable light ring
    assert 4.31 <= b_out <= 6.08  # Inside Event Horizon Telescope Sgr A* / M87* shadow window
    rel_schw = abs(b_out - 3.0 * math.sqrt(3.0)) / (3.0 * math.sqrt(3.0))
    assert rel_schw < 0.01

    # 3. Null geodesic lensing deflection on the epsilon_G = 0.08 self-consistent gravitating soliton BVP
    bvp = solve_self_consistent_gravitating_soliton_bvp(epsilon_G=0.08, r_max=1000.0)
    m_N = bvp.m_N
    r_grid = bvp.r_grid
    cs_n = CubicSpline(np.log(r_grid), bvp.N_grid)
    cs_p = CubicSpline(np.log(r_grid), bvp.Psi_grid)

    def beff_scalar(rv: float) -> float:
        if rv <= r_grid[-1]:
            lr = math.log(max(rv, float(r_grid[0])))
            return float(rv * float(cs_p(lr)) / float(cs_n(lr)))
        n_ext = (1.0 - 0.5 * m_N / rv) / (1.0 + 0.5 * m_N / rv)
        p_ext = (1.0 + 0.5 * m_N / rv) ** 2
        return float(rv * p_ext / n_ext)

    def deflection_angle(b: float, r_inf: float = 2.0e5) -> float:
        r_turn = brentq(lambda rv: beff_scalar(rv) - b, 1e-4, max(200.0, 2.0 * b), xtol=1e-13)

        # Desingularize integrable square-root turning point via r = r_turn / (1 - t^2)
        def integrand(t: float) -> float:
            rv = r_turn / (1.0 - t * t)
            bv = beff_scalar(rv)
            denom = math.sqrt(max((bv - b) * (bv + b), 1e-30))
            return 4.0 * b * t / ((1.0 - t * t) * denom)

        t_max = math.sqrt(1.0 - r_turn / r_inf)
        integral, _ = quad(integrand, 1e-6, t_max, epsabs=1e-10, epsrel=1e-9, limit=200)
        # Outer flat-space tail residual from r_inf to infinity: 2 * arcsin(b / r_inf)
        tail = 2.0 * math.asin(min(1.0, b / r_inf))
        return float(integral + tail - math.pi)

    dphi_far = deflection_angle(120.0)
    dphi_einstein = 4.0 * m_N / 120.0 + (15.0 * math.pi / 4.0) * (m_N / 120.0) ** 2
    far_rel_err = abs(dphi_far - dphi_einstein) / dphi_einstein
    assert far_rel_err < 0.01

    dphi_core_005 = deflection_angle(0.05)
    dphi_core_020 = deflection_angle(0.20)
    assert 0.0 < dphi_core_005 < 1.0
    assert 0.0 < dphi_core_020 < 1.0

    return ShadowAndLensingResult(
        schwarzschild_photon_sphere_r_over_m=sp.simplify(r_ph / m),
        schwarzschild_shadow_b_crit_over_m=sp.simplify(b_crit / m),
        remnant_inner_stable_ring_r_over_m=r_in,
        remnant_inner_ring_b_max_over_m=b_in,
        remnant_outer_photon_sphere_r_over_m=r_out,
        remnant_shadow_radius_over_m=b_out,
        remnant_shadow_rel_diff_from_schw=rel_schw,
        eht_bounds_ok=(4.31 <= b_out <= 6.08),
        bvp_m_N=m_N,
        far_lensing_b120_numerical_rad=dphi_far,
        far_lensing_b120_einstein_rad=dphi_einstein,
        far_lensing_rel_err=far_rel_err,
        core_lensing_b0p05_rad=dphi_core_005,
        core_lensing_b0p20_rad=dphi_core_020,
    )


@dataclass(frozen=True)
class AtomicAndCirculationResult:
    v_sol_expr: sp.Expr
    v_sol_poisson_residual: sp.Expr
    v_sol_at_zero: sp.Expr
    v_sol_r2_taylor_coeff: sp.Expr
    v_sol_far_field_r_limit: sp.Expr
    dipole_volume_moment_residual: sp.Expr
    hydrogen_1s2s_shift_hz_at_bench: float
    muonium_1s2s_shift_hz_at_bench: float
    planck_to_dk_sq_over_geom_ratios: sp.Expr
    planck_cancels_rho0_gamma0: bool
    horn_epsilon_r0_over_crt_exact: sp.Expr
    alpha_em_geometric_prefactor: sp.Expr


def prove_core_softened_coulomb_and_kelvin_circulation_scaling() -> AtomicAndCirculationResult:
    """Derive exact core-softened soliton Coulomb potential, Hydrogen 1S-2S bound & Kelvin Planck-scale cancellation."""
    q, r, ell = sp.symbols("q r ell", positive=True)

    # 1. Exact inverse 3D Fourier transform of F_B(q) = (1 + q*ell) * exp(-q*ell)
    v_sol = sp.simplify((2 / (sp.pi * r)) * sp.integrate((sp.sin(q * r) / q) * (1 + q * ell) * sp.exp(-q * ell), (q, 0, sp.oo)))
    expected_v = 2 * (ell * r + (ell**2 + r**2) * sp.atan(r / ell)) / (sp.pi * r * (ell**2 + r**2))
    assert sp.simplify(v_sol - expected_v) == 0

    b0_exact = 4 * ell**3 / (sp.pi**2 * (r**2 + ell**2) ** 3)
    lap_res = sp.simplify(-(1 / (4 * sp.pi * r**2)) * sp.diff(r**2 * sp.diff(v_sol, r), r) - b0_exact)
    assert lap_res == 0

    v0 = sp.limit(v_sol, r, 0)
    assert sp.simplify(v0 - 4 / (sp.pi * ell)) == 0
    v_series = sp.series(v_sol, r, 0, 4).removeO()
    r2_coeff = sp.simplify(v_series.coeff(r, 2))
    assert sp.simplify(r2_coeff + 8 / (3 * sp.pi * ell**3)) == 0

    v_far = sp.limit(r * v_sol, r, sp.oo)
    assert sp.simplify(v_far - 1) == 0

    # Verify volume integral int 4*pi*r^2*(V_sol - 1/r) dr == -(2*pi/3)*<r^2>_B = -2*pi*ell^2
    int_dv = sp.simplify(sp.integrate(4 * sp.pi * r**2 * (v_sol - 1 / r), (r, 0, sp.oo)))
    mom_res = sp.simplify(int_dv + 2 * sp.pi * ell**2)
    assert mom_res == 0

    # Hydrogen & Muonium 1S-2S finite-size shift at ell_bench = 3.0e-21 m
    # Delta nu_{1S-2S} = (7/12) * (alpha^4 m_r c^2 / h) * (3 ell^2 / lambda_bar_C_r^2)
    alpha_em = 1.0 / 137.035999084
    h_planck_gev_s = 4.135667696e-24  # h in GeV * s
    m_e_gev = 0.00051099895
    m_p_gev = 0.93827208816
    m_mu_gev = 0.1056583755
    mr_h = (m_e_gev * m_p_gev) / (m_e_gev + m_p_gev)
    mr_mu = (m_e_gev * m_mu_gev) / (m_e_gev + m_mu_gev)
    lc_h = HBAR_C_GEV_M / mr_h
    lc_mu = HBAR_C_GEV_M / mr_mu
    ell_bench = 3.0e-21

    dnu_h = (7.0 / 12.0) * (alpha_em**4) * (mr_h / h_planck_gev_s) * (3.0 * (ell_bench / lc_h) ** 2)
    dnu_mu = (7.0 / 12.0) * (alpha_em**4) * (mr_mu / h_planck_gev_s) * (3.0 * (ell_bench / lc_mu) ** 2)
    assert dnu_h < 1e-4  # Far below ~10 Hz experimental Hydrogen 1S-2S precision

    # 2. Exact microscopic Kelvin-vortex circulation scaling of Planck length & Horn permittivity
    rho0, gamma0, dk, eta_c, eta_h, eta_k = sp.symbols("rho_0 Gamma_0 d_K eta_c eta_hbar eta_K", positive=True)
    c_star = eta_c * gamma0 / dk
    hbar_eff = eta_h * rho0 * dk**3 * gamma0
    k_port = eta_k * rho0 * c_star**2 * dk**3
    g_eff = c_star**4 * dk / (sp.pi * k_port)

    ell_pl_sq_ratio = sp.simplify((hbar_eff * g_eff / c_star**3) / dk**2)
    expected_pl_ratio = eta_h / (sp.pi * eta_c * eta_k)
    assert sp.simplify(ell_pl_sq_ratio - expected_pl_ratio) == 0
    cancels_rho_gamma = not ell_pl_sq_ratio.has(rho0) and not ell_pl_sq_ratio.has(gamma0)
    assert cancels_rho_gamma

    # At 50/50 Horn vacuum R = r = R0: h = (1 + sqrt(2))*R0, ell_P^2 = (5 + 2*sqrt(2))*R0^2
    eps_over_crt_r0 = sp.radsimp((5 + 2 * sp.sqrt(2)) / (4 * (1 + sp.sqrt(2)) ** 3))
    expected_horn_eps = (11 * sp.sqrt(2) - 15) / 4
    assert sp.simplify(eps_over_crt_r0 - expected_horn_eps) == 0

    alpha_geom_pref = sp.radsimp(1 / (4 * sp.pi * eps_over_crt_r0))
    assert sp.simplify(alpha_geom_pref - 1 / (sp.pi * (11 * sp.sqrt(2) - 15))) == 0

    return AtomicAndCirculationResult(
        v_sol_expr=v_sol,
        v_sol_poisson_residual=lap_res,
        v_sol_at_zero=v0,
        v_sol_r2_taylor_coeff=r2_coeff,
        v_sol_far_field_r_limit=v_far,
        dipole_volume_moment_residual=mom_res,
        hydrogen_1s2s_shift_hz_at_bench=float(dnu_h),
        muonium_1s2s_shift_hz_at_bench=float(dnu_mu),
        planck_to_dk_sq_over_geom_ratios=ell_pl_sq_ratio,
        planck_cancels_rho0_gamma0=cancels_rho_gamma,
        horn_epsilon_r0_over_crt_exact=eps_over_crt_r0,
        alpha_em_geometric_prefactor=alpha_geom_pref,
    )
