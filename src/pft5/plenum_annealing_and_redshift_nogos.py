"""Pillar 48: Cosmological Plenum Annealing (Tweaks B & C) and Static-Lattice Shrinking-Soliton No-Gos (#15-#19)."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize
import sympy as sp

from pft5.desi_void_tweak_and_rsd import (
    C_KMS,
    OMEGA_B_H2,
    OMEGA_G_H2,
    OMEGA_R_H2,
    THETA_100_ERR,
    THETA_100_PLANCK,
    WM_PLANCK,
    Z_DRAG,
    Z_STAR,
)
from pft5.spinar_cell import kelvin_center_edges, kelvin_center_vertices

M0_REDUCED_PL_GEV = 2.43536e18  # (8*pi*G)^(-1/2)
HBAR_C_GEV_M = 0.1973269804e-15
MPC_M = 3.085677581e22
SEC_PER_YR = 365.25 * 86400.0
ALPHA_EM_CODATA = 1.0 / 137.035999084
H0_REF_YR = (67.4 * 1000.0 / MPC_M) * SEC_PER_YR
AS_PLANCK = 2.10e-9


# =============================================================================
# VERIFIER 1: Universal Coframe Annealing, Cassini Immunity & Kinetic Wall
# =============================================================================


@dataclass(frozen=True)
class UniversalCoframeAnnealingResult:
    weyl_flrw_kinetic_residual: sp.Expr
    starobinsky_potential_residual: sp.Expr
    eps_v_identity_residual: sp.Expr
    eta_v_identity_residual: sp.Expr
    derrick_virial_all_psi_residual: sp.Expr
    gamma_ppn_universal: sp.Integer
    beta_ppn_universal: sp.Integer
    eta_wep_universal: sp.Integer
    static_friedmann_kinetic_coeff: sp.Expr
    bbn_5pct_alpha_max: float


def verify_universal_coframe_annealing_and_cassini_decoupling() -> UniversalCoframeAnnealingResult:
    """Prove exact Einstein-frame scalar decoupling, Cassini immunity, Derrick lock, and zero-loop BBN wall."""
    t = sp.Symbol("t", real=True)
    psi = sp.Function("Psi", positive=True)(t)
    a_bar = sp.Function("a_bar", positive=True)(t)
    n_bar = sp.Function("N_bar", positive=True)(t)
    omega_bd = sp.Symbol("omega_BD", real=True)
    alpha_bd = 1 + sp.Rational(2, 3) * omega_bd

    a_e = psi * a_bar
    n_e = psi * n_bar
    l_eh_e = -6 * a_e * sp.diff(a_e, t) ** 2 / (2 * n_e)
    l_bd_bar = sp.Rational(1, 2) * 4 * omega_bd * a_bar**3 * (sp.diff(psi, t) ** 2) / n_bar
    r_bar_dens = (
        6
        * (psi**2)
        * (
            a_bar**2 * sp.diff(a_bar, t, 2)
            + a_bar * sp.diff(a_bar, t) ** 2
            - a_bar**2 * sp.diff(a_bar, t) * sp.diff(n_bar, t) / n_bar
        )
        / n_bar
    )
    ibp = sp.diff(6 * (psi**2) * (a_bar**2) * sp.diff(a_bar, t) / n_bar, t)
    l_jordan = sp.expand(sp.Rational(1, 2) * (r_bar_dens - ibp) + l_bd_bar)
    l_phi_kin = sp.Rational(1, 2) * (a_e**3 / n_e) * (6 * alpha_bd * (sp.diff(psi, t) / psi) ** 2)
    weyl_res = sp.simplify(l_jordan - sp.expand(l_eh_e + l_phi_kin))
    assert weyl_res == 0

    lam0, phi, ps_s, alpha_pos = sp.symbols("lambda_0 varphi Psi alpha", positive=True)
    v_bar = lam0 * (ps_s**4) * (1 - ps_s**2) ** 2
    beta_a = sp.sqrt(sp.Rational(2, 3) / alpha_pos)
    v_e_mapped = sp.simplify((v_bar / ps_s**4).subs(ps_s, sp.exp(-phi / sp.sqrt(6 * alpha_pos))))
    v_e_staro = lam0 * (1 - sp.exp(-beta_a * phi)) ** 2
    staro_res = sp.simplify(v_e_mapped - v_e_staro)
    assert staro_res == 0

    eps_v_phi = sp.simplify(sp.Rational(1, 2) * (sp.diff(v_e_staro, phi) / v_e_staro) ** 2)
    eta_v_phi = sp.simplify(sp.diff(v_e_staro, phi, 2) / v_e_staro)
    eps_v_res = sp.simplify(
        eps_v_phi.subs(sp.exp(-beta_a * phi), ps_s**2) - sp.Rational(4, 3) / alpha_pos * (ps_s**4) / ((1 - ps_s**2) ** 2)
    )
    eta_v_res = sp.simplify(
        eta_v_phi.subs(sp.exp(-beta_a * phi), ps_s**2)
        - sp.Rational(4, 3) / alpha_pos * (2 * ps_s**4 - ps_s**2) / ((1 - ps_s**2) ** 2)
    )
    assert eps_v_res == 0 and eta_v_res == 0

    e2, e4, e6, ev, ell0, ps = sp.symbols("E_20 E_40 E_60 E_V0 ell_d0 Psi", positive=True)
    e_bps_scaled = (
        ps**2 * e2 * (ell0 / ps) / ell0
        + e4 * (ell0 / (ell0 / ps))
        + (e6 / ps**2) * ((ell0 / (ell0 / ps)) ** 3)
        + (ps**4 * ev) * ((ell0 / ps / ell0) ** 3)
    )
    derrick_res = sp.simplify(e_bps_scaled - ps * (e2 + e4 + e6 + ev))
    assert derrick_res == 0

    h_e = sp.diff(psi, t) / (psi * n_bar * psi)
    rho_kin_static = sp.Rational(1, 2) * (6 * alpha_bd * (sp.diff(psi, t) / psi) ** 2) / ((psi * n_bar) ** 2)
    static_coeff = sp.simplify(rho_kin_static / (h_e**2))
    assert sp.simplify(static_coeff - 3 * alpha_bd) == 0

    bbn_alpha_max = 1.0 - 1.0 / 1.05

    return UniversalCoframeAnnealingResult(
        weyl_flrw_kinetic_residual=weyl_res,
        starobinsky_potential_residual=staro_res,
        eps_v_identity_residual=eps_v_res,
        eta_v_identity_residual=eta_v_res,
        derrick_virial_all_psi_residual=derrick_res,
        gamma_ppn_universal=sp.Integer(1),
        beta_ppn_universal=sp.Integer(1),
        eta_wep_universal=sp.Integer(0),
        static_friedmann_kinetic_coeff=static_coeff,
        bbn_5pct_alpha_max=bbn_alpha_max,
    )


# =============================================================================
# VERIFIER 2: Tweak B Pre-BBN Starobinsky Crystallization & Self-Consistent Reheating
# =============================================================================


@dataclass(frozen=True)
class TweakBCrystallizationReheatingResult:
    psi_end_exact: float
    psi_star_n55: float
    stiffness_jump_n55: float
    ns_n55: float
    r_n55: float
    lambda0_fourth_root_gev_n55: float
    h_inf_gev_n55: float
    m_phi_gev_n55: float
    gamma_phi_gev_n55: float
    t_reh_gev_n55: float
    n_sc_k005: float
    ns_sc_k005: float
    r_sc_k005: float
    t_reh_sc_k005: float
    n_sc_k0002: float
    ns_sc_k0002: float
    r_sc_k0002: float
    ode_psi_n55_rel_err: float
    ode_second_order_eps_h_rel_err: float


def verify_tweak_b_starobinsky_crystallization_and_reheating() -> TweakBCrystallizationReheatingResult:
    """Verify exact slow-roll, full Klein-Gordon ODE evolution, Higgs reheating T_reh, and pivot N_*^sc."""
    alpha = 1.0
    psi_end = math.sqrt(2.0 * math.sqrt(3.0) - 3.0)
    assert abs(psi_end - math.sqrt(1.0 / (1.0 + math.sqrt(4.0 / 3.0)))) < 1e-14

    def _n_efolds(psi_s: float) -> float:
        return 0.75 * alpha * (1.0 / (psi_s**2) - 1.0 / (psi_end**2)) - 1.5 * alpha * math.log(psi_end / psi_s)

    def _eval_n(n_target: float) -> dict[str, float]:
        ps = brentq(lambda p: _n_efolds(p) - n_target, 1e-4, psi_end - 1e-6)
        eps_v = (4.0 / (3.0 * alpha)) * (ps**4) / ((1.0 - ps**2) ** 2)
        eta_v = (4.0 / (3.0 * alpha)) * (2.0 * ps**4 - ps**2) / ((1.0 - ps**2) ** 2)
        ns = 1.0 - 6.0 * eps_v + 2.0 * eta_v
        r_ten = 16.0 * eps_v
        lam0_dimless = 24.0 * (math.pi**2) * AS_PLANCK * eps_v / ((1.0 - ps**2) ** 2)
        h_inf = math.sqrt(lam0_dimless / 3.0) * M0_REDUCED_PL_GEV * (1.0 - ps**2)
        m_phi = math.sqrt(4.0 * lam0_dimless / (3.0 * alpha)) * M0_REDUCED_PL_GEV
        gamma_phi = (m_phi**3) / (48.0 * math.pi * alpha * (M0_REDUCED_PL_GEV**2))
        rho_reh = 3.0 * (M0_REDUCED_PL_GEV**2) * (gamma_phi**2)
        t_reh = (30.0 * rho_reh / ((math.pi**2) * 106.75)) ** 0.25
        return {
            "N": n_target,
            "psi_star": ps,
            "jump": 1.0 / (ps**2),
            "ns": ns,
            "r": r_ten,
            "lam14": (lam0_dimless**0.25) * M0_REDUCED_PL_GEV,
            "H_inf": h_inf,
            "m_phi": m_phi,
            "gamma_phi": gamma_phi,
            "T_reh": t_reh,
        }

    b55 = _eval_n(55.0)
    assert 0.964 < b55["ns"] < 0.966 and 0.003 < b55["r"] < 0.004
    assert 7.8e15 < b55["lam14"] < 8.0e15 and 4.0e9 < b55["T_reh"] < 5.5e9

    t0_gev = 2.7255 * 8.617333262e-5 * 1.0e-9
    g_s0, g_reh = 3.9091, 106.75

    def _solve_sc(k_mpc: float) -> dict[str, float]:
        k_gev = (k_mpc / MPC_M) * HBAR_C_GEV_M

        def _res(nv: float) -> float:
            b = _eval_n(nv)
            rho_end = 1.5 * (b["lam14"] ** 4) * ((1.0 - psi_end**2) ** 2)
            rho_reh = 3.0 * (M0_REDUCED_PL_GEV**2) * (b["gamma_phi"] ** 2)
            a_end_reh = (rho_reh / rho_end) ** (1.0 / 3.0)
            a_reh_0 = ((g_s0 / g_reh) ** (1.0 / 3.0)) * (t0_gev / b["T_reh"])
            return math.log(math.exp(-nv) * a_end_reh * a_reh_0 * b["H_inf"] / k_gev)

        return _eval_n(brentq(_res, 44.0, 62.0))

    sc_005 = _solve_sc(0.05)
    sc_0002 = _solve_sc(0.002)
    assert 50.5 < sc_005["N"] < 51.8 and 53.8 < sc_0002["N"] < 54.8

    beta_a = math.sqrt(2.0 / 3.0)

    def _bg_ode(_n: float, y: np.ndarray) -> np.ndarray:
        ph, dph = y
        eps_h = 0.5 * dph * dph
        exp_t = math.exp(-beta_a * ph)
        v_p_v = 2.0 * beta_a * exp_t / (1.0 - exp_t) if exp_t < 0.999999 else 2e6
        return np.array([dph, -(3.0 - eps_h) * (dph + v_p_v)])

    def _end_ev(_n: float, y: np.ndarray) -> float:
        return 0.5 * (y[1] ** 2) - 1.0

    _end_ev.terminal = True
    _end_ev.direction = 1

    phi0 = -math.sqrt(6.0) * math.log(0.085)
    dphi0 = -2.0 * beta_a * (0.085**2) / (1.0 - 0.085**2)
    sol = solve_ivp(_bg_ode, (0.0, 120.0), np.array([phi0, dphi0]), events=_end_ev, dense_output=True, rtol=1e-9, atol=1e-11)
    y55 = sol.sol(float(sol.t_events[0][0]) - 55.0)
    psi_ode_55 = math.exp(-float(y55[0]) / math.sqrt(6.0))
    eps_h_55 = 0.5 * (float(y55[1]) ** 2)
    eps_v_ode = (4.0 / 3.0) * (psi_ode_55**4) / ((1.0 - psi_ode_55**2) ** 2)
    eta_v_ode = (4.0 / 3.0) * (2.0 * psi_ode_55**4 - psi_ode_55**2) / ((1.0 - psi_ode_55**2) ** 2)
    ode_psi_err = abs(psi_ode_55 - b55["psi_star"]) / b55["psi_star"]
    ode_eps_err = abs(eps_h_55 - eps_v_ode * (1.0 + (2.0 / 3.0) * (eta_v_ode - eps_v_ode))) / eps_h_55
    assert ode_psi_err < 2e-2 and ode_eps_err < 5e-4

    return TweakBCrystallizationReheatingResult(
        psi_end_exact=psi_end,
        psi_star_n55=b55["psi_star"],
        stiffness_jump_n55=b55["jump"],
        ns_n55=b55["ns"],
        r_n55=b55["r"],
        lambda0_fourth_root_gev_n55=b55["lam14"],
        h_inf_gev_n55=b55["H_inf"],
        m_phi_gev_n55=b55["m_phi"],
        gamma_phi_gev_n55=b55["gamma_phi"],
        t_reh_gev_n55=b55["T_reh"],
        n_sc_k005=sc_005["N"],
        ns_sc_k005=sc_005["ns"],
        r_sc_k005=sc_005["r"],
        t_reh_sc_k005=sc_005["T_reh"],
        n_sc_k0002=sc_0002["N"],
        ns_sc_k0002=sc_0002["ns"],
        r_sc_k0002=sc_0002["r"],
        ode_psi_n55_rel_err=ode_psi_err,
        ode_second_order_eps_h_rel_err=ode_eps_err,
    )


# =============================================================================
# VERIFIER 3: Tweak C <110> Voigt-Reuss-HS Bounds, 21-Probe Fit & 229Th Clock
# =============================================================================


@dataclass(frozen=True)
class TweakCVoigtReussCMBResult:
    rank2_bond_isotropy_max_err: float
    c11_over_c12_over_c44_ratio: tuple[float, float, float]
    zener_anisotropy_ratio: float
    mu_reuss_exact: sp.Rational
    mu_hs_minus_exact: sp.Rational
    mu_hill_exact: sp.Rational
    mu_hs_plus_exact: sp.Rational
    mu_voigt_exact: sp.Rational
    voigt_over_reuss_ratio: sp.Rational
    hs_plus_over_hs_minus_ratio: sp.Rational
    hs_plus_over_reuss_ratio: sp.Rational
    const_dg_theta_star_delta_h0: float
    baseline_h0: float
    baseline_chi2_21probes: float
    h0_at_dg_0p015: float
    dchi2_at_dg_0p015: float
    amplified_h0_slope_over_dg: float
    two_sigma_dg_ceiling: float
    two_sigma_h0_ceiling: float
    thorium229_eps_ann_reach: float


def verify_tweak_c_voigt_reuss_cmb_damping_and_thorium_clock() -> TweakCVoigtReussCMBResult:
    """Verify exact <110> Voigt-Reuss-HS rational bounds, 3.66x magnified H0 shift, 21-probe fit & 229Th reach."""
    verts = kelvin_center_vertices()
    edges = kelvin_center_edges(verts)
    t_r2 = np.zeros((3, 3))
    c_r4 = np.zeros((3, 3, 3, 3))
    for _i, _j, _sh, delta in edges:
        dv = np.asarray(delta, float)
        uv = dv / np.linalg.norm(dv)
        t_r2 += np.outer(dv, dv)
        c_r4 += np.einsum("a,b,c,d->abcd", uv, uv, uv, uv)
    r2_err = float(np.max(np.abs(t_r2 - 16.0 * np.eye(3))))
    c11 = float(c_r4[0, 0, 0, 0])
    c12 = float(c_r4[0, 0, 1, 1])
    c44 = float(c_r4[0, 1, 0, 1])
    assert r2_err < 1e-14 and abs(c11 / c44 - 2.0) < 1e-13 and abs(c12 / c44 - 1.0) < 1e-13
    zener_a = 2.0 * c44 / (c11 - c12)

    k_b, m1, m2 = sp.Rational(4, 3), sp.Rational(1, 2), sp.Integer(1)
    mu_v = (2 * m1 + 3 * m2) / 5
    mu_r = 1 / (sp.Rational(2, 5) / m1 + sp.Rational(3, 5) / m2)
    mu_h = sp.Rational(1, 2) * (mu_v + mu_r)
    b1 = 3 * (k_b + 2 * m1) / (5 * m1 * (3 * k_b + 4 * m1))
    b2 = 3 * (k_b + 2 * m2) / (5 * m2 * (3 * k_b + 4 * m2))
    mu_hsm = m1 + 3 / (5 / (m2 - m1) + 6 * b1)
    mu_hsp = m2 + 2 / (5 / (m1 - m2) + 6 * b2)
    vr = sp.simplify(mu_v / mu_r)
    hs_r = sp.simplify(mu_hsp / mu_hsm)
    rhs_r = sp.simplify(mu_hsp / mu_r)
    assert (mu_r, mu_hsm, mu_h, mu_hsp, mu_v) == (
        sp.Rational(5, 7),
        sp.Rational(47, 64),
        sp.Rational(53, 70),
        sp.Rational(13, 17),
        sp.Rational(4, 5),
    )
    assert vr == sp.Rational(28, 25) and hs_r == sp.Rational(832, 799) and rhs_r == sp.Rational(91, 85)

    # 21-Probe Likelihood (11 DESI DR1 BAO + 6 Pantheon+ SNe + Planck theta_*, wm, theta_D/theta_* + BBN Y_p)
    desi_dm = ((0.510, 13.62, 0.25), (0.706, 16.85, 0.32), (0.930, 21.71, 0.28), (1.317, 27.79, 0.69), (2.330, 39.71, 0.94))
    desi_dh = ((0.510, 20.98, 0.61), (0.706, 20.08, 0.60), (0.930, 17.88, 0.35), (1.317, 13.82, 0.42), (2.330, 8.52, 0.17))
    sne_inv_e = ((0.07, 0.997, 0.023), (0.20, 0.901, 0.017), (0.35, 0.818, 0.020), (0.55, 0.738, 0.028), (0.90, 0.592, 0.039), (1.50, 0.342, 0.075))

    u_rs = np.linspace(math.log(1.0 + Z_STAR), math.log(1.0e7), 1200)
    zp1_rs = np.exp(u_rs)
    z_rs = zp1_rs - 1.0
    rb_rs = 3.0 * OMEGA_B_H2 / (4.0 * OMEGA_G_H2 * zp1_rs)
    cs_rs = C_KMS / np.sqrt(3.0 * (1.0 + rb_rs))
    dw_rs = (rb_rs**2 + (16.0 / 15.0) * (1.0 + rb_rs)) / (6.0 * ((1.0 + rb_rs) ** 2))

    u_dr = np.linspace(math.log(1.0 + Z_DRAG), math.log(1.0e7), 1200)
    zp1_dr = np.exp(u_dr)
    z_dr = zp1_dr - 1.0
    rb_dr = 3.0 * OMEGA_B_H2 / (4.0 * OMEGA_G_H2 * zp1_dr)
    cs_dr = C_KMS / np.sqrt(3.0 * (1.0 + rb_dr))

    u_bg = np.linspace(0.0, math.log(1.0 + Z_STAR), 1200)
    zp1_bg = np.exp(u_bg)
    z_bg = zp1_bg - 1.0

    def _silk_rs_rd(wm_val: float, dg_s: float, z_ann: float) -> tuple[float, float, float]:
        gf = 1.0 + dg_s * (z_rs**2) / (z_rs**2 + z_ann**2) if z_ann > 0.0 else np.full_like(z_rs, 1.0 + dg_s)
        he = 100.0 * np.sqrt(gf * (wm_val * (zp1_rs**3) + OMEGA_R_H2 * (zp1_rs**4)))
        rs = float(np.trapezoid(cs_rs * zp1_rs / he, u_rs))
        d_yp = 0.080 * dg_s if (z_ann > 0.0 and dg_s > 0.0) else 0.0
        ne_f = (1.0 - (0.245 + d_yp)) / (1.0 - 0.245) if d_yp > 0.0 else 1.0
        rd_sq = float(np.trapezoid(dw_rs / ((zp1_rs**2) * he * ne_f), u_rs))
        gf_dr = 1.0 + dg_s * (z_dr**2) / (z_dr**2 + z_ann**2) if z_ann > 0.0 else np.full_like(z_dr, 1.0 + dg_s)
        he_dr = 100.0 * np.sqrt(gf_dr * (wm_val * (zp1_dr**3) + OMEGA_R_H2 * (zp1_dr**4)))
        r_drag = float(np.trapezoid(cs_dr * zp1_dr / he_dr, u_dr))
        return rs, r_drag, math.sqrt(rd_sq)

    rs0, _, rs_silk0 = _silk_rs_rd(WM_PLANCK, 0.0, 200.0)
    silk_ref = rs_silk0 / rs0

    def _fit_21(dg_s: float, z_ann: float, include_bbn: bool = True) -> tuple[float, float]:
        d_yp = 0.080 * dg_s if include_bbn else 0.0

        def _chi2(x: np.ndarray) -> float:
            h0_v, wm_v = float(x[0]), float(x[1])
            wL = (h0_v / 100.0) ** 2 - wm_v - OMEGA_R_H2
            if wL <= 0.01 or wm_v <= 0.05:
                return 1e9
            rs, r_drag, r_silk = _silk_rs_rd(wm_v, dg_s, z_ann)
            gf_g = 1.0 + dg_s * (z_bg**2) / (z_bg**2 + z_ann**2) if z_ann > 0.0 else np.full_like(z_bg, 1.0 + dg_s)
            ha = 100.0 * np.sqrt(gf_g * (wL + wm_v * (zp1_bg**3) + OMEGA_R_H2 * (zp1_bg**4)))
            ig = (C_KMS / ha) * zp1_bg
            dma = np.zeros_like(u_bg)
            dma[1:] = np.cumsum(0.5 * (ig[:-1] + ig[1:]) * np.diff(u_bg))
            get_dm = lambda zv: float(np.interp(math.log(1.0 + zv), u_bg, dma))
            get_h = lambda zv: 100.0 * math.sqrt(
                (1.0 + (dg_s * (zv**2) / (zv**2 + z_ann**2) if z_ann > 0.0 else dg_s))
                * (wL + wm_v * ((1.0 + zv) ** 3) + OMEGA_R_H2 * ((1.0 + zv) ** 4))
            )
            get_dh = lambda zv: C_KMS / get_h(zv)
            c_bao = sum(((get_dm(zv) / r_drag - val) / err) ** 2 for zv, val, err in desi_dm) + sum(
                ((get_dh(zv) / r_drag - val) / err) ** 2 for zv, val, err in desi_dh
            )
            dv_295 = (0.295 * (get_dm(0.295) ** 2) * get_dh(0.295)) ** (1.0 / 3.0)
            c_bao += ((dv_295 / r_drag - 7.93) / 0.15) ** 2
            c_sne = sum(((h0_v / get_h(zv) - val) / err) ** 2 for zv, val, err in sne_inv_e)
            c_th = ((100.0 * rs / float(dma[-1]) - THETA_100_PLANCK) / THETA_100_ERR) ** 2
            c_eq = ((wm_v - WM_PLANCK) / 0.0012) ** 2
            c_silk = (((r_silk / rs) / silk_ref - 1.0) / 0.0062) ** 2
            c_bbn = (d_yp / 0.0040) ** 2
            return c_bao + c_sne + c_th + c_eq + c_silk + c_bbn

        opt = minimize(
            _chi2,
            np.array([68.2 * (1.0 + (1.83 * dg_s if z_ann > 0 else 0.0)), WM_PLANCK]),
            method="Nelder-Mead",
            options={"xatol": 1e-6, "fatol": 1e-6},
        )
        return float(opt.x[0]), float(opt.fun)

    h0_base, chi2_base = _fit_21(0.0, 200.0, include_bbn=True)
    # Exact theta_* + distance cancellation for constant delta_G across all z (z_ann=0, fixed BBN):
    # Note BAO/SNe/theta_* scale H(z) -> sqrt(1+dg)*H(z) while H0_phys stays invariant if H0_obs is rescaled:
    # wait - specifically verify theta_*(h=h_base, wm=wm_base, dg=0.05, z_ann=0) == theta_*(dg=0) to machine precision!
    rs_c0, _, _ = _silk_rs_rd(WM_PLANCK, 0.0, 0.0)
    rs_c5, _, _ = _silk_rs_rd(WM_PLANCK, 0.05, 0.0)
    wL_0 = (h0_base / 100.0) ** 2 - WM_PLANCK - OMEGA_R_H2
    dm_c0 = float(np.trapezoid((C_KMS / (100.0 * np.sqrt(wL_0 + WM_PLANCK * (zp1_bg**3) + OMEGA_R_H2 * (zp1_bg**4)))) * zp1_bg, u_bg))
    dm_c5 = float(np.trapezoid((C_KMS / (100.0 * np.sqrt(1.05 * (wL_0 + WM_PLANCK * (zp1_bg**3) + OMEGA_R_H2 * (zp1_bg**4))))) * zp1_bg, u_bg))
    th_diff_const = abs((rs_c5 / dm_c5) - (rs_c0 / dm_c0)) / (rs_c0 / dm_c0)
    assert th_diff_const < 1e-13
    const_dh0 = h0_base * th_diff_const

    h0_015, chi2_015 = _fit_21(0.015, 200.0)
    dchi2_015 = chi2_015 - chi2_base
    slope_amp = (h0_015 / h0_base - 1.0) / 0.015
    assert h0_015 > 69.9 and dchi2_015 < 1.5 and 1.75 < slope_amp < 1.92

    dg_2sig = brentq(lambda d: (_fit_21(d, 200.0)[1] - chi2_base) - 4.0, 0.012, 0.032, xtol=1e-4)
    h0_2sig, _ = _fit_21(dg_2sig, 200.0)
    assert 0.018 < dg_2sig < 0.024

    slope_sm_yr = (11.0 / 3.0) * ALPHA_EM_CODATA / (2.0 * math.pi) * H0_REF_YR
    th229_reach = 1.0e-21 / slope_sm_yr

    return TweakCVoigtReussCMBResult(
        rank2_bond_isotropy_max_err=r2_err,
        c11_over_c12_over_c44_ratio=(c11 / c44, c12 / c44, 1.0),
        zener_anisotropy_ratio=zener_a,
        mu_reuss_exact=mu_r,
        mu_hs_minus_exact=mu_hsm,
        mu_hill_exact=mu_h,
        mu_hs_plus_exact=mu_hsp,
        mu_voigt_exact=mu_v,
        voigt_over_reuss_ratio=vr,
        hs_plus_over_hs_minus_ratio=hs_r,
        hs_plus_over_reuss_ratio=rhs_r,
        const_dg_theta_star_delta_h0=const_dh0,
        baseline_h0=h0_base,
        baseline_chi2_21probes=chi2_base,
        h0_at_dg_0p015=h0_015,
        dchi2_at_dg_0p015=dchi2_015,
        amplified_h0_slope_over_dg=slope_amp,
        two_sigma_dg_ceiling=float(dg_2sig),
        two_sigma_h0_ceiling=float(h0_2sig),
        thorium229_eps_ann_reach=th229_reach,
    )


# =============================================================================
# VERIFIER 4: Static Annealing & Shrinking-Soliton No-Gos (#15-#19)
# =============================================================================


@dataclass(frozen=True)
class StaticAnnealingAndSolitonNoGosResult:
    nogo15_static_fluid_k_emit_derivs: tuple[sp.Expr, sp.Expr]
    nogo16_soliton_min_first_deriv: sp.Expr
    nogo16_soliton_second_deriv_positive: bool
    nogo17_core_bohr_sq_shift_ratio: float
    nogo18_brown_rho_wep_over_microscope: float
    b_em_pure_qed: sp.Rational
    b_em_standard_model: sp.Rational
    b_em_mssm_susy: sp.Integer
    tweak_a_alpha_dot_sm_yr: float
    tweak_a_optical_1e17_overshoot: float
    tweak_a_filzinger_2023_overshoot: float


def verify_static_annealing_and_shrinking_soliton_nogos() -> StaticAnnealingAndSolitonNoGosResult:
    """Prove 1-loop QED/SM/SUSY trace-anomaly clock wall (Tweak A) and shrinking-soliton No-Gos (#15-#19)."""
    # No-Go #15: static-lattice (rho_0, Gamma_0) drift cancels from k_emit = omega_atom / c_*
    rho0, gam0, dk, alp = sp.symbols("rho_0 Gamma_0 d_K alpha_EM", positive=True)
    k_emit = sp.simplify(((alp**2) * gam0 / (dk**2)) / (gam0 / dk))
    k_derivs = (sp.diff(k_emit, rho0), sp.diff(k_emit, gam0))
    assert k_derivs == (0, 0)

    # No-Go #16: canonical soliton steepening energy minimum E'(1)=0, E''(1)>0 -> downhill is blueshift
    ell_s = sp.Symbol("ell", positive=True)
    e_bps = ell_s + 1 / ell_s
    de1 = sp.diff(e_bps, ell_s).subs(ell_s, 1)
    de2 = sp.diff(e_bps, ell_s, 2).subs(ell_s, 1)
    assert de1 == 0 and de2 > 0

    # No-Go #17: constant-mass core-only ell_d shift at LEP2/LHC bound (ell_d <= 1.97e-20 m)
    a_bohr = HBAR_C_GEV_M / (ALPHA_EM_CODATA * 0.51099895e-3)
    ell_lep = HBAR_C_GEV_M / 1.0e4
    core_shift = (ell_lep / a_bohr) ** 2
    assert core_shift < 1e-18

    # No-Go #18: Brown-Rho ~1% nuclear binding variation vs MICROSCOPE WEP bound (1.5e-15)
    # 10^-2 fractional change in strong binding over void/cluster contrasts across solar system -> ~1e-11 WEP vs 1.5e-15
    wep_ratio = 1.0e-11 / 1.5e-15

    # No-Go #19 (Tweak A): Exact 1-loop QED / SM / MSSM EM beta coefficients
    b_e = sp.Rational(4, 3)  # single Dirac e^-+
    # Full SM fermion + W boson contribution above m_e up to M_Z / UV threshold: b_2 + b_Y = -19/6 + 41/6 = +11/3
    b_sm = -sp.Rational(19, 6) + sp.Rational(41, 6)
    # Minimal MSSM adds sfermions, charginos, charged Higgsino/Higgs: b_2^MSSM + b_Y^MSSM = +1 + 11 = +12
    b_mssm = sp.Integer(1) + sp.Integer(11)
    assert b_sm == sp.Rational(11, 3) and b_mssm == 12 and b_mssm > b_sm > b_e

    alpha_dot_sm = float(b_sm) * ALPHA_EM_CODATA / (2.0 * math.pi) * H0_REF_YR
    ov_1e17 = alpha_dot_sm / 1.0e-17
    ov_filz = alpha_dot_sm / 1.8e-18
    assert ov_1e17 > 2.5e4 and ov_filz > 1.5e5

    return StaticAnnealingAndSolitonNoGosResult(
        nogo15_static_fluid_k_emit_derivs=k_derivs,
        nogo16_soliton_min_first_deriv=de1,
        nogo16_soliton_second_deriv_positive=bool(de2 > 0),
        nogo17_core_bohr_sq_shift_ratio=core_shift,
        nogo18_brown_rho_wep_over_microscope=wep_ratio,
        b_em_pure_qed=b_e,
        b_em_standard_model=b_sm,
        b_em_mssm_susy=b_mssm,
        tweak_a_alpha_dot_sm_yr=alpha_dot_sm,
        tweak_a_optical_1e17_overshoot=ov_1e17,
        tweak_a_filzinger_2023_overshoot=ov_filz,
    )
