"""Pillar 52: Thermodynamic and Vortoid-Count Cosmology in VPFT.

Establishes:
  1. Static-box Weyl closure (Proposition B), Master N(t) & dtilde_K(eta)
     growth/shrinkage equations, Universal Growth Exponent Law, Reynolds
     2D seam-accretion continuity, and Planck 2018 static-box observables.
  2. Partition-function cumulant H-theorem (dp_eff/dtau = 2 Var_Omega(p)),
     exact non-interacting & covariant Option 3A-ii cosmic jerk identities,
     and Gibbons-Hawking horizon entropy concavity (ddot{S}_H = 9 H^2 S_H Omega_m q).
  3. Microscopic VPFT horizon bridges: K_port / E_eddy = (1/pi)(d_K/l_Pl)^2
     yielding sqrt(2) k_B (~2.040 bits/facet), scale-free Clausius horizon
     power 3(1-p_eff)L_Pl, and l_Pl-independent Vortoid Padmanabhan law.
  4. Kraichnan H_tot = 0 equilibrium vs. 10^60x bulk-vs.-horizon crystalline
     protection, Bekenstein-Bousso reheating grain bound cleared by Tweak B's
     crystallon Compton scale m_phi^-1, and Option 3A-ii GSL irreversibility.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import sympy as sp

from pft5.plenum_annealing_and_redshift_nogos import (
    verify_tweak_b_starobinsky_crystallization_and_reheating,
)

HBAR_SI = 1.054571817e-34
C_LIGHT_SI = 2.99792458e8
G_NEWT_SI = 6.67430e-11
K_B_SI = 1.380649e-23
EV_TO_J = 1.602176634e-19
MPC_TO_M = 3.085677581e22
SEC_PER_GYR = 1.0e9 * 365.25 * 86400.0
HBAR_C_GEV_M = 0.1973269804e-15
M0_REDUCED_PL_GEV = 2.43536e18

L_PL_SI = math.sqrt(HBAR_SI * G_NEWT_SI / C_LIGHT_SI**3)
L_PLANCK_POWER = (C_LIGHT_SI**5) / G_NEWT_SI
RHO_PL_ENERGY = (C_LIGHT_SI**7) / (HBAR_SI * G_NEWT_SI**2)

D_K_PLANCK_M = L_PL_SI
D_K_SUSY_M = 4.09e-30
D_K_LHAASO_M = 4.99e-28

H0_P18_KMS_MPC = 67.4
H0_P18_SI = H0_P18_KMS_MPC * 1.0e3 / MPC_TO_M
R_H0_SI = C_LIGHT_SI / H0_P18_SI
OMEGA_M0 = 0.315
OMEGA_R0 = 9.2e-5
OMEGA_L0 = 1.0 - OMEGA_M0 - OMEGA_R0


@dataclass(frozen=True)
class StaticBoxVortoidCountResult:
    weyl_c_star_residual: sp.Expr
    weyl_hbar_residual: sp.Expr
    weyl_lpl_dk_ratio_residual: sp.Expr
    weyl_1loop_alpha_drift_residual: sp.Expr
    hubble_n_rate_residual: sp.Expr
    q_growth_exponent_residual: sp.Expr
    weighted_p_eff_residual: sp.Expr
    dtk_eta_vs_n_residual: sp.Expr
    reynolds_seam_continuity_residual: sp.Expr
    planck18_age_gyr: float
    planck18_z_acc: float
    planck18_p_eff0: float
    planck18_q0: float
    planck18_particle_horizon_glyr: float
    planck18_event_horizon_glyr: float
    planck18_n_obs0: float


def verify_static_box_weyl_and_vortoid_count_master_law() -> StaticBoxVortoidCountResult:
    """Verify Proposition B Weyl invariants, Master N(t) & dtilde_K(eta) laws, Reynolds seams & Planck 2018 observables."""
    omega, d0, g0, r0 = sp.symbols("Omega d_K0 Gamma_0 rho_0", positive=True)
    eta_c, eta_hb, eta_k = sp.symbols("eta_c eta_hbar eta_K", positive=True)
    alpha_uv, b_sm, m_e0 = sp.symbols("alpha_UV b_SM m_e0", positive=True)

    dk = d0 / omega
    gam = g0 / omega
    rho_w = r0 * omega**4
    c_star = eta_c * gam / dk
    hbar_w = eta_hb * rho_w * dk**3 * gam
    k_port = eta_k * rho_w * c_star**2 * dk**3
    g_eff = c_star**4 * dk / (sp.pi * k_port)
    l_pl = sp.sqrt(hbar_w * g_eff / c_star**3)

    c_res = sp.simplify(c_star - eta_c * g0 / d0)
    hb_res = sp.simplify(hbar_w - eta_hb * r0 * d0**3 * g0)
    lpl_dk_res = sp.simplify((l_pl / dk) ** 2 - eta_hb / (sp.pi * eta_c * eta_k))

    m_e = omega * m_e0
    lambda_lat = sp.pi * hbar_w * c_star / dk
    alpha_em_inv = 1 / alpha_uv + (b_sm / (2 * sp.pi)) * sp.log(lambda_lat / (m_e * c_star**2))
    alpha_res = sp.simplify(sp.diff(alpha_em_inv, omega))

    t_sym = sp.Symbol("t", real=True)
    n_t = sp.Function("N", positive=True)(t_sym)
    eta_sym = sp.Symbol("eta", real=True)
    om_eta = sp.Function("Omega", positive=True)(eta_sym)

    a_t = n_t ** sp.Rational(1, 3)
    h_t = sp.simplify(sp.diff(a_t, t_sym) / a_t)
    h_n_res = sp.simplify(h_t - sp.diff(n_t, t_sym) / (3 * n_t))
    q_t = sp.simplify(-a_t * sp.diff(a_t, t_sym, 2) / sp.diff(a_t, t_sym) ** 2)
    p_eff_t = sp.simplify(n_t * sp.diff(n_t, t_sym, 2) / sp.diff(n_t, t_sym) ** 2)
    q_res = sp.simplify(q_t - (2 - 3 * p_eff_t))

    n_s, om_kr, om_r, om_m, om_l = sp.symbols("N Omega_KR0 Omega_r0 Omega_m0 Omega_L0", positive=True)
    f_s = om_kr + om_r * n_s ** sp.Rational(2, 3) + om_m * n_s + om_l * n_s**2
    p_n = sp.simplify(n_s * sp.diff(f_s, n_s) / (2 * f_s))
    p_weighted = sp.simplify(
        (0 * om_kr + sp.Rational(1, 3) * om_r * n_s ** sp.Rational(2, 3) + sp.Rational(1, 2) * om_m * n_s + om_l * n_s**2)
        / f_s
    )
    wp_res = sp.simplify(p_n - p_weighted)

    lhs_dtk = (-d0 * sp.diff(om_eta, eta_sym) / om_eta**2) ** 2
    dn_dt_expr = 3 * om_eta * sp.diff(om_eta, eta_sym)
    rhs_dtk = d0**2 * dn_dt_expr**2 / (9 * om_eta**6)
    dtk_res = sp.simplify(lhs_dtk - rhs_dtk)

    gam_g, sig_g = sp.symbols("gamma_g sigma_g", positive=True)
    v_cell = sp.Rational(16, 3) * d0**3
    xi_g = (v_cell * n_t / gam_g) ** sp.Rational(1, 3)
    a_g = sig_g * xi_g**2
    h_n = sp.diff(n_t, t_sym) / (3 * n_t)
    gamma_wall = (3 * gam_g / (sig_g * v_cell)) * h_n * xi_g
    reynolds_res = sp.simplify(sp.diff(n_t, t_sym) - gamma_wall * a_g)

    assert c_res == 0 and hb_res == 0 and lpl_dk_res == 0 and alpha_res == 0
    assert h_n_res == 0 and q_res == 0 and wp_res == 0 and dtk_res == 0 and reynolds_res == 0

    u_grid = np.linspace(0.0, math.log(1.0 + 1.0e6), 40000)
    zp1_u = np.exp(u_grid)
    h_dim_u = np.sqrt(OMEGA_L0 + OMEGA_M0 * zp1_u**3 + OMEGA_R0 * zp1_u**4)
    t0_gyr = (1.0 / (H0_P18_SI * SEC_PER_GYR)) * float(np.trapezoid(1.0 / h_dim_u, u_grid))
    z_acc = (2.0 * OMEGA_L0 / OMEGA_M0) ** (1.0 / 3.0) - 1.0
    p_eff_0 = ((1.0 / 3.0) * OMEGA_R0 + 0.5 * OMEGA_M0 + OMEGA_L0) / (OMEGA_R0 + OMEGA_M0 + OMEGA_L0)
    q_0 = 2.0 - 3.0 * p_eff_0

    eta0_m = (C_LIGHT_SI / H0_P18_SI) * float(np.trapezoid(zp1_u / h_dim_u, u_grid))
    u_neg = np.linspace(-30.0, 0.0, 20000)
    zp1_fut = np.exp(u_neg)
    h_dim_fut = np.sqrt(OMEGA_L0 + OMEGA_M0 * zp1_fut**3 + OMEGA_R0 * zp1_fut**4)
    eta_fut_m = (C_LIGHT_SI / H0_P18_SI) * float(np.trapezoid(zp1_fut / h_dim_fut, u_neg))
    m_to_glyr = 1.0 / (C_LIGHT_SI * SEC_PER_GYR)
    r_part_glyr = eta0_m * m_to_glyr
    r_evt_glyr = eta_fut_m * m_to_glyr
    n_obs_0 = (math.pi / 4.0) * (eta0_m / L_PL_SI) ** 3

    return StaticBoxVortoidCountResult(
        weyl_c_star_residual=c_res,
        weyl_hbar_residual=hb_res,
        weyl_lpl_dk_ratio_residual=lpl_dk_res,
        weyl_1loop_alpha_drift_residual=alpha_res,
        hubble_n_rate_residual=h_n_res,
        q_growth_exponent_residual=q_res,
        weighted_p_eff_residual=wp_res,
        dtk_eta_vs_n_residual=dtk_res,
        reynolds_seam_continuity_residual=reynolds_res,
        planck18_age_gyr=t0_gyr,
        planck18_z_acc=z_acc,
        planck18_p_eff0=p_eff_0,
        planck18_q0=q_0,
        planck18_particle_horizon_glyr=r_part_glyr,
        planck18_event_horizon_glyr=r_evt_glyr,
        planck18_n_obs0=n_obs_0,
    )


@dataclass(frozen=True)
class PartitionCumulantEntropyResult:
    cumulant_1_residual: sp.Expr
    cumulant_2_residual: sp.Expr
    dp_dtau_var_residual: sp.Expr
    cumulant_jerk_residual: sp.Expr
    lcdm_jerk_exact: sp.Expr
    wcdm_jerk_residual: sp.Expr
    option_3aii_jerk_residual: sp.Expr
    horizon_s_dot_residual: sp.Expr
    horizon_s_ddot_general_residual: sp.Expr
    horizon_s_ddot_ml_q_residual: sp.Expr
    s_h0_kb: float
    s_ds_kb: float
    j0_3aii_best: float


def verify_partition_cumulants_jerk_and_entropy_concavity() -> PartitionCumulantEntropyResult:
    """Verify partition-function cumulants, non-interacting & Option 3A-ii jerk, and ddot{S}_H concavity."""
    tau, h0_s, s_const = sp.symbols("tau H_0 S_c", positive=True)
    om_kr0, om_r0, om_m0, om_l0 = sp.symbols("Omega_KR0 Omega_r0 Omega_m0 Omega_L0", positive=True)
    om_i = (om_kr0, om_r0, om_m0, om_l0)
    p_vals = [sp.Integer(0), sp.Rational(1, 3), sp.Rational(1, 2), sp.Integer(1)]

    z_part = sum(om * sp.exp(2 * p * tau) for om, p in zip(om_i, p_vals))
    probs = [om * sp.exp(2 * p * tau) / z_part for om, p in zip(om_i, p_vals)]
    p_mean = sum(p * pr for p, pr in zip(p_vals, probs))
    var_p = sp.simplify(sum((p**2) * pr for p, pr in zip(p_vals, probs)) - p_mean**2)

    c1_res = sp.simplify(sp.Rational(1, 2) * sp.diff(sp.log(z_part), tau) - p_mean)
    c2_res = sp.simplify(sp.Rational(1, 2) * sp.diff(sp.log(z_part), tau, 2) - 2 * var_p)
    dp_res = sp.simplify(sp.diff(p_mean, tau) - 2 * var_p)

    q_expr = 2 - 3 * p_mean
    j_expr = sp.simplify(q_expr * (2 * q_expr + 1) + 18 * var_p)
    j_res = sp.simplify(j_expr - ((2 - 3 * p_mean) * (5 - 6 * p_mean) + 18 * var_p))

    x, eps_w = sp.symbols("x eps_w", real=True)
    p_ml = (1 + x) / 2
    var_ml = x * (1 - x) / 4
    j_lcdm = sp.simplify((2 - 3 * p_ml) * (5 - 6 * p_ml) + 18 * var_ml)

    p_l_eff = 1 - eps_w / 2
    p_w = (1 - x) * sp.Rational(1, 2) + x * p_l_eff
    var_w = x * (1 - x) * (p_l_eff - sp.Rational(1, 2)) ** 2
    j_w = sp.simplify((2 - 3 * p_w) * (5 - 6 * p_w) + 18 * var_w)
    jw_res = sp.simplify(j_w - (1 - sp.Rational(9, 2) * x * eps_w * (1 - eps_w)))

    # Covariant interacting Option 3A-ii jerk formula
    om_m, om_r, om_w, om_l, g_dim, gam_ev, h2_s = sp.symbols(
        "Omega_m Omega_r Omega_w Omega_L gamma_dim Gamma_ev h2_s", positive=True
    )
    x_a = sp.Symbol("x_a", real=True)
    rm_f, rr_f, rw_f, rl_f = [sp.Function(nm)(x_a) for nm in ("rm", "rr", "rw", "rl")]
    h2_expr = (rm_f + rr_f + rw_f + rl_f) / 3
    d_r_subs = {
        sp.diff(rm_f, x_a): -3 * rm_f,
        sp.diff(rr_f, x_a): -4 * rr_f,
        sp.diff(rl_f, x_a): -(gam_ev / sp.sqrt(h2_expr)) * rl_f,
        sp.diff(rw_f, x_a): -4 * rw_f + (gam_ev / sp.sqrt(h2_expr)) * rl_f,
    }
    h2_p = sp.simplify(sp.diff(h2_expr, x_a).subs(d_r_subs))
    h2_pp = sp.simplify(sp.diff(h2_p, x_a).subs(d_r_subs))
    j_from_h2 = sp.simplify(1 + sp.Rational(3, 2) * h2_p / h2_s + sp.Rational(1, 2) * h2_pp / h2_s)
    j_omega_clean = sp.simplify(
        j_from_h2.subs(gam_ev, g_dim * sp.sqrt(h2_s))
        .subs({rm_f: 3 * h2_s * om_m, rr_f: 3 * h2_s * om_r, rw_f: 3 * h2_s * om_w, rl_f: 3 * h2_s * om_l})
        .subs(om_m, 1 - om_r - om_w - om_l)
    )
    j_3aii_res = sp.simplify(j_omega_clean - (1 + 2 * (om_r + om_w) - 2 * g_dim * om_l))

    # Exact horizon entropy concavity
    h2_tau = h0_s**2 * sp.exp(-2 * tau) * z_part
    s_h_tau = s_const / h2_tau
    h_tau = h0_s * sp.exp(-tau) * sp.sqrt(z_part)
    s_dot = sp.simplify(3 * h_tau * sp.diff(s_h_tau, tau))
    s_dot_res = sp.simplify(s_dot - 6 * (1 - p_mean) * h_tau * s_h_tau)

    s_ddot = sp.simplify(3 * h_tau * sp.diff(s_dot, tau))
    s_ddot_res = sp.simplify(s_ddot - 18 * h2_tau * s_h_tau * ((1 - p_mean) ** 2 - 2 * var_p))

    s_ddot_ml = sp.simplify(s_ddot.subs({om_kr0: 0, om_r0: 0}))
    prob_m_ml = probs[2].subs({om_kr0: 0, om_r0: 0})
    prob_l_ml = probs[3].subs({om_kr0: 0, om_r0: 0})
    q_ml = sp.simplify(sp.Rational(1, 2) * (1 - 3 * prob_l_ml))
    s_ddot_ml_res = sp.simplify(s_ddot_ml - (9 * h2_tau * s_h_tau * prob_m_ml * q_ml).subs({om_kr0: 0, om_r0: 0}))

    assert c1_res == 0 and c2_res == 0 and dp_res == 0 and j_res == 0
    assert j_lcdm == 1 and jw_res == 0 and j_3aii_res == 0
    assert s_dot_res == 0 and s_ddot_res == 0 and s_ddot_ml_res == 0

    s_h0_kb = math.pi * (R_H0_SI / L_PL_SI) ** 2
    s_ds_kb = s_h0_kb / OMEGA_L0
    om_w0_3aii = 7.0e-4
    om_l0_3aii = 1.0 - OMEGA_M0 - OMEGA_R0 - om_w0_3aii
    j0_3aii = 1.0 + 2.0 * (OMEGA_R0 + om_w0_3aii) - 2.0 * 0.0103 * om_l0_3aii

    return PartitionCumulantEntropyResult(
        cumulant_1_residual=c1_res,
        cumulant_2_residual=c2_res,
        dp_dtau_var_residual=dp_res,
        cumulant_jerk_residual=j_res,
        lcdm_jerk_exact=j_lcdm,
        wcdm_jerk_residual=jw_res,
        option_3aii_jerk_residual=j_3aii_res,
        horizon_s_dot_residual=s_dot_res,
        horizon_s_ddot_general_residual=s_ddot_res,
        horizon_s_ddot_ml_q_residual=s_ddot_ml_res,
        s_h0_kb=s_h0_kb,
        s_ds_kb=s_ds_kb,
        j0_3aii_best=j0_3aii,
    )


@dataclass(frozen=True)
class MicroscopicHorizonHolographyResult:
    k_port_e_eddy_ratio_residual: sp.Expr
    facet_entropy_k_port_residual: sp.Expr
    smarr_horizon_energy_residual: sp.Expr
    smarr_k_port_linear_residual: sp.Expr
    clausius_scale_free_lpl_residual: sp.Expr
    clausius_k_port_power_residual: sp.Expr
    padmanabhan_bulk_sur_ratio_residual: sp.Expr
    padmanabhan_vortoid_count_residual: sp.Expr
    ds_facet_planck_kb: float
    bits_per_facet_planck: float
    today_n_bulk_over_n_sur: float
    today_clausius_over_lpl: float


def verify_microscopic_horizon_clausius_and_padmanabhan_equipartition() -> MicroscopicHorizonHolographyResult:
    """Verify bevel-stiffness facet bit law, Smarr/Clausius power, and l_Pl-independent Vortoid Padmanabhan law."""
    cs, hbar_e, dk, k_port, k_b, h_sym, p_eff = sp.symbols(
        "c_star hbar_eff d_K K_port k_B H p_eff", positive=True
    )

    g_from_k = cs**4 * dk / (sp.pi * k_port)
    l_pl = sp.sqrt(hbar_e * g_from_k / cs**3)
    e_eddy = hbar_e * cs / dk

    k_e_res = sp.simplify(k_port / e_eddy - (1 / sp.pi) * (dk / l_pl) ** 2)
    a_prim = 4 * sp.sqrt(2) * dk**2
    ds_aprim = a_prim / (4 * l_pl**2)
    facet_res = sp.simplify(ds_aprim - sp.pi * sp.sqrt(2) * (k_port / e_eddy))

    r_h = cs / h_sym
    v_h = sp.Rational(4, 3) * sp.pi * r_h**3
    a_h = 4 * sp.pi * r_h**2
    rho_tot = 3 * h_sym**2 * cs**2 / (8 * sp.pi * g_from_k)
    e_ms = sp.simplify(rho_tot * v_h)
    t_h = hbar_e * h_sym / (2 * sp.pi * k_b)
    s_h = k_b * a_h / (4 * l_pl**2)
    n_sur = a_h / l_pl**2

    smarr_res = sp.simplify(e_ms - t_h * s_h)
    smarr_k_res = sp.simplify(e_ms - (sp.pi / 2) * k_port * (r_h / dk))

    tau_eddy = dk / cs
    l_pl_pow = cs**5 / g_from_k
    p_clausius = sp.simplify(t_h * 6 * (1 - p_eff) * h_sym * s_h)
    cl_lpl_res = sp.simplify(p_clausius - 3 * (1 - p_eff) * l_pl_pow)
    cl_kp_res = sp.simplify(p_clausius - 3 * sp.pi * (1 - p_eff) * (k_port / tau_eddy))

    q_sym = 2 - 3 * p_eff
    n_bulk = sp.simplify(-2 * (2 * q_sym * rho_tot) * v_h / (k_b * t_h))
    pad_ratio_res = sp.simplify(n_bulk / n_sur + q_sym)

    dv_dt = 4 * sp.pi * r_h**2 * (3 * cs * (1 - p_eff))
    v_cell = sp.Rational(16, 3) * dk**3
    n_vort_vol_dt = sp.simplify(dv_dt / v_cell)
    n_vort_sur = a_h / a_prim
    n_vort_bulk = (3 * p_eff - 2) * n_vort_sur
    pad_vort_res = sp.simplify(n_vort_vol_dt - sp.Rational(3, 4) * sp.sqrt(2) * (cs / dk) * (n_vort_sur - n_vort_bulk))

    assert k_e_res == 0 and facet_res == 0 and smarr_res == 0 and smarr_k_res == 0
    assert cl_lpl_res == 0 and cl_kp_res == 0 and pad_ratio_res == 0 and pad_vort_res == 0

    p0 = ((1.0 / 3.0) * OMEGA_R0 + 0.5 * OMEGA_M0 + OMEGA_L0) / (OMEGA_R0 + OMEGA_M0 + OMEGA_L0)
    return MicroscopicHorizonHolographyResult(
        k_port_e_eddy_ratio_residual=k_e_res,
        facet_entropy_k_port_residual=facet_res,
        smarr_horizon_energy_residual=smarr_res,
        smarr_k_port_linear_residual=smarr_k_res,
        clausius_scale_free_lpl_residual=cl_lpl_res,
        clausius_k_port_power_residual=cl_kp_res,
        padmanabhan_bulk_sur_ratio_residual=pad_ratio_res,
        padmanabhan_vortoid_count_residual=pad_vort_res,
        ds_facet_planck_kb=math.sqrt(2.0),
        bits_per_facet_planck=math.sqrt(2.0) / math.log(2.0),
        today_n_bulk_over_n_sur=3.0 * p0 - 2.0,
        today_clausius_over_lpl=3.0 * (1.0 - p0),
    )


@dataclass(frozen=True)
class KraichnanHolographicGrainResult:
    n_vort_vol_t0: float
    s_h0_kb: float
    turbulent_holographic_overshoot: float
    xi_holo_t0_m: float
    xi_holo_reh_1e13_init_lpl: float
    xi_holo_reh_1e13_t0_m: float
    xi_holo_reh_1e10_init_lpl: float
    xi_holo_reh_1e10_t0_m: float
    xi_crystallon_init_m: float
    xi_crystallon_init_lpl: float
    xi_crystallon_t0_prompt_1e13_m: float
    xi_crystallon_t0_full_tb_m: float
    lhaaso_grb_safe_window_m: tuple[float, float]
    holographic_margin_exponent_residual: sp.Expr
    gsl_step_entropy_residual: sp.Expr
    delta_s_1pct_3aii_kb: float


def verify_kraichnan_holographic_grain_bound_and_3aii_irreversibility() -> KraichnanHolographicGrainResult:
    """Verify crystal protection against 10^60x overshoot, reheating holographic grain floor, crystallon scale & 3A-ii GSL."""
    n_vort_vol_0 = (math.pi / 4.0) * (R_H0_SI / L_PL_SI) ** 3
    s_h0_kb = math.pi * (R_H0_SI / L_PL_SI) ** 2
    overshoot = n_vort_vol_0 / s_h0_kb

    xi_holo_t0 = ((4.0 / 3.0) * R_H0_SI * (L_PL_SI**2)) ** (1.0 / 3.0)
    t0_gev = 2.7255 * 8.617333262e-5 * 1.0e-9
    gs_reh, gs_0 = 106.75, 3.9091

    def _reh_floor(t_reh_gev: float) -> tuple[float, float]:
        h_reh_gev = math.sqrt((math.pi**2) * gs_reh / 90.0) * (t_reh_gev**2) / M0_REDUCED_PL_GEV
        r_h_reh_m = HBAR_C_GEV_M / h_reh_gev
        xi_init_min = ((4.0 / 3.0) * r_h_reh_m * (L_PL_SI**2)) ** (1.0 / 3.0)
        z_p1_reh = ((gs_reh / gs_0) ** (1.0 / 3.0)) * (t_reh_gev / t0_gev)
        return xi_init_min / L_PL_SI, xi_init_min * z_p1_reh

    reh_1e13_lpl, reh_1e13_t0 = _reh_floor(1.0e13)
    reh_1e10_lpl, reh_1e10_t0 = _reh_floor(1.0e10)

    tb = verify_tweak_b_starobinsky_crystallization_and_reheating()
    xi_cryst_init_m = HBAR_C_GEV_M / tb.m_phi_gev_n55
    xi_cryst_init_lpl = xi_cryst_init_m / L_PL_SI

    z_p1_1e13 = ((gs_reh / gs_0) ** (1.0 / 3.0)) * (1.0e13 / t0_gev)
    xi_cryst_prompt_t0 = xi_cryst_init_m * z_p1_1e13

    rho_end = 1.5 * (tb.lambda0_fourth_root_gev_n55**4) * ((1.0 - tb.psi_end_exact**2) ** 2)
    rho_reh = 3.0 * (M0_REDUCED_PL_GEV**2) * (tb.gamma_phi_gev_n55**2)
    z_p1_sc = ((gs_reh / gs_0) ** (1.0 / 3.0)) * (tb.t_reh_gev_n55 / t0_gev)
    xi_cryst_full_tb = xi_cryst_init_m * ((rho_reh / rho_end) ** (-1.0 / 3.0)) * z_p1_sc

    k_18tev = (18.0e12 * EV_TO_J) / (HBAR_SI * C_LIGHT_SI)
    k_1mev = (1.0e6 * EV_TO_J) / (HBAR_SI * C_LIGHT_SI)
    d_221009a = 2.3e25
    d_1gpc = 1.0e3 * MPC_TO_M
    pref_phi = (1.0 / 24.0) * (k_1mev**3) * d_1gpc
    for dk_v in (D_K_PLANCK_M, D_K_SUSY_M, D_K_LHAASO_M):
        lo = d_221009a * ((k_18tev * dk_v) ** 4)
        hi = d_1gpc / ((pref_phi * (dk_v**2)) ** 2)
        assert lo < xi_cryst_prompt_t0 < xi_cryst_full_tb < hi

    lh_lo = d_221009a * ((k_18tev * D_K_LHAASO_M) ** 4)
    lh_hi = d_1gpc / ((pref_phi * (D_K_LHAASO_M**2)) ** 2)

    a_s, p_eff_s, r_step, rho_p, rho_pl_s = sp.symbols("a p_eff r rho_plus rho_Pl_E", positive=True)
    margin_res = sp.simplify(a_s / ((a_s ** (3 * (1 - p_eff_s))) ** sp.Rational(1, 3)) - a_s**p_eff_s)
    s_plus = sp.Rational(3, 8) * rho_pl_s / rho_p
    s_minus = sp.Rational(3, 8) * rho_pl_s / (rho_p * (1 - r_step))
    gsl_res = sp.simplify((s_minus - s_plus) - s_plus * r_step / (1 - r_step))
    assert margin_res == 0 and gsl_res == 0

    rho_l0 = OMEGA_L0 * (3.0 * H0_P18_SI**2 * C_LIGHT_SI**2) / (8.0 * math.pi * G_NEWT_SI)
    s_ds_val = (3.0 / 8.0) * RHO_PL_ENERGY / rho_l0
    delta_s_1pct = s_ds_val * 0.01 / 0.99

    return KraichnanHolographicGrainResult(
        n_vort_vol_t0=n_vort_vol_0,
        s_h0_kb=s_h0_kb,
        turbulent_holographic_overshoot=overshoot,
        xi_holo_t0_m=xi_holo_t0,
        xi_holo_reh_1e13_init_lpl=reh_1e13_lpl,
        xi_holo_reh_1e13_t0_m=reh_1e13_t0,
        xi_holo_reh_1e10_init_lpl=reh_1e10_lpl,
        xi_holo_reh_1e10_t0_m=reh_1e10_t0,
        xi_crystallon_init_m=xi_cryst_init_m,
        xi_crystallon_init_lpl=xi_cryst_init_lpl,
        xi_crystallon_t0_prompt_1e13_m=xi_cryst_prompt_t0,
        xi_crystallon_t0_full_tb_m=xi_cryst_full_tb,
        lhaaso_grb_safe_window_m=(lh_lo, lh_hi),
        holographic_margin_exponent_residual=margin_res,
        gsl_step_entropy_residual=gsl_res,
        delta_s_1pct_3aii_kb=delta_s_1pct,
    )
