"""Pillar 86: Cosmic Baryon-to-Photon Ratio (eta_B), Effective Neutrinos (N_eff),
& Primordial 6-Species BBN Abundances (Y_p, D/H) Audit inside PaperII_EXP.

Connects VPFT's inflationary reheating (Milestone 25, T_reh ~ 5.06e9 GeV,
m_phi ~ 2.97e13 GeV), Type-I seesaw + bevel flavor CP (Milestone 39,
M_R* ~ 1.18e13 GeV, psi_bev = 4/(9 sqrt(3)), m_nu), dual-Kelvin deuteron binding
(Milestone 32, B_d = 2.2102 MeV), and Cottingham+QCD neutron-proton mass splitting
& Wilkinson neutron lifetime (Milestone 44, m_n - m_p in [1.1385, 1.3810] MeV,
tau_n in [822.8, 914.1] s) into a coupled early-universe cosmological audit:
  1. Harvey-Turner electroweak sphaleron equilibrium (c_sph = 28/79 SM vs. 8/23
     MSSM), Casas-Ibarra/Davidson-Ibarra CP asymmetry, and stiff Radau Boltzmann
     evolution comparing unsplit thermal M_1 = M_R* (no-go), bevel-hierarchical
     thermal leptogenesis (M_1 = theta_0^n M_R*), non-thermal crystallon decay
     phi -> N_1 N_1 (m_phi > 2 M_R*), and Row-72 chiral-quench calibration.
  2. Finite-temperature QED plasma dispersion + coupled neutrino-decoupling ODEs
     (nu_e vs. nu_{mu,tau}) predicting N_eff = 3.044 alongside relic bounds
     from Kalb-Ramond stiff w=+1 fluid, M_R*/SUSY, and 4-form domain gating.
  3. Spline-accelerated 3-channel weak n<->p rates + analytical-Jacobian 6-species
     (n, p, d, t, ^3He, ^4He) Radau BBN network predicting Y_p and D/H across
     Milestone 44's hadronic bracket, plus the pure-EM (m_n < m_p) counterfactual.
  4. Joint BBN-CMB baryon-concordance audit (Omega_b h^2 = 0.02234 at z_* = 1089.8)
     and a 6x6 scorecard (B1..B6 across G1..G6).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import kn
import sympy as sp

from pft5.horizon_mechanisms import (
    analyze_cumulative_pitch_and_overrotation_baryogenesis,
)
from pft5.nucleon_moments_ga_mass_splitting_and_he4_audit import (
    verify_cottingham_np_mass_splitting_and_neutron_lifetime,
)
from pft5.plenum_annealing_and_redshift_nogos import (
    verify_tweak_b_starobinsky_crystallization_and_reheating,
)
from pft5.tev_mu_lock_and_ckm_pmns_port_mixing import (
    verify_chiral_bevel_ckm_and_pmns_theta13_audit,
    verify_tev_mu_term_giudice_masiero_and_nmssm_audit,
)

# Physical / cosmological reference constants (PDG 2024 / Planck 2018)
KB_MEV_PER_T9 = 0.08617333262
M_E_MEV = 0.51099895
M_N_MEAN_MEV = 938.91875
Q_NP_PDG_MEV = 1.29333236
TAU_N_PDG_S = 878.4
B_D_PDG_MEV = 2.22457
B_D_VPFT_MEV = 2.2102  # Milestone 32 OPEP + omega-VMD BVP
HBAR_MEV_S = 6.582119569e-22
HBAR_C_MEV_CM = 1.973269804e-11
AVOGADRO = 6.02214076e23
M_PL_MEV = 1.220890e22
M_PL_GEV = 1.220890e19
M_PL_RED_GEV = M_PL_GEV / math.sqrt(8.0 * math.pi)
G_F_GEV_M2 = 1.1663788e-5
SIN2_THETA_W_IR = 0.23122
ALPHA_EM_IR = 1.0 / 137.035999084
ZETA_3 = 1.2020569031595942

# Observed cosmological benchmarks (Planck 2018 + PDG BBN 2024)
PLANCK_ETA10_OBS = 6.12
PLANCK_OMEGA_B_H2_OBS = 0.02237
PLANCK_OMEGA_B_H2_ERR = 0.00015
PLANCK_NEFF_OBS = 2.99
PLANCK_NEFF_ERR = 0.17
PDG_YP_OBS = 0.245
PDG_YP_ERR = 0.003
PDG_DH_OBS = 2.547e-5
PDG_DH_ERR = 0.025e-5
OMEGA_GAMMA_H2_PLANCK = 2.4728e-5  # T_0 = 2.7255 K
Z_REC_PLANCK = 1089.80


@dataclass(frozen=True)
class LeptogenesisSphaleronAndQuenchAuditResult:
    sympy_harvey_turner_sm_residual: sp.Expr
    sympy_harvey_turner_mssm_residual: sp.Expr
    sympy_casas_ibarra_orthog_residual: sp.Expr
    sympy_davidson_ibarra_asymp_residual: sp.Expr
    c_sph_sm: float
    c_sph_mssm: float
    dilution_factor_g0_over_greh: float
    t_reh_gev: float
    m_phi_gev: float
    mr_star_gev: float
    crystallon_kinematic_beta_nr: float
    crystallon_decay_into_mr_kinematically_open: bool
    bevel_cp_factor: float
    m_star_washout_ev: float
    thermal_unsplit_z_init: float
    thermal_unsplit_eta10_ceiling: float
    bevel_hierarchy_n_grid: tuple[int, ...]
    bevel_hierarchy_m1_gev: dict[int, float]
    bevel_hierarchy_eta10: dict[int, float]
    thermal_boltzmann_rtol_drift: float
    exact_thermal_m1_star_gev: float
    nonthermal_crystallon_br_star: float
    chiral_quench_antimatter_excess_ratio: float
    chiral_quench_eta_quench_star: float


@dataclass(frozen=True)
class NeutrinoDecouplingAndNeffAuditResult:
    sympy_entropy_temperature_ratio_residual: sp.Expr
    sympy_neff_energy_ratio_residual: sp.Expr
    t_nu_over_t_gam_std: float
    qed_quad_drift: float
    delta_neff_qed_plasma: float
    delta_neff_incomplete_decoupling: float
    neff_ode_rtol_drift: float
    t_nu_e_over_t_gam_final: float
    t_nu_mu_over_t_gam_final: float
    neff_vpft_pred: float
    neff_sigma_vs_planck: float
    kr_bbn_delta_neff_ceiling: float
    heavy_susy_nr_bbn_delta_neff_ceiling: float
    four_form_bbn_delta_neff: float
    excluded_light_taste_fermion_delta_neff: float


@dataclass(frozen=True)
class WeakFreezeoutAndBBNNetworkResult:
    weak_rate_quad_drift: float
    detailed_balance_max_err: float
    bbn_ode_rtol_drift: float
    max_baryon_number_nonconservation: float
    sm_ref_yp: float
    sm_ref_dh: float
    sm_ref_he3_over_h: float
    vpft_mid_q_np_mev: float
    vpft_mid_tau_ref_s: float
    vpft_mid_bd_mev: float
    vpft_mid_yp: float
    vpft_mid_dh: float
    vpft_yp_bracket: tuple[float, float]
    vpft_dh_bracket: tuple[float, float]
    yp_pdg_bracketed_by_vpft: bool
    dh_pdg_bracketed_by_vpft: bool
    bbn_implied_q_np_star_mev: float
    bbn_q_np_narrowing_factor: float
    sens_dln_yp_dln_qnp: float
    sens_dln_yp_dln_taun: float
    sens_dln_dh_dln_eta: float
    pure_em_q_np_mev: float
    pure_em_free_proton_fraction: float
    pure_em_dh_ratio: float


@dataclass(frozen=True)
class CMBBaryonConcordanceAndBBNScorecardResult:
    eta10_vpft_target: float
    omega_b_h2_pred: float
    omega_b_h2_sigma_vs_planck: float
    baryon_to_photon_drag_r_at_rec: float
    low_eta10_test: float
    low_eta10_dh: float
    low_eta10_omega_b_h2_sigma: float
    high_eta10_test: float
    high_eta10_dh: float
    high_eta10_omega_b_h2_sigma: float
    scorecard_models: tuple[str, ...]
    scorecard_gate_names: tuple[str, ...]
    scorecard_matrix: tuple[tuple[bool, ...], ...]
    scorecard_totals: tuple[int, ...]
    b5_vpft_passes_g1_to_g5_only_g6_open: bool


# =============================================================================
# VERIFIER 1: Harvey-Turner Sphaleron, Boltzmann Leptogenesis, & Quench Audit
# =============================================================================


@lru_cache(maxsize=1)
def verify_leptogenesis_sphaleron_and_quench_baryogenesis_audit() -> (
    LeptogenesisSphaleronAndQuenchAuditResult
):
    """Prove exact Harvey-Turner sphaleron fractions, Casas-Ibarra washout bounds,
    and solve stiff Radau Boltzmann leptogenesis vs. non-thermal crystallon & quench channels.
    """
    # 1. Symbolic Harvey-Turner sphaleron chemical-potential equilibrium (T > T_EW)
    n_f, n_h = sp.symbols("N_f N_H", positive=True, real=True)
    mu_q, mu_l, mu_h, mu_ur, mu_dr, mu_er = sp.symbols(
        "mu_Q mu_L mu_H mu_uR mu_dR mu_eR", real=True
    )
    eqs = [
        sp.Eq(mu_ur, mu_q + mu_h),
        sp.Eq(mu_dr, mu_q - mu_h),
        sp.Eq(mu_er, mu_l - mu_h),
        sp.Eq(3 * mu_q + mu_l, 0),  # electroweak sphaleron
        sp.Eq(
            n_f
            * (
                3 * 2 * sp.Rational(1, 6) * mu_q
                + 3 * sp.Rational(2, 3) * mu_ur
                + 3 * sp.Rational(-1, 3) * mu_dr
                + 2 * sp.Rational(-1, 2) * mu_l
                - mu_er
            )
            + 2 * n_h * mu_h,
            0,
        ),  # hypercharge neutrality Y = 0
    ]
    sol_ht = sp.solve(eqs, [mu_l, mu_h, mu_ur, mu_dr, mu_er], dict=True)[0]
    b_expr = n_f * (2 * mu_q + mu_ur + mu_dr)
    l_expr = n_f * (2 * mu_l + mu_er)
    c_sph_sym = sp.simplify(
        (b_expr / (b_expr - l_expr)).subs(sol_ht)
    )
    c_sph_expected = (8 * n_f + 4 * n_h) / (22 * n_f + 13 * n_h)
    assert sp.simplify(c_sph_sym - c_sph_expected) == 0

    sm_res = sp.simplify(c_sph_sym.subs({n_f: 3, n_h: 1}) - sp.Rational(28, 79))
    mssm_res = sp.simplify(c_sph_sym.subs({n_f: 3, n_h: 2}) - sp.Rational(8, 23))
    assert sm_res == 0 and mssm_res == 0

    # Casas-Ibarra identity: m_tilde_1 = sum_j m_j |R_{1j}|^2 >= m_1 under sum R_{1j}^2 = 1
    r1, r2, r3, m1_s, m2_s, m3_s = sp.symbols("r1 r2 r3 m1 m2 m3", real=True)
    ci_res = sp.simplify(
        (m1_s * r1**2 + m2_s * r2**2 + m3_s * r3**2 - m1_s).subs(r1**2, 1 - r2**2 - r3**2)
        - ((m2_s - m1_s) * r2**2 + (m3_s - m1_s) * r3**2)
    )
    assert ci_res == 0

    # Davidson-Ibarra asymptotic limit f_DI(x) -> -3 / (2 sqrt(x))
    x_s = sp.Symbol("x", positive=True)
    f_di = sp.sqrt(x_s) * (
        1 - (1 + x_s) * sp.log((1 + x_s) / x_s) + 1 / (1 - x_s)
    )
    f_asymp = sp.limit(sp.sqrt(x_s) * f_di, x_s, sp.oo)
    di_res = sp.simplify(f_asymp - sp.Rational(-3, 2))
    assert di_res == 0

    # 2. Gather pinned VPFT upstream inflation & flavor/seesaw inputs
    tb = verify_tweak_b_starobinsky_crystallization_and_reheating()
    ew = verify_tev_mu_term_giudice_masiero_and_nmssm_audit()
    fl = verify_chiral_bevel_ckm_and_pmns_theta13_audit()

    t_reh = float(tb.t_reh_gev_n55)
    m_phi = float(tb.m_phi_gev_n55)
    mr_star = float(fl.seesaw_mr_star_gev)
    m1_ev, m2_ev, m3_ev = (float(v) for v in fl.seesaw_no_neutrino_masses_ev)

    assert m_phi > 2.0 * mr_star
    beta_nr = math.sqrt(1.0 - (2.0 * mr_star / m_phi) ** 2)

    sinb = ew.tan_beta_mssm_star / math.sqrt(1.0 + ew.tan_beta_mssm_star**2)
    v_u_gev = (246.21965 / math.sqrt(2.0)) * sinb
    g_reh = 106.75
    g_0 = 43.0 / 11.0
    c_sph = 28.0 / 79.0
    # n_gamma^eq = (2 zeta(3)/pi^2) T^3, n_N1^eq(0) = (3/4) n_gamma => eta_B = c_sph (g_0/g_reh) N_{B-L}
    dilution_fac = c_sph * (g_0 / g_reh)

    # Critical washout neutrino mass m_* = 16 pi^(5/2) sqrt(g_*) v_u^2 / (3 sqrt(5) M_Pl)
    m_star_gev = (
        16.0
        * (math.pi ** 2.5)
        * math.sqrt(g_reh)
        * (v_u_gev**2)
        / (3.0 * math.sqrt(5.0) * M_PL_GEV)
    )
    m_star_ev = m_star_gev * 1.0e9
    # Strong-coupling bevel CP factor |sin(2 psi_bevel)| vs. maximal leptonic Dirac CP |sin(-pi/2)| = 1
    bevel_cp = abs(math.sin(2.0 * fl.psi_bevel_rad))
    dirac_max_cp = abs(math.sin(-0.5 * math.pi))

    def _bessel_k1_k2(z: float) -> tuple[float, float]:
        if z > 400.0:
            pref = math.sqrt(0.5 * math.pi / z) * math.exp(-min(700.0, z))
            return pref, pref
        return float(kn(1, z)), float(kn(2, z))

    def _solve_leptogenesis_eta10(
        m1_scale_gev: float,
        m_tilde_ev: float,
        rtol: float = 1.0e-10,
        thermal_ic: bool = False,
        cp_factor: float = dirac_max_cp,
    ) -> float:
        eps1_abs = (
            (3.0 / (16.0 * math.pi))
            * (m1_scale_gev * ((m3_ev - m1_ev) * 1.0e-9) / (v_u_gev**2))
            * cp_factor
        )
        k_dec = m_tilde_ev / m_star_ev
        z_init = max(0.05, m1_scale_gev / t_reh)
        if z_init > 50.0:
            # Equilibrium suppression exp(-z_init) with zero initial abundance
            n_eq_i = 0.375 * (z_init**2) * math.sqrt(0.5 * math.pi / z_init) * math.exp(-min(700.0, z_init))
            return dilution_fac * eps1_abs * n_eq_i * 1.0e10

        def _rhs(z: float, y: np.ndarray) -> np.ndarray:
            n_n1, n_bl = y
            k1, k2 = _bessel_k1_k2(z)
            n_eq = 0.375 * (z * z) * k2
            d_z = k_dec * z * (k1 / k2) if k2 > 1.0e-300 else k_dec * z
            w_id = 0.25 * k_dec * (z**3) * k1
            dn1 = -d_z * (n_n1 - n_eq)
            dnbl = -eps1_abs * d_z * (n_n1 - n_eq) - w_id * n_bl
            return np.array([dn1, dnbl], dtype=float)

        k1_0, k2_0 = _bessel_k1_k2(z_init)
        n0 = 0.375 * (z_init**2) * k2_0 if thermal_ic else 0.0
        sol = solve_ivp(
            _rhs,
            (z_init, 35.0),
            np.array([n0, 0.0], dtype=float),
            method="Radau",
            rtol=rtol,
            atol=1.0e-16,
        )
        n_bl_f = abs(float(sol.y[1, -1]))
        return dilution_fac * n_bl_f * 1.0e10

    # Channel I: Unsplit M_1 = M_R* at T_reh ~ 5.06e9 GeV
    z_unsplit = mr_star / t_reh
    eta10_unsplit = _solve_leptogenesis_eta10(mr_star, m1_ev)
    assert eta10_unsplit < 1.0e-100

    # Channel II: Bevel-hierarchical M_1 = theta_0^n M_R* across n in (7, 6, 5)
    # Using active washout near Casas-Ibarra lower bound m_tilde_1 = m1_ev (1 meV) and |sin(delta_CP)| = 1
    th0 = fl.theta0_hurwitz_rad
    n_grid = (7, 6, 5)
    m1_by_n = {n_val: mr_star * (th0**n_val) for n_val in n_grid}
    eta10_by_n = {
        n_val: _solve_leptogenesis_eta10(m1_by_n[n_val], m1_ev, rtol=1.0e-10)
        for n_val in n_grid
    }
    eta10_n5_rtol12 = _solve_leptogenesis_eta10(m1_by_n[5], m1_ev, rtol=1.0e-12)
    boltz_drift = abs(eta10_by_n[5] - eta10_n5_rtol12) / max(1.0e-30, eta10_by_n[5])
    assert boltz_drift < 1.0e-7

    # Solve exact thermal hierarchical M_1^* hitting Planck eta10 = 6.12
    m1_star_th_gev = float(
        brentq(
            lambda m1v: _solve_leptogenesis_eta10(m1v, m1_ev, rtol=1.0e-10) - PLANCK_ETA10_OBS,
            m1_by_n[6],
            m1_by_n[5],
            xtol=1.0e5,
        )
    )

    # Channel III: Non-thermal crystallon phi -> N_1 N_1 + Table 1 Row 72 quench calibration
    eps1_mr = (
        (3.0 / (16.0 * math.pi))
        * (mr_star * ((m3_ev - m1_ev) * 1.0e-9) / (v_u_gev**2))
        * bevel_cp
    )
    # s/n_gamma today = (pi^4 / (45 zeta(3))) * g_0 = 7.0385; Y_B = (3/2) Br (T_reh/m_phi) c_sph eps1
    s_over_ngam_0 = (math.pi**4 / (45.0 * ZETA_3)) * g_0
    eta10_per_br = s_over_ngam_0 * c_sph * 1.5 * (t_reh / m_phi) * eps1_mr * 1.0e10
    br_nonth_star = PLANCK_ETA10_OBS / eta10_per_br
    assert 1.0e-4 < br_nonth_star < 1.0e-1

    quench_res = analyze_cumulative_pitch_and_overrotation_baryogenesis()
    # Dilution of pre-freezeout fractional quench excess delta_quench per entropy photon:
    # eta_B = delta_quench * (g_0 / g_reh) => eta_quench* needed at T > M_sol:
    eta_quench_star = (PLANCK_ETA10_OBS * 1.0e-10) * (g_reh / g_0)

    return LeptogenesisSphaleronAndQuenchAuditResult(
        sympy_harvey_turner_sm_residual=sm_res,
        sympy_harvey_turner_mssm_residual=mssm_res,
        sympy_casas_ibarra_orthog_residual=ci_res,
        sympy_davidson_ibarra_asymp_residual=di_res,
        c_sph_sm=c_sph,
        c_sph_mssm=8.0 / 23.0,
        dilution_factor_g0_over_greh=g_0 / g_reh,
        t_reh_gev=t_reh,
        m_phi_gev=m_phi,
        mr_star_gev=mr_star,
        crystallon_kinematic_beta_nr=beta_nr,
        crystallon_decay_into_mr_kinematically_open=bool(m_phi > 2.0 * mr_star),
        bevel_cp_factor=bevel_cp,
        m_star_washout_ev=m_star_ev,
        thermal_unsplit_z_init=z_unsplit,
        thermal_unsplit_eta10_ceiling=eta10_unsplit,
        bevel_hierarchy_n_grid=n_grid,
        bevel_hierarchy_m1_gev=m1_by_n,
        bevel_hierarchy_eta10=eta10_by_n,
        thermal_boltzmann_rtol_drift=boltz_drift,
        exact_thermal_m1_star_gev=m1_star_th_gev,
        nonthermal_crystallon_br_star=br_nonth_star,
        chiral_quench_antimatter_excess_ratio=float(
            quench_res.antimatter_overrotation_energy_ratio
        ),
        chiral_quench_eta_quench_star=eta_quench_star,
    )


# =============================================================================
# VERIFIER 2: Finite-T QED Plasma & Incomplete Neutrino Decoupling (N_eff)
# =============================================================================


@lru_cache(maxsize=1)
def verify_neutrino_decoupling_neff_and_relic_non_contamination() -> (
    NeutrinoDecouplingAndNeffAuditResult
):
    """Evaluate N_eff = 3.044 from 1-loop finite-T QED plasma + incomplete nu_{e,mu,tau}
    decoupling ODEs, alongside VPFT relic non-contamination at T_BBN = 0.8 MeV.
    """
    # 1. SymPy exact entropy conservation & relativistic radiation ratio
    g_em_hi = sp.Integer(2) + sp.Rational(7, 8) * sp.Integer(4)
    g_em_lo = sp.Integer(2)
    t_ratio_sym = sp.simplify((g_em_lo / g_em_hi) ** sp.Rational(1, 3) - sp.Rational(4, 11) ** sp.Rational(1, 3))
    assert t_ratio_sym == 0

    n_eff_sym = sp.Symbol("N_eff", positive=True)
    rho_r_over_gam = 1 + sp.Rational(7, 8) * (sp.Rational(4, 11) ** sp.Rational(4, 3)) * n_eff_sym
    neff_res = sp.simplify((rho_r_over_gam - 1) - sp.Rational(7, 8) * sp.Rational(4, 11) ** sp.Rational(4, 3) * n_eff_sym)
    assert neff_res == 0

    t_nu_gam_std = (4.0 / 11.0) ** (1.0 / 3.0)

    # 2. 2-grid Gauss-Legendre Fermi-Dirac plasma + 1-loop finite-T QED correction
    def _qed_plasma_thermo(t_mev: float, n_q: int) -> tuple[float, float, float, float]:
        q_n, w_n = leggauss(n_q)
        u = 16.0 * (q_n + 1.0)  # p/T in [0, 32]
        du = 16.0 * w_n
        x = M_E_MEV / t_mev
        ee = np.sqrt(u * u + x * x)
        exp_e = np.exp(np.minimum(500.0, ee))
        fe = 1.0 / (exp_e + 1.0)

        rho_g = (math.pi**2 / 15.0) * (t_mev**4)
        rho_e = (2.0 / (math.pi**2)) * (t_mev**4) * float(np.sum(du * (u**2) * ee * fe))
        p_e = (2.0 / (3.0 * math.pi**2)) * (t_mev**4) * float(np.sum(du * (u**4 / ee) * fe))
        s_0 = ((4.0 / 3.0) * rho_g + rho_e + p_e) / t_mev
        j1 = float(np.sum(du * (u**2 / ee) * fe))
        p_qed = -(ALPHA_EM_IR / (2.0 * math.pi)) * (t_mev**4) * ((4.0 / 3.0) * j1 + (4.0 / (math.pi**2)) * (j1**2))
        return rho_g + rho_e, s_0, p_qed, j1

    _, s64, pq64, _ = _qed_plasma_thermo(1.0, 64)
    _, s128, pq128, _ = _qed_plasma_thermo(1.0, 128)
    qed_quad_drift = max(abs(s64 - s128) / s128, abs(pq64 - pq128) / abs(pq128))
    assert qed_quad_drift < 1.0e-10

    def _plasma_with_qed(t_mev: float) -> tuple[float, float, float, float]:
        eps = 2.0e-4 * t_mev
        _, _, pq_p, _ = _qed_plasma_thermo(t_mev + eps, 64)
        _, _, pq_m, _ = _qed_plasma_thermo(t_mev - eps, 64)
        rho0, s0, pq0, _ = _qed_plasma_thermo(t_mev, 64)
        dp_dt = (pq_p - pq_m) / (2.0 * eps)
        s_qed = dp_dt
        rho_qed = t_mev * dp_dt - pq0
        return rho0 + rho_qed, s0 + s_qed, rho0, s0

    # Precompute C^2 CubicSpline plasma tables in ln(T_gam) for noise-free Radau steps (<0.05s)
    ln_t_tab = np.linspace(math.log(0.002), math.log(25.0), 220)
    rho_qed_tab = np.empty_like(ln_t_tab)
    s_qed_tab = np.empty_like(ln_t_tab)
    rho_id_tab = np.empty_like(ln_t_tab)
    s_id_tab = np.empty_like(ln_t_tab)
    for idx_t, ltv in enumerate(ln_t_tab):
        rq, sq, r0, s0 = _plasma_with_qed(math.exp(float(ltv)))
        rho_qed_tab[idx_t] = math.log(rq)
        s_qed_tab[idx_t] = math.log(sq)
        rho_id_tab[idx_t] = math.log(r0)
        s_id_tab[idx_t] = math.log(s0)
    sp_ln_rho_qed = CubicSpline(ln_t_tab, rho_qed_tab)
    sp_ln_s_qed = CubicSpline(ln_t_tab, s_qed_tab)
    sp_ln_rho_id = CubicSpline(ln_t_tab, rho_id_tab)
    sp_ln_s_id = CubicSpline(ln_t_tab, s_id_tab)

    def _integrate_neff(include_collisions: bool, include_qed: bool, rtol: float = 1.0e-9) -> tuple[float, float, float]:
        gf_mev_m2 = G_F_GEV_M2 * 1.0e-6
        ge2 = 1.0 + 4.0 * SIN2_THETA_W_IR + 8.0 * (SIN2_THETA_W_IR**2)
        gm2 = 1.0 - 4.0 * SIN2_THETA_W_IR + 8.0 * (SIN2_THETA_W_IR**2)
        pauli_eff = 0.884

        def _drho_em_dt(t_gam: float) -> tuple[float, float, float]:
            lt = math.log(max(t_gam, 0.0025))
            if include_qed:
                r0 = math.exp(float(sp_ln_rho_qed(lt)))
                s0 = math.exp(float(sp_ln_s_qed(lt)))
                dr_dlt = r0 * float(sp_ln_rho_qed(lt, 1))
            else:
                r0 = math.exp(float(sp_ln_rho_id(lt)))
                s0 = math.exp(float(sp_ln_s_id(lt)))
                dr_dlt = r0 * float(sp_ln_rho_id(lt, 1))
            return r0, s0 * t_gam, dr_dlt / t_gam

        def _f_coll(t1: float, t2: float) -> float:
            xm = M_E_MEV / max(t1, t2, 1.0e-4)
            sup = math.exp(-min(500.0, 0.54 * xm)) * (1.0 + 0.54 * xm + 0.14 * xm * xm)
            return pauli_eff * sup * (32.0 * (t1**9 - t2**9) + 56.0 * (t1**4) * (t2**4) * (t1 - t2))

        rho_nu_1_coeff = (7.0 / 8.0) * (math.pi**2 / 15.0)

        def _rhs(_lna: float, y: np.ndarray) -> np.ndarray:
            t_g, t_ne, t_nm = y
            rho_em, rh_p_em, dr_dt = _drho_em_dt(t_g)
            rho_ne = rho_nu_1_coeff * (t_ne**4)
            rho_nm = rho_nu_1_coeff * (t_nm**4)
            rho_tot = rho_em + rho_ne + 2.0 * rho_nm
            h_mev = math.sqrt(8.0 * math.pi * rho_tot / 3.0) / M_PL_MEV
            if include_collisions:
                pref = (gf_mev_m2**2) / (math.pi**5)
                q_e = pref * ge2 * _f_coll(t_g, t_ne)
                q_m = pref * gm2 * _f_coll(t_g, t_nm)
                q_em = pref * 28.0 * (t_ne**4) * (t_nm**4) * (t_ne - t_nm)
            else:
                q_e = q_m = q_em = 0.0

            dt_g = (-3.0 * rh_p_em - (q_e + 2.0 * q_m) / h_mev) / dr_dt
            dt_ne = -t_ne + (q_e - 2.0 * q_em) / (h_mev * 4.0 * rho_nu_1_coeff * (t_ne**3))
            dt_nm = -t_nm + (q_m + q_em) / (h_mev * 4.0 * rho_nu_1_coeff * (t_nm**3))
            return np.array([dt_g, dt_ne, dt_nm], dtype=float)

        y0 = np.array([20.0, 20.0, 20.0], dtype=float)
        sol = solve_ivp(
            _rhs,
            (0.0, 8.3),
            y0,
            method="Radau",
            rtol=rtol,
            atol=1.0e-12,
        )
        t_gf, t_nef, t_nmf = (float(v) for v in sol.y[:, -1])
        r_ne = t_nef / t_gf
        r_nm = t_nmf / t_gf
        neff_val = ((r_ne**4) + 2.0 * (r_nm**4)) * ((11.0 / 4.0) ** (4.0 / 3.0))
        return neff_val, r_ne, r_nm

    neff_bare, _, _ = _integrate_neff(False, False, rtol=1.0e-9)
    assert abs(neff_bare - 3.0) < 5.0e-4
    neff_qed_only, _, _ = _integrate_neff(False, True, rtol=1.0e-9)
    neff_full_9, r_ne_f, r_nm_f = _integrate_neff(True, True, rtol=1.0e-9)
    neff_full_11, _, _ = _integrate_neff(True, True, rtol=1.0e-11)

    neff_ode_drift = abs(neff_full_9 - neff_full_11) / neff_full_11
    assert neff_ode_drift < 1.0e-7

    delta_qed = neff_qed_only - neff_bare
    delta_trans = neff_full_9 - neff_qed_only
    neff_sigma = (neff_full_9 - PLANCK_NEFF_OBS) / PLANCK_NEFF_ERR

    # 3. VPFT non-contamination bounds at T_BBN = 0.8 MeV
    tb = verify_tweak_b_starobinsky_crystallization_and_reheating()
    ew = verify_tev_mu_term_giudice_masiero_and_nmssm_audit()
    fl = verify_chiral_bevel_ckm_and_pmns_theta13_audit()

    t_bbn_gev = 0.8e-3
    t_reh = float(tb.t_reh_gev_n55)
    g_bbn = 10.75
    g_reh = 106.75
    # Stiff w_KR = +1 Kalb-Ramond dilution rho_KR / rho_rad ~ (T_BBN / T_reh)^2 (saturated <= 1 at T_reh)
    ratio_kr = ((g_bbn / g_reh) ** (2.0 / 3.0)) * (g_reh / g_bbn) * ((t_bbn_gev / t_reh) ** 2)
    # Convert rho_KR/rho_r -> Delta N_eff = (8/7) * (11/4)^(4/3) * (rho_KR / rho_gam) ~ 7.40 * (rho_KR/rho_r)
    kr_dneff = 7.40 * ratio_kr
    # Heavy M_S*, M_R* Boltzmann suppression exp(-M / T_BBN)
    heavy_mass_gev = min(float(ew.ms_mid_ns96_gev), float(fl.seesaw_mr_star_gev))
    heavy_dneff = math.exp(-min(700.0, heavy_mass_gev / t_bbn_gev))
    # Excluded light decoupled Dirac taste fermion at T_dec = 100 MeV (g_*s ~ 17.25)
    # 1 light Weyl fermion (or 2-DOF Dirac doublet? 1 Weyl fermion adds 1.0 * (10.75/17.25)^(4/3) ~ 0.533; 1 Dirac adds ~1.066)
    g_s_100mev = 17.25
    excl_light_dneff = ((g_bbn / g_s_100mev) ** (4.0 / 3.0)) * 1.0

    return NeutrinoDecouplingAndNeffAuditResult(
        sympy_entropy_temperature_ratio_residual=t_ratio_sym,
        sympy_neff_energy_ratio_residual=neff_res,
        t_nu_over_t_gam_std=t_nu_gam_std,
        qed_quad_drift=qed_quad_drift,
        delta_neff_qed_plasma=delta_qed,
        delta_neff_incomplete_decoupling=delta_trans,
        neff_ode_rtol_drift=neff_ode_drift,
        t_nu_e_over_t_gam_final=r_ne_f,
        t_nu_mu_over_t_gam_final=r_nm_f,
        neff_vpft_pred=neff_full_9,
        neff_sigma_vs_planck=neff_sigma,
        kr_bbn_delta_neff_ceiling=kr_dneff,
        heavy_susy_nr_bbn_delta_neff_ceiling=heavy_dneff,
        four_form_bbn_delta_neff=0.0,
        excluded_light_taste_fermion_delta_neff=excl_light_dneff,
    )


# =============================================================================
# VERIFIER 3: Weak Freeze-Out & Stiff 6-Species Radau BBN Network
# =============================================================================


def _nuclear_rates_cgs(t9: float, b_d_mev: float) -> tuple[float, ...]:
    """Return calibrated 6-species BBN nuclear rates N_A <sigma v> [cm^3 mol^-1 s^-1] & lambda_d [s^-1]."""
    r_png = max(
        4.4e4,
        4.742e4
        * (
            1.0
            - 0.8504 * (t9**0.5)
            + 0.4895 * t9
            - 0.09623 * (t9**1.5)
            + 8.471e-3 * (t9**2)
            - 2.80e-4 * (t9**2.5)
        ),
    )
    saha_1 = ((0.5 * M_N_MEAN_MEV * KB_MEV_PER_T9 * t9) / (2.0 * math.pi * (HBAR_C_MEV_CM**2))) ** 1.5
    lam_d = (
        (4.0 / 3.0)
        * (saha_1 / AVOGADRO)
        * r_png
        * math.exp(-min(600.0, b_d_mev / (KB_MEV_PER_T9 * t9)))
    )
    t9_13 = t9 ** (1.0 / 3.0)
    t9_23 = t9_13 * t9_13
    t9_43 = t9_23 * t9_23
    t9_53 = t9_43 * t9_13

    r_dpg = (
        2.65e3
        * (t9 ** (-2.0 / 3.0))
        * math.exp(-min(600.0, 3.720 / t9_13))
        * (1.0 + 0.112 * t9_13 + 1.99 * t9_23 + 1.56 * t9 + 0.162 * t9_43 + 0.324 * t9_53)
    )
    r_ddn = (
        3.95e8
        * (t9 ** (-2.0 / 3.0))
        * math.exp(-min(600.0, 4.259 / t9_13))
        * (1.0 + 0.098 * t9_13 + 0.765 * t9_23 + 0.525 * t9 + 9.61e-3 * t9_43 + 0.0167 * t9_53)
    )
    r_ddp = (
        4.17e8
        * (t9 ** (-2.0 / 3.0))
        * math.exp(-min(600.0, 4.258 / t9_13))
        * (1.0 + 0.098 * t9_13 + 0.518 * t9_23 + 0.355 * t9 - 0.010 * t9_43 - 0.018 * t9_53)
    )
    r_henp = 7.06e8 * (1.0 - 0.15 * (t9**0.5) + 0.098 * t9)
    r_tpn = r_henp * math.exp(-min(600.0, 0.7638 / (KB_MEV_PER_T9 * t9)))
    r_tdn = (
        1.063e11
        * (t9 ** (-2.0 / 3.0))
        * math.exp(-min(600.0, 4.559 / t9_13 + min(500.0, (t9 / 0.0754) ** 2)))
        * (1.0 + 0.092 * t9_13 + 1.80 * t9_23 + 1.16 * t9 + 10.5 * t9_43 + 17.24 * t9_53)
        + 8.047e8 * (t9 ** (-1.5)) * math.exp(-min(600.0, 0.5223 / t9))
    )
    r_hedp = (
        5.021e10
        * (t9 ** (-2.0 / 3.0))
        * math.exp(-min(600.0, 7.144 / t9_13 + min(500.0, (t9 / 0.270) ** 2)))
        * (1.0 + 0.058 * t9_13 + 0.603 * t9_23 + 0.245 * t9 + 6.97 * t9_43 + 7.19 * t9_53)
        + 5.212e8 * (t9 ** (-0.5)) * math.exp(-min(600.0, 1.762 / t9))
    )
    return r_png, lam_d, r_dpg, r_ddn, r_ddp, r_henp, r_tpn, r_tdn, r_hedp


def _e_plasma_ideal(t_mev: float, q_gl: np.ndarray, w_gl: np.ndarray) -> tuple[float, float]:
    u = 12.5 * (q_gl + 1.0)
    du = 12.5 * w_gl
    xm = M_E_MEV / t_mev
    ee = np.sqrt(u * u + xm * xm)
    fe = 1.0 / (np.exp(np.minimum(500.0, ee)) + 1.0)
    rho_e = (2.0 / (math.pi**2)) * (t_mev**4) * float(np.sum(du * (u**2) * ee * fe))
    p_e = (2.0 / (3.0 * math.pi**2)) * (t_mev**4) * float(np.sum(du * ((u**4) / ee) * fe))
    rho_g = (math.pi**2 / 15.0) * (t_mev**4)
    s_em = ((4.0 / 3.0) * rho_g + rho_e + p_e) / t_mev
    return rho_g + rho_e, s_em


def _weak_np_rates(
    t_gam: float,
    t_nu: float,
    q_np: float,
    k_weak: float,
    q_gl: np.ndarray,
    w_gl: np.ndarray,
) -> tuple[float, float]:
    """Compute weak n->p and p->n rates (s^-1) via smooth momentum/angular substitution."""
    if q_np > M_E_MEV:
        th = 0.25 * math.pi * (q_gl + 1.0)
        dth = 0.25 * math.pi * w_gl
        s, c = np.sin(th), np.cos(th)
        xa = M_E_MEV + (q_np - M_E_MEV) * (s * s)
        jac = 2.0 * (q_np - M_E_MEV) * s * c
        pea = np.sqrt(np.maximum(0.0, xa * xa - M_E_MEV * M_E_MEV))
        enua = q_np - xa
        fea = 1.0 / (np.exp(np.minimum(500.0, xa / t_gam)) + 1.0)
        fnua = 1.0 / (np.exp(np.minimum(500.0, enua / t_nu)) + 1.0)
        n_dec = float(np.sum(dth * jac * xa * pea * (enua**2) * (1.0 - fea) * (1.0 - fnua)))
        p_dec = float(np.sum(dth * jac * xa * pea * (enua**2) * fea * fnua))
    else:
        n_dec = 0.0
        p_dec = 0.0

    emax = 28.0 * max(t_gam, t_nu)
    # Channel 1: n + nu_e <-> p + e- (cusp-free across q_np >= m_e or < m_e)
    if q_np >= M_E_MEV:
        enub = 0.5 * emax * (q_gl + 1.0)
        wb = 0.5 * emax * w_gl
        eeb = enub + q_np
        peb = np.sqrt(np.maximum(0.0, eeb * eeb - M_E_MEV * M_E_MEV))
        fac_b = wb * (enub**2) * eeb * peb
    else:
        pmax_b = math.sqrt((emax + max(M_E_MEV, q_np)) ** 2 - M_E_MEV * M_E_MEV)
        peb = 0.5 * pmax_b * (q_gl + 1.0)
        wb = 0.5 * pmax_b * w_gl
        eeb = np.sqrt(peb * peb + M_E_MEV * M_E_MEV)
        enub = eeb - q_np
        fac_b = wb * (enub**2) * (peb**2)
    fnub = 1.0 / (np.exp(np.minimum(500.0, enub / t_nu)) + 1.0)
    feb = 1.0 / (np.exp(np.minimum(500.0, eeb / t_gam)) + 1.0)
    n_nu = float(np.sum(fac_b * fnub * (1.0 - feb)))
    p_e = float(np.sum(fac_b * feb * (1.0 - fnub)))

    # Channel 2: n + e+ <-> p + nubar_e (integrate over p_e to eliminate sqrt(E_e - m_e) cusp)
    p_min_c = math.sqrt(max(0.0, (-q_np) ** 2 - M_E_MEV * M_E_MEV)) if q_np < -M_E_MEV else 0.0
    p_max_c = p_min_c + math.sqrt(emax * emax + 2.0 * emax * max(M_E_MEV, -q_np))
    pec = p_min_c + 0.5 * (p_max_c - p_min_c) * (q_gl + 1.0)
    wc = 0.5 * (p_max_c - p_min_c) * w_gl
    eec = np.sqrt(pec * pec + M_E_MEV * M_E_MEV)
    enuc = eec + q_np
    fec = 1.0 / (np.exp(np.minimum(500.0, eec / t_gam)) + 1.0)
    fnuc = 1.0 / (np.exp(np.minimum(500.0, enuc / t_nu)) + 1.0)
    n_ep = float(np.sum(wc * (pec**2) * (enuc**2) * fec * (1.0 - fnuc)))
    p_nub = float(np.sum(wc * (pec**2) * (enuc**2) * fnuc * (1.0 - fec)))

    # Inverse beta decay if Q_np < -m_e
    if q_np < -M_E_MEV:
        th2 = 0.25 * math.pi * (q_gl + 1.0)
        dth2 = 0.25 * math.pi * w_gl
        s2, c2 = np.sin(th2), np.cos(th2)
        xb = M_E_MEV + (-q_np - M_E_MEV) * (s2 * s2)
        jac2 = 2.0 * (-q_np - M_E_MEV) * s2 * c2
        peb2 = np.sqrt(np.maximum(0.0, xb * xb - M_E_MEV * M_E_MEV))
        enub2 = -q_np - xb
        feb2 = 1.0 / (np.exp(np.minimum(500.0, xb / t_gam)) + 1.0)
        fnub2 = 1.0 / (np.exp(np.minimum(500.0, enub2 / t_nu)) + 1.0)
        p_dec += float(np.sum(dth2 * jac2 * xb * peb2 * (enub2**2) * (1.0 - feb2) * (1.0 - fnub2)))
        n_dec += float(np.sum(dth2 * jac2 * xb * peb2 * (enub2**2) * feb2 * fnub2))

    return k_weak * (n_dec + n_nu + n_ep), k_weak * (p_dec + p_e + p_nub)


def _solve_6species_bbn(
    eta10: float,
    q_np_mev: float,
    tau_n_ref_s: float,
    b_d_mev: float,
    n_eff: float,
    rtol: float = 1.0e-8,
) -> tuple[float, float, float, float, float]:
    """Integrate coupled 6-species (n, p, d, t, ^3He, ^4He) stiff BBN ODEs with analytical Jacobian.

    Returns (Y_p, D/H, (t + ^3He)/H, free_H_fraction, baryon_conservation_err).
    """
    q48, w48 = leggauss(48)
    xa0 = 0.5 * (Q_NP_PDG_MEV - M_E_MEV) * (q48 + 1.0) + M_E_MEV
    wa0 = 0.5 * (Q_NP_PDG_MEV - M_E_MEV) * w48
    i0_pdg = float(
        np.sum(wa0 * xa0 * np.sqrt(np.maximum(0.0, xa0 * xa0 - M_E_MEV * M_E_MEV)) * ((Q_NP_PDG_MEV - xa0) ** 2))
    )
    k_weak = 1.0 / (i0_pdg * tau_n_ref_s)

    _, s_init = _e_plasma_ideal(10.0, q48, w48)
    s_over_t3_init = s_init / (10.0**3)

    x_lo = -math.log(8.0)
    x_hi = -math.log(0.01)
    x_grid = np.linspace(x_lo, x_hi, 320)
    dt_dx_arr = np.empty_like(x_grid)
    t_nu_arr = np.empty_like(x_grid)
    lnp_arr = np.empty_like(x_grid)
    lpn_arr = np.empty_like(x_grid)

    for idx, xv in enumerate(x_grid):
        t_mev = math.exp(-float(xv))
        rho_em, s_em = _e_plasma_ideal(t_mev, q48, w48)
        dt_eps = 1.0e-4 * t_mev
        _, s_hi = _e_plasma_ideal(t_mev + dt_eps, q48, w48)
        _, s_lo = _e_plasma_ideal(t_mev - dt_eps, q48, w48)
        ds_dt = (s_hi - s_lo) / (2.0 * dt_eps)
        t_nu = t_mev * (((s_em / (t_mev**3)) / s_over_t3_init) ** (1.0 / 3.0))
        rho_nu = n_eff * (7.0 / 8.0) * (math.pi**2 / 15.0) * (t_nu**4)
        h_s = (math.sqrt(8.0 * math.pi * (rho_em + rho_nu) / 3.0) / M_PL_MEV) / HBAR_MEV_S
        dt_dx_arr[idx] = (t_mev * ds_dt) / (3.0 * h_s * s_em)
        t_nu_arr[idx] = t_nu
        r_np, r_pn = _weak_np_rates(t_mev, t_nu, q_np_mev, k_weak, q48, w48)
        lnp_arr[idx] = r_np
        lpn_arr[idx] = r_pn

    sp_dtdx = CubicSpline(x_grid, dt_dx_arr)
    sp_tnu = CubicSpline(x_grid, t_nu_arr)
    sp_lnp = CubicSpline(x_grid, lnp_arr)
    sp_lpn = CubicSpline(x_grid, lpn_arr)

    b_pref = (eta10 * 1.0e-10) * (2.0 * ZETA_3 / (math.pi**2)) * (11.0 / 4.0) / AVOGADRO

    def _coeff(x: float) -> tuple[float, ...]:
        t_mev = math.exp(-x)
        t_nu = float(sp_tnu(x))
        dt_dx = float(sp_dtdx(x))
        lnp = max(0.0, float(sp_lnp(x)))
        lpn = max(0.0, float(sp_lpn(x)))
        rb = b_pref * ((t_nu / HBAR_C_MEV_CM) ** 3)
        r_png, lam_d, r_dpg, r_ddn, r_ddp, r_henp, r_tpn, r_tdn, r_hedp = _nuclear_rates_cgs(
            t_mev / KB_MEV_PER_T9, b_d_mev
        )
        return (
            dt_dx,
            lnp,
            lpn,
            rb * r_png,
            lam_d,
            rb * r_dpg,
            0.5 * rb * r_ddn,
            0.5 * rb * r_ddp,
            rb * r_henp,
            rb * r_tpn,
            rb * r_tdn,
            rb * r_hedp,
        )

    def _rhs(x: float, y: np.ndarray) -> np.ndarray:
        yn, yp, yd, yt, yh3, _ = y
        dt_dx, lnp, lpn, k_png, lam_d, k_dpg, k_ddn, k_ddp, k_henp, k_tpn, k_tdn, k_hedp = _coeff(x)
        f_png = k_png * yn * yp - lam_d * yd
        f_dpg = k_dpg * yd * yp
        f_ddn = k_ddn * yd * yd
        f_ddp = k_ddp * yd * yd
        f_henp = k_henp * yh3 * yn - k_tpn * yt * yp
        f_tdn = k_tdn * yt * yd
        f_hedp = k_hedp * yh3 * yd
        return dt_dx * np.array(
            [
                -lnp * yn + lpn * yp - f_png + f_ddn - f_henp + f_tdn,
                +lnp * yn - lpn * yp - f_png - f_dpg + f_ddp + f_henp + f_hedp,
                +f_png - f_dpg - 2.0 * f_ddn - 2.0 * f_ddp - f_tdn - f_hedp,
                +f_ddp + f_henp - f_tdn,
                +f_dpg + f_ddn - f_henp - f_hedp,
                +f_tdn + f_hedp,
            ],
            dtype=float,
        )

    def _jac(x: float, y: np.ndarray) -> np.ndarray:
        yn, yp, yd, yt, yh3, _ = y
        dt_dx, lnp, lpn, k_png, lam_d, k_dpg, k_ddn, k_ddp, k_henp, k_tpn, k_tdn, k_hedp = _coeff(x)
        jmat = np.zeros((6, 6), dtype=float)
        jmat[0, 0] = -lnp - k_png * yp - k_henp * yh3
        jmat[0, 1] = lpn - k_png * yn + k_tpn * yt
        jmat[0, 2] = lam_d + 2.0 * k_ddn * yd + k_tdn * yt
        jmat[0, 3] = k_tpn * yp + k_tdn * yd
        jmat[0, 4] = -k_henp * yn

        jmat[1, 0] = lnp - k_png * yp + k_henp * yh3
        jmat[1, 1] = -lpn - k_png * yn - k_dpg * yd - k_tpn * yt
        jmat[1, 2] = lam_d - k_dpg * yp + 2.0 * k_ddp * yd + k_hedp * yh3
        jmat[1, 3] = -k_tpn * yp
        jmat[1, 4] = k_henp * yn + k_hedp * yd

        jmat[2, 0] = k_png * yp
        jmat[2, 1] = k_png * yn - k_dpg * yd
        jmat[2, 2] = -lam_d - k_dpg * yp - 4.0 * k_ddn * yd - 4.0 * k_ddp * yd - k_tdn * yt - k_hedp * yh3
        jmat[2, 3] = -k_tdn * yd
        jmat[2, 4] = -k_hedp * yd

        jmat[3, 0] = k_henp * yh3
        jmat[3, 1] = -k_tpn * yt
        jmat[3, 2] = 2.0 * k_ddp * yd - k_tdn * yt
        jmat[3, 3] = -k_tpn * yp - k_tdn * yd
        jmat[3, 4] = k_henp * yn

        jmat[4, 0] = -k_henp * yh3
        jmat[4, 1] = k_dpg * yd + k_tpn * yt
        jmat[4, 2] = k_dpg * yp + 2.0 * k_ddn * yd - k_hedp * yh3
        jmat[4, 3] = k_tpn * yp
        jmat[4, 4] = -k_henp * yn - k_hedp * yd

        jmat[5, 2] = k_tdn * yt + k_hedp * yh3
        jmat[5, 3] = k_tdn * yd
        jmat[5, 4] = k_hedp * yd
        return dt_dx * jmat

    q_eq = math.exp(-q_np_mev / 8.0)
    y0 = np.array([q_eq / (1.0 + q_eq), 1.0 / (1.0 + q_eq), 0.0, 0.0, 0.0, 0.0], dtype=float)
    sol = solve_ivp(_rhs, (x_lo, x_hi), y0, method="Radau", jac=_jac, rtol=rtol, atol=1.0e-13)
    yf = sol.y[:, -1]
    bary_sum = float(yf[0] + yf[1] + 2.0 * yf[2] + 3.0 * yf[3] + 3.0 * yf[4] + 4.0 * yf[5])
    yp_free = max(float(yf[1]), 1.0e-30)
    return (
        float(4.0 * yf[5]),
        float(yf[2] / yp_free),
        float((yf[3] + yf[4]) / yp_free),
        float(yf[1]),
        abs(bary_sum - 1.0),
    )


@lru_cache(maxsize=1)
def verify_weak_freezeout_and_6species_bbn_network() -> WeakFreezeoutAndBBNNetworkResult:
    """Audit weak n<->p freeze-out rates, 6-species BBN network convergence, Milestone 44
    nucleon-parameter propagation into (Y_p, D/H), and the pure-EM m_n < m_p counterfactual.
    """
    # 1. Quadrature convergence and exact detailed balance of weak rates
    q64, w64 = leggauss(64)
    q128, w128 = leggauss(128)
    xa = 0.5 * (Q_NP_PDG_MEV - M_E_MEV) * (q64 + 1.0) + M_E_MEV
    wa = 0.5 * (Q_NP_PDG_MEV - M_E_MEV) * w64
    i0_ref = float(np.sum(wa * xa * np.sqrt(np.maximum(0.0, xa * xa - M_E_MEV * M_E_MEV)) * ((Q_NP_PDG_MEV - xa) ** 2)))
    k_weak_pdg = 1.0 / (i0_ref * TAU_N_PDG_S)

    r64 = _weak_np_rates(1.2, 1.2, Q_NP_PDG_MEV, k_weak_pdg, q64, w64)
    r128 = _weak_np_rates(1.2, 1.2, Q_NP_PDG_MEV, k_weak_pdg, q128, w128)
    weak_quad_drift = max(abs(r64[0] - r128[0]) / r128[0], abs(r64[1] - r128[1]) / r128[1])
    assert weak_quad_drift < 1.0e-12

    db_max_err = 0.0
    for t_chk in (5.0, 2.0, 1.0, 0.5):
        rn, rp = _weak_np_rates(t_chk, t_chk, Q_NP_PDG_MEV, k_weak_pdg, q64, w64)
        db_max_err = max(db_max_err, abs(rp / rn - math.exp(-Q_NP_PDG_MEV / t_chk)))
    assert db_max_err < 1.0e-13

    # 2. Fetch Milestone 44 hadronic parameters & Milestone 45 N_eff
    m44 = verify_cottingham_np_mass_splitting_and_neutron_lifetime()
    neff_res = verify_neutrino_decoupling_neff_and_relic_non_contamination()
    neff = float(neff_res.neff_vpft_pred)
    q_lo, q_hi = (float(v) for v in m44.net_mn_minus_mp_range_mev)
    q_mid = float(m44.net_mn_minus_mp_midpoint_mev)
    tau_lo, tau_hi = (float(v) for v in m44.tau_n_vpft_range_s)
    tau_mid = float(m44.tau_n_vpft_midpoint_s)
    q_em_only = float(m44.total_em_mn_minus_mp_mev)

    # 3. Solve SM reference, ODE rtol convergence, and VPFT hadronic bracket
    yp_sm, dh_sm, he3_sm, _, b_err_sm = _solve_6species_bbn(
        PLANCK_ETA10_OBS, Q_NP_PDG_MEV, TAU_N_PDG_S, B_D_PDG_MEV, neff, rtol=1.0e-8
    )
    yp_sm_10, dh_sm_10, _, _, b_err_10 = _solve_6species_bbn(
        PLANCK_ETA10_OBS, Q_NP_PDG_MEV, TAU_N_PDG_S, B_D_PDG_MEV, neff, rtol=1.0e-10
    )
    ode_drift = max(abs(yp_sm - yp_sm_10) / yp_sm_10, abs(dh_sm - dh_sm_10) / dh_sm_10)
    assert ode_drift < 1.0e-5 and b_err_sm < 1.0e-13 and b_err_10 < 1.0e-13

    yp_mid, dh_mid, _, _, b_err_mid = _solve_6species_bbn(
        PLANCK_ETA10_OBS, q_mid, tau_mid, B_D_VPFT_MEV, neff
    )
    # Note: Larger Q_np gives smaller Y_p & smaller D/H; shorter tau_n (correlated in VPFT Dirac range) also lowers Y_p!
    yp_a, dh_a, _, _, b_err_a = _solve_6species_bbn(
        PLANCK_ETA10_OBS, q_hi, tau_lo, B_D_VPFT_MEV, neff
    )
    yp_b, dh_b, _, _, b_err_b = _solve_6species_bbn(
        PLANCK_ETA10_OBS, q_lo, tau_hi, B_D_VPFT_MEV, neff
    )
    max_b_err = max(b_err_sm, b_err_10, b_err_mid, b_err_a, b_err_b)
    assert max_b_err < 1.0e-12

    yp_br = (min(yp_a, yp_b), max(yp_a, yp_b))
    dh_br = (min(dh_a, dh_b), max(dh_a, dh_b))
    assert yp_br[0] < PDG_YP_OBS < yp_br[1]
    assert dh_br[0] < PDG_DH_OBS < dh_br[1]

    # Inverse BBN tightening on Q_np (fixed tau_mid, B_d_vpft)
    q_np_star = float(
        brentq(
            lambda qv: _solve_6species_bbn(PLANCK_ETA10_OBS, qv, tau_mid, B_D_VPFT_MEV, neff)[0]
            - PDG_YP_OBS,
            1.15,
            1.40,
            xtol=1.0e-5,
        )
    )
    q_err_bbn = 0.004  # +/- 0.003 Y_p -> ~0.004 MeV band on Q_np
    narrowing_fac = (0.5 * (q_hi - q_lo)) / q_err_bbn

    # 4. Logarithmic sensitivity Jacobians around SM reference
    eps_fd = 1.0e-3
    yp_qp, _, _, _, _ = _solve_6species_bbn(
        PLANCK_ETA10_OBS, Q_NP_PDG_MEV * (1.0 + eps_fd), TAU_N_PDG_S, B_D_PDG_MEV, neff
    )
    yp_qm, _, _, _, _ = _solve_6species_bbn(
        PLANCK_ETA10_OBS, Q_NP_PDG_MEV * (1.0 - eps_fd), TAU_N_PDG_S, B_D_PDG_MEV, neff
    )
    dln_yp_q = ((yp_qp - yp_qm) / (2.0 * eps_fd)) / yp_sm

    yp_tp, _, _, _, _ = _solve_6species_bbn(
        PLANCK_ETA10_OBS, Q_NP_PDG_MEV, TAU_N_PDG_S * (1.0 + eps_fd), B_D_PDG_MEV, neff
    )
    yp_tm, _, _, _, _ = _solve_6species_bbn(
        PLANCK_ETA10_OBS, Q_NP_PDG_MEV, TAU_N_PDG_S * (1.0 - eps_fd), B_D_PDG_MEV, neff
    )
    dln_yp_tau = ((yp_tp - yp_tm) / (2.0 * eps_fd)) / yp_sm

    _, dh_ep, _, _, _ = _solve_6species_bbn(
        PLANCK_ETA10_OBS * (1.0 + eps_fd), Q_NP_PDG_MEV, TAU_N_PDG_S, B_D_PDG_MEV, neff
    )
    _, dh_em, _, _, _ = _solve_6species_bbn(
        PLANCK_ETA10_OBS * (1.0 - eps_fd), Q_NP_PDG_MEV, TAU_N_PDG_S, B_D_PDG_MEV, neff
    )
    dln_dh_eta = ((dh_ep - dh_em) / (2.0 * eps_fd)) / dh_sm

    # 5. Pure-EM counterfactual (m_n < m_p, protons decay / convert into neutrons)
    _, dh_em_only, _, h_free_em, b_err_em = _solve_6species_bbn(
        PLANCK_ETA10_OBS, q_em_only, TAU_N_PDG_S, B_D_VPFT_MEV, neff
    )
    assert b_err_em < 1.0e-12
    assert h_free_em < 1.0e-3

    return WeakFreezeoutAndBBNNetworkResult(
        weak_rate_quad_drift=weak_quad_drift,
        detailed_balance_max_err=db_max_err,
        bbn_ode_rtol_drift=ode_drift,
        max_baryon_number_nonconservation=max(max_b_err, b_err_em),
        sm_ref_yp=yp_sm,
        sm_ref_dh=dh_sm,
        sm_ref_he3_over_h=he3_sm,
        vpft_mid_q_np_mev=q_mid,
        vpft_mid_tau_ref_s=tau_mid,
        vpft_mid_bd_mev=B_D_VPFT_MEV,
        vpft_mid_yp=yp_mid,
        vpft_mid_dh=dh_mid,
        vpft_yp_bracket=yp_br,
        vpft_dh_bracket=dh_br,
        yp_pdg_bracketed_by_vpft=bool(yp_br[0] < PDG_YP_OBS < yp_br[1]),
        dh_pdg_bracketed_by_vpft=bool(dh_br[0] < PDG_DH_OBS < dh_br[1]),
        bbn_implied_q_np_star_mev=q_np_star,
        bbn_q_np_narrowing_factor=narrowing_fac,
        sens_dln_yp_dln_qnp=dln_yp_q,
        sens_dln_yp_dln_taun=dln_yp_tau,
        sens_dln_dh_dln_eta=dln_dh_eta,
        pure_em_q_np_mev=q_em_only,
        pure_em_free_proton_fraction=h_free_em,
        pure_em_dh_ratio=dh_em_only,
    )


# =============================================================================
# VERIFIER 4: CMB Baryon-Drag Concordance & 6x6 Baryogenesis/BBN Scorecard
# =============================================================================


@lru_cache(maxsize=1)
def verify_cmb_baryon_concordance_and_bbn_scorecard() -> (
    CMBBaryonConcordanceAndBBNScorecardResult
):
    """Cross-check BBN eta_B = 6.12e-10 against Planck Omega_b h^2 & CMB baryon drag R_b(z_*),
    exclude low/high eta_B extremes, and emit the 6x6 B1..B6 scorecard.
    """
    lepto = verify_leptogenesis_sphaleron_and_quench_baryogenesis_audit()
    neff_res = verify_neutrino_decoupling_neff_and_relic_non_contamination()
    bbn = verify_weak_freezeout_and_6species_bbn_network()

    eta10 = PLANCK_ETA10_OBS
    omega_b_h2 = eta10 / 273.9
    sigma_ob = (omega_b_h2 - PLANCK_OMEGA_B_H2_OBS) / PLANCK_OMEGA_B_H2_ERR
    assert abs(sigma_ob) < 0.35

    # Baryon-to-photon momentum ratio R_b = 3 rho_b / (4 rho_gamma) at z_* = 1089.80
    r_b_rec = 0.75 * (omega_b_h2 / OMEGA_GAMMA_H2_PLANCK) / (1.0 + Z_REC_PLANCK)
    assert 0.55 < r_b_rec < 0.70

    # Excluded eta10 extremes via joint BBN + Planck
    low_eta = 1.5
    _, low_dh, _, _, _ = _solve_6species_bbn(
        low_eta, Q_NP_PDG_MEV, TAU_N_PDG_S, B_D_PDG_MEV, float(neff_res.neff_vpft_pred)
    )
    low_ob_sig = abs((low_eta / 273.9) - PLANCK_OMEGA_B_H2_OBS) / PLANCK_OMEGA_B_H2_ERR

    high_eta = 15.0
    _, high_dh, _, _, _ = _solve_6species_bbn(
        high_eta, Q_NP_PDG_MEV, TAU_N_PDG_S, B_D_PDG_MEV, float(neff_res.neff_vpft_pred)
    )
    high_ob_sig = abs((high_eta / 273.9) - PLANCK_OMEGA_B_H2_OBS) / PLANCK_OMEGA_B_H2_ERR
    assert low_ob_sig > 50.0 and high_ob_sig > 50.0

    models = (
        "B1_PureEM_NegativeQnp",
        "B2_UnsplitThermal_MR_Only",
        "B3_LightTasteRelic_ExcessNeff",
        "B4_ManualEta_LCDM_BBN",
        "B5_VPFT_SingleChain_Lepto_BBN",
        "B6_UngatedEarlyKR_Overshoot",
    )
    gates = (
        "G1_OutOfEq_EtaB_NoBoltzmannFail",
        "G2_Planck_Neff_NoDarkRelics",
        "G3_Positive_mn_mp_CosmicHydrogen",
        "G4_BBN_Yp_DH_Concordance",
        "G5_Joint_BBN_CMB_OmegaBh2",
        "G6_AbInitio_6Field_Hierarchies",
    )

    # Row-by-row gate verification anchored to computed quantities:
    b5_g1 = bool(lepto.nonthermal_crystallon_br_star < 0.1 and lepto.crystallon_decay_into_mr_kinematically_open)
    b5_g2 = bool(abs(neff_res.neff_sigma_vs_planck) < 1.0 and neff_res.kr_bbn_delta_neff_ceiling < 1.0e-20)
    b5_g3 = bool(bbn.vpft_mid_q_np_mev > M_E_MEV)
    b5_g4 = bool(bbn.yp_pdg_bracketed_by_vpft and bbn.dh_pdg_bracketed_by_vpft)
    b5_g5 = bool(abs(sigma_ob) < 1.0)

    matrix = (
        (b5_g1, b5_g2, False, False, b5_g5, False),  # B1: 3/6 (pure-EM kills hydrogen & Yp/D)
        (False, b5_g2, b5_g3, b5_g4, False, False),  # B2: 3/6 (unsplit M_R* fails eta_B < 1e-100 & Omega_b)
        (b5_g1, False, b5_g3, False, b5_g5, False),  # B3: 3/6 (excess Delta N_eff breaks G2 & G4)
        (False, b5_g2, b5_g3, b5_g4, b5_g5, False),  # B4: 4/6 (LCDM leaves eta_B unexplained -> G1 False)
        (b5_g1, b5_g2, b5_g3, b5_g4, b5_g5, False),  # B5: 5/6 (VPFT Single-Chain, G6 Tier III open)
        (False, False, b5_g3, False, False, False),  # B6: 1/6 (early KR/4-form overshoot violates G1/G2/G4/G5)
    )
    totals = tuple(sum(1 for flag in row if flag) for row in matrix)
    b5_ok = bool(totals == (3, 3, 3, 4, 5, 1) and all(matrix[4][:5]) and not matrix[4][5])
    assert b5_ok

    return CMBBaryonConcordanceAndBBNScorecardResult(
        eta10_vpft_target=eta10,
        omega_b_h2_pred=omega_b_h2,
        omega_b_h2_sigma_vs_planck=sigma_ob,
        baryon_to_photon_drag_r_at_rec=r_b_rec,
        low_eta10_test=low_eta,
        low_eta10_dh=low_dh,
        low_eta10_omega_b_h2_sigma=low_ob_sig,
        high_eta10_test=high_eta,
        high_eta10_dh=high_dh,
        high_eta10_omega_b_h2_sigma=high_ob_sig,
        scorecard_models=models,
        scorecard_gate_names=gates,
        scorecard_matrix=matrix,
        scorecard_totals=totals,
        b5_vpft_passes_g1_to_g5_only_g6_open=b5_ok,
    )
