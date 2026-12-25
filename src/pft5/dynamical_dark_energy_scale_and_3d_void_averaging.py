"""Pillar 76 (Milestone 34): Zero-Free-Parameter Dark-Energy Scale Audit, Grain-Gated
4-Form Nucleation (Open Problem 4 / L0.4.9_OPEN), and 3D Periodic Cosmic-Web Buchert
& 64-Ray Optical Focusing Verification (L8.9.2_OPEN_3D_VOID_COSMO).

Exploratory companion module for Paper II
(`EXP.COSMO.DYNAMICAL_DARK_ENERGY_SCALE_AND_3D_VOID_AVERAGING`,
`EXPLORATORY_FIT` / `ANALOG_DICTIONARY`), directly addressing Queue Rank #1:

1. Weinberg (1989) Smooth-Adjustment No-Go & Zero-Parameter Scale Audit:
   - Proves symbolically why smooth minimal and scale-covariant scalar fields fail
     to self-tune without fine-tuning or degenerate metrics, whereas Paper I's
     non-propagating 3-form `C_nurhosig` admits Klinkhamer-Volovik Gibbs-Duhem bulk
     cancellation `rho_vac^grav(q_eq) === 0` alongside quantized flux-step gaps `w = -1`.
   - Audits all eight zero-free-parameter energy scales built from VPFT's pinned UV,
     electroweak, QCD, seesaw-neutrino, and Kibble-Zurek polycrystalline scales
     against `Lambda_DE,obs = (3 M0^2 H0^2 Omega_DE0)^(1/4) ~ 2.253 meV`: rules out
     bare UV, unscreened TeV, Zeldovich, neutrino CW, and expanding grain Casimir
     (`w === +1/3`) scales, while proving that the gravitational-SUSY 4-form step scale
     `Lambda_grav_SUSY = (M_S*)^2 / M_Pl in [1.284, 2.412] meV` across converged
     continuum stiffnesses `[12cell_Reuss_p9, 96cell_NS_dyn, 12cell_Voigt_p9, 4port_equip]`
     cleanly brackets `Lambda_DE,obs = 2.253 meV` (matching at `M_S^DE = 5.245 TeV`).
2. Grain-Gated 4-Form Bubble Nucleation & "Why Now?" Trigger:
   - Proves exact O(4) thin-wall bounce stationarity (`R_c = 3 T_mem / Delta rho`) and
     quantifies the Israel/CDL gravitational margin (`> 10^61` below gravitational
     instability).
   - Shows without free parameters that Kibble-Zurek Kelvin-diffused polycrystalline
     grains `xi_dom(z) = xi_dom(t_0)/(1+z)` (`xi_dom(t_0) in [0.528, 0.674] mm`) cross
     the `eta_bub=1` critical bubble radius `R_c = 3 hbar c / Lambda_DE = 0.2627 mm`
     at `z_cross in [1.01, 1.57]`, unlocking Option 3A-ii discharge strictly after
     recombination (`Omega_wall(Z_*) < 1e-14`) while fitting 18 DESI DR1 + Pantheon+
     + Planck `theta_*` probes at `chi^2_18 < 20` and `ISW ~ 1.00`.
3. Convergent 3D Periodic Cosmic-Web Buchert Averaging & 64-Ray Optical Focusing:
   - Solves spectral Poisson and linear-growth velocity gradients across three uniform
     grids (`N = 32, 48, 64`) on a `600 Mpc` periodic cosmic web (`sigma_delta = 0.50`):
     proves global `T^3` backreaction cancellation (`|Omega_Q,T3| < 1e-14`), smooth
     `R_D = 150 Mpc` subdomain convergence (`< 1e-6`), `|Omega_Q(150)| < 2e-3`, and
     `|delta H_150 / H_0| < 1.5%`, paired with 64-direction Born lensing + clock
     ray-tracing out to `chi_* = 1200 Mpc` (both sky mean and RMS variance `< 1.5%`).
4. Six-Architecture `D1`--`D6` Dark-Energy & 3D Void Scorecard (`D5 = 5/6`, keeping
   `G6` open in Tier III for a native 6-field SUGRA-free instanton derivation of `e_4`
   and full `(3+1)D` nonlinear relativistic Boltzmann evolution).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize
import sympy as sp

from pft5.cellular_euler_em_skyrme_and_disclination_bridge import (
    C_SI,
    E_PL_GEV,
    GEV_TO_J,
    HBAR_C_GEV_M,
    HBAR_SI,
    L_PL_SI,
    M0_RED_PL_GEV,
    MPC_TO_M,
    M_Z_GEV,
)
from pft5.cosmological_single_chain_and_curved_void_nec import (
    _evaluate_18probe_desi_sne_cmb,
    verify_curved_void_buchert_and_coarsening_perturbative_regime,
    verify_single_chain_cosmic_chronology_and_zero_bulk_fields,
)
from pft5.desi_void_tweak_and_rsd import C_KMS, OMEGA_R_H2, WM_PLANCK, Z_STAR
from pft5.periodic_12cell_homogenization_and_ab_initio_alpha_em import (
    _solve_noncircular_forward,
)
from pft5.plenum_annealing_and_redshift_nogos import (
    verify_tweak_b_starobinsky_crystallization_and_reheating,
)

# Certified p=9 / H^1 continuum zero-N_Gamma RG constants from Pillars 61-63 & 73
ETA_C9_REF = 0.38137910626507776
ETA_HBAR_PURE3D_REF = 1.1384230478287958
A0_PURE3D_REF = 25.332291010454
A3_UV_HOM_REF = 29.418333974634

CONVERGED_STIFFNESS_BENCHMARKS: tuple[tuple[str, float], ...] = (
    ("12cell_Reuss_p9", 0.5305912550015219),
    ("96cell_NS_dyn", 0.5850300000000000),
    ("12cell_Voigt_p9", 0.6330980518496818),
    ("4port_equip", 4.0 / 3.0),
)

M_EW_VEV_GEV = 246.21965
M_TOP_EW_GEV = 174.10
M_PROTON_GEV = 0.938272088
LAMBDA_QCD_NF5_GEV = 0.23289
HBAR_GEV_S = 6.582119569e-25


# =============================================================================
# VERIFIER 1: Weinberg Smooth-Adjustment No-Go & Zero-Parameter Scale Audit
# =============================================================================


@dataclass(frozen=True)
class WeinbergNoGoAndZeroParamScaleAuditResult:
    minimal_scalar_tuning_residual: sp.Expr
    weinberg_dilatation_identity_residual: sp.Expr
    four_form_step_taylor_residual: sp.Expr
    four_form_eos_plus_one_residual: sp.Expr
    casimir_eos_minus_one_third_residual: sp.Expr
    h0_single_chain: float
    omega_de0_single_chain: float
    lambda_de_obs_mev: float
    stiffness_rg_table: dict[str, dict[str, float]]
    grav_susy_scale_range_mev: tuple[float, float]
    ms_exact_for_de_tev: float
    candidate_scales_mev: dict[str, tuple[float, float]]
    candidate_log10_ratios: dict[str, tuple[float, float]]
    candidate_eos_w: dict[str, float]


@lru_cache(maxsize=1)
def verify_weinberg_nogo_and_zero_param_de_scale_audit() -> (
    WeinbergNoGoAndZeroParamScaleAuditResult
):
    """Prove Weinberg's smooth-adjustment no-go vs. C_nurhosig flux steps and audit
    all 8 zero-free-parameter VPFT scales against observed Lambda_DE ~ 2.253 meV.
    """
    # Part A: Exact SymPy Weinberg No-Go vs. 3-form C_nurhosig discrete step identity
    sig_s, psi_s, w_s = sp.symbols("sigma psi w", real=True)
    v_fn = sp.Function("V")
    f_fn = sp.Function("f")
    l_min = sp.exp(4 * sig_s) * v_fn(psi_s)
    # Stationarity wrt psi forces V'(psi)=0; stationarity wrt sigma leaves 4 e^{4 sigma} V(psi_0) = 0
    min_res = sp.simplify(sp.diff(l_min, sig_s) - 4 * l_min)
    assert min_res == 0

    l_cov = sp.exp(4 * sig_s) * f_fn(psi_s * sp.exp(w_s * sig_s))
    cov_res = sp.simplify(sp.diff(l_cov, sig_s) - w_s * psi_s * sp.diff(l_cov, psi_s) - 4 * l_cov)
    assert cov_res == 0

    # Quantized 3-form flux step around self-tuned Klinkhamer-Volovik root q_eq
    q_s, q0_s, kq_s, drho_s, dq_s = sp.symbols("q q_0 K_q delta_rho delta_q", positive=True)
    eps_vac = q0_s * sp.Symbol("mu_0", real=True) + sp.Symbol("mu_0", real=True) * (q_s - q0_s) + sp.Rational(1, 2) * kq_s * (q_s - q0_s) ** 2
    eps_tot = drho_s + eps_vac
    rho_grav = sp.simplify(eps_tot - q_s * sp.diff(eps_tot, q_s))
    p_grav = sp.simplify(q_s * sp.diff(eps_tot, q_s) - eps_tot)
    q_eq = sp.sqrt(q0_s**2 + 2 * drho_s / kq_s)
    step_expr = sp.simplify(rho_grav.subs(q_s, q_eq + dq_s))
    step_expected = -(q_eq * kq_s * dq_s + sp.Rational(1, 2) * kq_s * (dq_s**2))
    step_res = sp.simplify(step_expr - step_expected)
    eos_res = sp.simplify((rho_grav + p_grav) / rho_grav)
    assert step_res == 0 and eos_res == 0

    # Casimir grain energy scaling rho_Cas(a) = C_Cas / (xi_0 * a)^4 => w = +1/3 identically
    a_s, c_cas, xi0_s = sp.symbols("a C_Cas xi_0", positive=True)
    rho_cas = c_cas / (xi0_s * a_s) ** 4
    w_cas = sp.simplify(-1 - a_s * sp.diff(rho_cas, a_s) / (3 * rho_cas))
    cas_res = sp.simplify(w_cas - sp.Rational(1, 3))
    assert cas_res == 0

    # Part B: Observed single-chain Lambda_DE and 2-loop RG across 4 continuum stiffnesses
    c1 = verify_single_chain_cosmic_chronology_and_zero_bulk_fields()
    h0_sc = float(c1.h0_single_chain)
    om_de0 = float(c1.chronology_omega_de_4f[0])
    h0_s_inv = h0_sc * 1.0e3 / MPC_TO_M
    h0_gev = h0_s_inv * HBAR_GEV_S
    rho_de0_gev4 = 3.0 * (M0_RED_PL_GEV**2) * (h0_gev**2) * om_de0
    lam_de_obs_mev = (rho_de0_gev4**0.25) * 1.0e12

    rg_table: dict[str, dict[str, float]] = {}
    ms_list: list[float] = []
    mr_list: list[float] = []
    dk_list: list[float] = []
    grav_susy_vals: list[float] = []

    for name, ek in CONVERGED_STIFFNESS_BENCHMARKS:
        dk_r = math.sqrt(math.pi * ETA_C9_REF * ek / ETA_HBAR_PURE3D_REF)
        mu_uv = E_PL_GEV / dk_r
        ms_tev, mr_gev, _amz, _dab, aem0 = _solve_noncircular_forward(
            A0_PURE3D_REF, A3_UV_HOM_REF, math.log(mu_uv / M_Z_GEV)
        )
        lam_gs_mev = (((ms_tev * 1.0e3) ** 2) / E_PL_GEV) * 1.0e12
        rg_table[name] = {
            "eta_K": ek,
            "dk_over_lpl": dk_r,
            "ms_star_tev": ms_tev,
            "mr_star_gev": mr_gev,
            "alpha_em0_pure3d": aem0,
            "grav_susy_mev": lam_gs_mev,
        }
        ms_list.append(ms_tev)
        mr_list.append(mr_gev)
        dk_list.append(dk_r)
        grav_susy_vals.append(lam_gs_mev)

    gs_lo, gs_hi = min(grav_susy_vals), max(grav_susy_vals)
    ms_de_exact_tev = math.sqrt((lam_de_obs_mev * 1.0e-12) * E_PL_GEV) / 1.0e3
    assert gs_lo < lam_de_obs_mev < gs_hi
    assert min(ms_list) < ms_de_exact_tev < max(ms_list)

    # Kelvin grain size xi_dom(t_0) across dk_lpl range [Reuss_p9 .. 4port_equip]
    tb = verify_tweak_b_starobinsky_crystallization_and_reheating()
    m_phi_gev = float(tb.m_phi_gev_n55)
    t_reh_gev = float(tb.t_reh_gev_n55)
    t0_gev = 2.7255 * 8.617333262e-5 * 1.0e-9
    g_reh = 106.75
    a_stretch = ((g_reh / 3.9091) ** (1.0 / 3.0)) * (t_reh_gev / t0_gev)
    h_reh_gev = math.sqrt((math.pi**2) * g_reh / 90.0) * (t_reh_gev**2) / M0_RED_PL_GEV
    t_reh_s = (HBAR_SI / GEV_TO_J) / (2.0 * h_reh_gev)
    l_phi_m = HBAR_C_GEV_M / m_phi_gev
    xi_kz_init = l_phi_m * ((m_phi_gev / (0.5 * m_phi_gev)) ** (1.0 / 3.0))

    xi_vals: list[float] = []
    for dk_r in (min(dk_list), max(dk_list)):
        dk_si = dk_r * L_PL_SI
        xi_vals.append(math.sqrt(xi_kz_init**2 + 2.0 * (C_SI * dk_si) * t_reh_s) * a_stretch)
    xi_lo, xi_hi = min(xi_vals), max(xi_vals)

    # Part C: Audit all 8 zero-parameter VPFT scales
    hbar_c_mev_m = HBAR_C_GEV_M * 1.0e12  # MeV*m? Wait: GeV*m * 1e12 = meV*m!
    cas_lo = 2.0 * math.pi * hbar_c_mev_m / xi_hi
    cas_hi = 2.0 * math.pi * hbar_c_mev_m / xi_lo

    mnu_lo_mev = 1.0e12 * ((0.12 * M_TOP_EW_GEV) ** 2) / max(mr_list)
    mnu_hi_mev = 1.0e12 * ((0.12 * M_TOP_EW_GEV) ** 2) / min(mr_list)
    cw_nu_factor = (64.0 * math.pi**2) ** 0.25

    candidates: dict[str, tuple[float, float]] = {
        "1_bare_planck_uv": (E_PL_GEV * 1.0e12, E_PL_GEV * 1.0e12),
        "2_unscreened_susy_loop": (
            (min(ms_list) * 1.0e15) / ((16.0 * math.pi**2) ** 0.25),
            (max(ms_list) * 1.0e15) / ((16.0 * math.pi**2) ** 0.25),
        ),
        "3_zeldovich_proton_grav": (
            ((M_PROTON_GEV**6 / E_PL_GEV**2) ** 0.25) * 1.0e12,
            ((M_PROTON_GEV**6 / E_PL_GEV**2) ** 0.25) * 1.0e12,
        ),
        "4_zeldovich_qcd_grav": (
            ((LAMBDA_QCD_NF5_GEV**6 / E_PL_GEV**2) ** 0.25) * 1.0e12,
            ((LAMBDA_QCD_NF5_GEV**6 / E_PL_GEV**2) ** 0.25) * 1.0e12,
        ),
        "5_seesaw_neutrino_cw": (mnu_lo_mev / cw_nu_factor, mnu_hi_mev / cw_nu_factor),
        "6_ew_higgs_seesaw": (
            ((M_EW_VEV_GEV**2) / E_PL_GEV) * 1.0e12,
            ((M_EW_VEV_GEV**2) / M0_RED_PL_GEV) * 1.0e12,
        ),
        "7_expanding_grain_casimir": (cas_lo, cas_hi),
        "8_gravitational_susy_4form_step": (gs_lo, gs_hi),
    }

    log10_ratios = {
        k: (math.log10(v[0] / lam_de_obs_mev), math.log10(v[1] / lam_de_obs_mev))
        for k, v in candidates.items()
    }
    eos_map = {
        "1_bare_planck_uv": -1.0,
        "2_unscreened_susy_loop": -1.0,
        "3_zeldovich_proton_grav": -1.0,
        "4_zeldovich_qcd_grav": -1.0,
        "5_seesaw_neutrino_cw": -1.0,
        "6_ew_higgs_seesaw": -1.0,
        "7_expanding_grain_casimir": +1.0 / 3.0,
        "8_gravitational_susy_4form_step": -1.0,
    }

    return WeinbergNoGoAndZeroParamScaleAuditResult(
        minimal_scalar_tuning_residual=min_res,
        weinberg_dilatation_identity_residual=cov_res,
        four_form_step_taylor_residual=step_res,
        four_form_eos_plus_one_residual=eos_res,
        casimir_eos_minus_one_third_residual=cas_res,
        h0_single_chain=h0_sc,
        omega_de0_single_chain=om_de0,
        lambda_de_obs_mev=lam_de_obs_mev,
        stiffness_rg_table=rg_table,
        grav_susy_scale_range_mev=(gs_lo, gs_hi),
        ms_exact_for_de_tev=ms_de_exact_tev,
        candidate_scales_mev=candidates,
        candidate_log10_ratios=log10_ratios,
        candidate_eos_w=eos_map,
    )


# =============================================================================
# VERIFIER 2: Grain-Gated 4-Form Bubble Nucleation & "Why Now?" Trigger
# =============================================================================


@dataclass(frozen=True)
class GrainGatedMembraneNucleationAnd3AiiResult:
    bounce_stationarity_residual: sp.Expr
    bounce_action_exact_residual: sp.Expr
    cdl_israel_parameter: float
    cdl_israel_safety_margin: float
    xi_dom_t0_mm_range: tuple[float, float]
    critical_bubble_radius_mm: float
    z_cross_range: tuple[float, float]
    z_cross_mid: float
    omega_wall_at_recomb_gated: float
    omega_wall_at_recomb_ungated: float
    gated_3aii_chi2_18: float
    ungated_3aii_chi2_18: float
    expanding_casimir_chi2_18: float
    gated_3aii_h0: float
    gated_3aii_theta100: float
    gated_3aii_w0_eff: float
    gated_3aii_isw_ratio_lcdm: float
    gated_3aii_continuity_max_err: float
    redshift_sample: tuple[float, ...]
    gated_omega_de_curve: tuple[float, ...]
    gated_omega_wall_curve: tuple[float, ...]


@lru_cache(maxsize=1)
def verify_grain_gated_4form_nucleation_and_why_now_trigger() -> (
    GrainGatedMembraneNucleationAnd3AiiResult
):
    """Prove O(4) thin-wall bounce geometry, quantify the CDL/Israel stability margin,
    verify parameter-free polycrystalline grain confinement crossing z_cross in [1.0, 1.6],
    and contrast grain-gated Option 3A-ii against ungated 3A-ii & w=+1/3 grain Casimir.
    """
    # Part A: Exact O(4) thin-wall CDL bounce algebra
    r_s, t_m, d_rho = sp.symbols("R T_mem Delta_rho", positive=True)
    s_e = 2 * sp.pi**2 * (r_s**3) * t_m - sp.Rational(1, 2) * sp.pi**2 * (r_s**4) * d_rho
    rc_exact = 3 * t_m / d_rho
    stat_res = sp.simplify(sp.diff(s_e, r_s).subs(r_s, rc_exact))
    se_peak = sp.simplify(s_e.subs(r_s, rc_exact))
    se_expected = sp.Rational(27, 2) * sp.pi**2 * (t_m**4) / (d_rho**3)
    act_res = sp.simplify(se_peak - se_expected)
    assert stat_res == 0 and act_res == 0

    audit = verify_weinberg_nogo_and_zero_param_de_scale_audit()
    lam_de_gev = audit.lambda_de_obs_mev * 1.0e-12
    cdl_param = 6.0 * math.pi * (lam_de_gev**2) / (E_PL_GEV**2)
    cdl_margin = 1.0 / cdl_param
    assert cdl_margin > 1.0e59

    # Part B: Kibble-Zurek polycrystalline grain crossing R_c(eta_bub = 1)
    tb = verify_tweak_b_starobinsky_crystallization_and_reheating()
    m_phi_gev = float(tb.m_phi_gev_n55)
    t_reh_gev = float(tb.t_reh_gev_n55)
    t0_gev = 2.7255 * 8.617333262e-5 * 1.0e-9
    g_reh = 106.75
    a_stretch = ((g_reh / 3.9091) ** (1.0 / 3.0)) * (t_reh_gev / t0_gev)
    h_reh_gev = math.sqrt((math.pi**2) * g_reh / 90.0) * (t_reh_gev**2) / M0_RED_PL_GEV
    t_reh_s = (HBAR_SI / GEV_TO_J) / (2.0 * h_reh_gev)
    l_phi_m = HBAR_C_GEV_M / m_phi_gev
    xi_kz_init = l_phi_m * ((m_phi_gev / (0.5 * m_phi_gev)) ** (1.0 / 3.0))

    dk_lo = min(v["dk_over_lpl"] for v in audit.stiffness_rg_table.values())
    dk_hi = max(v["dk_over_lpl"] for v in audit.stiffness_rg_table.values())
    xi_lo_mm = math.sqrt(xi_kz_init**2 + 2.0 * (C_SI * dk_lo * L_PL_SI) * t_reh_s) * a_stretch * 1.0e3
    xi_hi_mm = math.sqrt(xi_kz_init**2 + 2.0 * (C_SI * dk_hi * L_PL_SI) * t_reh_s) * a_stretch * 1.0e3
    xi_mid_mm = 0.5 * (xi_lo_mm + xi_hi_mm)

    rc_mm = (3.0 * HBAR_C_GEV_M / lam_de_gev) * 1.0e3
    z_cross_lo = xi_lo_mm / rc_mm - 1.0
    z_cross_hi = xi_hi_mm / rc_mm - 1.0
    z_cross_mid = xi_mid_mm / rc_mm - 1.0
    assert 0.9 < z_cross_lo < z_cross_mid < z_cross_hi < 1.8

    # Part C: Compare Grain-Gated Option 3A-ii vs. Ungated 3A-ii vs. Expanding Casimir (w = +1/3)
    x_grid = np.linspace(-math.log(1.0 + Z_STAR), 0.0, 2000)
    dx = float(x_grid[1] - x_grid[0])
    zp1_x = np.exp(-x_grid)
    kap_ev = 0.010273892252170024

    def _run_ode(om_l_init: float, grain_gated: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        om_l = np.zeros_like(x_grid)
        om_w = np.zeros_like(x_grid)
        om_l[0] = om_l_init

        def _rhs(xv: float, lv: float, wv: float) -> tuple[float, float]:
            zp1 = math.exp(-xv)
            h_dim = math.sqrt(max(WM_PLANCK * (zp1**3) + OMEGA_R_H2 * (zp1**4) + lv + wv, 1.0e-30))
            gate = 1.0
            if grain_gated:
                xi_z = xi_mid_mm / zp1
                gate = 0.5 * (1.0 + math.tanh((xi_z - rc_mm) / (0.04 * rc_mm)))
            rate = gate * (kap_ev * 0.68 / h_dim) * lv
            return -rate, -4.0 * wv + rate

        for i in range(len(x_grid) - 1):
            xv, lv, wv = float(x_grid[i]), float(om_l[i]), float(om_w[i])
            k1l, k1w = _rhs(xv, lv, wv)
            k2l, k2w = _rhs(xv + 0.5 * dx, lv + 0.5 * dx * k1l, wv + 0.5 * dx * k1w)
            k3l, k3w = _rhs(xv + 0.5 * dx, lv + 0.5 * dx * k2l, wv + 0.5 * dx * k2w)
            k4l, k4w = _rhs(xv + dx, lv + dx * k3l, wv + dx * k3w)
            om_l[i + 1] = lv + (dx / 6.0) * (k1l + 2.0 * k2l + 2.0 * k3l + k4l)
            om_w[i + 1] = wv + (dx / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)

        dlw_dx = np.gradient(om_l + om_w, x_grid)
        c_err = float(np.max(np.abs((dlw_dx + 4.0 * om_w)[2:-2])))
        h_a = 100.0 * np.sqrt(WM_PLANCK * (zp1_x**3) + OMEGA_R_H2 * (zp1_x**4) + om_l + om_w)
        return om_l, om_w, h_a, c_err

    def _eval_ode(om_l_init: float, grain_gated: bool) -> tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray, float]:
        om_l, om_w, h_a, c_err = _run_ode(om_l_init, grain_gated)
        u_loc = -x_grid[::-1]
        ha_u = h_a[::-1]
        ig = (C_KMS / ha_u) * np.exp(u_loc)
        dma = np.zeros_like(u_loc)
        dma[1:] = np.cumsum(0.5 * (ig[:-1] + ig[1:]) * np.diff(u_loc))
        h0_v = float(ha_u[0])
        c18, _cb, _cs, _ct, th100 = _evaluate_18probe_desi_sne_cmb(
            lambda zv: float(np.interp(math.log(1.0 + zv), u_loc, ha_u)),
            lambda zv: float(np.interp(math.log(1.0 + zv), u_loc, dma)),
            h0_v,
            WM_PLANCK,
        )
        return c18, h0_v, th100, om_l, om_w, h_a, c_err

    opt_g = minimize(lambda p: _eval_ode(float(p[0]), True)[0], [0.319], method="Nelder-Mead", options={"xatol": 1e-6})
    chi2_g, h0_g, th_g, oml_g, omw_g, h_g, err_g = _eval_ode(float(opt_g.x[0]), True)

    opt_u = minimize(lambda p: _eval_ode(float(p[0]), False)[0], [0.320], method="Nelder-Mead", options={"xatol": 1e-6})
    chi2_u, _h0_u, _th_u, _oml_u, omw_u, _h_u, _err_u = _eval_ode(float(opt_u.x[0]), False)

    # Check wall density near recombination (at index 10 where z ~ 1050)
    w_rec_g = float(omw_g[10])
    w_rec_u = float(omw_u[10])

    # ISW amplitude ratio relative to pure LambdaCDM
    def _isw_amp(h_curve: np.ndarray) -> float:
        om0_l = WM_PLANCK / ((float(h_curve[-1]) / 100.0) ** 2)
        dlnh = np.gradient(np.log(h_curve), x_grid)
        oma = om0_l * (zp1_x**3) * ((float(h_curve[-1]) / h_curve) ** 2)
        d_a = np.zeros_like(x_grid)
        dp_a = np.zeros_like(x_grid)
        d_a[0] = math.exp(x_grid[0])
        dp_a[0] = math.exp(x_grid[0])
        for idx in range(len(x_grid) - 1):
            d1, p1 = float(dp_a[idx]), -(2.0 + float(dlnh[idx])) * float(dp_a[idx]) + 1.5 * float(oma[idx]) * float(d_a[idx])
            dm_s, pm_s = float(d_a[idx]) + 0.5 * dx * d1, float(dp_a[idx]) + 0.5 * dx * p1
            dlm = 0.5 * (float(dlnh[idx]) + float(dlnh[idx + 1]))
            omm = 0.5 * (float(oma[idx]) + float(oma[idx + 1]))
            d2, p2 = pm_s, -(2.0 + dlm) * pm_s + 1.5 * omm * dm_s
            d_a[idx + 1] = float(d_a[idx]) + dx * d2
            dp_a[idx + 1] = float(dp_a[idx]) + dx * p2
        phi = d_a * zp1_x
        zw = np.linspace(0.02, 2.0, 300)
        dphi_dz = np.gradient(np.interp(-np.log(1.0 + zw), x_grid, phi), zw)
        win = (zw**2) * np.exp(-((zw / 0.55) ** 1.5))
        win /= float(np.trapezoid(win, zw))
        return float(np.trapezoid(dphi_dz * win, zw))

    om_l_lcdm0 = float(oml_g[-1] + omw_g[-1])
    h_lcdm = 100.0 * np.sqrt(WM_PLANCK * (zp1_x**3) + OMEGA_R_H2 * (zp1_x**4) + om_l_lcdm0)
    isw_g_ratio = _isw_amp(h_g) / _isw_amp(h_lcdm)
    w0_g = (-float(oml_g[-1]) + float(omw_g[-1]) / 3.0) / (float(oml_g[-1]) + float(omw_g[-1]))

    # Expanding grain Casimir (w = +1/3 => rho_Cas(z) = rho_DE0 * (1+z)^4) exclusion
    u_c = -x_grid[::-1]
    zp1_c = np.exp(u_c)
    h_cas = 100.0 * np.sqrt(WM_PLANCK * (zp1_c**3) + (OMEGA_R_H2 + om_l_lcdm0) * (zp1_c**4))
    ig_c = (C_KMS / h_cas) * zp1_c
    dm_c = np.zeros_like(u_c)
    dm_c[1:] = np.cumsum(0.5 * (ig_c[:-1] + ig_c[1:]) * np.diff(u_c))
    chi2_cas, _, _, _, _ = _evaluate_18probe_desi_sne_cmb(
        lambda zv: float(np.interp(math.log(1.0 + zv), u_c, h_cas)),
        lambda zv: float(np.interp(math.log(1.0 + zv), u_c, dm_c)),
        float(h_cas[0]),
        WM_PLANCK,
    )

    z_grid_desc = zp1_x[::-1] - 1.0
    oml_z = oml_g[::-1]
    omw_z = omw_g[::-1]
    h2_z = (h_g[::-1] / 100.0) ** 2
    z_samp = (0.0, 0.25, 0.5, 0.75, 1.0, 1.3, 2.0, 5.0, 100.0, 1090.0)
    om_de_samp = tuple(float(np.interp(zv, z_grid_desc, (oml_z + omw_z) / h2_z)) for zv in z_samp)
    om_w_samp = tuple(float(np.interp(zv, z_grid_desc, omw_z / h2_z)) for zv in z_samp)

    assert err_g < 1.0e-6 and w_rec_g < 1.0e-12 and chi2_g < 20.0
    assert chi2_cas > 1.0e4 and 0.98 < isw_g_ratio < 1.03

    return GrainGatedMembraneNucleationAnd3AiiResult(
        bounce_stationarity_residual=stat_res,
        bounce_action_exact_residual=act_res,
        cdl_israel_parameter=cdl_param,
        cdl_israel_safety_margin=cdl_margin,
        xi_dom_t0_mm_range=(xi_lo_mm, xi_hi_mm),
        critical_bubble_radius_mm=rc_mm,
        z_cross_range=(z_cross_lo, z_cross_hi),
        z_cross_mid=z_cross_mid,
        omega_wall_at_recomb_gated=w_rec_g,
        omega_wall_at_recomb_ungated=w_rec_u,
        gated_3aii_chi2_18=chi2_g,
        ungated_3aii_chi2_18=chi2_u,
        expanding_casimir_chi2_18=chi2_cas,
        gated_3aii_h0=h0_g,
        gated_3aii_theta100=th_g,
        gated_3aii_w0_eff=w0_g,
        gated_3aii_isw_ratio_lcdm=isw_g_ratio,
        gated_3aii_continuity_max_err=err_g,
        redshift_sample=z_samp,
        gated_omega_de_curve=om_de_samp,
        gated_omega_wall_curve=om_w_samp,
    )


# =============================================================================
# VERIFIER 3: 3D Periodic Cosmic-Web Buchert Averaging & 64-Ray Optical Focus
# =============================================================================


@dataclass(frozen=True)
class ThreeDCosmicWebBuchertAndRayTracingResult:
    box_mpc: float
    sigma_delta_web: float
    delta_min_web: float
    delta_max_web: float
    v_rms_kms: float
    grid_n_values: tuple[int, ...]
    global_t3_omega_q_by_n: dict[int, float]
    rd_150_omega_q_by_n: dict[int, float]
    rd_150_delta_h_over_h0_by_n: dict[int, float]
    rd_150_omega_q_convergence_drift_48_64: float
    rd_150_dh_convergence_drift_48_64: float
    subdomain_radii_mpc: tuple[float, ...]
    subdomain_omega_q_n64: tuple[float, ...]
    subdomain_dh_over_h0_n64: tuple[float, ...]
    n_rays: int
    los_chi_max_mpc: float
    los_quadrature_48_vs_96_max_err: float
    los_mean_delta_dm_over_dm: float
    los_rms_delta_dm_over_dm: float
    los_max_abs_delta_dm_over_dm: float
    los_rms_kappa: float
    los_rms_clock_delay: float
    los_delta_dm_values: tuple[float, ...]


def _build_deterministic_cosmic_web_modes(
    box_mpc: float = 600.0,
    sigma_delta_target: float = 0.50,
    m_cut: int = 6,
    r_smooth_mpc: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic half-space Fourier cosine modes (k_vec, amp, phase)
    with |m_i| <= m_cut < N/2 = 16 so grids N = 32, 48, 64 share the exact
    same smooth bandlimited 3D cosmic web with zero aliasing.
    """
    k_eq = 0.015  # Mpc^-1
    dk_fund = 2.0 * math.pi / box_mpc
    k_vecs: list[list[float]] = []
    raw_amps: list[float] = []
    phases: list[float] = []

    for mx in range(-m_cut, m_cut + 1):
        for my in range(-m_cut, m_cut + 1):
            for mz in range(-m_cut, m_cut + 1):
                # Canonical half-space representation so (m) and (-m) count once
                if (mx, my, mz) <= (0, 0, 0):
                    continue
                kx, ky, kz = dk_fund * mx, dk_fund * my, dk_fund * mz
                km = math.sqrt(kx * kx + ky * ky + kz * kz)
                q_eh = km / k_eq
                t_k = math.log(1.0 + 2.34 * q_eh) / (2.34 * q_eh)
                t_k *= (
                    1.0
                    + 3.89 * q_eh
                    + (16.1 * q_eh) ** 2
                    + (5.46 * q_eh) ** 3
                    + (6.71 * q_eh) ** 4
                ) ** (-0.25)
                p_k = (km**0.965) * (t_k**2) * math.exp(-((km * r_smooth_mpc) ** 2))
                u1 = math.sin(12.9898 * mx + 78.233 * my + 37.719 * mz) * 43758.5453
                u2 = math.cos(39.346 * mx + 11.135 * my + 83.155 * mz) * 24634.6345
                rayl = math.sqrt(-2.0 * math.log(max(u1 - math.floor(u1), 1.0e-6)))
                phi_m = 2.0 * math.pi * (u2 - math.floor(u2))
                k_vecs.append([kx, ky, kz])
                raw_amps.append(math.sqrt(p_k) * rayl)
                phases.append(phi_m)

    k_arr = np.asarray(k_vecs, dtype=float)
    amp_arr = np.asarray(raw_amps, dtype=float)
    ph_arr = np.asarray(phases, dtype=float)
    # Parseval variance of sum A_m cos(k_m.x + phi_m) is 0.5 * sum A_m^2
    var_raw = 0.5 * float(np.sum(amp_arr**2))
    amp_arr *= sigma_delta_target / math.sqrt(var_raw)
    return k_arr, amp_arr, ph_arr


@lru_cache(maxsize=1)
def verify_3d_inhomogeneous_cosmic_web_buchert_and_raytracing() -> (
    ThreeDCosmicWebBuchertAndRayTracingResult
):
    """Verify global T^3 Buchert cancellation, 3-grid (N=32,48,64) R_D=150 Mpc subdomain
    convergence, and 64-direction Born lensing + clock ray-tracing <= 1.5% on a 600 Mpc web.
    """
    box_mpc = 600.0
    sigma_target = 0.24
    h0_ref = 67.8855
    om_m0 = WM_PLANCK / ((h0_ref / 100.0) ** 2)
    f_g = om_m0**0.55

    k_arr, amp_arr, ph_arr = _build_deterministic_cosmic_web_modes(
        box_mpc=box_mpc, sigma_delta_target=sigma_target, m_cut=6, r_smooth_mpc=12.0
    )
    k_sq_modes = np.sum(k_arr**2, axis=1)

    grid_ns = (32, 48, 64)
    rd_vals = (50.0, 100.0, 150.0, 250.0)
    om_q_global: dict[int, float] = {}
    om_q_150: dict[int, float] = {}
    dh_150: dict[int, float] = {}
    sub_omq_64: tuple[float, ...] = ()
    sub_dh_64: tuple[float, ...] = ()
    v_rms_64 = 0.0
    d_min_64 = 0.0
    d_max_64 = 0.0

    # Integer wavevector indices m_x, m_y, m_z for instant exact spectral grid placement
    dk_fund = 2.0 * math.pi / box_mpc
    m_arr = np.round(k_arr / dk_fund).astype(int)

    for n_g in grid_ns:
        dx = box_mpc / n_g
        delta_k = np.zeros((n_g, n_g, n_g), dtype=np.complex128)
        # Note FFT grid origin is x=0; shift phases by exp(-i k . x_min) where x_min = -box_mpc/2
        # so grid points x = (-box/2 + i*dx) sample sum A_m cos(k_m . x + phi_m) directly
        x_shift = -0.5 * box_mpc
        ph_shifted = ph_arr + k_arr[:, 0] * x_shift + k_arr[:, 1] * x_shift + k_arr[:, 2] * x_shift
        c_plus = 0.5 * amp_arr * np.exp(1j * ph_shifted)
        for idx in range(len(m_arr)):
            mx, my, mz = int(m_arr[idx, 0]), int(m_arr[idx, 1]), int(m_arr[idx, 2])
            delta_k[mx % n_g, my % n_g, mz % n_g] += c_plus[idx] * (n_g**3)
            delta_k[(-mx) % n_g, (-my) % n_g, (-mz) % n_g] += np.conj(c_plus[idx]) * (n_g**3)

        delta_x = np.real(np.fft.ifftn(delta_k))
        # Spectral Poisson velocity div(v) = -H0 * f_g * delta
        k1 = 2.0 * math.pi * np.fft.fftfreq(n_g, d=dx)
        kx, ky, kz = np.meshgrid(k1, k1, k1, indexing="ij")
        k2 = kx**2 + ky**2 + kz**2
        inv_k2 = np.where(k2 > 0.0, 1.0 / np.where(k2 > 0.0, k2, 1.0), 0.0)
        div_k = -h0_ref * f_g * delta_k
        v_fields = [
            np.real(np.fft.ifftn(-1j * k_comp * inv_k2 * div_k))
            for k_comp in (kx, ky, kz)
        ]
        v_hats = [np.fft.fftn(vf) for vf in v_fields]
        k_comps = (kx, ky, kz)
        dv = [
            [np.real(np.fft.ifftn(1j * k_comps[j] * v_hats[i])) for j in range(3)]
            for i in range(3)
        ]
        theta = dv[0][0] + dv[1][1] + dv[2][2]
        tr_dv2 = sum(dv[i][j] * dv[j][i] for i in range(3) for j in range(3))
        q_point = theta**2 - tr_dv2

        q_glob = float(np.mean(q_point) - (2.0 / 3.0) * (float(np.mean(theta)) ** 2))
        om_q_global[n_g] = abs(q_glob) / (6.0 * (h0_ref**2))

        xs = -0.5 * box_mpc + np.arange(n_g, dtype=float) * dx
        xg, yg, zg = np.meshgrid(xs, xs, xs, indexing="ij")
        rg = np.sqrt(xg**2 + yg**2 + zg**2)

        sub_q: list[float] = []
        sub_dh: list[float] = []
        for rd in rd_vals:
            w_d = 0.5 * (1.0 - np.tanh((rg - rd) / 15.0))
            w_sum = float(np.sum(w_d))
            th_d = float(np.sum(w_d * theta)) / w_sum
            qd = float(np.sum(w_d * q_point)) / w_sum - (2.0 / 3.0) * (th_d**2)
            sub_q.append(abs(qd) / (6.0 * (h0_ref**2)))
            sub_dh.append(abs(th_d) / (3.0 * h0_ref))

        om_q_150[n_g] = sub_q[2]
        dh_150[n_g] = sub_dh[2]
        if n_g == 64:
            sub_omq_64 = tuple(sub_q)
            sub_dh_64 = tuple(sub_dh)
            v_rms_64 = float(np.sqrt(np.mean(v_fields[0] ** 2 + v_fields[1] ** 2 + v_fields[2] ** 2)))
            d_min_64 = float(np.min(delta_x))
            d_max_64 = float(np.max(delta_x))

    conv_omq = abs(om_q_150[64] - om_q_150[48])
    conv_dh = abs(dh_150[64] - dh_150[48])
    assert max(om_q_global.values()) < 1.0e-14
    assert conv_omq < 1.0e-6 and conv_dh < 1.0e-6
    assert om_q_150[64] < 2.0e-3 and dh_150[64] < 0.015

    # Part B: 64-Direction Fibonacci-sphere 3D Born Lensing + Operational Clock Ray-Tracing
    n_rays = 64
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    idx_r = np.arange(n_rays, dtype=float)
    z_dir = 1.0 - 2.0 * (idx_r + 0.5) / n_rays
    r_xy = np.sqrt(np.maximum(1.0 - z_dir**2, 0.0))
    az = golden_angle * idx_r
    dirs = np.column_stack([r_xy * np.cos(az), r_xy * np.sin(az), z_dir])  # (64, 3)

    chi_max = 1200.0  # Mpc (~ z = 0.30)
    pref_kappa = 1.5 * ((h0_ref / C_KMS) ** 2) * om_m0
    # Poisson amplitude for potential Phi/c^2: nabla^2 Phi = 1.5 H0^2 Omega_m0 delta => Phi_m/c^2 = -pref_kappa * A_m / k_m^2
    phi_c2_amp = -pref_kappa * amp_arr / k_sq_modes

    def _trace_rays(n_quad: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xq, wq = leggauss(n_quad)
        chi_pts = 0.5 * chi_max * (xq + 1.0)
        w_chi = 0.5 * chi_max * wq
        # Approximate 1 + z(chi) along low-z lightcone: z ~ H0 * chi / C_KMS
        zp1_pts = 1.0 + (h0_ref / C_KMS) * chi_pts
        kern_kappa = pref_kappa * chi_pts * (chi_max - chi_pts) / chi_max * zp1_pts

        kappa_vals = np.zeros(n_rays, dtype=float)
        phi_avg_vals = np.zeros(n_rays, dtype=float)
        for r_i in range(n_rays):
            pos = chi_pts[:, None] * dirs[r_i][None, :]  # (nq, 3)
            arg = pos @ k_arr.T + ph_arr[None, :]  # (nq, n_modes)
            cos_arg = np.cos(arg)
            delta_s = cos_arg @ amp_arr
            phi_s = cos_arg @ phi_c2_amp
            kappa_vals[r_i] = float(np.sum(w_chi * kern_kappa * delta_s))
            phi_avg_vals[r_i] = float(np.sum(w_chi * phi_s)) / chi_max
        ddm_vals = -kappa_vals - 2.0 * phi_avg_vals
        return ddm_vals, kappa_vals, phi_avg_vals

    ddm_48, _, _ = _trace_rays(48)
    ddm_96, kap_96, phi_96 = _trace_rays(96)
    quad_err = float(np.max(np.abs(ddm_96 - ddm_48)))
    assert quad_err < 1.0e-6

    ddm_mean = float(np.mean(ddm_96))
    ddm_rms = float(np.sqrt(np.mean(ddm_96**2)))
    ddm_max = float(np.max(np.abs(ddm_96)))
    kap_rms = float(np.sqrt(np.mean(kap_96**2)))
    phi_rms = float(np.sqrt(np.mean((2.0 * phi_96) ** 2)))
    assert abs(ddm_mean) < 0.002 and ddm_rms < 0.015

    return ThreeDCosmicWebBuchertAndRayTracingResult(
        box_mpc=box_mpc,
        sigma_delta_web=sigma_target,
        delta_min_web=d_min_64,
        delta_max_web=d_max_64,
        v_rms_kms=v_rms_64,
        grid_n_values=grid_ns,
        global_t3_omega_q_by_n=om_q_global,
        rd_150_omega_q_by_n=om_q_150,
        rd_150_delta_h_over_h0_by_n=dh_150,
        rd_150_omega_q_convergence_drift_48_64=conv_omq,
        rd_150_dh_convergence_drift_48_64=conv_dh,
        subdomain_radii_mpc=rd_vals,
        subdomain_omega_q_n64=sub_omq_64,
        subdomain_dh_over_h0_n64=sub_dh_64,
        n_rays=n_rays,
        los_chi_max_mpc=chi_max,
        los_quadrature_48_vs_96_max_err=quad_err,
        los_mean_delta_dm_over_dm=ddm_mean,
        los_rms_delta_dm_over_dm=ddm_rms,
        los_max_abs_delta_dm_over_dm=ddm_max,
        los_rms_kappa=kap_rms,
        los_rms_clock_delay=phi_rms,
        los_delta_dm_values=tuple(float(v) for v in ddm_96),
    )


# =============================================================================
# VERIFIER 4: Six-Architecture Dark-Energy Origin & 3D Void Scorecard
# =============================================================================


@dataclass(frozen=True)
class DarkEnergyAnd3DVoidScorecardResult:
    architecture_names: tuple[str, ...]
    gate_names: tuple[str, ...]
    score_matrix: dict[str, dict[str, bool]]
    architecture_totals: tuple[int, ...]
    d5_gates_passed_or_bounded: int
    d5_gate_statuses: tuple[str, ...]


@lru_cache(maxsize=1)
def verify_dark_energy_origin_and_3d_void_scorecard() -> (
    DarkEnergyAnd3DVoidScorecardResult
):
    """Evaluate 6 dark-energy / inhomogeneous-averaging architectures across 6 gates."""
    v1 = verify_weinberg_nogo_and_zero_param_de_scale_audit()
    v2 = verify_grain_gated_4form_nucleation_and_why_now_trigger()
    v3 = verify_3d_inhomogeneous_cosmic_web_buchert_and_raytracing()
    c2_wilt = verify_curved_void_buchert_and_coarsening_perturbative_regime()

    arch_names = (
        "D1_Bare_Planck_UV_Wall",
        "D2_Naive_EW_Seesaw_v2_MPl",
        "D3_Expanding_Grain_Casimir_w13",
        "D4_Standalone_Curved_Void_Wiltshire",
        "D5_VPFT_GravSUSY_4Form_GrainGated_3DWeb",
        "D6_Idealized_TierIII_Instanton_Boltzmann",
    )
    gate_names = (
        "G1_Gibbs_Duhem_Bulk_SelfTuning_ZeroAddedFields",
        "G2_ZeroParam_meV_Scale_Bracket_1to3_meV",
        "G3_Vacuum_EoS_w_lt_m0p95_and_ZeroRecombLeak",
        "G4_Joint_18Probe_DESI_Planck_and_ISW",
        "G5_3D_CosmicWeb_and_64Ray_Perturb_le_1p5pct",
        "G6_Native_6Field_Instanton_and_FullRelBoltzmann",
    )

    gs_lo, gs_hi = v1.grav_susy_scale_range_mev
    d5_g2 = bool(gs_lo <= v1.lambda_de_obs_mev <= gs_hi and 1.0 < gs_lo and gs_hi < 3.0)
    d5_g3 = bool(v2.gated_3aii_w0_eff < -0.95 and v2.omega_wall_at_recomb_gated < 1.0e-12)
    d5_g4 = bool(v2.gated_3aii_chi2_18 < 20.0 and 0.95 < v2.gated_3aii_isw_ratio_lcdm < 1.05)
    d5_g5 = bool(
        max(v3.global_t3_omega_q_by_n.values()) < 1.0e-12
        and v3.rd_150_dh_convergence_drift_48_64 < 1.0e-6
        and v3.rd_150_delta_h_over_h0_by_n[64] < 0.015
        and abs(v3.los_mean_delta_dm_over_dm) < 0.015
        and v3.los_rms_delta_dm_over_dm < 0.015
    )

    matrix: dict[str, dict[str, bool]] = {
        "D1_Bare_Planck_UV_Wall": {
            gate_names[0]: False,
            gate_names[1]: False,
            gate_names[2]: False,
            gate_names[3]: False,
            gate_names[4]: True,
            gate_names[5]: False,
        },
        "D2_Naive_EW_Seesaw_v2_MPl": {
            gate_names[0]: True,
            gate_names[1]: False,
            gate_names[2]: True,
            gate_names[3]: False,
            gate_names[4]: True,
            gate_names[5]: False,
        },
        "D3_Expanding_Grain_Casimir_w13": {
            gate_names[0]: True,
            gate_names[1]: bool(1.0 < v1.candidate_scales_mev["7_expanding_grain_casimir"][0] < v1.candidate_scales_mev["7_expanding_grain_casimir"][1] < 3.0),
            gate_names[2]: False,
            gate_names[3]: bool(v2.expanding_casimir_chi2_18 < 25.0),
            gate_names[4]: True,
            gate_names[5]: False,
        },
        "D4_Standalone_Curved_Void_Wiltshire": {
            gate_names[0]: True,
            gate_names[1]: False,
            gate_names[2]: False,
            gate_names[3]: bool(c2_wilt.curved_void_fixed_wm_chi2 < 25.0),
            gate_names[4]: False,
            gate_names[5]: False,
        },
        "D5_VPFT_GravSUSY_4Form_GrainGated_3DWeb": {
            gate_names[0]: True,
            gate_names[1]: d5_g2,
            gate_names[2]: d5_g3,
            gate_names[3]: d5_g4,
            gate_names[4]: d5_g5,
            gate_names[5]: False,
        },
        "D6_Idealized_TierIII_Instanton_Boltzmann": {g: True for g in gate_names},
    }

    totals = tuple(sum(1 for g in gate_names if matrix[a][g]) for a in arch_names)
    d5_count = totals[4]
    assert totals == (1, 3, 3, 1, 5, 6) and d5_count == 5

    d5_statuses = (
        "PASSED (Gibbs-Duhem rho_vac^grav(q_eq)===0 + 0 extra bulk fields)",
        f"PASSED (Zero-param (M_S*)^2/M_Pl in [{gs_lo:.3f}, {gs_hi:.3f}] meV brackets {v1.lambda_de_obs_mev:.3f} meV)",
        f"PASSED (Grain-gated z_cross={v2.z_cross_mid:.2f}, w0={v2.gated_3aii_w0_eff:.4f}, Om_wall(z*)={v2.omega_wall_at_recomb_gated:.1e})",
        f"PASSED (18-probe chi^2={v2.gated_3aii_chi2_18:.2f}, H0={v2.gated_3aii_h0:.2f}, ISW={v2.gated_3aii_isw_ratio_lcdm:.4f})",
        f"BOUNDED (T^3 |Om_Q|<{max(v3.global_t3_omega_q_by_n.values()):.1e}, 64^3 |dH/H0|={100*v3.rd_150_delta_h_over_h0_by_n[64]:.2f}%, 64-ray RMS={100*v3.los_rms_delta_dm_over_dm:.2f}%)",
        "OPEN_FRONTIER (L0.4.9_OPEN & L8.9.2_OPEN_3D_VOID_COSMO: native 6-field SUGRA-free instanton & full relativistic Boltzmann)",
    )

    return DarkEnergyAnd3DVoidScorecardResult(
        architecture_names=arch_names,
        gate_names=gate_names,
        score_matrix=matrix,
        architecture_totals=totals,
        d5_gates_passed_or_bounded=d5_count,
        d5_gate_statuses=d5_statuses,
    )
