r"""VPFT Round 18 Strong-Field Relativistic Love/Echoes & 3D Void/Relic/BBN Closures
(`dag_round18_love_echoes_and_void_cosmo_closures.py`)
===================================================================================
Promoted standalone verifiers for all four Round 18 (Wave 2) DAG nodes vetted by
`@vpft-hostile-referee` (zero exploratory imports; not eagerly imported in
`pft5/__init__.py`):

  1. `L7.3.3_RELATIVISTIC_HINDERER_LOVE_BH_NULLITY_AND_STRETCHED_HORIZON_QNM_ECHOES`
     (`CERTIFIED_BU`, `NON_CONTAMINATION_CHECK` + `NG-IV.46`):
     Exact SymPy l=2 Schwarzschild Hinderer ODE (H_reg = r(r-2M), k_2^BH === 0,
     H_irr r^-3 coeff -1/5 & ln(1-2M/r) singularity, Abel Wronskian), Kelvin
     k_2^Newt = 3/4, exact 1PN Damour-Nagar k_2^incomp(C) = (3/4)(1 - (40/7)C + O(C^2)),
     3-grid RK4 incompressible interior convergence (p = 4.000), exact axial l=2
     Regge-Wheeler peak r_peak = M*(9+sqrt(17))/4, L8.1.3 stretched-horizon echo
     delay Delta_t_echo = 8*M*ln(M/d_K) + 10.247324*M (0.1086 s at 30 M_sun,
     0.2262 s at 62 M_sun), NG-IV.46 causal prompt-ringdown indistinguishability,
     unitary cavity S-matrix (< 1e-15), & 3-grid Störmer-Verlet 1+1D RW PDE
     convergence (p_rw_wave = 2.001, 2-wall slope err 4.00%).
  2. `L7.3.4_RELATIVISTIC_BPS_SKYRME_TOV_FOLD_TURNING_POINT_PULSATION_AND_TIDAL_CURVE`
     (`CONDITIONAL_EFT`, `INHERITED_CONSEQUENCE`):
     Self-bound linear CSS BPS-Skyrme nuclear-droplet EOS eps(p) = eps_surf + p/c_s^2
     (c_s^2 = 1.0 & 0.6 cross-check) calibrated at external hadronic bag scale
     B^(1/4) = 145 MeV (eps_surf = 4*B = 230.13 MeV/fm^3): 3-grid RK4 TOV + Hinderer
     convergence (p in [3.95, 4.05]), horizonless fold C(M_max) < 0.36 < 4/9 with
     Lambda(M_max) > 2.0, M_max > 2.08 M_sun & 250 < Lambda_1.4 < 800, and exact
     Chandrasekhar (1964) Eq. (58) Sturm-Liouville radial pulsation turning-point
     theorem (3-grid p_sl = 2.000, |p_c(omega_0^2=0) - p_c^*|/p_c^* = 1.63e-6).
  3. `L8.1.4_BUCHERT_3D_VOID_AVERAGING_SACHS_FOCUSING_NOGO_AND_RAYTRACING_CONVERGENCE`
     (`CERTIFIED_BU`, `NON_CONTAMINATION_CHECK` + `NG-IV.47`):
     Exact SymPy Buchert (2000) integrability & periodic-T^3 total-divergence nullity
     (Q_{T^3} === 0 across 16^3, 24^3, 32^3 while void/overdense subdomains carry
     opposite-signed backreaction canceling to < 1e-14), NG-IV.47 zero-Lambda
     NEC-focusing + SEC-compliant Copernican non-accelerating (w >= -1/3) Milne
     optical ceiling (exceeded by > 0.10 mag by flat 4-form+dust at z in [0.5, 0.6]),
     and 3-grid (16^3/24^3/32^3 x N_z in {100,200,400}) zero-shear Born Sachs
     cosmic-web ray-tracing (p_RK4 = 4.043, flux conservation err 4.30e-3 < 5e-3).
  4. `L8.1.5_KR_STIFF_BBN_DILUTION_HOPFION_UNWINDING_RELIC_BOUND_AND_A7_WILDERMUTH_BBN`
     (`CERTIFIED_BU`, `NON_CONTAMINATION_CHECK` + `NG-IV.48`):
     Exact SymPy Kalb-Ramond stiff w_KR = +1 (a^-6) BBN Delta N_eff non-contamination
     bound (< 1e-22 at T_reh = 10^9 GeV, < 0.17 at T_reh = 15 MeV), NG-IV.48 bare
     S^3 equatorial Hopfion barrierless cap-unwinding (B_0 === 0, E_6 === 0,
     e_2 ~ cos^2(alpha), e_4 ~ cos^4(alpha), verified symbolically & on 24^3 box),
     3-grid RK4 Lee-Weinberg thermal freeze-out (p_RK4 = 4.026, Omega_DM h^2 = 0.131,
     Griest-Kamionkowski M_GK = 100.85 TeV), and Wildermuth A=7 L.S = 3/2 doublet +
     2-grid BBN 3He(alpha,gamma)7Be Gamow & 7Be+n Saha cluster-threshold sensitivity.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Tuple


# =============================================================================
# 1. L7.3.3: HINDERER l=2 LOVE, BH NULLITY, STRETCHED-HORIZON ECHOES, & NG-IV.46
# =============================================================================


@dataclass(frozen=True)
class HindererLoveAndStretchedHorizonEchoesResult:
    passed_all_assertions: bool
    ode_res_reg: int
    ode_res_irr: int
    abel_res: int
    wronskian_res: int
    h_reg_r_minus3_coeff: int
    h_irr_r_minus3_coeff: str
    k2_newt_res: int
    k2_kelvin_exact: str
    incomp_1pn_sympy_res: int
    op_bank_hinderer_max_err: float
    p_rk4_incomp_y: float
    p_rk4_incomp_k2: float
    k2_incomp_0001: float
    k2_incomp_0001_1pn_err: float
    k2_incomp_043: float
    r_peak_over_m: float
    dt_echo_sympy_res: int
    c_rw: float
    dt_echo_30msun_s: float
    dt_echo_62msun_s: float
    op_bank_scatter_unitarity_err: float
    max_tortoise_inv_res: float
    max_rel_energy_drift: float
    causal_prompt_max_diff: float
    t_causal_cutoff: float
    p_rw_wave: float
    n_echoes_detected: int
    echo1_shift_rel_err: float
    cavity_slope_measured: float
    echo_spacing_slope_rel_err: float


@lru_cache(maxsize=1)
def verify_hinderer_love_bh_nullity_and_stretched_horizon_echoes() -> HindererLoveAndStretchedHorizonEchoesResult:
    """Verify `L7.3.3_RELATIVISTIC_HINDERER_LOVE_BH_NULLITY_AND_STRETCHED_HORIZON_QNM_ECHOES` & `NG-IV.46`."""
    from . import _round18_love_pulsation_and_echoes as r18a

    sec1 = r18a.section1_hinderer_love_bh_nullity_and_echoes()
    s11 = sec1["section_1_1"]
    s12 = sec1["section_1_2"]
    return HindererLoveAndStretchedHorizonEchoesResult(
        passed_all_assertions=True,
        ode_res_reg=int(s11["ode_res_reg"]),
        ode_res_irr=int(s11["ode_res_irr"]),
        abel_res=int(s11["abel_res"]),
        wronskian_res=int(s11["wronskian_res"]),
        h_reg_r_minus3_coeff=int(s11["H_reg_r_minus3_coeff"]),
        h_irr_r_minus3_coeff=str(s11["H_irr_r_minus3_coeff"]),
        k2_newt_res=int(s11["k2_newt_res"]),
        k2_kelvin_exact=str(s11["k2_kelvin_exact"]),
        incomp_1pn_sympy_res=int(s11["incomp_1pn_sympy_res"]),
        op_bank_hinderer_max_err=float(s11["op_bank_hinderer_max_err"]),
        p_rk4_incomp_y=float(s11["p_rk4_incomp_y_at_C025"]),
        p_rk4_incomp_k2=float(s11["p_rk4_incomp_k2_at_C025"]),
        k2_incomp_0001=float(s11["incomp_table"][0.001]["k2"]),
        k2_incomp_0001_1pn_err=float(s11["k2_0001_1pn_damour_nagar_err"]),
        k2_incomp_043=float(s11["incomp_table"][0.43]["k2"]),
        r_peak_over_m=float(s12["r_peak_over_M"]),
        dt_echo_sympy_res=int(s12["dt_echo_sympy_res"]),
        c_rw=float(s12["c_RW"]),
        dt_echo_30msun_s=float(s12["dt_echo_30Msun_s"]),
        dt_echo_62msun_s=float(s12["dt_echo_62Msun_s"]),
        op_bank_scatter_unitarity_err=float(s12["op_bank_scatter_unitarity_err"]),
        max_tortoise_inv_res=float(s12["max_tortoise_inv_res"]),
        max_rel_energy_drift=float(s12["max_rel_energy_drift"]),
        causal_prompt_max_diff=float(s12["causal_prompt_max_diff"]),
        t_causal_cutoff=float(s12["t_causal_cutoff"]),
        p_rw_wave=float(s12["p_rw_wave"]),
        n_echoes_detected=len(s12["echo_times"]),
        echo1_shift_rel_err=float(s12["echo1_shift_rel_err"]),
        cavity_slope_measured=float(s12["cavity_slope_measured"]),
        echo_spacing_slope_rel_err=float(s12["echo_spacing_slope_rel_err"]),
    )


# =============================================================================
# 2. L7.3.4: SELF-BOUND BPS-SKYRME TOV FOLD, LOVE CURVE, & CHANDRASEKHAR SL
# =============================================================================


@dataclass(frozen=True)
class BpsSkyrmeTovFoldPulsationLoveResult:
    passed_all_assertions: bool
    p_rk4_m: float
    p_rk4_r: float
    p_rk4_k2: float
    p_rk4_lambda: float
    pc_star_cs1: float
    m_max_cs1_msun: float
    c_max_cs1: float
    lambda_max_cs1: float
    r_14_cs1_km: float
    lambda_14_cs1: float
    m_max_cs06_msun: float
    c_max_cs06: float
    lambda_max_cs06: float
    r_14_cs06_km: float
    lambda_14_cs06: float
    q_sl_sym_res: int
    p_sl: float
    omega0_sq_at_fold: float
    pc_omega_zero: float
    turning_point_rel_err: float


@lru_cache(maxsize=1)
def verify_bps_skyrme_tov_fold_pulsation_and_tidal_curve() -> BpsSkyrmeTovFoldPulsationLoveResult:
    """Verify `L7.3.4_RELATIVISTIC_BPS_SKYRME_TOV_FOLD_TURNING_POINT_PULSATION_AND_TIDAL_CURVE`."""
    from . import _round18_love_pulsation_and_echoes as r18a

    sec2 = r18a.section2_bps_skyrme_tov_fold_pulsation_and_love()
    s21 = sec2["section_2_1"]
    s22 = sec2["section_2_2"]
    s23 = sec2["section_2_3"]
    return BpsSkyrmeTovFoldPulsationLoveResult(
        passed_all_assertions=True,
        p_rk4_m=float(s21["rk4_orders"]["M"]),
        p_rk4_r=float(s21["rk4_orders"]["R"]),
        p_rk4_k2=float(s21["rk4_orders"]["k2"]),
        p_rk4_lambda=float(s21["rk4_orders"]["Lambda"]),
        pc_star_cs1=float(s22["pc_star_cs1"]),
        m_max_cs1_msun=float(s22["phys_cs1"]["M_max_Msun"]),
        c_max_cs1=float(s22["fold_cs1"]["C"]),
        lambda_max_cs1=float(s22["fold_cs1"]["Lambda"]),
        r_14_cs1_km=float(s22["phys_cs1"]["R_1_4_km"]),
        lambda_14_cs1=float(s22["phys_cs1"]["Lambda_1_4"]),
        m_max_cs06_msun=float(s22["phys_cs06"]["M_max_Msun"]),
        c_max_cs06=float(s22["fold_cs06"]["C"]),
        lambda_max_cs06=float(s22["fold_cs06"]["Lambda"]),
        r_14_cs06_km=float(s22["phys_cs06"]["R_1_4_km"]),
        lambda_14_cs06=float(s22["phys_cs06"]["Lambda_1_4"]),
        q_sl_sym_res=int(s23["q_sl_sym_res"]),
        p_sl=float(s23["p_sl"]),
        omega0_sq_at_fold=float(s23["omega0_sq_at_fold_N800"]),
        pc_omega_zero=float(s23["pc_omega_zero"]),
        turning_point_rel_err=float(s23["turning_point_rel_err"]),
    )


# =============================================================================
# 3. L8.1.4: BUCHERT 3D AVERAGING, NG-IV.47 SACHS CEILING, & 3D RAY-TRACING
# =============================================================================


@dataclass(frozen=True)
class BuchertVoidAveragingAndSachsRaytracingResult:
    passed_all_assertions: bool
    buchert_integrability_sympy_res: int
    buchert_total_div_sympy_res: int
    q_t3_max_abs_3grid: float
    q_void_32: float
    q_overdense_32: float
    weighted_cancel_32: float
    opbank_sachs_max_err: float
    milne_dl_sympy_res: int
    homogeneous_frw_sachs_sympy_res: int
    gl_64_96_dl_max_drift: float
    dmu_z05_vs_milne_mag: float
    dmu_z06_vs_milne_mag: float
    dmu_z06_vs_eds_mag: float
    raytrace_p_rk4: float
    raytrace_spatial_drift_16_32: float
    raytrace_flux_cons_err: float
    raytrace_dl_bias_rel: float
    raytrace_dmu_std_mag: float


@lru_cache(maxsize=1)
def verify_buchert_3d_void_averaging_sachs_nogo_and_raytracing() -> BuchertVoidAveragingAndSachsRaytracingResult:
    """Verify `L8.1.4_BUCHERT_3D_VOID_AVERAGING_SACHS_FOCUSING_NOGO_AND_RAYTRACING_CONVERGENCE` & `NG-IV.47`."""
    from . import _round18_void_raytracing_hopfion_and_bbn as r18b

    r1 = r18b.section1_buchert_sachs_nogo_and_3d_raytracing()
    g3 = r1["buchert_3grid"]
    q_max = max(abs(float(g3[n]["Q_T3"])) for n in (16, 24, 32))
    return BuchertVoidAveragingAndSachsRaytracingResult(
        passed_all_assertions=True,
        buchert_integrability_sympy_res=int(r1["buchert_integrability_sympy_res"]),
        buchert_total_div_sympy_res=int(r1["buchert_total_div_sympy_res"]),
        q_t3_max_abs_3grid=q_max,
        q_void_32=float(g3[32]["Q_void"]),
        q_overdense_32=float(g3[32]["Q_overdense"]),
        weighted_cancel_32=float(g3[32]["weighted_cancel"]),
        opbank_sachs_max_err=float(r1["opbank_sachs_max_err"]),
        milne_dl_sympy_res=int(r1["milne_dl_sympy_res"]),
        homogeneous_frw_sachs_sympy_res=int(r1["homogeneous_frw_sachs_sympy_res"]),
        gl_64_96_dl_max_drift=float(r1["gl_64_96_dl_max_drift"]),
        dmu_z05_vs_milne_mag=float(r1["ng_iv_47_dl_table"][0.5]["dmu_vs_Milne_mag"]),
        dmu_z06_vs_milne_mag=float(r1["ng_iv_47_dl_table"][0.6]["dmu_vs_Milne_mag"]),
        dmu_z06_vs_eds_mag=float(r1["ng_iv_47_dl_table"][0.6]["dmu_vs_EdS_mag"]),
        raytrace_p_rk4=float(r1["raytrace_p_rk4"]),
        raytrace_spatial_drift_16_32=float(r1["raytrace_spatial_drift_16_32"]),
        raytrace_flux_cons_err=float(r1["raytrace_flux_cons_err"]),
        raytrace_dl_bias_rel=float(r1["raytrace_dl_bias_rel"]),
        raytrace_dmu_std_mag=float(r1["raytrace_dmu_std_mag"]),
    )


# =============================================================================
# 4. L8.1.5: KR BBN DILUTION, NG-IV.48 HOPFION UNWINDING, RELIC, & A=7 BBN
# =============================================================================


@dataclass(frozen=True)
class KrBbnHopfionUnwindingAndA7WildermuthResult:
    passed_all_assertions: bool
    kr_ratio_sympy_res: int
    kr_dneff_high_1e9gev_cons: float
    kr_dneff_low_15mev_cons_same_g: float
    hopf_b0_sympy_res: int
    hopf_e2_scale_sympy_res: int
    hopf_e4_scale_sympy_res: int
    hopf_de_dalpha_sympy_res: int
    hopf_24cube_q_h_box: float
    hopf_exact_s3_q_h: float
    hopf_24cube_max_b0: float
    hopf_24cube_max_e2_scale_err: float
    hopf_24cube_max_e4_scale_err: float
    lw_p_rk4: float
    lw_omega_dm_h2_ref: float
    gk_m_max_tev: float
    wildermuth_ls_eval_err: float
    wildermuth_ls_minpoly_err: float
    wildermuth_ls_split: float
    gamow_max_gl_64_96_drift: float
    gamow_ratio_t9_05: float
    saha_factor_minus_01mev: float


@lru_cache(maxsize=1)
def verify_kr_stiff_bbn_hopfion_unwinding_and_a7_wildermuth() -> KrBbnHopfionUnwindingAndA7WildermuthResult:
    """Verify `L8.1.5_KR_STIFF_BBN_DILUTION_HOPFION_UNWINDING_RELIC_BOUND_AND_A7_WILDERMUTH_BBN` & `NG-IV.48`."""
    from . import _round18_void_raytracing_hopfion_and_bbn as r18b

    r2 = r18b.section2_kr_bbn_hopfion_unwinding_and_a7_wildermuth()
    return KrBbnHopfionUnwindingAndA7WildermuthResult(
        passed_all_assertions=True,
        kr_ratio_sympy_res=int(r2["kr_ratio_sympy_res"]),
        kr_dneff_high_1e9gev_cons=float(r2["kr_dneff_high_1e9GeV_cons"]),
        kr_dneff_low_15mev_cons_same_g=float(r2["kr_dneff_low_15MeV_cons_same_g"]),
        hopf_b0_sympy_res=int(r2["hopf_b0_sympy_res"]),
        hopf_e2_scale_sympy_res=int(r2["hopf_e2_scale_sympy_res"]),
        hopf_e4_scale_sympy_res=int(r2["hopf_e4_scale_sympy_res"]),
        hopf_de_dalpha_sympy_res=int(r2["hopf_dE_dalpha_sympy_res"]),
        hopf_24cube_q_h_box=float(r2["hopf_24cube_Q_H_box"]),
        hopf_exact_s3_q_h=float(r2["hopf_exact_S3_Q_H"]),
        hopf_24cube_max_b0=float(r2["hopf_24cube_max_B0"]),
        hopf_24cube_max_e2_scale_err=float(r2["hopf_24cube_max_e2_scale_err"]),
        hopf_24cube_max_e4_scale_err=float(r2["hopf_24cube_max_e4_scale_err"]),
        lw_p_rk4=float(r2["lw_p_rk4"]),
        lw_omega_dm_h2_ref=float(r2["lw_omega_dm_h2_ref"]),
        gk_m_max_tev=float(r2["gk_M_max_TeV"]),
        wildermuth_ls_eval_err=float(r2["wildermuth_ls_eval_err"]),
        wildermuth_ls_minpoly_err=float(r2["wildermuth_ls_minpoly_err"]),
        wildermuth_ls_split=float(r2["wildermuth_ls_split"]),
        gamow_max_gl_64_96_drift=float(r2["gamow_max_gl_64_96_drift"]),
        gamow_ratio_t9_05=float(r2["gamow_table"][0.5]["ratio_exact_over_gauss"]),
        saha_factor_minus_01mev=float(r2["saha_factors_delta_B7_MeV"][-0.1]),
    )
