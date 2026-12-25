r"""Cached Dataclass Wrapper for Round 62 Campaign Z7 (`L5.2.12` `CERTIFIED_BU`,
`L5.2.0b_EFT` `ACTIVE_EFT`, `IMP.EW_FLAVOR.*` `IMPORT_VALID_EFT`, & Graduated
`L5.2.9_OPEN_ALPHA_EM` `CONDITIONAL_EFT`).

Not eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any


@dataclass(frozen=True)
class Round62FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axioms_print_count: int
    sym_dimreg_ok: bool
    sym_beta_nogo_ok: bool
    sym_su4_match_ok: bool
    z_core_impedance: float
    delta_ln_mu_uv: float


@dataclass(frozen=True)
class Round62AlphaEmAndMsbarResult:
    passed_all_assertions: bool
    elapsed_s: float
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axioms_print_count: int
    # Pillar 1 (4D MSbar matching, Ward, Watson, core impedance, NG-IV.117b)
    p1_ward_res_6: float
    p1_trace_err_6: float
    p1_p1_f_lin_ext: float
    p1_p1_f_quad_ext: float
    p1_p1_f_err_lin: float
    p1_i_tad_exact: float
    p1_p_tad: float
    p1_i_tad_rich_err: float
    p1_max_plaq_proj_err: float
    p1_lam_msbar_over_w_su2: float
    p1_lam_msbar_over_w_su3: float
    p1_lam_sym_over_w_su3: float
    p1_delta_a_wilson_raw_su4: float
    p1_delta_a_wilson_ti_su4: float
    p1_delta_a_sym_ti_su4: float
    p1_delta_a_sym_ti_su2l: float
    p1_z_core_impedance: float
    p1_delta_ln_mu_uv: float
    # Pillar 2 (Symanzik SU(4)_c isospectrality & registered non-SUSY desert no-go NG-IV.117a)
    p2_max_isospec_spread: float
    p2_max_comm_err: float
    p2_sym_betas_anom_zero: bool
    p2_p_rk4_nonsusy: float
    p2_n_cases_tested: int
    p2_all_hit_qcd_landau: bool
    p2_max_dt_landau: float
    p2_min_landau_margin_dt30: float
    p2_min_landau_margin_dt40: float
    p2_max_a_em_at_dt40: float
    # Pillar 3 (Cellular disphenoid Beltrami overlap, Koide, TM_1 PMNS, forward Hermitian CKM NG-IV.117c)
    p3_max_d2d_perp_err: float
    p3_max_12cell_oh_err: float
    p3_aniso_p5: float
    p3_aniso_p6: float
    p3_aniso_p7: float
    p3_gamma_disp_p7: float
    p3_unique_pos_ngen: int
    p3_koide_q: float
    p3_r_mu_over_e: float
    p3_r_tau_over_e: float
    p3_pmns_sin2_th13: float
    p3_pmns_sin2_th12: float
    p3_pmns_sin2_th23: float
    p3_theta_q_tree: float
    p3_ckm_v_us: float
    p3_ckm_v_cb: float
    p3_ckm_v_ub: float
    p3_ckm_j: float
    p3_eg_delta_theta: float
    p3_nogo_theta_q_anarchic: float
    # Pillar 4 (Parameter-free 5-point KM sphaleron curve & all-orders SU(4)_c proton stability)
    p4_sym_su4_3bl_comm_max: int
    p4_b_km_zero: float
    p4_b_km_one: float
    p4_p_km_zero: float
    p4_p_km_one: float
    p4_radial_hessian_index: int
    p4_full_3d_morse_index_lower_bound: int
    # Pillar 5 (Governed CONDITIONAL_EFT strict SU(4)_c-unified synthesis under L5.2.0b_EFT & IMP.EW_FLAVOR.*)
    p5_tan_beta_unified: float
    p5_p_rk4_eft: float
    p5_a_em_0_lo_eq: float
    p5_a_em_0_hi_eq: float
    p5_a_em_0_cent_eq: float
    p5_a_em_0_cent_horn: float
    p5_a_em_0_wil_ti_cent_eq: float
    p5_z4_surrogate_spread_aem0: float
    p5_pitch_sens_aem0: float
    p5_sin2_tw_cent_eq: float
    p5_alpha_s_cent_eq: float
    p5_mh_pred_gev: float
    p5_lambda_h_eff: float
    p5_e_sph_ew_gev: float
    p5_log10_tau_3p_yr: float
    p5_tau_p_planck_yr: float
    p5_de_vpft_ecm: float
    p5_br_meg_vpft: float
    p5_br_kl_mue_ps: float
    raw: dict[str, Any]


@lru_cache(maxsize=1)
def run_round62_fast_smoke() -> Round62FastSmokeResult:
    from . import (
        _round62_4d_lattice_msbar_matching_nonsusy_desert_nogo_cellular_flavor_and_sphaleron as r62,
    )

    out = r62.run_round62_fast_smoke_core()
    return Round62FastSmokeResult(
        passed_all_assertions=bool(out["passed_all_assertions"]),
        lean_decl_present=bool(out["lean_decl_present"]),
        lean_zero_sorry=bool(out["lean_zero_sorry"]),
        lean_axioms_print_count=int(out["lean_axioms_print_count"]),
        sym_dimreg_ok=bool(out["sym_dimreg_ok"]),
        sym_beta_nogo_ok=bool(out["sym_beta_nogo_ok"]),
        sym_su4_match_ok=bool(out["sym_su4_match_ok"]),
        z_core_impedance=float(out["z_core_impedance"]),
        delta_ln_mu_uv=float(out["delta_ln_mu_uv"]),
    )


@lru_cache(maxsize=1)
def verify_l5212_and_l529_4d_lattice_msbar_matching_nonsusy_desert_nogo_cellular_flavor_and_sphaleron() -> (
    Round62AlphaEmAndMsbarResult
):
    from . import (
        _round62_4d_lattice_msbar_matching_nonsusy_desert_nogo_cellular_flavor_and_sphaleron as r62,
    )

    out = r62.verify_round62_4d_lattice_msbar_matching_nonsusy_desert_nogo_cellular_flavor_and_sphaleron()
    sm = out["smoke"]
    p1 = out["pillar1_4d_msbar_matching"]
    p2 = out["pillar2_su4_isospec_and_nonsusy_nogo"]
    p3 = out["pillar3_cellular_flavor_and_hermitian_ckm"]
    p4 = out["pillar4_parametric_km_sphaleron"]
    p5 = out["pillar5_governed_su4_unified_eft"]
    return Round62AlphaEmAndMsbarResult(
        passed_all_assertions=bool(out["passed_all_assertions"]),
        elapsed_s=float(out["elapsed_s"]),
        lean_decl_present=bool(sm["lean_decl_present"]),
        lean_zero_sorry=bool(sm["lean_zero_sorry"]),
        lean_axioms_print_count=int(sm["lean_axioms_print_count"]),
        p1_ward_res_6=float(p1["ward_res_6"]),
        p1_trace_err_6=float(p1["trace_err_6"]),
        p1_p1_f_lin_ext=float(p1["p1_f_lin_ext"]),
        p1_p1_f_quad_ext=float(p1["p1_f_quad_ext"]),
        p1_p1_f_err_lin=float(p1["p1_f_err_lin"]),
        p1_i_tad_exact=float(p1["i_tad_exact"]),
        p1_p_tad=float(p1["p_tad"]),
        p1_i_tad_rich_err=float(p1["i_tad_rich_err"]),
        p1_max_plaq_proj_err=float(p1["max_plaq_proj_err"]),
        p1_lam_msbar_over_w_su2=float(p1["lam_msbar_over_w"][2]),
        p1_lam_msbar_over_w_su3=float(p1["lam_msbar_over_w"][3]),
        p1_lam_sym_over_w_su3=float(p1["lam_sym_over_w"][3]),
        p1_delta_a_wilson_raw_su4=float(p1["delta_a_wilson_raw"]["SU4"]),
        p1_delta_a_wilson_ti_su4=float(p1["delta_a_wilson_ti"]["SU4"]),
        p1_delta_a_sym_ti_su4=float(p1["delta_a_sym_ti"]["SU4"]),
        p1_delta_a_sym_ti_su2l=float(p1["delta_a_sym_ti"]["SU2L"]),
        p1_z_core_impedance=float(p1["z_core_impedance"]),
        p1_delta_ln_mu_uv=float(p1["delta_ln_mu_uv"]),
        p2_max_isospec_spread=float(p2["max_isospec_spread"]),
        p2_max_comm_err=float(p2["max_comm_err"]),
        p2_sym_betas_anom_zero=bool(p2["sym_betas_anom_zero"]),
        p2_p_rk4_nonsusy=float(p2["p_rk4_nonsusy"]),
        p2_n_cases_tested=int(p2["n_cases_tested"]),
        p2_all_hit_qcd_landau=bool(p2["all_hit_qcd_landau"]),
        p2_max_dt_landau=float(p2["max_dt_landau"]),
        p2_min_landau_margin_dt30=float(p2["min_landau_margin_dt30"]),
        p2_min_landau_margin_dt40=float(p2["min_landau_margin_dt40"]),
        p2_max_a_em_at_dt40=float(p2["max_a_em_at_dt40"]),
        p3_max_d2d_perp_err=float(p3["max_d2d_perp_err"]),
        p3_max_12cell_oh_err=float(p3["max_12cell_oh_err"]),
        p3_aniso_p5=float(p3["aniso_ratio_by_p"][5]),
        p3_aniso_p6=float(p3["aniso_ratio_by_p"][6]),
        p3_aniso_p7=float(p3["aniso_ratio_by_p"][7]),
        p3_gamma_disp_p7=float(p3["gamma_disp_p7"]),
        p3_unique_pos_ngen=int(p3["unique_pos_ngen"]),
        p3_koide_q=float(p3["koide_q"]),
        p3_r_mu_over_e=float(p3["r_mu_over_e"]),
        p3_r_tau_over_e=float(p3["r_tau_over_e"]),
        p3_pmns_sin2_th13=float(p3["pmns_sin2_th13"]),
        p3_pmns_sin2_th12=float(p3["pmns_sin2_th12"]),
        p3_pmns_sin2_th23=float(p3["pmns_sin2_th23"]),
        p3_theta_q_tree=float(p3["theta_q_tree"]),
        p3_ckm_v_us=float(p3["ckm_v_us"]),
        p3_ckm_v_cb=float(p3["ckm_v_cb"]),
        p3_ckm_v_ub=float(p3["ckm_v_ub"]),
        p3_ckm_j=float(p3["ckm_j"]),
        p3_eg_delta_theta=float(p3["eg_delta_theta"]),
        p3_nogo_theta_q_anarchic=float(p3["nogo_theta_q_anarchic"]),
        p4_sym_su4_3bl_comm_max=int(p4["sym_su4_3bl_comm_max"]),
        p4_b_km_zero=float(p4["b_km_curve"][0.0]),
        p4_b_km_one=float(p4["b_km_curve"][1.0]),
        p4_p_km_zero=float(p4["p_order_by_kappa"][0.0]),
        p4_p_km_one=float(p4["p_order_by_kappa"][1.0]),
        p4_radial_hessian_index=int(p4["radial_hessian_index"]),
        p4_full_3d_morse_index_lower_bound=int(p4["full_3d_morse_index_lower_bound"]),
        p5_tan_beta_unified=float(p5["tan_beta_unified"]),
        p5_p_rk4_eft=float(p5["p_rk4_eft"]),
        p5_a_em_0_lo_eq=float(p5["res_lo_eq"]["a_em_0"]),
        p5_a_em_0_hi_eq=float(p5["res_hi_eq"]["a_em_0"]),
        p5_a_em_0_cent_eq=float(p5["res_cent_eq"]["a_em_0"]),
        p5_a_em_0_cent_horn=float(p5["res_cent_horn"]["a_em_0"]),
        p5_a_em_0_wil_ti_cent_eq=float(p5["res_wil_ti_cent_eq"]["a_em_0"]),
        p5_z4_surrogate_spread_aem0=float(p5["z4_surrogate_spread_aem0"]),
        p5_pitch_sens_aem0=float(p5["pitch_sens_aem0"]),
        p5_sin2_tw_cent_eq=float(p5["res_cent_eq"]["sin2_tw_mz"]),
        p5_alpha_s_cent_eq=float(p5["res_cent_eq"]["alpha_s_mz"]),
        p5_mh_pred_gev=float(p5["mh_pred_gev"]),
        p5_lambda_h_eff=float(p5["lambda_h_eff"]),
        p5_e_sph_ew_gev=float(p5["e_sph_ew_gev"]),
        p5_log10_tau_3p_yr=float(p5["log10_tau_3p_yr"]),
        p5_tau_p_planck_yr=float(p5["tau_p_planck_yr"]),
        p5_de_vpft_ecm=float(p5["de_vpft_ecm"]),
        p5_br_meg_vpft=float(p5["br_meg_vpft"]),
        p5_br_kl_mue_ps=float(p5["br_kl_mue_ps"]),
        raw=out,
    )
