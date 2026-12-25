"""DAG Wrapper for Round 84 (`L7.3.10` `CERTIFIED_BU` — Non-SUSY `TM_1` Octant-CP &
Weinberg Seesaw RG, `MCHM5` & Muon `(g-2)_mu` Decoupling, Causal Sextic-`L_6` TOV
Scaling, & Kerr Disphenoid+KMS Echo Suppression vs. 2024-2025 Data, Core Lean 4 §66).

Not eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

from typing import Any, Dict

from pft5 import (
    _round84_nonsusy_tm1_seesaw_mchm5_muon_g2_nicer_tov_and_lvk_o4_echo_confrontation as r84,
)


def verify_round84_fast_smoke(check_lean_compile: bool = False) -> Dict[str, Any]:
    """Fast (< 2s) pure-BU algebraic, AST quarantine, Lean 4 §66 source check, & smoke."""
    res = r84.run_round84_fast_smoke(check_lean_compile=check_lean_compile)
    p1 = res["pillar1"]
    p2 = res["pillar2"]
    p3 = res["pillar3"]
    return {
        "passed": res["passed"],
        "ast_ok": res["ast_ok"],
        "lean_passed": res["lean"]["passed"],
        "lean_axiom_count": res["lean"]["axiom_print_count"],
        "p1_sym_ok": p1["sym_ok"],
        "p1_s12_sq": p1["s12_sq"],
        "p1_s23_sq_bevel": p1["s23_sq_bevel"],
        "p1_s13_sq": p1["s13_sq"],
        "p1_delta_cp_deg_bevel": p1["delta_cp_deg_bevel"],
        "p2_sym_ok": p2["sym_ok"],
        "p2_iv_r1e8": p2["iv_r1e8"],
        "p3_sym_ok": p3["sym_ok"],
        "p3_r_el_vpft": p3["r_el_vpft"],
        "p3_r_vpft_bu": p3["r_vpft_bu"],
    }


def verify_round84_l7310_subatomic_and_compact_confrontation(
    check_lean_compile: bool = True,
) -> Dict[str, Any]:
    """Full Round 84 verification (`L7.3.10` `CERTIFIED_BU` Pillars 1-3 + Quarantined
    Pillar 4 2024-2025 observational confrontation + live Core Lean 4 §66 compile)."""
    res = r84.run_round84_full_core(check_lean_compile=check_lean_compile)
    p1 = res["pillar1"]
    p2 = res["pillar2"]
    p3 = res["pillar3"]
    p4 = res["pillar4"]
    return {
        "passed": res["passed"],
        "ast_ok": res["ast_ok"],
        "lean_passed": res["lean"]["passed"],
        "lean_compiled": res["lean"]["lean_compiled"],
        "lean_propext_only": res["lean"]["lean_propext_only"],
        "lean_zero_warnings": res["lean"]["lean_zero_warnings"],
        "lean_axiom_count": res["lean"]["axiom_print_count"],
        # Pillar 1 (Pure-BU)
        "p1_passed": p1["passed"],
        "p1_sym_ok": p1["sym_ok"],
        "p1_s12_sq": p1["s12_sq"],
        "p1_s23_sq_bevel": p1["s23_sq_bevel"],
        "p1_s23_sq_maxcp": p1["s23_sq_maxcp"],
        "p1_s13_sq": p1["s13_sq"],
        "p1_j_cp_bevel": p1["j_cp_bevel"],
        "p1_delta_cp_deg_bevel": p1["delta_cp_deg_bevel"],
        "p1_p_weinberg": p1["p_weinberg"],
        "p1_max_no_rg_drift": p1["max_no_rg_drift"],
        "p1_max_qd_rg_drift": p1["max_qd_rg_drift"],
        # Pillar 2 (Pure-BU)
        "p2_passed": p2["passed"],
        "p2_sym_ok": p2["sym_ok"],
        "p2_gl_drift_32_64": p2["gl_drift_32_64"],
        "p2_iv_r1e8": p2["iv_r1e8"],
        "p2_ia_r1e8": p2["ia_r1e8"],
        "p2_asymp_v_rel_err": p2["asymp_v_rel_err"],
        "p2_asymp_a_rel_err": p2["asymp_a_rel_err"],
        # Pillar 3 (Pure-BU)
        "p3_passed": p3["passed"],
        "p3_sym_ok": p3["sym_ok"],
        "p3_p_tov_m": p3["p_tov_m"],
        "p3_p_tov_r": p3["p_tov_r"],
        "p3_p_tov_lam": p3["p_tov_lam"],
        "p3_l6_mass_ratio": p3["l6_mass_ratio"],
        "p3_c_max_l6": p3["c_max_l6"],
        "p3_p_sn": p3["p_sn"],
        "p3_flux_err_sn": p3["flux_err_sn"],
        "p3_t_bh_sq_068": p3["t_bh_sq_068"],
        "p3_r_el_vpft": p3["r_el_vpft"],
        "p3_r_vpft_bu": p3["r_vpft_bu"],
        "p3_suppression_vs_lossless": p3["suppression_vs_lossless"],
        # Pillar 4 (Quarantined 2024-2025 Confrontation)
        "p4_passed": p4["passed"],
        "p4_pull_s12_ic19": p4["pull_s12_ic19"],
        "p4_pull_s13_ic19": p4["pull_s13_ic19"],
        "p4_pull_s23_ic19": p4["pull_s23_ic19"],
        "p4_pull_tbm_s13_ic19": p4["pull_tbm_s13_ic19"],
        "p4_chi2_pmns_3_ic19": p4["chi2_pmns_3_ic19"],
        "p4_s23_in_ic19_3s": p4["s23_in_ic19_3s"],
        "p4_dcp_in_ic19_3s": p4["dcp_in_ic19_3s"],
        "p4_pull_s12_ic24": p4["pull_s12_ic24"],
        "p4_pull_s13_ic24": p4["pull_s13_ic24"],
        "p4_pull_dcp_ic24": p4["pull_dcp_ic24"],
        "p4_pull_tbm_s13_ic24": p4["pull_tbm_s13_ic24"],
        "p4_s23_in_ic24_3s": p4["s23_in_ic24_3s"],
        "p4_dcp_in_ic24_3s": p4["dcp_in_ic24_3s"],
        "p4_sum_mnu_no_min_ev": p4["sum_mnu_no_min_ev"],
        "p4_sum_mnu_no_5mev_ev": p4["sum_mnu_no_5mev_ev"],
        "p4_sum_mnu_io_min_ev": p4["sum_mnu_io_min_ev"],
        "p4_mbb_no0_lo_mev": p4["mbb_no0_lo_mev"],
        "p4_mbb_no0_hi_mev": p4["mbb_no0_hi_mev"],
        "p4_mbb_io0_lo_mev": p4["mbb_io0_lo_mev"],
        "p4_mbb_io0_hi_mev": p4["mbb_io0_hi_mev"],
        "p4_m_beta_no0_mev": p4["m_beta_no0_mev"],
        "p4_mr3_seesaw_gev": p4["mr3_seesaw_gev"],
        "p4_da_mu_exp_wp25": p4["da_mu_exp_wp25"],
        "p4_da_mu_exp_wp25_err": p4["da_mu_exp_wp25_err"],
        "p4_pull_sm_wp25": p4["pull_sm_wp25"],
        "p4_f_ew_gev": p4["f_ew_gev"],
        "p4_xi_vpft": p4["xi_vpft"],
        "p4_kv_vpft": p4["kv_vpft"],
        "p4_kf_vpft": p4["kf_vpft"],
        "p4_klam_vpft": p4["klam_vpft"],
        "p4_s_tree_ope": p4["s_tree_ope"],
        "p4_da_mu_vpft_envelope": p4["da_mu_vpft_envelope"],
        "p4_pull_vpft_g2": p4["pull_vpft_g2"],
        "p4_pull_old_bsm_g2": p4["pull_old_bsm_g2"],
        "p4_pull_atlas_kv": p4["pull_atlas_kv"],
        "p4_pull_atlas_kf": p4["pull_atlas_kf"],
        "p4_pull_cms_kv": p4["pull_cms_kv"],
        "p4_pull_cms_kf": p4["pull_cms_kf"],
        "p4_pull_atlas_kv_500": p4["pull_atlas_kv_500"],
        "p4_pull_atlas_kf_500": p4["pull_atlas_kf_500"],
        "p4_m_max_024": p4["m_max_024"],
        "p4_r_j0437_024": p4["r_j0437_024"],
        "p4_r_j0740_024": p4["r_j0740_024"],
        "p4_lam_14_024": p4["lam_14_024"],
        "p4_pull_j0437_024": p4["pull_j0437_024"],
        "p4_pull_j0740_024": p4["pull_j0740_024"],
        "p4_gw170817_90cl_frac_024": p4["gw170817_90cl_frac_024"],
        "p4_m_max_020": p4["m_max_020"],
        "p4_r_j0740_020": p4["r_j0740_020"],
        "p4_lam_14_020": p4["lam_14_020"],
        "p4_pull_j0740_020": p4["pull_j0740_020"],
        "p4_m_max_no_l6_phys": p4["m_max_no_l6_phys"],
        "p4_gw230529_m1_is_bh": p4["gw230529_m1_is_bh"],
        "p4_f_220_src_hz": p4["f_220_src_hz"],
        "p4_f_220_det_hz": p4["f_220_det_hz"],
        "p4_dt_echo_src_s": p4["dt_echo_src_s"],
        "p4_dt_echo_det_s": p4["dt_echo_det_s"],
        "p4_r_kms_250114": p4["r_kms_250114"],
        "p4_r_el_250114": p4["r_el_250114"],
        "p4_r_vpft_250114": p4["r_vpft_250114"],
        "p4_t_bh_amp_250114": p4["t_bh_amp_250114"],
        "p4_snr_echo1_vpft_o4": p4["snr_echo1_vpft_o4"],
        "p4_snr_echo1_lossless_o4": p4["snr_echo1_lossless_o4"],
        "p4_snr_echo1_vpft_3g": p4["snr_echo1_vpft_3g"],
    }
