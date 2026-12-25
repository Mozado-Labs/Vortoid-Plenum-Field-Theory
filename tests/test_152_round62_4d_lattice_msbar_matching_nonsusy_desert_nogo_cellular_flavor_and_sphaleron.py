"""Round 62 Pytest Suite — Wave 4 Campaign #8 (`Z7`: pure-BU `L5.2.12`, explicit
physical threshold postulate `L5.2.0b_EFT`, `IMP.EW_FLAVOR.*`, & graduated
`L5.2.9_OPEN_ALPHA_EM` resolving Referee Panel B Findings [B6], [B7], and [B8]).
"""
from __future__ import annotations

import pytest

from pft5.dag_round62_4d_lattice_msbar_matching_nonsusy_desert_nogo_cellular_flavor_and_sphaleron import (
    run_round62_fast_smoke,
    verify_l5212_and_l529_4d_lattice_msbar_matching_nonsusy_desert_nogo_cellular_flavor_and_sphaleron,
)


def test_round62_fast_algebraic_4d_msbar_and_lean4_smoke() -> None:
    """Fast unmarked algebraic, SymPy dim-reg/beta-nogo, & offline Lean 4 §44 smoke (< 0.5s)."""
    res = run_round62_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axioms_print_count >= 46
    assert res.sym_dimreg_ok is True
    assert res.sym_beta_nogo_ok is True
    assert res.sym_su4_match_ok is True
    assert 0.5306 < res.z_core_impedance < 1.0
    assert 0.14 < res.delta_ln_mu_uv < 0.16


@pytest.mark.slow
def test_l5212_and_l529_4d_lattice_msbar_matching_nonsusy_desert_nogo_cellular_flavor_and_sphaleron() -> None:
    """Full 5-pillar verification backing pure-BU L5.2.12 (100% dimensionless, zero PDG/GeV)
    and governed CONDITIONAL_EFT L5.2.9_OPEN_ALPHA_EM (strict SU(4)_c unification, 4D MSbar
    matching, unified tan_beta = 5.0, & reconciled Horn-vs-crystal pitches).
    """
    res = verify_l5212_and_l529_4d_lattice_msbar_matching_nonsusy_desert_nogo_cellular_flavor_and_sphaleron()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axioms_print_count >= 46

    # Pillar 1: Exact 4D MSbar matching, Ward identity, Watson tadpole, NG-IV.117b, & Z_core ([B6],[B8])
    assert res.p1_ward_res_6 < 1.0e-14
    assert res.p1_trace_err_6 < 1.0e-14
    assert res.p1_p1_f_err_lin < 2.0e-4
    assert abs(res.p1_i_tad_exact - 0.1549333902310602) < 1.0e-12
    assert 1.95 < res.p1_p_tad < 2.20
    assert res.p1_i_tad_rich_err < 5.0e-6
    assert res.p1_max_plaq_proj_err < 1.0e-14
    assert abs(res.p1_lam_msbar_over_w_su2 - 19.8232) < 1.0e-3
    assert abs(res.p1_lam_msbar_over_w_su3 - 28.8093) < 1.0e-3
    assert abs(res.p1_lam_sym_over_w_su3 - 5.2089) < 2.0e-3
    assert res.p1_delta_a_wilson_raw_su4 < -7.0
    assert abs(res.p1_delta_a_wilson_ti_su4) < 2.0
    assert abs(res.p1_delta_a_sym_ti_su4) < 0.80
    assert abs(res.p1_delta_a_sym_ti_su2l) < 0.50
    assert 0.70 < res.p1_z_core_impedance < 0.80

    # Pillar 2: Full-BZ Symanzik SU(4)_c isospectrality & pure dimensionless non-SUSY desert no-go NG-IV.117a ([B6],[B7])
    assert res.p2_max_isospec_spread < 1.0e-13
    assert res.p2_max_comm_err < 1.0e-13
    assert res.p2_sym_betas_anom_zero is True
    assert 3.90 < res.p2_p_rk4_nonsusy < 4.10
    assert res.p2_n_cases_tested == 1008
    assert res.p2_all_hit_qcd_landau is True
    assert res.p2_max_dt_landau < 29.0
    assert res.p2_min_landau_margin_dt30 > 1.0
    assert res.p2_min_landau_margin_dt40 > 11.0

    # Pillar 3: Dimensionless cellular disphenoid overlap, Koide, TM_1 PMNS, forward Hermitian CKM (NG-IV.117c)
    assert res.p3_max_d2d_perp_err < 1.0e-12
    assert res.p3_max_12cell_oh_err < 1.0e-12
    assert res.p3_aniso_p5 > res.p3_aniso_p6 > res.p3_aniso_p7 > 1.25
    assert res.p3_unique_pos_ngen == 3
    assert abs(res.p3_koide_q - (2.0 / 3.0)) < 1.0e-15
    assert 206.70 < res.p3_r_mu_over_e < 206.85
    assert 3476.0 < res.p3_r_tau_over_e < 3479.0
    assert 0.020 < res.p3_pmns_sin2_th13 < 0.023
    assert 0.305 < res.p3_pmns_sin2_th12 < 0.325
    assert abs(res.p3_pmns_sin2_th23 - 0.5) < 1.0e-14
    assert res.p3_theta_q_tree < 1.0e-13
    assert 0.15 < res.p3_ckm_v_us < 0.30
    assert 0.020 < res.p3_ckm_v_cb < 0.080
    assert 0.001 < res.p3_ckm_v_ub < 0.025
    assert 1.0e-6 < res.p3_ckm_j < 5.0e-4
    assert res.p3_eg_delta_theta < 1.0e-15
    assert res.p3_nogo_theta_q_anarchic > 0.50

    # Pillar 4: Parameter-free 5-point KM sphaleron curve & SU(4)_c proton lock ([B7])
    assert res.p4_sym_su4_3bl_comm_max == 0
    assert 1.518 < res.p4_b_km_zero < 1.522
    assert 2.00 < res.p4_b_km_one < 2.15
    assert 1.95 < res.p4_p_km_zero < 2.06
    assert 1.95 < res.p4_p_km_one < 2.06
    assert res.p4_radial_hessian_index == 0
    assert res.p4_full_3d_morse_index_lower_bound == 1

    # Pillar 5: Governed CONDITIONAL_EFT strict SU(4)_c unification & unified tan_beta = 5.0 ([B6],[B7],[B8])
    assert res.p5_tan_beta_unified == 5.0
    assert 3.90 < res.p5_p_rk4_eft < 4.10
    assert res.p5_a_em_0_lo_eq < 137.035999084 < res.p5_a_em_0_hi_eq
    assert res.p5_pitch_sens_aem0 < 0.30
    assert abs(res.p5_sin2_tw_cent_eq - 0.23122) < 0.0035
    assert 0.105 < res.p5_alpha_s_cent_eq < 0.125
    assert 123.5 < res.p5_mh_pred_gev < 127.5
    assert 0.124 < res.p5_lambda_h_eff < 0.136
    assert 8900.0 < res.p5_e_sph_ew_gev < 9150.0
    assert res.p5_log10_tau_3p_yr > 125.0
    assert res.p5_tau_p_planck_yr > 1.0e44
    assert res.p5_de_vpft_ecm < 1.0e-34
    assert 0.0 < res.p5_br_meg_vpft < 3.1e-13
    assert res.p5_br_kl_mue_ps < 1.0e-48
