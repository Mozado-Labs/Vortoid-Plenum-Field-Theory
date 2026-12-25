"""Round 50 Pytest Suite — Campaign Z7 Closure (`L5.2.11` pure-BU & graduated `L5.2.9_OPEN_ALPHA_EM`)."""
from __future__ import annotations

import pytest

from pft5.dag_round50_alpha_em_chiral_pati_salam_sphaleron_flavor_and_fcnc_closures import (
    run_round50_fast_smoke,
    verify_l5211_and_l529_alpha_em_chiral_pati_salam_sphaleron_flavor_and_fcnc_closures,
)


def test_round50_fast_algebraic_and_lean4_smoke() -> None:
    """Fast unmarked algebraic & offline Lean 4 §32 smoke check (< 0.5s)."""
    res = run_round50_fast_smoke()
    assert res["passed_all_assertions"] is True
    assert res["lean_decl_present"] is True
    assert res["lean_zero_sorry"] is True
    assert res["lean_axioms_print_count"] >= 34
    assert abs(res["sin2_theta_w_ps"] - 0.375) < 1e-15
    assert abs(res["k_y_ps"] - (5.0 / 3.0)) < 1e-15
    assert abs(res["kappa_cw"] - 0.5) < 1e-15
    assert res["flavor_param_count"] == 22


@pytest.mark.slow
def test_l5211_and_l529_alpha_em_chiral_pati_salam_sphaleron_flavor_and_fcnc_closures() -> None:
    """Full 4-pillar verification backing pure-BU L5.2.11 and graduated L5.2.9_OPEN_ALPHA_EM."""
    res = verify_l5211_and_l529_alpha_em_chiral_pati_salam_sphaleron_flavor_and_fcnc_closures()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axioms_print_count >= 34

    p1 = res.raw["pillar1_alpha_em_and_chiral"]
    p2 = res.raw["pillar2_sphaleron_and_proton"]
    p3 = res.raw["pillar3_higgs_and_22param_flavor"]
    p4 = res.raw["pillar4_edm_clfv_and_fcnc"]

    # Pillar 1 & NG-IV.105a
    assert p1["sym_sin2_ps_res"] == 0
    assert p1["sym_qp_qe_res"] == 0
    assert p1["sym_kappa_cw_res"] == 0
    assert p1["homog_max_iso_err"] < 1e-12
    assert p1["bz_nilpotency_max"] < 1e-14
    assert p1["bz_gauge_zero_max"] < 1e-12
    assert p1["a_em_0_bracket"][0] < 137.035999084 < p1["a_em_0_bracket"][1]
    assert 1.06066 < p1["dk_over_lpl_horn"] < p1["dk_over_lpl_l119"] < 1.7561
    assert p1["a_em_0_pitch_sensitivity"] < 0.30
    assert res.a_em_0_rel_err < 0.015
    assert abs(res.sin2_tw_pred - 0.23122) < 0.0025
    assert abs(res.mw_pred_gev - 80.3692) < 0.020
    assert res.nogo_nt2_a_em_0 > 200.0
    assert res.nogo_su5_sin2_tw < 0.215

    # Pillar 2 & NG-IV.105b
    assert p2["sym_km_3d_res"] == 0
    assert p2["sym_su4_3bl_comm_max"] == 0
    assert 1.95 < p2["p_km_zero"] < 2.06
    assert 1.95 < res.p_km_sm < 2.05
    assert 1.518 < p2["b_km_pure_bu_zero"] < 1.522
    assert 1.518 < res.b_km_zero_n600 < 1.522
    assert 1.915 < p2["b_km_sm_empirical_bench"] < 1.918
    assert 1.915 < res.b_km_sm_n600 < 1.918
    assert p2["b_km_pure_bu_zero"] < p2["b_km_sm_empirical_bench"]
    assert p2["rad_hess_min_eig"] > 0.0
    assert p2["cs_loop_d2b_dmu2"] < -3.0
    assert 8900.0 < res.e_sph_ew_gev < 9150.0
    assert res.log10_tau_3p_ew_yr > 125.0
    assert res.tau_p_planck_yr > 1.0e44
    assert res.nogo_tau_p_su5_yr < 1.0e32

    # Pillar 3 (SUGRA-Free Higgs & 22-Parameter Flavor)
    assert p3["m_hu2_ratio"] < 0.0
    assert 124.0 < res.mh_pred_gev < 127.0
    assert 0.125 < res.lambda_h_eff < 0.135
    assert res.flavor_22_count == 22
    assert p3["unique_pos_ngen"] == 3
    assert p3["ckm_unit_err"] < 1e-14
    assert p3["pmns_unit_err"] < 1e-14
    assert p3["sum_mnu_ev"] < 0.12

    # Pillar 4 & NG-IV.105c
    assert p3["tan_beta"] == p4["tan_beta"] == 5.0
    assert res.de_vpft_ecm < 1.0e-34 < 4.1e-30 < 1.0e-27 < res.nogo_de_anarchic_ecm
    assert 0.0 < res.br_meg_vpft < 3.1e-13 < 5.0e-11 < res.nogo_br_meg_anarchic
    assert res.max_fcnc_bsm_over_sm < 0.01
    assert p4["br_kl_mue_ps"] < 1.0e-40
    assert res.nogo_eps_k_anarchic > 0.05
