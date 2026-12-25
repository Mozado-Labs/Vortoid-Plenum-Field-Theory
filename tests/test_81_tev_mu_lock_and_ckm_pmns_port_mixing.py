"""Tests for Pillar 81 (Milestone 39): TeV Little-Hierarchy mu-Term Locking &
CKM/PMNS Quark-Lepton Mixing Audit (`EXP.FLAVOR_EW.TEV_MU_LOCK_AND_CKM_PMNS_PORT_MIXING`).
"""

import math
import pytest
import sympy as sp

from pft5.tev_mu_lock_and_ckm_pmns_port_mixing import (
    verify_chiral_bevel_ckm_and_pmns_theta13_audit,
    verify_flavor_and_mu_hierarchy_scorecard,
    verify_tev_mu_term_giudice_masiero_and_nmssm_audit,
    verify_tvor_axis_port_overlap_and_a4_tbm_baseline,
)

pytestmark = pytest.mark.slow


def test_tev_mu_term_giudice_masiero_and_nmssm_audit() -> None:
    res = verify_tev_mu_term_giudice_masiero_and_nmssm_audit()
    assert res.symbolic_ewsb_mu_crit_residual == 0
    assert res.symbolic_bg_sensitivity_residual == 0
    assert res.symbolic_giudice_masiero_ratio == 1
    assert 3.9 < res.pinned_ms_star_range_tev[0] < 4.0
    assert 5.4 < res.pinned_ms_star_range_tev[1] < 5.5
    assert 8.0e12 < res.pinned_mr_star_range_gev[0] < 8.3e12
    assert 1.2e13 < res.pinned_mr_star_range_gev[1] < 1.25e13
    assert res.rg_12state_drift_tol12 < 1.0e-9
    assert 4.60 < res.tan_beta_mssm_star < 4.80
    assert -0.29 < res.r_hu_over_mstop_sq < -0.25
    assert 0.85 < res.exact_c_mu_crit_over_m0 < 0.91
    assert 2.0e29 < res.tuning_reduction_gm_vs_planck < 1.0e30
    assert res.static_c_mu_min_mz_error_gev > 800.0
    assert 1.8 < res.focus_point_xi_hu_for_180gev < 2.3
    assert res.focus_point_delta_mu < 8.0
    assert res.focus_point_delta_xi_uv > 1000.0
    assert res.nmssm_is_perturbative_to_mr is True
    assert res.nmssm_lam_mr_star < math.sqrt(4.0 * math.pi)
    assert res.nmssm_kap_mr_star < math.sqrt(4.0 * math.pi)
    assert res.nmssm_mh_tree_gev > 103.0
    assert res.nmssm_required_ms_for_125gev_gev < 1000.0
    assert res.nmssm_stop_sq_reduction_factor > 20.0


def test_tvor_axis_port_overlap_and_a4_tbm_baseline() -> None:
    res = verify_tvor_axis_port_overlap_and_a4_tbm_baseline()
    assert res.n_cells == 12
    assert res.n_facets == 24
    assert res.sublattice_cell_counts == (4, 4, 4)
    assert res.port_adjacency_matrix == ((0, 8, 8), (8, 0, 8), (8, 8, 0))
    assert res.intra_sublattice_port_count == 0
    assert res.offdiag_inter_sublattice_port_count == 8
    assert abs(res.port_laplacian_eigenvalues[0]) < 1.0e-12
    assert abs(res.port_laplacian_eigenvalues[1] - 24.0) < 1.0e-12
    assert abs(res.port_laplacian_eigenvalues[2] - 24.0) < 1.0e-12
    assert res.a4_group_order == 12
    assert res.s4_group_order == 24
    assert res.a4_c3_s4_relation_error == 0.0
    assert res.symbolic_tbm_unitarity_residual == 0
    assert res.symbolic_tbm_sin2_th12 == sp.Rational(1, 3)
    assert res.symbolic_tbm_sin2_th23 == sp.Rational(1, 2)
    assert res.symbolic_tbm_sin2_th13 == 0
    assert res.symbolic_tbm_u_tau2_plus_u_mu2_sq == sp.Rational(2, 3)


def test_chiral_bevel_ckm_and_pmns_theta13_audit() -> None:
    res = verify_chiral_bevel_ckm_and_pmns_theta13_audit()
    assert res.tbm_theta13_exclusion_sigma > 35.0
    tm1 = res.pmns_candidates["TM1_bevel_ceps_theta0"]
    assert 0.020 < tm1["sin2_th13"] < 0.023
    assert 0.310 < tm1["sin2_th12"] < 0.325
    assert abs(tm1["sin2_th23"] - 0.5) < 1.0e-12
    assert 8.2 < res.tm1_bevel_theta13_deg < 8.7
    assert abs(res.tm1_bevel_sin2_th13_sigma) < 1.5
    assert abs(res.tm1_bevel_sin2_th12_sigma) < 1.2
    assert abs(res.tm1_bevel_sin2_th23_sigma) < 2.0
    assert res.tm1_bevel_unitarity_err < 1.0e-14
    assert res.tm1_bevel_jarlskog_cp < -0.030
    assert 0.055 < res.seesaw_sum_m_nu_ev < 0.12
    assert 0.10 < res.seesaw_dirac_yukawa_3 < 0.25
    assert 0.219 < res.ckm_sin_theta0_cabibbo < 0.222
    assert abs(res.ckm_sin_theta0_rel_err_vs_pdg) < 0.025
    assert 0.223 < res.ckm_gst_sqrt_md_ms < 0.226
    assert abs(res.ckm_gst_rel_err_vs_pdg) < 0.005
    assert res.ckm_bevel_unitarity_err < 1.0e-14
    assert 0.035 < res.ckm_models["ZeroParam_Bevel_SqrtNc"]["V_cb"] < 0.042
    assert 0.0033 < res.ckm_models["ZeroParam_Bevel_SqrtNc"]["V_ub"] < 0.0040


def test_flavor_and_mu_hierarchy_scorecard() -> None:
    sc = verify_flavor_and_mu_hierarchy_scorecard()
    assert sc.totals_by_model == {
        "F1_SM_Fitted_Yukawas_And_Bare_Higgs": 1,
        "F2_Unlocked_MSSM_And_Symmetric_TBM": 2,
        "F3_Static_Rational_cMu_And_Koide_Only": 2,
        "F4_Giudice_Masiero_With_Fitted_CKM_PMNS": 3,
        "F5_VPFT_Z3_NMSSM_Mu_Relaxation_And_888_Port_TM1_Flavor": 5,
        "F6_Ab_Initio_Master_Action_Flavor_EW_Closure": 5,
    }
    assert sc.f5_passes_g1_to_g5_and_leaves_g6_open is True
