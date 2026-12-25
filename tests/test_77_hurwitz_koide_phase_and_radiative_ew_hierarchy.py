"""Pillar 77 (Milestone 35): Pytest suite for N_gen=3 positivity uniqueness,
Hurwitz-Fierz theta_0 = I_vort / I_{D,2} = 2/9 Koide origin, 1-loop QED
pole-vs.-MSbar running audit, geometric c_eps = 2/sqrt(3) lepton mass
bracket, and two-stage radiative SU(4) + top-driven REWSB hierarchy audit.
"""

from __future__ import annotations

from pft5.hurwitz_koide_phase_and_radiative_ew_hierarchy import (
    verify_koide_qed_running_and_quark_sector_contrast,
    verify_lepton_generation_and_ew_hierarchy_scorecard,
    verify_radiative_ew_hierarchy_and_geometric_ceps_lepton_scale,
    verify_triaxial_ngen3_uniqueness_and_hurwitz_koide_phase,
)


def test_triaxial_ngen3_uniqueness_and_hurwitz_koide_phase() -> None:
    res = verify_triaxial_ngen3_uniqueness_and_hurwitz_koide_phase()
    assert res.tvor_axis_cell_counts == (4, 4, 4)
    assert res.c3_cyclic_order_err < 1.0e-15
    assert res.c3_axis_orbit_verified is True
    assert res.sympy_koide_q_residual == 0
    assert res.hurwitz_fierz_residual == 0
    assert res.unique_positive_ngen == 3

    assert res.ngen_max_min_eig_by_n[2] == 0.0
    assert 0.29 < res.ngen_max_min_eig_by_n[3] < 0.30
    assert res.ngen_max_min_eig_by_n[4] <= 1.0e-12
    assert res.ngen_max_min_eig_by_n[5] < -0.10
    assert res.ngen_max_min_eig_by_n[6] < -0.20

    assert abs(res.theta_rel_diff_ppm) < 2.0
    assert abs(res.m_tau_pdg_pull_sigma) < 1.5
    assert res.candidate_mu_over_e_rel_err["hurwitz_fierz_2_9"] < 2.0e-5
    assert res.candidate_tau_over_e_rel_err["hurwitz_fierz_2_9"] < 1.0e-4
    assert res.candidate_mu_over_e_rel_err["pi_14"] > 0.10
    assert res.candidate_mu_over_e_rel_err["hodge_1_6"] > 0.80


def test_koide_qed_running_and_quark_sector_contrast() -> None:
    res = verify_koide_qed_running_and_quark_sector_contrast()
    assert res.sympy_universal_rescaling_q_residual == 0
    assert abs(res.q_pole_offset_from_two_thirds) < 1.0e-5
    assert res.q_offset_ratio_mz_over_pole > 150.0
    assert res.theta_drift_ratio_mz_over_pole > 300.0
    assert res.quark_up_q > 0.80
    assert res.quark_down_q > 0.72
    assert res.lepton_is_on_shell_invariant is True


def test_radiative_ew_hierarchy_and_geometric_ceps_lepton_scale() -> None:
    res = verify_radiative_ew_hierarchy_and_geometric_ceps_lepton_scale()
    assert abs(res.c_eps_geom_value - 1.1547005383792517) < 1.0e-12
    assert res.m_e_pred_geom_mev[0] > 0.510
    assert res.m_e_pred_geom_mev[1] < 0.510
    assert res.m_e_rel_err_geom[0] < 0.005
    assert res.m_e_rel_err_geom[1] < 0.010
    assert res.m_e_rel_err_geom[2] < 0.040

    assert res.sm_planck_quad_tuning_delta > 1.0e32
    assert res.sm_cw_is_unstable is True
    assert res.qcd_fpi_over_vew < 1.0e-3
    assert res.mssm_rg_solver_drift_tol12 < 1.0e-8
    assert res.lorentzian_rewsb_triggers_ewsb is True
    assert -0.35 < res.rewsb_mhu2_over_ms2 < -0.15
    assert res.rewsb_mq32_over_ms2 > 1.0
    assert res.rewsb_mu32_over_ms2 > 0.7

    mh_vals = list(res.mh_pred_by_stiffness_gev.values())
    assert min(mh_vals) < 126.5 and max(mh_vals) > 125.0
    assert 3.5 < res.tan_beta_exact_for_125gev_mid < 6.0
    assert res.tuning_reduction_vs_planck > 1.0e28


def test_lepton_generation_and_ew_hierarchy_scorecard() -> None:
    res = verify_lepton_generation_and_ew_hierarchy_scorecard()
    assert res.architecture_totals == (0, 1, 2, 3, 5, 6)
    assert res.l5_gates_passed_or_bounded == 5
    assert res.l5_gate_statuses[-1].startswith("OPEN_FRONTIER")
