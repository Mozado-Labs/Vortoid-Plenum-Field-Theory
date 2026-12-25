"""Pillar 78 (Milestone 36): Pytest suite for 2-loop Sommerfield/Kallen-Sabry
QED, dispersive VMD+pQCD hadronic VP & 2-loop Lamb shift, J=3/2 Delta(1232)
decoupling, and R1..R6 scorecard (`L6.9.2_OPEN_2LOOP_QED`).
"""

from __future__ import annotations

from pft5.two_loop_qed_and_spin32_decoupling import (
    verify_hadronic_vmd_dispersive_g_minus_2_and_lamb,
    verify_spin32_delta_decoupling_and_velo_zwanziger_safety,
    verify_two_loop_qed_and_spin32_scorecard,
    verify_two_loop_sommerfield_and_mass_dependent_vp,
)


def test_two_loop_sommerfield_and_mass_dependent_vp() -> None:
    res = verify_two_loop_sommerfield_and_mass_dependent_vp()
    assert abs(res.sympy_c2_uni_val - (-0.328478965579)) < 1.0e-10
    assert res.c2_vp_equal_quad_err < 5.0e-8
    assert res.ac_decoupling_rel_diff < 2.0e-4
    assert res.elend_asymp_rel_diff < 5.0e-6
    assert res.c2_total_electron < -0.30
    assert res.c2_total_muon > 0.70
    assert abs(res.a_e_qed_3loop - 0.00115965218) < 2.0e-9
    assert abs(res.a_mu_qed_3loop - 0.00116584718) < 3.5e-7
    assert res.delta_a_e_composite_core < 1.0e-40
    assert res.delta_a_mu_composite_core < 1.0e-35
    assert res.delta_a_e_tvor_uv < 1.0e-47


def test_hadronic_vmd_dispersive_g_minus_2_and_lamb() -> None:
    res = verify_hadronic_vmd_dispersive_g_minus_2_and_lamb()
    assert 0.45 < res.gounaris_sakurai_d_param < 0.52
    assert res.grid_convergence_rel_diff_amu < 1.0e-4
    assert 6.5e-8 < res.a_mu_hvp_vmd_pqcd < 7.8e-8
    assert 1.7e-12 < res.a_e_hvp_vmd_pqcd < 2.2e-12
    assert 0.08 < res.delta_nu_2s_2loop_b40_mhz < 0.12
    assert 1057.7 < res.delta_nu_2s_total_qed_mhz < 1058.0
    assert res.delta_nu_2s_composite_core_hz < 1.0e-3


def test_spin32_delta_decoupling_and_velo_zwanziger_safety() -> None:
    res = verify_spin32_delta_decoupling_and_velo_zwanziger_safety()
    assert abs(res.tvor_doublet_spin_casimir - 0.75) < 1.0e-15
    assert res.tvor_j32_projection_norm < 1.0e-15
    assert 290.0 < res.delta_n_mass_splitting_mev < 296.0
    assert res.delta_a_e_virtual_delta_bound < 1.0e-12
    assert res.delta_a_mu_virtual_delta_bound < 1.0e-8
    assert res.delta_nu_2s_delta_pol_khz < 5.0
    assert res.sympy_rotor_subluminal_gap_residual == 0
    assert res.max_rotor_group_velocity_over_cop < 1.0


def test_two_loop_qed_and_spin32_scorecard() -> None:
    res = verify_two_loop_qed_and_spin32_scorecard()
    assert res.architecture_totals == (1, 2, 3, 3, 5, 6)
    assert res.r5_gates_passed_or_bounded == 5
    assert res.r5_gate_statuses[-1].startswith("OPEN_FRONTIER")
