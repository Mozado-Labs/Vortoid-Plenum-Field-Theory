"""Pillar 80 (Milestone 38): Pytest suite for Deterministic Bistable Measurement
Collapse, Entangled Zero-Signaling Bell Dynamics, Native 6-Field Supertrace
Audit (`8=8` / `52=52`), and U1..U6 Scorecard (`L6.9.1_OPEN_BORN_BELL` &
`L4.4.9_OPEN_BOOST_CPS`).
"""

from __future__ import annotations

import pytest

from pft5.deterministic_bistable_collapse_and_6field_str_audit import (
    verify_collapse_and_6field_str_scorecard,
    verify_deterministic_bistable_born_collapse,
    verify_entangled_bistable_bell_and_nosignaling,
    verify_native_6field_supertrace_audit,
)

pytestmark = pytest.mark.slow


def test_deterministic_bistable_born_collapse() -> None:
    res = verify_deterministic_bistable_born_collapse()
    assert res.unitary_branch_weights_pi_over_3 == (0.75, 0.25)
    assert res.unitary_schmidt_purity_pi_over_3 < 1.0
    assert res.sympy_schmidt_rank2_residual == 0
    assert res.sympy_lambert_amplitude_unique_one == 0
    assert abs(res.mean_field_xi0_max_born_err - 0.50) < 1.0e-4
    assert abs(res.nonunit_a05_max_born_err - 0.25) < 1.0e-12
    assert res.rk4_vs_dop853_max_diff < 1.0e-8
    assert res.max_attractor_deviation < 1.0e-9
    assert res.sign_lock_mismatches == 0
    assert res.eigenstate_theta0_min_pplus == 1.0
    assert res.eigenstate_thetapi_max_pplus == 0.0
    assert all(e <= b for e, b in zip(res.ode_born_max_errs, res.ode_born_1_over_p_bounds))
    assert -2.15 < res.ode_born_loglog_slope_vs_l < -1.85
    assert res.electron_extrapolated_born_bound < 3.0e-23
    assert res.luders_repeatability_err == 0.0
    assert res.sequential_malus_max_err < 1.0 / (23 * 24)


def test_entangled_bistable_bell_and_nosignaling() -> None:
    res = verify_entangled_bistable_bell_and_nosignaling()
    assert res.local_unlinked_max_chsh <= 2.0 + 1.0e-12
    assert res.max_attractor_deviation < 1.0e-9
    assert res.max_alice_signaling < 1.0e-15
    assert res.max_bob_signaling < 1.0e-15
    assert all(
        e <= b
        for e, b in zip(
            res.bistable_chsh_tsirelson_errs, res.bistable_chsh_8_over_l1_bounds
        )
    )
    assert res.bistable_chsh_values[-1] > 2.75
    assert 0.045 < res.hall_i_min_tsirelson_bits < 0.048


def test_native_6field_supertrace_audit() -> None:
    res = verify_native_6field_supertrace_audit()
    assert res.boson_dof_6field == 8
    assert res.bare_dirac_fermion_dof == 4
    assert res.tvor_doublet_fermion_dof == 8
    assert res.str_1_bare_dirac == 4
    assert res.str_1_native_tvor == 0
    assert res.extended_qcd_3gen_bosons == 24
    assert res.extended_qcd_3gen_fermions == 24
    assert res.str_1_extended_3gen == 0
    assert abs(res.sympy_c_ind_8v8 - (1.0 / 3.0)) < 1.0e-15
    assert abs(res.sympy_c_ind_full_4dirac - (2.0 / 3.0)) < 1.0e-15
    assert res.dk_over_lpl_8v8 > 1.0 and res.dk_over_lpl_full_4dirac > 1.4
    assert res.bz_52_spectral_pairing_max_err < 1.0e-13
    assert res.strained_5shear_unbroken_d2_max < 1.0e-9
    assert 0.05 < res.ir_str_m2_1gen_gev2 < 0.06
    assert -13.0 < res.ir_str_m2_3gen_gev2 < -12.0
    assert res.ir_aether_insertion_1gen < 1.0e-39
    assert res.ir_aether_insertion_3gen < 1.0e-36
    assert res.fixed_frame_1loop_qed_cps_delta_c > 1.0e-4
    assert res.kuhn_foam_max_boost_err < 1.0e-12
    assert res.susy_4q_soft_cps_bound < 1.0e-30


def test_collapse_and_6field_str_scorecard() -> None:
    res = verify_collapse_and_6field_str_scorecard()
    assert res.architecture_totals == (1, 1, 3, 3, 5, 6)
    assert res.u5_gates_passed_or_bounded == 5
    assert res.u5_gate_statuses[-1].startswith("OPEN_FRONTIER")
