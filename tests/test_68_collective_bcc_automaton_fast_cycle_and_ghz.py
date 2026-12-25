"""Tests for Pillar 68 (Milestone 26): Collective BCC Chiral Automaton, Coprime (L, L+1)
Fast-Cycle Mass Hierarchy, Polycrystalline O(k^3) Cancellation, & N >= 3 GHZ Entanglement.
"""

from __future__ import annotations

import math

import pytest

from pft5.collective_bcc_automaton_fast_cycle_and_ghz import (
    verify_bcc_chiral_walk_and_monomial_unsigned_swap,
    verify_coprime_fast_cycle_mass_hierarchy_and_gap,
    verify_multipartite_ghz_spin_ice_nogo_and_bell_isotropy_scorecard,
    verify_polycrystalline_octupole_liv_cancellation_and_crab_bounds,
)


def test_bcc_chiral_walk_and_monomial_unsigned_swap() -> None:
    res = verify_bcc_chiral_walk_and_monomial_unsigned_swap()
    assert res.n_primal_tvor_edges == 14
    assert res.n_hex_shifts == 8
    assert res.n_sq_shifts == 6
    assert res.tplus_mean_norm < 1e-14
    assert res.tminus_mean_norm < 1e-14
    assert res.tplus_rank2_isotropy_err < 1e-14
    assert res.tminus_rank2_isotropy_err < 1e-14
    assert abs(res.tplus_chiral_octupole_coeff - 4.0) < 1e-14
    assert abs(res.tminus_chiral_octupole_coeff + 4.0) < 1e-14

    assert res.u4_max_unitarity_err < 1e-14
    assert res.weyl_trace_identity_max_err < 1e-14
    assert res.dirac_walk_dispersion_max_err < 1e-14
    assert res.schrodinger_limit_max_rel_err < 1e-3

    assert res.monomial_cycle_lengths == (2, 4)
    assert res.monomial_cycle_power_err < 1e-14
    assert res.monomial_dispersion_curvature_max < 1e-9

    assert res.unsigned_swap_entries_binary is True
    assert res.unsigned_swap_unitary_err < 1e-15
    assert res.unsigned_swap_order4_err < 1e-15
    assert res.unsigned_swap_zb_commutator_err < 1e-15
    assert res.unsigned_swap_physical_matrix_err < 1e-15
    assert res.z4_register_max_phase_err < 1e-14


@pytest.mark.slow
def test_coprime_fast_cycle_mass_hierarchy_and_gap() -> None:
    res = verify_coprime_fast_cycle_mass_hierarchy_and_gap()
    for l_val, gcd_v, zfrac in zip(res.equal_l_values, res.equal_l_gcd_values, res.equal_l_zero_mass_fractions):
        assert gcd_v == l_val
        assert abs(zfrac - (l_val - 1) / l_val) < 1e-12
    assert res.equal_l_max_zero_mass_err < 1e-12

    for gcd_v, exact_m, fl_m in zip(res.coprime_gcd_values, res.coprime_exact_m0, res.coprime_floquet_m0):
        assert gcd_v == 1
        assert abs(fl_m - exact_m) / exact_m < 1e-13
    assert res.coprime_floquet_max_rel_err < 1e-13
    assert res.symbolic_mass_gap_ratio_residual_zero == 0

    assert 1.8e11 < res.calibrated_l_star < 2.1e11
    assert 3.6e11 < res.calibrated_n_cell < 4.2e11
    assert 4.4e3 < res.calibrated_r_over_dk < 4.7e3
    assert res.calibrated_r_meters < 1e-31
    assert res.calibrated_delta_e_fast_gev > 3.0e8
    assert res.calibrated_e_form_gev > 2.0e15
    assert res.factorization_infidelity_grid[-1] < res.factorization_infidelity_grid[0]
    assert abs(res.factorization_loglog_slope + 2.0) < 0.08


@pytest.mark.slow
def test_polycrystalline_octupole_liv_cancellation_and_crab_bounds() -> None:
    res = verify_polycrystalline_octupole_liv_cancellation_and_crab_bounds()
    assert res.symbolic_bcc_k3_residual_zero == 0
    assert abs(res.octupole_111_max - 1.0 / (3.0 * math.sqrt(3.0))) < 1e-14
    assert res.octupole_100_val == 0.0
    assert res.octupole_110_val == 0.0
    assert res.symbolic_so3_haar_octupole_max_err_zero == 0
    assert res.numeric_so3_haar_octupole_max_err < 1e-14
    assert res.symbolic_so3_k3_average_zero == 0

    assert res.mono_eta3_crab_111 > 0.70
    assert res.mono_crab_violation_factor > 7.0e5
    assert res.poly_eta3_crab_rms < 1e-11
    assert res.poly_crab_safety_margin > 1e5
    assert res.poly_isotropic_k2_1pev_shift < 1e-24


@pytest.mark.slow
def test_multipartite_ghz_spin_ice_nogo_and_bell_isotropy_scorecard() -> None:
    res = verify_multipartite_ghz_spin_ice_nogo_and_bell_isotropy_scorecard()
    assert abs(res.ghz3_mermin_quantum - 4.0) < 1e-14
    assert abs(res.ghz3_lhv_max - 2.0) < 1e-14
    assert abs(res.mabk4_quantum_to_lhv_ratio - 2.0 * math.sqrt(2.0)) < 1e-12
    assert res.ghz3_forbidden_parity_prob < 1e-15
    assert res.ghz_1body_nosignaling_err < 1e-14
    assert res.ghz_2body_nosignaling_err < 1e-14

    assert res.fp_zb_spectral_gap > 0.05
    assert res.fp_zb_kl_final < 1e-8
    assert res.fp_mermin_initial < 2.0
    assert res.fp_mermin_final_eps008 > 3.90
    assert res.fp_mermin_extrapolation_err < 5e-3

    assert abs(res.spin_ice_loglog_slope + 3.0) < 0.15
    assert res.borromean_max_pairwise_lk < 1e-12
    assert res.borromean_triple_mu_abs == (1, 1, 1)
    assert res.torus_h1_capacity == 3
    assert res.pair_link_capacity_10 == 190

    assert res.single_cell_14face_bell_max_distortion > 0.15
    assert res.composite_isotropy_loglog_slope < -0.50
    assert res.composite_error_at_lepton_scale < 1e-3

    assert res.scorecard_totals == (1, 1, 3, 4, 4, 5)
    assert res.scorecard_matrix[-1] == (True, True, True, True, True, False)
