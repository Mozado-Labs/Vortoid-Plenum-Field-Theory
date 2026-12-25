"""Tests for Pillar 38: Bipartite V_+ + V_- Dirac fluid, Williams parity, Planck inversion, and frontier closures."""

from __future__ import annotations

import sympy as sp

from pft5.bipartite_dirac_and_frontier_closures import (
    analyze_moduli_kl_htheorem_and_chiral_core_trapping,
    analyze_strong_field_love_matcher_and_beltrami_scale,
    prove_bipartite_chiral_dirac_and_fisher_elimination,
    prove_williams_fermion_parity_and_planck_inversion,
)


def test_bipartite_chiral_dirac_and_fisher_elimination() -> None:
    res = prove_bipartite_chiral_dirac_and_fisher_elimination()
    assert res.helicity_advection_3d_residual == 0
    assert res.yvon_takabayasi_causality_residual == 0
    assert res.schur_eliminated_fisher_residual == 0
    assert res.pauli_magnetic_sign_verified is True
    assert res.pde_grid_points == 64
    assert res.pde_max_bispinor_diff < 1e-12
    assert res.pde_max_total_density_diff < 1e-12
    assert res.pde_max_s3_norm_drift < 1e-12


def test_williams_fermion_parity_and_planck_inversion() -> None:
    res = prove_williams_fermion_parity_and_planck_inversion()
    assert round(res.horn_spinodal_exact_coeff, 3) == 19.016
    assert res.core_moment_identity_residual == 0
    assert res.calibration_matrix_det == -2
    assert res.inverted_c_star_residual == 0
    assert res.inverted_hbar_residual == 0
    assert res.inverted_g_eff_residual == 0
    assert res.williams_su2_traces == {-3: -1, -1: -1, 0: 1, 1: -1, 2: 1, 3: -1, 6: 1}
    assert res.hopf_wilczek_zee_phase_q1 == -1
    assert res.baryon_number_triplet == sp.Integer(1)


def test_moduli_kl_htheorem_and_chiral_core_trapping() -> None:
    res = analyze_moduli_kl_htheorem_and_chiral_core_trapping()
    assert res.kl_continuity_identity_residual == 0
    assert res.curved_fp_mass_conservation_err < 1e-12
    assert res.curved_kl_initial > 0.0
    assert res.curved_kl_final < 0.05 * res.curved_kl_initial
    assert res.curved_kl_monotone_decay is True
    assert res.k0_dirac_ode_sign_verified is True
    assert abs(res.chiral_critical_mu_y - 1.3626773296) < 1e-8
    assert res.chiral_spectral_flow_energies[1.0] > 0.2
    assert abs(res.chiral_spectral_flow_energies[1.362677329601]) < 1e-7
    assert res.chiral_spectral_flow_energies[2.0] < -0.4


def test_strong_field_love_matcher_and_beltrami_scale() -> None:
    res = analyze_strong_field_love_matcher_and_beltrami_scale()
    assert abs(res.s0_bounce_crit - 1.931706259) < 1e-8
    assert res.bvp_n2_at_0p060 > 0.0
    assert res.bvp_n2_at_0p065 < 0.0
    assert res.bvp_min_lapse_at_0p065 > 0.97
    assert res.hinderer_newtonian_limit_residual == 0
    assert res.hinderer_schwarzschild_bh_zero == 0
    assert res.beltrami_curl_max_err < 1e-14
    assert res.beltrami_lamb_force_max_err < 1e-13
    assert max(abs(v - 2.0) for v in res.beltrami_isotropy_diag) < 1e-14
    assert 1.65 < res.dk_over_lpl_n1 < 1.75
    assert 1.65e3 < res.dk_over_lpl_n1e6 < 1.75e3
    assert 6.0e15 < res.mu_uv_n1e6_gev < 8.5e15
