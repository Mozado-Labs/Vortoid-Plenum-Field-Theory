"""Tests for Pillar 43: High-impact 2024-2026 mathematical physics closures across simplicial Cartan-Regge torsion, T_Vor Kahler-Dirac index & curved lattice SUSY, bundle-valued DEC d^nabla, stealthy hyperuniform Voronoi foams, 3-form black bounces & evanescent dark energy, and soliton universal D-term / Komar-Lichnerowicz identities."""

from __future__ import annotations

import pytest
import sympy as sp

from pft5.modern_simplicial_and_soliton_closures import (
    verify_bundle_valued_dec_and_discrete_bianchi_on_tvor,
    verify_first_order_simplicial_cartan_regge_torsion,
    verify_soliton_noether_identities_and_universal_d_term_relation,
    verify_stealthy_hyperuniform_incompressible_rayleigh_suppression,
    verify_threeform_black_bounce_and_evanescent_dark_energy,
    verify_tvor_kahler_dirac_index_and_curved_lattice_susy,
)

pytestmark = pytest.mark.slow


def test_first_order_simplicial_cartan_regge_torsion() -> None:
    res = verify_first_order_simplicial_cartan_regge_torsion()
    assert res.n_simplices_4d == 10
    assert res.n_interior_hinges == 4
    assert res.n_timelike_hinges == 3
    assert res.n_spacelike_hinges == 1
    assert res.fine_triangulation_satisfied is True
    assert res.max_hinge_spectral_radius < 0.5
    assert res.off_shell_torsion_norm > 1e-2
    assert res.off_shell_so13_gauge_invariance_err < 1e-13
    assert res.torsion_free_compatibility_err < 1e-13
    assert res.tetrahedral_bivector_closure_err < 1e-14
    assert res.ecr_vs_regge_action_err < 1e-13
    assert res.palatini_holonomy_gradient_max < 1e-12


def test_tvor_kahler_dirac_index_and_curved_lattice_susy() -> None:
    res = verify_tvor_kahler_dirac_index_and_curved_lattice_susy()
    assert res.tvor_euler_characteristic == 0
    assert res.gp_euler_characteristic == -12
    assert res.tvor_resolvent_index_err < 1e-13
    assert res.gp_resolvent_index_err < 1e-12
    assert res.tvor_det_factorization_rel_err < 1e-12
    assert res.gp_det_factorization_rel_err < 1e-12
    assert res.tvor_bz_nonzero_min_sv > 1e-2
    assert res.gp_bz_flat_zero_modes_every_k == 12
    assert res.disphenoid_cavity_euler_index == 1
    assert res.disphenoid_boundary_euler_char == 2
    assert res.disphenoid_cavity_resolvent_err < 1e-14
    assert res.curved_susy_supercharge_commutator_err < 1e-13
    assert res.curved_susy_boson_fermion_spec_err < 1e-13


def test_bundle_valued_dec_and_discrete_bianchi_on_tvor() -> None:
    res = verify_bundle_valued_dec_and_discrete_bianchi_on_tvor()
    assert res.su2_gauge_cov_d0_err < 1e-14
    assert res.su2_gauge_cov_d1_err < 1e-14
    assert res.su2_gauge_cov_d2_err < 1e-14
    assert res.pure_gauge_d_sq_zero_err < 1e-14
    assert res.curved_d2_psi_cup_err < 1e-14
    assert res.curved_d2_omega_cup_err < 1e-14
    assert res.abelian_bianchi_12cells_err < 1e-14
    assert res.nonabelian_mult_bianchi_12cells_err < 1e-14
    assert res.nonabelian_twisted_bianchi_12cells_err < 1e-14
    assert res.pauli_lichnerowicz_zeeman_residual == 0


def test_stealthy_hyperuniform_incompressible_rayleigh_suppression() -> None:
    res = verify_stealthy_hyperuniform_incompressible_rayleigh_suppression()
    assert res.n_cells == 64
    assert 0.15 < res.stealthiness_chi < 0.35
    assert res.max_sk_below_cutoff < 1e-11
    assert res.voronoi_volume_sum_err < 1e-12
    assert res.min_cell_volume > 0.0
    assert res.shu_born_rayleigh_integral < 1e-10
    assert res.poisson_born_rayleigh_integral > 1.0
    assert res.suppression_ratio > 1e11
    assert 0.0 < res.out_of_sample_window_fano_factor < 0.25
    assert res.uncorrelated_so3_anisotropy_variance > 1e-5


def test_threeform_black_bounce_and_evanescent_dark_energy() -> None:
    res = verify_threeform_black_bounce_and_evanescent_dark_energy()
    assert res.sv_kretschmann_m0_limit_residual == 0
    assert res.sv_shadow_impact_b_crit_residual == 0
    assert res.sv_phantom_phi_prime_sq_residual == 0
    assert res.sv_threeform_anisotropy_match_residual == 0
    assert res.kaloper_gauss_jump_residual == 0
    assert res.kaloper_lambda_step_negative is True
    assert res.kaloper_g_dot_zero == sp.Integer(0)
    assert 1.0e-3 < res.kaloper_cs_birefringence_rad_unit_ratio < 1.3e-3


def test_soliton_noether_identities_and_universal_d_term_relation() -> None:
    res = verify_soliton_noether_identities_and_universal_d_term_relation()
    assert res.rot_kinetic_stress_identity_residuals == (0, 0, 0, 0)
    assert res.pure_bps_d_term_exact == sp.Integer(0)
    assert res.pure_bps_universal_inertia_residual == 0
    assert max(res.flat_bvp_noether_residuals_n0_to_4) < 1e-6
    assert res.flat_bvp_d_term < 0.0
    assert res.flat_bvp_universal_dterm_rel_err < 1e-8
    assert res.curved_komar_vs_lichnerowicz_rel_err_002 < 1e-6
    assert res.curved_komar_vs_lichnerowicz_rel_err_008 < 1e-6
    assert res.curved_komar_vs_adm_rel_err_008 < 1e-6
