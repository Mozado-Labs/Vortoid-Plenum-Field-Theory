"""Suite 96 (Milestone 55): Poincare-Dual Sodalite T_Del Maxwell (Harmonic Speed Law &
r_J = 2 Zero-Birefringence), T_Vor Crystallographic Grade-Parity / Local Euler / P_ph
Protection, Exact 12-Vortoid Sodalite Ice Horizon Calibration (W_12 = 546), and UV Guardrails.
"""

from __future__ import annotations

import sympy as sp

from pft5.sodalite_dual_maxwell_ice_and_tvor_crystallography import (
    verify_dual_tdel_sodalite_maxwell_and_zero_birefringence,
    verify_sodalite_vortex_ice_enumeration_and_horizon_calibration,
    verify_tvor_grade_parity_local_euler_and_ph_protection,
    verify_uv_unification_strategies_and_nogo_guardrails,
)


def test_dual_tdel_sodalite_maxwell_and_zero_birefringence() -> None:
    res = verify_dual_tdel_sodalite_maxwell_and_zero_birefringence()
    assert res.tvor_counts == (2, 14, 24, 12)
    assert res.tdel_counts == (12, 24, 14, 2)
    assert res.tdel_chi == 0
    assert res.sodalite_blowup_exact is True
    assert res.num_bevel_edges == 24
    assert res.laplacian_spectrum_err < 1e-13
    assert abs(res.hodge_ratio_sq_over_hex - 3.0) < 1e-12
    assert res.sq_area_tensor_err < 1e-13
    assert res.hex_area_tensor_err < 1e-13
    assert res.dual_nilpotency_d1d0_err < 1e-14
    assert res.dual_nilpotency_d2d1_err < 1e-14
    assert res.generic_k_ranks == (12, 12, 2)
    assert (res.gauss_zero_modes, res.photon_modes, res.optical_modes) == (12, 2, 10)
    assert res.sympy_f_iso_r3_deriv_residual == 0
    assert res.sympy_f_iso_r3_second_deriv == sp.Rational(1, 64)
    assert res.sympy_r3_voronoi_match_residuals == (0, 0)
    assert res.sympy_r2_zero_birefringence_residual == 0
    assert res.sympy_r2_isotropic_zeta4 == sp.Rational(2, 9)
    assert res.max_c2_harmonic_law_err < 1e-5
    assert res.max_c2_isotropy_spread < 1e-5
    assert res.max_zeta4_universal_law_err < 1e-5
    assert res.r2_max_birefringence < 1e-6
    assert res.r2_max_diff_from_two_ninths < 1e-5
    assert abs(res.r3_birefringence_110 - 1.0 / 12.0) < 1e-5


def test_tvor_grade_parity_local_euler_and_ph_protection() -> None:
    res = verify_tvor_grade_parity_local_euler_and_ph_protection()
    assert (res.even_dim, res.odd_dim) == (26, 26)
    assert res.block_factorization_err < 1e-14
    assert res.even_laplacian_diag_err < 1e-14
    assert res.odd_laplacian_diag_err < 1e-14
    assert res.k0_real_skew_err < 1e-14
    assert 3.00 < res.c_sea_nk8 < 3.04
    assert res.c_sea_grid_drift < 5e-3
    assert res.simplex_multiplicities == (1, 2, 4, 6, 24)
    assert res.w_tot_cell == sp.Rational(13, 3)
    assert res.w_even_cell == sp.Rational(13, 6)
    assert res.w_odd_cell == sp.Rational(13, 6)
    assert res.chi_loc_cell == 0
    assert res.partition_of_unity_err < 1e-14
    assert res.ph_unitarity_err < 1e-14
    assert res.ph_hkd_invariance_err < 1e-14
    assert res.ph_dn_flip_err < 1e-14
    assert res.ph_dn_sq_invariance_err < 1e-14
    assert res.ph_mass_flip_err < 1e-14
    assert res.fock_exchange_identity_err < 1e-14


def test_sodalite_vortex_ice_enumeration_and_horizon_calibration() -> None:
    res = verify_sodalite_vortex_ice_enumeration_and_horizon_calibration()
    assert res.transfer_matrix_sector_counts == (1, 64, 416, 64, 1)
    assert res.w12_sympy_transfer == 546
    assert res.w12_exhaustive_enum == 546
    assert all(r == 0 for r in res.t2_eigenvalue_residuals)
    assert res.w12_exhaustive_enum > res.pauling_lower_bound
    assert res.cut_edge_count == 8
    assert res.distinct_boundary_strings == 70
    assert res.schmidt_weight_distribution == {1: 2, 4: 36, 9: 16, 16: 16}
    assert res.s_ee_8_formula_err < 1e-14
    assert abs(res.s_ee_8_bits_exact_formula - 5.853802546148735) < 1e-6
    assert abs(res.s_ee_single_channel_bits - 0.7317253182685919) < 1e-6
    assert abs(res.s_ee_dual_tp_bits - 1.4634506365371838) < 1e-6
    assert abs(res.s_ee_dual_tp_kB - 1.0143860772742317) < 1e-5
    assert res.rho_bond_so3_sympy_residual == 0
    assert abs(res.dk_over_lpl_so3_finite - 1.03721) < 1e-4
    assert abs(res.dk_over_lpl_so3_asymp - 1.19155) < 1e-4
    assert 1.00 < res.dk_over_lpl_100_finite < 1.02
    assert 0.84 < res.dk_over_lpl_raw_facet_finite < 0.86


def test_uv_unification_strategies_and_nogo_guardrails() -> None:
    res = verify_uv_unification_strategies_and_nogo_guardrails()
    assert res.sympy_plebanski_det_e_residual == 0
    assert (res.grade2_bivector_dim, res.grade2_kr_2form_dim) == (6, 6)
    assert res.sympy_fisher_bohm_1over8_residual == 0
    assert res.proca_curvature_positive_at_unit > 0.0
    assert res.proca_curvature_vanishes_at_t0_zero == 0
    assert res.sympy_single_coupling_pvac_degeneracy_residual == 0
