"""Tests for Pillar 49: Primordial 2D Seam Accretion, Theorem 11.1 Imperfection Proof,
Idler Micro-Eddy Anti-Clashing Bipartition, and 3D Two-Grain Seam-Traversal Closures.
"""

from __future__ import annotations

import sympy as sp

from pft5.seam_accretion_and_traversal_audit import (
    verify_idler_micro_eddy_bipartite_anticlashing,
    verify_kahler_dirac_seam_spectrum_and_odd_cycles,
    verify_kport_tearing_wall_and_tweakb_seam_window,
    verify_theorem11_1_birefringence_and_jello_rigidity,
    verify_two_grain_voronoi_dec_and_skyrme_neutrality,
)


def test_theorem11_1_birefringence_and_jello_rigidity() -> None:
    res = verify_theorem11_1_birefringence_and_jello_rigidity()
    assert res.zero_addition_redshift_identity_residual == 0
    assert res.delta_zeta4_vor_110 == sp.Rational(1, 12)
    assert res.delta_n_110_over_kdk_sq == sp.Rational(1, 24)
    assert 7.0e-32 < res.d_k_crit_1mev_1gpc_m < 8.5e-32
    assert 250.0 < res.e_crit_planck_1gpc_mev < 320.0
    assert res.delta_phi_1mev_lhaaso_rad > 1e7
    assert res.delta_phi_1mev_susy_rad > 1e3
    assert res.delta_phi_1mev_planck_rad < 1e-6
    assert res.nye_fourier_compatibility_residual == 0
    assert res.jello_michelson_morley_overshoot > 1e16


def test_kport_tearing_wall_and_tweakb_seam_window() -> None:
    res = verify_kport_tearing_wall_and_tweakb_seam_window()
    assert res.b_solid_planck_pa > 1e112
    assert res.b_solid_susy_pa > 1e101
    assert res.b_solid_lhaaso_pa > 1e97
    assert res.eps_max_planck < 1e-60 and res.eps_max_lhaaso < 1e-53
    assert res.dt_halt_planck_s < 1e-42 and res.dt_halt_lhaaso_s < 1e-35
    assert res.xi_min_18tev_susy_m < res.xi_tb_lo_susy_m < res.xi_tb_hi_susy_m < res.xi_max_pol_susy_m
    assert res.xi_min_18tev_lhaaso_m < res.xi_tb_lo_lhaaso_m < res.xi_tb_hi_lhaaso_m < res.xi_max_pol_lhaaso_m
    assert res.grain_ripple_phi_1cm < 1e-55
    assert 4.5 < res.rim_wait_time_gyr < 5.2
    assert res.rim_1d_optical_depth_18tev_lhaaso < 1e-21
    assert res.proportional_shrinking_alpha_drift_residual == 0
    assert res.proportional_shrinking_lpl_dk_ratio_residual == 0
    assert 3.0e-15 < res.xi_holo_t0_m < 4.5e-15
    assert 5.0e-6 < res.xi_holo_reh_10e13_t0_m < 2.0e-5
    assert 5.0e-30 < res.xi_crystallon_init_m < 8.0e-30
    assert res.xi_min_18tev_lhaaso_m < res.xi_crystallon_prompt_t0_m < res.xi_crystallon_grav_reh_t0_m < res.xi_max_pol_lhaaso_m
    assert res.xi_min_18tev_susy_m < res.xi_crystallon_prompt_t0_m < res.xi_crystallon_grav_reh_t0_m < res.xi_max_pol_susy_m
    assert res.xi_holo_reh_10e13_t0_m < res.xi_crystallon_prompt_t0_m


def test_two_grain_voronoi_dec_and_skyrme_neutrality() -> None:
    res = verify_two_grain_voronoi_dec_and_skyrme_neutrality()
    assert res.unrel_chi == 0 and res.lloyd_chi == 0
    assert res.unrel_min_hodge_star > 0.0 and res.lloyd_min_hodge_star > 0.0
    assert res.unrel_elec_hodge_err < 1e-11 and res.unrel_mag_hodge_err < 1e-11
    assert res.lloyd_elec_hodge_err < 1e-11 and res.lloyd_mag_hodge_err < 1e-11
    assert abs(res.unrel_maxwell_c2_across[0] - 1.0) < 1e-5
    assert abs(res.unrel_maxwell_c2_across[1] - 1.0) < 1e-5
    assert abs(res.lloyd_maxwell_c2_across[0] - 1.0) < 1e-5
    assert abs(res.lloyd_maxwell_c2_across[1] - 1.0) < 1e-5
    assert abs(res.unrel_quartic_ratio_2k_over_k - 4.0) < 0.05
    assert res.unrel_pointwise_skyrme_trace_err < 1e-12
    assert res.lloyd_pointwise_skyrme_trace_err < 1e-12
    assert res.unrel_global_skyrme_stiff_err < 1e-11
    assert res.lloyd_global_skyrme_stiff_err < 1e-11
    assert res.neutral_proton_pinning_lhaaso_ev < 1e-15
    assert res.neutral_proton_pinning_planck_ev < 1e-30
    assert res.baryon_form_factor_sq_exponent_lhaaso > 1e12


def test_kahler_dirac_seam_spectrum_and_odd_cycles() -> None:
    res = verify_kahler_dirac_seam_spectrum_and_odd_cycles()
    assert res.unrel_pentagon_faces >= 25 and res.unrel_heptagon_faces >= 7
    assert res.lloyd_pentagon_faces >= 25 and res.lloyd_heptagon_faces >= 7
    assert res.gamma_zero_modes_unrel == 8 and res.gamma_zero_modes_lloyd == 8
    assert res.nonzero_k_zero_modes_unrel == 0 and res.nonzero_k_zero_modes_lloyd == 0
    for c_s in res.acoustic_4taste_speeds_unrel_kz + res.acoustic_4taste_speeds_lloyd_kz:
        assert abs(c_s - 1.0) < 1e-4
    assert res.optical_gap_unrel > 0.65 and res.optical_gap_lloyd > 0.65
    assert res.chiral_anticomm_err < 1e-12


def test_idler_micro_eddy_bipartite_anticlashing() -> None:
    res = verify_idler_micro_eddy_bipartite_anticlashing()
    assert res.symbolic_odd_cycle_subdivided_parity == 0
    assert res.zero_slip_idler_residual == 0
    assert res.raw_is_bipartite is False
    assert res.frustrated_seam_faces_count > 0
    assert res.frustrated_contacts_after == 0
    assert res.subdivided_quotient_is_bipartite is True
    assert res.subdivided_supercell_is_bipartite is True
    assert res.min_eddy_centroid_dist > 1e-3
    assert res.max_nonclashing_eddy_radius > 5e-4
