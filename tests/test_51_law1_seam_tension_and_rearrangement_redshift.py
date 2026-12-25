"""Tests for Pillar 51: Law 1 Grain-Seam Neutrality, 3D Kantorovich (22 -> 23) Seam
Rearrangement, and Autonomous Static-Box Plenum Rearrangement-to-Redshift Rate Theory.
"""

from __future__ import annotations

from pft5.law1_seam_tension_and_rearrangement_redshift import (
    verify_3d_seam_cell_addition_and_proportional_shrinkage,
    verify_continuum_and_simplicial_law1_seam_neutrality,
    verify_kantorovich_laguerre_equal_volume_seam_relaxation,
    verify_plenum_rearrangement_rate_laws_and_redshift_fit,
)


def test_continuum_and_simplicial_law1_seam_neutrality() -> None:
    res = verify_continuum_and_simplicial_law1_seam_neutrality()
    assert res.twist_tegr_scalar_residual == 0
    assert res.twist_solid_214_coeff == 10
    assert res.tilt_tegr_scalar_residual == 0
    assert res.euler_darboux_metric_err == 0
    assert res.euler_darboux_bdy_residual == 0
    assert res.concrete_euler_symmetry_err < 1.0e-13
    assert res.delaunay_cross_seam_hinges > 20
    assert res.delaunay_five_tet_hinges > 0 and res.delaunay_seven_tet_hinges > 0
    assert res.max_regge_dihedral_deficit < 1.0e-12
    assert res.locked_solid_frame_mismatch_sq > 0.8
    assert res.palatini_procrustes_torsion_res < 1.0e-14
    assert res.palatini_odd_loop_holonomy_err < 1.0e-14


def test_kantorovich_laguerre_equal_volume_seam_relaxation() -> None:
    res = verify_kantorovich_laguerre_equal_volume_seam_relaxation()
    assert res.unweighted_max_vol_err > 0.5
    assert res.kantorovich_max_vol_err < 1.0e-11
    assert res.newton_iterations <= 8
    assert abs(res.target_cell_volume - 128.0 / 22.0) < 1.0e-12
    assert res.euler_char_chi == 0
    assert res.counts_22[3] == 22
    assert res.min_hodge_star > 0.0
    assert res.elec_hodge_err < 1.0e-11
    assert res.mag_hodge_err < 1.0e-11
    assert res.weighted_pyramid_vol_err < 1.0e-11
    assert res.odd_seam_faces_5_7[0] > 0 and res.odd_seam_faces_5_7[1] > 0
    assert res.gibbs_duhem_seam_work_residual == 0


def test_3d_seam_cell_addition_and_proportional_shrinkage() -> None:
    res = verify_3d_seam_cell_addition_and_proportional_shrinkage()
    assert res.unweighted_23_max_vol_err > 0.5
    assert res.kantorovich_23_max_vol_err < 1.0e-11
    assert res.newton_iterations_23 <= 8
    assert abs(res.target_cell_volume_23 - 128.0 / 23.0) < 1.0e-12
    assert abs(res.linear_shrinkage_ratio - res.exact_linear_shrinkage_ratio) < 1.0e-12
    assert abs(res.discrete_redshift_step - ((23.0 / 22.0) ** (1.0 / 3.0) - 1.0)) < 1.0e-12
    assert res.euler_char_chi_23 == 0
    assert res.counts_23[3] == 23
    assert res.min_hodge_star_23 > 0.0
    assert res.elec_hodge_err_23 < 1.0e-11
    assert res.mag_hodge_err_23 < 1.0e-11
    assert res.weighted_pyramid_vol_err_23 < 1.0e-11
    assert res.raw_23_is_bipartite is False
    assert res.frustrated_contacts_after_23 == 0
    assert res.subdivided_23_quotient_bipartite is True
    assert res.subdivided_23_supercell_bipartite is True
    assert res.min_eddy_centroid_dist_23 > 1.0e-3


def test_plenum_rearrangement_rate_laws_and_redshift_fit() -> None:
    res = verify_plenum_rearrangement_rate_laws_and_redshift_fit()
    assert res.symbolic_redshift_residual == 0
    assert res.symbolic_rate_hubble_residual == 0
    assert res.symbolic_soliton_dilution_residual == 0
    assert res.symbolic_rad_dilution_residual == 0
    assert res.ode_lookback_rel_err_z2p5 < 1.0e-6
    assert 1.5e-10 < res.present_addition_rate_per_yr < 2.5e-10
    assert 2.5 < res.cell_doubling_time_gyr < 4.5
    assert res.r1_const_rate_chi2 > 10000.0
    assert res.r2_seam_coasting_chi2 > 5000.0
    assert res.r3_tegr_4form_chi2 < 20.0
    assert res.r4_evanescent_3aii_chi2 < 20.0
    assert abs(res.r3_100_theta_star - 1.04092) < 0.002
    assert res.r4_bench_rate_ratio_240gyr < 0.40
    assert res.r4_bench_cell_count_suppression_240gyr > 1.0e5
