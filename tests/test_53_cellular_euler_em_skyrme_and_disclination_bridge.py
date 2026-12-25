"""Tests for Pillar 53: 3D Cellular Euler-Clebsch Bridge (Priority 2 & Related Closures)."""

from __future__ import annotations

import pytest

from pft5.cellular_euler_em_skyrme_and_disclination_bridge import (
    ALPHA_EM_CODATA_INV,
    verify_hydrodynamic_disclination_kibble_zurek_window,
    verify_quaternion_hopf_skyrme_couplings_and_nucleon_bvp,
    verify_warped_disphenoid_piola_stiffness_and_collar_waveguide,
    verify_zhukovsky_stokes_bevel_capacitance_and_alpha_em_bridge,
)


@pytest.mark.slow
def test_warped_disphenoid_piola_stiffness_and_collar_waveguide() -> None:
    res = verify_warped_disphenoid_piola_stiffness_and_collar_waveguide()
    assert abs(res.lambda1_by_degree[7] - 4.542088) < 1e-4
    assert res.kinetic_share_par_p7 < (1.0 / 3.0) < res.kinetic_share_perp_p7
    assert res.kinetic_share_trace_err < 1e-13
    assert res.hellmann_feynman_max_err < 1e-8
    assert res.twelve_cell_prestress_norm < 1e-14
    assert res.symbolic_twelve_cell_isotropy_residual == 0
    for deg in (5, 6, 7):
        assert res.curv_tet_by_degree[deg] > 0.0
        assert res.curv_orth_by_degree[deg] > 0.0
        assert res.curv_t2g_xy_by_degree[deg] > 0.0
        assert res.curv_t2g_xz_by_degree[deg] > 0.0
    assert res.curv_tet_by_degree[5] > res.curv_tet_by_degree[6] > res.curv_tet_by_degree[7] > 0.0
    assert res.curv_orth_by_degree[5] > res.curv_orth_by_degree[6] > res.curv_orth_by_degree[7] > 0.0
    assert res.curv_t2g_xy_by_degree[5] > res.curv_t2g_xy_by_degree[6] > res.curv_t2g_xy_by_degree[7] > 0.0
    assert res.curv_t2g_xz_by_degree[5] > res.curv_t2g_xz_by_degree[6] > res.curv_t2g_xz_by_degree[7] > 0.0
    assert res.p6_to_p7_max_curv_rel_drift < 0.10
    assert 0.5 < res.eta_k_voigt_euler_p7 < res.eta_k_equipartition
    assert 0.75 < res.dk1_over_lpl_voigt_euler < res.dk1_over_lpl_equipartition < 1.3
    assert res.collar_c1_ratio_residual == 0
    assert res.collar_c2_circle_aperture_err < 1e-15
    assert abs(res.collar_c2_iris_exponent - 0.457107) < 1e-5
    assert res.collar_c2_rel_diff_from_half < 0.09
    assert res.collar_ppn_rescaling_alpha_residual == 0
    assert res.collar_ppn_rescaling_beta_residual == 0
    assert res.collar_c3_empty_cavity_anisotropy < 0.10


def test_zhukovsky_stokes_bevel_capacitance_and_alpha_em_bridge() -> None:
    res = verify_zhukovsky_stokes_bevel_capacitance_and_alpha_em_bridge()
    assert res.symbolic_zs_laplacian_residual == 0
    assert res.symbolic_zs_div_residual == 0
    assert all(x == 0 for x in res.symbolic_zs_curl_residual)
    assert all(w == 0 for w in res.symbolic_zs_wall_flux_residuals)
    assert res.exact_i_rig_par * 15 == 16
    assert res.exact_i_zs_par * 45 == 32
    assert res.galerkin_i_zs_y_err_p4 < 1e-14
    i4, i6, i8, i10 = (res.i_zs_perp_by_degree[p] for p in (4, 6, 8, 10))
    assert i4 > i6 > i8 > i10
    assert abs(i10 - 0.412292) < 1e-4
    assert res.i_zs_perp_p8_to_p10_rel_drift < 5e-5
    assert abs(res.i_zs_iso_over_vol - 0.095981) < 1e-4
    assert res.barycentric_gram_max_err < 1e-15
    assert res.skew_axis_capacitance_over_eps0_dk * 3 == 4
    assert res.symbolic_triple_cancellation_residual == 0
    assert res.scheme_b_alpha_em_inv_ir < ALPHA_EM_CODATA_INV < res.scheme_a_alpha_em_inv_ir
    assert abs(res.scheme_ab_ir_midpoint - ALPHA_EM_CODATA_INV) / ALPHA_EM_CODATA_INV < 0.01
    assert 0.5 < res.scheme_c_josephson_alpha0_inv < 1.5
    assert 2.0 < res.scheme_c_cavity_zs_alpha0_inv < 4.0


def test_quaternion_hopf_skyrme_couplings_and_nucleon_bvp() -> None:
    res = verify_quaternion_hopf_skyrme_couplings_and_nucleon_bvp()
    assert res.quaternion_hopf_so4_residual == 0
    assert res.symbolic_eta6_cancellation_residual == 0
    assert 1.30 < res.eta6_derived < 1.42
    assert res.bvp_3grid_f1_max_drift < 1e-6
    assert res.bvp_derrick_virial_rel_err < 1e-6
    assert res.bvp_sec_min_val > 0.0
    assert res.lambda_rot_2 > 0.0 and res.lambda_rot_4 > 0.0 and res.lambda_rot_6 > 0.0
    assert res.w4_rot_fraction > 0.85
    assert res.neutron_r2_skyrme < 0.0
    assert -0.25 < res.neutron_to_proton_r2_ratio < -0.08


def test_hydrodynamic_disclination_kibble_zurek_window() -> None:
    res = verify_hydrodynamic_disclination_kibble_zurek_window()
    assert res.symbolic_frank_tension_pos is True
    assert res.xi_holo_floor_t0_m < res.xi_kz_stretched_t0_m
    assert res.xi_kz_stretched_t0_m < res.xi_kelvin_coarsened_ng1e6_t0_m < res.xi_kelvin_coarsened_ng1_t0_m
    assert res.dphi_rms_10tev_ng1_kz_rad < 1e-2
    assert res.dphi_rms_100mev_ng1_kelvin_rad < 1e-12
    assert res.dphi_rms_100mev_ng1e6_kelvin_rad < 1e-8
    assert res.rayleigh_l_scat_10tev_ng1_over_dhub > 1e20
    assert res.rayleigh_l_scat_10tev_ng1e6_over_dhub > 1e15
    assert res.holo_margin_decades_kz > 7.5
