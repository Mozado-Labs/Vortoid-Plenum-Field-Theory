"""Tests for Pillar 54: Foundational Fluid-Mechanical Closures."""

from __future__ import annotations

import pytest

from pft5.cellular_euler_em_skyrme_and_disclination_bridge import ALPHA_EM_CODATA_INV
from pft5.foundational_fluid_core_virial_and_12cell_em import (
    verify_inscribed_horn_core_biot_savart_and_bernoulli_wall,
    verify_laguerre_woltjer_anticoarsening_and_branch_synthesis,
    verify_standing_vortex_nec_and_coframe_subtraction,
    verify_twelve_cell_whitney_maxwell_and_tortuosity_alpha_em,
)


@pytest.mark.slow
def test_standing_vortex_nec_and_coframe_subtraction() -> None:
    res = verify_standing_vortex_nec_and_coframe_subtraction()
    assert res.w_circ_kr * 3 == -1 and res.nec_circ_coeff * 3 == 2
    assert res.w_flux_b == 1 and res.nec_flux_b_coeff == 2
    assert res.w_line_1d * 3 == -1 and res.nec_line_coeff * 3 == 2
    assert res.w_wall_2d * 3 == -2 and res.nec_wall_coeff * 3 == 1
    assert res.w_four_form == -1 and res.nec_four_form_residual == 0
    assert res.sec_wall_coeff == -1
    assert res.sum_nec_positivity_residual == 0
    assert res.twelve_cell_shear_prestress_norm < 1e-14
    assert res.twelve_cell_toroidal_dipole_sum == 0.0
    assert res.twelve_cell_poloidal_dipole_sum == 0.0
    assert res.twelve_cell_net_handedness == 0
    assert res.volumetric_prestress_equilibrium_residual == 0
    assert res.perturbation_tegr_vacuum_residual == 0


@pytest.mark.slow
def test_inscribed_horn_core_biot_savart_and_bernoulli_wall() -> None:
    res = verify_inscribed_horn_core_biot_savart_and_bernoulli_wall()
    assert res.symbolic_face_inscription_residual == 0
    assert abs(res.horn_volume_fraction_exact - 0.263029) < 1e-5
    assert res.horn_quadrature_vol_err < 1e-13
    assert res.d2d_xz_symmetry_max_err < 1e-12
    assert res.core_to_total_energy_p4 < res.core_to_total_energy_p5 < res.core_to_total_energy_p6
    assert res.confined_e_par_over_e_perp_by_degree[6] > 2.5
    assert res.confined_vs_empty_anisotropy_factor > 20.0
    assert abs(res.strain_dln_ratio_dln_roverr_p6) > 0.05
    assert res.beltrami_corner_stagnation_max_sq < 1e-26
    assert res.beltrami_face_vs_corner_pressure_drop > 5.0
    assert res.beltrami_port_suction_ratio > 1.80
    assert res.coxeter_normal_pressure_jump_err < 1e-12
    assert res.hopf_bending_flat_zero_err == 0.0
    assert res.hopf_bending_curved_positive > 1e-4


@pytest.mark.slow
def test_twelve_cell_whitney_maxwell_and_tortuosity_alpha_em() -> None:
    res = verify_twelve_cell_whitney_maxwell_and_tortuosity_alpha_em()
    assert res.rt0_mass_matrix_err < 1e-14
    assert res.rt0_uniform_b_exact_max_err < 1e-13
    assert res.nd0_uniform_e_exact_max_err < 1e-13
    assert res.fe_gauge_zero_max < 1e-13
    for c1, c2 in res.fe_c_sq_by_dir.values():
        assert abs(c1 - 1.0) < 2e-3 and abs(c2 - 1.0) < 2e-3
    assert res.fe_zeta4_100_err < 1e-4
    assert res.fe_zeta4_110_biref_err < 1e-4
    assert res.fe_zeta4_111_err < 1e-4
    assert abs(res.tortuosity_uniform_p10 - 1.0) < 1e-12
    assert res.tortuosity_bubble_by_degree[6] < res.tortuosity_bubble_by_degree[8] < res.tortuosity_bubble_by_degree[10]
    assert res.tortuosity_belt_speed_by_degree[6] < res.tortuosity_belt_speed_by_degree[8] < res.tortuosity_belt_speed_by_degree[10]
    assert res.tortuosity_bubble_p8_to_p10_drift < 1e-4
    assert res.tortuosity_belt_p8_to_p10_drift < 6e-3
    assert abs(res.alpha_em_inv_ir_bubble_p10 - ALPHA_EM_CODATA_INV) / ALPHA_EM_CODATA_INV < 0.025
    assert abs(res.alpha_em_inv_ir_belt_speed_p10 - ALPHA_EM_CODATA_INV) / ALPHA_EM_CODATA_INV < 0.035
    assert res.alpha_em_inv_ir_belt_speed_p10 < res.alpha_em_inv_ir_bubble_p10 < ALPHA_EM_CODATA_INV < res.alpha_em_inv_ir_uniform_dec
    assert res.eta_em_open_vs_closed_zs_ratio > 8.5


@pytest.mark.slow
def test_laguerre_woltjer_anticoarsening_and_branch_synthesis() -> None:
    res = verify_laguerre_woltjer_anticoarsening_and_branch_synthesis()
    assert res.power_total_volume_err < 1e-12
    assert res.aurenhammer_jacobian_spec_err < 1e-3
    assert res.woltjer_hessian_spec_err < 1e-3
    assert abs(res.single_seed_woltjer_curv - 0.625) < 2e-3
    for eps, slope in res.plateau_area_linear_slopes.items():
        assert eps > 0.0 and slope < -10.0
    assert res.monolithic_xi_heal_ng1e6_over_dk > 2.0e5
    assert abs(res.distributed_filament_lambda_min_ng1e6 - 1.0e-3) < 1e-12
    assert res.idler_subluminal_margin_ratio >= 10.0
