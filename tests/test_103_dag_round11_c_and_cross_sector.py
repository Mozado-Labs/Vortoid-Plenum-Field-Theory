"""Pillar 103 (Milestone 62-DAG Lock #2): Round 11 Drill C & Cross-Sector CERTIFIED_BU Closures."""

from __future__ import annotations

import pytest

from pft5.dag_round11_c_and_cross_sector_closures import (
    verify_continuum_whitney_nedelec_feec_supertrace_and_birefringence_contrast,
    verify_light_nuclear_magic_fr_helicity_and_coulomb_splitting,
    verify_sodalite_spin_ice_transfer_matrix_and_emergent_coulomb_monopoles,
    verify_spinning_gyraton_vsi_zero_vdvz_b4_propagator_and_knds_inradius,
    verify_vacuum_cavitation_spinodal_margin_and_nonlinear_lambda_expansion,
)

pytestmark = pytest.mark.slow


def test_sodalite_spin_ice_transfer_matrix_and_emergent_coulomb_monopoles() -> None:
    res = verify_sodalite_spin_ice_transfer_matrix_and_emergent_coulomb_monopoles()
    assert res.z_seam_edge_count == 4
    assert (res.w12_exact, res.w24_exact, res.w36_exact) == (546, 127794, 37358874)
    assert abs(res.lam2 - 100.0) < 1e-10
    assert res.w_inf_per_vtx > 1.60
    assert res.xi_z_cells > 0.8
    assert res.monopole_w_d1 == 305 and res.monopole_w_d2_nontwin == 262 and res.monopole_w_d3 == 248
    assert res.worm_max_div == 0
    assert res.worm_chi_flux_l2 > 1.0 and res.worm_chi_flux_l3 > 1.0


def test_vacuum_cavitation_spinodal_margin_and_nonlinear_lambda_expansion() -> None:
    res = verify_vacuum_cavitation_spinodal_margin_and_nonlinear_lambda_expansion()
    assert res.kbulk_at_spinodal_res == 0
    assert res.universal_margin_exact_3_3_4 is True
    assert res.pure_spinodal_stress_res == 0
    assert res.lambda_taylor_3rd_res == 0
    assert res.sweep_min_ratio > 3.0**0.75


def test_light_nuclear_magic_fr_helicity_and_coulomb_splitting() -> None:
    res = verify_light_nuclear_magic_fr_helicity_and_coulomb_splitting()
    assert res.b2_deuteron_selected is True
    assert res.b3_he3_h3_selected is True
    assert res.b4_alpha_magic_selected is True
    assert res.b7_b_star_err < 1e-4
    assert res.b7_irwin_krusch_rigid_7_2_selected is True
    assert res.helicity_b1_to_b4_max_err < 5e-3
    assert res.binding_per_a_monotonic_b1_to_b7 is True
    assert res.c3_tetrahedral_l6 > res.c3_monopole > 0.45


def test_spinning_gyraton_vsi_zero_vdvz_b4_propagator_and_knds_inradius() -> None:
    res = verify_spinning_gyraton_vsi_zero_vdvz_b4_propagator_and_knds_inradius()
    assert res.gyraton_vsi_all_zero is True
    assert res.gyraton_axial_null_and_exact is True
    assert res.gyraton_el_16_err < 1e-8
    assert res.gyraton_dirac_nilpotent_res == 0
    assert res.b4_phys_beta_over_alpha_max_err < 1e-5
    assert res.b4_full_pinv_beta_over_alpha_max_err < 1e-5
    assert res.b4_alpha_max_err < 1e-4
    assert res.knds_horizon_inradius_exact is True
    assert res.knds_horizon_packing_exact is True


def test_continuum_whitney_nedelec_feec_supertrace_and_birefringence_contrast() -> None:
    res = verify_continuum_whitney_nedelec_feec_supertrace_and_birefringence_contrast()
    assert res.nilpotency_err < 1e-14
    assert res.const_1form_repro_err < 1e-12
    assert res.nedelec_diag_ratio_err < 1e-12
    assert res.c_em_sq_max_err < 1e-4
    assert res.zeta4_100_superluminal_err < 5e-4
    assert res.zeta4_110_birefringence_err < 5e-4
    assert res.witten_26_bijection_err < 1e-13
    assert res.ray_singer_unity_err < 1e-13
