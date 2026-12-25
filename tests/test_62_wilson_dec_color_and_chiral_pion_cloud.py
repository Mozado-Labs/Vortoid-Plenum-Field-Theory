"""Test suite 62: Non-Abelian Wilson-DEC Plaquette Action, 12-Cell Color Homogenization & Chiral Pion-Cloud Closure."""

from __future__ import annotations

import pytest

from pft5.wilson_dec_color_and_chiral_pion_cloud import (
    NEUTRON_R2_PDG_FM2,
    PROTON_RMS_RADIUS_FM,
    verify_12cell_transverse_color_homogenization_and_2loop_rg,
    verify_kr_hopf_to_chiral_skyrme_and_yukawa_bvp,
    verify_vmd_and_chiral_pion_cloud_nucleon_radii,
    verify_wilson_dec_nonabelian_plaquette_action,
)


def test_wilson_dec_nonabelian_plaquette_action() -> None:
    res = verify_wilson_dec_nonabelian_plaquette_action()
    assert res.kelvin_complex_counts == (12, 24, 14, 2)
    assert res.square_plaquette_count == 6
    assert res.hex_plaquette_count == 8
    assert abs(res.weight_ratio_sq_over_hex - 3.0) < 1e-12
    assert res.weighted_area_tensor_max_err < 1e-13
    assert res.unweighted_area_tensor_max_err > 10.0
    assert res.su3_finite_gauge_invariance_err < 1e-14
    assert res.su2_finite_gauge_invariance_err < 1e-14
    assert res.abelian_kelvin_cell_bianchi_err < 1e-14
    assert 1.98 < res.richardson_o_a2_order < 2.02
    assert res.continuum_ym_rel_err_smallest_a < 3.0e-4
    assert res.noncommuting_field_cubic_anisotropy_err < 1.0e-9


@pytest.mark.slow
def test_12cell_transverse_color_homogenization_and_2loop_rg() -> None:
    res = verify_12cell_transverse_color_homogenization_and_2loop_rg()
    assert res.max_root_spectator_commutator_norm == 0.0
    assert res.p4_to_p5_rel_drift_color_belt < 1.0e-4
    assert res.max_color_cubic_isotropy_err < 1.0e-5
    assert 29.35 < res.a3_uv_homog_belt < 29.50
    assert res.homog_vs_required_rel_err < 0.006 < res.old_midpoint_rel_err
    assert res.alpha_s_mz_rel_err_vs_pdg < 0.02
    assert 225.0 < res.lambda_qcd5_homog_mev < 240.0
    assert 137.0 < res.noncircular_alpha_em0_pure3d_belt < 138.0
    assert 138.0 < res.noncircular_alpha_em0_homog_belt < 139.0
    assert res.color_uncertainty_after_a3 < 0.30 * res.color_uncertainty_before_a3


@pytest.mark.slow
def test_kr_hopf_to_chiral_skyrme_and_yukawa_bvp() -> None:
    res = verify_kr_hopf_to_chiral_skyrme_and_yukawa_bvp()
    assert abs(res.symbolic_dirichlet_integral_over_pi2 - 6.0) < 1e-12
    assert abs(res.symbolic_hopf_total_integral_over_pi2 - 2.0) < 1e-12
    assert abs(res.kr_transverse_fraction_over_dirichlet - (2.0 / 9.0)) < 1e-13
    assert res.symbolic_derrick_scaling_exponent_kr == 1
    assert res.symbolic_derrick_scaling_exponent_e2 == 1
    assert res.three_grid_f1_max_drift < 1.0e-6
    assert res.derrick_virial_residual < 1.0e-6
    assert abs(res.baryon_charge_q - 1.0) < 5.0e-5
    assert res.yukawa_tail_cv_r_25_to_45 < 1.0e-4
    assert 0.48 < res.r_p_core_finite_mpi_fm < 0.55
    assert res.r2_n_core_finite_mpi_fm2 < -0.10


@pytest.mark.slow
def test_vmd_and_chiral_pion_cloud_nucleon_radii() -> None:
    res = verify_vmd_and_chiral_pion_cloud_nucleon_radii()
    assert 700.0 < res.m_vmd_omega_mev < 760.0
    assert 0.60 < res.ga_anw_self_consistent < 0.68
    assert res.codata_rp_enclosed_by_quark_bracket
    assert res.pdg_rn2_enclosed_by_quark_bracket
    assert 0.90 < res.chiral_quark_ga_star_for_codata_rp < 1.00
    assert res.r_p_dressed_by_ga_fm["ANW_tree"] < PROTON_RMS_RADIUS_FM < res.r_p_dressed_by_ga_fm["Chiral_Dirac_1.0"]
    assert res.r2_n_dressed_by_ga_fm2["Chiral_Dirac_1.0"] < NEUTRON_R2_PDG_FM2 < res.r2_n_dressed_by_ga_fm2["ANW_tree"] < 0.0
    assert res.chiral_limit_sign_positive == 1
