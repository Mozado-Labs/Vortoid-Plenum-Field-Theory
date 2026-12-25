"""Tests for Milestone 53 / Pillar 94: Native (1,2,-4) TEGR Canonical Wave Energy-Momentum
Flux, S^2 TT-Projector Quadrupole Luminosity & Binet-Kepler Peters-Mathews f(e), Native
1-Loop QED Vertex (F_2(0) = alpha/(2 pi), F_1'(0), Ward Z_1 = Z_2), D-Dim Uehling Vacuum
Polarization & Relativistic Lamb Kernel, Completing 6/6 Paper I Native Conversions.
"""

from __future__ import annotations

import pytest

from pft5.native_1loop_qed_and_tegr_quadrupole_closure import (
    verify_native_1loop_qed_vertex_schwinger_and_ward_takahashi,
    verify_native_1loop_uehling_and_relativistic_lamb_kernel,
    verify_native_tegr_canonical_flux_and_peters_mathews_quadrupole,
    verify_paper_i_complete_6_of_6_import_conversion_audit,
)

pytestmark = pytest.mark.slow


def test_native_tegr_canonical_flux_and_peters_mathews_quadrupole() -> None:
    res = verify_native_tegr_canonical_flux_and_peters_mathews_quadrupole()
    assert res.sympy_tegr_tt_lagrangian_residual == 0
    assert res.sympy_tegr_canonical_energy_flux_residual == 0
    assert res.sympy_tegr_wave_conservation_residual == 0
    assert res.sympy_superpotential_skew_conservation_residual == 0
    assert res.sympy_s2_unit_moments_residual == 0
    assert res.sympy_s2_tt_projector_two_fifths_residual == 0
    assert res.sympy_quadrupole_one_fifth_prefactor_residual == 0
    assert res.sympy_peters_mathews_fe_residual == 0
    assert res.eccentricity_quadrature_max_rel_err < 1.0e-13
    assert abs(res.peters_mathews_fe_by_ecc[0.0] - 1.0) < 1.0e-15
    assert abs(res.peters_mathews_fe_by_ecc[0.5] - 4.884311999533223) < 1.0e-12
    assert -1.250e-12 < res.psr_j0737_pbdot_pred < -1.245e-12
    assert res.psr_j0737_pbdot_rel_diff < 5.0e-4


def test_native_1loop_qed_vertex_schwinger_and_ward_takahashi() -> None:
    res = verify_native_1loop_qed_vertex_schwinger_and_ward_takahashi()
    assert res.sympy_ward_takahashi_tree_residual == 0
    assert res.sympy_ward_z1_equals_z2_integrand_residual == 0
    assert res.sympy_gordon_breit_residual == 0
    assert res.sympy_schwinger_f2_zero_residual == 0
    assert res.sympy_pauli_f2_slope_residual == 0
    assert res.sympy_sachs_ge_slope_residual == 0
    assert res.sympy_dirac_f1_slope_minus_3_8_residual == 0
    assert res.f2_zero_quad_err < 1.0e-15
    assert abs(res.f2_zero_numerical - 0.001161409732) < 1.0e-11


def test_native_1loop_uehling_and_relativistic_lamb_kernel() -> None:
    res = verify_native_1loop_uehling_and_relativistic_lamb_kernel()
    assert res.sympy_fermion_loop_trace_residual == 0
    assert res.sympy_ddim_ward_transversality_residual == 0
    assert res.sympy_noncovariant_cutoff_mass_obstruction == 1
    assert res.sympy_uehling_k2_k4_series_residual == 0
    assert res.sympy_uehling_bbf_5pi_48_residual == 0
    assert res.sympy_lamb_rational_91_120_residual == 0
    assert abs(res.uehling_2s_contact_inf_mhz - (-27.1288)) < 1.0e-3
    assert abs(res.uehling_2s_contact_red_mhz - (-27.0845)) < 1.0e-3
    assert abs(res.uehling_2s_kallen_exact_inf_mhz - (-26.8874)) < 1.0e-3
    assert abs(res.uehling_2s_bbf_o_alpha5_mhz - 0.24294) < 1.0e-3
    assert res.uehling_kallen_vs_o5_diff_khz < 5.0
    assert abs(res.lamb_1loop_total_mhz - 1057.685) < 5.0e-3
    assert res.lamb_nist_rel_diff < 2.0e-4
    assert res.core_2s_shift_hz_at_lep_bound < 1.0e-3


def test_paper_i_complete_6_of_6_import_conversion_audit() -> None:
    res = verify_paper_i_complete_6_of_6_import_conversion_audit()
    assert res.dag_node_count >= 143
    assert res.dag_gate_error_count == 0
    assert res.dag_coupling_error_count == 0
    assert res.l437_status == "CERTIFIED_BU"
    assert res.l643_status == "CONDITIONAL_EFT"
    assert res.certified_bu_subgraph_count >= 51
    assert res.paper1_node_count >= 18
    assert res.paper1_postulate_count == 0
    assert res.paper_i_eft_node_count >= 72
    assert res.paper_i_eft_postulates == (
        "L3.2.0b_EFT_CLAY_4D_YANG_MILLS_ANALYTIC_MASS_GAP_POSTULATE",
        "L6.0.1_EFT",
    )
    assert len(res.paper_i_imported_nodes) == 6
    assert len(res.paper_i_natively_converted_imports) == 5
    assert res.paper_i_remaining_queued_imports == ("IMP.QM.GPT_MASANES_MULLER_WIGNER",)
