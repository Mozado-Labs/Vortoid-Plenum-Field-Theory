"""Tests for Milestone 50 / Pillar 91: End-to-End Native TEGR Variational, Natural-Boundary,
Simplicial Cartan-Regge Continuum/Bianchi, and Curved-Tetrad Spinor Closure (Paper I)."""

from __future__ import annotations

from pft5.native_tegr_variational_boundary_and_spinor_closure import (
    verify_curved_tetrad_dirac_contorsion_and_tegr_closure_audit,
    verify_ghy_free_tegr_adm_komar_and_euclidean_horizon_action,
    verify_nonlinear_curved_weitzenbock_superpotential_and_bianchi,
    verify_simplicial_cartan_regge_continuum_limit_and_discrete_bianchi,
)


def test_nonlinear_curved_weitzenbock_superpotential_and_bianchi() -> None:
    res = verify_nonlinear_curved_weitzenbock_superpotential_and_bianchi()
    assert res.contorsion_max_err < 1.0e-15
    assert res.superpotential_max_err < 1.0e-15
    assert res.weitzenbock_scalar_err < 1.0e-11
    assert res.einstein_16comp_max_err < 1.0e-11
    assert res.perturbed_c2_einstein_err > 1.0e-3
    assert res.offshell_lorentz_antisym_err < 1.0e-11
    assert res.covariant_bianchi_4d_err < 1.0e-7
    assert res.curv_T_scalar_abs > 1.0e-3
    assert res.curv_R_scalar_abs > 1.0e-3
    assert res.curv_G_norm > 1.0e-3
    assert res.sympy_contorsion_residual == 0
    assert res.sympy_superpotential_residual == 0
    assert res.sympy_weitzenbock_residual == 0
    assert res.sympy_einstein_el_residual == 0
    assert res.sympy_lorentz_antisym_residual == 0
    assert res.sympy_bianchi_residual == 0


def test_ghy_free_tegr_adm_komar_and_euclidean_horizon_action() -> None:
    res = verify_ghy_free_tegr_adm_komar_and_euclidean_horizon_action()
    assert res.ghy_divergent_r_coeff == 2
    assert res.sympy_tegr_asymptotic_r_coeff == 0
    assert res.sympy_tegr_asymptotic_lim_minus_M == 0
    assert res.sympy_adm_komar_mass_residual == 0
    assert res.sympy_static_horizon_puncture_limit_plus_M == 0
    assert res.sympy_static_bulk_integral_minus_4M == 0
    assert res.sympy_euclidean_action_residual == 0
    assert res.sympy_bh_entropy_residual == 0
    assert res.sympy_kerr_euclidean_residual == 0
    assert res.cigar_tip_det_vr_at_eps < 1.0e-4
    assert abs(res.kerr_adm_mass_R800 - 1.0) < 5.0e-3
    assert res.kerr_adm_mass_richardson_err < 1.0e-4
    assert abs(res.kerr_komar_jz_R800 - 0.7) < 5.0e-3
    assert res.kerr_komar_jz_richardson_err < 1.0e-4


def test_simplicial_cartan_regge_continuum_limit_and_discrete_bianchi() -> None:
    res = verify_simplicial_cartan_regge_continuum_limit_and_discrete_bianchi()
    assert res.grid_Ns == (8, 16, 32)
    assert res.max_tf_torsion_err < 1.0e-13
    assert res.max_hinge_spectral_radius < 0.1
    assert res.relative_errors[2] < res.relative_errors[1] < res.relative_errors[0]
    assert res.relative_errors[2] < 0.01
    assert 1.95 < res.convergence_order_p < 2.05
    assert res.n_edges_checked_bianchi == 15
    assert res.discrete_bianchi_6simplex_max_err < 1.0e-10


def test_curved_tetrad_dirac_contorsion_and_tegr_closure_audit() -> None:
    res = verify_curved_tetrad_dirac_contorsion_and_tegr_closure_audit()
    assert res.contorsion_spin_conn_err < 1.0e-13
    assert res.fock_ivanenko_err < 1.0e-13
    assert res.sympy_contorsion_spin_residual == 0
    assert res.sympy_clifford_non_antisym_count == 0
    assert res.sympy_vector_torsion_dirac_residual == 0
    assert res.sympy_tensor_torsion_dirac_residual == 0
    assert res.sympy_lc_axial_splitting_residual == 0
    assert res.dag_node_count >= 136
    assert res.dag_gate_error_count == 0
    assert res.dag_coupling_error_count == 0
    assert res.l435_status == "CERTIFIED_BU"
    assert res.l436_status == "CERTIFIED_BU"
    assert res.l611_field_strength == "nonlinear_classical"
    assert res.certified_bu_subgraph_count >= 47
    assert res.paper1_postulate_count == 0
    assert res.paper_i_eft_postulates == (
        "L3.2.0b_EFT_CLAY_4D_YANG_MILLS_ANALYTIC_MASS_GAP_POSTULATE",
        "L6.0.1_EFT",
    )
