"""Tests for Step 1: Discrete spin-2 homogenization, microscopic facet Schur reaction & Symanzik improvement."""

from __future__ import annotations

import sympy as sp

from pft5.discrete_spin2_and_perfect_action import (
    analyze_finite_kd_defect_and_symanzik_perfect_action,
    prove_discrete_disphenoid_cosserat_schur_and_spin2,
)


def test_discrete_disphenoid_cosserat_schur_and_spin2() -> None:
    res = prove_discrete_disphenoid_cosserat_schur_and_spin2()
    mu_v = sp.Symbol("mu_v", positive=True)

    assert res.three_d_i1_residual == 0
    assert res.three_d_i2_residual == 0
    assert res.three_d_tegr_irrep_residual == 0
    assert res.three_d_matches_static_4d_tegr_residual == 0
    assert abs(res.min_cell_facet_tensor_det - 27.0 / 32.0) < 1e-12
    assert res.affine_gradient_reconstruction_max_err < 1e-14
    assert sp.simplify(res.chi_gamma_sq_3d_static - sp.Rational(1, 2) * (mu_v + 1)) == 0
    assert sp.simplify(res.chi_gamma_sq_4d_lorentz - (sp.Rational(1, 2) * mu_v + sp.Rational(2, 3))) == 0


def test_finite_kd_symanzik_improvement_and_leibniz_obstruction() -> None:
    res = analyze_finite_kd_defect_and_symanzik_perfect_action()
    assert res.nn_rank_3d_at_finite_k == 3
    assert res.symanzik_rank_3d_at_finite_k == 3
    assert res.symanzik_rel_disp_error_at_0p1 < 1e-5
    assert res.symanzik_improvement_factor_at_0p1 > 400.0
    assert res.symanzik_leading_order_coeff == sp.Rational(-1, 15)
    assert res.nonlinear_leibniz_defect_order_h2 != 0
