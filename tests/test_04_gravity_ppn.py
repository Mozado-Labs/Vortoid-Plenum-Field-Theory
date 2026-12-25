"""Tests for Pillar 4: Operational metric gravity PPN falsification gate and non-diagonal theorem."""

from __future__ import annotations

import sympy as sp

from pft5.gravity_ppn_gate import (
    evaluate_beyond_1pn_limits,
    prove_diagonal_ppn_nogo,
    prove_nondiagonal_ppn_theorem,
    solve_nonlinear_radial_ppn_bvp,
)


def test_diagonal_kinetic_ppn_nogo() -> None:
    res = prove_diagonal_ppn_nogo()
    assert res.is_strictly_negative is True
    Ia, Ib = sp.symbols("I_alpha I_beta", positive=True)
    assert sp.simplify(res.gamma_PPN + Ib / (Ia + Ib)) == 0


def test_nondiagonal_ghost_free_ppn1_theorem() -> None:
    res = prove_nondiagonal_ppn_theorem()
    xi, kappa0 = sp.symbols("xi kappa_0", real=True)

    assert res.A1 == 1
    assert res.B1 == -2
    assert res.gamma_PPN == 1
    assert res.beta_PPN == 1
    assert sp.simplify(res.A2 - 1 / (2 * (xi - 1))) == 0
    assert sp.simplify(res.B2 + 1 / (2 * (xi - 1))) == 0
    assert sp.simplify(res.det_K - kappa0**2 * (xi - 1) / 2) == 0

    # Spinar coordinate torus radii under constant proper Voronoi cell volume & e^{-alpha} cell-step packing near mass
    assert sp.simplify(res.lambda_R_coeff + (5 - 2 * sp.sqrt(2))) == 0
    assert sp.simplify(res.lambda_r_coeff + (3 - 2 * sp.sqrt(2))) == 0


def test_nonlinear_bvp_matches_exact_1pn_and_2pn_coefficients() -> None:
    for xi_val in (2.0, 5.0):
        bvp = solve_nonlinear_radial_ppn_bvp(xi=xi_val, epsilon=2e-3)
        # Verify exact O(eps/(xi-1)) Nordtvedt scalar self-energy shift and Newtonian A1 + B1 = -1
        expected_shift = bvp.theoretical_nordtvedt_constant * bvp.epsilon / (xi_val - 1.0)
        assert abs((1.0 - bvp.fitted_A1) - expected_shift) < 5e-5
        assert abs(bvp.fitted_A1 + bvp.fitted_B1 - (-1.0)) < 1e-10
        assert abs(bvp.fitted_A2 - bvp.theoretical_A2) < 5e-3
        assert abs(bvp.fitted_B2 - bvp.theoretical_B2) < 5e-3
        assert abs(bvp.beta_PPN - 1.0) < 3e-3


def test_beyond_1pn_falsification_matrix() -> None:
    xi = sp.Symbol("xi", real=True)
    b1 = evaluate_beyond_1pn_limits()
    assert b1.frame_dragging_g0i_coeff == -4
    assert b1.spatial_2pn_gr == sp.Rational(3, 2)
    assert sp.simplify(b1.nordtvedt_eta_N - 2 / (xi - 1)) == 0
    assert b1.tensor_gw_polarizations_present == 0
