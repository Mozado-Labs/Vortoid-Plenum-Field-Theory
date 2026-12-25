"""Tests for Pillar 4 Revision & Test 4.2: Target-Space Weyl Theorem (p,q)=(0,0) and TEGR Spin-2 Coframe."""

from __future__ import annotations

import sympy as sp

from pft5.coframe_spin2_gate import (
    prove_local_lorentz_coframe_uniqueness,
    prove_static_spherical_coframe_ppn,
    prove_target_space_weyl_theorem,
    solve_weyl_cured_scalar_bvp,
)


def test_target_space_weyl_theorem_and_bvp_cure() -> None:
    th = prove_target_space_weyl_theorem()
    p, q = sp.symbols("p q", real=True)
    assert sp.simplify(th.beta_ppn_general_pq - (1 + (p - 2 * q) / 4)) == 0
    assert th.unique_cured_p == 0
    assert th.unique_cured_q == 0
    assert th.spatial_2pn_scalar_weyl == 2

    # Verify (p, q) = (0, 0) BVP eliminates the Nordtvedt shift across xi = 2 and xi = 5
    for xi_val in (2.0, 5.0):
        bvp = solve_weyl_cured_scalar_bvp(xi=xi_val, epsilon=2e-3, p=0.0, q=0.0)
        assert abs(bvp.fitted_A1 - 1.0) < 1e-6
        assert abs(bvp.fitted_B1 + 2.0) < 1e-6
        assert abs(bvp.gamma_PPN - 1.0) < 1e-6
        assert abs(bvp.beta_PPN - 1.0) < 1e-6


def test_local_lorentz_coframe_uniqueness_and_tt_modes() -> None:
    res = prove_local_lorentz_coframe_uniqueness()
    w = sp.Symbol("w", real=True)
    # Unique TEGR ratio c1 : c2 : c3 = 1 : 2 : -4
    assert res.unique_c2_over_c1 == 2
    assert res.unique_c3_over_c1 == -4
    # Passive central spring ray breaks local Lorentz invariance
    assert res.passive_spring_breaks_lorentz is True
    assert res.passive_offshell_rank > 6
    # TEGR has rank 6 off-shell (10 gauge zeros) -> rank 4 on lightcone (2 massless TT modes)
    assert res.tegr_offshell_rank == 6
    assert res.tegr_onshell_rank == 4
    assert sp.simplify(res.tegr_tt_eigenvalue - (2 - 2 * w**2)) == 0


def test_static_spherical_coframe_schwarzschild_2pn() -> None:
    res = prove_static_spherical_coframe_ppn()
    assert res.el_N_residual == 0
    assert res.el_Psi_residual == 0
    assert res.gamma_PPN == 1
    assert res.beta_PPN == 1
    assert res.spatial_2pn_coeff == sp.Rational(3, 2)
    assert res.nordtvedt_eta_N == 0
