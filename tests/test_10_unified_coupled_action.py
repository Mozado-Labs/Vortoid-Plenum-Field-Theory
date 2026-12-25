"""Tests for Pillar 10: Unified coupled TEGR-S^3 action & self-consistent gravitating soliton BVP."""

from __future__ import annotations

import sympy as sp

from pft5.gravity_ppn_gate import compute_bps_nordtvedt_constant
from pft5.topological_defect import E_STAR
from pft5.unified_coupled_action import (
    audit_coupled_soliton_beta_ppn_and_core_bounce,
    prove_unified_coframe_defect_variational_identities,
    solve_self_consistent_gravitating_soliton_bvp,
)


def test_unified_variational_and_bianchi_identities() -> None:
    res = prove_unified_coframe_defect_variational_identities()
    N0 = sp.Symbol("N_0", positive=True)
    assert res.uniform_pitch_residual_is_zero is True
    assert sp.simplify(res.uniform_total_energy - N0 * sp.Integer(7) / (8 * sp.pi**2)) == 0
    assert res.lichnerowicz_residual_is_zero is True
    assert res.isotropic_reduction_residual_is_zero is True
    assert res.bianchi_identity_residual_is_zero is True


def test_coupled_soliton_bvp_preserves_sep_2pn_and_binding_energy() -> None:
    c_nord = compute_bps_nordtvedt_constant()
    results = [solve_self_consistent_gravitating_soliton_bvp(epsilon_G=eps) for eps in (2e-3, 0.02, 0.05)]

    for bvp in results:
        # Exact Strong Equivalence Principle across all compactnesses including 0.05 (eta_N = 0)
        assert abs(bvp.gamma_eff - 1.0) < 1e-5
        # Positive gravitational binding energy (M_ADM < M_proper) and physical coordinate contraction
        assert bvp.M_ADM < bvp.M_proper
        assert bvp.binding_energy > 0.0
        assert bvp.coord_half_radius < 1.0
        assert abs(bvp.proper_half_radius - 1.0) < 0.05

    # Exact GR isotropic 2PN parameters (beta_PPN = 1, spatial 2PN = 3/2) where 1/r^2 signal clears BVP tol
    for bvp in results[1:]:
        assert abs(bvp.beta_PPN - 1.0) < 3e-3
        assert abs(bvp.spatial_2pn - 1.5) < 2e-3

    # Weak-field binding slope at eps_G = 2e-3 matches analytical soliton self-energy coefficient 0.5*C_Nord
    assert abs(results[0].binding_slope_coeff - 0.5 * c_nord) < 0.01
    # Stronger gravity contracts coordinate radius & slows central clock rate monotonically
    assert results[2].coord_half_radius < results[1].coord_half_radius < results[0].coord_half_radius
    assert results[2].central_clock_rate < results[1].central_clock_rate < results[0].central_clock_rate


def test_coupled_soliton_asymptotic_beta_and_core_bounce() -> None:
    aud = audit_coupled_soliton_beta_ppn_and_core_bounce()
    cp_s = sp.Symbol("c_p", positive=True)
    assert aud.asymptotic_beta_ppn_exact == 1
    assert sp.simplify(aud.c_N3_exact - (128 * sp.pi**3 * cp_s**2) / 21) == 0
    assert aud.tolman_whittaker_identity_residual == 0
    assert abs(aud.tail_resolved_6term_beta_ppn - 1.0) < 3e-4
    assert abs(aud.tail_resolved_6term_beta_ppn - 1.0) < abs(aud.tail_aliased_4term_beta_ppn - 1.0)
    assert aud.core_n2_flips_negative_at_high_compactness is True
    assert aud.core_bounce_samples[0].N2 > 0.0
    assert aud.core_bounce_samples[-1].N2 < 0.0
    assert aud.core_bounce_samples[-1].N0 > 1.0
