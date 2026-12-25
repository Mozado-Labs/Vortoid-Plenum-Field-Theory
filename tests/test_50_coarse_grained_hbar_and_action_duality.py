"""Tests for Pillar 50: Coarse-Grained Vortex Scaling, Time-Varying hbar_eff(t),
Universal alpha_EM Invariance, Classical LLR/FIRAS Caveats, and Local Action-Quantum Duality.
"""

from __future__ import annotations

import sympy as sp

from pft5.coarse_grained_hbar_and_action_duality import (
    verify_classical_noether_llr_and_firas_caveats,
    verify_coarse_grained_fluid_triple_and_alpha_invariance,
    verify_local_action_quantum_duality_resolution,
    verify_primordial_cascade_and_three_way_synthesis,
)


def test_coarse_grained_fluid_triple_and_alpha_invariance() -> None:
    res = verify_coarse_grained_fluid_triple_and_alpha_invariance()
    assert res.l_pl_over_dk_residual == 0
    assert res.soliton_ld_over_dk_residuals == (0, 0, 0)
    assert res.lambda_c_over_dk_residual == 0
    assert res.alpha_em_bare_residual == 0
    assert res.alpha_g_residual == 0
    assert res.branch_a_exponents == {"c": 0, "hbar": -4, "K": -3, "G": 2, "m": -3, "k_emit": 1}
    assert res.branch_a_kinetic_energy_residual == 0
    assert res.branch_a_balanced_helicity_residual == 0
    assert res.branch_a_rim_speed_ratio == 1
    lam_w = sp.Symbol("lambda_w", positive=True)
    assert sp.simplify(res.branch_b_rim_speed_ratio - 1 / lam_w) == 0


def test_classical_noether_llr_and_firas_caveats() -> None:
    res = verify_classical_noether_llr_and_firas_caveats()
    assert res.orbit_to_bohr_identity_residual == 0
    assert res.noether_momentum_kappa_shed == 3
    assert res.r_obs_over_hbar_inv_sq_residual == 0
    assert res.llr_classical_overshoot_ratio > 3000.0
    assert res.llr_ongoing_eps_d_ceiling < 5.0e-4
    assert 2.0 < res.llr_classical_branch_a_rate_yr / res.passive_shedding_rate_yr < 4.5
    assert res.maxwell_rk4_wave_energy_rel_drift < 1.0e-3
    assert abs(res.maxwell_rk4_occ_growth_ratio - res.maxwell_exact_s4_ratio) < 1.0e-2
    assert res.maxwell_rk4_occ_rel_err < 1.0e-3
    assert res.firas_z1090_overshoot_ratio > 1.0e16
    assert res.galactic_screening_z_residual == 0


def test_local_action_quantum_duality_resolution() -> None:
    res = verify_local_action_quantum_duality_resolution()
    assert res.phi_hbar_exponent_s4 == 4
    assert res.tegr_factorization_residual == 0
    assert res.skyrme_factorization_residual == 0
    assert res.maxwell_factorization_residual == 0
    assert res.kr_kinetic_factorization_residual == 0
    assert res.kr_hopf_factorization_residual == 0
    assert res.dirac_kinetic_factorization_residual == 0
    assert res.dirac_mass_factorization_residual == 0
    assert res.theta_de_broglie_noether_residual == 0
    assert res.theta_llr_drift_rate_residual == 0
    assert res.theta_rk4_firas_occ_rel_drift < 1.0e-6
    assert res.theta_etherington_duality_residual == 0
    assert res.theta_friedmann_residual == 0


def test_primordial_cascade_and_three_way_synthesis() -> None:
    res = verify_primordial_cascade_and_three_way_synthesis()
    assert res.cascade_energy_residual == 0
    assert res.cascade_alpha_em_residual == 0
    assert res.cascade_rim_speed_ratio == 1
    assert res.classical_const_hbar_line_residual == 0
    assert res.kr_condensate_sol == (-1, -1, 4)
    assert res.vsl_const_rho_sol == (-1, 3, 0)
    assert res.vsl_isoenergetic_sol == (-1, -5, 8)
    assert res.fixed_dk_seam_sol == (0, 0, 0)
