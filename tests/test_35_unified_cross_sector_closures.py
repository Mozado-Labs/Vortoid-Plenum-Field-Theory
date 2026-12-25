"""Tests for Pillar 35: Unified cross-sector closures (Kalb-Ramond, Lorentzian DEC, Symanzik photon, sigma modulus, C^inf Horn, Hopf U(1) & Tier II lemmas)."""

from __future__ import annotations

import math

import pytest
import sympy as sp

from pft5.unified_cross_sector_closures import (
    L_PL_M,
    prove_dynamical_scale_modulus_and_coulomb_self_energy,
    prove_hopf_u1_charge_and_tier2_structural_lemmas,
    prove_kalb_ramond_vorticity_and_four_form_gibbs_duhem,
    prove_lorentzian_dec_gravitational_em_lightcone,
    prove_oh_birefringence_sum_rule_and_symanzik_isotropy,
    prove_smooth_horn_family_and_analytic_rectification,
)

pytestmark = pytest.mark.slow


def test_kalb_ramond_vorticity_and_four_form_gibbs_duhem() -> None:
    res = prove_kalb_ramond_vorticity_and_four_form_gibbs_duhem()
    assert res.barotropic_vacuum_identity_residual == 0
    assert res.barotropic_zero_vac_forces_zero_inertia is True
    assert res.kr_contraction_identity_residual == 0
    assert res.kr_flat_lagrangian_coeff_v2 == sp.Rational(1, 2)
    assert res.kr_flat_lagrangian_coeff_b2 == sp.Rational(-1, 2)
    assert res.kr_hamiltonian_nonnegative_coeff_v2 == sp.Rational(1, 2)
    assert res.kr_hamiltonian_nonnegative_coeff_b2 == sp.Rational(1, 2)
    assert res.kr_dispersion_speed_ratio_residual == 0
    assert res.jeans_mass_squared_kr == 0
    assert res.four_form_gibbs_duhem_residual == 0
    assert res.equilibrium_lambda_eff == 0


def test_lorentzian_dec_gravitational_em_lightcone() -> None:
    res = prove_lorentzian_dec_gravitational_em_lightcone()
    assert abs(float(res.naive_constant_coeff_cem_slope.evalf()) + 2.0) > 0.5
    assert res.c_em_minus_c_op_residual == 0
    assert res.conformal_alpha_invariance_eps_residual == 0
    assert res.conformal_alpha_invariance_mu_residual == 0
    assert sp.simplify(res.horn_baseline_ratio - (11 * sp.sqrt(2) - 15) / 4) == 0


def test_oh_birefringence_sum_rule_and_symanzik_isotropy() -> None:
    res = prove_oh_birefringence_sum_rule_and_symanzik_isotropy()
    assert res.bare_sum_rule_error < 2e-6
    assert abs(res.bare_sigma4_110 - res.bare_sigma4_123) < 1e-6
    assert res.all_weights_positive is True
    assert res.bz_min_eigenvalue_K >= 1.0 - 1e-12
    assert res.bz_min_eigenvalue_C >= 1.0 - 1e-12
    assert res.bloch_gauge_max_error < 1e-12
    assert res.symanzik_longitudinal_max < 1e-14
    assert res.symanzik_max_abs_zeta4 < 1e-6
    assert res.symanzik_max_birefringence < 1e-6
    assert res.out_of_sample_1pie_max_zeta4 < 1e-6
    assert res.symanzik_dim8_dk_bound_1gev_m > 1.0e-26
    assert res.symanzik_dim8_dk_bound_10tev_m > 1.0e-31
    assert res.symanzik_dim8_10tev_over_lpl > 1.0e4


def test_dynamical_scale_modulus_and_coulomb_self_energy() -> None:
    res = prove_dynamical_scale_modulus_and_coulomb_self_energy()
    assert res.skyrme_virial_ratio_estat_over_erot == 3
    assert res.coulomb_momentum_integral_value == sp.Rational(5, 4)
    assert res.coulomb_formula_residual == 0
    assert 28.0 < res.lepton_bound_classical_e_coul_gev < 30.0
    assert res.lepton_bound_rim_speed_over_c > 1.0e7
    assert res.zitterbewegung_radius_m > 1.0e-13


def test_smooth_horn_family_and_analytic_rectification() -> None:
    res = prove_smooth_horn_family_and_analytic_rectification()
    R0, V = sp.symbols("R_0 V", positive=True)
    assert sp.simplify(res.r_H_exact - sp.sqrt(10) / 7) == 0
    assert sp.simplify(res.unassisted_horn_second_deriv_coeff + sp.Rational(192, 343) * (17 + 12 * sp.sqrt(2)) / (V * R0**2)) == 0
    assert 19.0 < res.critical_confinement_stiffness_num < 19.1
    assert res.dE_pair_ds_at_horn_over_delta2 == sp.Rational(39, 98)
    assert abs(res.numeric_s_star_zero_delta - 1.0) < 1e-10
    deltas = sorted(res.numeric_s_star_by_delta)
    vals = [res.numeric_s_star_by_delta[d] for d in deltas]
    assert all(v < 1.0 for v in vals)
    assert all(vals[i + 1] < vals[i] for i in range(len(vals) - 1))
    assert res.numeric_quadratic_coeff_match_rel_err < 1e-2


def test_hopf_u1_charge_and_tier2_structural_lemmas() -> None:
    res = prove_hopf_u1_charge_and_tier2_structural_lemmas()
    assert res.hopf_vacuum_invariant_residual == 0
    assert res.decoupled_species_charges_q_nq == {"proton": (1, 1), "neutron": (1, 0), "electron": (0, -1)}
    assert res.open_r3_fission_margin_at_nq2 > 0
    assert res.open_r3_fission_margin_at_nq3 > 0
    assert res.boost_ward_locked_residual_vs_4d_tegr == 0
    assert res.simplicial_cartan_regge_inner_product_err < 1e-13
    assert res.simplicial_cartan_regge_hinge_area_err < 1e-13
    assert res.so4_su2L_u1Y_commutator_residual == 0
    assert res.jackiw_rebbi_zero_mode_residual == 0
    assert res.jackiw_rebbi_norm_finite is True
