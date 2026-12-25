"""Tests for Module 29: Compact shadow, strong-field soliton lensing, Coulomb softening & circulation scaling."""

import math
import sympy as sp

from pft5.shadow_lensing_and_atomic_circulation import (
    analyze_compact_shadow_and_soliton_lensing,
    prove_core_softened_coulomb_and_kelvin_circulation_scaling,
)


def test_compact_shadow_eht_and_soliton_lensing():
    res = analyze_compact_shadow_and_soliton_lensing()
    assert sp.simplify(res.schwarzschild_photon_sphere_r_over_m - (2 + sp.sqrt(3)) / 2) == 0
    assert sp.simplify(res.schwarzschild_shadow_b_crit_over_m - 3 * sp.sqrt(3)) == 0
    assert res.remnant_inner_ring_b_max_over_m > 50.0
    assert res.eht_bounds_ok is True
    assert res.remnant_shadow_rel_diff_from_schw < 0.01
    assert res.far_lensing_rel_err < 0.01
    assert 0.0 < res.core_lensing_b0p05_rad < 1.0
    assert 0.0 < res.core_lensing_b0p20_rad < 1.0


def test_core_softened_coulomb_and_kelvin_circulation_scaling():
    res = prove_core_softened_coulomb_and_kelvin_circulation_scaling()
    ell, eta_c, eta_h, eta_k = sp.symbols("ell eta_c eta_hbar eta_K", positive=True)
    assert res.v_sol_poisson_residual == 0
    assert res.dipole_volume_moment_residual == 0
    assert sp.simplify(res.v_sol_at_zero - 4 / (sp.pi * ell)) == 0
    assert sp.simplify(res.v_sol_r2_taylor_coeff + 8 / (3 * sp.pi * ell**3)) == 0
    assert res.v_sol_far_field_r_limit == 1
    assert res.hydrogen_1s2s_shift_hz_at_bench < 1e-4
    assert res.planck_cancels_rho0_gamma0 is True
    assert sp.simplify(res.planck_to_dk_sq_over_geom_ratios - eta_h / (sp.pi * eta_c * eta_k)) == 0
    assert sp.simplify(res.horn_epsilon_r0_over_crt_exact - (11 * sp.sqrt(2) - 15) / 4) == 0
    assert abs(float(res.alpha_em_geometric_prefactor) - 1.0 / (math.pi * (11.0 * math.sqrt(2.0) - 15.0))) < 1e-12
