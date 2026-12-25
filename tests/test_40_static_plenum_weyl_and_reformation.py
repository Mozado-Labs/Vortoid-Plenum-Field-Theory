"""Suite 40: Static-plenum Weyl cosmology, comoving incompressibility & 4-form cyclic reformation."""

import math
import numpy as np
import sympy as sp

from pft5 import (
    analyze_condensate_order_parameter_and_uv_lhaaso_relaxation,
    prove_master_action_weyl_static_plenum_duality,
    prove_parcel_dilution_and_pure_beta_nogo,
    simulate_unwinding_lg_nogo_and_four_form_cyclic_reformation,
)


def test_parcel_dilution_and_pure_beta_nogo():
    res = prove_parcel_dilution_and_pure_beta_nogo()
    Kn, C0 = sp.symbols("K_n C0", positive=True)
    assert res.lapse_cancelled is True
    assert sp.simplify(res.negative_dust_coeff + Kn * C0) == 0
    assert res.cross_pressure_residual == 0
    assert res.el_pressure_residual == 0
    assert res.comoving_rho_n == 0 and res.comoving_p_n == 0
    assert res.maxwell_pure_beta_residual == 0
    assert res.pure_beta_redshift == 0


def test_master_action_weyl_static_plenum_duality():
    res = prove_master_action_weyl_static_plenum_duality()
    assert all(r == 0 for r in res.v_shift_residual)
    assert res.i1_weyl_residual == 0
    assert res.i2_weyl_residual == 0
    assert res.i3_weyl_residual == 0
    assert res.tegr_weyl_residual == 0
    assert res.brans_dicke_omega == sp.Rational(-3, 2)
    assert res.fifth_force_combination == 0
    assert res.static_plenum_friedmann_residual == 0
    assert res.maxwell_weyl_residual == 0
    assert res.g_obs_dot_residual == 0
    assert res.kr_weyl_exponent == -2 and res.phase_weyl_exponent == 2
    assert res.four_form_weyl_residual == 0


def test_condensate_order_parameter_and_uv_lhaaso_relaxation():
    res = analyze_condensate_order_parameter_and_uv_lhaaso_relaxation()
    assert res.static_kport_gdot_over_h0 == 2
    assert res.chi_gravity_coupling_deriv == 0
    assert res.chi_core_compton_deriv == 0
    assert np.max(np.abs(res.bevel_moment_tensor - 16.0 * np.eye(3))) < 1e-14
    assert res.xi_sf_bevel == sp.Rational(1, 4)
    assert res.xi_sol_bevel == 1
    xiG = sp.Symbol("xi_G", positive=True)
    dZ = sp.Symbol("Delta_Z", real=True)
    assert sp.simplify(res.g_cosmo_over_g_local_expr - 1 / (1 - dZ / (6 * xiG))) == 0
    assert abs(res.delta_z_bbn_bound_at_5pct - 1.0 / 21.0) < 1e-12
    assert res.no_ghost_requires_delta_z_nonneg is True
    assert res.inhomogeneous_desi_max_diff < 1e-14
    assert res.dk_lhaaso_relax_planck_by_z[0.151] > 1.07
    assert res.dk_lhaaso_relax_planck_by_z[2.0] > 1.89
    assert res.dk_lhaaso_relax_planck_by_z[5.0] > 2.93
    assert res.dk_symanzik_relax_planck_by_z[2.0] > 1.8
    assert res.uv_delay_ratio_virial_p3_by_z[2.0] > 3.5


def test_unwinding_lg_nogo_and_four_form_cyclic_reformation():
    res = simulate_unwinding_lg_nogo_and_four_form_cyclic_reformation()
    assert res.klinkhamer_volovik_residual == 0
    assert res.four_form_el_residual == 0
    assert res.exact_lambda_jump_residual == 0
    assert res.bianchi_energy_transfer_residual == 0
    assert res.lg_min_ddchi > 0.2 and res.lg_max_constraint_err < 1e-12
    assert res.lg_final_chi > 3.0
    assert res.four_form_max_constraint_err < 1e-11
    assert res.lambda_eff_post < -0.08
    assert res.turnaround_analytic_diff < 1e-12
    assert res.ddchi_turnaround < 0.0
    assert res.chi_end_after_turnaround < 2.0
    assert res.chi_min_lower_bounce > 0.5 and res.ddchi_min_lower_bounce > 0.0
    assert res.compact_turnaround_residual == 0
    assert res.closed_brane_gauge_invariant is True
