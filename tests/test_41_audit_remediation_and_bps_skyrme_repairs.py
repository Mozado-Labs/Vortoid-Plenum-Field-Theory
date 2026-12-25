"""Tests for Pillar 41: Complete audit remediation & mathematical repair suite."""

from __future__ import annotations

import math

import pytest
import sympy as sp

from pft5.audit_remediation_and_bps_skyrme_repairs import (
    prove_baryon_lepton_partition_lund_regge_and_sylvester_inertia,
    prove_isoenergetic_horn_and_chiral_charge_unification,
    prove_proper_cell_incompressibility_and_voronoi_zero_flat_band_maxwell,
    solve_generalized_bps_skyrme_and_ir_finite_inertia,
)
from pft5.dag_round10_frontier_subclause_closures import (
    verify_relativistic_radial_pulsation_and_volkov_pp_wave_closure,
)

pytestmark = pytest.mark.slow


def test_proper_cell_incompressibility_and_voronoi_zero_flat_band_maxwell() -> None:
    res = prove_proper_cell_incompressibility_and_voronoi_zero_flat_band_maxwell()
    varphi = sp.Symbol("varphi", real=True)
    s2 = sp.sqrt(2)

    assert res.bcc_cubic_isotropic is True
    assert res.cell_det_j_map == sp.Rational(1, 2)
    assert sp.simplify(res.cell_proper_lambda_R + 2 * (2 - s2) * varphi) == 0
    assert sp.simplify(res.cell_proper_lambda_r - 2 * (s2 - 1) * varphi) == 0
    assert sp.simplify(res.cell_coord_lambda_R + (5 - 2 * s2) * varphi) == 0
    assert sp.simplify(res.cell_coord_lambda_r + (3 - 2 * s2) * varphi) == 0
    assert res.cell_h_prop_invariance_res == 0
    assert res.cell_clock_residual == 0
    assert res.cell_speed_residual == 0
    assert res.hodge_collar_speed_sq_residual == 0
    assert res.parcel_incompressible_cs_diverges is True

    assert res.gp_euler_characteristic == -12
    assert res.gp_spurious_flat_band_dim == 12
    assert res.tvor_cell_counts == (2, 14, 24, 12)
    assert res.tvor_euler_characteristic == 0
    assert res.tvor_spurious_flat_band_dim == 0
    assert res.tvor_electric_hodge_err < 1e-12
    assert res.tvor_magnetic_hodge_err < 1e-12
    assert res.tvor_gauge_zero_modes == 2
    for c_pair in res.tvor_transverse_c_sq_by_dir.values():
        assert abs(c_pair[0] - 1.0) < 1e-6
        assert abs(c_pair[1] - 1.0) < 1e-6
    assert abs(res.tvor_optical_gap_gamma - 4.0 / 3.0) < 1e-6
    # Issue R3: Horizon Hill sphere radius r_prop(1) === disphenoid inradius h_0 / sqrt(2) & volume fraction sqrt(2)*pi/16
    assert res.horizon_hill_inradius_residual == 0
    assert sp.simplify(res.horizon_hill_volume_fraction - sp.sqrt(2) * sp.pi / 16) == 0


def test_generalized_bps_skyrme_and_ir_finite_inertia() -> None:
    res = solve_generalized_bps_skyrme_and_ir_finite_inertia()
    f_pi, e_S, ell_d = sp.symbols("f_pi e_S ell_d", positive=True)

    assert sp.simplify(res.e2_bps_moment - 6 * sp.pi**2) == 0
    assert sp.simplify(res.e4_bps_moment - 3 * sp.pi**2) == 0
    assert sp.simplify(res.e6_bps_moment - sp.Rational(7, 16) / sp.pi**2) == 0
    assert sp.simplify(res.ev_bps_moment - sp.Rational(7, 16) / sp.pi**2) == 0
    expected_shear = 2 * sp.pi**2 * (2 * f_pi**2 * ell_d + 1 / (e_S**2 * ell_d))
    assert sp.simplify(res.shear_stiffness_coeff_sym - expected_shear) == 0
    assert res.derrick_virial_residual == 0
    assert res.von_laue_energy_residual == 0
    assert res.von_laue_momentum_residual == 0
    assert res.o3_cpt_equality_verified is True

    assert res.bvp_success_eps_1e4 is True
    assert res.bvp_success_eps_1e3 is True
    assert res.bvp_derrick_rel_1e4 < 1e-7
    assert res.bvp_derrick_rel_1e3 < 1e-6
    assert res.bvp_etot_below_pert_1e3 is True
    assert math.isfinite(res.bvp_ir_finite_quad_inertia_1e3) and res.bvp_ir_finite_quad_inertia_1e3 > 0.0
    # Issue M2: Converged dynamical Sturm-Liouville radial pulsation eigenvalue at eps_G = 0.08
    puls = verify_relativistic_radial_pulsation_and_volkov_pp_wave_closure()
    assert 0.052 < puls.gravitating_eps008_omega0_sq < 0.055


def test_isoenergetic_horn_and_chiral_charge_unification() -> None:
    res = prove_isoenergetic_horn_and_chiral_charge_unification()
    assert res.horn_et_share == sp.Rational(7, 12)
    assert res.horn_ep_share == sp.Rational(5, 12)
    assert sp.simplify(res.naive_tilt_cpt_splitting_coeff - (4 * sp.sqrt(10) - 8) / 7) == 0
    assert res.route_a_energy_at_s1_diff == 0
    assert res.route_a_energy_at_s1_value == sp.Rational(24, 49)
    assert res.route_a_pair_rectification_coeff == sp.Rational(96, 343)
    assert res.route_a_min_energy_cpt_diff_order == 3
    assert res.route_b_chiral_sublattice_shares == (sp.Rational(1, 2), sp.Rational(1, 2))
    assert res.route_b_all_orders_cpt_diff == 0
    assert res.route_b_gravity_charge_diff == 0


def test_baryon_lepton_partition_lund_regge_and_sylvester_inertia() -> None:
    res = prove_baryon_lepton_partition_lund_regge_and_sylvester_inertia()
    chi_p = sp.Symbol("chi", positive=True)

    assert res.whitehead_pointwise_identity_residual == 0
    assert res.hopf_degree_equals_baryon_degree is True
    assert 0.5 < res.hadron_coulomb_084fm_mev < 1.0
    assert res.belinfante_spin_z_coeff == sp.Rational(1, 2)
    assert res.rational_map_real_dim_q1_q2_q3 == (6, 10, 14)
    assert res.lund_regge_worldsheet_source_verified is True
    assert res.kr_homogeneous_w_eos == 1
    assert res.kr_homogeneous_scale_exponent == -6
    assert res.standing_circ_nec_sum_coeff == sp.Rational(2, 3)
    assert sp.simplify(res.sylvester_cosserat_det + sp.Rational(2, 3) * chi_p) == 0
    assert res.sylvester_cosserat_signature_indefinite is True
