"""Tests for Pillar 60: T_Vor 52->8 Dirac Doublet Emergence, Bundle-d^nabla g=2 & Taste Bound, |q_p|=|q_e|, and Chiral Skyrme Reduction."""

from __future__ import annotations

import math

import pytest
import sympy as sp

from pft5.tvor_dirac_emergence_and_charge_neutrality import (
    verify_b_minus_l_anomaly_and_proton_electron_neutrality,
    verify_confined_ir_chiral_skyrme_scale_reduction,
    verify_tvor_52_to_8_dirac_doublet_homogenization,
    verify_tvor_bundle_magnetic_landau_and_g2,
)


def test_tvor_52_to_8_dirac_doublet_homogenization() -> None:
    res = verify_tvor_52_to_8_dirac_doublet_homogenization()
    assert res.tvor_counts == (2, 14, 24, 12)
    assert res.betti_numbers_k0 == (1, 3, 3, 1)
    assert res.dirac_doublet_dim == 8
    assert res.optical_band_count == 44
    assert abs(res.optical_gap_k0 - 0.5 * math.sqrt(3.0)) < 1e-13
    assert res.clifford_anticommutator_err < 1e-12
    assert res.p_dirac_isometry_err < 1e-13
    assert res.dirac_alpha_block_err < 1e-12
    assert res.dirac_beta_block_err < 1e-12
    assert res.su2_taste_commutator_err < 1e-14
    assert res.su2_taste_algebra_err < 1e-14
    assert res.schrieffer_wolff_ok2_anticomm_err < 1e-13
    assert res.static_proj_deficit_k01 > 0.02
    assert res.exact_dispersion_dev_by_k[1.0e-3] < 1e-6
    assert res.dispersion_convergence_order_p > 1.99


@pytest.mark.slow
def test_tvor_bundle_magnetic_landau_and_g2() -> None:
    res = verify_tvor_bundle_magnetic_landau_and_g2()
    assert res.massive_lichnerowicz_sq_err < 1e-13
    assert res.nx_values == (8, 12, 16, 24)
    assert res.e0_max_sq_over_qb_by_nx[24] < res.e0_max_sq_over_qb_by_nx[8]
    assert res.g_eff_by_nx[24] > 1.968
    assert abs(res.g_richardson_extrap - 2.0) < 2.0e-3
    assert abs(res.scalar_g0_extrap - 1.0) < 5.0e-3
    assert res.n1_mean_over_sqrt2qb_by_nx[24] > 0.90
    assert abs(res.n1_continuum_extrap - 1.0) < 3.0e-2
    assert res.taste_slope_split_nx24 > 0.1
    assert res.lab_10t_g_shift < 1.0e-50
    assert res.lab_10t_taste_split_ev < 1.0e-25


def test_b_minus_l_anomaly_and_proton_electron_neutrality() -> None:
    res = verify_b_minus_l_anomaly_and_proton_electron_neutrality()
    assert res.b_quark_derived == sp.Rational(1, 3)
    assert res.hypercharge_solution == {
        "Y_Q": sp.Rational(1, 6),
        "Y_u": sp.Rational(2, 3),
        "Y_d": sp.Rational(-1, 3),
        "Y_L": sp.Rational(-1, 2),
        "Y_e": sp.Rational(-1),
    }
    assert res.su3_squared_y_trace == 0
    assert res.su2_squared_y_trace == 0
    assert res.grav_squared_y_trace == 0
    assert res.cubic_y_trace == 0
    assert res.cubic_bl_trace_with_nur == 0
    assert res.grav_bl_trace_with_nur == 0
    assert res.witten_proton_charge == 1
    assert res.witten_neutron_charge == 0
    assert res.dk_neutrino_charge == 0
    assert res.dk_electron_charge == -1
    assert res.hydrogen_neutrality_residual == 0
    n_c, b_q = sp.symbols("N_c B_q", rational=True)
    assert sp.simplify(res.general_nc_neutrality_condition - (n_c * b_q - 1) / 2) == 0


@pytest.mark.slow
def test_confined_ir_chiral_skyrme_scale_reduction() -> None:
    res = verify_confined_ir_chiral_skyrme_scale_reduction()
    assert res.planck_skyrmion_over_proton_ratio > 1.0e19
    assert abs(res.e_s_quark_loop - 2.0 * math.pi) < 1e-12
    assert 1.30 < res.eta6_cellular < 1.42
    assert 72.5 < res.e_dimless_b1 < 73.5
    assert 930.0 < res.m_nucleon_anw_benchmark_mev < 945.0
    assert 1000.0 < res.m_nucleon_vpft_lo_mev < 1600.0
    assert 1000.0 < res.m_nucleon_pdg_lo_mev < 1300.0
    assert 0.25 < res.r_p_bare_vpft_lo_fm < 0.45
    assert res.free_hadronic_params_before == 3
    assert res.free_hadronic_params_after == 0
