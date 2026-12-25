"""Tests for Pillar 39: Zero-parameter O(c^-2) Foldy-Darwin + Uehling + 1-loop Hydrogen Lamb shift,
cubic O_h + core-form-factor shield of 1-loop radiative LIV, curved-coframe Levi-Civita spin-gravity
(zero axial-torsion splitting), and exploratory valence-bag / nodal-ZB / 4-facet disphenoid curl closures.
"""

from __future__ import annotations

import pytest
import sympy as sp

pytestmark = pytest.mark.slow

from pft5.foldy_lamb_liv_and_spin_gravity_closures import (
    analyze_valence_bag_nodal_zb_and_disphenoid_beltrami,
    prove_cps_radiative_liv_oh_isotropy_and_core_shield,
    prove_foldy_darwin_uehling_and_one_loop_lamb_shift,
    prove_levi_civita_spin_gravity_and_torsion_cancellation,
)


def test_foldy_darwin_uehling_and_one_loop_lamb_shift() -> None:
    res = prove_foldy_darwin_uehling_and_one_loop_lamb_shift()
    assert res.fw_commutator_residual == sp.zeros(2, 1)
    assert res.darwin_integral_residual == 0
    assert res.core_2s_potential_moment_residual == 0
    assert res.uehling_k2_coeff == sp.Rational(1, 15)
    assert res.lamb_rational_constant == sp.Rational(91, 120)
    assert abs(res.ab_initio_ln_k0_2s - 2.8117698931) < 2e-5
    assert abs(res.ab_initio_ln_k0_2p - (-0.0300167089)) < 5e-5
    assert res.nist_rel_diff < 5e-4
    assert res.core_2s_shift_hz_at_lep_bound < 1e-2


def test_cps_radiative_liv_oh_isotropy_and_core_shield() -> None:
    res = prove_cps_radiative_liv_oh_isotropy_and_core_shield()
    assert res.ward_takahashi_residual == sp.zeros(4, 4)
    assert res.oh_group_order == 48
    assert res.oh_rank2_projection_residual == sp.zeros(3, 3)
    assert res.brillouin_grid_side == 16
    assert res.brillouin_t_offdiag_max < 1e-14
    assert res.brillouin_t_diag_anisotropy < 1e-14
    assert res.loop_moment_n1_exact == sp.Rational(9, 8)
    assert res.loop_moment_n2_exact == sp.Rational(15, 4)
    assert res.delta_c_bare_lhaaso_at_bench < 1e-15
    assert res.delta_c_symanzik_10tev_at_bench < 1e-40


def test_levi_civita_spin_gravity_and_torsion_cancellation() -> None:
    res = prove_levi_civita_spin_gravity_and_torsion_cancellation()
    assert res.static_tetrad_compat_verified is True
    assert res.static_fock_ivanenko_verified is True
    assert res.static_axial_torsion_zero is True
    assert res.static_self_adjoint_residual == sp.zeros(4, 4)
    assert res.lt_tetrad_compat_verified is True
    assert res.lt_fock_ivanenko_verified is True
    assert res.lt_axial_torsion_residual == sp.zeros(4, 1)
    assert res.lt_divergence_residual == sp.zeros(4, 4)
    assert res.lt_lense_thirring_spin_residual == sp.zeros(4, 4)
    assert res.lt_precession_coeff == sp.Rational(1, 2)
    assert res.de_sitter_geodetic_factor == sp.Rational(3, 2)


def test_valence_bag_nodal_zb_and_disphenoid_beltrami() -> None:
    res = analyze_valence_bag_nodal_zb_and_disphenoid_beltrami()
    assert 0.39 < res.valence_r2_by_mu[1.36267733] < 0.42
    assert res.valence_r2_by_mu[2.00] < res.valence_r2_by_mu[1.60] < res.valence_r2_by_mu[1.36267733]
    assert abs(res.nodal_gap_eps_0) < 1e-13
    assert res.nodal_kl_end_eps_0 > 0.25
    assert res.nodal_gap_eps_0p10 > 0.08
    assert res.nodal_kl_end_eps_0p10 < 5e-4
    assert abs(res.disphenoid_volume_val - 16.0 / 3.0) < 1e-13
    assert 2.4 < res.disphenoid_freeslip_stokes_curl_dk < 2.8
    assert res.disphenoid_noslip_symmetry_err < 1e-14
    assert 4.4 < res.disphenoid_noslip_woltjer_curl_dk < 4.9
