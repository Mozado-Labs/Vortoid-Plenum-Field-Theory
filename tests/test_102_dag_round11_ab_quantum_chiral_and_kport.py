"""Pillar 102 (Milestone 61-DAG Lock #1): Round 11 Drills A + B CERTIFIED_BU Closures."""

from __future__ import annotations

import pytest

from pft5.dag_round11_ab_quantum_chiral_and_kport_closures import (
    verify_disphenoid_dirichlet_thomson_bernoulli_and_oseen_wake,
    verify_native_tvor_lattice_1loop_qed_beta_and_schwinger_eh,
    verify_pati_salam_shamir_dw_and_overlap_ginsparg_wilson,
)

pytestmark = pytest.mark.slow


def test_pati_salam_shamir_dw_and_overlap_ginsparg_wilson() -> None:
    res = verify_pati_salam_shamir_dw_and_overlap_ginsparg_wilson()
    assert res.sin2_theta_w0_exact is True
    assert res.all_16_anomalies_zero is True
    assert res.shamir_decay_ratio_err < 1e-4
    assert res.shamir_wall_3layer_frac > 0.90
    assert res.shamir_cone_anisotropy < 1e-4
    assert res.overlap_max_gw_err < 1e-13
    assert res.overlap_max_chiral_proj_err < 1e-13
    assert res.overlap_gamma_zero_count == 8
    assert res.overlap_corner_min_gap > 0.50
    assert res.overlap_cone_speed_err < 5e-4
    assert res.single_wall_chiral_splitting_ratio > 1.8


def test_native_tvor_lattice_1loop_qed_beta_and_schwinger_eh() -> None:
    res = verify_native_tvor_lattice_1loop_qed_beta_and_schwinger_eh()
    assert res.witten_magnetic_bijection_err < 1e-13
    assert 0.85 < res.schwinger_nf1_ratio < 1.25
    assert 0.85 < res.schwinger_nf2_ratio < 1.25
    assert 0.85 < res.beta_slope_tot_ratio < 1.20
    assert res.optical_pv_improves_beta is True
    assert res.c4_paramagnetic_negative is True
    assert 0.5 < res.eh_m020_ratio < 3.5


def test_disphenoid_dirichlet_thomson_bernoulli_and_oseen_wake() -> None:
    res = verify_disphenoid_dirichlet_thomson_bernoulli_and_oseen_wake()
    assert 0.45 < res.horn_sandwich[0] < 1.0 < res.horn_sandwich[1] < 3.5
    assert 0.45 < res.hill_sandwich[0] < 1.0 < res.hill_sandwich[1] < 3.5
    assert res.bernoulli_oh_isotropy_err < 1e-10
    assert 0.90 < res.bernoulli_gamma2_rich < 0.97
    assert res.bernoulli_gamma2_rel_drift < 0.01
    assert 0.94 < res.bernoulli_gamma3_rich < 0.99
    assert res.bernoulli_gamma3_rel_drift < 0.01
    assert res.oseen_skew_err < 1e-13
    assert res.oseen_even_gamma_err < 1e-10
    assert res.oseen_z_re10 > res.oseen_z_re5 > res.oseen_z_re1 > 1.0
    assert res.linear_stretch_re20_z < 0.0
