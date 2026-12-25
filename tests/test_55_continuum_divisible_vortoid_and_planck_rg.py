"""Tests for Pillar 55: Infinitely Divisible Continuum Plenum & Variable Vortoid Scale."""

from __future__ import annotations

import pytest
import sympy as sp

from pft5.cellular_euler_em_skyrme_and_disclination_bridge import ALPHA_EM_CODATA_INV
from pft5.continuum_divisible_vortoid_and_planck_rg import (
    verify_continuum_scale_vs_packet_quantization_scope,
    verify_continuum_variable_vortoid_convexity_and_equilibration,
    verify_infinitely_divisible_planck_cell_rg_and_channel_tortuosity,
    verify_variable_size_vortoid_response_and_hodge_invariance,
)


@pytest.mark.slow
def test_infinitely_divisible_planck_cell_rg_and_channel_tortuosity() -> None:
    res = verify_infinitely_divisible_planck_cell_rg_and_channel_tortuosity()
    assert abs(res.dk_planck_4port_over_lpl - 1.2173) < 1e-3
    assert res.nonsusy_lr_alpha_em_inv_ir_bubble < 85.0
    assert res.nonsusy_lr_alpha_em_inv_ir_belt < 85.0
    assert res.nonsusy_dparity_lr_alpha_em_inv_ir_bubble < 90.0
    assert 1.0e12 < res.ms_293_mr_gev < 1.0e13
    assert res.ms_293_alpha_em_inv_ir_belt < ALPHA_EM_CODATA_INV < res.ms_293_alpha_em_inv_ir_bubble
    assert abs(res.ms_293_alpha_em_inv_ir_bubble - ALPHA_EM_CODATA_INV) / ALPHA_EM_CODATA_INV < 0.002
    assert abs(res.ms_293_alpha_em_inv_ir_belt - ALPHA_EM_CODATA_INV) / ALPHA_EM_CODATA_INV < 0.01
    assert res.vminus_vs_vplus_vs_singlet_iso_err < 1e-13
    assert abs(res.sin2_tw_3d_homogenized - 0.375) < 1e-14
    assert res.voigt_reuss_sin2_spread_bubble < 0.003
    assert res.voigt_reuss_sin2_spread_belt < 0.02


@pytest.mark.slow
def test_continuum_variable_vortoid_convexity_and_equilibration() -> None:
    res = verify_continuum_variable_vortoid_convexity_and_equilibration()
    assert 8.0 < res.beltrami_p7_crest_factor < 12.0
    assert res.saddle_exponent_j_rr == sp.Rational(-2, 3)
    assert res.convex_exponent_phi == sp.Rational(2, 3)
    assert res.initial_volume_ratio_max_min > 2.4
    assert res.initial_face_count > 50
    assert res.final_face_count == 24
    assert res.energy_monotone_decrease is True
    assert res.initial_excess_energy > 0.05
    assert res.final_excess_energy < 1e-10
    assert res.final_dk_rel_spread < 1e-6
    assert res.final_hbar_cell_rel_spread < 1e-6


def test_variable_size_vortoid_response_and_hodge_invariance() -> None:
    res = verify_variable_size_vortoid_response_and_hodge_invariance()
    assert res.sealed_pressure_exponent == sp.Rational(-1, 4)
    assert res.equilibrated_pressure_exponent == sp.Rational(-1, 2)
    assert res.unequal_volume_max / res.unequal_volume_min > 2.4
    assert res.unequal_face_count > 50
    assert res.unequal_pyramid_volume_max_err < 1e-13
    assert res.unequal_hodge_maxwell_isotropy_err < 1e-13


def test_continuum_scale_vs_packet_quantization_scope() -> None:
    res = verify_continuum_scale_vs_packet_quantization_scope()
    assert res.continuum_hbar_scaling_check == 0
    assert res.alpha0_inv_gamma_free_residual == 0
    assert res.wave_amplitude_homogeneity_degree == 2
    assert res.continuous_occupation_possible is True
