"""Tests for Pillar 56: Planck-Cell Strong Coupling Geometry & 2-Loop Unification."""

from __future__ import annotations

import pytest
import sympy as sp

from pft5.continuum_divisible_vortoid_and_planck_rg import ALPHA_S_MZ
from pft5.strong_coupling_2loop_and_color_geometry import (
    verify_24face_orthogonal_color_generator_geometry,
    verify_forward_alpha_s_and_lambda_qcd_transmutation,
    verify_pati_salam_thresholds_and_error_budget,
    verify_two_loop_planck_cell_joint_unification,
)


@pytest.mark.slow
def test_24face_orthogonal_color_generator_geometry() -> None:
    res = verify_24face_orthogonal_color_generator_geometry()
    assert res.bevel_face_count == 24
    assert res.max_adjacent_axis_dot == 0.0
    assert abs(res.min_color_gen_norm - 1.0) < 1e-14
    assert res.max_color_gen_owner_axis_dot == 0.0
    assert res.max_color_gen_face_normal_dot == 0.0
    assert res.all_faces_opposite_chirality is True
    assert res.isotropy_888_tensor_max_err < 1e-14
    assert res.a0_belt_internal < res.a3_transverse_belt < res.a3_color_midpoint < res.a0_dec_unstagnated
    assert res.transverse_over_internal_ratio > 1.10


@pytest.mark.slow
def test_two_loop_planck_cell_joint_unification() -> None:
    res = verify_two_loop_planck_cell_joint_unification()
    assert res.mu_uv_gev > 1.0e19
    assert 5.0 < res.beltrami_ms_star_tev < 10.0
    assert 1.0e12 < res.beltrami_mr_star_gev < 1.0e13
    assert res.beltrami_vs_midpoint_rel_err < 0.02
    assert 10.0 < res.bubble_ms_star_tev < 16.0
    assert res.cps_hierarchy_beltrami < 1e-28


@pytest.mark.slow
def test_forward_alpha_s_and_lambda_qcd_transmutation() -> None:
    res = verify_forward_alpha_s_and_lambda_qcd_transmutation()
    assert res.alpha_s_mz_naive_equality > 0.20
    assert res.alpha_s_mz_unstagnated_dec < ALPHA_S_MZ < res.alpha_s_mz_transverse_belt
    assert res.midpoint_alpha_s_rel_err < 0.05
    assert 0.5 < res.ell_qcd_midpoint_fm < 1.2
    assert res.ell_qcd_bracket_fm[0] < res.ell_qcd_pdg_fm < res.ell_qcd_bracket_fm[1]


@pytest.mark.slow
def test_pati_salam_thresholds_and_error_budget() -> None:
    res = verify_pati_salam_thresholds_and_error_budget()
    assert res.ps_sextet_shifts_by_n6[3] < 25.5 < res.ps_sextet_shifts_by_n6[2]
    assert 0.25 < res.exact_stagnation_weight_w_star < 0.65
    assert sp.simplify(res.symbolic_gluino_shift_formula.subs({sp.Symbol("M_g", positive=True): 1, sp.Symbol("M_W", positive=True): 1})) == 0
    assert res.quadrature_theoretical_uncertainty > 1.0
