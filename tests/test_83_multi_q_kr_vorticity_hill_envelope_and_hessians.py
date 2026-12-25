"""Tests for Pillar 83 (Milestone 41): Multi-Soliton Q=2,3 KR-Hopf Vorticity (L0.3.2_EXT),
Axisymmetric Steady Euler Fraenkel-Norbury-Hill Envelope (L2.1.2_EXT),
3D Multi-Q Constrained Riemannian Newton-CG Hessians (L3.1.9_OPEN_MULTI_Q_HESSIAN),
and Nonlinear 3D Simplicial Torsion-Free Uniqueness (L4.2 Ext)
(`EXP.SOLITON.MULTI_Q_KR_VORTICITY_HILL_ENVELOPE_AND_HESSIANS`).
"""

import math
import pytest

from pft5.multi_q_kr_vorticity_hill_envelope_and_hessians import (
    verify_3d_multi_q_riemannian_newton_hessians,
    verify_axisymmetric_fraenkel_norbury_hill_envelope,
    verify_multi_soliton_q2_q3_kr_hopf_vorticity,
    verify_nonlinear_torsion_uniqueness_and_bu_scorecard,
)

pytestmark = pytest.mark.slow


def test_multi_soliton_q2_q3_kr_hopf_vorticity() -> None:
    res = verify_multi_soliton_q2_q3_kr_hopf_vorticity()
    assert len(res.sympy_u1_u2_residuals) == 6
    assert all(r == 0 for r in res.sympy_u1_u2_residuals)
    assert res.q1_exact_4pi2_over_3_err < 1.0e-8
    assert res.q1_spectral_n48_to_n64_rel_drift < 1.0e-8
    assert abs(res.ivort_over_id2_by_q[1] - 2.0 / 9.0) < 1.0e-4
    assert res.subadditive_binding_deficit_q2 < -0.05
    assert res.subadditive_binding_deficit_q3 < -0.25
    for q_ch in (1, 2, 3):
        assert res.monopole_q_by_q[q_ch] < 1.0e-14
        assert -3.10 < res.far_field_rms_slope_by_q[q_ch] < -2.90
    assert res.separated_pair_monopole_max < 1.0e-11
    assert res.separated_pair_interaction_slope < -2.4


def test_axisymmetric_fraenkel_norbury_hill_envelope() -> None:
    res = verify_axisymmetric_fraenkel_norbury_hill_envelope()
    assert res.sympy_c1_stream_match_residual == 0
    assert res.sympy_c1_vel_match_residual == 0
    assert res.sympy_hill_inertia_ratio == 1
    assert 0.97 < res.hill_exact_sd_threshold < 0.99
    assert res.hill_3grid_sizes == (24, 36, 48)
    assert res.hill_3grid_l2_errors[2] < res.hill_3grid_l2_errors[1] < res.hill_3grid_l2_errors[0]
    assert res.hill_3grid_max_errors[2] < 5.0e-4
    assert res.hill_convergence_order_l2 > 2.0
    assert res.hill_convergence_order_max > 1.9
    assert res.branch_crosses_sd_unity_monotonically is True
    assert res.branch_sd_values[0] < 1.0 < res.branch_sd_values[-1]
    assert res.branch_itor_over_ipol[0] < 1.0 and res.branch_itor_over_ipol[-1] > 8.0


def test_3d_multi_q_riemannian_newton_hessians() -> None:
    res = verify_3d_multi_q_riemannian_newton_hessians()
    assert res.closed_boundary_faces == 0
    assert res.n_vertices_free >= 120
    assert res.n_tangent_dofs == 3 * res.n_vertices_free
    assert res.coarse_m5_q2_initial_degree == 0
    for q_ch in (1, 2, 3):
        assert res.initial_degree_by_q[q_ch] == q_ch
        assert res.converged_degree_by_q[q_ch] == q_ch
        assert res.grad_fd_err_by_q[q_ch] < 1.0e-10
        assert res.max_site_grad_by_q[q_ch] < 1.0e-12
        assert res.rms_mass_grad_by_q[q_ch] < 1.0e-12
        assert res.hessian_sym_err_by_q[q_ch] < 1.0e-12
        assert res.min_raw_eig_by_q[q_ch] > 0.02
        assert res.min_mass_eig_by_q[q_ch] > 0.0
    assert res.converged_energy_by_q[1] < res.converged_energy_by_q[2] < res.converged_energy_by_q[3]


def test_nonlinear_torsion_uniqueness_and_bu_scorecard() -> None:
    res = verify_nonlinear_torsion_uniqueness_and_bu_scorecard()
    assert res.n_wide_so3_seeds == 8
    assert res.initial_so3_frobenius_spread_min > 1.0
    assert res.max_torsion_residual_across_seeds < 1.0e-13
    assert res.max_pairwise_solution_spread < 1.0e-13
    assert math.isclose(res.antipodal_boundary_angle_rad, math.pi, rel_tol=1e-12)
    assert res.scorecard_totals == (1, 3, 4, 6)
    assert res.certified_bu_ready is True
