"""Tests for Pillar 3: Multiscale S^3 topological defect, frustration fix, and Q=2 interaction."""

from __future__ import annotations

from pft5.topological_defect import (
    E_STAR,
    compute_q2_channel_interaction,
    diagnose_periodic_frustration,
    solve_unfrustrated_q1_defect,
    verify_multiscale_port_degree,
)


def test_periodic_frustration_diagnosis_matches_route_c() -> None:
    res = diagnose_periodic_frustration()
    # Exact reproduction of Nov 16 Route C continuum values
    assert abs(res.route_c_3_6["E_B"] - 0.044330522) < 2e-6
    assert abs(res.route_c_3_6["E_V"] - 0.044327120) < 2e-6
    assert abs(res.route_c_3_6["E_res"] - 3.380102884) < 5e-5
    assert abs(res.route_c_3_6["E_total"] - 3.468760526) < 5e-5
    assert abs(res.route_c_4_8["E_total"] - 2.667809983) < 5e-5

    # Frustration decays strictly as O(1/R_out) -> R_out * excess_ratio stays O(1) bounded
    ratios = [x[1] for x in res.scaling_ratios]
    products = [x[2] for x in res.scaling_ratios]
    assert all(ratios[k + 1] < ratios[k] for k in range(len(ratios) - 1))
    assert max(products) < 350.0 and min(products) > 150.0


def test_multiscale_port_degree_resolution() -> None:
    degrees = verify_multiscale_port_degree(scales=(1.0, 2.0, 2.5, 3.0))
    # Single-cell core (1.0 d_K) aliases to Q_h=0 on 24-port Delaunay complex
    assert degrees[1.0] == 0
    # Collective multi-Spinar defects (ell_d >= 2.0 d_K) cleanly resolve Q_h=+1
    assert degrees[2.0] == 1
    assert degrees[2.5] == 1
    assert degrees[3.0] == 1


def test_unfrustrated_q1_relaxation_and_radial_stability() -> None:
    res = solve_unfrustrated_q1_defect(n_interior=120)
    assert res.initial_energy > 1.5 * E_STAR
    assert abs(res.relaxed_energy - E_STAR) / E_STAR < 1e-4
    assert res.grad_inf_norm < 1e-10
    assert res.max_profile_error < 2e-3
    assert res.hessian_min_eigenvalue > 0.0


def test_q2_interaction_channels() -> None:
    res = compute_q2_channel_interaction(separations=(2.0, 3.0, 4.5), box_half=8.0, grid_n=64)
    # Single-center grid accuracy with 4th-order differences
    assert abs(res.Q1_grid - 1.0) < 0.02
    assert abs(res.E1_bps - E_STAR) / E_STAR < 0.025
    # Verify Q=2 topological charges in both stereographic superpositions
    for q_al, q_rot in zip(res.aligned_charges, res.rotated_charges):
        assert abs(q_al - 2.0) < 0.12
        assert abs(q_rot - 2.0) < 0.05
    # Gauge-invariant BPS core repulsion: strictly positive and monotonically decaying with R
    al_u = res.aligned_bps_interaction
    rot_u = res.rotated_bps_interaction
    assert al_u[0] > al_u[1] > al_u[2] > 0.0
    assert rot_u[0] > rot_u[1] > rot_u[2] > 0.0
    # 180-deg isospin rotation lowers short-range BPS core barrier
    assert rot_u[0] < al_u[0]
    # SO(3)-invariant sigma gradient interaction is attractive in the rotated dipole channel
    assert res.rotated_sigma_interaction[0] < res.rotated_sigma_interaction[-1] < 0.0
    # Un-gauged fixed target K_a(N) breaks isospin covariance on rotated cores
    assert res.rotated_fixed_frame_mismatch[-1] > 20.0
