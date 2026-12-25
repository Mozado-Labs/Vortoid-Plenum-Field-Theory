"""Tests for Pillar 3 Next Phase: SO(3)-gauged carrier pitch, 3D L-BFGS Q=1 relaxation, and periodic neutral dipole."""

from __future__ import annotations

import sympy as sp

from pft5.gauged_defect_lattice import (
    compute_gauged_q2_rotated_channel,
    compute_periodic_neutral_dipole,
    prove_so3_pitch_orthonormality_and_gauge,
    solve_3d_unfrustrated_q1_relaxation,
)
from pft5.topological_defect import E_STAR


def test_so3_covariant_pitch_cures_rotated_core_mismatch() -> None:
    res = prove_so3_pitch_orthonormality_and_gauge()
    assert res.orthonormality_residuals == sp.zeros(3, 3)
    # Fixed frame works on unrotated defect, fails badly on rotated defect, Procrustes SO(3) cures it!
    assert res.unrotated_single_e_res < 5e-3
    assert res.rotated_single_ungauged_e_res > 30.0
    assert res.rotated_single_gauged_e_res < 5e-3
    assert abs(res.rot_det_min - 1.0) < 1e-10
    assert res.rot_ortho_max_err < 1e-10


def test_q2_gauged_rotated_interaction_decays() -> None:
    res = compute_gauged_q2_rotated_channel(separations=(2.0, 3.0, 4.5, 6.0))
    # Un-gauged stays ~42 even at sep = 6.0; SO(3)-gauged interaction energy decays monotonically
    assert res.ungauged_rotated_mismatch[-1] > 35.0
    g = res.gauged_rotated_pitch_energy
    assert g[0] > g[1] > g[2] > g[3]
    assert g[-1] < 0.20 * res.ungauged_rotated_mismatch[-1]
    assert res.gauged_bps_interaction[0] > res.gauged_bps_interaction[-1] > 0.0


def test_3d_unfrustrated_lbfgs_relaxation() -> None:
    res = solve_3d_unfrustrated_q1_relaxation(box_half=5.0, grid_n=24)
    # Exact adjoint discrete gradient verification
    assert res.max_analytic_vs_fd_grad_err < 1e-7
    # Distorted seed loses >90% excess energy while preserving topological charge vs same-stencil BPS
    assert res.initial_energy > 2.5 * res.bps_reference_energy
    assert res.relaxed_energy < 1.05 * res.bps_reference_energy
    assert res.energy_history[-1] <= res.energy_history[0] * 0.20
    assert abs(res.relaxed_charge - res.bps_reference_charge) < 0.03
    assert res.relaxed_charge_4th_order > 0.85
    assert res.max_gradient_norm < 1e-3


def test_periodic_neutral_dipole_no_frustration() -> None:
    res = compute_periodic_neutral_dipole(box_half=5.5, grid_n=56, separation=4.4)
    # Exact neutrality Q_tot = (+1) + (-1) = 0 on T^3 with clean +-1 cores and ~2*E_* energy
    assert abs(res.total_charge) < 1e-4
    assert abs(res.positive_half_charge - 1.0) < 0.06
    assert abs(res.negative_half_charge + 1.0) < 0.06
    assert abs(res.e_bps_total - 2.0 * E_STAR) / (2.0 * E_STAR) < 0.15
