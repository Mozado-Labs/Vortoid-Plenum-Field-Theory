"""Tests for Pillar 5 Engine: Variational 3D Kelvin Spinar Field Solver."""

from __future__ import annotations

import json
import math

import numpy as np

from pft5.variational_plenum_sim import (
    exact_bps_newtonian_potential,
    run_variational_kelvin_field,
)


def test_exact_bps_potential_asymptotics() -> None:
    r = np.array([1e-5, 1.0, 20.0, 200.0])
    phi = exact_bps_newtonian_potential(r, ell_d=1.5, epsilon_grav=0.05)
    # Regular finite value at origin matching 256 / (35 * pi) * 0.05
    expected_zero = (256.0 / (35.0 * math.pi)) * 0.05
    assert abs(float(phi[0]) - expected_zero) < 1e-6
    # Far field approaches eps * ell_d / r
    assert abs(float(phi[-1]) * 200.0 - 0.05 * 1.5) < 1e-5


def test_variational_9x9x9_kelvin_field_morphs_ring_to_hill() -> None:
    res = run_variational_kelvin_field(
        lattice_side=9,
        spacing=0.9,
        defect_mode="single_q1",
        gravity_mode="isotropic_coframe",
        epsilon_grav=0.05,
        ell_d=1.2,
        s_D_vac=1.03,
    )
    assert res.positions.shape == (729, 3)
    assert res.max_volume_rel_error < 1e-10
    # Center node contracts into Hill poloidal regime (s_D < 1, q_exp < 1) while outer stays Ring (s_D > 1)
    center_idx = res.positions.shape[0] // 2
    corner_idx = 0
    assert res.s_D[center_idx] < 1.0
    assert res.regimes[center_idx] == "hill"
    assert res.q_exp[center_idx] < 1.0
    assert res.s_D[corner_idx] > 1.0
    assert res.regimes[corner_idx] == "ring"
    # Poloidal/toroidal inertia ratio grows near core vs boundary
    ratio_center = res.I_pol[center_idx] / res.I_tor[center_idx]
    ratio_corner = res.I_pol[corner_idx] / res.I_tor[corner_idx]
    assert ratio_center > ratio_corner


def test_binary_q2_and_json_snapshot_export() -> None:
    res = run_variational_kelvin_field(
        lattice_side=5,
        defect_mode="binary_q2",
        gravity_mode="weyl_scalar",
        epsilon_grav=0.04,
    )
    snap = res.to_snapshot_dict()
    assert snap["lattice_side"] == 5
    assert len(snap["nodes"]) == 125
    # Verify JSON serializability for frontend WebGL bridge
    encoded = json.dumps(snap)
    assert "isotropic_coframe" not in encoded
    assert "weyl_scalar" in encoded
    assert "clock_rate" in encoded
    assert "transfer_speed_ratio" in encoded


def test_coupled_soliton_bvp_mode_and_clock_slowdown() -> None:
    res = run_variational_kelvin_field(
        lattice_side=5,
        spacing=1.0,
        defect_mode="single_q1",
        gravity_mode="coupled_soliton_bvp",
        epsilon_grav=0.02,
        ell_d=1.2,
    )
    center_idx = res.positions.shape[0] // 2
    assert res.transfer_speed_ratio[center_idx] < res.clock_rate[center_idx] < 1.0
    assert res.s_D[center_idx] < 1.0
    assert res.regimes[center_idx] == "hill"
