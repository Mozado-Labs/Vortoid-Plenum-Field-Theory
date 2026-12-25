"""Tests for Pillar 2: Space-filling Kelvin Voronoi foam, fixed-volume Spinar family, and full-BZ Bloch certification."""

from __future__ import annotations

import math

import numpy as np

from pft5.spinar_cell import (
    certify_kelvin_bloch_zone,
    compute_exact_vortex_family,
    compute_kelvin_voronoi_foam,
)


def test_kelvin_voronoi_space_filling_foam() -> None:
    res = compute_kelvin_voronoi_foam()
    expected_cell_vol = 64.0 / 12.0  # 16/3 d_K^3

    assert len(res.cell_volumes) == 12
    assert np.allclose(res.cell_volumes, expected_cell_vol, atol=1e-10)
    assert abs(float(np.sum(res.cell_volumes)) - 64.0) < 1e-10
    # Every Spinar Voronoi cell shares exactly 4 primary finite-area facets along G_S contacts
    assert res.primary_facet_counts == [4] * 12
    assert res.primary_facet_area > 0.5
    assert res.effective_phase_coupling_per_sigma_dK > 0.4


def test_exact_norbury_hill_horn_ring_vortex_family() -> None:
    res = compute_exact_vortex_family(R0=1.0)
    # Exact volume preservation V = 2 * pi^2 * R0^3 across the entire Hill <-> Horn <-> Ring morphing
    assert res.max_volume_rel_error < 1e-10
    # Quantify App.tsx polynomial approximation discrepancy (< 2%)
    assert res.max_app_R_scale_rel_error < 0.02

    V_expected = 2.0 * math.pi**2
    assert abs(res.horn_torus_I_tor - 1.75 * V_expected) < 1e-12
    assert abs(res.horn_torus_I_pol - 0.50 * V_expected) < 1e-12

    # Minimum of circulation energy shifts smoothly across all 3 regimes depending on J_P / J_T
    eq = res.equilibrium_s_D_for_ratios
    assert eq["toroidal_dominant_0.5x"] > 1.0  # Ring torus
    assert abs(eq["balanced_horn_1.0x"] - 1.0) < 0.015  # Horn transition near 1.0
    assert eq["poloidal_dominant_1.8x"] < 1.0  # Hill poloidal vortex


def test_full_brillouin_zone_bloch_certification() -> None:
    res = certify_kelvin_bloch_zone(grid_side=51)
    expected_gamma = np.array([0, 2, 2, 4, 4, 4, 4, 4, 4, 6, 6, 8], dtype=float)
    assert np.allclose(res.gamma_spectrum, expected_gamma, atol=1e-12)

    for slope in res.acoustic_slopes_by_direction.values():
        assert abs(slope - 4.0 / 3.0) < 1e-6

    # Certified positive optical gap (> 0.5 at BZ corner) and unique Gamma zero over entire BZ [-pi/4, pi/4]^3
    assert res.certified_optical_gap_lower_bound > 0.5
    assert res.certified_min_lambda0_outside_gamma > 0.0
