"""Tests for Step 2: Galactic rotation curves, Tully-Fisher, linear growth & acoustic peaks."""

from __future__ import annotations

import sympy as sp

from pft5.galactic_halos_and_cmb_acoustic import (
    analyze_galactic_rotation_channels,
    analyze_linear_growth_and_acoustic_peaks,
)


def test_galactic_rotation_channels() -> None:
    res = analyze_galactic_rotation_channels()
    assert res.passive_braking_kepler_exponent == sp.Rational(-1, 2)
    assert res.lane_emden_n1_ode_residual == 0
    assert res.core_slope_at_origin == 0
    assert res.nonlinear_port_tully_fisher_exponent == 4

    assert res.outer_kepler_fractional_drop > 0.30
    assert res.outer_halo_plateau_variation < 0.08
    assert res.outer_threshold_plateau_variation < 0.05


def test_linear_growth_and_acoustic_peaks() -> None:
    res = analyze_linear_growth_and_acoustic_peaks()
    assert res.edS_growth_ode_residual == 0
    assert res.dark_growth_factor_since_eq > 3.0 * res.baryon_growth_factor_since_dec
    assert res.n_peaks_detected >= 3
    assert res.baryon_loading_peak1_gt_peak2 is True
