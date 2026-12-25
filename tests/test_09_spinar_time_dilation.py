"""Tests for Pillar 9: Microscopic Spinar deformation time-dilation & neighbor-variance braking."""

from __future__ import annotations

import sympy as sp

from pft5.spinar_time_dilation import (
    analyze_neighbor_variance_and_impedance_braking,
    prove_microscopic_spinar_transfer_and_clock_law,
)


def test_microscopic_spinar_transfer_and_clock_dilation_law() -> None:
    res = prove_microscopic_spinar_transfer_and_clock_law()
    varphi = sp.Symbol("varphi", real=True)
    # Bottom-up transfer speed = 1 - 2*varphi, defect ruler = 1 - varphi => clock rate = 1 - varphi
    assert sp.simplify(res.transfer_speed_1pn_series - (1 - 2 * varphi + 2 * varphi**2)) == 0
    assert sp.simplify(res.coordinate_ruler_1pn_series - (1 - varphi + sp.Rational(1, 2) * varphi**2)) == 0
    assert sp.simplify(res.clock_rate_1pn_series - (1 - varphi + sp.Rational(1, 2) * varphi**2)) == 0

    # Physical gravitational pullback: transfer speed = e^{-2 varphi} < clock rate = e^{-varphi} < 1
    assert res.grav_transfer_speed[-1] < res.grav_clock_rate[-1] < 1.0
    # Even at fixed coordinate volume (alpha=0), Hill swelling slows transfer speed below 1 vs Ring > 1
    assert res.iso_volume_transfer_speed[0] < 1.0
    assert res.iso_volume_transfer_speed[-1] > 1.0


def test_neighbor_variance_is_quadratic_and_causes_harmonic_braking() -> None:
    res = analyze_neighbor_variance_and_impedance_braking(amplitudes=(0.0, 0.3, 0.7, 1.1))
    d, th = sp.symbols("d th", real=True)
    assert res.linear_variance_coeff == 0
    assert sp.simplify(res.symbolic_series - (1 - d**2 - th**2 / 3)) == 0
    # Zero instabilities across entire supercell spectrum
    assert all(me >= -1e-12 for me in res.min_eigenvalues)
    # Harmonic-mean inter-Spinar coupling slows monotonically AND brakes strictly more than arithmetic
    hr = res.harmonic_speed_ratios
    ar = res.arithmetic_speed_ratios
    assert abs(hr[0] - 1.0) < 1e-10
    assert hr[0] > hr[1] > hr[2] > hr[3]
    assert all(hr[k] < ar[k] for k in range(1, len(hr)))
