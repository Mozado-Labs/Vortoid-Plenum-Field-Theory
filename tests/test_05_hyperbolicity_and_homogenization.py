"""Tests for Pillars 1 & 2 Next Phase: Voronoi Hodge-Star Homogenization & (3+1)D Strong Hyperbolicity."""

from __future__ import annotations

import numpy as np
import sympy as sp

from pft5.hyperbolicity_and_homogenization import (
    prove_fluid_acoustic_hyperbolicity,
    prove_nondiagonal_wave_hyperbolicity,
    prove_voronoi_hodge_star_homogenization,
)


def test_exact_voronoi_hodge_star_homogenization() -> None:
    res = prove_voronoi_hodge_star_homogenization()
    assert np.allclose(res.cell_volumes, 64.0 / 12.0, atol=1e-10)
    # Zero optical internal-relaxation dipole force on every Kelvin cell
    assert float(np.max(res.cell_dipole_norms)) < 1e-11
    # Exact unit-cell homogenized Hodge-star tensor T_bar == I_3
    assert res.tensor_identity_error < 1e-11
    # Zero-parameter wave-speed closure c_macro^2 == c_micro^2
    assert abs(res.micro_to_macro_speed_ratio_sq - 1.0) < 1e-6
    # Bounded O(|k|^4) lattice dispersion corrections
    assert res.bloch_quartic_anisotropy_max < 2.0


def test_fluid_acoustic_3plus1_hyperbolicity() -> None:
    res = prove_fluid_acoustic_hyperbolicity(cs_over_cop=0.65, flow_ratios=(0.0, 0.4, 0.75))
    assert res.symbolic_rest_discriminant_positive is True
    assert res.symbolic_parallel_speed_match is True
    # Real phase speeds strictly bounded within operational lightcone |v| <= c_op for |v_0| < c_op
    assert res.all_real_subluminal_for_subluminal_flow is True
    assert res.max_phase_speed_ratio <= 1.0 + 1e-12
    # Canonical wave energy strictly positive for |v_0| < c_s and across all |v_0| < c_op in null c_s=c_op limit
    assert res.positive_energy_for_subsonic_or_null is True


def test_nondiagonal_3plus1_wave_hyperbolicity() -> None:
    res = prove_nondiagonal_wave_hyperbolicity()
    c_op = sp.Symbol("c_op", real=True)
    assert res.min_kinetic_eigenvalue_xi2 > 0.0
    assert res.min_kinetic_eigenvalue_xi5 > 0.0
    assert res.hamiltonian_positive_definite is True
    assert len(res.characteristic_speeds_squared) >= 1
    for spd_sq in res.characteristic_speeds_squared:
        assert sp.simplify(spd_sq - c_op**2) == 0
