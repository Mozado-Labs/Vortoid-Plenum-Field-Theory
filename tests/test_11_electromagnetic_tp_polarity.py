"""Tests for Pillar 11: Electromagnetic T/P polarity & two-channel charge/gravity coexistence."""

from __future__ import annotations

import numpy as np
import sympy as sp

from pft5.electromagnetic_tp_polarity import (
    analyze_hydrodynamic_tp_rectification,
    prove_linear_vs_two_channel_polarity_theorem,
    simulate_3d_charged_and_neutral_spinar_grouping,
)


def test_linear_vs_two_channel_polarity_theorem() -> None:
    res = prove_linear_vs_two_channel_polarity_theorem()
    assert res.naive_linear_antigravity_minus is True
    assert res.naive_linear_neutral_gravity == 0

    assert res.el_phi_residual == 0
    assert res.el_N_residual == 0
    assert res.el_Psi_residual == 0
    assert res.neutral_pair_eta_sum == 0
    assert res.coulomb_like_repulsive is True
    assert res.coulomb_unlike_attractive is True
    assert res.metric_Psi_charge_diff == 0
    assert res.metric_N_charge_diff == 0

    N_atoms, m, r = sp.symbols("N_atoms m r", positive=True)
    assert sp.simplify(res.neutral_cluster_lambda_R + (5 - 2 * sp.sqrt(2)) * N_atoms * m / r) == 0
    assert sp.simplify(res.neutral_cluster_lambda_r + (3 - 2 * sp.sqrt(2)) * N_atoms * m / r) == 0


def test_hydrodynamic_tp_rectification_drives_neutral_pair_hill() -> None:
    res = analyze_hydrodynamic_tp_rectification(deltas=(0.0, 0.08, 0.15, 0.22))
    assert abs(res.horn_inertia_ratio_Itor_over_Ipol - 3.5) < 1e-10
    assert all(abs(x) < 1e-12 for x in res.mean_linear_JP_shift)
    assert all(abs(x) < 1e-12 for x in res.mean_linear_JT_shift)

    # Individual charge polarity splits +1 toward Hill (<1) and -1 toward Ring (>1)
    assert res.s_D_plus[-1] < 1.0 < res.s_D_minus[-1]
    # Coupled neutral pair is rectified monotonically into Hill (s_D < 1)
    assert all(s < 1.0 for s in res.s_D_neutral_pair)
    assert res.s_D_neutral_pair[0] > res.s_D_neutral_pair[-1]


def test_3d_charged_and_neutral_spinar_cluster_coexistence() -> None:
    sim = simulate_3d_charged_and_neutral_spinar_grouping()
    plus = sim.single_plus
    minus = sim.single_minus
    cluster = sim.neutral_8core_cluster

    assert plus.total_charge == 1
    assert minus.total_charge == -1
    assert cluster.total_charge == 0

    # Opposite charges mirror poloidal circulation share around 50/50 while sharing identical gravity
    assert float(np.max(np.abs((plus.poloidal_share + minus.poloidal_share) - 1.0))) < 1e-12
    assert np.allclose(plus.s_D, minus.s_D, atol=1e-12)
    assert np.allclose(plus.clock_rate, minus.clock_rate, atol=1e-12)
    assert float(np.min(plus.poloidal_share)) > 0.5
    assert float(np.max(minus.poloidal_share)) < 0.5

    # Neutral 8-core cluster restores global 50/50 circulation share & cancels far-field EM bias
    assert abs(cluster.mean_poloidal_share - 0.5) < 1e-12
    corner_idx = 0
    assert abs(float(cluster.poloidal_share[corner_idx]) - 0.5) < 5e-3
    # While constructive total mass compresses center Spinars into Poloidal Hill & dilates time
    center_idx = sim.positions.shape[0] // 2
    assert cluster.regimes[center_idx] == "hill"
    assert cluster.center_s_D < 0.99
    assert cluster.center_clock_rate < plus.center_clock_rate < 1.0
    assert cluster.center_clock_rate < 0.93
