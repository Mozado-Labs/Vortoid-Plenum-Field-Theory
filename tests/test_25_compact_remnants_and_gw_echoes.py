"""Tests for Step 3: Horizonless compact remnants, finite tortoise depth, unitary evolution & GW echoes."""

from __future__ import annotations

from pft5.compact_remnants_and_gw_echoes import (
    prove_finite_tortoise_depth_on_coupled_soliton,
    simulate_1plus1d_unitary_ringdown_and_gw_echoes,
)


def test_finite_tortoise_depth_on_coupled_soliton() -> None:
    res = prove_finite_tortoise_depth_on_coupled_soliton()
    assert res.min_lapse > 0.8
    assert res.origin_lapse > 1.0
    assert 0.0 < res.finite_tortoise_depth_at_10 < 50.0
    assert res.origin_pot_prefactor > 0.0


def test_1plus1d_unitary_ringdown_and_gw_echoes() -> None:
    res = simulate_1plus1d_unitary_ringdown_and_gw_echoes()
    assert res.max_symplectic_energy_rel_drift < 1e-11
    assert res.n_post_ringdown_echoes >= 2
    assert res.delay_rel_error < 0.12
