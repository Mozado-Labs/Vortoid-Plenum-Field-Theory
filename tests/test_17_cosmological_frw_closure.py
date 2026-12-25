"""Tests for Pillar 17: Cosmological FRW closure, vacuum neutrality & BAO/chronometer data."""

from __future__ import annotations

import sympy as sp

from pft5.cosmological_frw_closure import (
    evaluate_frw_expansion_against_cosmic_chronometers_and_bao,
    prove_frw_tegr_friedmann_and_vacuum_neutrality,
    verify_self_bound_cellular_circulation_gibbs_duhem,
)


def test_frw_friedmann_and_vacuum_neutrality() -> None:
    res = prove_frw_tegr_friedmann_and_vacuum_neutrality()
    assert res.static_tegr_action_sign_ratio == 1
    assert res.friedmann_constraint_residual == 0
    assert res.friedmann_acceleration_residual == 0
    assert res.relaxed_vacuum_rho == 0
    assert res.relaxed_vacuum_p == 0
    assert res.stiff_rho_scaling_exponent == -6
    assert res.stiff_eos_w == 1

    t, cs, kG = sp.symbols("t c_star kappa_G", positive=True)
    N_t = sp.Function("N")(t)
    a_t = sp.Function("a")(t)
    assert sp.simplify(res.frw_tegr_lagrangian + 3 * a_t * sp.diff(a_t, t) ** 2 / (cs * kG * N_t)) == 0

    # Issue R2: self-bound q-dependent cellular circulation EOS rho_circ(q) = alpha_circ * q^(2/3)
    circ = verify_self_bound_cellular_circulation_gibbs_duhem()
    assert circ.pressure_formula_residual == 0
    assert circ.bulk_modulus_closed_form_residual == 0
    assert circ.samples_checked >= 25
    assert circ.all_unique_positive_cubic_root is True
    assert circ.max_lambda_eff_err < 1e-13
    assert circ.max_k_bulk_formula_err < 1e-13
    assert circ.min_k_bulk_value > 0.0


def test_frw_expansion_against_published_hz_datasets() -> None:
    obs = evaluate_frw_expansion_against_cosmic_chronometers_and_bao()
    assert len(obs.data_points) == 8
    assert obs.reduced_chi2 < 1.2
    assert all(abs(pt.pull_sigma) < 2.5 for pt in obs.data_points)
    assert obs.bbn_omega_psi0_upper_bound < 1e-21
