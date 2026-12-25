"""Tests for Pillar 124: Round 34 4-Front Deep Classical-Dynamics Audit — Nonlinear
Hoppe-Adler Equipartition, Noise-Free Arbitrary-|alpha|^2 Pitchfork Born Capture, &
Classical No-Loopholes Classification (`L6.2.18`, `NG-IV.86`, & Lean 4 §16).
"""
from __future__ import annotations

import pytest

from pft5.dag_round34_classical_loopholes_and_pitchfork_born_closures import (
    run_round34_fast_smoke,
    verify_l6218_classical_loopholes_and_pitchfork_born_closure,
)


def test_round34_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 0.5s) unmarked smoke test for Lean 4 §16 and Wetterich 2^-N ceiling."""
    res = run_round34_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert abs(res.c_max_n2_sq - 0.25) < 1e-15
    assert abs(res.c_max_n10_sq - 1.0 / 1024.0) < 1e-15
    assert res.wetterich_raw_chsh < 0.71


@pytest.mark.slow
def test_l6218_classical_loopholes_and_pitchfork_born_closure() -> None:
    """Verify L6.2.18, NG-IV.86a/b/c, & Lean 4 §16: Casimir-stabilized Adler Ward identity,
    mu_H=0 chaotic Hoppe 3-axis equipartition (p_sv=2.00, dC<1e-11), NG-IV.86a anisotropic/Gauss
    ceiling, NG-IV.86b extended (Q,P,phi,I) Jeans positivity, NG-IV.86c Wetterich L1 contraction,
    and noise-free arbitrary-|alpha|^2 single-outcome Born capture via Pauli-Madelung + L2.2.8
    2*Omega_0 pitchfork pointer (p_rk4=3.99, born_err=0.00e+00, bimodal>0.985, 0 X-ray noise)."""
    res = verify_l6218_classical_loopholes_and_pitchfork_born_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.86",)
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.sym_part1_zero is True
    assert 1.98 < res.p_sv_hoppe < 2.02
    assert res.hoppe_iso_max_dev < 0.035 and res.hoppe_dC_max < 1e-11
    assert res.ng86a_aniso_spread > 0.40
    assert res.ng86a_max_chsh_gauss <= 2.0 + 1e-12
    assert res.ng86a_max_mermin_gauss <= 2.0 + 1e-12
    assert res.sym_part2_zero is True and res.ext_jeans_min_eig > 0.25
    assert abs(res.h2_l2 - 1.0) < 1e-15 and abs(res.h2_l1 - 2.0) < 1e-15
    assert abs(res.c_max_n2_sq - 0.25) < 1e-15 and abs(res.c_max_n10_sq - 1.0 / 1024.0) < 1e-15
    assert res.stochastic_l1_violations == 0 and res.max_stochastic_diff_l1_ratio <= 1.0 + 1e-14
    assert res.wetterich_raw_chsh_max < 0.71 and res.wetterich_lp_100eff <= 2.0 + 1e-12
    assert res.sym_part4_zero is True and 3.95 < res.p_rk4_pm < 4.05
    assert res.born_max_abs_err < 1e-12 and res.min_bimodal_ratio > 0.98
    assert res.stochastic_xray_rate == 0.0 and res.classical_qb0_max_born_err > 0.34
