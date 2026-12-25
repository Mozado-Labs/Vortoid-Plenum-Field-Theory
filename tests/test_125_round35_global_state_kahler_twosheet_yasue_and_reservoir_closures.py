"""Tests for Pillar 125: Round 35 4-Track Out-of-the-Box Global-State Synthesis —
Global Kähler / Berezin-Toeplitz LLL Freeze-Out, Two-Sheeted 3D Worldtube + Shared
Reservoir Channels, Yasue Symplectic-Capacity Equivalence, & Cosmic Matrix / Spin-Ice
Reservoir Ceiling + Welch Crowding Law (`L6.2.19`, `NG-IV.87`, & Lean 4 §17).
"""
from __future__ import annotations

import math

import pytest

from pft5.dag_round35_global_state_kahler_twosheet_yasue_and_reservoir_closures import (
    run_round35_fast_smoke,
    verify_l6219_global_state_kahler_twosheet_yasue_and_reservoir_closure,
)


def test_round35_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 0.5s) unmarked smoke test for Lean 4 §17, N_max=606, & Welch floor."""
    res = run_round35_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.N_max_monolithic == 606
    assert res.log10_500q_computers > 31.9
    assert res.spin_ice_125_bits > 1136.0
    assert abs(res.welch_floor_k8_d16 - (1.0 / 15.0)) < 1e-15


@pytest.mark.slow
def test_l6219_global_state_kahler_twosheet_yasue_and_reservoir_closure() -> None:
    """Verify L6.2.19, NG-IV.87a/b/c, & Lean 4 §17 across all 4 global-state tracks."""
    res = verify_l6219_global_state_kahler_twosheet_yasue_and_reservoir_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.87",)
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True

    # Track 1: Global Kahler / Berezin-Toeplitz LLL Freeze-Out vs. NG-IV.87a
    assert res.sym_part1_zero is True
    assert abs(res.offdiag_nut_norm - 2.0) < 1e-13
    assert 0.98 < res.p_lll_e0 < 1.02
    assert 0.98 < res.p_lll_chsh < 1.02
    assert 1.97 < res.p_lll_leak < 2.03
    assert res.lll_leak_001 < 5e-5
    assert res.ng87a_ll_classical_chsh_max <= 2.0 + 1e-12

    # Track 2: Two-Sheeted 3D Worldtube + Reservoir Channels vs. NG-IV.87b
    assert res.sym_part2_zero is True
    assert abs(res.twosheet_chsh - 2.0 * math.sqrt(2.0)) < 1e-14
    assert abs(res.twosheet_ghz_m3 - 4.0) < 1e-14
    assert abs(res.twosheet_wzigzag_chsh - 2.0 * math.sqrt(2.0)) < 1e-14
    assert res.twosheet_max_sig < 1e-15
    assert abs(res.singlesheet_r2_chsh - math.sqrt(2.0)) < 1e-14
    assert abs(res.singlesheet_r2_ghz) < 1e-15

    # Track 3: Yasue Symplectic-Capacity Equivalence vs. Wigner-Matched Liouville
    assert res.sym_part3_zero is True
    assert 1.98 < res.p_yasue_quartic < 2.02
    assert res.quartic_liouville_x2_err > 0.05
    assert res.harmonic_liouville_x2_err < 1e-2

    # Track 4: Cosmic Matrix / Spin-Ice Reservoir Budget, Welch Bound, & NG-IV.87c
    assert res.sym_part4_zero is True
    assert res.N_max_monolithic == 606
    assert res.log10_500q_computers > 31.9
    assert res.spin_ice_125_bits > 1136.0
    assert res.ortho_err_k16 == 0.0
    assert res.welch_satisfied == res.welch_total == 90
    assert res.min_ratio_above_welch >= 1.0 - 1e-14
    assert res.rank_pairwise_hoppe == 6
