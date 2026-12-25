"""Pytest suite for Round 149 (FP-10): Boltzmann H-Theorem, Onsager-Casimir, Green-Kubo, & T_Vor Kinetics."""
from __future__ import annotations

import pytest

from pft5.dag_round149_fp10_boltzmann_h_theorem_onsager_reciprocity_and_green_kubo_closure import (
    verify_fp10_fast_smoke,
    verify_fp10_full,
)

pytestmark = pytest.mark.slow


def test_round149_fp10_fast_smoke_guard0_lean4_and_pillar1() -> None:
    res = verify_fp10_fast_smoke()
    assert res["all_passed"] is True

    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] == 12
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    ln = res["lean4_sec131"]
    assert ln["passed"] is True
    assert ln["n_print_axioms"] >= 139
    assert ln["zero_sorry"] is True
    assert ln["zero_mathlib"] is True
    assert ln["zero_classical_choice"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_proofs"] == 7
    assert all(p1["res_flags"])


def test_round149_l2210_fp10_full_boltzmann_onsager_green_kubo_closure() -> None:
    res = verify_fp10_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["block_a"]["ok"] is True
    assert 3.85 < p2["block_a"]["p_rk4"] < 4.15
    assert p2["block_b"]["ok"] is True
    assert p2["block_b"]["onsager_sym_err"] < 1.0e-9
    assert p2["block_b"]["gk_lr_err"] < 1.0e-6
    assert 3.5 < p2["block_b"]["p_gk"] < 4.5
    assert p2["block_b"]["casimir_sym_err"] < 1.0e-9
    assert p2["block_b"]["markov_casimir_err"] < 1.0e-9
    assert p2["block_b"]["hall_casimir_err"] < 1.0e-15
    assert p2["block_c"]["ok"] is True
    assert p2["block_c"]["nilp_err"] < 1.0e-14
    assert p2["block_c"]["gamma_gap_err"] < 1.0e-14
    assert p2["block_c"]["iso_err_nk12"] < 1.0e-10
    assert p2["block_c"]["opt_ratio_005_nk12"] < 1.0e-3
    assert p2["block_c"]["ln_drift_005"] < 0.05
    assert p2["block_d"]["ok"] is True
    assert p2["block_d"]["max_cw_err_b0"] < 1.0e-12
    assert p2["block_d"]["max_cw_err_bp"] < 1.0e-11
    assert p2["block_d"]["kk_rel_err"] < 5.0e-3
    assert p2["block_d"]["q_onsager_err"] < 1.0e-12
    assert p2["block_d"]["q_casimir_err"] < 1.0e-12
    assert p2["block_d"]["q_mag_asym"] > 1.0e-2

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng201a_passed"] is True
    assert p3["ng201a_nondb_eq_ctrl"] < 1.0e-8
    assert p3["ng201a_nondb_onsager_breach"] > 0.05
    assert p3["ng201b_passed"] is True

    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L7.3.13b_EFT"
    assert p4["clause"] == 22
    assert 4.0e-13 < p4["d_einstein_m2_s"] < 4.6e-13
    assert 5.9 < p4["jn_cw_factor_fridge"] < 6.1
    assert abs(p4["jn_cw_factor_room"] - 1.0) < 1.0e-5
    assert p4["tvor_opt_ratio_005"] < 1.0e-3
