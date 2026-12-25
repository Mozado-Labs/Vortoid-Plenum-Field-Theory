"""VPFT Round 148 (`FP-05` / `L6.2.28` & `L6.2.28a_NOGO`, Core Lean 4 §130) test suite.

Covers strict C-01 dual-track AST quarantine (pure-BU Pillars 1-3, quarantined Pillar 4 in
L7.3.13b_EFT clause 21), 7 zero-residual SymPy proofs, 3-grid driven 2-qubit quantum TPM
Jarzynski/Crooks, 3-grid RK4 GKSL Spohn entropy production, 3-grid quasi-static Landauer
erasure & finite-bath Reeb-Wolf, standalone 52-cochain T_Vor 44-band optical-bath freeze-out,
exact many-body ETH on L = 7, 9, 11 parity-even mixed-field Ising chains, NG-IV.200a/b
no-go milestones, quarantined Berut/An/Batalhao/Kaufman bounds, and Core Lean 4 §130.
"""
from __future__ import annotations

import math

import pytest

from pft5.dag_round148_fp05_quantum_thermodynamics_jarzynski_crooks_landauer_and_eth_closure import (
    verify_fp05_fast_smoke,
    verify_fp05_full,
)

pytestmark = pytest.mark.slow


def test_round148_fp05_fast_smoke_guard0_lean4_and_pillar1() -> None:
    res = verify_fp05_fast_smoke()
    assert res["all_passed"] is True

    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] >= 12
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["pillar4_literal_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    lean = res["lean4_sec130"]
    assert lean["passed"] is True
    assert lean["sec130_header_present"] is True
    assert lean["decl_present"] is True
    assert lean["print_axioms_present"] is True
    assert lean["zero_sorry"] is True
    assert lean["zero_sorry_raw_sec130"] is True
    assert lean["zero_mathlib"] is True
    assert lean["zero_classical_choice"] is True
    assert lean["n_print_axioms"] >= 138

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_proofs"] == 7
    assert all(p1["res_flags"])
    assert all(p1["details"].values())


def test_round148_l6228_fp05_full_quantum_thermodynamics_closure() -> None:
    res = verify_fp05_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["block_a_ok"] is True
    assert 1.9 < p2["p_strang"] < 2.1
    assert p2["unitarity_err"] < 1.0e-13
    assert p2["jarz_err"] < 1.0e-13
    assert p2["max_crooks_err"] < 1.0e-12
    assert p2["w_diss"] > 0.0

    assert p2["block_b_ok"] is True
    assert 3.9 < p2["p_gksl"] < 4.1
    assert p2["gksl_trace_err"] < 1.0e-13
    assert p2["gksl_min_eig"] >= -1.0e-12
    assert p2["gksl_monotone"] is True
    assert p2["gksl_spohn_bal_err"] < 1.0e-12
    assert p2["gksl_sigma_diag_err"] < 1.0e-8
    assert 0.9 < p2["p_land"] < 1.15
    assert p2["land_64_excess"] > 0.0
    assert p2["land_rich_err"] < 1.0e-2
    assert p2["rw_max_res"] < 1.0e-13
    assert p2["rw_min_i"] >= -1.0e-13
    assert p2["rw_min_d"] >= -1.0e-13

    assert p2["block_c_ok"] is True
    assert p2["nilp_err"] < 1.0e-14
    assert p2["gamma_gap_err"] < 1.0e-14
    assert 0.65 < p2["min_opt_gap"] < 0.72
    assert p2["opt_freeze_factor_002"] > 5.0e10
    assert p2["tvor_ln_drift_005"] < 0.15

    assert p2["block_d_ok"] is True
    ec = p2["eth_ch"]
    ei = p2["eth_int"]
    assert 0.49 < ec[11]["mean_r"] < 0.56
    assert 0.34 < ei[11]["mean_r"] < 0.44
    assert ec[11]["sigma_diag"] < ec[9]["sigma_diag"] < ec[7]["sigma_diag"]
    assert ec[11]["sigma_off"] < ec[9]["sigma_off"] < ec[7]["sigma_off"]
    assert ec[11]["var_inf"] < ec[9]["var_inf"] < ec[7]["var_inf"]
    assert ec[11]["eth_quench_diff"] < 0.05

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng200a_passed"] is True
    assert p3["ng200b_passed"] is True
    assert p3["ng200a_crooks_bad_breach"] > 1.0
    assert p3["ng200a_jarz_wrong_t_breach"] > 0.1
    assert math.isclose(p3["ng200a_unitary_ds_breach"], math.log(2.0), rel_tol=1.0e-12)
    assert p3["ng200a_fast_land_excess"] > 1.0
    assert p3["ng200a_w_erg_inverted"] > 0.5
    assert p3["ng200b_r_gap_ch_int"] > 0.08
    assert p3["ng200b_diag_ratio_int_ch"] > 2.5
    assert p3["ng200b_dp_overcount_002"] > 5.0e10
    assert p3["ng200b_w_super_carnot"] < 0.0

    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L7.3.13b_EFT"
    assert p4["clause"] == 21
    assert abs(p4["pull_berut"]) < 1.5
    assert p4["x_opt_293"] > 1.0e28
    assert abs(p4["pull_an_jarz"]) < 1.0
    assert p4["an_uv_ratio"] < 1.0e-35
    assert p4["batalhao_crooks_err_p2"] < 0.01
    assert p4["kaufman_r_dev"] < 0.04
    assert p4["kaufman_eth_diff11"] < 0.05
