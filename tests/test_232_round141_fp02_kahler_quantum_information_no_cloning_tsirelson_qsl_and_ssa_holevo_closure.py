"""VPFT Round 141 (`FP-02` / `L6.2.25` & `L6.2.25a_NOGO`, Core Lean 4 §123) test suite.

Covers strict C-01 dual-track quarantine (pure-BU Pillars 1-3, quarantined Pillar 4 in
L7.3.13b_EFT clause 15), 7 zero-residual SymPy proofs (No-Cloning / No-Broadcasting /
Buzek-Hillery 5/6, exact Tsirelson 2*sqrt(2) Landau & SOS certificate, general Bloch
Kahler-Robertson-Schrodinger uncertainty identity, Fubini-Study / Anandan-Aharonov speed
and Mandelstam-Tamm time, Margolus-Levitin cosine touchpoints & unified QSL crossover,
Klein/DPI strict convexity & Holevo binary pure-qubit ensemble, SSA & CKW monogamy),
deterministic unitary / 3-grid numerical verifications, NG-IV.193a/b sharp no-go
milestones, quarantined Delft/ETH Bell-CHSH, photonic cloning, 133Cs QSL, & optical
Holevo confrontations, and Core Lean 4 §123.
"""
from __future__ import annotations

import math

import pytest

from pft5.dag_round141_fp02_kahler_quantum_information_no_cloning_tsirelson_qsl_and_ssa_holevo_closure import (
    verify_fp02_fast_smoke,
    verify_fp02_full,
)

pytestmark = pytest.mark.slow


def test_round141_fp02_fast_smoke_guard0_lean4_and_pillar1() -> None:
    res = verify_fp02_fast_smoke()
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

    lean = res["lean4_sec123"]
    assert lean["passed"] is True
    assert lean["sec123_header_present"] is True
    assert lean["decl_present"] is True
    assert lean["print_axioms_present"] is True
    assert lean["zero_sorry"] is True
    assert lean["zero_mathlib"] is True
    assert lean["zero_classical_choice"] is True
    assert lean["n_print_axioms"] >= 131

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_proofs"] == 7
    assert all(p1["res_flags"])
    assert all(p1["details"].values())


def test_round141_l6225_fp02_full_kahler_quantum_information_closure() -> None:
    res = verify_fp02_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["bh_unit_err"] < 1.0e-14
    assert p2["bh_fid_err_max"] < 1.0e-14
    assert p2["sos_err"] < 1.0e-14
    assert p2["sos_lam_min"] >= -1.0e-14
    assert all(row["max_abs_S"] <= 2.0 * math.sqrt(2.0) + 1.0e-14 for row in p2["chsh_grid"])
    assert p2["chsh_grid"][-1]["gap_to_2sqrt2"] < 1.0e-14
    assert p2["max_haar_S"] <= 2.0 * math.sqrt(2.0) + 1.0e-14
    assert p2["rs_pure_max_err"] < 1.0e-13
    assert p2["rs_mixed_min_margin"] >= -1.0e-13
    assert p2["rs_mixed_max_margin"] > 0.0
    assert p2["rs_4d_min_margin"] >= -1.0e-12
    assert 3.95 < p2["p_rk4"] < 4.05
    assert p2["rk4_grid"][-1]["speed_err"] < 1.0e-12
    assert p2["qsl_cp3_speed_err"] < 1.0e-12
    assert p2["qsl_min_ratio"] >= 1.0 - 1.0e-12
    assert p2["ssa_min_cmi"] >= -1.0e-12
    assert abs(p2["cmi_markov"]) < 1.0e-14
    assert abs(p2["cmi_ghz"] - math.log(2.0)) < 1.0e-14
    assert abs(p2["cmi_w"] - (math.log(3.0) - (2.0 / 3.0) * math.log(2.0))) < 1.0e-14
    assert p2["ckw_w_err"] < 1.0e-14
    assert p2["dpi_max_viol"] < 1.0e-12
    assert p2["holevo_max_viol"] < 1.0e-13
    assert p2["holevo_max_gap_bits"] > 0.1

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng193a_passed"] is True
    assert p3["ng193b_passed"] is True
    assert abs(p3["ng193a_cnot_plus_fidelity"] - 0.5) < 1.0e-14
    assert abs(p3["ng193a_cnot_trace_dist"] - 0.5) < 1.0e-14
    assert abs(p3["ng193a_nonlinear_signaling_bias"] - 0.5) < 1.0e-14
    assert p3["ng193a_pr_box_gap"] < -1.17
    assert abs(p3["ng193a_sub_qsl_overlap"] - 1.0 / math.sqrt(2.0)) < 1.0e-14
    assert abs(p3["ng193b_classical_clone_fid"] - 1.0) < 1.0e-14
    assert abs(p3["ng193b_classical_bell_gap"] - (2.0 * math.sqrt(2.0) - 2.0)) < 1.0e-14
    assert abs(p3["ng193b_pt_min_eig"] + 0.5) < 1.0e-14
    assert abs(p3["ng193b_unassisted_capacity_deficit_bits"] - 1.0) < 1.0e-14

    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L7.3.13b_EFT"
    assert p4["delft_sigma_above_classical"] > 2.0
    assert p4["eth_sigma_above_classical"] > 20.0
    assert p4["photonic_clone_sigma_below_perfect"] > 20.0
    assert p4["cs133_tau_obs_over_qsl"] >= 1.0
    assert p4["optical_holevo_bits"] > p4["optical_homodyne_bits"] > p4["optical_heterodyne_bits"]
