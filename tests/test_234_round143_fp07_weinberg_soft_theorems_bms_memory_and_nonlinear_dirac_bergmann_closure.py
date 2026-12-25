"""VPFT Round 143 (`FP-07` / `L4.3.21` & `L4.3.21a_NOGO`, Core Lean 4 §125) test suite.

Covers strict C-01 dual-track quarantine (pure-BU Pillars 1-3, quarantined Pillar 4 in
L7.3.13b_EFT clause 17), 7 zero-residual SymPy proofs (Weinberg soft-photon & Low
subleading Ward identities, Weinberg soft-graviton EP uniqueness & spin-3 no-go, BMS
supertranslation operator / soft-pole = memory residue / Christodoulou-Thorne angular
factor, VPFT Master Dielectric IR-BMS protection & UV screening, fully nonlinear curved/
boosted/sheared 4D TEGR 16x16 velocity Hessian rank 6 & 10-dim primary nullspace, exact
15-pair so(1,3) Lorentz Poisson-bracket algebra & hypersurface-deformation structure,
nonlinear curved 78-var Stueckelberg + 17-aux Dirac-bracket preservation), deterministic
numerical verifications, NG-IV.195a/b sharp no-go milestones, quarantined GW150914/LISA/
PTA/GW170817/MICROSCOPE/PDG confrontations, and Core Lean 4 §125.
"""
from __future__ import annotations

import pytest

from pft5.dag_round143_fp07_weinberg_soft_theorems_bms_memory_and_nonlinear_dirac_bergmann_closure import (
    verify_fp07_fast_smoke,
    verify_fp07_full,
)

pytestmark = pytest.mark.slow


def test_round143_fp07_fast_smoke_guard0_lean4_and_pillar1() -> None:
    res = verify_fp07_fast_smoke()
    assert res["all_passed"] is True

    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] >= 14
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["pillar4_literal_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    lean = res["lean4_sec125"]
    assert lean["passed"] is True
    assert lean["sec125_header_present"] is True
    assert lean["decl_present"] is True
    assert lean["print_axioms_present"] is True
    assert lean["zero_sorry"] is True
    assert lean["zero_sorry_raw_sec125"] is True
    assert lean["zero_mathlib"] is True
    assert lean["zero_classical_choice"] is True
    assert lean["n_print_axioms"] >= 133

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_proofs"] == 7
    assert all(p1["res_flags"])
    assert all(p1["details"].values())


def test_round143_l4321_fp07_full_soft_bms_and_nonlinear_dirac_bergmann_closure() -> None:
    res = verify_fp07_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["max_soft_em"] < 1.0e-14
    assert p2["max_low_em"] < 1.0e-13
    assert p2["max_soft_gr"] < 1.0e-14
    assert p2["max_ep_anom"] > 0.1
    assert p2["max_spin3_anom"] > 1.0
    assert p2["mem_grid"][-1]["err"] < 1.0e-7
    assert p2["p_simp_mem"] > 4.0
    assert abs(p2["mem_soft_val"] - 1.0) < 1.0e-7
    assert p2["bms_eigs"][0] == 0.0 and p2["bms_eigs"][1] == 0.0
    assert all(p2["bms_eigs"][i] < p2["bms_eigs"][i + 1] for i in range(2, 8))
    assert p2["k_ir"] < 2.0e-8
    assert p2["k_gal"] > 0.9999
    assert p2["k_uv"] < 1.0e-23
    assert p2["all_ranks_ok"] is True
    assert p2["dewitt_sig_ok"] is True
    assert p2["min_sig6"] > 1.0e-3
    assert p2["max_sig10"] < 1.0e-12
    assert p2["max_null_res"] < 1.0e-12
    assert p2["so13_err"] < 1.0e-14
    assert p2["hd_grid"][-1]["err"] < 1.0e-4
    assert p2["p_hd4"] > 3.85
    assert p2["max_aux_det_y_err"] < 1.0e-13

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng195a_passed"] is True
    assert p3["ng195b_passed"] is True
    assert p3["ng195a_ep_anom"] > 0.4
    assert p3["ng195a_spin3_val"] == 4
    assert p3["ng195a_ir_protection_ratio"] > 5.0e7
    assert p3["ng195b_rank_tegr"] == 6
    assert p3["ng195b_rank_d1"] == 12
    assert p3["ng195b_rank_d2"] == 12
    assert p3["ng195b_rank_d3"] == 9
    assert p3["ng195b_lorentz_breach_d1"] > 0.1
    assert p3["ng195b_lorentz_breach_d3"] > 0.05

    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L7.3.13b_EFT"
    assert 1.0e-22 < p4["dh_gw150914_mem"] < 1.0e-21
    assert p4["dh_lisa_smbh_mem"] > 1.0e-20
    assert p4["k_master_pta"] < 1.0e-5
    assert p4["k_master_lisa"] < 1.0e-20
    assert p4["k_master_gw15"] < 1.0e-25
    assert p4["cgw_residual"] == 0.0
    assert p4["ep_residual"] == 0.0
    assert p4["mgamma_ev"] == 0.0
