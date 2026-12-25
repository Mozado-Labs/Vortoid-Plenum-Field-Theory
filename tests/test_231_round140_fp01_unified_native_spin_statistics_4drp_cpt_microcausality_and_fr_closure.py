"""VPFT Round 140 (`FP-01` / `L6.1.9` & `L6.1.9a_NOGO`, Core Lean 4 §122) test suite.

Covers strict C-01 dual-track quarantine (pure-BU Pillars 1-3, quarantined Pillar 4 in
L7.3.13b_EFT clause 14), 7 zero-residual SymPy proofs (SL(2,C)/Spin(4) 2*pi phase & Euclidean
I_4, universal microcausality sign lock across s=0..2 incl. covariant Rarita-Schwinger &
Fierz-Pauli, Euclidean 4D-RP OS dichotomy, discrete 2D_4^* x O_h^D CPT/Kramers, FR & 3B
microscopic quark-lepton mod-2 bridge, CAR/CCR/anyon/parastatistics, lattice Symanzik &
Wilson OS), deterministic matrix/3-grid numerical verifications, NG-IV.192a/b sharp no-go
milestones, quarantined VIP-2/Borexino/16O2/3,4He confrontations, and Core Lean 4 §122.
"""
from __future__ import annotations

import pytest

from pft5.dag_round140_fp01_unified_native_spin_statistics_4drp_cpt_microcausality_and_fr_closure import (
    verify_fp01_fast_smoke,
    verify_fp01_full,
)

pytestmark = pytest.mark.slow


def test_round140_fp01_fast_smoke_guard0_lean4_and_pillar1() -> None:
    res = verify_fp01_fast_smoke()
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

    lean = res["lean4_sec122"]
    assert lean["passed"] is True
    assert lean["sec122_header_present"] is True
    assert lean["decl_present"] is True
    assert lean["print_axioms_present"] is True
    assert lean["zero_sorry"] is True
    assert lean["zero_mathlib"] is True
    assert lean["zero_classical_choice"] is True
    assert lean["n_print_axioms"] >= 130

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_proofs"] == 7
    assert all(p1["res_flags"])
    assert p1["proca_transverse"] is True
    assert p1["details"]["p1_2_subchecks"]["fp_even_ok"] is True
    assert p1["details"]["p1_2_subchecks"]["rs_gen_err"] < 1.0e-12
    assert p1["details"]["p1_2_subchecks"]["rs_gen_p_err"] < 1.0e-12
    assert p1["details"]["p1_2_subchecks"]["rs_gen_dirac_err"] < 1.0e-12
    assert p1["fierz_pauli_trace_rest"] == 5


def test_round140_l619_fp01_full_unified_native_spin_statistics_closure() -> None:
    res = verify_fp01_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["phase_err_max"] < 1.0e-14
    assert p2["cpt_err_max"] < 1.0e-14
    assert p2["kramers_err_max"] < 1.0e-15
    assert all(r["lam_min_os"] >= -1.0e-14 and r["lam_max_os"] > 0.0 for r in p2["scalar_os_grid"])
    assert all(r["det_min"] > 0.0 and r["tw_eig_min"] > 0.0 for r in p2["wilson_grid"])
    assert p2["wightman_err_d0_hi"] < 1.0e-14
    assert p2["wightman_err_d1_hi"] < 1.0e-14
    assert p2["right_stat_spacelike_max"] == 0.0
    assert p2["jw_4mode"]["pauli_sq_err"] < 1.0e-15
    assert p2["hom_boson_P11"] < 1.0e-15
    assert abs(p2["hom_boson_bunch"] - 1.0) < 1.0e-14
    assert abs(p2["hom_fermion_P11"] - 1.0) < 1.0e-14
    assert all(r["su2_err_from_minus_I"] < 1.0e-12 for r in p2["skyrme_grid"])

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng192a_passed"] is True
    assert p3["ng192b_passed"] is True
    assert p3["ng192a_scalar_car_breach"] > 1.0e-2
    assert p3["ng192a_dirac_ccr_breach"] > 1.0e-2
    assert p3["ng192a_ghost_norm"] == -1.0
    assert p3["ng192a_eucl_dirac_lam_min"] < 0.0
    assert abs(p3["ng192a_eucl_dirac_lam_min"] + p3["ng192a_eucl_dirac_lam_max"]) < 1.0e-13
    assert p3["ng192b_nr_bosonic_spin_half_min_eig"] >= 0.0
    assert abs(p3["ng192b_semion_double_exchange_err"] - 2.0) < 1.0e-14
    assert abs(p3["ng192b_para2_double_occ_norm_sq"] - 4.0) < 1.0e-14
    assert abs(p3["ng192b_para3_double_occ_norm_sq"] - 12.0) < 1.0e-14
    assert p3["green_trilinear_err_p2"] < 1.0e-14
    assert p3["green_trilinear_err_p3"] < 1.0e-14
    assert p3["para2_nilp_err"] < 1.0e-14
    assert p3["para3_nilp_err"] < 1.0e-14

    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L7.3.13b_EFT"
    assert p4["vpft_cu_beta2_half"] == 0.0
    assert p4["wrong_stat_cu_1s29_decades_breach"] > 42.0
    assert p4["borexino_decades_safety"] > 28.0
    assert p4["o16_o2_decades_safety"] > 10.0
    assert p4["he4_is_boson"] is True
    assert p4["he3_is_fermion"] is True
