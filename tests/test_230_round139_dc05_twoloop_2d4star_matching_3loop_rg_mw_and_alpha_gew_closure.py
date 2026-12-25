"""VPFT Round 139 (`DC-05` / `L5.2.33` & `L5.2.33a_NOGO`, Core Lean 4 §121) test suite.

Covers strict C-01 dual-track quarantine (pure-BU Pillars 1-3, quarantined Pillar 4),
7 zero-residual SymPy proofs (3L SM/PGJ betas, Weinberg-Hall thresholds, 2L TI expansion,
exact 2L gauge Riccati shift invariance, Sirlin M_W/M_Z quadratic root & oblique S/T sign,
Sakharov/Goldstone pitch Jacobian, forward alpha_{G,EW} Jacobian), 3-grid RK4 convergence,
4D 2D_4^* FFT sunset cross-check, NG-IV.191a/b no-go proofs, archived Google Colab NVIDIA L4
manifest provenance (`dc05_2loop_2d4star_momentum_and_matching`), ab initio Sirlin/ACFW M_W,
and Core Lean 4 §121 presence.
"""
from __future__ import annotations

import pytest

from pft5.dag_round139_dc05_twoloop_2d4star_matching_3loop_rg_mw_and_alpha_gew_closure import (
    verify_dc05_fast_smoke,
    verify_dc05_full,
)

pytestmark = pytest.mark.slow


def test_round139_dc05_fast_smoke_guard0_lean4_and_pillar1() -> None:
    res = verify_dc05_fast_smoke()
    assert res["all_passed"] is True
    assert res["guard0"]["quarantine_passed"] is True
    assert res["guard0"]["pure_bu_functions_audited"] >= 12
    assert res["guard0"]["forbidden_import_hits"] == []
    assert res["guard0"]["imp_leak_hits"] == []
    assert res["guard0"]["literal_leak_hits"] == []
    assert res["guard0"]["pillar4_literal_hits"] == []
    assert res["guard0"]["retired_hits"] == []
    assert res["guard0"]["init_lazy_ok"] is True

    lean = res["lean4_sec121"]
    assert lean["passed"] is True
    assert lean["decl_present"] is True
    assert lean["print_axioms_present"] is True
    assert lean["sec121_header_present"] is True
    assert lean["zero_sorry"] is True
    assert lean["n_print_axioms"] >= 129

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert all(p1["res_flags"])


def test_round139_dc05_full_verification_all_pillars_and_colab_l4_manifest() -> None:
    res = verify_dc05_full()
    assert res["all_passed"] is True
    assert res["pillar2"]["passed"] is True
    assert 3.8 < res["pillar2"]["p_rk4_rg"] < 4.2
    assert 3.8 < res["pillar2"]["p_rk4_ric"] < 4.2
    assert 1.8 <= res["pillar2"]["p_deriv_cpu_8_12_16"] <= 2.3
    assert res["pillar2"]["tc_2l_shift_err"] < 1.0e-9
    assert res["pillar2"]["cpu_n4_sun_err"] < 1.0e-13
    assert res["pillar2"]["cpu_n4_deriv_err"] < 1.0e-13

    assert res["pillar3"]["passed"] is True
    assert res["pillar3"]["ng191a_trunc_drift_3l_wh_vs_2l"] > 0.02
    assert res["pillar3"]["ng191a_wil_vs_sym_shift_a"] > 1.0
    assert res["pillar3"]["ng191b_hom_band_aem_inv"] > 1.8

    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["manifest_ok"] is True
    assert p4["gpu_model"] == "NVIDIA L4"
    assert (
        p4["checkpoint_sha256"]
        == "929f6f96c86d4de250b47f80466006b39212e822f27c9cabcc160389855261bd"
    )
    assert p4["branch_3l_wh_1lf"]["all3_enclosed"] is True
    assert p4["branch_3l_wh_2lti"]["all3_enclosed"] is True
    assert abs(p4["branch_3l_wh_1lf"]["mw_pull_sigma"]) < 2.0
    assert abs(p4["branch_3l_wh_2lti"]["mw_pull_sigma"]) < 2.0
    assert abs(p4["branch_3l_wh_1lf"]["mw_no_dt_ferm_pull_sigma"]) > 3.0
