"""Tests for Round 120 (Frontier F-12 -> L7.3.19 & L7.3.19a_NOGO, Core Lean 4 §102):
Medium-Volume Cross-Sector GPU Box Upgrades (128^3 Wave-Zone BSSN/Z4c Merger, V=256
Simplicial QG d_s->4 Flow, 5D Shamir-SMG & 4D 8^4 GPR Mass Gap, 32^4 2-Loop TM-QED
C_2^{VP,lat}, & 20^4 Quenched TMR) + Colab NVIDIA L4 Provenance.
"""
from __future__ import annotations

import pytest

from pft5.core_lean4_formal_proofs import (
    _run_lean4_kernel_verification,
    verify_lean4_full_corpus_tier_audit,
)
from pft5.dag_round120_f12_cross_sector_box_upgrades_and_colab_provenance import (
    verify_l7319_fast_smoke,
    verify_l7319_full_closure,
)

pytestmark = pytest.mark.slow

_SEC102_THEOREM = (
    "cross_sector_bssn_z4c_sextic_damping_simplicial_spectral_flow_"
    "chiral_smg_pms_and_twoloop_tm_qed_ward_structural_closure"
)


def test_round120_fast_algebraic_and_lean4_smoke() -> None:
    res = verify_l7319_fast_smoke()
    assert res["all_passed"] is True
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["guard0_quarantine"]["n_pure_bu_functions_audited"] >= 6

    lp = res["lean4_sec102_presence"]
    assert lp["sec102_theorem_present"] is True
    assert lp["sec102_in_print_axioms"] is True
    assert lp["zero_sorry"] is True
    assert lp["n_print_axioms"] >= 110

    p1 = res["pillar1_symbolic"]
    assert p1["z4c_damping_negative"] is True
    assert p1["sextic_eos_exact"] is True
    assert p1["ds_4d_identity_zero"] is True
    assert p1["so4_cayley_exact"] is True
    assert p1["spin10_exact"] is True
    assert p1["tm_gamma5_hermitian"] is True
    assert p1["tm_ward_identity_exact"] is True

    kres = _run_lean4_kernel_verification()
    assert int(kres["returncode"]) == 0
    assert set(kres["axiom_map"][_SEC102_THEOREM]).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.compiler_returncode == 0
    assert tier.zero_sorry_verified is True
    assert tier.allowed_axioms_only is True
    assert tier.total_axiom_targets >= 110
    assert tier.tier1_count >= 46
    assert tier.tier2_count == 64
    assert _SEC102_THEOREM in tier.tier1_domain_structural_theorems


def test_round120_l7319_f12_full_cross_sector_box_upgrades_and_colab_provenance() -> None:
    res = verify_l7319_full_closure()
    assert res["all_passed"] is True
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["pillar1_symbolic"]["all_symbolic_passed"] is True

    p2 = res["pillar2_pure_bu_bssn_simplicial"]
    assert p2["pillar2_passed"] is True
    assert 3.70 < p2["p_ricci_4th"] < 4.30
    assert p2["d23"] < p2["d12"]
    assert p2["headon_max_hx"] < 1.0e-9
    assert p2["z4c_H_end"] < p2["bssn_H_end"]
    assert p2["w_core_sextic"] > p2["w_core_quartic"]
    assert p2["wave_shift_sextic"] > 1.0e-4
    assert p2["diffeo_4v_err"] < 1.0e-12
    assert p2["so4_6s_err"] < 1.0e-12
    assert p2["local_delta_s_err"] < 1.0e-11
    assert p2["ghp_explosion_ratio"] > 15.0

    p3 = res["pillar3_pure_bu_chiral_smg_qed"]
    assert p3["pillar3_passed"] is True
    assert p3["cos_pf_ls3"] > 0.99
    assert p3["cos_pf_ls7"] > 0.99
    assert p3["grl_leakage_suppression"] > 4.0
    assert p3["m_gpr_strong_l3"] > 1.50
    assert p3["m_gpr_weak_l3"] < 0.55 * p3["m_gpr_strong_l3"]
    assert p3["max_rain_ward"] < 1.0e-11
    assert p3["max_vp_ward"] < 1.0e-12
    assert p3["c2_vp_rel_err"] < 0.08
    assert p3["wilson_vs_tm_ratio"] > 4.0
    assert p3["tmr_dimless_6"] > 0.0

    p4 = res["pillar4_gpu_provenance"]
    assert p4["pillar4_passed"] is True
    assert "L4" in p4["gpu_model"]
    assert p4["peak_vram_gb"] > 1.0
    assert p4["p_ricci_4th"] > 3.90
    assert p4["p_merger"] > 3.50
    assert 3.70 <= p4["ds_ir_finest"] <= 4.30
    assert p4["bare_ghp_explosion"] > 50.0
    assert p4["grl_leakage_suppression"] > 30.0
    assert p4["m_gpr_8_pow_4"] > 3.50
    assert p4["max_rain_ward"] < 1.0e-12
    assert p4["max_vp_ward"] < 1.0e-15
    assert p4["c2_vp_extrap_rel_err"] < 0.01
    assert p4["wilson_vs_tm_oa_ratio"] > 10.0
    assert p4["tmr_drift_finest"] < 0.02
    assert len(p4["open_math_guardrail"]) == 5
