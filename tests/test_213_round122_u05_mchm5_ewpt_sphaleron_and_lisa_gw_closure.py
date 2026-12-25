"""Tests for Round 122 (U-05 -> L5.2.29 & L5.2.29a_NOGO, Core Lean 4 §104):
Composite MCHM5 Daisy-Resummed Smooth Crossover, B - L = 0 EWBG Washout vs. Pati-Salam
Delta_R Co-Genesis Preservation (NG-IV.174a), 3D O(3) Bounce BVP, & TeV Composite Confining
LISA / DECIGO Stochastic Gravitational Waves vs. Overcooled Trapping (NG-IV.174b).
"""
from __future__ import annotations

import pytest

from pft5.core_lean4_formal_proofs import (
    _run_lean4_kernel_verification,
    verify_lean4_full_corpus_tier_audit,
)
from pft5.dag_round122_u05_mchm5_ewpt_sphaleron_and_lisa_gw_closure import (
    verify_l5229_fast_smoke,
    verify_l5229_full_closure,
)

pytestmark = pytest.mark.slow

_SEC104_THEOREM = (
    "composite_mchm5_daisy_crossover_sphaleron_bminusl_invariance_"
    "o3_bounce_virial_and_bag_trapping_structural_closure"
)


def test_round122_fast_algebraic_and_lean4_smoke() -> None:
    res = verify_l5229_fast_smoke()
    assert res["all_passed"] is True
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["guard0_quarantine"]["n_pure_bu_functions_audited"] >= 5

    lp = res["lean4_sec104_presence"]
    assert lp["sec104_theorem_present"] is True
    assert lp["sec104_in_print_axioms"] is True
    assert lp["sec104_header_present"] is True
    assert lp["zero_sorry"] is True
    assert lp["n_print_axioms"] >= 112

    p1 = res["pillar1_symbolic"]
    assert p1["mchm5_stat_ok"] is True
    assert p1["mchm5_mh2_ok"] is True
    assert p1["mchm5_h4_pos_ok"] is True
    assert p1["mchm5_kappa_lam3_ok"] is True
    assert p1["dim6_kappa_lam3_nogo_ok"] is True
    assert p1["daisy_2_over_3_ok"] is True
    assert p1["o3_derrick_virial_ok"] is True
    assert p1["thin_wall_32pi_81_ok"] is True
    assert p1["bag_trace_anomaly_ok"] is True
    assert p1["entropy_dilution_ratio_invariance_ok"] is True

    kres = _run_lean4_kernel_verification()
    assert int(kres["returncode"]) == 0
    assert set(kres["axiom_map"][_SEC104_THEOREM]).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.compiler_returncode == 0
    assert tier.zero_sorry_verified is True
    assert tier.allowed_axioms_only is True
    assert tier.total_axiom_targets >= 112
    assert tier.tier1_count >= 48
    assert tier.tier2_count == 64
    assert _SEC104_THEOREM in tier.tier1_domain_structural_theorems


def test_round122_l5229_u05_full_mchm5_ewpt_sphaleron_and_lisa_decigo_gw_closure() -> None:
    res = verify_l5229_full_closure()
    assert res["all_passed"] is True
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["pillar1_symbolic"]["all_symbolic_passed"] is True

    p2 = res["pillar2_pure_bu_thermal_bounce"]
    assert p2["pillar2_passed"] is True
    assert p2["jb_zero_err"] < 1.0e-8
    assert p2["jf_zero_err"] < 1.0e-10
    assert p2["p_jb"] >= 3.85
    assert p2["p_jf"] >= 3.85
    assert p2["jb_ref_err"] < 1.0e-10
    assert p2["jf_ref_err"] < 1.0e-10
    assert p2["jb_heavy_400"] < 1.0e-6
    assert p2["jf_heavy_400"] < 1.0e-6
    assert 3.75 <= p2["p_bounce_k1"] <= 4.25
    assert p2["max_virial_err"] < 1.0e-6
    assert p2["monotone_kap"] is True

    p3 = res["pillar3_pure_bu_daisy_cogenesis"]
    assert p3["pillar3_passed"] is True
    assert p3["vc_tc_daisy_5p1_bu"] < 0.15
    assert p3["vc_tc_daisy_5p5_bu"] < 0.15
    assert 1.45 <= p3["r_nodaisy_over_daisy"] <= 1.55
    assert 3.85 <= p3["p_irk4"] <= 4.35
    assert p3["b_ewbg_final_bu"] < 1.0e-11
    assert (12.0 / 37.0) < p3["b_cogenesis_final_bu"] < (28.0 / 79.0)

    p4 = res["pillar4_quarantined_empirical"]
    assert p4["pillar4_passed"] is True
    assert p4["vc_over_tc_daisy"] < 0.15
    assert 0.95 <= p4["kappa_lam3_vpft"] <= 0.98
    assert p4["boltzmann_t1_suppression"] < 1.0e-6
    assert 118.0 <= p4["t_sph_freezeout_gev"] <= 128.0
    assert 0.95 <= p4["v_over_t_sph"] <= 1.20
    assert p4["ewbg_total_washout"] < 1.0e-40
    assert p4["chi2_fo_nogo"] > 35.0
    assert p4["kappa_v_fo_nogo"] < 0.894
    assert p4["snr_decigo_a1"] > 100.0
    assert p4["snr_lisa_a1"] < 1.0
    assert 200.0 <= p4["f_pk_a1_mhz"] <= 500.0
    assert p4["snr_lisa_a2"] > 20.0
    assert p4["snr_lisa_a2_super"] > 500.0
    assert p4["snr_decigo_a2"] > 1.0e4
    assert 15.0 <= p4["f_pk_a2_mhz"] <= 60.0
    assert p4["dneff_gw_a2"] < 1.0e-4
    assert p4["trapped_nogo_no_nucleation"] is True
    assert p4["trapped_min_s3_over_t"] > 155.0
