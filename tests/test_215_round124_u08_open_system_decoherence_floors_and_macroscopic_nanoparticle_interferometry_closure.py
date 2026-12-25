"""Tests for Round 124 (U-08 -> L6.2.24 & L6.2.24a_NOGO, Core Lean 4 §106):
Open-System Quantum Decoherence Floors & Macroscopic Nanoparticle Interferometry
(GKSL Talbot-Lau PDE, standalone 52-cochain T_Vor 44-band optical suppression vs. NG-IV.176a,
modular multi-center Skyrme/GNS clusters vs. N_max = 606 NG-IV.176b, & KDTLI/OTIMA/LISA/MAQRO).
"""
from __future__ import annotations

import pytest

from pft5.core_lean4_formal_proofs import (
    _run_lean4_kernel_verification,
    verify_lean4_full_corpus_tier_audit,
)
from pft5.dag_round124_u08_open_system_decoherence_floors_and_macroscopic_nanoparticle_interferometry_closure import (
    verify_l6224_fast_smoke,
    verify_l6224_full_closure,
)

pytestmark = pytest.mark.slow

_SEC106_THEOREM = (
    "open_system_gksl_lindblad_positivity_laguerre_optical_gap_suppression_"
    "and_modular_skyrme_cluster_vs_monolithic_nogo_structural_closure"
)


def test_round124_fast_algebraic_and_lean4_smoke() -> None:
    res = verify_l6224_fast_smoke()
    assert res["all_passed"] is True
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["guard0_quarantine"]["n_pure_bu_functions_audited"] >= 6

    lp = res["lean4_sec106_presence"]
    assert lp["sec106_theorem_present"] is True
    assert lp["sec106_in_print_axioms"] is True
    assert lp["sec106_header_present"] is True
    assert lp["zero_sorry"] is True
    assert lp["n_print_axioms"] >= 114

    p1 = res["pillar1_symbolic"]
    assert p1["talbot_lau_one_third_ok"] is True
    assert p1["gallis_fleming_kernel_ok"] is True
    assert p1["laguerre_seam_adiabatic_ok"] is True
    assert p1["tvor_gamma_optical_gap_ok"] is True
    assert p1["bose_rj_ratio_ok"] is True
    assert p1["lorentzian_vs_white_csl_ok"] is True
    assert p1["jacobi_and_coherent_cluster_ok"] is True

    kres = _run_lean4_kernel_verification()
    assert int(kres["returncode"]) == 0
    assert set(kres["axiom_map"][_SEC106_THEOREM]).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.compiler_returncode == 0
    assert tier.zero_sorry_verified is True
    assert tier.allowed_axioms_only is True
    assert tier.total_axiom_targets >= 114
    assert tier.tier1_count >= 50
    assert tier.tier2_count == 64
    assert _SEC106_THEOREM in tier.tier1_domain_structural_theorems


def test_round124_l6224_u08_full_open_system_decoherence_and_maqro_teq_closure() -> None:
    res = verify_l6224_full_closure(quick=False)
    assert res["all_passed"] is True
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["pillar1_symbolic"]["all_symbolic_passed"] is True

    p2 = res["pillar2_pure_bu_gksl_tvor"]
    assert p2["pillar2_passed"] is True
    assert 1.95 < p2["p_tl"] < 2.05
    assert p2["fine_err"] < 1.5e-4
    assert p2["rich_err"] < 1.0e-5
    assert abs(p2["tr_fin"] - 1.0) < 1.0e-12
    assert p2["herm_err"] < 1.0e-13
    assert p2["min_eig_fin"] >= -1.0e-12
    assert 0.0 < p2["purity_fin"] < 0.99
    assert p2["tvor_nilp1"] < 1.0e-14
    assert p2["tvor_nilp2"] < 1.0e-14
    assert p2["gamma_opt_gap_err"] < 1.0e-14
    assert 0.68 < p2["min_opt_gap_bz"] < 0.78
    assert p2["bz_ln_drift_002"] < 0.03
    assert p2["qm_over_rj_002"] < 1.0e-14
    assert p2["qm_over_rj_001"] < 1.0e-28

    p3 = res["pillar3_pure_bu_modular_cluster"]
    assert p3["pillar3_passed"] is True
    for a_sz in (16, 64, 256, 1024):
        st = p3["cluster_stats"][a_sz]
        assert st["lam_cm"] < 1.0e-13
        assert st["lam_int_min"] > 0.99
        assert st["comm_norm"] < 1.0e-13
        assert st["debye_waller"] > 0.999
        assert st["coh_ratio_a2"] > 0.9999
        assert st["incoh_ratio"] < 1.0e-4
    assert p3["welch_mu_1024_vs_606"] > 0.025
    assert p3["mono_rank_deficit_1024"] == 418
    assert p3["gns_dim_12"] == 4096
    assert 3.95 < p3["p_simp_lorentz"] < 4.05
    assert p3["simp_fine_err"] < 1.0e-8
    assert p3["heat_col_over_white"] < 3.0e-6

    p4 = res["pillar4_quarantined_empirical"]
    assert p4["pillar4_passed"] is True
    assert p4["lam_vpft_total_ub"] < 1.0e-50
    assert p4["log10_bose_44band"] < -1.0e25
    assert p4["kdtli_over_606"] > 40.0
    assert abs(1.0 - p4["kdtli_vis_ratio_vpft"]) < 1.0e-40
    assert abs(1.0 - p4["otima_vis_ratio_vpft"]) < 1.0e-40
    assert p4["lisa_margin_orders"] > 35.0
    assert p4["lorentz_xray_suppression"] < 1.0e-14
    assert p4["adler_lisa_excl_factor"] > 1.0e6
    assert p4["maqro_results"]["1e8"]["v_env"] > 0.90
    assert p4["maqro_results"]["1e10"]["v_env"] > 0.40
    for key in ("1e8", "1e9", "1e10"):
        assert abs(1.0 - p4["maqro_results"][key]["v_vpft_over_env"]) < 1.0e-40
    assert p4["maqro_results"]["1e8"]["v_adler_over_env"] < 1.0e-100
    assert p4["maqro_results"]["1e10"]["v_grw_over_env"] < 1.0e-100
    assert p4["v_dp_au_over_env"] < 0.70
