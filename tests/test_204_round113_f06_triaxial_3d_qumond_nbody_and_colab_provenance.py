"""Targeted pytest verification suite for Frontier F-06 (L8.1.25 & L8.1.25a_NOGO,
Round 113, Core Lean 4 §95):
Full 3D triaxial cosmological QUMOND PM N-body, ab initio 256^3 cosmic-web EFE KiDS-1000
weak lensing, 131,072-particle triaxial Hills evaporation vs NG-IV.165a/b no-go foils, and
dynamic Coma DF44 infall/splashback seam-hysteresis executed on Google Colab NVIDIA L4 with
cryptographic SHA-256 & Google Drive VPFT_Drive_Data provenance verification.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round113_triaxial_3d_qumond_nbody_hills_efe_and_df44_hysteresis_closure import (
    verify_l8125_fast_smoke,
    verify_l8125_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

pytestmark = pytest.mark.slow

_LEAN4_SEC95_THEOREM = (
    "triaxial_3d_cic_mass_conservation_ws_dipole_neutrality_and_hills_avalanche_structural_closure"
)
_L8125_ID = (
    "L8.1.25_TRIAXIAL_3D_COSMOLOGICAL_QUMOND_NBODY_COSMIC_WEB_EFE_HILLS_EVAPORATION_AND_DF44_HYSTERESIS_CLOSURE"
)
_L8125_NOGO_ID = (
    "L8.1.25a_NOGO_UNTRUNCATED_TOTAL_MATTER_3D_QUMOND_OVERCLUSTERING_AND_FROZEN_WELL_HILLS_OVERRETENTION_NOGO"
)


def test_round113_fast_algebraic_and_lean4_smoke() -> None:
    """Pure-BU smoke check for AST quarantine, Lean 4 §95 presence, Pillars 1-3, & ProofDAG status."""
    res = verify_l8125_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []
    assert qa["pillar4_literal_hits"] == []
    assert qa["pure_bu_functions_audited"] >= 6

    lc = res["lean4_sec95"]
    assert lc["passed"] is True
    assert lc["decl_present"] is True
    assert lc["print_axioms_present"] is True
    assert lc["sec95_header_present"] is True
    assert lc["zero_sorry"] is True
    assert lc["n_print_axioms"] >= 103

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["cic_sum_ok"] is True
    assert p1["cic_com_ok"] is True
    assert p1["ws_zero_ok"] is True
    assert p1["ws_k2_series_ok"] is True
    assert p1["hills_avalanche_ok"] is True
    assert p1["qumond_jac_ok"] is True
    assert p1["iso_avg_ok"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert 1.7 <= p2["p_conv_3d"] <= 2.4
    assert p2["nogo_boost_ratio"] > 2.5

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert 1.70 <= p3["p_verlet"] <= 2.35
    assert p3["ret_frozen_ng165b"] > 2.0 * p3["ret_live"]
    assert 3.85 <= p3["p_rk4"] <= 4.18
    assert p3["hysteresis_gap"] > 0.10

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    assert eval_map[_L8125_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L8125_NOGO_ID].effective_status == "NOGO_MILESTONE"


def test_round113_l8125_f06_full_triaxial_qumond_nbody_and_colab_provenance() -> None:
    """Full 4-pillar Frontier F-06 verification + live Core Lean 4 §95 kernel & Tier-1 audit."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l8125_full_closure(quick=False)
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert 1.7 <= p2["p_conv_3d"] <= 2.4
    assert p2["fine_rel_drift"] < 1.0e-2
    assert p2["nogo_boost_ratio"] > 2.5

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert 1.70 <= p3["p_verlet"] <= 2.35
    assert p3["verlet_drift"] < 1.0e-2
    assert 3.85 <= p3["p_rk4"] <= 4.18
    assert p3["rk4_drift"] < 1.0e-6

    p4 = res["pillar4_quarantined"]
    assert p4["passed"] is True
    assert p4["gpu_model"] == "NVIDIA L4"
    assert p4["n_gates_true"] == 12
    assert p4["sha256_valid"] is True
    assert (
        p4["checkpoint_sha256"]
        == "f849b597b150bbc06f7a3f65c5271e2699535fa49ac053f2c21ed870b5aae190"
    )
    assert p4["drive_provenance_valid"] is True
    assert 0.735 <= p4["s8_vpft_star"] <= 0.832
    assert 0.735 <= p4["s8_vpft_stitched_star"] <= 0.832
    assert 0.759 <= p4["s8_vpft_linear_rsd_star"] <= 0.832
    assert p4["s8_nogo_total_matter_star"] > 1.0
    assert p4["fsigma8_chi2_dof"] < 1.8
    assert p4["clust_over_iso_median_ratio"] > 1.50
    assert p4["clust_p90_over_iso_p50_ratio"] > 2.20
    assert p4["kids_ltg_1000_chi2_dof"] < 1.0
    assert 1.7 <= p4["p_order_verlet"] <= 2.4
    assert p4["ddo154_ret_r200"] < p4["mw_ret_r200"] < p4["a1795_ret_r200"]
    assert p4["ng165b_frozen_ret_r200"] > 0.25
    assert 3.8 <= p4["df44_p_rk4"] <= 4.2
    assert p4["df44_hysteresis_kms"] > 0.5
    assert p4["df44_1p1_r200_kms"] < 16.5
    assert p4["df44_core_min_kms"] < 11.2

    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axs = kres["axiom_map"][_LEAN4_SEC95_THEOREM]
    assert set(axs).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.compiler_returncode == 0
    assert tier.zero_sorry_verified is True
    assert tier.allowed_axioms_only is True
    assert tier.forbidden_axiom_violations == ()
    assert tier.total_axiom_targets >= 103
    assert tier.tier1_count >= 39
    assert tier.tier2_count == 64
    assert tier.tier1_count + tier.tier2_count == tier.total_axiom_targets
