"""Targeted pytest verification suite for Frontier F-11 (L8.1.27 & L8.1.27a_NOGO,
Round 119, Core Lean 4 §101):
Forward 3D Kepler-EFE projected-orbit + hierarchical hidden-triple photocentre Bayesian MCMC
on 8,611 selected / 14,677 anchor Gaia DR3 wide binaries from verified Zenodo catalogs
(PS23 record 7629240 & Chae record 8065875), NG-IV.171a/b no-go closures, QUMOND 9.20 sigma
exclusion, & Gaia DR4 66-month unscreened-EFE forecast executed on Google Colab Tesla T4
with SHA-256 & Google Drive VPFT_Drive_Data provenance verification.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round119_f11_gaia_wide_binary_mcmc_and_colab_provenance import (
    verify_l8127_fast_smoke,
    verify_l8127_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

pytestmark = pytest.mark.slow

_LEAN4_SEC101_THEOREM = (
    "gaia_wide_binary_double_helmholtz_cubic_screening_photocentre_triple_bias_"
    "and_poisson_mixture_identifiability_structural_closure"
)
_L8127_ID = (
    "L8.1.27_FORWARD_3D_PROJECTED_GAIA_DR3_WIDE_BINARY_HIERARCHICAL_TRIPLE_BAYESIAN_MCMC_"
    "DOUBLE_HELMHOLTZ_SCREENING_AND_DR4_FORECAST_CLOSURE"
)
_L8127_NOGO_ID = (
    "L8.1.27a_NOGO_UNPROJECTED_CIRCULAR_WIDE_BINARY_VELOCITY_ESTIMATOR_"
    "AND_ZERO_TRIPLE_PHOTOCENTRE_SPURIOUS_BOOST_NOGO"
)


def test_round119_fast_algebraic_and_lean4_smoke() -> None:
    """Pure-BU smoke check for AST quarantine, Lean 4 §101 presence, Pillars 1-3, & ProofDAG status."""
    res = verify_l8127_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []
    assert qa["pillar4_literal_hits"] == []
    assert qa["pure_bu_functions_audited"] >= 8

    lc = res["lean4_sec101"]
    assert lc["passed"] is True
    assert lc["sec101_header_present"] is True
    assert lc["decl_present"] is True
    assert lc["print_axioms_present"] is True
    assert lc["zero_sorry"] is True
    assert lc["n_print_axioms"] >= 109

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["virial_r_ok"] is True
    assert p1["virial_v2_ok"] is True
    assert p1["iso_proj_ok"] is True
    assert p1["l_vpft_ok"] is True
    assert p1["vpft_quad_efe_ok"] is True
    assert p1["simple_lin_efe_ok"] is True
    assert p1["f2h_cubic_ok"] is True
    assert p1["twin_zero_ok"] is True
    assert p1["logit_jac_ok"] is True
    assert p1["rice_rayleigh_norm_ok"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["halley_max_res"] < 1.0e-13
    assert p2["l1_fine_mid"] < p2["l1_mid_coarse"]
    assert p2["gl64_err"] < 1.0e-13
    assert p2["simple_to_vpft_dv_ratio"] > 4.0
    assert p2["circ_bias_pct"] > 75.0
    assert p2["f2h_subkau_foil"] > 0.99

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["delta_twin"] == 0.0
    assert p3["rice_norm_err"] < 1.0e-9
    assert p3["ng171b_naive_alpha_hat"] > 0.30
    assert p3["ng171b_naive_z_spurious"] > 8.0
    assert p3["inj0_z_bias"] < 2.5
    assert p3["inj1_z_bias_from_1"] < 2.5
    assert p3["inj1_z_lrt"] > 8.0

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    assert eval_map[_L8127_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L8127_NOGO_ID].effective_status == "NOGO_MILESTONE"


def test_round119_l8127_f11_full_gaia_wide_binary_mcmc_and_colab_provenance() -> None:
    """Full 4-pillar Frontier F-11 verification + live Core Lean 4 §101 kernel & Tier-1 audit."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l8127_full_closure(quick=False)
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["l1_fine_mid"] < p2["l1_mid_coarse"]
    assert p2["gl64_err"] < 1.0e-13

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["inj0_r_hat_max"] < 1.08
    assert p3["inj1_r_hat_max"] < 1.08

    p4 = res["pillar4_quarantined"]
    assert p4["passed"] is True
    assert p4["gpu_model"] == "Tesla T4"
    assert p4["fp_precision"] == "float64"
    assert p4["n_gates_true"] == 12
    assert p4["sha256_valid"] is True
    assert (
        p4["checkpoint_sha256"]
        == "b6cdcbc90e4f777d324576a35bb17bd1ad62846a31746295dcf4e98c0825e80b"
    )
    assert p4["drive_provenance_valid"] is True
    assert p4["zenodo_provenance_valid"] is True
    assert p4["n_wbt_selected"] == 8611
    assert p4["n_ps23_anchor"] == 14677
    assert p4["wbt_r_hat_max"] < 1.03
    assert p4["wbt_ess_min"] >= 2000.0
    assert p4["z_banik_agreement"] < 2.5
    assert p4["z_exclude_qumond"] > 6.0
    assert p4["z_vpft2h_pull"] < 2.5
    assert p4["dr4_snr_unscr_efe"] > 3.0
    assert p4["dr3_over_dr4_sigma_ratio"] > 1.8

    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axs = kres["axiom_map"][_LEAN4_SEC101_THEOREM]
    assert set(axs).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.compiler_returncode == 0
    assert tier.zero_sorry_verified is True
    assert tier.allowed_axioms_only is True
    assert tier.forbidden_axiom_violations == ()
    assert tier.total_axiom_targets >= 109
    assert tier.tier1_count >= 45
    assert tier.tier2_count == 64
    assert tier.tier1_count + tier.tier2_count == tier.total_axiom_targets
    assert _LEAN4_SEC101_THEOREM in set(tier.tier1_domain_structural_theorems)
