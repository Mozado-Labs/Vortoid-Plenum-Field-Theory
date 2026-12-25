"""Targeted pytest verification suite for Frontier F-08 (L8.1.26 & L8.1.26a_NOGO,
Round 116, Core Lean 4 §98):
3+1D non-perturbative Weyl-waterfall crystallization preheating across 64^3/128^3/256^3,
11-component 128^3 symplectic Stormer-Verlet radiation & ACT DR6/PGW confrontation,
3D 48-grain Kibble-Zurek homogenization (kappa_coh^hom) + 1536^2 zero-proxy SPARC
spin-connection dressing, unseeded 256^3 IMEX-SBDF2 NS-Madelung coarsening, &
NG-IV.168a/b no-go closures executed on Google Colab Tesla T4 with SHA-256 & Google Drive
VPFT_Drive_Data provenance verification.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round116_3d_crystallization_preheating_grainwall_stiffness_and_ns_madelung_coarsening_closure import (
    verify_l8126_fast_smoke,
    verify_l8126_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

pytestmark = pytest.mark.slow

_LEAN4_SEC98_THEOREM = (
    "weyl_crystallization_vacuum_uniqueness_wiener_voigt_reuss_grainwall_bounds_and_brazovskii_shell_defect_structural_closure"
)
_L8126_ID = (
    "L8.1.26_NONPERTURBATIVE_3D_WEYL_CRYSTALLIZATION_PREHEATING_SYMPLECTIC_RADIATION_KIBBLE_ZUREK_GRAINWALL_HOMOGENIZATION_ZERO_PROXY_DRESSING_AND_NS_MADELUNG_COARSENING_CLOSURE"
)
_L8126_NOGO_ID = (
    "L8.1.26a_NOGO_UNPINNED_REVERSIBLE_SCALAR_PREHEATING_KINATION_SPOILING_AND_BARE_NODAL_TOROIDAL_CAUSTIC_DIVERGENCE"
)


def test_round116_fast_algebraic_and_lean4_smoke() -> None:
    """Pure-BU smoke check for AST quarantine, Lean 4 §98 presence, Pillars 1-3, & ProofDAG status."""
    res = verify_l8126_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []
    assert qa["pillar4_literal_hits"] == []
    assert qa["pure_bu_functions_audited"] >= 6

    lc = res["lean4_sec98"]
    assert lc["passed"] is True
    assert lc["decl_present"] is True
    assert lc["print_axioms_present"] is True
    assert lc["sec98_header_present"] is True
    assert lc["zero_sorry"] is True
    assert lc["n_print_axioms"] >= 106

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["weyl_vac_ok"] is True
    assert p1["kr_bianchi_ok"] is True
    assert p1["sv_symplectic_ok"] is True
    assert p1["wiener_diff_ok"] is True
    assert p1["keller_dykhne_ok"] is True
    assert p1["weber_scaling_ok"] is True
    assert p1["frame_ok"] is True
    assert p1["triads_bcc"] == 48
    assert p1["triads_sc"] == 0
    assert p1["triads_fcc"] == 0

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["eps_m_fine"] < 1.0e-15
    assert p2["nk0_11comp_err"] < 1.0e-13
    assert p2["ng168a_eps_m_unpinned"] > 0.25

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["kz_k_reuss"] < p3["kz_kap_hom"] < p3["kz_k_voigt"]
    assert 0.40 <= p3["alpha_weber_cpu"] <= 0.60
    assert p3["ns_xi_ratio"] > 2.8
    assert p3["ns_pinned_xi_ratio"] < 1.25

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    assert eval_map[_L8126_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L8126_NOGO_ID].effective_status == "NOGO_MILESTONE"


def test_round116_l8126_f08_full_3d_preheating_grainwall_coarsening_and_colab_provenance() -> None:
    """Full 4-pillar Frontier F-08 verification + live Core Lean 4 §98 kernel & Tier-1 audit."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l8126_full_closure(quick=False)
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert 1.60 <= p2["p_preheat"] <= 2.40
    assert p2["eps_m_fine"] < 1.0e-15
    assert p2["nk0_11comp_err"] < 1.0e-13
    assert p2["ng168a_eps_m_unpinned"] > 0.25

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["kz_k_reuss"] < p3["kz_kap_hom"] < p3["kz_k_voigt"]
    assert 1.80 <= p3["p_dress_cpu"] <= 2.30
    assert 0.40 <= p3["alpha_weber_cpu"] <= 0.60
    assert p3["ng168b_cpu_amp"] > 500.0
    assert p3["ns_mass_err"] < 1.0e-13
    assert abs(p3["ns_htotf"]) < 1.0e-12
    assert p3["ns_xi_ratio"] > 2.8
    assert p3["ns_bcc_gain"] > 0.0
    assert p3["ns_pinned_xi_ratio"] < 1.25

    p4 = res["pillar4_quarantined"]
    assert p4["passed"] is True
    assert p4["gpu_model"] == "Tesla T4"
    assert p4["fp_precision"] == "float64/complex128"
    assert p4["n_gates_true"] == 12
    assert p4["sha256_valid"] is True
    assert (
        p4["checkpoint_sha256"]
        == "2d9936bcb0cdc7e224f506efa9636d3e766cd4c80810bd1f111aa326625489eb"
    )
    assert p4["drive_provenance_valid"] is True
    assert 1.80 <= p4["p_preheat"] <= 2.30
    assert p4["eps_m_256"] < 1.0e-18
    assert p4["max_nk_t0_err"] < 1.0e-10
    assert p4["rescatter_rel_diff"] < 0.15
    assert p4["dneff_n1"] > 0.17
    assert p4["dneff_n11_wkb"] <= 0.17
    assert p4["dneff_n11_3d"] <= 0.17
    assert p4["ng168a_eps_m_unpinned"] > 0.25
    assert 1.75 <= p4["p_hom"] <= 2.25
    assert p4["k_reuss_128"] < p4["kap_coh_hom"] < p4["k_voigt_128"]
    assert p4["all_6_regimes_passed"] is True
    assert 1.85 <= p4["p_dress_phys"] <= 2.25
    assert 0.42 <= p4["alpha_weber"] <= 0.58
    assert p4["ngc2841_phys_max_r_phi_rad"] < 1.0e-10
    assert p4["ng168b_monotone_blowup"] is True
    assert 1.50 <= p4["p_nsm_xi"] <= 2.75
    assert 1.50 <= p4["p_nsm_e"] <= 2.50
    assert p4["drift_nsm_xi"] < 0.01
    assert p4["cubic_bcc_gain"] > 0.0
    assert p4["monotone_coarsening"] is True
    assert p4["xi_ratio_256"] > 3.0
    assert p4["pinned_xi_ratio"] < 1.25

    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axs = kres["axiom_map"][_LEAN4_SEC98_THEOREM]
    assert set(axs).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.compiler_returncode == 0
    assert tier.zero_sorry_verified is True
    assert tier.allowed_axioms_only is True
    assert tier.forbidden_axiom_violations == ()
    assert tier.total_axiom_targets >= 106
    assert tier.tier1_count >= 42
    assert tier.tier2_count == 64
    assert tier.tier1_count + tier.tier2_count == tier.total_axiom_targets
    assert _LEAN4_SEC98_THEOREM in set(tier.tier1_domain_structural_theorems)
