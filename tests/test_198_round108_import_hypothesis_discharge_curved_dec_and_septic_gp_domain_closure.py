"""Targeted pytest verification suite for L4.3.20, L4.3.20a_NOGO, & L4.4.18
(Round 108, Step 1 / All-9 IMPORT_VALID_BU Hypothesis Discharge, Core Lean 4 §90):
Curved-Coframe DEC Hodge Positivity Radius (NG-IV.160a), Septic-to-Cubic GP Domain
Regularization (NG-IV.160b), Native Derrick D-Term, SU(3) Weyl-Torus Cluster Disk,
2-Angle Weitzenbock Uniqueness, Stueckelberg SO+(1,3) TEGR Covariance, & 2D_4^* O(4) Isotropy.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round108_import_hypothesis_discharge_curved_dec_and_septic_gp_domain_closure import (
    verify_l4320_fast_smoke,
    verify_l4320_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

pytestmark = pytest.mark.slow

_LEAN4_SEC90_THEOREM = (
    "import_contract_hypothesis_discharge_curved_dec_positivity_and_stueckelberg_tegr_closure"
)
_L4320_ID = (
    "L4.3.20_IMPORT_CONTRACT_HYPOTHESIS_DISCHARGE_CURVED_DEC_POS_RADIUS_SEPTIC_GP_REGULARIZATION_AND_STUECKELBERG_TEGR_CLOSURE"
)
_L4320_NOGO_ID = (
    "L4.3.20a_NOGO_CIRCUMCENTRIC_DEC_SHEAR_POSITIVITY_BREAKDOWN_AND_LOCAL_SEPTIC_NLS_H1_SUPERCRITICALITY"
)
_L4418_ID = (
    "L4.4.18_SAKHAROV_2D4STAR_FOURTH_MOMENT_ISOTROPY_AND_UV_HEAT_KERNEL_HYPOTHESIS_DISCHARGE"
)


def test_round108_fast_algebraic_and_lean4_smoke() -> None:
    """Pure-BU smoke check for AST quarantine, Lean 4 §90 presence, P1/P4, and ProofDAG status."""
    res = verify_l4320_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["forbidden_import_hits"] == []

    lc = res["lean4_sec90"]
    assert lc["passed"] is True
    assert lc["zero_sorry"] is True
    assert lc["n_print_axioms"] >= 92

    assert res["pillar1"]["passed"] is True
    assert res["pillar4"]["passed"] is True

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    assert eval_map[_L4320_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L4320_NOGO_ID].effective_status == "NOGO_MILESTONE"
    assert eval_map[_L4418_ID].effective_status == "CERTIFIED_BU"


def test_round108_all9_import_hypothesis_discharge_curved_dec_and_septic_gp_closure() -> None:
    """Full 4-pillar discharge verification, live Lean 4 §90 axiom audit, and all-9 IMPORT_VALID_BU check."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l4320_full_closure(quick=False)
    assert res["all_passed"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["sym_r_tomographic_defect_ok"] is True
    assert p1["sym_h_tomographic_defect_ok"] is True
    assert p1["sym_c_tomographic_exact"] is True
    assert p1["sym_su_reversibility_margin_ok"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["tvor_counts"] == (2, 14, 24, 12)
    assert p2["chi_tvor"] == 0
    assert p2["d1d0_err"] < 1e-13
    assert p2["d2d1_err"] < 1e-13
    assert p2["b1_k_nonzero"] == 0
    assert p2["ng160a_shear_breakdown_ok"] is True
    assert p2["min_star1_h020"] > 0.1
    assert p2["min_star2_h020"] > 0.1
    assert p2["min_star1_h060"] < 0.0
    assert p2["hodge_orth_err"] < 1e-13
    assert p2["kd_hodge_err"] < 1e-13
    assert abs(p2["mckean_singer_supertrace"]) < 1e-12

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["sym_virial_ok"] is True
    assert p3["laue_pressure_balance_rel_err"] < 1e-8
    assert p3["derrick_d_moment"] < -0.5
    assert p3["derrick_p_order"] >= 3.80
    assert p3["ng160b_sym_ok"] is True
    assert p3["sym_cubic_gp_ok"] is True
    assert p3["local_septic_ratio_sig005"] > 1.0e5
    assert p3["smeared_septic_ratio_sig005"] < 1.0e-7
    assert p3["su3_haar_norm_err"] < 1e-12
    assert p3["os_kp_lhs_beta_0085"] < 0.75

    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["weitz_div_identity_ok"] is True
    assert p4["el_vanishes_on_1_2_m4"] is True
    assert p4["unique_1_2_m4_ray_ok"] is True
    assert p4["stueckelberg_pointwise_so13_covariant"] is True
    assert p4["n_2d4star_vectors"] == 24
    assert p4["m2_2d4star_isotropic"] is True
    assert p4["max_2d4star_4th_moment_anisotropy"] == 0
    assert p4["max_z4_4th_moment_anisotropy"] == 48

    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axs = kres["axiom_map"][_LEAN4_SEC90_THEOREM]
    assert set(axs).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.allowed_axioms_only is True
    assert tier.tier1_count >= 28

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    bu_imports = [nid for nid, ev in eval_map.items() if ev.effective_status == "IMPORT_VALID_BU"]
    assert len(bu_imports) == 9
    for imp_id in bu_imports:
        node = dag.nodes[imp_id]
        ncc = (node.get("interface_contract") or {}).get("non_contamination_checks") or []
        lref = (node.get("verification") or {}).get("lean_ref")
        assert len(ncc) >= 1, f"{imp_id} missing non_contamination_checks"
        assert lref and not str(lref).startswith("planned:"), f"{imp_id} missing verified lean_ref"
