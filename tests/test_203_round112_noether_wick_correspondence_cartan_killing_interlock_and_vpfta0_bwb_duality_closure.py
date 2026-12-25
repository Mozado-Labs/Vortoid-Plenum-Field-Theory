"""Targeted pytest verification suite for L0.0.7 & L0.0.7a_NOGO (Round 112, Architecture):
VPFT-0 Five-Way Physical Viability Interlock, Noether-Wick Dynamical
Correspondence & Bipartite Chiral (P4) Derivation (NG-IV.164a), Cartan-Killing
Weyl-Orbit Capacity Classification & Local Tomography (P3b) Derivation (NG-IV.164b),
& Two-Way VPFT-A0 <-> VPFT-0 Borel-Weil-Bott / Berezin-Toeplitz Duality
(Core Lean 4 §94 Tier-1).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round112_noether_wick_correspondence_cartan_killing_interlock_and_vpfta0_bwb_duality_closure import (
    verify_l007_fast_smoke,
    verify_l007_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

_LEAN4_SEC94_THEOREM = (
    "noether_wick_cartan_killing_capacity_bipartite_chiral_p4_"
    "and_vpfta0_bwb_duality_structural_closure"
)
_L007_NODE_ID = (
    "L0.0.7_VPFT0_FIVE_WAY_PHYSICAL_INTERLOCK_NOETHER_WICK_CARTAN_DERIVATION_"
    "OF_P3B_P4_AND_VPFTA0_BWB_DUALITY_CLOSURE"
)
_L007_NOGO_NODE_ID = (
    "L0.0.7a_NOGO_NON_COMPLEX_NOETHER_WICK_GENERATOR_MISMATCH_"
    "AND_HIGHER_RANK_WEYL_CAPACITY_CEILING"
)


def test_round112_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) Guard 0 pure-BU quarantine, Lean 4 §94 check, 3-pillar smoke, & DAG lock."""
    res = verify_l007_fast_smoke()
    assert res["all_passed"] is True
    assert res["nogo_ids_closed"] == ("NG-IV.164a", "NG-IV.164b")

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["pure_bu_function_count"] == 22
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []

    lc = res["lean_sec94"]
    assert lc["present"] is True
    assert lc["has_sec94"] is True
    assert lc["has_decl"] is True
    assert lc["has_print"] is True
    assert lc["has_sorry"] is False
    assert lc["n_print_axioms"] >= 102

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["p1a_five_way_interlock"]["offdiag_true_count"] == 20
    assert p1["p1a_five_way_interlock"]["interlock_5cycle_ok"] is True
    assert p1["p1a_five_way_interlock"]["simplex4_dim_aut0"] == 0
    assert p1["p1b_noether_wick"]["bloch_roots"] == [3]
    assert 3.85 <= p1["p1b_noether_wick"]["p_rk4"] <= 4.15
    assert p1["p1c_bipartite_p4_and_core_3x3"]["stabilizer_dims"] == {1: 1, 2: 7, 3: 17}
    assert p1["p1c_bipartite_p4_and_core_3x3"]["core_offdiag_true_count"] == 6

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["p2a_rank2_weyl_polytope_nogo"]["rank2_min_facet_verts"] >= 2
    assert p2["p2a_rank2_weyl_polytope_nogo"]["rank1_su2_facet_verts"] == 1
    assert max(p2["p2b_cartan_killing_capacity_and_p3b"]["d5_caps"]) <= 2.6667
    assert p2["p2b_cartan_killing_capacity_and_p3b"]["sympy_local_tomography_residual"] == 0

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["p3a_forward_bwb_k1_quantization"]["dims_bwb"] == {1: 2, 2: 6, 3: 20}
    assert abs(p3["p3b_reverse_berezin_toeplitz_ladders"]["p_s2"] - 2.0) < 1.0e-6
    assert abs(p3["p3b_reverse_berezin_toeplitz_ladders"]["p_gr24"] - 2.0) < 1.0e-6

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eft_nodes = [
        nid for nid, nd in dag.nodes.items() if nd.get("local_status") == "POSTULATE_EFT"
    ]
    assert len(eft_nodes) == 6
    eval_map = dag.evaluate_all()
    assert _L007_NODE_ID in eval_map
    assert _L007_NOGO_NODE_ID in eval_map
    assert eval_map[_L007_NODE_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L007_NOGO_NODE_ID].effective_status == "NOGO_MILESTONE"


@pytest.mark.slow
def test_round112_l007_full_noether_wick_cartan_killing_interlock_and_vpfta0_bwb_duality_closure() -> None:
    """Full 3-pillar verification + E6/D5/D7/Gr(r,K) + Gr(2,4) k=2,4,8 + Core Lean 4 §94 Tier-1 audit."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l007_full_closure(quick=False)
    assert res["all_passed"] is True
    assert res["nogo_ids_closed"] == ("NG-IV.164a", "NG-IV.164b")
    assert res["quarantine_audit"]["quarantine_passed"] is True
    assert res["lean_sec94"]["present"] is True

    # Pillar 1: 5-way interlock, Noether-Wick RK4 Wick continuation, bipartite chiral (P4) & 3x3 core
    p1 = res["pillar1"]
    assert p1["passed"] is True
    p1a = p1["p1a_five_way_interlock"]
    assert p1a["diag_all_false"] is True
    assert p1a["offdiag_true_count"] == 20
    assert p1a["interlock_5cycle_ok"] is True
    assert p1a["simplex4_dim_aut0"] == 0
    assert p1a["krein_min_prob"] < 0.0
    assert abs(p1a["pr_box_chsh"] - 4.0) < 1.0e-14
    assert p1a["real_ghost_local_diff"] < 1.0e-15
    assert abs(p1a["real_ghost_trace_dist"] - 1.0) < 1.0e-14

    p1b = p1["p1b_noether_wick"]
    assert p1b["sympy_ok"] is True
    assert p1b["bloch_roots"] == [3]
    assert p1b["rk4_grids"] == [100, 200, 400]
    assert 3.90 <= p1b["p_rk4"] <= 4.15
    assert p1b["fine_rk4_err"] < 1.0e-9
    assert p1b["max_trace_drift"] < 1.0e-12
    assert p1b["max_purity_drift"] < 1.0e-11
    assert p1b["fine_purity_drift"] < 1.0e-13
    assert p1b["max_energy_drift"] < 1.0e-12
    assert p1b["wick_match_err"] < 1.0e-14
    assert p1b["max_real_sym_proj_so_k"] < 1.0e-14
    assert p1b["real_sym_norm_blowup"] > 1.0

    p1c = p1["p1c_bipartite_p4_and_core_3x3"]
    assert p1c["sympy_chiral_ok"] is True
    assert p1c["max_spec_pair_err"] < 1.0e-13
    assert p1c["max_sigma_vac"] < 1.0e-13
    assert p1c["max_f_empty_err"] < 1.0e-13
    assert p1c["max_chiral_prop_leak"] < 1.0e-13
    assert p1c["stabilizer_dims"] == {1: 1, 2: 7, 3: 17}
    assert p1c["core_diag_all_false"] is True
    assert p1c["core_offdiag_true_count"] == 6
    assert abs(p1c["gr24_computed_cap"] - 2.0) < 1.0e-9
    assert p1c["simplex4_svd_aut_dim"] == 0

    # Pillar 2: Rank-r>=2 Weyl-polytope No-Go (NG-IV.164a) + Cartan-Killing LP & (P3b) derivation (NG-IV.164b)
    p2 = res["pillar2"]
    assert p2["passed"] is True
    p2a = p2["p2a_rank2_weyl_polytope_nogo"]
    assert p2a["rank2_min_facet_verts"] >= 2
    assert p2a["rank1_su2_facet_verts"] == 1
    assert abs(p2a["rank1_su2_cap"] - 2.0) < 1.0e-12

    p2b = p2["p2b_cartan_killing_capacity_and_p3b"]
    assert abs(p2b["grassmann_caps"]["Gr(2,4)"] - 2.0) < 1.0e-6
    assert abs(p2b["grassmann_caps"]["Gr(2,5)"] - 2.5) < 1.0e-6
    assert abs(p2b["grassmann_caps"]["Gr(2,6)"] - 3.0) < 1.0e-6
    assert abs(p2b["grassmann_caps"]["Gr(3,6)"] - 2.0) < 1.0e-6
    assert abs(p2b["cp_caps"][4] - 4.0) < 1.0e-6
    assert abs(p2b["cp_caps"][6] - 6.0) < 1.0e-6
    assert max(p2b["d5_caps"]) <= 2.6667
    assert p2b["d5_generic_cap"] <= 2.25
    assert abs(p2b["d7_spinor_cap"] - 2.4) < 1.0e-6
    assert len(p2b["e6_caps"]) == 6
    assert max(p2b["e6_caps"].values()) <= 3.0 + 1.0e-9
    assert p2b["sympy_local_tomography_residual"] == 0

    # Pillar 3: Forward k=1 BWB quantization & Reverse k->infty Berezin-Toeplitz ladders
    p3 = res["pillar3"]
    assert p3["passed"] is True
    p3a = p3["p3a_forward_bwb_k1_quantization"]
    assert p3a["dims_bwb"] == {1: 2, 2: 6, 3: 20}
    assert p3a["max_lie_hom_err"] < 1.0e-13
    assert p3a["max_plucker_rel_err"] < 1.0e-14
    assert p3a["chsh_k1_err"] < 1.0e-14
    assert p3a["forward_k1_is_explicit_kahler_bridge"] is True

    p3b = p3["p3b_reverse_berezin_toeplitz_ladders"]
    assert p3b["s2_ks"] == [16, 32, 64, 128]
    assert p3b["s2_dims"] == [17, 33, 65, 129]
    assert max(p3b["s2_lin_errs"]) < 1.0e-12
    assert all(abs(r - 4.0) < 1.0e-11 for r in p3b["s2_ratios"])
    assert abs(p3b["p_s2"] - 2.0) < 1.0e-8
    assert p3b["gr24_ks"] == [2, 4, 8]
    assert p3b["gr24_dims"] == [20, 105, 825]
    assert max(p3b["gr24_lin_errs"]) < 1.0e-13
    assert all(abs(r - 4.0) < 1.0e-10 for r in p3b["gr24_ratios"])
    assert abs(p3b["p_gr24"] - 2.0) < 1.0e-8

    # Live offline Core Lean 4 §94 Tier-1 structural kernel & corpus tier audit
    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axiom_map = kres["axiom_map"]
    assert _LEAN4_SEC94_THEOREM in axiom_map
    assert set(axiom_map[_LEAN4_SEC94_THEOREM]) == {"propext"}

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.compiler_returncode == 0
    assert tier.zero_sorry_verified is True
    assert tier.allowed_axioms_only is True
    assert tier.forbidden_axiom_violations == ()
    assert tier.total_axiom_targets >= 102
    assert tier.tier1_count >= 38
    assert tier.tier2_count == 64
    assert tier.tier1_count + tier.tier2_count == tier.total_axiom_targets
    assert _LEAN4_SEC94_THEOREM in set(tier.tier1_domain_structural_theorems)
