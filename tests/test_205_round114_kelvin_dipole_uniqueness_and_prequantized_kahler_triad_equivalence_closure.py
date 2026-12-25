"""Targeted pytest verification suite for L0.0.8 & L0.0.8a_NOGO (Round 114, Architecture):
Closed-Complex DEC Stokes Kelvin Circulation Neutrality & Half-Filled Grassmannian
Dipole Uniqueness (M = 1 => K = 2, NG-IV.166a), Exact SymPy Prequantized k = 1
Kahler Triad (g, J, omega, O(1)) Unification of {P1_BipRP, P2_Binary, P3_NoetherWick}
& 3-Leg Collapse Foils (NG-IV.166b), Dual 3-Grid Wu-Yang Chern + Curved CP^2
Kahler Wick/Hamiltonian RK4 Convergence, and Core Lean 4 §96 Tier-1 Formalization.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round114_kelvin_dipole_uniqueness_and_prequantized_kahler_triad_equivalence_closure import (
    verify_l008_fast_smoke,
    verify_l008_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

_LEAN4_SEC96_THEOREM = (
    "kelvin_dipole_uniqueness_and_prequantized_kahler_triad_equivalence_structural_closure"
)
_L008_NODE_ID = (
    "L0.0.8_KELVIN_CIRCULATION_DIPOLE_UNIQUENESS_AND_PREQUANTIZED_"
    "KAHLER_TRIAD_THREE_PRIMITIVE_EQUIVALENCE_CLOSURE"
)
_L008_NOGO_NODE_ID = (
    "L0.0.8a_NOGO_MONOPOLE_MULTIDIPOLE_CAPACITY_DEFICIT_"
    "AND_THREE_LEG_KAHLER_TRIAD_COLLAPSE"
)


def test_round114_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) Guard 0 pure-BU quarantine, Lean 4 §96 check, 3-pillar smoke, & DAG lock."""
    res = verify_l008_fast_smoke()
    assert res["all_passed"] is True
    assert res["nogo_ids_closed"] == ("NG-IV.166a", "NG-IV.166b")

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["pure_bu_function_count"] == 20
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []

    lc = res["lean_sec96"]
    assert lc["present"] is True
    assert lc["has_sec96"] is True
    assert lc["has_decl"] is True
    assert lc["has_print"] is True
    assert lc["has_sorry"] is False
    assert lc["n_print_axioms"] >= 104

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["p1a_tvor_stokes_and_gv"]["tvor_counts"] == (2, 14, 24, 12)
    assert p1["p1a_tvor_stokes_and_gv"]["gv_crossing_edges"] == 24
    assert p1["p1a_tvor_stokes_and_gv"]["stokes_mu_d2_max"] == 0
    assert p1["p1b_dipole_uniqueness"]["sympy_dipole_res"] == 0
    assert p1["p1b_dipole_uniqueness"]["segre_6dipole_cap"] == 64

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["p2a_kahler_triad_sympy"]["cp1_sympy_all_zero"] is True
    assert p2["p2a_kahler_triad_sympy"]["cp1_exact_chern_integral"] == 1
    assert p2["p2b_three_leg_collapse_foils"]["foil1_norm_blowup"] > 10.0
    assert p2["p2b_three_leg_collapse_foils"]["foil3_jacobi_deformed_defect"] > 0.05

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert abs(p3["p3a_wu_yang_chern"]["p_chern"] - 2.0) < 1.0e-3
    assert 3.90 <= p3["p3b_cp2_kahler_rk4"]["p_wick"] <= 4.10
    assert 3.90 <= p3["p3b_cp2_kahler_rk4"]["p_ham"] <= 4.10

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eft_nodes = [
        nid for nid, nd in dag.nodes.items() if nd.get("local_status") == "POSTULATE_EFT"
    ]
    assert len(eft_nodes) == 6
    eval_map = dag.evaluate_all()
    assert _L008_NODE_ID in eval_map
    assert _L008_NOGO_NODE_ID in eval_map
    assert eval_map[_L008_NODE_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L008_NOGO_NODE_ID].effective_status == "NOGO_MILESTONE"


@pytest.mark.slow
def test_round114_l008_full_kelvin_dipole_uniqueness_and_kahler_triad_equivalence_closure() -> None:
    """Full 3-pillar verification + curved CP^2 full SymPy + 3-grid convergence + Lean 4 §96."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l008_full_closure(quick=False)
    assert res["all_passed"] is True
    assert res["nogo_ids_closed"] == ("NG-IV.166a", "NG-IV.166b")
    assert res["quarantine_audit"]["quarantine_passed"] is True
    assert res["lean_sec96"]["present"] is True

    # Pillar 1: Closed-complex T_Vor Stokes neutrality & Kelvin dipole uniqueness (NG-IV.166a)
    p1 = res["pillar1"]
    assert p1["passed"] is True
    p1a = p1["p1a_tvor_stokes_and_gv"]
    assert p1a["gv_counts"] == (12, 24, 6, 6)
    assert p1a["gv_crossing_edges"] == 24
    assert p1a["tvor_counts"] == (2, 14, 24, 12)
    assert p1a["tvor_chi"] == 0
    assert p1a["d1_d0_max"] == 0
    assert p1a["d2_d1_max"] == 0
    assert p1a["stokes_mu_d2_max"] == 0
    assert p1a["max_flux_net"] < 1.0e-13

    p1b = p1["p1b_dipole_uniqueness"]
    assert p1b["odd_min_abs"] == {1: 1, 3: 1, 5: 1, 7: 1}
    assert p1b["gr_verts"] == {"Gr(1,2)": 2, "Gr(2,4)": 6, "Gr(3,6)": 20, "Gr(4,8)": 70}
    for name in ("Gr(1,2)", "Gr(2,4)", "Gr(3,6)", "Gr(4,8)"):
        assert abs(p1b["gr_caps"][name] - 2.0) < 1.0e-9
    assert p1b["gr_wasted_modes"] == {"Gr(1,2)": 0, "Gr(2,4)": 2, "Gr(3,6)": 4, "Gr(4,8)": 6}
    assert p1b["sympy_dipole_res"] == 0
    assert p1b["sympy_deficit_zero_iff_m1"] is True
    assert p1b["segre_6dipole_cap"] == 64
    assert p1b["monolith_gr612_cap"] == 2

    # Pillar 2: Exact SymPy CP^1 & CP^2 Kähler triad <=> {P1_BipRP, P2_Binary, P3_NoetherWick} + 3-leg foils
    p2 = res["pillar2"]
    assert p2["passed"] is True
    p2a = p2["p2a_kahler_triad_sympy"]
    assert p2a["cp1_sympy_all_zero"] is True
    assert p2a["cp1_det_exact"] is True
    assert p2a["cp1_exact_chern_integral"] == 1
    assert p2a["cp2_sympy_all_zero"] is True
    assert p2a["cp2_det_exact"] is True

    p2b = p2["p2b_three_leg_collapse_foils"]
    assert p2b["foil1_g_eta_min_eig"] < -0.5
    assert p2b["foil1_g_eta_max_eig"] > 0.5
    assert p2b["foil1_norm_blowup"] > 10.0
    assert abs(p2b["foil2_frac_gluing_mismatches"][0.5] - 2.0) < 1.0e-14
    assert abs(p2b["foil2_frac_gluing_mismatches"][1.5] - 2.0) < 1.0e-14
    assert p2b["foil2_higher_bwb_dims"] == {2: 3, 3: 4, 4: 5}
    assert p2b["foil3_g_tilde_min_eig"] > 0.1
    assert p2b["foil3_d_omega_closed_err"] < 1.0e-10
    assert p2b["foil3_d_omega_deformed_norm"] > 0.05
    assert p2b["foil3_jacobi_closed_err"] < 1.0e-10
    assert p2b["foil3_jacobi_deformed_defect"] > 0.05

    # Pillar 3: Dual 3-grid convergence (Wu-Yang Chern p=2.00 + curved CP^2 Wick/Ham RK4 p=4.00)
    p3 = res["pillar3"]
    assert p3["passed"] is True
    p3a = p3["p3a_wu_yang_chern"]
    assert p3a["grids"] == [32, 64, 128]
    assert all(abs(r - 4.0) < 1.0e-3 for r in p3a["ratios"])
    assert abs(p3a["p_chern"] - 2.0) < 1.0e-3
    assert p3a["gluing_errors"][1.0] < 1.0e-14

    p3b = p3["p3b_cp2_kahler_rk4"]
    assert p3b["grids"] == [100, 200, 400]
    assert 3.90 <= p3b["p_wick"] <= 4.10
    assert 3.90 <= p3b["p_ham"] <= 4.10
    assert p3b["wick_errs"][-1] < 1.0e-11
    assert p3b["ham_errs"][-1] < 1.0e-11
    assert p3b["fine_ham_energy_drift"] < 1.0e-12
    assert p3b["fine_wick_lyapunov_ok"] is True
    assert p3b["j_rot_step_err"] < 1.0e-14
    assert p3b["symp_eq_err"] < 1.0e-14
    assert p3b["riem_eq_err"] < 1.0e-14

    # Live offline Core Lean 4 §96 Tier-1 structural kernel & corpus tier audit
    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axiom_map = kres["axiom_map"]
    assert _LEAN4_SEC96_THEOREM in axiom_map
    assert set(axiom_map[_LEAN4_SEC96_THEOREM]) == {"propext"}

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.compiler_returncode == 0
    assert tier.zero_sorry_verified is True
    assert tier.allowed_axioms_only is True
    assert tier.forbidden_axiom_violations == ()
    assert tier.total_axiom_targets >= 104
    assert tier.tier1_count >= 40
    assert tier.tier2_count == 64
    assert tier.tier1_count + tier.tier2_count == tier.total_axiom_targets
    assert _LEAN4_SEC96_THEOREM in set(tier.tier1_domain_structural_theorems)
