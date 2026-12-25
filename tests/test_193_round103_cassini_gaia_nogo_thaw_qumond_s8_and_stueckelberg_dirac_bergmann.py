"""Targeted pytest verification suite for L8.1.20* & L8.1.21*
(Round 103, C-06 / C-07 / C-08 / M-05 / F-01, Core Lean 4 §85):
Exact 3D Double-Helmholtz EFE Green Convolution Resolving the Single-Yukawa Origin-Force Cusp
and Cassini-Gaia Pareto Wall, Smooth C^inf Seam-Thaw-Gated 48-k BBKS RK4 S_8 & BOSS/eBOSS
f*sigma_8(z) Closure, Covariant Dynamical Stueckelberg Reference-Coframe Noether/Bianchi Identity,
and Exact 33-Variable ADM + Local-Lorentz + 17-Auxiliary Elliptic Kinetic Hessian / 78-Phase-Space
Dirac-Bergmann 2-DOF Luminal-GW Closure.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round103_cassini_gaia_nogo_thaw_qumond_s8_and_stueckelberg_dirac_bergmann import (
    verify_l8120_l8121_fast_smoke,
    verify_l8120_l8121_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

_LEAN4_SEC85_THEOREM = (
    "cassini_gaia_yukawa_tradeoff_seam_thaw_gating_and_stueckelberg_dirac_bergmann_dof_closure"
)
_L8120_ID = (
    "L8.1.20_EXACT_3D_DOUBLE_HELMHOLTZ_EFE_GREEN_CONVOLUTION_CASSINI_GAIA_CLOSURE_AND_THAW_GATED_QUMOND_S8_CLOSURE"
)
_L8120_NOGO_ID = (
    "L8.1.20a_NOGO_SINGLE_YUKAWA_ORIGIN_FORCE_CUSP_CHAE_CASSINI_PARETO_WALL_AND_UNGATED_QUMOND_S8_BLOWUP"
)
_L8121_ID = (
    "L8.1.21_COVARIANT_STUECKELBERG_REFERENCE_COFRAME_NOETHER_IDENTITY_AND_33VAR_DIRAC_BERGMANN_TWO_DOF_CLOSURE"
)
_L8121_NOGO_ID = (
    "L8.1.21a_NOGO_FROZEN_PRIOR_GEOMETRY_BIANCHI_BREACH_AND_DYNAMICAL_BIMETRIC_LORENTZ_BOULWARE_DESER_GHOST"
)


def test_round103_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) pure-BU smoke check for AST quarantine, Lean §85 presence, and ProofDAG status."""
    res = verify_l8120_l8121_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []
    assert qa["pillar4_literal_hits"] == []
    assert qa["pure_bu_functions_audited"] >= 12

    lc = res["lean4_sec85"]
    assert lc["passed"] is True
    assert lc["zero_sorry"] is True
    assert lc["n_print_axioms"] >= 87

    assert res["pillar1_fv_smoke_bu"]["passed"] is True
    assert res["pillar2_growth_rk4_bu"]["passed"] is True
    assert res["dirac_bergmann_sympy_bu"]["passed"] is True

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    assert eval_map[_L8120_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L8120_NOGO_ID].effective_status == "NOGO_MILESTONE"
    assert eval_map[_L8121_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L8121_NOGO_ID].effective_status == "NOGO_MILESTONE"
    assert (
        eval_map["L8.1.19b_EFT_DIMENSIONAL_COSMOLOGY_GALACTIC_QUMOND_AND_DARK_SECTOR_CONFRONTATION"].effective_status
        == "CONDITIONAL_EFT"
    )


@pytest.mark.slow
def test_round103_l8120_l8121_full_3grid_double_helmholtz_s8_and_dirac_bergmann_closure() -> None:
    """Full 4-pillar 3-grid closure + live Lean 4 §85 kernel axiom check for L8.1.20* & L8.1.21*."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l8120_l8121_full_closure(quick=False)
    assert res["all_passed"] is True

    p1 = res["pillar1_double_helmholtz_bu"]
    assert p1["passed"] is True
    assert p1["sympy_2h"]["passed"] is True
    assert p1["sympy_2h"]["f2_r2_cancelled"] is True
    assert 1.95 <= p1["p_2h_fv"] <= 2.05
    assert p1["fine_abs_err"] < 1.0e-6

    p2 = res["pillar2_growth_rk4_bu"]
    assert p2["passed"] is True
    assert 3.90 <= p2["p_growth_bu"] <= 4.10
    assert p2["ungated_over_base_k1"] > 2.5
    assert p2["gated_over_base_k1"] < 1.0

    p3 = res["pillar3_stueckelberg_dirac_bergmann_bu"]
    assert p3["passed"] is True
    sb = p3["stueckelberg_bianchi"]
    assert sb["res_lam0_zero"] is True
    assert sb["res_lam1_zero"] is True
    db = p3["dirac_bergmann_33var"]
    assert db["n_vels_total"] == 33
    assert db["rank_h_lorentz"] == 0
    assert db["rank_h_aux"] == 0
    assert db["rank_h_red"] == 2
    assert db["nz_eigs"] == [0.5, 0.5]
    assert db["dirac_bergmann_phase_total"] == 78
    assert db["dirac_bergmann_phys_phase"] == 4
    assert db["phys_tensor_dof"] == 2

    p4 = res["pillar4_quarantined_cosmo_gaia_s8"]
    assert p4["passed"] is True
    p4a = p4["p4a_cassini_gaia_2h"]
    assert p4a["max_gpsi1_over_gmw"] < 1.0e-3
    assert p4a["f2h_15kau"] < p4a["cubic_bound_15kau"]
    assert p4a["dv_wb_2h_pct"] < 1.0e-5
    assert abs(p4a["banik_sigma_2h"]) < 0.5
    assert 1.90 <= p4a["p_c2_cassini"] <= 2.15
    assert p4a["dg_10au_si"] < 1.0e-13
    assert p4a["q2_4f_e27"] < 1.0e-4
    assert p4a["q2_bouss_dh24_sigma"] > 8.0
    assert p4a["banik_sigma_subkau_nogo"] > 2.0
    assert p4a["dv_efe_asymp_max_pct"] < p4a["chae_dv_min_pct"]

    p4b = p4["p4b_s8_fsig8_gw"]
    mods = p4b["modes"]
    assert 3.90 <= mods["vpft_gated"]["p_rk4"] <= 4.10
    assert 0.76 <= mods["vpft_gated"]["s8"] <= 0.83
    assert mods["ungated_qumond"]["s8"] > 1.15
    assert p4b["max_abs_fsig8_pull"] < 2.0
    assert p4b["fsig8_chi2_dof"] < 1.6
    assert p4b["gw170817_cgw_dev"] == 0.0

    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axs = kres["axiom_map"][_LEAN4_SEC85_THEOREM]
    assert set(axs).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.allowed_axioms_only is True
    assert tier.tier1_count >= 23
    assert tier.tier2_count == 64
