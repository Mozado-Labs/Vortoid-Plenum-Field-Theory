"""Tests for Round 132 (`U-02a` -> `L7.3.22` & `L7.3.22a_NOGO`, Core Lean 4 §114):
Quenched `SU(3)_c` Thermal Deconfinement (`16^3 x N_t`, `T_c/sqrt(sigma)` on `16^4`),
Native `2D_4*` & `T_Kel x Z_4` Twisted-`Z_3` Center Transitions, `C^2` `QHC-CFL` Neutron-Star Match,
and Quarantined Colab `NVIDIA L4` + Google Drive Provenance (`L7.3.13b_EFT`).
"""
from __future__ import annotations

from pathlib import Path
import pytest

from pft5.core_lean4_formal_proofs import (
    _run_lean4_kernel_verification,
    verify_lean4_full_corpus_tier_audit,
)
from pft5.dag_round132_u02a_su3_deconfinement_cfl_closure import (
    verify_l7322_fast_smoke,
    verify_l7322_full_closure,
)

pytestmark = pytest.mark.slow

_SEC114_THEOREM = (
    "quenched_su3_z3_center_coboundary_svetitsky_yaffe_cubic_"
    "cfl_neutrality_and_seidov_crossover_structural_closure"
)


def test_round132_fast_algebraic_and_lean4_smoke() -> None:
    """Verify Guard 0 AST quarantine, Lean 4 §114 presence, SymPy 7/7 0-res, & quick Pillars 2-4."""
    res = verify_l7322_fast_smoke()
    assert res["all_passed"] is True
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["guard0_quarantine"]["n_pure_bu_functions_audited"] >= 8
    assert res["guard0_quarantine"]["forbidden_imports"] == []
    assert res["guard0_quarantine"]["pure_bu_violations"] == []
    assert res["guard0_quarantine"]["pillar4_violations"] == []

    lp = res["lean4_sec114_presence"]
    assert lp["sec114_theorem_present"] is True
    assert lp["sec114_in_print_axioms"] is True
    assert lp["zero_sorry"] is True
    assert lp["n_print_axioms"] >= 122

    p1 = res["pillar1_symbolic"]
    assert p1["all_symbolic_passed"] is True
    assert p1["z3_coboundary_exact"] is True
    assert p1["svetitsky_yaffe_cubic_exact"] is True
    assert p1["su3_beta_and_nt_scaling_exact"] is True
    assert p1["cfl_9x9_gap_spectrum_exact"] is True
    assert p1["cfl_neutrality_and_9_broken_exact"] is True
    assert p1["u_space_hvh_and_quintic_c2_exact"] is True
    assert p1["seidov_instability_threshold_exact"] is True

    kres = _run_lean4_kernel_verification()
    assert int(kres["returncode"]) == 0
    assert set(kres["axiom_map"][_SEC114_THEOREM]).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.compiler_returncode == 0
    assert tier.zero_sorry_verified is True
    assert tier.allowed_axioms_only is True
    assert tier.total_axiom_targets >= 122
    assert tier.tier1_count >= 58
    assert tier.tier2_count == 64
    assert _SEC114_THEOREM in tier.tier1_domain_structural_theorems


def test_round132_l7322_u02a_full_quenched_su3_deconfinement_and_cfl_ns_closure() -> None:
    """Verify full 4-pillar U-02a closure, Colab L4 provenance, & DAG node wiring."""
    res = verify_l7322_full_closure(quick=False)
    assert res["all_passed"] is True
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["pillar1_symbolic"]["all_symbolic_passed"] is True

    p2 = res["pillar2_pure_bu_su3_thermal"]
    assert p2["pillar2_passed"] is True
    assert p2["native_2d4star"]["cocycle_ds"] < 1.0e-12
    assert p2["native_2d4star"]["poly_tw_err"] < 1.0e-12
    assert p2["native_2d4star"]["or_ds"] < 1.0e-12
    assert p2["native_2d4star"]["p_jump"] > 0.25
    assert p2["native_2d4star"]["cos3_deconf"] > 0.85
    assert p2["native_tkel_z4"]["cocycle_ds"] < 1.0e-12
    assert p2["native_tkel_z4"]["poly_tw_err"] < 1.0e-12
    assert p2["native_tkel_z4"]["or_ds"] < 1.0e-12
    assert p2["native_tkel_z4"]["p_jump"] > 0.35
    assert p2["native_tkel_z4"]["cos3_deconf"] > 0.90
    assert p2["z4_gauge_inv_err"] < 1.0e-12
    assert p2["ng184a_cooling_ratio"] > 2.5

    p3 = res["pillar3_pure_bu_cfl_tov"]
    assert p3["pillar3_passed"] is True
    assert p3["cfl_drift_23"] < 1.0e-10
    assert p3["mht_meissner_factor"] > 0.25
    assert p3["cfl_insul_margin"] > 0.0
    assert p3["max_thermo_err"] < 1.0e-10
    assert 0.0 < p3["min_cs2"] < p3["max_cs2"] < 1.0
    assert p3["p_tov"] >= 3.8
    assert p3["m_max_qhc_dimless"] > 2.0 * p3["m_max_seidov_dimless"]

    p4 = res["pillar4_gpu_provenance"]
    assert p4["pillar4_passed"] is True
    assert "L4" in p4["gpu_model"]
    assert p4["peak_vram_gb"] > 1.0
    assert p4["max_boyd1996_err"] <= 0.015
    assert p4["p_fss"] > 1.8
    assert 0.58 <= p4["tc_over_sqrt_sigma_cont"] <= 0.69
    assert abs(p4["tc_over_sqrt_sigma_cont"] - p4["tc_over_sqrt_sigma_ns"]) < 0.05
    assert p4["native_2d4star_jump"] > 0.25
    assert p4["native_tkel_z4_jump"] > 0.22
    assert p4["step_m_max_msun"] >= 2.073
    assert p4["gauss_m_max_msun"] >= 2.073
    assert 10.61 <= p4["step_r1418_km"] <= 12.31
    assert 70.0 <= p4["step_lambda1400"] <= 580.0
    assert p4["step_di_crust_over_i"] >= 0.014
    assert p4["mit_seidov_nogo_m_max_msun"] < 1.95
    assert p4["drive_provenance"]["checkpoints_npz_sha256_verified"] is True
    assert p4["drive_provenance"]["verified_via_gdrive_cli"] is True
    assert len(p4["open_math_and_track2_guardrail"]) == 6

    from pft5.proof_dag_engine import ProofDAG

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    n_core = dag.nodes["L7.3.22_QUENCHED_SU3_THERMAL_DECONFINEMENT_NATIVE_2D4STAR_TKEL_Z3_CENTER_TRANSITION_AND_QHC_CFL_CROSSOVER_CLOSURE"]
    n_nogo = dag.nodes["L7.3.22a_NOGO_FIXED_BETA_NT_COOLING_INVERSION_AND_UNPAIRED_SOFT_MIT_BAG_MAXWELL_SEIDOV_COLLAPSE_NOGO"]
    n_eft = dag.nodes["L7.3.13b_EFT_SATURATION_CALIBRATED_RHF_EOS_ECHO_AND_A7_BBN_CONFRONTATION"]
    assert n_core["local_status"] == "PASS_ANALYTIC_AND_NUMERIC"
    assert n_nogo["local_status"] == "NOGO_PROVED"
    assert n_core["id"] in n_eft["depends_on"]
