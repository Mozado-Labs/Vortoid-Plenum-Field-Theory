"""Tests for Round 118 (Frontier F-10 -> L7.3.18 & L7.3.18a_NOGO, Core Lean 4 §100):
Supranuclear DBHF Pauli-Projected G-Matrix, 3D Periodic Half-Skyrmion FCC Crystal,
Wigner-Seitz Nuclear Pasta Crust, 7-Component TOV/Hinderer/Hartle Closure, & Colab T4 Provenance.
"""
from __future__ import annotations

from pathlib import Path
import pytest

from pft5.core_lean4_formal_proofs import (
    _run_lean4_kernel_verification,
    verify_lean4_full_corpus_tier_audit,
)
from pft5.dag_round118_f10_supranuclear_dbhf_skyrmion_pasta_eos_and_colab_provenance import (
    verify_l7318_fast_smoke,
    verify_l7318_full_closure,
)

pytestmark = pytest.mark.slow

_SEC100_THEOREM = (
    "supranuclear_dbhf_pauli_gmatrix_half_skyrmion_fcc_parity_doubling_"
    "and_wigner_seitz_pasta_virial_structural_closure"
)


def test_round118_fast_algebraic_and_lean4_smoke() -> None:
    res = verify_l7318_fast_smoke()
    assert res["all_passed"] is True
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["guard0_quarantine"]["n_pure_bu_functions_audited"] >= 12

    lp = res["lean4_sec100_presence"]
    assert lp["sec100_theorem_present"] is True
    assert lp["sec100_in_print_axioms"] is True
    assert lp["zero_sorry"] is True
    assert lp["n_print_axioms"] >= 108

    p1 = res["pillar1_symbolic"]
    assert p1["pauli_gap_strict_negative"] is True
    assert p1["p_wave_tensor_trace_zero"] is True
    assert p1["ks_shift_parity_odd_zero"] is True
    assert p1["ks_shift_parity_even_inv"] is True
    assert p1["ks_half_skyrmion_cell_avg_zero"] is True
    assert p1["rpw_virial_res_zero"] is True
    assert p1["rpw_etot_over_ecoul"] == 3
    assert p1["rpw_bubble_droplet_duality_exact"] is True
    assert p1["hartle_origin_pole_cancelled"] is True

    kres = _run_lean4_kernel_verification()
    assert int(kres["returncode"]) == 0
    assert kres["axiom_map"][_SEC100_THEOREM] == ("propext",)

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.compiler_returncode == 0
    assert tier.zero_sorry_verified is True
    assert tier.allowed_axioms_only is True
    assert tier.total_axiom_targets >= 108
    assert tier.tier1_count >= 44
    assert tier.tier2_count == 64
    assert _SEC100_THEOREM in tier.tier1_domain_structural_theorems


def test_round118_l7318_f10_full_supranuclear_dbhf_skyrmion_pasta_eos_and_colab_provenance() -> None:
    res = verify_l7318_full_closure()
    assert res["all_passed"] is True
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["pillar1_symbolic"]["all_symbolic_passed"] is True

    p2 = res["pillar2_pure_bu_dbhf_skyrmion"]
    assert p2["pillar2_passed"] is True
    assert p2["dbhf_diff_fine_mid_hat"] < p2["dbhf_diff_mid_coarse_hat"]
    assert p2["ng170a_p1_unproj_eig"] > 1.05
    assert p2["pauli_n0_eig"] < 0.45
    assert p2["ng170a_p2_cs2_max_jam"] > 1.0
    assert abs(p2["b_charge_finest"] - 4.0) < 0.05
    assert p2["sig_chiral_low"] > 0.35
    assert abs(p2["sig_chiral_high"]) < 1.0e-3

    p3 = res["pillar3_pure_bu_pasta_tov"]
    assert p3["pillar3_passed"] is True
    assert p3["phase_sequence"] == ["3D_Droplet", "2D_Rod", "1D_Slab", "2D_Tube", "3D_Bubble"]
    assert p3["ng170b_drop_ratio_slab"] > 1.08
    assert p3["ng170b_drop_ratio_bubble"] > 1.60
    assert 1.90 <= p3["p_ws"] <= 2.15
    assert p3["p_tov_M"] >= 3.5
    assert p3["p_tov_Lam"] >= 3.5
    assert 0.0 < p3["tov_finest"]["cs2_c"] < 1.0
    assert p3["tov_finest"]["dI_crust_over_I"] > 0.0

    p4 = res["pillar4_gpu_provenance"]
    assert p4["pillar4_passed"] is True
    assert "T4" in p4["gpu_model"]
    assert p4["peak_vram_gb"] > 0.0
    assert 2.10 <= p4["u_half_hls"] <= 2.95
    assert 0.05 <= p4["c4_hs_dimless"] <= 0.12
    assert p4["p_sk3d"] >= 3.0
    assert 1.95 <= p4["p_ws"] <= 2.10
    assert p4["step_m_max_msun"] >= 2.073
    assert p4["gauss_m_max_msun"] >= 2.073
    assert p4["pure_dbhf_m_max_msun"] < 2.073
    assert p4["step_lambda_1400"] <= 580.0
    assert p4["gauss_lambda_1400"] <= 580.0
    assert p4["step_di_crust_over_i"] >= 0.014
    assert p4["gauss_di_crust_over_i"] >= 0.014
    assert p4["drive_provenance"]["checkpoints_npz_sha256_verified"] is True

    from pft5.proof_dag_engine import ProofDAG

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    n_core = dag.nodes["L7.3.18_SUPRANUCLEAR_DBHF_GMATRIX_3D_HALF_SKYRMION_CRYSTAL_AND_WIGNER_SEITZ_PASTA_EOS_CLOSURE"]
    n_nogo = dag.nodes["L7.3.18a_NOGO_UNPROJECTED_GMATRIX_RIGID_B1_JAMMING_AND_SPHERICAL_DROPLET_CRUST"]
    n_eft = dag.nodes["L7.3.13b_EFT_SATURATION_CALIBRATED_RHF_EOS_ECHO_AND_A7_BBN_CONFRONTATION"]
    assert n_core["local_status"] == "PASS_ANALYTIC_AND_NUMERIC"
    assert n_nogo["local_status"] == "NOGO_PROVED"
    assert n_core["id"] in n_eft["depends_on"]
