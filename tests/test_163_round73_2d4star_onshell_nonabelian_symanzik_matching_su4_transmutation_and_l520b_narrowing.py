"""Tests for Wave 10 Stage 3B / Round 73 (`L5.2.17` `CERTIFIED_BU` Narrowing `L5.2.0b_EFT`:
On-Shell Non-Abelian 24-Cell `2D_4^*` Symanzik Rhombus Matching, Pure-$SU(4)_c$ Transmutation,
& `NG-IV.127b/c/d`, Core Lean 4 §55).
"""
from __future__ import annotations

from pathlib import Path
import pytest

from pft5.dag_round73_2d4star_onshell_nonabelian_symanzik_matching_su4_transmutation_and_l520b_narrowing import (
    verify_round73_fast_smoke,
    verify_round73_l5217_closures,
    verify_zero_exploratory_imports,
)
from pft5.proof_dag_engine import ProofDAG

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_round73_fast_algebraic_and_lean4_smoke() -> None:
    assert verify_zero_exploratory_imports() is True
    res = verify_round73_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 57
    assert res.n_bonds == 12
    assert res.n_triangles == 32
    assert res.n_rhombi == 48
    assert res.symanzik_unique_ok is True
    assert res.sunc_4sector_ok is True
    assert res.expm_fd_err < 1e-5
    assert res.max_hol_l4 < 1e-13
    assert res.max_xi_diff_l4 < 1e-11
    assert res.f_tri_cal_err < 1e-12
    assert res.nogo_127c_ok is True
    assert res.w_njl > 0.95
    assert res.njl_tuning_eps1e4 < 1e-7
    assert 1.5e-5 < res.lambda_su4_over_mu_uv_mid < 3.0e-5

    # Live ProofDAG invariant verification
    dag = ProofDAG.load_workspace_dag(PROJECT_ROOT)
    evals = dag.evaluate_all()
    post_count = sum(1 for n in dag.nodes.values() if n.get("local_status") == "POSTULATE_EFT")
    assert post_count <= 7
    assert (
        evals[
            "L5.2.17_ONSHELL_NONABELIAN_2D4STAR_SYMANZIK_RHOMBUS_MATCHING_SU4_TRANSMUTATION_AND_PORTAL_NOGOS"
        ].effective_status
        == "CERTIFIED_BU"
    )
    assert (
        dag.nodes["L5.2.0b_EFT_SPLIT_MULTIPLET_UV_THRESHOLD_AND_ELECTROWEAK_HIGGS_SECTOR_POSTULATE"][
            "local_status"
        ]
        in {"POSTULATE_EFT", "PASS_ANALYTIC_AND_NUMERIC"}
    )
    assert evals["L5.2.9_OPEN_ALPHA_EM"].effective_status == "CONDITIONAL_EFT"


@pytest.mark.slow
def test_round73_l5217_onshell_2d4star_symanzik_matching_and_l520b_narrowing() -> None:
    res = verify_round73_l5217_closures(check_lean_compile=True)
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.nogo_ids_closed == ("NG-IV.127b", "NG-IV.127c", "NG-IV.127d")
    assert res.lean_compiled is True
    assert res.lean_propext_only is True
    assert res.lean_zero_warnings is True
    assert res.lean_axiom_print_count >= 57

    # Pillar 1: Exact 24-cell 2D_4^* Symanzik (1, -1/12) O(d_K^4) isotropy & SU(N_c) 4-sector algebra
    assert (res.p1_n_bonds, res.p1_n_triangles, res.p1_n_rhombi) == (12, 32, 48)
    assert res.p1_area_iso_ok is True
    assert res.p1_symanzik_unique_ok is True
    assert res.p1_sunc_4sector_ok is True

    # Pillar 2: 3-grid L=4,6,8 on-shell constant-flux matching vs NG-IV.127b
    assert res.p2_expm_fd_err < 1e-5
    assert res.p2_max_hol_err < 1e-13
    assert res.p2_max_xi_diff_l4 < 1e-11
    assert res.p2_f_tri_1tri_cal_err < 1e-12
    assert res.p2_f_tri_sym_drift_8_12 < 1e-6
    assert 0.4379 < res.p2_f_tri_sym_l6_l8_l12[2] < 0.4381
    assert res.p2_c1_0_sym_l4_l6_l8[0] < res.p2_c1_0_sym_l4_l6_l8[1] < res.p2_c1_0_sym_l4_l6_l8[2]
    assert 1.8 < res.p2_conv_order_p < 2.4
    assert 0.099 < res.p2_c1_0_sym_ext < 0.102
    assert -0.032 < res.p2_c1_m1_sym_ext < -0.029
    assert res.p2_t1_1tri_ptri_bond_su4_su2[1] / 2.0 > 0.060
    assert res.p2_t1_1tri_ptri_vol_su4_su2[1] / 2.0 > 0.052

    # Pillar 3: NG-IV.127c, NG-IV.127d, & pure-SU(4)_c dimensional transmutation ratio
    assert res.p3_nogo_127c_ok is True
    assert res.p3_alpha4_uv < 0.05 < res.p3_alpha_crit_su4
    assert res.p3_w_njl > 0.95
    assert res.p3_njl_tuning_eps1e4 < 1e-7
    assert 1.5e-5 < res.p3_lambda_su4_over_mu_uv_mid < 3.0e-5

    # Pillar 4 (quarantined EFT benchmarks via _IMP_EW_FLAVOR_BENCHMARKS)
    assert res.p4_bond_encloses_all_3 is True
    assert res.p4_vol_encloses_all_3 is True
    assert res.p4_1tri_encloses_all_3 is False
    assert res.p4_u0_encloses_all_3 is False
    assert 1.5e14 < res.p4_lambda_su4_gev < 2.5e14
    assert 1500.0 < res.p4_f_ew_gev < 1600.0
    assert res.p4_kappa_v > 0.96
    assert res.p4_delta_s < 0.10
