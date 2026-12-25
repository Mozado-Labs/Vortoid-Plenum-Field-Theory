"""Tests for Wave 9 Stage 2 / Round 71 (`L5.2.16` & `L4.4.12` `CERTIFIED_BU`,
Narrowed `L5.2.0b_EFT` & `L4.4.0b_EFT` keeping `POSTULATE_EFT == 8`,
`NG-IV.126a/b/c`, Core Lean 4 §53).
"""
from __future__ import annotations

from pathlib import Path
import pytest

from pft5.dag_round71_2d4star_bgfield_d6_ps_hierarchy_s9_pngb_and_page_wootters_nyquist_qca import (
    verify_round71_fast_smoke,
    verify_round71_l5216_and_l4412_closures,
    verify_zero_exploratory_imports,
)
from pft5.proof_dag_engine import ProofDAG

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_round71_fast_algebraic_and_lean4_smoke() -> None:
    assert verify_zero_exploratory_imports() is True
    res = verify_round71_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 55
    assert res.d4star_quartic_iso_sympy_ok is True
    assert res.z4_quartic_aniso_sympy_ok is True
    assert res.gps_odd_delta_r_nality_forbidden_ok is True
    assert res.gps_z4chi_even_delta_r_forbidden_ok is True
    assert res.gps_z4chi_d6_four_fermion_allowed_ok is True
    assert res.oh_eg_traceless_sympy_ok is True
    assert res.bare_s9_zero_sm_singlets is True
    assert res.so5_so4_s4_goldstone_flatness_sympy_ok is True
    assert res.cw_ewsb_3pol_sign_dimless_ok is True
    assert res.nogo_126b_dimless_tuning_ok is True
    assert res.pw_nt17_wdw_err < 1e-14
    assert res.pw_nt17_shannon_err < 1e-13
    assert res.pw_nt17_single_bz_err < 1e-12
    assert res.pw_nt17_oob_alias_err > 0.5

    # Live ProofDAG invariant verification for Stage 2 staged pure-BU closures
    dag = ProofDAG.load_workspace_dag(PROJECT_ROOT)
    evals = dag.evaluate_all()
    post_count = sum(1 for n in dag.nodes.values() if n.get("local_status") == "POSTULATE_EFT")
    assert post_count <= 7
    assert (
        evals[
            "L5.2.16_ISOTROPIC_2D4STAR_QUARTIC_DISPERSION_BUBBLE_MATCHING_D6_PATI_SALAM_HIERARCHY_AND_S9_PNGB_FLATNESS_CLOSURE"
        ].effective_status
        == "CERTIFIED_BU"
    )
    assert (
        evals[
            "L4.4.12_RELATIONAL_PAGE_WOOTTERS_FINITE_CAPACITY_NYQUIST_STROBOSCOPIC_EQUIVALENCE_AND_QCA_FOLIATION_COMMUTATION"
        ].effective_status
        == "CERTIFIED_BU"
    )
    assert (
        dag.nodes["L5.2.0b_EFT_SPLIT_MULTIPLET_UV_THRESHOLD_AND_ELECTROWEAK_HIGGS_SECTOR_POSTULATE"][
            "local_status"
        ]
        in {"POSTULATE_EFT", "PASS_ANALYTIC_AND_NUMERIC"}
    )
    assert (
        dag.nodes["L4.4.0b_EFT_DISCRETE_4D_B4_STROBOSCOPIC_SPACETIME_KINEMATICS_POSTULATE"][
            "local_status"
        ]
        == "PASS_ANALYTIC_AND_NUMERIC"
    )


@pytest.mark.slow
def test_round71_2d4star_bgfield_d6_ps_hierarchy_s9_pngb_and_page_wootters_nyquist_qca() -> None:
    res = verify_round71_l5216_and_l4412_closures(check_lean_compile=True)
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.nogo_ids_closed == ("NG-IV.126a", "NG-IV.126b", "NG-IV.126c")
    assert res.lean_compiled is True
    assert res.lean_propext_only is True
    assert res.lean_axiom_print_count >= 55

    # Pillar 1: 2D_4^* O(4) quartic isotropy, cutoff-free m=0 t1=infty 4-grid DEC bubble matching, & NG-IV.126a
    assert res.p1_d4star_quartic_iso_res == 0
    assert res.p1_z4_c0_lw95_err < 1e-8
    assert res.p1_sym_dt1_per_nc < -0.025
    assert 1.75 < res.p1_sym_conv_order_p < 2.35
    assert res.p1_d4_scalar_dc0_4vol[-1] > 0.01
    assert res.p1_d4_scalar_max_k2_vol < 8.0
    assert 1.75 < res.p1_d4_dec_ac4_conv_order_p < 2.35
    assert res.p1_d4_dec_ac4_dc0_vs_z4 < -0.001
    assert res.p1_d4_dec_ac4_dt1_per_nc < 0.0
    assert res.p1_d4_dec_ac4_in_sym_wil_bracket is True
    assert res.p1_d4_dec_full12_dc0_vs_z4 > 0.002
    assert res.p1_d4_dec_full12_t1_ti_per_nc > 0.044956
    assert res.p1_nogo_126a_half_diag_periodicity_break > 0.5

    # Pillar 2: G_PS x Z_4^chi x O_h selection rules, bare-S^9 no-go vs SO(5)/SO(4)=S^4 coset, 3-pol CW, & NG-IV.126b
    assert res.p2_d4_yukawa_overlap_counts == (0, 0, 0)
    assert res.p2_odd_delta_r_all_nality_2_forbidden is True
    assert res.p2_even_delta_r_all_z4chi_forbidden is True
    assert res.p2_d6_four_fermion_allowed_counts == (1, 1, 1)
    assert res.p2_oh_eg_traceless_sympy_res == 0
    assert res.p2_bare_s9_sm_singlet_count == 0
    assert res.p2_so5_so4_s4_sm_singlet_count == 1
    assert res.p2_s4_mw_tree_at_h0_res == 0
    assert res.p2_s4_vtree_d1_res == 0
    assert res.p2_s4_vtree_d2_res == 0
    assert abs(res.p2_cw_3pol_ps_threshold_yt_over_g2_sq - 0.45) < 1e-15
    assert res.p2_cw_3pol_dimless_rational_net < -0.01
    assert res.p2_nogo_126b_dimless_tuning_r1e4 >= 1e8

    # Pillar 3: Relational Page-Wootters (P2) Nyquist clock, NG-IV.126c, & 1+1D/3+1D Margolus QCA
    assert res.p3_pw_nt_list == (17, 33, 65)
    assert res.p3_pw_wdw_max_err < 1e-14
    assert res.p3_pw_shannon_max_err < 1e-13
    assert res.p3_pw_single_bz_max_err < 1e-12
    assert res.p3_pw_oob_alias_min_err > 0.5
    assert res.p3_qca_1d_mb_unitarity_err < 1e-14
    assert res.p3_qca_1d_mb_comm_err < 1e-14
    assert res.p3_qca_1d_ring_outside_cone_err < 1e-15
    assert res.p3_qca_3d_torus_unitarity_err < 1e-14
    assert res.p3_qca_3d_torus_comm_err < 1e-14
    assert res.p3_qca_3d_torus_sync_err < 1e-14
    assert res.p3_qca_3d_torus_outside_cone_err < 1e-15

    # Pillar 4: Governed EFT benchmarks under _IMP_EW_FLAVOR_BENCHMARKS (exact finite-N_c Sym_TI & Wil_TI)
    assert 13.0 < res.p4_m_dim6_pev < 13.8
    assert 2.0 < res.p4_c6_for_31p623_pev < 2.8
    assert res.p4_pdg_cw_tuning_at_mint > 1e10
    assert res.p4_rg_dec_ac4_between_wil_and_sym is True
