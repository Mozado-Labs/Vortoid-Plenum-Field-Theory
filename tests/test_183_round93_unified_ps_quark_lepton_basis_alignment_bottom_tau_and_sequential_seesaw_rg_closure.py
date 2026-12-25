"""Targeted pytest verification suite for L5.2.24 (Round 93, Track C Step C1):
Unified Pati-Salam P_q/P_l Quark-Lepton Basis-Alignment Theorem (NG-IV.144a),
Non-SUSY Type-II 2HDM tan(beta) > 1 Bottom-Tau Non-Unification No-Go (NG-IV.144b)
vs. cos^2(theta_R) = 3/5 Hypercharge-Weighted P_l Closure, and 5-Segment Sequential
M_PS -> M_{R,3..1} -> M_int -> m_t -> M_Z Single-Basis 12-Fermion RG Synthesis
(Core Lean 4 §75).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from pft5.dag_round93_unified_ps_quark_lepton_basis_alignment_bottom_tau_and_sequential_seesaw_rg import (
    verify_l5224_fast_smoke,
    verify_l5224_unified_ps_basis_alignment_bottom_tau_and_sequential_seesaw_rg,
)

_LEAN4_SEC75_THEOREM = (
    "unified_ps_quark_lepton_projector_alignment_hypercharge_bottom_tau_ratio_"
    "and_sequential_seesaw_witness_identities"
)


def test_round93_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) Guard 0 AST quarantine, Lean 4 §75 presence, Pillar 1 exact SymPy,
    Pillar 2 4-branch single-basis alignment, and U(3)^3 covariance smoke test."""
    res = verify_l5224_fast_smoke()
    assert res["passed"] is True

    g0 = res["guard0_ast_quarantine"]
    assert g0["passed"] is True
    assert g0["audited_pure_bu_function_count"] >= 14
    assert g0["forbidden_imports"] == []
    assert g0["benchmark_leaks_in_pure_bu"] == []
    assert g0["empirical_literal_leaks_in_pure_bu"] == []

    lc = res["lean4_section75"]
    assert lc["passed"] is True
    assert lc["has_section75"] is True
    assert lc["has_sorry_in_section75"] is False
    assert lc["total_print_axioms_count"] >= 77

    p1 = res["pillar1_sympy_bu"]
    assert p1["passed"] is True
    assert p1["res_1a_pq_pl_projectors"] == 1
    assert p1["res_1b_hypercharge_cos2_3_5"] == 1
    assert p1["res_1c_det_reality_and_gj_1_9"] == 1
    assert p1["res_1d_2hdm_cancel_and_seq_telescope"] == 1
    assert p1["cos2_theta_r"] == "3/5"
    assert p1["sin2_theta_w_ps"] == "3/8"
    assert p1["yb_over_ytau_ps_exact"] == "3/5"
    assert p1["double_ratio_limit"] == "1/9"

    p2 = res["pillar2_single_basis_4branch_bu"]
    assert p2["passed"] is True
    assert p2["all_4_branches_anticorrelated"] is True
    assert p2["all_4_branches_theta_q_zero"] is True
    assert p2["all_4_branches_u_el_identity"] is True
    assert p2["unique_pos_j_upper_octant_branches"] == ["minus_delta_bev"]
    assert p2["unaligned_theta12_e"] > 0.07
    assert p2["unaligned_s13_sq_rel_distortion"] < -0.25

    assert res["u3_qln_basis_cov_err"] < 1.0e-14


@pytest.mark.slow
def test_round93_l5224_full_3grid_unified_ps_basis_alignment_bottom_tau_and_sequential_seesaw_rg_closure() -> None:
    """Full 4-Pillar 3-grid RK4 (32,64,128)/(64,128,256) verification + live offline
    Core Lean 4 §75 [propext] compilation check for L5.2.24."""
    res = verify_l5224_unified_ps_basis_alignment_bottom_tau_and_sequential_seesaw_rg(quick=False)
    assert res["passed"] is True

    # Pillar 3: Pure-BU 5-segment sequential Antusch RG 3-grid convergence
    p3 = res["pillar3_5seg_antusch_rg_3grid_bu"]
    assert p3["passed"] is True
    assert p3["u3_qln_basis_cov_err"] < 1.0e-14
    assert 3.85 <= p3["p_yt"] <= 4.15
    assert 3.85 <= p3["p_yb_ytau"] <= 4.15
    assert 3.85 <= p3["p_vcb"] <= 4.15
    assert 3.85 <= p3["p_kap_fro"] <= 4.15
    assert p3["takagi_rel_err"] < 1.0e-13
    assert p3["fine"]["theta_q_ir"] < 1.0e-13
    assert p3["fine"]["u_el_offdiag_max_ir"] < 3.0e-3
    assert p3["fine"]["r_delta_seq_rel_shift"] > 0.01

    # Pillar 4A: NG-IV.144a Basis-Conflict No-Go vs. P_q/P_l Alignment
    p4 = res["pillar4_quarantined_confrontation"]
    assert p4["passed"] is True
    p4a = p4["p4a_nogo_144a_basis_alignment"]
    assert p4a["unaligned_direct_chi2_ic19"] > 130.0
    assert p4a["unaligned_global_u1_sq_min_ic19"]["chi2_3"] > 8.0
    assert p4a["unaligned_global_u1_sq_min_ic24"]["chi2_3"] > 30.0
    assert p4a["aligned_5seg_chi2_ic19"] < 4.2
    assert p4a["aligned_5seg_u_el_offdiag_ir"] < 2.5e-3

    # Pillar 4B: NG-IV.144b Type-II 2HDM tan(beta) No-Go vs. cos^2(theta_R) = 3/5 Bottom-Tau
    p4b = p4["p4b_nogo_144b_2hdm_vs_hypercharge_bottom_tau"]
    assert p4b["tanb1_uv_top_landau_pole"] is True
    assert abs(p4b["min_perturbative_tanb"] - 1.06) < 1.0e-9
    assert p4b["sup_perturbative_2hdm_yb_over_ytau_ps"] < 0.88
    assert p4b["sup_2hdm_tanb_ge2_yb_over_ytau_ps"] < 0.73
    assert abs(p4b["mb_over_mtau_cos2_3_5_rel_err"]) < 0.02
    assert p4b["mb_over_mtau_singlet_1_rel_err"] > 0.60

    # Pillar 4C: Unified 5-Segment Top-Down 12-Fermion Synthesis (64, 128, 256)
    p4c = p4["p4c_unified_5seg_12fermion_synthesis"]
    assert p4c["grids_per_seg"] == [64, 128, 256]
    assert 3.85 <= p4c["p_p4_m3"] <= 4.15
    assert 3.85 <= p4c["p_p4_yt"] <= 4.15
    assert 3.80 <= p4c["p_p4_vcb"] <= 4.15
    assert 3.85 <= p4c["p_p4_mb_mtau"] <= 4.15
    assert p4c["encloses_ic19_dm31"] is True
    assert p4c["encloses_ic24_dm31"] is True
    assert p4c["encloses_dm21"] is True
    assert p4c["bench_ksrf"]["sum_mnu_ev"] < 0.070
    assert p4c["midpoint_ksrf"]["sum_mnu_ev"] < 0.065
    assert abs(p4c["midpoint_ksrf"]["r_delta_rel_err_ic24"]) < 0.02

    ck = p4c["ckm_and_mass_ratios_bench"]
    assert abs(ck["v_cb_rel_err"]) < 0.01
    assert abs(ck["v_ub_rel_err"]) < 0.08
    assert abs(ck["j_ckm_rel_err"]) < 0.08
    assert ck["theta_q_mz"] < 1.0e-14

    # Live offline Core Lean 4 §75 compilation check
    exe_name = "lean.exe" if os.name == "nt" else "lean"
    which_lean = shutil.which("lean")
    elan_tc = sorted((Path.home() / ".elan" / "toolchains").glob(f"*/bin/{exe_name}"))
    lean_candidates = [
        *([Path(which_lean)] if which_lean else []),
        Path.home() / ".elan" / "bin" / exe_name,
        Path.home() / ".elan" / "bin" / "lean.exe",
        *elan_tc,
    ]
    lean_exe = next((p for p in lean_candidates if p.is_file()), None)
    lean_file = Path(__file__).resolve().parents[1] / "formal" / "VPFTCore.lean"
    assert lean_exe is not None and lean_exe.exists(), f"Expected lean binary in {[str(p) for p in lean_candidates]}"
    proc = subprocess.run(
        [str(lean_exe), str(lean_file)],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert proc.returncode == 0, f"lean failed:\n{proc.stdout}\n{proc.stderr}"
    m_ax = re.search(
        rf"'{re.escape(_LEAN4_SEC75_THEOREM)}'\s+depends on axioms:\s*\[([^\]]*)\]",
        proc.stdout,
    )
    assert m_ax is not None, f"Missing #print axioms output for {_LEAN4_SEC75_THEOREM}"
    ax_tokens = {tok.strip() for tok in m_ax.group(1).split(",") if tok.strip()}
    assert ax_tokens == {"propext"}, f"Unexpected axioms for {_LEAN4_SEC75_THEOREM}: {ax_tokens}"
