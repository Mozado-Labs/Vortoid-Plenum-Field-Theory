"""Pytest verification suite for Round 90 (Track A Step A4 — P4a Closure, L5.2.23):
Ab Initio Composite Pati-Salam Majorana Scale M_{R,1..3} Retiring sqrt(Delta m^2_31) Input
(NG-IV.141a), Unified Quark-Lepton Chiral Bevel CP Selection (phi = -delta_bev, NG-IV.141b),
& Composite (Delta_R^dag Delta_R)_15 T_15 Georgi-Jarlskog 3-Generation Matrix Yukawa RG
(NG-IV.141c), backed by Core Lean 4 Section 72 ([propext] only).
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from pft5.dag_round90_composite_ps_majorana_seesaw_bevel_cp_selection_and_georgi_jarlskog_rg_closure import (
    verify_l5223_composite_ps_majorana_bevel_cp_and_gj_rg,
    verify_l5223_fast_smoke,
)
from pft5.proof_dag_engine import ProofDAG


_LEAN_THEOREM_NAME = (
    "composite_ps_majorana_grho_cancellation_bevel_jarlskog_anticorrelation_"
    "and_t15_georgi_jarlskog_witness_identities"
)

_NODE_ID = (
    "L5.2.23_COMPOSITE_PATI_SALAM_MAJORANA_SEESAW_UNIFIED_BEVEL_CP_SELECTION_"
    "AND_T15_GEORGI_JARLSKOG_3GEN_RG_CLOSURE"
)


def test_round90_fast_algebraic_and_lean4_smoke() -> None:
    """Fast Tier-2 smoke (< 2s): AST dual-track quarantine (14 pure-BU functions),
    4-branch bevel Jarlskog anti-correlation & 1/4 uniqueness, (1,1)=0 GJ Strong-CP lock,
    Lean 4 §72 presence, and live ProofDAG invariants (POSTULATE_EFT == 6, L5.2.23 CERTIFIED_BU)."""
    res = verify_l5223_fast_smoke()
    assert res["all_passed"], f"Round 90 fast smoke failed: {res}"

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"]
    assert qa["pure_bu_functions_audited"] == 14
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []

    p2 = res["pillar2_fast_bu"]
    assert p2["passed"]
    assert p2["all_4_branches_anticorr"]
    assert p2["unique_pos_jckm_upper_octant_branches"] == ["minus_delta_bev"]
    assert p2["gj_zero11_triad"]["theta_q"] < 1.0e-15
    assert p2["gj_zero11_triad"]["sign_prod"] == 1.0
    assert abs(p2["gj_zero11_triad"]["double_ratio_single"] - 1.0) < 1.0e-12
    assert 0.105 < p2["gj_zero11_triad"]["double_ratio_gj"] < 0.125
    assert res["lean_sec72"]["present"]

    # Verify Lean 4 §72 declaration, zero sorry, and #print axioms lock in VPFTCore.lean
    project_root = Path(__file__).resolve().parents[1]
    lean_path = project_root / "formal" / "VPFTCore.lean"
    lean_text = lean_path.read_text(encoding="utf-8")
    assert f"theorem {_LEAN_THEOREM_NAME}" in lean_text
    assert f"#print axioms {_LEAN_THEOREM_NAME}" in lean_text
    sec72_block = lean_text.split("## Section 72")[1]
    assert "sorry" not in sec72_block

    # Verify live ProofDAG invariants: POSTULATE_EFT == 6 and L5.2.23 == CERTIFIED_BU
    dag = ProofDAG.load_workspace_dag(project_root)
    eval_res = dag.evaluate_all()
    assert sum(1 for n in dag.nodes.values() if n["local_status"] == "POSTULATE_EFT") == 6
    assert eval_res[_NODE_ID].effective_status == "CERTIFIED_BU"


@pytest.mark.slow
def test_round90_l5223_full_3grid_composite_ps_majorana_bevel_cp_and_georgi_jarlskog_rg_closure() -> None:
    """Full Round 90 verification: Guard 0 AST quarantine, 4/4 exact 0-res SymPy proofs
    (G_PS x Z_4^chi dichotomy, LR g_{rho,4} cancellation, triple-bevel -11/27 & -253/729
    anti-correlation, and (Delta_R^dag Delta_R)_15 T_15 Georgi-Jarlskog 1/9 limit),
    pure-BU 4-branch CKM+PMNS & (1,1)=0 GJ Strong-CP, 3-grid RK4 2-stage matrix RG
    (p in [3.85, 4.15]), quarantined Pillar 4 (NG-IV.141a/b/c, zero-Delta-m^2_31-input
    NuFIT 6.0 IC19/IC24 enclosure), and live Lean 4 §72 [propext] compilation."""
    res = verify_l5223_composite_ps_majorana_bevel_cp_and_gj_rg(quick=False)
    assert res["all_passed"], f"Round 90 full verification failed: {res}"

    p1 = res["pillar1_sympy_majorana_bevel_t15_bu"]
    assert p1["passed"]
    for key in (
        "res_z4_dichotomy",
        "res_grho_cancel",
        "res_bevel_anticorr",
        "res_t15_gj",
    ):
        assert p1[key] == 1, f"Pillar 1 SymPy identity failed: {key}"
    assert p1["triple_bevel_ratio_exact"] == "-11/27"
    assert p1["sin3phi_sinphi_exact"] == "-253/729"
    assert p1["gj_double_ratio_limit"] == "1/9"

    p2 = res["pillar2_dimless_4branch_bevel_gj_bu"]
    assert p2["passed"]
    assert p2["all_4_branches_anticorr"]
    assert p2["unique_pos_jckm_upper_octant_branches"] == ["minus_delta_bev"]
    assert abs(p2["r_delta_sqrt2_bu"] - 0.02945087241689) < 1.0e-11

    p3 = res["pillar3_dimless_2stage_matrix_rg_3grid_bu"]
    assert p3["passed"]
    assert p3["u3_basis_cov_err"] < 1.0e-13
    assert 3.85 <= p3["p_yt"] <= 4.15
    assert 3.85 <= p3["p_eta_w"] <= 4.15
    assert 3.85 <= p3["p_yb_ytau"] <= 4.15
    assert 3.85 <= p3["p_lam"] <= 4.15
    assert p3["v_cb_fine_drift"] < 1.0e-13
    assert p3["p_vcb"] > 3.5
    assert 0.80 < p3["vcb_ir_over_uv"] < 0.96
    assert p3["theta_q_ir"] < 1.0e-12
    assert p3["double_ratio_rg_drift"] < 0.005
    assert p3["s13_drift"] < 1.0e-4
    assert p3["r_delta_drift"] < 1.0e-5

    p4 = res["pillar4_quarantined_majorana_bevel_gj"]
    assert p4["passed"]
    p4a = p4["p4a_majorana_seesaw"]
    assert 3.85 <= p4a["p_p4_m3"] <= 4.15
    assert 3.85 <= p4a["p_p4_yt"] <= 4.15
    assert p4a["riccati_ksrf"]["lam_int"] > 0.0
    assert p4a["encloses_ic19_dm31"]
    assert p4a["encloses_ic24_dm31"]
    assert p4a["encloses_dm21"]
    assert p4a["bench_ksrf"]["sum_mnu_ev"] < 0.070
    assert p4a["bench_ksrf"]["m_r_gev"][0] > 1.0e9
    assert p4a["bench_ksrf"]["m_beta_mev"] < 450.0
    assert p4a["bench_ksrf"]["m_bb_max_mev"] < 28.0
    assert p4a["nogo_141a"]["chi_r_d5_m3_ev_bracket"][0] > 10.0
    assert p4a["nogo_141a"]["pev_portal_m3_ev"] > 1.0e5
    assert p4a["nogo_141a"]["witten_2loop_m3_ev_bracket"][0] > 30.0

    p4b = p4["p4b_bevel_cp_selection"]
    assert p4b["surviving_branches"] == ["minus_delta_bev"]
    assert not p4b["branches"]["plus_delta_bev"]["j_ckm_sign_ok"]
    assert not p4b["branches"]["pi_minus_delta_bev"]["in_ic19_3s"]
    assert not p4b["branches"]["pi_plus_delta_bev"]["in_ic24_3s"]

    p4c = p4["p4c_georgi_jarlskog_3gen_rg"]
    assert p4c["single_bidoublet_double_err"] > 9.0
    assert p4c["gj_analytic_double_err"] < 0.30
    assert p4c["gj_analytic_sb_err"] < 0.15
    assert p4c["forward_cellular_mz"]["theta_q_mz"] < 1.0e-12

    # Verify offline Lean 4 §72 compilation produces strictly [propext], zero sorryAx/Classical
    exe_name = "lean.exe" if os.name == "nt" else "lean"
    which_hit = shutil.which("lean")
    elan_tc = sorted((Path.home() / ".elan" / "toolchains").glob(f"*/bin/{exe_name}"))
    lean_candidates = [
        *([Path(which_hit)] if which_hit else []),
        Path.home() / ".elan" / "bin" / exe_name,
        Path.home() / ".elan" / "bin" / "lean.exe",
        *elan_tc,
    ]
    lean_exe = next((p for p in lean_candidates if p.is_file()), None)
    assert lean_exe is not None, f"Lean 4 binary not found in {[str(p) for p in lean_candidates]}"
    lean_path = Path(__file__).resolve().parents[1] / "formal" / "VPFTCore.lean"
    proc = subprocess.run(
        [str(lean_exe), str(lean_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert proc.returncode == 0, f"Lean 4 compile failed: {proc.stderr}\n{proc.stdout}"
    assert "warning:" not in proc.stdout.lower(), f"Lean 4 stdout warning: {proc.stdout}"
    non_elan_stderr = [
        ln for ln in proc.stderr.splitlines() if "failed to query latest release" not in ln.lower()
    ]
    assert not any("warning:" in ln.lower() for ln in non_elan_stderr), (
        f"Lean 4 stderr warning: {non_elan_stderr}"
    )
    m_ax = re.search(
        rf"'{re.escape(_LEAN_THEOREM_NAME)}'\s+depends on axioms:\s*\[([^\]]*)\]",
        proc.stdout,
    )
    assert m_ax is not None, f"Missing #print axioms line for {_LEAN_THEOREM_NAME}"
    ax_tokens = {tok.strip() for tok in m_ax.group(1).split(",") if tok.strip()}
    assert ax_tokens == {"propext"}, f"Forbidden axioms in Lean §72: {ax_tokens}"
