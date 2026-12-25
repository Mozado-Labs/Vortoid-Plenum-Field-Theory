"""Pytest verification suite for Round 92 (Track A Step A6 — Final Step of Track A, P3b Closure, L7.3.13):
NLO One-Pion-Exchange + Vector-Rho Quartet Tensor Folding on A = 7 (^7Be, ^7Li) Clusters (NG-IV.143a/b),
Direct Numerov Coulomb-Distorted Radial E1 Radiative-Capture S_34(E) / S_{t alpha}(E) Solver (NG-IV.143c),
& Updated Gamow-Integrated 3-Grid IRK4 Primordial BBN, backed by Core Lean 4 §74 ([propext] only).
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest

from pft5.dag_round92_nlo_ope_tensor_a7_cluster_folding_e1_capture_and_irk4_bbn_closure import (
    verify_l7313_fast_smoke,
    verify_l7313_nlo_ope_tensor_a7_e1_capture_and_irk4_bbn,
)
from pft5.proof_dag_engine import ProofDAG


_LEAN_THEOREM_NAME = (
    "nlo_ope_tensor_square_exterior_jacobi_doorway_quartet_gram_"
    "and_e1_doublet_witness_identities"
)

_NODE_ID = (
    "L7.3.13_NLO_OPE_RHO_QUARTET_TENSOR_A7_CLUSTER_FOLDING_RADIAL_"
    "E1_CAPTURE_AND_COUPLED_IRK4_BBN_CLOSURE"
)


def test_round92_fast_algebraic_and_lean4_smoke() -> None:
    """Fast Tier-2 smoke (< 2s): AST dual-track quarantine (14 pure-BU functions),
    16,384-state 7-body Jacobi recoil doorway norm === 96 & 100% S'=3/2 quartet purity,
    exact S^2 x S^2 orthogonal partial-wave Gram matrix (G13 === 0), analytic step-tensor
    r_c -> 0^+ limit, Lean 4 §74 presence, and live ProofDAG invariants (POSTULATE_EFT == 6,
    L7.3.13 == CERTIFIED_BU)."""
    res = verify_l7313_fast_smoke()
    assert res["all_passed"], f"Round 92 fast smoke failed: {res}"

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"]
    assert qa["pure_bu_functions_audited"] == 14
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []

    b7 = res["seven_body"]
    assert b7["hilbert_dim"] == 16384
    assert b7["first_order_ev"] < 1.0e-14
    assert b7["frozen_1s4_norm_sq"] < 1.0e-28
    assert b7["jacobi_norm_err"] < 1.0e-11
    assert b7["quartet_purity_err"] < 1.0e-12

    gram = res["s2_gram"]
    assert gram["max_g_err"] < 1.0e-12
    assert gram["max_g13_orth"] < 1.0e-13
    assert gram["max_ls_err"] < 1.0e-12
    assert gram["max_doublet_avg_err"] < 1.0e-12
    assert res["step_rc0_err"] < 1.0e-8

    lean = res["lean4_sec74"]
    assert lean["passed"]
    assert lean["n_print_axioms"] >= 76

    # Verify Lean 4 §74 declaration, zero sorry, and #print axioms lock in VPFTCore.lean
    project_root = Path(__file__).resolve().parents[1]
    lean_path = project_root / "formal" / "VPFTCore.lean"
    lean_text = lean_path.read_text(encoding="utf-8")
    assert f"theorem {_LEAN_THEOREM_NAME}" in lean_text
    assert f"#print axioms {_LEAN_THEOREM_NAME}" in lean_text
    sec74_block = lean_text.split("## Section 74")[1]
    assert "sorry" not in sec74_block

    # Verify live ProofDAG invariants: POSTULATE_EFT == 6 and L7.3.13 == CERTIFIED_BU
    dag = ProofDAG.load_workspace_dag(project_root)
    eval_res = dag.evaluate_all()
    assert sum(1 for n in dag.nodes.values() if n["local_status"] == "POSTULATE_EFT") == 6
    assert eval_res[_NODE_ID].effective_status == "CERTIFIED_BU"


@pytest.mark.slow
def test_round92_l7313_full_3grid_nlo_ope_tensor_a7_e1_capture_and_irk4_bbn_closure() -> None:
    """Full Round 92 verification: Guard 0 AST quarantine, 5/5 exact 0-res SymPy proofs
    (direct Hartree & knock-on tensor nullity NG-IV.143a(i)-(ii), S_12^2 === 8 P_{S=1} - 2 S_12
    & 100% S'=3/2 quartet purity, closed-shell Lambda^4(C^4) nullity vs 4/3 Jacobi recoil
    NG-IV.143a(iii), exact Bethe-Goldstone j_2 Fourier-Bessel antiderivative, & exact Christy-Duck
    E1 Wigner-3j doublet weights), 16,384-state 7-body + S^2 x S^2 Gram + 3-grid 5x5 coupled BVP
    & pure-BU NG-IV.143b inversion, 3-grid Numerov E1 + NG-IV.143c Whittaker halo / Wildermuth
    nodal dichotomy + 3-grid IRK4 baryon-conserving burn, quarantined Pillar 4 (3-grid zero-param
    NLO A=7 spectrum, NG-IV.143b(i)-(ii), BMP 1985 benchmark, Wildermuth N=3 RGM vs local-TF
    ANC/S_34 dichotomy, & Gamow-integrated 3-grid IRK4 BBN), and live Lean 4 §74 compilation."""
    res = verify_l7313_nlo_ope_tensor_a7_e1_capture_and_irk4_bbn(quick=False)
    assert res["all_passed"], f"Round 92 full verification failed: {res}"

    # Pillar 1: 5/5 exact radical-free SymPy proofs
    p1 = res["pillar1_ope_tensor_jacobi_and_e1_sympy_bu"]
    assert p1["passed"]
    for key in (
        "res_1a_hartree",
        "res_1a_knockon",
        "res_1b_square",
        "res_1b_quartet",
        "res_1c_jacobi",
        "res_1d_bg_j2",
        "res_1e_e1",
    ):
        assert p1[key] == 1, f"Pillar 1 SymPy identity failed: {key}"

    # Pillar 2: Pure-BU 16,384-state 7-body, S^2 x S^2 Gram, Simpson BG check, & 3-grid 5x5 BVP
    p2 = res["pillar2_dimless_7body_gram_and_5ch_bvp_bu"]
    assert p2["passed"]
    assert p2["seven_body"]["frozen_1s4_norm_sq"] < 1.0e-28
    assert p2["seven_body"]["jacobi_norm_err"] < 1.0e-11
    assert p2["s2_gram"]["max_g13_orth"] < 1.0e-13
    assert p2["step_quad_err"] < 1.0e-8
    assert 1.94 <= p2["p_cc"] <= 2.06
    assert p2["max_eigvec_res"] < 1.0e-12
    assert p2["dso_scr"] > 0.0
    assert p2["dso_pt"] < 0.0

    # Pillar 3: Pure-BU Coulomb Wronskian, 3-grid Numerov E1, NG-IV.143c, & 3-grid IRK4 burn
    p3 = res["pillar3_dimless_numerov_e1_and_irk4_burn_bu"]
    assert p3["passed"]
    assert p3["max_wronsk_err"] < 1.0e-12
    assert 1.95 <= p3["p_eb_e1"] <= 2.05
    assert p3["p_e1"] >= 1.95
    assert p3["e1_fine_drift"] < 1.0e-3
    assert abs(p3["naive_q3_ratio"] - 8.0) < 1.0e-6
    assert p3["true_qm_ratio"] < 1.60
    assert p3["q3_overshoot_factor"] > 5.0
    assert p3["anc_node_ratio"] > 2.5
    assert p3["s_node_ratio"] > 10.0
    assert 3.85 <= p3["p_irk4"] <= 4.15
    assert p3["baryon_cons_err"] < 1.0e-14

    # Pillar 4: Quarantined zero-target-inversion A=7 NLO spectrum, E1 S_34/S_ta, & Gamow IRK4 BBN
    p4 = res["pillar4_quarantined_a7_tensor_e1_and_bbn"]
    assert p4["passed"]
    sc = p4["soliton_scales"]
    assert abs(sc["r1_eq_fm"] - 0.6713) < 0.002
    assert abs(sc["r4_eq_fm"] - 1.1487) < 0.002
    conv = p4["convergence_3grid"]
    assert 1.94 <= conv["p_be_gauss"] <= 2.06
    assert 1.94 <= conv["p_be_step"] <= 2.06
    assert 1.94 <= conv["p_li_gauss"] <= 2.06

    # NG-IV.143b(i): Uncompensated g'=1/3 Yukawa central Fock double-counting collapse (vs. repulsive bare contact)
    nf = p4["nogo_uncomp_central_fock"]
    assert nf["v_ex_r0_mev"] < -550.0
    assert nf["v_ex_bare_contact_r0_mev"] > 300.0
    assert nf["e_li7_32_mev"] < -150.0
    assert nf["e_be7_32_mev"] < -150.0

    # Zero-parameter NLO A=7 primary models vs LO and NG-IV.143b(ii) spin-inversion no-go
    lo = p4["models"]["LO_Round57"]
    pg = p4["models"]["Primary_Gauss_OBEP"]
    ps = p4["models"]["Primary_Step_OBEP"]
    pt = p4["models"]["NoGo_Point_PiOnly"]
    assert abs(pg["be7_rel_err"]) < 0.035
    assert abs(ps["be7_rel_err"]) < 0.050
    assert abs(pg["li7_rel_err"]) < 0.12
    assert pg["dso_be7_mev"] > 0.0 and pg["dso_li7_mev"] > 0.0
    assert ps["dso_be7_mev"] > 0.0 and ps["dso_li7_mev"] > 0.0
    assert pt["dso_be7_mev"] < -0.18 and pt["dso_li7_mev"] < -0.18
    assert pg["c2s_be7_32"] > 0.985

    # BMP 1985 E1 benchmark & Wildermuth N=3 RGM vs local-TF ANC/S_34 dichotomy
    bmp = p4["bmp_1985_benchmark"]
    assert abs(bmp["s_curve"][20.0] - 0.635) / 0.635 < 0.06
    rgm = p4["wildermuth_rgm_at_nlo_ebe"]
    assert rgm["anc_ratio_rgm_over_tf"] > 2.6
    assert rgm["s34_ratio_rgm_over_tf"] > 5.9
    assert pg["s34"]["s0_kevb"] > lo["s34"]["s0_kevb"]

    # Gamow-integrated 3-grid IRK4 BBN vs naive Q^3 overshoot
    bbn = p4["bbn_irk4"]
    assert bbn["p_yp"] > 3.70
    assert bbn["p_dh"] > 3.70
    assert bbn["p_li"] > 3.40
    assert 0.245 < bbn["yp_weak_400"] < 0.249
    assert 2.4e-5 < bbn["dh_sbbn"] < 2.7e-5
    assert 4.5e-10 < bbn["li7_sbbn"] < 4.9e-10
    assert bbn["by_model"]["Primary_Gauss_OBEP"]["naive_q3_over_qm_factor"] > 4.7
    assert bbn["by_model"]["NoGo_Point_PiOnly"]["naive_q3_over_qm_factor"] > 14.0

    # Verify offline Lean 4 §74 compilation produces strictly [propext], zero sorryAx/Classical
    import re
    elan_bin = Path.home() / ".elan" / "bin"
    lean_exe = shutil.which("lean") or next(
        (str(p) for p in (elan_bin / "lean", elan_bin / "lean.exe") if p.exists()),
        "",
    )
    lean_path = Path(__file__).resolve().parents[1] / "formal" / "VPFTCore.lean"
    assert Path(lean_exe).exists(), "Lean 4 binary not found on PATH or ~/.elan/bin"
    proc = subprocess.run(
        [lean_exe, str(lean_path)],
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
    m = re.search(
        rf"'{re.escape(_LEAN_THEOREM_NAME)}'\s+depends on axioms:\s*\[([^\]]+)\]",
        proc.stdout,
        re.DOTALL,
    )
    assert m is not None, f"Missing #print axioms output for {_LEAN_THEOREM_NAME}"
    ax_tokens = {tok.strip() for tok in m.group(1).split(",") if tok.strip()}
    assert ax_tokens == {"propext"}, f"Forbidden axioms in Lean §74: {ax_tokens}"
