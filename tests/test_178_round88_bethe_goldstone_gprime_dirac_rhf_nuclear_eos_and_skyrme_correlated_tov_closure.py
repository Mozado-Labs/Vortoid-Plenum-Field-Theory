"""Pytest verification suite for Round 88 (Track A Step A2 — P3a, L7.3.12):
Zero-Parameter 5-Channel Relativistic Hartree-Fock (RHF) Nuclear & Neutron-Star
Closure with Microscopic Bethe-Goldstone / Skyrme Hard-Core g' === 1/3 Derivation,
Point-Core RHF Over-Stiffening No-Go (NG-IV.139a), Uncompensated Pion-Fock Softening
No-Go (NG-IV.139b), and Touching-Skyrmion Correlated 5-Channel RHF Confrontation.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest

from pft5.dag_round88_bethe_goldstone_gprime_dirac_rhf_nuclear_eos_and_skyrme_correlated_tov_closure import (
    verify_l7312_bethe_goldstone_gprime_dirac_rhf_and_skyrme_correlated_tov,
    verify_l7312_fast_smoke,
)
from pft5.proof_dag_engine import ProofDAG


_LEAN_THEOREM_NAME = (
    "bethe_goldstone_gprime_third_cancellation_isovector_fock_split_"
    "gordon_sign_and_rhf_symmetry_witness_identities"
)

_NODE_ID = (
    "L7.3.12_BETHE_GOLDSTONE_GPRIME_ONE_THIRD_DERIVATION_"
    "POINT_RHF_OVERSTIFFENING_NOGO_AND_SKYRME_CORRELATED_RHF_NEUTRON_STAR_CLOSURE"
)


def test_round88_fast_algebraic_and_lean4_smoke() -> None:
    """Fast Tier-2 smoke (< 2s): AST dual-track quarantine, closed-form Bouyssy 64-pt GL
    & Bethe-Goldstone g'=1/3 propagator limits, pure-BU RHF thermodynamic identity,
    and Lean 4 §70 + ProofDAG locks."""
    res = verify_l7312_fast_smoke()
    assert res["all_passed"], f"Round 88 fast smoke failed: {res}"

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"]
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []

    p1n = res["pillar1_fast_numeric_bu"]
    assert p1n["passed"]
    assert p1n["max_ang_err"] < 1e-13
    assert p1n["gauss_small_rc_err"] < 1e-5
    assert p1n["step_small_rc_err"] < 1e-10
    assert p1n["table_prop_err"] < 1e-10

    assert res["quick_stat_res"] < 1e-13
    assert res["quick_thermo_err"] < 1e-7
    assert res["lean_sec70_present"]

    # Verify Lean 4 §70 declaration, zero sorry, and #print axioms lock in VPFTCore.lean
    project_root = Path(__file__).resolve().parents[1]
    lean_path = project_root / "formal" / "VPFTCore.lean"
    lean_text = lean_path.read_text(encoding="utf-8")
    assert f"theorem {_LEAN_THEOREM_NAME}" in lean_text
    assert f"#print axioms {_LEAN_THEOREM_NAME}" in lean_text
    sec70_block = lean_text.split("## Section 70")[1]
    assert "sorry" not in sec70_block

    # Verify live ProofDAG invariants: POSTULATE_EFT == 6 and L7.3.12 == CERTIFIED_BU
    dag = ProofDAG.load_workspace_dag(project_root)
    eval_res = dag.evaluate_all()
    assert sum(1 for n in dag.nodes.values() if n["local_status"] == "POSTULATE_EFT") == 6
    assert eval_res[_NODE_ID].effective_status == "CERTIFIED_BU"


@pytest.mark.slow
def test_round88_l7312_full_3grid_dirac_rhf_and_skyrme_correlated_tov_closure() -> None:
    """Full Round 88 verification: Guard 0 AST quarantine, exact 0-residual SymPy 4x4
    Dirac-Fock & Bethe-Goldstone g' === 1/3 derivation, 3-grid GL & thermodynamic identity,
    3-grid RK4 dimensionless beta-eq TOV+Hinderer convergence, quarantined 6-model physical
    confrontation (NG-IV.139a/b + L3.2.9 touching-Skyrmion RHF), and Lean 4 §70 [propext]."""
    res = verify_l7312_bethe_goldstone_gprime_dirac_rhf_and_skyrme_correlated_tov(quick=False)
    assert res["all_passed"], f"Round 88 full verification failed: {res}"

    p1 = res["pillar1_dirac_fock_and_bg_gprime_bu"]
    for key in (
        "res_proj",
        "res_pauli",
        "res_sig",
        "res_vec",
        "res_pi",
        "res_rhot",
        "res_rhovt",
        "res_gordon",
        "res_bg_gprime",
        "res_coulomb_fw",
    ):
        assert p1[key] == 1, f"Pillar 1 SymPy identity failed: {key}"
    assert p1["max_ang_err"] < 1e-13
    assert p1["table_prop_err"] < 1e-10

    p2 = res["pillar2_dimless_rhf_convergence_and_dichotomy_bu"]
    assert p2["passed"]
    assert abs(p2["pauli_pnm_ratio"] - (-0.5)) < 1e-5
    assert abs(p2["pauli_snm_ratio"] - (-0.25)) < 1e-5
    assert p2["pi_nr_snm_rel_err"] < 1e-4
    assert p2["nk_grids"] == [10, 16, 24]
    assert p2["max_stat_res"] < 1e-13
    assert p2["quad_drift_pt"] < 1e-8
    assert p2["quad_drift_gc"] < 1e-8
    assert p2["ang_u6_rel_64_32"] < 1e-10
    assert p2["max_thermo_err"] < 1e-7
    assert p2["pt_over_h_jsym"] > 1.50
    assert p2["gc_excess_screen_frac"] > 0.40
    assert p2["gc6_excess_screen_frac"] > 0.65

    p3 = res["pillar3_dimless_beta_rhf_tov_hinderer_bu"]
    assert p3["passed"]
    assert 3.65 <= p3["p_M"] <= 4.50
    assert 3.65 <= p3["p_R"] <= 5.10
    assert 3.65 <= p3["p_Lam"] <= 4.50
    assert p3["c_max_dimless"] < 4.0 / 9.0
    assert p3["max_cs2_gc"] < 1.0
    assert p3["lam_ratio_pt_over_gc"] > 1.25

    p4 = res["pillar4_quarantined_physical_rhf_confrontation"]
    assert p4["passed"]
    mods = p4["models"]
    # NG-IV.139a: Point-core 5-channel RHF over-stiffening & GW170817 PRL 121 exclusion
    m_b = mods["Model_B_PointRHF_NG139a"]
    assert m_b["J_sym_MeV"] > 38.0
    assert m_b["K0_MeV"] > 290.0
    assert m_b["Lambda_1400"] > 580.0
    assert not m_b["gw170817_prl121_pass"]
    assert 0.0 < m_b["jsym_breakdown_MeV"]["rhoV_F"] <= 0.25 * m_b["jsym_breakdown_MeV"]["rho_H"]
    # NG-IV.139b: Uncompensated pion-only Fock softening below 2.00 M_sun
    assert mods["Model_C_PionOnly_NG139b"]["M_max_Msun"] < 2.00
    # Primary zero-parameter L3.2.9 B=1 Skyrmion-core Gaussian-Jastrow 5-channel RHF (R_eq = 0.6713 fm)
    m_d = mods["Model_D_GaussJastrow_Req"]
    assert 0.70 < m_d["ms_dirac_ratio"] < 0.76
    assert 0.68 < m_d["ms_landau_ratio"] < 0.74
    assert 260.0 < m_d["K0_MeV"] < 275.0
    assert 31.0 < m_d["J_sym_MeV"] < 34.0
    assert abs(m_d["J_sym_sigma"]) < 0.50
    assert m_d["Lambda_1400"] < 580.0
    assert 2.04 < m_d["M_max_Msun"] < 2.08
    assert p4["jsym_pull_improvement_factor_D_over_A"] > 6.5
    # Primary exact SymPy-verified sharp Bethe-Goldstone step at R_eq = 0.6713 fm
    m_e = mods["Model_E_StepBG_Req"]
    assert 0.72 < m_e["ms_dirac_ratio"] < 0.78
    assert 0.70 < m_e["ms_landau_ratio"] < 0.76
    assert 255.0 < m_e["K0_MeV"] < 268.0
    assert 30.0 < m_e["J_sym_MeV"] < 32.5
    assert abs(m_e["J_sym_sigma"]) < 0.35
    assert m_e["Lambda_1400"] < 580.0
    assert 2.01 < m_e["M_max_Msun"] < 2.05
    assert p4["jsym_pull_improvement_factor_E_over_A"] > 11.0
    # Extended two-core touching sensitivity at 2 R_eq = 1.3426 fm
    m_f = mods["Model_F_sens_GaussJastrow_2Req"]
    assert m_f["Lambda_1400"] < 580.0
    assert m_f["M_max_Msun"] > 2.055

    # Verify offline Lean 4 §70 compilation produces strictly [propext], zero sorryAx/Classical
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
    m = re.search(
        rf"'{re.escape(_LEAN_THEOREM_NAME)}'\s+depends on axioms:\s*\[([^\]]+)\]",
        proc.stdout,
        re.DOTALL,
    )
    assert m is not None, f"Missing #print axioms output for {_LEAN_THEOREM_NAME}"
    ax_tokens = {tok.strip() for tok in m.group(1).split(",") if tok.strip()}
    assert ax_tokens.issubset({"propext", "Quot.sound"}) and "propext" in ax_tokens, (
        f"Forbidden axioms in Lean §70: {ax_tokens}"
    )
