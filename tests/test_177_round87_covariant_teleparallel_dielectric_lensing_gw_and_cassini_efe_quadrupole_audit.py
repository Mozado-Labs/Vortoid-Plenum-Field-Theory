"""Pytest verification suite for Round 87 (Track A Step A1 — P1a + P1d, L8.1.14):
4D Covariant Teleparallel Dielectric Lensing & Luminal GW Closure, Two-Way Metric /
Non-Local No-Go (NG-IV.138a), & 3D Solar-System Galactic-EFE Quadrupole Audit (NG-IV.138b).
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from pft5.dag_round87_covariant_teleparallel_dielectric_lensing_gw_and_cassini_efe_quadrupole_audit import (
    verify_l8114_covariant_teleparallel_dielectric_lensing_gw_and_cassini_efe_quadrupole,
)
from pft5.proof_dag_engine import ProofDAG


_LEAN_THEOREM_NAME = (
    "covariant_teleparallel_lensing_nonlocal_pole_gw_luminality_"
    "and_efe_quadrupole_witness_identities"
)


def test_round87_fast_algebraic_and_lean4_smoke() -> None:
    """Fast smoke: AST dual-track quarantine, exact 4D SymPy Pillars 1-2, quick 3-grid
    AQUAL-EFE & QUMOND BVP Pillar 3, quarantined Pillar 4, and Lean 4 §69 + DAG locks."""
    res = verify_l8114_covariant_teleparallel_dielectric_lensing_gw_and_cassini_efe_quadrupole(
        quick=True
    )
    assert res["all_passed"], f"Round 87 quick verification failed: {res}"

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"]
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []

    p1 = res["pillar1_teleparallel_and_metric_nogos_bu"]
    for key in (
        "res_I1_I2_I3",
        "res_I2_gravitomag",
        "res_T_tegr_cancel",
        "res_vector_torsion",
        "res_tegr_uniqueness_and_eom",
        "res_self_screening_ppn_identities",
        "res_nogo_138a_conformal_maxwell",
        "res_nogo_138a_nonlocal_pole_and_lensing_collapse",
    ):
        assert p1[key] == 1, f"Pillar 1 symbolic identity failed: {key}"
    assert p1["nonlocal_gamma_vs_mu_formula"] == "2*mu_target - 1"

    p2 = res["pillar2_luminal_gw_and_quadrupole_ibp_bu"]
    for key in (
        "res_gw_bg",
        "res_gw_crossterm_zero",
        "res_gw_luminal_kinetic",
        "res_flrw_invs_and_timelike_I3",
        "res_friedmann_minisuperspace",
        "res_nogo_138a_perturbed_flrw_hubble_floor",
        "res_quadrupole_9_2_ibp",
    ):
        assert p2[key] == 1, f"Pillar 2 symbolic identity failed: {key}"
    assert p2["q2_sym_exact"] == "69/100"
    assert max(p2["gl_analytic_errs"]) < 1e-13
    assert abs(p2["friedmann_h2_shift_y1e10_bu"]) < 1e-8

    p3 = res["pillar3_3grid_aqual_efe_bvp_bu"]
    assert p3["passed"]
    assert p3["monotone_aqual"]
    assert p3["monotone_qumond"]
    assert p3["qumond_lt_aqual_n2"]
    for nkey, rec in p3["aqual_records"].items():
        assert rec["max_res"] < 1e-10, f"{nkey}: max_res={rec['max_res']}"
        assert rec["p_aqual"] >= 1.85, f"{nkey}: p_aqual={rec['p_aqual']}"

    p4 = res["pillar4_quarantined_cassini_efe_and_gw"]
    assert p4["passed"]
    assert p4["relativistic_closure"]["cgw_frac_dev"] == 0.0
    assert p4["relativistic_closure"]["gamma_ppn_slip_vec_10au"] < 1e-15
    assert 5.0e10 < p4["relativistic_closure"]["y_flrw_zstar_planck18"] < 6.5e10
    assert abs(p4["relativistic_closure"]["friedmann_h2_shift_zstar_planck18"]) < 3.0e-10
    assert p4["relativistic_closure"]["mu_eff_hubble_floor_z0"] > 0.995
    assert 36.0 < p4["blanchet_novak_2011_crosscheck"]["Q2_aqual_n1_e27"] < 42.0
    assert 20.5 < p4["blanchet_novak_2011_crosscheck"]["Q2_aqual_n2_e27"] < 24.5
    assert p4["sharpness_scan"]["n2"]["hees2014_sigma_aqual"] > 5.0
    assert abs(p4["sharpness_scan"]["n5"]["hees2014_sigma_aqual"]) < 1.5
    assert abs(p4["sharpness_scan"]["n8"]["hees2014_sigma_aqual"]) < 0.6

    # Verify Lean 4 §69 declaration, zero sorry, and #print axioms lock in VPFTCore.lean
    project_root = Path(__file__).resolve().parents[1]
    lean_path = project_root / "formal" / "VPFTCore.lean"
    lean_text = lean_path.read_text(encoding="utf-8")
    assert f"theorem {_LEAN_THEOREM_NAME}" in lean_text
    assert f"#print axioms {_LEAN_THEOREM_NAME}" in lean_text
    sec69_block = lean_text.split("## Section 69")[1]
    assert "sorry" not in sec69_block

    # Verify live ProofDAG invariants: POSTULATE_EFT == 6 and L8.1.14 == CERTIFIED_BU
    dag = ProofDAG.load_workspace_dag(project_root)
    eval_res = dag.evaluate_all()
    assert sum(1 for n in dag.nodes.values() if n["local_status"] == "POSTULATE_EFT") == 6
    assert (
        eval_res[
            "L8.1.14_COVARIANT_TELEPARALLEL_DIELECTRIC_LENSING_GW_CLOSURE_METRIC_NONLOCAL_NOGOS_AND_CASSINI_EFE_QUADRUPOLE_AUDIT"
        ].effective_status
        == "CERTIFIED_BU"
    )


@pytest.mark.slow
def test_round87_l8114_full_3grid_teleparallel_and_cassini_efe_quadrupole_closure() -> None:
    """Full 3-grid ((32,16),(64,32),(128,64)) 2D axisymmetric nonlinear AQUAL-EFE BVP +
    ((80,40),(160,80),(320,160)) QUMOND + full sharpness scan n in {1,2,3,4,5,8} +
    offline Lean 4 §69 [propext] compilation verification."""
    res = verify_l8114_covariant_teleparallel_dielectric_lensing_gw_and_cassini_efe_quadrupole(
        quick=False
    )
    assert res["all_passed"], f"Round 87 full verification failed: {res}"

    p3 = res["pillar3_3grid_aqual_efe_bvp_bu"]
    assert p3["aqual_grids"] == [[32, 16], [64, 32], [128, 64]]
    assert p3["qumond_grids"] == [[80, 40], [160, 80], [320, 160]]
    for nkey, rec in p3["aqual_records"].items():
        assert rec["max_res"] < 1e-11, f"{nkey}: max_res={rec['max_res']}"
        assert rec["p_aqual"] >= 2.0, f"{nkey}: p_aqual={rec['p_aqual']}"
        assert rec["rel_diff_prof_ibp"] < 0.01, f"{nkey}: rel_diff={rec['rel_diff_prof_ibp']}"

    p4 = res["pillar4_quarantined_cassini_efe_and_gw"]
    scan = p4["sharpness_scan"]
    assert set(scan.keys()) == {"n1", "n2", "n3", "n4", "n5", "n8"}
    assert 39.5 < scan["n1"]["Q2_aqual_e27"] < 41.5
    assert 19.0 < scan["n2"]["Q2_aqual_e27"] < 20.5
    assert 17.5 < scan["n2"]["Q2_qumond_e27"] < 19.0
    assert 9.8 < scan["n3"]["Q2_aqual_e27"] < 11.2
    assert 5.5 < scan["n4"]["Q2_aqual_e27"] < 6.8
    assert 3.2 < scan["n5"]["Q2_aqual_e27"] < 4.5
    assert 1.1 < scan["n8"]["Q2_aqual_e27"] < 2.0
    assert p4["vpft_solar_system_efe"]["n1_over_n2_reduction_factor"] > 2.0

    # Verify Lean 4 compilation produces strictly [propext], zero compiler warnings, zero sorryAx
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
    assert proc.returncode == 0, f"Lean 4 failed: {proc.stderr}\n{proc.stdout}"
    m_ax = re.search(
        rf"'{re.escape(_LEAN_THEOREM_NAME)}'\s+depends on axioms:\s*\[([^\]]*)\]",
        proc.stdout,
    )
    assert m_ax is not None, f"Missing #print axioms output for {_LEAN_THEOREM_NAME}"
    ax_tokens = {tok.strip() for tok in m_ax.group(1).split(",") if tok.strip()}
    assert ax_tokens == {"propext"}, f"Unexpected axioms for {_LEAN_THEOREM_NAME}: {ax_tokens}"
    assert "warning" not in proc.stdout.lower()
    assert "sorryAx" not in proc.stdout
