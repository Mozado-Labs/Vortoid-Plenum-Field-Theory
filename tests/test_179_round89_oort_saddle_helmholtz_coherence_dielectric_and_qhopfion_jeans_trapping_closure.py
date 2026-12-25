"""Pytest verification suite for Round 89 (Track A Step A3 — P1b + P1c, L8.1.15):
Oort-Saddle Local-mu(x) No-Go (NG-IV.140a), 2nd-Order 4-Field Conservative
Helmholtz-QUMOND Coherence-Scale Dielectric Action (4-Decade Clean Window
0.025-250 pc), and Logarithmic-Potential Boltzmann-Jeans Trapping Bifurcation
(NG-IV.140b) with Zero-New-Constant Grain-Wall Late Non-Adiabatic Q-Hopfion
Clustering Closure Across CMB, DESI Lya, SPARC, KiDS-1000, & 11 X-COP Clusters.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from pft5.dag_round89_oort_saddle_helmholtz_coherence_dielectric_and_qhopfion_jeans_trapping_closure import (
    verify_l8115_fast_smoke,
    verify_l8115_oort_saddle_helmholtz_coherence_and_jeans_trapping,
)
from pft5.proof_dag_engine import ProofDAG


_LEAN_THEOREM_NAME = (
    "oort_saddle_field_cancellation_helmholtz_yukawa_positivity_"
    "and_jeans_trapping_witness_identities"
)

_NODE_ID = (
    "L8.1.15_OORT_SADDLE_LOCAL_MU_NOGO_HELMHOLTZ_COHERENCE_DIELECTRIC_ACTION_"
    "AND_LOG_POTENTIAL_JEANS_TRAPPING_BIFURCATION_CLOSURE"
)


def test_round89_fast_algebraic_and_lean4_smoke() -> None:
    """Fast Tier-2 smoke (< 2s): AST dual-track quarantine (16 pure-BU functions),
    1D 4th-order Numerov Helmholtz BVP match to 49/90, quadrupole suppression, exact
    zero late-nonadiabatic CMB shift, Lean 4 §71 lock, and live ProofDAG invariants."""
    res = verify_l8115_fast_smoke()
    assert res["all_passed"], f"Round 89 fast smoke failed: {res}"

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"]
    assert qa["pure_bu_functions_audited"] == 16
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []

    p1n = res["pillar1_fast_numeric_bu"]
    assert p1n["passed"]
    assert p1n["err_49_90_n960"] < 1e-6
    assert p1n["q2_lam0_over_lam2"] > 60.0
    assert p1n["cmb_shift_late_nonadiab"] == 0.0
    assert res["lean_sec71_present"]

    # Verify Lean 4 §71 declaration, zero sorry, and #print axioms lock in VPFTCore.lean
    project_root = Path(__file__).resolve().parents[1]
    lean_path = project_root / "formal" / "VPFTCore.lean"
    lean_text = lean_path.read_text(encoding="utf-8")
    assert f"theorem {_LEAN_THEOREM_NAME}" in lean_text
    assert f"#print axioms {_LEAN_THEOREM_NAME}" in lean_text
    sec71_block = lean_text.split("## Section 71")[1]
    assert "sorry" not in sec71_block

    # Verify live ProofDAG invariants: POSTULATE_EFT == 6 and L8.1.15 == CERTIFIED_BU
    dag = ProofDAG.load_workspace_dag(project_root)
    eval_res = dag.evaluate_all()
    assert sum(1 for n in dag.nodes.values() if n["local_status"] == "POSTULATE_EFT") == 6
    assert eval_res[_NODE_ID].effective_status == "CERTIFIED_BU"


@pytest.mark.slow
def test_round89_l8115_full_3grid_helmholtz_coherence_and_jeans_trapping_closure() -> None:
    """Full Round 89 verification: Guard 0 AST quarantine, exact 0-res SymPy proofs
    (Oort saddle, Legendre Q_VPFT, 4-field Helmholtz-QUMOND EL & (2,2) inertia, 3-way
    Yukawa-Bessel l=2 kernel 49/90, beta_trap=3 bifurcation), 3-grid 4th-order Numerov
    & 2D GL Helmholtz convergence, 3-grid RK4 Jeans growth, quarantined Pillar 4
    (NG-IV.140a/b, 4-decade l_coh window, P1c 9-decade closure), and Lean 4 §71 [propext]."""
    res = verify_l8115_oort_saddle_helmholtz_coherence_and_jeans_trapping(quick=False)
    assert res["all_passed"], f"Round 89 full verification failed: {res}"

    p1 = res["pillar1_oort_helmholtz_jeans_sympy_bu"]
    assert p1["passed"]
    for key in (
        "res_oort_saddle",
        "res_legendre_qumond",
        "res_4field_el",
        "res_yukawa_bessel_3way",
        "res_jeans_bifurcation",
    ):
        assert p1[key] == 1, f"Pillar 1 SymPy identity failed: {key}"
    assert p1["sylvester_4field_inertia"] == [2, 2]
    assert p1["q2_exact_49_90"] == "49/90"

    p2 = res["pillar2_dimless_oort_nogo_and_helmholtz_3grid_bu"]
    assert p2["passed"]
    assert 3.80 <= p2["p_fd_23"] <= 4.10
    assert p2["fd_errs"][-1] < 1e-7
    assert p2["max_fine_drift"] < 1e-4
    assert p2["lam_records"]["lam_1.0"]["fine_rel_drift"] < 1e-11
    assert p2["suppression_lam5"] > 250.0
    assert 1.85 <= p2["p_mono_c2"] <= 2.15
    assert p2["mono_c2_fine_drift"] < 1e-3
    assert p2["mono_origin_r0p02"] < 1e-4
    assert p2["oort_saddle_floor_frac"] > 0.30
    assert p2["helm_lam2_frac"] < 0.015

    p3 = res["pillar3_dimless_jeans_trapping_and_growth_3grid_bu"]
    assert p3["passed"]
    assert 3.80 <= p3["p_rk4"] <= 4.20
    assert p3["k_scan"]["k_6000"]["late_shift_star"] == 0.0
    assert p3["k_scan"]["k_6000"]["late_shift_mid"] == 0.0
    assert p3["k_scan"]["k_6000"]["wdm_over_cold_today"] < 1e-3
    assert p3["trapping_jump_ratio"] > 100.0

    p4 = res["pillar4_quarantined_coherence_and_clustering"]
    assert p4["passed"]
    assert p4["no_local_passes_both"]
    assert len(p4["local_pareto_nogo_140a"]) == 9
    assert p4["oort_and_grain_scales"]["c2_1pc_rel_drift"] < 1e-4
    assert p4["oort_and_grain_scales"]["dg_sat_10au_helm_si"] < 1e-16
    assert 1.70 <= p4["sparc_helm_3grid_ddo500"]["p_sparc_helm_ddo500"] <= 2.40
    assert p4["sparc_helm_3grid_ddo500"]["fine_rel_drift"] < 0.015
    hw = p4["helmholtz_window_scan"]
    assert abs(hw["l_0.03pc"]["hees2014_sigma"]) < 1.0
    assert abs(hw["l_0.03pc"]["desmond_hees_sigma"]) < 1.0
    assert hw["l_0pc"]["sparc_12pt_rms_pct"] < 6.5
    assert hw["l_1pc"]["sparc_12pt_rms_pct"] < 6.5
    assert hw["l_20pc"]["sparc_12pt_rms_pct"] < 6.5
    assert hw["l_100pc"]["sparc_12pt_rms_pct"] < 6.5
    assert hw["l_1000pc"]["sparc_12pt_rms_pct"] > 9.0

    p1c = p4["p1c_grain_wall_jeans"]
    assert p1c["cmb_zstar_shift"] == 0.0
    assert p1c["lya_z233_shift"] == 0.0
    assert p1c["beta_trap_gal_max_cross"] < 0.40
    assert p1c["beta_trap_gal_max_today"] < 2.0
    assert p1c["sparc_dm_frac_20kpc_4F"] < 1e-3
    assert p1c["kids_dm_frac_800kpc_4F"] < 0.55
    assert p1c["kids_ltg_4F"]["chi2_stat_per_bin"] < 0.50
    assert p1c["kids_ltg_cold_nogo140b"]["chi2_stat_per_bin"] > 50.0
    assert abs(p1c["xcop_11_thermal_variational"]["med_200_hse_pct"]) < 5.0
    assert p1c["xcop_11_thermal_variational"]["max_bvp_diff"] < 1e-10
    assert 1.70 <= p1c["xcop_11_thermal_variational"]["p_xcop_cored_a1795"] <= 2.30

    # Verify offline Lean 4 §71 compilation produces strictly [propext], zero sorryAx/Classical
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
    m_ax = re.search(
        rf"'{re.escape(_LEAN_THEOREM_NAME)}'\s+depends on axioms:\s*\[([^\]]*)\]",
        proc.stdout,
    )
    assert m_ax is not None, f"Missing #print axioms line for {_LEAN_THEOREM_NAME}"
    ax_tokens = {tok.strip() for tok in m_ax.group(1).split(",") if tok.strip()}
    assert ax_tokens == {"propext"}, f"Forbidden axioms in Lean §71: {ax_tokens}"
