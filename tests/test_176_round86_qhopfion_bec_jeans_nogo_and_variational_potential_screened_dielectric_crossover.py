"""Pytest verification suite for Round 86 (Derivation #2 — Bridge #1 Closure, L8.1.13):
Three-Way Microscopic Q-Hopfion / AQUAL No-Go Theorem (NG-IV.137a/b/c) &
Variational Finite-Capacity Potential-Screened Dielectric Susceptibility Crossover.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from pft5.dag_round86_qhopfion_bec_jeans_nogo_and_variational_potential_screened_dielectric_crossover import (
    verify_l8113_qhopfion_bec_jeans_nogo_and_variational_potential_screened_dielectric_crossover,
)
from pft5.proof_dag_engine import ProofDAG


_LEAN_THEOREM_NAME = (
    "qhopfion_aqual_stiffness_108_uniform_ellipticity_self_screening_"
    "and_jeans_redshift_inversion_witness_identities"
)


def test_round86_fast_algebraic_and_lean4_smoke() -> None:
    """Fast smoke (< 4s): AST dual-track quarantine, exact SymPy Pillars 1-2,
    quick 3-grid variational BVP Pillar 3, quarantined Pillar 4, and Lean 4 §68 lock."""
    res = verify_l8113_qhopfion_bec_jeans_nogo_and_variational_potential_screened_dielectric_crossover(
        quick=True
    )
    assert res["all_passed"], f"Round 86 quick verification failed: {res}"

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"]
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []

    p1 = res["pillar1_three_way_nogos_bu"]
    assert p1["u_over_rhocrit_c2"] == "1/108"
    assert p1["res_108"] == 1
    assert p1["res_pi_vir"] == 1
    assert p1["res_bec_scaling_fixed_rho"] == 1
    assert p1["res_bec_scaling_fixed_n"] == 1
    assert abs(p1["bec_10dec_suppression_fixed_rho"] - 1e-40) < 1e-54
    assert p1["res_jeans_adiab"] == 1
    assert p1["res_jeans_const"] == 1
    assert p1["res_jeans_flip"] == 1
    assert abs(p1["bu_a100_adiab_ratio"] - 0.1) < 1e-15
    assert abs(p1["bu_a100_const_ratio"] - 10.0) < 1e-15
    assert p1["pressure_inversion_ratio_bu"] > 5.0

    p2 = res["pillar2_variational_action_bu"]
    for key in (
        "res_Fp",
        "res_dFp",
        "res_mu",
        "res_mu_limits",
        "res_ellip",
        "res_small_series",
        "res_asinh_log_identity",
        "res_large_series",
        "res_radial_el_pde",
        "res_S_prime_p2_p4",
    ):
        assert p2[key] == 1, f"Pillar 2 symbolic identity failed: {key}"
    assert p2["asymp_rel_err_x100"] < 1e-12

    p3 = res["pillar3_3grid_bvp_bu"]
    assert p3["passed"]
    assert p3["monotone_screening_ok"]
    assert p3["crossover_monotone"]
    for case_key, rec in p3["conv_records"].items():
        assert 1.85 <= rec["p_ph"] <= 2.20, f"{case_key}: p_ph={rec['p_ph']}"
        assert 1.85 <= rec["p_g"] <= 2.20, f"{case_key}: p_g={rec['p_g']}"
        assert rec["final_diff"] < 1e-10

    p4 = res["pillar4_quarantined_nine_decade"]
    assert p4["passed"]
    assert p4["nogo_137a"]["N_bec_occ"] < 1e-30
    assert p4["nogo_137a"]["l_mfp_Mpc"] > 500.0
    assert p4["nogo_137b"]["kJeq_for_1Mpc_invMpc"] < 0.05
    assert p4["nogo_137c"]["potential_gap_factor"] > 5.0
    assert p4["cassini_10au"]["dg_tot_SI"] < 1e-15
    assert p4["xcop_11_clusters"]["unscreened"]["med_500_hse_pct"] > 60.0
    assert abs(p4["xcop_11_clusters"]["phi_4F_p4"]["med_500_hse_pct"]) < 3.0
    assert abs(p4["xcop_11_clusters"]["phi_4F_p4"]["med_200_hse_pct"]) < 5.0
    assert p4["xcop_11_clusters"]["phi_4F_p4"]["max_bvp_diff"] < 1e-10
    assert p4["xrism_max_bvp_diff"] < 1e-10

    # Verify Lean 4 §68 declaration, zero sorry, and #print axioms lock in VPFTCore.lean
    project_root = Path(__file__).resolve().parents[1]
    lean_path = project_root / "formal" / "VPFTCore.lean"
    lean_text = lean_path.read_text(encoding="utf-8")
    assert f"theorem {_LEAN_THEOREM_NAME}" in lean_text
    assert f"#print axioms {_LEAN_THEOREM_NAME}" in lean_text
    sec68_block = lean_text.split("## Section 68")[1]
    assert "sorry" not in sec68_block

    # Verify live ProofDAG invariants: POSTULATE_EFT == 6 and L8.1.13 == CERTIFIED_BU
    dag = ProofDAG.load_workspace_dag(project_root)
    eval_res = dag.evaluate_all()
    assert sum(1 for n in dag.nodes.values() if n["local_status"] == "POSTULATE_EFT") == 6
    assert (
        eval_res[
            "L8.1.13_QHOPFION_BEC_FREE_STREAMING_PRESSURE_NOGOS_AND_VARIATIONAL_POTENTIAL_SCREENED_DIELECTRIC_CROSSOVER_CLOSURE"
        ].effective_status
        == "CERTIFIED_BU"
    )


@pytest.mark.slow
def test_round86_l8113_full_3grid_variational_dielectric_crossover_closure() -> None:
    """Full 3-grid (150,300,600) 1D variational BVP + full (20^2,40^2,80^2) 3-galaxy
    2D axisymmetric SPARC variational BVP + 11-cluster X-COP & KiDS-1000 closure
    + offline Lean 4 §68 [propext] verification."""
    res = verify_l8113_qhopfion_bec_jeans_nogo_and_variational_potential_screened_dielectric_crossover(
        quick=False
    )
    assert res["all_passed"], f"Round 86 full verification failed: {res}"

    p3 = res["pillar3_3grid_bvp_bu"]
    assert p3["grids"] == [150, 300, 600]
    for case_key, rec in p3["conv_records"].items():
        assert 1.90 <= rec["p_ph"] <= 2.15, f"{case_key}: p_ph={rec['p_ph']}"
        assert 1.90 <= rec["p_g"] <= 2.15, f"{case_key}: p_g={rec['p_g']}"
        assert rec["final_diff"] < 1e-11

    p4 = res["pillar4_quarantined_nine_decade"]
    sparc = p4["sparc_2d_bvp"]
    assert sparc["n_grid_top"] == 80
    for gal, p_ord in sparc["p_orders_or_diff"].items():
        assert 1.80 <= p_ord <= 2.30, f"SPARC 2D BVP convergence out of range for {gal}: {p_ord}"
    assert sparc["rms_4F_p4_pct"] < 6.80
    assert sparc["rms_KZ_p4_pct"] < 6.80
    assert abs(sparc["rms_4F_p4_pct"] - sparc["rms_unscreened_pct"]) < 0.20

    kids = p4["kids1000_1mpc"]
    assert kids["ltg_1000"]["chi2_stat_per_bin"] < 0.50
    assert abs(kids["ltg_1000"]["chi2_stat_per_bin"] - 0.434745) < 1e-4
    assert abs(kids["all_1000"]["chi2_tot_per_bin"] - 1.119402) < 1e-4
    assert kids["flatness_ratio_800_100"] > 0.995

    xcop = p4["xcop_11_clusters"]
    assert xcop["phi_4F_p4"]["max_S_cl"] < 0.01
    assert xcop["phi_4F_p4"]["max_bvp_diff"] < 1e-10
    assert abs(xcop["phi_4F_p4"]["med_500_hse_pct"]) < 2.5
    assert abs(xcop["phi_4F_p4"]["med_200_hse_pct"]) < 5.0
    assert xcop["phi_4F_p4"]["rms_500_hse_pct"] < 9.5
    assert xcop["phi_4F_p4"]["rms_200_hse_pct"] < 15.0
    assert p4["xrism_max_bvp_diff"] < 1e-10

    # Verify Lean 4 compilation produces strictly [propext], zero warnings, zero sorryAx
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
        timeout=120,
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
