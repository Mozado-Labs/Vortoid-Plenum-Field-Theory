"""Targeted pytest verification suite for L8.1.17 (Round 94, Track C Step C2):
First-Principles Dim-6 Witten-Veneziano 4-Form Portal Constant c_4 (NG-IV.145a),
Microscopic Grain-Wall Q_H* -> Q_H Relaxation Rate Gamma(z)/H(z) Across z_cross = 1.28
(NG-IV.145b), & First-Order 4-Field Yukawa-Filtered Seam-Compliance Variational
Derivation of Potential Screening S(w) = 1/(1 + w^p) (NG-IV.145c) + Cluster-Infalling
Spiral Galaxy Quenching (Core Lean 4 §76).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from pft5.dag_round94_four_form_wv_portal_grain_wall_kinetic_jeans_and_seam_compliance_screening_closure import (
    verify_l8117_fast_smoke,
    verify_l8117_full_closure,
)

_LEAN4_SEC76_THEOREM = (
    "four_form_witten_veneziano_portal_grain_wall_kinetic_window_"
    "and_seam_compliance_screening_witness_identities"
)


def test_round94_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) Guard 0 AST quarantine, Core Lean 4 §76 presence, pure-BU seam-compliance
    square completion, and pure-BU kinetic-Jeans & 4-field Yukawa BVP smoke test."""
    res = verify_l8117_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["pure_bu_function_count"] >= 14
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []

    lc = res["lean_sec76"]
    assert lc["present"] is True
    assert lc["has_sec76"] is True
    assert lc["has_decl"] is True
    assert lc["has_print"] is True
    assert lc["has_sorry"] is False
    assert lc["n_print_axioms"] >= 78

    assert res["sq_err"] < 1.0e-14
    assert res["arr_mid_shift"] < 1.0e-9
    assert res["arr_today_ratio"] < 0.45
    assert res["bvp_smoke"]["final_diff"] < 1.0e-11
    assert res["smoke_math_ok"] is True


@pytest.mark.slow
def test_round94_l8117_full_3grid_four_form_portal_kinetic_jeans_and_seam_compliance_closure() -> None:
    """Full 4-Pillar 3-grid verification + live offline Core Lean 4 §76 [propext] check for L8.1.17."""
    res = verify_l8117_full_closure(quick=False)
    assert res["all_passed"] is True

    # Guard 0 & Pillar 1 (5/5 exact 0-residual SymPy theorems)
    assert res["quarantine_audit"]["quarantine_passed"] is True
    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["s1a_tegr_torsion_flrw"]["passed"] is True
    assert p1["s1b_wv_portal_loop_nogo"]["passed"] is True
    assert p1["s1c_kinetic_moment_window"]["passed"] is True
    assert p1["s1d_4field_yukawa_seam"]["passed"] is True
    assert p1["s1d_4field_yukawa_seam"]["el_phi_ok"] is True
    assert p1["s1d_4field_yukawa_seam"]["sylvester_inertia"] == (1, 2)
    assert p1["s1e_exponent_gpol_nogo"]["passed"] is True

    # Pillar 2 (Pure-BU 3-grid RK4 kinetic-Jeans ODE)
    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["rk_grids"] == [200, 400, 800]
    assert 3.85 <= p2["p_kin_rk4"] <= 4.15
    assert p2["early_W_today"] < 1.0e-5
    assert p2["slow_mid_shift"] > 0.85
    assert p2["arr_star_shift"] < 1.0e-14
    assert p2["arr_mid_shift"] < 1.0e-9

    # Pillar 3 (Pure-BU 3-grid 4-field Yukawa seam-compliance BVP)
    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["bvp_grids"] == [160, 320, 640]
    assert 1.85 <= p3["p_4field_ph"] <= 2.25
    assert 1.85 <= p3["p_4field_g"] <= 2.25
    assert p3["fine_diff"] < 1.0e-11
    assert p3["largeL_rel_diff"] < 5.0e-3
    assert p3["gal_unfilt_supercl_s"] < 0.02
    assert p3["gal_yuk_supercl_s"] > 0.99
    assert p3["cl_goodL_s"] < 0.02
    assert p3["cl_shortL_s"] > 0.80

    # Pillar 4 (Quarantined physical confrontation: 4A, 4B, 4C)
    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["p4a_wv_portal"]["passed"] is True
    assert p4["p4a_wv_portal"]["loop_M_A_ew"]["lam_th0_mev"] < 0.12
    assert p4["p4a_wv_portal"]["loop_ds_M_A_ew"]["lam_th0_mev"] < 0.16
    assert p4["p4b_grain_wall_kinetics"]["passed"] is True
    assert 3.85 <= p4["p4b_grain_wall_kinetics"]["p_phys_rk4"] <= 4.15
    assert p4["p4b_grain_wall_kinetics"]["gamma_seam_hit_over_H_pre"] > 1.0e25
    assert p4["p4b_grain_wall_kinetics"]["gamma_seam_hit_over_H_lower"] > 1.0e23
    assert p4["p4b_grain_wall_kinetics"]["kin_modes"]["arrhenius_gated"]["kids_ltg_chi2_stat_4"] < 0.35
    assert p4["p4c_yukawa_supercluster_and_cluster_spirals"]["passed"] is True
    assert p4["p4c_yukawa_supercluster_and_cluster_spirals"]["a1795_helm_s4_500_goodL"] < 0.02
    assert p4["p4c_yukawa_supercluster_and_cluster_spirals"]["a1795_helm_s4_200_goodL"] < 0.05
    assert p4["p4c_yukawa_supercluster_and_cluster_spirals"]["a1795_helm_s4_200_shortL"] > 0.999
    assert 1.75 <= p4["p4c_yukawa_supercluster_and_cluster_spirals"]["p_2d_cl_sparc"] <= 2.35

    # Live offline Core Lean 4 §76 compilation check
    lean_candidates = [
        *([Path(w)] if (w := shutil.which("lean")) else []),
        Path.home() / ".elan" / "bin" / "lean",
        Path.home() / ".elan" / "bin" / "lean.exe",
        *(
            [Path(u) / ".elan" / "bin" / "lean.exe"]
            if (u := os.environ.get("USERPROFILE"))
            else []
        ),
    ]
    lean_exe = next((p for p in lean_candidates if p.is_file()), None)
    lean_file = Path(__file__).resolve().parents[1] / "formal" / "VPFTCore.lean"
    assert lean_exe is not None, f"Expected lean binary in {[str(p) for p in lean_candidates]}"
    proc = subprocess.run(
        [str(lean_exe), str(lean_file)],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert proc.returncode == 0, f"lean failed:\n{proc.stdout}\n{proc.stderr}"
    m_ax = re.search(
        rf"'{re.escape(_LEAN4_SEC76_THEOREM)}'\s+depends on axioms:\s*\[([^\]]*)\]",
        proc.stdout,
        re.DOTALL,
    )
    assert m_ax is not None, f"Missing #print axioms output for {_LEAN4_SEC76_THEOREM}"
    ax_tokens = {tok.strip() for tok in m_ax.group(1).split(",") if tok.strip()}
    assert ax_tokens == {"propext"}, f"Unexpected axioms for {_LEAN4_SEC76_THEOREM}: {ax_tokens}"
