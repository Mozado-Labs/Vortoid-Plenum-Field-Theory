"""
Round 133 (`U-03a` / `L3.2.11` & `L3.2.11a_NOGO`) Test Suite:
Quenched `SU(3)_c` Cornell Static Potential, Native `2D_4*` / `T_Kel x Z_4`
Confinement, Breit-Fermi Heavy Quarkonia, & `2`-Loop `MVV/CFP80` `DGLAP` PDFs.
"""

from __future__ import annotations

from pathlib import Path
import pytest

from pft5.core_lean4_formal_proofs import verify_lean4_full_corpus_tier_audit
from pft5.dag_round133_u03a_cornell_quarkonia_dglap_closure import (
    verify_l3211_fast_smoke,
    verify_l3211_full_closure,
)

pytestmark = pytest.mark.slow


def test_round133_fast_algebraic_and_lean4_smoke() -> None:
    """Verify Guard 0 AST quarantine, Lean 4 §115 (>=123 targets), 7 SymPy proofs, & lazy import."""
    init_path = Path(__file__).resolve().parents[1] / "src" / "pft5" / "__init__.py"
    init_src = init_path.read_text(encoding="utf-8")
    assert "_round133" not in init_src
    assert "dag_round133" not in init_src

    res = verify_l3211_fast_smoke()
    assert res["guard0_quarantine"]["quarantine_clean"] is True, res["guard0_quarantine"]
    assert res["lean4_sec115_presence"]["lean_presence_passed"] is True, res["lean4_sec115_presence"]
    assert res["pillar1_symbolic"]["all_symbolic_passed"] is True, res["pillar1_symbolic"]
    assert res["pillar2_pure_bu_su3_cornell"]["pillar2_passed"] is True, res["pillar2_pure_bu_su3_cornell"]
    assert res["pillar3_pure_bu_bf_dglap"]["pillar3_passed"] is True, res["pillar3_pure_bu_bf_dglap"]
    assert res["pillar4_gpu_provenance"]["pillar4_passed"] is True, res["pillar4_gpu_provenance"]
    assert res["all_passed"] is True

    audit = verify_lean4_full_corpus_tier_audit()
    assert audit.zero_sorry_verified is True
    assert audit.compiler_returncode == 0
    assert audit.allowed_axioms_only is True
    assert audit.total_axiom_targets >= 123
    assert audit.tier1_count >= 59
    assert audit.tier2_count >= 64


def test_round133_l3211_u03a_full_quenched_su3_cornell_quarkonia_and_2loop_dglap_closure() -> None:
    """Verify complete 4-pillar L3.2.11 & L3.2.11a_NOGO closure including L4 GPU manifest."""
    res = verify_l3211_full_closure(quick=False)
    assert res["all_passed"] is True, res

    p2 = res["pillar2_pure_bu_su3_cornell"]
    assert p2["ns9_unit_err"] < 1.0e-14
    assert p2["ns9_det_err"] < 1.0e-14
    assert p2["green_poisson_err"] < 1.0e-13
    assert p2["ape_gauge_err"] < 1.0e-13
    assert p2["ape_overlap_boost"] > 1.8
    assert p2["ape_noise_reduction"] > 1.25
    assert p2["native_2d4star"]["chi22_conf"] > 0.40 > p2["native_2d4star"]["chi22_weak"] * 2.0
    assert p2["native_tkel_z4"]["chi22_conf"] > 0.30 > p2["native_tkel_z4"]["chi22_weak"] * 2.0

    p3 = res["pillar3_pure_bu_bf_dglap"]
    assert p3["p_coulomb_benchmark"] >= 3.85
    assert p3["p_cornell_1s"] >= 3.85
    assert p3["p_cornell_2s"] >= 3.85
    assert p3["p_cornell_1p"] >= 3.85
    assert p3["coulomb_collapse_ratio"] > 3.5
    assert p3["swave_cog_err"] < 1.0e-14
    assert p3["pwave_cog_err"] < 1.0e-14
    assert p3["p_rk4_dglap"] >= 3.85
    assert p3["mom_err"] < 1.0e-12
    assert p3["gls_err"] < 1.0e-12
    assert abs(p3["fg_uv"] - 16.0 / 31.0) < 0.03
    assert 0.08 <= p3["x_pivot"] <= 0.22
    assert p3["bj_slope_err"] < 1.0e-14
    assert p3["abelian_ca0_suppression"] > 2.5

    p4 = res["pillar4_gpu_provenance"]
    assert p4["pillar4_passed"] is True
    assert p4["drive_provenance"]["checkpoints_npz_sha256_verified"] is True
