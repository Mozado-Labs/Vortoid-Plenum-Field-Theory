"""Tests for Round 82 (`L8.1.11` `CERTIFIED_BU`, Run #1 Cosmology 2025-2026 Confrontation:
Kalb-Ramond Stiff-Kination (`w_KR === +1`) Reheating Shift Theorem on Starobinsky
Crystallization Inflation (`NG-IV.133a`) vs. ACT DR6, Non-SUSY Composite 4-Form Scale &
Two-Fluid NEC-Compliant Thawing Bound (`NG-IV.133b`) vs. 15-Observable DESI DR2 Table IV
(13 Correlated BAO) + 2 Compressed CMB, and `O_h` / `SO(3)`-Haar Polycrystalline Cosmic
Birefringence vs. SPT-3G / ACT DR6, Core Lean 4 §64).
"""
from __future__ import annotations

from pathlib import Path
import pytest

from pft5.dag_round82_kr_kination_starobinsky_ns_nonsusy_4form_desi_dr2_and_birefringence import (
    verify_round82_fast_smoke,
    verify_round82_l8111_cosmo_2025_confrontation,
)
from pft5.proof_dag_engine import ProofDAG

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_round82_fast_algebraic_and_lean4_smoke() -> None:
    res = verify_round82_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 66
    assert res.p1_staro_pot_ok is True
    assert res.p1_dn_sympy_ok is True
    assert 0.958 < res.p1_ns_ode_51 < 0.964
    assert 0.970 < res.p1_ns_ode_68p5 < 0.974
    assert res.p2_twofluid_sympy_ok is True
    assert res.p2_z_ph_ok is True
    assert res.p2_min_weff_fine >= -1.0 - 1.0e-15
    assert res.p2_nec_h_ceiling_ok is True
    assert res.p3_parity_even_ok is True
    assert res.p3_haar_mean_ok is True
    assert -0.56 < res.p3_rw_slope < -0.44

    # Live ProofDAG invariant verification: L8.1.11 CERTIFIED_BU linked into L8.9.2, POSTULATE_EFT == 6
    dag = ProofDAG.load_workspace_dag(PROJECT_ROOT)
    evals = dag.evaluate_all()
    post_nodes = sorted(nid for nid, n in dag.nodes.items() if n.get("local_status") == "POSTULATE_EFT")
    assert len(post_nodes) == 6
    l8111_id = (
        "L8.1.11_KALB_RAMOND_KINATION_STAROBINSKY_NS_SHIFT_NONSUSY_4FORM_NEC_THAWING_BOUND_AND_POLYCRYSTAL_BIREFRINGENCE_CLOSURE"
    )
    assert evals[l8111_id].effective_status == "CERTIFIED_BU"
    assert l8111_id in dag.nodes["L8.9.2_OPEN_3D_VOID_COSMO"]["depends_on"]
    assert evals["L8.9.2_OPEN_3D_VOID_COSMO"].effective_status == "CONDITIONAL_EFT"


@pytest.mark.slow
def test_round82_l8111_cosmo_2025_confrontation() -> None:
    res = verify_round82_l8111_cosmo_2025_confrontation(check_lean_compile=True)
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.nogo_ids_closed == ("NG-IV.133a", "NG-IV.133b")
    assert res.lean_compiled is True
    assert res.lean_propext_only is True
    assert res.lean_zero_warnings is True
    assert res.lean_axiom_print_count >= 66
    assert res.p1_dn_sympy_ok is True
    assert 3.90 < res.p1_p_kg_rk4 < 4.15
    assert 0.958 < res.p1_ns_ode_51 < 0.964
    assert 0.968 < res.p1_ns_ode_65 < 0.972
    assert 0.970 < res.p1_ns_ode_68p5 < 0.974
    assert 0.0020 < res.p1_r_ode_68p5 < 0.0027
    assert res.p2_twofluid_sympy_ok is True
    assert res.p2_z_ph_ok is True
    assert 3.90 < res.p2_p_4f_rk4 < 4.15
    assert res.p2_min_weff_fine >= -1.0 - 1.0e-15
    assert res.p2_wall_early_fine < 1.0e-13
    assert res.p2_nec_h_ceiling_ok is True
    assert res.p3_parity_even_ok is True
    assert res.p3_haar_mean_ok is True
    assert -0.56 < res.p3_rw_slope < -0.44
    assert res.p3_mean_consistent_zero is True
    assert res.p4_pull_w0 < -3.3
    assert 5.0e6 < res.p4_t_dom_pgw_floor_gev < 1.2e7
    assert 0.968 < res.p4_ns_kr_1e8 < 0.9695
    assert -1.80 < res.p4_pull_kr_1e8 < -1.50
    assert res.p4_dneff_pgw_1e8 < 0.02
    assert 0.968 < res.p4_ns_kr_pgw < 0.9695
    assert -1.70 < res.p4_pull_kr_pgw < -1.50
    assert 0.0025 < res.p4_r_kr_pgw < 0.0031
    assert abs(res.p4_dneff_pgw_floor - 0.17) < 1.0e-5
    assert res.p4_dneff_pgw_few > 1.0e3
    assert res.p4_dneff_pgw_50mev > 1.0e9
    assert res.p4_dneff_kr_50mev < 0.02
    assert res.p4_nonsusy_de_enclosed is True
    assert res.p4_th100_planck_err < 1.5e-3
    assert res.p4_grain4f_bao_06 < 12.0
    assert 2.0 < res.p4_grain4f_cmb_06 < 3.0
    assert res.p4_grain4f_tot_06 <= res.p4_lcdm_tot_06 + 1.0e-6
    assert res.p4_grain4f_chi2_dof_06 < 1.25
    assert res.p4_grain4f_tot_06 < res.p4_grain4f_tot_10 < res.p4_grain4f_tot_14
    assert res.p4_grain4f_w0_06 >= -1.0
    assert res.p4_grain4f_wa_06 <= 0.0
    assert res.p4_cpl_w_z1_06 < -1.15
    assert res.p4_c2_casimir > 1.0e4
    assert res.p4_dphi_1dom_rad < 1.0e-60
    assert res.p4_a_cb_vpft_rad2 < 1.0e-85
