"""Tests for Pillar 108: Sweep Engine v1.3 Upgrades & Round 16 QM Bridge / Non-Abelian & EW Gauge Closures
(L6.3.3, L6.2.3, L5.3.5, L5.3.6, L0.4.6 + NG-IV.40..NG-IV.43)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from pft5.auto_sweep_engine import run_autonomous_sweep
from pft5.dag_round16_qm_gauge_closures import (
    verify_busch_povm_kl_relaxation_rat2_and_3d_pde_nogo,
    verify_dual_kelvin_su3_area_law_casimir_and_y_junction,
    verify_multiflux_diophantine_4form_bound_and_low_rank_nogo,
    verify_ohd_bcc_unitary_automaton_and_z2_flux_loop_car,
    verify_witten_su2_global_anomaly_and_custodial_rho,
)
from pft5.operator_bank import get_default_bank

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_auto_sweep_v1_3_bank_and_round15_memory() -> None:
    """Verify v1.3 bank (40+ ops, 33+ invariants), R15 memory exclusion, and 4 novel v1.3 frontier hits."""
    bank = get_default_bank()
    assert len(bank.list_ops()) >= 40
    assert len(bank.invariants) >= 33

    rep_novel = run_autonomous_sweep(
        profile="quick",
        max_depth=3,
        project_root=PROJECT_ROOT,
        exclude_known=True,
        known_up_to_round=15,
    )
    assert rep_novel["n_known_hits"] == 0
    assert rep_novel["n_hits"] >= 4
    kernels = {h["kernel"] for h in rep_novel["hits"]}
    for r15_k in (
        "OHD_BCC_SINGLE_TASTE_WILSON",
        "PLENUM_WEINBERG_BYPASS_CAVITATION",
        "TVOR4D_CAUSAL_SYMPLECTIC_CFL",
        "SO3_POLYCRYSTALLINE_ISOTROPIC_LIV_NOGO",
    ):
        assert r15_k not in kernels
    for r16_k in (
        "OHD_BCC_UNITARY_AUTOMATON",
        "LEVIN_WEN_3D_Z2_FERMION_CAR",
        "TKEL_SU3_CASIMIR_BARYON_Y",
        "EW_WITTEN_SU2_CUSTODIAL_LOCK",
    ):
        assert r16_k in kernels


@pytest.mark.slow
def test_l633_ohd_bcc_unitary_automaton_and_z2_flux_loop_car() -> None:
    """Verify L6.3.3 & NG-IV.40: O_h^D BCC single-taste unitary automaton + K_4 weight-3 Z_2 link-qubit CAR."""
    res = verify_ohd_bcc_unitary_automaton_and_z2_flux_loop_car()
    assert res.passed_all_assertions is True
    assert res.u_st_unitarity_op_err < 1e-15
    assert res.ohd_equivariance_err < 1e-14
    assert res.realspace_bloch_err < 1e-13
    assert res.dimer_outside_1hop_leak == 0.0
    assert abs(res.e_max_bcc - 2.0) < 1e-14
    assert abs(res.dt_max_exact - 0.5 * math.pi) < 1e-14
    assert res.p_st_local > 2.98 and res.p_st_global > 1.98 and res.p_qca_local > 2.98
    assert res.max_dirac_speed_err < 1e-6
    assert res.jw_lex_z_weights == (5, 10, 17, 26)
    assert all(w >= l * l + 1 for w, l in zip(res.jw_snake_z_weights, (2, 3, 4, 5)))
    assert res.k4_link_pauli_weight == 3
    assert res.k4_vortex_free_dim == 8
    assert res.k4_algebra_max_err < 1e-14
    assert res.k4_majorana_spec_err < 1e-14
    assert res.k4_tb_spec_err < 1e-14


@pytest.mark.slow
def test_l623_busch_povm_kl_relaxation_rat2_and_3d_pde_nogo() -> None:
    """Verify L6.2.3 & NG-IV.41: Busch POVM Born uniqueness, 3-grid KL H-theorem, & Q=2 Rat_2 FR singlet."""
    res = verify_busch_povm_kl_relaxation_rat2_and_3d_pde_nogo()
    assert res.passed_all_assertions is True
    assert res.busch_sympy_res_c2 == 0 and res.busch_sympy_res_c4 == 0
    assert res.povm_max_err_c2 < 1e-15 and res.povm_max_err_c4 < 1e-15
    assert res.ks_minimax_born_dev > 0.49
    assert res.kl_sympy_res == 0
    assert res.kl_p_l2 >= 1.95 and res.kl_p_kl >= 1.95
    assert res.kl_max_increase <= 1e-15
    assert res.kl_rate_rel_err < 1e-3
    assert res.direct_sum_dim == 8 and res.tensor_dim == 16
    assert res.max_classical_chsh <= 2.0 + 1e-12
    assert res.rat2_dof == 12
    assert res.rat2_max_q_err < 1e-12
    assert res.exchange_closure_res == 0
    assert abs(res.fr_singlet_concurrence - 1.0) < 1e-14
    assert res.tsirelson_err < 1e-14


@pytest.mark.slow
def test_l535_dual_kelvin_su3_area_law_casimir_and_y_junction() -> None:
    """Verify L5.3.5 & NG-IV.42: Dual-Kelvin SU(3)_c Weyl Haar, spatial vs (3+1)D area law, Casimir 9/4, & Y-junction."""
    res = verify_dual_kelvin_su3_area_law_casimir_and_y_junction()
    assert res.passed_all_assertions is True
    assert res.haar_norm_err_48 < 1e-15
    assert res.peter_weyl_err_48 < 1e-14
    assert res.sym_pw_res == 0
    assert res.weyl_grid_drift_trap < 1e-14
    assert res.su2_vs_su3_sym_res == 0
    assert res.tkel_cell_counts == (12, 24, 14, 2)
    assert res.sq_sq_shared_edges == 0
    assert res.ng42_sym_res == 0
    assert abs(res.ng42_exact_lim - 1.5 * math.sqrt(3.0)) < 1e-14
    assert res.ng42_ratio_1e4 > 2.4
    assert res.weak_gluon_aniso_z4 < 1e-4
    assert res.max_area_law_err < 1e-14
    assert abs(res.casimir_ratio - 2.25) < 1e-15
    assert res.diquark_c2_err < 1e-15
    assert abs(res.strong_adj_fund_ratio_1e4 - 2.0) < 0.05
    assert abs(res.weak_1plaq_adj_fund_ratio_40 - 2.25) < 0.02
    assert res.baryon_gauge_err < 1e-14
    assert abs(res.ly_over_lv_continuum - 0.5 * math.sqrt(3.0)) < 1e-14
    assert res.ly_hops_tkel == 9 and res.lv_hops_tkel == 12
    assert abs(res.ly_over_lv_discrete - 0.75) < 1e-15


@pytest.mark.slow
def test_l536_witten_su2_global_anomaly_and_custodial_rho() -> None:
    """Verify L5.3.6: Algebraic Bloch Witten SU(2)_L Pfaffian flip on Psi_OhD_BCC & custodial rho_tree === 1."""
    res = verify_witten_su2_global_anomaly_and_custodial_rho()
    assert res.passed_all_assertions is True
    assert res.n_zero_gamma == 4
    assert abs(res.doubler_gap_ab - 2.0) < 1e-12
    assert res.ug_gauge_err < 1e-14
    assert abs(res.det_ug + 1.0) < 1e-12
    assert abs(res.pf_ratio_unpert + 1.0) < 1e-13
    assert abs(res.pf_ratio_pert + 1.0) < 1e-13
    assert res.n_crossings_unpert == 1 and res.n_crossings_pert == 1
    assert res.min_nongamma_gap > 0.1
    assert res.dw_chiral_resid < 1e-3
    assert res.pert_anomaly_res == 0
    assert res.rho_tree_err == 0
    assert res.custodial_bank_err < 1e-14
    assert res.rho_triplet_err == 0
    assert 0.008 < res.drho_1loop_phys < 0.011


@pytest.mark.slow
def test_l046_multiflux_diophantine_4form_bound_and_low_rank_nogo() -> None:
    """Verify L0.4.6 & NG-IV.43: Bousso-Polchinski critical J=2, Diophantine enumeration, & VPFT J_VPFT=2 no-go."""
    res = verify_multiflux_diophantine_4form_bound_and_low_rank_nogo()
    assert res.passed_all_assertions is True
    assert res.bp_sympy_res == 0
    assert res.dn_de0_j2_res == 0
    assert res.slope_j1 > 0.35
    assert abs(res.slope_j2) < 0.05
    assert res.slope_j3 < -0.45
    assert res.slope_j4 < -0.95
    assert res.j4_e400_bp_ratio_err < 0.05
    assert abs(res.oppenheim_int_sq_floor - 0.5) < 1e-9
    assert res.n_registered_fields == 19
    assert res.j_vpft == 2
    assert res.j_min_q1 is None
    assert res.j_min_q01 > 100
    assert res.deficit_decades_j2_q001 > 115.0
