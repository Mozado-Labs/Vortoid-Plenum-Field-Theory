"""Tests for Pillar 109: Sweep Engine v1.4 Upgrades & Round 17 Bulk 3D Z_2 Bosonization,
4D Real-Space Lattice SU(2) Spectral Flow, & Tier-M Closures
(L6.3.4, L5.3.7, L0.4.7, L6.1.8, L6.4.7 + NG-IV.44, NG-IV.45)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from pft5.auto_sweep_engine import run_autonomous_sweep
from pft5.dag_round17_bulk_z2_4d_su2_and_tier_m_closures import (
    verify_dispersive_hvp_wzw_anomaly_and_pion_pole_hlbl,
    verify_four_dim_lattice_su2_instanton_and_pfaffian_flow,
    verify_hd_3form_dichotomy_israel_stewart_and_beltrami_nec,
    verify_rarita_schwinger_nogo_and_pascalutsa_tjon_decoupling,
    verify_tvor_bulk_3d_nonplanar_z2_bosonization,
)
from pft5.operator_bank import get_default_bank

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_auto_sweep_v1_4_bank_and_round16_memory() -> None:
    """Verify v1.4 bank (44+ ops, 37+ invariants), R16 memory exclusion, and 4 novel v1.4 frontier hits."""
    bank = get_default_bank()
    assert len(bank.list_ops()) >= 44
    assert len(bank.invariants) >= 37

    rep_novel = run_autonomous_sweep(
        profile="quick",
        max_depth=3,
        project_root=PROJECT_ROOT,
        exclude_known=True,
        known_up_to_round=16,
    )
    assert rep_novel["n_known_hits"] == 0
    assert rep_novel["n_hits"] >= 4
    kernels = {h["kernel"] for h in rep_novel["hits"]}
    for r16_k in (
        "OHD_BCC_UNITARY_AUTOMATON",
        "LEVIN_WEN_3D_Z2_FERMION_CAR",
        "TKEL_SU3_CASIMIR_BARYON_Y",
        "EW_WITTEN_SU2_CUSTODIAL_LOCK",
    ):
        assert r16_k not in kernels
    for r17_k in (
        "TKEL_BULK_3D_Z2_BOSONIZATION",
        "LATTICE4D_SU2_REAL_INDEX_FLOW",
        "PLENUM_ISRAEL_STEWART_GHOST_FREE",
        "RARITA_SCHWINGER_PT_SPIN32_DECOUPLING",
    ):
        assert r17_k in kernels


@pytest.mark.slow
def test_l634_tvor_bulk_3d_nonplanar_z2_bosonization() -> None:
    """Verify L6.3.4: 3D periodic non-planar T_Kel(L) BKSF Z_2 bosonization & 2,048-state CAR match."""
    res = verify_tvor_bulk_3d_nonplanar_z2_bosonization()
    assert res.passed_all_assertions is True
    assert res.bank_err < 1e-13
    assert abs(res.bank_tr - 13.0) < 1e-12
    assert res.k33_n_direct_edges == 7 and res.k33_n_subdivided_paths == 2
    assert res.k33_total_edges_used == 13
    assert res.wt_b_by_L == (4, 4, 4)
    assert res.wt_a_max_by_L == (7, 7, 7)
    assert res.rank_plaq_by_L == (10, 94, 322)
    assert res.syzygy_dim_by_L == (4, 18, 56)
    assert res.rank_full_by_L == (13, 97, 325)
    assert res.n_logical_by_L == (11, 95, 323)
    assert res.bianchi_l3_verified == 54
    assert res.syzygy_l3_plus_i_verified == 56
    assert res.spin_structs_verified == 8
    assert res.spec_dim == 2048
    assert res.err_maj_ppp < 1e-12 and res.err_tb_ppp < 1e-12
    assert res.err_maj_mmm < 1e-12 and res.err_tb_mmm < 1e-12


@pytest.mark.slow
def test_l537_four_dim_lattice_su2_instanton_and_pfaffian_flow() -> None:
    """Verify L5.3.7: 4D real-space lattice SU(2) Theta^2=+I_8, BPST Q_ov=-1, & pi_4(SU(2))=Z_2 holonomy."""
    res = verify_four_dim_lattice_su2_instanton_and_pfaffian_flow()
    assert res.passed_all_assertions is True
    assert res.bank_err < 1e-15 and res.theta2_err < 1e-15
    assert res.max_imag_hw < 1e-14 and res.max_asym_hw < 1e-14
    assert res.gauge_cov_err < 1e-14
    assert 19.0 < res.bpst_s_w < 22.0
    assert 0.86 < res.m_c_crossing < 0.87
    assert res.closest_086 < 5e-3 and res.second_086 > 0.60
    assert abs(res.q_ov_m0) < 1e-12 and abs(res.q_ov_m1 + 1.0) < 1e-12
    assert res.delta_n_minus == -1
    assert abs(res.q_ov_vac) < 1e-12
    assert res.spec_gauge_err < 5e-13
    assert res.det_hol_pert_n8 == -1.0 and res.det_hol_pert_n4 == -1.0
    assert res.min_sv_pert_n4 > 0.65 and res.min_sv_pert_n8 > 0.88
    assert res.sgn_m_ratio_pert == -1.0
    assert res.det_hol_clean_n4 == -1.0
    assert res.det_hol_contr == +1.0 and res.sgn_m_ratio_contr == +1.0
    assert res.witten_parity_nd4 == +1


@pytest.mark.slow
def test_l047_hd_3form_dichotomy_israel_stewart_and_beltrami_nec() -> None:
    """Verify L0.4.7 & NG-IV.44: 4D HD 3-form dichotomy, subluminal IS 3-grid RK4 ODE, & Beltrami NEC."""
    res = verify_hd_3form_dichotomy_israel_stewart_and_beltrami_nec()
    assert res.passed_all_assertions is True
    assert res.bank_err < 1e-15
    assert abs(res.c_is_bank_sq - 0.70) < 1e-14 and res.max_re_eig_bank < 0.0
    assert 3.95 <= res.p_rk4_tr <= 4.05
    assert 3.95 <= res.p_rk4_fin <= 4.05
    assert res.max_bianchi < 1e-14
    assert res.max_c_is_q_sq <= 1.0
    assert res.min_nec_relax >= 0.0
    assert res.min_q_ratio >= 3.0 ** 0.75
    assert abs(res.lam_final) < 1e-12 and abs(res.pi_final) < 1e-12
    assert res.s_ent_final > 0.0
    assert 1.98 <= res.p_rk2_ns <= 2.02
    assert res.ns_max_e_cons_err < 1e-12
    assert res.ns_max_lamb_proj < 1e-15
    assert res.ns_spatial_drift_12_24 < 1e-14
    assert res.ns_strain_ens_err_24 < 1e-14


@pytest.mark.slow
def test_l618_rarita_schwinger_nogo_and_pascalutsa_tjon_decoupling() -> None:
    """Verify L6.1.8 & NG-IV.45: 16x16 RS projectors, naive contact no-go, PT coupling, & Delta decoupling."""
    res = verify_rarita_schwinger_nogo_and_pascalutsa_tjon_decoupling()
    assert res.passed_all_assertions is True
    assert res.max_bank_err < 1e-14
    assert res.max_proj_alg_err < 1e-14
    assert res.max_p_constr_err < 1e-14 and res.max_g_constr_err < 1e-14
    assert res.min_naive_p_norm > 1.0 and res.min_naive_p12_norm > 1.0
    assert res.max_pt_em_ward < 1e-14 and res.max_pt_rs_ward < 1e-14
    assert res.max_pt_p22_err < 1e-14 and res.max_pt_p12_err < 1e-14
    assert res.max_pt_prop_spin12_leak < 1e-14
    assert res.da_e_vp_dipole < 1e-14
    assert res.da_e_hlbl_pol_sq < 1e-14
    assert res.da_e_dim8_pol < 1e-14
    assert abs(res.dnu_lamb_2s_delta_khz) < 0.01


@pytest.mark.slow
def test_l647_dispersive_hvp_wzw_anomaly_and_pion_pole_hlbl() -> None:
    """Verify L6.4.7: 2-grid dispersive HVP, SymPy N_c=3 WZW pi^0->gg, & positive pion-pole HLbL."""
    res = verify_dispersive_hvp_wzw_anomaly_and_pion_pole_hlbl()
    assert res.passed_all_assertions is True
    assert abs(res.c2_vp_144 - 1.094258309806) < 1e-9
    assert res.c2_vp_drift_96_144 < 1e-11
    assert res.c2_vp_err_vs_elend < 1e-10
    assert 6.0e-8 <= res.a_mu_hvp_144 <= 7.5e-8
    assert res.hvp_drift < 1e-10
    assert 7.5 <= res.gamma_pi0_nc3_ev <= 8.0
    assert 5.4e-10 <= res.a_mu_hlbl_48 <= 6.6e-10
    assert res.hlbl_drift < 1e-8
