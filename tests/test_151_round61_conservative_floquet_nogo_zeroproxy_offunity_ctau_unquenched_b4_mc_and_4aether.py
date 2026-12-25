"""Pillar 151 (Round 61 — Wave 4 Campaign #7, Z6): Conservative 3D BCC Multipole/Liouville &
Driven Sambe-Floquet LIV No-Go (`NG-IV.116a`), Zero-Proxy Off-Unity 4D B_4 Free-Energy Lock
(`NG-IV.116b`), 3-Volume Unquenched 4D Gauge+Fermion MC (`NG-IV.116c`), & 4-Coupling
Einstein-Aether / Multi-Species Boost RG (`L4.4.10` `CERTIFIED_BU`, `L4.4.0b_EFT` `ACTIVE_EFT`,
& Graduated `L4.4.9_OPEN_BOOST_CPS` `CONDITIONAL_EFT`, Lean 4 §43)."""
from __future__ import annotations

import pytest

from pft5.dag_round61_conservative_floquet_nogo_zeroproxy_offunity_ctau_unquenched_b4_mc_and_4aether import (
    run_round61_fast_smoke,
    verify_l4410_and_l449_closures,
)


def test_round61_fast_algebraic_multipole_aether_and_lean4_smoke() -> None:
    """Fast unmarked algebraic, SymPy, and offline Core Lean 4 §43 smoke check (< 0.5s)."""
    res = run_round61_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axioms_print_count >= 45
    assert res.sym_aether_inv_ok is True
    assert res.sym_hexadecapole_ok is True
    assert res.aether_iso_l4_max < 1.0e-9
    assert res.aether_aniso_l4_min > 4.0e-5


@pytest.mark.slow
def test_l4410_and_l449_conservative_floquet_nogo_zeroproxy_offunity_ctau_unquenched_b4_mc_and_4aether() -> None:
    """Full 4-pillar pure-BU verification backing L4.4.10 (CERTIFIED_BU), L4.4.0b_EFT
    (ACTIVE_EFT), and graduated L4.4.9_OPEN_BOOST_CPS (CONDITIONAL_EFT)."""
    res = verify_l4410_and_l449_closures()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axioms_print_count >= 45

    # Pillar 1: Conservative BCC multipole/Liouville no-go & driven Sambe-Floquet (NG-IV.116a)
    assert res.p1_sym_ok is True
    assert res.p1_div_sl_at_lc == -2
    assert 3.90 < res.p1_p_yoshida < 4.15
    assert res.p1_disord_max_dh_l8 < 1.0e-8
    assert res.p1_disord_r_l4 < 0.25 and res.p1_disord_r_l6 < 0.25 and res.p1_disord_r_l8 < 0.25
    assert res.p1_ord_r_l8 > 0.96 and res.p1_ord_vol_neut_l8 < 0.08
    assert res.p1_sambe_mod_norm > 0.2
    assert res.p1_sambe_drift_23 < 1.0e-4
    assert res.p1_sambe_drift_23 < 0.45 * res.p1_sambe_drift_12
    assert res.p1_sambe_m3_abs_liv > 3.0e-3

    # Pillar 2: Zero-proxy off-unity 4D B_4 free-energy lock across L=4,6,8 & prism no-go (NG-IV.116b)
    assert res.p2_octant_sym_err_l4 < 1.0e-11
    assert res.p2_vec_xi_inv_err_l4 < 1.0e-13
    assert res.p2_max_dewitt_err < 1.0e-13
    assert abs(res.p2_df_tot_l4) < 1.0e-9 and abs(res.p2_df_tot_l6) < 1.0e-9 and abs(res.p2_df_tot_l8) < 1.0e-9
    assert res.p2_d2f_tot_l4 > 7.5 and res.p2_d2f_tot_l6 > 8.0 and res.p2_d2f_tot_l8 > 8.0
    assert res.p2_d2f_dw48_l6 > 0.0 and res.p2_d2f_dw48_l8 > 0.0
    assert res.p2_d2f_s2_xi05_l6 > 0.50 and res.p2_d2f_s2_xi20_l6 > 0.45
    assert res.p2_p_l_tot > 3.0
    assert res.p2_min_margin_l4 > 0.008 and res.p2_min_margin_l6 > 0.008 and res.p2_min_margin_l8 > 0.008
    assert res.p2_d2f_naive_l8 < -9.0
    assert res.p2_prism_bank_err < 1.0e-13
    assert res.p2_prism_df_dec1_l2 > 1.0 and res.p2_prism_df_ecr_l2 > 0.30
    assert res.p2_prism_df_dec1_l4 > 2.0 and res.p2_prism_df_ecr_l4 > 0.50

    # Pillar 3: 3-volume unquenched 4D gauge + fermion-determinant B_4 MC & NG-IV.116c
    assert res.p3_max_fourier_err < 1.0e-11
    assert res.p3_max_g5_herm_err < 1.0e-13
    assert res.p3_shamir_r01_conj_err < 1.0e-12 and res.p3_shamir_r01_ld_err < 1.0e-11
    assert res.p3_mc_l2_pe_z < 2.8 and res.p3_mc_l2_kf_z < 2.8
    assert res.p3_mc_l3_pe_z < 2.8 and res.p3_mc_l3_kf_z < 2.8
    assert res.p3_mc_l4_pe_z < 2.8 and res.p3_mc_l4_kf_z < 2.8
    assert res.p3_mc_l4_backreaction_std > 0.0
    assert res.p3_mc_l2_shamir_pe_z < 2.8
    assert res.p3_aniso_l3_pe_z > 6.0 and res.p3_aniso_l3_kf_z > 10.0

    # Pillar 4: 4-coupling Jacobson-Mattingly Einstein-Aether & multi-species coupled boost RG
    assert res.p4_sym_ok is True
    assert res.p4_qcd_shift_nullity_ok is True
    assert res.p4_aether_realspace_bloch_err < 1.0e-11
    assert res.p4_aether_iso_max_l8 < 1.0e-9
    assert abs(res.p4_aether_aniso_c1_l8) > 4.0e-5
    assert abs(res.p4_aether_aniso_c2_l8) > 4.0e-5
    assert abs(res.p4_aether_aniso_c3_l8) > 4.0e-5
    assert abs(res.p4_aether_aniso_c4_l8) > 4.0e-5
    assert 3.95 < res.p4_p_rk4_rg < 4.08
    assert res.p4_delta_ir_b4_max == 0.0
    assert res.p4_ir_sambe_e > 1.0e-3 and res.p4_ir_ng58_e > 1.0e-2 and res.p4_ir_ng34_e > 5.0e-4
    assert res.p4_dim6_l119_me < 1.46e-46 and res.p4_dim6_l119_1pev < 5.57e-28
    assert res.p4_dim6_l5211_me < 1.10e-46 and res.p4_dim6_l5211_1pev < 4.20e-28
