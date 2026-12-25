"""Tests for Pillar 129: Round 39 Closure graduating `L0.4.9_OPEN` (`Tier M`, Campaign `M2`,
`NG-IV.94a/b`, Lean 4 §21): Exact sigma_e -> 0+ 44^3 Linear-Tetrahedron 3D BZ Umklapp tau_R
and Full Non-Affine 14-Face Polyhedral Laguerre Moving-Mesh Topology-Changing (T1) 3D
Turbulent Collar FSI NEC DNS.
"""
from __future__ import annotations

import pytest

from pft5.dag_round39_exact_tetrahedron_umklapp_and_laguerre_t1_fsi_closures import (
    run_round39_fast_smoke,
    verify_l049_exact_tetrahedron_umklapp_and_laguerre_t1_fsi_closure,
)


def test_round39_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 0.5s) unmarked smoke test for Lean 4 §21, Blochl tet norm, & Laguerre T1 curve."""
    res = run_round39_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.tet_norm_err < 1e-14
    assert res.t1_curve_err < 1e-14
    assert res.det_df_err < 1e-15
    assert res.n_band_triples == 85184


@pytest.mark.slow
def test_l049_exact_tetrahedron_umklapp_and_laguerre_t1_fsi_closure() -> None:
    """Verify graduated L0.4.9_OPEN, NG-IV.94a/b, & Lean 4 §21 across all 3 analytic + numeric pillars."""
    res = verify_l049_exact_tetrahedron_umklapp_and_laguerre_t1_fsi_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.94",)
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.sym_all_zero is True
    assert res.n_band_triples == 85184
    assert res.klein_24_equiv_err < 1e-14
    assert res.gamma_norm_p_8 == 0.0
    assert res.gamma_split_8 > 0.02 and res.gamma_umk_8 > 0.08
    assert res.drift_split_68 < res.drift_split_46 and res.drift_split_68 < 0.03
    assert res.drift_umk_68 < res.drift_umk_46 and res.drift_umk_68 < 0.07
    assert res.aniso_100_111_8 > 0.01
    assert res.oh_rate_err_48 < 1e-14 and res.oh_rate_err_4 < 1e-14
    assert res.oh_tensor_iso_err_48 < 1e-14
    assert res.n_sub_bands >= 15
    assert res.gamma_split_sub_tet == 0.0 and res.gamma_split_sub_gauss > 0.01
    assert res.c_IS_sq_z2 < 1.0 / 3.0 and res.log10_gamma_cmb_over_H0 < -1e20
    assert res.max_vol_sum_err < 1e-14 and res.lobatto_bnd_jump < 1e-14
    assert res.max_cheb_A_err < 1e-10 and res.max_cheb_V_err < 1e-10
    assert res.plateau_sl_0 > 0.40 and res.plateau_sr_0 < -0.50 and res.plateau_jump_0 < -0.95
    assert 3.85 < res.p_event_state < 4.15
    assert res.dE_event_12_64 < 1e-10 and res.dE_2way_24 < 1e-10
    assert res.dE_unsplit_12_32 > 1e-4 and res.u_err_ratio_32 > 1e3
    assert res.dE_1way_12 > 1e-2
    assert res.nb0_24 > 0.80 and res.z_amp_24 > 1.08
    assert res.ekin_diff_16_24 < res.ekin_diff_12_16
    assert res.u_diff_16_24 < res.u_diff_12_16
    assert res.w_diff_16_24 < res.w_diff_12_16
    assert res.max_dv_cell_24 > 0.02
    assert res.min_nec_24 >= 0.0 and res.final_nec_24 > 0.05
    assert res.n_events_24 >= 2 and res.visited_all_3_24 is True
    assert res.nf_start == (14, 14) and res.nf_mid == (16, 12) and res.nf_end == (14, 14)
    assert res.area_old_start > 0.05 and res.area_new_start == 0.0
    assert res.area_old_end == 0.0 and res.area_new_end > 0.05
