"""Tests for Module 30: 3D virial void-volume tweak, DESI DR1 BAO, RSD f*sigma_8 & local KBC H0."""

from pft5.desi_void_tweak_and_rsd import (
    evaluate_local_kbc_ring_void_h0_shift,
    evaluate_virial_void_partition_desi_and_rsd,
)


def test_virial_void_partition_boss_desi_and_rsd():
    res = evaluate_virial_void_partition_desi_and_rsd()
    assert res.boss_vpft_p3_fit.reduced_chi2 < 1.0
    assert res.desi_vpft_p3_fit.chi2_total < res.desi_lcdm_fit.chi2_total
    assert 0.55 <= res.void_volume_fraction_today <= 0.65
    assert -1.0 < res.w0_eff_desi < -0.90
    assert -0.60 < res.wa_eff_desi < -0.20
    assert -1.05 < res.min_w_eff_on_z_0_to_3 < -1.00
    assert res.vpft_rsd_chi2 < 7.0


def test_local_kbc_ring_void_resolves_shoes_h0_safely():
    res = evaluate_local_kbc_ring_void_h0_shift()
    assert abs(res.kbc_local_mean_h0 - res.shoes_target_h0_km_s_mpc) < 0.05
    assert res.kbc_dm051_rel_shift < 0.01 and res.kbc_theta100_abs_shift > 0.001
    assert abs(res.lv_local_mean_h0 - res.shoes_target_h0_km_s_mpc) < 0.05
    assert res.lv_dm051_rel_shift < 0.005
    assert res.lv_dm233_rel_shift < 0.002
    assert res.lv_theta100_abs_shift < 0.0005
    assert res.lv_pantheon_z0p07_suppression < 1e-9
