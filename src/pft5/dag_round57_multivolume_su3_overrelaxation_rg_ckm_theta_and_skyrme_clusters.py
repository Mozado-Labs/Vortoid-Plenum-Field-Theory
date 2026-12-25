r"""VPFT Round 57 Closure: Wave 4 Campaign #3 (`L3.2.9_OPEN_NS_SKYRME`, Campaign Z4) —
Multi-Volume 4D SU(3)_c Cabibbo-Marinari Heat-Bath + Exact Microcanonical Overrelaxation
+ 4-Axis Spatial APE-Smeared 0++ Correlator, 100% Dimensionless 2-Loop Caswell-Jones RG &
Parisi / Lepage-Mackenzie Tadpole Scaling, Bipartite-Parity Hermitian-Yukawa CKM Strong-CP
Closure (`L3.2.7` `CERTIFIED_BU`), + Skyrme-HLS & Zero-Parameter Thomas-Fermi Pauli A=7
(7Li/7Be) & Aguilar-Balslev-Combes Complex-Scaled A=12 (12C Hoyle) Cluster BVPs
(`L3.2.9_OPEN_NS_SKYRME` `CONDITIONAL_EFT`, closing 100% of `L3_Solitons`, unblocking
`L5.2.9_OPEN_ALPHA_EM`, `NG-IV.112a/b/c/d`, Lean 4 §39).
=========================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifier (not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round57FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    sym_ok: bool
    or_dS_W: float
    polar_unit_err: float
    polar_det_err: float
    polar_gauge_cov_err: float
    ape_gauge_inv_err: float
    lam_over_mu_2l: float
    min_eval_u: float
    min_eval_d: float
    theta_q_tree: float
    J_ckm: float
    eg_identity_err: float
    delta_theta_ckm: float
    theta_q_nonherm: float


@dataclass(frozen=True)
class Round57Su3RgCkmSkyrmeResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    sym_ok: bool
    # Pillar 1 (CERTIFIED_BU L3.2.7)
    p1_passed: bool
    or_dS_W: float
    polar_unit_err: float
    polar_det_err: float
    polar_gauge_cov_err: float
    ape_gauge_inv_err: float
    su3_L4_W11: float
    su3_L4_W11_err: float
    su3_L4_chi22: float
    su3_L4_chi22_err: float
    su3_L4_poly: float
    su3_L4_poly_err: float
    su3_L4_am0pp: float
    su3_L4_am0pp_err: float
    su3_L6_W11: float
    su3_L6_W11_err: float
    su3_L6_chi22: float
    su3_L6_chi22_err: float
    su3_L6_poly: float
    su3_L6_poly_err: float
    su3_L6_am0pp: float
    su3_L6_am0pp_err: float
    su3_L8_W11: float
    su3_L8_W11_err: float
    su3_L8_chi22: float
    su3_L8_chi22_err: float
    su3_L8_poly: float
    su3_L8_poly_err: float
    su3_L8_am0pp: float
    su3_L8_am0pp_err: float
    su3_L8_ratio_m_sig: float
    su3_w11_drift_6_8: float
    su3_chi22_drift_6_8: float
    su3_am0pp_drift_6_8: float
    su3_deconf_L4_poly: float
    su3_deconf_L4_poly_err: float
    su3_deconf_L4_chi22: float
    # Pillar 2 (CERTIFIED_BU L3.2.7)
    p2_passed: bool
    lam_over_mu_2l: float
    lam_over_mu_1l: float
    su3_L6_b530_W11: float
    su3_L6_b530_chi22: float
    su3_L6_b530_chi22_err: float
    su3_L6_b530_poly: float
    su3_L6_b530_poly_err: float
    su3_L6_b560_W11: float
    su3_L6_b560_chi22: float
    su3_L6_b560_chi22_err: float
    su3_L6_b560_poly: float
    su3_L6_b560_poly_err: float
    cv_bare_1l: float
    cv_bare_2l: float
    mean_bare_2l: float
    mean_mf_2l: float
    tadpole_offset_reduction: float
    # Pillar 3 (CERTIFIED_BU L3.2.7)
    p3_passed: bool
    ckm_herm_err: float
    ckm_min_eval_u: float
    ckm_min_eval_d: float
    ckm_det_u_re: float
    ckm_det_d_re: float
    ckm_theta_q_tree: float
    ckm_unit_err: float
    ckm_jarlskog: float
    ckm_max_low_order_im: float
    ckm_im_deg6: float
    ckm_eg_identity_err: float
    ckm_eg_hier_rel_err: float
    ckm_delta_theta: float
    ckm_nonherm_theta_q: float
    # Pillar 4 (CONDITIONAL_EFT L3.2.9_OPEN_NS_SKYRME)
    p4_passed: bool
    skyrme_M_omega_mev: float
    skyrme_g_omega_B: float
    skyrme_R_eq_B1_fm: float
    skyrme_R_eq_B3_fm: float
    skyrme_R_eq_B4_fm: float
    skyrme_r_rms_B3_fm: float
    skyrme_r_rms_B4_fm: float
    skyrme_max_baryon_norm_err: float
    skyrme_v_tf_43_zero_mev: float
    skyrme_v_tf_44_zero_mev: float
    skyrme_v44_core_zero_mev: float
    skyrme_v44_min_mev: float
    li7_e32_480_mev: float
    li7_e12_480_mev: float
    li7_so_split_mev: float
    be7_e32_480_mev: float
    be7_e12_480_mev: float
    be7_so_split_mev: float
    a7_coulomb_mirror_shift_mev: float
    p_a7_li: float
    p_a7_be: float
    li7_collapse_lam6_zero_mev: float
    c12_gauss_fit_max_err_mev: float
    c12_e0_re_mev: float
    c12_e0_im_abs_mev: float
    c12_hoyle_re_th05_mev: float
    c12_hoyle_re_th08_mev: float
    c12_hoyle_re_th11_mev: float
    c12_hoyle_im_th08_mev: float
    c12_hoyle_angle_spread_re_mev: float
    c12_hoyle_box_spread_re_mev: float
    c12_hoyle_grid_drift_mev: float
    c12_e0_grid_drift_mev: float
    c12_cont_im_th05_mev: float
    c12_cont_im_th08_mev: float
    c12_cont_im_th11_mev: float
    c12_cont_to_hoyle_im_ratio: float
    c12_collapse_lam6_zero_mev: float


@lru_cache(maxsize=1)
def run_round57_fast_smoke() -> Round57FastSmokeResult:
    from ._round57_multivolume_su3_overrelaxation_rg_ckm_theta_and_skyrme_clusters import (
        run_round57_fast_smoke_core,
    )

    return Round57FastSmokeResult(**run_round57_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l327_and_l329_round57_closure() -> Round57Su3RgCkmSkyrmeResult:
    from ._round57_multivolume_su3_overrelaxation_rg_ckm_theta_and_skyrme_clusters import (
        verify_l327_and_l329_round57_core,
    )

    return Round57Su3RgCkmSkyrmeResult(**verify_l327_and_l329_round57_core())
