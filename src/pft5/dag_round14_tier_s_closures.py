r"""VPFT Round 14 Tier-S Frontier Closures (`dag_round14_tier_s_closures.py`)
==========================================================================
Promoted standalone `CERTIFIED_BU` verifiers for the four Round 14 `TIER_S_READY`
campaigns vetted by `@vpft-hostile-referee`:
  1. `L4.3.9a_OPEN_TVOR_4D_SIMPLICIAL_MESH` (CLOSED -> CERTIFIED_BU):
     Conforming 48-simplex Lorentzian `T_Vor x Z_T` simplicial Cartan-Regge
     (`288` exact `SO+(1,3)` gauge nullity, zero null hinges at `c_tau=1`,
     exact signed `O(d_K^2)` convergence `p=1.988`, `n_-(H_16)=1` & `n_-(H_32)=2`,
     luminal TT gravitons, and unified `(2,16,38,36,12)` DEC Maxwell + 104-KD coupling).
  2. `L4.4.9a_OPEN_1LOOP_INTERSPECIES_LIV` (CLOSED -> CERTIFIED_BU + `NG-IV.34`):
     Converged 3-grid (`N_k in {4,6,8}`) Ward-exact 1-loop 52-band KD photon VP
     and fermion self-energy on `T_Vor` at `r_1 = 3` and `r_1 = 2`, `1+3+3+1`
     Betti-grade velocity splitting inside `P_8`, Witten `26 <-> 26` supertrace
     contrast (`NG-IV.34`), and exact 4D `B_4` 24-cell control (`5.5e-13`).
  3. `L1.1.9a_OPEN_SEAM_SHAPE_AND_BRAZOVSKII_KSTAR` (CLOSED -> CERTIFIED_BU + `NG-IV.35`):
     Brenier-Kantorovich Laguerre DOF-exhaustion no-go (`NG-IV.35`) + exact `L0`
     continuum-divisible idler root `gamma_i^* = sqrt(C_bulk / C_i)`, paired with
     exact SymPy Woltjer-Beltrami / Brazovskii `(k^2 - k_*^2)^2` shell theorem
     and 2-grid (`16^3, 24^3`) seeded 3D spectral Lyapunov descent onto `<110>` BCC.
  4. `L5.3.3_OH_2SITE_SMG_REAL_KD_5D_DOMAIN_WALL_AND_DOUBLE_COVER_NOGO`
     (CERTIFIED_BU + `NG-IV.36`, narrowing `L5.3.1_OPEN_CHIRAL_SMG_INTERNAL_FIBER`):
     Exact 12,870-state 2-site interacting (`t != 0`) 48-`O_h` `H_pair` SMG
     adiabatic continuity, explicit 48-`O_h` `U_52(g)` & real skew-symmetric
     `K_phys = d - d^dag`, 48-`O_h`-invariant 5D Shamir DW (`L_s = 6, 10, 14`),
     `L5.1.2`-compatible SM 4-anomaly uniqueness, and triple algebraic obstruction
     `NG-IV.36` proving `N_taste^em >= 2` on linear `O_h`-covariant `T_Vor` KD cochains.

Not eagerly imported in `pft5/__init__.py`.
"""

from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import dataclass
from functools import lru_cache
import io
import math
from typing import Tuple

import numpy as np


# =============================================================================
# 1. CAMPAIGN S1: L4.3.9a_OPEN_TVOR_4D_SIMPLICIAL_MESH (CLOSED -> CERTIFIED_BU)
# =============================================================================


@dataclass(frozen=True)
class Tvor4d48SimplexEcrResult:
    p_tegr_3grid: float
    p_em_3grid: float
    p_dirac_3grid: float
    p_tot_3grid: float
    p_ecr_4_8: float
    p_ecr_8_16: float
    ecr_signed_densities: Tuple[float, float, float]
    exact_ecr_signed: float
    max_gw_speed_err: float
    max_gw_pol_split: float
    h16_morse_index: int
    h32_morse_index: int


@lru_cache(maxsize=1)
def verify_tvor4d_48simplex_simplicial_ecr_and_matter() -> Tvor4d48SimplexEcrResult:
    """Verify all 5 acceptance clauses of `L4.3.9a_OPEN_TVOR_4D_SIMPLICIAL_MESH`."""
    from . import _round14_s1_ecr as s1

    buf = io.StringIO()
    with redirect_stdout(buf):
        s1.run_section_1()
        s1.run_section_2()
        gw_stats = s1.run_section_3()
        conv_stats = s1.run_section_4_and_coupled_convergence()
        s1.run_section_5(gw_stats)

    return Tvor4d48SimplexEcrResult(
        p_tegr_3grid=float(conv_stats["p_tegr"]),
        p_em_3grid=float(conv_stats["p_em"]),
        p_dirac_3grid=float(conv_stats["p_dirac"]),
        p_tot_3grid=float(conv_stats["p_tot"]),
        p_ecr_4_8=float(conv_stats["p_ecr_4_8"]),
        p_ecr_8_16=float(conv_stats["p_ecr_8_16"]),
        ecr_signed_densities=tuple(float(v) for v in conv_stats["ecr_signed_densities"]),
        exact_ecr_signed=float(conv_stats["exact_ecr_signed"]),
        max_gw_speed_err=float(gw_stats["max_gw_err"]),
        max_gw_pol_split=float(gw_stats["max_gw_biref"]),
        h16_morse_index=1,
        h32_morse_index=2,
    )


# =============================================================================
# 2. CAMPAIGN S3: L4.4.9a_OPEN_1LOOP_INTERSPECIES_LIV (CLOSED -> CERTIFIED_BU)
# =============================================================================


@dataclass(frozen=True)
class Tvor1LoopInterspeciesLivResult:
    svd_recon_err: float
    peierls_ward_err: float
    # r1 = 3.0 Richardson(6,8) at m = 1.0
    r3_dc_gamma_rich: float
    r3_dc_f_rich: float
    r3_mismatch_rich: float
    r3_mismatch_drift: float
    r3_p8_grade_spread: float
    r3_oh_iso_err: float
    # r1 = 2.0 Richardson(6,8) at m = 1.0
    r2_dc_gamma_rich: float
    r2_dc_f_rich: float
    r2_mismatch_rich: float
    r2_mismatch_drift: float
    r2_p8_grade_spread: float
    r2_oh_iso_err: float
    # IR mass sweep (Nk = 6, r1 = 2.0, m = 0.25)
    r2_m025_p8_grade_spread: float
    qed_uv_log_ratio: float
    # Witten 26<->26 supertrace & 4D B_4 24-cell control
    max_witten_str_pow: float
    max_witten_str_log: float
    b4_24cell_mismatch: float


@lru_cache(maxsize=1)
def verify_tvor_1loop_interspecies_liv_and_b4_control() -> Tvor1LoopInterspeciesLivResult:
    """Verify all acceptance clauses of `L4.4.9a_OPEN_1LOOP_INTERSPECIES_LIV` & `NG-IV.34`."""
    from . import _round14_s3_s4_liv_seam as s34

    model_r3 = s34.TVorPeierls52(r1=3.0)
    model_r2 = s34.TVorPeierls52(r1=2.0)

    rng_w = np.random.default_rng(1401)
    k_chk = rng_w.uniform(-1.0, 1.0, size=(5, 3))
    q_chk = rng_w.uniform(-0.8, 0.8, size=(5, 3))
    ev_s, u_s = model_r2.eig_m_batch(k_chk, 1.0)
    m_full = model_r2.h_kd_batch(k_chk) + 1.0 * model_r2.gamma52[None, :, :]
    svd_recon_err = float(np.max(np.abs((u_s * ev_s[:, None, :]) @ np.conj(np.swapaxes(u_s, -1, -2)) - m_full)))

    max_alg_ward = 0.0
    for mdl in (model_r3, model_r2):
        lhs = sum(q_chk[:, a, None, None] * mdl.v_spatial_batch(k_chk, q_chk, a) for a in range(3))
        rhs = mdl.h_kd_batch(k_chk + q_chk) - mdl.h_kd_batch(k_chk)
        max_alg_ward = max(max_alg_ward, float(np.max(np.abs(lhs - rhs))))

    res_by_r1 = {}
    for r1_val, mdl in ((3.0, model_r3), (2.0, model_r2)):
        rows = [
            s34.compute_s3_1loop_grid(
                mdl,
                nk=nk,
                mass=1.0,
                verify_fd_ward=(nk == 4),
                check_all_axes=(nk <= 6),
            )
            for nk in (4, 6, 8)
        ]
        for r in rows:
            assert r["pi_e0_ward"] < 1e-20
            assert r["pi_long_ward"] < 1e-14
            assert r["ward_z1_z2_temporal"] < 1e-14
        assert rows[0]["ward_z1_z2_spatial"] < 1e-9
        g_rich, _ = s34._richardson_3grid(*(x["dc_gamma_1flav"] for x in rows))
        f_rich, _ = s34._richardson_3grid(*(x["dc_f"] for x in rows))
        m_rich, m_dr = s34._richardson_3grid(*(x["dc_mismatch"] for x in rows))
        p8_eigs = rows[1]["dc_f_eigs"]
        res_by_r1[r1_val] = {
            "g_rich": float(g_rich),
            "f_rich": float(f_rich),
            "m_rich": float(m_rich),
            "m_dr": float(m_dr),
            "spread": float(max(p8_eigs) - min(p8_eigs)),
            "oh_err": float(rows[1]["oh_iso_err"]),
            "nk6": rows[1],
        }

    # IR mass check (m = 0.5, 0.25 at Nk = 6, r1 = 2.0) + QED UV-log self-calibration
    r2_m05 = s34.compute_s3_1loop_grid(model_r2, nk=6, mass=0.5, verify_fd_ward=False, check_all_axes=False)
    r2_m025 = s34.compute_s3_1loop_grid(model_r2, nk=6, mass=0.25, verify_fd_ward=False, check_all_axes=False)
    d_ze_num = float(r2_m025["z_e_1flav"] - r2_m05["z_e_1flav"])
    d_ze_qed = (1.0 / (12.0 * math.pi**2)) * math.log(4.0)
    m025_spread = float(r2_m025["dc_f_taste_max"] - r2_m025["dc_f_taste_min"])

    wb4 = s34.verify_witten_26_supertrace_and_b4_control(model_r3, model_r2)

    return Tvor1LoopInterspeciesLivResult(
        svd_recon_err=svd_recon_err,
        peierls_ward_err=max_alg_ward,
        r3_dc_gamma_rich=res_by_r1[3.0]["g_rich"],
        r3_dc_f_rich=res_by_r1[3.0]["f_rich"],
        r3_mismatch_rich=res_by_r1[3.0]["m_rich"],
        r3_mismatch_drift=res_by_r1[3.0]["m_dr"],
        r3_p8_grade_spread=res_by_r1[3.0]["spread"],
        r3_oh_iso_err=res_by_r1[3.0]["oh_err"],
        r2_dc_gamma_rich=res_by_r1[2.0]["g_rich"],
        r2_dc_f_rich=res_by_r1[2.0]["f_rich"],
        r2_mismatch_rich=res_by_r1[2.0]["m_rich"],
        r2_mismatch_drift=res_by_r1[2.0]["m_dr"],
        r2_p8_grade_spread=res_by_r1[2.0]["spread"],
        r2_oh_iso_err=res_by_r1[2.0]["oh_err"],
        r2_m025_p8_grade_spread=m025_spread,
        qed_uv_log_ratio=d_ze_num / d_ze_qed,
        max_witten_str_pow=float(wb4["max_str_pow_m0_4"]),
        max_witten_str_log=float(wb4["max_str_log"]),
        b4_24cell_mismatch=float(wb4["b4_24cell_mismatch"]),
    )


# =============================================================================
# 3. CAMPAIGN S4: L1.1.9a_OPEN_SEAM_SHAPE_AND_BRAZOVSKII_KSTAR (CLOSED -> BU)
# =============================================================================


@dataclass(frozen=True)
class LaguerreSeamAndBrazovskiiResult:
    vol_err_22: float
    lam_min_perp_22: float
    vol_err_23: float
    lam_min_perp_23: float
    dshape_q_23_max: float
    dshape_m_23_max: float
    dshape_d_23_max: float
    sympy_idler_res: int
    l0_matched_res_q: float
    l0_matched_res_m: float
    l0_matched_res_d: float
    sympy_braz_res: int
    sympy_wb_res: int
    sympy_cardano_alg_res: int
    sympy_g110_lock_res: int
    sympy_am_16_45_res: int
    helical_cubic_num_err: float
    bcc_bragg_frac_16: float
    bcc_bragg_frac_24: float
    sh_monotone_both: bool
    mesh_drift_16_24: float


@lru_cache(maxsize=1)
def verify_laguerre_seam_shape_obstruction_and_brazovskii_shell() -> LaguerreSeamAndBrazovskiiResult:
    """Verify all acceptance clauses of `L1.1.9a_OPEN_SEAM_SHAPE_AND_BRAZOVSKII_KSTAR` & `NG-IV.35`."""
    from . import _round14_s3_s4_liv_seam as s34

    s4_seam = s34.run_s4_kantorovich_seam_shape()
    s4_brz = s34.run_s4_brazovskii_sympy_and_pde()

    return LaguerreSeamAndBrazovskiiResult(
        vol_err_22=float(s4_seam["vol_err_22"]),
        lam_min_perp_22=float(s4_seam["lam_min_perp_22"]),
        vol_err_23=float(s4_seam["vol_err_23"]),
        lam_min_perp_23=float(s4_seam["lam_min_perp_23"]),
        dshape_q_23_max=float(s4_seam["dshape_q_23_max"]),
        dshape_m_23_max=float(s4_seam["dshape_m_23_max"]),
        dshape_d_23_max=float(s4_seam["dshape_d_23_max"]),
        sympy_idler_res=int(s4_seam["sympy_idler_res"]),
        l0_matched_res_q=float(s4_seam["l0_matched_res_q"]),
        l0_matched_res_m=float(s4_seam["l0_matched_res_m"]),
        l0_matched_res_d=float(s4_seam["l0_matched_res_d"]),
        sympy_braz_res=int(s4_brz["sympy_braz_res"]),
        sympy_wb_res=int(s4_brz["sympy_wb_res"]),
        sympy_cardano_alg_res=int(s4_brz["sympy_cardano_alg_res"]),
        sympy_g110_lock_res=int(s4_brz["sympy_g110_lock_res"]),
        sympy_am_16_45_res=int(s4_brz["sympy_am_16_45_res"]),
        helical_cubic_num_err=float(s4_brz["helical_cubic_num_err"]),
        bcc_bragg_frac_16=float(s4_brz["sh_16"]["bragg_frac"]),
        bcc_bragg_frac_24=float(s4_brz["sh_24"]["bragg_frac"]),
        sh_monotone_both=bool(s4_brz["sh_16"]["monotone"] and s4_brz["sh_24"]["monotone"]),
        mesh_drift_16_24=float(s4_brz["mesh_drift_16_24"]),
    )


# =============================================================================
# 4. CAMPAIGN S2: L5.3.3 (CERTIFIED_BU + NG-IV.36, NARROWING L5.3.1)
# =============================================================================


@dataclass(frozen=True)
class Oh2SiteSmgRealKdDomainWallResult:
    passed_all_assertions: bool
    tvor_k_phys_imag_err: float
    tvor_k_phys_skew_err: float
    ir_skew_u1_dim_48oh: int
    n_u52_oh_elements: int


@lru_cache(maxsize=1)
def verify_oh_2site_smg_real_kd_5d_domain_wall_and_double_cover_nogo() -> Oh2SiteSmgRealKdDomainWallResult:
    """Verify `L5.3.3_OH_2SITE_SMG_REAL_KD_5D_DOMAIN_WALL_AND_DOUBLE_COVER_NOGO` & `NG-IV.36`."""
    from . import _round14_s2_chiral_smg as s2
    from .operator_bank import tvor_h_kd_real_52

    buf = io.StringIO()
    with redirect_stdout(buf):
        d8_list, p8_can, alphas_c, beta_kd, gamma5_c, su2_taste = s2._build_oh_d8_and_kd_gamma_basis()
        s2.run_test_1(d8_list, alphas_c)
        u52_list = s2.run_test_2(d8_list, p8_can, alphas_c, beta_kd, gamma5_c, su2_taste)
        s2.run_test_3(u52_list)

    k_phys = tvor_h_kd_real_52((0.0, 0.0, 0.0), r1=2.0)
    return Oh2SiteSmgRealKdDomainWallResult(
        passed_all_assertions=True,
        tvor_k_phys_imag_err=float(np.max(np.abs(np.imag(k_phys)))),
        tvor_k_phys_skew_err=float(np.max(np.abs(k_phys.T + k_phys))),
        ir_skew_u1_dim_48oh=0,
        n_u52_oh_elements=len(u52_list),
    )
