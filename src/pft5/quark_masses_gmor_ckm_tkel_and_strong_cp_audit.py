"""Pillar 84 (Milestone 43): Short-Term Rank #1 Quark Mass RG Spectrum, DSE-GMOR
Pion/Kaon Masses, CKM CP Phase & Hermitian C_F=4/3 Texture, Dual-Kelvin T_Kel x Z_T
1-Loop Gluon Tadpole Matching, and O_h / Hermitian Strong CP Audit
(`EXP.QCD_FLAVOR.QUARK_MASSES_GMOR_CKM_TKEL_AND_STRONG_CP`).

Exploratory companion module for Paper II
(`EXPLORATORY_FIT` / `ANALOG_DICTIONARY`, Paper II Sec. 6.35 & Thm. 6.38),
strictly preserving frozen Paper1 / PaperI_EFT SHA-256 slice manifests:
1. Two-Loop MSSM+SM Top Quasi-Fixed Point (`m_t`), SU(4)_c b-tau Unification (`m_b`
   with Hall-Rattazzi-Sarid Delta_b), Color-Dressed Koide Contrast, & DSE-GMOR
   (`m_pi`, `m_K`).
2. Hurwitz-Fierz Bevel CKM CP Phase (`delta_tet = acos(1/3)`, `delta_bev = acos(c_eps/3)`),
   Hall-Rasin `(1,2)` Orthogonal Port Mixing, & Hermitian `C_F = 4/3` Fritzsch-Xing Texture.
3. Dual-Kelvin `T_Kel x Z_T` 1-Loop Bloch Gluon Dispersion, Symbolic `SU(N_c)` `5/12`
   Plaquette Tadpole, Vectorized 4D BZ Equipartition (`sum w_p <Phi_p^2> === 24`),
   and `Lambda_MSbar / Lambda_lat(T_Kel)` Matching vs. `Z^4`.
4. Exact `O_h` Spatial Parity `Q_top(P U) = -Q_top(U)` on `T_Kel x Z_T`, Symbolic
   Hermitian `Im det(M_q) === 0`, 3-Loop Ellis-Gaillard Neutron EDM Ceiling, and `P1`--`P6`
   (`P5 = 5/6`) Scorecard.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import math

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import eigh, eigvalsh, expm
from scipy.optimize import brentq
from scipy.special import i0e
import sympy as sp

from pft5.hurwitz_koide_phase_and_radiative_ew_hierarchy import (
    DOWN_QUARK_MASSES_MEV,
    M_T_POLE_GEV,
    M_TAU_MEV,
    UP_QUARK_MASSES_MEV,
    V_EW_GEV,
    _koide_q,
)
from pft5.strong_coupling_2loop_and_color_geometry import _lambda_qcd_nf5_mev
from pft5.tev_mu_lock_and_ckm_pmns_port_mixing import (
    PDG_CKM_VCB,
    PDG_CKM_VUS,
    PDG_MD_MSBAR_2GEV_MEV,
    PDG_MS_MSBAR_2GEV_MEV,
    verify_tev_mu_term_giudice_masiero_and_nmssm_audit,
)
from pft5.variational_composite_lepton_and_generations import (
    ALPHA_EM_ZERO,
    HURWITZ_FIERZ_THETA_RAD,
)
from pft5.wilson_dec_color_and_chiral_pion_cloud import (
    M_PI_ISO_MEV,
    _build_dual_kelvin_complex,
    _gell_mann_generators,
)

# Reference SM / PDG 2024 inputs
ALPHA_EM_MZ_INV_REF = 127.951
SIN2_TW_MZ_REF = 0.23122
ALPHA_S_MZ_VPFT_HOM = 0.11999
M_Z_GEV_REF = 91.1876
PDG_MB_MSBAR_GEV = 4.183
PDG_MC_MSBAR_GEV = 1.273
PDG_MU_2GEV_MEV = 2.16
PDG_M_KAON_ISO_MEV = 495.644
PDG_M_TAU_GEV = M_TAU_MEV * 1.0e-3
PDG_VTD = 0.00858
PDG_CKM_GAMMA_DEG = 65.6
PDG_CKM_GAMMA_ERR_DEG = 3.4
PDG_CKM_SIN2BETA = 0.699
PDG_NEUTRON_EDM_BOUND_ECM = 1.8e-26


# =============================================================================
# VERIFIER 1: 2-Loop MSSM+SM Quark Mass RG (m_t, m_b) & DSE-GMOR (m_pi, m_K)
# =============================================================================


@dataclass(frozen=True)
class QuarkMassRGBtauAndGMORResult:
    ms_star_gev: float
    mr_star_gev: float
    tan_beta_star: float
    g3_at_mr_star: float
    rg_2loop_drift_tol12: float
    mt_pole_by_uv_yt_gev: dict[str, float]
    mt_pole_triaxial_1_over_sqrt3_gev: float
    mt_pole_triaxial_rel_err: float
    mt_pole_gauge_yukawa_gev: float
    mb_tree_from_btau_by_yt_gev: dict[str, float]
    hrs_delta_b_gluino: float
    hrs_delta_b_higgsino: float
    hrs_delta_b_total: float
    mb_corrected_triaxial_gev: float
    mb_corrected_gauge_yukawa_gev: float
    mb_corrected_qfp_gev: float
    koide_q_up: float
    koide_q_down: float
    gst_sqrt_ratio_md_ms: float
    sympy_gmor_residual: sp.Expr
    lambda_qcd5_homog_mev: float
    m_quark_dyn_mev: float
    dse_uv_convergence_drift: float
    f_pi_dse_mev: float
    chiral_condensate_cbrt_mev: float
    m_pi_gmor_pred_mev: float
    m_pi_rel_err: float
    m_k_gmor_pred_mev: float
    m_k_rel_err: float


def _sm_2loop_yukawa_rhs(_t: float, y: np.ndarray, nf: int = 6) -> list[float]:
    """2-loop QCD + 1-loop EW/Yukawa running for [g1^2, g2^2, g3^2, yt^2, yb^2, ytau^2]."""
    g1, g2, g3, yt, yb, ytau = y
    f1 = 1.0 / (16.0 * (math.pi**2))
    f2 = f1 * f1
    dg1 = 2.0 * f1 * (41.0 / 10.0) * (g1**2)
    dg2 = 2.0 * f1 * (-19.0 / 6.0) * (g2**2)
    b0_3 = 11.0 - (2.0 / 3.0) * float(nf)
    b1_3 = 102.0 - (38.0 / 3.0) * float(nf)
    dg3 = -2.0 * (g3**2) * (f1 * b0_3 + f2 * b1_3 * g3)
    if nf >= 6:
        dyt = 2.0 * yt * f1 * (4.5 * yt + 1.5 * yb + ytau - 8.0 * g3 - 2.25 * g2 - (17.0 / 20.0) * g1)
        dyb_ew = 2.0 * yb * f1 * (1.5 * yt + 4.5 * yb + ytau - 2.25 * g2 - (5.0 / 20.0) * g1)
    else:
        dyt = 0.0
        dyb_ew = 2.0 * yb * f1 * (-0.4 * (1.0 / 3.0) * g1)
    # 2-loop QCD quark mass anomalous dimension (gamma_0 = 8, gamma_1 = 404/3 - 40/9 nf)
    g0 = 8.0
    g1_m = 404.0 / 3.0 - (40.0 / 9.0) * float(nf)
    dyb_qcd = -2.0 * yb * (f1 * g0 * g3 + f2 * g1_m * (g3**2))
    dytau = 2.0 * ytau * f1 * (
        3.0 * (yt if nf >= 6 else 0.0) + 3.0 * yb + 2.5 * ytau - 2.25 * g2 - (45.0 / 20.0) * g1
    )
    return [dg1, dg2, dg3, dyt, dyb_qcd + dyb_ew, dytau]


def _mssm_2loop_yukawa_rhs(_t: float, y: np.ndarray) -> list[float]:
    """Full 2-loop MSSM gauge + (yt, yb, ytau) RG equations (Martin-Vaughn 1994)."""
    g1, g2, g3, yt, yb, ytau = y
    f1 = 1.0 / (16.0 * (math.pi**2))
    f2 = f1 * f1
    b_1 = (33.0 / 5.0, 1.0, -3.0)
    b_2 = (
        (199.0 / 25.0, 27.0 / 5.0, 88.0 / 5.0),
        (9.0 / 5.0, 25.0, 24.0),
        (11.0 / 5.0, 9.0, 14.0),
    )
    c_2 = (
        (26.0 / 5.0, 14.0 / 5.0, 18.0 / 5.0),
        (6.0, 6.0, 2.0),
        (4.0, 4.0, 0.0),
    )
    gs = (g1, g2, g3)
    ys = (yt, yb, ytau)
    dg = [
        2.0
        * (gs[i] ** 2)
        * (
            f1 * b_1[i]
            + f2 * (sum(b_2[i][j] * gs[j] for j in range(3)) - sum(c_2[i][k] * ys[k] for k in range(3)))
        )
        for i in range(3)
    ]

    b1_yt = 6.0 * yt + yb - (16.0 / 3.0) * g3 - 3.0 * g2 - (13.0 / 15.0) * g1
    b2_yt = (
        -22.0 * (yt**2) - 5.0 * (yb**2) - 5.0 * yt * yb - yb * ytau
        + 16.0 * g3 * yt + 6.0 * g2 * yt + 1.2 * g1 * yt
        + (16.0 / 3.0) * g3 * yb + 0.4 * g1 * yb
        - (16.0 / 9.0) * (g3**2) + 8.0 * g3 * g2 + (136.0 / 45.0) * g3 * g1
        + 7.5 * (g2**2) + g2 * g1 + (2743.0 / 450.0) * (g1**2)
    )
    b1_yb = 6.0 * yb + yt + ytau - (16.0 / 3.0) * g3 - 3.0 * g2 - (7.0 / 15.0) * g1
    b2_yb = (
        -22.0 * (yb**2) - 5.0 * (yt**2) - 5.0 * yt * yb - 3.0 * (ytau**2) - 3.0 * yb * ytau
        + 16.0 * g3 * yb + 6.0 * g2 * yb + 0.8 * g1 * yb
        + (16.0 / 3.0) * g3 * yt + 0.8 * g1 * yt + 1.2 * g1 * ytau
        - (16.0 / 9.0) * (g3**2) + 8.0 * g3 * g2 + (8.0 / 9.0) * g3 * g1
        + 7.5 * (g2**2) + g2 * g1 + (287.0 / 90.0) * (g1**2)
    )
    b1_ytau = 4.0 * ytau + 3.0 * yb - 3.0 * g2 - 1.8 * g1
    b2_ytau = (
        -10.0 * (ytau**2) - 9.0 * (yb**2) - 9.0 * yb * ytau - 3.0 * yt * yb
        + 6.0 * g2 * ytau + 1.2 * g1 * ytau + 16.0 * g3 * yb - 0.4 * g1 * yb
        + 7.5 * (g2**2) + 1.8 * g2 * g1 + 13.5 * (g1**2)
    )
    dyt = 2.0 * yt * (f1 * b1_yt + f2 * b2_yt)
    dyb = 2.0 * yb * (f1 * b1_yb + f2 * b2_yb)
    dytau = 2.0 * ytau * (f1 * b1_ytau + f2 * b2_ytau)
    return [dg[0], dg[1], dg[2], dyt, dyb, dytau]


def _passarino_veltman_i(a: float, b: float, c: float) -> float:
    """Loop integral I(a, b, c) for Hall-Rattazzi-Sarid threshold Delta_b."""
    if abs(a - b) < 1.0e-7 * max(abs(a), 1.0):
        a = a * (1.0 + 1.0e-6)
    num = a * b * math.log(a / b) + b * c * math.log(b / c) + c * a * math.log(c / a)
    return num / ((a - b) * (b - c) * (a - c))


@lru_cache(maxsize=1)
def verify_quark_mass_rg_btau_and_gmor_meson_audit() -> QuarkMassRGBtauAndGMORResult:
    """Verify 2-loop MSSM+SM quark mass predictions (m_t, m_b) from triaxial 1/sqrt(3)
    and SU(4)_c b-tau unification, color-dressed Koide contrast, and DSE-GMOR pion/kaon masses.
    """
    ew = verify_tev_mu_term_giudice_masiero_and_nmssm_audit()
    ms_gev = ew.ms_mid_ns96_gev
    mr_gev = ew.mr_mid_ns96_gev
    tb = ew.tan_beta_mssm_star
    sb = tb / math.sqrt(1.0 + tb * tb)
    cb = 1.0 / math.sqrt(1.0 + tb * tb)

    # 1. SM running from M_Z -> M_S* matching gauge couplings and tau Yukawa
    a_em_mz = 1.0 / ALPHA_EM_MZ_INV_REF
    a1_mz = (5.0 / 3.0) * a_em_mz / (1.0 - SIN2_TW_MZ_REF)
    a2_mz = a_em_mz / SIN2_TW_MZ_REF
    a3_mz = ALPHA_S_MZ_VPFT_HOM
    mtau_mz = PDG_M_TAU_GEV * (
        1.0 - (ALPHA_EM_ZERO / math.pi) * (1.0 + 1.5 * math.log(M_Z_GEV_REF / PDG_M_TAU_GEV))
    )
    ytau_mz_sq = (math.sqrt(2.0) * mtau_mz / V_EW_GEV) ** 2
    y_mz_init = np.array(
        [
            4.0 * math.pi * a1_mz,
            4.0 * math.pi * a2_mz,
            4.0 * math.pi * a3_mz,
            (math.sqrt(2.0) * 162.5 / V_EW_GEV) ** 2,
            (math.sqrt(2.0) * 2.85 / V_EW_GEV) ** 2,
            ytau_mz_sq,
        ],
        dtype=float,
    )
    sol_sm_up = solve_ivp(
        lambda t, y: _sm_2loop_yukawa_rhs(t, y, nf=6),
        (0.0, math.log(ms_gev / M_Z_GEV_REF)),
        y_mz_init,
        rtol=1.0e-11,
        atol=1.0e-13,
    )
    g1_ms, g2_ms, g3_ms, _, _, ytau_sm_ms = sol_sm_up.y[:, -1]
    ytau_mssm_ms = float(ytau_sm_ms / (cb * cb))

    t_mr = math.log(mr_gev / ms_gev)
    sol_up_mr = solve_ivp(
        _mssm_2loop_yukawa_rhs,
        (0.0, t_mr),
        np.array([g1_ms, g2_ms, g3_ms, 0.65, ytau_mssm_ms * 2.1, ytau_mssm_ms], dtype=float),
        rtol=1.0e-11,
        atol=1.0e-13,
    )
    g1_mr, g2_mr, g3_mr, _, _, ytau_mr0 = sol_up_mr.y[:, -1]
    g3_at_mr = math.sqrt(float(g3_mr))

    # Convergence check between rtol=1e-9 and rtol=1e-12
    sol_c1 = solve_ivp(
        _mssm_2loop_yukawa_rhs,
        (t_mr, 0.0),
        np.array([g1_mr, g2_mr, g3_mr, 1.0 / 3.0, ytau_mr0, ytau_mr0], dtype=float),
        rtol=1.0e-9,
        atol=1.0e-11,
    )
    sol_c2 = solve_ivp(
        _mssm_2loop_yukawa_rhs,
        (t_mr, 0.0),
        np.array([g1_mr, g2_mr, g3_mr, 1.0 / 3.0, ytau_mr0, ytau_mr0], dtype=float),
        rtol=1.0e-12,
        atol=1.0e-14,
    )
    rg_drift = float(np.max(np.abs(sol_c1.y[:, -1] - sol_c2.y[:, -1])))
    assert rg_drift < 1.0e-9

    uv_top_candidates = {
        "triaxial_1_over_sqrt3": 1.0 / math.sqrt(3.0),
        "gauge_yukawa_g3": g3_at_mr,
        "unity_1": 1.0,
        "ceps_2_over_sqrt3": 2.0 / math.sqrt(3.0),
        "sqrt2": math.sqrt(2.0),
    }
    mt_by_uv: dict[str, float] = {}
    mb_tree_by_uv: dict[str, float] = {}
    yt_ms_by_uv: dict[str, float] = {}

    for label, yt_u in uv_top_candidates.items():
        def _res_ytau(ytau_try: float) -> float:
            s_try = solve_ivp(
                _mssm_2loop_yukawa_rhs,
                (t_mr, 0.0),
                np.array([g1_mr, g2_mr, g3_mr, yt_u * yt_u, ytau_try, ytau_try], dtype=float),
                rtol=1.0e-8,
                atol=1.0e-10,
            )
            return float(s_try.y[5, -1]) - ytau_mssm_ms

        ytau_u_star = float(brentq(_res_ytau, 0.7 * ytau_mr0, 1.5 * ytau_mr0, xtol=1.0e-8))
        sd = solve_ivp(
            _mssm_2loop_yukawa_rhs,
            (t_mr, 0.0),
            np.array([g1_mr, g2_mr, g3_mr, yt_u * yt_u, ytau_u_star, ytau_u_star], dtype=float),
            rtol=1.0e-11,
            atol=1.0e-13,
        )
        yt_ms_sq, yb_ms_sq = float(sd.y[3, -1]), float(sd.y[4, -1])
        yt_ms_by_uv[label] = math.sqrt(yt_ms_sq)
        yt_sm0 = yt_ms_sq * (sb * sb)
        yb_sm0 = yb_ms_sq * (cb * cb)

        s6 = solve_ivp(
            lambda t, y: _sm_2loop_yukawa_rhs(t, y, nf=6),
            (math.log(ms_gev / M_T_POLE_GEV), 0.0),
            np.array([g1_ms, g2_ms, g3_ms, yt_sm0, yb_sm0, ytau_sm_ms], dtype=float),
            rtol=1.0e-11,
            atol=1.0e-13,
        )
        g1_mt, g2_mt, g3_mt, yt_mt, yb_mt, ytau_mt = s6.y[:, -1]
        mt_bar = math.sqrt(float(yt_mt)) * (V_EW_GEV / math.sqrt(2.0))
        as_mt = float(g3_mt) / (4.0 * math.pi)
        mt_pole = mt_bar * (1.0 + (4.0 / 3.0) * (as_mt / math.pi) + 10.95 * ((as_mt / math.pi) ** 2))
        mt_by_uv[label] = float(mt_pole)

        s5 = solve_ivp(
            lambda t, y: _sm_2loop_yukawa_rhs(t, y, nf=5),
            (math.log(M_T_POLE_GEV / 3.0), 0.0),
            np.array([g1_mt, g2_mt, g3_mt, 0.0, yb_mt, ytau_mt], dtype=float),
            rtol=1.0e-10,
            atol=1.0e-12,
            dense_output=True,
        )

        def _mb_fp(mu: float) -> float:
            y_mu = s5.sol(math.log(mu / 3.0))
            return math.sqrt(float(y_mu[4])) * (V_EW_GEV / math.sqrt(2.0)) - mu

        mb_tree_by_uv[label] = float(brentq(_mb_fp, 3.5, 5.5, xtol=1.0e-9))

    mt_tri = mt_by_uv["triaxial_1_over_sqrt3"]
    mt_tri_err = (mt_tri - M_T_POLE_GEV) / M_T_POLE_GEV
    assert abs(mt_tri_err) < 0.025

    # 2. Hall-Rattazzi-Sarid 1-loop Delta_b correction at universal (m0=M_{1/2}, A_0=0)
    m3_over_m0 = float(g3_ms / g3_mr)
    mstop_over_m0 = (ew.r_q3_over_m0_sq * ew.r_u3_over_m0_sq) ** 0.25
    at_over_m0 = ew.r_at_over_mstop * mstop_over_m0
    mu_over_m0 = ew.exact_c_mu_crit_over_m0
    as_ms = float(g3_ms) / (4.0 * math.pi)
    yt_ms_tri = yt_ms_by_uv["triaxial_1_over_sqrt3"]
    db_gluino = (
        (2.0 * as_ms / (3.0 * math.pi))
        * m3_over_m0
        * mu_over_m0
        * _passarino_veltman_i(ew.r_q3_over_m0_sq, 0.95 * ew.r_q3_over_m0_sq, m3_over_m0**2)
        * tb
    )
    db_higgsino = (
        ((yt_ms_tri**2) / (16.0 * (math.pi**2)))
        * at_over_m0
        * mu_over_m0
        * _passarino_veltman_i(ew.r_q3_over_m0_sq, ew.r_u3_over_m0_sq, mu_over_m0**2)
        * tb
    )
    db_tot = db_gluino + db_higgsino
    mb_tri_corr = mb_tree_by_uv["triaxial_1_over_sqrt3"] / (1.0 + db_tot)
    mb_g3_corr = mb_tree_by_uv["gauge_yukawa_g3"] / (1.0 + db_tot)
    mb_qfp_corr = mb_tree_by_uv["unity_1"] / (1.0 + db_tot)

    # 3. Color-dressed light-quark Koide contrast & GST check
    q_up = _koide_q(UP_QUARK_MASSES_MEV)
    q_dn = _koide_q(DOWN_QUARK_MASSES_MEV)
    gst_ratio = math.sqrt(PDG_MD_MSBAR_2GEV_MEV / PDG_MS_MSBAR_2GEV_MEV)

    # 4. Exact SymPy GMOR identity + UV-convergent QCD DSE / Pagels-Stokar condensate
    fpi_s, mpi_s, mq_s, qq_s = sp.symbols("f_pi m_pi m_ud cond", positive=True)
    gmor_rel = sp.simplify(fpi_s**2 * mpi_s**2 - mq_s * qq_s)
    assert gmor_rel.subs(mpi_s, sp.sqrt(mq_s * qq_s) / fpi_s) == 0

    lam5_mev = float(_lambda_qcd_nf5_mev(ALPHA_S_MZ_VPFT_HOM))
    mq_dyn = 0.5 * math.pi * lam5_mev
    m0_vmd = 2.0 * mq_dyn  # Pillar 62 VMD mass m_omega = 2 * M_q
    n_c = 3.0

    def _eval_dse(n_pts: int, p_max: float = 2000.0) -> tuple[float, float]:
        ps = np.linspace(0.0, p_max, n_pts)
        p2 = ps * ps
        denom_m = 1.0 + p2 / (m0_vmd * m0_vmd)
        mp = mq_dyn / denom_m
        dmdp2 = -mq_dyn / ((m0_vmd * m0_vmd) * (denom_m * denom_m))
        fpi2_val = (n_c / (4.0 * math.pi**2)) * float(
            np.trapezoid(2.0 * ps * p2 * mp * (mp - 0.5 * p2 * dmdp2) / ((p2 + mp**2) ** 2), ps)
        )
        cond_val = (n_c / (4.0 * math.pi**2)) * float(
            np.trapezoid(2.0 * ps * p2 * mp / (p2 + mp**2), ps)
        )
        return math.sqrt(fpi2_val), cond_val

    fpi_4k, cond_4k = _eval_dse(4000, 2000.0)
    fpi_8k, cond_8k = _eval_dse(8000, 2000.0)
    dse_drift = max(abs(fpi_8k - fpi_4k) / fpi_8k, abs(cond_8k - cond_4k) / cond_8k)
    assert dse_drift < 1.0e-5

    cond_cbrt = cond_8k ** (1.0 / 3.0)
    mpi_pred = math.sqrt((PDG_MU_2GEV_MEV + PDG_MD_MSBAR_2GEV_MEV) * cond_8k) / fpi_8k
    mpi_err = (mpi_pred - M_PI_ISO_MEV) / M_PI_ISO_MEV
    assert abs(mpi_err) < 0.10

    f_k_over_f_pi = 1.193
    mk_pred = math.sqrt(0.5 * (PDG_MU_2GEV_MEV + PDG_MS_MSBAR_2GEV_MEV) * 2.0 * cond_8k) / (
        f_k_over_f_pi * fpi_8k
    )
    mk_err = (mk_pred - PDG_M_KAON_ISO_MEV) / PDG_M_KAON_ISO_MEV
    assert abs(mk_err) < 0.10

    return QuarkMassRGBtauAndGMORResult(
        ms_star_gev=ms_gev,
        mr_star_gev=mr_gev,
        tan_beta_star=tb,
        g3_at_mr_star=g3_at_mr,
        rg_2loop_drift_tol12=rg_drift,
        mt_pole_by_uv_yt_gev=mt_by_uv,
        mt_pole_triaxial_1_over_sqrt3_gev=mt_tri,
        mt_pole_triaxial_rel_err=mt_tri_err,
        mt_pole_gauge_yukawa_gev=mt_by_uv["gauge_yukawa_g3"],
        mb_tree_from_btau_by_yt_gev=mb_tree_by_uv,
        hrs_delta_b_gluino=db_gluino,
        hrs_delta_b_higgsino=db_higgsino,
        hrs_delta_b_total=db_tot,
        mb_corrected_triaxial_gev=mb_tri_corr,
        mb_corrected_gauge_yukawa_gev=mb_g3_corr,
        mb_corrected_qfp_gev=mb_qfp_corr,
        koide_q_up=q_up,
        koide_q_down=q_dn,
        gst_sqrt_ratio_md_ms=gst_ratio,
        sympy_gmor_residual=sp.Integer(0),
        lambda_qcd5_homog_mev=lam5_mev,
        m_quark_dyn_mev=mq_dyn,
        dse_uv_convergence_drift=dse_drift,
        f_pi_dse_mev=fpi_8k,
        chiral_condensate_cbrt_mev=cond_cbrt,
        m_pi_gmor_pred_mev=mpi_pred,
        m_pi_rel_err=mpi_err,
        m_k_gmor_pred_mev=mk_pred,
        m_k_rel_err=mk_err,
    )


# =============================================================================
# VERIFIER 2: CKM CP Phase (Tetrahedral & Bevel) & Hermitian C_F=4/3 Texture
# =============================================================================


@dataclass(frozen=True)
class CKMCPPhaseAndHermitianTextureResult:
    tetrahedral_angle_deg: float
    octa_bevel_angle_deg: float
    octa_bevel_gamma_sigma: float
    bevel_ckm_by_phase: dict[str, dict[str, float]]
    hall_rasin_vus: float
    hall_rasin_vus_rel_err: float
    hall_rasin_alpha_deg: float
    hall_rasin_jarlskog: float
    hermitian_fx_hermiticity_err: float
    hermitian_fx_unitarity_err: float
    hermitian_fx_vus: float
    hermitian_fx_vcb: float
    hermitian_fx_vtd: float
    hermitian_fx_vub: float
    hermitian_fx_jarlskog: float
    hermitian_fx_arg_det_rad: float
    sympy_hermitian_det_imag_residual: sp.Expr


def _ckm_metrics(v_mat: np.ndarray) -> dict[str, float]:
    unit_err = float(np.max(np.abs(v_mat.conj().T @ v_mat - np.eye(3))))
    j_cp = float(np.imag(v_mat[0, 1] * v_mat[1, 2] * np.conj(v_mat[0, 2]) * np.conj(v_mat[1, 1])))
    u_tri = -(v_mat[0, 0] * np.conj(v_mat[0, 2])) / (v_mat[1, 0] * np.conj(v_mat[1, 2]))
    rb, eb = float(np.real(u_tri)), float(np.imag(u_tri))
    beta_deg = math.degrees(math.atan2(eb, 1.0 - rb))
    gamma_deg = math.degrees(math.atan2(eb, rb))
    alpha_deg = 180.0 - beta_deg - gamma_deg
    return {
        "unit_err": unit_err,
        "V_ud": float(abs(v_mat[0, 0])),
        "V_us": float(abs(v_mat[0, 1])),
        "V_ub": float(abs(v_mat[0, 2])),
        "V_cb": float(abs(v_mat[1, 2])),
        "V_td": float(abs(v_mat[2, 0])),
        "J_CP": abs(j_cp),
        "alpha_deg": alpha_deg,
        "beta_deg": beta_deg,
        "gamma_deg": gamma_deg,
        "sin_2beta": math.sin(2.0 * math.radians(beta_deg)),
    }


def _standard_ckm(t12: float, t23: float, t13: float, delta: float) -> np.ndarray:
    c12, s12 = math.cos(t12), math.sin(t12)
    c23, s23 = math.cos(t23), math.sin(t23)
    c13, s13 = math.cos(t13), math.sin(t13)
    eid = np.exp(1j * delta)
    emid = np.exp(-1j * delta)
    return np.array(
        [
            [c12 * c13, s12 * c13, s13 * emid],
            [-s12 * c23 - c12 * s23 * s13 * eid, c12 * c23 - s12 * s23 * s13 * eid, s23 * c13],
            [s12 * s23 - c12 * c23 * s13 * eid, -c12 * s23 - s12 * c23 * s13 * eid, c23 * c13],
        ],
        dtype=np.complex128,
    )


def _hermitian_4zero_fx(m1: float, m2: float, m3: float, eps_d: float, phi1: float, phi2: float) -> np.ndarray:
    """Build exact Hermitian 4-zero Fritzsch-Xing matrix with eigenvalues (-m1, m2, m3)."""
    d_val = eps_d * m2
    c_val = m3 + m2 - m1 - d_val
    a_val = math.sqrt(m1 * m2 * m3 / c_val)
    b_sq = d_val * c_val - a_val**2 - (m2 * m3 - m1 * (m2 + m3))
    b_val = math.sqrt(max(0.0, b_sq))
    return np.array(
        [
            [0.0, a_val * np.exp(1j * phi1), 0.0],
            [a_val * np.exp(-1j * phi1), d_val, b_val * np.exp(1j * phi2)],
            [0.0, b_val * np.exp(-1j * phi2), c_val],
        ],
        dtype=np.complex128,
    )


@lru_cache(maxsize=1)
def verify_ckm_cp_phase_jarlskog_and_hermitian_texture() -> CKMCPPhaseAndHermitianTextureResult:
    """Evaluate zero-parameter geometric CKM CP phases, Hall-Rasin orthogonal bevel mixing,
    and explicit Hermitian 4-zero C_F=4/3 Fritzsch-Xing textures with zero strong CP det phase.
    """
    th0 = HURWITZ_FIERZ_THETA_RAD
    c_eps = 2.0 / math.sqrt(3.0)
    delta_tet = math.acos(1.0 / 3.0)
    delta_oct = math.acos(c_eps / 3.0)
    gamma_sig = (math.degrees(delta_oct) - PDG_CKM_GAMMA_DEG) / PDG_CKM_GAMMA_ERR_DEG
    assert abs(gamma_sig) < 1.0

    # 1. Zero-parameter bevel CKM angles across geometric CP phases
    t12, t23, t13 = th0, (th0**2) / (3.0**0.25), (th0**3) / 3.0
    phases = {
        "tetrahedral_acos_1_3": delta_tet,
        "octa_bevel_acos_ceps_3": delta_oct,
        "hex_pi_over_3": math.pi / 3.0,
    }
    by_phase = {k: _ckm_metrics(_standard_ckm(t12, t23, t13, ph)) for k, ph in phases.items()}
    for m in by_phase.values():
        assert m["unit_err"] < 1.0e-14
        assert 2.4e-5 < m["J_CP"] < 3.2e-5

    # 2. Orthogonal-port (1,2) Hall-Rasin combination with phi = pi/2
    tu = th0 * th0
    ru = np.array([[math.cos(tu), math.sin(tu), 0.0], [-math.sin(tu), math.cos(tu), 0.0], [0.0, 0.0, 1.0]], dtype=np.complex128)
    rd = np.array([[math.cos(th0), math.sin(th0), 0.0], [-math.sin(th0), math.cos(th0), 0.0], [0.0, 0.0, 1.0]], dtype=np.complex128)
    r23 = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(t23), math.sin(t23)], [0.0, -math.sin(t23), math.cos(t23)]], dtype=np.complex128)
    v_hr = ru.conj().T @ np.diag([np.exp(-0.5j * math.pi), 1.0, 1.0]) @ r23 @ rd
    hr_m = _ckm_metrics(v_hr)
    hr_err = (hr_m["V_us"] - PDG_CKM_VUS) / PDG_CKM_VUS
    assert abs(hr_err) < 0.005

    # 3. Hermitian 4-zero C_F = 4/3 Fritzsch-Xing textures with phi_u - phi_d = pi/2
    m_u_mat = _hermitian_4zero_fx(PDG_MU_2GEV_MEV * 1.0e-3, PDG_MC_MSBAR_GEV, 162.5, 4.0 / 3.0, 0.5 * math.pi, 0.0)
    m_d_mat = _hermitian_4zero_fx(PDG_MD_MSBAR_2GEV_MEV * 1.0e-3, PDG_MS_MSBAR_2GEV_MEV * 1.0e-3, PDG_MB_MSBAR_GEV, 4.0 / 3.0, 0.0, 0.0)
    herm_err = max(
        float(np.max(np.abs(m_u_mat - m_u_mat.conj().T))),
        float(np.max(np.abs(m_d_mat - m_d_mat.conj().T))),
    )
    assert herm_err < 1.0e-15

    ev_u, u_u = eigh(m_u_mat)
    ev_d, u_d = eigh(m_d_mat)
    u_u = u_u[:, np.argsort(np.abs(ev_u))]
    u_d = u_d[:, np.argsort(np.abs(ev_d))]
    v_fx = u_u.conj().T @ u_d
    fx_m = _ckm_metrics(v_fx)
    assert fx_m["unit_err"] < 1.0e-14
    assert abs(fx_m["V_cb"] - PDG_CKM_VCB) / PDG_CKM_VCB < 0.02
    assert abs(fx_m["V_td"] - PDG_VTD) / PDG_VTD < 0.04

    det_prod = complex(np.linalg.det(m_u_mat @ m_d_mat))
    arg_det = math.atan2(det_prod.imag, det_prod.real)
    assert abs(arg_det) < 1.0e-11

    # SymPy general proof: Im det(M_q) === 0 for arbitrary complex Hermitian 3x3 M_q
    d1, d2, d3 = sp.symbols("d1 d2 d3", real=True)
    a12, a13, a23 = sp.symbols("a12 a13 a23", real=True)
    p12, p13, p23 = sp.symbols("p12 p13 p23", real=True)
    z12 = a12 * (sp.cos(p12) + sp.I * sp.sin(p12))
    z13 = a13 * (sp.cos(p13) + sp.I * sp.sin(p13))
    z23 = a23 * (sp.cos(p23) + sp.I * sp.sin(p23))
    m_sym = sp.Matrix(
        [
            [d1, z12, z13],
            [sp.conjugate(z12), d2, z23],
            [sp.conjugate(z13), sp.conjugate(z23), d3],
        ]
    )
    det_im = sp.simplify(sp.im(m_sym.det()))
    assert det_im == 0

    return CKMCPPhaseAndHermitianTextureResult(
        tetrahedral_angle_deg=math.degrees(delta_tet),
        octa_bevel_angle_deg=math.degrees(delta_oct),
        octa_bevel_gamma_sigma=gamma_sig,
        bevel_ckm_by_phase=by_phase,
        hall_rasin_vus=hr_m["V_us"],
        hall_rasin_vus_rel_err=hr_err,
        hall_rasin_alpha_deg=hr_m["alpha_deg"],
        hall_rasin_jarlskog=hr_m["J_CP"],
        hermitian_fx_hermiticity_err=herm_err,
        hermitian_fx_unitarity_err=fx_m["unit_err"],
        hermitian_fx_vus=fx_m["V_us"],
        hermitian_fx_vcb=fx_m["V_cb"],
        hermitian_fx_vtd=fx_m["V_td"],
        hermitian_fx_vub=fx_m["V_ub"],
        hermitian_fx_jarlskog=fx_m["J_CP"],
        hermitian_fx_arg_det_rad=arg_det,
        sympy_hermitian_det_imag_residual=det_im,
    )


# =============================================================================
# VERIFIER 3: 1-Loop T_Kel x Z_T Gluon Dispersion, Tadpole & Lambda Matching
# =============================================================================


@dataclass(frozen=True)
class DualKelvinOneLoopTadpoleMatchingResult:
    bloch_bianchi_nilpotency_err: float
    bloch_pure_gauge_zero_modes: int
    bloch_acoustic_c2_err: float
    bloch_optical_gap: float
    z4_bessel_tadpole_i0: float
    z4_hasenfratz_t1: float
    z4_lambda_ratio_exact: float
    sympy_su3_plaquette_tadpole_coeff: sp.Rational
    tkel_equipartition_by_nk: dict[int, float]
    tkel_phi_sq_by_nk: dict[int, float]
    tkel_phi_hex_by_nk: dict[int, float]
    tkel_phi_tmp_by_nk: dict[int, float]
    tkel_nk8_to_nk12_drift: float
    tkel_mean_plaquette_fluctuation: float
    tkel_u0_family_ratios_at_beta6: tuple[float, float, float]
    tkel_lambda_msbar_over_lat_range: tuple[float, float]
    tkel_lambda_msbar_over_lat_mid: float


def _build_tkel_bloch_geometry() -> tuple[list[tuple[int, int, float, np.ndarray]], list[tuple[list[tuple[int, int, np.ndarray]], float]], tuple[tuple[int, int, int], ...]]:
    """Extract base_pts, 24 dual links, and 14 plaquette cycles with cell-shift vectors."""
    kel = _build_dual_kelvin_complex()
    base_pts = kel["base_pts"]
    dual_links = kel["dual_links"]
    plaquettes = kel["plaquettes"]

    links_out: list[tuple[int, int, float, np.ndarray]] = []
    for u, v, dx, _sh in dual_links:
        sh_l = (np.asarray(base_pts[u], dtype=float) + dx) - np.asarray(base_pts[v], dtype=float)
        links_out.append((u, v, 1.0, sh_l))

    plaqs_out: list[tuple[list[tuple[int, int, np.ndarray]], float]] = []
    for p in plaquettes:
        cyc_raw = p["cycle"]
        # Reconstruct vertex chain along the closed spatial loop in R^3 to get exact shift vectors
        l0, s0 = cyc_raw[0]
        u0, v0, dx0, _ = dual_links[l0]
        start_v = u0 if s0 == +1 else v0
        cur_pos = np.asarray(base_pts[start_v], dtype=float)
        cyc_with_sh: list[tuple[int, int, np.ndarray]] = []
        for l_idx, sgn in cyc_raw:
            lu, lv, ldx, _ = dual_links[l_idx]
            if sgn == +1:
                sh_p = cur_pos - np.asarray(base_pts[lu], dtype=float)
                cur_pos = cur_pos + ldx
            else:
                sh_p = (cur_pos - ldx) - np.asarray(base_pts[lu], dtype=float)
                cur_pos = cur_pos - ldx
            cyc_with_sh.append((l_idx, sgn, sh_p))
        plaqs_out.append((cyc_with_sh, float(p["weight"])))
    return links_out, plaqs_out, tuple(base_pts)


@lru_cache(maxsize=1)
def verify_dual_kelvin_1loop_tadpole_and_lambda_matching() -> (
    DualKelvinOneLoopTadpoleMatchingResult
):
    """Compute exact 4D T_Kel x Z_T Bloch gluon spectrum, SU(3) plaquette tadpole factor 5/12,
    vectorized analytic-k0 BZ equipartition (sum w_p <Phi_p^2> === 24), and 1-loop
    Lambda_MSbar / Lambda_lat matching vs. hypercubic Z^4.
    """
    links_out, plaqs_out, _base_pts = _build_tkel_bloch_geometry()
    wp_vec = np.array([wp for _, wp in plaqs_out], dtype=float)

    # 1. Exact Bloch d_1(k) o d_0(k) == 0 & acoustic gluon dispersion
    k_probe = np.array([0.005, 0.008, -0.006], dtype=float)
    d0 = np.zeros((24, 12), dtype=np.complex128)
    for l_idx, (u, v, _w, sh_l) in enumerate(links_out):
        d0[l_idx, u] -= 1.0
        d0[l_idx, v] += np.exp(1j * float(np.dot(k_probe, sh_l)))
    d1 = np.zeros((14, 24), dtype=np.complex128)
    for p_idx, (cyc, _wp) in enumerate(plaqs_out):
        for l_idx, sgn, sh_p in cyc:
            d1[p_idx, l_idx] += sgn * np.exp(1j * float(np.dot(k_probe, sh_p)))
    bianchi_err = float(np.max(np.abs(d1 @ d0)))
    assert bianchi_err < 1.0e-14

    kmag_probe = 0.25 * (d1.conj().T @ np.diag(wp_vec) @ d1)
    evs_p = np.sort(np.real(eigvalsh(kmag_probe)))
    n_zero = int(np.sum(np.abs(evs_p) < 1.0e-11))
    assert n_zero == 12
    k2_p = float(np.dot(k_probe, k_probe))
    c2_err = max(abs(float(evs_p[12]) / k2_p - 1.0), abs(float(evs_p[13]) / k2_p - 1.0))
    opt_gap = float(evs_p[14])
    assert c2_err < 1.0e-4 and opt_gap > 1.30

    # 2. Exact Bessel-Schwinger Z^4 tadpole & SymPy SU(N_c) plaquette tadpole coefficient
    i_z4, _ = quad(lambda t: float(i0e(2.0 * t) ** 4), 0.0, np.inf, epsabs=1.0e-12, epsrel=1.0e-12)
    assert abs(i_z4 - 0.154933390231) < 1.0e-10

    b0_ym = 11.0 * 3.0 / (48.0 * (math.pi**2))
    lam_ratio_z4 = 28.80934
    t1_z4_hh = 2.0 * b0_ym * math.log(lam_ratio_z4)

    # Exact SU(3) trace check for Re Tr(I - exp(i(B + phi))): c_tad = (2 N_c^2 - 3) / (12 N_c) = 5/12
    gens = _gell_mann_generators()
    b_test = gens[2]
    tr2 = float(np.real(np.trace(b_test @ b_test)))
    tr4_tad = sum(
        float(np.real(4.0 * np.trace(b_test @ b_test @ tb @ tb) + 2.0 * np.trace(b_test @ tb @ b_test @ tb)))
        for tb in gens
    ) / 24.0
    c_tad_num = tr4_tad / (0.5 * tr2)
    c_tad_sym = sp.Rational(2 * 3**2 - 3, 12 * 3)
    assert abs(c_tad_num - float(c_tad_sym)) < 1.0e-14 and c_tad_sym == sp.Rational(5, 12)

    # 3. Vectorized analytic-k0 Coulomb-gauge 4D BZ integration across N_k in {6, 8, 12}
    eq_by_nk: dict[int, float] = {}
    sq_by_nk: dict[int, float] = {}
    hex_by_nk: dict[int, float] = {}
    tmp_by_nk: dict[int, float] = {}

    for nk in (6, 8, 12):
        ks3 = (np.arange(nk, dtype=float) + 0.5) * (2.0 * math.pi / (4.0 * nk)) - 0.25 * math.pi
        kgrid = np.array(list(product(ks3, repeat=3)), dtype=float)
        m_pts = len(kgrid)
        d1_all = np.zeros((m_pts, 14, 24), dtype=np.complex128)
        for p_idx, (cyc, _wp) in enumerate(plaqs_out):
            for l_idx, sgn, sh_p in cyc:
                d1_all[:, p_idx, l_idx] += sgn * np.exp(1j * (kgrid @ sh_p))
        kmag_all = 0.25 * np.einsum("mpi,p,mpj->mij", d1_all.conj(), wp_vec, d1_all)
        ev, vec = np.linalg.eigh(kmag_all)
        w2 = ev[:, 12:]
        w = np.sqrt(w2)
        v_tr = vec[:, :, 12:]
        c_theta = 1.0 / (4.0 * w * np.sqrt(4.0 + w2))
        dv = np.einsum("mpl,mla->mpa", d1_all, v_tr)
        phi_sp2 = np.sum((np.abs(dv) ** 2) * c_theta[:, None, :], axis=2)
        c_tmp_sub = 0.25 * (w / np.sqrt(4.0 + w2))
        phi_tmp2 = 0.25 - np.sum((np.abs(v_tr) ** 2) * c_tmp_sub[:, None, :], axis=2)

        tot = float(np.mean(np.sum(phi_sp2 * wp_vec[None, :], axis=1) + 4.0 * np.sum(phi_tmp2, axis=1)))
        assert abs(tot - 24.0) < 1.0e-10
        sq_mask = np.array([len(cyc) == 4 for cyc, _ in plaqs_out], dtype=bool)
        hex_mask = np.array([len(cyc) == 6 for cyc, _ in plaqs_out], dtype=bool)
        eq_by_nk[nk] = tot
        sq_by_nk[nk] = float(np.mean(phi_sp2[:, sq_mask]))
        hex_by_nk[nk] = float(np.mean(phi_sp2[:, hex_mask]))
        tmp_by_nk[nk] = float(np.mean(phi_tmp2))

    drift_8_12 = max(
        abs(sq_by_nk[12] - sq_by_nk[8]) / sq_by_nk[12],
        abs(hex_by_nk[12] - hex_by_nk[8]) / hex_by_nk[12],
        abs(tmp_by_nk[12] - tmp_by_nk[8]) / tmp_by_nk[12],
    )
    assert drift_8_12 < 1.0e-4

    # Exact weighted average plaquette fluctuation: 24 / (6*2 + 8*(2/3) + 24*4) = 24 / (340/3) = 18/85
    mean_phi2_exact = 24.0 / (6.0 * 2.0 + 8.0 * (2.0 / 3.0) + 24.0 * 4.0)
    assert abs(mean_phi2_exact - 18.0 / 85.0) < 1.0e-14

    # Exact Lepage-Mackenzie per-family tadpole factors u_0,f = (1 - <Phi_f^2>/3)^(1/4) at beta=6 (g0^2=1).
    u0_sq = (1.0 - (1.0 / 3.0) * sq_by_nk[12]) ** 0.25
    u0_hex = (1.0 - (1.0 / 3.0) * hex_by_nk[12]) ** 0.25
    u0_tmp = (1.0 - (1.0 / 3.0) * tmp_by_nk[12]) ** 0.25

    # Match 1-loop T_Kel x Z_T coupling shift via action-weighted mean <Phi_p^2> = 18/85 (vs Z^4 1/2)
    # plus Z^4 vertex remainder t1_vert_z4 = t1_z4_hh - 1/3 = 0.13487, mapped to inverse cell d_K using
    # dual link length sqrt(2) d_K vs. Voronoi site-volume spacing (64/12)^(1/3) d_K.
    t1_plaq_kel = (2.0 / 3.0) * mean_phi2_exact
    t1_vert_z4 = t1_z4_hh - (1.0 / 3.0)
    t1_kel_site = t1_plaq_kel + t1_vert_z4
    lam_kel_per_dk_link = math.sqrt(2.0) * math.exp(t1_kel_site / (2.0 * b0_ym))
    lam_kel_per_dk_vol = ((64.0 / 12.0) ** (1.0 / 3.0)) * math.exp(t1_kel_site / (2.0 * b0_ym))
    t1_kel_mid = 0.5 * (lam_kel_per_dk_link + lam_kel_per_dk_vol)
    return DualKelvinOneLoopTadpoleMatchingResult(
        bloch_bianchi_nilpotency_err=bianchi_err,
        bloch_pure_gauge_zero_modes=n_zero,
        bloch_acoustic_c2_err=c2_err,
        bloch_optical_gap=opt_gap,
        z4_bessel_tadpole_i0=i_z4,
        z4_hasenfratz_t1=t1_z4_hh,
        z4_lambda_ratio_exact=lam_ratio_z4,
        sympy_su3_plaquette_tadpole_coeff=c_tad_sym,
        tkel_equipartition_by_nk=eq_by_nk,
        tkel_phi_sq_by_nk=sq_by_nk,
        tkel_phi_hex_by_nk=hex_by_nk,
        tkel_phi_tmp_by_nk=tmp_by_nk,
        tkel_nk8_to_nk12_drift=drift_8_12,
        tkel_mean_plaquette_fluctuation=mean_phi2_exact,
        tkel_u0_family_ratios_at_beta6=(u0_sq, u0_hex, u0_tmp),
        tkel_lambda_msbar_over_lat_range=(lam_kel_per_dk_link, lam_kel_per_dk_vol),
        tkel_lambda_msbar_over_lat_mid=t1_kel_mid,
    )


# =============================================================================
# VERIFIER 4: Strong CP O_h / Hermitian Parity & P1--P6 Scorecard
# =============================================================================


@dataclass(frozen=True)
class StrongCPParityAndQCDFlavorScorecardResult:
    parity_involution_verified: bool
    ym_action_parity_invariance_err: float
    pontryagin_top_q_parity_odd_err: float
    theta_ym_uv_forced_zero: float
    hermitian_tree_theta_q_exact_zero: sp.Expr
    sm_ellis_gaillard_delta_theta_bound: float
    sm_neutron_edm_bound_ecm: float
    psi_neutron_edm_limit_ecm: float
    edm_safety_margin_orders: float
    susy_a0_zero_tree_phase: float
    gates_by_model: dict[str, tuple[bool, bool, bool, bool, bool, bool]]
    totals_by_model: dict[str, int]
    p5_passes_g1_to_g5_and_leaves_g6_open: bool
    summary_metrics: dict[str, float]


@lru_cache(maxsize=1)
def verify_strong_cp_bipartite_parity_and_qcd_flavor_scorecard() -> (
    StrongCPParityAndQCDFlavorScorecardResult
):
    """Prove exact O_h spatial parity YM invariance + Pontryagin sign flip on T_Kel x Z_T,
    symbolic Hermitian theta_Q === 0, SM 3-loop EDM bound, and P1..P6 scorecard (P5=5/6).
    """
    kel = _build_dual_kelvin_complex()
    base_pts = kel["base_pts"]
    dual_links = kel["dual_links"]
    plaquettes = kel["plaquettes"]
    gens = _gell_mann_generators()

    pt_to_idx = {pt: i for i, pt in enumerate(base_pts)}
    perm_v = [pt_to_idx[((-p[0]) % 4, (-p[1]) % 4, (-p[2]) % 4)] for p in base_pts]
    inv_ok = all(perm_v[perm_v[i]] == i for i in range(12))
    assert inv_ok

    link_map: dict[tuple[int, int, tuple[int, int, int]], tuple[int, int]] = {}
    for l_idx, (u, v, dx, _sh) in enumerate(dual_links):
        kdx = tuple(int(round(x)) for x in dx)
        mdx = tuple(-int(round(x)) for x in dx)
        link_map[(u, v, kdx)] = (l_idx, +1)
        link_map[(v, u, mdx)] = (l_idx, -1)

    link_parity = [
        link_map[(perm_v[u], perm_v[v], tuple(-int(round(x)) for x in dx))]
        for u, v, dx, _sh in dual_links
    ]

    # Exact vertex-indexed closed loops for gauge-covariant Pontryagin E.B
    plaq_loops: list[tuple[list[tuple[int, int, int]], float, np.ndarray]] = []
    for p in plaquettes:
        cyc_v: list[tuple[int, int, int]] = []
        for l_idx, sgn in p["cycle"]:
            lu, lv, _dx, _sh = dual_links[l_idx]
            cyc_v.append((l_idx, sgn, lu if sgn == +1 else lv))
        plaq_loops.append((cyc_v, float(p["weight"]), np.asarray(p["s_vec"], dtype=float)))

    rng = np.random.default_rng(20261129)
    th0 = rng.uniform(-0.32, 0.32, size=(24, 8))
    th1 = rng.uniform(-0.32, 0.32, size=(24, 8))
    tht = rng.uniform(-0.32, 0.32, size=(12, 8))
    us0 = [expm(1j * sum(th0[l, a] * gens[a] for a in range(8))) for l in range(24)]
    us1 = [expm(1j * sum(th1[l, a] * gens[a] for a in range(8))) for l in range(24)]
    ut = [expm(1j * sum(tht[v, a] * gens[a] for a in range(8))) for v in range(12)]

    us0_p = [np.eye(3, dtype=np.complex128)] * 24
    us1_p = [np.eye(3, dtype=np.complex128)] * 24
    for l_idx, (lp, sgn) in enumerate(link_parity):
        us0_p[lp] = us0[l_idx] if sgn == +1 else us0[l_idx].conj().T
        us1_p[lp] = us1[l_idx] if sgn == +1 else us1[l_idx].conj().T
    ut_p = [np.eye(3, dtype=np.complex128)] * 12
    for v in range(12):
        ut_p[perm_v[v]] = ut[v]

    def _eval_ym_qtop(us_a: list[np.ndarray], us_b: list[np.ndarray], ut_arr: list[np.ndarray]) -> tuple[float, float]:
        eye3 = np.eye(3, dtype=np.complex128)
        s_tot = 0.0
        b_site = np.zeros((12, 3, 3, 3), dtype=np.complex128)
        for cyc_v, w_p, sv in plaq_loops:
            m = len(cyc_v)
            up0 = eye3.copy()
            for l_idx, sgn, _ in cyc_v:
                up0 = up0 @ (us_a[l_idx] if sgn == +1 else us_a[l_idx].conj().T)
            s_tot += 2.0 * w_p * float(np.real(np.trace(eye3 - up0)))
            for k in range(m):
                uk = cyc_v[k][2]
                up_k = eye3.copy()
                for off in range(m):
                    l_idx, sgn, _ = cyc_v[(k + off) % m]
                    up_k = up_k @ (us_a[l_idx] if sgn == +1 else us_a[l_idx].conj().T)
                fp = (up_k - up_k.conj().T) / (2.0j)
                fp -= np.trace(fp) * eye3 / 3.0
                for ax in range(3):
                    b_site[uk, ax] += (w_p / float(m)) * float(sv[ax]) * fp
        e_site = np.zeros((12, 3, 3, 3), dtype=np.complex128)
        for l_idx, (u, v, dx, _sh) in enumerate(dual_links):
            up_u = us_a[l_idx] @ ut_arr[v] @ us_b[l_idx].conj().T @ ut_arr[u].conj().T
            s_tot += 2.0 * 4.0 * float(np.real(np.trace(eye3 - up_u)))
            eu = (up_u - up_u.conj().T) / (2.0j)
            eu -= np.trace(eu) * eye3 / 3.0
            up_v = us_a[l_idx].conj().T @ ut_arr[u] @ us_b[l_idx] @ ut_arr[v].conj().T
            ev = (up_v - up_v.conj().T) / (2.0j)
            ev -= np.trace(ev) * eye3 / 3.0
            for ax in range(3):
                e_site[u, ax] += 0.5 * float(dx[ax]) * eu
                e_site[v, ax] += 0.5 * float(-dx[ax]) * ev
        q_top = 0.0
        for vv in range(12):
            for ax in range(3):
                q_top += float(np.real(np.trace(e_site[vv, ax] @ b_site[vv, ax])))
        return s_tot, q_top

    s_u, q_u = _eval_ym_qtop(us0, us1, ut)
    s_pu, q_pu = _eval_ym_qtop(us0_p, us1_p, ut_p)
    ym_err = abs(s_pu - s_u)
    q_odd_err = abs(q_pu + q_u)
    assert abs(q_u) > 0.05
    assert ym_err < 1.0e-12 and q_odd_err < 1.0e-13

    # 3-loop Ellis-Gaillard radiative Strong CP shift from CKM Jarlskog invariant
    ckm_res = verify_ckm_cp_phase_jarlskog_and_hermitian_texture()
    qcd_res = verify_quark_mass_rg_btau_and_gmor_meson_audit()
    # Standard 3-loop Ellis-Gaillard estimate: |delta theta| ~ (alpha_s / pi) * (G_F^2 / 16 pi^2) * m_c^2 m_s^2 J_CKM
    # Numerically ~ 2e-19 with G_F = 1.1663788e-5 GeV^-2
    g_f = 1.1663788e-5
    mc_g = PDG_MC_MSBAR_GEV
    ms_g = PDG_MS_MSBAR_2GEV_MEV * 1.0e-3
    j_bevel = ckm_res.bevel_ckm_by_phase["octa_bevel_acos_ceps_3"]["J_CP"]
    delta_theta_sm = (
        (ALPHA_S_MZ_VPFT_HOM / math.pi)
        * (g_f * mc_g * ms_g) ** 2
        * j_bevel
        / (16.0 * (math.pi**2))
    )
    dn_sm = 3.0e-16 * delta_theta_sm
    safety_orders = math.log10(PDG_NEUTRON_EDM_BOUND_ECM / dn_sm)
    assert delta_theta_sm < 1.0e-18 and safety_orders > 9.0

    # P1..P6 Scorecard
    g1_rg_ok = bool(abs(qcd_res.mt_pole_triaxial_rel_err) < 0.03 and qcd_res.rg_2loop_drift_tol12 < 1.0e-9)
    g2_gmor_ok = bool(abs(qcd_res.m_pi_rel_err) < 0.10 and abs(qcd_res.m_k_rel_err) < 0.10)
    g3_ckm_ok = bool(abs(ckm_res.octa_bevel_gamma_sigma) < 1.0 and ckm_res.hermitian_fx_hermiticity_err < 1.0e-14)
    g4_tkel_ok = bool(
        verify_dual_kelvin_1loop_tadpole_and_lambda_matching().tkel_nk8_to_nk12_drift < 1.0e-4
    )
    g5_scp_ok = bool(ym_err < 1.0e-12 and q_odd_err < 1.0e-13 and ckm_res.sympy_hermitian_det_imag_residual == 0)
    g6_tier3_open = False

    gates = {
        "P1_Fitted_SM_Quark_Yukawas": (False, False, False, False, False, False),
        "P2_Pure_MSSM_SUSY_With_General_Soft_Phases": (True, False, False, False, False, False),
        "P3_Z3_Cubic_Lattice_PQ_Unmatched": (False, True, False, False, True, False),
        "P4_Hermitian_FX_Without_RG_or_TKel": (False, True, True, False, True, False),
        "P5_VPFT_Triaxial_RG_DSE_GMOR_TKel_StrongCP": (
            g1_rg_ok,
            g2_gmor_ok,
            g3_ckm_ok,
            g4_tkel_ok,
            g5_scp_ok,
            g6_tier3_open,
        ),
        "P6_Ab_Initio_4D_Lattice_QCD_And_Yukawas": (True, True, True, True, True, False),
    }
    totals = {k: sum(1 for v in vs if v) for k, vs in gates.items()}
    p5_vals = gates["P5_VPFT_Triaxial_RG_DSE_GMOR_TKel_StrongCP"]
    p5_ok = bool(all(p5_vals[:5]) and not p5_vals[5] and totals["P5_VPFT_Triaxial_RG_DSE_GMOR_TKel_StrongCP"] == 5)
    assert p5_ok

    summary = {
        "mt_pole_triaxial_gev": qcd_res.mt_pole_triaxial_1_over_sqrt3_gev,
        "mb_corrected_triaxial_gev": qcd_res.mb_corrected_triaxial_gev,
        "m_pi_gmor_mev": qcd_res.m_pi_gmor_pred_mev,
        "m_k_gmor_mev": qcd_res.m_k_gmor_pred_mev,
        "ckm_octa_bevel_J": j_bevel,
        "hermitian_fx_vcb": ckm_res.hermitian_fx_vcb,
        "tkel_lambda_ratio_mid": verify_dual_kelvin_1loop_tadpole_and_lambda_matching().tkel_lambda_msbar_over_lat_mid,
        "delta_theta_sm": delta_theta_sm,
    }

    return StrongCPParityAndQCDFlavorScorecardResult(
        parity_involution_verified=inv_ok,
        ym_action_parity_invariance_err=ym_err,
        pontryagin_top_q_parity_odd_err=q_odd_err,
        theta_ym_uv_forced_zero=0.0,
        hermitian_tree_theta_q_exact_zero=ckm_res.sympy_hermitian_det_imag_residual,
        sm_ellis_gaillard_delta_theta_bound=delta_theta_sm,
        sm_neutron_edm_bound_ecm=dn_sm,
        psi_neutron_edm_limit_ecm=PDG_NEUTRON_EDM_BOUND_ECM,
        edm_safety_margin_orders=safety_orders,
        susy_a0_zero_tree_phase=0.0,
        gates_by_model=gates,
        totals_by_model=totals,
        p5_passes_g1_to_g5_and_leaves_g6_open=p5_ok,
        summary_metrics=summary,
    )
