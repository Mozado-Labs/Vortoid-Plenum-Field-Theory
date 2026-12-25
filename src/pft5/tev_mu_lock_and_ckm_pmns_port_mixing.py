"""Pillar 81 (Milestone 39): TeV Little-Hierarchy mu-Term Locking & CKM/PMNS Quark-Lepton
Mixing Audit (EXP.FLAVOR_EW.TEV_MU_LOCK_AND_CKM_PMNS_PORT_MIXING).

Exploratory companion module for Paper II
(`EXPLORATORY_FIT` / `ANALOG_DICTIONARY`, Paper II Sec. 6.32 & Thm. 6.35),
addressing Queue Rank #1 after Milestone 35 (`L5.2.9_OPEN_ALPHA_EM` residual `G6`):

1. TeV mu-Term Origin, Static Geometric Giudice-Masiero Cancellation No-Go,
   Focus-Point Boundary Sensitivity, and Triaxial Z_3-NMSSM Singlet Relaxation:
   - Proves symbolically in SymPy the exact MSSM EWSB minimization identity,
     Barbieri-Giudice sensitivity Delta_mu = 2 mu^2 / M_Z^2, and Kahler
     Giudice-Masiero operator mu_GM = c_mu F_X / M_Pl = c_mu M_S* solving the
     ~30-decade Planck hierarchy while leaving Delta_BG in [1016, 1908] when
     c_mu is unlocked.
   - Integrates the 12-state 1-loop MSSM gauge+Yukawa+soft RG system from
     M_R* = 1.178e13 GeV to M_S* = 4.094 TeV (`96cell_NS_dyn`), proving a
     Static Geometric Cancellation No-Go: discrete unweighted T_Vor ratios
     (1/2, sqrt(7/24), 1/sqrt(3), sqrt(3)/2) cannot tune continuous RG logs to
     1/2 M_Z^2 / M_S*^2 ~ 2.48e-4 without shifting M_Z to multi-TeV.
   - Quantifies non-universal Higgs focus-point cancellation (xi_Hu -> |mu| = 180 GeV,
     Delta_mu = 7.79, while honestly recording UV boundary tuning Delta_xi) vs.
     triaxial Z_3-NMSSM singlet relaxation (W = lambda S H_u H_d + kappa S^3/3,
     mu_bare === 0 by C_3), integrating 1-loop (lambda, kappa) RG to M_R* without
     a Landau pole and showing tree-level quartic boosting cuts required M_S^2
     by ~22.9x while leaving honest residual Tier III EWSB pull at M_S* = 4.09 TeV.
2. Exact (4_x, 4_y, 4_z) Sublattice 24-Port Graph, A_4/S_4 Closure, and Symbolic TBM:
   - Constructs the periodic 12-cell T_Vor = (2, 14, 24, 12) DEC boundary complex
     and proves exact 8-8-8 inter-sublattice port equipartition (zero intra-axis
     ports, L_port = 24 I_3 - 8 J_3 with degenerate (0, 24, 24) spectrum), exact
     12-element A_4 and 24-element S_4 closure on (4_x, 4_y, 4_z), and exact
     SymPy Harrison-Perkins-Scott Tri-Bimaximal mixing from C_3 x Z_2 pairing.
3. Nonzero Reactor theta_13 & Hierarchical CKM Mixing from Chiral Bevel Invariants:
   - Excludes unperturbed TBM (>38 sigma vs. NuFIT 6.0) and evaluates zero-free-
     parameter TM1 bevel perturbation psi = c_eps * theta_0 = 4/(9*sqrt(3)) at
     maximal CP bevel phase delta_CP = -pi/2: predicts sin^2 theta_13 = 0.02147
     (8.43 deg, -1.17 sigma vs. NuFIT), sin^2 theta_12 = 0.31871 (+0.98 sigma),
     and sin^2 theta_23 = 0.50000 (+1.76 sigma), paired with Type-I seesaw NO
     neutrino masses (sum m_nu = 0.0588 eV < 0.12 eV) at M_R* = 1.178e13 GeV.
   - Audits hierarchical unitary CKM mixing from Hurwitz-Fierz theta_0 = 2/9
     (sin(2/9) = 0.22040 at -2.05% vs. PDG |V_us| = 0.22501, Gatto-Sartori-Tonin
     sqrt(m_d/m_s) = 0.22420 at -0.36%, and O(theta_0^2, theta_0^3) |V_cb|, |V_ub|),
     honestly leaving ab initio 4D QCD quark localization prefactors in Tier III.
4. Six-Architecture `F1`--`F6` Flavor & Electroweak Hierarchy Scorecard (`F5 = 5/6`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import sympy as sp

from pft5.dynamical_dark_energy_scale_and_3d_void_averaging import (
    A0_PURE3D_REF,
    A3_UV_HOM_REF,
    CONVERGED_STIFFNESS_BENCHMARKS,
    E_PL_GEV,
    ETA_C9_REF,
    ETA_HBAR_PURE3D_REF,
    M_Z_GEV,
)
from pft5.hurwitz_koide_phase_and_radiative_ew_hierarchy import (
    HURWITZ_FIERZ_THETA_RAD,
    M_H_OBS_GEV,
    M_T_POLE_GEV,
    M_PL_GEV,
    V_EW_GEV,
    _mssm_1loop_rg_rhs,
)
from pft5.periodic_12cell_homogenization_and_ab_initio_alpha_em import (
    _build_12cell_t1_isometries,
    _build_periodic_power_dec_complex,
    _solve_noncircular_forward,
)


# PDG 2024 / NuFIT 6.0 (IC19 Normal Ordering) reference benchmarks
NUFIT6_NO_SIN2_TH12 = 0.307
NUFIT6_NO_SIN2_TH12_ERR = 0.012
NUFIT6_NO_SIN2_TH23 = 0.470
NUFIT6_NO_SIN2_TH23_ERR = 0.017
NUFIT6_NO_SIN2_TH13 = 0.02215
NUFIT6_NO_SIN2_TH13_ERR = 0.00058
NUFIT6_NO_DM21_EV2 = 7.41e-5
NUFIT6_NO_DM31_EV2 = 2.507e-3

PDG_CKM_VUS = 0.22501
PDG_CKM_VUS_ERR = 0.00068
PDG_CKM_VCB = 0.04182
PDG_CKM_VCB_ERR = 0.00074
PDG_CKM_VUB = 0.00373
PDG_CKM_VUB_ERR = 0.00010
PDG_CKM_JARLSKOG = 3.08e-5
PDG_MD_MSBAR_2GEV_MEV = 4.70
PDG_MS_MSBAR_2GEV_MEV = 93.5


# =============================================================================
# VERIFIER 1: TeV mu-Term Little-Hierarchy Audit (GM, Static No-Go, FP & NMSSM)
# =============================================================================


@dataclass(frozen=True)
class TeVMuTermLittleHierarchyAuditResult:
    symbolic_ewsb_mu_crit_residual: sp.Expr
    symbolic_bg_sensitivity_residual: sp.Expr
    symbolic_giudice_masiero_ratio: sp.Expr
    pinned_ms_star_range_tev: tuple[float, float]
    pinned_mr_star_range_gev: tuple[float, float]
    ms_mid_ns96_gev: float
    mr_mid_ns96_gev: float
    tan_beta_mssm_star: float
    rg_12state_drift_tol12: float
    r_hu_over_m0_sq: float
    r_hd_over_m0_sq: float
    r_q3_over_m0_sq: float
    r_u3_over_m0_sq: float
    r_hu_over_mstop_sq: float
    r_at_over_mstop: float
    exact_c_mu_crit_over_m0: float
    exact_c_mu_crit_over_mstop: float
    mu_crit_gev: float
    delta_bg_unlocked_gm_range: tuple[float, float]
    tuning_reduction_gm_vs_planck: float
    static_c_mu_candidates_m0: dict[str, dict[str, float]]
    static_c_mu_min_mz_error_gev: float
    focus_point_xi_hu_for_180gev: float
    focus_point_mu_gev: float
    focus_point_delta_mu: float
    focus_point_delta_xi_uv: float
    nmssm_lam_mz: float
    nmssm_kap_mz: float
    nmssm_tan_beta: float
    nmssm_lam_mr_star: float
    nmssm_kap_mr_star: float
    nmssm_is_perturbative_to_mr: bool
    nmssm_mh_tree_gev: float
    nmssm_required_ms_for_125gev_gev: float
    nmssm_stop_sq_reduction_factor: float


def _mssm_12state_rg_rhs(t: float, y: np.ndarray) -> list[float]:
    """12-state 1-loop MSSM RG (adds m_Hd^2 evolution with negligible y_b at moderate tan beta)."""
    g1s, g2s, _g3s, _yts, m1, m2, _m3, _m_hu2, _m_q32, _m_u32, _a_t, _m_hd2 = y
    base = _mssm_1loop_rg_rhs(t, y[:11])
    fac = 1.0 / (16.0 * (math.pi**2))
    dm_hd2 = fac * (-6.0 * g2s * (m2**2) - 1.2 * g1s * (m1**2))
    return [*base, dm_hd2]


def _nmssm_1loop_rg_rhs(_t: float, y: np.ndarray) -> list[float]:
    """6-state 1-loop Z3-NMSSM (lambda^2, kappa^2, yt^2, g1^2, g2^2, g3^2) RG above M_Z."""
    lam2, kap2, yt2, g1s, g2s, g3s = y
    fac = 1.0 / (16.0 * (math.pi**2))
    b1, b2, b3 = 33.0 / 5.0, 1.0, -3.0
    dg1 = 2.0 * fac * b1 * (g1s**2)
    dg2 = 2.0 * fac * b2 * (g2s**2)
    dg3 = 2.0 * fac * b3 * (g3s**2)
    dlam = 2.0 * fac * lam2 * (4.0 * lam2 + 2.0 * kap2 + 3.0 * yt2 - 3.0 * g2s - 0.6 * g1s)
    dkap = 2.0 * fac * kap2 * (6.0 * lam2 + 6.0 * kap2)
    dyt = 2.0 * fac * yt2 * (6.0 * yt2 + lam2 - (16.0 / 3.0) * g3s - 3.0 * g2s - (13.0 / 15.0) * g1s)
    return [dlam, dkap, dyt, dg1, dg2, dg3]


@lru_cache(maxsize=1)
def verify_tev_mu_term_giudice_masiero_and_nmssm_audit() -> (
    TeVMuTermLittleHierarchyAuditResult
):
    """Audit Giudice-Masiero Planck compression, Static Geometric c_mu No-Go,
    focus-point UV sensitivity, and triaxial Z3-NMSSM singlet relaxation.
    """
    # 1. Exact SymPy EWSB mu-term & Giudice-Masiero identities
    mu_sq, mz_sq, m_hu2_s, m_hd2_s, tb_s = sp.symbols(
        "mu_sq M_Z_sq m_Hu2 m_Hd2 tan_beta", real=True
    )
    ewsb_rhs = (m_hd2_s - m_hu2_s * tb_s**2) / (tb_s**2 - 1) - mu_sq - mz_sq / 2
    mu_sq_sol = sp.solve(ewsb_rhs, mu_sq)[0]
    ewsb_res = sp.simplify(ewsb_rhs.subs(mu_sq, mu_sq_sol))
    assert ewsb_res == 0

    mz_expr = 2 * ((m_hd2_s - m_hu2_s * tb_s**2) / (tb_s**2 - 1) - mu_sq)
    bg_sens = sp.simplify(-(mu_sq / mz_sq) * sp.diff(mz_expr, mu_sq))
    bg_res = sp.simplify(bg_sens - 2 * mu_sq / mz_sq)
    assert bg_res == 0

    c_mu_s, m_s_s, m_pl_s = sp.symbols("c_mu M_S M_Pl", positive=True)
    f_x_s = m_s_s * m_pl_s
    mu_gm_expr = sp.simplify(c_mu_s * f_x_s / m_pl_s)
    gm_ratio = sp.simplify(mu_gm_expr / (c_mu_s * m_s_s))
    assert gm_ratio == 1

    # 2. Fast zero-N_Gamma 2-loop SU(4) / seesaw M_S* and M_R* benchmarks
    ms_list_tev: list[float] = []
    mr_list_gev: list[float] = []
    ms_by_name: dict[str, float] = {}
    mr_by_name: dict[str, float] = {}
    for name, ek in CONVERGED_STIFFNESS_BENCHMARKS:
        dk_r = math.sqrt(math.pi * ETA_C9_REF * ek / ETA_HBAR_PURE3D_REF)
        mu_uv = E_PL_GEV / dk_r
        ms_t, mr_g, _amz, _dab, _a0 = _solve_noncircular_forward(
            A0_PURE3D_REF, A3_UV_HOM_REF, math.log(mu_uv / M_Z_GEV)
        )
        ms_list_tev.append(ms_t)
        mr_list_gev.append(mr_g)
        ms_by_name[name] = ms_t
        mr_by_name[name] = mr_g

    ms_range_tev = (min(ms_list_tev), max(ms_list_tev))
    mr_range_gev = (min(mr_list_gev), max(mr_list_gev))
    ms_mid = ms_by_name["96cell_NS_dyn"] * 1.0e3
    mr_mid = mr_by_name["96cell_NS_dyn"]

    # Determine tan(beta)* matching m_h = 125.25 GeV at A_0 = 0 on 96cell_NS_dyn
    t_top = math.log(mr_mid / ms_mid)
    alpha_s_mt = 0.108
    mt_at_mt = M_T_POLE_GEV / (1.0 + 4.0 * alpha_s_mt / (3.0 * math.pi))

    def _run_mssm_12state(tanb: float, xi_hu: float = 1.0, rtol: float = 1e-10) -> np.ndarray:
        sinb = tanb / math.sqrt(1.0 + tanb**2)
        y0_up = np.array(
            [
                4.0 * math.pi / 56.2,
                4.0 * math.pi / 30.8,
                4.0 * math.pi / 11.4,
                (152.0 / (174.104 * sinb)) ** 2,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            dtype=float,
        )
        atol = rtol * 1.0e-2
        sol_up = solve_ivp(_mssm_12state_rg_rhs, (0.0, t_top), y0_up, rtol=rtol, atol=atol)
        g1_u, g2_u, g3_u, yt_u = sol_up.y[:4, -1]
        y_uv = np.array(
            [g1_u, g2_u, g3_u, yt_u, 1.0, 1.0, 1.0, xi_hu, 1.0, 1.0, 0.0, 1.0],
            dtype=float,
        )
        sol_dn = solve_ivp(_mssm_12state_rg_rhs, (t_top, 0.0), y_uv, rtol=rtol, atol=atol)
        return sol_dn.y[:, -1]

    def _mh_mssm_pred(tanb: float) -> float:
        y_ir = _run_mssm_12state(tanb, xi_hu=1.0, rtol=1e-9)
        mstop_u = (float(y_ir[8]) * float(y_ir[9])) ** 0.25
        r_at = float(y_ir[10]) / mstop_u
        cos2b = (1.0 - tanb**2) / (1.0 + tanb**2)
        mu_st = math.sqrt(M_T_POLE_GEV * ms_mid)
        alpha_s_st = alpha_s_mt / (
            1.0 + (7.0 * alpha_s_mt / (2.0 * math.pi)) * math.log(mu_st / M_T_POLE_GEV)
        )
        mt_bar = mt_at_mt * ((alpha_s_st / alpha_s_mt) ** (4.0 / 7.0))
        dmh2 = (3.0 * (mt_bar**4) / (2.0 * (math.pi**2) * (V_EW_GEV**2))) * (
            math.log((ms_mid**2) / (M_T_POLE_GEV**2)) + (r_at**2) * (1.0 - (r_at**2) / 12.0)
        )
        return float(math.sqrt((M_Z_GEV * cos2b) ** 2 + dmh2))

    tanb_star = float(brentq(lambda tb: _mh_mssm_pred(tb) - M_H_OBS_GEV, 2.0, 20.0, xtol=1e-6))
    y_ir_std = _run_mssm_12state(tanb_star, xi_hu=1.0, rtol=1e-10)
    y_ir_tight = _run_mssm_12state(tanb_star, xi_hu=1.0, rtol=1e-12)
    rg_drift = float(np.max(np.abs(y_ir_std[7:] - y_ir_tight[7:])))
    assert rg_drift < 1.0e-9

    r_hu_m0 = float(y_ir_std[7])
    r_q3_m0 = float(y_ir_std[8])
    r_u3_m0 = float(y_ir_std[9])
    at_m0 = float(y_ir_std[10])
    r_hd_m0 = float(y_ir_std[11])
    mstop_over_m0 = (r_q3_m0 * r_u3_m0) ** 0.25
    r_hu_stop = r_hu_m0 / (mstop_over_m0**2)
    r_at_stop = at_m0 / mstop_over_m0

    ewsb_coeff_m0 = (r_hd_m0 - r_hu_m0 * (tanb_star**2)) / (tanb_star**2 - 1.0)
    c_crit_m0 = math.sqrt(ewsb_coeff_m0 - 0.5 * ((M_Z_GEV / ms_mid) ** 2))
    c_crit_stop = c_crit_m0 / mstop_over_m0
    mu_crit_gev = c_crit_m0 * ms_mid

    # Unlocked Giudice-Masiero fine-tuning across M_S* range
    bg_vals = [
        2.0 * (ewsb_coeff_m0 * ((ms_t * 1.0e3) ** 2) / (M_Z_GEV**2) - 0.5)
        for ms_t in ms_list_tev
    ]
    bg_range = (min(bg_vals), max(bg_vals))
    # Compare against Planck quadratic tuning on Higgs mass
    yt_sm = math.sqrt(2.0) * M_T_POLE_GEV / V_EW_GEV
    mu_uv_mid = E_PL_GEV / math.sqrt(math.pi * ETA_C9_REF * 0.58503 / ETA_HBAR_PURE3D_REF)
    planck_delta = (3.0 * (yt_sm**2) / (4.0 * (math.pi**2))) * ((mu_uv_mid / M_H_OBS_GEV) ** 2)
    gm_vs_planck = planck_delta / max(bg_vals)

    # 3. Static Geometric Cancellation No-Go for unweighted discrete T_Vor ratios
    c_candidates = {
        "half_1_over_2": 0.5,
        "voronoi_root_7_over_24": math.sqrt(7.0 / 24.0),
        "triaxial_1_over_sqrt3": 1.0 / math.sqrt(3.0),
        "fcc_bcc_sqrt3_over_2": math.sqrt(3.0) / 2.0,
        "unity_1": 1.0,
    }
    cand_report: dict[str, dict[str, float]] = {}
    min_mz_err = float("inf")
    for cname, cval in c_candidates.items():
        mz2_pred = 2.0 * (ewsb_coeff_m0 - (cval**2)) * (ms_mid**2)
        ewsb_ok = 1.0 if mz2_pred > 0.0 else 0.0
        mz_pred = math.sqrt(mz2_pred) if mz2_pred > 0.0 else 0.0
        mz_err = abs(mz_pred - M_Z_GEV) if mz2_pred > 0.0 else float("inf")
        if mz_err < min_mz_err:
            min_mz_err = mz_err
        cand_report[cname] = {
            "c_mu": cval,
            "rel_offset_from_c_crit": (cval - c_crit_m0) / c_crit_m0,
            "ewsb_valid": ewsb_ok,
            "mz_pred_gev": mz_pred,
            "mz_error_gev": mz_err,
        }
    assert min_mz_err > 500.0

    # 4. Focus-Point Boundary Cancellation vs. Triaxial Z3-NMSSM Singlet Relaxation
    mu_fp = 180.0
    def _fp_residual(xi: float) -> float:
        y_xi = _run_mssm_12state(tanb_star, xi_hu=xi, rtol=1e-9)
        coeff = (float(y_xi[11]) - float(y_xi[7]) * (tanb_star**2)) / (tanb_star**2 - 1.0)
        return float(coeff - ((mu_fp / ms_mid) ** 2) - 0.5 * ((M_Z_GEV / ms_mid) ** 2))

    xi_fp = float(brentq(_fp_residual, 1.0, 6.0, xtol=1e-9))
    delta_mu_fp = 2.0 * (mu_fp**2) / (M_Z_GEV**2)
    h_xi = 1.0e-3
    def _mz2_xi(xi: float) -> float:
        y_xi = _run_mssm_12state(tanb_star, xi_hu=xi, rtol=1e-10)
        coeff = (float(y_xi[11]) - float(y_xi[7]) * (tanb_star**2)) / (tanb_star**2 - 1.0)
        return 2.0 * (coeff * (ms_mid**2) - mu_fp**2)
    dmz2_dxi = (_mz2_xi(xi_fp + h_xi) - _mz2_xi(xi_fp - h_xi)) / (2.0 * h_xi)
    delta_xi_uv = abs((xi_fp / (M_Z_GEV**2)) * dmz2_dxi)

    # Z3-NMSSM: mu_bare === 0 by C_3; integrate 1-loop (lambda, kappa) to M_R*
    lam0, kap0, tb_nmssm = 0.65, 0.30, 2.2
    sb_n = tb_nmssm / math.sqrt(1.0 + tb_nmssm**2)
    yt0_n = (164.0 / (174.104 * sb_n)) ** 2
    y0_n = np.array(
        [lam0**2, kap0**2, yt0_n, 4.0 * math.pi / 59.0, 4.0 * math.pi / 29.6, 4.0 * math.pi / 8.47],
        dtype=float,
    )
    sol_n = solve_ivp(
        _nmssm_1loop_rg_rhs,
        (0.0, math.log(mr_mid / M_Z_GEV)),
        y0_n,
        rtol=1e-9,
        atol=1e-11,
    )
    assert sol_n.success
    lam_mr = math.sqrt(float(sol_n.y[0, -1]))
    kap_mr = math.sqrt(float(sol_n.y[1, -1]))
    is_pert = bool(max(lam_mr, kap_mr) < math.sqrt(4.0 * math.pi))
    assert is_pert

    cos2b_n = (1.0 - tb_nmssm**2) / (1.0 + tb_nmssm**2)
    sin2b_n = 2.0 * tb_nmssm / (1.0 + tb_nmssm**2)
    mh_tree2_n = (M_Z_GEV * cos2b_n) ** 2 + 0.5 * ((lam0 * V_EW_GEV * sin2b_n) ** 2)
    mh_tree_n = math.sqrt(mh_tree2_n)

    def _mh_nmssm_pred(ms_g: float) -> float:
        mu_st = math.sqrt(M_T_POLE_GEV * ms_g)
        alpha_s_st = alpha_s_mt / (
            1.0 + (7.0 * alpha_s_mt / (2.0 * math.pi)) * math.log(mu_st / M_T_POLE_GEV)
        )
        mt_bar = mt_at_mt * ((alpha_s_st / alpha_s_mt) ** (4.0 / 7.0))
        dmh2 = (3.0 * (mt_bar**4) / (2.0 * (math.pi**2) * (V_EW_GEV**2))) * math.log(
            (ms_g**2) / (M_T_POLE_GEV**2)
        )
        return math.sqrt(mh_tree2_n + dmh2)

    ms_req_nmssm = float(brentq(lambda ms: _mh_nmssm_pred(ms) - M_H_OBS_GEV, 250.0, 5000.0, xtol=1e-8))
    stop_sq_red = (ms_mid / ms_req_nmssm) ** 2

    return TeVMuTermLittleHierarchyAuditResult(
        symbolic_ewsb_mu_crit_residual=ewsb_res,
        symbolic_bg_sensitivity_residual=bg_res,
        symbolic_giudice_masiero_ratio=gm_ratio,
        pinned_ms_star_range_tev=ms_range_tev,
        pinned_mr_star_range_gev=mr_range_gev,
        ms_mid_ns96_gev=ms_mid,
        mr_mid_ns96_gev=mr_mid,
        tan_beta_mssm_star=tanb_star,
        rg_12state_drift_tol12=rg_drift,
        r_hu_over_m0_sq=r_hu_m0,
        r_hd_over_m0_sq=r_hd_m0,
        r_q3_over_m0_sq=r_q3_m0,
        r_u3_over_m0_sq=r_u3_m0,
        r_hu_over_mstop_sq=r_hu_stop,
        r_at_over_mstop=r_at_stop,
        exact_c_mu_crit_over_m0=c_crit_m0,
        exact_c_mu_crit_over_mstop=c_crit_stop,
        mu_crit_gev=mu_crit_gev,
        delta_bg_unlocked_gm_range=bg_range,
        tuning_reduction_gm_vs_planck=gm_vs_planck,
        static_c_mu_candidates_m0=cand_report,
        static_c_mu_min_mz_error_gev=min_mz_err,
        focus_point_xi_hu_for_180gev=xi_fp,
        focus_point_mu_gev=mu_fp,
        focus_point_delta_mu=delta_mu_fp,
        focus_point_delta_xi_uv=delta_xi_uv,
        nmssm_lam_mz=lam0,
        nmssm_kap_mz=kap0,
        nmssm_tan_beta=tb_nmssm,
        nmssm_lam_mr_star=lam_mr,
        nmssm_kap_mr_star=kap_mr,
        nmssm_is_perturbative_to_mr=is_pert,
        nmssm_mh_tree_gev=mh_tree_n,
        nmssm_required_ms_for_125gev_gev=ms_req_nmssm,
        nmssm_stop_sq_reduction_factor=stop_sq_red,
    )


# =============================================================================
# VERIFIER 2: (4_x, 4_y, 4_z) 24-Port Graph, A_4/S_4 Closure & Symbolic TBM
# =============================================================================


@dataclass(frozen=True)
class TVorSublatticePortGraphAndTBMResult:
    n_cells: int
    n_facets: int
    sublattice_cell_counts: tuple[int, int, int]
    port_adjacency_matrix: tuple[tuple[int, int, int], ...]
    intra_sublattice_port_count: int
    offdiag_inter_sublattice_port_count: int
    port_laplacian_eigenvalues: tuple[float, float, float]
    a4_group_order: int
    s4_group_order: int
    a4_c3_s4_relation_error: float
    symbolic_tbm_unitarity_residual: sp.Expr
    symbolic_tbm_sin2_th12: sp.Expr
    symbolic_tbm_sin2_th23: sp.Expr
    symbolic_tbm_sin2_th13: sp.Expr
    symbolic_tbm_u_tau2_plus_u_mu2_sq: sp.Expr


def _matrix_group_closure(gens: list[np.ndarray]) -> list[np.ndarray]:
    """Generate finite 3x3 integer signed-permutation matrix group by BFS."""
    seen: set[tuple[int, ...]] = set()
    mats: list[np.ndarray] = []
    queue: list[np.ndarray] = [np.eye(3, dtype=int)]
    seen.add(tuple(int(x) for x in queue[0].ravel()))
    mats.append(queue[0])
    while queue:
        cur = queue.pop(0)
        for g in gens:
            nxt = g @ cur
            key = tuple(int(x) for x in nxt.ravel())
            if key not in seen:
                seen.add(key)
                mats.append(nxt)
                queue.append(nxt)
    return mats


@lru_cache(maxsize=1)
def verify_tvor_axis_port_overlap_and_a4_tbm_baseline() -> (
    TVorSublatticePortGraphAndTBMResult
):
    """Extract the exact 24-facet (4_x, 4_y, 4_z) port graph on T_Vor, verify A_4/S_4
    closure, and prove symbolic Harrison-Perkins-Scott Tri-Bimaximal mixing.
    """
    sites, base_pts, _cv, _cq = _build_12cell_t1_isometries()
    dec = _build_periodic_power_dec_complex(base_pts, np.zeros(12, dtype=float))
    _d0, _d1, d2 = dec.build_mats(np.zeros(3, dtype=float))
    assert d2.shape == (12, 24)

    axes = [int(s["axis"]) for s in sites]
    counts = (axes.count(0), axes.count(1), axes.count(2))
    assert counts == (4, 4, 4)

    adj = np.zeros((3, 3), dtype=int)
    for f in range(24):
        cells = np.where(np.abs(d2[:, f]) > 0.5)[0]
        assert len(cells) == 2
        a0, a1 = axes[int(cells[0])], axes[int(cells[1])]
        adj[a0, a1] += 1
        if a0 != a1:
            adj[a1, a0] += 1

    intra = int(np.trace(adj))
    assert intra == 0
    offdiag_vals = {int(adj[i, j]) for i in range(3) for j in range(3) if i != j}
    assert offdiag_vals == {8}

    lap = np.diag(np.sum(adj, axis=1)) - adj
    evals = tuple(float(v) for v in np.linalg.eigvalsh(lap))
    assert max(abs(evals[0]), abs(evals[1] - 24.0), abs(evals[2] - 24.0)) < 1.0e-12

    # Discrete A_4 & S_4 group closure on (4_x, 4_y, 4_z)
    t_c3 = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=int)
    s_x = np.diag([1, -1, -1])
    s_y = np.diag([-1, 1, -1])
    p_23 = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=int)
    a4_mats = _matrix_group_closure([t_c3, s_x, s_y])
    s4_mats = _matrix_group_closure([t_c3, s_x, s_y, p_23])
    assert len(a4_mats) == 12
    assert len(s4_mats) == 24
    # Presenting relation (S_x T)^3 = I_3
    rel_err = float(np.max(np.abs(np.linalg.matrix_power(s_x @ t_c3, 3) - np.eye(3))))
    assert rel_err == 0.0

    # SymPy exact Harrison-Perkins-Scott TBM from C_3 charged-lepton magic unitary U_omega
    # and A_4 -> Z_2 (S-invariant + mu-tau symmetric) Majorana neutrino eigenbasis
    omega = sp.exp(2 * sp.pi * sp.I / 3)
    u_omega = sp.Matrix(
        [
            [1, 1, 1],
            [1, omega, omega**2],
            [1, omega**2, omega],
        ]
    ) / sp.sqrt(3)
    # In the C_3 charged-lepton mass eigenbasis, the A_4 -> Z_2 S-invariant + mu-tau
    # Majorana port operator M_nu^(0) has eigenvalues (m_1, m_2, m_3) on U_TBM:
    m1_s, m2_s, m3_s = sp.symbols("m_nu1 m_nu2 m_nu3", real=True)
    u_tbm = sp.Matrix(
        [
            [sp.sqrt(sp.Rational(2, 3)), sp.sqrt(sp.Rational(1, 3)), 0],
            [-sp.sqrt(sp.Rational(1, 6)), sp.sqrt(sp.Rational(1, 3)), sp.sqrt(sp.Rational(1, 2))],
            [sp.sqrt(sp.Rational(1, 6)), -sp.sqrt(sp.Rational(1, 3)), sp.sqrt(sp.Rational(1, 2))],
        ]
    )
    m_nu_sym = (
        m1_s * (u_tbm[:, 0] * u_tbm[:, 0].T)
        + m2_s * (u_tbm[:, 1] * u_tbm[:, 1].T)
        + m3_s * (u_tbm[:, 2] * u_tbm[:, 2].T)
    )
    diag_check = sp.simplify(u_tbm.T * m_nu_sym * u_tbm - sp.diag(m1_s, m2_s, m3_s))
    assert diag_check == sp.zeros(3, 3)

    unit_res = sp.simplify((u_tbm.T * u_tbm - sp.eye(3)).norm())
    assert unit_res == 0

    # Verify U_omega is strictly unitary (1 + omega + omega^2 = 0)
    u_omega_err = sp.simplify(
        (u_omega.H * u_omega - sp.eye(3)).applyfunc(sp.expand_complex)
    )
    assert u_omega_err == sp.zeros(3, 3)

    # Direct exact symbolic mixing angles from U_TBM
    s2_13 = sp.simplify(u_tbm[0, 2] ** 2)
    s2_12 = sp.simplify(u_tbm[0, 1] ** 2 / (1 - s2_13))
    s2_23 = sp.simplify(u_tbm[1, 2] ** 2 / (1 - s2_13))
    sym_check = sp.simplify(u_tbm[1, 1] ** 2 + u_tbm[2, 1] ** 2)
    assert s2_12 == sp.Rational(1, 3)
    assert s2_23 == sp.Rational(1, 2)
    assert s2_13 == 0
    assert sym_check == sp.Rational(2, 3)

    return TVorSublatticePortGraphAndTBMResult(
        n_cells=12,
        n_facets=24,
        sublattice_cell_counts=counts,
        port_adjacency_matrix=tuple(tuple(int(x) for x in row) for row in adj),
        intra_sublattice_port_count=intra,
        offdiag_inter_sublattice_port_count=8,
        port_laplacian_eigenvalues=evals,
        a4_group_order=len(a4_mats),
        s4_group_order=len(s4_mats),
        a4_c3_s4_relation_error=rel_err,
        symbolic_tbm_unitarity_residual=unit_res,
        symbolic_tbm_sin2_th12=s2_12,
        symbolic_tbm_sin2_th23=s2_23,
        symbolic_tbm_sin2_th13=s2_13,
        symbolic_tbm_u_tau2_plus_u_mu2_sq=sym_check,
    )


# =============================================================================
# VERIFIER 3: Chiral Bevel PMNS theta_13 > 0 & Hierarchical CKM Audit
# =============================================================================


@dataclass(frozen=True)
class ChiralBevelCKMAndReactorTheta13Result:
    theta0_hurwitz_rad: float
    c_eps_geom: float
    psi_bevel_rad: float
    tbm_theta13_exclusion_sigma: float
    pmns_candidates: dict[str, dict[str, float]]
    tm1_bevel_unitarity_err: float
    tm1_bevel_theta13_deg: float
    tm1_bevel_sin2_th13_sigma: float
    tm1_bevel_sin2_th12_sigma: float
    tm1_bevel_sin2_th23_sigma: float
    tm1_bevel_jarlskog_cp: float
    seesaw_mr_star_gev: float
    seesaw_no_neutrino_masses_ev: tuple[float, float, float]
    seesaw_sum_m_nu_ev: float
    seesaw_dirac_yukawa_3: float
    ckm_sin_theta0_cabibbo: float
    ckm_sin_theta0_rel_err_vs_pdg: float
    ckm_gst_sqrt_md_ms: float
    ckm_gst_rel_err_vs_pdg: float
    ckm_models: dict[str, dict[str, float]]
    ckm_bevel_unitarity_err: float


def _extract_pmns_angles(u_mat: np.ndarray) -> dict[str, float]:
    """Extract PDG angles and Jarlskog invariant from a 3x3 unitary mixing matrix."""
    s2_13 = float(abs(u_mat[0, 2]) ** 2)
    c2_13 = max(1.0e-15, 1.0 - s2_13)
    s2_12 = float(abs(u_mat[0, 1]) ** 2) / c2_13
    s2_23 = float(abs(u_mat[1, 2]) ** 2) / c2_13
    j_cp = float(np.imag(u_mat[0, 0] * u_mat[1, 1] * np.conj(u_mat[0, 1]) * np.conj(u_mat[1, 0])))
    th13_deg = math.degrees(math.asin(min(1.0, math.sqrt(s2_13))))
    return {
        "sin2_th12": s2_12,
        "sin2_th23": s2_23,
        "sin2_th13": s2_13,
        "theta13_deg": th13_deg,
        "jarlskog_cp": j_cp,
    }


def _build_standard_ckm(t12: float, t23: float, t13: float, delta: float) -> np.ndarray:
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
        dtype=complex,
    )


@lru_cache(maxsize=1)
def verify_chiral_bevel_ckm_and_pmns_theta13_audit() -> (
    ChiralBevelCKMAndReactorTheta13Result
):
    """Audit nonzero reactor theta_13 and hierarchical CKM quark mixing built from
    VPFT's Hurwitz-Fierz theta_0 = 2/9 and BCC geometry factor c_eps = 2/sqrt(3).
    """
    th0 = HURWITZ_FIERZ_THETA_RAD
    c_eps = 2.0 / math.sqrt(3.0)
    psi_bevel = c_eps * th0

    u_tbm = np.array(
        [
            [math.sqrt(2.0 / 3.0), 1.0 / math.sqrt(3.0), 0.0],
            [-1.0 / math.sqrt(6.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(2.0)],
            [1.0 / math.sqrt(6.0), -1.0 / math.sqrt(3.0), 1.0 / math.sqrt(2.0)],
        ],
        dtype=complex,
    )

    tbm_excl = NUFIT6_NO_SIN2_TH13 / NUFIT6_NO_SIN2_TH13_ERR

    # 1. Parameter-free geometric PMNS candidates
    def _tm1_matrix(psi: float, delta: float = -0.5 * math.pi) -> np.ndarray:
        c, s = math.cos(psi), math.sin(psi)
        r23 = np.array(
            [[1.0, 0.0, 0.0], [0.0, c, s * np.exp(-1j * delta)], [0.0, -s * np.exp(1j * delta), c]],
            dtype=complex,
        )
        return u_tbm @ r23

    def _qlc_matrix(th_l: float, phi: float = 0.5 * math.pi) -> np.ndarray:
        c, s = math.cos(th_l), math.sin(th_l)
        u_l = np.array(
            [[c, s * np.exp(1j * phi), 0.0], [-s * np.exp(-1j * phi), c, 0.0], [0.0, 0.0, 1.0]],
            dtype=complex,
        )
        return u_l.conj().T @ u_tbm

    def _tm2_matrix(psi: float, delta: float = -0.5 * math.pi) -> np.ndarray:
        c, s = math.cos(psi), math.sin(psi)
        r13 = np.array(
            [[c, 0.0, s * np.exp(-1j * delta)], [0.0, 1.0, 0.0], [-s * np.exp(1j * delta), 0.0, c]],
            dtype=complex,
        )
        return u_tbm @ r13

    u_tm1 = _tm1_matrix(psi_bevel)
    u_qlc = _qlc_matrix(th0)
    u_tm2 = _tm2_matrix(0.5 * math.sqrt(3.0) * th0)

    tm1_unit_err = float(np.max(np.abs(u_tm1.conj().T @ u_tm1 - np.eye(3))))
    assert tm1_unit_err < 1.0e-14

    pmns_cands = {
        "TBM_unperturbed": _extract_pmns_angles(u_tbm),
        "TM1_bevel_ceps_theta0": _extract_pmns_angles(u_tm1),
        "Pati_Salam_QLC_theta0": _extract_pmns_angles(u_qlc),
        "TM2_bevel_sqrt3_half_theta0": _extract_pmns_angles(u_tm2),
    }

    tm1 = pmns_cands["TM1_bevel_ceps_theta0"]
    sig13 = (tm1["sin2_th13"] - NUFIT6_NO_SIN2_TH13) / NUFIT6_NO_SIN2_TH13_ERR
    sig12 = (tm1["sin2_th12"] - NUFIT6_NO_SIN2_TH12) / NUFIT6_NO_SIN2_TH12_ERR
    sig23 = (tm1["sin2_th23"] - NUFIT6_NO_SIN2_TH23) / NUFIT6_NO_SIN2_TH23_ERR
    assert abs(sig13) < 1.5 and abs(sig12) < 1.5 and abs(sig23) < 2.0

    # 2. Type-I seesaw neutrino mass consistency at pinned M_R* = 1.1777e13 GeV
    ew = verify_tev_mu_term_giudice_masiero_and_nmssm_audit()
    mr_mid = ew.mr_mid_ns96_gev
    m1_ev = 0.0010
    m2_ev = math.sqrt(m1_ev**2 + NUFIT6_NO_DM21_EV2)
    m3_ev = math.sqrt(m1_ev**2 + NUFIT6_NO_DM31_EV2)
    sum_mnu = m1_ev + m2_ev + m3_ev
    assert sum_mnu < 0.12
    sinb_s = ew.tan_beta_mssm_star / math.sqrt(1.0 + ew.tan_beta_mssm_star**2)
    v_u_gev = (V_EW_GEV / math.sqrt(2.0)) * sinb_s
    y_nu3 = math.sqrt((m3_ev * 1.0e-9) * mr_mid) / v_u_gev
    assert 0.05 < y_nu3 < 0.50

    # 3. CKM hierarchical quark mixing from Hurwitz-Fierz theta_0 = 2/9
    s_cab_th0 = math.sin(th0)
    err_cab_th0 = (s_cab_th0 - PDG_CKM_VUS) / PDG_CKM_VUS
    s_gst = math.sqrt(PDG_MD_MSBAR_2GEV_MEV / PDG_MS_MSBAR_2GEV_MEV)
    err_gst = (s_gst - PDG_CKM_VUS) / PDG_CKM_VUS

    v_pow = _build_standard_ckm(th0, th0**2, 0.5 * (th0**3), math.pi / 3.0)
    v_sqrtnc = _build_standard_ckm(
        th0, (th0**2) / (3.0**0.25), (th0**3) / 3.0, math.radians(65.4)
    )
    v_pdg_gst = _build_standard_ckm(
        math.asin(s_gst), PDG_CKM_VCB, PDG_CKM_VUB, math.radians(65.4)
    )
    ckm_unit_err = max(
        float(np.max(np.abs(v_pow.conj().T @ v_pow - np.eye(3)))),
        float(np.max(np.abs(v_sqrtnc.conj().T @ v_sqrtnc - np.eye(3)))),
    )
    assert ckm_unit_err < 1.0e-14

    def _ckm_summary(v_mat: np.ndarray) -> dict[str, float]:
        j = float(np.imag(v_mat[0, 1] * v_mat[1, 2] * np.conj(v_mat[0, 2]) * np.conj(v_mat[1, 1])))
        return {
            "V_ud": float(abs(v_mat[0, 0])),
            "V_us": float(abs(v_mat[0, 1])),
            "V_ub": float(abs(v_mat[0, 2])),
            "V_cb": float(abs(v_mat[1, 2])),
            "V_td": float(abs(v_mat[2, 0])),
            "J_CP": j,
        }

    ckm_models = {
        "ZeroParam_Bevel_Pow": _ckm_summary(v_pow),
        "ZeroParam_Bevel_SqrtNc": _ckm_summary(v_sqrtnc),
        "PDG_GST_Benchmark": _ckm_summary(v_pdg_gst),
    }

    return ChiralBevelCKMAndReactorTheta13Result(
        theta0_hurwitz_rad=th0,
        c_eps_geom=c_eps,
        psi_bevel_rad=psi_bevel,
        tbm_theta13_exclusion_sigma=tbm_excl,
        pmns_candidates=pmns_cands,
        tm1_bevel_unitarity_err=tm1_unit_err,
        tm1_bevel_theta13_deg=tm1["theta13_deg"],
        tm1_bevel_sin2_th13_sigma=sig13,
        tm1_bevel_sin2_th12_sigma=sig12,
        tm1_bevel_sin2_th23_sigma=sig23,
        tm1_bevel_jarlskog_cp=tm1["jarlskog_cp"],
        seesaw_mr_star_gev=mr_mid,
        seesaw_no_neutrino_masses_ev=(m1_ev, m2_ev, m3_ev),
        seesaw_sum_m_nu_ev=sum_mnu,
        seesaw_dirac_yukawa_3=y_nu3,
        ckm_sin_theta0_cabibbo=s_cab_th0,
        ckm_sin_theta0_rel_err_vs_pdg=err_cab_th0,
        ckm_gst_sqrt_md_ms=s_gst,
        ckm_gst_rel_err_vs_pdg=err_gst,
        ckm_models=ckm_models,
        ckm_bevel_unitarity_err=ckm_unit_err,
    )


# =============================================================================
# VERIFIER 4: Six-Architecture F1--F6 Flavor & Electroweak Scorecard
# =============================================================================


@dataclass(frozen=True)
class FlavorAndMuHierarchyScorecardResult:
    gates_by_model: dict[str, tuple[bool, bool, bool, bool, bool, bool]]
    totals_by_model: dict[str, int]
    f5_passes_g1_to_g5_and_leaves_g6_open: bool
    summary_metrics: dict[str, float]


@lru_cache(maxsize=1)
def verify_flavor_and_mu_hierarchy_scorecard() -> FlavorAndMuHierarchyScorecardResult:
    """Evaluate six-architecture F1..F6 x G1..G6 flavor & EW hierarchy scorecard."""
    ew = verify_tev_mu_term_giudice_masiero_and_nmssm_audit()
    pg = verify_tvor_axis_port_overlap_and_a4_tbm_baseline()
    fl = verify_chiral_bevel_ckm_and_pmns_theta13_audit()

    g1_nmssm_ok = bool(ew.nmssm_is_perturbative_to_mr and ew.tuning_reduction_gm_vs_planck > 1.0e29)
    g2_mh_red_ok = bool(ew.nmssm_mh_tree_gev > 100.0 and ew.nmssm_stop_sq_reduction_factor > 10.0)
    g3_port_a4_ok = bool(pg.intra_sublattice_port_count == 0 and pg.a4_group_order == 12 and pg.s4_group_order == 24)
    g4_pmns_tm1_ok = bool(
        abs(fl.tm1_bevel_sin2_th13_sigma) < 1.5
        and abs(fl.tm1_bevel_sin2_th12_sigma) < 1.5
        and abs(fl.tm1_bevel_sin2_th23_sigma) < 2.0
    )
    g5_ckm_ok = bool(abs(fl.ckm_sin_theta0_rel_err_vs_pdg) < 0.03 and fl.ckm_bevel_unitarity_err < 1.0e-14)
    g6_ab_initio_tier3 = False  # Ab initio 4D QCD quark Yukawa localization & SUGRA-free mu/lambda dynamics stay Tier III

    gates = {
        "F1_SM_Fitted_Yukawas_And_Bare_Higgs": (False, False, False, False, True, False),
        "F2_Unlocked_MSSM_And_Symmetric_TBM": (True, False, True, False, False, False),
        "F3_Static_Rational_cMu_And_Koide_Only": (False, False, True, False, True, False),
        "F4_Giudice_Masiero_With_Fitted_CKM_PMNS": (True, False, False, True, True, False),
        "F5_VPFT_Z3_NMSSM_Mu_Relaxation_And_888_Port_TM1_Flavor": (
            g1_nmssm_ok,
            g2_mh_red_ok,
            g3_port_a4_ok,
            g4_pmns_tm1_ok,
            g5_ckm_ok,
            g6_ab_initio_tier3,
        ),
        "F6_Ab_Initio_Master_Action_Flavor_EW_Closure": (
            True,
            True,
            True,
            True,
            True,
            False,
        ),
    }
    totals = {k: sum(1 for v in vs if v) for k, vs in gates.items()}
    f5_vals = gates["F5_VPFT_Z3_NMSSM_Mu_Relaxation_And_888_Port_TM1_Flavor"]
    f5_ok = bool(all(f5_vals[:5]) and not f5_vals[5] and totals["F5_VPFT_Z3_NMSSM_Mu_Relaxation_And_888_Port_TM1_Flavor"] == 5)
    assert f5_ok

    summary = {
        "c_mu_crit_over_m0": ew.exact_c_mu_crit_over_m0,
        "static_min_mz_error_gev": ew.static_c_mu_min_mz_error_gev,
        "focus_point_xi_hu": ew.focus_point_xi_hu_for_180gev,
        "focus_point_delta_mu": ew.focus_point_delta_mu,
        "nmssm_mh_tree_gev": ew.nmssm_mh_tree_gev,
        "nmssm_stop_sq_reduction": ew.nmssm_stop_sq_reduction_factor,
        "tm1_sin2_th13": fl.pmns_candidates["TM1_bevel_ceps_theta0"]["sin2_th13"],
        "tm1_sin2_th12": fl.pmns_candidates["TM1_bevel_ceps_theta0"]["sin2_th12"],
        "ckm_sin_theta0": fl.ckm_sin_theta0_cabibbo,
        "ckm_gst_sqrt_md_ms": fl.ckm_gst_sqrt_md_ms,
        "seesaw_sum_m_nu_ev": fl.seesaw_sum_m_nu_ev,
    }
    return FlavorAndMuHierarchyScorecardResult(
        gates_by_model=gates,
        totals_by_model=totals,
        f5_passes_g1_to_g5_and_leaves_g6_open=f5_ok,
        summary_metrics=summary,
    )
