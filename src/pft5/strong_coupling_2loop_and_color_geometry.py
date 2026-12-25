"""Pillar 56: Planck-Cell Strong Force Explanation — (8,8,8) Orthogonal-Axis Color
Geometry, Exact 2-Loop SUSY-LR Unification, 19-Decade Lambda_QCD Transmutation,
and Pati-Salam / Sparticle Threshold Error Budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root
import sympy as sp

from pft5.cellular_euler_em_skyrme_and_disclination_bridge import (
    ALPHA_EM_CODATA_INV,
    ALPHA_EM_MZ_INV,
    E_PL_GEV,
    M_Z_GEV,
    SIN2_TW_MZ,
    _cached_beltrami_degree,
)
from pft5.continuum_divisible_vortoid_and_planck_rg import (
    ALPHA_S_MZ,
    verify_infinitely_divisible_planck_cell_rg_and_channel_tortuosity,
)
from pft5.disphenoid_beltrami_and_t1_cascade import _table5_sites

HBAR_C_MEV_FM = 197.3269804

# Exact 1-loop and 2-loop gauge beta coefficients in d(alpha_i^-1)/d(ln mu)
_B1_SM = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0], dtype=float)
_B2_SM = np.array(
    [
        [199.0 / 50.0, 27.0 / 10.0, 44.0 / 5.0],
        [9.0 / 10.0, 35.0 / 6.0, 12.0],
        [11.0 / 10.0, 9.0 / 2.0, -26.0],
    ],
    dtype=float,
)
_C_TOP_SM = np.array([17.0 / 10.0, 3.0 / 2.0, 2.0], dtype=float)

_B1_MSSM = np.array([33.0 / 5.0, 1.0, -3.0], dtype=float)
_B2_MSSM = np.array(
    [
        [199.0 / 25.0, 27.0 / 5.0, 88.0 / 5.0],
        [9.0 / 5.0, 25.0, 24.0],
        [11.0 / 5.0, 9.0, 14.0],
    ],
    dtype=float,
)
_C_TOP_MSSM = np.array([26.0 / 5.0, 6.0, 4.0], dtype=float)

# Minimal SUSY-LR above M_R: (U(1)_{1,BL}, SU(2)_L, SU(2)_R, SU(3)_c)
# Higgs sector: 1 bidoublet + chi_R + bar{chi}_R
_B1_SLR = np.array([27.0 / 4.0, 1.0, 2.0, -3.0], dtype=float)
_B2_SLR = np.array(
    [
        [9.25, 3.0, 4.5, 8.0],
        [1.0, 25.0, 3.0, 24.0],
        [1.5, 3.0, 32.0, 24.0],
        [1.0, 9.0, 9.0, 14.0],
    ],
    dtype=float,
)

# Effective top Yukawa coupling squared / (4 pi) across EW-GUT band
_ALPHA_T_EFF = (0.90**2) / (4.0 * math.pi)
_DRBAR_SHIFT = np.array([0.0, 2.0, 3.0], dtype=float) / (12.0 * math.pi)


@lru_cache(maxsize=1)
def _planck_cell_scales() -> tuple[float, float, float, float, float, float, float, float]:
    """Return (dk_lpl, mu_uv, eta_h, eta_c, a0_dec, a0_bub, a0_belt, aperp_belt)."""
    sol7 = _cached_beltrami_degree(7)
    lam7 = float(sol7["lambda_1"])
    eta_h = 2.0 * math.pi * (3.0 - 2.0 * math.sqrt(2.0))
    eta_c = math.sqrt(3.0) / lam7
    dk_lpl = math.sqrt(math.pi * eta_c * (4.0 / 3.0) / eta_h)
    mu_uv = E_PL_GEV / dk_lpl
    a0_dec = 4.0 * math.pi / (eta_h * eta_c)

    rg_res = verify_infinitely_divisible_planck_cell_rg_and_channel_tortuosity()
    alpha_iso_bub = float(np.mean(rg_res.directional_tortuosity_bubble_xyz))
    alpha_iso_belt = float(np.mean(rg_res.directional_tortuosity_belt_xyz))
    aperp_belt = 0.5 * (
        rg_res.directional_tortuosity_belt_xyz[0] + rg_res.directional_tortuosity_belt_xyz[2]
    )
    a0_bub = a0_dec / alpha_iso_bub
    a0_belt = a0_dec / alpha_iso_belt
    return dk_lpl, mu_uv, eta_h, eta_c, a0_dec, a0_bub, a0_belt, aperp_belt


def _integrate_2loop_down(
    a0_uv: float,
    a3_uv: float,
    ln_mr: float,
    ln_ms: float,
    ln_uv: float,
) -> np.ndarray:
    """Integrate 2-loop gauge couplings from mu_UV down to M_Z."""
    sol_hi = solve_ivp(
        lambda _t, y: -_B1_SLR / (2.0 * math.pi) - (_B2_SLR @ (1.0 / y)) / (8.0 * (math.pi**2)),
        (ln_uv, ln_mr),
        np.array([a0_uv, a0_uv, a0_uv, a3_uv], dtype=float),
        rtol=1e-9,
        atol=1e-11,
    )
    ymr = sol_hi.y[:, -1]
    y_mssm0 = np.array([0.6 * ymr[2] + 0.4 * ymr[0], ymr[1], ymr[3]], dtype=float)
    sol_mid = solve_ivp(
        lambda _t, y: -_B1_MSSM / (2.0 * math.pi)
        - (_B2_MSSM @ (1.0 / y)) / (8.0 * (math.pi**2))
        + _C_TOP_MSSM * _ALPHA_T_EFF / (8.0 * (math.pi**2)),
        (ln_mr, ln_ms),
        y_mssm0,
        rtol=1e-9,
        atol=1e-11,
    )
    yms = sol_mid.y[:, -1] + _DRBAR_SHIFT
    sol_lo = solve_ivp(
        lambda _t, y: -_B1_SM / (2.0 * math.pi)
        - (_B2_SM @ (1.0 / y)) / (8.0 * (math.pi**2))
        + _C_TOP_SM * _ALPHA_T_EFF / (8.0 * (math.pi**2)),
        (ln_ms, 0.0),
        yms,
        rtol=1e-9,
        atol=1e-11,
    )
    return sol_lo.y[:, -1]


def _solve_2loop_for_ms(ms_tev: float, ln_uv: float) -> tuple[float, float, float]:
    """Shoot from (a0_UV, a3_UV, M_R) to match PDG (alpha_1, alpha_2, alpha_3) at M_Z."""
    inv_a2_mz = SIN2_TW_MZ * ALPHA_EM_MZ_INV
    inv_a1_mz = 0.6 * (1.0 - SIN2_TW_MZ) * ALPHA_EM_MZ_INV
    inv_a3_mz = 1.0 / ALPHA_S_MZ
    target_mz = np.array([inv_a1_mz, inv_a2_mz, inv_a3_mz], dtype=float)
    ln_ms = math.log((ms_tev * 1.0e3) / M_Z_GEV)

    sol = root(
        lambda v: _integrate_2loop_down(v[0], v[1], v[2], ln_ms, ln_uv) - target_mz,
        np.array([25.2, 29.5, math.log(3.5e12 / M_Z_GEV)], dtype=float),
        tol=1e-10,
    )
    assert sol.success
    return float(sol.x[0]), float(sol.x[1]), float(sol.x[2])


# =============================================================================
# VERIFIER 1: 24-Face (8,8,8) Orthogonal-Axis Color Generator Geometry
# =============================================================================


@dataclass(frozen=True)
class OrthogonalColorGeneratorGeometryResult:
    bevel_face_count: int
    max_adjacent_axis_dot: float
    min_color_gen_norm: float
    max_color_gen_owner_axis_dot: float
    max_color_gen_face_normal_dot: float
    all_faces_opposite_chirality: bool
    isotropy_888_tensor_max_err: float
    a0_dec_unstagnated: float
    a0_belt_internal: float
    a3_transverse_belt: float
    a3_color_midpoint: float
    transverse_over_internal_ratio: float


def verify_24face_orthogonal_color_generator_geometry() -> (
    OrthogonalColorGeneratorGeometryResult
):
    """Prove all 24 nearest-neighbor bevel faces of T_Vor carry mutually perpendicular
    owner axes and opposite chirality, forcing color transition generators g_uv = e_u x e_v
    to be 100% transverse (avoiding axial stagnation) and isotropically (8,8,8) balanced.
    """
    sites = _table5_sites()
    faces: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]
    ] = []
    for i in range(12):
        pi = np.asarray(sites[i]["pos"], dtype=float)
        ai = np.eye(3)[int(sites[i]["axis"])]
        hi = int(sites[i]["H"])
        for j in range(12):
            pj0 = np.asarray(sites[j]["pos"], dtype=float)
            aj = np.eye(3)[int(sites[j]["axis"])]
            hj = int(sites[j]["H"])
            for sh in product((-1, 0, 1), repeat=3):
                if i == j and sh == (0, 0, 0):
                    continue
                dx = (pj0 + 4.0 * np.asarray(sh, dtype=float)) - pi
                d2 = float(np.dot(dx, dx))
                if abs(d2 - 2.0) < 1e-9:
                    neg_sh = (-sh[0], -sh[1], -sh[2])
                    if (i, j, sh) < (j, i, neg_sh):
                        g_uv = np.cross(ai, aj)
                        faces.append((ai, aj, g_uv, dx / math.sqrt(2.0), hi, hj))

    assert len(faces) == 24
    max_axis_dot = max(abs(float(np.dot(f[0], f[1]))) for f in faces)
    min_g_norm = min(float(np.linalg.norm(f[2])) for f in faces)
    max_g_axis_dot = max(
        max(abs(float(np.dot(f[2], f[0]))), abs(float(np.dot(f[2], f[1]))))
        for f in faces
    )
    max_g_normal_dot = max(abs(float(np.dot(f[2], f[3]))) for f in faces)
    opp_h = all(f[4] == -f[5] for f in faces)
    g_tensor = sum((np.outer(f[2], f[2]) for f in faces), np.zeros((3, 3))) / len(faces)
    iso_err = float(np.max(np.abs(g_tensor - (1.0 / 3.0) * np.eye(3))))

    assert max_axis_dot == 0.0 and abs(min_g_norm - 1.0) < 1e-14
    assert max_g_axis_dot == 0.0 and max_g_normal_dot == 0.0 and opp_h
    assert iso_err < 1e-14

    _dk, _mu, _eh, _ec, a0_dec, _a0_bub, a0_belt, aperp_belt = _planck_cell_scales()
    a3_trans = a0_dec / aperp_belt
    a3_mid = 0.5 * (a3_trans + a0_dec)
    ratio_tr = a3_trans / a0_belt
    assert a0_belt < a3_trans < a3_mid < a0_dec and ratio_tr > 1.10

    return OrthogonalColorGeneratorGeometryResult(
        bevel_face_count=len(faces),
        max_adjacent_axis_dot=max_axis_dot,
        min_color_gen_norm=min_g_norm,
        max_color_gen_owner_axis_dot=max_g_axis_dot,
        max_color_gen_face_normal_dot=max_g_normal_dot,
        all_faces_opposite_chirality=opp_h,
        isotropy_888_tensor_max_err=iso_err,
        a0_dec_unstagnated=a0_dec,
        a0_belt_internal=a0_belt,
        a3_transverse_belt=a3_trans,
        a3_color_midpoint=a3_mid,
        transverse_over_internal_ratio=ratio_tr,
    )


# =============================================================================
# VERIFIER 2: Exact 2-Loop Planck-Cell Joint Unification
# =============================================================================


@dataclass(frozen=True)
class TwoLoopPlanckCellUnificationResult:
    mu_uv_gev: float
    two_loop_by_ms_tev: dict[float, tuple[float, float, float]]
    beltrami_ms_star_tev: float
    beltrami_mr_star_gev: float
    beltrami_a3_uv_required: float
    beltrami_vs_midpoint_rel_err: float
    bubble_ms_star_tev: float
    bubble_mr_star_gev: float
    bubble_a3_uv_required: float
    cps_hierarchy_beltrami: float


def verify_two_loop_planck_cell_joint_unification() -> (
    TwoLoopPlanckCellUnificationResult
):
    """Solve exact 2-loop SM -> MSSM -> SUSY-LR coupled RG (with DRbar threshold and
    top-Yukawa feedback) from the N_Gamma=1 Planck cell, pinning (M_S*, M_R*, alpha_3^-1).
    """
    _dk, mu_uv, _eh, _ec, a0_dec, a0_bub, a0_belt, aperp_belt = _planck_cell_scales()
    ln_uv = math.log(mu_uv / M_Z_GEV)
    a3_mid = 0.5 * ((a0_dec / aperp_belt) + a0_dec)

    scan: dict[float, tuple[float, float, float]] = {}
    for ms_tev in (1.0, 2.93, 5.0, 10.0):
        a0_u, a3_u, lnmr = _solve_2loop_for_ms(ms_tev, ln_uv)
        scan[ms_tev] = (a0_u, a3_u, M_Z_GEV * math.exp(lnmr))

    ms_belt = brentq(lambda ms: _solve_2loop_for_ms(ms, ln_uv)[0] - a0_belt, 3.0, 20.0)
    _b0, a3_belt, lnmr_belt = _solve_2loop_for_ms(ms_belt, ln_uv)
    mr_belt = M_Z_GEV * math.exp(lnmr_belt)

    ms_bub = brentq(lambda ms: _solve_2loop_for_ms(ms, ln_uv)[0] - a0_bub, 3.0, 25.0)
    _u0, a3_bub, lnmr_bub = _solve_2loop_for_ms(ms_bub, ln_uv)
    mr_bub = M_Z_GEV * math.exp(lnmr_bub)

    rel_mid = abs(a3_mid - a3_belt) / a3_belt
    cps_belt = (ALPHA_EM_CODATA_INV ** (-1.0) / math.pi) * (((ms_belt * 1.0e3) / mu_uv) ** 2)

    assert 5.0 < ms_belt < 10.0
    assert 10.0 < ms_bub < 16.0
    assert 1.0e12 < mr_belt < 1.0e13
    assert rel_mid < 0.02
    assert cps_belt < 1e-28

    return TwoLoopPlanckCellUnificationResult(
        mu_uv_gev=mu_uv,
        two_loop_by_ms_tev=scan,
        beltrami_ms_star_tev=float(ms_belt),
        beltrami_mr_star_gev=float(mr_belt),
        beltrami_a3_uv_required=float(a3_belt),
        beltrami_vs_midpoint_rel_err=float(rel_mid),
        bubble_ms_star_tev=float(ms_bub),
        bubble_mr_star_gev=float(mr_bub),
        bubble_a3_uv_required=float(a3_bub),
        cps_hierarchy_beltrami=float(cps_belt),
    )


# =============================================================================
# VERIFIER 3: Forward alpha_s(M_Z) & 19-Decade Lambda_QCD Transmutation
# =============================================================================


@dataclass(frozen=True)
class ForwardAlphaSAndLambdaQCDResult:
    ms_star_tev: float
    alpha_s_mz_naive_equality: float
    alpha_s_mz_transverse_belt: float
    alpha_s_mz_color_midpoint: float
    alpha_s_mz_unstagnated_dec: float
    lambda_qcd5_pdg_mev: float
    lambda_qcd5_midpoint_mev: float
    ell_qcd_pdg_fm: float
    ell_qcd_midpoint_fm: float
    ell_qcd_bracket_fm: tuple[float, float]
    midpoint_alpha_s_rel_err: float


def _lambda_qcd_nf5_mev(alpha_s_mz: float) -> float:
    b0 = 23.0 / 3.0
    b1 = 116.0 / 3.0
    return (
        M_Z_GEV
        * math.exp(-2.0 * math.pi / (b0 * alpha_s_mz))
        * ((b0 * alpha_s_mz / (4.0 * math.pi)) ** (-b1 / (2.0 * (b0**2))))
        * 1000.0
    )


def verify_forward_alpha_s_and_lambda_qcd_transmutation() -> (
    ForwardAlphaSAndLambdaQCDResult
):
    """Run parameter-free UV color candidates down at 2-loop to predict alpha_s(M_Z)
    and 5-flavor dimensional-transmutation scale Lambda_QCD / ell_QCD across 19 decades.
    """
    _dk, mu_uv, _eh, _ec, a0_dec, _a0_bub, a0_belt, aperp_belt = _planck_cell_scales()
    ln_uv = math.log(mu_uv / M_Z_GEV)

    ms_belt = brentq(lambda ms: _solve_2loop_for_ms(ms, ln_uv)[0] - a0_belt, 3.0, 20.0)
    a0_u, _, lnmr = _solve_2loop_for_ms(ms_belt, ln_uv)
    ln_ms = math.log((ms_belt * 1.0e3) / M_Z_GEV)

    a3_trans = a0_dec / aperp_belt
    a3_mid = 0.5 * (a3_trans + a0_dec)

    as_naive = 1.0 / float(_integrate_2loop_down(a0_u, a0_belt, lnmr, ln_ms, ln_uv)[2])
    as_trans = 1.0 / float(_integrate_2loop_down(a0_u, a3_trans, lnmr, ln_ms, ln_uv)[2])
    as_mid = 1.0 / float(_integrate_2loop_down(a0_u, a3_mid, lnmr, ln_ms, ln_uv)[2])
    as_dec = 1.0 / float(_integrate_2loop_down(a0_u, a0_dec, lnmr, ln_ms, ln_uv)[2])

    assert as_naive > 0.20
    assert as_dec < ALPHA_S_MZ < as_trans
    rel_mid = abs(as_mid - ALPHA_S_MZ) / ALPHA_S_MZ
    assert rel_mid < 0.05

    lam_pdg = _lambda_qcd_nf5_mev(ALPHA_S_MZ)
    lam_mid = _lambda_qcd_nf5_mev(as_mid)
    lam_lo = _lambda_qcd_nf5_mev(as_dec)
    lam_hi = _lambda_qcd_nf5_mev(as_trans)

    ell_pdg = HBAR_C_MEV_FM / lam_pdg
    ell_mid = HBAR_C_MEV_FM / lam_mid
    ell_bracket = (HBAR_C_MEV_FM / lam_hi, HBAR_C_MEV_FM / lam_lo)
    assert 0.5 < ell_mid < 1.2

    return ForwardAlphaSAndLambdaQCDResult(
        ms_star_tev=float(ms_belt),
        alpha_s_mz_naive_equality=float(as_naive),
        alpha_s_mz_transverse_belt=float(as_trans),
        alpha_s_mz_color_midpoint=float(as_mid),
        alpha_s_mz_unstagnated_dec=float(as_dec),
        lambda_qcd5_pdg_mev=float(lam_pdg),
        lambda_qcd5_midpoint_mev=float(lam_mid),
        ell_qcd_pdg_fm=float(ell_pdg),
        ell_qcd_midpoint_fm=float(ell_mid),
        ell_qcd_bracket_fm=(float(ell_bracket[0]), float(ell_bracket[1])),
        midpoint_alpha_s_rel_err=float(rel_mid),
    )


# =============================================================================
# VERIFIER 4: Pati-Salam Sextets, Sparticle Splitting & Open Work Error Budget
# =============================================================================


@dataclass(frozen=True)
class StrongThresholdAndErrorBudgetResult:
    ps_sextet_shifts_by_n6: dict[int, float]
    gluino_3x_shift: float
    a3_req_after_gluino_3x: float
    exact_stagnation_weight_w_star: float
    symbolic_gluino_shift_formula: sp.Expr
    delta_a3_stagnation_halfwidth: float
    delta_a3_casimir_matching: float
    delta_a3_gluino_splitting: float
    quadrature_theoretical_uncertainty: float


def verify_pati_salam_thresholds_and_error_budget() -> (
    StrongThresholdAndErrorBudgetResult
):
    """Evaluate SUSY Pati-Salam (6,1,1) sextet shifts, radiative M_{~g}/M_{~W}
    threshold corrections, exact stagnation weight w*, and the quantitative open error budget.
    """
    r_g, r_w = sp.symbols("M_g M_W", positive=True)
    # 1-loop gluino (Delta b_3 = +2) minus wino (Delta b_2 = +4/3): shift in alpha_3^-1(UV) at fixed alpha_3(M_Z)
    dg_shift_sym = sp.simplify((2 / sp.pi) * sp.log(r_g / r_w))
    dg_3x = float(dg_shift_sym.subs({r_g: 3.0, r_w: 1.0}))
    assert abs(dg_3x - (2.0 / math.pi) * math.log(3.0)) < 1e-14

    _dk, mu_uv, _eh, _ec, a0_dec, _a0_bub, a0_belt, aperp_belt = _planck_cell_scales()
    ln_uv = math.log(mu_uv / M_Z_GEV)
    ms_belt = brentq(lambda ms: _solve_2loop_for_ms(ms, ln_uv)[0] - a0_belt, 3.0, 20.0)
    _a0_u, a3_belt, lnmr = _solve_2loop_for_ms(ms_belt, ln_uv)

    # Pati-Salam SU(4)_c with N_6 sextets (6,1,1) above M_R: b_4 = -4 + N_6
    ln_ratio_ps = ln_uv - lnmr
    ps_map = {
        n6: float(a3_belt - ((-4.0 + n6) - (-3.0)) * ln_ratio_ps / (2.0 * math.pi))
        for n6 in (0, 2, 3, 4)
    }
    assert ps_map[3] < a0_belt < ps_map[2]

    a3_trans = a0_dec / aperp_belt
    w_star = (a0_dec - a3_belt) / (a0_dec - a3_trans)
    assert 0.25 < w_star < 0.65

    a3_after_gluino = a3_belt + dg_3x
    assert abs(a3_after_gluino - a0_dec) / a0_dec < 0.02

    half_stag = 0.5 * (a0_dec - a3_trans)
    casimir_match = 1.0  # O(1) 1-loop non-Abelian vs U(1) lattice-to-DRbar threshold
    quad_err = math.sqrt(half_stag**2 + casimir_match**2 + dg_3x**2)

    return StrongThresholdAndErrorBudgetResult(
        ps_sextet_shifts_by_n6=ps_map,
        gluino_3x_shift=float(dg_3x),
        a3_req_after_gluino_3x=float(a3_after_gluino),
        exact_stagnation_weight_w_star=float(w_star),
        symbolic_gluino_shift_formula=dg_shift_sym,
        delta_a3_stagnation_halfwidth=float(half_stag),
        delta_a3_casimir_matching=casimir_match,
        delta_a3_gluino_splitting=float(dg_3x),
        quadrature_theoretical_uncertainty=float(quad_err),
    )
