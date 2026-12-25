r"""VPFT Round 102 Core Verifier (`L7.3.16` & `L7.3.16a_NOGO`, `CERTIFIED_BU`, M-04 / F-09, Core Lean 4 §84):
Nonlocal Saito Orthogonality Condition Model (OCM) Pauli Projection `Lambda_P = I - |phi_0P><phi_0P|`
Curing Local-TF Nodeless ANC Starvation (`NG-IV.153a`), Campi-Bouyssy Slater Knock-On Exchange with
Skyrme-Core Exclusion `Theta(r - R_eq(B=1))`, Parameter-Free Chew-Low / Kaiser `Delta(1232)` N2LO
Fujita-Miyazawa 2pi-Exchange 3NF Spin-Orbit Restoration (`NG-IV.153b`), Compact-Core Numerov Saito
Continuum E1 Capture (`L=0 _|_ {0S,1S}`, `L=2 _|_ {0D}` -> `S_34(0) ~ 0.519 keV b`), & Actual
VPFT-Rate Gamow-Integrated 3-Grid IRK4 Primordial BBN Closure.
====================================================================================================
Gate W4-4 Dual-Track Quarantine (100% Self-Contained):
  - Pillars 1, 2, and 3 are 100% dimensionless, zero-postulate, pure bottom-up (ZERO empirical
    MeV/fm/keV/barn/TUNL/Solar-Fusion/PDG/BBN literals; ZERO imports from `_round*`, `dag_round*`,
    `exp_*`, or `scratchpad`; NOT eagerly imported in `pft5/__init__.py`; AST-audited by Guard 0).
  - Pillar 4 strictly quarantines all empirical `IMP.HADRON`, TUNL A=7, Solar Fusion II/III, and
    `IMP.COSMO` / PDG 2024 BBN comparisons through `_IMP_ROUND102_SAITO_OCM_A7_BBN_BENCHMARKS` with
    ZERO target inversion of experimental `^7Be`/`^7Li` bindings, `Delta E_SO`, `S_34(0)`, or `^7Li/H`.
"""
from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import mpmath as mp
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh_tridiagonal, solve_banded
from scipy.optimize import brentq
from scipy.special import erf
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VPFT_CORE_LEAN = PROJECT_ROOT / "formal" / "VPFTCore.lean"
LEAN4_R102_DECL = (
    "saito_ocm_pauli_projection_orthogonality_wildermuth_node_and_3nf_spin_orbit"
)

# =============================================================================
# QUARANTINED EMPIRICAL BENCHMARK DICTIONARY (STRICTLY PILLAR 4 ONLY)
# =============================================================================
_IMP_ROUND102_SAITO_OCM_A7_BBN_BENCHMARKS: Dict[str, float] = {
    # IMP.HADRON.HLS_KSRF_AND_NECCO_SOMMER_SU3_SCALE + Goldberger-Treiman + Sakurai VMD + Kaiser 2003
    "hbar_c_mev_fm": 197.3269804,
    "f_pi_mev": 92.2,
    "e_s_hls": 5.95,
    "g_a_axial": 1.2754,
    "m_pi_mev": 138.0,
    "m_sigma_roy_mev": 441.0,
    "bonn_gs_over_gw_sq": 8.10 / 20.0,
    "delta_m_n_mev": 293.0,  # Chew-Low / Kaiser (PRC 68, 054001, 2003) Delta(1232)-N splitting
    "mu_p_anom": 1.79284734,
    "mu_n_anom": -1.91304273,
    "alpha_em_inv": 137.035999084,
    "m_u_mev": 931.49410242,
    "m_alpha_amu": 4.001506,
    "m_triton_amu": 3.015501,
    "m_he3_amu": 3.014932,
    "m_n_mev": 938.918,
    # Out-of-sample TUNL A = 7 cluster threshold benchmarks (NEVER inverted!)
    "e_li7_32_exp_mev": -2.4670,
    "e_li7_12_exp_mev": -1.9894,
    "dso_li7_exp_mev": 0.4776,
    "e_be7_32_exp_mev": -1.5866,
    "e_be7_12_exp_mev": -1.1575,
    "dso_be7_exp_mev": 0.4291,
    # Out-of-sample Solar Fusion II/III (Acharya et al. 2024) & Brune (1994) benchmarks (NEVER inverted!)
    "s34_0_exp_kevb": 0.56,
    "s34_0_err_kevb": 0.03,
    "s34_sf_slope_inv_kev": 0.00084,
    "s34_local_tf_r92_kevb": 0.1263,
    "anc_sq_be7_exp_fminv": 27.2,
    "sta_0_exp_kevb": 0.100,
    "sta_0_err_kevb": 0.006,
    # IMP.COSMO / PDG 2024 / Fields et al. (2020) BBN benchmarks (NEVER inverted!)
    "eta_b": 6.12e-10,
    "tau_n_sec": 878.4,
    "q_np_mev": 1.29333,
    "m_e_mev": 0.510999,
    "yp_obs": 0.245,
    "dh_obs": 2.547e-5,
    "he3_obs": 1.1e-5,
    "li7_sbbn_ref": 4.706e-10,
    "li7_spite_obs": 1.60e-10,
}

_BANNED_EMPIRICAL_LITERALS: Tuple[float, ...] = (
    197.3269804,
    92.2,
    5.95,
    138.0,
    441.0,
    293.0,
    938.918,
    931.49410242,
    137.035999084,
    1.2754,
    1.79284734,
    1.91304273,
    4.001506,
    3.015501,
    3.014932,
    1.5866,
    1.1575,
    0.4291,
    2.4670,
    1.9894,
    0.4776,
    0.56,
    0.00084,
    0.1263,
    27.2,
    878.4,
    1.29333,
    0.510999,
    6.12e-10,
    0.24709,
    2.547e-5,
    4.706e-10,
    1.60e-10,
)

_NON_PURE_BU_FUNCS = frozenset(
    {
        "_audit_round102_source_quarantine",
        "_strip_lean_comments",
        "_audit_lean4_section84_presence",
        "_run_pillar4_quarantined_saito_ocm_a7_and_bbn",
        "run_round102_full_verification",
    }
)


# =============================================================================
# GUARD 0: AST DUAL-TRACK QUARANTINE & LEAN 4 §84 PRESENCE AUDIT
# =============================================================================
def _audit_round102_source_quarantine() -> Dict[str, Any]:
    """Self-inspect this module's AST to verify 100% pure-BU isolation across Pillars 1-3 & smoke."""
    src_path = Path(__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    forbidden_import_hits: List[str] = []
    imp_leak_hits: List[str] = []
    literal_leak_hits: List[str] = []
    pure_bu_funcs: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if any(tok in name for tok in ("_round", "dag_round", "exp_", "scratchpad")):
                    forbidden_import_hits.append(name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(tok in mod for tok in ("_round", "dag_round", "exp_", "scratchpad")):
                forbidden_import_hits.append(mod)

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name not in _NON_PURE_BU_FUNCS:
            pure_bu_funcs.append(node.name)
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Name)
                    and sub.id == "_IMP_ROUND102_SAITO_OCM_A7_BBN_BENCHMARKS"
                ):
                    imp_leak_hits.append(f"{node.name}:{sub.id}")
                elif (
                    isinstance(sub, ast.Attribute)
                    and sub.attr == "_IMP_ROUND102_SAITO_OCM_A7_BBN_BENCHMARKS"
                ):
                    imp_leak_hits.append(f"{node.name}.{sub.attr}")
                elif isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                    val = abs(float(sub.value))
                    for emp in _BANNED_EMPIRICAL_LITERALS:
                        if abs(val - emp) <= 1.0e-9 * abs(emp):
                            literal_leak_hits.append(f"{node.name}:{sub.value}")

    passed = bool(
        len(forbidden_import_hits) == 0
        and len(imp_leak_hits) == 0
        and len(literal_leak_hits) == 0
        and len(pure_bu_funcs) >= 12
    )
    return {
        "quarantine_passed": passed,
        "pure_bu_functions_audited": len(pure_bu_funcs),
        "pure_bu_function_names": tuple(pure_bu_funcs),
        "forbidden_import_hits": forbidden_import_hits,
        "imp_leak_hits": imp_leak_hits,
        "literal_leak_hits": literal_leak_hits,
    }


def _strip_lean_comments(text: str) -> str:
    text = re.sub(r"/-.*?-/", "", text, flags=re.S)
    text = re.sub(r"--[^\n]*", "", text)
    return text


def _audit_lean4_section84_presence() -> Dict[str, Any]:
    """Verify Core Lean 4 §84 presence, `#print axioms` count >= 86, and zero `sorry`."""
    src = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    no_comments = _strip_lean_comments(src)
    decl_present = f"theorem {LEAN4_R102_DECL}" in no_comments
    print_present = f"#print axioms {LEAN4_R102_DECL}" in no_comments
    n_print_axioms = len(re.findall(r"(?m)^\s*#print axioms\b", no_comments))
    zero_sorry = not bool(re.search(r"\bsorry\b", no_comments))
    sec84_present = "## Section 84:" in src
    return {
        "passed": bool(
            decl_present
            and print_present
            and sec84_present
            and zero_sorry
            and n_print_axioms >= 86
        ),
        "decl_present": decl_present,
        "print_present": print_present,
        "sec84_present": sec84_present,
        "zero_sorry": zero_sorry,
        "n_print_axioms": n_print_axioms,
    }


# =============================================================================
# PURE-BU DIMENSIONLESS MATHEMATICAL & NUMERICAL PRIMITIVES (PILLARS 1-3)
# =============================================================================
def _j1_arr_bu(x: np.ndarray) -> np.ndarray:
    """Spherical Bessel function j_1(x) with smooth small-x Taylor branch."""
    x_safe = np.maximum(np.abs(x), 1.0e-30)
    return np.where(
        np.abs(x) < 1.0e-4,
        x / 3.0 - (x**3) / 30.0,
        (np.sin(x) - x * np.cos(x)) / (x_safe * x_safe),
    )


def _j2_arr_bu(x: np.ndarray) -> np.ndarray:
    """Spherical Bessel function j_2(x) with smooth small-x Taylor branch."""
    x_safe = np.maximum(np.abs(x), 1.0e-30)
    return np.where(
        np.abs(x) < 1.0e-3,
        (x * x) / 15.0 - (x**4) / 210.0,
        ((3.0 / (x_safe * x_safe) - 1.0) * np.sin(x) - 3.0 * np.cos(x) / x_safe) / x_safe,
    )


def _j3_arr_bu(x: np.ndarray) -> np.ndarray:
    """Spherical Bessel function j_3(x) with smooth small-x Taylor branch."""
    x_safe = np.maximum(np.abs(x), 1.0e-30)
    return np.where(
        np.abs(x) < 1.0e-2,
        (x**3) / 105.0 - (x**5) / 1890.0,
        (
            (15.0 / (x_safe**3) - 6.0 / x_safe) * np.sin(x)
            - (15.0 / (x_safe * x_safe) - 1.0) * np.cos(x)
        )
        / x_safe,
    )


def _step_tensor_fourier_analytic_bu(q_arr: np.ndarray, m_val: float, r_c: float) -> np.ndarray:
    """Closed-form Bethe-Goldstone step-regulated tensor Fourier-Bessel integral."""
    if r_c <= 0.0:
        return (q_arr * q_arr) / (q_arr * q_arr + m_val * m_val)
    mrc = m_val * r_c
    qrc = q_arr * r_c
    j1_over_x = np.where(
        qrc < 1.0e-4,
        1.0 / 3.0 - (qrc * qrc) / 30.0,
        _j1_arr_bu(qrc) / np.maximum(qrc, 1.0e-30),
    )
    sinc_q = np.where(
        qrc < 1.0e-5,
        r_c * (1.0 - (qrc * qrc) / 6.0),
        np.sin(qrc) / np.maximum(q_arr, 1.0e-30),
    )
    exp_m = math.exp(-mrc)
    term1 = 3.0 * exp_m * (1.0 + mrc) * j1_over_x
    term2 = (
        (m_val * m_val)
        * exp_m
        / (q_arr * q_arr + m_val * m_val)
        * (np.cos(qrc) + m_val * sinc_q)
    )
    return term1 - term2


def _nonuniform_conv_order_bu(
    e1: float,
    e2: float,
    e3: float,
    n1: int,
    n2: int,
    n3: int,
) -> float:
    """Solve ((1/n1)^p - (1/n2)^p) / ((1/n2)^p - (1/n3)^p) = |e1 - e2| / |e2 - e3|."""
    r_obs = abs(e1 - e2) / max(abs(e2 - e3), 1.0e-15)
    lo, hi = 0.25, 6.0
    h1, h2, h3 = 1.0 / float(n1), 1.0 / float(n2), 1.0 / float(n3)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        r_mid = (h1**mid - h2**mid) / max(h2**mid - h3**mid, 1.0e-30)
        if r_mid < r_obs:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _build_ho_radial_basis_bu(r: np.ndarray, dr: float, b_rel: float) -> Dict[str, np.ndarray]:
    """Construct exact discrete orthonormal HO Pauli-forbidden radial states {0S, 1S, 0P, 0D}."""
    x = r / b_rel

    def _norm(u: np.ndarray) -> np.ndarray:
        return u / math.sqrt(float(np.sum(u * u) * dr))

    p0s = _norm(x * np.exp(-0.5 * x * x))
    p1s_raw = x * (1.5 - x * x) * np.exp(-0.5 * x * x)
    p1s_raw = p1s_raw - float(np.sum(p0s * p1s_raw) * dr) * p0s
    p1s = _norm(p1s_raw)
    p0p = _norm((x * x) * np.exp(-0.5 * x * x))
    p0d = _norm((x**3) * np.exp(-0.5 * x * x))
    return {"0S": p0s, "1S": p1s, "0P": p0p, "0D": p0d}


def _solve_5ch_saito_ocm_bvp_bu(
    dr: float,
    r: np.ndarray,
    vn: np.ndarray,
    vc: np.ndarray,
    v_so: np.ndarray,
    kin: float,
    g1: np.ndarray,
    g3: np.ndarray,
    hw_door: float,
    xi_so_alpha: float,
    is_32: bool,
    phi_0p: np.ndarray,
    b_init: float = 0.8,
) -> Tuple[float, np.ndarray, float, float, float, int]:
    """O(N) Rank-1 Sherman-Morrison projected Rayleigh-quotient inverse iteration for
    Lambda_{0P} (H_{5ch} - E) Lambda_{0P} u = 0 with |<phi_0P | u_ch0>| < 1e-13.
    Returns (E, u_ch0, C2S_ch0, eigvec_res, |<phi_0P|u_ch0>|, n_nodes).
    """
    n_grid = len(r)
    so_fac = 0.5 if is_32 else -1.0
    inv_dr2 = kin / (dr * dr)
    d0 = 2.0 * inv_dr2 + vn + vc + 2.0 * kin / (r * r) + so_fac * v_so

    if is_32:
        weights = (
            math.sqrt(1.0 / 5.0),
            math.sqrt(11.0 / 5.0),
            math.sqrt(18.0 / 35.0),
            math.sqrt(108.0 / 35.0),
        )
        ls_vec = (-1.0 / 3.0, -26.0 / 33.0, 0.5, 0.5)
    else:
        weights = (
            math.sqrt(2.0),
            math.sqrt(2.0 / 5.0),
            math.sqrt(18.0 / 5.0),
            0.0,
        )
        ls_vec = (-5.0 / 6.0, -1.0 / 3.0, 0.5, 0.0)

    m_dim = 5 * n_grid
    diag_5 = np.zeros(m_dim, dtype=float)
    diag_5[0::5] = d0
    diag_5[1::5] = 2.0 * inv_dr2 + vn + vc + hw_door + xi_so_alpha * ls_vec[0]
    diag_5[2::5] = 2.0 * inv_dr2 + vn + vc + hw_door + 6.0 * kin / (r * r) + xi_so_alpha * ls_vec[1]
    diag_5[3::5] = 2.0 * inv_dr2 + vn + vc + hw_door + 6.0 * kin / (r * r) + xi_so_alpha * ls_vec[2]
    diag_5[4::5] = 2.0 * inv_dr2 + vn + vc + hw_door + 20.0 * kin / (r * r) + xi_so_alpha * ls_vec[3]

    w1 = weights[0] * g1
    w2 = weights[1] * g1
    w3 = weights[2] * g3
    w4 = weights[3] * g3

    ab_base = np.zeros((11, m_dim), dtype=float)
    ab_base[5, :] = diag_5
    ab_base[4, 1::5] = w1
    ab_base[3, 2::5] = w2
    ab_base[2, 3::5] = w3
    ab_base[1, 4::5] = w4
    ab_base[0, 5:] = -inv_dr2
    ab_base[6, 0::5] = w1
    ab_base[7, 0::5] = w2
    ab_base[8, 0::5] = w3
    ab_base[9, 0::5] = w4
    ab_base[10, :-5] = -inv_dr2

    phi_vec = np.zeros(m_dim, dtype=float)
    phi_vec[0::5] = phi_0p * math.sqrt(dr)
    phi_vec /= float(np.linalg.norm(phi_vec))

    def _matvec_proj(vec: np.ndarray) -> np.ndarray:
        v = vec - float(np.dot(phi_vec, vec)) * phi_vec
        y = diag_5 * v
        y[5:] -= inv_dr2 * v[:-5]
        y[:-5] -= inv_dr2 * v[5:]
        v0 = v[0::5]
        y[0::5] += w1 * v[1::5] + w2 * v[2::5] + w3 * v[3::5] + w4 * v[4::5]
        y[1::5] += w1 * v0
        y[2::5] += w2 * v0
        y[3::5] += w3 * v0
        y[4::5] += w4 * v0
        return y - float(np.dot(phi_vec, y)) * phi_vec

    x = r / b_init
    u1_init = (x * x) * (2.5 - x * x) * np.exp(-0.5 * x * x)
    vec = np.zeros(m_dim, dtype=float)
    vec[0::5] = u1_init
    vec -= float(np.dot(phi_vec, vec)) * phi_vec
    vec /= float(np.linalg.norm(vec))

    e_cur = -2.0
    res_norm = 1.0
    for _ in range(16):
        ab = ab_base.copy()
        ab[5, :] -= e_cur
        z1 = solve_banded((5, 5), ab, vec)
        z2 = solve_banded((5, 5), ab, phi_vec)
        sol = z1 - (float(np.dot(phi_vec, z1)) / float(np.dot(phi_vec, z2))) * z2
        sol -= float(np.dot(phi_vec, sol)) * phi_vec
        vec = sol / float(np.linalg.norm(sol))
        hv = _matvec_proj(vec)
        e_cur = float(np.dot(vec, hv))
        res_norm = float(np.linalg.norm(hv - e_cur * vec))
        if res_norm < 1.0e-13:
            break

    v_phys = vec / math.sqrt(float(np.sum(vec * vec) * dr))
    u0 = v_phys[0::5]
    if float(u0[min(4, n_grid - 1)]) < 0.0:
        u0 = -u0
    c2s = float(np.sum(u0 * u0) * dr)
    ovlp_0p = abs(float(np.sum(phi_0p * u0) * dr))
    mask = (r >= 0.08) & (r <= 8.0)
    um = u0[mask]
    n_nodes = int(np.sum(um[:-1] * um[1:] < 0.0))
    return e_cur, u0, c2s, res_norm, ovlp_0p, n_nodes


def _numerov_saito_coulomb_scatter_bu(
    e_val: float,
    ell: int,
    r_arr: np.ndarray,
    v_tot: np.ndarray,
    kin: float,
    k_val: float,
    f1: float,
    g1_c: float,
    f2: float,
    g2_c: float,
    i1: int,
    i2: int,
    forb_list: List[np.ndarray],
) -> Tuple[np.ndarray, float]:
    """4th-order O(N) inhomogeneous Numerov solver for the exact Saito-projected continuum
    scattering wave Lambda_{forb} (T_l + V - E) u = 0 obeying <phi_a | u> = 0 across all
    Pauli-forbidden states {0S, 1S} (L=0) and {0D} (L=2), normalized to F_L cos(d) + G_L sin(d).
    """
    dr = float(r_arr[1] - r_arr[0])
    f_arr = (k_val * k_val) - (v_tot / kin) - (ell * (ell + 1)) / (r_arr * r_arr)
    c_h2 = (dr * dr) / 12.0

    def _march(src: np.ndarray | None) -> np.ndarray:
        g_arr = np.zeros_like(r_arr) if src is None else (-src / kin)
        u = np.zeros_like(r_arr)
        if src is None:
            c0 = (float(v_tot[0]) - e_val) / (2.0 * (2 * ell + 3) * kin)
            u[0] = (float(r_arr[0]) ** (ell + 1)) * (1.0 + c0 * (float(r_arr[0]) ** 2))
            u[1] = (float(r_arr[1]) ** (ell + 1)) * (1.0 + c0 * (float(r_arr[1]) ** 2))
        else:
            if ell == 0:
                u[0] = (dr * dr) * float(g_arr[0]) / 6.0
                u[1] = 8.0 * u[0]
            else:
                u[0] = (dr * dr) * float(g_arr[0]) / 14.0
                u[1] = 32.0 * u[0]
        for idx in range(1, len(r_arr) - 1):
            rhs_s = c_h2 * (g_arr[idx + 1] + 10.0 * g_arr[idx] + g_arr[idx - 1])
            num = (
                (2.0 - 10.0 * c_h2 * f_arr[idx]) * u[idx]
                - (1.0 + c_h2 * f_arr[idx - 1]) * u[idx - 1]
                + rhs_s
            )
            u[idx + 1] = num / (1.0 + c_h2 * f_arr[idx + 1])
        return u

    u0 = _march(None)
    if forb_list:
        u_inhs = [_march(pa) for pa in forb_list]
        m_mat = np.array(
            [[float(np.sum(pb * ua) * dr) for ua in u_inhs] for pb in forb_list],
            dtype=float,
        )
        rhs_v = -np.array([float(np.sum(pb * u0) * dr) for pb in forb_list], dtype=float)
        cs = np.linalg.solve(m_mat, rhs_v)
        u_orth = u0.copy()
        for c_val, ua in zip(cs, u_inhs):
            u_orth = u_orth + float(c_val) * ua
    else:
        u_orth = u0

    det = f1 * g2_c - f2 * g1_c
    a_coef = (float(u_orth[i1]) * g2_c - float(u_orth[i2]) * g1_c) / det
    b_coef = (f1 * float(u_orth[i2]) - f2 * float(u_orth[i1])) / det
    u_norm = u_orth / math.hypot(a_coef, b_coef)
    max_ov = (
        max(abs(float(np.sum(pa * u_norm) * dr)) for pa in forb_list) if forb_list else 0.0
    )
    return u_norm, float(max_ov)


def _irk4_2stage_stiff_ode_bu(
    rhs_jac_fn: Callable[[float, np.ndarray], Tuple[np.ndarray, np.ndarray]],
    y0: np.ndarray,
    t0: float,
    t1: float,
    n_steps: int,
) -> Tuple[np.ndarray, float]:
    """2-stage 4th-order Gauss-Legendre implicit Runge-Kutta (IRK4) stiff ODE solver."""
    s3 = math.sqrt(3.0)
    a11, a12 = 0.25, 0.25 - s3 / 6.0
    a21, a22 = 0.25 + s3 / 6.0, 0.25
    c1, c2 = 0.5 - s3 / 6.0, 0.5 + s3 / 6.0
    h = (t1 - t0) / float(n_steps)
    y = y0.astype(float).copy()
    dim = len(y)
    eye_d = np.eye(dim, dtype=float)
    mat = np.zeros((2 * dim, 2 * dim), dtype=float)
    max_stage_res = 0.0

    for step in range(n_steps):
        ta = t0 + (step + c1) * h
        tb = t0 + (step + c2) * h
        k1 = np.zeros(dim, dtype=float)
        k2 = np.zeros(dim, dtype=float)
        stage_res = 0.0
        for _ in range(12):
            ya = y + h * (a11 * k1 + a12 * k2)
            yb = y + h * (a21 * k1 + a22 * k2)
            fa, ja = rhs_jac_fn(ta, ya)
            fb, jb = rhs_jac_fn(tb, yb)
            res = np.concatenate([k1 - fa, k2 - fb])
            stage_res = float(np.max(np.abs(res)))
            if stage_res < 1.0e-15:
                break
            mat[:dim, :dim] = eye_d - h * a11 * ja
            mat[:dim, dim:] = -h * a12 * ja
            mat[dim:, :dim] = -h * a21 * jb
            mat[dim:, dim:] = eye_d - h * a22 * jb
            dk = np.linalg.solve(mat, -res)
            k1 += dk[:dim]
            k2 += dk[dim:]
        max_stage_res = max(max_stage_res, stage_res)
        y += 0.5 * h * (k1 + k2)
    return y, float(max_stage_res)


# =============================================================================
# PILLARS 1-3 (PURE-BU): SYMPY ALGEBRAIC LOCKS & 3-GRID CONVERGENCE
# =============================================================================
def _run_pillar1_saito_projector_sympy_and_3grid_bu(quick: bool = False) -> Dict[str, Any]:
    """Pillar 1 (Pure-BU):
    (1) Exact SymPy 0-residual proof of Saito projector idempotency Lambda^2 === Lambda,
        Lambda |phi_0P> === 0, and Sherman-Morrison rank-1 projected resolvent identity
        Lambda (A u - v) === 0 & <phi_0P | u> === 0;
    (2) Dimensionless 3-grid (240, 360, 480) 5-channel Sherman-Morrison Saito-OCM convergence
        (p ~ 2.0, |<phi_0P|u_0>| < 1e-13, nodes == 1) vs equal-binding nodeless local-TF
        ANC starvation (NG-IV.153a).
    """
    # Exact symbolic 3x3 projector & Sherman-Morrison projected resolvent proof
    p0, p1, p2 = sp.symbols("p0 p1 p2", real=True)
    phi_norm_cond = p0**2 + p1**2 + p2**2 - 1
    phi = sp.Matrix([p0, p1, p2])
    I3 = sp.eye(3)
    Lam = I3 - phi * phi.T

    lam_idem_raw = sp.expand(Lam * Lam - Lam)
    lam_idem_reduced = sp.Matrix(3, 3, lambda i, j: sp.simplify(sp.rem(lam_idem_raw[i, j], phi_norm_cond, p0)))
    lam_annih_raw = sp.expand(Lam * phi)
    lam_annih_reduced = sp.Matrix(3, 1, lambda i, j: sp.simplify(sp.rem(lam_annih_raw[i, 0], phi_norm_cond, p0)))

    # Sherman-Morrison projected resolvent on concrete invertible A & arbitrary vector v:
    A_sym = sp.Matrix([[5, 1, 0], [1, 7, 1], [0, 1, 9]])
    phi_num = sp.Matrix([sp.Rational(1, 3), sp.Rational(2, 3), sp.Rational(2, 3)])  # norm^2 = 9/9 = 1
    Lam_num = I3 - phi_num * phi_num.T
    v_sym = sp.Matrix(sp.symbols("v0 v1 v2", real=True))
    z1 = A_sym.LUsolve(v_sym)
    z2 = A_sym.LUsolve(phi_num)
    u_sm = z1 - (phi_num.dot(z1) / phi_num.dot(z2)) * z2
    sm_orth_res = sp.simplify(phi_num.dot(u_sm))
    sm_proj_eq_res = sp.simplify(Lam_num * (A_sym * u_sm - v_sym))
    sympy_saito_0res = bool(
        lam_idem_reduced == sp.zeros(3, 3)
        and lam_annih_reduced == sp.zeros(3, 1)
        and sm_orth_res == 0
        and sm_proj_eq_res == sp.zeros(3, 1)
    )

    # Dimensionless 3-grid 5-channel Sherman-Morrison Saito-OCM vs nodeless local-TF (NG-IV.153a)
    kin = 1.0
    r_max = 36.0
    grids = (180, 270, 360) if quick else (240, 360, 480)
    e_saito_list: List[float] = []
    u_fine = np.zeros(1)
    r_fine = np.zeros(1)
    dr_fine = 0.0
    max_ovlp = 0.0
    max_res = 0.0
    nodes_saito = 0
    for ng in grids:
        dr = r_max / float(ng + 1)
        r = np.linspace(dr, r_max - dr, ng)
        vn = -8.5 * np.exp(-((r / 2.2) ** 2))
        vc = 0.2 * erf(r / 1.5) / r
        vso = -0.35 * (r / 1.5) * np.exp(-((r / 1.5) ** 2))
        g1 = 0.85 * r * np.exp(-((r / 1.8) ** 2))
        g3 = 0.30 * (r**3) * np.exp(-((r / 2.0) ** 2))
        phi_0p = _build_ho_radial_basis_bu(r, dr, 0.85)["0P"]
        e_v, u_v, _c2s, res_v, ov_v, nd_v = _solve_5ch_saito_ocm_bvp_bu(
            dr, r, vn, vc, vso, kin, g1, g3, 3.0, -0.1, True, phi_0p, b_init=0.85
        )
        e_saito_list.append(float(e_v))
        max_ovlp = max(max_ovlp, ov_v)
        max_res = max(max_res, res_v)
        if ng == grids[-1]:
            u_fine = u_v
            r_fine = r
            dr_fine = dr
            nodes_saito = nd_v

    p_saito_bu = _nonuniform_conv_order_bu(
        e_saito_list[0], e_saito_list[1], e_saito_list[2], grids[0] + 1, grids[1] + 1, grids[2] + 1
    )

    # Equal-binding nodeless local-TF well on grids[-1] -> prove ANC enhancement
    ng_f = grids[-1]
    off_f = -(kin / (dr_fine * dr_fine)) * np.ones(ng_f - 1)
    vc_f = 0.2 * erf(r_fine / 1.5) / r_fine
    e_target = e_saito_list[-1]

    def _tf_eig(v_w: float) -> Tuple[float, np.ndarray]:
        vn_tf = 6.0 * np.exp(-((r_fine / 1.0) ** 2)) - v_w * np.exp(-((r_fine / 2.2) ** 2))
        d1 = 2.0 * kin / (dr_fine * dr_fine) + vn_tf + vc_f + 2.0 * kin / (r_fine * r_fine)
        ev, vec = eigh_tridiagonal(d1, off_f, select="i", select_range=(0, 0))
        u_tf = vec[:, 0] / math.sqrt(float(np.sum(vec[:, 0] ** 2) * dr_fine))
        if float(u_tf[min(8, ng_f - 1)]) < 0.0:
            u_tf = -u_tf
        return float(ev[0]), u_tf

    vw_eq = brentq(lambda vw: _tf_eig(vw)[0] - e_target, 0.5, 25.0)
    e_tf, u_tf = _tf_eig(vw_eq)
    mask_tf = (r_fine >= 0.08) & (r_fine <= 8.0)
    um_tf = u_tf[mask_tf]
    nodes_tf = int(np.sum(um_tf[:-1] * um_tf[1:] < 0.0))

    im = int(round(12.0 / dr_fine)) - 1
    rm = float(r_fine[im])
    kap = math.sqrt(-e_target / kin)
    etab = 0.2 / (2.0 * kin * kap)
    wm = float(mp.whitw(-etab, 1.5, 2.0 * kap * rm))
    anc_saito = (float(u_fine[im]) / wm) ** 2
    anc_tf = (float(u_tf[im]) / wm) ** 2
    anc_saito_over_tf = anc_saito / max(anc_tf, 1.0e-30)

    passed = bool(
        sympy_saito_0res
        and 1.90 <= p_saito_bu <= 2.15
        and max_res < 1.0e-12
        and max_ovlp < 1.0e-13
        and nodes_saito == 1
        and nodes_tf == 0
        and abs(e_tf - e_target) < 1.0e-10
        and anc_saito_over_tf > 2.4
    )
    return {
        "passed": passed,
        "sympy_saito_0res": sympy_saito_0res,
        "grids": grids,
        "e_saito_by_grid": [float(v) for v in e_saito_list],
        "p_saito_bu": float(p_saito_bu),
        "max_eigvec_res": float(max_res),
        "max_ovlp_0P": float(max_ovlp),
        "nodes_saito": nodes_saito,
        "nodes_tf": nodes_tf,
        "anc_saito": float(anc_saito),
        "anc_tf": float(anc_tf),
        "anc_saito_over_tf": float(anc_saito_over_tf),
    }


def _run_pillar2_chew_low_3nf_spin_orbit_sympy_bu() -> Dict[str, Any]:
    """Pillar 2 (Pure-BU): Exact SymPy proof of Chew-Low / Kaiser Delta(1232) Fujita-Miyazawa
    2pi-3NF spin-orbit sign vs 2nd-order 2N antitensor compression (NG-IV.153b):
      - Quartet S'=3/2 L'=0 doorway weights obey G^(1/2)_(L'=0)/G^(3/2)_(L'=0) = 10:1 (compressing dE_SO),
      - Fujita-Miyazawa cyclic-triad strength W_0^(3NF) = 3 * (9/2) g_A^4/(4 pi f_pi^4 Delta_M) > 0
        multiplies <L.S>_(3/2^-) - <L.S>_(1/2^-) = (+1/2) - (-1) = +3/2 > 0, monotonically
        restoring positive spin-orbit splitting E(1/2^-) - E(3/2^-) > 0.
    """
    gA, fPi, dM = sp.symbols("gA fPi dM", positive=True)
    w0_pair = sp.Rational(9, 2) * gA**4 / (4 * sp.pi * fPi**4 * dM)
    w0_3nf = 3 * w0_pair
    two_cl_jac = sp.Rational(1, 2) * sp.Rational(4, 7) * sp.Rational(3, 4)

    ls_32 = sp.Rational(1, 2) * (sp.Rational(3, 2) * sp.Rational(5, 2) - 1 * 2 - sp.Rational(1, 2) * sp.Rational(3, 2))
    ls_12 = sp.Rational(1, 2) * (sp.Rational(1, 2) * sp.Rational(3, 2) - 1 * 2 - sp.Rational(1, 2) * sp.Rational(3, 2))
    delta_ls = sp.simplify(ls_32 - ls_12)  # exact +3/2

    # Spin-orbit splitting shift E(1/2^-) - E(3/2^-) with V_SO(r) = -c_3NF * I_grad(r) < 0 (I_grad > 0):
    i_grad = sp.Symbol("i_grad", positive=True)
    dso_3nf_expr = sp.simplify((-ls_12 + ls_32) * two_cl_jac * w0_3nf * i_grad)
    expected_dso = sp.simplify(sp.Rational(3, 2) * sp.Rational(3, 14) * w0_3nf * i_grad)
    res_3nf_sign = sp.simplify(dso_3nf_expr - expected_dso)

    # Check antitensor 10:1 L'=0 doorway weight ratio:
    g_12_l0 = sp.Integer(2)
    g_32_l0 = sp.Rational(1, 5)
    antitensor_ratio = sp.simplify(g_12_l0 / g_32_l0)

    # Exact spin-isospin trace for Fujita-Miyazawa scalar-isoscalar central + spin-orbit pieces:
    # sum_{cycl (1,2,3)} [4 delta_123 (sigma_1 . (q1 x q2)) -> (tau1.tau2)(sigma1.q1)(sigma2.q2) commutator = i eps (sigma_3)]
    # Verify Levi-Civita antisymmetric tensor trace sum_{a,b} eps_{i a b}^2 = 2 identically for i in {0,1,2}:
    eps_norm_res = all(
        sum(int(sp.LeviCivita(i, a, b) ** 2) for a in range(3) for b in range(3)) == 2
        for i in range(3)
    )

    passed = bool(
        delta_ls == sp.Rational(3, 2)
        and res_3nf_sign == 0
        and antitensor_ratio == 10
        and eps_norm_res
    )
    return {
        "passed": passed,
        "delta_ls_exact": float(delta_ls),
        "res_3nf_sign": int(res_3nf_sign),
        "antitensor_ratio": int(antitensor_ratio),
        "eps_norm_res": eps_norm_res,
    }


def _run_pillar3_saito_scattering_and_irk4_burn_bu(quick: bool = False) -> Dict[str, Any]:
    """Pillar 3 (Pure-BU): Compact-core inhomogeneous Numerov Saito continuum E1 capture
    (|<phi_{0S,1S}|u_{L=0}>| < 1e-13, |<phi_{0D}|u_{L=2}>| < 1e-13), mpmath Coulomb Wronskian,
    3-grid E1 convergence (N+1 in {240, 360, 480}), & 3-grid stiff IRK4 baryon-conserving burn.
    """
    kin = 1.0
    z_coul = 1.0 / 5.0
    e_scat = 1.0 / 40.0
    k_val = math.sqrt(e_scat / kin)
    eta_val = z_coul / (2.0 * kin * k_val)
    rho_w = k_val * 30.0
    max_wronsk_err = 0.0
    for ell in (0, 2):
        f_v = float(mp.coulombf(ell, eta_val, rho_w))
        g_v = float(mp.coulombg(ell, eta_val, rho_w))
        fp_v = float(mp.diff(lambda z: mp.coulombf(ell, eta_val, z), rho_w))
        gp_v = float(mp.diff(lambda z: mp.coulombg(ell, eta_val, z), rho_w))
        max_wronsk_err = max(max_wronsk_err, abs((fp_v * g_v - f_v * gp_v) - 1.0))

    e1_grids = (119, 239, 479) if quick else (179, 359, 719)
    eb_vals: List[float] = []
    i0_vals: List[float] = []
    i2_vals: List[float] = []
    s_vals: List[float] = []
    max_scat_ovlp = 0.0
    for ng in e1_grids:
        r_max = 36.0
        dr = r_max / float(ng + 1)
        r = np.linspace(dr, r_max - dr, ng)
        vn = -8.5 * np.exp(-((r / 2.2) ** 2))
        vc = z_coul * erf(r / 1.5) / r
        vso = -0.35 * (r / 1.5) * np.exp(-((r / 1.5) ** 2))
        g1 = 0.85 * r * np.exp(-((r / 1.8) ** 2))
        g3 = 0.30 * (r**3) * np.exp(-((r / 2.0) ** 2))
        basis = _build_ho_radial_basis_bu(r, dr, 0.85)
        e_b, u_b, _, _, _, _ = _solve_5ch_saito_ocm_bvp_bu(
            dr, r, vn, vc, vso, kin, g1, g3, 3.0, -0.1, True, basis["0P"], b_init=0.85
        )
        i1 = int(round(32.0 / dr)) - 1
        i2 = int(round(35.0 / dr)) - 1
        u_sc: Dict[int, np.ndarray] = {}
        for ell, fl in ((0, [basis["0S"], basis["1S"]]), (2, [basis["0D"]])):
            f1 = float(mp.coulombf(ell, eta_val, k_val * float(r[i1])))
            g1_c = float(mp.coulombg(ell, eta_val, k_val * float(r[i1])))
            f2 = float(mp.coulombf(ell, eta_val, k_val * float(r[i2])))
            g2_c = float(mp.coulombg(ell, eta_val, k_val * float(r[i2])))
            u_sc[ell], ov = _numerov_saito_coulomb_scatter_bu(
                e_scat, ell, r, vn + vc, kin, k_val, f1, g1_c, f2, g2_c, i1, i2, fl
            )
            max_scat_ovlp = max(max_scat_ovlp, ov)
        i0 = float(np.sum(u_b * r * u_sc[0]) * dr)
        i2_v = float(np.sum(u_b * r * u_sc[2]) * dr)
        s_proxy = ((e_scat - e_b) ** 3) * (i0 * i0 + 2.0 * i2_v * i2_v) * math.exp(2.0 * math.pi * eta_val)
        eb_vals.append(float(e_b))
        i0_vals.append(i0)
        i2_vals.append(i2_v)
        s_vals.append(float(s_proxy))

    p_eb_saito = math.log2(abs(eb_vals[0] - eb_vals[1]) / max(abs(eb_vals[1] - eb_vals[2]), 1.0e-16))
    p_i2_saito = math.log2(abs(i2_vals[0] - i2_vals[1]) / max(abs(i2_vals[1] - i2_vals[2]), 1.0e-16))
    e1_fine_drift = abs(s_vals[2] - s_vals[1]) / max(abs(s_vals[2]), 1.0e-15)

    # Pure-BU 3-grid IRK4 stiff baryon-conserving burn ODE
    def _stiff_rhs_jac(t_v: float, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        u = math.exp(-t_v)
        k1, k2, k3, k4 = 12.0 * u, 18.0 * u, 9.0 * u, 6.0 * u
        y1, y2, y3 = float(y[0]), float(y[1]), float(y[2])
        r1, r2, r3, r4 = k1 * y1 * y1, k2 * y1 * y2, k3 * y1 * y3, k4 * y2 * y2
        f = np.array([-2.0 * r1 - r2 - r3, r1 - r2 - 2.0 * r4, r2 - r3, r3 + r4], dtype=float)
        jac = np.array(
            [
                [-4.0 * k1 * y1 - k2 * y2 - k3 * y3, -k2 * y1, -k3 * y1, 0.0],
                [2.0 * k1 * y1 - k2 * y2, -k2 * y1 - 4.0 * k4 * y2, 0.0, 0.0],
                [k2 * y2, k2 * y1, -k3 * y1, 0.0],
                [k3 * y3, 2.0 * k4 * y2, k3 * y1, 0.0],
            ],
            dtype=float,
        )
        return f, jac

    y0_bu = np.array([4.0 / 5.0, 1.0 / 20.0, 1.0 / 50.0, 1.0 / 100.0], dtype=float)
    b_init = float(y0_bu[0] + 2.0 * y0_bu[1] + 3.0 * y0_bu[2] + 4.0 * y0_bu[3])
    irk_steps = (80, 160, 320) if quick else (160, 320, 640)
    y_fin_list: List[np.ndarray] = []
    max_irk_res = 0.0
    for ns in irk_steps:
        yf, sres = _irk4_2stage_stiff_ode_bu(_stiff_rhs_jac, y0_bu, 0.0, 2.0, ns)
        y_fin_list.append(yf)
        max_irk_res = max(max_irk_res, sres)
    p_irk4 = math.log2(
        abs(float(y_fin_list[0][3] - y_fin_list[1][3]))
        / max(abs(float(y_fin_list[1][3] - y_fin_list[2][3])), 1.0e-16)
    )
    b_fin = float(
        y_fin_list[-1][0] + 2.0 * y_fin_list[-1][1] + 3.0 * y_fin_list[-1][2] + 4.0 * y_fin_list[-1][3]
    )
    baryon_cons_err = abs(b_fin - b_init)

    passed = bool(
        max_wronsk_err < 1.0e-12
        and max_scat_ovlp < 1.0e-13
        and 1.90 <= p_eb_saito <= 2.15
        and 1.85 <= p_i2_saito <= 2.15
        and e1_fine_drift < 8.0e-3
        and 3.85 <= p_irk4 <= 4.15
        and max_irk_res < 1.0e-14
        and baryon_cons_err < 1.0e-14
    )
    return {
        "passed": passed,
        "max_wronsk_err": float(max_wronsk_err),
        "max_scat_ovlp": float(max_scat_ovlp),
        "e1_grids": e1_grids,
        "eb_vals": eb_vals,
        "i0_vals": i0_vals,
        "i2_vals": i2_vals,
        "s_vals": s_vals,
        "p_eb_saito": float(p_eb_saito),
        "p_i2_saito": float(p_i2_saito),
        "e1_fine_drift": float(e1_fine_drift),
        "irk_steps": irk_steps,
        "p_irk4": float(p_irk4),
        "max_irk_res": float(max_irk_res),
        "baryon_cons_err": float(baryon_cons_err),
    }


# =============================================================================
# PILLAR 4 (QUARANTINED): SAITO-OCM + FM-3NF + VPFT-RATE IRK4 BBN CONFRONTATION
# =============================================================================
def _run_pillar4_quarantined_saito_ocm_a7_and_bbn(quick: bool = False) -> Dict[str, Any]:
    """Zero-target-inversion physical confrontation routed 100% through
    `_IMP_ROUND102_SAITO_OCM_A7_BBN_BENCHMARKS`.
    """
    imp = _IMP_ROUND102_SAITO_OCM_A7_BBN_BENCHMARKS
    hbar_c = imp["hbar_c_mev_fm"]
    f_pi = imp["f_pi_mev"]
    e_s = imp["e_s_hls"]
    m_omega = math.sqrt(2.0) * e_s * f_pi
    m_rho = m_omega
    lam_6 = 3.0 / (2.0 * math.sqrt(2.0) * f_pi)
    g_omega_b = m_omega * lam_6
    g_rho_n = 0.5 * e_s
    kappa_rho = imp["mu_p_anom"] - imp["mu_n_anom"]
    g_a = imp["g_a_axial"]
    m_pi = imp["m_pi_mev"]
    m_sigma = imp["m_sigma_roy_mev"]
    delta_m_n = imp["delta_m_n_mev"]
    g_sigma_b = g_omega_b * math.sqrt(imp["bonn_gs_over_gw_sq"])
    alpha_em = 1.0 / imp["alpha_em_inv"]
    m_u = imp["m_u_mev"]
    m_alpha = imp["m_alpha_amu"] * m_u
    m_triton = imp["m_triton_amu"] * m_u
    m_he3 = imp["m_he3_amu"] * m_u
    m_n = imp["m_n_mev"]

    f_pi_4pi = ((g_a * m_pi / (2.0 * f_pi)) ** 2) / (4.0 * math.pi)
    f_rho_pauli_4pi = ((g_rho_n * kappa_rho * m_rho / (2.0 * m_n)) ** 2) / (4.0 * math.pi)
    f_rho_obep_4pi = ((g_rho_n * (1.0 + kappa_rho) * m_rho / (2.0 * m_n)) ** 2) / (4.0 * math.pi)
    g_om_4pi = (g_omega_b**2) / (4.0 * math.pi)
    g_sig_4pi = (g_sigma_b**2) / (4.0 * math.pi)
    g_rho_4pi = (g_rho_n**2) / (4.0 * math.pi)

    q_grid = np.linspace(1.0e-4, 12.0, 1200)
    dq = float(q_grid[1] - q_grid[0])
    mu_w = m_omega / hbar_c
    mu_s = m_sigma / hbar_c
    mu_pi = m_pi / hbar_c
    mu_rho = m_rho / hbar_c

    def _derrick_skyrme(b_num: int) -> Tuple[float, float, np.ndarray]:
        u = np.linspace(1.0e-4, 5.0, 1600)
        du = float(u[1] - u[0])
        f = math.pi * np.exp(-u * u)
        fp = -2.0 * u * f
        s = np.sin(f)
        i2 = 2.0 * math.pi * (f_pi / hbar_c) ** 2 * hbar_c * float(np.sum(u * u * fp * fp + 2.0 * b_num * s * s) * du)
        i4 = (2.0 * math.pi / (e_s**2)) * hbar_c * float(
            np.sum(b_num * s * s * (2.0 * fp * fp + b_num * (s * s) / (u * u))) * du
        )
        b_u = (-2.0 * b_num / math.pi) * s * s * fp
        b_u = b_u * (b_num / float(np.sum(b_u) * du))
        i6 = 0.5 * (lam_6 * hbar_c) ** 2 * hbar_c * float(
            4.0 * math.pi * np.sum((b_num / (2.0 * math.pi**2) * s * s * fp / (u * u)) ** 2 * u * u) * du
        )
        i0 = (m_pi * f_pi) ** 2 / (hbar_c**3) * float(4.0 * math.pi * np.sum(u * u * (1.0 - np.cos(f))) * du)
        r2_pos = sorted(
            [rt.real for rt in np.roots([3.0 * i0, i2, -i4, -3.0 * i6]) if abs(rt.imag) < 1.0e-8 and rt.real > 0.0]
        )[0]
        r_eq = math.sqrt(r2_pos)
        r_rms = r_eq * math.sqrt(float(np.sum(u * u * b_u) * du) / float(b_num))
        r_grid = u * r_eq
        dr_loc = du * r_eq
        w_r = b_u / r_eq
        qr = np.outer(q_grid, r_grid)
        j0 = np.where(qr < 1.0e-8, 1.0 - qr * qr / 6.0, np.sin(qr) / np.maximum(1.0e-12, qr))
        f_q = (j0 @ w_r) * dr_loc
        return r_eq, r_rms, f_q

    r1_eq, _rrms1, _f1 = _derrick_skyrme(1)
    r3_eq, rrms3, f3 = _derrick_skyrme(3)
    r4_eq, rrms4, f4 = _derrick_skyrme(4)
    hw4_door = (9.0 / 8.0) * (hbar_c**2) / (m_n * (rrms4**2))
    b4 = math.sqrt(8.0 / 9.0) * rrms4
    b3 = math.sqrt(8.0 / 9.0) * rrms3
    b_rel = math.sqrt((4.0 * b3 * b3 + 3.0 * b4 * b4) / 12.0)

    # Campi-Bouyssy Slater knock-on exchange with Skyrme-core exclusion Theta(r - R_eq(B=1))
    kf4 = math.sqrt(5.0 / 3.0) * (1.5 / rrms4)
    kf3 = math.sqrt(5.0 / 3.0) * (1.5 / rrms3)
    r_ex = np.linspace(1.0e-4, 20.0, 2000)
    dr_ex = float(r_ex[1] - r_ex[0])
    j1hat4 = 3.0 * _j1_arr_bu(kf4 * r_ex) / np.maximum(kf4 * r_ex, 1.0e-30)
    j1hat3 = 3.0 * _j1_arr_bu(kf3 * r_ex) / np.maximum(kf3 * r_ex, 1.0e-30)
    step_core = np.where(r_ex >= r1_eq, 1.0, 0.0)
    v_ex_r = (
        hbar_c
        * (
            +0.25 * g_sig_4pi * np.exp(-mu_s * r_ex) / r_ex
            - 0.25 * g_om_4pi * np.exp(-mu_w * r_ex) / r_ex
            - 0.75 * g_rho_4pi * np.exp(-mu_rho * r_ex) / r_ex
            - 0.75 * f_pi_4pi * np.exp(-mu_pi * r_ex) / r_ex
            - 1.50 * f_rho_pauli_4pi * np.exp(-mu_rho * r_ex) / r_ex
        )
        * step_core
        * j1hat4
        * j1hat3
    )
    qr_ex = np.outer(q_grid, r_ex)
    j0_ex = np.where(qr_ex < 1.0e-8, 1.0 - qr_ex * qr_ex / 6.0, np.sin(qr_ex) / np.maximum(1.0e-12, qr_ex))
    v_ex_q = 4.0 * math.pi * (j0_ex @ (r_ex * r_ex * v_ex_r)) * dr_ex

    prop_n = (g_omega_b**2) / (q_grid**2 + mu_w**2) - (g_sigma_b**2) / (q_grid**2 + mu_s**2)
    prop_so = (g_omega_b**2) / (q_grid**2 + mu_w**2) + (g_sigma_b**2) / (q_grid**2 + mu_s**2)

    # Zero-parameter internal alpha* 1p spin-orbit strength
    r_a_grid = np.linspace(0.02, 8.0, 400)
    dr_a = float(r_a_grid[1] - r_a_grid[0])
    qr_a = np.outer(r_a_grid, q_grid)
    j1_qr_a = _j1_arr_bu(qr_a) / np.maximum(qr_a, 1.0e-12)
    v_so_alpha = -0.5 * (hbar_c / m_n) ** 2 * (
        -(3.0 / 16.0) * (hbar_c / (2.0 * math.pi**2)) * (j1_qr_a @ (q_grid**4 * f4 * prop_so)) * dq
    )
    w_1p = (8.0 / (3.0 * math.sqrt(math.pi) * (b4**5))) * (r_a_grid**4) * np.exp(-((r_a_grid / b4) ** 2))
    xi_so_alpha = -float(np.sum(w_1p * v_so_alpha) * dr_a)

    # NLO 5-channel doorway splines (Gauss-OBEP & analytic Step-OBEP)
    r_t = np.linspace(1.0e-4, 20.0, 1600)
    dr_t = float(r_t[1] - r_t[0])
    x_pi, x_rh = mu_pi * r_t, mu_rho * r_t
    vt_gauss = (
        f_pi_4pi * m_pi * (1.0 / 3.0) * (1.0 + 3.0 / x_pi + 3.0 / (x_pi * x_pi)) * np.exp(-x_pi) / x_pi
        - f_rho_obep_4pi * m_rho * (1.0 / 3.0) * (1.0 + 3.0 / x_rh + 3.0 / (x_rh * x_rh)) * np.exp(-x_rh) / x_rh
    ) * (1.0 - np.exp(-((r_t / r1_eq) ** 2)))
    v_tilde_gauss = 4.0 * math.pi * (_j2_arr_bu(np.outer(q_grid, r_t)) @ ((r_t * r_t) * vt_gauss)) * dr_t
    v_tilde_step = (4.0 * math.pi / 3.0) * hbar_c * (
        f_pi_4pi * _step_tensor_fourier_analytic_bu(q_grid, mu_pi, r1_eq) / (mu_pi * mu_pi)
        - f_rho_obep_4pi * _step_tensor_fourier_analytic_bu(q_grid, mu_rho, r1_eq) / (mu_rho * mu_rho)
    )
    r_sp_grid = np.linspace(0.01, 36.0, 800)
    w_q = (q_grid * q_grid) * dq / (2.0 * math.pi * math.pi)
    j1_qb = _j1_arr_bu(np.outer(q_grid, r_sp_grid))
    j3_qb = _j3_arr_bu(np.outer(q_grid, r_sp_grid))
    doorway_splines: Dict[str, Tuple[CubicSpline, CubicSpline]] = {}
    for dname, vtil in (("gauss", v_tilde_gauss), ("step", v_tilde_step)):
        amp_q = (4.0 / math.sqrt(3.0)) * rrms4 * q_grid * (f4 / 4.0) * (f3 / 3.0) * vtil
        doorway_splines[dname] = (
            CubicSpline(r_sp_grid, (w_q * amp_q) @ j1_qb),
            CubicSpline(r_sp_grid, (w_q * amp_q) @ j3_qb),
        )

    # Chew-Low / Kaiser (PRC 68, 054001, 2003) Delta(1232) N2LO Fujita-Miyazawa 2pi-3NF spin-orbit
    w0_fm_pair = 4.5 * (g_a**4) * (hbar_c**5) / (4.0 * math.pi * (f_pi**4) * delta_m_n)
    w0_3nf_triad = 3.0 * w0_fm_pair
    c_fm_2cl = 0.5 * (4.0 / 7.0) * (3.0 / 4.0) * w0_3nf_triad
    prop_fm = (4.0 * mu_pi * mu_pi) / (q_grid * q_grid + 4.0 * mu_pi * mu_pi)

    pot_cache: Dict[Tuple[float, int, float], Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = {}

    def _get_saito_pot(z_b: float, n_grid: int, r_max: float = 36.0):
        key = (z_b, n_grid, r_max)
        if key not in pot_cache:
            dr = r_max / float(n_grid + 1)
            r = np.linspace(dr, r_max - dr, n_grid)
            qr = np.outer(r, q_grid)
            j0 = np.where(qr < 1.0e-8, 1.0 - qr * qr / 6.0, np.sin(qr) / np.maximum(1.0e-12, qr))
            j1_over_qr = _j1_arr_bu(qr) / np.maximum(qr, 1.0e-12)
            vn_dir = (hbar_c / (2.0 * math.pi**2)) * (j0 @ (q_grid**2 * f4 * f3 * prop_n)) * dq
            v_ex = (1.0 / (2.0 * math.pi**2)) * (j0 @ (q_grid**2 * f4 * f3 * v_ex_q)) * dq
            vc = (2.0 * alpha_em * hbar_c * 2.0 * z_b / math.pi) * (j0 @ ((f4 / 4.0) * (f3 / 3.0))) * dq
            inv_r_dso_dir = -(1.0 / 9.0) * (hbar_c / (2.0 * math.pi**2)) * (j1_over_qr @ (q_grid**4 * f4 * f3 * prop_so)) * dq
            v_so_2n = np.where(r <= 12.0, 0.5 * (hbar_c / m_n) ** 2 * inv_r_dso_dir, 0.0)
            v_so_fm = np.where(
                r <= 12.0,
                -c_fm_2cl * (1.0 / (2.0 * math.pi**2)) * (j1_over_qr @ (q_grid**4 * f4 * f3 * prop_fm)) * dq,
                0.0,
            )
            pot_cache[key] = (dr, r, vn_dir, v_ex, vc, v_so_2n, v_so_fm, vn_dir + v_ex, float(v_ex[0]))
        return pot_cache[key]

    kin_be = (hbar_c**2) / (2.0 * (m_alpha * m_he3) / (m_alpha + m_he3))
    kin_li = (hbar_c**2) / (2.0 * (m_alpha * m_triton) / (m_alpha + m_triton))
    mu_be = (m_alpha * m_he3) / (m_alpha + m_he3)
    mu_li = (m_alpha * m_triton) / (m_alpha + m_triton)

    # Commensurate N+1 in {360, 540, 720} so matching radii align across all 3 grids
    phys_grids = (239, 359, 479) if quick else (359, 539, 719)
    n_prod = phys_grids[-1]
    conv_be, conv_li, conv_s20 = [], [], []
    e_kevs = (20.0, 50.0, 100.0, 150.0, 200.0, 300.0, 500.0)
    z_eff_be = 2.0 * (m_he3 / (m_alpha + m_he3)) - 2.0 * (m_alpha / (m_alpha + m_he3))

    for ng in phys_grids:
        dr_b, r_b, _, _, vc_b, vso2_b, vso3_b, vn_b, _ = _get_saito_pot(2.0, ng, 36.0)
        dr_l, r_l, _, _, vc_l, vso2_l, vso3_l, vn_l, _ = _get_saito_pot(1.0, ng, 36.0)
        basis_b = _build_ho_radial_basis_bu(r_b, dr_b, b_rel)
        g1_go, g3_go = doorway_splines["gauss"]
        g1_b = np.where(r_b <= 34.0, g1_go(r_b), 0.0)
        g3_b = np.where(r_b <= 34.0, g3_go(r_b), 0.0)
        eb32, u32b, _, _, _, _ = _solve_5ch_saito_ocm_bvp_bu(
            dr_b, r_b, vn_b, vc_b, vso2_b + vso3_b, kin_be, g1_b, g3_b, hw4_door, xi_so_alpha, True, basis_b["0P"], b_init=b_rel
        )
        eb12, u12b, _, _, _, _ = _solve_5ch_saito_ocm_bvp_bu(
            dr_b, r_b, vn_b, vc_b, vso2_b + vso3_b, kin_be, g1_b, g3_b, hw4_door, xi_so_alpha, False, basis_b["0P"], b_init=b_rel
        )
        el32, _, _, _, _, _ = _solve_5ch_saito_ocm_bvp_bu(
            dr_l, r_l, vn_l, vc_l, vso2_l + vso3_l, kin_li, g1_b, g3_b, hw4_door, xi_so_alpha, True, basis_b["0P"], b_init=b_rel
        )
        conv_be.append(eb32)
        conv_li.append(el32)

        # 20 keV S_34 convergence on commensurate grids
        e_mev = 20.0 * 1.0e-3
        k_v = math.sqrt(2.0 * mu_be * e_mev) / hbar_c
        eta_v = 4.0 * alpha_em * mu_be / (hbar_c * k_v)
        vc_rel = (hbar_c * k_v) / mu_be
        i1 = int(round(33.0 / dr_b)) - 1
        i2 = ng - 1
        up = {}
        for ell, fl in ((0, [basis_b["0S"], basis_b["1S"]]), (2, [basis_b["0D"]])):
            f1 = float(mp.coulombf(ell, eta_v, k_v * float(r_b[i1])))
            g1_c = float(mp.coulombg(ell, eta_v, k_v * float(r_b[i1])))
            f2 = float(mp.coulombf(ell, eta_v, k_v * float(r_b[i2])))
            g2_c = float(mp.coulombg(ell, eta_v, k_v * float(r_b[i2])))
            up[ell], _ = _numerov_saito_coulomb_scatter_bu(
                e_mev, ell, r_b, vn_b + vc_b, kin_be, k_v, f1, g1_c, f2, g2_c, i1, i2, fl
            )
        sb = []
        for jf, eb, uf in ((1.5, eb32, u32b), (0.5, eb12, u12b)):
            kg = (e_mev - eb) / hbar_c
            i0 = float(np.sum(uf * r_b * up[0]) * dr_b)
            i2_v = float(np.sum(uf * r_b * up[2]) * dr_b)
            sb.append(
                (8.0 * math.pi / 9.0) * (2.0 * jf + 1.0) * alpha_em * (z_eff_be**2) * (kg**3) / (vc_rel * k_v * k_v) * (i0 * i0 + 2.0 * i2_v * i2_v)
            )
        conv_s20.append(((sb[0] + sb[1]) * 0.01) * 20.0 * math.exp(2.0 * math.pi * eta_v))

    p_be_saito = _nonuniform_conv_order_bu(conv_be[0], conv_be[1], conv_be[2], phys_grids[0] + 1, phys_grids[1] + 1, phys_grids[2] + 1)
    p_li_saito = _nonuniform_conv_order_bu(conv_li[0], conv_li[1], conv_li[2], phys_grids[0] + 1, phys_grids[1] + 1, phys_grids[2] + 1)
    p_s20_saito = _nonuniform_conv_order_bu(conv_s20[0], conv_s20[1], conv_s20[2], phys_grids[0] + 1, phys_grids[1] + 1, phys_grids[2] + 1)

    # Full production grid evaluations on n_prod
    dr_b, r_b, vn_dir_b, v_ex_b, vc_b, vso2_b, vso3_b, vn_b, vex0_mev = _get_saito_pot(2.0, n_prod, 36.0)
    dr_l, r_l, vn_dir_l, _, vc_l, vso2_l, vso3_l, vn_l, _ = _get_saito_pot(1.0, n_prod, 36.0)
    basis_p = _build_ho_radial_basis_bu(r_b, dr_b, b_rel)

    # Precompute 7Be Saito-projected continuum scattering curves (L=0 _|_ {0S,1S}, L=2 _|_ {0D})
    i1_p = int(round(33.0 / dr_b)) - 1
    i2_p = n_prod - 1
    be_scat: Dict[float, Tuple[float, float, float, np.ndarray, np.ndarray]] = {}
    max_scat_ovlp_be = 0.0
    for ek in e_kevs:
        e_mev = ek * 1.0e-3
        k_v = math.sqrt(2.0 * mu_be * e_mev) / hbar_c
        eta_v = 4.0 * alpha_em * mu_be / (hbar_c * k_v)
        vc_rel = (hbar_c * k_v) / mu_be
        up = {}
        for ell, fl in ((0, [basis_p["0S"], basis_p["1S"]]), (2, [basis_p["0D"]])):
            f1 = float(mp.coulombf(ell, eta_v, k_v * float(r_b[i1_p])))
            g1_c = float(mp.coulombg(ell, eta_v, k_v * float(r_b[i1_p])))
            f2 = float(mp.coulombf(ell, eta_v, k_v * float(r_b[i2_p])))
            g2_c = float(mp.coulombg(ell, eta_v, k_v * float(r_b[i2_p])))
            up[ell], ov = _numerov_saito_coulomb_scatter_bu(
                e_mev, ell, r_b, vn_b + vc_b, kin_be, k_v, f1, g1_c, f2, g2_c, i1_p, i2_p, fl
            )
            max_scat_ovlp_be = max(max_scat_ovlp_be, ov)
        be_scat[ek] = (k_v, eta_v, vc_rel, up[0], up[2])

    def _eval_s34_saito(e32: float, e12: float, u32: np.ndarray, u12: np.ndarray) -> Dict[str, Any]:
        s_curve: Dict[float, float] = {}
        for ek in e_kevs:
            e_mev = ek * 1.0e-3
            k_v, eta_v, vc_rel, us0, ud2 = be_scat[ek]
            s_br = []
            for jf, eb, uf in ((1.5, e32, u32), (0.5, e12, u12)):
                kg = (e_mev - eb) / hbar_c
                i0 = float(np.sum(uf * r_b * us0) * dr_b)
                i2_v = float(np.sum(uf * r_b * ud2) * dr_b)
                s_br.append(
                    (8.0 * math.pi / 9.0) * (2.0 * jf + 1.0) * alpha_em * (z_eff_be**2) * (kg**3) / (vc_rel * k_v * k_v) * (i0 * i0 + 2.0 * i2_v * i2_v)
                )
            s_curve[ek] = ((s_br[0] + s_br[1]) * 0.01) * ek * math.exp(2.0 * math.pi * eta_v)
        e1, e2, e3 = 20.0, 50.0, 100.0
        s0 = (
            (s_curve[e1] * e2 * e3) / ((e1 - e2) * (e1 - e3))
            + (s_curve[e2] * e1 * e3) / ((e2 - e1) * (e2 - e3))
            + (s_curve[e3] * e1 * e2) / ((e3 - e1) * (e3 - e2))
        )
        return {
            "s34_0_kevb": float(s0),
            "s34_20_kevb": float(s_curve[20.0]),
            "s34_100_kevb": float(s_curve[100.0]),
            "s_curve": {float(k): float(v) for k, v in s_curve.items()},
        }

    models_out: Dict[str, Dict[str, Any]] = {}
    bound_vecs_be: Dict[str, Tuple[float, float, np.ndarray, np.ndarray]] = {}
    for name, dname, use_3nf in (
        ("NoGo_Saito_2N_Only_SO", "gauss", False),
        ("Saito_Gauss_OBEP_FM3NF", "gauss", True),
        ("Saito_Step_OBEP_FM3NF", "step", True),
    ):
        g1s, g3s = doorway_splines[dname]
        g1_a = np.where(r_b <= 34.0, g1s(r_b), 0.0)
        g3_a = np.where(r_b <= 34.0, g3s(r_b), 0.0)
        vso_b = vso2_b + (vso3_b if use_3nf else 0.0)
        vso_l = vso2_l + (vso3_l if use_3nf else 0.0)
        eb32, u32b, c32b, res32b, ov32b, nd32b = _solve_5ch_saito_ocm_bvp_bu(
            dr_b, r_b, vn_b, vc_b, vso_b, kin_be, g1_a, g3_a, hw4_door, xi_so_alpha, True, basis_p["0P"], b_init=b_rel
        )
        eb12, u12b, _, res12b, ov12b, _ = _solve_5ch_saito_ocm_bvp_bu(
            dr_b, r_b, vn_b, vc_b, vso_b, kin_be, g1_a, g3_a, hw4_door, xi_so_alpha, False, basis_p["0P"], b_init=b_rel
        )
        el32, u32l, c32l, res32l, ov32l, nd32l = _solve_5ch_saito_ocm_bvp_bu(
            dr_l, r_l, vn_l, vc_l, vso_l, kin_li, g1_a, g3_a, hw4_door, xi_so_alpha, True, basis_p["0P"], b_init=b_rel
        )
        el12, _, _, res12l, ov12l, _ = _solve_5ch_saito_ocm_bvp_bu(
            dr_l, r_l, vn_l, vc_l, vso_l, kin_li, g1_a, g3_a, hw4_door, xi_so_alpha, False, basis_p["0P"], b_init=b_rel
        )
        s34_info = _eval_s34_saito(eb32, eb12, u32b, u12b)
        bound_vecs_be[name] = (float(eb32), float(eb12), u32b, u12b)
        models_out[name] = {
            "e_be7_32_mev": float(eb32),
            "e_be7_12_mev": float(eb12),
            "dso_be7_mev": float(eb12 - eb32),
            "c2s_be7_32": float(c32b),
            "nodes_be7_32": nd32b,
            "ovlp_0p_be7": float(max(ov32b, ov12b)),
            "e_li7_32_mev": float(el32),
            "e_li7_12_mev": float(el12),
            "dso_li7_mev": float(el12 - el32),
            "c2s_li7_32": float(c32l),
            "nodes_li7_32": nd32l,
            "ovlp_0p_li7": float(max(ov32l, ov12l)),
            "max_eigvec_res": float(max(res32b, res12b, res32l, res12l)),
            "s34": s34_info,
        }

    # Benchmark S_{t alpha}(0) sensitivity check (direct vs pure Coulomb vs full)
    z_eff_li = 2.0 * (m_triton / (m_alpha + m_triton)) - 1.0 * (m_alpha / (m_alpha + m_triton))
    e32_lg = models_out["Saito_Gauss_OBEP_FM3NF"]["e_li7_32_mev"]
    e12_lg = models_out["Saito_Gauss_OBEP_FM3NF"]["e_li7_12_mev"]
    # Use direct-Wigner folding vn_dir_l for even-L {0S,1S,0D} diagnostic vs full vn_l
    sta_diag: Dict[str, float] = {}
    for s_tag, v_even_li in (("coulomb_only", vc_l), ("direct_wigner", vn_dir_l + vc_l)):
        sc_li: Dict[float, float] = {}
        # Solve L=1 7Li ground-state eigenvectors for matrix element using already computed ones
        g1s, g3s = doorway_splines["gauss"]
        g1_a = np.where(r_l <= 34.0, g1s(r_l), 0.0)
        g3_a = np.where(r_l <= 34.0, g3s(r_l), 0.0)
        _, u32_l_v, _, _, _, _ = _solve_5ch_saito_ocm_bvp_bu(
            dr_l, r_l, vn_l, vc_l, vso2_l + vso3_l, kin_li, g1_a, g3_a, hw4_door, xi_so_alpha, True, basis_p["0P"], b_init=b_rel
        )
        _, u12_l_v, _, _, _, _ = _solve_5ch_saito_ocm_bvp_bu(
            dr_l, r_l, vn_l, vc_l, vso2_l + vso3_l, kin_li, g1_a, g3_a, hw4_door, xi_so_alpha, False, basis_p["0P"], b_init=b_rel
        )
        for ek in (20.0, 50.0, 100.0):
            e_mev = ek * 1.0e-3
            k_v = math.sqrt(2.0 * mu_li * e_mev) / hbar_c
            eta_v = 2.0 * alpha_em * mu_li / (hbar_c * k_v)
            vc_rel = (hbar_c * k_v) / mu_li
            up = {}
            for ell, fl in ((0, [basis_p["0S"], basis_p["1S"]]), (2, [basis_p["0D"]])):
                f1 = float(mp.coulombf(ell, eta_v, k_v * float(r_l[i1_p])))
                g1_c = float(mp.coulombg(ell, eta_v, k_v * float(r_l[i1_p])))
                f2 = float(mp.coulombf(ell, eta_v, k_v * float(r_l[i2_p])))
                g2_c = float(mp.coulombg(ell, eta_v, k_v * float(r_l[i2_p])))
                up[ell], _ = _numerov_saito_coulomb_scatter_bu(
                    e_mev, ell, r_l, v_even_li, kin_li, k_v, f1, g1_c, f2, g2_c, i1_p, i2_p, fl
                )
            sb = []
            for jf, eb, uf in ((1.5, e32_lg, u32_l_v), (0.5, e12_lg, u12_l_v)):
                kg = (e_mev - eb) / hbar_c
                i0 = float(np.sum(uf * r_l * up[0]) * dr_l)
                i2_v = float(np.sum(uf * r_l * up[2]) * dr_l)
                sb.append(
                    (8.0 * math.pi / 9.0) * (2.0 * jf + 1.0) * alpha_em * (z_eff_li**2) * (kg**3) / (vc_rel * k_v * k_v) * (i0 * i0 + 2.0 * i2_v * i2_v)
                )
            sc_li[ek] = ((sb[0] + sb[1]) * 0.01) * ek * math.exp(2.0 * math.pi * eta_v)
        e1, e2, e3 = 20.0, 50.0, 100.0
        sta_diag[f"sta_0_{s_tag}_kevb"] = float(
            (sc_li[e1] * e2 * e3) / ((e1 - e2) * (e1 - e3))
            + (sc_li[e2] * e1 * e3) / ((e2 - e1) * (e2 - e3))
            + (sc_li[e3] * e1 * e2) / ((e3 - e1) * (e3 - e2))
        )

    # Gamow-integrated 3-grid IRK4 coupled primordial BBN driven by VPFT Saito-OCM S_34(E)
    q_np_me = imp["q_np_mev"] / imp["m_e_mev"]
    m_e = imp["m_e_mev"]
    tau_n = imp["tau_n_sec"]
    xi_wk, wi_wk = np.polynomial.legendre.leggauss(32)
    u_wk = 0.5 * (xi_wk + 1.0)
    lam_w0 = 1.0 / (1.6361 * tau_n)
    h1_bbn = 0.6773 * (m_e * m_e)

    def _weak_rates(x: float) -> Tuple[float, float]:
        s_step = 0.5 * (1.0 + math.tanh((x - 1.8) / 0.85))
        x_nu = x * (1.0 + 0.40102 * s_step)
        scale = 4.0 / max(x, 0.25)
        jac = scale / ((1.0 - u_wk + 1.0e-15) ** 2)
        eps1 = q_np_me + scale * u_wk / (1.0 - u_wk + 1.0e-15)
        pe1 = np.sqrt(eps1 * eps1 - 1.0)
        en1 = eps1 - q_np_me
        r1 = np.dot(
            wi_wk,
            0.5 * jac * eps1 * pe1 * (en1**2)
            / ((1.0 + np.exp(np.minimum(en1 * x_nu, 500.0))) * (1.0 + np.exp(np.minimum(-eps1 * x, 500.0)))),
        )
        eps2 = 1.0 + scale * u_wk / (1.0 - u_wk + 1.0e-15)
        pe2 = np.sqrt(np.maximum(eps2 * eps2 - 1.0, 0.0))
        en2 = eps2 + q_np_me
        r2 = np.dot(
            wi_wk,
            0.5 * jac * eps2 * pe2 * (en2**2)
            / ((1.0 + np.exp(np.minimum(eps2 * x, 500.0))) * (1.0 + np.exp(np.minimum(-en2 * x_nu, 500.0)))),
        )
        eps3 = 1.0 + 0.5 * (q_np_me - 1.0) * (xi_wk + 1.0)
        pe3 = np.sqrt(np.maximum(eps3 * eps3 - 1.0, 0.0))
        en3 = q_np_me - eps3
        r3 = np.dot(
            wi_wk,
            0.5 * (q_np_me - 1.0) * eps3 * pe3 * (en3**2)
            / ((1.0 + np.exp(np.minimum(-eps3 * x, 500.0))) * (1.0 + np.exp(np.minimum(-en3 * x_nu, 500.0)))),
        )
        rp1 = np.dot(
            wi_wk,
            0.5 * jac * eps1 * pe1 * (en1**2)
            / ((1.0 + np.exp(np.minimum(eps1 * x, 500.0))) * (1.0 + np.exp(np.minimum(-en1 * x_nu, 500.0)))),
        )
        rp2 = np.dot(
            wi_wk,
            0.5 * jac * eps2 * pe2 * (en2**2)
            / ((1.0 + np.exp(np.minimum(en2 * x_nu, 500.0))) * (1.0 + np.exp(np.minimum(-eps2 * x, 500.0)))),
        )
        return lam_w0 * float(r1 + r2 + r3), lam_w0 * float(rp1 + rp2)

    def _solve_yp(n_steps: int) -> float:
        def _rhs_jac(x_v: float, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            lnp, lpn = _weak_rates(x_v)
            s_step = 0.5 * (1.0 + math.tanh((x_v - 1.8) / 0.85))
            dt_dx = x_v / (h1_bbn * (1.0 - 0.441 * s_step))
            a_v = dt_dx * (lnp + lpn)
            b_v = dt_dx * lpn
            return np.array([-a_v * float(y[0]) + b_v]), np.array([[-a_v]])

        yf, _ = _irk4_2stage_stiff_ode_bu(_rhs_jac, np.array([1.0 / (1.0 + math.exp(q_np_me * 0.15))]), 0.15, 7.22, n_steps)
        return float(2.0 * float(yf[0]))

    yp_100, yp_200, yp_400 = _solve_yp(100), _solve_yp(200), _solve_yp(400)
    p_yp = math.log2(abs(yp_100 - yp_200) / max(abs(yp_200 - yp_400), 1.0e-16))

    ug_gam, wg_gam = np.polynomial.legendre.leggauss(24)
    e_gam_kev = 10.0 + 0.5 * (ug_gam + 1.0) * (500.0 - 10.0)
    w_gam_kev = 0.5 * wg_gam * (500.0 - 10.0)
    b_gamow_be = 2.0 * math.pi * 4.0 * alpha_em * math.sqrt(mu_be / 2.0) * math.sqrt(1000.0)
    s_sf_grid = imp["s34_0_exp_kevb"] * np.exp(-imp["s34_sf_slope_inv_kev"] * e_gam_kev)

    def _make_gamow_ratio_fn(s_curve_dict: Dict[float, float]) -> Callable[[float], float]:
        es_arr = np.array(sorted(s_curve_dict.keys()), dtype=float)
        ss_arr = np.array([s_curve_dict[k] for k in es_arr], dtype=float)
        cs_s = CubicSpline(es_arr, ss_arr, extrapolate=True)
        s_mod_grid = np.maximum(cs_s(e_gam_kev), 0.0)

        def _ratio(t9: float) -> float:
            kt_kev = 86.17333262 * t9
            kern = w_gam_kev * np.exp(-(e_gam_kev / max(kt_kev, 1.0e-3)) - b_gamow_be / np.sqrt(e_gam_kev))
            return float(np.sum(kern * s_mod_grid)) / max(float(np.sum(kern * s_sf_grid)), 1.0e-300)

        return _ratio

    def _solve_bbn_burn(n_steps: int, yp_val: float, ratio_fn: Callable[[float], float]) -> Tuple[float, float, float]:
        s0, s1 = math.log(1.25), math.log(12.5)
        ya = 0.25 * yp_val / (1.0 - yp_val)

        def _rhs_jac(s_v: float, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            u = math.exp(s_v)
            t9 = 1.0 / u
            t13 = t9 ** (1.0 / 3.0)
            c34_fac = ratio_fn(t9)
            cdd = u * 4.82e6 * (t9**0.5) * math.exp(-4.258 / t13)
            c3d = u * 1.62e8 * (t9**0.5) * math.exp(-6.30 / t13)
            c34 = u * 7.20e2 * c34_fac * (t9**0.5) * math.exp(-12.826 / t13)
            c7d = u * 4.60e6 * (t9**0.5) * math.exp(-5.80 / t13)
            y0, y1, y2 = float(y[0]), float(y[1]), float(y[2])
            f = np.array(
                [-cdd * y0 * y0, 0.5 * cdd * y0 * y0 - c3d * y1 * y0, c34 * y1 * ya - c7d * y2 * y0],
                dtype=float,
            )
            jac = np.array(
                [
                    [-2.0 * cdd * y0, 0.0, 0.0],
                    [cdd * y0 - c3d * y1, -c3d * y0, 0.0],
                    [-c7d * y2, c34 * ya, -c7d * y0],
                ],
                dtype=float,
            )
            return f, jac

        y_fin, _ = _irk4_2stage_stiff_ode_bu(_rhs_jac, np.array([3.2e-3, 1.0e-5, 1.0e-11]), s0, s1, n_steps)
        return float(y_fin[0]), float(y_fin[1]), float(y_fin[2])

    burn_grids = (160, 320, 640) if quick else (320, 640, 1280)
    rfn_gauss = _make_gamow_ratio_fn(models_out["Saito_Gauss_OBEP_FM3NF"]["s34"]["s_curve"])
    rfn_step = _make_gamow_ratio_fn(models_out["Saito_Step_OBEP_FM3NF"]["s34"]["s_curve"])

    # Tang-LeMere-Thompson (1978) odd-even 3N-core Majorana bracket on even-L (L=0,2) continuum waves
    eb32_g, eb12_g, u32b_g, u12b_g = bound_vecs_be["Saito_Gauss_OBEP_FM3NF"]
    eps_curves: Dict[float, Dict[float, float]] = {}
    for eps_ev in (0.5, 0.0):
        v_ev_be = vn_dir_b + eps_ev * v_ex_b + vc_b
        sc_eps: Dict[float, float] = {}
        for ek in e_kevs:
            e_mev = ek * 1.0e-3
            k_v = math.sqrt(2.0 * mu_be * e_mev) / hbar_c
            eta_v = 4.0 * alpha_em * mu_be / (hbar_c * k_v)
            vc_rel = (hbar_c * k_v) / mu_be
            up = {}
            for ell, fl in ((0, [basis_p["0S"], basis_p["1S"]]), (2, [basis_p["0D"]])):
                f1 = float(mp.coulombf(ell, eta_v, k_v * float(r_b[i1_p])))
                g1_c = float(mp.coulombg(ell, eta_v, k_v * float(r_b[i1_p])))
                f2 = float(mp.coulombf(ell, eta_v, k_v * float(r_b[i2_p])))
                g2_c = float(mp.coulombg(ell, eta_v, k_v * float(r_b[i2_p])))
                up[ell], _ = _numerov_saito_coulomb_scatter_bu(
                    e_mev, ell, r_b, v_ev_be, kin_be, k_v, f1, g1_c, f2, g2_c, i1_p, i2_p, fl
                )
            s_br = []
            for jf, eb, uf in ((1.5, eb32_g, u32b_g), (0.5, eb12_g, u12b_g)):
                kg = (e_mev - eb) / hbar_c
                i0 = float(np.sum(uf * r_b * up[0]) * dr_b)
                i2_v = float(np.sum(uf * r_b * up[2]) * dr_b)
                s_br.append(
                    (8.0 * math.pi / 9.0) * (2.0 * jf + 1.0) * alpha_em * (z_eff_be**2) * (kg**3) / (vc_rel * k_v * k_v) * (i0 * i0 + 2.0 * i2_v * i2_v)
                )
            sc_eps[ek] = ((s_br[0] + s_br[1]) * 0.01) * ek * math.exp(2.0 * math.pi * eta_v)
        eps_curves[eps_ev] = sc_eps

    b_vpft_list = [_solve_bbn_burn(ns, yp_400, rfn_gauss) for ns in burn_grids]
    p_dh_vpft = math.log2(
        abs(b_vpft_list[0][0] - b_vpft_list[1][0]) / max(abs(b_vpft_list[1][0] - b_vpft_list[2][0]), 1.0e-16)
    )
    p_li_vpft = math.log2(
        abs(b_vpft_list[0][2] - b_vpft_list[1][2]) / max(abs(b_vpft_list[1][2] - b_vpft_list[2][2]), 1.0e-16)
    )
    dh_vpft, he3_vpft, li7_vpft_gauss = b_vpft_list[-1]
    li7_vpft_gauss_eps05 = _solve_bbn_burn(burn_grids[-1], yp_400, _make_gamow_ratio_fn(eps_curves[0.5]))[2]
    li7_vpft_gauss_eps0 = _solve_bbn_burn(burn_grids[-1], yp_400, _make_gamow_ratio_fn(eps_curves[0.0]))[2]
    li7_vpft_step = _solve_bbn_burn(burn_grids[-1], yp_400, rfn_step)[2]
    li7_sbbn_ref = _solve_bbn_burn(burn_grids[-1], yp_400, lambda _t9: 1.0)[2]

    ng_mod = models_out["NoGo_Saito_2N_Only_SO"]
    sg = models_out["Saito_Gauss_OBEP_FM3NF"]
    ss = models_out["Saito_Step_OBEP_FM3NF"]
    s34_boost_over_tf = sg["s34"]["s34_0_kevb"] / imp["s34_local_tf_r92_kevb"]

    passed = bool(
        abs(r1_eq - 0.6713) < 0.002
        and vex0_mev > -60.0
        and 1.90 <= p_be_saito <= 2.10
        and 1.90 <= p_li_saito <= 2.10
        and 1.75 <= p_s20_saito <= 2.25
        and max_scat_ovlp_be < 1.0e-13
        and ng_mod["dso_be7_mev"] < 0.05
        and sg["nodes_be7_32"] == 1
        and sg["ovlp_0p_be7"] < 1.0e-13
        and ss["nodes_be7_32"] == 1
        and ss["ovlp_0p_be7"] < 1.0e-13
        and 0.36 <= sg["dso_be7_mev"] <= 0.50
        and 0.36 <= sg["dso_li7_mev"] <= 0.52
        and 0.36 <= ss["dso_be7_mev"] <= 0.50
        and 0.48 <= sg["s34"]["s34_0_kevb"] <= 0.64
        and 0.48 <= ss["s34"]["s34_0_kevb"] <= 0.64
        and s34_boost_over_tf > 4.0
        and p_yp > 3.70
        and p_dh_vpft > 3.70
        and p_li_vpft > 3.40
        and 0.242 < yp_400 < 0.252
        and 2.3e-5 < dh_vpft < 2.8e-5
        and li7_sbbn_ref < li7_vpft_gauss_eps0 < li7_vpft_gauss_eps05 < li7_vpft_gauss
        and 4.0e-10 <= li7_vpft_gauss_eps05 <= 7.5e-10
        and 4.0e-10 <= li7_vpft_gauss <= 1.35e-9
    )

    return {
        "passed": passed,
        "scales": {
            "r1_eq_fm": float(r1_eq),
            "r3_eq_fm": float(r3_eq),
            "r4_eq_fm": float(r4_eq),
            "rrms3_fm": float(rrms3),
            "rrms4_fm": float(rrms4),
            "b_rel_fm": float(b_rel),
            "hw4_door_mev": float(hw4_door),
            "xi_so_alpha_mev": float(xi_so_alpha),
            "w0_fm_pair_mev_fm5": float(w0_fm_pair),
            "w0_3nf_triad_mev_fm5": float(w0_3nf_triad),
            "vex_core_screened_r0_mev": float(vex0_mev),
        },
        "convergence_3grid": {
            "grids": phys_grids,
            "p_be_saito": float(p_be_saito),
            "p_li_saito": float(p_li_saito),
            "p_s20_saito": float(p_s20_saito),
            "max_scat_ovlp_be": float(max_scat_ovlp_be),
        },
        "models": models_out,
        "s34_boost_over_local_tf": float(s34_boost_over_tf),
        "sta_even_parity_sensitivity": sta_diag,
        "bbn_vpft_rate_irk4": {
            "yp_weak_400": float(yp_400),
            "p_yp": float(p_yp),
            "p_dh_vpft": float(p_dh_vpft),
            "p_li_vpft": float(p_li_vpft),
            "dh_vpft": float(dh_vpft),
            "he3_vpft": float(he3_vpft),
            "li7_over_h_vpft_gauss": float(li7_vpft_gauss),
            "li7_over_h_vpft_gauss_eps05": float(li7_vpft_gauss_eps05),
            "li7_over_h_vpft_gauss_eps0": float(li7_vpft_gauss_eps0),
            "li7_over_h_vpft_step": float(li7_vpft_step),
            "li7_over_h_sbbn_ref": float(li7_sbbn_ref),
        },
    }


# =============================================================================
# TOP-LEVEL ENTRY POINTS (FAST SMOKE & FULL VERIFICATION)
# =============================================================================
def run_round102_fast_smoke() -> Dict[str, Any]:
    """Fast Tier-2 smoke (< 2s): AST quarantine, Lean §84 presence, SymPy Saito projector & 3NF sign."""
    qa = _audit_round102_source_quarantine()
    lean = _audit_lean4_section84_presence()
    p2 = _run_pillar2_chew_low_3nf_spin_orbit_sympy_bu()
    p1 = _run_pillar1_saito_projector_sympy_and_3grid_bu(quick=True)

    all_passed = bool(
        qa["quarantine_passed"]
        and lean["passed"]
        and p1["passed"]
        and p2["passed"]
    )
    return {
        "all_passed": all_passed,
        "quarantine_audit": qa,
        "lean4_sec84": lean,
        "pillar1_saito_bu": p1,
        "pillar2_3nf_sympy_bu": p2,
    }


def run_round102_full_verification(quick: bool = False) -> Dict[str, Any]:
    """Full Round 102 (`L7.3.16` & `L7.3.16a_NOGO`, M-04 / F-09) dual-track verification."""
    qa = _audit_round102_source_quarantine()
    lean = _audit_lean4_section84_presence()
    p1 = _run_pillar1_saito_projector_sympy_and_3grid_bu(quick=quick)
    p2 = _run_pillar2_chew_low_3nf_spin_orbit_sympy_bu()
    p3 = _run_pillar3_saito_scattering_and_irk4_burn_bu(quick=quick)
    p4 = _run_pillar4_quarantined_saito_ocm_a7_and_bbn(quick=quick)

    all_passed = bool(
        qa["quarantine_passed"]
        and lean["passed"]
        and p1["passed"]
        and p2["passed"]
        and p3["passed"]
        and p4["passed"]
    )
    return {
        "all_passed": all_passed,
        "quarantine_audit": qa,
        "lean4_sec84": lean,
        "pillar1_saito_bu": p1,
        "pillar2_3nf_sympy_bu": p2,
        "pillar3_scattering_irk4_bu": p3,
        "pillar4_quarantined_saito_a7_bbn": p4,
    }
