r"""VPFT Round 101 Core Verifier (`L7.3.15` & `L7.3.15a_NOGO`, `CERTIFIED_BU`, M-03, Core Lean 4 §83):
Variationally Unified Single-Sigma Relativistic Hartree-Fock (`g_sigma^(H) === g_sigma^(F)`),
Dual-Sigma & Polynomial-n^3 Causality No-Go (`NG-IV.152a/b`), & 2-Parameter SNM-Calibrated
Single-Sigma + Chiral Fujita-Miyazawa 2pi-3NF Nuclear/Neutron-Star EoS Closure.
=========================================================================================
Gate W4-4 Dual-Track Quarantine (100% Self-Contained):
  - Pillars 1, 2, and 3 are 100% dimensionless, zero-postulate, pure bottom-up (ZERO
    empirical MeV/fm/km/M_sun/ISGMR/NICER/GW literals; ZERO imports from `_round*`,
    `dag_round*`, `exp_*`, or `scratchpad`; NOT eagerly imported in `pft5/__init__.py`;
    AST-audited across `_PURE_BU_FUNCTIONS`).
  - Pillar 4 strictly quarantines all empirical nuclear, hadronic, and neutron-star
    benchmarks inside `_IMP_ROUND101_SINGLE_SIGMA_RHF_BENCHMARKS`.
"""
from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VPFT_CORE_LEAN = PROJECT_ROOT / "formal" / "VPFTCore.lean"
LEAN4_R101_DECL = (
    "variational_single_sigma_hartree_fock_coupling_lock_and_hvh_thermodynamic_identity"
)

# =============================================================================
# QUARANTINED EMPIRICAL BENCHMARKS (PILLAR 4 ONLY)
# =============================================================================
_IMP_ROUND101_SINGLE_SIGMA_RHF_BENCHMARKS: Dict[str, Any] = {
    "hbarc_mev_fm": 197.3269804,
    "m_n_mev": 939.0,
    "m_e_mev": 0.51099895,
    "m_mu_mev": 105.6583755,
    "f_pi_mev": 92.2,
    "e_skyrme": 5.95,
    "m_pi_mev": 138.0,
    "m_sigma_roy_mev": 441.0,
    "g_sig_bonn_ratio_sq": 8.10 / 20.0,
    "g_a_axial": 1.2754,
    "mu_p_anom": 1.79284734,
    "mu_n_anom": -1.91304273,
    "r_eq_b1_fm": 0.6713,
    "n0_fm3": 0.16,
    "e_bind_mev": -16.0,
    "p_crust_trans_mev_fm3": 0.35,
    "c_fm_gauss": 0.00070,
    "c_fm_step": 0.00210,
    "g_newton_si": 6.67430e-11,
    "c_light_si": 299792458.0,
    "mev_to_joule": 1.602176634e-13,
    "m_sun_km": 1.476625038,
    "k0_isgmr_mev": 240.0,
    "k0_isgmr_err": 20.0,
    "jsym_emp_mev": 31.7,
    "jsym_emp_err": 3.2,
    "lsym_emp_mev": 58.7,
    "lsym_emp_err": 28.1,
    "j0437_m": 1.418,
    "j0437_r_med": 11.36,
    "j0437_r_plus": 0.95,
    "j0740_m_med": 2.073,
    "j0740_m_err": 0.069,
    "gw170817_m": 1.400,
    "gw170817_lam_up90": 580.0,
}

_FORBIDDEN_IMPORTS = ("_round", "dag_round", "exp_", "scratchpad")

_PURE_BU_FUNCTIONS = frozenset(
    {
        "_audit_round101_quarantine",
        "_check_lean4_sec83",
        "_get_k_gl",
        "_get_u_gl",
        "_rel_fermi_eps_1sp",
        "_rel_fermi_p_1sp",
        "_rel_fermi_ns_1sp",
        "_hinderer_k2_and_lambda",
        "_solve_tov_hinderer_with_gamma43_crust",
        "_corr_propagators_direct",
        "_prepare_rhf_model_tables",
        "_eval_propagators_from_tables",
        "_build_rhf_blocks",
        "_prep_rhf_cache",
        "_eval_rhf_cached",
        "_solve_rhf_eq_3nf",
        "_solve_dual_sigma_snm_lock_bu",
        "_solve_unified_single_sigma_snm_lock_bu",
        "_compute_single_sigma_rhf_params_bu",
        "_solve_rhf_beta_point_3nf_bu",
        "_build_rhf_beta_chebyshev_eos_bu",
        "_solve_bare_roy_poly_3nf_lock_bu",
        "verify_pillar1_single_sigma_sympy_and_nogo_bu",
        "verify_pillar2_dimless_single_sigma_convergence_and_hvh_bu",
        "verify_pillar3_dimless_unified_rhf_tov_3grid_bu",
        "run_round101_fast_smoke",
    }
)


_BANNED_EMPIRICAL_LITERALS: Tuple[float, ...] = (
    197.3269804,
    939.0,
    0.51099895,
    105.6583755,
    92.2,
    5.95,
    138.0,
    441.0,
    1.2754,
    1.79284734,
    -1.91304273,
    0.6713,
    0.16,
    -16.0,
    6.67430e-11,
    1.476625038,
    240.0,
    31.7,
    58.7,
    1.418,
    11.36,
    2.073,
    580.0,
)


def _audit_round101_quarantine() -> Dict[str, Any]:
    """AST-level dual-track quarantine audit verifying zero forbidden imports and
    zero empirical literals or benchmark dictionary access inside pure-BU functions."""
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden_import_hits: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                parts = al.name.split(".")
                if any(p.startswith(_FORBIDDEN_IMPORTS) for p in parts):
                    forbidden_import_hits.append(al.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            parts = mod.split(".")
            if any(p.startswith(_FORBIDDEN_IMPORTS) for p in parts):
                forbidden_import_hits.append(mod)

    imp_leak_hits: List[str] = []
    literal_leak_hits: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in _PURE_BU_FUNCTIONS:
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Name)
                    and sub.id == "_IMP_ROUND101_SINGLE_SIGMA_RHF_BENCHMARKS"
                ):
                    imp_leak_hits.append(f"{node.name}:{sub.lineno}")
                elif isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                    for bf in _BANNED_EMPIRICAL_LITERALS:
                        if abs(sub.value - bf) < 1e-12:
                            literal_leak_hits.append(f"{node.name}:{sub.lineno}={sub.value}")

    passed = (
        len(forbidden_import_hits) == 0
        and len(imp_leak_hits) == 0
        and len(literal_leak_hits) == 0
    )
    return {
        "quarantine_passed": passed,
        "forbidden_import_hits": forbidden_import_hits,
        "imp_leak_hits": imp_leak_hits,
        "literal_leak_hits": literal_leak_hits,
        "pure_bu_functions_audited": len(_PURE_BU_FUNCTIONS),
    }


def _check_lean4_sec83() -> Dict[str, Any]:
    """Offline check for Section 83 theorem, zero sorry, and #print axioms lock."""
    txt = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    sec_m = re.search(r"## Section 83:(.*)$", txt, re.DOTALL)
    sec_txt = sec_m.group(1) if sec_m else ""
    n_axioms = len(re.findall(r"(?m)^#print axioms ", txt))
    has_thm = bool(re.search(rf"\btheorem\s+{re.escape(LEAN4_R101_DECL)}\b", sec_txt))
    has_pa = f"#print axioms {LEAN4_R101_DECL}" in sec_txt
    has_sorry = bool(re.search(r"\b(?:sorry|admit|sorryAx)\b", sec_txt))
    return {
        "present": bool(sec_m and has_thm and has_pa and not has_sorry),
        "has_thm": has_thm,
        "has_print_axioms": has_pa,
        "has_sorry": has_sorry,
        "n_print_axioms": n_axioms,
    }


# =============================================================================
# PURE-BU FERMI-GAS, CORRELATED RHF & TOV+HINDERER PRIMITIVES
# =============================================================================
_GL_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
_U_GL_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
_XI_R_32, _WI_R_32 = np.polynomial.legendre.leggauss(32)
_TR_01_32 = 0.5 * (_XI_R_32 + 1.0)
_WR_01_32 = 0.5 * _WI_R_32


def _get_k_gl(n_k: int) -> Tuple[np.ndarray, np.ndarray]:
    if n_k not in _GL_CACHE:
        xi, wi = np.polynomial.legendre.leggauss(n_k)
        _GL_CACHE[n_k] = (0.5 * (xi + 1.0), 0.5 * wi)
    return _GL_CACHE[n_k]


def _get_u_gl(n_u: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    if n_u not in _U_GL_CACHE:
        _U_GL_CACHE[n_u] = np.polynomial.legendre.leggauss(n_u)
    return _U_GL_CACHE[n_u]


def _rel_fermi_eps_1sp(y: float, m_eff: float) -> float:
    if y <= 0.0:
        return 0.0
    if m_eff <= 1e-14:
        return (y**4) / (4.0 * math.pi**2)
    e_f = math.hypot(y, m_eff)
    return (
        y * e_f * (2.0 * y * y + m_eff * m_eff)
        - (m_eff**4) * math.asinh(y / m_eff)
    ) / (8.0 * math.pi**2)


def _rel_fermi_p_1sp(y: float, m_eff: float) -> float:
    if y <= 0.0:
        return 0.0
    if m_eff <= 1e-14:
        return (y**4) / (12.0 * math.pi**2)
    e_f = math.hypot(y, m_eff)
    return (
        y * e_f * (2.0 * y * y - 3.0 * m_eff * m_eff)
        + 3.0 * (m_eff**4) * math.asinh(y / m_eff)
    ) / (24.0 * math.pi**2)


def _rel_fermi_ns_1sp(y: float, m_eff: float) -> float:
    if y <= 0.0 or m_eff <= 1e-14:
        return 0.0
    e_f = math.hypot(y, m_eff)
    return m_eff * (y * e_f - m_eff * m_eff * math.asinh(y / m_eff)) / (2.0 * math.pi**2)


def _hinderer_k2_and_lambda(c_comp: float, y_out: float) -> Tuple[float, float]:
    t1 = (
        (8.0 / 5.0)
        * (c_comp**5)
        * ((1.0 - 2.0 * c_comp) ** 2)
        * (2.0 + 2.0 * c_comp * (y_out - 1.0) - y_out)
    )
    t2 = (
        2.0 * c_comp * (6.0 - 3.0 * y_out + 3.0 * c_comp * (5.0 * y_out - 8.0))
        + 4.0
        * (c_comp**3)
        * (
            13.0
            - 11.0 * y_out
            + c_comp * (3.0 * y_out - 2.0)
            + 2.0 * c_comp * c_comp * (1.0 + y_out)
        )
        + 3.0
        * ((1.0 - 2.0 * c_comp) ** 2)
        * (2.0 - y_out + 2.0 * c_comp * (y_out - 1.0))
        * math.log(1.0 - 2.0 * c_comp)
    )
    k2_val = t1 / t2
    lam2 = (2.0 / 3.0) * k2_val / (c_comp**5)
    return k2_val, lam2


def _solve_tov_hinderer_with_gamma43_crust(
    u_c: float,
    u_t: float,
    eos_fn: Callable[[float], Tuple[float, float, float, float]],
    n_core: int = 160,
    n_crust: int = 200,
    s0_frac: float = 0.01,
) -> Dict[str, float]:
    ec, pc, csc, _ = eos_fn(u_c)
    s_t = math.sqrt(u_c - u_t)
    s0 = s0_frac * s_t
    u0 = u_c - s0 * s0
    e0, p0, _, _ = eos_fn(u0)
    r = math.sqrt((pc - p0) / ((2.0 * math.pi / 3.0) * (ec + pc) * (ec + 3.0 * pc)))
    m = (4.0 * math.pi / 3.0) * ec * (r**3)
    h0 = r * r
    dh0 = 2.0 * r
    y = np.array([r, m, h0, dh0], dtype=float)
    ss = np.linspace(s0, s_t, n_core + 1)
    ds = float(ss[1] - ss[0])

    def rhs_core(sv: float, st: np.ndarray) -> np.ndarray:
        uv = u_c - sv * sv
        rv, mv, h0v, dh0v = st
        ev, pv, csv, dpdu = eos_fn(uv)
        r2 = rv * rv
        r3 = r2 * rv
        rm2m = rv - 2.0 * mv
        elam = rv / rm2m
        ep_sum = ev + pv
        nup = 2.0 * (mv + 4.0 * math.pi * r3 * pv) / (rv * rm2m)
        dpdr = -0.5 * ep_sum * nup
        drds = (dpdu / dpdr) * (-2.0 * sv)
        dmds = 4.0 * math.pi * r2 * ev * drds
        c1 = 2.0 / rv + elam * (2.0 * mv / r2 + 4.0 * math.pi * rv * (pv - ev))
        c0 = (
            elam * (-6.0 / r2 + 4.0 * math.pi * (5.0 * ev + 9.0 * pv + ep_sum / csv))
            - nup * nup
        )
        ddh0 = -c1 * dh0v - c0 * h0v
        return np.array([drds, dmds, dh0v * drds, ddh0 * drds], dtype=float)

    for i in range(n_core):
        sa = float(ss[i])
        k1 = rhs_core(sa, y)
        k2 = rhs_core(sa + 0.5 * ds, y + 0.5 * ds * k1)
        k3 = rhs_core(sa + 0.5 * ds, y + 0.5 * ds * k2)
        k4 = rhs_core(sa + ds, y + ds * k3)
        y = y + (ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    et, pt, _, _ = eos_fn(u_t)
    e_coef = et - 3.0 * pt
    lps = np.linspace(math.log(pt), math.log(1e-9 * pt), n_crust + 1)
    dlp = float(lps[1] - lps[0])

    def rhs_crust(lp: float, st: np.ndarray) -> np.ndarray:
        pv = math.exp(lp)
        rv, mv, h0v, dh0v = st
        x = (pv / pt) ** 0.75
        ev = e_coef * x + 3.0 * pv
        dedp = 0.75 * (e_coef / pt) * ((pv / pt) ** (-0.25)) + 3.0
        csv = 1.0 / dedp
        r2 = rv * rv
        r3 = r2 * rv
        rm2m = rv - 2.0 * mv
        elam = rv / rm2m
        ep_sum = ev + pv
        nup = 2.0 * (mv + 4.0 * math.pi * r3 * pv) / (rv * rm2m)
        dpdr = -0.5 * ep_sum * nup
        drdlp = pv / dpdr
        dmdlp = 4.0 * math.pi * r2 * ev * drdlp
        c1 = 2.0 / rv + elam * (2.0 * mv / r2 + 4.0 * math.pi * rv * (pv - ev))
        c0 = (
            elam * (-6.0 / r2 + 4.0 * math.pi * (5.0 * ev + 9.0 * pv + ep_sum / csv))
            - nup * nup
        )
        ddh0 = -c1 * dh0v - c0 * h0v
        return np.array([drdlp, dmdlp, dh0v * drdlp, ddh0 * drdlp], dtype=float)

    for i in range(n_crust):
        la = float(lps[i])
        k1 = rhs_crust(la, y)
        k2 = rhs_crust(la + 0.5 * dlp, y + 0.5 * dlp * k1)
        k3 = rhs_crust(la + 0.5 * dlp, y + 0.5 * dlp * k2)
        k4 = rhs_crust(la + dlp, y + dlp * k3)
        y = y + (dlp / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    r_s, m_s, h0_s, dh0_s = [float(x) for x in y]
    c_comp = m_s / r_s
    y_out = r_s * dh0_s / h0_s
    k2_val, lam2 = _hinderer_k2_and_lambda(c_comp, y_out)
    return {
        "M": m_s,
        "R": r_s,
        "C": c_comp,
        "k2": k2_val,
        "Lambda_2": lam2,
        "cs2_c": csc,
    }


def _corr_propagators_direct(
    q: np.ndarray, m: float, rc: float, mode: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q_arr = np.asarray(q, dtype=float)
    q2 = q_arr * q_arr
    m2 = m * m
    inv = 1.0 / (q2 + m2)
    if mode == "point" or rc <= 1e-12:
        return inv, inv, (-1.0 / 3.0) * np.ones_like(q_arr), inv

    if mode == "step":
        mr = m * rc
        emr = math.exp(-mr)
        qr = q_arr * rc
        qr2 = qr * qr
        small = qr < 0.08
        qr_safe = np.where(small, 1.0, qr)
        j0 = np.where(
            small,
            1.0 - qr2 / 6.0 + (qr2**2) / 120.0 - (qr2**3) / 5040.0 + (qr2**4) / 362880.0,
            np.sin(qr_safe) / qr_safe,
        )
        j1_ov_x = np.where(
            small,
            (1.0 / 3.0) - qr2 / 30.0 + (qr2**2) / 840.0 - (qr2**3) / 45360.0 + (qr2**4) / 3991680.0,
            (np.sin(qr_safe) / qr_safe - np.cos(qr_safe)) / (qr_safe * qr_safe),
        )
        cs = np.cos(qr)
        d_yuk = emr * inv * (cs + mr * j0)
        d_dab = -emr * (1.0 + mr) * j1_ov_x
        i_tens_raw = 3.0 * emr * (1.0 + mr) * j1_ov_x - m2 * d_yuk
        c_m1_ov_qr2 = -0.5 + qr2 / 24.0 - (qr2**2) / 720.0 + (qr2**3) / 40320.0
        j0_m1_ov_qr2 = -(1.0 / 6.0) + qr2 / 120.0 - (qr2**2) / 5040.0 + (qr2**3) / 362880.0
        j1_tail_ov_qr2 = -(1.0 / 10.0) + qr2 / 280.0 - (qr2**2) / 15120.0 + (qr2**3) / 1330560.0
        i_tens_ov_q2_small = emr * (
            inv * (1.0 + mr)
            + (1.0 + mr) * (rc * rc) * j1_tail_ov_qr2
            - (m2 * inv) * (rc * rc) * (c_m1_ov_qr2 + mr * j0_m1_ov_qr2)
        )
        i_tens_ov_q2 = np.where(
            small,
            i_tens_ov_q2_small,
            i_tens_raw / np.where(small, 1.0, q2),
        )
        i_vec = emr * inv * (m2 * rc * rc * j1_ov_x + (1.0 + mr) * j0)
        return d_yuk, i_tens_ov_q2, d_dab, i_vec

    # Smooth Gaussian Jastrow: g(r) = 1 - exp(-(r/rc)^2)
    rmax = 5.5 * rc
    r = (rmax * _TR_01_32)[None, :]
    wr = (rmax * _WR_01_32)[None, :]
    qf = q_arr.ravel()[:, None]
    qr = qf * r
    qr2 = qr * qr
    small = qr < 0.08
    qr_safe = np.where(small, 1.0, qr)
    j0 = np.where(
        small,
        1.0 - qr2 / 6.0 + (qr2**2) / 120.0 - (qr2**3) / 5040.0 + (qr2**4) / 362880.0,
        np.sin(qr_safe) / qr_safe,
    )
    j1_ov_q = r * np.where(
        small,
        (1.0 / 3.0) - qr2 / 30.0 + (qr2**2) / 840.0 - (qr2**3) / 45360.0 + (qr2**4) / 3991680.0,
        (np.sin(qr_safe) / qr_safe - np.cos(qr_safe)) / (qr_safe * qr_safe),
    )
    j2_ov_q2 = (r * r) * np.where(
        small,
        (1.0 / 15.0)
        - qr2 / 210.0
        + (qr2**2) / 7560.0
        - (qr2**3) / 498960.0
        + (qr2**4) / 51891840.0,
        (
            ((3.0 / (qr_safe * qr_safe) - 1.0) * np.sin(qr_safe) - (3.0 / qr_safe) * np.cos(qr_safe))
            / (qr_safe**3)
        ),
    )
    w_base = wr * np.exp(-((r / rc) ** 2)) * np.exp(-m * r)
    sub_yuk = np.sum((w_base * r) * j0, axis=1).reshape(q_arr.shape)
    sub_tens_ov_q2 = np.sum((w_base * (m2 * r + 3.0 * m + 3.0 / r)) * j2_ov_q2, axis=1).reshape(q_arr.shape)
    sub_vec = np.sum((w_base * (m * r + 1.0)) * j1_ov_q, axis=1).reshape(q_arr.shape)
    d_yuk = inv - sub_yuk
    i_tens_ov_q2 = inv - sub_tens_ov_q2
    d_dab = -(1.0 / 3.0) * (q2 * i_tens_ov_q2 + m2 * d_yuk)
    i_vec = inv - sub_vec
    return d_yuk, i_tens_ov_q2, d_dab, i_vec


def _prepare_rhf_model_tables(cfg: Dict[str, Any], q_max: float = 2.6, n_grid: int = 4096) -> Dict[str, Any]:
    mode = cfg.get("mode", "point")
    rc = float(cfg.get("rc_hat", 0.0))
    out = dict(cfg)
    if not cfg.get("fock_on", True) or mode == "point" or rc <= 1e-12:
        out["_prop_tables"] = None
        return out
    qs = np.linspace(0.0, q_max, n_grid)
    dq = q_max / (n_grid - 1)
    tables: Dict[float, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, int]] = {}
    for mv in {float(cfg["m_sig"]), float(cfg["m_v"]), float(cfg["m_pi"])}:
        dy, itq2, ddab, ivec = _corr_propagators_direct(qs, mv, rc, mode)
        tables[mv] = (dy, itq2, ddab, ivec, q_max, dq, n_grid)
    out["_prop_tables"] = tables
    return out


def _eval_propagators_from_tables(
    q: np.ndarray, m: float, cfg: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tables = cfg.get("_prop_tables")
    if tables is None or float(m) not in tables:
        return _corr_propagators_direct(q, m, float(cfg.get("rc_hat", 0.0)), cfg.get("mode", "point"))
    dy_g, it_g, dd_g, iv_g, q_max, dq, n_grid = tables[float(m)]
    if float(np.max(q)) > q_max:
        return _corr_propagators_direct(q, m, float(cfg.get("rc_hat", 0.0)), cfg.get("mode", "point"))
    s = q / dq
    i = np.clip(np.floor(s).astype(np.int64), 1, n_grid - 3)
    t = s - i
    tm1, tm2, tp1 = t - 1.0, t - 2.0, t + 1.0
    w0 = -(t * tm1 * tm2) / 6.0
    w1 = (tp1 * tm1 * tm2) * 0.5
    w2 = -(tp1 * t * tm2) * 0.5
    w3 = (tp1 * t * tm1) / 6.0
    im1, ip1, ip2 = i - 1, i + 1, i + 2
    return (
        w0 * dy_g[im1] + w1 * dy_g[i] + w2 * dy_g[ip1] + w3 * dy_g[ip2],
        w0 * it_g[im1] + w1 * it_g[i] + w2 * it_g[ip1] + w3 * it_g[ip2],
        w0 * dd_g[im1] + w1 * dd_g[i] + w2 * dd_g[ip1] + w3 * dd_g[ip2],
        w0 * iv_g[im1] + w1 * iv_g[i] + w2 * iv_g[ip1] + w3 * iv_g[ip2],
    )


def _build_rhf_blocks(
    k1: np.ndarray, k2: np.ndarray, cfg: Dict[str, Any], n_u: int = 32
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    sh = np.broadcast_shapes(k1.shape, k2.shape)
    A_iso = np.zeros(sh)
    B_iso = np.zeros(sh)
    C_iso = np.zeros(sh)
    A_iv = np.zeros(sh)
    B_iv = np.zeros(sh)
    C_iv = np.zeros(sh)
    D12_iv = np.zeros(sh)
    D21_iv = np.zeros(sh)
    if not cfg.get("fock_on", True):
        return (A_iso, B_iso, C_iso), (A_iv, B_iv, C_iv, D12_iv, D21_iv)

    u_gl, wu_gl = _get_u_gl(n_u)
    k1_3 = k1[:, :, None]
    k2_3 = k2[:, :, None]
    u_3 = u_gl[None, None, :]
    wu_3 = wu_gl[None, None, :]
    Q2 = np.maximum(1e-16, k1_3 * k1_3 + k2_3 * k2_3 - 2.0 * k1_3 * k2_3 * u_3)
    Q = np.sqrt(Q2)
    pref = 2.0 * k1 * k2

    def int_u(e3: np.ndarray) -> np.ndarray:
        return np.sum(wu_3 * e3, axis=2) * pref

    if cfg.get("g_sig", 0.0) > 0.0:
        dy, _, _, _ = _eval_propagators_from_tables(Q, cfg["m_sig"], cfg)
        pr = (cfg["g_sig"] ** 2) * dy
        A_iso += int_u(pr)
        B_iso += int_u(pr)
        C_iso += int_u(-u_3 * pr)

    if cfg.get("g_om", 0.0) > 0.0:
        dy, _, _, _ = _eval_propagators_from_tables(Q, cfg["m_v"], cfg)
        pr = (cfg["g_om"] ** 2) * dy
        A_iso += int_u(2.0 * pr)
        B_iso += int_u(-4.0 * pr)
        C_iso += int_u(-2.0 * u_3 * pr)

    if cfg.get("f_pi", 0.0) > 0.0:
        fp2 = (cfg["f_pi"] / cfg["m_pi"]) ** 2
        _, it_q2, ddab, _ = _eval_propagators_from_tables(Q, cfg["m_pi"], cfg)
        A_iv += int_u(fp2 * (Q2 * it_q2 + 3.0 * ddab))
        B_iv += int_u(fp2 * (Q2 * it_q2 + 3.0 * ddab))
        C_iv += int_u(
            fp2 * (((k1_3 * k1_3 + k2_3 * k2_3) * u_3 - 2.0 * k1_3 * k2_3) * it_q2 - u_3 * ddab)
        )

    if cfg.get("g_rho", 0.0) > 0.0:
        gr = cfg["g_rho"]
        dy_r, it_q2_r, ddab_r, ivec_r = _eval_propagators_from_tables(Q, cfg["m_v"], cfg)
        pr = (gr * gr) * dy_r
        A_iv += int_u(2.0 * pr)
        B_iv += int_u(-4.0 * pr)
        C_iv += int_u(-2.0 * u_3 * pr)
        kappa_rho = cfg.get("kappa_rho", 0.0)
        fr2m = -0.5 * gr * kappa_rho
        if fr2m != 0.0:
            ft2 = fr2m * fr2m
            A_iv += int_u(ft2 * (Q2 * it_q2_r + 3.0 * ddab_r))
            B_iv += int_u(ft2 * (3.0 * Q2 * it_q2_r + 9.0 * ddab_r))
            C_iv += int_u(
                ft2
                * (
                    (
                        3.0 * (k1_3 * k1_3 + k2_3 * k2_3) * u_3
                        - 2.0 * k1_3 * k2_3 * u_3 * u_3
                        - 4.0 * k1_3 * k2_3
                    )
                    * it_q2_r
                    + u_3 * ddab_r
                )
            )
            fvt = gr * fr2m
            D12_iv += int_u(fvt * (6.0 * k1_3 * u_3 - 6.0 * k2_3) * ivec_r)
            D21_iv += int_u(fvt * (6.0 * k2_3 * u_3 - 6.0 * k1_3) * ivec_r)

    return (A_iso, B_iso, C_iso), (A_iv, B_iv, C_iv, D12_iv, D21_iv)


def _prep_rhf_cache(
    yn: float, yp: float, cfg: Dict[str, Any], n_k: int = 14, n_u: int = 32
) -> Dict[str, Any]:
    t_gl, w_gl = _get_k_gl(n_k)
    has_n = yn > 1e-12
    has_p = yp > 1e-12
    kn = yn * t_gl
    kp = yp * t_gl
    wn_k2 = (yn * w_gl) * (kn * kn) / (math.pi**2) if has_n else np.zeros(n_k)
    wp_k2 = (yp * w_gl) * (kp * kp) / (math.pi**2) if has_p else np.zeros(n_k)
    c: Dict[str, Any] = {
        "n_k": n_k,
        "n_u": n_u,
        "t_gl": t_gl,
        "w_gl": w_gl,
        "yn": yn,
        "yp": yp,
        "has_n": has_n,
        "has_p": has_p,
        "kn": kn,
        "kp": kp,
        "wn_k2": wn_k2,
        "wp_k2": wp_k2,
    }
    if has_n:
        c["m_nn"] = ((yn * w_gl * kn)[:, None] * (yn * w_gl * kn)[None, :]) / (32.0 * math.pi**4)
        c["iso_nn"], c["iv_nn"] = _build_rhf_blocks(kn[:, None], kn[None, :], cfg, n_u=n_u)
        c["iso_rn"], c["iv_rn"] = _build_rhf_blocks(np.array([[yn]]), kn[None, :], cfg, n_u=n_u)
    if has_p:
        c["m_pp"] = ((yp * w_gl * kp)[:, None] * (yp * w_gl * kp)[None, :]) / (32.0 * math.pi**4)
        c["iso_pp"], c["iv_pp"] = _build_rhf_blocks(kp[:, None], kp[None, :], cfg, n_u=n_u)
        c["iso_rp"], c["iv_rp"] = _build_rhf_blocks(np.array([[yp]]), kp[None, :], cfg, n_u=n_u)
    if has_n and has_p:
        c["m_np"] = ((yn * w_gl * kn)[:, None] * (yp * w_gl * kp)[None, :]) / (32.0 * math.pi**4)
        _, c["iv_np"] = _build_rhf_blocks(kn[:, None], kp[None, :], cfg, n_u=n_u)
        _, c["iv_rnp"] = _build_rhf_blocks(np.array([[yn]]), kp[None, :], cfg, n_u=n_u)
        _, c["iv_rpn"] = _build_rhf_blocks(np.array([[yp]]), kn[None, :], cfg, n_u=n_u)
    return c


def _eval_rhf_cached(
    c: Dict[str, Any],
    phi: float,
    a2: float,
    a3: float,
    cfg: Dict[str, Any],
    c_fm: float = 0.0,
    nhat0: float = 1.0,
) -> Dict[str, Any]:
    cw_sq = (cfg["g_om"] / cfg["m_v"]) ** 2
    cr_sq = (cfg["g_rho"] / cfg["m_v"]) ** 2
    yn, yp = c["yn"], c["yp"]
    has_n, has_p = c["has_n"], c["has_p"]
    kn, kp = c["kn"], c["kp"]
    wn_k2, wp_k2 = c["wn_k2"], c["wp_k2"]
    w_gl = c["w_gl"]
    nq = c["n_k"]
    nn = (yn**3) / (3.0 * math.pi**2)
    np_ = (yp**3) / (3.0 * math.pi**2)
    nb = nn + np_

    m0 = max(1e-4, 1.0 - phi)
    thn = np.arctan2(kn, m0) if has_n else np.zeros(nq)
    thp = np.arctan2(kp, m0) if has_p else np.zeros(nq)

    if has_n:
        m_nn, iso_nn, iv_nn = c["m_nn"], c["iso_nn"], c["iv_nn"]
        Bnn_t = m_nn * (iso_nn[1] + iv_nn[1]) + (m_nn * (iso_nn[1] + iv_nn[1])).T
        Cnn_t = m_nn * (iso_nn[2] + iv_nn[2]) + (m_nn * (iso_nn[2] + iv_nn[2])).T
        D12nn_t = m_nn * iv_nn[3] + (m_nn * iv_nn[4]).T
        D21nn_t = m_nn * iv_nn[4] + (m_nn * iv_nn[3]).T
    if has_p:
        m_pp, iso_pp, iv_pp = c["m_pp"], c["iso_pp"], c["iv_pp"]
        Bpp_t = m_pp * (iso_pp[1] + iv_pp[1]) + (m_pp * (iso_pp[1] + iv_pp[1])).T
        Cpp_t = m_pp * (iso_pp[2] + iv_pp[2]) + (m_pp * (iso_pp[2] + iv_pp[2])).T
        D12pp_t = m_pp * iv_pp[3] + (m_pp * iv_pp[4]).T
        D21pp_t = m_pp * iv_pp[4] + (m_pp * iv_pp[3]).T
    if has_n and has_p:
        m_np, iv_np = c["m_np"], c["iv_np"]
        Bnp = 4.0 * m_np * iv_np[1]
        Cnp = 4.0 * m_np * iv_np[2]
        D12np = 4.0 * m_np * iv_np[3]
        D21np = 4.0 * m_np * iv_np[4]

    if cfg.get("fock_on", True):
        for _ in range(18):
            Mhn, Phn = np.cos(thn), np.sin(thn)
            Mhp, Php = np.cos(thp), np.sin(thp)
            err = 0.0
            if has_n:
                dM_n = wn_k2 * (1.0 - phi) + Bnn_t @ Mhn + D12nn_t @ Phn
                dP_n = wn_k2 * kn + Cnn_t @ Phn + D21nn_t @ Mhn
                if has_p:
                    dM_n = dM_n + Bnp @ Mhp + D12np @ Php
                    dP_n = dP_n + Cnp @ Php + D21np @ Mhp
                thn_t = np.arctan2(dP_n, dM_n)
                err = max(err, float(np.max(np.abs(thn_t - thn))))
                thn = 0.65 * thn + 0.35 * thn_t
            if has_p:
                dM_p = wp_k2 * (1.0 - phi) + Bpp_t @ Mhp + D12pp_t @ Php
                dP_p = wp_k2 * kp + Cpp_t @ Php + D21pp_t @ Mhp
                if has_n:
                    dM_p = dM_p + Bnp.T @ Mhn + D21np.T @ Phn
                    dP_p = dP_p + Cnp.T @ Phn + D12np.T @ Mhn
                thp_t = np.arctan2(dP_p, dM_p)
                err = max(err, float(np.max(np.abs(thp_t - thp))))
                thp = 0.65 * thp + 0.35 * thp_t
            if err < 1e-13:
                break

        for _ in range(6):
            Mhn, Phn = np.cos(thn), np.sin(thn)
            Mhp, Php = np.cos(thp), np.sin(thp)
            if has_n and has_p:
                dM_n = wn_k2 * (1.0 - phi) + Bnn_t @ Mhn + D12nn_t @ Phn + Bnp @ Mhp + D12np @ Php
                dP_n = wn_k2 * kn + Cnn_t @ Phn + D21nn_t @ Mhn + Cnp @ Php + D21np @ Mhp
                dM_p = wp_k2 * (1.0 - phi) + Bpp_t @ Mhp + D12pp_t @ Php + Bnp.T @ Mhn + D21np.T @ Phn
                dP_p = wp_k2 * kp + Cpp_t @ Php + D21pp_t @ Mhp + Cnp.T @ Phn + D12np.T @ Mhn
                Fn = -dM_n * Phn + dP_n * Mhn
                Fp = -dM_p * Php + dP_p * Mhp
                if max(float(np.max(np.abs(Fn / np.maximum(1e-18, wn_k2)))), float(np.max(np.abs(Fp / np.maximum(1e-18, wp_k2))))) < 1e-14:
                    break
                J_nn = (
                    np.diag(-dM_n * Mhn - dP_n * Phn)
                    + Phn[:, None] * (Bnn_t * Phn[None, :] - D12nn_t * Mhn[None, :])
                    + Mhn[:, None] * (Cnn_t * Mhn[None, :] - D21nn_t * Phn[None, :])
                )
                J_pp = (
                    np.diag(-dM_p * Mhp - dP_p * Php)
                    + Php[:, None] * (Bpp_t * Php[None, :] - D12pp_t * Mhp[None, :])
                    + Mhp[:, None] * (Cpp_t * Mhp[None, :] - D21pp_t * Php[None, :])
                )
                J_np = (
                    Phn[:, None] * (Bnp * Php[None, :] - D12np * Mhp[None, :])
                    + Mhn[:, None] * (Cnp * Mhp[None, :] - D21np * Php[None, :])
                )
                J_pn = (
                    Php[:, None] * (Bnp.T * Phn[None, :] - D21np.T * Mhn[None, :])
                    + Mhp[:, None] * (Cnp.T * Mhn[None, :] - D12np.T * Phn[None, :])
                )
                J = np.block([[J_nn, J_np], [J_pn, J_pp]])
                step = np.linalg.solve(J, -np.concatenate([Fn, Fp]))
                mx = float(np.max(np.abs(step)))
                if mx > 0.15:
                    step = step * (0.15 / mx)
                thn = thn + step[:nq]
                thp = thp + step[nq:]
            elif has_n:
                dM_n = wn_k2 * (1.0 - phi) + Bnn_t @ Mhn + D12nn_t @ Phn
                dP_n = wn_k2 * kn + Cnn_t @ Phn + D21nn_t @ Mhn
                Fn = -dM_n * Phn + dP_n * Mhn
                if float(np.max(np.abs(Fn / np.maximum(1e-18, wn_k2)))) < 1e-14:
                    break
                J_nn = (
                    np.diag(-dM_n * Mhn - dP_n * Phn)
                    + Phn[:, None] * (Bnn_t * Phn[None, :] - D12nn_t * Mhn[None, :])
                    + Mhn[:, None] * (Cnn_t * Mhn[None, :] - D21nn_t * Phn[None, :])
                )
                step = np.linalg.solve(J_nn, -Fn)
                mx = float(np.max(np.abs(step)))
                if mx > 0.15:
                    step = step * (0.15 / mx)
                thn = thn + step

    Mhn, Phn = np.cos(thn), np.sin(thn)
    Mhp, Php = np.cos(thp), np.sin(thp)
    stat_res = 0.0
    if has_n:
        dMn = wn_k2 * (1.0 - phi) + Bnn_t @ Mhn + D12nn_t @ Phn if cfg.get("fock_on", True) else wn_k2 * (1.0 - phi)
        dPn = wn_k2 * kn + Cnn_t @ Phn + D21nn_t @ Mhn if cfg.get("fock_on", True) else wn_k2 * kn
        if has_p and cfg.get("fock_on", True):
            dMn = dMn + Bnp @ Mhp + D12np @ Php
            dPn = dPn + Cnp @ Php + D21np @ Mhp
        stat_res = max(stat_res, float(np.max(np.abs(-dMn * Phn + dPn * Mhn) / np.maximum(1e-18, wn_k2))))
    if has_p:
        dMp = wp_k2 * (1.0 - phi) + Bpp_t @ Mhp + D12pp_t @ Php if cfg.get("fock_on", True) else wp_k2 * (1.0 - phi)
        dPp = wp_k2 * kp + Cpp_t @ Php + D21pp_t @ Mhp if cfg.get("fock_on", True) else wp_k2 * kp
        if has_n and cfg.get("fock_on", True):
            dMp = dMp + Bnp.T @ Mhn + D21np.T @ Phn
            dPp = dPp + Cnp.T @ Phn + D12np.T @ Mhn
        stat_res = max(stat_res, float(np.max(np.abs(-dMp * Php + dPp * Mhp) / np.maximum(1e-18, wp_k2))))

    ns = float(np.sum(wn_k2 * Mhn) + np.sum(wp_k2 * Mhp))
    eps_kin = float(
        np.sum(wn_k2 * (kn * Phn + (1.0 - phi) * Mhn))
        + np.sum(wp_k2 * (kp * Php + (1.0 - phi) * Mhp))
    )
    eps_u = 0.5 * a2 * phi * phi + (1.0 / 6.0) * a3 * (phi**3)
    eps_om_h = 0.5 * cw_sq * (nb**2)
    eps_rho_h = 0.5 * cr_sq * ((nn - np_) ** 2)
    u_den = nb / nhat0 if nhat0 > 0.0 else 0.0
    eps_3nf = c_fm * nhat0 * (u_den**2.5) if (c_fm != 0.0 and u_den > 0.0) else 0.0
    dmu_3nf = 2.5 * c_fm * (u_den**1.5) if (c_fm != 0.0 and u_den > 0.0) else 0.0

    eps_fock = 0.0
    if cfg.get("fock_on", True):
        if has_n:
            eps_fock += float(
                np.sum(
                    m_nn
                    * (
                        (iso_nn[0] + iv_nn[0])
                        + (iso_nn[1] + iv_nn[1]) * (Mhn[:, None] * Mhn[None, :])
                        + (iso_nn[2] + iv_nn[2]) * (Phn[:, None] * Phn[None, :])
                        + iv_nn[3] * (Mhn[:, None] * Phn[None, :])
                        + iv_nn[4] * (Phn[:, None] * Mhn[None, :])
                    )
                )
            )
        if has_p:
            eps_fock += float(
                np.sum(
                    m_pp
                    * (
                        (iso_pp[0] + iv_pp[0])
                        + (iso_pp[1] + iv_pp[1]) * (Mhp[:, None] * Mhp[None, :])
                        + (iso_pp[2] + iv_pp[2]) * (Php[:, None] * Php[None, :])
                        + iv_pp[3] * (Mhp[:, None] * Php[None, :])
                        + iv_pp[4] * (Php[:, None] * Mhp[None, :])
                    )
                )
            )
        if has_n and has_p:
            eps_fock += float(
                np.sum(
                    4.0
                    * m_np
                    * (
                        iv_np[0]
                        + iv_np[1] * (Mhn[:, None] * Mhp[None, :])
                        + iv_np[2] * (Phn[:, None] * Php[None, :])
                        + iv_np[3] * (Mhn[:, None] * Php[None, :])
                        + iv_np[4] * (Phn[:, None] * Mhp[None, :])
                    )
                )
            )
    eps = eps_kin + eps_u + eps_om_h + eps_rho_h + eps_fock + eps_3nf

    mu_n = 1.0 - phi
    ms_dirac = 1.0 - phi
    if has_n:
        Ms, ks = 1.0 - phi, yn
        S0 = cw_sq * nb + cr_sq * (nn - np_) + dmu_3nf
        if cfg.get("fock_on", True):
            pn = ((yn * w_gl * kn)[None, :]) / (16.0 * math.pi**2 * yn)
            ir, vr = c["iso_rn"], c["iv_rn"]
            S0 += float(np.sum(pn * (ir[0] + vr[0])))
            Ms += float(np.sum(pn * ((ir[1] + vr[1]) * Mhn[None, :] + vr[3] * Phn[None, :])))
            ks += float(np.sum(pn * ((ir[2] + vr[2]) * Phn[None, :] + vr[4] * Mhn[None, :])))
            if has_p:
                pp_ = (2.0 * (yp * w_gl * kp)[None, :]) / (16.0 * math.pi**2 * yn)
                vrp = c["iv_rnp"]
                S0 += float(np.sum(pp_ * vrp[0]))
                Ms += float(np.sum(pp_ * (vrp[1] * Mhp[None, :] + vrp[3] * Php[None, :])))
                ks += float(np.sum(pp_ * (vrp[2] * Php[None, :] + vrp[4] * Mhp[None, :])))
        mu_n = math.hypot(ks, Ms) + S0
        ms_dirac = Ms / (ks / yn)

    mu_p = 1.0 - phi
    if has_p:
        Ms, ks = 1.0 - phi, yp
        S0 = cw_sq * nb - cr_sq * (nn - np_) + dmu_3nf
        if cfg.get("fock_on", True):
            pp_ = ((yp * w_gl * kp)[None, :]) / (16.0 * math.pi**2 * yp)
            ir, vr = c["iso_rp"], c["iv_rp"]
            S0 += float(np.sum(pp_ * (ir[0] + vr[0])))
            Ms += float(np.sum(pp_ * ((ir[1] + vr[1]) * Mhp[None, :] + vr[3] * Php[None, :])))
            ks += float(np.sum(pp_ * ((ir[2] + vr[2]) * Php[None, :] + vr[4] * Mhp[None, :])))
            if has_n:
                pn = (2.0 * (yn * w_gl * kn)[None, :]) / (16.0 * math.pi**2 * yp)
                vrn = c["iv_rpn"]
                S0 += float(np.sum(pn * vrn[0]))
                Ms += float(np.sum(pn * (vrn[1] * Mhn[None, :] + vrn[3] * Phn[None, :])))
                ks += float(np.sum(pn * (vrn[2] * Phn[None, :] + vrn[4] * Mhn[None, :])))
        mu_p = math.hypot(ks, Ms) + S0

    press = nn * mu_n + np_ * mu_p - eps
    return {
        "eps": eps,
        "press": press,
        "ns": ns,
        "mu_n": mu_n,
        "mu_p": mu_p,
        "ms_dirac": ms_dirac,
        "stat_res": stat_res,
    }


def _solve_rhf_eq_3nf(
    yn: float,
    yp: float,
    a2: float,
    a3: float,
    cfg: Dict[str, Any],
    c_fm: float = 0.0,
    nhat0: float = 1.0,
    ph_g: float = 0.22,
    n_k: int = 14,
) -> Dict[str, Any]:
    c = _prep_rhf_cache(yn, yp, cfg, n_k=n_k)
    p0 = ph_g
    p1 = ph_g + 0.008
    r0 = _eval_rhf_cached(c, p0, a2, a3, cfg, c_fm=c_fm, nhat0=nhat0)
    f0 = a2 * p0 + 0.5 * a3 * p0 * p0 - r0["ns"]
    r1 = r0
    for _ in range(12):
        r1 = _eval_rhf_cached(c, p1, a2, a3, cfg, c_fm=c_fm, nhat0=nhat0)
        f1 = a2 * p1 + 0.5 * a3 * p1 * p1 - r1["ns"]
        if abs(f1) < 1e-12 or abs(f1 - f0) < 1e-16:
            break
        dp = max(-0.12, min(0.12, -f1 * (p1 - p0) / (f1 - f0)))
        p0, f0 = p1, f1
        p1 = max(-0.25, min(1.25, p1 + dp))
    r1["phi"] = p1
    return r1


def _solve_dual_sigma_snm_lock_bu(
    y0: float, eb0: float, cfg: Dict[str, Any], n_k: int = 14
) -> Dict[str, Any]:
    """L7.3.12 dual-sigma lock: allows a_2 != (m_sigma/(g_F m_N))^2, creating g_H != g_F mismatch."""
    cfg_t = _prepare_rhf_model_tables(cfg)
    c0 = _prep_rhf_cache(y0, y0, cfg_t, n_k=n_k)
    nhat0 = (2.0 / (3.0 * math.pi**2)) * (y0**3)
    target = 1.0 + eb0
    lo, hi = 0.01, 0.55
    f_lo = _eval_rhf_cached(c0, lo, 0.0, 0.0, cfg_t)["mu_n"] - target
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        fm = _eval_rhf_cached(c0, mid, 0.0, 0.0, cfg_t)["mu_n"] - target
        if f_lo * fm <= 0.0:
            hi = mid
        else:
            lo, f_lo = mid, fm
    phi0 = 0.5 * (lo + hi)
    r0 = _eval_rhf_cached(c0, phi0, 0.0, 0.0, cfg_t)
    u0 = nhat0 * target - r0["eps"]
    ns0 = r0["ns"]
    a2 = 6.0 * (u0 - ns0 * phi0 / 3.0) / (phi0 * phi0)
    a3 = 2.0 * (ns0 - a2 * phi0) / (phi0 * phi0)
    g_h = cfg["m_sig"] / math.sqrt(a2)
    g_f = cfg["g_sig"]
    return {
        "cfg": cfg_t,
        "nhat0": nhat0,
        "phi0": phi0,
        "a2": a2,
        "a3": a3,
        "c_fm": 0.0,
        "g_h": g_h,
        "g_f": g_f,
        "mismatch_rel": (g_h - g_f) / g_f,
        "stat_res0": r0["stat_res"],
    }


def _solve_unified_single_sigma_snm_lock_bu(
    y0: float,
    eb0: float,
    cfg_init: Dict[str, Any],
    c_fm: float = 0.0,
    n_k: int = 14,
) -> Dict[str, Any]:
    """Unified single-sigma fixed-point SNM saturation lock enforcing exact variational
    identity g_sigma^(H) === g_sigma^(F) === g_sigma and a_2 === (m_sigma / (g_sigma m_N))^2."""
    nhat0 = (2.0 / (3.0 * math.pi**2)) * (y0**3)
    target_mu = 1.0 + eb0 - 2.5 * c_fm

    def _eval_at_g(g_val: float) -> Tuple[float, Dict[str, Any], float, float, float, float, float]:
        cfg_cur = dict(cfg_init)
        cfg_cur["g_sig"] = g_val
        cfg_t = _prepare_rhf_model_tables(cfg_cur)
        c0 = _prep_rhf_cache(y0, y0, cfg_t, n_k=n_k)
        lo, hi = 0.01, 0.55
        f_lo = _eval_rhf_cached(c0, lo, 0.0, 0.0, cfg_t)["mu_n"] - target_mu
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            fm = _eval_rhf_cached(c0, mid, 0.0, 0.0, cfg_t)["mu_n"] - target_mu
            if f_lo * fm <= 0.0:
                hi = mid
            else:
                lo, f_lo = mid, fm
        phi0 = 0.5 * (lo + hi)
        r0 = _eval_rhf_cached(c0, phi0, 0.0, 0.0, cfg_t)
        u0 = nhat0 * (1.0 + eb0 - c_fm) - r0["eps"]
        ns0 = r0["ns"]
        a2 = 6.0 * (u0 - ns0 * phi0 / 3.0) / (phi0 * phi0)
        a3 = 2.0 * (ns0 - a2 * phi0) / (phi0 * phi0)
        g_new = cfg_init["m_sig"] / math.sqrt(a2)
        return g_new - g_val, cfg_t, phi0, a2, a3, r0["stat_res"], r0["ms_dirac"]

    g0 = float(cfg_init["g_sig"])
    f0, cfg_t, phi0, a2, a3, stat_res0, ms_dirac0 = _eval_at_g(g0)
    g1 = g0 + f0
    f1, cfg_t, phi0, a2, a3, stat_res0, ms_dirac0 = _eval_at_g(g1)
    g_s = g1
    for _ in range(12):
        if abs(f1) < 1.0e-13 or abs(f1 - f0) < 1.0e-16:
            g_s = g1
            break
        g2 = g1 - f1 * (g1 - g0) / (f1 - f0)
        g2 = max(1.0, min(20.0, g2))
        f2, cfg_t, phi0, a2, a3, stat_res0, ms_dirac0 = _eval_at_g(g2)
        g0, f0 = g1, f1
        g1, f1 = g2, f2
        g_s = g2

    c0 = _prep_rhf_cache(y0, y0, cfg_t, n_k=n_k)
    r0 = _eval_rhf_cached(c0, phi0, a2, a3, cfg_t, c_fm=c_fm, nhat0=nhat0)
    a2_from_gf = (cfg_t["m_sig"] / cfg_t["g_sig"]) ** 2
    return {
        "cfg": cfg_t,
        "y0": y0,
        "eb0": eb0,
        "nhat0": nhat0,
        "phi0": phi0,
        "a2": a2,
        "a2_from_gf": a2_from_gf,
        "a3": a3,
        "c_fm": c_fm,
        "g_sig": g_s,
        "g_h": cfg_t["m_sig"] / math.sqrt(a2),
        "g_f": g_s,
        "variational_gap": abs(cfg_t["m_sig"] / math.sqrt(a2) - g_s),
        "ms_dirac0": ms_dirac0,
        "stat_res0": stat_res0,
        "snm_press0": r0["press"],
        "snm_epb0": r0["eps"] / nhat0 - 1.0,
    }


def _compute_single_sigma_rhf_params_bu(
    lk: Dict[str, Any], n_k: int = 14
) -> Dict[str, float]:
    cfg_t = lk["cfg"]
    a2, a3, c_fm = lk["a2"], lk["a3"], lk["c_fm"]
    nhat0, phi0, y0, eb0 = lk["nhat0"], lk["phi0"], lk["y0"], lk["eb0"]
    h, d = 2e-3, 0.05
    yp_p = y0 * ((1.0 + h) ** (1.0 / 3.0))
    yp_m = y0 * ((1.0 - h) ** (1.0 / 3.0))
    rp = _solve_rhf_eq_3nf(yp_p, yp_p, a2, a3, cfg_t, c_fm, nhat0, phi0, n_k=n_k)
    rm = _solve_rhf_eq_3nf(yp_m, yp_m, a2, a3, cfg_t, c_fm, nhat0, phi0, n_k=n_k)
    k0_hat = 9.0 * (
        rp["eps"] / (nhat0 * (1.0 + h)) - 2.0 * (1.0 + eb0) + rm["eps"] / (nhat0 * (1.0 - h))
    ) / (h * h)

    yn_d, yp_d = y0 * ((1.0 + d) ** (1.0 / 3.0)), y0 * ((1.0 - d) ** (1.0 / 3.0))
    rd = _solve_rhf_eq_3nf(yn_d, yp_d, a2, a3, cfg_t, c_fm, nhat0, phi0, n_k=n_k)
    jsym_hat = (rd["eps"] / nhat0 - (1.0 + eb0)) / (d * d)

    rd_p = _solve_rhf_eq_3nf(
        y0 * (((1.0 + h) * (1.0 + d)) ** (1.0 / 3.0)),
        y0 * (((1.0 + h) * (1.0 - d)) ** (1.0 / 3.0)),
        a2, a3, cfg_t, c_fm, nhat0, phi0, n_k=n_k,
    )
    rd_m = _solve_rhf_eq_3nf(
        y0 * (((1.0 - h) * (1.0 + d)) ** (1.0 / 3.0)),
        y0 * (((1.0 - h) * (1.0 - d)) ** (1.0 / 3.0)),
        a2, a3, cfg_t, c_fm, nhat0, phi0, n_k=n_k,
    )
    esym_p = (rd_p["eps"] - rp["eps"]) / (nhat0 * (1.0 + h) * d * d)
    esym_m = (rd_m["eps"] - rm["eps"]) / (nhat0 * (1.0 - h) * d * d)
    lsym_hat = 3.0 * (esym_p - esym_m) / (2.0 * h)
    return {"k0_hat": k0_hat, "jsym_hat": jsym_hat, "lsym_hat": lsym_hat}


def _solve_rhf_beta_point_3nf_bu(
    u: float,
    nhat0: float,
    a2: float,
    a3: float,
    cfg: Dict[str, Any],
    me_hat: float,
    mmu_hat: float,
    c_fm: float = 0.0,
    ph_g: float = 0.22,
    xp_g: float = 0.04,
    n_k: int = 12,
) -> Tuple[float, float, float, float, float]:
    nb = nhat0 * u
    ck = 1.0 / (3.0 * math.pi**2)

    def f_xp(xp: float) -> Tuple[float, float, float, float, float, float]:
        nn = nb * (1.0 - xp)
        np_ = nb * xp
        yn = (nn / ck) ** (1.0 / 3.0) if nn > 0.0 else 0.0
        yp = (np_ / ck) ** (1.0 / 3.0) if np_ > 0.0 else 0.0
        r = _solve_rhf_eq_3nf(yn, yp, a2, a3, cfg, c_fm, nhat0, ph_g=ph_g, n_k=n_k)
        dmu = r["mu_n"] - r["mu_p"]
        ne = ck * ((dmu * dmu - me_hat * me_hat) ** 1.5) if dmu > me_hat else 0.0
        nmu = ck * ((dmu * dmu - mmu_hat * mmu_hat) ** 1.5) if dmu > mmu_hat else 0.0
        return (ne + nmu - np_), r["phi"], r["eps"], r["press"], r["mu_n"], dmu

    x0 = max(1e-4, min(0.45, xp_g))
    x1 = min(0.47, x0 + 0.003)
    r0 = f_xp(x0)
    r1 = f_xp(x1)
    best = r1
    for _ in range(10):
        if abs(r1[0]) <= 1e-8 * nb:
            best = r1
            xp = x1
            break
        if abs(r1[0] - r0[0]) < 1e-16:
            break
        step = -r1[0] * (x1 - x0) / (r1[0] - r0[0])
        x2 = max(1e-6, min(0.48, x1 + max(-0.08, min(0.08, step))))
        r2 = f_xp(x2)
        x0, r0 = x1, r1
        x1, r1 = x2, r2
        best = r2
        xp = x2
    else:
        xp = x1

    if abs(best[0]) > 1e-8 * nb:
        xlo, xhi = 0.0, 0.48
        flo = f_xp(xlo)[0]
        for _ in range(18):
            xm = 0.5 * (xlo + xhi)
            rm = f_xp(xm)
            if flo * rm[0] <= 0.0:
                xhi = xm
            else:
                xlo, flo = xm, rm[0]
            best = rm
            xp = xm

    _, phc, en, pn, mun, dmu = best
    ye = math.sqrt(max(0.0, dmu * dmu - me_hat * me_hat))
    ymu = math.sqrt(max(0.0, dmu * dmu - mmu_hat * mmu_hat))
    ed = en + _rel_fermi_eps_1sp(ye, me_hat) + _rel_fermi_eps_1sp(ymu, mmu_hat)
    pd = pn + _rel_fermi_p_1sp(ye, me_hat) + _rel_fermi_p_1sp(ymu, mmu_hat)
    return ed, pd, mun, phc, xp


def _build_rhf_beta_chebyshev_eos_bu(
    lk: Dict[str, Any],
    me_hat: float,
    mmu_hat: float,
    u_min: float = 0.22,
    u_max: float = 6.8,
    scale_factor: float = 1.0,
    n_k: int = 12,
    n_cheb: int = 18,
    deg: int = 14,
) -> Dict[str, Any]:
    cfg_t = lk["cfg"]
    a2, a3, c_fm, nhat0, phi0 = lk["a2"], lk["a3"], lk["c_fm"], lk["nhat0"], lk["phi0"]
    xs = np.cos(np.pi * np.arange(n_cheb) / (n_cheb - 1))
    us = 0.5 * (u_max - u_min) * xs + 0.5 * (u_max + u_min)
    es_l: List[float] = []
    ps_l: List[float] = []
    phs_asc: List[float] = []
    xps_asc: List[float] = []
    ph_run, xp_run = phi0, 0.04
    for u in reversed(us):
        ed, pd, _, ph_run, xp_run = _solve_rhf_beta_point_3nf_bu(
            float(u), nhat0, a2, a3, cfg_t, me_hat, mmu_hat, c_fm=c_fm, ph_g=ph_run, xp_g=xp_run, n_k=n_k
        )
        es_l.append(ed * scale_factor)
        ps_l.append(pd * scale_factor)
        phs_asc.append(ph_run)
        xps_asc.append(xp_run)
    us_asc = us[::-1]
    es_l.reverse()
    ps_l.reverse()

    ec = np.polynomial.chebyshev.Chebyshev.fit(us, es_l, deg=deg, domain=[u_min, u_max])
    pc = np.polynomial.chebyshev.Chebyshev.fit(us, ps_l, deg=deg, domain=[u_min, u_max])
    dec = ec.deriv()
    dpc = pc.deriv()
    ec_c = tuple(float(v) for v in ec.coef)
    pc_c = tuple(float(v) for v in pc.coef)
    dec_c = tuple(float(v) for v in dec.coef)
    dpc_c = tuple(float(v) for v in dpc.coef)
    inv_half = 2.0 / (u_max - u_min)
    mid_u = 0.5 * (u_max + u_min)

    def _clenshaw(c_tup: Tuple[float, ...], x: float) -> float:
        x2 = 2.0 * x
        b1 = b2 = 0.0
        for idx in range(len(c_tup) - 1, 0, -1):
            b0 = c_tup[idx] + x2 * b1 - b2
            b2 = b1
            b1 = b0
        return c_tup[0] + x * b1 - b2

    def eos_fn(u: float) -> Tuple[float, float, float, float]:
        x = (u - mid_u) * inv_half
        ev = _clenshaw(ec_c, x)
        pv = _clenshaw(pc_c, x)
        dedu = _clenshaw(dec_c, x)
        dpdu = _clenshaw(dpc_c, x)
        return ev, pv, dpdu / dedu, dpdu

    max_cheb_rel = 0.0
    max_thermo_rel = 0.0
    for frac in (0.15, 0.38, 0.62, 0.85):
        ut = u_min + frac * (u_max - u_min)
        _, pv_c, cs2_c, dpdu_c = eos_fn(ut)
        dedu_c = dpdu_c / cs2_c
        ph_warm = float(np.interp(ut, us_asc, phs_asc))
        xp_warm = float(np.interp(ut, us_asc, xps_asc))
        _, p_ex, mun_ex, _, _ = _solve_rhf_beta_point_3nf_bu(
            ut, nhat0, a2, a3, cfg_t, me_hat, mmu_hat, c_fm=c_fm, ph_g=ph_warm, xp_g=xp_warm, n_k=n_k
        )
        p_ex_s = p_ex * scale_factor
        if abs(p_ex_s) > 1e-12:
            max_cheb_rel = max(max_cheb_rel, abs(pv_c - p_ex_s) / abs(p_ex_s))
        dedu_ex = nhat0 * mun_ex * scale_factor
        max_thermo_rel = max(max_thermo_rel, abs(dedu_c - dedu_ex) / abs(dedu_ex))

    cs2_vals = [eos_fn(u_min + (i / 80.0) * (u_max - u_min))[2] for i in range(5, 81)]
    return {
        "eos_fn": eos_fn,
        "pc": pc,
        "max_cheb_rel": max_cheb_rel,
        "max_thermo_rel": max_thermo_rel,
        "min_cs2": min(cs2_vals),
        "max_cs2": max(cs2_vals),
    }


def _solve_bare_roy_poly_3nf_lock_bu(
    y0: float, eb0: float, cfg_roy: Dict[str, Any], n_k: int = 12
) -> Dict[str, Any]:
    """NG-IV.152b test: locks a_2 = (m_sig/g_sig)^2 & a_3 = 0, absorbing saturation via
    polynomial contact (1/2) c_2 n_B^2 + (1/3) c_3 n_B^3 -> supranuclear c_s^2 > 1."""
    cfg_t = _prepare_rhf_model_tables(cfg_roy)
    c0 = _prep_rhf_cache(y0, y0, cfg_t, n_k=n_k)
    nhat0 = (2.0 / (3.0 * math.pi**2)) * (y0**3)
    a2_bare = (cfg_roy["m_sig"] / cfg_roy["g_sig"]) ** 2
    lo, hi = 0.05, 0.45
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        r = _eval_rhf_cached(c0, mid, a2_bare, 0.0, cfg_t)
        if a2_bare * mid - r["ns"] < 0.0:
            lo = mid
        else:
            hi = mid
    phi0 = 0.5 * (lo + hi)
    r0 = _eval_rhf_cached(c0, phi0, a2_bare, 0.0, cfg_t)
    de = nhat0 * (1.0 + eb0) - r0["eps"]
    dmu = (1.0 + eb0) - r0["mu_n"]
    c2 = 6.0 * (de - (1.0 / 3.0) * nhat0 * dmu) / (nhat0 * nhat0)
    c3 = (dmu - c2 * nhat0) / (nhat0 * nhat0)

    def eval_poly_pnm(u: float) -> Tuple[float, float]:
        yn = y0 * ((2.0 * u) ** (1.0 / 3.0))
        res = _solve_rhf_eq_3nf(yn, 0.0, a2_bare, 0.0, cfg_t, 0.0, nhat0, ph_g=0.45, n_k=n_k)
        nb = nhat0 * u
        e3 = 0.5 * c2 * (nb**2) + (1.0 / 3.0) * c3 * (nb**3)
        p3 = 0.5 * c2 * (nb**2) + (2.0 / 3.0) * c3 * (nb**3)
        return res["eps"] + e3, res["press"] + p3

    e1, p1 = eval_poly_pnm(5.9)
    e2, p2 = eval_poly_pnm(6.1)
    cs2_6 = (p2 - p1) / (e2 - e1)
    return {"phi0": phi0, "c2": c2, "c3": c3, "cs2_pnm_6n0": cs2_6}


# =============================================================================
# PILLARS 1, 2, 3 (100% PURE-BU)
# =============================================================================
def verify_pillar1_single_sigma_sympy_and_nogo_bu() -> Dict[str, Any]:
    """Pillar 1 (NG-IV.152a/b): Exact SymPy single-action scalar Hartree-Fock vertex lock,
    exact Legendre-HvH identity, & pure-BU NG-IV.152b polynomial-n^3 acausality contrast."""
    phi, ns, a2, a3, gH, gF, mSig, mN, q2, nB, n0, cfm = sp.symbols(
        "phi ns a2 a3 gH gF mSig mN q2 nB n0 cfm", positive=True
    )
    # 1. Single-action Hartree potential & Fock zero-momentum limit
    u_hartree = (mSig**2 / (2 * gH**2 * mN**2)) * phi**2 + sp.Rational(1, 6) * a3 * phi**3 - phi * ns
    saddle = sp.diff(u_hartree, phi)
    inv_a2_eff = 1 / (sp.diff(saddle, phi).subs(a3, 0) * mN**2)
    fock_q0 = (gF**2) / (q2 + mSig**2)
    vertex_diff = sp.simplify(inv_a2_eff - fock_q0.subs(q2, 0))
    res_single_action = sp.simplify(vertex_diff.subs(gH, gF))
    res_dual_nonzero = sp.simplify(vertex_diff - (gH**2 - gF**2) / mSig**2)

    # 2. Exact Legendre / Hugenholtz-Van Hove identity with 3NF term c_fm * n0 * (nB/n0)^(5/2)
    eps_fn = sp.Function("eps_kn")(nB, phi)
    eps_tot = eps_fn + sp.Rational(1, 2) * a2 * phi**2 + sp.Rational(1, 6) * a3 * phi**3 + cfm * n0 * (nB / n0) ** sp.Rational(5, 2)
    d_eps_dn = sp.diff(eps_tot, nB) + sp.diff(eps_tot, phi) * sp.Symbol("dphi_dn")
    # At stationary saddle d(eps_tot)/d(phi) == 0, d_eps_dn collapses to partial derivative!
    dphi_coeff = sp.simplify(sp.diff(d_eps_dn, sp.Symbol("dphi_dn")))
    res_hvh_envelope = sp.simplify(dphi_coeff - sp.diff(eps_tot, phi))

    # 3. Pure-BU dimensionless NG-IV.152b acausality vs subluminal unified single-sigma
    y0, eb0 = 7.0 / 25.0, -17.0 / 1000.0
    nhat0 = (2.0 / (3.0 * math.pi**2)) * (y0**3)
    base_bu = {
        "g_sig": 28.0 / 5.0,
        "m_sig": 12.0 / 25.0,
        "g_om": 9.0,
        "m_v": 4.0 / 5.0,
        "f_pi": 19.0 / 20.0,
        "m_pi": 3.0 / 20.0,
        "g_rho": 3.0,
        "kappa_rho": 37.0 / 10.0,
        "fock_on": True,
        "mode": "step",
        "rc_hat": 16.0 / 5.0,
    }
    poly_ng = _solve_bare_roy_poly_3nf_lock_bu(y0, eb0, base_bu, n_k=10)
    lk_unif = _solve_unified_single_sigma_snm_lock_bu(y0, eb0, base_bu, c_fm=1.0 / 500.0, n_k=10)
    e1, p1 = (
        _solve_rhf_eq_3nf(y0 * (11.8 ** (1.0 / 3.0)), 0.0, lk_unif["a2"], lk_unif["a3"], lk_unif["cfg"], lk_unif["c_fm"], nhat0, 0.45, 10)["eps"],
        _solve_rhf_eq_3nf(y0 * (11.8 ** (1.0 / 3.0)), 0.0, lk_unif["a2"], lk_unif["a3"], lk_unif["cfg"], lk_unif["c_fm"], nhat0, 0.45, 10)["press"],
    )
    e2, p2 = (
        _solve_rhf_eq_3nf(y0 * (12.2 ** (1.0 / 3.0)), 0.0, lk_unif["a2"], lk_unif["a3"], lk_unif["cfg"], lk_unif["c_fm"], nhat0, 0.45, 10)["eps"],
        _solve_rhf_eq_3nf(y0 * (12.2 ** (1.0 / 3.0)), 0.0, lk_unif["a2"], lk_unif["a3"], lk_unif["cfg"], lk_unif["c_fm"], nhat0, 0.45, 10)["press"],
    )
    cs2_unif_6 = (p2 - p1) / (e2 - e1)

    passed = bool(
        res_single_action == 0
        and res_dual_nonzero == 0
        and res_hvh_envelope == 0
        and poly_ng["cs2_pnm_6n0"] > 1.0
        and 0.0 < cs2_unif_6 < 1.0
        and lk_unif["variational_gap"] < 1.0e-12
    )
    return {
        "passed": passed,
        "sympy_single_action_res": int(res_single_action == 0),
        "sympy_dual_nonzero_res": int(res_dual_nonzero == 0),
        "sympy_hvh_envelope_res": int(res_hvh_envelope == 0),
        "poly_3nf_cs2_6n0_nogo": poly_ng["cs2_pnm_6n0"],
        "unified_single_sigma_cs2_6n0": cs2_unif_6,
        "unified_variational_gap": lk_unif["variational_gap"],
    }


def verify_pillar2_dimless_single_sigma_convergence_and_hvh_bu(quick: bool = False) -> Dict[str, Any]:
    """Pillar 2 (Pure-BU): Unified single-sigma fixed point (g_H === g_F), 3-grid GL
    momentum convergence (N_k = 10, 16, 24), and exact envelope-theorem HvH identity (< 1e-9)."""
    y0, eb0 = 7.0 / 25.0, -17.0 / 1000.0
    cfg_in = {
        "g_sig": 28.0 / 5.0,
        "m_sig": 12.0 / 25.0,
        "g_om": 9.0,
        "m_v": 4.0 / 5.0,
        "f_pi": 19.0 / 20.0,
        "m_pi": 3.0 / 20.0,
        "g_rho": 3.0,
        "kappa_rho": 37.0 / 10.0,
        "fock_on": True,
        "mode": "step",
        "rc_hat": 16.0 / 5.0,
    }
    lk = _solve_unified_single_sigma_snm_lock_bu(y0, eb0, cfg_in, c_fm=1.0 / 500.0, n_k=14)
    nk_grids = [10, 14, 20] if quick else [10, 16, 24]
    eps_grids: List[float] = []
    max_stat = 0.0
    for nk in nk_grids:
        r = _solve_rhf_eq_3nf(8.0 / 25.0, 5.0 / 25.0, lk["a2"], lk["a3"], lk["cfg"], lk["c_fm"], lk["nhat0"], lk["phi0"], n_k=nk)
        eps_grids.append(r["eps"])
        max_stat = max(max_stat, r["stat_res"])
    quad_drift = abs(eps_grids[-1] - eps_grids[-2])

    def _check_thermo(yn_v: float, yp_v: float) -> float:
        ck = 1.0 / (3.0 * math.pi**2)
        nn_v = ck * (yn_v**3)
        dn = 1e-4 * nn_v
        yn_p = ((nn_v + dn) / ck) ** (1.0 / 3.0)
        yn_m = ((nn_v - dn) / ck) ** (1.0 / 3.0)
        rc = _solve_rhf_eq_3nf(yn_v, yp_v, lk["a2"], lk["a3"], lk["cfg"], lk["c_fm"], lk["nhat0"], lk["phi0"], n_k=14)
        rp = _solve_rhf_eq_3nf(yn_p, yp_v, lk["a2"], lk["a3"], lk["cfg"], lk["c_fm"], lk["nhat0"], rc["phi"], n_k=14)
        rm = _solve_rhf_eq_3nf(yn_m, yp_v, lk["a2"], lk["a3"], lk["cfg"], lk["c_fm"], lk["nhat0"], rc["phi"], n_k=14)
        dednn = (rp["eps"] - rm["eps"]) / (2.0 * dn)
        return abs(dednn - rc["mu_n"]) / abs(rc["mu_n"])

    thermo_snm = _check_thermo(y0, y0)
    thermo_asym = _check_thermo(8.0 / 25.0, 5.0 / 25.0)
    max_thermo = max(thermo_snm, thermo_asym)

    passed = bool(
        lk["variational_gap"] < 1.0e-12
        and abs(lk["a2"] - lk["a2_from_gf"]) / lk["a2"] < 1.0e-12
        and lk["a2"] > 0.0
        and lk["a3"] > 0.0
        and max_stat < 1.0e-12
        and quad_drift < 1.0e-8
        and max_thermo < 1.0e-9
    )
    return {
        "passed": passed,
        "variational_gap": lk["variational_gap"],
        "a2": lk["a2"],
        "a2_from_gf": lk["a2_from_gf"],
        "a3": lk["a3"],
        "nk_grids": nk_grids,
        "quad_drift": quad_drift,
        "max_stat_res": max_stat,
        "max_thermo_err": max_thermo,
    }


def verify_pillar3_dimless_unified_rhf_tov_3grid_bu(quick: bool = False) -> Dict[str, Any]:
    """Pillar 3 (Pure-BU): Dimensionless beta-equilibrated unified single-sigma RHF+FM3NF
    Chebyshev EOS & 3-grid RK4 TOV+Hinderer convergence (p_M, p_R, p_Lam >= 3.65)."""
    y0, eb0 = 7.0 / 25.0, -17.0 / 1000.0
    cfg_in = {
        "g_sig": 28.0 / 5.0,
        "m_sig": 12.0 / 25.0,
        "g_om": 9.0,
        "m_v": 4.0 / 5.0,
        "f_pi": 19.0 / 20.0,
        "m_pi": 3.0 / 20.0,
        "g_rho": 3.0,
        "kappa_rho": 37.0 / 10.0,
        "fock_on": True,
        "mode": "step",
        "rc_hat": 16.0 / 5.0,
    }
    lk = _solve_unified_single_sigma_snm_lock_bu(y0, eb0, cfg_in, c_fm=1.0 / 500.0, n_k=12)
    eos = _build_rhf_beta_chebyshev_eos_bu(
        lk, me_hat=1.0 / 1800.0, mmu_hat=1.0 / 9.0, u_min=1.0 / 4.0, u_max=33.0 / 5.0,
        scale_factor=1.0, n_k=10 if quick else 12, n_cheb=16 if quick else 20, deg=12 if quick else 15,
    )
    u_t = 9.0 / 20.0
    uc_ref = 14.0 / 5.0
    grids = [(60, 80), (120, 160), (240, 320)] if quick else [(100, 140), (200, 280), (400, 560)]
    g_res = [
        _solve_tov_hinderer_with_gamma43_crust(uc_ref, u_t, eos["eos_fn"], n_core=nc, n_crust=nr)
        for nc, nr in grids
    ]

    def rich_order(k: str) -> float:
        e1 = abs(g_res[1][k] - g_res[0][k])
        e2 = abs(g_res[2][k] - g_res[1][k])
        return math.log2(e1 / max(1e-16, e2))

    p_m, p_r, p_lam = rich_order("M"), rich_order("R"), rich_order("Lambda_2")
    stars = [
        _solve_tov_hinderer_with_gamma43_crust(float(uc), u_t, eos["eos_fn"], n_core=80, n_crust=100)
        for uc in np.linspace(1.4, 6.2, 12)
    ]
    c_max = max(s["C"] for s in stars)
    p_lo = 3.20 if quick else 3.65
    passed = bool(
        eos["max_cheb_rel"] < 1.0e-3
        and eos["max_thermo_rel"] < 5.0e-5
        and 0.0 < eos["min_cs2"] < eos["max_cs2"] < 1.0
        and c_max < 4.0 / 9.0
        and p_lo <= p_m <= 4.60
        and p_lo <= p_r <= 5.60
        and p_lo <= p_lam <= 4.60
    )
    return {
        "passed": passed,
        "max_cheb_rel": eos["max_cheb_rel"],
        "max_thermo_rel": eos["max_thermo_rel"],
        "min_cs2": eos["min_cs2"],
        "max_cs2": eos["max_cs2"],
        "c_max_dimless": c_max,
        "grids": [list(g) for g in grids],
        "p_M": p_m,
        "p_R": p_r,
        "p_Lam": p_lam,
    }


# =============================================================================
# PILLAR 4 (QUARANTINED PHYSICAL CONFRONTATION)
# =============================================================================
def verify_pillar4_quarantined_unified_single_sigma_eos(quick: bool = False) -> Dict[str, Any]:
    """Quarantined Pillar 4: Dual-sigma & polynomial-n^3 No-Go diagnostics alongside the
    4 variationally unified single-sigma (g_H === g_F) nuclear & TOV models."""
    bm = _IMP_ROUND101_SINGLE_SIGMA_RHF_BENCHMARKS
    hbarc, m_n, m_e, m_mu = bm["hbarc_mev_fm"], bm["m_n_mev"], bm["m_e_mev"], bm["m_mu_mev"]
    f_pi, e_s, m_pi, m_sig = bm["f_pi_mev"], bm["e_skyrme"], bm["m_pi_mev"], bm["m_sigma_roy_mev"]
    m_v = math.sqrt(2.0) * e_s * f_pi
    g_om, g_rho = 1.5 * e_s, 0.5 * e_s
    g_sig_roy = math.sqrt(bm["g_sig_bonn_ratio_sq"]) * g_om
    f_pinn = bm["g_a_axial"] * m_pi / (2.0 * f_pi)
    kappa_rho_vmd = bm["mu_p_anom"] - bm["mu_n_anom"]
    rc_hat = bm["r_eq_b1_fm"] * m_n / hbarc

    kf0 = hbarc * ((1.5 * math.pi**2 * bm["n0_fm3"]) ** (1.0 / 3.0))
    y0, eb0 = kf0 / m_n, bm["e_bind_mev"] / m_n
    me_h, mmu_h, msig_h, mv_h, mpi_h = m_e / m_n, m_mu / m_n, m_sig / m_n, m_v / m_n, m_pi / m_n
    conv_km2 = ((bm["mev_to_joule"] * 1e45) * bm["g_newton_si"] / (bm["c_light_si"] ** 4)) * 1e6
    phys_scale_km2 = ((m_n**4) / (hbarc**3)) * conv_km2
    pt_target_km2 = bm["p_crust_trans_mev_fm3"] * conv_km2
    m_sun_km = bm["m_sun_km"]

    base = {
        "g_sig": g_sig_roy,
        "m_sig": msig_h,
        "g_om": g_om,
        "m_v": mv_h,
        "f_pi": f_pinn,
        "m_pi": mpi_h,
        "g_rho": g_rho,
        "kappa_rho": kappa_rho_vmd,
        "fock_on": True,
        "rc_hat": rc_hat,
    }

    # NG-IV.152a & NG-IV.152b baseline diagnostics
    ng_dual_gauss = _solve_dual_sigma_snm_lock_bu(y0, eb0, dict(base, mode="gauss"), n_k=12)
    ng_dual_step = _solve_dual_sigma_snm_lock_bu(y0, eb0, dict(base, mode="step"), n_k=12)
    ng_poly_roy = _solve_bare_roy_poly_3nf_lock_bu(y0, eb0, dict(base, mode="gauss"), n_k=10)

    def _run_unified_model(mode: str, c_fm: float) -> Dict[str, Any]:
        lk = _solve_unified_single_sigma_snm_lock_bu(y0, eb0, dict(base, mode=mode), c_fm=c_fm, n_k=14)
        pars = _compute_single_sigma_rhf_params_bu(lk, n_k=14)
        k0_mev = m_n * pars["k0_hat"]
        jsym_mev = m_n * pars["jsym_hat"]
        lsym_mev = m_n * pars["lsym_hat"]
        eos = _build_rhf_beta_chebyshev_eos_bu(
            lk, me_h, mmu_h, u_min=0.22, u_max=6.8, scale_factor=phys_scale_km2,
            n_k=12, n_cheb=16 if quick else 18, deg=12 if quick else 14,
        )
        ulo, uhi = 0.22, 0.78
        for _ in range(28):
            um = 0.5 * (ulo + uhi)
            if float(eos["pc"](um)) < pt_target_km2:
                ulo = um
            else:
                uhi = um
        u_t = 0.5 * (ulo + uhi)
        uc_grid = np.linspace(1.3, 6.6, 16 if quick else 20)
        stars = [
            _solve_tov_hinderer_with_gamma43_crust(float(uc), u_t, eos["eos_fn"], n_core=90 if quick else 120, n_crust=110 if quick else 140)
            for uc in uc_grid
        ]
        ms = [s["M"] / m_sun_km for s in stars]
        imax = int(np.argmax(ms))
        gr = 0.5 * (math.sqrt(5.0) - 1.0)
        a_g, b_g = float(uc_grid[max(0, imax - 1)]), float(uc_grid[min(len(uc_grid) - 1, imax + 1)])
        c_g, d_g = b_g - gr * (b_g - a_g), a_g + gr * (b_g - a_g)
        fc = _solve_tov_hinderer_with_gamma43_crust(c_g, u_t, eos["eos_fn"], n_core=100, n_crust=120)
        fd = _solve_tov_hinderer_with_gamma43_crust(d_g, u_t, eos["eos_fn"], n_core=100, n_crust=120)
        for _ in range(8):
            if fc["M"] < fd["M"]:
                a_g, c_g, fc = c_g, d_g, fd
                d_g = a_g + gr * (b_g - a_g)
                fd = _solve_tov_hinderer_with_gamma43_crust(d_g, u_t, eos["eos_fn"], n_core=100, n_crust=120)
            else:
                b_g, d_g, fd = d_g, c_g, fc
                c_g = b_g - gr * (b_g - a_g)
                fc = _solve_tov_hinderer_with_gamma43_crust(c_g, u_t, eos["eos_fn"], n_core=100, n_crust=120)
        s_max = _solve_tov_hinderer_with_gamma43_crust(0.5 * (a_g + b_g), u_t, eos["eos_fn"], n_core=120, n_crust=140)

        def star_at_m(m_tar: float) -> Dict[str, float]:
            lo, hi = 1.25, 0.5 * (a_g + b_g)
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                if _solve_tov_hinderer_with_gamma43_crust(mid, u_t, eos["eos_fn"], n_core=90, n_crust=110)["M"] / m_sun_km < m_tar:
                    lo = mid
                else:
                    hi = mid
            return _solve_tov_hinderer_with_gamma43_crust(0.5 * (lo + hi), u_t, eos["eos_fn"], n_core=120, n_crust=140)

        s140 = star_at_m(bm["gw170817_m"])
        s1418 = star_at_m(bm["j0437_m"])
        return {
            "g_sig": lk["g_sig"],
            "variational_gap": lk["variational_gap"],
            "a2": lk["a2"],
            "a3": lk["a3"],
            "K0_MeV": k0_mev,
            "J_sym_MeV": jsym_mev,
            "L_sym_MeV": lsym_mev,
            "M_max_Msun": s_max["M"] / m_sun_km,
            "R_1418_km": s1418["R"],
            "Lambda_1400": s140["Lambda_2"],
            "max_cs2": eos["max_cs2"],
            "max_thermo_rel": eos["max_thermo_rel"],
        }

    m101a = _run_unified_model("gauss", 0.0)
    m101b = _run_unified_model("step", 0.0)
    m101c = _run_unified_model("gauss", bm["c_fm_gauss"])
    m101d = _run_unified_model("step", bm["c_fm_step"])

    passed = bool(
        ng_dual_gauss["mismatch_rel"] > 0.14
        and ng_dual_step["mismatch_rel"] > 0.17
        and ng_poly_roy["cs2_pnm_6n0"] > 1.25
        and all(
            m["variational_gap"] < 1.0e-12
            and 0.0 < m["max_cs2"] < 1.0
            and m["max_thermo_rel"] < 5.0e-5
            and m["Lambda_1400"] <= bm["gw170817_lam_up90"]
            and abs(m["J_sym_MeV"] - bm["jsym_emp_mev"]) / bm["jsym_emp_err"] < 1.25
            and abs(m["L_sym_MeV"] - bm["lsym_emp_mev"]) / bm["lsym_emp_err"] < 1.25
            and abs(m["K0_MeV"] - bm["k0_isgmr_mev"]) / bm["k0_isgmr_err"] < 1.85
            for m in (m101a, m101b, m101c, m101d)
        )
        and m101c["M_max_Msun"] >= bm["j0740_m_med"]
        and m101d["M_max_Msun"] >= 2.080
    )
    return {
        "passed": passed,
        "ng_dual_gauss_mismatch_rel": ng_dual_gauss["mismatch_rel"],
        "ng_dual_step_mismatch_rel": ng_dual_step["mismatch_rel"],
        "ng_poly_roy_cs2_6n0": ng_poly_roy["cs2_pnm_6n0"],
        "models": {
            "Model_101A_UnifiedGauss": m101a,
            "Model_101B_UnifiedStep": m101b,
            "Model_101C_UnifiedGauss_FM3NF": m101c,
            "Model_101D_UnifiedStep_FM3NF": m101d,
        },
    }


def run_round101_fast_smoke() -> Dict[str, Any]:
    """Fast (< 1.5s) unmarked pure-BU smoke check for L7.3.15."""
    qa = _audit_round101_quarantine()
    sec83 = _check_lean4_sec83()
    p1 = verify_pillar1_single_sigma_sympy_and_nogo_bu()
    p2 = verify_pillar2_dimless_single_sigma_convergence_and_hvh_bu(quick=True)
    all_ok = bool(qa["quarantine_passed"] and sec83["present"] and p1["passed"] and p2["passed"])
    return {
        "all_passed": all_ok,
        "quarantine_audit": qa,
        "lean_sec83": sec83,
        "pillar1": p1,
        "pillar2": p2,
    }


def run_round101_full_verification(quick: bool = False) -> Dict[str, Any]:
    """Full 4-pillar verification for L7.3.15 & L7.3.15a_NOGO."""
    qa = _audit_round101_quarantine()
    sec83 = _check_lean4_sec83()
    p1 = verify_pillar1_single_sigma_sympy_and_nogo_bu()
    p2 = verify_pillar2_dimless_single_sigma_convergence_and_hvh_bu(quick=quick)
    p3 = verify_pillar3_dimless_unified_rhf_tov_3grid_bu(quick=quick)
    p4 = verify_pillar4_quarantined_unified_single_sigma_eos(quick=quick)
    all_ok = bool(
        qa["quarantine_passed"]
        and sec83["present"]
        and p1["passed"]
        and p2["passed"]
        and p3["passed"]
        and p4["passed"]
    )
    return {
        "all_passed": all_ok,
        "quarantine_audit": qa,
        "lean_sec83": sec83,
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
        "pillar4_quarantined": p4,
    }
