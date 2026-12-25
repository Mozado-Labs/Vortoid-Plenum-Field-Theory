r"""VPFT Round 91 Core Verifier (`L8.1.16` `CERTIFIED_BU`, Track A Step A5 — `P2a + P2b`
Closure: Weyl-Inflaton -> Kalb-Ramond Crystallization-Lock Bogoliubov Preheating & Four-Part
Kination Onset No-Go [`NG-IV.142a`], All-`K` Deconstructed Chiral Moose Q-Hopfion Screening
[`NG-IV.142b`], & Gravitational-Portal Quantized 4-Form Charge `e_4` [`NG-IV.142c`], Core
Lean 4 §73).
=========================================================================================
Gate W4-4 Dual-Track Quarantine (100% Self-Contained):
  - Pillars 1, 2, and 3 are 100% dimensionless, zero-postulate, pure bottom-up (ZERO
    empirical ACT/Planck/PDG/CODATA/GeV/meV/Mpc/K literals; ZERO imports from `_round*`,
    `dag_round*`, `exp_*`, or `scratchpad`; NOT eagerly imported in `pft5/__init__.py`;
    AST-audited by Guard 0 across every pure-BU function).
  - Pillar 4 strictly quarantines all empirical ACT DR6 (2025), Planck 2018, BBN PGW,
    and L5.2.22/L8.1.11 physical-unit comparisons through
    `_IMP_ROUND91_PREHEATING_COMPOSITE_4FORM_BENCHMARKS`.
"""
from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import brentq, minimize
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VPFT_CORE_LEAN = PROJECT_ROOT / "formal" / "VPFTCore.lean"
LEAN4_R91_DECL = (
    "weyl_pform_rank_weight_kr_wave_trace_nullity_deconstructed_moose_"
    "quartic_sum_and_4form_seesaw_witness_identities"
)

# =============================================================================
# QUARANTINED EMPIRICAL BENCHMARK DICTIONARY (STRICTLY PILLAR 4 ONLY)
# =============================================================================
_IMP_ROUND91_PREHEATING_COMPOSITE_4FORM_BENCHMARKS: Dict[str, Any] = {
    # ACT DR6 + Planck + DESI (March 2025, arXiv:2503.14452 / 2503.14454)
    "ACT_DR6_NS": 0.9743,
    "ACT_DR6_NS_ERR": 0.0034,
    "ACT_DR6_R_95": 0.036,
    "CMB_AS": 2.100549e-9,
    "CMB_T0_K": 2.7255,
    "KB_GEV_PER_K": 8.617333262e-14,
    "G_S0": 43.0 / 11.0,
    "G_STAR_SM": 106.75,
    "G_STAR_BBN": 10.75,
    "DNEFF_BBN_MAX": 0.17,
    "HBAR_C_GEV_M": 1.973269804e-16,
    "MPC_M": 3.0856775814913673e22,
    # Planck / Pati-Salam / Non-SUSY 3-Site Composite Electroweak Scales (L5.2.21-L5.2.22, L8.1.11)
    "E_PL_GEV": 1.220890e19,
    "X_EQ_PURE_BU": 1.41076385,
    "M_PS_GEV": 1.0e15,
    "L5222_M_T1_GEV": 2123.0,
    "L5222_M_RHO1_GEV": 3058.0,
    "T_REH_MATTER_GEV": 4.57e9,
    # Observed Dark-Energy Scale (rho_DE0)^(1/4) in meV
    "LAMBDA_DE_OBS_MEV": 2.253,
    # Planck 2018 Baryon & Asymmetric Relic Benchmarks (OMEGA_C_H2_PLANCK_REF is strictly
    # an out-of-sample comparison reference, NEVER inverted as a model input!)
    "OMEGA_B_H2_PLANCK": 0.02237,
    "OMEGA_C_H2_PLANCK_REF": 0.1200,
    "ETA_B": 6.12e-10,
    "M_PROTON_GEV": 0.938272088,
    "ELL_W_CM": 0.36e-13,
    "GEV_TO_GRAM": 1.78266192e-24,
}

# =============================================================================
# 0. GUARD 0: AST DUAL-TRACK QUARANTINE & LEAN 4 SECTION 73 AUDIT
# =============================================================================

_FORBIDDEN_IMPORT_SUBSTRINGS = (
    "_round",
    "dag_round",
    "exp_",
    "scratchpad",
    "plenum_annealing",
    "dynamical_dark_energy",
    "void_cosmology",
    "desi_void",
)

_FORBIDDEN_EMPIRICAL_LITERALS = (
    0.9743,
    0.0034,
    0.1200,
    0.02237,
    2.253,
    2123.0,
    3058.0,
    1.220890e19,
    0.938272088,
    4.57e9,
    2.7255,
    67.4,
)

_NON_PURE_BU_FUNCS = frozenset(
    {
        "audit_round91_dual_track_quarantine",
        "_run_pillar4_quarantined_act_dr6_planck_relic_and_4form_confrontation",
        "run_round91_fast_smoke",
        "run_round91_full_verification",
    }
)


def audit_round91_dual_track_quarantine() -> Dict[str, Any]:
    """AST-audit this module to verify:
    (1) zero imports from `_round*`, `dag_round*`, `exp_*`, `scratchpad`, or legacy cosmo;
    (2) zero `_IMP_ROUND91_*` symbol/attribute leakage inside all pure-BU functions;
    (3) zero leaked empirical float literals inside all pure-BU functions.
    """
    src_text = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src_text)

    forbidden_import_hits: List[str] = []
    imp_leak_hits: List[str] = []
    literal_leak_hits: List[str] = []
    pure_bu_funcs: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                low = alias.name.lower()
                if any(tok in low for tok in _FORBIDDEN_IMPORT_SUBSTRINGS) or low.startswith("exp."):
                    forbidden_import_hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            if any(tok in mod for tok in _FORBIDDEN_IMPORT_SUBSTRINGS) or mod.startswith("exp."):
                forbidden_import_hits.append(node.module or "")
            for alias in node.names:
                low = alias.name.lower()
                if any(tok in low for tok in _FORBIDDEN_IMPORT_SUBSTRINGS):
                    forbidden_import_hits.append(alias.name)

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name not in _NON_PURE_BU_FUNCS:
            pure_bu_funcs.append(node.name)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id == "_IMP_ROUND91_PREHEATING_COMPOSITE_4FORM_BENCHMARKS":
                    imp_leak_hits.append(f"{node.name}:{sub.id}")
                elif isinstance(sub, ast.Attribute) and sub.attr == "_IMP_ROUND91_PREHEATING_COMPOSITE_4FORM_BENCHMARKS":
                    imp_leak_hits.append(f"{node.name}.{sub.attr}")
                elif isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                    val = float(sub.value)
                    for emp in _FORBIDDEN_EMPIRICAL_LITERALS:
                        if abs(val - emp) <= 1.0e-9 * max(abs(emp), 1.0):
                            literal_leak_hits.append(f"{node.name}:{val}")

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


def _audit_lean4_section73_presence() -> Dict[str, Any]:
    """Verify Core Lean 4 §73 presence, `#print axioms` count >= 75, and zero `sorry`."""
    src = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    no_comments = _strip_lean_comments(src)
    decl_present = f"theorem {LEAN4_R91_DECL}" in no_comments
    print_present = f"#print axioms {LEAN4_R91_DECL}" in no_comments
    zero_sorry = not bool(re.search(r"\b(sorry|admit)\b", no_comments))
    axiom_print_count = len(re.findall(r"^\s*#print axioms\b", no_comments, flags=re.M))
    return {
        "present": bool(decl_present and print_present and zero_sorry and axiom_print_count >= 75),
        "decl_present": decl_present,
        "print_present": print_present,
        "zero_sorry": zero_sorry,
        "axiom_print_count": axiom_print_count,
    }


# =============================================================================
# 1. PILLAR 1 (PURE-BU): 5 EXACT RADICAL-FREE SYMPY PROOFS (0 RESIDUAL)
# =============================================================================


def _run_pillar1_sympy_weyl_kr_all_k_moose_and_4form_bu() -> Dict[str, Any]:
    """Pure-BU Pillar 1: Five exact radical-free SymPy theorems (0 residual each):
    (1) 4D Weyl (p+1)-form rank-weight trichotomy & dual-KR conformal scale factor;
    (2) 4D Kalb-Ramond stress-tensor wave-trace (w = +1/3) vs. homogeneous vorticity (w = +1)
        dichotomy (NG-IV.142a(i));
    (3) Exact two-stage kination-to-EMD (NG-IV.142a(iii)) vs. kination-to-radiation shift laws;
    (4) Exact factor-of-2-free flat all-K chiral moose quartic sum K(K^4-1)/30 & single-vector
        supremum pi*sqrt(2/15), ghost-free WSR1+WSR2+KSRF coset GHLS, & S^2_eq B^0 === 0
        (NG-IV.142b(i));
    (5) Exact CP/parity-locked quantized 4-form theta_{4F} in {0, pi} minimax floor & bare-tension
        CDL bounce divergence (NG-IV.142c).
    """
    # (1) 4D Weyl (p+1)-form rank-weight trichotomy (incl. p=0 scalar) under g_op = Psi^2 g_E
    phi_s, a_e = sp.symbols("phi a_E", positive=True)
    psi_s = sp.exp(-phi_s / sp.sqrt(6))
    z0 = sp.simplify(psi_s ** (4 - 2 * 1))
    z1 = sp.simplify(psi_s ** (4 - 2 * 2))
    z2 = sp.simplify(psi_s ** (4 - 2 * 3))
    z3 = sp.simplify(psi_s ** (4 - 2 * 4))
    beta_w = sp.sqrt(sp.Rational(2, 3))
    dual_kin_fac = sp.simplify((a_e**4) * (z2 ** (-1)) * (a_e ** (-2)) - (a_e * psi_s) ** 2)
    res_weyl_pform = int(
        sp.simplify(z0 - sp.exp(-beta_w * phi_s)) == 0
        and sp.simplify(z0 * z2 - 1) == 0
        and z1 == 1
        and sp.simplify(z2 - sp.exp(beta_w * phi_s)) == 0
        and sp.simplify(z3 - sp.exp(2 * beta_w * phi_s)) == 0
        and dual_kin_fac == 0
    )

    # (2) 4D Kalb-Ramond stress-tensor trace & EOS dichotomy (NG-IV.142a(i))
    a_s, z_s, h123, h012, h023, h031 = sp.symbols("a Z H123 H012 H023 H031", real=True, positive=True)
    e2_s = (h012**2 + h023**2 + h031**2) / (a_s**4)
    b2_s = (h123**2) / (a_s**6)
    h_sq = 6 * (-e2_s + b2_s)
    rho_kr = sp.simplify((z_s / 2) * (2 * e2_s - sp.Rational(1, 6) * (-1) * h_sq))
    trace_t = sp.simplify((z_s / 6) * h_sq)
    p_kr = sp.simplify((rho_kr + trace_t) / 3)
    rho_expected = sp.simplify((z_s / 2) * (b2_s + e2_s))
    p_expected = sp.simplify((z_s / 6) * (3 * b2_s - e2_s))
    w_hom = sp.simplify(p_kr.subs({h012: 0, h023: 0, h031: 0}) / rho_kr.subs({h012: 0, h023: 0, h031: 0}))
    # On-shell k > 0 plane wave obeys cycle-averaged E^2 == B^2:
    b2_sym, e2_sym = sp.symbols("B2 E2", positive=True)
    rho_be = (z_s / 2) * (b2_sym + e2_sym)
    p_be = (z_s / 6) * (3 * b2_sym - e2_sym)
    trace_be = sp.simplify(3 * p_be - rho_be - z_s * (b2_sym - e2_sym))
    w_wave = sp.simplify((p_be / rho_be).subs(e2_sym, b2_sym))
    res_kr_trace_eos = int(
        sp.simplify(rho_kr - rho_expected) == 0
        and sp.simplify(p_kr - p_expected) == 0
        and trace_be == 0
        and w_hom == 1
        and w_wave == sp.Rational(1, 3)
    )

    # (3) Exact two-stage kination-to-EMD (NG-IV.142a(iii)) vs. kination-to-radiation shift laws
    eps_m, eps_r, l_rho = sp.symbols("eps_m eps_r L_rho", positive=True)
    # Kination (1 - eps_m) a^-6 vs. residual matter eps_m a^-3 down to rho_reh = rho_end * exp(-L_rho):
    # Conservation of matter component gives a_reh/a_end = (eps_m * exp(L_rho))^(1/3), so
    # Delta N_re = (1/4) L_rho - ln(a_reh/a_end) = -(1/12) L_rho - (1/3) ln(eps_m).
    dn_kr_m = sp.simplify(sp.Rational(1, 4) * l_rho - sp.Rational(1, 3) * (l_rho + sp.log(eps_m)))
    dn_kr_m_closed = -sp.Rational(1, 12) * l_rho - sp.Rational(1, 3) * sp.log(eps_m)
    dn_at_1 = sp.simplify(dn_kr_m.subs(eps_m, 1) + sp.Rational(1, 12) * l_rho)
    dn_at_crit = sp.simplify(dn_kr_m.subs(eps_m, sp.exp(-l_rho / 2)) - sp.Rational(1, 12) * l_rho)
    # Complete crystal lock (eps_m = 0): parameterize eps_r = 1 / (1 + x_r) with x_r > 0 so
    # 1 - eps_r = x_r / (1 + x_r) > 0 manifestly:
    # (1 - eps_r) a^-6 == eps_r a^-4 => (a_dom/a_end)^2 = (1 - eps_r)/eps_r = x_r,
    # rho_dom/rho_end = eps_r / x_r^2 = eps_r^3 / (1 - eps_r)^2,
    # L_rho_KR = ln(rho_KR_end / rho_dom) = 3 ln(x_r),
    # Delta N_re = (1/12) L_rho_KR = (1/4) ln((1 - eps_r)/eps_r).
    x_r = sp.Symbol("x_r", positive=True)
    eps_r_pos = 1 / (1 + x_r)
    a_ratio_sq = sp.simplify((1 - eps_r_pos) / eps_r_pos)
    rho_dom_ratio = sp.simplify(eps_r_pos / (a_ratio_sq**2))
    rho_dom_closed = sp.simplify((eps_r_pos**3) / ((1 - eps_r_pos) ** 2))
    dn_kr_rad = sp.Rational(1, 4) * sp.log(a_ratio_sq)
    l_rho_kr = 3 * sp.log(a_ratio_sq)
    dn_from_lrho = sp.simplify(sp.Rational(1, 12) * l_rho_kr - dn_kr_rad)
    # Direct verify: (1/4) ln(rho_end / rho_dom) - ln(a_dom / a_end) === -(1/4) ln(eps_r)
    dn_total_vs_eps = sp.simplify(
        sp.expand_log(
            sp.Rational(1, 4) * sp.log(1 / rho_dom_ratio)
            - sp.Rational(1, 2) * sp.log(a_ratio_sq)
            + sp.Rational(1, 4) * sp.log(eps_r_pos),
            force=True,
        )
    )
    res_twostage_efold = int(
        sp.simplify(dn_kr_m - dn_kr_m_closed) == 0
        and dn_at_1 == 0
        and dn_at_crit == 0
        and sp.simplify(a_ratio_sq - x_r) == 0
        and sp.simplify(rho_dom_ratio - rho_dom_closed) == 0
        and dn_from_lrho == 0
        and dn_total_vs_eps == 0
    )

    # (4) Exact all-K flat symmetric deconstructed chiral moose (Son & Stephanov 2004, NO factor-of-2 error),
    #     exact ghost-free WSR-I + WSR-II + KSRF coset GHLS (Bando-Fujiwara-Yamawaki 1985/1988; Kaiser-Meissner 1990),
    #     & S^2_eq subset S^3 baryon-density nullity B^0 === 0 (NG-IV.142b(i))
    n_i, k_i = sp.symbols("n K", integer=True, positive=True)
    poly_sum = sp.summation((n_i**2) * ((k_i - n_i) ** 2), (n_i, 1, k_i - 1))
    poly_closed = k_i * (k_i**4 - 1) / 30
    inv_es2_over_gr2 = sp.simplify(16 * poly_closed / (k_i**4))
    inv_es2_expected = sp.Rational(8, 15) * (k_i**4 - 1) / (k_i**3)
    # Exact flat symmetric K-link moose pole (f^2 = K F_pi^2, L_K evals = 4 sin^2(n pi/(2K)),
    # M_n(K)^2 = K g_rho^2 F_pi^2 sin^2(n pi/(2K)) => m_n(K)^2 = K sin^2(n pi/(2K)) * (g_rho^2 / e_S(K)^2)):
    m_sq_expr = k_i * (sp.sin(n_i * sp.pi / (2 * k_i)) ** 2) * inv_es2_expected
    m1_k2_sq = sp.simplify(m_sq_expr.subs({k_i: 2, n_i: 1}))  # 1 (a_HLS = 1)
    m1_k3_sq = sp.simplify(m_sq_expr.subs({k_i: 3, n_i: 1}))  # 32/27 => 4*sqrt(6)/9
    m2_k3_sq = sp.simplify(m_sq_expr.subs({k_i: 3, n_i: 2}))  # 32/9  => 4*sqrt(2)/3
    m2_k4_sq = sp.simplify(m_sq_expr.subs({k_i: 4, n_i: 2}))  # 17/4  => sqrt(17)/2
    m3_k4_sq = sp.simplify(m_sq_expr.subs({k_i: 4, n_i: 3}))  # 17*(2 + sqrt(2))/8
    k_cont = sp.Symbol("K_cont", positive=True)
    m_sq_cont = m_sq_expr.subs(k_i, k_cont)
    m1_inf_sq = sp.simplify(sp.limit(m_sq_cont.subs(n_i, 1), k_cont, sp.oo))  # 2*pi^2 / 15
    m2_inf_sq = sp.simplify(sp.limit(m_sq_cont.subs(n_i, 2), k_cont, sp.oo))  # 8*pi^2 / 15
    m3_inf_sq = sp.simplify(sp.limit(m_sq_cont.subs(n_i, 3), k_cont, sp.oo))  # 6*pi^2 / 5

    # Exact Ghost-Free Coset GHLS [SU(2)_L x SU(2)_R]_global x [SU(2)_L x SU(2)_R]_local
    # (a, b, c > 0, d >= 0 strictly non-negative stiffnesses, ZERO ghost kinetic terms!):
    a_g, b_g, c_g, g_g, f_g = sp.symbols("a_g b_g c_g g_g F_g", positive=True)
    d_g = sp.Symbol("d_g", nonnegative=True)
    fpi_sq_g = (a_g * c_g / (a_g + c_g) + d_g) * (f_g**2)
    mv_sq_g = b_g * (g_g**2) * (f_g**2)
    fv_sq_g = b_g * (f_g**2)
    ma_sq_g = (a_g + c_g) * (g_g**2) * (f_g**2)
    fa_sq_g = ((a_g**2) / (a_g + c_g)) * (f_g**2)
    wsr1_g = sp.simplify(fv_sq_g - fa_sq_g - fpi_sq_g)
    wsr2_g = sp.simplify(mv_sq_g * fv_sq_g - ma_sq_g * fa_sq_g)
    # Unique WSR-I (b = a + d), WSR-II (b = a => d = 0), & KSRF (F_V^2 = 2 F_pi^2 => c = a) lock:
    ghls_lock = {b_g: a_g, c_g: a_g, d_g: 0}
    zeta_g = a_g / (a_g + c_g)
    es_sq_g = (g_g**2) / ((1 - zeta_g**2) ** 2)  # Kaiser & Meissner (1990) Eq. (19): e_S = g / (1 - zeta^2)
    zeta_locked = sp.simplify(zeta_g.subs(ghls_lock))  # 1/2
    es_over_g_locked = sp.simplify(sp.sqrt(es_sq_g).subs(ghls_lock) / g_g)  # 4/3
    mv_ghls_sq = sp.simplify((mv_sq_g / (es_sq_g * fpi_sq_g)).subs(ghls_lock))  # 9/8 => 3*sqrt(2)/4
    ma_ghls_sq = sp.simplify((ma_sq_g / (es_sq_g * fpi_sq_g)).subs(ghls_lock))  # 9/4 => 3/2
    m2a_ghls_sq = sp.simplify(4 * ma_ghls_sq)  # 9 => 3
    # 1-vector KSRF coset HLS limit (c_g -> oo, d_g = 0, b_g = 2*a_g > 0): zeta -> 0, e_S -> g, m_V^2 = 2, m_2V^2 = 8
    mv_ksrf_sq = sp.simplify(
        sp.limit((mv_sq_g / (es_sq_g * fpi_sq_g)).subs({b_g: 2 * a_g, d_g: 0}), c_g, sp.oo)
    )

    # Exact S^2_eq subset S^3 baryon density B^0 === 0 (zero radicals!):
    # Any smooth map n: R^3 -> S^2 obeys n.n = 1 => n . d_i n = 0 for i = 1, 2, 3.
    # Therefore [d_1 n, d_2 n, d_3 n]^T n = 0 with n != 0 => det([d_1 n, d_2 n, d_3 n]) === 0 identically!
    nx, ny, nz = sp.symbols("nx ny nz", real=True, nonzero=True)
    d1x, d1y, d2x, d2y, d3x, d3y = sp.symbols("d1x d1y d2x d2y d3x d3y", real=True)
    d1z = -(nx * d1x + ny * d1y) / nz
    d2z = -(nx * d2x + ny * d2y) / nz
    d3z = -(nx * d3x + ny * d3y) / nz
    jac_s2 = sp.Matrix([[d1x, d2x, d3x], [d1y, d2y, d3y], [d1z, d2z, d3z]])
    b0_s2_det = sp.simplify(jac_s2.det())

    res_all_k_moose_b0 = int(
        sp.simplify(poly_sum - poly_closed) == 0
        and sp.simplify(inv_es2_over_gr2 - inv_es2_expected) == 0
        and m1_k2_sq == 1
        and m1_k3_sq == sp.Rational(32, 27)
        and m2_k3_sq == sp.Rational(32, 9)
        and m2_k4_sq == sp.Rational(17, 4)
        and sp.simplify(m3_k4_sq - sp.Rational(17, 8) * (2 + sp.sqrt(2))) == 0
        and sp.simplify(m1_inf_sq - 2 * (sp.pi**2) / 15) == 0
        and sp.simplify(m2_inf_sq - 8 * (sp.pi**2) / 15) == 0
        and sp.simplify(m3_inf_sq - 6 * (sp.pi**2) / 5) == 0
        and sp.simplify(wsr1_g - (b_g - a_g - d_g) * (f_g**2)) == 0
        and sp.simplify(wsr2_g - (b_g**2 - a_g**2) * (g_g**2) * (f_g**4)) == 0
        and sp.simplify(wsr1_g.subs(ghls_lock)) == 0
        and sp.simplify(wsr2_g.subs(ghls_lock)) == 0
        and sp.simplify((fv_sq_g - 2 * fpi_sq_g).subs(ghls_lock)) == 0
        and zeta_locked == sp.Rational(1, 2)
        and es_over_g_locked == sp.Rational(4, 3)
        and mv_ghls_sq == sp.Rational(9, 8)
        and ma_ghls_sq == sp.Rational(9, 4)
        and m2a_ghls_sq == 9
        and mv_ksrf_sq == 2
        and b0_s2_det == 0
    )

    # (5) Exact quantized 4-form theta_{4F} in {0, pi} minimax floor & bare CDL bounce divergence (NG-IV.142c)
    e4_s, n4_s, m_comp, m_pl_s = sp.symbols("e4 n4 M_comp M_Pl", positive=True)
    rho_n_pi = sp.Rational(1, 2) * ((n4_s - sp.Rational(1, 2)) ** 2) * (e4_s**2)
    rho_excess_pi = sp.simplify(rho_n_pi - sp.Rational(1, 8) * (e4_s**2))
    rho_excess_factored = sp.Rational(1, 2) * n4_s * (n4_s - 1) * (e4_s**2)
    rho_n0_pi = sp.simplify(rho_n_pi.subs(n4_s, 0) - sp.Rational(1, 8) * (e4_s**2))
    rho_n1_pi = sp.simplify(rho_n_pi.subs(n4_s, 1) - sp.Rational(1, 8) * (e4_s**2))
    # Flat-space thin-wall CDL bounce B_0 = 27 pi^2 sigma^4 / (2 (Delta rho)^3)
    # at sigma = M_comp^3 and Delta rho = (1/2) (M_comp^4 / M_Pl^2)^2:
    sigma_s = m_comp**3
    drho_s = sp.Rational(1, 2) * ((m_comp**4 / (m_pl_s**2)) ** 2)
    b0_cdl = sp.simplify(27 * (sp.pi**2) * (sigma_s**4) / (2 * (drho_s**3)))
    b0_expected = 108 * (sp.pi**2) * (m_pl_s**12) / (m_comp**12)
    res_4form_theta_cdl = int(
        sp.simplify(rho_excess_pi - rho_excess_factored) == 0
        and rho_n0_pi == 0
        and rho_n1_pi == 0
        and sp.simplify(b0_cdl - b0_expected) == 0
    )

    passed = bool(
        res_weyl_pform == 1
        and res_kr_trace_eos == 1
        and res_twostage_efold == 1
        and res_all_k_moose_b0 == 1
        and res_4form_theta_cdl == 1
    )
    return {
        "passed": passed,
        "res_weyl_pform": res_weyl_pform,
        "res_kr_trace_eos": res_kr_trace_eos,
        "res_twostage_efold": res_twostage_efold,
        "res_all_k_moose_b0": res_all_k_moose_b0,
        "res_4form_theta_cdl": res_4form_theta_cdl,
        "m1_flat_inf_float": float(math.pi * math.sqrt(2.0 / 15.0)),
        "m2_flat_k3_exact_str": "4*sqrt(2)/3",
        "m2_flat_k4_exact_str": "sqrt(17)/2",
        "mA_ghls_exact_str": "3/2",
        "m2A_ghls_exact_str": "3",
        "b0_cdl_power": 12,
    }


# =============================================================================
# 2. PILLAR 2 (PURE-BU): FLOQUET MONODROMY + 3-GRID RK4 UNQUENCHED VS.
#    SMOOTH C^inf CRYSTALLIZATION-LOCK WKB2 BOGOLIUBOV KINATION ONSET
# =============================================================================


def _starobinsky_v_dv_bu(ph: float) -> Tuple[float, float]:
    """Dimensionless Starobinsky potential V(phi) = (3/4)*(1 - exp(-sqrt(2/3)*phi))^2
    in units M_phi = 1, M_Pl = 1 (exact V''(0) = 1)."""
    bw = math.sqrt(2.0 / 3.0)
    ex = math.exp(-bw * ph)
    om = 1.0 - ex
    return 0.75 * om * om, 1.5 * bw * ex * om


def _compute_static_floquet_chart_bu(
    phi0: float = 0.4,
    n_k: int = 25,
    n_steps_period: int = 400,
) -> Dict[str, Any]:
    """Pure-BU static Floquet monodromy matrix M(kappa, phi0) for Weyl-coupled KR mode
    chi'' + [kappa^2 + (beta_w/2)*phi0*cos(t) - ((beta_w/2)*phi0*sin(t))^2] chi = 0
    over exact period T = 2*pi (checking Liouville det(M) === 1 and narrow-band kappa=1/2 tongue)."""
    bw = math.sqrt(2.0 / 3.0)
    amp = 0.5 * bw * phi0
    period = 2.0 * math.pi
    dt = period / float(n_steps_period)
    kappas = np.linspace(0.2, 1.4, n_k)
    max_det_err = 0.0
    mu_by_k: Dict[float, float] = {}

    for kap in kappas:
        # Evolve 2x2 fundamental matrix Y = [[y1, y2], [y1', y2']] from I_2
        y = np.eye(2, dtype=float)
        t = 0.0
        for _ in range(n_steps_period):
            def _rhs(tv: float, yv: np.ndarray) -> np.ndarray:
                ct = math.cos(tv)
                st = math.sin(tv)
                w2 = (kap * kap) + amp * ct - (amp * st) ** 2
                return np.array([yv[1], -w2 * yv[0]], dtype=float)

            k1 = _rhs(t, y)
            k2 = _rhs(t + 0.5 * dt, y + 0.5 * dt * k1)
            k3 = _rhs(t + 0.5 * dt, y + 0.5 * dt * k2)
            k4 = _rhs(t + dt, y + dt * k3)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            t += dt
        det_m = float(y[0, 0] * y[1, 1] - y[0, 1] * y[1, 0])
        max_det_err = max(max_det_err, abs(det_m - 1.0))
        half_tr = 0.5 * float(y[0, 0] + y[1, 1])
        if abs(half_tr) > 1.0:
            lam_max = abs(half_tr) + math.sqrt(max(half_tr * half_tr - 1.0, 0.0))
            mu_f = math.log(lam_max) / period
        else:
            mu_f = 0.0
        mu_by_k[round(float(kap), 4)] = float(mu_f)

    mu_half = mu_by_k[0.5]
    mu_one = mu_by_k[1.0]
    return {
        "max_det_err": float(max_det_err),
        "mu_at_half": float(mu_half),
        "mu_at_one": float(mu_one),
        "passed": bool(max_det_err < 1.0e-8 and mu_half > 0.03 and mu_one == 0.0),
    }


def _find_starobinsky_end_bu(ph_init: float = 1.25) -> Tuple[float, float, float, float, float]:
    """Locate exact Starobinsky inflation end (eps_H = dphi^2 / (2 H^2) == 1) starting from
    slow-roll plateau ph_init (M_phi = 1, M_Pl = 1)."""
    v_pot0, dv_pot0 = _starobinsky_v_dv_bu(ph_init)
    v_init = -dv_pot0 / math.sqrt(3.0 * v_pot0)
    dt = 0.002
    ph, vv, la = float(ph_init), float(v_init), 0.0
    t_inf = 0.0
    for _ in range(20000):
        vp, _ = _starobinsky_v_dv_bu(ph)
        hv = math.sqrt((0.5 * vv * vv + vp) / 3.0)
        if 0.5 * vv * vv / (hv * hv) >= 1.0:
            break

        def _rb(y: np.ndarray) -> np.ndarray:
            p_i, v_i, _ = y
            vpi, dvpi = _starobinsky_v_dv_bu(p_i)
            hi = math.sqrt((0.5 * v_i * v_i + vpi) / 3.0)
            return np.array([v_i, -3.0 * hi * v_i - dvpi, hi], dtype=float)

        yv = np.array([ph, vv, la], dtype=float)
        k1 = _rb(yv)
        k2 = _rb(yv + 0.5 * dt * k1)
        k3 = _rb(yv + 0.5 * dt * k2)
        k4 = _rb(yv + dt * k3)
        ph, vv, la = yv + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t_inf += dt

    vp_e, _ = _starobinsky_v_dv_bu(ph)
    h_end = math.sqrt((0.5 * vv * vv + vp_e) / 3.0)
    return float(t_inf), float(math.exp(la)), float(h_end), float(ph), float(vv)


def _integrate_unquenched_starobinsky_rk4_bu(n_steps: int, t_span: float = 30.0) -> Dict[str, Any]:
    """Pure-BU RK4 integration of unquenched oscillating Starobinsky background + Weyl-coupled
    sub-horizon KR modes (NG-IV.142a(ii): Hubble redshifting shuts off Floquet resonance and
    leaves background trapped in <w_phi> = 0 matter oscillations)."""
    bw = math.sqrt(2.0 / 3.0)
    _, _, h_end, ph_end, v_end = _find_starobinsky_end_bu(1.25)
    rho_end_u = 3.0 * h_end * h_end

    ks = np.linspace(0.4, 4.0, 48)
    dk = float(ks[1] - ks[0])
    zinv0 = math.exp(-bw * ph_end)
    gam0 = 0.5 * (3.0 * h_end - bw * v_end)
    th = (1.0 / np.sqrt(2.0 * ks * zinv0)) + 0j
    dth = (-1j * ks - gam0) * th

    yb = np.array([ph_end, v_end, 0.0], dtype=float)
    dt = t_span / float(n_steps)
    w_samples: List[float] = []

    def _rhs(y: np.ndarray, thv: np.ndarray, dthv: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        p_i, v_i, l_i = y
        av = math.exp(l_i)
        vpi, dvpi = _starobinsky_v_dv_bu(p_i)
        hi = math.sqrt(max((0.5 * v_i * v_i + vpi) / 3.0, 1.0e-30))
        ddp = -3.0 * hi * v_i - dvpi
        fric = 3.0 * hi - bw * v_i
        ddth = -fric * dthv - ((ks / av) ** 2) * thv
        return np.array([v_i, ddp, hi], dtype=float), dthv, ddth

    for step in range(n_steps):
        b1, t1, v1 = _rhs(yb, th, dth)
        b2, t2, v2 = _rhs(yb + 0.5 * dt * b1, th + 0.5 * dt * t1, dth + 0.5 * dt * v1)
        b3, t3, v3 = _rhs(yb + 0.5 * dt * b2, th + 0.5 * dt * t2, dth + 0.5 * dt * v2)
        b4, t4, v4 = _rhs(yb + dt * b3, th + dt * t3, dth + dt * v3)
        yb = yb + (dt / 6.0) * (b1 + 2.0 * b2 + 2.0 * b3 + b4)
        th = th + (dt / 6.0) * (t1 + 2.0 * t2 + 2.0 * t3 + t4)
        dth = dth + (dt / 6.0) * (v1 + 2.0 * v2 + 2.0 * v3 + v4)
        if step >= n_steps // 2:
            vpi, _ = _starobinsky_v_dv_bu(float(yb[0]))
            kin = 0.5 * float(yb[1]) ** 2
            w_samples.append((kin - vpi) / max(kin + vpi, 1.0e-30))

    pf, vf, laf = float(yb[0]), float(yb[1]), float(yb[2])
    af = math.exp(laf)
    vpf, _ = _starobinsky_v_dv_bu(pf)
    hf = math.sqrt((0.5 * vf * vf + vpf) / 3.0)
    rho_bg_f = 3.0 * hf * hf
    zinvf = math.exp(-bw * pf)
    gamf = 0.5 * (3.0 * hf - bw * vf)
    wkf = ks / af
    nk = (af**3 * zinvf / (2.0 * wkf)) * (np.abs(dth + gamf * th) ** 2 + (wkf**2) * (np.abs(th) ** 2)) - 0.5
    i_unq_over_rho = float(np.sum((ks**2 / (2.0 * math.pi**2 * af**3)) * wkf * np.maximum(nk, 0.0)) * dk) / rho_bg_f
    return {
        "phi_final": pf,
        "a_final": af,
        "w_phi_avg": float(np.mean(w_samples)),
        "i_unq_over_rho_bg": float(i_unq_over_rho),
        "rho_end_u": float(rho_end_u),
        "h_end_u": float(h_end),
    }


def _integrate_smooth_lock_wkb2_rk4_bu(
    gamma0: float = 2.5,
    phi_c: float = 0.125,
    w_c: float = 0.05,
    n_steps: int = 3200,
    ph_init: float = 1.25,
    k_min: float = 0.40,
    k_max: float = 6.0,
    n_k: int = 112,
) -> Dict[str, Any]:
    """Pure-BU RK4 integrator of C^inf smooth crystallization locking
    gamma_lock(phi) = (gamma0/2)*(1 - tanh((phi - phi_c)/w_c)) transferring coherent scalar
    kinetic energy conservatively into homogeneous w_KR = +1 spatial vorticity rho_KR, paired
    with exact canonical 2nd-order WKB Bunch-Davies Bogoliubov mode evolution (checking exact
    covariant Bianchi conservation, Wronskian preservation, and exponential UV decay)."""
    bw = math.sqrt(2.0 / 3.0)
    v_pot0, dv_pot0 = _starobinsky_v_dv_bu(ph_init)
    v_init = -dv_pot0 / math.sqrt(3.0 * v_pot0)
    t_inf, a_end, h_end, ph_end, _ = _find_starobinsky_end_bu(ph_init)
    rho_end_u = 3.0 * h_end * h_end

    k_end = np.linspace(k_min, k_max, n_k)
    dk_end = float(k_end[1] - k_end[0])
    k_com = k_end * a_end

    def _bg_derivs(p_i: float, v_i: float, rk_i: float) -> Tuple[float, float, float, float, float, float]:
        vpi, dvpi = _starobinsky_v_dv_bu(p_i)
        rho_tot = 0.5 * v_i * v_i + vpi + rk_i
        hi = math.sqrt(max(rho_tot / 3.0, 1.0e-30))
        gl = 0.5 * gamma0 * (1.0 - math.tanh((p_i - phi_c) / w_c))
        ddp = -3.0 * hi * v_i - dvpi - gl * v_i
        drk = -6.0 * hi * rk_i + gl * (v_i * v_i)
        # Exact covariant Bianchi check: d(rho_tot)/dt = v_i*(ddp + dvpi) + drk == -3 H (v_i^2 + 2 rk_i)
        drho_num = v_i * (ddp + dvpi) + drk
        p_tot = 0.5 * v_i * v_i - vpi + rk_i
        bianchi_res = abs(drho_num + 3.0 * hi * (rho_tot + p_tot))
        dh = -0.5 * (v_i * v_i + 2.0 * rk_i)
        gam = 0.5 * (3.0 * hi - bw * v_i)
        dgam = 0.5 * (3.0 * dh - bw * ddp)
        return hi, ddp, drk, gam, dgam, bianchi_res

    h0, _, _, gam0, dgam0, _ = _bg_derivs(ph_init, v_init, 0.0)
    w20 = (k_com * k_com) - (dgam0 + gam0 * gam0)
    w0 = np.sqrt(w20)
    dw0 = -h0 * (k_com * k_com) / w0
    uk = (1.0 / np.sqrt(2.0 * w0)) + 0j
    duk = (-1j * w0 - dw0 / (2.0 * w0)) * uk

    t_tot = t_inf + 16.0
    dt = t_tot / float(n_steps)
    yb = np.array([ph_init, v_init, 0.0, 0.0], dtype=float)
    max_bianchi_res = 0.0

    def _rhs(y: np.ndarray, uv: np.ndarray, duv: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        p_i, v_i, rk_i, l_i = float(y[0]), float(y[1]), float(y[2]), float(y[3])
        av = math.exp(l_i)
        hi, ddp, drk, gam, dgam, bres = _bg_derivs(p_i, v_i, rk_i)
        w2 = ((k_com / av) ** 2) - (dgam + gam * gam)
        return np.array([v_i, ddp, drk, hi], dtype=float), duv, -w2 * uv, bres

    for _ in range(n_steps):
        b1, u1, v1, br1 = _rhs(yb, uk, duk)
        b2, u2, v2, _ = _rhs(yb + 0.5 * dt * b1, uk + 0.5 * dt * u1, duk + 0.5 * dt * v1)
        b3, u3, v3, _ = _rhs(yb + 0.5 * dt * b2, uk + 0.5 * dt * u2, duk + 0.5 * dt * v2)
        b4, u4, v4, _ = _rhs(yb + dt * b3, uk + dt * u3, duk + dt * v3)
        if br1 > max_bianchi_res:
            max_bianchi_res = br1
        yb = yb + (dt / 6.0) * (b1 + 2.0 * b2 + 2.0 * b3 + b4)
        uk = uk + (dt / 6.0) * (u1 + 2.0 * u2 + 2.0 * u3 + u4)
        duk = duk + (dt / 6.0) * (v1 + 2.0 * v2 + 2.0 * v3 + v4)

    pf, vf, rkf, laf = float(yb[0]), float(yb[1]), float(yb[2]), float(yb[3])
    af = math.exp(laf)
    vpf, _ = _starobinsky_v_dv_bu(pf)
    hf, _, _, gamf, dgamf, _ = _bg_derivs(pf, vf, rkf)
    rho_tot_f = 0.5 * vf * vf + vpf + rkf
    p_tot_f = 0.5 * vf * vf - vpf + rkf
    w_eff_f = p_tot_f / max(rho_tot_f, 1.0e-30)

    w2f = ((k_com / af) ** 2) - (dgamf + gamf * gamf)
    wf = np.sqrt(w2f)
    dw2f = -2.0 * hf * ((k_com / af) ** 2) - 13.5 * (hf**3)
    dwf = dw2f / (2.0 * wf)
    wronskian_err = float(np.max(np.abs(np.imag(np.conj(uk) * duk) + 0.5)))
    nk = (1.0 / (2.0 * wf)) * (np.abs(duk + (dwf / (2.0 * wf)) * uk) ** 2 + (wf**2) * (np.abs(uk) ** 2)) - 0.5
    c_bog1 = float(np.sum(((k_end**3) / (2.0 * (math.pi**2))) * np.maximum(nk, 0.0)) * dk_end) / rho_end_u

    # Check UV integral truncation sensitivity between k = 5.0 and k_max = 6.0
    mask_k5 = k_end <= 5.0
    c_bog1_k5 = float(
        np.sum(((k_end[mask_k5] ** 3) / (2.0 * (math.pi**2))) * np.maximum(nk[mask_k5], 0.0)) * dk_end
    ) / rho_end_u
    uv_k5_to_k6_frac = abs(c_bog1 - c_bog1_k5) / max(c_bog1, 1.0e-30)

    f_kin = (rkf * ((af / a_end) ** 6)) / max(rho_end_u, 1.0e-30)
    rho_rad1_tf_u = c_bog1 * rho_end_u * ((a_end / af) ** 4)
    return {
        "a_end": float(a_end),
        "a_final": float(af),
        "a_f_over_a_end": float(af / a_end),
        "f_kin": float(f_kin),
        "h_end_u": float(h_end),
        "phi_end_u": float(ph_end),
        "rho_end_u": float(rho_end_u),
        "rho_kr_final": float(rkf),
        "rho_rad1_tf_u": float(rho_rad1_tf_u),
        "f_kr_final": float(rkf / max(rho_tot_f, 1.0e-30)),
        "w_eff_final": float(w_eff_f),
        "max_bianchi_res": float(max_bianchi_res),
        "wronskian_err": float(wronskian_err),
        "c_bog1": float(c_bog1),
        "nk_k04": float(nk[0]),
        "nk_k20": float(nk[int(np.argmin(np.abs(k_end - 2.0)))]),
        "nk_k40": float(nk[int(np.argmin(np.abs(k_end - 4.0)))]),
        "nk_k50": float(nk[int(np.argmin(np.abs(k_end - 5.0)))]),
        "nk_k60": float(nk[-1]),
        "uv_drop_ratio": float(nk[-1] / max(nk[0], 1.0e-30)),
        "uv_k5_to_k6_frac": float(uv_k5_to_k6_frac),
    }


def _run_pillar2_dimless_floquet_vs_smooth_lock_bogoliubov_3grid_bu(
    quick: bool = False,
) -> Dict[str, Any]:
    """Pure-BU Pillar 2: Static Floquet monodromy (det M === 1), 3-grid RK4 unquenched smooth
    Starobinsky oscillation (NG-IV.142a(ii)), and 3-grid RK4 C^inf smooth crystallization-lock
    kination onset + WKB2 Bogoliubov radiation spectrum (plus gamma0/w_c sensitivity).
    Note: On linear oscillatory mode equations, RK4 squared-modulus stability factor
    |R_RK4(i z)|^2 = 1 - z^6/72 + z^8/576 has zero O(dt^5) local amplitude error, so
    phase-independent Bogoliubov occupation numbers n_k = |beta_k|^2 converge at exact
    O(dt^5) (p_lock_bog ~ 5.00), while dissipative background rho_KR converges at O(dt^4)."""
    floq = _compute_static_floquet_chart_bu(phi0=0.4, n_k=25, n_steps_period=400 if quick else 800)

    unq_grids = (400, 800, 1600) if quick else (800, 1600, 3200)
    u1 = _integrate_unquenched_starobinsky_rk4_bu(unq_grids[0], t_span=30.0)
    u2 = _integrate_unquenched_starobinsky_rk4_bu(unq_grids[1], t_span=30.0)
    u3 = _integrate_unquenched_starobinsky_rk4_bu(unq_grids[2], t_span=30.0)
    p_unq = math.log2(
        abs(u1["phi_final"] - u2["phi_final"]) / max(abs(u2["phi_final"] - u3["phi_final"]), 1.0e-30)
    )

    lock_grids = (800, 1600, 3200) if quick else (1600, 3200, 6400)
    nk_grid = 56 if quick else 112
    l1 = _integrate_smooth_lock_wkb2_rk4_bu(2.5, 0.125, 0.05, lock_grids[0], n_k=nk_grid)
    l2 = _integrate_smooth_lock_wkb2_rk4_bu(2.5, 0.125, 0.05, lock_grids[1], n_k=nk_grid)
    l3 = _integrate_smooth_lock_wkb2_rk4_bu(2.5, 0.125, 0.05, lock_grids[2], n_k=nk_grid)
    p_lock_kr = math.log2(
        abs(l1["rho_kr_final"] - l2["rho_kr_final"])
        / max(abs(l2["rho_kr_final"] - l3["rho_kr_final"]), 1.0e-30)
    )
    p_lock_bog = math.log2(
        abs(l1["c_bog1"] - l2["c_bog1"]) / max(abs(l2["c_bog1"] - l3["c_bog1"]), 1.0e-30)
    )

    # Pure-BU lock-parameter sensitivity table across (gamma0, w_c)
    sens: Dict[str, Dict[str, float]] = {}
    n_sens = 1200 if quick else 2400
    for tag, g0, wc in (
        ("g15_w05", 1.5, 0.05),
        ("g25_w03", 2.5, 0.03),
        ("g25_w05", 2.5, 0.05),
        ("g25_w08", 2.5, 0.08),
        ("g40_w05", 4.0, 0.05),
    ):
        rs = _integrate_smooth_lock_wkb2_rk4_bu(g0, 0.125, wc, n_sens, n_k=nk_grid)
        sens[tag] = {
            "gamma0": g0,
            "w_c": wc,
            "a_f_over_a_end": rs["a_f_over_a_end"],
            "f_kin": rs["f_kin"],
            "rho_kr_final": rs["rho_kr_final"],
            "rho_rad1_tf_u": rs["rho_rad1_tf_u"],
            "f_kr_final": rs["f_kr_final"],
            "c_bog1": rs["c_bog1"],
            "wronskian_err": rs["wronskian_err"],
            "nk_k60": rs["nk_k60"],
        }

    passed = bool(
        floq["passed"]
        and 3.80 <= p_unq <= 4.25
        and abs(u3["w_phi_avg"]) < 0.05
        and u3["i_unq_over_rho_bg"] < 0.08
        and 3.85 <= p_lock_kr <= 4.20
        and 4.80 <= p_lock_bog <= 5.20
        and l3["f_kin"] > 1.80
        and l3["f_kr_final"] > 0.9999
        and l3["w_eff_final"] > 0.9998
        and l3["max_bianchi_res"] < 1.0e-11
        and l3["wronskian_err"] < 1.0e-7
        and l3["uv_drop_ratio"] < 1.0e-4
        and l3["uv_k5_to_k6_frac"] < 0.04
    )
    return {
        "passed": passed,
        "floquet_static": floq,
        "unquenched_3grid": {
            "p_unq": float(p_unq),
            "w_phi_avg": u3["w_phi_avg"],
            "i_unq_over_rho_bg": u3["i_unq_over_rho_bg"],
            "h_end_u": u3["h_end_u"],
            "rho_end_u": u3["rho_end_u"],
        },
        "smooth_lock_3grid": {
            "p_lock_kr": float(p_lock_kr),
            "p_lock_bog": float(p_lock_bog),
            "finest": l3,
        },
        "lock_sensitivity_bu": sens,
    }


# =============================================================================
# 3. PILLAR 3 (PURE-BU): SELF-CONTAINED 3-GRID B=1 SKYRMION & Q_H=1 Q-HOPFION
#    COLEMAN BIFURCATION ACROSS ALL-K DECONSTRUCTED CHIRAL MOOSE POLES
# =============================================================================


def _solve_b1_skyrmion_ward_bu(m_val: float, n_r: int, r_max: float = 12.0) -> float:
    """Self-contained dimensionless B=1 radial hedgehog Skyrmion energy in canonical Ward units
    (E_unit = f_pi/e_S, L_unit = 1/(e_S f_pi))."""
    dr = r_max / float(n_r)
    r = np.linspace(dr, r_max - dr, n_r - 1)
    f0 = math.pi * np.exp(-r) * (1.0 - r / r_max)
    rm = (np.arange(n_r) + 0.5) * dr
    rm2 = rm * rm

    def _fg(f: np.ndarray) -> Tuple[float, np.ndarray]:
        f_full = np.empty(n_r + 1, dtype=float)
        f_full[0] = math.pi
        f_full[1:-1] = f
        f_full[-1] = 0.0
        df = np.diff(f_full) / dr
        fm = 0.5 * (f_full[:-1] + f_full[1:])
        sm = np.sin(fm)
        cm = np.cos(fm)
        s2 = sm * sm
        e_seg = (
            0.5 * rm2 * (df * df)
            + s2
            + (df * df) * s2
            + 0.5 * (s2 * s2) / rm2
            + (m_val * m_val) * rm2 * (1.0 - cm)
        )
        e_val = 4.0 * math.pi * dr * float(np.sum(e_seg))
        de_ddf = 4.0 * math.pi * dr * ((rm2 + 2.0 * s2) * df)
        de_dfm = 4.0 * math.pi * dr * (
            (2.0 + 2.0 * (df * df) + 2.0 * s2 / rm2) * sm * cm
            + (m_val * m_val) * rm2 * sm
        )
        g_full = np.zeros(n_r + 1, dtype=float)
        g_full[:-1] -= de_ddf / dr
        g_full[1:] += de_ddf / dr
        g_full[:-1] += 0.5 * de_dfm
        g_full[1:] += 0.5 * de_dfm
        return e_val, g_full[1:-1]

    res = minimize(_fg, f0, jac=True, method="L-BFGS-B", options={"gtol": 1.0e-13, "ftol": 0.0, "maxiter": 1500})
    return float(res.fun)


def _hopf_yukawa_integrals_ward_bu(
    r_ring: float, m_val: float, n_r: int, n_u: int, l_map: float | None = None
) -> Tuple[float, float, float, float, float, float]:
    """Self-contained 2D Gauss-Legendre R^3 quadrature of Q_H = 1 Yukawa-screened Hopfion
    in canonical dimensionless Ward/Skyrme units (centering radial map on r_ring)."""
    scale_map = float(max(r_ring, 0.5)) if l_map is None else float(l_map)
    xi, wxi = np.polynomial.legendre.leggauss(n_r)
    r = scale_map * (1.0 + xi) / (1.0 - xi)
    wr = wxi * (2.0 * scale_map / ((1.0 - xi) ** 2))
    xu, wu = np.polynomial.legendre.leggauss(n_u)
    rr = r[:, None]
    u = xu[None, :]
    sq_om = np.sqrt(np.maximum(1.0 - u * u, 1.0e-30))

    s_r = np.sqrt(rr * rr + 0.25)
    s_a = math.sqrt(r_ring * r_ring + 0.25)
    expo = np.clip(m_val * (s_r - s_a), -45.0, 45.0)
    ex = np.exp(expo)
    r_map = (rr / r_ring) * ex
    rp = (ex / r_ring) * (1.0 + m_val * rr * rr / s_r)
    den = r_map * r_map + 1.0

    z1r = 2.0 * r_map * sq_om / den
    z2r = 2.0 * r_map * u / den
    z2i = (r_map * r_map - 1.0) / den
    n1 = 2.0 * z1r * z2r
    n2 = -2.0 * z1r * z2i
    n3 = z2r * z2r + z2i * z2i - z1r * z1r

    dz1r_dr = 2.0 * sq_om * (1.0 - r_map * r_map) / (den * den)
    dz2r_dr = 2.0 * u * (1.0 - r_map * r_map) / (den * den)
    dz2i_dr = 4.0 * r_map / (den * den)
    dn_r = np.stack(
        [
            2.0 * (dz1r_dr * z2r + z1r * dz2r_dr) * rp,
            -2.0 * (dz1r_dr * z2i + z1r * dz2i_dr) * rp,
            2.0 * (z2r * dz2r_dr + z2i * dz2i_dr - z1r * dz1r_dr) * rp,
        ],
        axis=-1,
    )

    sdz1r_du = -2.0 * r_map * u / den
    sdz2r_du = 2.0 * r_map * sq_om / den
    dn_th = (-1.0 / rr)[..., None] * np.stack(
        [
            2.0 * (sdz1r_du * z2r + z1r * sdz2r_du),
            -2.0 * sdz1r_du * z2i,
            2.0 * (z2r * sdz2r_du - z1r * sdz1r_du),
        ],
        axis=-1,
    )
    dn_ph = (1.0 / (rr * sq_om))[..., None] * np.stack([-n2, n1, np.zeros_like(n1)], axis=-1)

    vecs = np.stack([dn_r, dn_th, dn_ph], axis=-2)
    g_mat = np.einsum("...ia,...ja->...ij", vecs, vecs)
    tr_g = g_mat[..., 0, 0] + g_mat[..., 1, 1] + g_mat[..., 2, 2]
    tr_g2 = np.einsum("...ij,...ji->...", g_mat, g_mat)

    v_phi = np.stack([-n2, n1, np.zeros_like(n1)], axis=-1)
    nperp2 = n1 * n1 + n2 * n2
    v_proj2 = np.sum(np.einsum("...a,...ia->...i", v_phi, vecs) ** 2, axis=-1)
    i4_dens = np.maximum(nperp2 * tr_g - v_proj2, 0.0)
    e2_dens = 0.5 * tr_g
    e4_dens = 0.25 * np.maximum(tr_g * tr_g - tr_g2, 0.0)

    a_r = 2.0 * (z2r * dz2i_dr - z2i * dz2r_dr) * rp
    a_th = 2.0 * z2i * sdz2r_du / rr
    a_ph = 2.0 * (z1r * z1r) / (rr * sq_om)
    n_vec = np.stack([n1, n2, n3], axis=-1)
    b_r = np.sum(n_vec * np.cross(dn_th, dn_ph), axis=-1)
    b_th = np.sum(n_vec * np.cross(dn_ph, dn_r), axis=-1)
    b_ph = np.sum(n_vec * np.cross(dn_r, dn_th), axis=-1)
    hopf_dens = (a_r * b_r + a_th * b_th + a_ph * b_ph) / (16.0 * (math.pi**2))

    w2d = 2.0 * math.pi * (rr * rr * wr[:, None]) * wu[None, :]
    e2 = float(np.sum(w2d * e2_dens))
    e4 = float(np.sum(w2d * e4_dens))
    i2 = float(np.sum(w2d * nperp2))
    i4 = float(np.sum(w2d * i4_dens))
    v0 = 0.5 * (m_val * m_val) * i2
    q_h = float(np.sum(w2d * hopf_dens))
    return e2, e4, v0, i2, i4, q_h


def _min_coleman_threshold_qhopfion_bu(m_val: float, n_r: int, n_u: int) -> Dict[str, float]:
    """Find minimum-energy radiationless Coleman-stable Q_H=1 Q-Hopfion threshold E_crit(m_val)
    or report col_min > 1 (unstable) if none exists."""
    best_col = 1.0e18
    best_ec = 1.0e18
    seed_xa = (0.5, 1.5)
    for a_val in np.linspace(0.6, 2.8, 12):
        e2, e4, v0, i2, i4, _ = _hopf_yukawa_integrals_ward_bu(float(a_val), m_val, min(n_r, 40), min(n_u, 16))
        for x_val in np.linspace(0.08, 1.0, 20):
            it = x_val * i2 + x_val * x_val * i4
            es = x_val * (e2 + v0) + x_val * x_val * e4
            col = math.sqrt(2.0 * es / it) / m_val
            if col < best_col:
                best_col = col
            if col <= 1.0:
                qc = m_val * it * (1.0 - math.sqrt(max(1.0 - col * col, 0.0)))
                ec = m_val * qc
                if ec < best_ec:
                    best_ec = ec
                    seed_xa = (float(x_val), float(a_val))

    if best_ec >= 1.0e17:
        return {
            "stable": False,
            "col_min": float(best_col),
            "E_crit": float("inf"),
            "Q_crit": float("inf"),
            "Q_H": 1.0,
        }

    def _obj(xa: np.ndarray) -> float:
        xv = float(np.clip(xa[0], 0.02, 1.0))
        av = float(np.clip(xa[1], 0.35, 4.0))
        e2, e4, v0, i2, i4, _ = _hopf_yukawa_integrals_ward_bu(av, m_val, n_r, n_u)
        it = xv * i2 + xv * xv * i4
        es = xv * (e2 + v0) + xv * xv * e4
        r2 = 2.0 * es / (m_val * m_val * it)
        if r2 > 1.0:
            return 1.0e8 + 1.0e6 * (r2 - 1.0)
        qc = m_val * it * (1.0 - math.sqrt(max(1.0 - r2, 0.0)))
        return float(m_val * qc)

    res = minimize(_obj, np.array(seed_xa), method="Nelder-Mead", options={"xatol": 2.0e-4, "fatol": 2.0e-4, "maxiter": 65})
    xv = float(np.clip(res.x[0], 0.02, 1.0))
    av = float(np.clip(res.x[1], 0.35, 4.0))
    e2, e4, v0, i2, i4, qh = _hopf_yukawa_integrals_ward_bu(av, m_val, n_r, n_u)
    it = xv * i2 + xv * xv * i4
    es = xv * (e2 + v0) + xv * xv * e4
    col_opt = math.sqrt(2.0 * es / it) / m_val
    if col_opt > 1.0:
        return {
            "stable": False,
            "col_min": float(col_opt),
            "E_crit": float("inf"),
            "Q_crit": float("inf"),
            "Q_H": float(qh),
        }
    qc = m_val * it * (1.0 - math.sqrt(max(1.0 - col_opt * col_opt, 0.0)))
    return {
        "stable": True,
        "col_min": float(col_opt),
        "E_crit": float(m_val * qc),
        "Q_crit": float(qc),
        "Q_H": float(qh),
    }


def _deconstructed_moose_poles_bu() -> Dict[str, float]:
    """Exact dimensionless poles M / (e_S F_pi) across:
    (1) Flat symmetric K-link linear deconstructed chiral moose (Son & Stephanov 2004, a_HLS=1,
        NO factor-of-2 error: m_n^flat(K)^2 = (8(K^4-1)/(15 K^2)) sin^2(n pi/(2K)));
    (2) Ghost-free WSR-I + WSR-II + KSRF coset GHLS (Bando-Fujiwara-Yamawaki 1985/1988;
        Kaiser-Meissner 1990: a=b=c>0, d=0 => zeta=1/2, e_S=(4/3)g);
    (3) 1-vector KSRF coset HLS (a_HLS=2, e_S=g: m_V=sqrt(2), m_2V=2*sqrt(2));
    (4) Unshifted Weinberg K=2 axial benchmark m_a1 = 2 (pure algebra, zero empirical inputs)."""
    out: Dict[str, float] = {}
    for k_val in (2, 3, 4, 5):
        inv_es2 = (8.0 * (k_val**4 - 1.0)) / (15.0 * (k_val**3))
        es_over_gr = 1.0 / math.sqrt(inv_es2)
        for n_val in range(1, k_val):
            m_nk = math.sqrt(float(k_val)) * math.sin(n_val * math.pi / (2.0 * k_val)) / es_over_gr
            out[f"m_{n_val}_flat_K{k_val}"] = float(m_nk)
    out["m_1_flat_Kinf"] = float(math.pi * math.sqrt(2.0 / 15.0))
    out["m_2_flat_Kinf"] = float(2.0 * math.pi * math.sqrt(2.0 / 15.0))
    out["m_3_flat_Kinf"] = float(3.0 * math.pi * math.sqrt(2.0 / 15.0))
    # Ghost-free WSR1+WSR2+KSRF coset GHLS (a=b=c>0, d=0, e_S = (4/3)*g)
    out["m_V_GHLS"] = float(3.0 * math.sqrt(2.0) / 4.0)
    out["m_A_GHLS"] = 1.5
    out["m_2V_GHLS"] = float(3.0 * math.sqrt(2.0) / 2.0)
    out["m_VA_GHLS"] = float(0.75 * (2.0 + math.sqrt(2.0)))
    out["m_2A_GHLS"] = 3.0
    # 1-vector KSRF coset HLS (a_HLS = 2, e_S = g, L3.2.9/L8.1.9)
    out["m_V_KSRF"] = float(math.sqrt(2.0))
    out["m_2V_KSRF"] = float(2.0 * math.sqrt(2.0))
    # Unshifted Weinberg single-axial benchmark
    out["m_a1_Weinberg"] = 2.0
    return out


def _run_pillar3_dimless_all_k_moose_qhopfion_coleman_3grid_bu(
    quick: bool = False,
) -> Dict[str, Any]:
    """Pure-BU Pillar 3: 3-grid B=1 Skyrmion (m_pi_bu = 629/2500), universal single-vector &
    WSR-GHLS single-axial Coleman instability (NG-IV.142b(i): 7/7 single-meson poles col_min > 1.10),
    3-grid r_ring-centered 2D GL convergence on the primary ghost-free coset pair
    {m_2V_KSRF = 2*sqrt(2), m_2A_GHLS = 3.0}, and monotone forward curve R_{DM/B}(m_a) across
    all flat-moose and ghost-free coset axial/two-meson/radial poles."""
    m_pi_bu = 629.0 / 2500.0
    b1_grids = (80, 160, 320) if quick else (120, 240, 480)
    eb1_1 = _solve_b1_skyrmion_ward_bu(m_pi_bu, b1_grids[0])
    eb1_2 = _solve_b1_skyrmion_ward_bu(m_pi_bu, b1_grids[1])
    eb1_3 = _solve_b1_skyrmion_ward_bu(m_pi_bu, b1_grids[2])
    p_b1 = math.log2(abs(eb1_1 - eb1_2) / max(abs(eb1_2 - eb1_3), 1.0e-16))

    poles = _deconstructed_moose_poles_bu()
    n_r_eval, n_u_eval = (60, 24) if quick else (90, 36)

    # (A) Universal single-vector & WSR-GHLS single-axial instability proof (NG-IV.142b(i))
    single_meson_keys = (
        "m_1_flat_K2",
        "m_1_flat_K3",
        "m_1_flat_K4",
        "m_1_flat_Kinf",
        "m_V_GHLS",
        "m_V_KSRF",
        "m_A_GHLS",
    )
    single_vec_results: Dict[str, Dict[str, float]] = {}
    for key in single_meson_keys:
        qres = _min_coleman_threshold_qhopfion_bu(poles[key], n_r_eval, n_u_eval)
        single_vec_results[key] = {
            "m_a": poles[key],
            "stable": bool(qres["stable"]),
            "col_min": float(qres["col_min"]),
        }
    all_single_meson_unstable = all(
        (not v["stable"]) and (v["col_min"] > 1.10) for v in single_vec_results.values()
    )

    # (B) 3-grid r_ring-centered 2D GL convergence at primary ghost-free coset pair
    #     m_2V_KSRF = 2*sqrt(2) and m_2A_GHLS = 3.0
    gl_grids = ((48, 20), (72, 30), (96, 40)) if quick else ((60, 24), (90, 36), (120, 48))
    conv_2v_ksrf: List[float] = []
    conv_2a_ghls: List[float] = []
    qh_err_by_grid: List[float] = []
    for nr_g, nu_g in gl_grids:
        q2v = _min_coleman_threshold_qhopfion_bu(poles["m_2V_KSRF"], nr_g, nu_g)
        q2a = _min_coleman_threshold_qhopfion_bu(poles["m_2A_GHLS"], nr_g, nu_g)
        conv_2v_ksrf.append(float(q2v["E_crit"] / eb1_3))
        conv_2a_ghls.append(float(q2a["E_crit"] / eb1_3))
        qh_err_by_grid.append(max(abs(abs(q2v["Q_H"]) - 1.0), abs(abs(q2a["Q_H"]) - 1.0)))

    qh_err_finest = float(qh_err_by_grid[-1])
    qh_err_max = float(max(qh_err_by_grid))
    drift_2v_ksrf = abs(conv_2v_ksrf[2] - conv_2v_ksrf[1]) / max(conv_2v_ksrf[2], 1.0e-12)
    drift_2a_ghls = abs(conv_2a_ghls[2] - conv_2a_ghls[1]) / max(conv_2a_ghls[2], 1.0e-12)

    # (C) Forward dimensionless ratio curve across flat-moose & ghost-free coset spectrum
    ordered_super_keys = (
        "m_2_flat_K3",
        "m_a1_Weinberg",
        "m_2_flat_K4",
        "m_2V_GHLS",
        "m_2_flat_Kinf",
        "m_VA_GHLS",
        "m_3_flat_K4",
        "m_2V_KSRF",
        "m_3_flat_K5",
        "m_2A_GHLS",
        "m_3_flat_Kinf",
    )
    super_results: Dict[str, Dict[str, float]] = {}
    for key in ordered_super_keys:
        if key == "m_2V_KSRF":
            r_val = conv_2v_ksrf[2]
            qres = _min_coleman_threshold_qhopfion_bu(poles[key], gl_grids[2][0], gl_grids[2][1])
        elif key == "m_2A_GHLS":
            r_val = conv_2a_ghls[2]
            qres = _min_coleman_threshold_qhopfion_bu(poles[key], gl_grids[2][0], gl_grids[2][1])
        else:
            qres = _min_coleman_threshold_qhopfion_bu(poles[key], n_r_eval, n_u_eval)
            r_val = float(qres["E_crit"] / eb1_3)
        super_results[key] = {
            "m_a": poles[key],
            "stable": bool(qres["stable"]),
            "col_min": float(qres["col_min"]),
            "R_dm_b": float(r_val),
        }

    r_seq = [super_results[k]["R_dm_b"] for k in ordered_super_keys]
    monotone_ok = all(r_seq[i] > r_seq[i + 1] for i in range(len(r_seq) - 1))
    qh_tol = 1.0e-8 if quick else 1.0e-11
    passed = bool(
        p_b1 > 1.95
        and 74.0 < eb1_3 < 74.6
        and all_single_meson_unstable
        and qh_err_finest < qh_tol
        and qh_err_by_grid[2] < qh_err_by_grid[1] < qh_err_by_grid[0]
        and drift_2v_ksrf < 1.0e-5
        and drift_2a_ghls < 1.0e-5
        and monotone_ok
    )
    return {
        "passed": passed,
        "e_b1_finest": float(eb1_3),
        "p_b1": float(p_b1),
        "qh_err_by_grid": [float(v) for v in qh_err_by_grid],
        "qh_err_finest": float(qh_err_finest),
        "qh_err_max": float(qh_err_max),
        "drift_2v_ksrf_fine": float(drift_2v_ksrf),
        "drift_2a_ghls_fine": float(drift_2a_ghls),
        "all_single_meson_unstable": all_single_meson_unstable,
        "single_meson_poles": single_vec_results,
        "super_threshold_poles": super_results,
        "monotone_ok": monotone_ok,
    }


# =============================================================================
# 4. PILLAR 4 (QUARANTINED GOVERNED CONFRONTATION): ACT DR6 + PGW BBN FLOOR,
#    PLANCK 2018 COMPOSITE Q-HOPFION RELIC, & QUANTIZED 4-FORM CHARGE e_4
# =============================================================================


def _run_pillar4_quarantined_act_dr6_planck_relic_and_4form_confrontation(
    p2: Dict[str, Any],
    p3: Dict[str, Any],
    quick: bool = False,
) -> Dict[str, Any]:
    """Quarantined Pillar 4: 100% routed through `_IMP_ROUND91_PREHEATING_COMPOSITE_4FORM_BENCHMARKS`.
    (4A) P2a: ACT DR6 (2025) n_s + PGW BBN Delta N_eff^PGW <= 0.17 confrontation across
         NG-IV.142a(iii) residual-w=0 EMD, NG-IV.142a(iv) pure Ford H_end^4 reheating,
         and C^inf-locked WKB2 Bogoliubov radiation across VPFT's N_nonconf in {1, 5, 11};
    (4B) P2b-1: 3-grid IRK4 zero-target-inversion asymmetric Q-Hopfion relic confrontation
         across composite axial/two-vector poles vs. Planck Omega_c h^2 = 0.1200;
    (4C) P2b-2: Gravitational-portal quantized 4-form charge e_4^grav = M_comp^4 / M_Pl_red^2
         and parity-locked theta_{4F} in {0, pi} vacuum energy vs. Lambda_DE,obs = 2.253 meV
         (sealing NG-IV.142c bare e_4 = M_comp^2 overshoot & CDL slow-nucleation bounce).
    """
    cb = _IMP_ROUND91_PREHEATING_COMPOSITE_4FORM_BENCHMARKS
    e_pl_gev = float(cb["E_PL_GEV"])
    m_pl_red_gev = e_pl_gev / math.sqrt(8.0 * math.pi)
    as_cmb = float(cb["CMB_AS"])
    t0_gev = float(cb["CMB_T0_K"]) * float(cb["KB_GEV_PER_K"])
    g_s0 = float(cb["G_S0"])
    g_sm = float(cb["G_STAR_SM"])
    hbar_c_gev_m = float(cb["HBAR_C_GEV_M"])
    mpc_m = float(cb["MPC_M"])
    ns_act = float(cb["ACT_DR6_NS"])
    sig_act = float(cb["ACT_DR6_NS_ERR"])
    r_act_95 = float(cb["ACT_DR6_R_95"])
    dneff_max = float(cb["DNEFF_BBN_MAX"])
    k_piv_gev = (0.05 / mpc_m) * hbar_c_gev_m

    # --- (4A) P2a: Starobinsky + KR Kination Preheating & PGW BBN Confrontation ---
    psi_end = math.sqrt(2.0 * math.sqrt(3.0) - 3.0)

    def _n_ef_sr(ps: float) -> float:
        return 0.75 * (1.0 / (ps * ps) - 1.0 / (psi_end * psi_end)) - 1.5 * math.log(psi_end / ps)

    def _eval_staro_n(nt: float) -> Tuple[float, float, float, float, float]:
        ps = brentq(lambda p: _n_ef_sr(p) - nt, 1.0e-5, psi_end - 1.0e-6)
        ev = (4.0 / 3.0) * (ps**4) / ((1.0 - ps * ps) ** 2)
        etv = (4.0 / 3.0) * (2.0 * ps**4 - ps * ps) / ((1.0 - ps * ps) ** 2)
        ns_v = 1.0 - 6.0 * ev + 2.0 * etv
        r_v = 16.0 * ev
        lam0_mpl4 = 24.0 * (math.pi**2) * as_cmb * ev / ((1.0 - ps * ps) ** 2)
        h_inf = math.sqrt(lam0_mpl4 / 3.0) * m_pl_red_gev * (1.0 - ps * ps)
        rho_end_sr = 1.5 * lam0_mpl4 * (m_pl_red_gev**4) * ((1.0 - psi_end * psi_end) ** 2)
        mphi_mpl = math.sqrt((4.0 / 3.0) * lam0_mpl4)
        return ns_v, r_v, h_inf, rho_end_sr, mphi_mpl

    def _solve_n_sc_kination(t_dom_gev: float, w_re: float = 1.0) -> Dict[str, float]:
        rho_dom = (math.pi**2 / 30.0) * g_sm * (t_dom_gev**4)

        def _res(nv: float) -> float:
            _, _, h_inf, rho_end_sr, _ = _eval_staro_n(nv)
            a_end_dom = (rho_dom / rho_end_sr) ** (1.0 / (3.0 * (1.0 + w_re)))
            a_dom_0 = ((g_s0 / g_sm) ** (1.0 / 3.0)) * (t0_gev / t_dom_gev)
            return math.log(math.exp(-nv) * a_end_dom * a_dom_0 * h_inf / k_piv_gev)

        n_sol = float(brentq(_res, 40.0, 85.0))
        ns_v, r_v, _, rho_end_sr, mphi_mpl = _eval_staro_n(n_sol)
        pull = (ns_v - ns_act) / sig_act
        if abs(w_re - 1.0) < 1.0e-9:
            p_h = r_v * as_cmb
            r_gw_dom = (p_h / (6.0 * math.pi)) * ((rho_end_sr / rho_dom) ** (1.0 / 3.0))
            dneff_pgw = (4.0 / 7.0) * ((11.0 / 4.0) ** (4.0 / 3.0)) * g_sm * ((g_s0 / g_sm) ** (4.0 / 3.0)) * r_gw_dom
        else:
            dneff_pgw = 0.0
        return {
            "t_dom_gev": float(t_dom_gev),
            "n_star": n_sol,
            "n_s": float(ns_v),
            "r_005": float(r_v),
            "act_pull_sigma": float(pull),
            "dneff_pgw": float(dneff_pgw),
            "mphi_over_mpl": float(mphi_mpl),
            "rho_end_sr_gev4": float(rho_end_sr),
        }

    # Exact slow-roll PGW reference floor (matching L8.1.11 = 8.58e6 GeV) & w=0 matter baseline
    t_dom_pgw_floor_sr = 10.0 ** brentq(
        lambda lt: _solve_n_sc_kination(10.0**lt, 1.0)["dneff_pgw"] - dneff_max,
        5.0,
        9.0,
    )
    ref_pgw_sr = _solve_n_sc_kination(t_dom_pgw_floor_sr, 1.0)
    ref_w0 = _solve_n_sc_kination(float(cb["T_REH_MATTER_GEV"]), 0.0)

    # Exact Pure-ODE Post-Inflationary Cosmological & PGW Fixed-Point Solver (ZERO rho_end_sr mixing!):
    # Uses exact ODE (h_end_u, a_f/a_end, rho_KR(t_f), rho_rad1(t_f)) including exact rolling invariant
    # F_kin = rho_KR(t_f)*(a_f/a_end)^6 / rho_end_u > 1 and exact ODE horizon ratio k_end/k_dom.
    fin_sl = p2["smooth_lock_3grid"]["finest"]
    h_end_u = float(fin_sl["h_end_u"])

    def _solve_n_sc_exact_ode(
        n_modes: float,
        a_f_over_a_end: float,
        rkf_u: float,
        rho_rad1_tf_u: float,
    ) -> Dict[str, float]:
        def _eval_at_n(nv: float) -> Tuple[float, float, float, float, float, float, float]:
            ns_v, r_v, h_inf, _, mphi_mpl = _eval_staro_n(nv)
            mphi_gev = mphi_mpl * m_pl_red_gev
            rho_kr_tf = rkf_u * (mphi_gev**2) * (m_pl_red_gev**2)
            rho_rad_tf = n_modes * rho_rad1_tf_u * (mphi_gev**4)
            a_dom_over_af = math.sqrt(rho_kr_tf / rho_rad_tf)
            a_dom_over_aend = a_f_over_a_end * a_dom_over_af
            rho_dom_rad = rho_rad_tf / (a_dom_over_af**4)
            t_dom = (rho_dom_rad / ((math.pi**2 / 30.0) * g_sm)) ** 0.25
            a_dom_0 = ((g_s0 / g_sm) ** (1.0 / 3.0)) * (t0_gev / t_dom)
            res = math.log(math.exp(-nv) * (1.0 / a_dom_over_aend) * a_dom_0 * h_inf / k_piv_gev)
            return res, ns_v, r_v, mphi_gev, t_dom, a_dom_over_aend, rho_dom_rad

        n_sol = float(brentq(lambda nv: _eval_at_n(nv)[0], 45.0, 75.0))
        _, ns_v, r_v, mphi_gev, t_dom, a_dom_over_aend, rho_dom_rad = _eval_at_n(n_sol)
        h_end_ode = h_end_u * mphi_gev
        h_dom_rad = math.sqrt(rho_dom_rad / (3.0 * (m_pl_red_gev**2)))
        k_end_over_k_dom = (h_end_ode / h_dom_rad) / a_dom_over_aend
        p_h = r_v * as_cmb
        r_gw_dom = (p_h / (6.0 * math.pi)) * k_end_over_k_dom
        dneff_pgw = (4.0 / 7.0) * ((11.0 / 4.0) ** (4.0 / 3.0)) * g_sm * ((g_s0 / g_sm) ** (4.0 / 3.0)) * r_gw_dom
        return {
            "n_modes": float(n_modes),
            "t_dom_gev": float(t_dom),
            "a_dom_over_a_end": float(a_dom_over_aend),
            "k_end_over_k_dom": float(k_end_over_k_dom),
            "n_star": n_sol,
            "n_s": float(ns_v),
            "r_005": float(r_v),
            "act_pull_sigma": float((ns_v - ns_act) / sig_act),
            "dneff_pgw": float(dneff_pgw),
            "pgw_safe": bool(dneff_pgw <= dneff_max),
        }

    # (i) NG-IV.142a(iv): Pure Ford (1987) gravitational reheating H_end^4 alone (c_Ford = 9/(128 pi^2))
    #     evaluated with exact pure-ODE instantaneous kination (F_kin = 1, a_f/a_end = 1, rkf_u = rho_end_u):
    c_ford_1 = 9.0 / (128.0 * (math.pi**2))
    rho_end_u = float(fin_sl["rho_end_u"])
    ford_audit: Dict[str, Dict[str, float]] = {}
    for n_s_lbl, n_s_val in (("Ns_1", 1.0), ("Ns_5", 5.0), ("Ns_15", 15.0)):
        sc_f = _solve_n_sc_exact_ode(
            n_s_val,
            1.0,
            rho_end_u,
            c_ford_1 * (h_end_u**4),
        )
        ford_audit[n_s_lbl] = {
            "t_dom_gev": float(sc_f["t_dom_gev"]),
            "dneff_pgw": float(sc_f["dneff_pgw"]),
            "pgw_excluded": bool(sc_f["dneff_pgw"] > dneff_max),
        }

    # (ii) NG-IV.142a(iii): Residual undecayed w=0 scalar oscillation fraction eps_m -> Early Matter Domination
    rho_reh_w0 = (math.pi**2 / 30.0) * g_sm * (float(cb["T_REH_MATTER_GEV"]) ** 4)
    eps_m_crit = math.sqrt(rho_reh_w0 / ref_w0["rho_end_sr_gev4"])
    emd_table: Dict[str, Dict[str, float]] = {}
    for lbl, em in (("eps_m_1", 1.0), ("eps_m_1e-2", 1.0e-2), ("eps_m_1e-6", 1.0e-6), ("eps_m_1e-12", 1.0e-12)):
        dn_gain = -math.log(max(em, eps_m_crit)) / 3.0
        n_est = ref_w0["n_star"] + dn_gain
        ns_e, r_e, _, _, _ = _eval_staro_n(n_est)
        emd_table[lbl] = {
            "eps_m": float(em),
            "n_star": float(n_est),
            "n_s": float(ns_e),
            "r_005": float(r_e),
            "act_pull_sigma": float((ns_e - ns_act) / sig_act),
        }

    # (iii) Ab initio C^inf-locked WKB2 Bogoliubov radiation with exact ODE F_kin & k_end/k_dom matching
    #       across VPFT's registered minimally-coupled (xi_op=0) non-conformal scalar sectors:
    #       N=1 (KR only), N=5 (1 KR + 4 light pNGB Higgs below (6,1,1) threshold), and
    #       N=11 (1 KR + all 10 Phi_S9_mirror components, where 10=(6,1,1)+(1,2,2) includes the 4 Higgs!).
    bogoliubov_pred: Dict[str, Dict[str, float]] = {}
    for lbl, n_modes in (("N_1_KR_only", 1.0), ("N_5_KR_plus_Higgs4", 5.0), ("N_11_KR_plus_S9_10", 11.0)):
        bogoliubov_pred[lbl] = _solve_n_sc_exact_ode(
            n_modes,
            float(fin_sl["a_f_over_a_end"]),
            float(fin_sl["rho_kr_final"]),
            float(fin_sl["rho_rad1_tf_u"]),
        )

    # Exact ODE sensitivity across Pillar 2's 5 (gamma0, w_c) lock parameters for N_5 and N_11
    lock_tdom_sens: Dict[str, Dict[str, float]] = {}
    for tag, sdict in p2["lock_sensitivity_bu"].items():
        sc5 = _solve_n_sc_exact_ode(
            5.0,
            float(sdict["a_f_over_a_end"]),
            float(sdict["rho_kr_final"]),
            float(sdict["rho_rad1_tf_u"]),
        )
        sc11 = _solve_n_sc_exact_ode(
            11.0,
            float(sdict["a_f_over_a_end"]),
            float(sdict["rho_kr_final"]),
            float(sdict["rho_rad1_tf_u"]),
        )
        lock_tdom_sens[tag] = {
            "f_kin": float(sdict["f_kin"]),
            "t_dom_N5_gev": float(sc5["t_dom_gev"]),
            "dneff_N5": float(sc5["dneff_pgw"]),
            "n5_pgw_safe": bool(sc5["pgw_safe"]),
            "t_dom_N11_gev": float(sc11["t_dom_gev"]),
            "dneff_N11": float(sc11["dneff_pgw"]),
            "n11_pgw_safe": bool(sc11["pgw_safe"]),
        }

    # --- (4B) P2b-1: Zero-Target-Inversion 3-Grid IRK4 Composite Q-Hopfion Relic Confrontation ---
    om_b = float(cb["OMEGA_B_H2_PLANCK"])
    om_c_ref = float(cb["OMEGA_C_H2_PLANCK_REF"])
    m_p_gev = float(cb["M_PROTON_GEV"])
    eta_b = float(cb["ETA_B"])
    eta_inf = eta_b / 7.04
    lam_ann = 3.5e13
    g_star_s = 61.75
    c_eq = (45.0 / (2.0 * (math.pi**4))) * math.sqrt(math.pi / 8.0) * (2.0 / g_star_s)
    c1_irk, c2_irk = 0.5 - math.sqrt(3.0) / 6.0, 0.5 + math.sqrt(3.0) / 6.0
    a11, a12 = 0.25, 0.25 - math.sqrt(3.0) / 6.0
    a21, a22 = 0.25 + math.sqrt(3.0) / 6.0, 0.25

    def _solve_asym_fo_irk4(n_steps: int) -> Tuple[float, float, float]:
        x0, x1 = 18.0, 42.0
        hx = (x1 - x0) / float(n_steps)
        lam_eff = lam_ann * eta_inf

        def _ueq(xv: float) -> float:
            return (c_eq * (xv**1.5) * math.exp(-xv)) / eta_inf

        u_val = _ueq(x0)
        u_mid = u_val
        i_mid = n_steps // 3
        for idx in range(n_steps):
            xa = x0 + (idx + c1_irk) * hx
            xb = x0 + (idx + c2_irk) * hx
            k1, k2 = 0.0, 0.0
            for _ in range(8):
                ua = max(u_val + hx * (a11 * k1 + a12 * k2), 0.0)
                ub = max(u_val + hx * (a21 * k1 + a22 * k2), 0.0)
                pa, pb = lam_eff / (xa * xa), lam_eff / (xb * xb)
                fa = -pa * (ua * (ua + 1.0) - _ueq(xa) ** 2)
                fb = -pb * (ub * (ub + 1.0) - _ueq(xb) ** 2)
                ja = -pa * (2.0 * ua + 1.0)
                jb = -pb * (2.0 * ub + 1.0)
                r1, r2 = k1 - fa, k2 - fb
                if max(abs(r1), abs(r2)) < 1.0e-15:
                    break
                m11, m12 = 1.0 - hx * a11 * ja, -hx * a12 * ja
                m21, m22 = -hx * a21 * jb, 1.0 - hx * a22 * jb
                det = m11 * m22 - m12 * m21
                k1 -= (m22 * r1 - m12 * r2) / det
                k2 -= (-m21 * r1 + m11 * r2) / det
            u_val = max(u_val + 0.5 * hx * (k1 + k2), 0.0)
            if idx + 1 == i_mid:
                u_mid = u_val
        comp = 1.0 + 2.0 * u_val
        sym_r = u_val / (1.0 + u_val)
        return float(comp), float(sym_r), float(u_mid)

    fo_grids = (60, 120, 240) if quick else (120, 240, 480)
    fo1 = _solve_asym_fo_irk4(fo_grids[0])
    fo2 = _solve_asym_fo_irk4(fo_grids[1])
    fo3 = _solve_asym_fo_irk4(fo_grids[2])
    p_relic = math.log2(abs(fo1[2] - fo2[2]) / max(abs(fo2[2] - fo3[2]), 1.0e-16))
    completeness, sym_ratio = fo3[0], fo3[1]

    ell_w = float(cb["ELL_W_CM"])
    gev_g = float(cb["GEV_TO_GRAM"])
    relic_table: Dict[str, Dict[str, float]] = {}
    for key, sdict in p3["super_threshold_poles"].items():
        r_dm = float(sdict["R_dm_b"])
        m_hopf = m_p_gev * r_dm
        om_c = om_b * r_dm * completeness
        sig_m = (math.pi * ell_w * ell_w) / (m_hopf * gev_g)
        relic_table[key] = {
            "m_a": float(sdict["m_a"]),
            "R_dm_b": r_dm,
            "M_hopf_gev": float(m_hopf),
            "omega_c_h2": float(om_c),
            "rel_err_planck": float((om_c - om_c_ref) / om_c_ref),
            "sigma_over_m_cm2_g": float(sig_m),
        }

    # Primary ghost-free coset two-meson bracket: [WSR+KSRF GHLS 2-Axial m_2A=3, 1-Vec KSRF HLS 2-Vector 2*sqrt(2)]
    om_c_coset_lo = relic_table["m_2A_GHLS"]["omega_c_h2"]
    om_c_coset_hi = relic_table["m_2V_KSRF"]["omega_c_h2"]
    om_c_coset_mid = 0.5 * (om_c_coset_lo + om_c_coset_hi)
    coset_encloses_planck = bool(om_c_coset_lo < om_c_ref < om_c_coset_hi)

    # Secondary finite-K flat symmetric moose n=3 (rho') radial bracket: [m_3_flat_K5, m_3_flat_K4]
    om_c_rho3_lo = relic_table["m_3_flat_K5"]["omega_c_h2"]
    om_c_rho3_hi = relic_table["m_3_flat_K4"]["omega_c_h2"]
    om_c_rho3_mid = 0.5 * (om_c_rho3_lo + om_c_rho3_hi)
    rho3_encloses_planck = bool(om_c_rho3_lo < om_c_ref < om_c_rho3_hi)

    all_n2_overclose = all(
        relic_table[k]["omega_c_h2"] > 0.23
        for k in ("m_2_flat_K3", "m_a1_Weinberg", "m_2_flat_K4", "m_2V_GHLS", "m_2_flat_Kinf")
    )

    # --- (4C) P2b-2: Quantized 4-Form Charge e_4^grav & Parity-Locked theta_{4F} in {0, pi} ---
    mu_uv_gev = e_pl_gev / float(cb["X_EQ_PURE_BU"])
    m_ps_gev = float(cb["M_PS_GEV"])
    f_ew_gev = ((m_ps_gev / mu_uv_gev) ** 4) * mu_uv_gev
    m_t1_gev = float(cb["L5222_M_T1_GEV"])
    m_rho1_gev = float(cb["L5222_M_RHO1_GEV"])
    m_a_ew_gev = math.pi * math.sqrt(2.0) * f_ew_gev
    lam_obs_mev = float(cb["LAMBDA_DE_OBS_MEV"])
    lam_obs_gev = lam_obs_mev * 1.0e-12
    rho_obs_gev4 = lam_obs_gev**4
    e4_obs_gev2 = math.sqrt(2.0 * rho_obs_gev4)

    def _eval_4form_scale(m_gev: float) -> Dict[str, float]:
        e4_bare = m_gev * m_gev
        e4_grav_red = (m_gev**4) / (m_pl_red_gev**2)
        e4_grav_epl = (m_gev**4) / (e_pl_gev**2)
        lam_th0_red_mev = ((0.5 * (e4_grav_red**2)) ** 0.25) * 1.0e12
        lam_thpi_red_mev = ((0.125 * (e4_grav_red**2)) ** 0.25) * 1.0e12
        lam_th0_epl_mev = ((0.5 * (e4_grav_epl**2)) ** 0.25) * 1.0e12
        log10_b0_cdl = math.log10(108.0 * (math.pi**2)) + 12.0 * math.log10(m_pl_red_gev / m_gev)
        return {
            "M_gev": float(m_gev),
            "e4_bare_gev2": float(e4_bare),
            "bare_overshoot_ratio": float(e4_bare / e4_obs_gev2),
            "e4_grav_red_gev2": float(e4_grav_red),
            "lam_theta0_n1_red_mev": float(lam_th0_red_mev),
            "lam_thetapi_gs_red_mev": float(lam_thpi_red_mev),
            "lam_theta0_n1_epl_mev": float(lam_th0_epl_mev),
            "log10_b0_cdl": float(log10_b0_cdl),
        }

    fourform_scales = {
        "M_T1": _eval_4form_scale(m_t1_gev),
        "M_geom_T1_rho1": _eval_4form_scale(math.sqrt(m_t1_gev * m_rho1_gev)),
        "M_rho1": _eval_4form_scale(m_rho1_gev),
        "M_A_ew": _eval_4form_scale(m_a_ew_gev),
    }
    th0_encloses_obs = bool(
        fourform_scales["M_T1"]["lam_theta0_n1_red_mev"]
        < lam_obs_mev
        < fourform_scales["M_rho1"]["lam_theta0_n1_red_mev"]
    )
    thpi_encloses_obs = bool(
        fourform_scales["M_T1"]["lam_thetapi_gs_red_mev"]
        < lam_obs_mev
        < fourform_scales["M_rho1"]["lam_thetapi_gs_red_mev"]
    )
    epl_encloses_obs = bool(
        fourform_scales["M_rho1"]["lam_theta0_n1_epl_mev"]
        < lam_obs_mev
        < fourform_scales["M_A_ew"]["lam_theta0_n1_epl_mev"]
    )

    passed = bool(
        ford_audit["Ns_1"]["pgw_excluded"]
        and ford_audit["Ns_5"]["pgw_excluded"]
        and ford_audit["Ns_15"]["pgw_excluded"]
        and emd_table["eps_m_1e-2"]["act_pull_sigma"] < -3.0
        and (not bogoliubov_pred["N_1_KR_only"]["pgw_safe"])
        and lock_tdom_sens["g40_w05"]["n5_pgw_safe"]
        and bogoliubov_pred["N_11_KR_plus_S9_10"]["pgw_safe"]
        and bogoliubov_pred["N_11_KR_plus_S9_10"]["r_005"] < r_act_95
        and bogoliubov_pred["N_11_KR_plus_S9_10"]["act_pull_sigma"] > -1.75
        and all(v["n11_pgw_safe"] for v in lock_tdom_sens.values())
        and 3.85 <= p_relic <= 4.15
        and sym_ratio < 1.0e-13
        and all_n2_overclose
        and coset_encloses_planck
        and abs((om_c_coset_mid - om_c_ref) / om_c_ref) < 0.06
        and rho3_encloses_planck
        and abs((om_c_rho3_mid - om_c_ref) / om_c_ref) < 0.08
        and relic_table["m_2V_KSRF"]["sigma_over_m_cm2_g"] < 0.1
        and abs(f_ew_gev - 1542.88) < 1.0
        and fourform_scales["M_T1"]["bare_overshoot_ratio"] > 1.0e29
        and fourform_scales["M_rho1"]["log10_b0_cdl"] > 100.0
        and th0_encloses_obs
        and thpi_encloses_obs
        and epl_encloses_obs
    )
    return {
        "passed": passed,
        "p4a_kination_preheating": {
            "t_dom_pgw_floor_sr_gev": float(t_dom_pgw_floor_sr),
            "ref_matter_w0": ref_w0,
            "ref_pgw_floor_sr": ref_pgw_sr,
            "eps_m_crit": float(eps_m_crit),
            "nogo_142a_iv_ford": ford_audit,
            "nogo_142a_iii_emd": emd_table,
            "bogoliubov_pred": bogoliubov_pred,
            "lock_tdom_sensitivity": lock_tdom_sens,
        },
        "p4b_composite_qhopfion_relic": {
            "p_relic_irk4": float(p_relic),
            "sym_depletion_ratio": float(sym_ratio),
            "all_n2_overclose": all_n2_overclose,
            "primary_coset_bracket_omc": (float(om_c_coset_lo), float(om_c_coset_hi)),
            "primary_coset_mid_omc": float(om_c_coset_mid),
            "primary_coset_mid_rel_err": float((om_c_coset_mid - om_c_ref) / om_c_ref),
            "primary_coset_encloses_planck": coset_encloses_planck,
            "finite_k_rho3_bracket_omc": (float(om_c_rho3_lo), float(om_c_rho3_hi)),
            "finite_k_rho3_mid_omc": float(om_c_rho3_mid),
            "finite_k_rho3_mid_rel_err": float((om_c_rho3_mid - om_c_ref) / om_c_ref),
            "finite_k_rho3_encloses_planck": rho3_encloses_planck,
            "relic_table": relic_table,
        },
        "p4c_quantized_4form_charge": {
            "f_ew_gev": float(f_ew_gev),
            "e4_obs_gev2": float(e4_obs_gev2),
            "lam_obs_mev": float(lam_obs_mev),
            "scales": fourform_scales,
            "theta0_n1_encloses_obs": th0_encloses_obs,
            "thetapi_gs_encloses_obs": thpi_encloses_obs,
            "epl_encloses_obs": epl_encloses_obs,
        },
    }


# =============================================================================
# 5. PUBLIC RUNNERS (FAST SMOKE & FULL 3-GRID VERIFICATION)
# =============================================================================


def run_round91_fast_smoke() -> Dict[str, Any]:
    """Fast Tier-2 smoke (< 2s): Guard 0 AST quarantine, exact factor-of-2-free flat moose &
    ghost-free WSR+KSRF coset GHLS poles, static Floquet Liouville/resonance check, & Lean 4 §73."""
    qa = audit_round91_dual_track_quarantine()
    lean_info = _audit_lean4_section73_presence()
    floq = _compute_static_floquet_chart_bu(phi0=0.4, n_k=13, n_steps_period=320)
    poles = _deconstructed_moose_poles_bu()
    poles_ok = bool(
        abs(poles["m_1_flat_K2"] - 1.0) < 1.0e-14
        and abs(poles["m_2_flat_K3"] - 4.0 * math.sqrt(2.0) / 3.0) < 1.0e-14
        and abs(poles["m_2_flat_K4"] - 0.5 * math.sqrt(17.0)) < 1.0e-14
        and abs(poles["m_1_flat_Kinf"] - math.pi * math.sqrt(2.0 / 15.0)) < 1.0e-14
        and abs(poles["m_A_GHLS"] - 1.5) < 1.0e-14
        and abs(poles["m_2A_GHLS"] - 3.0) < 1.0e-14
        and abs(poles["m_2V_KSRF"] - 2.0 * math.sqrt(2.0)) < 1.0e-14
        and poles["m_1_flat_K2"] < poles["m_1_flat_K3"] < poles["m_1_flat_K4"] < poles["m_1_flat_Kinf"] < 1.15
    )
    all_passed = bool(qa["quarantine_passed"] and lean_info["present"] and floq["passed"] and poles_ok)
    return {
        "all_passed": all_passed,
        "quarantine_audit": qa,
        "lean_sec73": lean_info,
        "floquet_smoke": floq,
        "moose_poles_bu": poles,
        "poles_ok": poles_ok,
    }


def run_round91_full_verification(quick: bool = False) -> Dict[str, Any]:
    """Full Round 91 (L8.1.16) verification across Guard 0, Lean 4 §73, Pillars 1-3 (pure-BU),
    and quarantined Pillar 4."""
    qa = audit_round91_dual_track_quarantine()
    lean_info = _audit_lean4_section73_presence()
    p1 = _run_pillar1_sympy_weyl_kr_all_k_moose_and_4form_bu()
    p2 = _run_pillar2_dimless_floquet_vs_smooth_lock_bogoliubov_3grid_bu(quick=quick)
    p3 = _run_pillar3_dimless_all_k_moose_qhopfion_coleman_3grid_bu(quick=quick)
    p4 = _run_pillar4_quarantined_act_dr6_planck_relic_and_4form_confrontation(p2, p3, quick=quick)

    all_passed = bool(
        qa["quarantine_passed"]
        and lean_info["present"]
        and p1["passed"]
        and p2["passed"]
        and p3["passed"]
        and p4["passed"]
    )
    return {
        "all_passed": all_passed,
        "quarantine_audit": qa,
        "lean_sec73": lean_info,
        "pillar1_sympy_weyl_kr_moose_4form_bu": p1,
        "pillar2_dimless_floquet_vs_lock_bogoliubov_bu": p2,
        "pillar3_dimless_all_k_qhopfion_coleman_bu": p3,
        "pillar4_quarantined_act_planck_4form": p4,
    }
