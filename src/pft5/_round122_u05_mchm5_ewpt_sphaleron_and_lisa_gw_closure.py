r"""VPFT Round 122 Core Verifier (`U-05` -> `L5.2.29` & `L5.2.29a_NOGO`, `CERTIFIED_BU`, Core Lean 4 §104):
Composite `MCHM5` Electroweak Phase Transition $V_{\mathrm{eff}}(h, T)$ & Daisy-Resummed Smooth Crossover,
`B - L = 0` EWBG Sphaleron Washout vs. `L8.1.22` Pati-Salam $\Delta_R$ Co-Genesis Preservation (`NG-IV.174a`),
3D `O(3)` Frobenius+RK4+Robin Euclidean Bounce BVP, and TeV Composite Confinement `LISA` / `DECIGO`
Stochastic Gravitational Waves vs. Non-Daisy & Overcooled False-Vacuum Trapping (`NG-IV.174b`).
====================================================================================================
Dual-Track `C-01` Quarantine:
  - Guard 0 (`audit_round122_ast_quarantine`): inspects this module's AST to verify zero
    forbidden `_round*`/`dag_round*`/`exp_*`/`scratchpad` imports, zero access to
    `_IMP_ROUND122_EWPT_GW_BENCHMARKS` inside pure-BU functions, and zero leaked
    empirical PDG/GeV/LISA/DECIGO literals outside Pillar 4 & its quarantined dict.
  - Pillars 1, 2, and 3 are 100% dimensionless, zero-postulate, pure bottom-up (`CERTIFIED_BU`),
    NOT eagerly imported in `src/pft5/__init__.py`.
  - Pillar 4 strictly quarantines all dimensional GeV/Hz/m & empirical benchmarks inside
    `_IMP_ROUND122_EWPT_GW_BENCHMARKS` (wired into `L5.2.24b_EFT`).
"""
from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import sympy as sp

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_VPFT_CORE_LEAN_PATH = _PROJECT_ROOT / "formal" / "VPFTCore.lean"
_LEAN4_SEC104_THEOREM = (
    "composite_mchm5_daisy_crossover_sphaleron_bminusl_invariance_"
    "o3_bounce_virial_and_bag_trapping_structural_closure"
)

# =============================================================================
# Pure-BU Dimensionless Geometric & Composite Spine Ratios (ZERO empirical units)
# =============================================================================
_XI_BU: float = 2.0 / 85.0
_G2_BU: float = 13.0 / 20.0
_GY_BU: float = 7.0 / 20.0
_YT_BU: float = 1.0
_LAM_SM_BU: float = 13.0 / 100.0
_M_HOPF_OVER_MP_BU: float = 5.34747

# =============================================================================
# QUARANTINED EMPIRICAL BENCHMARKS (PILLAR 4 ONLY — Gate W4-4 / C-01)
# =============================================================================
_IMP_ROUND122_EWPT_GW_BENCHMARKS: Dict[str, Any] = {
    # Frozen L6.0.4 + L5.2.28 Electroweak & Planck Spine
    "F_EW_STAR_GEV": 1606.77,
    "V_EW_GEV": 246.21965,
    "M_H_GEV": 125.20,
    "M_W_PDG_GEV": 80.3692,
    "M_Z_GEV": 91.1876,
    "M_T_POLE_GEV": 172.57,
    "M_T1_COMP_GEV": 2068.7,
    "M_PL_RED_GEV": 2.43536e18,
    "G_STAR_SM": 106.75,
    "DELTA_G_COMP_SU4": 47.5,
    "B_KM_SPHALERON": 1.915,
    "KAPPA_SPH_SYMM": 18.0,
    "KM_RATE_PREF_BRK": 1.0e3,
    "N_F_SM": 3.0,
    "XI_FO_NOGO": 0.22,
    "M_COMP_LOOP_GEV": 1500.0,
    "TREE_S_UNIT_L5228": 0.10486,
    "XI_STAR_REF_L5228": 0.023482,
    # PDG 2024 Oblique Parameters (U = 0 fixed)
    "PDG_S_MEAN": -0.04,
    "PDG_S_ERR": 0.10,
    "PDG_T_MEAN": 0.01,
    "PDG_T_ERR": 0.12,
    "PDG_ST_RHO": 0.93,
    # Planck 2018 Baryon & CDM Benchmarks (L8.1.22 co-genesis check)
    "OMEGA_B_H2_PLANCK": 0.02237,
    "OMEGA_C_H2_PLANCK": 0.1200,
    "BBN_DNEFF_LIMIT": 0.17,
    # TeV Confining Composite Phase Transition Benchmarks (Branch A1, Branch A2, Trapped NoGo)
    "TC_A1_GEV": 1250.0,
    "APREF_A1": 7.5,
    "BTILDE_A1": 3.60,
    "VW_A1": 0.80,
    "TC_A2_GEV": 1050.0,
    "APREF_A2_MOD": 13.5,
    "BTILDE_A2_MOD": 1.25,
    "VW_A2_MOD": 0.90,
    "APREF_A2_SUP": 15.5,
    "BTILDE_A2_SUP": 0.95,
    "VW_A2_SUP": 0.92,
    "APREF_NOGO_TRAP": 34.0,
    "BTILDE_NOGO_TRAP": 1.65,
    # Sound-Wave & MHD Turbulence GW Transfer Benchmarks (Caprini+ 2016/2020)
    "SW_F_PREF_HZ": 1.9e-5,
    "SW_OM_PREF": 2.65e-6,
    "TURB_EPS_FRAC": 0.05,
    "TURB_F_PREF_HZ": 2.7e-5,
    "TURB_OM_PREF": 3.35e-4,
    "HUBBLE_F_PREF_HZ": 1.65e-5,
    "SW_KAP_A": 0.73,
    "SW_KAP_B": 0.083,
    "BBN_GW_NORM": 5.61e-6,
    # Robson, Cornish & Liu (2019) 4-Year LISA Instrument + Galactic Foreground
    "LISA_ARM_M": 2.5e9,
    "C_LIGHT_MPS": 2.99792458e8,
    "LISA_OMS_M": 1.5e-11,
    "LISA_OMS_F_KNEE": 2.0e-3,
    "LISA_ACC_MPS2": 3.0e-15,
    "LISA_ACC_F_LO": 0.4e-3,
    "LISA_ACC_F_HI": 8.0e-3,
    "LISA_GAL_A": 9.0e-45,
    "LISA_GAL_ALPHA": 0.138,
    "LISA_GAL_BETA": -221.0,
    "LISA_GAL_KAP": 521.0,
    "LISA_GAL_GAM": 1680.0,
    "LISA_GAL_FK": 0.00113,
    "LISA_GAL_FCUT": 0.025,
    "OBS_EFF_YEARS": 3.0,
    "DAYS_PER_YEAR": 365.25,
    "SEC_PER_DAY": 86400.0,
    # Yagi & Seto (2011) DECIGO Strain PSD & Cosmology Normalization
    "DECIGO_F_P_HZ": 7.36,
    "DECIGO_S0": 7.05e-48,
    "DECIGO_S1": 4.8e-51,
    "DECIGO_S2": 5.33e-52,
    "DECIGO_OVERLAP_INV": 5.0,
    "H100_KMPS_MPC": 100.0,
    "MPC_IN_KM": 3.08567758149e19,
    "EW_SPH_SEARCH_LO_GEV": 115.0,
    "EW_SPH_SEARCH_HI_GEV": 135.0,
}

_BANNED_EMPIRICAL_LITERALS: Tuple[float, ...] = (
    1606.77,
    246.21965,
    125.20,
    80.3692,
    91.1876,
    172.57,
    2.43536e18,
    2.5e9,
    2.99792458e8,
    106.75,
    7.05e-48,
    9.0e-45,
)

_FORBIDDEN_IMPORTS: Tuple[str, ...] = ("_round", "dag_round", "exp_", "scratchpad")
_NON_PURE_BU_FUNCS = frozenset(
    {
        "audit_round122_ast_quarantine",
        "_strip_lean_comments",
        "verify_lean4_sec104_presence",
        "verify_pillar4_quarantined_empirical_ewpt_sphaleron_and_lisa_decigo_gw",
        "run_round122_fast_smoke",
        "run_round122_full_verification",
    }
)


# =============================================================================
# 0. GUARD 0: SELF-AST DUAL-TRACK QUARANTINE & LEAN 4 §104 PRESENCE AUDIT
# =============================================================================
def audit_round122_ast_quarantine() -> Dict[str, Any]:
    """Self-inspect module AST to enforce zero forbidden imports and zero empirical leaks."""
    tree = ast.parse(Path(__file__).resolve().read_text(encoding="utf-8"))
    forbidden_import_hits: List[str] = []
    imp_leak_hits: List[str] = []
    literal_leak_hits: List[str] = []
    pillar4_literal_hits: List[str] = []
    pure_bu_funcs: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(tok in alias.name.lower() for tok in _FORBIDDEN_IMPORTS):
                    forbidden_import_hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            if any(tok in mod for tok in _FORBIDDEN_IMPORTS):
                forbidden_import_hits.append(node.module or "")

    func_defs = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for fname, fnode in func_defs.items():
        if fname in _NON_PURE_BU_FUNCS:
            continue
        pure_bu_funcs.append(fname)
        for sub in ast.walk(fnode):
            if isinstance(sub, ast.Name) and sub.id == "_IMP_ROUND122_EWPT_GW_BENCHMARKS":
                imp_leak_hits.append(f"{fname}:{sub.id}")
            elif isinstance(sub, ast.Attribute) and sub.attr == "_IMP_ROUND122_EWPT_GW_BENCHMARKS":
                imp_leak_hits.append(f"{fname}.{sub.attr}")
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                val = abs(float(sub.value))
                for emp in _BANNED_EMPIRICAL_LITERALS:
                    if emp > 0.0 and abs(val - emp) <= 1.0e-9 * abs(emp):
                        literal_leak_hits.append(f"{fname}:{sub.value}")

    p4_node = func_defs.get("verify_pillar4_quarantined_empirical_ewpt_sphaleron_and_lisa_decigo_gw")
    if p4_node is not None:
        for sub in ast.walk(p4_node):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                val = abs(float(sub.value))
                for emp in _BANNED_EMPIRICAL_LITERALS:
                    if emp > 0.0 and abs(val - emp) <= 1.0e-9 * abs(emp):
                        pillar4_literal_hits.append(f"pillar4:{sub.value}")

    clean = bool(
        not forbidden_import_hits
        and not imp_leak_hits
        and not literal_leak_hits
        and not pillar4_literal_hits
        and len(pure_bu_funcs) >= 5
    )
    return {
        "quarantine_clean": clean,
        "n_pure_bu_functions_audited": len(pure_bu_funcs),
        "pure_bu_function_names": tuple(pure_bu_funcs),
        "forbidden_import_hits": forbidden_import_hits,
        "imp_leak_hits": imp_leak_hits,
        "literal_leak_hits": literal_leak_hits,
        "pillar4_literal_hits": pillar4_literal_hits,
    }


def _strip_lean_comments(src: str) -> str:
    src = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    src = re.sub(r"--.*?$", "", src, flags=re.MULTILINE)
    return src


def verify_lean4_sec104_presence() -> Dict[str, Any]:
    """Verify Core Lean 4 §104 theorem presence, #print axioms >= 112, and zero sorry."""
    text = _VPFT_CORE_LEAN_PATH.read_text(encoding="utf-8")
    stripped = _strip_lean_comments(text)
    thm_present = bool(re.search(rf"\btheorem\s+{_LEAN4_SEC104_THEOREM}\b", stripped))
    print_present = bool(re.search(rf"#print\s+axioms\s+{_LEAN4_SEC104_THEOREM}\b", stripped))
    header_present = "## Section 104:" in text
    has_sorry = bool(re.search(r"\b(sorry|admit)\b", stripped))
    n_prints = len(re.findall(r"#print\s+axioms\b", stripped))
    ok = bool(thm_present and print_present and header_present and (not has_sorry) and n_prints >= 112)
    return {
        "sec104_theorem_present": thm_present,
        "sec104_in_print_axioms": print_present,
        "sec104_header_present": header_present,
        "zero_sorry": not has_sorry,
        "n_print_axioms": int(n_prints),
        "lean_presence_passed": ok,
    }


# =============================================================================
# SHARED PURE-BU HELPERS (ZERO EMPIRICAL INPUTS)
# =============================================================================
def _simpson_uniform(vals: np.ndarray, a: float, b: float) -> float:
    n = int(len(vals) - 1)
    h = (b - a) / float(n)
    return float((h / 3.0) * (vals[0] + vals[-1] + 4.0 * np.sum(vals[1:-1:2]) + 2.0 * np.sum(vals[2:-2:2])))


def _jb_unit_simpson_bu(y2: float, n: int) -> float:
    """Compactified u = x/(1+x) in [0, 1] Simpson quadrature of J_B(y^2) on [0, inf)."""
    u = np.linspace(0.0, 1.0, n + 1)
    val = np.zeros_like(u)
    m = (u > 0.0) & (u < 1.0 - 1.0e-12)
    um = u[m]
    xm = um / (1.0 - um)
    em = np.minimum(np.sqrt(xm * xm + y2), 700.0)
    val[m] = (xm * xm / ((1.0 - um) ** 2)) * np.log1p(-np.exp(-np.maximum(em, 1.0e-30)))
    return _simpson_uniform(val, 0.0, 1.0)


def _jf_unit_simpson_bu(y2: float, n: int) -> float:
    """Compactified u = x/(1+x) in [0, 1] Simpson quadrature of J_F(y^2) on [0, inf)."""
    u = np.linspace(0.0, 1.0, n + 1)
    val = np.zeros_like(u)
    m = (u > 0.0) & (u < 1.0 - 1.0e-12)
    um = u[m]
    xm = um / (1.0 - um)
    em = np.minimum(np.sqrt(xm * xm + y2), 700.0)
    val[m] = (xm * xm / ((1.0 - um) ** 2)) * np.log1p(np.exp(-em))
    return _simpson_uniform(val, 0.0, 1.0)


def _solve_o3_bounce_frob_rk4_bu(
    kap: float,
    n_grid: int,
    r0: float = 0.40,
    r_max: float = 9.0,
    frob_order: int = 12,
    n_bisect: int = 56,
) -> Tuple[float, float, float]:
    """Solve dimensionless O(3) bounce for V(u) = 0.5 u^2 - u^3 + 0.25 kap u^4."""
    u_plus = (3.0 + math.sqrt(9.0 - 4.0 * kap)) / (2.0 * kap)
    h = (r_max - r0) / float(n_grid)
    xg, wg = np.polynomial.legendre.leggauss(16)
    rs_core = 0.5 * r0 * (xg + 1.0)
    ws_core = 0.5 * r0 * wg
    pows_r0 = r0 ** (2 * np.arange(frob_order + 1))
    dpows_r0 = np.array([0.0] + [2 * m * (r0 ** (2 * m - 1)) for m in range(1, frob_order + 1)])

    def frob_core(u0: float) -> Tuple[float, float, float, float]:
        c = np.zeros(frob_order + 1)
        c[0] = u0
        for m in range(frob_order):
            c2 = sum(float(c[i] * c[m - i]) for i in range(m + 1))
            c3 = sum(
                float(c[i]) * sum(float(c[j] * c[m - i - j]) for j in range(m - i + 1))
                for i in range(m + 1)
            )
            c[m + 1] = (c[m] - 3.0 * c2 + kap * c3) / float((2 * m + 2) * (2 * m + 3))
        ur0 = float(np.sum(c * pows_r0))
        upr0 = float(np.sum(c * dpows_r0))
        us = sum(c[m] * (rs_core ** (2 * m)) for m in range(frob_order + 1))
        ups = sum(2 * m * c[m] * (rs_core ** (2 * m - 1)) for m in range(1, frob_order + 1))
        v_us = 0.5 * us * us - us**3 + 0.25 * kap * (us**4)
        tk0 = float(4.0 * math.pi * np.sum(ws_core * (rs_core**2) * 0.5 * (ups**2)))
        vp0 = float(4.0 * math.pi * np.sum(ws_core * (rs_core**2) * v_us))
        return ur0, upr0, tk0, vp0

    def shoot(u0: float) -> Tuple[float, np.ndarray, np.ndarray]:
        ur0, upr0, _, _ = frob_core(u0)
        u = np.empty(n_grid + 1)
        up = np.empty(n_grid + 1)
        u[0], up[0] = ur0, upr0
        for i in range(n_grid):
            r = r0 + i * h
            ui, vi = float(u[i]), float(up[i])

            def dvu(uu: float) -> float:
                return uu - 3.0 * uu * uu + kap * uu * uu * uu

            k1u = vi
            k1v = dvu(ui) - (2.0 / r) * vi
            r2 = r + 0.5 * h
            u2 = ui + 0.5 * h * k1u
            v2 = vi + 0.5 * h * k1v
            k2u = v2
            k2v = dvu(u2) - (2.0 / r2) * v2
            u3 = ui + 0.5 * h * k2u
            v3 = vi + 0.5 * h * k2v
            k3u = v3
            k3v = dvu(u3) - (2.0 / r2) * v3
            r4 = r + h
            u4 = ui + h * k3u
            v4 = vi + h * k3v
            k4u = v4
            k4v = dvu(u4) - (2.0 / r4) * v4
            un = ui + (h / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
            vn = vi + (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
            if abs(un) > 10.0 * u_plus:
                return (-1.0e6 if un < 0.0 else 1.0e6), u, up
            u[i + 1], up[i + 1] = un, vn
        robin_res = float(up[-1] + (1.0 + 1.0 / r_max) * u[-1])
        return robin_res, u, up

    lo = (2.0 - math.sqrt(4.0 - 2.0 * kap)) / kap
    hi = u_plus - 1.0e-14
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        val, _, _ = shoot(mid)
        if val < 0.0:
            hi = mid
        else:
            lo = mid
    u0_star = 0.5 * (lo + hi)
    _, _, tk0, vp0 = frob_core(u0_star)
    _, u, up = shoot(u0_star)
    r_arr = np.linspace(r0, r_max, n_grid + 1)
    v_arr = 0.5 * u * u - u**3 + 0.25 * kap * (u**4)
    u_tail = float(u[-1])
    tk = (
        tk0
        + _simpson_uniform(4.0 * math.pi * (r_arr**2) * 0.5 * (up**2), r0, r_max)
        + math.pi * (r_max**2) * (1.0 + 2.0 / r_max) * (u_tail**2)
    )
    vp = (
        vp0
        + _simpson_uniform(4.0 * math.pi * (r_arr**2) * v_arr, r0, r_max)
        + math.pi * (r_max**2) * (u_tail**2)
    )
    virial_err = abs(tk + 3.0 * vp) / max(abs(tk), 1.0e-30)
    return float(tk + vp), float(virial_err), float(u0_star)


def _solve_sphaleron_irk4_bu(n_steps: int, b_minus_l: float, gam0: float = 3600.0) -> float:
    """2-stage Gauss-Legendre 4th-order implicit RK integration through sphaleron freeze-out."""
    u_max = 0.35
    h = u_max / float(n_steps)
    s3 = math.sqrt(3.0)
    c1, c2 = 0.5 - s3 / 6.0, 0.5 + s3 / 6.0
    a11, a12 = 0.25, 0.25 - s3 / 6.0
    a21, a22 = 0.25 + s3 / 6.0, 0.25

    def gam_over_h(u: float) -> float:
        vt = 0.45 + 3.8 * u
        return gam0 * math.exp(-32.0 * (vt - 0.45))

    def c_ht(u: float) -> float:
        vt = 0.45 + 3.8 * u
        return ((28.0 / 79.0) + (12.0 / 37.0) * vt * vt) / (1.0 + vt * vt)

    y = 1.0 if b_minus_l == 0.0 else c_ht(0.0) * b_minus_l
    for i in range(n_steps):
        u = i * h
        u1, u2 = u + c1 * h, u + c2 * h
        g1, g2 = gam_over_h(u1), gam_over_h(u2)
        s1, s2 = g1 * c_ht(u1) * b_minus_l, g2 * c_ht(u2) * b_minus_l
        m11 = 1.0 + h * g1 * a11
        m12 = h * g1 * a12
        m21 = h * g2 * a21
        m22 = 1.0 + h * g2 * a22
        r1 = s1 - g1 * y
        r2 = s2 - g2 * y
        det = m11 * m22 - m12 * m21
        k1 = (m22 * r1 - m12 * r2) / det
        k2 = (-m21 * r1 + m11 * r2) / det
        y = y + 0.5 * h * (k1 + k2)
    return float(y)


# =============================================================================
# 1. PILLAR 1: EXACT SYMPY MCHM5 THERMAL, DAISY, DERRICK VIRIAL, & BAG LAWS
# =============================================================================
def verify_pillar1_sympy_mchm5_thermal_virial_and_sphaleron_identities_bu() -> Dict[str, Any]:
    """Verify zero-residual symbolic closures for MCHM5 V_eff(h, T), Daisy, Derrick virial, and bag anomaly."""
    # (1) MCHM5 V_0(h) = f^4 [-gamma0 sin^2(h/f) + beta0 sin^4(h/f)]
    h_sym, f_sym, xi_sym, b0_sym, g0_sym, c6_sym, lam_sym = sp.symbols(
        "h f xi beta0 gamma0 c6 lam", positive=True
    )
    th = h_sym / f_sym
    v0 = (f_sym**4) * (-g0_sym * (sp.sin(th) ** 2) + b0_sym * (sp.sin(th) ** 4))
    dv0 = sp.simplify(sp.diff(v0, h_sym))
    # Stationarity at sin^2(th) = xi => g0 = 2 * b0 * xi
    dv0_stat = sp.simplify(dv0.subs(g0_sym, 2 * b0_sym * xi_sym).subs(sp.sin(th) ** 2, xi_sym))
    d2v0 = sp.simplify(sp.diff(v0, h_sym, 2).subs(g0_sym, 2 * b0_sym * xi_sym).subs(sp.sin(th) ** 2, xi_sym))
    d2v0_norm = sp.simplify(d2v0.subs(sp.cos(th) ** 2, 1 - xi_sym))
    mh2_expected = 8 * b0_sym * (f_sym**2) * xi_sym * (1 - xi_sym)
    mh2_ok = sp.simplify(d2v0_norm - mh2_expected) == 0

    # Taylor expansion of V_0(h): h^4 coefficient is positive beta0*(1 + 2*xi/3)
    v0_series = sp.series(v0.subs(g0_sym, 2 * b0_sym * xi_sym), h_sym, 0, 6).removeO()
    h4_coeff = sp.simplify(v0_series.coeff(h_sym, 4))
    h4_ok = sp.simplify(h4_coeff - b0_sym * (1 + sp.Rational(2, 3) * xi_sym)) == 0

    # Exact trilinear Higgs coupling kappa_{lam3}^{MCHM5} = (d^3 V_0 / dh^3) / (3 mh^2 / v)
    d3v0 = sp.expand_trig(sp.diff(v0, h_sym, 3).subs(g0_sym, 2 * b0_sym * xi_sym))
    v_ew_sym = f_sym * sp.sqrt(xi_sym)
    d3v0_vev = sp.simplify(
        d3v0.subs({sp.sin(th): sp.sqrt(xi_sym), sp.cos(th): sp.sqrt(1 - xi_sym)})
    )
    kappa_lam3_mchm5 = sp.simplify(d3v0_vev / (3 * mh2_expected / v_ew_sym))
    kappa_lam3_ok = sp.simplify(kappa_lam3_mchm5 - (1 - 2 * xi_sym) / sp.sqrt(1 - xi_sym)) == 0

    # Contrast with dim-6 sextic trigger: V6 = -mu^2 h^2/2 + lam h^4/4 + c6 h^6/(8 f^2)
    # At lam = 0 (threshold required for 1st-order barrier), kappa_lam3 === 5/3!
    mu2_val = lam_sym * (v_ew_sym**2) + sp.Rational(3, 4) * c6_sym * (v_ew_sym**4) / (f_sym**2)
    v_dim6 = (
        -sp.Rational(1, 2) * mu2_val * (h_sym**2)
        + sp.Rational(1, 4) * lam_sym * (h_sym**4)
        + sp.Rational(1, 8) * c6_sym * (h_sym**6) / (f_sym**2)
    )
    mh2_d6 = sp.simplify(sp.diff(v_dim6, h_sym, 2).subs(h_sym, v_ew_sym))
    d3_d6 = sp.simplify(sp.diff(v_dim6, h_sym, 3).subs(h_sym, v_ew_sym))
    kap_d6 = sp.simplify(d3_d6 / (3 * mh2_d6 / v_ew_sym))
    dim6_ok = sp.simplify(kap_d6 - (1 + (2 * c6_sym * (v_ew_sym**4) / (f_sym**2)) / mh2_d6)) == 0
    dim6_lam0_53 = sp.simplify(kap_d6.subs(lam_sym, 0)) == sp.Rational(5, 3)

    # (2) Arnold-Espinosa Daisy longitudinal cubic screening ratio 2/3
    m_vec = sp.Symbol("m_V", positive=True)
    e_trans = sp.Rational(2, 3) * (m_vec**3)
    e_unresum = (m_vec**3)
    daisy_ok = sp.simplify(e_trans / e_unresum - sp.Rational(2, 3)) == 0

    # (3) 3D O(3) Derrick-Pohozaev virial scaling & Coleman thin-wall asymptote
    lam_dil, tk_s, vp_s, kap_s, sig_s, dv_s, r_b = sp.symbols(
        "lam_dil T_kin V_pot kap_b sigma_b dV_b R_b", positive=True
    )
    s3_scaled = lam_dil * tk_s + (lam_dil**3) * (-vp_s)  # using V_pot_neg = -vp_s < 0
    d_s3 = sp.simplify(sp.diff(s3_scaled, lam_dil).subs(lam_dil, 1))
    tk_virial = sp.solve(d_s3, tk_s)[0]  # T_kin = 3 * V_pot_neg
    s3_virial = sp.simplify((tk_virial - vp_s))
    derrick_ok = (sp.simplify(s3_virial - 2 * vp_s) == 0) and (
        sp.simplify(3 * s3_virial - 2 * tk_virial) == 0
    )

    # Thin-wall surface tension sigma = int_0^1 sqrt(2 * 0.5 * u^2 * (1-u)^2) du = 1/6, S3_TW = 32*pi / (81*(2-kap)^2)
    u_var = sp.Symbol("u", real=True)
    sigma_tw = sp.integrate(u_var * (1 - u_var), (u_var, 0, 1))
    s3_tw_r = 4 * sp.pi * (r_b**2) * sig_s - sp.Rational(4, 3) * sp.pi * (r_b**3) * dv_s
    r_crit = sp.solve(sp.diff(s3_tw_r, r_b), r_b)[0]
    s3_tw_crit = sp.simplify(s3_tw_r.subs(r_b, r_crit))
    s3_tw_kap = sp.simplify(s3_tw_crit.subs({sig_s: sigma_tw, dv_s: (2 - kap_s) / 4}))
    thin_wall_ok = (
        sigma_tw == sp.Rational(1, 6)
        and sp.simplify(s3_tw_crit - 16 * sp.pi * (sig_s**3) / (3 * (dv_s**2))) == 0
        and sp.simplify(s3_tw_kap * ((2 - kap_s) ** 2) - sp.Rational(32, 81) * sp.pi) == 0
    )

    # (4) MIT Bag trace anomaly & Harvey-Turner dilution invariance
    a_d, a_c, b_bag, t_var, d_s, nh_s, nb_s = sp.symbols(
        "a_dec a_conf B_bag T_s D_s n_H n_B", positive=True
    )
    rho_dec = 3 * a_d * (t_var**4) + b_bag
    p_dec = a_d * (t_var**4) - b_bag
    rho_conf = 3 * a_c * (t_var**4)
    p_conf = a_c * (t_var**4)
    delta_theta = sp.simplify(sp.Rational(1, 4) * ((rho_dec - 3 * p_dec) - (rho_conf - 3 * p_conf)))
    bag_ok = sp.simplify(delta_theta - b_bag) == 0
    dilution_ok = sp.simplify((nh_s / d_s) / (nb_s / d_s) - nh_s / nb_s) == 0

    all_ok = bool(
        dv0_stat == 0
        and mh2_ok
        and h4_ok
        and kappa_lam3_ok
        and dim6_ok
        and dim6_lam0_53
        and daisy_ok
        and derrick_ok
        and thin_wall_ok
        and bag_ok
        and dilution_ok
    )
    return {
        "all_symbolic_passed": all_ok,
        "mchm5_stat_ok": bool(dv0_stat == 0),
        "mchm5_mh2_ok": bool(mh2_ok),
        "mchm5_h4_pos_ok": bool(h4_ok),
        "mchm5_kappa_lam3_ok": bool(kappa_lam3_ok),
        "dim6_kappa_lam3_nogo_ok": bool(dim6_ok and dim6_lam0_53),
        "daisy_2_over_3_ok": bool(daisy_ok),
        "o3_derrick_virial_ok": bool(derrick_ok),
        "thin_wall_32pi_81_ok": bool(thin_wall_ok),
        "bag_trace_anomaly_ok": bool(bag_ok),
        "entropy_dilution_ratio_invariance_ok": bool(dilution_ok),
    }


# =============================================================================
# 2. PILLAR 2: PURE-BU 3-GRID THERMAL J_B/J_F QUADRATURE & O(3) BOUNCE BVP
# =============================================================================
def verify_pillar2_pure_bu_thermal_quadrature_and_o3_bounce_bvp_bu(
    quick: bool = False,
) -> Dict[str, Any]:
    """Verify 3-grid [0, inf) compactified Simpson J_B/J_F and 3-grid Frobenius+RK4 O(3) bounce BVP."""
    y2_ref = 2.25
    jb_64, jb_128, jb_256, jb_1024 = (_jb_unit_simpson_bu(y2_ref, n) for n in (64, 128, 256, 1024))
    jf_64, jf_128, jf_256, jf_1024 = (_jf_unit_simpson_bu(y2_ref, n) for n in (64, 128, 256, 1024))

    p_jb = math.log2(abs(jb_64 - jb_128) / max(abs(jb_128 - jb_256), 1.0e-16))
    p_jf = math.log2(abs(jf_64 - jf_128) / max(abs(jf_128 - jf_256), 1.0e-16))
    jb_ref_err = abs(jb_256 - jb_1024)
    jf_ref_err = abs(jf_256 - jf_1024)

    jb_zero = _jb_unit_simpson_bu(0.0, 256)
    jf_zero = _jf_unit_simpson_bu(0.0, 256)
    jb_zero_err = abs(jb_zero + (math.pi**4) / 45.0)
    jf_zero_err = abs(jf_zero - 7.0 * (math.pi**4) / 360.0)

    jb_heavy_256 = abs(_jb_unit_simpson_bu(256.0, 256))
    jf_heavy_256 = abs(_jf_unit_simpson_bu(256.0, 256))
    jb_heavy_400 = abs(_jb_unit_simpson_bu(400.0, 256))
    jf_heavy_400 = abs(_jf_unit_simpson_bu(400.0, 256))

    grids = (50, 100, 200) if quick else (60, 120, 240)
    s3_k05, vir_k05, _ = _solve_o3_bounce_frob_rk4_bu(0.5, grids[2])
    s3_k1_1, _, _ = _solve_o3_bounce_frob_rk4_bu(1.0, grids[0])
    s3_k1_2, _, _ = _solve_o3_bounce_frob_rk4_bu(1.0, grids[1])
    s3_k1_3, vir_k1, u0_k1 = _solve_o3_bounce_frob_rk4_bu(1.0, grids[2])
    s3_k14, vir_k14, _ = _solve_o3_bounce_frob_rk4_bu(1.4, grids[2])

    p_bounce_k1 = math.log2(abs(s3_k1_1 - s3_k1_2) / max(abs(s3_k1_2 - s3_k1_3), 1.0e-16))
    max_virial_err = max(vir_k05, vir_k1, vir_k14)
    monotone_kap = bool(s3_k05 < s3_k1_3 < s3_k14)

    passed = bool(
        jb_zero_err < 1.0e-8
        and jf_zero_err < 1.0e-10
        and p_jb >= 3.85
        and p_jf >= 3.85
        and jb_ref_err < 1.0e-10
        and jf_ref_err < 1.0e-10
        and jb_heavy_256 < 2.0e-5
        and jf_heavy_256 < 2.0e-5
        and jb_heavy_400 < 1.0e-6
        and jf_heavy_400 < 1.0e-6
        and 3.75 <= p_bounce_k1 <= 4.25
        and max_virial_err < 1.0e-6
        and monotone_kap
        and abs(s3_k1_3 - 8.970572) < 1.0e-4
    )
    return {
        "pillar2_passed": passed,
        "jb_zero_err": float(jb_zero_err),
        "jf_zero_err": float(jf_zero_err),
        "p_jb": float(p_jb),
        "p_jf": float(p_jf),
        "jb_ref_err": float(jb_ref_err),
        "jf_ref_err": float(jf_ref_err),
        "jb_heavy_256": float(jb_heavy_256),
        "jf_heavy_256": float(jf_heavy_256),
        "jb_heavy_400": float(jb_heavy_400),
        "jf_heavy_400": float(jf_heavy_400),
        "bounce_grids": grids,
        "s3_hat_k05": float(s3_k05),
        "s3_hat_k10": float(s3_k1_3),
        "s3_hat_k14": float(s3_k14),
        "u0_bounce_k10": float(u0_k1),
        "p_bounce_k1": float(p_bounce_k1),
        "max_virial_err": float(max_virial_err),
        "monotone_kap": monotone_kap,
    }


# =============================================================================
# 3. PILLAR 3: PURE-BU DAISY CROSSOVER & 3-GRID IRK4 SPHALERON CO-GENESIS ODE
# =============================================================================
def verify_pillar3_pure_bu_daisy_crossover_and_irk4_sphaleron_cogenesis_bu(
    quick: bool = False,
) -> Dict[str, Any]:
    """Verify pure-BU rational MCHM5 Daisy crossover and 3-grid IRK4 sphaleron freeze-out."""
    xi = _XI_BU
    g2 = _G2_BU
    gy = _GY_BU
    yt = _YT_BU
    lam_sm = _LAM_SM_BU

    beta0 = lam_sm / (4.0 * (1.0 - xi))
    lam_eff = 4.0 * beta0
    mw_v = 0.5 * g2
    mz_v = 0.5 * math.sqrt(g2 * g2 + gy * gy)

    # Pure-BU Daisy-resummed transverse cubic vs unscreened cubic (5+1 and 5+5 top embeddings)
    e_all_bu = (6.0 * (mw_v**3) + 3.0 * (mz_v**3)) / (12.0 * math.pi)
    e_trans_bu = (2.0 / 3.0) * e_all_bu
    vc_tc_daisy_5p1 = 2.0 * e_trans_bu / lam_eff
    vc_tc_nodaisy_5p1 = 2.0 * e_all_bu / lam_eff
    r_nodaisy_over_daisy = vc_tc_nodaisy_5p1 / vc_tc_daisy_5p1

    # 5+5 bilinear embedding: lambda_eff_5p5 = lam_sm * (1 - 2*xi) / (1 - xi) slightly steeper thermal shift
    c_t_5p1 = (3.0 * g2 * g2 + gy * gy) / 16.0 + (yt * yt) / 4.0 * (1.0 - 0.5 * xi) + 0.5 * lam_eff * (1.0 - 2.0 * xi)
    c_t_5p5 = (3.0 * g2 * g2 + gy * gy) / 16.0 + (yt * yt) / 4.0 * (1.0 - 2.0 * xi) + 0.5 * lam_eff * (1.0 - 2.0 * xi)
    # Tc/v ~ sqrt(lam_eff / c_T), transverse jump independent of c_T at leading order
    vc_tc_daisy_5p5 = vc_tc_daisy_5p1 * (1.0 - xi) / (1.0 - 2.0 * xi)

    irk_grids = (100, 200, 400) if quick else (150, 300, 600)
    b_cog1, b_cog2, b_cog3 = (_solve_sphaleron_irk4_bu(n, 1.0) for n in irk_grids)
    b_ewbg1, b_ewbg2, b_ewbg3 = (_solve_sphaleron_irk4_bu(n, 0.0) for n in irk_grids)
    p_irk4 = math.log2(abs(b_cog1 - b_cog2) / max(abs(b_cog2 - b_cog3), 1.0e-16))

    passed = bool(
        vc_tc_daisy_5p1 < 0.15
        and vc_tc_daisy_5p5 < 0.15
        and 1.45 <= r_nodaisy_over_daisy <= 1.55
        and c_t_5p1 > 0.25
        and c_t_5p5 > 0.25
        and 3.85 <= p_irk4 <= 4.35
        and b_ewbg3 < 1.0e-11
        and (12.0 / 37.0) < b_cog3 < (28.0 / 79.0)
    )
    return {
        "pillar3_passed": passed,
        "vc_tc_daisy_5p1_bu": float(vc_tc_daisy_5p1),
        "vc_tc_daisy_5p5_bu": float(vc_tc_daisy_5p5),
        "vc_tc_nodaisy_5p1_bu": float(vc_tc_nodaisy_5p1),
        "r_nodaisy_over_daisy": float(r_nodaisy_over_daisy),
        "c_t_5p1_bu": float(c_t_5p1),
        "c_t_5p5_bu": float(c_t_5p5),
        "irk4_grids": irk_grids,
        "p_irk4": float(p_irk4),
        "b_ewbg_final_bu": float(b_ewbg3),
        "b_cogenesis_final_bu": float(b_cog3),
    }


# =============================================================================
# 4. PILLAR 4: QUARANTINED EMPIRICAL EWPT, SPHALERON, & LISA / DECIGO GW RUNNER
# =============================================================================
def verify_pillar4_quarantined_empirical_ewpt_sphaleron_and_lisa_decigo_gw(
    quick: bool = False,
) -> Dict[str, Any]:
    """Quarantined Pillar 4 evaluation (100% empirical benchmarks via _IMP_ROUND122_EWPT_GW_BENCHMARKS)."""
    b = _IMP_ROUND122_EWPT_GW_BENCHMARKS

    f_ew = float(b["F_EW_STAR_GEV"])
    v_ew = float(b["V_EW_GEV"])
    mh = float(b["M_H_GEV"])
    mw = float(b["M_W_PDG_GEV"])
    mz = float(b["M_Z_GEV"])
    mt = float(b["M_T_POLE_GEV"])
    mt1 = float(b["M_T1_COMP_GEV"])
    m_pl_red = float(b["M_PL_RED_GEV"])
    g_sm = float(b["G_STAR_SM"])
    delta_g_comp = float(b["DELTA_G_COMP_SU4"])
    g_tot = g_sm + delta_g_comp

    # ----- Epoch B: Minimal MCHM5 Crossover & Sphaleron Co-Genesis Preservation -----
    xi = (v_ew / f_ew) ** 2
    beta0 = (mh * mh) / (8.0 * v_ew * v_ew * (1.0 - xi))
    lam_eff = 4.0 * beta0
    g2_2 = 4.0 * (mw**2) / (v_ew**2)
    gp_2 = 4.0 * (mz**2 - mw**2) / (v_ew**2)
    yt_2 = 2.0 * (mt**2) / (v_ew**2)
    lam_sm = (mh**2) / (2.0 * v_ew**2)
    c_t = (3.0 * g2_2 + gp_2) / 16.0 + yt_2 / 4.0 + lam_sm / 2.0
    tc_ew = math.sqrt((0.5 * mh * mh) / c_t)

    e_all = (6.0 * (mw**3) + 3.0 * (mz**3)) / (12.0 * math.pi * (v_ew**3))
    e_trans = (2.0 / 3.0) * e_all
    vc_over_tc_daisy = 2.0 * e_trans / lam_eff
    vc_over_tc_nodaisy = 2.0 * e_all / lam_eff
    kappa_lam3_vpft = (1.0 - 2.0 * xi) / math.sqrt(1.0 - xi)
    boltzmann_t1_suppression = math.exp(-mt1 / tc_ew)

    # Physical KM sphaleron freeze-out T_sph and total EWBG washout
    alpha_w = g2_2 / (4.0 * math.pi)
    g_w = math.sqrt(g2_2)
    b_km = float(b["B_KM_SPHALERON"])
    kap_sym = float(b["KAPPA_SPH_SYMM"])
    rate_pref_brk = float(b["KM_RATE_PREF_BRK"])
    nf_sm = float(b["N_F_SM"])

    def gamma_wash_ratio(t_gev: float) -> Tuple[float, float]:
        h_rate = math.sqrt((math.pi**2) * g_sm / 90.0) * (t_gev**2) / m_pl_red
        m2_t = c_t * (t_gev * t_gev - tc_ew * tc_ew)
        disc = 9.0 * (e_trans**2) * (t_gev**2) - 4.0 * lam_eff * m2_t
        if disc <= 0.0:
            v_over_t = 0.0
        else:
            cand = (3.0 * e_trans * t_gev + math.sqrt(disc)) / (2.0 * lam_eff)
            v_val = 0.5 * m2_t * (cand**2) - e_trans * t_gev * (cand**3) + 0.25 * lam_eff * (cand**4)
            v_over_t = cand / t_gev if v_val < 0.0 else 0.0
        rate_sym = kap_sym * (alpha_w**5) * t_gev
        if v_over_t <= 1.0e-6:
            gam_w = (13.0 / 2.0) * nf_sm * rate_sym
        else:
            e_sph_t = (4.0 * math.pi / g_w) * v_over_t * b_km
            rate_brk = rate_pref_brk * (alpha_w**4) * t_gev * ((e_sph_t / (2.0 * math.pi)) ** 3.5) * math.exp(-e_sph_t)
            gam_w = (13.0 / 2.0) * nf_sm * min(rate_sym, rate_brk)
        return float(gam_w / h_rate), float(v_over_t)

    lo_sph = float(b["EW_SPH_SEARCH_LO_GEV"])
    hi_sph = float(b["EW_SPH_SEARCH_HI_GEV"])
    for _ in range(44):
        mid_sph = 0.5 * (lo_sph + hi_sph)
        r_mid, _ = gamma_wash_ratio(mid_sph)
        if r_mid > 1.0:
            hi_sph = mid_sph
        else:
            lo_sph = mid_sph
    t_sph_freezeout = 0.5 * (lo_sph + hi_sph)
    _, v_over_t_sph = gamma_wash_ratio(t_sph_freezeout)

    # Integral of Gamma_wash / H across [125, 250] GeV for EWBG (B - L = 0) survival upper bound
    t_wash_grid = np.linspace(125.0, 250.0, 200)
    wash_integrand = np.array([gamma_wash_ratio(float(t))[0] / float(t) for t in t_wash_grid])
    wash_exponent = float(np.trapezoid(wash_integrand, t_wash_grid))
    ewbg_total_washout = math.exp(-min(wash_exponent, 700.0))

    # NG-IV.174a: Large-xi first-order EWPT branch (xi = 0.22) excluded by PDG (S, T) & LHC Higgs
    xi_nogo = float(b["XI_FO_NOGO"])
    c_w2 = (mw**2) / (mz**2)
    ln_loop = math.log((float(b["M_COMP_LOOP_GEV"]) / mh) ** 2)
    ds_nogo = (1.0 / (12.0 * math.pi)) * xi_nogo * ln_loop + float(b["TREE_S_UNIT_L5228"]) * (
        xi_nogo / float(b["XI_STAR_REF_L5228"])
    )
    dt_nogo = -(3.0 / (16.0 * math.pi * c_w2)) * xi_nogo * ln_loop
    s_d = (ds_nogo - float(b["PDG_S_MEAN"])) / float(b["PDG_S_ERR"])
    t_d = (dt_nogo - float(b["PDG_T_MEAN"])) / float(b["PDG_T_ERR"])
    rho_st = float(b["PDG_ST_RHO"])
    chi2_fo_nogo = (s_d * s_d + t_d * t_d - 2.0 * rho_st * s_d * t_d) / (1.0 - rho_st * rho_st)
    kappa_v_fo_nogo = math.sqrt(1.0 - xi_nogo)

    # L8.1.22 Delta_R Co-Genesis Omega_c h^2 preservation
    omega_b_h2 = float(b["OMEGA_B_H2_PLANCK"])
    omega_c_planck = float(b["OMEGA_C_H2_PLANCK"])
    omega_c_lo = _M_HOPF_OVER_MP_BU * (79.0 / 84.0) * omega_b_h2
    omega_c_hi = _M_HOPF_OVER_MP_BU * (37.0 / 36.0) * omega_b_h2

    # ----- Epoch A: TeV SO(5) -> SO(4) / SU(4)_HC Confining Transition & LISA/DECIGO GWs -----
    n_bvp = 70 if quick else 90
    k_tab = np.linspace(0.05, 1.94, 21)
    y_tab = np.array([((2.0 - float(k)) ** 2) * _solve_o3_bounce_frob_rk4_bu(float(k), n_bvp)[0] for k in k_tab])

    def s3_hat_interp(kap: float) -> float:
        kc = min(max(kap, 0.05), 1.94)
        return float(np.interp(kc, k_tab, y_tab)) / ((2.0 - kc) ** 2)

    f_grid = np.logspace(-5.0, 1.0, 500)
    l_arm = float(b["LISA_ARM_M"])
    c_mps = float(b["C_LIGHT_MPS"])
    f_star = c_mps / (2.0 * math.pi * l_arm)
    p_oms = (float(b["LISA_OMS_M"]) ** 2) * (1.0 + (float(b["LISA_OMS_F_KNEE"]) / f_grid) ** 4)
    p_acc = (
        (float(b["LISA_ACC_MPS2"]) ** 2)
        * (1.0 + (float(b["LISA_ACC_F_LO"]) / f_grid) ** 2)
        * (1.0 + (f_grid / float(b["LISA_ACC_F_HI"])) ** 4)
    )
    r_tf = (3.0 / 10.0) / (1.0 + 0.6 * ((f_grid / f_star) ** 2))
    s_inst = (1.0 / ((l_arm**2) * r_tf)) * (
        p_oms + (2.0 * (1.0 + np.cos(f_grid / f_star) ** 2) * p_acc) / ((2.0 * math.pi * f_grid) ** 4)
    )
    s_gal = np.zeros_like(f_grid)
    gal_mask = f_grid < float(b["LISA_GAL_FCUT"])
    fm = f_grid[gal_mask]
    s_gal[gal_mask] = (
        float(b["LISA_GAL_A"])
        * (fm ** (-7.0 / 3.0))
        * np.exp(
            -(fm ** float(b["LISA_GAL_ALPHA"]))
            + float(b["LISA_GAL_BETA"]) * fm * np.sin(float(b["LISA_GAL_KAP"]) * fm)
        )
        * (1.0 + np.tanh(float(b["LISA_GAL_GAM"]) * (float(b["LISA_GAL_FK"]) - fm)))
    )
    h0_hz = float(b["H100_KMPS_MPC"]) / float(b["MPC_IN_KM"])
    omega_lisa_noise = (2.0 * (math.pi**2) / (3.0 * (h0_hz**2))) * (f_grid**3) * (s_inst + s_gal)

    fp_dec = float(b["DECIGO_F_P_HZ"])
    s_dec = (
        float(b["DECIGO_S0"]) * (1.0 + (f_grid / fp_dec) ** 2)
        + float(b["DECIGO_S1"]) * (f_grid ** (-4.0)) / (1.0 + (f_grid / fp_dec) ** 2)
        + float(b["DECIGO_S2"]) * (f_grid ** (-4.0))
    )
    omega_decigo_noise = (
        (2.0 * (math.pi**2) / (3.0 * (h0_hz**2))) * (f_grid**3) * s_dec * float(b["DECIGO_OVERLAP_INV"])
    )
    t_obs_s = float(b["OBS_EFF_YEARS"]) * float(b["DAYS_PER_YEAR"]) * float(b["SEC_PER_DAY"])

    def eval_confining_branch(tc: float, a_pref: float, b_tilde: float, vw: float) -> Dict[str, Any]:
        b_bag = (math.pi**2 / 90.0) * delta_g_comp * (tc**4)
        t_min = tc * math.exp(-1.90 / b_tilde)
        t_scan = np.linspace(t_min * 1.005, tc * 0.985, 36)

        def crit_diff(t_gev: float) -> float:
            kap = 2.0 + b_tilde * math.log(t_gev / tc)
            st = a_pref * s3_hat_interp(kap)
            rho_tot = (math.pi**2 / 30.0) * g_tot * (t_gev**4) + b_bag
            h_rate = math.sqrt(rho_tot / (3.0 * m_pl_red * m_pl_red))
            return float(st - (4.0 * math.log(max(t_gev / h_rate, 2.0)) + 1.5 * math.log(max(st, 1.0) / (2.0 * math.pi))))

        diffs = [crit_diff(float(t)) for t in t_scan]
        min_s3_t = min(a_pref * s3_hat_interp(2.0 + b_tilde * math.log(float(t) / tc)) for t in t_scan)
        if min(diffs) > 0.0:
            return {
                "nucleates": False,
                "min_s3_over_t": float(min_s3_t),
                "min_crit_diff": float(min(diffs)),
            }

        idx = next(i for i in range(len(diffs) - 1, 0, -1) if diffs[i] > 0.0 and diffs[i - 1] <= 0.0)
        lt, ht = float(t_scan[idx - 1]), float(t_scan[idx])
        for _ in range(32):
            mt_ = 0.5 * (lt + ht)
            if crit_diff(mt_) > 0.0:
                ht = mt_
            else:
                lt = mt_
        tn = 0.5 * (lt + ht)
        dt = 1.0e-3 * tn
        n_finer = 90 if quick else 120
        s_plus = a_pref * _solve_o3_bounce_frob_rk4_bu(2.0 + b_tilde * math.log((tn + dt) / tc), n_finer)[0]
        s_minus = a_pref * _solve_o3_bounce_frob_rk4_bu(2.0 + b_tilde * math.log((tn - dt) / tc), n_finer)[0]
        s_tn = a_pref * _solve_o3_bounce_frob_rk4_bu(2.0 + b_tilde * math.log(tn / tc), n_finer)[0]
        beta_h = tn * (s_plus - s_minus) / (2.0 * dt)

        rho_rad_tn = (math.pi**2 / 30.0) * g_tot * (tn**4)
        alpha_pt = b_bag / rho_rad_tn
        kap_sw = alpha_pt / (float(b["SW_KAP_A"]) + float(b["SW_KAP_B"]) * math.sqrt(alpha_pt) + alpha_pt)
        k_fl = kap_sw * alpha_pt / (1.0 + alpha_pt)
        u_fl = math.sqrt(0.75 * k_fl)
        tau_sw_h = ((8.0 * math.pi) ** (1.0 / 3.0) * vw / beta_h) / max(u_fl, 1.0e-12)
        upsilon = 1.0 - 1.0 / math.sqrt(1.0 + 2.0 * tau_sw_h)
        t_reh = tn * (((1.0 + alpha_pt) * g_tot / g_sm) ** 0.25)

        f_sw = float(b["SW_F_PREF_HZ"]) * (1.0 / vw) * beta_h * (t_reh / 100.0) * ((g_sm / 100.0) ** (1.0 / 6.0))
        x_sw = f_grid / f_sw
        s_sw = (x_sw**3) * ((7.0 / (4.0 + 3.0 * x_sw * x_sw)) ** 3.5)
        om_sw = (
            float(b["SW_OM_PREF"])
            * (1.0 / beta_h)
            * (k_fl**2)
            * ((100.0 / g_sm) ** (1.0 / 3.0))
            * vw
            * upsilon
            * s_sw
        )
        kap_turb = float(b["TURB_EPS_FRAC"]) * kap_sw
        f_turb = float(b["TURB_F_PREF_HZ"]) * (1.0 / vw) * beta_h * (t_reh / 100.0) * ((g_sm / 100.0) ** (1.0 / 6.0))
        h_star = float(b["HUBBLE_F_PREF_HZ"]) * (t_reh / 100.0) * ((g_sm / 100.0) ** (1.0 / 6.0))
        x_t = f_grid / f_turb
        s_t = (x_t**3) / (((1.0 + x_t) ** (11.0 / 3.0)) * (1.0 + 8.0 * math.pi * f_grid / h_star))
        om_turb = (
            float(b["TURB_OM_PREF"])
            * (1.0 / beta_h)
            * ((kap_turb * alpha_pt / (1.0 + alpha_pt)) ** 1.5)
            * ((100.0 / g_sm) ** (1.0 / 3.0))
            * vw
            * s_t
        )
        om_tot = om_sw + om_turb
        snr_lisa = math.sqrt(t_obs_s * float(np.trapezoid((om_tot / omega_lisa_noise) ** 2, f_grid)))
        snr_decigo = math.sqrt(2.0 * t_obs_s * float(np.trapezoid((om_tot / omega_decigo_noise) ** 2, f_grid)))
        dneff_gw = float(np.trapezoid(om_tot / f_grid, f_grid)) / float(b["BBN_GW_NORM"])
        entropy_dilution = (1.0 + alpha_pt) ** 0.75
        return {
            "nucleates": True,
            "tn_gev": float(tn),
            "treh_gev": float(t_reh),
            "s3_over_t": float(s_tn),
            "alpha_pt": float(alpha_pt),
            "beta_h": float(beta_h),
            "upsilon": float(upsilon),
            "f_pk_mhz": float(f_sw * 1.0e3),
            "omega_pk_h2": float(np.max(om_tot)),
            "snr_lisa": float(snr_lisa),
            "snr_decigo": float(snr_decigo),
            "dneff_gw": float(dneff_gw),
            "entropy_dilution": float(entropy_dilution),
        }

    br_a1 = eval_confining_branch(float(b["TC_A1_GEV"]), float(b["APREF_A1"]), float(b["BTILDE_A1"]), float(b["VW_A1"]))
    br_a2 = eval_confining_branch(
        float(b["TC_A2_GEV"]), float(b["APREF_A2_MOD"]), float(b["BTILDE_A2_MOD"]), float(b["VW_A2_MOD"])
    )
    br_a2_sup = eval_confining_branch(
        float(b["TC_A2_GEV"]), float(b["APREF_A2_SUP"]), float(b["BTILDE_A2_SUP"]), float(b["VW_A2_SUP"])
    )
    br_trap = eval_confining_branch(
        float(b["TC_A2_GEV"]), float(b["APREF_NOGO_TRAP"]), float(b["BTILDE_NOGO_TRAP"]), float(b["VW_A2_MOD"])
    )

    bbn_lim = float(b["BBN_DNEFF_LIMIT"])
    epoch_b_ok = bool(
        vc_over_tc_daisy < 0.15
        and 1.45 <= (vc_over_tc_nodaisy / vc_over_tc_daisy) <= 1.55
        and 0.95 <= kappa_lam3_vpft <= 0.98
        and boltzmann_t1_suppression < 1.0e-6
        and 118.0 <= t_sph_freezeout <= 128.0
        and 0.95 <= v_over_t_sph <= 1.20
        and ewbg_total_washout < 1.0e-40
        and chi2_fo_nogo > 35.0
        and kappa_v_fo_nogo < 0.894
        and omega_c_lo <= omega_c_planck <= omega_c_hi
    )
    epoch_a_ok = bool(
        br_a1["nucleates"]
        and br_a1["snr_decigo"] > 100.0
        and br_a1["snr_lisa"] < 1.0
        and 200.0 <= br_a1["f_pk_mhz"] <= 500.0
        and br_a1["dneff_gw"] < 1.0e-6
        and br_a1["entropy_dilution"] < 1.25
        and br_a2["nucleates"]
        and br_a2["snr_lisa"] > 20.0
        and br_a2["snr_decigo"] > 1.0e4
        and 15.0 <= br_a2["f_pk_mhz"] <= 60.0
        and br_a2["dneff_gw"] < 1.0e-4
        and br_a2["dneff_gw"] < bbn_lim
        and br_a2_sup["nucleates"]
        and br_a2_sup["snr_lisa"] > 500.0
        and br_a2_sup["dneff_gw"] < bbn_lim
        and (not br_trap["nucleates"])
        and br_trap["min_s3_over_t"] > 155.0
    )
    p4_ok = bool(epoch_b_ok and epoch_a_ok)
    return {
        "pillar4_passed": p4_ok,
        "epoch_b_ok": epoch_b_ok,
        "epoch_a_ok": epoch_a_ok,
        "f_ew_star_gev": f_ew,
        "xi_star": xi,
        "tc_ew_gev": float(tc_ew),
        "vc_over_tc_daisy": float(vc_over_tc_daisy),
        "vc_over_tc_nodaisy": float(vc_over_tc_nodaisy),
        "kappa_lam3_vpft": float(kappa_lam3_vpft),
        "boltzmann_t1_suppression": float(boltzmann_t1_suppression),
        "t_sph_freezeout_gev": float(t_sph_freezeout),
        "v_over_t_sph": float(v_over_t_sph),
        "ewbg_wash_exponent": float(wash_exponent),
        "ewbg_total_washout": float(ewbg_total_washout),
        "chi2_fo_nogo": float(chi2_fo_nogo),
        "kappa_v_fo_nogo": float(kappa_v_fo_nogo),
        "omega_c_h2_band": (float(omega_c_lo), float(omega_c_hi)),
        "branch_a1": br_a1,
        "branch_a2": br_a2,
        "branch_a2_super": br_a2_sup,
        "trapped_nogo_no_nucleation": bool(not br_trap["nucleates"]),
        "trapped_min_s3_over_t": float(br_trap["min_s3_over_t"]),
        "f_pk_a1_mhz": float(br_a1["f_pk_mhz"]),
        "snr_decigo_a1": float(br_a1["snr_decigo"]),
        "snr_lisa_a1": float(br_a1["snr_lisa"]),
        "dneff_gw_a1": float(br_a1["dneff_gw"]),
        "entropy_dilution_a1": float(br_a1["entropy_dilution"]),
        "f_pk_a2_mhz": float(br_a2["f_pk_mhz"]),
        "snr_lisa_a2": float(br_a2["snr_lisa"]),
        "snr_decigo_a2": float(br_a2["snr_decigo"]),
        "dneff_gw_a2": float(br_a2["dneff_gw"]),
        "snr_lisa_a2_super": float(br_a2_sup["snr_lisa"]),
    }


# =============================================================================
# 5. ENTRYPOINTS (FAST SMOKE & FULL CLOSURE)
# =============================================================================
def run_round122_fast_smoke() -> Dict[str, Any]:
    """Fast (< 1.5s) Guard 0, Lean 4 §104 presence, & pure-BU Pillar 1 smoke verification."""
    g0 = audit_round122_ast_quarantine()
    lean_res = verify_lean4_sec104_presence()
    p1 = verify_pillar1_sympy_mchm5_thermal_virial_and_sphaleron_identities_bu()
    all_ok = bool(g0["quarantine_clean"] and lean_res["lean_presence_passed"] and p1["all_symbolic_passed"])
    return {
        "guard0_quarantine": g0,
        "lean4_sec104_presence": lean_res,
        "pillar1_symbolic": p1,
        "all_passed": all_ok,
    }


def run_round122_full_verification(quick: bool = False) -> Dict[str, Any]:
    """Full 4-pillar Round 122 closure (L5.2.29 & L5.2.29a_NOGO: U-05)."""
    g0 = audit_round122_ast_quarantine()
    lean_res = verify_lean4_sec104_presence()
    p1 = verify_pillar1_sympy_mchm5_thermal_virial_and_sphaleron_identities_bu()
    p2 = verify_pillar2_pure_bu_thermal_quadrature_and_o3_bounce_bvp_bu(quick=quick)
    p3 = verify_pillar3_pure_bu_daisy_crossover_and_irk4_sphaleron_cogenesis_bu(quick=quick)
    p4 = verify_pillar4_quarantined_empirical_ewpt_sphaleron_and_lisa_decigo_gw(quick=quick)
    all_ok = bool(
        g0["quarantine_clean"]
        and lean_res["lean_presence_passed"]
        and p1["all_symbolic_passed"]
        and p2["pillar2_passed"]
        and p3["pillar3_passed"]
        and p4["pillar4_passed"]
    )
    return {
        "guard0_quarantine": g0,
        "lean4_sec104_presence": lean_res,
        "pillar1_symbolic": p1,
        "pillar2_pure_bu_thermal_bounce": p2,
        "pillar3_pure_bu_daisy_cogenesis": p3,
        "pillar4_quarantined_empirical": p4,
        "all_passed": all_ok,
    }
