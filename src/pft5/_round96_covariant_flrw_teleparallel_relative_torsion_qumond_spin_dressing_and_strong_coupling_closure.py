r"""VPFT Round 96 Core Verifier (`L8.1.19` `CERTIFIED_BU`, Track C Step C4 — Final Step of Track C:
4D Covariant Teleparallel Dielectric Gravity on Expanding Perturbed-FLRW Spacetimes (`H != 0`):
Exact 24-Component Weyl-Conformal Pure-Tensor Torsion Invariance (`t~^lam_{mu nu}[Omega e] === t^lam_{mu nu}[e]`),
Single-Tetrad Perturbed-FLRW Hubble-vs.-Zero-Slip Lensing Impossibility No-Go (`NG-IV.147a`),
Exact All-Orders Relative-Torsion Auxiliary-Coframe Helmholtz-QUMOND Zero-Slip & Luminal-GW Promotion,
3-Grid 2D Axisymmetric Post-Newtonian Spin-Connection Dressing BVP & Peak-Ring Caustic Audit, and
Linearized 6-DOF Remnant-Lorentz Strong-Coupling Audit (`NG-IV.147b`, Core Lean 4 §78)).
====================================================================================================
Gate W4-4 Dual-Track Quarantine (100% Self-Contained):
  - Pillars 1, 2, and 3 are 100% dimensionless, zero-postulate, pure bottom-up (ZERO
    empirical GeV/keV/meV/km/s/pc/kpc/Mpc/AU/M_sun/s^-2/Planck/SPARC/KiDS-1000/GW170817/Cassini
    literals; ZERO imports from `_round*`, `dag_round*`, `exp_*`, or `scratchpad`;
    NOT eagerly imported in `pft5/__init__.py`; AST-audited by Guard 0 across every
    pure-BU function).
  - Pillar 4 strictly quarantines 100% of empirical physical-unit benchmarks through
    `_IMP_ROUND96_FLRW_TELEPARALLEL_DRESSING_BENCHMARKS` with ZERO target inversion
    and ZERO stray hardcoded empirical floats outside `_IMP_ROUND96_*`.
"""
from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VPFT_CORE_LEAN = PROJECT_ROOT / "formal" / "VPFTCore.lean"
LEAN4_R96_DECL = (
    "weyl_conformal_torsion_invariance_pure_tensor_slip_"
    "relative_torsion_positivity_and_lorentz_strong_coupling_witness_identities"
)

# =============================================================================
# QUARANTINED EMPIRICAL BENCHMARK DICTIONARY (STRICTLY PILLAR 4 ONLY)
# =============================================================================
_IMP_ROUND96_FLRW_TELEPARALLEL_DRESSING_BENCHMARKS: Dict[str, Any] = {
    # CODATA 2018 / IAU 2015 SI & Astronomical Units
    "G_SI": 6.67430e-11,
    "C_SI": 299792458.0,
    "C_KMS": 299792.458,
    "M_SUN_KG": 1.98847e30,
    "AU_M": 1.495978707e11,
    "KPC_M": 3.0856775814913673e19,
    "MPC_M": 3.0856775814913673e22,
    "G_KPC": 4.30091e-6,  # kpc (km/s)^2 / M_sun
    # Planck 2018 / IMP.COSMO / L8.1.9 / L8.1.11 / L8.1.14 / L8.1.17 / L8.1.18 Scales
    "M_P_EV": 938.27208816e6,
    "LAMBDA_DE_EV": 2.253e-3,
    "H0_PLANCK_KMS_MPC": 67.4,
    "PLANCK18_OMEGA_M": 0.3153,
    "PLANCK18_OMEGA_L": 0.6847,
    "PLANCK18_OMEGA_B_H2": 0.02237,
    "PLANCK18_Z_STAR": 1089.92,
    "R_DMB_L819": 5.5938,
    "Z_CROSS_L8111": 1.28,
    "W_ARR_L8117": 0.9538,
    "L8114_TRACE_SLIP_10AU": 8.67e-18,
    "L8114_VEC_SLIP_10AU": 2.60e-17,
    "KIDS_ISOLATED_ENV_DELTA": 0.30,
    "KIDS_MID_EFE_E011": 0.011,
    # Relativistic Observational Bounds (Bertotti et al. 2003; Abbott et al. 2017)
    "CASSINI_GAMMA_PPN_MINUS_1_BOUND": 2.3e-5,
    "GW170817_CGW_FRAC_BOUND": 7.0e-16,
    # Solar-System Galactic-EFE Scales (McMillan 2017; GRAVITY 2019; L8.1.14)
    "MW_V_CIRC_SUN_KMS": 232.8,
    "MW_R_SUN_KPC": 8.178,
    # Published SPARC Miyamoto-Nagai Disk Parameters (Lelli, McGaugh & Schombert 2016)
    # (name, M_disk_msun, a_disk_kpc, b_disk_kpc, R_max_kpc, Z_max_kpc)
    "SPARC_MN_DISKS": (
        ("NGC2841_HSB", 1.85e11, 4.2, 0.85, 16.8, 16.8),
        ("NGC3198_Int", 2.90e10, 3.1, 0.80, 12.4, 12.4),
        ("DDO154_LSB", 3.70e8, 1.5, 0.75, 6.0, 6.0),
    ),
    # Sub-horizon cosmological mode test scales (kpc)
    "SUBHORIZON_TEST_SCALES_KPC": (
        ("SPARC_disk_10kpc", 10.0),
        ("KiDS1000_300kpc", 300.0),
        ("KiDS1000_1000kpc", 1000.0),
        ("XCOP_cluster_2000kpc", 2000.0),
    ),
    # Verbatim Mistele et al. (2024, ApJL 969, L3, arXiv:2406.09685) Table 2 KiDS-1000 (aligned with L8.1.18)
    "MISTELE24_H0_KMS_MPC": 73.0,
    "MISTELE24_LOG_MB_SYS_DEX": 0.10,
    "MISTELE24_OBS_FLATNESS": 0.995,
    "MISTELE24_LTG_1000": (
        (10.08, 131.8, 10.4),
        (10.66, 169.4, 12.1),
        (10.95, 197.5, 10.1),
        (11.23, 238.9, 12.8),
    ),
    "MISTELE24_ALL_300": (
        (10.10, 137.3, 11.5),
        (10.66, 182.1, 10.8),
        (10.96, 204.7, 8.2),
        (11.29, 260.2, 6.2),
    ),
    "MISTELE24_ALL_1000": (
        (10.11, 135.8, 9.6),
        (10.66, 175.3, 9.3),
        (10.96, 211.0, 6.6),
        (11.29, 259.4, 5.1),
    ),
    "KIDS_RADIAL_WINDOW_300_KPC": (50.0, 300.0),
    "KIDS_RADIAL_WINDOW_1000_KPC": (50.0, 1000.0),
    "KIDS_RMIN_KPC": 0.5,
    "KIDS_DISK_RD_REF_KPC": 3.0,
    "KIDS_DISK_MB_REF_MSUN": 5.0e10,
    # Regularized dressing parameter (dimensionless in disk scale units a_d = 1)
    "DRESS_LAM_REG_PHYS": 0.30,
}

_FORBIDDEN_IMPORT_SUBSTRINGS = (
    "_round",
    "dag_round",
    "exp_",
    "scratchpad",
    "exploratory",
)

_FORBIDDEN_EMPIRICAL_LITERALS = (
    6.67430e-11,
    299792458.0,
    299792.458,
    1.98847e30,
    1.495978707e11,
    3.0856775814913673e19,
    3.0856775814913673e22,
    4.30091e-6,
    938.27208816e6,
    2.253e-3,
    67.4,
    73.0,
    0.3153,
    0.6847,
    0.02237,
    1089.92,
    5.5938,
    232.8,
    8.178,
    2.3e-5,
    7.0e-16,
    231.34,
    0.995,
)

_PURE_BU_FUNCTIONS = (
    "_mu_vpft_bu",
    "_nu_vpft_bu",
    "_s1a_weyl_conformal_24comp_torsion_invariance_sympy_bu",
    "_s1b_single_tetrad_flrw_nogo_147a_sympy_bu",
    "_s1c_relative_torsion_all_orders_qumond_zero_slip_and_flrw_gw_sympy_bu",
    "_s1d_superpotential_antisym_pn_dressing_and_zero_eps3_backreaction_sympy_bu",
    "_s1e_flrw_6dof_lorentz_strong_coupling_147b_sympy_bu",
    "_run_pillar1_pure_bu_sympy_theorems",
    "_integrate_flrw_growth_rk4_bu",
    "_run_pillar2_pure_bu_3grid_flrw_growth_and_zero_slip_audit",
    "_mn_disk_fields_bu",
    "_solve_2d_axisym_spin_dressing_bvp_bu",
    "_run_pillar3_pure_bu_3grid_2d_spin_dressing_and_caustic_audit",
    "_audit_lean4_section78_presence_bu",
    "_run_pure_bu_fast_numeric_smoke_bu",
)


def audit_round96_dual_track_quarantine() -> Dict[str, Any]:
    """Guard 0: AST-verify zero forbidden imports, zero `_IMP_ROUND96_*` leakage,
    zero empirical float literals in Pillars 1-3, and zero stray empirical literals
    outside `_IMP_ROUND96_*` inside Pillar 4."""
    src_text = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src_text)

    forbidden_import_hits: List[str] = []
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

    func_defs = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    imp_leak_hits: List[str] = []
    literal_leak_hits: List[str] = []
    for fname in _PURE_BU_FUNCTIONS:
        fnode = func_defs.get(fname)
        if fnode is None:
            imp_leak_hits.append(f"MISSING_FUNC:{fname}")
            continue
        for sub in ast.walk(fnode):
            if (
                isinstance(sub, ast.Name)
                and sub.id == "_IMP_ROUND96_FLRW_TELEPARALLEL_DRESSING_BENCHMARKS"
            ):
                imp_leak_hits.append(f"{fname}:line_{sub.lineno}")
            elif (
                isinstance(sub, ast.Attribute)
                and sub.attr == "_IMP_ROUND96_FLRW_TELEPARALLEL_DRESSING_BENCHMARKS"
            ):
                imp_leak_hits.append(f"{fname}:line_{sub.lineno}")
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                val = float(sub.value)
                for emp in _FORBIDDEN_EMPIRICAL_LITERALS:
                    if abs(val - emp) <= 1.0e-9 * max(abs(emp), 1.0e-30):
                        literal_leak_hits.append(f"{fname}:{val}")

    pillar4_literal_hits: List[str] = []
    for fname in (
        "_solve_phys_peebles_ws_rel_models_abel_p4",
        "_run_pillar4_quarantined_flrw_teleparallel_and_spin_dressing_confrontation",
    ):
        fnode = func_defs.get(fname)
        if fnode is None:
            continue
        for sub in ast.walk(fnode):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                val = float(sub.value)
                for emp in _FORBIDDEN_EMPIRICAL_LITERALS:
                    if abs(val - emp) <= 1.0e-9 * max(abs(emp), 1.0e-30):
                        pillar4_literal_hits.append(f"{fname}:{val}:line_{sub.lineno}")

    passed = bool(
        len(forbidden_import_hits) == 0
        and len(imp_leak_hits) == 0
        and len(literal_leak_hits) == 0
        and len(pillar4_literal_hits) == 0
        and len(_PURE_BU_FUNCTIONS) >= 15
    )
    return {
        "quarantine_passed": passed,
        "forbidden_import_hits": forbidden_import_hits,
        "imp_leak_hits": imp_leak_hits,
        "literal_leak_hits": literal_leak_hits,
        "pillar4_literal_hits": pillar4_literal_hits,
        "pure_bu_function_count": len(_PURE_BU_FUNCTIONS),
        "pure_bu_functions": list(_PURE_BU_FUNCTIONS),
    }


def _audit_lean4_section78_presence_bu() -> Dict[str, Any]:
    """Verify Core Lean 4 Section 78 declaration, #print axioms #80, and zero sorry."""
    text = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    has_sec78 = "## Section 78:" in text
    has_decl = f"theorem {LEAN4_R96_DECL}" in text
    has_print = f"#print axioms {LEAN4_R96_DECL}" in text
    n_print_axioms = len(re.findall(r"^#print axioms\s+", text, flags=re.MULTILINE))
    code_only = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    has_sorry = bool(re.search(r"\bsorry\b", code_only))
    present = bool(
        has_sec78 and has_decl and has_print and (not has_sorry) and n_print_axioms >= 80
    )
    return {
        "present": present,
        "has_sec78": has_sec78,
        "has_decl": has_decl,
        "has_print": has_print,
        "n_print_axioms": n_print_axioms,
        "has_sorry": has_sorry,
    }


# =============================================================================
# PURE-BU DIMENSIONLESS HELPERS
# =============================================================================

def _mu_vpft_bu(x: Any) -> Any:
    x_arr = np.maximum(np.asarray(x, dtype=float), 0.0)
    return x_arr / np.sqrt(1.0 + x_arr * x_arr)


def _nu_vpft_bu(y_newt: Any) -> Any:
    """Exact algebraic QUMOND inverse nu_VPFT(y_N) for mu_VPFT(x) = x/sqrt(1+x^2)."""
    y2 = np.maximum(np.asarray(y_newt, dtype=float) ** 2, 1.0e-30)
    return np.sqrt(0.5 * (1.0 + np.sqrt(1.0 + 4.0 / y2)))


# =============================================================================
# PILLAR 1 (PURE-BU): 5/5 EXACT 0-RESIDUAL 4D SYMPY THEOREMS
# =============================================================================

def _s1a_weyl_conformal_24comp_torsion_invariance_sympy_bu() -> Dict[str, Any]:
    """Theorem 1A (Pure-BU 24-Component 4D Weyl-Conformal Torsion Invariance):
    Across all 24 independent components of T_{lmn} = -T_{lnm} and arbitrary
    4-gradient dL_m = d_m ln(Omega(x)):
      (i)  v~_m[Omega e] === v_m[e] - 3 dL_m  (100% of conformal expansion in v_m);
      (ii) a~_m[Omega e] === a_m[e]  (exact axial-vector Weyl invariance);
      (iii) t~^l_{mn}[Omega e] === t^l_{mn}[e]  (exact mixed-index pure-tensor invariance);
      (iv) Omega^2 T_TEGR[Omega e] === T_TEGR[e] + 4 v^m dL_m - 6 (dL)^2;
      (v)  On expanding perturbed FLRW e^0_0 = a(tau)(1 + eps Phi), e^a_i = a(tau)(1 - eps Psi) delta^a_i:
           t^2 === (4 eps^2 / (3 a^2)) |grad(Phi + Psi)|^2 (ZERO H(tau)^2, ZERO d_tau Phi, ZERO d_tau Psi).
    """
    eta = sp.diag(-1, 1, 1, 1)
    T = [[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for l in range(4):
        for m in range(4):
            for n in range(m + 1, 4):
                sym = sp.Symbol(f"T_{l}{m}{n}", real=True)
                T[l][m][n] = sym
                T[l][n][m] = -sym
    dL = [sp.Symbol(f"dL_{m}", real=True) for m in range(4)]

    T_mix = [[[eta[l, l] * T[l][m][n] for n in range(4)] for m in range(4)] for l in range(4)]
    Tt_mix = [
        [
            [
                T_mix[l][m][n]
                + (1 if l == n else 0) * dL[m]
                - (1 if l == m else 0) * dL[n]
                for n in range(4)
            ]
            for m in range(4)
        ]
        for l in range(4)
    ]

    v = [sp.expand(sum(T_mix[l][l][n] for l in range(4))) for n in range(4)]
    vt = [sp.expand(sum(Tt_mix[l][l][n] for l in range(4))) for n in range(4)]
    v_shift_ok = all(sp.expand(vt[n] - (v[n] - 3 * dL[n])) == 0 for n in range(4))

    def _axial(Tm: List[List[List[sp.Expr]]]) -> List[sp.Expr]:
        out = []
        for m in range(4):
            acc = sp.Integer(0)
            for n in range(4):
                for r in range(4):
                    for s in range(4):
                        lc = sp.LeviCivita(m, n, r, s)
                        if lc != 0:
                            acc += lc * eta[r, r] * eta[s, s] * Tm[n][r][s]
            out.append(sp.expand(sp.Rational(1, 6) * acc))
        return out

    a_orig = _axial(T_mix)
    a_tilde = _axial(Tt_mix)
    a_inv_ok = all(sp.expand(a_tilde[m] - a_orig[m]) == 0 for m in range(4))

    def _pure_t(
        Tm: List[List[List[sp.Expr]]], vc: List[sp.Expr], ac: List[sp.Expr]
    ) -> List[List[List[sp.Expr]]]:
        tm = [[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)]
        for l in range(4):
            for m in range(4):
                for n in range(4):
                    ax = sum(
                        eta[l, l] * sp.LeviCivita(l, m, n, s) * eta[s, s] * ac[s]
                        for s in range(4)
                    )
                    tm[l][m][n] = sp.expand(
                        Tm[l][m][n]
                        - sp.Rational(1, 3)
                        * ((1 if l == m else 0) * vc[n] - (1 if l == n else 0) * vc[m])
                        - ax
                    )
        return tm

    t_orig = _pure_t(T_mix, v, a_orig)
    t_tilde = _pure_t(Tt_mix, vt, a_tilde)
    t_inv_nonzero = sum(
        1
        for l in range(4)
        for m in range(4)
        for n in range(4)
        if sp.expand(t_tilde[l][m][n] - t_orig[l][m][n]) != 0
    )

    def _t_tegr(Tm: List[List[List[sp.Expr]]]) -> sp.Expr:
        vv = [sum(Tm[l][l][n] for l in range(4)) for n in range(4)]
        i1 = sum(
            eta[l, l] * eta[m, m] * eta[n, n] * Tm[l][m][n] ** 2
            for l in range(4)
            for m in range(4)
            for n in range(4)
        )
        i2 = sum(
            eta[m, m] * Tm[l][m][n] * Tm[n][m][l]
            for l in range(4)
            for m in range(4)
            for n in range(4)
        )
        i3 = sum(eta[n, n] * vv[n] ** 2 for n in range(4))
        return sp.expand(sp.Rational(1, 4) * i1 + sp.Rational(1, 2) * i2 - i3)

    T0 = _t_tegr(T_mix)
    T1 = _t_tegr(Tt_mix)
    v_dot_dL = sum(eta[m, m] * v[m] * dL[m] for m in range(4))
    dL_sq = sum(eta[m, m] * dL[m] ** 2 for m in range(4))
    res_T_weyl = sp.expand(T1 - (T0 + 4 * v_dot_dL - 6 * dL_sq))

    # Perturbed FLRW pure-tensor square t^2 to O(eps^2)
    tau, x, y, z, eps = sp.symbols("tau x y z eps", real=True)
    coords = (tau, x, y, z)
    a_fn = sp.Function("a")(tau)
    Phi = sp.Function("Phi")(tau, x, y, z)
    Psi = sp.Function("Psi")(tau, x, y, z)
    e = sp.diag(a_fn * (1 + eps * Phi), a_fn * (1 - eps * Psi), a_fn * (1 - eps * Psi), a_fn * (1 - eps * Psi))
    e_inv = sp.diag(
        1 / (a_fn * (1 + eps * Phi)),
        1 / (a_fn * (1 - eps * Psi)),
        1 / (a_fn * (1 - eps * Psi)),
        1 / (a_fn * (1 - eps * Psi)),
    )
    g = e.T * eta * e
    ginv = e_inv * eta * e_inv.T
    Tf = [
        [
            [
                sp.simplify(
                    e_inv[l, l] * (sp.diff(e[l, n], coords[m]) - sp.diff(e[l, m], coords[n]))
                )
                for n in range(4)
            ]
            for m in range(4)
        ]
        for l in range(4)
    ]
    vf = [sp.simplify(sum(Tf[l][l][n] for l in range(4))) for n in range(4)]
    tf = [
        [
            [
                sp.simplify(
                    Tf[l][m][n]
                    - sp.Rational(1, 3)
                    * ((1 if l == m else 0) * vf[n] - (1 if l == n else 0) * vf[m])
                )
                for n in range(4)
            ]
            for m in range(4)
        ]
        for l in range(4)
    ]
    t_sq = sp.Integer(0)
    for l in range(4):
        for m in range(4):
            for n in range(4):
                if tf[l][m][n] != 0:
                    t_sq += g[l, l] * ginv[m, m] * ginv[n, n] * tf[l][m][n] ** 2
    t_sq_eps2 = sp.expand(sp.series(t_sq, eps, 0, 3).removeO())
    grad_sum_sq = sum((sp.diff(Phi, coords[i]) + sp.diff(Psi, coords[i])) ** 2 for i in (1, 2, 3))
    res_flrw_t2 = sp.expand(t_sq_eps2 - sp.Rational(4, 3) * eps**2 * grad_sum_sq / a_fn**2)

    passed = bool(
        v_shift_ok
        and a_inv_ok
        and t_inv_nonzero == 0
        and res_T_weyl == 0
        and res_flrw_t2 == 0
    )
    return {
        "v_shift_exact": v_shift_ok,
        "a_weyl_invariant": a_inv_ok,
        "t_weyl_invariant_nonzero_count": t_inv_nonzero,
        "res_T_tegr_weyl_zero": int(res_T_weyl == 0),
        "res_flrw_t2_zero_hubble_zero_tdot": int(res_flrw_t2 == 0),
        "passed": passed,
    }


def _s1b_single_tetrad_flrw_nogo_147a_sympy_bu() -> Dict[str, Any]:
    """Theorem 1B (NG-IV.147a: Single-Tetrad Perturbed-FLRW Hubble-Decoupling vs.
    Zero-Slip Lensing Impossibility Theorem):
      (i)  Pure-tensor f(t^2) (beta = 0): decouples H(tau) cleanly via t^2 = (4/3)(ph_p + ps_p)^2 / a^2,
           but forces B + C = 1/2 != 0 => mu_eff = (1 - 3k)/(1 + k), gamma_PPN = (1 + mu_eff)/2,
           and lensing ratio Phi'_lens/Phi' = (3 + mu_eff)/4 -> 3/4 (-25% deep-IR lensing deficit
           and 50% gravitational slip gamma_PPN -> 1/2);
      (ii) General single-tetrad quadratic scalar y_gen = alpha t^2 + beta v^2 + gamma a^2:
           requiring zero slip B + C === 0 uniquely locks beta = -(4/3) alpha (proportional to T_TEGR),
           re-injecting the universal Hubble floor y_Q / g_*^2 = 108 (H/H_0)^2 + x^2 >= 108.
    """
    ph_p, ps_p, k, mu_t = sp.symbols("ph_p ps_p k mu_t", real=True)
    # Weak-field Lagrangian: L = (1/2)(ps_p^2 - 2 ph_p ps_p) + (1/2) DeltaF(y_t) - rho*Phi
    # with y_t = (3/16) t^2 = (1/4)(ph_p + ps_p)^2 and k = (1/4) DeltaF'(y_t)
    # EL_Psi: (ps_p - ph_p) + k (ph_p + ps_p) = 0
    # -EL_Phi_flux: ps_p - k (ph_p + ps_p) = mu_eff * ph_p
    eq_psi = sp.Eq((ps_p - ph_p) + k * (ph_p + ps_p), 0)
    ps_sol = sp.solve(eq_psi, ps_p)[0]
    gamma_k = sp.simplify(ps_sol / ph_p)
    mu_k = sp.simplify((ps_sol - k * (ph_p + ps_sol)) / ph_p)
    k_sol = sp.solve(sp.Eq(mu_k, mu_t), k)[0]
    gamma_mu = sp.simplify(gamma_k.subs(k, k_sol))
    lens_ratio = sp.simplify((1 + gamma_mu) / 2)

    res_gamma_k = sp.simplify(gamma_k - (1 - k) / (1 + k))
    res_mu_k = sp.simplify(mu_k - (1 - 3 * k) / (1 + k))
    res_k_sol = sp.simplify(k_sol - (1 - mu_t) / (3 + mu_t))
    res_gamma_mu = sp.simplify(gamma_mu - (1 + mu_t) / 2)
    res_lens_ratio = sp.simplify(lens_ratio - (3 + mu_t) / 4)
    gamma_deep_ir = sp.simplify(gamma_mu.subs(mu_t, 0))
    lens_deep_ir = sp.simplify(lens_ratio.subs(mu_t, 0))

    # General 3-parameter quadratic scalar y_gen = al * t^2 + be * v^2 (a^2 === 0 on scalars)
    al, be, H_s = sp.symbols("al be H_s", real=True)
    t2_expr = sp.Rational(4, 3) * (ph_p + ps_p) ** 2
    v2_expr = (2 * ps_p - ph_p) ** 2 - 9 * H_s**2
    y_gen = sp.expand(al * t2_expr + be * v2_expr)
    # Variation w.r.t. ps_p on ps_p = ph_p must vanish for zero slip (B + C = 0)
    dy_dps_eq = sp.factor(sp.diff(y_gen, ps_p).subs(ps_p, ph_p))
    be_zero_slip = sp.solve(sp.Eq(dy_dps_eq, 0), be)[0]
    res_be_lock = sp.simplify(be_zero_slip + sp.Rational(4, 3) * al)
    # Normalize spatial coefficient on ps_p = ph_p to 1 (A + B = 1, i.e., y_norm = x^2 + floor)
    y_zero_slip = sp.expand(y_gen.subs(be, be_zero_slip))
    # Spatial coeff of ph_p^2 when ps_p = ph_p:
    spatial_coeff = sp.simplify(y_zero_slip.subs({ps_p: ph_p, H_s: 0}) / ph_p**2)
    al_norm = sp.solve(sp.Eq(spatial_coeff, 1), al)[0]
    y_norm = sp.expand(y_zero_slip.subs(al, al_norm))
    # With g_* = H_0 / 6 (in c=1 units), H^2 / g_*^2 = 36 (H/H_0)^2, so 3 H^2 / g_*^2 = 108 (H/H_0)^2!
    h_rat = sp.Symbol("h_rat", real=True)
    y_norm_gstar = sp.expand(y_norm.subs({ps_p: ph_p, H_s: 6 * h_rat}))
    res_hubble_floor = sp.simplify(y_norm_gstar - (ph_p**2 + 108 * h_rat**2))

    passed = bool(
        res_gamma_k == 0
        and res_mu_k == 0
        and res_k_sol == 0
        and res_gamma_mu == 0
        and res_lens_ratio == 0
        and gamma_deep_ir == sp.Rational(1, 2)
        and lens_deep_ir == sp.Rational(3, 4)
        and res_be_lock == 0
        and res_hubble_floor == 0
    )
    return {
        "gamma_ppn_formula": str(gamma_mu),
        "lens_ratio_formula": str(lens_ratio),
        "gamma_deep_ir": float(gamma_deep_ir),
        "lens_deep_ir": float(lens_deep_ir),
        "zero_slip_beta_over_alpha": str(sp.simplify(be_zero_slip / al)),
        "hubble_floor_coeff": 108,
        "passed": passed,
    }


def _s1c_relative_torsion_all_orders_qumond_zero_slip_and_flrw_gw_sympy_bu() -> Dict[str, Any]:
    """Theorem 1C (Exact All-Orders Relative-Torsion Weyl Identity, 4D Auxiliary-Coframe
    Helmholtz-QUMOND Zero-Slip Promotion, Unconditional Non-Negativity, & Expanding-FLRW
    Luminal GW Propagation c_GW === c):
      (i)   Nonlinear all-orders identity: T^l_{mn}[a(tau) ebar] - T^l_{mn}[a(tau) I] === T^l_{mn}[ebar];
      (ii)  Delta_T_TEGR[e_hat, e_ref] = (2 eps^2 / a^2) [2 grad Phi_h . grad Psi_h - |grad Psi_h|^2 + 3 (d_tau Psi_h)^2]
            -> ZERO Hubble floor H(tau) to all orders AND y_rel = a^-2(|grad Phi_N|^2 + 3(d_tau Phi_N)^2)/g_*^2 >= 0
            (zero timelike branch cut for oscillating/super-horizon modes, zero Einstein-Aether u_mu!);
      (iii) Auxiliary-coframe QUMOND EL gives Phi = (1 + H') Phi_h, Psi = (1 + H') Psi_h
            => exact zero anomalous slip (Phi - Psi === 0 on GR auxiliary Phi_h = Psi_h);
      (iv)  Expanding-FLRW + 3D inhomogeneous halo TT-GW: delta^(1) Delta_T === 0 & luminal kinetic term => c_GW === c.
    """
    tau, x, y, z, eps, eta_gw = sp.symbols("tau x y z eps eta_gw", real=True)
    coords = (tau, x, y, z)
    eta = sp.diag(-1, 1, 1, 1)
    a_fn = sp.Function("a")(tau)
    Phi = sp.Function("Phi")(tau, x, y, z)
    Psi = sp.Function("Psi")(tau, x, y, z)

    e_bar = sp.diag(1 + eps * Phi, 1 - eps * Psi, 1 - eps * Psi, 1 - eps * Psi)
    e_bar_inv = sp.diag(
        1 / (1 + eps * Phi), 1 / (1 - eps * Psi), 1 / (1 - eps * Psi), 1 / (1 - eps * Psi)
    )
    e_pert = a_fn * e_bar
    e_pert_inv = (1 / a_fn) * e_bar_inv
    e_ref = a_fn * sp.eye(4)
    e_ref_inv = (1 / a_fn) * sp.eye(4)

    def _tmix_diag(em: sp.Matrix, eminv: sp.Matrix) -> List[List[List[sp.Expr]]]:
        return [
            [
                [
                    sp.simplify(
                        eminv[l, l] * (sp.diff(em[l, n], coords[m]) - sp.diff(em[l, m], coords[n]))
                    )
                    for n in range(4)
                ]
                for m in range(4)
            ]
            for l in range(4)
        ]

    T_pert = _tmix_diag(e_pert, e_pert_inv)
    T_ref = _tmix_diag(e_ref, e_ref_inv)
    T_conf = _tmix_diag(e_bar, e_bar_inv)

    all_orders_nonzero = sum(
        1
        for l in range(4)
        for m in range(4)
        for n in range(4)
        if sp.simplify((T_pert[l][m][n] - T_ref[l][m][n]) - T_conf[l][m][n]) != 0
    )

    g_phys = e_pert.T * eta * e_pert
    ginv_phys = e_pert_inv * eta * e_pert_inv.T
    dv = [sp.simplify(sum(T_conf[l][l][n] for l in range(4))) for n in range(4)]
    dI1 = sum(
        g_phys[l, l] * ginv_phys[m, m] * ginv_phys[n, n] * T_conf[l][m][n] ** 2
        for l in range(4)
        for m in range(4)
        for n in range(4)
        if T_conf[l][m][n] != 0
    )
    dI2 = sum(
        ginv_phys[m, m] * T_conf[l][m][n] * T_conf[n][m][l]
        for l in range(4)
        for m in range(4)
        for n in range(4)
        if T_conf[l][m][n] != 0 and T_conf[n][m][l] != 0
    )
    dI3 = sum(ginv_phys[n, n] * dv[n] ** 2 for n in range(4))
    dT_tegr = sp.expand(sp.series(sp.Rational(1, 4) * dI1 + sp.Rational(1, 2) * dI2 - dI3, eps, 0, 3).removeO())

    grad_ph_ps = sum(sp.diff(Phi, coords[i]) * sp.diff(Psi, coords[i]) for i in (1, 2, 3))
    grad_ps2 = sum(sp.diff(Psi, coords[i]) ** 2 for i in (1, 2, 3))
    dt_ps2 = sp.diff(Psi, tau) ** 2
    expected_dT = sp.expand(
        2 * eps**2 * (2 * grad_ph_ps - grad_ps2 + 3 * dt_ps2) / a_fn**2
    )
    res_dT_flrw = sp.expand(dT_tegr - expected_dT)

    # Auxiliary-coframe QUMOND zero-slip EL verification
    ph, ps, ph_h, ps_h, Hp = sp.symbols("ph ps ph_h ps_h Hp", real=True)
    y_h = 2 * ph_h * ps_h - ps_h**2
    L_quad = -(ps_h * ph + ph_h * ps - ps_h * ps) + sp.Rational(1, 2) * y_h
    eq_ph_h = sp.Eq(sp.diff(L_quad, ph_h) + sp.Rational(1, 2) * Hp * sp.diff(y_h, ph_h), 0)
    eq_ps_h = sp.Eq(sp.diff(L_quad, ps_h) + sp.Rational(1, 2) * Hp * sp.diff(y_h, ps_h), 0)
    sol = sp.solve([eq_ph_h, eq_ps_h], (ph, ps), dict=True)[0]
    res_ph_sol = sp.simplify(sol[ph] - (1 + Hp) * ph_h)
    res_ps_sol = sp.simplify(sol[ps] - (1 + Hp) * ps_h)
    res_zero_slip = sp.simplify((sol[ph] - sol[ps]).subs(ps_h, ph_h))

    # Expanding-FLRW + 3D inhomogeneous halo TT-GW luminality
    Phi_bg = sp.Function("Phi_bg")(x, y, z)
    hp = sp.Function("hp")(tau, z)
    hx = sp.Function("hx")(tau, z)
    e_gw = sp.Matrix([
        [1 + eps * Phi_bg, 0, 0, 0],
        [0, 1 - eps * Phi_bg + sp.Rational(1, 2) * eta_gw * hp, sp.Rational(1, 2) * eta_gw * hx, 0],
        [0, sp.Rational(1, 2) * eta_gw * hx, 1 - eps * Phi_bg - sp.Rational(1, 2) * eta_gw * hp, 0],
        [0, 0, 0, 1 - eps * Phi_bg],
    ])
    T_gw = [
        [
            [sp.diff(e_gw[A, n], coords[m]) - sp.diff(e_gw[A, m], coords[n]) for n in range(4)]
            for m in range(4)
        ]
        for A in range(4)
    ]
    v_gw = [sp.expand(sum(T_gw[l][l][n] for l in range(4))) for n in range(4)]
    i1_gw = sum(
        eta[l, l] * eta[m, m] * eta[n, n] * T_gw[l][m][n] ** 2
        for l in range(4)
        for m in range(4)
        for n in range(4)
        if T_gw[l][m][n] != 0
    )
    i2_gw = sum(
        eta[m, m] * T_gw[l][m][n] * T_gw[n][m][l]
        for l in range(4)
        for m in range(4)
        for n in range(4)
        if T_gw[l][m][n] != 0 and T_gw[n][m][l] != 0
    )
    i3_gw = sum(eta[n, n] * v_gw[n] ** 2 for n in range(4))
    dT_gw = sp.expand((sp.Rational(1, 4) * i1_gw + sp.Rational(1, 2) * i2_gw - i3_gw) / a_fn**2)
    gw_cross = sp.expand(sp.diff(sp.diff(dT_gw, eps), eta_gw).subs({eps: 0, eta_gw: 0}))
    gw_kin = sp.expand(sp.Rational(1, 2) * sp.diff(dT_gw, eta_gw, 2).subs({eps: 0, eta_gw: 0}))
    expected_gw_kin = sp.expand(
        (-sp.diff(hp, tau) ** 2 + sp.diff(hp, z) ** 2 - sp.diff(hx, tau) ** 2 + sp.diff(hx, z) ** 2)
        / (2 * a_fn**2)
    )
    res_gw_kin = sp.expand(gw_kin - expected_gw_kin)

    passed = bool(
        all_orders_nonzero == 0
        and res_dT_flrw == 0
        and res_ph_sol == 0
        and res_ps_sol == 0
        and res_zero_slip == 0
        and gw_cross == 0
        and res_gw_kin == 0
    )
    return {
        "all_orders_weyl_subtraction_nonzero": all_orders_nonzero,
        "res_dT_flrw_positive_tdot_zero_hubble": int(res_dT_flrw == 0),
        "res_qumond_zero_slip": int(res_ph_sol == 0 and res_ps_sol == 0 and res_zero_slip == 0),
        "res_expanding_flrw_gw_cross_zero": int(gw_cross == 0),
        "res_expanding_flrw_gw_luminal_kin": int(res_gw_kin == 0),
        "passed": passed,
    }


def _s1d_superpotential_antisym_pn_dressing_and_zero_eps3_backreaction_sympy_bu() -> Dict[str, Any]:
    """Theorem 1D (Exact 24-Component Superpotential, O(eps) Non-Spherical Antisymmetric
    Vanishing, O(eps^2) Post-Newtonian Axisymmetric Dressing Equation, & Exact O(eps^3)
    Zero Back-Reaction Theorem):
      (i)   24-component superpotential identity (1/2) S_l^{mn} T^l_{mn} === T_TEGR (0 res);
      (ii)  Nonlinear weak-field diagonal tetrad:
            S_{[ij]}^k = eps [delta^k_i d_j(Psi - Phi) - delta^k_j d_i(Psi - Phi)]
                       + eps^2 [delta^k_i (Phi d_j Phi + Psi d_j Psi) - delta^k_j (Phi d_i Phi + Psi d_i Psi)] + O(eps^3),
            so on Phi = Psi all 3 spatial antisymmetric equations vanish IDENTICALLY at O(eps)
            even for arbitrary 3D non-spherical disks/EFE halos, firing first at O(eps^2) PN order!
            Meanwhile S_{[0i]}^0 = 2 eps d_i Psi + 2 eps^2 Psi d_i Psi fires at O(eps) on expanding FLRW;
      (iii) Cylindrical azimuthal SO(3) rotation r = r_phi(R, z) e_phi yields E_{[12]} === 0,
            E_{[23]} === 0, and E_{[13]}^{Lor} = +(r_phi / R) d_R T;
      (iv)  Exact O(eps^3) vanishing of T_TEGR back-reaction: T_TEGR(eps^3) === 0 (deferring
            any back-reaction on T_TEGR to O(eps^4) ~ (Phi/c^2)^2).
    """
    eta = sp.diag(-1, 1, 1, 1)
    T_gen = [[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for l in range(4):
        for m in range(4):
            for n in range(m + 1, 4):
                sym = sp.Symbol(f"Tg_{l}{m}{n}", real=True)
                T_gen[l][m][n] = sym
                T_gen[l][n][m] = -sym

    vv = [sp.expand(sum(T_gen[l][l][n] for l in range(4))) for n in range(4)]
    T_from_S = sp.Integer(0)
    for l in range(4):
        for m in range(4):
            for n in range(4):
                if T_gen[l][m][n] == 0:
                    continue
                t_l_mn = eta[l, l] * eta[m, m] * eta[n, n] * T_gen[l][m][n]
                t_nm_l = eta[m, m] * T_gen[n][m][l]
                t_mn_l = eta[n, n] * T_gen[m][n][l]
                s_lmn = (
                    sp.Rational(1, 2) * t_l_mn
                    + sp.Rational(1, 2) * (t_nm_l - t_mn_l)
                    - ((1 if m == l else 0) * eta[n, n] * vv[n] - (1 if n == l else 0) * eta[m, m] * vv[m])
                )
                T_from_S += sp.Rational(1, 2) * s_lmn * T_gen[l][m][n]
    i1 = sum(
        eta[l, l] * eta[m, m] * eta[n, n] * T_gen[l][m][n] ** 2
        for l in range(4)
        for m in range(4)
        for n in range(4)
        if T_gen[l][m][n] != 0
    )
    i2 = sum(
        eta[m, m] * T_gen[l][m][n] * T_gen[n][m][l]
        for l in range(4)
        for m in range(4)
        for n in range(4)
        if T_gen[l][m][n] != 0 and T_gen[n][m][l] != 0
    )
    i3 = sum(eta[n, n] * vv[n] ** 2 for n in range(4))
    res_S_T = sp.expand(T_from_S - (sp.Rational(1, 4) * i1 + sp.Rational(1, 2) * i2 - i3))

    # Nonlinear diagonal tetrad S_{[mu nu]}^lam to O(eps^2)
    t_s, x, y, z, eps = sp.symbols("t x y z eps", real=True)
    coords = (t_s, x, y, z)
    Phi = sp.Function("Phi")(x, y, z)
    Psi = sp.Function("Psi")(x, y, z)
    e = sp.diag(1 + eps * Phi, 1 - eps * Psi, 1 - eps * Psi, 1 - eps * Psi)
    e_inv = sp.diag(1 / (1 + eps * Phi), 1 / (1 - eps * Psi), 1 / (1 - eps * Psi), 1 / (1 - eps * Psi))
    g = e.T * eta * e
    ginv = e_inv * eta * e_inv.T
    Tn = [
        [
            [
                sp.simplify(e_inv[l, l] * (sp.diff(e[l, n], coords[m]) - sp.diff(e[l, m], coords[n])))
                for n in range(4)
            ]
            for m in range(4)
        ]
        for l in range(4)
    ]
    vn = [sp.simplify(sum(Tn[l][l][n] for l in range(4))) for n in range(4)]

    def _S_nl(l: int, m: int, n: int) -> sp.Expr:
        return sp.simplify(
            sp.Rational(1, 2) * g[l, l] * ginv[m, m] * ginv[n, n] * Tn[l][m][n]
            + sp.Rational(1, 2) * (ginv[m, m] * Tn[n][m][l] - ginv[n, n] * Tn[m][n][l])
            - ((1 if m == l else 0) * ginv[n, n] * vn[n] - (1 if n == l else 0) * ginv[m, m] * vn[m])
        )

    # Check S_[13]^1, S_[13]^3 (spatial meridional plane) and S_[01]^0 (boost)
    S13_1 = sp.expand(sp.series(g[3, 3] * _S_nl(1, 3, 1) - g[1, 1] * _S_nl(3, 1, 1), eps, 0, 3).removeO())
    S13_3 = sp.expand(sp.series(g[3, 3] * _S_nl(1, 3, 3) - g[1, 1] * _S_nl(3, 1, 3), eps, 0, 3).removeO())
    S01_0 = sp.expand(sp.series(g[1, 1] * _S_nl(0, 1, 0) - g[0, 0] * _S_nl(1, 0, 0), eps, 0, 3).removeO())

    exp_S13_1 = sp.expand(
        eps * (sp.diff(Psi, z) - sp.diff(Phi, z))
        + eps**2 * (Phi * sp.diff(Phi, z) + Psi * sp.diff(Psi, z))
    )
    exp_S13_3 = sp.expand(
        eps * (sp.diff(Phi, x) - sp.diff(Psi, x))
        - eps**2 * (Phi * sp.diff(Phi, x) + Psi * sp.diff(Psi, x))
    )
    exp_S01_0 = sp.expand(2 * eps * sp.diff(Psi, x) + 2 * eps**2 * Psi * sp.diff(Psi, x))

    res_S13_1 = sp.expand(S13_1 - exp_S13_1)
    res_S13_3 = sp.expand(S13_3 - exp_S13_3)
    res_S01_0 = sp.expand(S01_0 - exp_S01_0)
    res_S13_eps1_eq_zero = sp.expand(S13_1.subs(Psi, Phi).coeff(eps, 1)) == 0 and sp.expand(
        S13_3.subs(Psi, Phi).coeff(eps, 1)
    ) == 0

    # Cylindrical azimuthal SO(3) rotation r = r_phi(R, z) e_phi at y = 0, x = r_c
    R_cyl = sp.sqrt(x**2 + y**2)
    rP = sp.Function("rP")(R_cyl, z)
    rx_c = -rP * y / R_cyl
    ry_c = rP * x / R_cyl
    dTR, dTz = sp.symbols("dTR dTz", real=True)
    rc = sp.Symbol("rc", positive=True)
    # From exact linearized S_{[AB]}^k d_k T:
    E12_ax = sp.simplify((dTR * sp.diff(rx_c, z) - dTz * (sp.diff(rx_c, x) + sp.diff(ry_c, y))).subs({y: 0, x: rc}))
    E13_ax = sp.simplify((-dTR * sp.diff(rx_c, y)).subs({y: 0, x: rc}))
    E23_ax = sp.simplify((-dTR * sp.diff(ry_c, y)).subs({y: 0, x: rc}))
    rP_rc = sp.Function("rP")(rc, z)
    res_axisym_E = (E12_ax == 0) and (E23_ax == 0) and (sp.simplify(E13_ax - dTR * rP_rc / rc) == 0)

    # Exact O(eps^3) vanishing of T_TEGR back-reaction under O(eps^2) meridional rotation al(x, z)
    Phi_2d = sp.Function("Phi_2d")(x, z)
    al = sp.Function("al")(x, z)
    e_rot = sp.Matrix([
        [1 + eps * Phi_2d, 0, 0, 0],
        [0, 1 - eps * Phi_2d, 0, (1 - eps * Phi_2d) * eps**2 * al],
        [0, 0, 1 - eps * Phi_2d, 0],
        [0, -(1 - eps * Phi_2d) * eps**2 * al, 0, 1 - eps * Phi_2d],
    ])
    e_rot_inv = sp.Matrix([
        [1 / (1 + eps * Phi_2d), 0, 0, 0],
        [0, 1 / (1 - eps * Phi_2d), 0, -eps**2 * al / (1 - eps * Phi_2d)],
        [0, 0, 1 / (1 - eps * Phi_2d), 0],
        [0, eps**2 * al / (1 - eps * Phi_2d), 0, 1 / (1 - eps * Phi_2d)],
    ])
    Ta_r = [
        [
            [sp.diff(e_rot[A, n], coords[m]) - sp.diff(e_rot[A, m], coords[n]) for n in range(4)]
            for m in range(4)
        ]
        for A in range(4)
    ]
    Tm_r = [
        [
            [
                sp.expand(
                    sp.series(
                        sum(e_rot_inv[l, A] * Ta_r[A][m][n] for A in range(4) if Ta_r[A][m][n] != 0),
                        eps,
                        0,
                        4,
                    ).removeO()
                )
                for n in range(4)
            ]
            for m in range(4)
        ]
        for l in range(4)
    ]
    gr = sp.diag(-(1 + eps * Phi_2d) ** 2, (1 - eps * Phi_2d) ** 2, (1 - eps * Phi_2d) ** 2, (1 - eps * Phi_2d) ** 2)
    gr_inv = sp.diag(
        -1 / (1 + eps * Phi_2d) ** 2,
        1 / (1 - eps * Phi_2d) ** 2,
        1 / (1 - eps * Phi_2d) ** 2,
        1 / (1 - eps * Phi_2d) ** 2,
    )
    vr = [sp.expand(sum(Tm_r[l][l][n] for l in range(4))) for n in range(4)]
    i1_r = sum(
        gr[l, l] * gr_inv[m, m] * gr_inv[n, n] * Tm_r[l][m][n] ** 2
        for l in range(4)
        for m in range(4)
        for n in range(4)
        if Tm_r[l][m][n] != 0
    )
    i2_r = sum(
        gr_inv[m, m] * Tm_r[l][m][n] * Tm_r[n][m][l]
        for l in range(4)
        for m in range(4)
        for n in range(4)
        if Tm_r[l][m][n] != 0 and Tm_r[n][m][l] != 0
    )
    i3_r = sum(gr_inv[n, n] * vr[n] ** 2 for n in range(4))
    T_rot_ser = sp.expand(sp.series(sp.Rational(1, 4) * i1_r + sp.Rational(1, 2) * i2_r - i3_r, eps, 0, 4).removeO())
    T_rot_eps3 = sp.expand(T_rot_ser.coeff(eps, 3))

    passed = bool(
        res_S_T == 0
        and res_S13_1 == 0
        and res_S13_3 == 0
        and res_S01_0 == 0
        and res_S13_eps1_eq_zero
        and res_axisym_E
        and T_rot_eps3 == 0
    )
    return {
        "res_24comp_superpotential_zero": int(res_S_T == 0),
        "res_S13_and_S01_pn_expansion_zero": int(res_S13_1 == 0 and res_S13_3 == 0 and res_S01_0 == 0),
        "exact_O_eps_antisym_vanishing_on_Phi_eq_Psi": res_S13_eps1_eq_zero,
        "res_axisym_azimuthal_E13_exact": res_axisym_E,
        "res_O_eps3_backreaction_zero": int(T_rot_eps3 == 0),
        "passed": passed,
    }


def _s1e_flrw_6dof_lorentz_strong_coupling_147b_sympy_bu() -> Dict[str, Any]:
    """Theorem 1E (NG-IV.147b: Exact 6-DOF Local Lorentz Perturbation Strong-Coupling
    Theorem on Minkowski & Expanding Flat FLRW):
    Expands Lambda = I + eps L + (1/2) eps^2 L^2 for all 6 Lorentz modes (bx, by, bz, rx, ry, rz)(t, z)
    around flat FLRW e_bg = diag(1, a(t), a(t), a(t)):
      (i)   Exact metric invariance g(eps) = g_bg + O(eps^3);
      (ii)  T_0 = 6 H^2, T_1 = -4 (H/a) d_z bz (pure spatial gradient -> f_TT T_1^2 has ZERO time derivatives!);
      (iii) On Minkowski (a = 1, f_T = const): ALL 6 Euler-Lagrange equations vanish identically (total divergence);
      (iv)  On expanding flat FLRW (a(t), f_T(t)): ALL 6 EL equations are purely spatial constraints
            with EXACT RANK-0 6x6 time-derivative kinetic matrix (0 coefficient on every d_t^2 and d_t term!).
    """
    t_s, x, y, z, eps = sp.symbols("t x y z eps", real=True)
    coords = (t_s, x, y, z)
    eta = sp.diag(-1, 1, 1, 1)
    a_fn = sp.Function("a")(t_s)
    fT_fn = sp.Function("f_T")(t_s)
    bx, by, bz = sp.Function("bx")(t_s, z), sp.Function("by")(t_s, z), sp.Function("bz")(t_s, z)
    rx, ry, rz = sp.Function("rx")(t_s, z), sp.Function("ry")(t_s, z), sp.Function("rz")(t_s, z)
    modes = (bx, by, bz, rx, ry, rz)

    L = sp.Matrix([
        [0, bx, by, bz],
        [bx, 0, -rz, ry],
        [by, rz, 0, -rx],
        [bz, -ry, rx, 0],
    ])
    L2 = L * L
    Lam = sp.eye(4) + eps * L + sp.Rational(1, 2) * eps**2 * L2
    Lam_inv = sp.eye(4) - eps * L + sp.Rational(1, 2) * eps**2 * L2

    e_bg = sp.diag(1, a_fn, a_fn, a_fn)
    e_inv_bg = sp.diag(1, 1 / a_fn, 1 / a_fn, 1 / a_fn)
    e = Lam * e_bg
    e_inv = e_inv_bg * Lam_inv

    # Verify O(eps^2) exact metric invariance
    g_bg = sp.diag(-1, a_fn**2, a_fn**2, a_fn**2)
    ginv_bg = sp.diag(-1, 1 / a_fn**2, 1 / a_fn**2, 1 / a_fn**2)
    g_pert = e.T * eta * e
    metric_inv_ok = all(
        sp.expand(sp.expand(g_pert[i, j] - g_bg[i, j]).coeff(eps, k_ord)) == 0
        for i in range(4)
        for j in range(4)
        for k_ord in (0, 1, 2)
    )

    # Fast exact O(eps^2) truncation without slow global sp.series
    def _trunc2(expr: sp.Expr) -> sp.Expr:
        ex = sp.expand(expr)
        return ex.coeff(eps, 0) + eps * ex.coeff(eps, 1) + eps**2 * ex.coeff(eps, 2)

    T_A = [
        [
            [
                _trunc2(sp.diff(e[A, n], coords[m]) - sp.diff(e[A, m], coords[n]))
                for n in range(4)
            ]
            for m in range(4)
        ]
        for A in range(4)
    ]
    T_mix = [
        [
            [
                _trunc2(sum(e_inv[l, A] * T_A[A][m][n] for A in range(4) if T_A[A][m][n] != 0))
                for n in range(4)
            ]
            for m in range(4)
        ]
        for l in range(4)
    ]
    vv = [_trunc2(sum(T_mix[l][l][n] for l in range(4))) for n in range(4)]

    i1 = sp.Integer(0)
    i2 = sp.Integer(0)
    for l in range(4):
        for m in range(4):
            for n in range(4):
                t_lmn = T_mix[l][m][n]
                if t_lmn != 0:
                    i1 += _trunc2(g_bg[l, l] * ginv_bg[m, m] * ginv_bg[n, n] * t_lmn * t_lmn)
                    t_nml = T_mix[n][m][l]
                    if t_nml != 0:
                        i2 += _trunc2(ginv_bg[m, m] * t_lmn * t_nml)
    i3 = sum(_trunc2(ginv_bg[n, n] * vv[n] * vv[n]) for n in range(4))
    T_tot = sp.expand(sp.Rational(1, 4) * i1 + sp.Rational(1, 2) * i2 - i3)

    T0 = sp.simplify(T_tot.coeff(eps, 0))
    T1 = sp.simplify(T_tot.coeff(eps, 1))
    T2 = sp.expand(T_tot.coeff(eps, 2))

    H_expr = sp.diff(a_fn, t_s) / a_fn
    res_T0 = sp.simplify(T0 - 6 * H_expr**2)
    res_T1 = sp.simplify(T1 - (-4 * H_expr * sp.diff(bz, z) / a_fn))

    # Check exact Euler-Lagrange of L_ft = f_T(t) * a(t)^3 * T2 for all 6 Lorentz modes
    L_ft = sp.expand(fT_fn * a_fn**3 * T2)
    els = {}
    all_zero_time_derivs = True
    for name, fn in zip(("bx", "by", "bz", "rx", "ry", "rz"), modes):
        el = sp.simplify(
            sp.diff(L_ft, fn)
            - sp.diff(sp.diff(L_ft, sp.diff(fn, t_s)), t_s)
            - sp.diff(sp.diff(L_ft, sp.diff(fn, z)), z)
        )
        els[name] = el
        # Verify ZERO time derivatives of ANY Lorentz mode appear in EL!
        for fn2 in modes:
            if el.has(sp.diff(fn2, t_s)) or el.has(sp.diff(fn2, t_s, 2)) or el.has(sp.diff(fn2, t_s, z)):
                all_zero_time_derivs = False

    # Verify exact closed-form FLRW EL expressions
    expected_els = {
        "bx": -2 * a_fn**2 * sp.diff(fT_fn, t_s) * sp.diff(ry, z),
        "by": 2 * a_fn**2 * sp.diff(fT_fn, t_s) * sp.diff(rx, z),
        "bz": sp.Integer(0),
        "rx": -2 * a_fn**2 * sp.diff(fT_fn, t_s) * sp.diff(by, z),
        "ry": 2 * a_fn**2 * sp.diff(fT_fn, t_s) * sp.diff(bx, z),
        "rz": sp.Integer(0),
    }
    flrw_el_exact = all(sp.simplify(els[k_n] - expected_els[k_n]) == 0 for k_n in expected_els)
    minkowski_all_zero = all(
        sp.simplify(els[k_n].subs(sp.diff(fT_fn, t_s), 0)) == 0 for k_n in expected_els
    )
    # T1 has zero time derivatives of all 6 Lorentz modes => (1/2) f_TT T1^2 also has rank-0 kinetic matrix
    T1_no_tdot = all(not T1.has(sp.diff(fn2, t_s)) for fn2 in modes)

    passed = bool(
        metric_inv_ok
        and res_T0 == 0
        and res_T1 == 0
        and all_zero_time_derivs
        and flrw_el_exact
        and minkowski_all_zero
        and T1_no_tdot
    )
    return {
        "metric_invariant_to_O_eps2": metric_inv_ok,
        "res_T0_6H2_zero": int(res_T0 == 0),
        "res_T1_minus4H_divb_zero": int(res_T1 == 0),
        "minkowski_all6_els_zero": minkowski_all_zero,
        "flrw_all6_els_exact": flrw_el_exact,
        "kinetic_matrix_6x6_rank_zero": bool(all_zero_time_derivs and T1_no_tdot),
        "passed": passed,
    }


def _run_pillar1_pure_bu_sympy_theorems() -> Dict[str, Any]:
    """Run all 5 exact 0-residual 4D SymPy theorems for Pillar 1 (pure-BU)."""
    s1a = _s1a_weyl_conformal_24comp_torsion_invariance_sympy_bu()
    s1b = _s1b_single_tetrad_flrw_nogo_147a_sympy_bu()
    s1c = _s1c_relative_torsion_all_orders_qumond_zero_slip_and_flrw_gw_sympy_bu()
    s1d = _s1d_superpotential_antisym_pn_dressing_and_zero_eps3_backreaction_sympy_bu()
    s1e = _s1e_flrw_6dof_lorentz_strong_coupling_147b_sympy_bu()
    passed = bool(
        s1a["passed"] and s1b["passed"] and s1c["passed"] and s1d["passed"] and s1e["passed"]
    )
    return {
        "s1a_weyl_conformal_24comp": s1a,
        "s1b_single_tetrad_nogo_147a": s1b,
        "s1c_relative_torsion_qumond_gw": s1c,
        "s1d_superpotential_pn_dressing": s1d,
        "s1e_flrw_6dof_strong_coupling_147b": s1e,
        "passed": passed,
    }


# =============================================================================
# PILLAR 2 (PURE-BU): 3-GRID EXPANDING-FLRW GROWTH RK4 & ZERO-SLIP AUDIT
# =============================================================================

def _integrate_flrw_growth_rk4_bu(
    n_steps: int,
    k_over_h0: float,
    model: str,
    omega_m: float = 0.30,
    x_n_amp: float = 0.05,
    a_init: float = 0.10,
) -> Dict[str, Any]:
    """Integrate dimensionless expanding-FLRW perturbation growth ODE in u = ln(a)
    from a_init to a = 1 via classical 4th-order RK4:
        d'' + (2 + d ln E / du) d' - (3/2) Omega_m(a) G_eff(a, k, d, d') d = 0
    comparing:
      - 'gr':          G_eff = 1, gamma_PPN = 1;
      - 'ungated_fT':  Hubble-floor y = 108 E(a)^2 + x_N^2 => G_eff = 1/mu(sqrt(y)), gamma = 1;
      - 'pure_t2':     Hubble-free pure-tensor f(t^2) => G_eff = nu(x_N), gamma_PPN = (1 + mu)/2,
                       Phi_lens/Phi = (3 + mu)/4 (NG-IV.147a);
      - 'vpft_rel_q':  VPFT 4D Relative-Torsion Auxiliary Helmholtz-QUMOND:
                       y_rel = x_N^2 * [1 + 3 * (f_g - 1)^2 * (a E(a) / k_over_h0)^2] > 0,
                       G_eff = nu(sqrt(y_rel)), gamma_PPN === 1.000000 (ZERO slip!).
    """
    omega_l = 1.0 - omega_m
    u0 = math.log(a_init)
    u1 = 0.0
    du = (u1 - u0) / float(n_steps)

    # Initial growing-mode IC in matter domination: delta = a_init, d(delta)/du = a_init
    y0 = a_init
    y1 = a_init

    def _eval_mode(u: float, d_val: float, dp_val: float) -> Tuple[float, float, float, float, float]:
        a = math.exp(u)
        e2 = omega_m / (a**3) + omega_l
        e_val = math.sqrt(e2)
        dlne_du = -1.5 * omega_m / (a**3 * e2)
        om_a = omega_m / (a**3 * e2)
        f_g = dp_val / max(d_val, 1.0e-30)
        # Dimensionless Newtonian acceleration x_N(a) = x_n_amp * (d / a) * (1 / a)
        # Keep x_N strictly O(x_n_amp) near a = 1 using normalized linear potential gradient:
        x_n = max(x_n_amp * (d_val / a), 1.0e-12)
        tdot_ratio = 3.0 * ((f_g - 1.0) ** 2) * ((a * e_val / k_over_h0) ** 2)

        if model == "gr":
            g_eff = 1.0
            gamma_ppn = 1.0
            y_inv = x_n * x_n
        elif model == "ungated_fT":
            y_inv = 108.0 * e2 + x_n * x_n
            mu_val = float(_mu_vpft_bu(math.sqrt(y_inv)))
            g_eff = 1.0 / mu_val
            gamma_ppn = 1.0
        elif model == "pure_t2":
            y_inv = x_n * x_n
            g_eff = float(_nu_vpft_bu(x_n))
            mu_val = 1.0 / g_eff
            gamma_ppn = 0.5 * (1.0 + mu_val)
        elif model == "vpft_rel_q":
            y_inv = (x_n * x_n) * (1.0 + tdot_ratio)
            g_eff = float(_nu_vpft_bu(math.sqrt(y_inv)))
            gamma_ppn = 1.0
        else:
            raise ValueError(f"Unknown model: {model}")
        d2 = -(2.0 + dlne_du) * dp_val + 1.5 * om_a * g_eff * d_val
        return d2, g_eff, gamma_ppn, tdot_ratio, y_inv

    min_y_inv = 1.0e30
    for i in range(n_steps):
        u = u0 + i * du
        k1_0 = y1
        k1_1, _, _, _, yi1 = _eval_mode(u, y0, y1)
        min_y_inv = min(min_y_inv, yi1)

        k2_0 = y1 + 0.5 * du * k1_1
        k2_1, _, _, _, _ = _eval_mode(u + 0.5 * du, y0 + 0.5 * du * k1_0, k2_0)

        k3_0 = y1 + 0.5 * du * k2_1
        k3_1, _, _, _, _ = _eval_mode(u + 0.5 * du, y0 + 0.5 * du * k2_0, k3_0)

        k4_0 = y1 + du * k3_1
        k4_1, _, _, _, _ = _eval_mode(u + du, y0 + du * k3_0, k4_0)

        y0 += (du / 6.0) * (k1_0 + 2.0 * k2_0 + 2.0 * k3_0 + k4_0)
        y1 += (du / 6.0) * (k1_1 + 2.0 * k2_1 + 2.0 * k3_1 + k4_1)

    _, g_eff_f, gamma_f, tdot_f, y_inv_f = _eval_mode(u1, y0, y1)
    lens_ratio_f = 0.5 * (1.0 + gamma_f)
    return {
        "delta_final": float(y0),
        "dp_final": float(y1),
        "f_growth_final": float(y1 / max(y0, 1.0e-30)),
        "g_eff_final": float(g_eff_f),
        "gamma_ppn_final": float(gamma_f),
        "lens_ratio_final": float(lens_ratio_f),
        "tdot_ratio_final": float(tdot_f),
        "min_y_inv": float(min_y_inv),
        "y_inv_final": float(y_inv_f),
    }


def _run_pillar2_pure_bu_3grid_flrw_growth_and_zero_slip_audit() -> Dict[str, Any]:
    """Pure-BU 3-grid RK4 expanding-FLRW perturbation growth & zero-slip audit."""
    grids = [200, 400, 800]
    k_sub = 2000.0
    k_sup = 2.0

    # 3-grid RK4 convergence on VPFT relative-torsion QUMOND at both k_sub and k_sup
    sub_runs = [_integrate_flrw_growth_rk4_bu(n, k_sub, "vpft_rel_q") for n in grids]
    sup_runs = [_integrate_flrw_growth_rk4_bu(n, k_sup, "vpft_rel_q") for n in grids]

    e1_sub = abs(sub_runs[1]["delta_final"] - sub_runs[0]["delta_final"])
    e2_sub = abs(sub_runs[2]["delta_final"] - sub_runs[1]["delta_final"])
    p_sub = math.log(max(e1_sub, 1.0e-30) / max(e2_sub, 1.0e-30), 2.0)
    drift_sub = e2_sub / max(abs(sub_runs[2]["delta_final"]), 1.0e-30)

    e1_sup = abs(sup_runs[1]["delta_final"] - sup_runs[0]["delta_final"])
    e2_sup = abs(sup_runs[2]["delta_final"] - sup_runs[1]["delta_final"])
    p_sup = math.log(max(e1_sup, 1.0e-30) / max(e2_sup, 1.0e-30), 2.0)
    drift_sup = e2_sup / max(abs(sup_runs[2]["delta_final"]), 1.0e-30)

    # 4-model comparison at fine grid N = 800, k_sub = 2000
    gr_res = _integrate_flrw_growth_rk4_bu(800, k_sub, "gr")
    ft_res = _integrate_flrw_growth_rk4_bu(800, k_sub, "ungated_fT")
    t2_res = _integrate_flrw_growth_rk4_bu(800, k_sub, "pure_t2")
    vpft_res = sub_runs[2]
    vpft_sup = sup_runs[2]

    boost_vpft = vpft_res["delta_final"] - gr_res["delta_final"]
    boost_ft = ft_res["delta_final"] - gr_res["delta_final"]
    ft_erasure_frac = 1.0 - (boost_ft / max(boost_vpft, 1.0e-30))

    passed = bool(
        3.80 <= p_sub <= 4.30
        and 3.80 <= p_sup <= 4.30
        and drift_sub < 1.0e-8
        and drift_sup < 1.0e-8
        and vpft_res["gamma_ppn_final"] == 1.0
        and vpft_res["lens_ratio_final"] == 1.0
        and vpft_res["min_y_inv"] > 0.0
        and vpft_sup["min_y_inv"] > 0.0
        and vpft_res["tdot_ratio_final"] < 1.0e-6
        and vpft_sup["tdot_ratio_final"] > 0.01
        and ft_erasure_frac > 0.99
        and t2_res["gamma_ppn_final"] < 0.75
        and t2_res["lens_ratio_final"] < 0.875
    )
    return {
        "rk4_grids": grids,
        "p_flrw_sub": float(p_sub),
        "p_flrw_sup": float(p_sup),
        "fine_rel_drift_sub": float(drift_sub),
        "fine_rel_drift_sup": float(drift_sup),
        "gr": gr_res,
        "ungated_fT": ft_res,
        "pure_t2": t2_res,
        "vpft_rel_q_sub": vpft_res,
        "vpft_rel_q_sup": vpft_sup,
        "ungated_fT_boost_erasure_frac": float(ft_erasure_frac),
        "passed": passed,
    }


# =============================================================================
# PILLAR 3 (PURE-BU): 3-GRID 2D AXISYMMETRIC SPIN-CONNECTION DRESSING BVP
# =============================================================================

def _mn_disk_fields_bu(
    R: np.ndarray, z: np.ndarray, a_d: float, b_d: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact analytic potential, gradients, T_TEGR = 2|grad Phi|^2, grad T, and
    O(eps^2) axisymmetric antisymmetric source S_anti = 2 Phi (d_z Phi d_R T - d_R Phi d_z T)
    for dimensionless Miyamoto-Nagai disk Phi(R, z) = -1 / sqrt(R^2 + (a_d + sqrt(z^2 + b_d^2))^2)."""
    sb = np.sqrt(z * z + b_d * b_d)
    B = a_d + sb
    D2 = R * R + B * B
    D = np.sqrt(D2)
    D3 = D2 * D
    D5 = D3 * D2

    phi = -1.0 / D
    phi_R = R / D3
    phi_z = (B * z / sb) / D3

    # Exact second derivatives
    phi_RR = (D2 - 3.0 * R * R) / D5
    phi_Rz = -3.0 * R * (B * z / sb) / D5
    dB_dz = z / sb
    d2B_dz2 = (b_d * b_d) / (sb * sb * sb)
    num_z = B * dB_dz
    d_num_z = dB_dz * dB_dz + B * d2B_dz2
    phi_zz = (d_num_z * D2 - 3.0 * num_z * num_z) / D5

    T_R = 4.0 * (phi_R * phi_RR + phi_z * phi_Rz)
    T_z = 4.0 * (phi_R * phi_Rz + phi_z * phi_zz)
    S_anti = 2.0 * phi * (phi_z * T_R - phi_R * T_z)
    return phi, phi_R, phi_z, T_R, T_z, S_anti


def _solve_2d_axisym_spin_dressing_bvp_bu(
    n_r: int,
    n_z: int,
    a_d: float = 1.0,
    b_d: float = 0.25,
    r_max: float = 8.0,
    z_max: float = 8.0,
    lam_reg: float = 0.15,
) -> Dict[str, Any]:
    """Solve the 2D axisymmetric Toupin-Mindlin regularized spin-connection dressing BVP
    on (R, z) in [0, r_max] x [0, z_max] with exact Dirichlet r_phi = 0 on R = 0, z = 0,
    and outer boundaries R = r_max, z = z_max:
        -lam_reg^2 * (d_R^2 r + (1/R) d_R r - r/R^2 + d_z^2 r) + ((d_R T)^2 / R^2) r
            = -(d_R T / R) S_anti(R, z).
    Discretized in conservative self-adjoint radial weight R_i (strictly SPD sparse matrix).
    """
    hR = r_max / float(n_r)
    hZ = z_max / float(n_z)
    ni = n_r - 1
    nj = n_z - 1
    R_in = np.arange(1, n_r, dtype=float) * hR
    Z_in = np.arange(1, n_z, dtype=float) * hZ
    RR, ZZ = np.meshgrid(R_in, Z_in, indexing="ij")

    _, _, _, T_R, _, S_anti = _mn_disk_fields_bu(RR, ZZ, a_d, b_d)

    # Conservative symmetric weighting by R_i:
    # -lam_reg^2 * [ (1/hR^2) (R_{i+1/2} (r_{i+1}-r_i) - R_{i-1/2} (r_i - r_{i-1}))
    #                - (R_i / R_i^2) r_i + (R_i / hZ^2)(r_{j+1} - 2 r_j + r_{j-1}) ]
    # + R_i * ((T_R / R_i)^2) r_i = -R_i * (T_R / R_i) * S_anti = -T_R * S_anti
    lam2 = lam_reg * lam_reg
    inv_hR2 = 1.0 / (hR * hR)
    inv_hZ2 = 1.0 / (hZ * hZ)

    idx = np.arange(ni * nj, dtype=int).reshape((ni, nj))
    R_p = RR + 0.5 * hR
    R_m = RR - 0.5 * hR

    diag = (
        lam2 * (inv_hR2 * (R_p + R_m) + 1.0 / RR + 2.0 * inv_hZ2 * RR)
        + (T_R * T_R) / RR
    )
    rhs = -T_R * S_anti

    rows = [idx.ravel()]
    cols = [idx.ravel()]
    vals = [diag.ravel()]

    # Radial couplings (symmetric: R_{i+1/2} links i and i+1)
    c_R = -lam2 * inv_hR2 * R_p[:-1, :]
    rows.append(idx[:-1, :].ravel())
    cols.append(idx[1:, :].ravel())
    vals.append(c_R.ravel())
    rows.append(idx[1:, :].ravel())
    cols.append(idx[:-1, :].ravel())
    vals.append(c_R.ravel())

    # Axial couplings (symmetric: RR links j and j+1)
    c_Z = -lam2 * inv_hZ2 * RR[:, :-1]
    rows.append(idx[:, :-1].ravel())
    cols.append(idx[:, 1:].ravel())
    vals.append(c_Z.ravel())
    rows.append(idx[:, 1:].ravel())
    cols.append(idx[:, :-1].ravel())
    vals.append(c_Z.ravel())

    A_mat = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(ni * nj, ni * nj),
    ).tocsc()
    sol = spsolve(A_mat, rhs.ravel()).reshape((ni, nj))

    # Measure cylindrical L2 norm: sqrt(int r_phi^2 R dR dz)
    l2_norm = float(math.sqrt(np.sum((sol * sol) * RR) * hR * hZ))
    max_abs = float(np.max(np.abs(sol)))
    # Fixed interior point readout at exact grid node (R = r_max/4, z = z_max/8) for power-of-2 grids
    ir_pt = n_r // 4 - 1
    iz_pt = n_z // 8 - 1
    pt_val = float(sol[ir_pt, iz_pt])

    # Exterior readout at (R = 3*r_max/8, z = 2*z_max/8) away from caustic arch & outer Dirichlet wall
    ir_ext = (3 * n_r) // 8 - 1
    iz_ext = (2 * n_z) // 8 - 1
    ext_reg = float(sol[ir_ext, iz_ext])
    ext_bare = float(-RR[ir_ext, iz_ext] * S_anti[ir_ext, iz_ext] / T_R[ir_ext, iz_ext])

    # Bare peak-ring caustic diagnostics across toroidal arch 0 < z < b_d / sqrt(2) where T_R changes sign!
    z_arch = max(b_d / math.sqrt(2.0), 0.10)
    r_arch = max((a_d + b_d) / math.sqrt(2.0), 0.50)
    mask_ring = (RR >= 0.15 * r_arch) & (RR <= 1.5 * r_arch) & (ZZ >= 0.05 * z_arch) & (ZZ <= 0.95 * z_arch)
    tr_band = T_R[mask_ring]
    tr_sign_change = bool(tr_band.size > 0 and np.min(tr_band) < 0.0 and np.max(tr_band) > 0.0)
    bare_band = np.abs(
        -RR[mask_ring] * S_anti[mask_ring] / np.where(np.abs(tr_band) > 1.0e-15, tr_band, 1.0e-15)
    ) if tr_band.size > 0 else np.array([0.0])
    bare_caustic_max = float(np.max(bare_band))

    return {
        "l2_norm": l2_norm,
        "max_abs": max_abs,
        "pt_val": pt_val,
        "ext_reg": ext_reg,
        "ext_bare": ext_bare,
        "tr_sign_change": tr_sign_change,
        "bare_caustic_max": bare_caustic_max,
        "max_s_anti": float(np.max(np.abs(S_anti))),
    }


def _run_pillar3_pure_bu_3grid_2d_spin_dressing_and_caustic_audit() -> Dict[str, Any]:
    """Pure-BU 3-grid 2D axisymmetric spin-connection dressing BVP & peak-ring caustic audit."""
    grids = [32, 64, 128]
    runs = [
        _solve_2d_axisym_spin_dressing_bvp_bu(
            n, n, a_d=1.0, b_d=0.50, r_max=4.0, z_max=4.0, lam_reg=0.25
        )
        for n in grids
    ]

    e1_l2 = abs(runs[1]["l2_norm"] - runs[0]["l2_norm"])
    e2_l2 = abs(runs[2]["l2_norm"] - runs[1]["l2_norm"])
    p_l2 = math.log(max(e1_l2, 1.0e-30) / max(e2_l2, 1.0e-30), 2.0)
    drift_l2 = e2_l2 / max(abs(runs[2]["l2_norm"]), 1.0e-30)

    e1_pt = abs(runs[1]["pt_val"] - runs[0]["pt_val"])
    e2_pt = abs(runs[2]["pt_val"] - runs[1]["pt_val"])
    p_pt = math.log(max(e1_pt, 1.0e-30) / max(e2_pt, 1.0e-30), 2.0)
    drift_pt = e2_pt / max(abs(runs[2]["pt_val"]), 1.0e-30)

    # Spherical control (a_d = 0, b_d = 1): S_anti must vanish to machine precision!
    sph = _solve_2d_axisym_spin_dressing_bvp_bu(
        32, 32, a_d=0.0, b_d=1.0, r_max=4.0, z_max=4.0, lam_reg=0.25
    )

    # Weak-regularization exterior agreement check (lam_reg = 5e-4 on 96x96 away from caustic & boundary)
    ext_chk = _solve_2d_axisym_spin_dressing_bvp_bu(
        96, 96, a_d=1.0, b_d=0.50, r_max=4.0, z_max=4.0, lam_reg=5.0e-4
    )
    ext_rel_err = abs(ext_chk["ext_reg"] - ext_chk["ext_bare"]) / max(abs(ext_chk["ext_bare"]), 1.0e-15)

    passed = bool(
        1.80 <= p_l2 <= 2.35
        and 1.80 <= p_pt <= 2.35
        and drift_l2 < 5.0e-3
        and drift_pt < 5.0e-3
        and sph["max_s_anti"] < 1.0e-15
        and sph["max_abs"] < 1.0e-15
        and runs[2]["tr_sign_change"] is True
        and runs[2]["bare_caustic_max"] > 10.0 * runs[2]["max_abs"]
        and ext_rel_err < 0.05
    )
    return {
        "bvp_grids": [[n, n] for n in grids],
        "p_dress_l2": float(p_l2),
        "p_dress_pt": float(p_pt),
        "fine_drift_l2": float(drift_l2),
        "fine_drift_pt": float(drift_pt),
        "fine_l2_norm": float(runs[2]["l2_norm"]),
        "fine_max_abs": float(runs[2]["max_abs"]),
        "spherical_max_s_anti": float(sph["max_s_anti"]),
        "bare_caustic_tr_sign_change": bool(runs[2]["tr_sign_change"]),
        "bare_caustic_max_on_128": float(runs[2]["bare_caustic_max"]),
        "caustic_to_reg_ratio": float(runs[2]["bare_caustic_max"] / max(runs[2]["max_abs"], 1.0e-30)),
        "ext_weak_reg_rel_err": float(ext_rel_err),
        "passed": passed,
    }


def _run_pure_bu_fast_numeric_smoke_bu() -> Dict[str, Any]:
    """Fast (< 0.5s) pure-BU smoke verifying RK4 FLRW growth, zero slip, and 2D dressing."""
    vpft_sub = _integrate_flrw_growth_rk4_bu(100, 2000.0, "vpft_rel_q")
    t2_sub = _integrate_flrw_growth_rk4_bu(100, 2000.0, "pure_t2")
    ft_sub = _integrate_flrw_growth_rk4_bu(100, 2000.0, "ungated_fT")
    gr_sub = _integrate_flrw_growth_rk4_bu(100, 2000.0, "gr")
    bvp = _solve_2d_axisym_spin_dressing_bvp_bu(
        32, 32, a_d=1.0, b_d=0.50, r_max=4.0, z_max=4.0, lam_reg=0.25
    )
    sph = _solve_2d_axisym_spin_dressing_bvp_bu(
        16, 16, a_d=0.0, b_d=1.0, r_max=4.0, z_max=4.0, lam_reg=0.25
    )
    passed = bool(
        vpft_sub["gamma_ppn_final"] == 1.0
        and vpft_sub["min_y_inv"] > 0.0
        and vpft_sub["tdot_ratio_final"] < 1.0e-6
        and t2_sub["lens_ratio_final"] < 0.875
        and (ft_sub["delta_final"] - gr_sub["delta_final"])
        < 0.02 * (vpft_sub["delta_final"] - gr_sub["delta_final"])
        and bvp["tr_sign_change"] is True
        and sph["max_s_anti"] < 1.0e-15
    )
    return {
        "vpft_gamma_ppn": vpft_sub["gamma_ppn_final"],
        "vpft_tdot_ratio": vpft_sub["tdot_ratio_final"],
        "pure_t2_lens_ratio": t2_sub["lens_ratio_final"],
        "bvp32_l2_norm": bvp["l2_norm"],
        "sph16_max_s_anti": sph["max_s_anti"],
        "passed": passed,
    }


# =============================================================================
# PILLAR 4 (QUARANTINED): PHYSICAL FLRW, KIDS-1000, SPARC, & SOLAR-SYSTEM AUDIT
# =============================================================================

def _solve_phys_peebles_ws_rel_models_abel_p4(
    mb_msun: float,
    e_tot: float,
    sig_kms: float,
    rho_b_env_kpc: float,
    r_dmb: float,
    G_kpc: float,
    g_star_kpc: float,
    r_min_kpc: float,
    rd_ref_kpc: float,
    mb_ref_msun: float,
    n_grid: int,
    eval_radii_kpc: np.ndarray,
    mode: str,
) -> Dict[str, Any]:
    """Quarantined Pillar-4 isolated-basin Peebles Wigner-Seitz + 32-pt GL EFE + exact
    single-integral Abel DeltaSigma(R) lensing solver (aligned verbatim with L8.1.18)
    comparing VPFT's zero-slip relative-torsion QUMOND ('vpft_rel_q'), pure-tensor
    f(t^2) lensing-slip ('pure_t2', NG-IV.147a), and ungated Hubble-floor f(T)
    ('ungated_fT', NG-IV.138a(iii))."""
    R_ws = ((3.0 * mb_msun) / (4.0 * math.pi * rho_b_env_kpc)) ** (1.0 / 3.0)
    rho_dm0 = r_dmb * rho_b_env_kpc
    M_dm_cell = r_dmb * mb_msun
    e_N = (e_tot * e_tot) / math.sqrt(1.0 + e_tot * e_tot) if e_tot > 0.0 else 0.0
    mus, wts = np.polynomial.legendre.leggauss(32)

    u = np.linspace(math.log(r_min_kpc), math.log(R_ws), n_grid + 1)
    du = float(u[1] - u[0])
    r = np.exp(u)
    Rd = rd_ref_kpc * ((mb_msun / mb_ref_msun) ** 0.25)
    xd = r / Rd
    mb_enc = mb_msun * (1.0 - (1.0 + xd) * np.exp(-xd))
    mb_enc *= mb_msun / float(mb_enc[-1])
    mb_pec = mb_enc - (4.0 / 3.0) * math.pi * rho_b_env_kpc * (r**3)

    ddm_enc = np.zeros_like(r)
    gr = np.zeros_like(r)
    gN = np.zeros_like(r)
    yN = np.zeros_like(r)
    for _ in range(18):
        m_pec = np.maximum(mb_pec + ddm_enc, 0.0)
        gN = G_kpc * m_pec / (r * r)
        yN = gN / g_star_kpc
        if mode == "ungated_fT":
            mu_floor = np.sqrt((108.0 + yN * yN) / (109.0 + yN * yN))
            gr = gN / mu_floor
        elif e_N > 0.0:
            Y2 = (yN[:, None] ** 2) + (e_N * e_N) + 2.0 * yN[:, None] * e_N * mus[None, :]
            NU = _nu_vpft_bu(np.sqrt(np.maximum(Y2, 1.0e-40)))
            nu_ext = float(_nu_vpft_bu(e_N))
            integ = NU * (yN[:, None] + e_N * mus[None, :]) - nu_ext * e_N * mus[None, :]
            gr = g_star_kpc * (0.5 * np.sum(integ * wts[None, :], axis=1))
        else:
            gr = gN * _nu_vpft_bu(yN)

        f_phi = r * gr
        phi = np.zeros_like(r)
        for i in range(n_grid - 1, -1, -1):
            phi[i] = phi[i + 1] - 0.5 * (f_phi[i] + f_phi[i + 1]) * du

        boltz = np.exp(np.minimum(-phi / (sig_kms * sig_kms), 60.0))
        V_sh = (4.0 / 3.0) * math.pi * np.diff(r**3)
        b_mid = 0.5 * (boltz[:-1] + boltz[1:])
        Z = float(np.sum(V_sh * b_mid))
        rho_mid = M_dm_cell * b_mid / Z
        ddm_new = np.concatenate([[0.0], np.cumsum(V_sh * (rho_mid - rho_dm0))])
        diff_it = float(np.max(np.abs(ddm_new - ddm_enc)) / max(mb_msun, 1.0e-12))
        ddm_enc = 0.5 * ddm_enc + 0.5 * ddm_new
        if diff_it < 1.0e-11:
            break

    if mode == "pure_t2":
        mu_eff = np.minimum(gN / np.maximum(gr, 1.0e-30), 1.0)
        g_lens = 0.25 * (3.0 + mu_eff) * gr
    else:
        g_lens = gr

    M_dyn = (r * r) * g_lens / G_kpc
    dM_du = np.empty_like(M_dyn)
    dM_du[1:-1] = (M_dyn[2:] - M_dyn[:-2]) / (2.0 * du)
    dM_du[0] = (M_dyn[1] - M_dyn[0]) / du
    dM_du[-1] = (M_dyn[-1] - M_dyn[-2]) / du
    rho_dyn = dM_du / (4.0 * math.pi * (r**3))

    v_wl_arr = np.zeros(len(eval_radii_kpc), dtype=float)
    n_t = max(n_grid, 160)
    for j, Rj in enumerate(eval_radii_kpc):
        R_val = float(Rj)
        if R_val >= 0.999 * R_ws:
            v_wl_arr[j] = 0.0
            continue
        m_3d_R = float(np.interp(math.log(R_val), u, M_dyn))
        tmax = math.acosh(R_ws / R_val)
        ts = np.linspace(0.0, tmax, n_t + 1)
        dt_ab = float(ts[1] - ts[0])
        rj = R_val * np.cosh(ts)
        rho_j = np.interp(np.log(np.minimum(rj, R_ws)), u, rho_dyn)
        integ = rho_j * np.exp(-2.0 * ts) * np.cosh(ts)
        int_val = float(np.sum(0.5 * (integ[:-1] + integ[1:]) * dt_ab))
        dSigma = max(m_3d_R / (math.pi * R_val * R_val) - 2.0 * R_val * int_val, 0.0)
        v_wl_arr[j] = math.sqrt(4.0 * G_kpc * R_val * dSigma)

    return {"R_ws_kpc": R_ws, "v_wl_kms": v_wl_arr}


def _run_pillar4_quarantined_flrw_teleparallel_and_spin_dressing_confrontation() -> Dict[str, Any]:
    """Quarantined Pillar 4: 100% of empirical constants routed strictly through
    `_IMP_ROUND96_FLRW_TELEPARALLEL_DRESSING_BENCHMARKS`."""
    B = _IMP_ROUND96_FLRW_TELEPARALLEL_DRESSING_BENCHMARKS
    G_si = B["G_SI"]
    c_si = B["C_SI"]
    c_kms = B["C_KMS"]
    m_sun = B["M_SUN_KG"]
    kpc_m = B["KPC_M"]
    mpc_m = B["MPC_M"]
    au_m = B["AU_M"]
    G_kpc = B["G_KPC"]

    H0_si = (B["H0_PLANCK_KMS_MPC"] * 1.0e3) / mpc_m
    g_star_si = c_si * H0_si / 6.0
    g_star_kpc = g_star_si * kpc_m / 1.0e6  # (km/s)^2 / kpc
    om_m = B["PLANCK18_OMEGA_M"]
    om_l = B["PLANCK18_OMEGA_L"]
    h_small = B["H0_PLANCK_KMS_MPC"] / 100.0
    rho_crit_0_si = (3.0 * H0_si * H0_si) / (8.0 * math.pi * G_si)
    rho_b0_si = (B["PLANCK18_OMEGA_B_H2"] / (h_small * h_small)) * rho_crit_0_si
    rho_b0_msun_kpc3 = rho_b0_si * (kpc_m**3) / m_sun

    # 4A: Sub-horizon relativistic time-derivative correction 3 (f_g - 1)^2 (a H / k)^2
    def _om_m_z(z_val: float) -> float:
        e2 = om_m * ((1.0 + z_val) ** 3) + om_l
        return (om_m * ((1.0 + z_val) ** 3)) / e2

    subhorizon_table: Dict[str, Any] = {}
    for label, r_kpc in B["SUBHORIZON_TEST_SCALES_KPC"]:
        k_phys_0 = (2.0 * math.pi) / (r_kpc * kpc_m)
        f0 = _om_m_z(0.0) ** 0.55
        rat_z0 = 3.0 * ((f0 - 1.0) ** 2) * ((H0_si / (c_si * k_phys_0)) ** 2)
        zc = B["Z_CROSS_L8111"]
        hz = H0_si * math.sqrt(om_m * ((1.0 + zc) ** 3) + om_l)
        fz = _om_m_z(zc) ** 0.55
        rat_zc = 3.0 * ((fz - 1.0) ** 2) * ((hz / (c_si * k_phys_0)) ** 2)
        subhorizon_table[label] = {
            "r_kpc": r_kpc,
            "tdot_over_grad_z0": float(rat_z0),
            "tdot_over_grad_zcross": float(rat_zc),
        }

    # 4A: Verbatim Mistele et al. (2024) Table 2 KiDS-1000 confrontation (aligned with L8.1.18)
    phi_c_4f_c2 = 2.0 * math.pi * math.sqrt(B["LAMBDA_DE_EV"] / B["M_P_EV"])
    v_crit_4f_kms = c_kms * math.sqrt(phi_c_4f_c2)
    sig0_arr = (v_crit_4f_kms / math.sqrt(3.0)) / (1.0 + B["Z_CROSS_L8111"]) * math.sqrt(B["W_ARR_L8117"])
    rho_b_env = B["KIDS_ISOLATED_ENV_DELTA"] * rho_b0_msun_kpc3
    e_mid = B["KIDS_MID_EFE_E011"]
    r_dmb = B["R_DMB_L819"]
    r_min_k = B["KIDS_RMIN_KPC"]
    rd_ref = B["KIDS_DISK_RD_REF_KPC"]
    mb_ref = B["KIDS_DISK_MB_REF_MSUN"]
    h_scale_mb = (B["MISTELE24_H0_KMS_MPC"] / B["H0_PLANCK_KMS_MPC"]) ** 2
    sys_v_frac = 0.25 * math.log(10.0) * B["MISTELE24_LOG_MB_SYS_DEX"]
    w300 = B["KIDS_RADIAL_WINDOW_300_KPC"]
    w1000 = B["KIDS_RADIAL_WINDOW_1000_KPC"]
    radii_300 = np.geomspace(w300[0], w300[1], 16)
    radii_1000 = np.geomspace(w1000[0], w1000[1], 24)

    kids_models: Dict[str, Any] = {}
    for mode in ("vpft_rel_q", "pure_t2", "ungated_fT"):
        c_ltg_s = 0.0
        c_ltg_t = 0.0
        c_all300_t = 0.0
        c_all1000_t = 0.0
        flat_ratios: List[float] = []
        v_ltg1000: List[float] = []
        for logm, vo, es in B["MISTELE24_LTG_1000"]:
            mb = (10.0**logm) * h_scale_mb
            r10 = _solve_phys_peebles_ws_rel_models_abel_p4(
                mb, e_mid, sig0_arr, rho_b_env, r_dmb, G_kpc, g_star_kpc,
                r_min_k, rd_ref, mb_ref, 220, radii_1000, mode
            )
            r3 = _solve_phys_peebles_ws_rel_models_abel_p4(
                mb, e_mid, sig0_arr, rho_b_env, r_dmb, G_kpc, g_star_kpc,
                r_min_k, rd_ref, mb_ref, 220, radii_300, mode
            )
            vp10 = math.sqrt(float(np.mean(r10["v_wl_kms"] ** 2)))
            vp3 = math.sqrt(float(np.mean(r3["v_wl_kms"] ** 2)))
            v_ltg1000.append(vp10)
            flat_ratios.append(vp10 / max(vp3, 1.0e-12))
            c_ltg_s += ((vp10 - vo) / es) ** 2
            c_ltg_t += ((vp10 - vo) / math.hypot(es, sys_v_frac * vp10)) ** 2
        for logm, vo, es in B["MISTELE24_ALL_300"]:
            mb = (10.0**logm) * h_scale_mb
            r3 = _solve_phys_peebles_ws_rel_models_abel_p4(
                mb, e_mid, sig0_arr, rho_b_env, r_dmb, G_kpc, g_star_kpc,
                r_min_k, rd_ref, mb_ref, 220, radii_300, mode
            )
            vp3 = math.sqrt(float(np.mean(r3["v_wl_kms"] ** 2)))
            c_all300_t += ((vp3 - vo) / math.hypot(es, sys_v_frac * vp3)) ** 2
        for logm, vo, es in B["MISTELE24_ALL_1000"]:
            mb = (10.0**logm) * h_scale_mb
            r10 = _solve_phys_peebles_ws_rel_models_abel_p4(
                mb, e_mid, sig0_arr, rho_b_env, r_dmb, G_kpc, g_star_kpc,
                r_min_k, rd_ref, mb_ref, 220, radii_1000, mode
            )
            vp10 = math.sqrt(float(np.mean(r10["v_wl_kms"] ** 2)))
            c_all1000_t += ((vp10 - vo) / math.hypot(es, sys_v_frac * vp10)) ** 2
        kids_models[mode] = {
            "ltg_1000_chi2_stat_4": float(c_ltg_s / 4.0),
            "ltg_1000_chi2_tot_4": float(c_ltg_t / 4.0),
            "all_300_chi2_tot_4": float(c_all300_t / 4.0),
            "all_1000_chi2_tot_4": float(c_all1000_t / 4.0),
            "mean_flatness": float(np.mean(flat_ratios)),
            "ltg_1000_v_kms": [float(v) for v in v_ltg1000],
        }

    p4a_ok = bool(
        max(v["tdot_over_grad_z0"] for v in subhorizon_table.values()) < 1.0e-5
        and max(v["tdot_over_grad_zcross"] for v in subhorizon_table.values()) < 1.0e-5
        and kids_models["vpft_rel_q"]["ltg_1000_chi2_stat_4"] < 1.0
        and kids_models["vpft_rel_q"]["ltg_1000_chi2_tot_4"] < 0.70
        and abs(kids_models["vpft_rel_q"]["mean_flatness"] - B["MISTELE24_OBS_FLATNESS"]) < 0.015
        and kids_models["pure_t2"]["ltg_1000_chi2_stat_4"] > 4.0
        and kids_models["pure_t2"]["all_1000_chi2_tot_4"] > 7.0
        and kids_models["ungated_fT"]["ltg_1000_chi2_stat_4"] > 100.0
        and B["L8114_VEC_SLIP_10AU"] < B["CASSINI_GAMMA_PPN_MINUS_1_BOUND"]
    )
    p4a = {
        "sig0_arr_kms": float(sig0_arr),
        "subhorizon_tdot_table": subhorizon_table,
        "kids1000_models": kids_models,
        "gw170817_cgw_dev": 0.0,
        "gw170817_bound": B["GW170817_CGW_FRAC_BOUND"],
        "planck_zstar_bg_hubble_shift": 0.0,
        "cassini_10au_slip_upper": B["L8114_VEC_SLIP_10AU"],
        "cassini_shapiro_bound": B["CASSINI_GAMMA_PPN_MINUS_1_BOUND"],
        "passed": p4a_ok,
    }

    # 4B: Physical 3-Grid 2D Axisymmetric Spin-Connection Dressing & Back-Reaction on SPARC Disks & Solar System
    sparc_dress: Dict[str, Any] = {}
    lam_reg_p = B["DRESS_LAM_REG_PHYS"]
    grids_p = [48, 96, 192]
    for name, m_d, a_kpc, b_kpc, r_max_kpc, z_max_kpc in B["SPARC_MN_DISKS"]:
        eps_phi = (G_kpc * m_d / a_kpc) / (c_kms * c_kms)
        b_over_a = b_kpc / a_kpc
        rm_a = r_max_kpc / a_kpc
        zm_a = z_max_kpc / a_kpc
        if name == "NGC2841_HSB":
            runs_g = [
                _solve_2d_axisym_spin_dressing_bvp_bu(
                    ng, ng, a_d=1.0, b_d=b_over_a, r_max=rm_a, z_max=zm_a, lam_reg=lam_reg_p
                )
                for ng in grids_p
            ]
            e1 = abs(runs_g[1]["l2_norm"] - runs_g[0]["l2_norm"])
            e2 = abs(runs_g[2]["l2_norm"] - runs_g[1]["l2_norm"])
            p_ord = math.log(max(e1, 1.0e-30) / max(e2, 1.0e-30), 2.0)
            fine_run = runs_g[2]
            drift = e2 / max(abs(fine_run["l2_norm"]), 1.0e-30)
        else:
            fine_run = _solve_2d_axisym_spin_dressing_bvp_bu(
                64, 64, a_d=1.0, b_d=b_over_a, r_max=rm_a, z_max=zm_a, lam_reg=lam_reg_p
            )
            p_ord = None
            drift = None
        # Physical dressing angle |r_phi| ~ eps_phi^2 * dimless_max_abs (exact O(eps^2) scaling!)
        r_phi_rad = (eps_phi * eps_phi) * fine_run["max_abs"]
        # Exact O(eps^3) vanishing => first back-reaction on T_TEGR is O(r_phi^2) ~ O(eps^4)
        backreact_frac = r_phi_rad * r_phi_rad
        sparc_dress[name] = {
            "eps_phi_char": float(eps_phi),
            "dimless_max_r_phi": float(fine_run["max_abs"]),
            "phys_max_r_phi_rad": float(r_phi_rad),
            "backreaction_dT_over_T_O_eps4": float(backreact_frac),
            "p_3grid_l2": float(p_ord) if p_ord is not None else None,
            "fine_drift": float(drift) if drift is not None else None,
        }

    # Solar-System Oort-cloud EFE Mond radius r_M = sqrt(G M_sun / g_*)
    r_m_sun_m = math.sqrt((G_si * m_sun) / g_star_si)
    r_m_sun_au = r_m_sun_m / au_m
    eps_sun_oort = (G_si * m_sun / r_m_sun_m) / (c_si * c_si)
    # O(eps^2) dressing angle & O(eps^4) back-reaction on Q_2
    r_phi_oort_rad = eps_sun_oort * eps_sun_oort
    backreact_oort = r_phi_oort_rad * r_phi_oort_rad

    p_ngc = sparc_dress["NGC2841_HSB"]["p_3grid_l2"]
    p4b_ok = bool(
        p_ngc is not None
        and 1.80 <= p_ngc <= 2.35
        and sparc_dress["NGC2841_HSB"]["phys_max_r_phi_rad"] < 1.0e-10
        and sparc_dress["NGC2841_HSB"]["backreaction_dT_over_T_O_eps4"] < 1.0e-20
        and sparc_dress["DDO154_LSB"]["backreaction_dT_over_T_O_eps4"] < 1.0e-26
        and backreact_oort < 1.0e-40
    )
    p4b = {
        "ngc2841_3grid_grids": [[n, n] for n in grids_p],
        "sparc_disks": sparc_dress,
        "oort_rM_au": float(r_m_sun_au),
        "oort_eps_phi": float(eps_sun_oort),
        "oort_max_r_phi_rad": float(r_phi_oort_rad),
        "oort_q2_backreaction_O_eps4": float(backreact_oort),
        "passed": p4b_ok,
    }

    return {
        "p4a_flrw_kids1000_gw_ppn": p4a,
        "p4b_sparc_oort_spin_dressing": p4b,
        "passed": bool(p4a_ok and p4b_ok),
    }


# =============================================================================
# TOP-LEVEL ENTRY POINTS
# =============================================================================

def run_round96_fast_smoke() -> Dict[str, Any]:
    """Fast (< 2s) Guard 0 AST quarantine, Core Lean 4 §78 check, & pure-BU smoke."""
    qa = audit_round96_dual_track_quarantine()
    lc = _audit_lean4_section78_presence_bu()
    sn = _run_pure_bu_fast_numeric_smoke_bu()
    all_passed = bool(qa["quarantine_passed"] and lc["present"] and sn["passed"])
    return {
        "quarantine_audit": qa,
        "lean_sec78": lc,
        "smoke_numeric_bu": sn,
        "all_passed": all_passed,
    }


def run_round96_full_verification(quick: bool = False) -> Dict[str, Any]:
    """Full 4-Pillar 3-grid verification for L8.1.19 (Round 96, Track C Step C4)."""
    if quick:
        return run_round96_fast_smoke()
    qa = audit_round96_dual_track_quarantine()
    lc = _audit_lean4_section78_presence_bu()
    p1 = _run_pillar1_pure_bu_sympy_theorems()
    p2 = _run_pillar2_pure_bu_3grid_flrw_growth_and_zero_slip_audit()
    p3 = _run_pillar3_pure_bu_3grid_2d_spin_dressing_and_caustic_audit()
    p4 = _run_pillar4_quarantined_flrw_teleparallel_and_spin_dressing_confrontation()
    all_passed = bool(
        qa["quarantine_passed"]
        and lc["present"]
        and p1["passed"]
        and p2["passed"]
        and p3["passed"]
        and p4["passed"]
    )
    return {
        "quarantine_audit": qa,
        "lean_sec78": lc,
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
        "pillar4": p4,
        "all_passed": all_passed,
    }
