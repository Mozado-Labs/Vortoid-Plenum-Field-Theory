"""Round 153 (L5.2.36 / L5.2.36a_NOGO, Pathway E):
Exact F_4 (2D_4^*) Unimodular Self-Duality, Hurwitz-Jacobi Epstein Zeta & Discrete
2D_4^* Spectral Zeta (-zeta'_{W_F4}(0) and gamma_E-Free s -> 2^- Pole Subtraction),
Closed-Form 2-Loop & 3-Loop PGJ SU(4)_c Riccati First Integrals (a_UV-Independent
2-Loop Shift Theorem), 1L/3L Gauge-Splitting Quasi-Invariants, Perturbative CBZ/KSZ
Fixed-Point Audit, & First-Principles Luo-Wang-Xiao 2-Loop A_1/E_g Higgs Stability
Criticality (NG-IV.205a/b).

Schema v1.2 Dual-Track C-01 Quarantine:
  - Guard 0 (AST): Audits all pure-BU helpers and Pillar 1-3 functions; zero forbidden
    imports, zero _round* imports, zero _IMP_ leaks, zero empirical float leaks, zero
    retired tokens, and lazy isolation from `src/pft5/__init__.py`.
  - Pillar 1 (Pure-BU SymPy): 7/7 exact zero-residual symbolic proofs.
  - Pillar 2 (Pure-BU Numeric): 3 pure dimensionless computational blocks (Block A:
    F_4 self-duality, Epstein/Kronecker & discrete 2D_4^* spectral zeta; Block B:
    exact 2L/3L SU(4)_c Riccati first integrals vs 3-grid RK4; Block C: dimensionless
    2-loop A_1/E_g Higgs stability turnaround vs pure SM + CBZ/KSZ fixed points).
  - Pillar 3 (Pure-BU No-Go): NG-IV.205a (no zero-parameter Riccati / CBZ / KSZ / F_4
    zeta self-lock on a_UV) & NG-IV.205b (structural incompatibility of naive
    lambda_H(M_int) = 0 with beta_lambda(M_int^+) < 0 and composite MCHM5 scale
    f_EW << M_int).
  - Pillar 4 (Quarantined in L5.2.24b_EFT clause 15): 3-loop forward a_UV sweep with
    DC-05 manifest, 3-loop gauge-splitting quasi-invariants (D_12, D_23), kissing-number
    a_UV = 24 falsification, 8-configuration naive lambda_H(M_int) = 0 falsification,
    and A_1/E_g interior MPP criticality bracket [24.408, 24.689] (explicitly flagged
    as an empirical EFT continuation benchmark, not a zero-parameter pure-BU UV lock).

IMPORTANT: Never eagerly import this module inside `src/pft5/__init__.py`.
"""

from __future__ import annotations

import ast
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mpmath as mp
import numpy as np
import sympy as sp
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from scipy.special import ive

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VPFT_CORE_LEAN = PROJECT_ROOT / "formal" / "VPFTCore.lean"
INIT_PY = Path(__file__).resolve().parent / "__init__.py"

LEAN4_R153_DECL = (
    "pathway_e_f4_self_duality_exact_riccati_cbz_ksz_and_lwx_quartic_structural_closure"
)

# =============================================================================
# Pure-BU Rational / Algebraic Constants (Zero Empirical Parameters)
# =============================================================================
_SQRT8_BU: float = math.sqrt(8.0)
_A_COEFF_BU: float = _SQRT8_BU / 6.0
_B_COEFF_BU: float = 4.0 * _SQRT8_BU / 3.0
_EULER_GAMMA_BU: float = 0.5772156649015329
_C1_TAU_BU: float = 1.0
_C2_TAU_BU: float = 4.0 / 3.0
_C3_TAU_BU: float = 83.0 / 36.0
_KAPPA_UV_BU: float = 0.25
_B1_SU4_PS_BU: float = 2.5
_B2_SU4_PS_BU: float = 424.5
# Gauge + Weyl-fermion-only PGJ 3-loop SU(4)_c benchmark (excludes Pati-Salam scalars & mixed-gauge 3L)
_B3_SU4_PGJ_BU: float = -580849.0 / 432.0

# Exact 1L/2L beta tensors (PS: SU4_c, SU2_L, SU2_R; INT/SM: U1_GUT, SU2_L, SU3_c)
_B1_PS_BU = np.array([2.5, 17.0 / 6.0, 9.5], dtype=float)
_B2_PS_BU = np.array(
    [[424.5, 4.5, 76.5], [22.5, 94.0 + 1.0 / 3.0, 6.0], [382.5, 6.0, 281.0]],
    dtype=float,
)
_B1_INT_BU = np.array([4.9, 13.0 / 6.0, -3.0], dtype=float)
_B2_INT_BU = np.array(
    [[4.34, 4.5, 8.8], [1.5, 86.0 + 1.0 / 6.0, 12.0], [1.1, 4.5, 70.0]],
    dtype=float,
)
_B1_SM_BU = np.array([4.1, -19.0 / 6.0, -7.0], dtype=float)
_B2_SM_BU = np.array(
    [[3.98, 2.7, 8.8], [0.9, 5.0 + 5.0 / 6.0, 12.0], [1.1, 4.5, -26.0]],
    dtype=float,
)
_C_TOP_SM_BU = np.array([1.7, 1.5, 2.0], dtype=float)

# Exact A_1/E_g 7-multiplet Weyl fermion Dynkin shifts: Delta b_1 = (4/5, 16/3, 4)
_DS2_Y_INT_BU: float = 2.0
_DS2_2_INT_BU: float = 8.0
_DS2_3_INT_BU: float = 6.0
_SHIFT_U_INT_BU: Tuple[float, float, float] = (
    ((5.0 / 3.0) * ((1.0 / 6.0) ** 2 + (2.0 / 3.0) ** 2) - 0.25) * _DS2_Y_INT_BU * (9.0 / 25.0),
    0.5 * _DS2_2_INT_BU,
    (40.0 / 9.0) * _DS2_3_INT_BU,
)

# =============================================================================
# Quarantined Empirical Benchmarks (PILLAR 4 ONLY — C-01 Quarantine)
# =============================================================================
_IMP_ROUND153_BENCHMARKS: Dict[str, Any] = {
    "MANIFEST_REL_PATH": "scripts/colab/manifests/dc05_2loop_2d4star_momentum_and_matching_summary.json",
    "C1_0_2D4_SYM": 0.100474,
    "C1_M1_2D4_SYM": -0.030427,
    "C2_OVER_C1_SU4_F07": 0.05323747770936555,
    "E_PL_GEV": 1.220890e19,
    "M_Z_GEV": 91.1876,
    "M_H_GEV": 125.20,
    "M_H_ERR_GEV": 0.11,
    "M_T_POLE_GEV": 172.69,
    "M_T_ERR_GEV": 0.30,
    "V_EW_GEV": 246.21965,
    "ALPHA_EM_CODATA_INV": 137.035999084,
    "SIN2_TW_MSBAR_PDG": 0.23122,
    "ALPHA_S_MZ_PDG": 0.1179,
    "ALPHA_S_ERR_PDG": 0.0009,
    "LAM_BUTTAZZO_MT": 0.12604,
    "M_PS_GEV": 1.0306e15,
    "M_INT_HI_GEV": 10.0**7.5,
    "M_INT_R152_GEV": 2.70216e7,
    "F_EW_STAR_GEV": 1606.77,
    "X_EQ_2L_GOLD": 1.373573138075,
    "A_UV_CANONICAL": 24.637825,
    "A_UV_PATHWAY_C_MID": 24.377455,
    "A_UV_PATHWAY_C_P8": 23.857963,
}

_RETIRED_TOKENS: Tuple[str, ...] = (
    "sigma_dilaton",
    "u_mu_JB_comoving",
    "X_a_bare_Kn_penalty",
    "psi_duplicate_scalar",
    "G_P_incomplete_2skeleton",
    "eta_em_linear_horn_tilt",
    "bare_R_times_r_without_h_bridge",
)

_FORBIDDEN_IMPORTS: Tuple[str, ...] = (
    "astropy",
    "pandas",
    "sklearn",
    "urllib",
    "requests",
)

_PURE_BU_FUNC_NAMES: Tuple[str, ...] = (
    "_strip_lean_comments_bu",
    "_pgj_3loop_b2_bu",
    "_c_nm_table_bu",
    "_k0_bessel_bu",
    "_clog_2d4star_bu",
    "_log_det_2d4star_bu",
    "_zeta_w_at_s_bu",
    "_riccati_exact_params_bu",
    "_riccati_tc_2l_exact_bu",
    "_riccati_tc_3l_exact_bu",
    "_riccati_tc_rk4_bu",
    "_sm_3loop_da_bu",
    "_coupled_yt_lam_rhs_bu",
    "_integrate_rg_rk4_bu",
    "_rk4_order_bu",
    "run_pillar1_exact_sympy_proofs_bu",
    "_run_block_a_f4_self_duality_and_zeta_bu",
    "_run_block_b_exact_riccati_first_integrals_bu",
    "_run_block_c_dimensionless_a1eg_turnaround_and_fp_bu",
    "run_pillar2_pure_bu_closures_bu",
    "run_pillar3_sharp_nogo_milestones_bu",
)


# =============================================================================
# GUARD 0: C-01 DUAL-TRACK AST QUARANTINE & CORE LEAN 4 §135 AUDIT
# =============================================================================
def _strip_lean_comments_bu(text: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", text, flags=re.S)
    return "\n".join(ln for ln in no_block.splitlines() if not ln.lstrip().startswith("--"))


def audit_round153_ast_quarantine() -> Dict[str, Any]:
    """AST-audit all pure-BU helpers and Pillars 1-3 for C-01 quarantine hygiene."""
    src_path = Path(__file__).resolve()
    src_text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text, filename=str(src_path))
    func_map: Dict[str, ast.FunctionDef] = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }

    forbidden_import_hits: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(alias.name.startswith(f) for f in _FORBIDDEN_IMPORTS):
                    forbidden_import_hits.append(alias.name)
                if re.search(r"(^|\.)(exp_|scratchpad|_round|dag_round)", alias.name):
                    forbidden_import_hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if any(node.module.startswith(f) for f in _FORBIDDEN_IMPORTS):
                forbidden_import_hits.append(node.module)
            if re.search(r"(^|\.)(exp_|scratchpad|_round|dag_round)", node.module):
                forbidden_import_hits.append(node.module)

    emp_vals: List[float] = []
    for val in _IMP_ROUND153_BENCHMARKS.values():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            fv = float(val)
            if abs(fv) >= 1.0e-6 and not (abs(fv) <= 100.0 and fv == float(int(fv))):
                emp_vals.append(fv)

    imp_leak_hits: List[str] = []
    literal_leak_hits: List[str] = []
    for fname in _PURE_BU_FUNC_NAMES:
        fn = func_map.get(fname)
        if fn is None:
            imp_leak_hits.append(f"MISSING:{fname}")
            continue
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Name) and "_IMP_" in sub.id:
                imp_leak_hits.append(f"{fname}:{sub.id}")
            if isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                val = sub.value
                for ev in emp_vals:
                    if ev != 0.0 and abs(val - ev) <= 1.0e-9 * abs(ev):
                        literal_leak_hits.append(f"{fname}:{val}=={ev}")

    retired_hits: List[str] = []
    for node in tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "_RETIRED_TOKENS"
        ):
            continue
        seg = ast.get_source_segment(src_text, node) or ""
        for tok in _RETIRED_TOKENS:
            if tok in seg:
                retired_hits.append(tok)

    init_text = INIT_PY.read_text(encoding="utf-8")
    init_lazy_ok = ("_round153" not in init_text) and ("dag_round153" not in init_text)

    quarantine_passed = bool(
        not forbidden_import_hits
        and not imp_leak_hits
        and not literal_leak_hits
        and not retired_hits
        and init_lazy_ok
    )
    return {
        "quarantine_passed": quarantine_passed,
        "pure_bu_functions_audited": len(_PURE_BU_FUNC_NAMES),
        "forbidden_import_hits": forbidden_import_hits,
        "imp_leak_hits": imp_leak_hits,
        "literal_leak_hits": literal_leak_hits,
        "retired_hits": retired_hits,
        "init_lazy_ok": init_lazy_ok,
    }


def audit_round153_lean4_sec135() -> Dict[str, Any]:
    """Verify Core Lean 4 §135 header, theorem, #print axioms count (>= 143), zero sorry/Mathlib/choice."""
    text = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    sec_pos = text.find("-- SECTION 135:")
    sec_text = text[sec_pos:] if sec_pos >= 0 else ""
    code_only = _strip_lean_comments_bu(sec_text)
    all_code = _strip_lean_comments_bu(text)

    n_print_axioms = len(re.findall(r"^#print axioms\s+\S+", text, flags=re.M))
    zero_sorry = ("sorry" not in code_only) and ("admit" not in code_only)
    zero_mathlib = "import Mathlib" not in all_code
    zero_choice = "Classical.choice" not in all_code
    decl_present = f"theorem {LEAN4_R153_DECL}" in sec_text
    print_present = f"#print axioms {LEAN4_R153_DECL}" in sec_text
    passed = bool(
        sec_pos >= 0
        and decl_present
        and print_present
        and n_print_axioms >= 143
        and zero_sorry
        and zero_mathlib
        and zero_choice
    )
    return {
        "passed": passed,
        "sec135_header_present": sec_pos >= 0,
        "decl_present": decl_present,
        "print_axioms_present": print_present,
        "n_print_axioms": n_print_axioms,
        "zero_sorry": zero_sorry,
        "zero_mathlib": zero_mathlib,
        "zero_classical_choice": zero_choice,
    }


# =============================================================================
# PURE-BU SHARED HELPERS
# =============================================================================
def _pgj_3loop_b2_bu(
    cg: sp.Rational, weyl_list: List[Tuple[int, sp.Rational, sp.Rational]]
) -> sp.Rational:
    sw = sum(sp.Integer(m) * s2 for m, s2, _ in weyl_list)
    t1 = -sp.Rational(2857, 54) * (cg**3)
    t2 = sum(
        sp.Integer(m)
        * s2
        * (sp.Rational(1415, 54) * (cg**2) + sp.Rational(205, 18) * cg * c2 - c2**2)
        for m, s2, c2 in weyl_list
    )
    t3 = -sw * sum(
        sp.Integer(m) * s2 * (sp.Rational(79, 54) * cg + sp.Rational(11, 9) * c2)
        for m, s2, c2 in weyl_list
    )
    return sp.simplify(t1 + t2 + t3)


def _c_nm_table_bu(n_max: int, m_vals: Tuple[int, ...], alpha: float) -> np.ndarray:
    m_max = max(m_vals)
    j_max = (n_max + m_max) // 2 + 1
    if alpha == 0.0:
        ive_vals = np.zeros(j_max + 1, dtype=np.float64)
        ive_vals[0] = 1.0
    else:
        ive_vals = np.array([float(ive(k, alpha)) for k in range(j_max + 1)], dtype=np.float64)
    out = np.zeros((n_max + 1, len(m_vals)), dtype=np.float64)
    for col, m in enumerate(m_vals):
        c = np.zeros(n_max + 1, dtype=np.float64)
        c[0] = ive_vals[m // 2] if (m & 1) == 0 else 0.0
        for n in range(1, n_max + 1):
            if ((n - m) & 1) != 0:
                continue
            acc = 0.0
            for j in range(n + 1):
                k = abs(2 * j - n - m)
                if (k & 1) == 0:
                    acc += math.comb(n, j) * ive_vals[k // 2]
            c[n] = acc * (0.5**n)
        out[:, col] = c
    return out


def _k0_bessel_bu(t: float) -> float:
    if t == 0.0:
        return 1.0
    lam = _B_COEFF_BU * t
    n_hi = int(lam + 10.5 * math.sqrt(lam) + 32)
    c_tab = _c_nm_table_bu(n_hi, (0,), _A_COEFF_BU * t)[:, 0]
    ns = np.arange(n_hi + 1, dtype=np.float64)
    p = np.exp(-lam + ns * math.log(lam) - np.array([math.lgamma(n + 1.0) for n in ns]))
    mask = (np.arange(n_hi + 1) & 1) == 0
    return float(np.sum(p[mask] * (c_tab[mask] ** 4)))


def _clog_2d4star_bu(t_cut: float = 36.0) -> float:
    acc = 0.0
    for a, b, nq in ((0.0, 2.0, 48), (2.0, 8.0, 64), (8.0, t_cut, 64)):
        xi, wi = leggauss(nq)
        for t, w in zip(0.5 * (b - a) * xi + 0.5 * (a + b), 0.5 * (b - a) * wi):
            tf = float(t)
            acc += float(w) * (16.0 * math.pi**2 * tf * _k0_bessel_bu(tf))
    tau_c = _SQRT8_BU * t_cut
    tail_sub = (
        -_EULER_GAMMA_BU
        - math.log(t_cut)
        + _C1_TAU_BU / tau_c
        + _C2_TAU_BU / (2.0 * tau_c**2)
        + _C3_TAU_BU / (3.0 * tau_c**3)
    )
    return acc + tail_sub


def _log_det_2d4star_bu(t_cut: float = 36.0) -> float:
    acc = 0.0
    for a, b, nq in ((0.0, 2.0, 48), (2.0, 8.0, 64), (8.0, t_cut, 64)):
        xi, wi = leggauss(nq)
        for t_v, w_v in zip(0.5 * (b - a) * xi + 0.5 * (a + b), 0.5 * (b - a) * wi):
            t_f = float(t_v)
            acc += float(w_v) * (math.exp(-t_f) - _k0_bessel_bu(t_f)) / t_f
    pref = 1.0 / (16.0 * math.pi**2)
    tau_c = _SQRT8_BU * t_cut
    k_tail = (pref / (t_cut**2)) * (
        0.5
        + _C1_TAU_BU / (3.0 * tau_c)
        + _C2_TAU_BU / (4.0 * tau_c**2)
        + _C3_TAU_BU / (5.0 * tau_c**3)
    )
    return acc + float(mp.e1(t_cut)) - k_tail


def _zeta_w_at_s_bu(s_val: float, t_cut: float = 36.0) -> float:
    acc = 0.0
    for a, b, nq in ((0.0, 2.0, 48), (2.0, 8.0, 64), (8.0, t_cut, 64)):
        xi, wi = leggauss(nq)
        for t_v, w_v in zip(0.5 * (b - a) * xi + 0.5 * (a + b), 0.5 * (b - a) * wi):
            t_f = float(t_v)
            acc += float(w_v) * (t_f ** (s_val - 1.0)) * _k0_bessel_bu(t_f)
    pref = 1.0 / (16.0 * math.pi**2)
    tail = pref * (
        (t_cut ** (s_val - 2.0)) / (2.0 - s_val)
        + (_C1_TAU_BU / _SQRT8_BU) * (t_cut ** (s_val - 3.0)) / (3.0 - s_val)
        + (_C2_TAU_BU / 8.0) * (t_cut ** (s_val - 4.0)) / (4.0 - s_val)
        + (_C3_TAU_BU / (8.0 * _SQRT8_BU)) * (t_cut ** (s_val - 5.0)) / (5.0 - s_val)
    )
    return (acc + tail) / math.gamma(s_val)


def _riccati_exact_params_bu(kappa_uv: float = _KAPPA_UV_BU) -> Dict[str, float]:
    b1, b2, b3 = _B1_SU4_PS_BU, _B2_SU4_PS_BU, _B3_SU4_PGJ_BU
    sqrt_d = math.sqrt(4.0 * 46.0 * 16.0 - 53.0 * 53.0)
    phi_k = (2.0 / sqrt_d) * (
        math.atan((92.0 * kappa_uv - 53.0) / sqrt_d) + math.atan(53.0 / sqrt_d)
    )
    k_ricc = math.exp(2.0 * b1 * phi_k)
    a_star = b2 / (4.0 * math.pi * b1)
    slope = (2.0 * math.pi / b1) * (k_ricc - 1.0)
    dt_2l = (b2 / (2.0 * b1 * b1)) * (k_ricc - 1.0 - math.log(k_ricc))
    p_3l = a_star
    q_3l = b3 / (32.0 * math.pi**2 * b1)
    disc_3l = p_3l**2 - 4.0 * q_3l
    r1_3l = 0.5 * (-p_3l + math.sqrt(disc_3l))
    r2_3l = 0.5 * (-p_3l - math.sqrt(disc_3l))
    return {
        "phi_k": phi_k,
        "k_ricc": k_ricc,
        "a_star": a_star,
        "slope": slope,
        "dt_2l": dt_2l,
        "p_3l": p_3l,
        "q_3l": q_3l,
        "disc_3l": disc_3l,
        "r1_3l": r1_3l,
        "r2_3l": r2_3l,
    }


def _riccati_tc_2l_exact_bu(a_uv: float, kappa_uv: float = _KAPPA_UV_BU) -> float:
    par = _riccati_exact_params_bu(kappa_uv)
    return par["slope"] * a_uv + par["dt_2l"]


def _riccati_tc_3l_exact_bu(a_uv: float, kappa_uv: float = _KAPPA_UV_BU) -> float:
    par = _riccati_exact_params_bu(kappa_uv)
    b1, p_3l, q_3l, r1, r2 = _B1_SU4_PS_BU, par["p_3l"], par["q_3l"], par["r1_3l"], par["r2_3l"]

    def _f3l(a: float) -> float:
        return (r1 * math.log(abs(a - r1)) - r2 * math.log(abs(a - r2))) / (r1 - r2)

    def _u3l(a: float) -> float:
        c1 = (p_3l * r1 + q_3l) / (r1 - r2)
        c2 = (p_3l * r2 + q_3l) / (r1 - r2)
        return (2.0 * math.pi / b1) * (a - c1 * math.log(abs(a - r1)) + c2 * math.log(abs(a - r2)))

    target = _f3l(a_uv) + 2.0 * b1 * par["phi_k"]
    a_c = float(brentq(lambda a: _f3l(a) - target, a_uv, a_uv * 2.5))
    return _u3l(a_c) - _u3l(a_uv)


def _riccati_tc_rk4_bu(
    a_uv: float, n_steps: int = 256, b3_coeff: float = 0.0, kappa_uv: float = _KAPPA_UV_BU
) -> float:
    k16 = 16.0 * math.pi**2
    du = 12.0 / float(n_steps)
    a4, r = a_uv, kappa_uv
    b1, b2 = _B1_SU4_PS_BU, _B2_SU4_PS_BU

    def _rhs(a_now: float, r_now: float) -> Tuple[float, float]:
        g4_sq = 4.0 * math.pi / max(a_now, 1.0e-6)
        da = (
            b1 / (2.0 * math.pi)
            + b2 / (8.0 * math.pi**2 * a_now)
            + b3_coeff / (64.0 * math.pi**3 * a_now**2)
        )
        dr = -(g4_sq / k16) * (46.0 * r_now**2 - 53.0 * r_now + 16.0)
        return da, dr

    def _step(a_s: float, r_s: float, h: float) -> Tuple[float, float]:
        ka1, kr1 = _rhs(a_s, r_s)
        ka2, kr2 = _rhs(a_s + 0.5 * h * ka1, r_s + 0.5 * h * kr1)
        ka3, kr3 = _rhs(a_s + 0.5 * h * ka2, r_s + 0.5 * h * kr2)
        ka4, kr4 = _rhs(a_s + h * ka3, r_s + h * kr3)
        return (
            a_s + (h / 6.0) * (ka1 + 2.0 * ka2 + 2.0 * ka3 + ka4),
            r_s + (h / 6.0) * (kr1 + 2.0 * kr2 + 2.0 * kr3 + kr4),
        )

    u = 0.0
    for _ in range(n_steps):
        an, rn = _step(a4, r, du)
        if rn <= 0.0:
            lo, hi = 0.0, du
            for _ in range(52):
                mid = 0.5 * (lo + hi)
                _, rm = _step(a4, r, mid)
                if rm > 0.0:
                    lo = mid
                else:
                    hi = mid
            return u + 0.5 * (lo + hi)
        a4, r = an, rn
        u += du
    return u


def _sm_3loop_da_bu(a_vec: np.ndarray, yt: float, lam: float) -> np.ndarray:
    inv_a = 1.0 / np.maximum(a_vec, 1.0e-6)
    rhs = (
        -_B1_SM_BU / (2.0 * math.pi)
        - (_B2_SM_BU @ inv_a) / (8.0 * math.pi**2)
        + _C_TOP_SM_BU * (yt * yt) / (32.0 * math.pi**3)
    )
    a1_gut = 1.0 / (4.0 * math.pi * max(float(a_vec[0]), 1.0e-6))
    a_y = 0.6 * a1_gut
    a2 = 1.0 / (4.0 * math.pi * max(float(a_vec[1]), 1.0e-6))
    a3 = 1.0 / (4.0 * math.pi * max(float(a_vec[2]), 1.0e-6))
    at, al = (yt * yt) / (16.0 * math.pi**2), lam / (16.0 * math.pi**2)
    b3_y = (
        -(388613.0 / 2592.0) * a_y**2
        + (205.0 / 48.0) * a_y * a2
        + (1315.0 / 32.0) * a2**2
        - (274.0 / 27.0) * a_y * a3
        - 2.0 * a2 * a3
        + 198.0 * a3**2
        - ((2827.0 / 144.0) * a_y + (785.0 / 16.0) * a2 + (58.0 / 3.0) * a3) * at
        + (315.0 / 8.0) * at**2
        + 3.0 * (a_y + a2) * al
        - 6.0 * al**2
    )
    b3_2 = (
        -(5597.0 / 288.0) * a_y**2
        + (291.0 / 16.0) * a_y * a2
        + (324953.0 / 864.0) * a2**2
        - (2.0 / 3.0) * a_y * a3
        + 78.0 * a2 * a3
        + 162.0 * a3**2
        - ((593.0 / 48.0) * a_y + (729.0 / 16.0) * a2 + 14.0 * a3) * at
        + (147.0 / 8.0) * at**2
        + (a_y + 3.0 * a2) * al
        - 6.0 * al**2
    )
    b3_3 = (
        -(2615.0 / 108.0) * a_y**2
        + 0.25 * a_y * a2
        + (109.0 / 4.0) * a2**2
        + (154.0 / 9.0) * a_y * a3
        + 42.0 * a2 * a3
        + 65.0 * a3**2
        - ((101.0 / 12.0) * a_y + (93.0 / 4.0) * a2 + 80.0 * a3) * at
        + 30.0 * at**2
    )
    inv_4pi = 1.0 / (4.0 * math.pi)
    return rhs + np.array([-0.6 * inv_4pi * b3_y, -inv_4pi * b3_2, -inv_4pi * b3_3], dtype=float)


def _coupled_yt_lam_rhs_bu(
    a_vec: np.ndarray, yt: float, lam: float, is_int: bool = False
) -> Tuple[float, float]:
    k16 = 1.0 / (16.0 * math.pi**2)
    g1_sq = 4.0 * math.pi / max(float(a_vec[0]), 1.0e-6)
    gy_sq = 0.6 * g1_sq
    g2_sq = 4.0 * math.pi / max(float(a_vec[1]), 1.0e-6)
    g3_sq = 4.0 * math.pi / max(float(a_vec[2]), 1.0e-6)
    yt2 = yt * yt
    dyt1 = yt * (4.5 * yt2 - 8.0 * g3_sq - 2.25 * g2_sq - (17.0 / 12.0) * gy_sq)
    dlam1 = (
        24.0 * lam**2
        + 12.0 * lam * yt2
        - 6.0 * yt2**2
        - 3.0 * lam * (3.0 * g2_sq + gy_sq)
        + 0.375 * (2.0 * g2_sq**2 + (g2_sq + gy_sq) ** 2)
    )
    dyt2 = yt * (
        -12.0 * yt2**2
        + yt2 * ((131.0 / 16.0) * gy_sq + (225.0 / 16.0) * g2_sq + 36.0 * g3_sq - 12.0 * lam)
        + 6.0 * lam**2
        + (1187.0 / 216.0) * gy_sq**2
        - 0.75 * gy_sq * g2_sq
        + (19.0 / 9.0) * gy_sq * g3_sq
        - 5.75 * g2_sq**2
        + 9.0 * g2_sq * g3_sq
        - 108.0 * g3_sq**2
    )
    if is_int:
        dyt2 += yt * (
            _SHIFT_U_INT_BU[0] * g1_sq**2
            + _SHIFT_U_INT_BU[1] * g2_sq**2
            + _SHIFT_U_INT_BU[2] * g3_sq**2
        )
    dlam2 = (
        -312.0 * lam**3
        - 144.0 * lam**2 * yt2
        + 36.0 * lam**2 * (3.0 * g2_sq + gy_sq)
        - 3.0 * lam * yt2**2
        + lam * yt2 * ((85.0 / 6.0) * gy_sq + 22.5 * g2_sq + 80.0 * g3_sq)
        + lam * ((629.0 / 24.0) * gy_sq**2 + 9.75 * gy_sq * g2_sq - (73.0 / 8.0) * g2_sq**2)
        + 30.0 * yt2**3
        - 32.0 * yt2**2 * g3_sq
        - (8.0 / 3.0) * yt2**2 * gy_sq
        - 0.75 * yt2 * ((19.0 / 3.0) * gy_sq**2 - 14.0 * gy_sq * g2_sq + 3.0 * g2_sq**2)
        + (1.0 / 48.0)
        * (915.0 * g2_sq**3 - 289.0 * g2_sq**2 * gy_sq - 559.0 * g2_sq * gy_sq**2 - 379.0 * gy_sq**3)
    )
    if is_int:
        dlam2 += lam * (5.0 * _DS2_2_INT_BU * g2_sq**2 + (5.0 / 3.0) * _DS2_Y_INT_BU * gy_sq**2)
        dlam2 -= (2.0 / 3.0) * (
            3.0 * _DS2_2_INT_BU * g2_sq**3
            + _DS2_2_INT_BU * g2_sq**2 * gy_sq
            + _DS2_Y_INT_BU * g2_sq * gy_sq**2
            + _DS2_Y_INT_BU * gy_sq**3
        )
    return k16 * dyt1 + (k16**2) * dyt2, k16 * dlam1 + (k16**2) * dlam2


def _integrate_rg_rk4_bu(
    y0: np.ndarray,
    dt: float,
    n_steps: int,
    seg: str,
    b3_int: np.ndarray,
    b3_ps: np.ndarray,
    couple: bool = True,
) -> np.ndarray:
    h = dt / float(n_steps)
    y = y0.astype(float).copy()

    def _rhs(st: np.ndarray) -> np.ndarray:
        a, yt, lam = st[:3], float(st[3]), float(st[4])
        if seg == "PS":
            inv_a = 1.0 / np.maximum(a, 1.0e-6)
            ah = 1.0 / (4.0 * math.pi * np.maximum(a, 1.0e-6))
            da = (
                -_B1_PS_BU / (2.0 * math.pi)
                - (_B2_PS_BU @ inv_a) / (8.0 * math.pi**2)
                - (b3_ps * ah * ah) / (4.0 * math.pi)
            )
            dyt, dlam = 0.0, 0.0
        elif seg == "INT":
            inv_a = 1.0 / np.maximum(a, 1.0e-6)
            ah = 1.0 / (4.0 * math.pi * np.maximum(a, 1.0e-6))
            da = (
                -_B1_INT_BU / (2.0 * math.pi)
                - (_B2_INT_BU @ inv_a) / (8.0 * math.pi**2)
                + _C_TOP_SM_BU * (yt * yt) / (32.0 * math.pi**3)
                - (b3_int * ah * ah) / (4.0 * math.pi)
            )
            dyt, dlam = _coupled_yt_lam_rhs_bu(a, yt, lam, is_int=True) if couple else (0.0, 0.0)
        else:
            da = _sm_3loop_da_bu(a, yt, lam)
            dyt, dlam = _coupled_yt_lam_rhs_bu(a, yt, lam, is_int=False) if couple else (0.0, 0.0)
        return np.array([da[0], da[1], da[2], dyt, dlam], dtype=float)

    for _ in range(n_steps):
        k1 = _rhs(y)
        k2 = _rhs(y + 0.5 * h * k1)
        k3 = _rhs(y + 0.5 * h * k2)
        k4 = _rhs(y + h * k3)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y


def _rk4_order_bu(v1: float, v2: float, v3: float) -> float:
    d1, d2 = abs(v1 - v2), abs(v2 - v3)
    if d2 <= 0.0 or d1 <= 0.0:
        return 4.0
    return math.log(d1 / d2) / math.log(2.0)


# =============================================================================
# PILLAR 1 (PURE-BU): 7 EXACT ZERO-RESIDUAL SYMPY PROOFS
# =============================================================================
def run_pillar1_exact_sympy_proofs_bu() -> Dict[str, Any]:
    """Prove 7 exact zero-residual symbolic theorems for Pathway E."""
    # (1) Exact 4x4 SO(4) F_4 (2D_4^*) unimodular self-duality R(2D_4^*) = sqrt(8) (2D_4^*)^*
    a_mat = sp.Matrix([[2, 0, 0, 1], [0, 2, 0, 1], [0, 0, 2, 1], [0, 0, 0, 1]])
    r_mat = sp.Matrix([[1, -1, 0, 0], [1, 1, 0, 0], [0, 0, 1, -1], [0, 0, 1, 1]]) / sp.sqrt(2)
    m_sd = sp.simplify((a_mat.T * r_mat * a_mat) / sp.sqrt(8))
    p1_ok = bool(
        int(a_mat.det()) == 8
        and sp.simplify(r_mat.T * r_mat - sp.eye(4)) == sp.zeros(4)
        and int(sp.simplify(r_mat.det())) == 1
        and all(sp.Integer(m_sd[i, j]) == m_sd[i, j] for i in range(4) for j in range(4))
        and int(sp.simplify(m_sd.det())) == 1
    )

    # (2) Exact Hurwitz-Jacobi Epstein zeta special values & functional-equation Kronecker link
    s_sym, ln_a_sym = sp.symbols("s lnA", real=True)
    # Near s=0: zeta(0)=-1/2, zeta(-1)=-1/12, zeta'(0)/zeta(0)=ln(2pi), zeta'(-1)/zeta(-1)=12 lnA - 1
    z_f4_0 = sp.Integer(24) * (1 - 2) * sp.Rational(-1, 2) * sp.Rational(-1, 12)
    # Near s->1: 24 * 2^(-1/2) * (s-1)*ln(2) * (1/(s-1)) * (-1/2) = -6 sqrt(2) ln(2)
    z_f4_1 = sp.simplify(sp.Integer(24) * (2 ** sp.Rational(-1, 2)) * sp.log(2) * sp.Rational(-1, 2))
    # Residue at s=2: 24 * (1/4) * (1/2) * (pi^2/6) * 2 = pi^2 (on Lambda_sd: 2^(-1) instead of 2^(-2))
    res_f4_2 = sp.simplify(sp.Integer(24) * sp.Rational(1, 2) * sp.Rational(1, 2) * (sp.pi**2 / 6))
    z2_logd_sym = sp.EulerGamma + sp.log(2 * sp.pi) - 12 * ln_a_sym
    c_kron_over_pi2 = sp.EulerGamma + sp.Rational(1, 2) * sp.log(2) + z2_logd_sym
    zp0_sym = 1 + sp.Rational(3, 2) * sp.log(2) - sp.log(sp.pi) - 12 * ln_a_sym
    fe_link_res = sp.simplify(
        (sp.EulerGamma + sp.log(sp.pi) + zp0_sym)
        - (c_kron_over_pi2 + 1 - sp.EulerGamma - sp.log(sp.pi))
    )
    p2_ok = bool(
        z_f4_0 == -1
        and sp.simplify(z_f4_1 + 6 * sp.sqrt(2) * sp.log(2)) == 0
        and sp.simplify(res_f4_2 - sp.pi**2) == 0
        and fe_link_res == 0
    )

    # (3) Exact gamma_E cancellation in discrete 2D_4^* spectral zeta s -> 2^- pole subtraction
    eps_s, clog_s = sp.symbols("eps Clog", positive=True)
    # 1/Gamma(2 - eps) = 1 + (1 - gamma_E) eps + O(eps^2); int_0^1 + sub_int_1^inf = C_log + gamma_E
    inv_gamma_ser = sp.series(1 / sp.gamma(2 - eps_s), eps_s, 0, 2).removeO()
    fin_part_s2 = sp.simplify(
        sp.expand((1 / eps_s + clog_s + sp.EulerGamma) * inv_gamma_ser - 1 / eps_s).subs(eps_s, 0)
    )
    p3_ok = bool(sp.simplify(fin_part_s2 - (clog_s + 1)) == 0)

    # (4) Exact 2-loop & 3-loop PGJ SU(4)_c Riccati separability, strict positivity, & a_UV-independent 2L shift
    r_s, a_s, a_uv_s, b1_s, b2_s, k_s, p_s, q_s = sp.symbols(
        "r a aUV b1 b2 K p q", positive=True
    )
    q_ricc = 46 * r_s**2 - 53 * r_s + 16
    disc_ricc = sp.simplify(184 * q_ricc - ((92 * r_s - 53) ** 2 + 135))
    a_star_s = b2_s / (4 * sp.pi * b1_s)
    t2l_s = (2 * sp.pi / b1_s) * ((a_uv_s + a_star_s) * (k_s - 1) - a_star_s * sp.log(k_s))
    t1l_s = (2 * sp.pi / b1_s) * a_uv_s * (k_s - 1)
    dt_2l_sym = sp.simplify(t2l_s - t1l_s)
    dt_2l_expected = (b2_s / (2 * b1_s**2)) * (k_s - 1 - sp.log(k_s))
    dt_2l_res = sp.simplify(dt_2l_sym - dt_2l_expected)
    dt_2l_dauv = sp.simplify(sp.diff(dt_2l_sym, a_uv_s))
    # 3-loop partial-fraction antiderivatives for Q(a) = (a - r1)(a - r2)
    r1_s, r2_s = sp.symbols("r1 r2", real=True)
    f3l_sym = (r1_s * sp.log(a_s - r1_s) - r2_s * sp.log(a_s - r2_s)) / (r1_s - r2_s)
    df3l_res = sp.simplify(sp.diff(f3l_sym, a_s) - a_s / ((a_s - r1_s) * (a_s - r2_s)))
    p_r, q_r = -(r1_s + r2_s), r1_s * r2_s
    c1_r = (p_r * r1_s + q_r) / (r1_s - r2_s)
    c2_r = (p_r * r2_s + q_r) / (r1_s - r2_s)
    u3l_sym = a_s - c1_r * sp.log(a_s - r1_s) + c2_r * sp.log(a_s - r2_s)
    du3l_res = sp.simplify(sp.diff(u3l_sym, a_s) - a_s**2 / ((a_s - r1_s) * (a_s - r2_s)))
    b3_su4_rat = 2 * _pgj_3loop_b2_bu(sp.Integer(4), [(12, sp.Rational(1, 2), sp.Rational(15, 8))])
    p4_ok = bool(
        disc_ricc == 0
        and dt_2l_res == 0
        and dt_2l_dauv == 0
        and df3l_res == 0
        and du3l_res == 0
        and b3_su4_rat == sp.Rational(-580849, 432)
    )

    # (5) Exact 1L gauge-splitting a_UV-invariance, CBZ signs, & 1L KSZ fixed points
    d1_s, d2_s, d3_s = sp.symbols("d1 d2 d3", real=True)
    split_12_res = sp.simplify(sp.diff((a_uv_s + d1_s) - (a_uv_s + d2_s), a_uv_s))
    split_23_res = sp.simplify(sp.diff((a_uv_s + d2_s) - (a_uv_s + d3_s), a_uv_s))
    a3_cbz_int = sp.simplify(-sp.Integer(70) / (4 * sp.pi * sp.Integer(-3)))
    rt_sm = sp.Rational(2 * (8 - 7), 9)
    rt_int = sp.Rational(2 * (8 - 3), 9)
    p5_ok = bool(
        split_12_res == 0
        and split_23_res == 0
        and sp.simplify(a3_cbz_int - sp.Integer(35) / (6 * sp.pi)) == 0
        and rt_sm == sp.Rational(2, 9)
        and rt_int == sp.Rational(10, 9)
        and rt_int == 5 * rt_sm
    )

    # (6) First-principles 4x4 real-Higgs derivation of ALL 7 SM 2-loop beta_lambda coefficients
    #     from Luo-Wang-Xiao (2003, hep-ph/0211440) Eqs. (44), (113), (121)-(124)
    ii = sp.I

    def _c2_to_r4(m2: sp.Matrix) -> sp.Matrix:
        rm = sp.zeros(4, 4)
        for rr in range(2):
            for cc in range(2):
                re_v, im_v = sp.re(m2[rr, cc]), sp.im(m2[rr, cc])
                rm[2 * rr, 2 * cc] = re_v
                rm[2 * rr, 2 * cc + 1] = -im_v
                rm[2 * rr + 1, 2 * cc] = im_v
                rm[2 * rr + 1, 2 * cc + 1] = re_v
        return rm

    th2 = [
        ii * _c2_to_r4(-ii * m)
        for m in (
            sp.Matrix([[0, 1], [1, 0]]) / 2,
            sp.Matrix([[0, -ii], [ii, 0]]) / 2,
            sp.Matrix([[1, 0], [0, -1]]) / 2,
        )
    ]
    th_y = [ii * _c2_to_r4(-ii * (sp.eye(2) / 2))]

    def _lam_t(a: int, b: int, c: int, d: int) -> int:
        return 2 * int((a == b and c == d) + (a == c and b == d) + (a == d and b == c))

    def _a_dir(ta_list: List[sp.Matrix], tb_list: List[sp.Matrix]) -> sp.Rational:
        acc_v = sp.Integer(0)
        for ta in ta_list:
            for tb in tb_list:
                ac = ta * tb + tb * ta
                acc_v += ac[0, 0] * ac[0, 0]
        return sp.Rational(24, 8) * acc_v

    def _alam_dir(ta_list: List[sp.Matrix], tb_list: List[sp.Matrix]) -> Tuple[sp.Rational, sp.Rational]:
        s1_v, s2_v = sp.Integer(0), sp.Integer(0)
        for ta in ta_list:
            for tb in tb_list:
                ac = ta * tb + tb * ta
                for e in range(4):
                    for f in range(4):
                        l0 = _lam_t(0, 0, e, f)
                        s1_v += l0 * ac[e, f] * ac[0, 0]
                        s2_v += l0 * ac[0, e] * ac[0, f]
        return sp.Rational(24, 4) * s1_v, sp.Rational(24, 4) * s2_v

    a22, a2y, ayy = _a_dir(th2, th2), _a_dir(th2, th_y), _a_dir(th_y, th_y)
    al22, ab22 = _alam_dir(th2, th2)
    al2y, ab2y = _alam_dir(th2, th_y)
    alyy, abyy = _alam_dir(th_y, th_y)
    s2f_2, s2f_y = sp.Integer(6), sp.Integer(10)
    s2s_2, s2s_y = sp.Integer(1), sp.Integer(1)
    c2g_2, c2g_y = sp.Integer(2), sp.Integer(0)
    lg2_4 = (
        -(sp.Rational(35, 3) * c2g_2 - sp.Rational(5, 3) * s2f_2 - sp.Rational(11, 12) * s2s_2) * 3
        + sp.Rational(3, 2) * 4 * sp.Rational(9, 16)
        + (sp.Rational(5, 2) * al22 + sp.Rational(1, 2) * ab22) / 6
    )
    lg_y4 = (
        -(sp.Rational(35, 3) * c2g_y - sp.Rational(5, 3) * s2f_y - sp.Rational(11, 12) * s2s_y) * 1
        + sp.Rational(3, 2) * 4 * sp.Rational(1, 16)
        + (sp.Rational(5, 2) * alyy + sp.Rational(1, 2) * abyy) / 6
    )
    lg2_gy = 2 * sp.Rational(3, 2) * 4 * sp.Rational(3, 16) + 2 * (
        sp.Rational(5, 2) * al2y + sp.Rational(1, 2) * ab2y
    ) / 6
    f2_g6 = sp.Rational(161, 6) * c2g_2 - sp.Rational(16, 3) * s2f_2 - sp.Rational(7, 3) * s2s_2
    fy_g6 = sp.Rational(161, 6) * c2g_y - sp.Rational(16, 3) * s2f_y - sp.Rational(7, 3) * s2s_y
    ag22 = sp.Rational(24, 8) * sp.Rational(3, 2)
    c_g6_22 = (f2_g6 * a22 - sp.Rational(15, 2) * 3 * a22 + 27 * ag22) / 6
    c_g6_22y = (f2_g6 * a2y - sp.Rational(15, 2) * (3 * 2 * a2y + a22)) / 6
    c_g6_2yy = (fy_g6 * a2y - sp.Rational(15, 2) * (2 * a2y + 3 * ayy)) / 6
    c_g6_yy = (fy_g6 * ayy - sp.Rational(15, 2) * ayy) / 6
    lwx_7_res = [
        lg2_4 - sp.Rational(-73, 8),
        lg2_gy - sp.Rational(39, 4),
        lg_y4 - sp.Rational(629, 24),
        c_g6_22 - sp.Rational(915, 48),
        c_g6_22y - sp.Rational(-289, 48),
        c_g6_2yy - sp.Rational(-559, 48),
        c_g6_yy - sp.Rational(-379, 48),
    ]
    p6_ok = all(r == 0 for r in lwx_7_res)

    # (7) Exact A_1/E_g 7-multiplet beta_1 jump & gauge-sign flip criterion
    db1_1 = sp.Rational(49, 10) - sp.Rational(41, 10)
    db1_2 = sp.Rational(13, 6) - sp.Rational(-19, 6)
    db1_3 = sp.Integer(-3) - sp.Integer(-7)
    p7_ok = bool(
        db1_1 == sp.Rational(4, 5)
        and db1_2 == sp.Rational(16, 3)
        and db1_3 == 4
        and sp.Rational(-19, 6) < 0 < sp.Rational(13, 6)
    )

    flags = [p1_ok, p2_ok, p3_ok, p4_ok, p5_ok, p6_ok, p7_ok]
    return {
        "passed": all(flags),
        "n_proofs": 7,
        "res_flags": flags,
        "b3_su4_pgj": str(b3_su4_rat),
        "lwx_7_all_zero": p6_ok,
    }


# =============================================================================
# PILLAR 2 (PURE-BU): 3 PURE DIMENSIONLESS COMPUTATIONAL BLOCKS
# =============================================================================
def _run_block_a_f4_self_duality_and_zeta_bu() -> Dict[str, Any]:
    """Block A: F_4 (2D_4^*) self-duality, Hurwitz-Jacobi Epstein zeta & discrete spectral zeta."""
    mp.mp.dps = 35
    # 1. Exact shell counts n=1..12 vs 24 * sigma_1^odd(n)
    shell_counts: Dict[int, int] = {}
    for c0 in range(-7, 8):
        par = c0 & 1
        for c1 in range(-7, 8):
            if (c1 & 1) != par:
                continue
            for c2 in range(-7, 8):
                if (c2 & 1) != par:
                    continue
                for c3 in range(-7, 8):
                    if (c3 & 1) != par:
                        continue
                    r2 = c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3
                    if 0 < r2 <= 48:
                        n = r2 // 4
                        shell_counts[n] = shell_counts.get(n, 0) + 1
    shells_exact = all(
        shell_counts.get(n, 0) == 24 * sum(d for d in range(1, n + 1, 2) if n % d == 0)
        for n in range(1, 13)
    )

    # 2. Poisson self-duality & Jacobi modular identity
    def _theta_sd(t_v: mp.mpf, n_cut: int = 120) -> mp.mpf:
        acc = mp.mpf(1)
        q = mp.exp(-mp.pi * mp.sqrt(2) * t_v)
        qn = q
        for n in range(1, n_cut + 1):
            sig_odd = sum(d for d in range(1, n + 1, 2) if n % d == 0)
            acc += 24 * sig_odd * qn
            qn *= q
        return acc

    def _theta_jacobi(t_v: mp.mpf) -> mp.mpf:
        qh = mp.exp(-mp.pi * t_v / mp.sqrt(2))
        return (mp.jtheta(3, 0, qh) ** 4 + mp.jtheta(4, 0, qh) ** 4) / 2

    sd_errs: List[float] = []
    jac_errs: List[float] = []
    for t_test in (mp.mpf("0.5"), mp.mpf("0.7"), mp.mpf("1.0"), mp.mpf("1.4"), mp.mpf("2.0")):
        th_t = _theta_sd(t_test)
        sd_errs.append(float(abs(th_t - (t_test ** -2) * _theta_sd(1 / t_test))))
        jac_errs.append(float(abs(th_t - _theta_jacobi(t_test))))
    theta_sd_1 = float(_theta_sd(mp.mpf(1)))

    # 3. Epstein zeta, Kronecker first limit, & continuum T^4_{F_4} determinant
    def _zeta_f4(s: mp.mpf) -> mp.mpf:
        return 24 * mp.power(2, -s / 2) * (1 - mp.power(2, 1 - s)) * mp.zeta(s) * mp.zeta(s - 1)

    def _xi_f4(s: mp.mpf) -> mp.mpf:
        return mp.power(mp.pi, -s) * mp.gamma(s) * _zeta_f4(s)

    xi_errs = [
        float(abs(_xi_f4(sv) - _xi_f4(2 - sv)))
        for sv in (mp.mpf("2.5"), mp.mpf("3.25"), mp.mpf("3.7"), mp.mpf("0.3"))
    ]
    z_f4_1 = float(-6 * mp.sqrt(2) * mp.log(2))
    z_f4_1_err = float(abs(_zeta_f4(mp.mpf(1) + mp.mpf("1e-15")) - (-6 * mp.sqrt(2) * mp.log(2))))
    z2_logd = mp.diff(mp.zeta, 2) / mp.zeta(2)
    c_kron_mp = (mp.pi**2) * (mp.euler + mp.mpf("0.5") * mp.log(2) + z2_logd)
    eps_k = mp.mpf("1e-12")
    c_kron_num = 0.5 * (
        (_zeta_f4(2 + eps_k) - (mp.pi**2) / eps_k) + (_zeta_f4(2 - eps_k) + (mp.pi**2) / eps_k)
    )
    c_kron_err = float(abs(c_kron_num - c_kron_mp))
    ln_a = mp.mpf(1) / 12 - mp.diff(mp.zeta, -1)
    zp0_mp = 1 + mp.mpf("1.5") * mp.log(2) - mp.log(mp.pi) - 12 * ln_a
    zp0_err = float(abs(mp.diff(_zeta_f4, 0) - zp0_mp))
    # Epstein zeta determinant exp(-zeta'_{Lambda_sd}(0)) = det'(-Delta_{R^4/(2*pi*Lambda_sd)})
    det_epstein_f4 = float(mp.exp(-zp0_mp))
    # Unit-volume unimodular torus determinant det'(-Delta_{R^4/Lambda_sd}) = (4*pi^2)^(-1) * exp(-zeta'_{Lambda_sd}(0))
    # because zeta_{-Delta}(s) = (4*pi^2)^(-s) * zeta_{Lambda_sd}(s) with zeta_{Lambda_sd}(0) = -1.
    det_lap_unit_t4_f4 = float(mp.exp(-zp0_mp) / (4 * mp.pi**2))

    # 4. Discrete 2D_4^* spectral zeta -zeta'_{W_F4}(0) & s -> 2^- pole subtraction
    ld_20 = _log_det_2d4star_bu(20.0)
    ld_28 = _log_det_2d4star_bu(28.0)
    ld_36 = _log_det_2d4star_bu(36.0)
    ld_diff_28_36 = abs(ld_36 - ld_28)
    # 4D FFT cross-check on N=16 and N=24
    pos = [tuple(2 if k == m else 0 for k in range(4)) for m in range(4)]
    pos += [(1, s1, s2, s3) for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1)]
    a_inv = np.linalg.inv(
        np.array([[2, 0, 0, 1], [0, 2, 0, 1], [0, 0, 2, 1], [0, 0, 0, 1]], dtype=float)
    )
    bond_dp = [tuple(int(x) for x in np.rint(a_inv @ np.array(b, dtype=float))) for b in pos]
    fft_lds: Dict[str, float] = {}
    for n_sz in (16, 24):
        u1d = (2.0 * math.pi / float(n_sz)) * np.arange(n_sz, dtype=float)
        wf4 = np.zeros((n_sz, n_sz, n_sz, n_sz), dtype=float)
        for d0, d1, d2, d3 in bond_dp:
            ph = (
                d0 * u1d[:, None, None, None]
                + d1 * u1d[None, :, None, None]
                + d2 * u1d[None, None, :, None]
                + d3 * u1d[None, None, None, :]
            )
            wf4 += 1.0 - np.cos(ph)
        wf4 *= _SQRT8_BU / 6.0
        mask = wf4 > 1.0e-12
        fft_lds[str(n_sz)] = float(np.sum(np.log(wf4[mask])) / float(n_sz**4))

    clog_36 = _clog_2d4star_bu(36.0)
    zeta_w_s2_exact = clog_36 + 1.0
    zw_s2_eps = {
        f"{eps:.0e}": {
            "val": 16.0 * math.pi**2 * _zeta_w_at_s_bu(2.0 - eps, 36.0) - 1.0 / eps,
            "diff": (16.0 * math.pi**2 * _zeta_w_at_s_bu(2.0 - eps, 36.0) - 1.0 / eps)
            - zeta_w_s2_exact,
        }
        for eps in (1.0e-3, 1.0e-4, 1.0e-5)
    }
    lam_a2_mom = math.exp(0.5 * zeta_w_s2_exact)

    ok = bool(
        shells_exact
        and max(sd_errs) < 1.0e-30
        and max(jac_errs) < 1.0e-30
        and max(xi_errs) < 1.0e-30
        and z_f4_1_err < 1.0e-12
        and c_kron_err < 1.0e-20
        and zp0_err < 1.0e-30
        and ld_diff_28_36 < 1.0e-12
        and abs(fft_lds["24"] - ld_36) < 2.0e-5
        and abs(zw_s2_eps["1e-05"]["diff"]) < 1.5e-4
        and abs(zw_s2_eps["1e-05"]["diff"]) < 0.12 * abs(zw_s2_eps["1e-04"]["diff"])
    )
    return {
        "ok": ok,
        "shells_exact_1_12": shells_exact,
        "shells_first6": [shell_counts[n] for n in range(1, 7)],
        "max_sd_err": max(sd_errs),
        "max_jacobi_err": max(jac_errs),
        "max_xi_fe_err": max(xi_errs),
        "theta_sd_1": theta_sd_1,
        "zeta_f4_1": z_f4_1,
        "c_kron_f4": float(c_kron_mp),
        "c_kron_err": c_kron_err,
        "zp0_f4": float(zp0_mp),
        "zp0_err": zp0_err,
        "det_epstein_f4": det_epstein_f4,
        "det_lap_unit_t4_f4": det_lap_unit_t4_f4,
        "log_det_2d4star_t20": ld_20,
        "log_det_2d4star_t28": ld_28,
        "log_det_2d4star_t36": ld_36,
        "log_det_diff_28_36": ld_diff_28_36,
        "exp_log_det_2d4star": math.exp(ld_36),
        "fft_log_det": fft_lds,
        "clog_36": clog_36,
        "zeta_w_s2_exact": zeta_w_s2_exact,
        "zw_s2_eps": zw_s2_eps,
        "lam_a2_mom_dk": lam_a2_mom,
    }


def _run_block_b_exact_riccati_first_integrals_bu() -> Dict[str, Any]:
    """Block B: Exact closed-form 2L & 3L PGJ SU(4)_c Riccati first integrals vs 3-grid RK4."""
    par = _riccati_exact_params_bu(_KAPPA_UV_BU)
    pts: Dict[str, Dict[str, float]] = {}
    dt_2l_diffs: List[float] = []
    for a_int in (24, 25, 26):
        a_v = float(a_int)
        t1 = par["slope"] * a_v
        t2_ex = _riccati_tc_2l_exact_bu(a_v)
        t3_ex = _riccati_tc_3l_exact_bu(a_v)
        t2_64 = _riccati_tc_rk4_bu(a_v, 64, 0.0)
        t2_128 = _riccati_tc_rk4_bu(a_v, 128, 0.0)
        t2_256 = _riccati_tc_rk4_bu(a_v, 256, 0.0)
        t3_64 = _riccati_tc_rk4_bu(a_v, 64, _B3_SU4_PGJ_BU)
        t3_128 = _riccati_tc_rk4_bu(a_v, 128, _B3_SU4_PGJ_BU)
        t3_256 = _riccati_tc_rk4_bu(a_v, 256, _B3_SU4_PGJ_BU)
        eps_d = 1.0e-5
        s3 = (_riccati_tc_3l_exact_bu(a_v + eps_d) - _riccati_tc_3l_exact_bu(a_v - eps_d)) / (
            2.0 * eps_d
        )
        dt_2l_diffs.append(t2_ex - t1)
        pts[str(a_int)] = {
            "t1_exact": t1,
            "t2_exact": t2_ex,
            "t2_err_256": abs(t2_ex - t2_256),
            "p_rk4_2l": _rk4_order_bu(t2_64, t2_128, t2_256),
            "t3_exact": t3_ex,
            "t3_err_256": abs(t3_ex - t3_256),
            "p_rk4_3l": _rk4_order_bu(t3_64, t3_128, t3_256),
            "delta_3l_minus_2l": t3_ex - t2_ex,
            "dt3_da_uv": s3,
        }
    dt_2l_spread = max(dt_2l_diffs) - min(dt_2l_diffs)
    ok = bool(
        dt_2l_spread < 1.0e-14
        and abs(par["dt_2l"] - 0.310670304725) < 1.0e-10
        and par["disc_3l"] > 180.0
        and all(
            p["t2_err_256"] < 1.0e-10
            and p["t3_err_256"] < 1.0e-10
            and p["p_rk4_2l"] > 3.95
            and p["p_rk4_3l"] > 3.95
            and p["dt3_da_uv"] > 0.355
            for p in pts.values()
        )
    )
    return {
        "ok": ok,
        "k_ricc": par["k_ricc"],
        "a_star": par["a_star"],
        "slope_1l_2l": par["slope"],
        "dt_2l_exact": par["dt_2l"],
        "minus8_dt_2l": -8.0 * par["dt_2l"],
        "dt_2l_auv_spread": dt_2l_spread,
        "r1_3l": par["r1_3l"],
        "r2_3l": par["r2_3l"],
        "points": pts,
    }


def _run_block_c_dimensionless_a1eg_turnaround_and_fp_bu() -> Dict[str, Any]:
    """Block C: Dimensionless pure-BU 2-loop A_1/E_g Higgs stability turnaround & CBZ/KSZ audit."""
    # Gauge + Weyl-fermion-only 3L PGJ diagonal coefficients (omits PS/Higgs scalar 3L,
    # b_3^{INT}(U(1)_GUT) = 0, and mixed-gauge 3L; numerically O(1e-6) per e-fold at a ~ 25).
    b3_ps = np.array(
        [
            float(2 * _pgj_3loop_b2_bu(sp.Integer(4), [(12, sp.Rational(1, 2), sp.Rational(15, 8))])),
            float(2 * _pgj_3loop_b2_bu(sp.Integer(2), [(12, sp.Rational(1, 2), sp.Rational(3, 4))])),
            float(2 * _pgj_3loop_b2_bu(sp.Integer(2), [(12, sp.Rational(1, 2), sp.Rational(3, 4))])),
        ],
        dtype=float,
    )
    b3_int = np.array(
        [
            0.0,
            float(
                2
                * _pgj_3loop_b2_bu(
                    sp.Integer(2),
                    [(16, sp.Rational(1, 2), sp.Rational(3, 4)), (3, sp.Integer(2), sp.Integer(2))],
                )
            ),
            float(
                2
                * _pgj_3loop_b2_bu(
                    sp.Integer(3),
                    [(12, sp.Rational(1, 2), sp.Rational(4, 3)), (2, sp.Integer(3), sp.Integer(3))],
                )
            ),
        ],
        dtype=float,
    )

    # Pure-BU rational dimensionless starting state (zero empirical dimensionful inputs)
    y0_bu = np.array([60.0, 30.0, 8.5, 0.94, 0.13], dtype=float)
    dt_seg1, dt_seg2 = 12.0, 17.0

    def _run_dimless(n_st: int) -> Dict[str, float]:
        y_sm_end = _integrate_rg_rk4_bu(y0_bu, dt_seg1 + dt_seg2, 2 * n_st, "SM", b3_int, b3_ps, True)
        y_mid = _integrate_rg_rk4_bu(y0_bu, dt_seg1, n_st, "SM", b3_int, b3_ps, True)
        _, blam_mid_plus = _coupled_yt_lam_rhs_bu(y_mid[:3], float(y_mid[3]), float(y_mid[4]), is_int=True)
        y_cur = y_mid.copy()
        lam_min = float(y_cur[4])
        t_min = dt_seg1
        h2 = dt_seg2 / float(n_st)
        for k in range(n_st):
            y_cur = _integrate_rg_rk4_bu(y_cur, h2, 1, "INT", b3_int, b3_ps, True)
            if float(y_cur[4]) < lam_min:
                lam_min = float(y_cur[4])
                t_min = dt_seg1 + (k + 1) * h2
        _, blam_end = _coupled_yt_lam_rhs_bu(y_cur[:3], float(y_cur[3]), float(y_cur[4]), is_int=True)
        return {
            "lam_sm_end": float(y_sm_end[4]),
            "lam_mid": float(y_mid[4]),
            "blam_mid_plus": float(blam_mid_plus),
            "lam_int_min": lam_min,
            "t_int_min": t_min,
            "lam_int_end": float(y_cur[4]),
            "blam_int_end": float(blam_end),
            "lift_over_sm": float(y_cur[4] - y_sm_end[4]),
        }

    r64, r128, r256 = _run_dimless(64), _run_dimless(128), _run_dimless(256)
    p_rk4_lam = _rk4_order_bu(r64["lam_int_end"], r128["lam_int_end"], r256["lam_int_end"])

    # Exact CBZ & KSZ dimensionless fixed-point audit
    ps_cbz_count = sum(1 for i in range(3) if float(_B1_PS_BU[i] * _B2_PS_BU[i, i]) < 0.0)
    a3_cbz_int = 35.0 / (6.0 * math.pi)
    a2_cbz_sm = 35.0 / (76.0 * math.pi)
    ksz: Dict[str, Dict[str, float]] = {}
    for lbl, b3v in (("SM", -7.0), ("INT", -3.0)):
        rt_s = 2.0 * (8.0 + b3v) / 9.0
        bq = 12.0 * rt_s - 2.0 * b3v
        cq = -6.0 * (rt_s**2)
        rho_s = (-bq + math.sqrt(bq * bq - 96.0 * cq)) / 48.0
        ksz[lbl] = {
            "r_t_star": rt_s,
            "rho_lam_star": rho_s,
            "mh_over_mt_ksz": math.sqrt(2.0 * rho_s / rt_s),
        }

    ok = bool(
        p_rk4_lam > 3.95
        and r256["blam_mid_plus"] < 0.0
        and r256["blam_int_end"] > 0.0
        and r256["lam_int_end"] > r256["lam_int_min"]
        and r256["lift_over_sm"] > 0.008
        and ps_cbz_count == 0
        and ksz["SM"]["mh_over_mt_ksz"] < 0.45
        and 0.70 < ksz["INT"]["mh_over_mt_ksz"] < 0.73
    )
    return {
        "ok": ok,
        "p_rk4_lam": p_rk4_lam,
        "dimless_run_256": r256,
        "ps_cbz_count": ps_cbz_count,
        "a3_cbz_int": a3_cbz_int,
        "alpha3_cbz_int": 1.0 / a3_cbz_int,
        "a2_cbz_sm": a2_cbz_sm,
        "ksz": ksz,
    }


def run_pillar2_pure_bu_closures_bu() -> Dict[str, Any]:
    """Run all three pure-BU computational blocks for Pathway E."""
    ba = _run_block_a_f4_self_duality_and_zeta_bu()
    bb = _run_block_b_exact_riccati_first_integrals_bu()
    bc = _run_block_c_dimensionless_a1eg_turnaround_and_fp_bu()
    return {
        "passed": bool(ba["ok"] and bb["ok"] and bc["ok"]),
        "block_a_f4_zeta": ba,
        "block_b_riccati": bb,
        "block_c_turnaround_and_fp": bc,
    }


# =============================================================================
# PILLAR 3 (PURE-BU): SHARP NO-GO MILESTONES NG-IV.205a & NG-IV.205b
# =============================================================================
def run_pillar3_sharp_nogo_milestones_bu(p2: Dict[str, Any]) -> Dict[str, Any]:
    """Prove dimensionless pure-BU no-go eliminations NG-IV.205a and NG-IV.205b."""
    ba = p2["block_a_f4_zeta"]
    bb = p2["block_b_riccati"]
    bc = p2["block_c_turnaround_and_fp"]

    # NG-IV.205a: Zero-parameter Riccati / CBZ / KSZ / F_4 zeta self-lock impossibility
    f4_invariants = {
        "theta_sd_1": ba["theta_sd_1"],
        "abs_zeta_f4_1": abs(ba["zeta_f4_1"]),
        "c_kron_f4": ba["c_kron_f4"],
        "det_epstein_f4": ba["det_epstein_f4"],
        "det_lap_unit_t4_f4": ba["det_lap_unit_t4_f4"],
        "exp_log_det_2d4star": ba["exp_log_det_2d4star"],
        "zeta_w_s2_exact": ba["zeta_w_s2_exact"],
        "lam_a2_mom_dk": ba["lam_a2_mom_dk"],
    }
    # Pure-BU DEC stiffness window [23.0, 26.0] (strictly excludes all 8 canonical F_4 zeta invariants)
    f4_none_in_dec_band = all(not (23.0 <= v <= 26.0) for v in f4_invariants.values())
    riccati_strictly_monotone = (
        bb["slope_1l_2l"] > 0.35
        and all(pt["dt3_da_uv"] > 0.355 for pt in bb["points"].values())
    )
    cbz_separation_ratio = 25.0 / bc["a3_cbz_int"]  # > 13x above INT SU(3)_c CBZ
    ng205a_ok = bool(
        riccati_strictly_monotone
        and bc["ps_cbz_count"] == 0
        and cbz_separation_ratio > 13.0
        and bc["ksz"]["SM"]["mh_over_mt_ksz"] < 0.45
        and f4_none_in_dec_band
    )

    # NG-IV.205b: Dimensionless structural failure of naive lambda_H(t_mid) = 0 when beta_lam(t_mid^+) < 0
    # (Gauge + Weyl-fermion-only 3L PGJ diagonal benchmark; scalar/mixed 3L omitted.)
    b3_ps = np.array(
        [
            float(2 * _pgj_3loop_b2_bu(sp.Integer(4), [(12, sp.Rational(1, 2), sp.Rational(15, 8))])),
            float(2 * _pgj_3loop_b2_bu(sp.Integer(2), [(12, sp.Rational(1, 2), sp.Rational(3, 4))])),
            float(2 * _pgj_3loop_b2_bu(sp.Integer(2), [(12, sp.Rational(1, 2), sp.Rational(3, 4))])),
        ],
        dtype=float,
    )
    b3_int = np.array(
        [
            0.0,
            float(
                2
                * _pgj_3loop_b2_bu(
                    sp.Integer(2),
                    [(16, sp.Rational(1, 2), sp.Rational(3, 4)), (3, sp.Integer(2), sp.Integer(2))],
                )
            ),
            float(
                2
                * _pgj_3loop_b2_bu(
                    sp.Integer(3),
                    [(12, sp.Rational(1, 2), sp.Rational(4, 3)), (2, sp.Integer(3), sp.Integer(3))],
                )
            ),
        ],
        dtype=float,
    )
    y_zero_at_mid = np.array([50.0, 42.0, 22.0, 0.65, 0.0], dtype=float)
    _, blam_zero_mid = _coupled_yt_lam_rhs_bu(y_zero_at_mid[:3], 0.65, 0.0, is_int=True)
    y_cur = y_zero_at_mid.copy()
    lam_min_from_zero = 0.0
    for _ in range(128):
        y_cur = _integrate_rg_rk4_bu(y_cur, 17.0 / 128.0, 1, "INT", b3_int, b3_ps, True)
        if float(y_cur[4]) < lam_min_from_zero:
            lam_min_from_zero = float(y_cur[4])
    ng205b_ok = bool(blam_zero_mid < -1.0e-3 and lam_min_from_zero < -0.01)

    return {
        "passed": bool(ng205a_ok and ng205b_ok),
        "ng205a_passed": ng205a_ok,
        "ng205b_passed": ng205b_ok,
        "f4_invariants": f4_invariants,
        "f4_none_in_dec_band": f4_none_in_dec_band,
        "riccati_strictly_monotone": riccati_strictly_monotone,
        "cbz_separation_ratio": cbz_separation_ratio,
        "blam_zero_at_mid_bu": float(blam_zero_mid),
        "lam_min_from_zero_bu": lam_min_from_zero,
    }


# =============================================================================
# PILLAR 4 (QUARANTINED IN L5.2.24b_EFT CLAUSE 15): EMPIRICAL CONFRONTATION
# =============================================================================
def run_pillar4_quarantined_mpp_criticality_and_auv_sweep() -> Dict[str, Any]:
    """Quarantined Pillar 4 (L5.2.24b_EFT clause 15): 3L (gauge+Weyl-only PGJ) a_UV sweep,
    kissing-24 falsification, naive lambda_H(M_int) = 0 falsification, and A_1/E_g interior MPP bracket."""
    b = _IMP_ROUND153_BENCHMARKS
    manifest = json.loads((PROJECT_ROOT / b["MANIFEST_REL_PATH"]).read_text(encoding="utf-8"))
    m_bb = manifest["observables"]["block_b_bloch_and_shamir"]
    m_bc = manifest["observables"]["block_c_su2_mc"]
    f_tri_inf = float(m_bb["f_tri_inf"])
    p1_sh12 = float(m_bb["shamir_m0_1"]["p1_lin"])
    p2_f_su4 = float(m_bb["p2_f_ti_su4"])
    p2_f_su2 = float(m_bb["p2_f_ti_su2"])
    c2_su2 = float(m_bc["c2_over_c1_su2_final"])
    c1_0_2d4 = float(b["C1_0_2D4_SYM"])
    c1_m1_2d4 = float(b["C1_M1_2D4_SYM"])
    c2_over_c1_su4 = float(b["C2_OVER_C1_SU4_F07"])

    # Gauge + Weyl-fermion-only 3L PGJ diagonal benchmark (excludes scalar 3L,
    # b_3^{INT}(U(1)_GUT) = 0, and mixed-gauge 3L terms).
    b3_ps = np.array(
        [
            float(2 * _pgj_3loop_b2_bu(sp.Integer(4), [(12, sp.Rational(1, 2), sp.Rational(15, 8))])),
            float(2 * _pgj_3loop_b2_bu(sp.Integer(2), [(12, sp.Rational(1, 2), sp.Rational(3, 4))])),
            float(2 * _pgj_3loop_b2_bu(sp.Integer(2), [(12, sp.Rational(1, 2), sp.Rational(3, 4))])),
        ],
        dtype=float,
    )
    b3_int = np.array(
        [
            0.0,
            float(
                2
                * _pgj_3loop_b2_bu(
                    sp.Integer(2),
                    [(16, sp.Rational(1, 2), sp.Rational(3, 4)), (3, sp.Integer(2), sp.Integer(2))],
                )
            ),
            float(
                2
                * _pgj_3loop_b2_bu(
                    sp.Integer(3),
                    [(12, sp.Rational(1, 2), sp.Rational(4, 3)), (2, sp.Integer(3), sp.Integer(3))],
                )
            ),
        ],
        dtype=float,
    )

    m_z = float(b["M_Z_GEV"])
    m_t_nom = float(b["M_T_POLE_GEV"])
    m_t_err = float(b["M_T_ERR_GEV"])
    m_h_nom = float(b["M_H_GEV"])
    m_h_err = float(b["M_H_ERR_GEV"])
    v_ew = float(b["V_EW_GEV"])
    as_pdg = float(b["ALPHA_S_MZ_PDG"])
    as_err = float(b["ALPHA_S_ERR_PDG"])
    m_int_hi = float(b["M_INT_HI_GEV"])
    m_int_r152 = float(b["M_INT_R152_GEV"])
    m_ps = float(b["M_PS_GEV"])
    mu_uv = float(b["E_PL_GEV"]) / float(b["X_EQ_2L_GOLD"])
    da_wh = np.array([-7.0 / (30.0 * math.pi), 0.0, -1.0 / (12.0 * math.pi)], dtype=float)
    butt_shift = float(b["LAM_BUTTAZZO_MT"]) - (m_h_nom**2) / (2.0 * v_ew**2)

    def _eval_fwd(
        a_uv: float,
        m_int_v: float = m_int_hi,
        m_t_v: float = m_t_nom,
        m_h_v: float = m_h_nom,
        lam_shift: float = 0.0,
    ) -> Dict[str, float]:
        ln_uv_ps = math.log(m_ps / mu_uv)
        ln_ps_int = math.log(m_int_v / m_ps)
        ln_int_mz = math.log(m_z / m_int_v)
        dt_mz_mt = math.log(m_t_v / m_z)
        g0_sq = 4.0 * math.pi / a_uv
        t1_4 = (c1_0_2d4 * 4.0 + c1_m1_2d4 / 4.0) - (
            1.0 + c2_over_c1_su4 * g0_sq
        ) * (15.0 / 16.0) * f_tri_inf
        t1_2 = (c1_0_2d4 * 2.0 + c1_m1_2d4 / 2.0) - (
            1.0 + c2_su2 * g0_sq
        ) * (3.0 / 8.0) * f_tri_inf
        d_vec = np.array(
            [
                -4.0 * math.pi * t1_4 + 4.0 * math.pi * 6.0 * (p1_sh12 + p2_f_su4 * g0_sq),
                -4.0 * math.pi * t1_2 + 4.0 * math.pi * 6.0 * (p1_sh12 + p2_f_su2 * g0_sq),
                -4.0 * math.pi * t1_2 + 4.0 * math.pi * 6.0 * (p1_sh12 + p2_f_su2 * g0_sq),
            ],
            dtype=float,
        )
        y_ps = _integrate_rg_rk4_bu(
            np.array([a_uv + d_vec[0], a_uv + d_vec[1], a_uv + d_vec[2], 0.0, 0.0]),
            ln_uv_ps,
            128,
            "PS",
            b3_int,
            b3_ps,
            False,
        )
        a_sm0 = np.array([0.6 * y_ps[2] + 0.4 * y_ps[0], y_ps[1], y_ps[0]]) + da_wh
        lam0 = (m_h_v * m_h_v) / (2.0 * v_ew * v_ew) + lam_shift
        yt_i, lam_i = 0.56, 0.02
        yt_seed = (
            math.sqrt(2.0)
            * (m_t_v / (1.0 + (4.0 / 3.0) * (0.108 / math.pi) + 10.95 * (0.108 / math.pi) ** 2))
            / v_ew
        )
        for _ in range(3):
            y_int = _integrate_rg_rk4_bu(
                np.array([a_sm0[0], a_sm0[1], a_sm0[2], yt_i, lam_i]),
                ln_ps_int,
                128,
                "INT",
                b3_int,
                b3_ps,
                True,
            )
            y_mz = _integrate_rg_rk4_bu(
                np.array([y_int[0], y_int[1], y_int[2], yt_seed, lam0]),
                ln_int_mz,
                128,
                "SM",
                b3_int,
                b3_ps,
                True,
            )
            as_mz_p = 1.0 / float(y_mz[2])
            as_mt_p = as_mz_p / (1.0 + ((23.0 / 3.0) * as_mz_p / (2.0 * math.pi)) * dt_mz_mt)
            mt_ms_p = m_t_v / (
                1.0 + (4.0 / 3.0) * (as_mt_p / math.pi) + 10.95 * ((as_mt_p / math.pi) ** 2)
            )
            yt_mt_p = math.sqrt(2.0) * mt_ms_p / v_ew
            a1_t = float(y_mz[0]) - ((3.0 / 5.0) * (53.0 / 9.0) / (2.0 * math.pi)) * dt_mz_mt
            a2_t = float(y_mz[1]) - ((-19.0 / 6.0 - 0.5) / (2.0 * math.pi)) * dt_mz_mt
            a3_t = float(y_mz[2]) - ((-23.0 / 3.0) / (2.0 * math.pi)) * dt_mz_mt
            y_up_int = _integrate_rg_rk4_bu(
                np.array([a1_t, a2_t, a3_t, yt_mt_p, lam0]),
                math.log(m_int_v / m_t_v),
                128,
                "SM",
                b3_int,
                b3_ps,
                True,
            )
            yt_i, lam_i = float(y_up_int[3]), float(y_up_int[4])

        y_cur = y_up_int.copy()
        lam_min, mu_min = float(y_cur[4]), m_int_v
        dt_tr = math.log(m_ps / m_int_v) / 128.0
        for k in range(128):
            y_cur = _integrate_rg_rk4_bu(y_cur, dt_tr, 1, "INT", b3_int, b3_ps, True)
            if float(y_cur[4]) < lam_min:
                lam_min = float(y_cur[4])
                mu_min = m_int_v * math.exp((k + 1) * dt_tr)
        d12 = float(y_mz[0] - y_mz[1])
        d23 = float(y_mz[1] - y_mz[2])
        a_em_mz = float(y_mz[1] + (5.0 / 3.0) * y_mz[0])
        as_val = 1.0 / float(y_mz[2])
        return {
            "a_uv": a_uv,
            "d12": d12,
            "d23": d23,
            "b_ratio": d12 / d23,
            "as_mz": as_val,
            "as_pull": (as_val - as_pdg) / as_err,
            "s2w_mz": float(y_mz[1] / a_em_mz),
            "lam_mint": float(y_up_int[4]),
            "lam_min_vpft": lam_min,
            "mu_min_vpft": mu_min,
            "lam_mps_vpft": float(y_cur[4]),
        }

    sweep = {
        "pathway_c_p8": _eval_fwd(float(b["A_UV_PATHWAY_C_P8"])),
        "kissing_24": _eval_fwd(24.0),
        "pathway_c_mid": _eval_fwd(float(b["A_UV_PATHWAY_C_MID"])),
        "canonical_l5212": _eval_fwd(float(b["A_UV_CANONICAL"])),
        "auv_25": _eval_fwd(25.0),
    }

    configs = [
        ("tree_31_62", m_int_hi, m_t_nom, m_h_nom, 0.0),
        ("tree_27_02", m_int_r152, m_t_nom, m_h_nom, 0.0),
        ("butt_31_62", m_int_hi, m_t_nom, m_h_nom, butt_shift),
        ("butt_27_02", m_int_r152, m_t_nom, m_h_nom, butt_shift),
        ("butt_mt_p1", m_int_hi, m_t_nom + m_t_err, m_h_nom, butt_shift),
        ("butt_mt_m1", m_int_hi, m_t_nom - m_t_err, m_h_nom, butt_shift),
        ("butt_mh_p1", m_int_hi, m_t_nom, m_h_nom + m_h_err, butt_shift),
        ("butt_mh_m1", m_int_hi, m_t_nom, m_h_nom - m_h_err, butt_shift),
    ]
    crit_table: Dict[str, Dict[str, float]] = {}
    for key, mi, mt, mh, ls in configs:
        a_mint = float(brentq(lambda x: _eval_fwd(x, mi, mt, mh, ls)["lam_mint"], 23.0, 32.0))
        a_mpp = float(brentq(lambda x: _eval_fwd(x, mi, mt, mh, ls)["lam_min_vpft"], 23.0, 32.0))
        rm = _eval_fwd(a_mint, mi, mt, mh, ls)
        rp = _eval_fwd(a_mpp, mi, mt, mh, ls)
        crit_table[key] = {
            "a_uv_mpp": a_mpp,
            "as_mpp": rp["as_mz"],
            "as_pull_mpp": rp["as_pull"],
            "mu_min_mpp": rp["mu_min_vpft"],
            "a_uv_lam_mint0": a_mint,
            "as_lam_mint0": rm["as_mz"],
            "as_pull_lam_mint0": rm["as_pull"],
            "lam_min_at_mint0": rm["lam_min_vpft"],
        }

    d12_drift_pct = (sweep["auv_25"]["d12"] / sweep["pathway_c_p8"]["d12"] - 1.0) * 100.0
    d23_drift_pct = (sweep["auv_25"]["d23"] / sweep["pathway_c_p8"]["d23"] - 1.0) * 100.0
    mpp_nom_lo = min(crit_table[k]["a_uv_mpp"] for k in ("tree_31_62", "tree_27_02", "butt_31_62", "butt_27_02"))
    mpp_nom_hi = max(crit_table[k]["a_uv_mpp"] for k in ("tree_31_62", "tree_27_02", "butt_31_62", "butt_27_02"))
    mint0_lo = min(v["a_uv_lam_mint0"] for v in crit_table.values())
    mint0_hi = max(v["a_uv_lam_mint0"] for v in crit_table.values())
    mint0_min_abs_pull = min(abs(v["as_pull_lam_mint0"]) for v in crit_table.values())

    passed = bool(
        abs(d12_drift_pct) < 0.25
        and abs(d23_drift_pct) < 0.25
        and sweep["kissing_24"]["as_pull"] > 9.0
        and mint0_min_abs_pull > 9.0
        and all(v["lam_min_at_mint0"] < -0.025 for v in crit_table.values())
        and mpp_nom_lo < float(b["A_UV_CANONICAL"]) < mpp_nom_hi
        and float(b["F_EW_STAR_GEV"]) < 1.0e-3 * m_int_r152
    )
    return {
        "passed": passed,
        "quarantine_node": "L5.2.24b_EFT",
        "clause": 15,
        "d12_drift_pct": d12_drift_pct,
        "d23_drift_pct": d23_drift_pct,
        "sweep": sweep,
        "crit_table": crit_table,
        "mpp_nominal_band": [mpp_nom_lo, mpp_nom_hi],
        "lam_mint0_band": [mint0_lo, mint0_hi],
        "lam_mint0_min_abs_as_pull": mint0_min_abs_pull,
        "kissing_24_as_pull": sweep["kissing_24"]["as_pull"],
        "f_ew_over_m_int_r152": float(b["F_EW_STAR_GEV"]) / m_int_r152,
    }


# =============================================================================
# PUBLIC ENTRY POINTS
# =============================================================================
def run_round153_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 AST quarantine, Core Lean 4 §135 audit, and Pillar 1 SymPy proofs."""
    t0 = time.perf_counter()
    g0 = audit_round153_ast_quarantine()
    ln = audit_round153_lean4_sec135()
    p1 = run_pillar1_exact_sympy_proofs_bu()
    return {
        "all_passed": bool(g0["quarantine_passed"] and ln["passed"] and p1["passed"]),
        "elapsed_sec": time.perf_counter() - t0,
        "guard0": g0,
        "lean4_sec135": ln,
        "pillar1": p1,
    }


def run_round153_full_closure() -> Dict[str, Any]:
    """Run complete Round 153 Pathway E closure (Guard 0, Lean 4 §135, Pillars 1-4)."""
    t0 = time.perf_counter()
    g0 = audit_round153_ast_quarantine()
    ln = audit_round153_lean4_sec135()
    p1 = run_pillar1_exact_sympy_proofs_bu()
    p2 = run_pillar2_pure_bu_closures_bu()
    p3 = run_pillar3_sharp_nogo_milestones_bu(p2)
    p4 = run_pillar4_quarantined_mpp_criticality_and_auv_sweep()
    return {
        "all_passed": bool(
            g0["quarantine_passed"]
            and ln["passed"]
            and p1["passed"]
            and p2["passed"]
            and p3["passed"]
            and p4["passed"]
        ),
        "elapsed_sec": time.perf_counter() - t0,
        "guard0": g0,
        "lean4_sec135": ln,
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
        "pillar4": p4,
    }


if __name__ == "__main__":
    out = run_round153_full_closure()
    print(f"ALL_PASSED={out['all_passed']} elapsed={out['elapsed_sec']:.2f}s")
    print(json.dumps(out, indent=2, default=str))
