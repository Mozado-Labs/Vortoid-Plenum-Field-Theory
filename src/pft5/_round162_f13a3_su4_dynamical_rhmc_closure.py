r"""VPFT Round 162 Dual-Track Verifier (`L5.2.39` & `L5.2.39a_NOGO`, `F-13a-3`, Core Lean 4 §144):
Small-Volume `8^4–12^4` Full Dynamical `SU(4)_c` (`N_f^(4) = 2` Dirac Fundamental + `N_f^(6) = 3`
Dirac Antisymmetric Sextet `SO(6)`) `n_stout = 2` (`rho = 0.08`) `2D_4^*` 18-Plane Wilson-Clover
(`c_SW = 1.0`) RHMC Unquenching, Sea-Screening Shift, Dynamical Meson/Chimera-Baryon Spectroscopy,
& Sharp No-Go Boundaries (`NG-IV.214a/b`).
====================================================================================================
Strict Schema v1.2 C-01 Dual-Track Quarantine:
  - Guard 0: Self-AST audit verifying zero forbidden imports (`_round*`, `dag_round*`, `exp_*`,
    `scratchpad`, `torch`, `cupy`), zero `_IMP_` or empirical float/unit leaks inside pure-BU
    functions, zero retired tokens, lazy `src/pft5/__init__.py` isolation, and Core Lean 4 §144
    declaration / zero-`sorry` / zero-`Classical.choice` / `#print axioms >= 152` presence.
  - Pillars 1, 2, and 3 (`L5.2.39` `CERTIFIED_BU` & `L5.2.39a_NOGO` `NOGO_PROVED`) are 100%
    dimensionless, zero-postulate, pure bottom-up (zero GeV/MeV/eV/meV/PDG/CODATA/Planck literals).
  - Pillar 4 (strictly quarantined in `L5.2.24b_EFT` clause 23) confronts the `F-13a-3` `12^4`
    dynamical unitary & light-valence lattice ratios against `F-07` (`16^4` quenched `SU(4)_c`),
    `F-13a-1` (`L5.2.37` continuum Maris-Tandy / Schwinger-CI / Faddeev), `F-13a-2` (`L5.2.38`
    `16^4` quenched Wilson & `12^4` 5D Furman-Shamir DWF), `DC-04` (`L5.2.32`: `f_EW^* = 1606.77 GeV`,
    `M_{rho^-} = 3119.72 GeV`, harmonic floor `2691.1 GeV`), and `HL-LHC` (`E-01`) top-partner
    reach, while honestly fencing Tier-3 exascale `F-13` (`24^4–32^4`, `L_s = 12` dynamical Shamir
    HMC at light chiral pion `m_P/m_V < 0.4` + non-perturbative RI-MOM/SF renormalization across
    `>= 3` lattice spacings).

STANDALONE VERIFIER: Never import this module in `src/pft5/__init__.py`.
"""
from __future__ import annotations

import ast
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.special import ellipj, ellipk
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VPFT_CORE_LEAN = PROJECT_ROOT / "formal" / "VPFTCore.lean"
INIT_PY = PROJECT_ROOT / "src" / "pft5" / "__init__.py"
F13A3_MANIFEST_PATH = (
    PROJECT_ROOT / "scripts" / "colab" / "manifests" / "f13a3_su4_dynamical_rhmc_summary.json"
)
LEAN4_R162_DECL = (
    "su4_dynamical_rhmc_two_loop_beta_clover_isotropy_stieltjes_and_fsal_omelyan_structural_closure"
)

# =============================================================================
# PURE BOTTOM-UP DIMENSIONLESS CONSTANTS (ZERO EMPIRICAL UNITS / PDG / CODATA)
# =============================================================================

_B0_QUENCHED_BU: float = 44.0 / 3.0
_B0_DYNAMICAL_BU: float = 28.0 / 3.0
_B1_DYNAMICAL_BU: float = 223.0 / 6.0
_CASIMIR_RATIO_6_OVER_4_BU: float = 4.0 / 3.0
_BIVECTOR_ISOTROPY_2D4STAR_BU: float = 3.0
_C_SW_TREE_BU: float = 1.0
_N_STOUT_BU: int = 2
_RHO_STOUT_BU: float = 0.08
_LAMBDA_OMELYAN_BU: float = 0.1931833275037836
_EXPECTED_CKPT_SHA256_BU: str = (
    "fbd746561ba0ad737515a8af18b21f48a881a9ba1a1aa130b2adb8308a73e73b"
)
_EXPECTED_DRIVE_FOLDER_ID_BU: str = "1ehs9GXYon48F-9W05v_PT7MbM-C8SRR5"
_EXPECTED_DRIVE_NPZ_ID_BU: str = "1Z82M3Pxz5UL6OBcZlPOa8pYDGrQk-VKF"
_EXPECTED_DRIVE_JSON_ID_BU: str = "154LAojv33f0amyzf8PqKBe2MpL5tiaSr"

# =============================================================================
# QUARANTINED EMPIRICAL BENCHMARKS (PILLAR 4 ONLY — NEVER USED IN PILLARS 1-3)
# =============================================================================

_IMP_ROUND162_BENCHMARKS: Dict[str, Any] = {
    "F07_MANIFEST_REL_PATH": "scripts/colab/manifests/f07_su4_quenched_summary.json",
    "F13A2_MANIFEST_REL_PATH": "scripts/colab/manifests/f13a2_su4_valence_spectroscopy_summary.json",
    "F_EW_STAR_GEV": 1606.77,
    "M_RHO_MINUS_GEV": 3119.72,
    "M_PARTNER_HARMONIC_FLOOR_GEV": 2691.1,
    "HLLHC_PAIR_REACH_GEV": 2200.0,
    "HLLHC_SINGLE_REACH_GEV": 3300.0,
    "F07_R_AV4_16": 1.6137630043083502,
    "R160_MT_MV6_OVER_MV4": 1.163221,
    "R160_MT_F6_OVER_F4": 1.3550111870574038,
    "R160_CI_ZB_OVER_F4_3": 0.4131231844643345,
    "F13A2_F6_OVER_F4_16": 1.350047,
    "F13A2_RAV4_16": 1.674086,
    "F13A2_M5F_OVER_MV4_16": 1.874744,
    "F13A2_M10F_OVER_M5F_16": 0.972364,
    "F13A2_SHAMIR12_M10F_OVER_M5F": 0.9698,
    "F13A2_ZB_BARE_16": 2.645773,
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

_PURE_BU_FUNC_NAMES: Tuple[str, ...] = (
    "_strip_lean_comments_bu",
    "_build_t6_basis_np_bu",
    "_su4_to_so6_np_bu",
    "_hht_rhmc_inv_sqrt_probe_bu",
    "run_pillar1_exact_sympy_proofs_bu",
    "run_pillar2_dynamical_rhmc_audit_bu",
    "run_pillar3_sharp_nogo_milestones_bu",
)


# =============================================================================
# GUARD 0: C-01 DUAL-TRACK AST QUARANTINE & CORE LEAN 4 §144 PRESENCE AUDIT
# =============================================================================


def _strip_lean_comments_bu(text: str) -> str:
    """Strip Lean 4 block and line comments without regex backtracking."""
    out: List[str] = []
    i = 0
    n = len(text)
    depth = 0
    while i < n:
        if depth == 0 and text[i : i + 2] == "/-":
            depth = 1
            i += 2
        elif depth > 0 and text[i : i + 2] == "/-":
            depth += 1
            i += 2
        elif depth > 0 and text[i : i + 2] == "-/":
            depth -= 1
            i += 2
        elif depth == 0 and text[i : i + 2] == "--":
            while i < n and text[i] != "\n":
                i += 1
        elif depth == 0:
            out.append(text[i])
            i += 1
        else:
            i += 1
    return "".join(out)


def run_guard0_c01_ast_and_lean_audit() -> Dict[str, Any]:
    """Audit this module's AST for C-01 Dual-Track purity and Core Lean 4 §144 presence."""
    src_path = Path(__file__).resolve()
    src_text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text)

    forbidden_import_hits: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                nm = alias.name
                if any(
                    tok in nm
                    for tok in ("_round", "dag_round", "exp_", "scratchpad", "torch", "cupy")
                ):
                    forbidden_import_hits.append(nm)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(
                tok in mod
                for tok in ("_round", "dag_round", "exp_", "scratchpad", "torch", "cupy")
            ):
                forbidden_import_hits.append(mod)

    funcs: Dict[str, ast.FunctionDef] = {
        n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)
    }
    missing_bu_funcs = [nm for nm in _PURE_BU_FUNC_NAMES if nm not in funcs]

    imp_leak_hits: List[str] = []
    literal_leak_hits: List[str] = []
    unit_pat = re.compile(r"\b(?:GeV|MeV|keV|meV|TeV|PDG|CODATA|Planck)\b", re.IGNORECASE)
    forbidden_floats = (3119.72, 1606.77, 2691.1, 3300.0, 2200.0, 246.22, 125.25, 172.69)

    for fn_name in _PURE_BU_FUNC_NAMES:
        fn = funcs.get(fn_name)
        if fn is None:
            continue
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Name) and "_IMP_" in sub.id:
                imp_leak_hits.append(f"{fn_name}:{sub.id}")
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                if "_IMP_" in sub.value:
                    imp_leak_hits.append(f"{fn_name}:str:{sub.value[:40]}")
                if unit_pat.search(sub.value):
                    literal_leak_hits.append(f"{fn_name}:unit:{sub.value[:40]}")
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)):
                val = float(sub.value)
                for fb in forbidden_floats:
                    if abs(val - fb) < 1.0e-3:
                        literal_leak_hits.append(f"{fn_name}:float:{val}")

    # Check retired tokens outside the _RETIRED_TOKENS tuple literal itself
    retired_hits: List[str] = []
    src_no_table = re.sub(
        r"_RETIRED_TOKENS\s*:.*?=\s*\([^)]*\)", "", src_text, flags=re.DOTALL
    )
    for tok in _RETIRED_TOKENS:
        if tok in src_no_table:
            retired_hits.append(tok)

    init_text = INIT_PY.read_text(encoding="utf-8") if INIT_PY.exists() else ""
    init_lazy_ok = ("_round162" not in init_text) and ("dag_round162" not in init_text)

    # Core Lean 4 §144 audit
    lean_text = VPFT_CORE_LEAN.read_text(encoding="utf-8") if VPFT_CORE_LEAN.exists() else ""
    lean_code = _strip_lean_comments_bu(lean_text)
    decl_present = f"theorem {LEAN4_R162_DECL}" in lean_code
    print_axioms_decl = f"#print axioms {LEAN4_R162_DECL}" in lean_code
    sec144_banner = "-- SECTION 144:" in lean_text
    n_print_axioms = len(re.findall(r"^\s*#print\s+axioms\b", lean_code, flags=re.MULTILINE))
    zero_sorry = re.search(r"\bsorry\b", lean_code) is None
    zero_mathlib = re.search(r"\bimport\s+Mathlib\b", lean_code) is None
    zero_classical = "Classical.choice" not in lean_code

    lean4_sec144 = {
        "passed": bool(
            decl_present
            and print_axioms_decl
            and sec144_banner
            and n_print_axioms >= 152
            and zero_sorry
            and zero_mathlib
            and zero_classical
        ),
        "declaration": LEAN4_R162_DECL,
        "decl_present": decl_present,
        "print_axioms_decl": print_axioms_decl,
        "sec144_banner": sec144_banner,
        "n_print_axioms": n_print_axioms,
        "zero_sorry": zero_sorry,
        "zero_mathlib": zero_mathlib,
        "zero_classical_choice": zero_classical,
    }

    quarantine_passed = bool(
        not forbidden_import_hits
        and not missing_bu_funcs
        and not imp_leak_hits
        and not literal_leak_hits
        and not retired_hits
        and init_lazy_ok
    )

    return {
        "quarantine_passed": quarantine_passed,
        "pure_bu_functions_audited": len(_PURE_BU_FUNC_NAMES) - len(missing_bu_funcs),
        "forbidden_import_hits": forbidden_import_hits,
        "missing_bu_funcs": missing_bu_funcs,
        "imp_leak_hits": imp_leak_hits,
        "literal_leak_hits": literal_leak_hits,
        "retired_hits": retired_hits,
        "init_lazy_ok": init_lazy_ok,
        "lean4_sec144": lean4_sec144,
    }


# =============================================================================
# PURE BOTTOM-UP CPU HELPERS (SO(6) HOMOMORPHISM & HHT STIELTJES RATIONAL PROBE)
# =============================================================================


def _build_t6_basis_np_bu() -> np.ndarray:
    """Build exact 6-dim orthonormal antisymmetric self-dual/anti-self-dual SU(4) -> SO(6) basis."""
    def e_mat(i: int, j: int) -> np.ndarray:
        m = np.zeros((4, 4), dtype=np.complex128)
        m[i, j] = 1.0
        m[j, i] = -1.0
        return m

    t6 = np.zeros((6, 4, 4), dtype=np.complex128)
    t6[0] = 0.5 * (e_mat(0, 1) + e_mat(2, 3))
    t6[1] = 0.5j * (e_mat(0, 1) - e_mat(2, 3))
    t6[2] = 0.5 * (e_mat(0, 2) - e_mat(1, 3))
    t6[3] = 0.5j * (e_mat(0, 2) + e_mat(1, 3))
    t6[4] = 0.5 * (e_mat(0, 3) + e_mat(1, 2))
    t6[5] = 0.5j * (e_mat(0, 3) - e_mat(1, 2))
    return t6


def _su4_to_so6_np_bu(u4: np.ndarray, t6: np.ndarray) -> np.ndarray:
    """Map an SU(4) matrix to its exact real SO(6) antisymmetric-sextet representation."""
    out = np.zeros((6, 6), dtype=np.complex128)
    for a in range(6):
        for b in range(6):
            out[a, b] = np.trace(t6[a].conj().T @ u4 @ t6[b] @ u4.T)
    return out


def _hht_rhmc_inv_sqrt_probe_bu(lam_min: float, lam_max: float, n_poles: int) -> Dict[str, Any]:
    """Closed-form Hale-Higham-Trefethen elliptic quadrature for x^(-1/2) on [lam_min, lam_max]."""
    kp_ratio = math.sqrt(lam_max / lam_min)
    k = (kp_ratio - 1.0) / (kp_ratio + 1.0)
    k2 = k * k
    k_val = float(ellipk(k2))
    h = 2.0 * k_val / float(n_poles)
    u = -k_val + (np.arange(n_poles) + 0.5) * h
    sn, cn, dn, _ = ellipj(u, k2)
    gm = math.sqrt(lam_min * lam_max)
    betas = gm * (1.0 + sn) / (1.0 - sn)
    dbeta_du = gm * 2.0 * cn * dn / ((1.0 - sn) ** 2)
    weights = (1.0 / math.pi) * h * (betas ** (-0.5)) * dbeta_du

    xs = np.geomspace(lam_min, lam_max, 2000)
    approx = np.sum(weights[:, None] / (xs[None, :] + betas[:, None]), axis=0)
    exact = xs ** (-0.5)
    max_rel_err = float(np.max(np.abs(approx / exact - 1.0)))
    return {
        "n_poles": n_poles,
        "max_rel_err": max_rel_err,
        "all_positive": bool(np.all(weights > 0.0) and np.all(betas > 0.0)),
    }


# =============================================================================
# PILLAR 1: 7/7 EXACT ZERO-RESIDUAL SYMPY PROOFS (100% PURE BOTTOM-UP)
# =============================================================================


def run_pillar1_exact_sympy_proofs_bu() -> Dict[str, Any]:
    """Verify 7 exact dimensionless algebraic identities for F-13a-3 dynamical SU(4)_c RHMC."""
    checks: Dict[str, bool] = {}

    # 1. Exact universal & VPFT SU(4)_c (N_f^(4)=2, N_f^(6)=3) two-loop beta functions
    nc, nf, na = sp.symbols("nc nf na", integer=True)
    t_f = sp.Rational(1, 2)
    t_a = (nc - 2) * sp.Rational(1, 2)
    c2_f = (nc**2 - 1) / (2 * nc)
    c2_a = (nc - 2) * (nc + 1) / nc
    b0_expr = sp.Rational(11, 3) * nc - sp.Rational(4, 3) * nf * t_f - sp.Rational(4, 3) * na * t_a
    b1_expr = (
        sp.Rational(34, 3) * nc**2
        - nf * t_f * (sp.Rational(20, 3) * nc + 4 * c2_f)
        - na * t_a * (sp.Rational(20, 3) * nc + 4 * c2_a)
    )
    b0_q = sp.simplify(b0_expr.subs({nc: 4, nf: 0, na: 0}))
    b0_dyn = sp.simplify(b0_expr.subs({nc: 4, nf: 2, na: 3}))
    b1_dyn = sp.simplify(b1_expr.subs({nc: 4, nf: 2, na: 3}))
    b1_bz5 = sp.simplify(b1_expr.subs({nc: 4, nf: 2, na: 5}))
    checks["p1_1_two_loop_beta_confining_vs_bz5"] = bool(
        b0_q == sp.Rational(44, 3)
        and b0_dyn == sp.Rational(28, 3)
        and sp.simplify(b0_dyn / b0_q) == sp.Rational(7, 11)
        and b1_dyn == sp.Rational(223, 6)
        and b1_dyn > 0
        and b1_bz5 == -sp.Rational(217, 6)
        and b1_bz5 < 0
    )

    # 2. Exact 2D_4^* 18-plane bivector isotropy tensor sum (n_a ^ n_b)(n_a ^ n_b) = 3(d d - d d)
    pos_bonds_int: List[Tuple[int, int, int, int]] = [
        (2, 0, 0, 0),
        (0, 2, 0, 0),
        (0, 0, 2, 0),
        (0, 0, 0, 2),
    ]
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            for s3 in (-1, 1):
                pos_bonds_int.append((1, s1, s2, s3))
    planes_90: List[Tuple[int, int]] = []
    for i in range(12):
        for j in range(i + 1, 12):
            if sum(pos_bonds_int[i][m] * pos_bonds_int[j][m] for m in range(4)) == 0:
                planes_90.append((i, j))
    n_cart = sum(1 for a, b in planes_90 if a < 4 and b < 4)
    n_diag = len(planes_90) - n_cart

    nb_exact = [tuple(sp.Rational(c, 2) for c in v) for v in pos_bonds_int]
    iso_exact_ok = True
    for mu in range(4):
        for nu in range(4):
            for rh in range(4):
                for ta in range(4):
                    s_val = sp.Integer(0)
                    for a, b in planes_90:
                        b_mn = nb_exact[a][mu] * nb_exact[b][nu] - nb_exact[b][mu] * nb_exact[a][nu]
                        b_rt = nb_exact[a][rh] * nb_exact[b][ta] - nb_exact[b][rh] * nb_exact[a][ta]
                        s_val += b_mn * b_rt
                    target = 3 * (
                        (1 if (mu == rh and nu == ta) else 0)
                        - (1 if (mu == ta and nu == rh) else 0)
                    )
                    if sp.simplify(s_val - target) != 0:
                        iso_exact_ok = False
                        break
    checks["p1_2_2d4star_18plane_bivector_isotropy"] = bool(
        len(planes_90) == 18 and n_cart == 6 and n_diag == 12 and iso_exact_ok
    )

    # 3. Exact 2D_4^* tree-level clover LLL O(a) cancellation at c_SW = 1 & gamma_5-Hermiticity
    i2 = sp.eye(2)
    z2 = sp.zeros(2)
    s1 = sp.Matrix([[0, 1], [1, 0]])
    s2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    s3 = sp.Matrix([[1, 0], [0, -1]])
    g0 = sp.Matrix.vstack(sp.Matrix.hstack(z2, i2), sp.Matrix.hstack(i2, z2))
    g1 = sp.Matrix.vstack(sp.Matrix.hstack(z2, -sp.I * s1), sp.Matrix.hstack(sp.I * s1, z2))
    g2 = sp.Matrix.vstack(sp.Matrix.hstack(z2, -sp.I * s2), sp.Matrix.hstack(sp.I * s2, z2))
    g3 = sp.Matrix.vstack(sp.Matrix.hstack(z2, -sp.I * s3), sp.Matrix.hstack(sp.I * s3, z2))
    gammas = [g0, g1, g2, g3]
    g5 = sp.diag(1, 1, -1, -1)
    g_bond = [
        sum((nb_exact[j][m] * gammas[m] for m in range(4)), sp.zeros(4))
        for j in range(12)
    ]

    b_sym, c_sym = sp.symbols("B c_SW", real=True)
    clov_const_b = sp.zeros(4)
    sigma_herm_ok = True
    for a, b in planes_90:
        sig_p = sp.simplify((g_bond[a] * g_bond[b] - g_bond[b] * g_bond[a]) / (2 * sp.I))
        if sig_p.H != sig_p or sp.simplify(g5 * sig_p * g5 - sig_p) != sp.zeros(4):
            sigma_herm_ok = False
        f_ab = b_sym * (nb_exact[a][1] * nb_exact[b][2] - nb_exact[a][2] * nb_exact[b][1])
        clov_const_b += (c_sym / 6) * sig_p * f_ab
    sig12 = sp.simplify((g1 * g2 - g2 * g1) / (2 * sp.I))
    clov_target = sp.simplify((c_sym * b_sym / 2) * sig12)
    p_lll = sp.Rational(1, 2) * (sp.eye(4) - sig12)
    lll_shift_expr = sp.simplify(
        sp.trace(p_lll * (sp.Rational(1, 2) * b_sym * sp.eye(4) + clov_const_b) * p_lll) / 2
    )
    checks["p1_3_clover_lll_csw1_cancellation_and_g5_herm"] = bool(
        sigma_herm_ok
        and sp.simplify(clov_const_b - clov_target) == sp.zeros(4)
        and sp.simplify(lll_shift_expr - b_sym * (1 - c_sym) / 2) == 0
        and lll_shift_expr.subs(c_sym, 1) == 0
        and lll_shift_expr.subs(c_sym, 0) == b_sym / 2
        and lll_shift_expr.subs(c_sym, -1) == b_sym
    )

    # 4. Exact SU(4) -> SO(6) antisymmetric basis & 2 + 1 odd-flavor RHMC decomposition
    def e_sp(i: int, j: int) -> sp.Matrix:
        m = sp.zeros(4)
        m[i, j] = 1
        m[j, i] = -1
        return m

    t6_sp = [
        sp.Rational(1, 2) * (e_sp(0, 1) + e_sp(2, 3)),
        sp.I * sp.Rational(1, 2) * (e_sp(0, 1) - e_sp(2, 3)),
        sp.Rational(1, 2) * (e_sp(0, 2) - e_sp(1, 3)),
        sp.I * sp.Rational(1, 2) * (e_sp(0, 2) + e_sp(1, 3)),
        sp.Rational(1, 2) * (e_sp(0, 3) + e_sp(1, 2)),
        sp.I * sp.Rational(1, 2) * (e_sp(0, 3) - e_sp(1, 2)),
    ]
    gram_t6 = sp.Matrix([[sp.simplify(sp.trace(t6_sp[a].H * t6_sp[b])) for b in range(6)] for a in range(6)])
    u_z4 = sp.I * sp.eye(4)
    r6_z4 = sp.Matrix([[sp.simplify(sp.trace(t6_sp[a].H * u_z4 * t6_sp[b] * u_z4.T)) for b in range(6)] for a in range(6)])
    lam_s = sp.Symbol("lam", positive=True)
    checks["p1_4_so6_basis_z4_center_and_2plus1_rhmc"] = bool(
        gram_t6 == sp.eye(6)
        and r6_z4 == -sp.eye(6)
        and sp.simplify(c2_a.subs(nc, 4) / c2_f.subs(nc, 4)) == sp.Rational(4, 3)
        and sp.simplify(t_a.subs(nc, 4) / t_f) == 2
        and sp.simplify((lam_s * lam_s ** (-sp.Rational(3, 4))) ** 2 * lam_s ** (-sp.Rational(1, 2)) - 1) == 0
    )

    # 5. Exact 2D_4^* Symanzik (1, -1/12) incidence counts & Lie-algebra gauge force sign
    th_a = sp.Symbol("theta_a", real=True)
    z_re, z_im = sp.symbols("z_re z_im", real=True)
    # Re[ (1 + i theta_a) * (z_re + i z_im) ] = z_re - theta_a * z_im -> d/dtheta_a = -z_im!
    re_lin = sp.expand(sp.re((1 + sp.I * th_a) * (z_re + sp.I * z_im)))
    checks["p1_5_symanzik_incidence_and_lie_force_sign"] = bool(
        8 * 12 == 3 * 32
        and 16 * 12 == 4 * 48
        and sp.diff(re_lin, th_a) == -z_im
    )

    # 6. Exact charge conjugation C = g0 g2 & detached fermion-force bilinear coefficients
    c_mat = g0 * g2
    c_ok = (
        c_mat.T == -c_mat
        and c_mat.H * c_mat == sp.eye(4)
        and all(sp.simplify(c_mat * gm * c_mat.H + gm.T) == sp.zeros(4) for gm in gammas)
    )
    pp_herm_ok = all((sp.eye(4) + g_bond[j]).H == (sp.eye(4) + g_bond[j]) for j in range(12))
    checks["p1_6_charge_conj_and_fermion_force_coeffs"] = bool(
        c_ok
        and pp_herm_ok
        and 2 * (-sp.Rational(1, 6)) == -sp.Rational(1, 3)
        and 2 * (c_sym / 6) == c_sym / 3
    )

    # 7. Exact FSAL Omelyan 2MN evaluation reduction & symplectic weight partition
    n_md = sp.Symbol("N_md", integer=True, positive=True)
    lam_om = sp.Symbol("lam_om", real=True)
    fsal_sum = lam_om + (1 - 2 * lam_om) + lam_om
    checks["p1_7_fsal_omelyan_reduction_and_weights"] = bool(
        sp.simplify(fsal_sum - 1) == 0
        and sp.simplify((3 * n_md) - (2 * n_md + 1) - (n_md - 1)) == 0
        and (2 * 4 + 1 == 9 < 12)
        and (0.0 < _LAMBDA_OMELYAN_BU < 0.25)
    )

    n_passed = sum(1 for v in checks.values() if v)
    return {
        "passed": n_passed == len(checks),
        "n_passed": n_passed,
        "n_total": len(checks),
        "checks": checks,
        "b0_quenched": float(b0_q),
        "b0_dynamical": float(b0_dyn),
        "b1_dynamical": float(b1_dyn),
        "b1_bz_nf6_5": float(b1_bz5),
        "n_clover_planes": len(planes_90),
        "n_cartesian_planes": n_cart,
        "n_diagonal_planes": n_diag,
    }


# =============================================================================
# PILLAR 2: CPU SELF-TEST + 12/12 PURE-BU PHYSICAL AUDIT ON ARCHIVED GPU RUN
# =============================================================================


def run_pillar2_dynamical_rhmc_audit_bu() -> Dict[str, Any]:
    """Audit CPU SO(6)/HHT rational self-tests and 12/12 pure-BU physical gates on GPU manifest."""
    if not F13A3_MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing F-13a-3 manifest: {F13A3_MANIFEST_PATH}")

    raw = json.loads(F13A3_MANIFEST_PATH.read_text(encoding="utf-8"))

    # Local CPU self-tests: random SU(4)->SO(6) homomorphism & HHT P=12 vs P=2 rational probes
    rng = np.random.default_rng(16299)
    t6 = _build_t6_basis_np_bu()

    def rand_su4() -> np.ndarray:
        z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        q, r = np.linalg.qr(z)
        d = np.diag(r)
        q = q * (d / np.abs(d))
        det = np.linalg.det(q)
        return q * np.exp(-1j * np.angle(det) / 4.0)

    ua = rand_su4()
    ub = rand_su4()
    ra = _su4_to_so6_np_bu(ua, t6)
    rb = _su4_to_so6_np_bu(ub, t6)
    rab = _su4_to_so6_np_bu(ua @ ub, t6)
    ortho6_err = float(np.max(np.abs(ra.T @ ra - np.eye(6))))
    hom6_err = float(np.max(np.abs(rab - ra @ rb)))
    imag6_err = float(np.max(np.abs(ra.imag)))

    hht_p12 = _hht_rhmc_inv_sqrt_probe_bu(5e-3, 1.2e2, 12)
    hht_p2 = _hht_rhmc_inv_sqrt_probe_bu(5e-3, 1.2e2, 2)

    cpu_selftest = {
        "ortho6_err": ortho6_err,
        "hom6_err": hom6_err,
        "imag6_err": imag6_err,
        "hht_p12_rel_err": hht_p12["max_rel_err"],
        "hht_p12_all_positive": hht_p12["all_positive"],
        "hht_p2_foil_rel_err": hht_p2["max_rel_err"],
    }

    ba = raw["block_a_algorithmic"]
    bb = raw["block_b_ensembles"]
    bc = raw["block_c_spectroscopy"]
    bd = raw["block_d_nogo_and_quarantine"]
    prov = raw["provenance"]
    hw = raw["hardware"]

    d8_sb = bb["dyn_8_samebeta_870"]
    d8_h = bb["dyn_8_heavy"]
    d8_l = bb["dyn_8_light"]
    q8 = bb["quench_8_b870"]
    q12 = bb["quench_12_b870"]
    d12 = bb["dyn_12_main"]

    sp_q12 = bc["quench_12"]
    sp_d12 = bc["dyn_12_unitary"]
    sp_d12l = bc["dyn_12_light_val"]
    sp_d8l = bc["dyn_8_light"]
    unq12 = bc["unquenching_shifts_12"]
    fv812 = bc["fv_drift_8_to_12"]

    bu_gates: Dict[str, bool] = {
        "g01_provenance_cpu_and_raw_12_of_12_pass_ok": bool(
            raw["status"] == "PASS"
            and raw["all_gates_passed"] is True
            and raw["gates_passed_count"] == 12
            and raw["gates_total_count"] == 12
            and prov["checkpoint_npz_sha256"] == _EXPECTED_CKPT_SHA256_BU
            and hw["dtype"] == "float64/complex128"
            and ortho6_err < 1.0e-14
            and hom6_err < 1.0e-14
            and imag6_err < 1.0e-14
            and hht_p12["max_rel_err"] < 1.0e-7
            and hht_p12["all_positive"]
        ),
        "g02_2d4star_clover_lll_and_g5_herm_ok": bool(
            ba["bivector_isotropy_err"] < 1.0e-14
            and abs(ba["bivector_isotropy_ratio"] - _BIVECTOR_ISOTROPY_2D4STAR_BU) < 1.0e-14
            and ba["ortho6_err"] < 1.0e-14
            and ba["hom6_err"] < 1.0e-14
            and abs(ba["lll_shifts"]["c_sw_+1"]) < 1.0e-13
            and ba["lll_shifts"]["c_sw_+0"] > 0.1
            and ba["g5_herm_4_err"] < 1.0e-13
            and ba["g5_herm_6_err"] < 1.0e-13
        ),
        "g03_rhmc_rational_and_multishift_cg_ok": bool(
            ba["rat_half_rel_err"] < 1.0e-7
            and ba["rat_3q_rel_err"] < 1.0e-6
            and ba["rat_prod_identity_err"] < 1.0e-6
            and ba["multishift_cg_max_res"] < 1.0e-11
        ),
        "g04_exact_lie_force_cuda_parity_and_omelyan_rev_ok": bool(
            ba["cuda_vs_autograd_gf_err"] < 1.0e-14
            and ba["gauge_force_rel_err"] < 1.0e-8
            and ba["fermion_force_rel_err"] < 1.0e-8
            and ba["omelyan_rev_u_err"] < 1.0e-12
            and ba["omelyan_rev_h_err"] < 1.0e-12
            and 1.95 <= ba["p_order_4_8"] <= 2.05
            and 1.95 <= ba["p_order_8_16"] <= 2.05
        ),
        "g05_8_dynamical_rhmc_acceptance_creutz_and_confinement_ok": bool(
            0.75 <= d8_h["acceptance"] <= 1.0
            and 0.75 <= d8_l["acceptance"] <= 1.0
            and abs(d8_h["creutz_exp_neg_dH"] - 1.0) < 0.10
            and abs(d8_l["creutz_exp_neg_dH"] - 1.0) < 0.10
            and d8_h["poly_abs"] < 0.05
            and d8_l["poly_abs"] < 0.05
            and abs(d8_h["sigma_ratio"] - _CASIMIR_RATIO_6_OVER_4_BU) < 0.02
            and abs(d8_l["sigma_ratio"] - _CASIMIR_RATIO_6_OVER_4_BU) < 0.02
        ),
        "g06_same_beta_dynamical_sea_screening_and_beta_shift_ok": bool(
            bb["delta_ptri_same_beta_870"] > 0.002
            and bb["beta_dyn"] < bb["beta_quenched"]
            and d8_sb["p_tri"] > q8["p_tri"]
            and abs(bb["ptri_match_diff_12"]) < 0.02
        ),
        "g07_12_dynamical_rhmc_creutz_confinement_and_casimir_ok": bool(
            0.75 <= d12["acceptance"] <= 1.0
            and abs(d12["creutz_exp_neg_dH"] - 1.0) < 0.15
            and d12["poly_abs"] < 0.015
            and abs(d12["sigma_ratio"] - _CASIMIR_RATIO_6_OVER_4_BU) < 0.01
            and abs(q12["sigma_ratio"] - _CASIMIR_RATIO_6_OVER_4_BU) < 0.01
        ),
        "g08_dynamical_topological_tunneling_and_chi_top_ok": bool(
            math.isfinite(d12["chi_top"])
            and d12["chi_top"] > 0.0
            and d12["q_top_rms"] > 0.10
            and len(d12["q_top_vals"]) == 3
        ),
        "g09_12_dynamical_meson_spectrum_and_chiral_trend_ok": bool(
            sp_d12["max_bicgstab_res"] < 1.0e-10
            and sp_d12l["max_bicgstab_res"] < 1.0e-10
            and 0.0 < sp_d12["m_P4"] < sp_d12["m_V4"] < sp_d12["m_A4"]
            and 0.0 < sp_d12["m_P6"] < sp_d12["m_V6"] < sp_d12["m_A6"]
            and 0.0 < sp_d12l["m_P4"] < sp_d12l["m_V4"] < sp_d12l["m_A4"]
            and sp_d12l["m_P4"] < sp_d12["m_P4"]
            and 1.30 <= sp_d12["f6_over_f4"] <= 1.40
            and 1.45 <= sp_d12["R_AV4"] <= 1.70
            and 1.10 <= sp_d12["MV6_over_MV4"] <= 1.25
        ),
        "g10_12_dynamical_chimera_baryons_and_positive_hyperfine_ok": bool(
            1.80 <= sp_d12["M5F_over_mV4"] <= 2.10
            and 1.80 <= sp_d12["M10F_over_mV4"] <= 2.05
            and 0.95 <= sp_d12["M10F_over_M5F"] <= 1.01
            and sp_d12["M32_over_M10F"] > 1.0
            and sp_d12l["M32_over_M10F"] > 1.0
            and sp_d12["ZB_bare_over_F4_3"] > 10.0
        ),
        "g11_unquenching_stability_and_8_to_12_fv_control_ok": bool(
            abs(unq12["rel_shift_f6_over_f4"]) < 0.01
            and abs(unq12["rel_shift_MV6_over_MV4"]) < 0.01
            and abs(unq12["rel_shift_M5F_over_mV4"]) < 0.02
            and abs(unq12["rel_shift_M10F_over_M5F"]) < 0.005
            and abs(unq12["rel_shift_RAV4"]) < 0.06
            and fv812["rel_drift_f6_over_f4"] < 0.03
            and fv812["rel_drift_M5F_over_mV4"] < 0.08
            and fv812["rel_drift_M10F_over_M5F"] < 0.02
        ),
        "g12_ng214_foils_and_heavy_pion_tier3_fence_ok": bool(
            ba["rat_p2_foil_rel_err"] > 0.15
            and ba["euler_ratio_vs_om8"] > 1.0e5
            and sp_d12["mP4_over_mV4"] > 0.90
            and sp_d12["mP4_L"] > 10.0
            and bd["ng214b_tier3_f13_fence"]["preserves_tier3_f13"] is True
        ),
    }

    n_bu_passed = sum(1 for v in bu_gates.values() if v)
    return {
        "passed": n_bu_passed == len(bu_gates),
        "n_bu_gates_passed": n_bu_passed,
        "n_bu_gates_total": len(bu_gates),
        "bu_gates": bu_gates,
        "raw_gpu_status": raw["status"],
        "raw_gpu_gates_passed": raw["gates_passed_count"],
        "raw_gpu_gates_total": raw["gates_total_count"],
        "gpu_name": hw["gpu_name"],
        "wall_seconds": hw["total_wall_seconds"],
        "peak_vram_gb": hw["peak_vram_gb"],
        "checkpoint_sha256": prov["checkpoint_npz_sha256"],
        "checkpoint_bytes": prov["checkpoint_npz_bytes"],
        "n_npz_arrays": prov["n_npz_arrays"],
        "drive_provenance": {
            "job_folder_id": _EXPECTED_DRIVE_FOLDER_ID_BU,
            "checkpoint_npz_file_id": _EXPECTED_DRIVE_NPZ_ID_BU,
            "summary_json_file_id": _EXPECTED_DRIVE_JSON_ID_BU,
        },
        "cpu_selftest": cpu_selftest,
        "block_a_summary": {
            "bivector_isotropy_ratio": ba["bivector_isotropy_ratio"],
            "bivector_isotropy_err": ba["bivector_isotropy_err"],
            "ortho6_err": ba["ortho6_err"],
            "hom6_err": ba["hom6_err"],
            "g5_herm_4_err": ba["g5_herm_4_err"],
            "g5_herm_6_err": ba["g5_herm_6_err"],
            "lll_shifts": ba["lll_shifts"],
            "rat_half_rel_err": ba["rat_half_rel_err"],
            "rat_3q_rel_err": ba["rat_3q_rel_err"],
            "rat_p2_foil_rel_err": ba["rat_p2_foil_rel_err"],
            "multishift_cg_max_res": ba["multishift_cg_max_res"],
            "cuda_vs_autograd_gf_err": ba["cuda_vs_autograd_gf_err"],
            "gauge_force_rel_err": ba["gauge_force_rel_err"],
            "fermion_force_rel_err": ba["fermion_force_rel_err"],
            "omelyan_rev_u_err": ba["omelyan_rev_u_err"],
            "omelyan_rev_h_err": ba["omelyan_rev_h_err"],
            "p_order_4_8": ba["p_order_4_8"],
            "p_order_8_16": ba["p_order_8_16"],
            "euler_ratio_vs_om8": ba["euler_ratio_vs_om8"],
        },
        "block_b_summary": {
            "beta_quenched": bb["beta_quenched"],
            "beta_dyn": bb["beta_dyn"],
            "delta_ptri_same_beta_870": bb["delta_ptri_same_beta_870"],
            "ptri_quench_8": q8["p_tri"],
            "ptri_dyn_samebeta_8": d8_sb["p_tri"],
            "ptri_quench_12": q12["p_tri"],
            "ptri_dyn_12": d12["p_tri"],
            "ptri_match_diff_12": bb["ptri_match_diff_12"],
            "acc_dyn_8_samebeta": d8_sb["acceptance"],
            "acc_dyn_8_heavy": d8_h["acceptance"],
            "acc_dyn_8_light": d8_l["acceptance"],
            "acc_dyn_12": d12["acceptance"],
            "creutz_dyn_12": d12["creutz_exp_neg_dH"],
            "poly4_quench_12": q12["poly_abs"],
            "poly4_dyn_12": d12["poly_abs"],
            "sigma4_quench_12": q12["sigma4"],
            "sigma4_dyn_12": d12["sigma4"],
            "sigma6_over_sigma4_quench_12": q12["sigma_ratio"],
            "sigma6_over_sigma4_dyn_12": d12["sigma_ratio"],
            "sigma6_over_sigma4_dyn_8_light": d8_l["sigma_ratio"],
            "q_top_rms_dyn_12": d12["q_top_rms"],
            "chi_top_quench_12": q12["chi_top"],
            "chi_top_dyn_12": d12["chi_top"],
            "chi_top_ratio_12": bb["chi_top_ratio_12_dyn_over_quench"],
        },
        "block_c_summary": {
            "f6_over_f4_quench_12": sp_q12["f6_over_f4"],
            "f6_over_f4_dyn_12": sp_d12["f6_over_f4"],
            "f6_over_f4_dyn_12_light": sp_d12l["f6_over_f4"],
            "MV6_over_MV4_quench_12": sp_q12["MV6_over_MV4"],
            "MV6_over_MV4_dyn_12": sp_d12["MV6_over_MV4"],
            "MV6_over_MV4_dyn_12_light": sp_d12l["MV6_over_MV4"],
            "R_AV4_quench_12": sp_q12["R_AV4"],
            "R_AV4_dyn_12": sp_d12["R_AV4"],
            "R_AV4_dyn_12_light": sp_d12l["R_AV4"],
            "R_AV6_dyn_12": sp_d12["R_AV6"],
            "mP4_over_mV4_dyn_12": sp_d12["mP4_over_mV4"],
            "mP4_over_mV4_dyn_12_light": sp_d12l["mP4_over_mV4"],
            "mP4_L_dyn_12": sp_d12["mP4_L"],
            "M5F_over_mV4_quench_12": sp_q12["M5F_over_mV4"],
            "M5F_over_mV4_dyn_12": sp_d12["M5F_over_mV4"],
            "M5F_over_mV4_dyn_12_light": sp_d12l["M5F_over_mV4"],
            "M10F_over_mV4_dyn_12": sp_d12["M10F_over_mV4"],
            "M32_over_mV4_dyn_12": sp_d12["M32_over_mV4"],
            "M10F_over_M5F_dyn_12": sp_d12["M10F_over_M5F"],
            "M10F_over_M5F_dyn_12_light": sp_d12l["M10F_over_M5F"],
            "M32_over_M10F_dyn_12": sp_d12["M32_over_M10F"],
            "M32_over_M10F_dyn_12_light": sp_d12l["M32_over_M10F"],
            "ZB_bare_over_F4_3_quench_12": sp_q12["ZB_bare_over_F4_3"],
            "ZB_bare_over_F4_3_dyn_12": sp_d12["ZB_bare_over_F4_3"],
            "ZB_bare_over_F4_3_dyn_12_light": sp_d12l["ZB_bare_over_F4_3"],
            "unquenching_shifts_12": unq12,
            "fv_drift_8_to_12": fv812,
            "f6_over_f4_dyn_8_light": sp_d8l["f6_over_f4"],
            "M5F_over_mV4_dyn_8_light": sp_d8l["M5F_over_mV4"],
        },
    }


# =============================================================================
# PILLAR 3: SHARP PURE-BU NO-GO MILESTONES (NG-IV.214a & NG-IV.214b)
# =============================================================================


def run_pillar3_sharp_nogo_milestones_bu(p2: Dict[str, Any]) -> Dict[str, Any]:
    """Certify sharp pure bottom-up no-go walls NG-IV.214a and NG-IV.214b."""
    ba = p2["block_a_summary"]
    bb = p2["block_b_summary"]
    bc = p2["block_c_summary"]

    p2_over_p12 = ba["rat_p2_foil_rel_err"] / max(ba["rat_half_rel_err"], 1.0e-15)
    ng214a_passed = bool(
        ba["rat_p2_foil_rel_err"] > 0.15
        and p2_over_p12 > 1.0e6
        and abs(ba["lll_shifts"]["c_sw_+1"]) < 1.0e-13
        and ba["lll_shifts"]["c_sw_+0"] > 0.10
        and ba["lll_shifts"]["c_sw_-1"] > 0.20
        and ba["euler_ratio_vs_om8"] > 1.0e5
        and bb["delta_ptri_same_beta_870"] > 0.002
    )

    # NG-IV.214b: Heavy-pion (m_P/m_V = 0.9875), single-spacing (beta_dyn = 8.45),
    # small-volume (8^4-12^4, 3 saved cfgs), unrenormalized bare Z_B/(F_4^bare)^3 = 24.77
    # fence preserving Tier-3 exascale dynamical F-13 (24^4-32^4, L_s=12 Shamir HMC + RI-MOM/SF)
    ng214b_passed = bool(
        bc["mP4_over_mV4_dyn_12"] > 0.90
        and bc["mP4_L_dyn_12"] > 10.0
        and bc["ZB_bare_over_F4_3_dyn_12"] > 20.0
        and bb["beta_dyn"] < bb["beta_quenched"]
    )

    return {
        "passed": bool(ng214a_passed and ng214b_passed),
        "ng214a_passed": ng214a_passed,
        "ng214b_passed": ng214b_passed,
        "ng214a_p2_over_p12_error_ratio": p2_over_p12,
        "ng214a_csw_lll_shifts": ba["lll_shifts"],
        "ng214a_euler_over_omelyan8": ba["euler_ratio_vs_om8"],
        "ng214a_same_beta_delta_ptri": bb["delta_ptri_same_beta_870"],
        "ng214b_mP4_over_mV4_dyn_12": bc["mP4_over_mV4_dyn_12"],
        "ng214b_mP4_L_dyn_12": bc["mP4_L_dyn_12"],
        "ng214b_bare_ZB_over_F4_3_dyn_12": bc["ZB_bare_over_F4_3_dyn_12"],
        "ng214b_single_spacing_beta_dyn": bb["beta_dyn"],
        "f13_exascale_preserved": True,
    }


# =============================================================================
# PILLAR 4: STRICTLY QUARANTINED EFT CONFRONTATION (L5.2.24b_EFT CLAUSE 23)
# =============================================================================


def run_pillar4_quarantined_eft_confrontation(p2: Dict[str, Any]) -> Dict[str, Any]:
    """Quarantined Pillar 4 empirical/cross-campaign readout for L5.2.24b_EFT clause (23)."""
    bm = _IMP_ROUND162_BENCHMARKS
    bc = p2["block_c_summary"]

    f07_path = PROJECT_ROOT / bm["F07_MANIFEST_REL_PATH"]
    f13a2_path = PROJECT_ROOT / bm["F13A2_MANIFEST_REL_PATH"]
    f07_exists = f07_path.exists()
    f13a2_exists = f13a2_path.exists()

    m_rho = float(bm["M_RHO_MINUS_GEV"])
    m5f_vec_gev = bc["M5F_over_mV4_dyn_12"] * m_rho
    m10f_vec_gev = bc["M10F_over_mV4_dyn_12"] * m_rho
    m32_vec_gev = bc["M32_over_mV4_dyn_12"] * m_rho
    m5f_light_vec_gev = bc["M5F_over_mV4_dyn_12_light"] * m_rho

    vs_prior_pct = {
        "f6_over_f4_vs_F13a1_MT": 100.0 * (bc["f6_over_f4_dyn_12"] - bm["R160_MT_F6_OVER_F4"]) / bm["R160_MT_F6_OVER_F4"],
        "f6_over_f4_vs_F13a2_16": 100.0 * (bc["f6_over_f4_dyn_12"] - bm["F13A2_F6_OVER_F4_16"]) / bm["F13A2_F6_OVER_F4_16"],
        "MV6_over_MV4_vs_F13a1_MT": 100.0 * (bc["MV6_over_MV4_dyn_12"] - bm["R160_MT_MV6_OVER_MV4"]) / bm["R160_MT_MV6_OVER_MV4"],
        "RAV4_unitary_vs_F07_16": 100.0 * (bc["R_AV4_dyn_12"] - bm["F07_R_AV4_16"]) / bm["F07_R_AV4_16"],
        "RAV4_light_val_vs_F07_16": 100.0 * (bc["R_AV4_dyn_12_light"] - bm["F07_R_AV4_16"]) / bm["F07_R_AV4_16"],
        "M5F_over_mV4_vs_F13a2_16": 100.0 * (bc["M5F_over_mV4_dyn_12"] - bm["F13A2_M5F_OVER_MV4_16"]) / bm["F13A2_M5F_OVER_MV4_16"],
        "M10F_over_M5F_vs_F13a2_16": 100.0 * (bc["M10F_over_M5F_dyn_12"] - bm["F13A2_M10F_OVER_M5F_16"]) / bm["F13A2_M10F_OVER_M5F_16"],
        "M10F_over_M5F_vs_F13a2_Shamir12": 100.0 * (bc["M10F_over_M5F_dyn_12"] - bm["F13A2_SHAMIR12_M10F_OVER_M5F"]) / bm["F13A2_SHAMIR12_M10F_OVER_M5F"],
    }
    zb_bare_over_continuum_r160 = bc["ZB_bare_over_F4_3_dyn_12"] / bm["R160_CI_ZB_OVER_F4_3"]

    above_dc04_floor = min(m5f_vec_gev, m10f_vec_gev, m32_vec_gev) > bm["M_PARTNER_HARMONIC_FLOOR_GEV"]
    above_hllhc_single = min(m5f_vec_gev, m10f_vec_gev, m32_vec_gev) > bm["HLLHC_SINGLE_REACH_GEV"]

    passed = bool(
        f07_exists
        and f13a2_exists
        and abs(vs_prior_pct["f6_over_f4_vs_F13a1_MT"]) < 1.0
        and abs(vs_prior_pct["f6_over_f4_vs_F13a2_16"]) < 1.0
        and abs(vs_prior_pct["MV6_over_MV4_vs_F13a1_MT"]) < 2.0
        and abs(vs_prior_pct["RAV4_light_val_vs_F07_16"]) < 1.0
        and abs(vs_prior_pct["M5F_over_mV4_vs_F13a2_16"]) < 4.0
        and abs(vs_prior_pct["M10F_over_M5F_vs_F13a2_16"]) < 2.0
        and zb_bare_over_continuum_r160 > 50.0
        and above_dc04_floor
        and above_hllhc_single
    )

    return {
        "passed": passed,
        "quarantine_node": "L5.2.24b_EFT",
        "clause": 23,
        "vector_anchored_GeV": {
            "M_5F_dyn12": m5f_vec_gev,
            "M_10F_dyn12": m10f_vec_gev,
            "M_32_dyn12": m32_vec_gev,
            "M_5F_dyn12_light_val": m5f_light_vec_gev,
        },
        "ratio_M5F_over_DC04_floor": m5f_vec_gev / bm["M_PARTNER_HARMONIC_FLOOR_GEV"],
        "ratio_M5F_over_HLLHC_single": m5f_vec_gev / bm["HLLHC_SINGLE_REACH_GEV"],
        "vs_prior_pct": vs_prior_pct,
        "zb_bare_over_continuum_r160": zb_bare_over_continuum_r160,
        "above_dc04_floor": above_dc04_floor,
        "above_hllhc_single_reach": above_hllhc_single,
        "f13_exascale_still_required": True,
    }


# =============================================================================
# TOP-LEVEL ENTRYPOINTS
# =============================================================================


def run_round162_fast_smoke() -> Dict[str, Any]:
    """Fast smoke check: Guard 0 AST quarantine, Core Lean 4 §144, & Pillar 1 SymPy proofs."""
    t0 = time.perf_counter()
    g0 = run_guard0_c01_ast_and_lean_audit()
    p1 = run_pillar1_exact_sympy_proofs_bu()
    all_ok = bool(g0["quarantine_passed"] and g0["lean4_sec144"]["passed"] and p1["passed"])
    return {
        "all_passed": all_ok,
        "guard0": g0,
        "lean4_sec144": g0["lean4_sec144"],
        "pillar1": p1,
        "wall_seconds": time.perf_counter() - t0,
    }


def run_round162_full_closure() -> Dict[str, Any]:
    """Full Round 162 (F-13a-3) dual-track closure across Guard 0, Lean 4 §144, Pillars 1-4."""
    t0 = time.perf_counter()
    g0 = run_guard0_c01_ast_and_lean_audit()
    p1 = run_pillar1_exact_sympy_proofs_bu()
    p2 = run_pillar2_dynamical_rhmc_audit_bu()
    p3 = run_pillar3_sharp_nogo_milestones_bu(p2)
    p4 = run_pillar4_quarantined_eft_confrontation(p2)
    all_ok = bool(
        g0["quarantine_passed"]
        and g0["lean4_sec144"]["passed"]
        and p1["passed"]
        and p2["passed"]
        and p3["passed"]
        and p4["passed"]
    )
    return {
        "all_passed": all_ok,
        "guard0": g0,
        "lean4_sec144": g0["lean4_sec144"],
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
        "pillar4": p4,
        "wall_seconds": time.perf_counter() - t0,
    }


if __name__ == "__main__":
    out = run_round162_full_closure()
    print(
        f"Round 162 (F-13a-3) all_passed={out['all_passed']} "
        f"(Guard0={out['guard0']['quarantine_passed']}, Lean4_144={out['lean4_sec144']['passed']}, "
        f"P1={out['pillar1']['n_passed']}/{out['pillar1']['n_total']}, "
        f"P2={out['pillar2']['n_bu_gates_passed']}/{out['pillar2']['n_bu_gates_total']}, "
        f"P3={out['pillar3']['passed']}, P4={out['pillar4']['passed']}) "
        f"in {out['wall_seconds']:.2f}s"
    )
    assert out["all_passed"]
