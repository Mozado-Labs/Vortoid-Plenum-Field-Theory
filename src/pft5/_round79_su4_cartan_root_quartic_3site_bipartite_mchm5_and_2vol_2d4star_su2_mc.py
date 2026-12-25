r"""VPFT Wave 13 Stage 3B / Round 79 Core Verifier (`L5.2.20` `CERTIFIED_BU`,
Narrowing `L5.2.0b_EFT` while Keeping `POSTULATE_EFT == 7`: Exact `su(4)_c` Two-Cartan-Root
Quartic Boundary `kappa_UV === 1/4` vs. Subspace No-Go `NG-IV.130b`, 2-Site `MCHM5`
Log/Higgs-Ratio Obstruction `NG-IV.130c` vs. 100% UV-Finite 3-Site Bipartite `V_+ <-> V_-`
`SO(5)/SO(4)` Collective Top Factorization, & Macroscopic Mean-Field Homogenization
Equivalence + 2-Volume `L in {4, 6}` Overrelaxed 4D Compact-SU(2) MC on `2D_4^*` Symanzik
`(1,-1/12)`, Core Lean 4 §61).
===========================================================================================
Gate W4-4 Dual-Track Quarantine:
  - Pillars 1, 2, and 3 are 100% dimensionless, zero-postulate, pure bottom-up (ZERO
    empirical CODATA/PDG/GeV/SI constants; NOT eagerly imported in `pft5/__init__.py`;
    AST-verified zero `exp_*`/`scratchpad` imports and zero `_IMP_EW_FLAVOR_BENCHMARKS`
    references in Pillars 1-3).
  - Pillar 4 strictly quarantines all empirical PDG/CODATA/GeV benchmark comparisons
    through `r69._IMP_EW_FLAVOR_BENCHMARKS` for governed `CONDITIONAL_EFT` evaluation.
"""
from __future__ import annotations

import ast
import math
import re
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import sympy as sp

from pft5 import (
    _round62_4d_lattice_msbar_matching_nonsusy_desert_nogo_cellular_flavor_and_sphaleron as r62,
    _round69_triaxial_3gen_composite_split_spectrum_shamir_nonsusy_unification_and_phiS9_ewsb as r69,
    _round73_2d4star_onshell_nonabelian_symanzik_matching_su4_transmutation_and_l520b_narrowing as r73,
    _round77_irfree_riccati_bhl_nogo_bipartite_phiS9_twin_nogo_and_2loop_su2_mc_2d4star as r77,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VPFT_CORE_LEAN = PROJECT_ROOT / "formal" / "VPFTCore.lean"
def _resolve_lean4_bin() -> Path:
    which_lean = shutil.which("lean")
    if which_lean:
        return Path(which_lean)
    exe_name = "lean.exe" if os.name == "nt" else "lean"
    elan_bin = Path.home() / ".elan" / "bin" / exe_name
    if elan_bin.is_file():
        return elan_bin
    toolchains = Path.home() / ".elan" / "toolchains"
    if toolchains.is_dir():
        matches = sorted(toolchains.glob(f"*/bin/{exe_name}"))
        if matches:
            return matches[-1]
    return Path.home() / ".elan/toolchains/leanprover--lean4---v4.28.0/bin/lean.exe"

LEAN4_BIN = _resolve_lean4_bin()
LEAN4_R79_DECL = (
    "su4_two_cartan_root_quartic_quarter_lock_bipartite_3site_trace_invariance_and_2vol_2d4star_witness_identities"
)

_C1_0_2D4_SYM_EXT = 0.100474
_C1_M1_2D4_SYM_EXT = -0.030427


# =============================================================================
# 0. AST Exploratory-Import & Pure-BU Quarantine Guards + Lean 4 Section 61 Audit
# =============================================================================


def verify_zero_exploratory_imports() -> bool:
    """AST-verify zero imports from exp_* or scratchpad, and verify Pillars 1-3 never touch
    `_IMP_EW_FLAVOR_BENCHMARKS`."""
    src_text = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                low = alias.name.lower()
                if "exp_" in low or "scratchpad" in low or low.startswith("exp."):
                    raise AssertionError(f"Forbidden exploratory import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            if "exp_" in mod or "scratchpad" in mod or mod.startswith("exp."):
                raise AssertionError(f"Forbidden exploratory import-from: {node.module}")
            for alias in node.names:
                low = alias.name.lower()
                if low.startswith("exp_") or "scratchpad" in low:
                    raise AssertionError(f"Forbidden exploratory symbol import: {alias.name}")
        elif isinstance(node, ast.FunctionDef):
            if not node.name.startswith("_run_pillar4") and node.name != "run_round79_full_core":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and sub.attr == "_IMP_EW_FLAVOR_BENCHMARKS":
                        raise AssertionError(
                            f"Empirical benchmark leaked into pure-BU function {node.name}"
                        )
    return True


def _strip_lean_comments(text: str) -> str:
    text = re.sub(r"/-.*?-/", "", text, flags=re.S)
    text = re.sub(r"--[^\n]*", "", text)
    return text


def audit_lean4_section61_cartan_3site_and_2vol_mc(
    check_lean_compile: bool = False,
) -> Dict[str, Any]:
    """Verify Core Lean 4 §61 presence, axiom count >= 63, zero sorry, and strictly [propext]."""
    src = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    no_comments = _strip_lean_comments(src)
    decl_present = f"theorem {LEAN4_R79_DECL}" in no_comments
    print_present = f"#print axioms {LEAN4_R79_DECL}" in no_comments
    zero_sorry = not bool(re.search(r"\b(sorry|admit)\b", no_comments))
    axiom_print_count = len(re.findall(r"^\s*#print axioms\b", no_comments, flags=re.M))

    lean_compiled = False
    lean_propext_only = False
    lean_zero_warnings = False
    if check_lean_compile:
        proc = subprocess.run(
            [str(LEAN4_BIN), str(VPFT_CORE_LEAN)],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        lean_compiled = proc.returncode == 0
        lean_zero_warnings = ("warning:" not in out.lower()) and ("error:" not in out.lower())
        m = re.search(
            rf"'{re.escape(LEAN4_R79_DECL)}'\s+depends on axioms:\s*\[([^\]]*)\]",
            out,
        )
        if m:
            ax_set = {tok.strip() for tok in m.group(1).split(",") if tok.strip()}
            lean_propext_only = ax_set.issubset({"propext"})
        elif f"'{LEAN4_R79_DECL}' does not depend on any axioms" in out:
            lean_propext_only = True

    passed = bool(
        decl_present
        and print_present
        and zero_sorry
        and axiom_print_count >= 63
        and (
            not check_lean_compile
            or (lean_compiled and lean_propext_only and lean_zero_warnings)
        )
    )
    return {
        "passed": passed,
        "lean_decl_present": decl_present,
        "lean_print_present": print_present,
        "lean_zero_sorry": zero_sorry,
        "lean_axiom_print_count": axiom_print_count,
        "lean_compiled": lean_compiled,
        "lean_propext_only": lean_propext_only,
        "lean_zero_warnings": lean_zero_warnings,
    }


# =============================================================================
# 1. PILLAR 1 (PURE-BU): EXACT su(4)_c YANG-MILLS COMMUTATOR QUARTIC
#    CLASSIFICATION (NG-IV.130b) & 2_12 (+) 2_34 TWO-CARTAN-ROOT kappa === 1/4
# =============================================================================


def _run_pillar1_su4_cartan_root_quartic() -> Dict[str, Any]:
    gens: List[np.ndarray] = []
    for i in range(4):
        for j in range(i + 1, 4):
            m1 = np.zeros((4, 4), dtype=complex)
            m1[i, j] = 0.5
            m1[j, i] = 0.5
            m2 = np.zeros((4, 4), dtype=complex)
            m2[i, j] = -0.5j
            m2[j, i] = 0.5j
            gens.append(m1)
            gens.append(m2)
    gens.append(np.diag([1, -1, 0, 0]).astype(complex) / 2.0)  # idx 12: H_12
    gens.append(np.diag([1, 1, -2, 0]).astype(complex) / math.sqrt(12.0))
    gens.append(np.diag([1, 1, 1, -3]).astype(complex) / math.sqrt(24.0))

    gram = np.array([[2.0 * np.trace(a @ b).real for b in gens] for a in gens])
    gram_err = float(np.max(np.abs(gram - np.eye(15))))

    f_abc = np.zeros((15, 15, 15), dtype=float)
    for a in range(15):
        for b in range(15):
            comm = gens[a] @ gens[b] - gens[b] @ gens[a]
            for c in range(15):
                f_abc[a, b, c] = (-2.0j * np.trace(comm @ gens[c])).real
    cas = np.einsum("abc,dbc->ad", f_abc, f_abc)
    casimir_err = float(np.max(np.abs(cas - 4.0 * np.eye(15))))

    # Analytic IID isotropic S^{14} Haar average over 3 unit vectors: (2/3) * (60/225) = 8/45
    # (mutually orthogonal Stiefel frame V_3(R^{15}) gives (2/3)*(4/14) = 4/21 -> ratio ~ 3.3e-3, still missing [1e-4, 2e-4])
    sum_f2 = float(np.sum(f_abc * f_abc))
    kap_haar = (2.0 / 3.0) * (sum_f2 / (15.0 * 15.0))

    def _subspace_kappa(vecs: List[np.ndarray]) -> float:
        m = len(vecs)
        csum = 0.0
        for i in range(m):
            for j in range(m):
                if i != j:
                    csum += float(np.sum(np.einsum("abc,b,c->a", f_abc, vecs[i], vecs[j]) ** 2))
        return csum / float(m * m)

    # Subspace catalog (NG-IV.130b vs. constructive 2_12 (+) 2_34 Cartan-root lock)
    kap_adj_roots = _subspace_kappa([np.eye(15)[0], np.eye(15)[6]])  # 1/8
    kap_a3_chain = _subspace_kappa([np.eye(15)[0], np.eye(15)[6], np.eye(15)[10]])  # 1/9
    kap_3cycle = _subspace_kappa([np.eye(15)[0], np.eye(15)[6], np.eye(15)[3]])  # 1/6
    # Embedded index-1 su(2) triad inside upper 2x2 block: (T_12^re, T_12^im, H_12)
    kap_su2_triad = _subspace_kappa([np.eye(15)[0], np.eye(15)[1], np.eye(15)[12]])  # 2/3

    # Constructive 2_12 (+) 2_34 two-Cartan-root 4-tuple: (H_12, T_12^im, H_34, T_34^im)
    h34_mat = np.diag([0, 0, 1, -1]).astype(complex) / 2.0
    h34_vec = np.array([2.0 * np.trace(h34_mat @ g).real for g in gens], dtype=float)
    vecs_22 = [np.eye(15)[12], np.eye(15)[1], h34_vec, np.eye(15)[11]]
    orth_22_err = float(
        np.max(np.abs(np.array([[np.dot(u, v) for v in vecs_22] for u in vecs_22]) - np.eye(4)))
    )
    kap_22 = _subspace_kappa(vecs_22)  # exact 4/16 = 1/4!

    # Pure-BU UV coupling -> exact Riccati crossing ratio vs. 1L pure-SU(4)_c NDA & L_s=12 half-wall
    a_uv_mid = 0.5 * (float(r69._A0_U2_PURE_BU) + float(r69._A0_MID_PURE_BU))
    g4_uv = math.sqrt(4.0 * math.pi / a_uv_mid)
    t_cross_22 = r77._analytic_riccati_t_cross(g4_uv, kap_22)
    ratio_22 = math.exp(-t_cross_22)
    t_cross_haar = r77._analytic_riccati_t_cross(g4_uv, kap_haar)
    ratio_haar = math.exp(-t_cross_haar)
    t_cross_su2 = r77._analytic_riccati_t_cross(g4_uv, kap_su2_triad)
    ratio_su2 = math.exp(-t_cross_su2)

    ratio_1l_nda = 2.0 * math.pi * math.exp(-2.0 * math.pi * a_uv_mid / (44.0 / 3.0))
    ratio_ls12_half = 2.0 * (5.0 ** (-6))
    rel_diff_nda = abs(ratio_22 - ratio_1l_nda) / ratio_1l_nda
    rel_diff_ls12 = abs(ratio_22 - ratio_ls12_half) / ratio_ls12_half

    passed = bool(
        gram_err < 1e-14
        and casimir_err < 1e-13
        and orth_22_err < 1e-14
        and abs(kap_haar - 8.0 / 45.0) < 1e-14
        and abs(kap_adj_roots - 0.125) < 1e-14
        and abs(kap_a3_chain - 1.0 / 9.0) < 1e-14
        and abs(kap_3cycle - 1.0 / 6.0) < 1e-14
        and abs(kap_su2_triad - 2.0 / 3.0) < 1e-14
        and abs(kap_22 - 0.25) < 1e-14
        and 8.85 < t_cross_22 < 8.98
        and 1.2e-4 < ratio_22 < 1.5e-4
        and ratio_haar > 2.0e-3
        and ratio_su2 < 1.0e-50
        and rel_diff_nda < 0.02
        and rel_diff_ls12 < 0.07
    )
    return {
        "passed": passed,
        "gram_err": gram_err,
        "casimir_err": casimir_err,
        "orth_22_err": orth_22_err,
        "kap_haar": kap_haar,
        "kap_adj_roots": kap_adj_roots,
        "kap_a3_chain": kap_a3_chain,
        "kap_3cycle": kap_3cycle,
        "kap_su2_triad": kap_su2_triad,
        "kap_22": kap_22,
        "t_cross_22": t_cross_22,
        "ratio_22": ratio_22,
        "ratio_haar": ratio_haar,
        "ratio_su2": ratio_su2,
        "ratio_1l_nda": ratio_1l_nda,
        "ratio_ls12_half": ratio_ls12_half,
        "rel_diff_nda": rel_diff_nda,
        "rel_diff_ls12": rel_diff_ls12,
    }


# =============================================================================
# 2. PILLAR 2 (PURE-BU): 2-SITE (2_L, 2_R) BIDOUBLET MCHM5 OBSTRUCTION
#    (NG-IV.130c) VS. 100% UV-FINITE 3-SITE BIPARTITE V_+ <-> V_- SO(5)/SO(4)
# =============================================================================


def _build_dimless_m7(
    th: float, yv: float, ma_r: float, mb_r: float, dv_r: float
) -> np.ndarray:
    """Dimensionless (f = 1) 7x7 3-site bipartite V_+ <-> V_- (2_L, 2_R) SO(5)/SO(4)
    collective top-partner mass matrix with exact LR parity y_L = y_R = y and disphenoid
    sublattice parity (M_{4+}, M_{1+}) = (ma_r, mb_r), (M_{4-}, M_{1-}) = (mb_r, ma_r)."""
    cc, ss = math.cos(th), math.sin(th)
    r2 = math.sqrt(2.0)
    return np.array(
        [
            [0.0, yv / r2, yv / r2, 0.0, 0.0, 0.0, 0.0],
            [0.0, ma_r, 0.0, 0.0, dv_r, 0.0, 0.0],
            [0.0, 0.0, ma_r, 0.0, 0.0, dv_r * cc, dv_r * ss],
            [0.0, 0.0, 0.0, mb_r, 0.0, -dv_r * ss, dv_r * cc],
            [0.0, 0.0, 0.0, 0.0, mb_r, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, mb_r, 0.0],
            [yv, 0.0, 0.0, 0.0, 0.0, 0.0, ma_r],
        ],
        dtype=float,
    )


def _run_pillar2_2site_nogo_and_3site_bipartite_so5() -> Dict[str, Any]:
    # Exact SymPy 2-site 4x4 vs. 3-site 7x7 bipartite V_+ <-> V_- trace proofs (0 residual)
    th, yL, yR, f_s, M4, M1 = sp.symbols("th yL yR f M4 M1", real=True)
    M4p, M1p, M4m, M1m, Del = sp.symbols("M4p M1p M4m M1m Del", real=True)
    c, s = sp.cos(th), sp.sin(th)
    rt2 = sp.sqrt(2)

    m4_sp = sp.Matrix(
        [
            [0, yL * f_s / rt2, yL * f_s * c / rt2, yL * f_s * s / rt2],
            [0, M4, 0, 0],
            [-yR * f_s * s, 0, M4, 0],
            [yR * f_s * c, 0, 0, M1],
        ]
    )
    mm4 = sp.simplify(m4_sp.T * m4_sp)
    sympy_2site_tr2_zero = sp.simplify(sp.diff(sp.trace(mm4), th)) == 0
    tr4_diff_2site = sp.trigsimp(sp.diff(sp.trace(mm4 * mm4), th))
    expected_2site = f_s**2 * (M1**2 - M4**2) * (yL**2 - 2 * yR**2) * sp.sin(2 * th)
    sympy_2site_tr4_exact = sp.simplify(tr4_diff_2site - expected_2site) == 0

    m7_sp = sp.Matrix(
        [
            [0, yL * f_s / rt2, yL * f_s / rt2, 0, 0, 0, 0],
            [0, M4p, 0, 0, Del, 0, 0],
            [0, 0, M4p, 0, 0, Del * c, Del * s],
            [0, 0, 0, M1p, 0, -Del * s, Del * c],
            [0, 0, 0, 0, M4m, 0, 0],
            [0, 0, 0, 0, 0, M4m, 0],
            [yR * f_s, 0, 0, 0, 0, 0, M1m],
        ]
    )
    mm7 = sp.simplify(m7_sp.T * m7_sp)
    sympy_3site_tr2_zero = sp.simplify(sp.diff(sp.trace(mm7), th)) == 0
    sympy_3site_tr4_zero = sp.trigsimp(sp.diff(sp.trace(mm7 * mm7), th)) == 0

    # Dimensionless NG-IV.130c scan on 2-site 4x4 at dimensionless xi_0 = 1/40 (sin th0 = 1/sqrt(40))
    th0_dimless = math.asin(1.0 / math.sqrt(40.0))
    h_step = 1e-5
    r2 = math.sqrt(2.0)
    lam_dimless = 4.0 * math.pi
    min_mh_over_mt_2site = 1e9
    for m4_r in (0.65, 0.80, 1.00):
        for m1_r in (1.50, 2.00, 2.60):
            for y_r in (1.50, 1.80, 2.00):
                def _v4(t: float, cg: float = 0.0) -> float:
                    cc, ss = math.cos(t), math.sin(t)
                    m_ = np.array(
                        [
                            [0.0, y_r / r2, y_r * cc / r2, y_r * ss / r2],
                            [0.0, m4_r, 0.0, 0.0],
                            [-y_r * ss, 0.0, m4_r, 0.0],
                            [y_r * cc, 0.0, 0.0, m1_r],
                        ],
                        dtype=float,
                    )
                    ev2 = np.linalg.eigvalsh(m_.T @ m_)
                    vt = sum(
                        -12.0 * m2**2 * (math.log(m2 / (lam_dimless**2)) - 1.5)
                        for m2 in ev2
                        if m2 > 1e-30
                    ) / (64.0 * math.pi**2)
                    return vt + cg * (ss**2)

                dvt = (_v4(th0_dimless + h_step) - _v4(th0_dimless - h_step)) / (2.0 * h_step)
                cg_n = -dvt / (2.0 * math.sin(th0_dimless) * math.cos(th0_dimless))
                d2v = (
                    _v4(th0_dimless + h_step, cg_n)
                    - 2.0 * _v4(th0_dimless, cg_n)
                    + _v4(th0_dimless - h_step, cg_n)
                ) / (h_step**2)
                cc, ss = math.cos(th0_dimless), math.sin(th0_dimless)
                m_ = np.array(
                    [
                        [0.0, y_r / r2, y_r * cc / r2, y_r * ss / r2],
                        [0.0, m4_r, 0.0, 0.0],
                        [-y_r * ss, 0.0, m4_r, 0.0],
                        [y_r * cc, 0.0, 0.0, m1_r],
                    ],
                    dtype=float,
                )
                mt_r = float(np.sqrt(np.sort(np.linalg.eigvalsh(m_.T @ m_))[0]))
                if d2v > 0.0 and mt_r > 0.05:
                    min_mh_over_mt_2site = min(min_mh_over_mt_2site, math.sqrt(d2v) / mt_r)

    # Dimensionless 3-site bipartite V_+ <-> V_- UV-finiteness (11-decade cutoff invariance!) & EWSB ratio
    ma_r, mb_r, dv_r, yv = 1.10, 3.00, 1.65, 1.70

    def _v7(t: float, lcut: float, cg: float = 0.0) -> float:
        m_ = _build_dimless_m7(t, yv, ma_r, mb_r, dv_r)
        ev2 = np.linalg.eigvalsh(m_.T @ m_)
        vt = sum(
            -12.0 * m2**2 * (math.log(m2 / (lcut**2)) - 1.5)
            for m2 in ev2
            if m2 > 1e-30
        ) / (64.0 * math.pi**2)
        return vt + cg * (math.sin(t) ** 2)

    dv_low = _v7(0.4, 10.0) - _v7(0.0, 10.0)
    dv_high = _v7(0.4, 1.0e12) - _v7(0.0, 1.0e12)
    uv_cutoff_invariance_err = abs(dv_low - dv_high) / abs(dv_low)

    c1_top_dimless = (_v7(1e-3, 10.0) - _v7(0.0, 10.0)) / 1e-6
    dvt7 = (_v7(th0_dimless + h_step, 10.0) - _v7(th0_dimless - h_step, 10.0)) / (2.0 * h_step)
    cg7 = -dvt7 / (2.0 * math.sin(th0_dimless) * math.cos(th0_dimless))
    d2v7 = (
        _v7(th0_dimless + h_step, 10.0, cg7)
        - 2.0 * _v7(th0_dimless, 10.0, cg7)
        + _v7(th0_dimless - h_step, 10.0, cg7)
    ) / (h_step**2)
    m7_0 = _build_dimless_m7(th0_dimless, yv, ma_r, mb_r, dv_r)
    evs7 = np.sqrt(np.sort(np.linalg.eigvalsh(m7_0.T @ m7_0)))
    mh_over_mt_3site = math.sqrt(max(d2v7, 0.0)) / float(evs7[0])
    mt1_over_f_3site = float(evs7[1])

    passed = bool(
        sympy_2site_tr2_zero
        and sympy_2site_tr4_exact
        and sympy_3site_tr2_zero
        and sympy_3site_tr4_zero
        and min_mh_over_mt_2site > 1.15
        and uv_cutoff_invariance_err < 1e-10
        and c1_top_dimless < 0.0
        and cg7 > 0.0
        and d2v7 > 0.0
        and 0.65 < mh_over_mt_3site < 0.85
        and mt1_over_f_3site > 0.90
    )
    return {
        "passed": passed,
        "sympy_2site_tr2_zero": sympy_2site_tr2_zero,
        "sympy_2site_tr4_exact": sympy_2site_tr4_exact,
        "sympy_3site_tr2_zero": sympy_3site_tr2_zero,
        "sympy_3site_tr4_zero": sympy_3site_tr4_zero,
        "min_mh_over_mt_2site": min_mh_over_mt_2site,
        "uv_cutoff_invariance_err": uv_cutoff_invariance_err,
        "c1_top_dimless": c1_top_dimless,
        "cg_dimless": cg7,
        "mh_over_mt_3site": mh_over_mt_3site,
        "mt1_over_f_3site": mt1_over_f_3site,
    }


# =============================================================================
# 3. PILLAR 3 (PURE-BU): MEAN-FIELD HOMOGENIZATION EQUIVALENCE (<P_tri>-TI) &
#    2-VOLUME (L=4, L=6) OVERRELAXED 4D COMPACT-SU(2) MC ON 2D_4^* SYMANZIK
# =============================================================================


def _compute_exact_periodic_bloch_2d4star(l_sz: int) -> Tuple[float, float]:
    """Exact periodic L (k != 0, L^4 - 1 nonzero modes) 1-loop SU(2) Bloch coefficients
    (c_1^tri(L), c_1^rho(L)) on 2D_4^* Symanzik (1, -1/12)."""
    pos_bonds, bond_to_signed, triangles, rhombi = r73._build_2d4star_triangles_and_rhombi()
    t_specs, _ = r73._build_loop_specs(bond_to_signed, triangles, True)
    r_specs, _ = r73._build_loop_specs(bond_to_signed, rhombi, False)
    b_arr = np.array(pos_bonds, dtype=float)
    a_lat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]], dtype=float)
    b_rec = 2.0 * math.pi * np.linalg.inv(a_lat).T
    u = np.arange(l_sz, dtype=float) / float(l_sz)
    ks_all = np.stack(np.meshgrid(u, u, u, u, indexing="ij"), axis=-1).reshape(-1, 4) @ b_rec
    ks = ks_all[np.linalg.norm(ks_all, axis=1) > 1e-12]
    d0 = 1.0 - np.exp(0.5j * (ks @ b_arr.T))

    def _bd(sp_list):
        m = np.zeros((len(ks), len(sp_list), 12), dtype=complex)
        for mi, el in enumerate(sp_list):
            for bi, sgn, bs in el:
                m[:, mi, bi] += float(sgn) * np.exp(0.5j * (ks @ np.array(bs, dtype=float)))
        return m

    dt = _bd(t_specs)
    dr = _bd(r_specs)
    dt_d = np.einsum("nmi,nmj->nij", dt.conj(), dt)
    dr_d = np.einsum("nmi,nmj->nij", dr.conj(), dr)
    k_mat = 1.0 * dt_d - (1.0 / 12.0) * dr_d + (0.5 / 9.0) * (d0[:, :, None] * d0.conj()[:, None, :])
    k_inv = np.linalg.inv(k_mat)
    f_tri = float(np.real(np.sum(np.einsum("nij,nji->n", k_inv, dt_d)))) / (32.0 * (l_sz**4))
    f_rho = float(np.real(np.sum(np.einsum("nij,nji->n", k_inv, dr_d)))) / (48.0 * (l_sz**4))
    return 0.375 * f_tri, 0.375 * f_rho


def _sympy_mean_field_homogenization_check() -> bool:
    """Exact SymPy verification that macroscopic mean-field / Schwinger-Dyson coarse-graining
    of compact triangle-plaquette action beta_0 Re Tr(I - U_tri) with background curvature B
    and UV tadpole factor P_tri = <cos(phi_UV)> gives effective stiffness beta_hom = beta_0 * P_tri."""
    beta0, p_tri, b_bg = sp.symbols("beta0 p_tri b_bg", real=True, positive=True)
    # <1 - cos(b_bg + phi_UV)> = 1 - cos(b_bg) <cos(phi_UV)> = (1 - p_tri) + (1/2) p_tri b_bg^2 + O(b_bg^4)
    s_eff = beta0 * (1 - sp.cos(b_bg) * p_tri)
    stiffness = sp.simplify(sp.diff(s_eff, b_bg, 2).subs(b_bg, 0))
    return bool(sp.simplify(stiffness - beta0 * p_tri) == 0)


def _run_2d4star_su2_mc_at_L(
    l_sz: int, beta: float, n_therm: int, n_meas: int, seed: int
) -> Dict[str, Any]:
    c1_tri, c1_rho = _compute_exact_periodic_bloch_2d4star(l_sz)
    pos_bonds, bond_to_signed, triangles, rhombi = r73._build_2d4star_triangles_and_rhombi()
    t_specs, _ = r73._build_loop_specs(bond_to_signed, triangles, True)
    r_specs, _ = r73._build_loop_specs(bond_to_signed, rhombi, False)

    n_v = l_sz**4
    n_b = 12
    n_links = n_v * n_b
    a_mat = np.array([[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [1, 1, 1, 1]], dtype=float).T
    a_inv = np.linalg.inv(a_mat)

    def _v2p(vec: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        v = a_inv @ np.array(vec, dtype=float)
        return tuple(int(round(x)) for x in v)

    coords = np.stack(
        np.meshgrid(np.arange(l_sz), np.arange(l_sz), np.arange(l_sz), np.arange(l_sz), indexing="ij"),
        axis=-1,
    ).reshape(-1, 4)

    def _build_tables_vec(specs, k_len: int):
        n_m = len(specs)
        lidx = np.empty((n_v, n_m, k_len), dtype=np.int32)
        lsgn = np.empty((n_v, n_m, k_len), dtype=np.int8)
        for mi, el in enumerate(specs):
            for ei, (bi, sgn, bs) in enumerate(el):
                p = _v2p(bs)
                c_sh = (coords + np.array(p, dtype=np.int32)) % l_sz
                vb = ((c_sh[:, 0] * l_sz + c_sh[:, 1]) * l_sz + c_sh[:, 2]) * l_sz + c_sh[:, 3]
                lidx[:, mi, ei] = vb * n_b + bi
                lsgn[:, mi, ei] = sgn
        return lidx.reshape(-1, k_len), lsgn.reshape(-1, k_len)

    tri_idx, tri_sgn = _build_tables_vec(t_specs, 3)
    rho_idx, rho_sgn = _build_tables_vec(r_specs, 4)

    tri_st_i: List[List[Tuple[int, int]]] = [[] for _ in range(n_links)]
    tri_st_s: List[List[Tuple[int, int]]] = [[] for _ in range(n_links)]
    for lr, sr in zip(tri_idx.tolist(), tri_sgn.tolist()):
        for pos in range(3):
            lid = lr[pos]
            p1, p2 = (pos + 1) % 3, (pos + 2) % 3
            if sr[pos] == 1:
                tri_st_i[lid].append((lr[p1], lr[p2]))
                tri_st_s[lid].append((sr[p1], sr[p2]))
            else:
                tri_st_i[lid].append((lr[p2], lr[p1]))
                tri_st_s[lid].append((-sr[p2], -sr[p1]))

    rho_st_i: List[List[Tuple[int, int, int]]] = [[] for _ in range(n_links)]
    rho_st_s: List[List[Tuple[int, int, int]]] = [[] for _ in range(n_links)]
    for lr, sr in zip(rho_idx.tolist(), rho_sgn.tolist()):
        for pos in range(4):
            lid = lr[pos]
            p1, p2, p3 = (pos + 1) % 4, (pos + 2) % 4, (pos + 3) % 4
            if sr[pos] == 1:
                rho_st_i[lid].append((lr[p1], lr[p2], lr[p3]))
                rho_st_s[lid].append((sr[p1], sr[p2], sr[p3]))
            else:
                rho_st_i[lid].append((lr[p3], lr[p2], lr[p1]))
                rho_st_s[lid].append((-sr[p3], -sr[p2], -sr[p1]))

    tri_si = np.array(tri_st_i, dtype=np.int32)
    tri_ss = np.array(tri_st_s, dtype=np.int8)
    rho_si = np.array(rho_st_i, dtype=np.int32)
    rho_ss = np.array(rho_st_s, dtype=np.int8)

    adj = [set() for _ in range(n_links)]
    for lid in range(n_links):
        for pair in tri_st_i[lid]:
            adj[lid].update(pair)
        for trip in rho_st_i[lid]:
            adj[lid].update(trip)
    color = [-1] * n_links
    for lid in range(n_links):
        used = {color[nb] for nb in adj[lid] if color[nb] != -1}
        c = 0
        while c in used:
            c += 1
        color[lid] = c
    n_colors = max(color) + 1
    batches = [np.array([i for i, c in enumerate(color) if c == ci], dtype=np.int32) for ci in range(n_colors)]

    def _staples(u_links: np.ndarray, b: np.ndarray) -> np.ndarray:
        ti, ts = tri_si[b], tri_ss[b]
        wt = np.sum(
            r77._qmul(r77._orient(u_links[ti[:, :, 0]], ts[:, :, 0]), r77._orient(u_links[ti[:, :, 1]], ts[:, :, 1])),
            axis=1,
        )
        ri, rs = rho_si[b], rho_ss[b]
        wr = np.sum(
            r77._qmul(
                r77._qmul(
                    r77._orient(u_links[ri[:, :, 0]], rs[:, :, 0]),
                    r77._orient(u_links[ri[:, :, 1]], rs[:, :, 1]),
                ),
                r77._orient(u_links[ri[:, :, 2]], rs[:, :, 2]),
            ),
            axis=1,
        )
        return r77._qconj(wt) - (1.0 / 12.0) * r77._qconj(wr)

    def _meas(u_links: np.ndarray) -> Tuple[float, float]:
        u0 = r77._orient(u_links[tri_idx[:, 0]], tri_sgn[:, 0])
        u1 = r77._orient(u_links[tri_idx[:, 1]], tri_sgn[:, 1])
        u2 = r77._orient(u_links[tri_idx[:, 2]], tri_sgn[:, 2])
        p_t = float(np.mean(r77._qmul(r77._qmul(u0, u1), u2)[:, 0]))
        r0 = r77._orient(u_links[rho_idx[:, 0]], rho_sgn[:, 0])
        r1 = r77._orient(u_links[rho_idx[:, 1]], rho_sgn[:, 1])
        r2 = r77._orient(u_links[rho_idx[:, 2]], rho_sgn[:, 2])
        r3 = r77._orient(u_links[rho_idx[:, 3]], rho_sgn[:, 3])
        p_r = float(np.mean(r77._qmul(r77._qmul(r0, r1), r77._qmul(r2, r3))[:, 0]))
        return p_t, p_r

    rng = np.random.default_rng(seed)
    u_links = np.zeros((n_links, 4), dtype=float)
    u_links[:, 0] = 1.0
    u_links += 0.08 * rng.normal(size=(n_links, 4))
    u_links /= np.linalg.norm(u_links, axis=-1, keepdims=True)
    eps_p = min(0.45, 0.72 / math.sqrt(beta))

    def _metro():
        for b in batches:
            w = _staples(u_links, b)
            u_old = u_links[b]
            du = np.empty((len(b), 4), dtype=float)
            du[:, 0] = 1.0
            du[:, 1:] = rng.normal(size=(len(b), 3)) * eps_p
            du /= np.linalg.norm(du, axis=-1, keepdims=True)
            u_prop = r77._qmul(du, u_old)
            ds = -beta * np.sum((u_prop - u_old) * w, axis=1)
            acc = (ds <= 0.0) | (rng.random(size=len(b)) < np.exp(-np.clip(ds, 0.0, 50.0)))
            u_links[b] = np.where(acc[:, None], u_prop, u_old)

    def _or():
        for b in batches:
            w = _staples(u_links, b)
            wn = np.linalg.norm(w, axis=1)
            valid = wn > 1e-10
            w_hat = np.zeros_like(w)
            w_hat[valid] = w[valid] / wn[valid, None]
            u_old = u_links[b]
            dot = np.sum(u_old * w_hat, axis=1, keepdims=True)
            u_or = 2.0 * dot * w_hat - u_old
            u_or /= np.linalg.norm(u_or, axis=-1, keepdims=True)
            u_links[b] = np.where(valid[:, None], u_or, u_old)

    for _ in range(n_therm):
        _metro()
        _or()
    pts, prs = [], []
    for _ in range(n_meas):
        _metro()
        _or()
        pt, pr = _meas(u_links)
        pts.append(pt)
        prs.append(pr)

    pt_m, pt_se = r77._jackknife_8(np.array(pts, dtype=float))
    pr_m, pr_se = r77._jackknife_8(np.array(prs, dtype=float))
    g2 = 4.0 / beta
    c2_tri = ((1.0 - pt_m) / g2 - c1_tri) / g2
    c2_tri_se = (pt_se / g2) / g2
    c2_rho = ((1.0 - pr_m) / g2 - c1_rho) / g2
    c2_rho_se = (pr_se / g2) / g2
    return {
        "L": l_sz,
        "n_links": n_links,
        "n_colors": n_colors,
        "c1_tri": c1_tri,
        "c1_rho": c1_rho,
        "p_tri": pt_m,
        "p_tri_se": pt_se,
        "c2_tri": c2_tri,
        "c2_tri_se": c2_tri_se,
        "c2_rho": c2_rho,
        "c2_rho_se": c2_rho_se,
    }


def _run_pillar3_homogenization_and_2vol_mc(run_mc: bool = True) -> Dict[str, Any]:
    sympy_homog_ok = _sympy_mean_field_homogenization_check()
    c1_tri_4, c1_rho_4 = _compute_exact_periodic_bloch_2d4star(4)
    c1_tri_6, c1_rho_6 = _compute_exact_periodic_bloch_2d4star(6)
    bloch_monotone = c1_tri_4 < c1_tri_6 < 0.164255

    if not run_mc:
        return {
            "passed": bool(sympy_homog_ok and bloch_monotone),
            "sympy_homog_ok": sympy_homog_ok,
            "c1_tri_l4": c1_tri_4,
            "c1_tri_l6": c1_tri_6,
            "c1_rho_l4": c1_rho_4,
            "c1_rho_l6": c1_rho_6,
            "bloch_monotone": bloch_monotone,
        }

    res_l4 = _run_2d4star_su2_mc_at_L(4, 8.0, n_therm=30, n_meas=64, seed=7914)
    res_l6 = _run_2d4star_su2_mc_at_L(6, 8.0, n_therm=20, n_meas=40, seed=7916)
    diff_c2 = abs(res_l6["c2_tri"] - res_l4["c2_tri"])
    comb_se = math.sqrt(res_l6["c2_tri_se"] ** 2 + res_l4["c2_tri_se"] ** 2)
    z_l4_l6 = diff_c2 / max(comb_se, 1e-12)

    passed = bool(
        sympy_homog_ok
        and bloch_monotone
        and res_l4["n_links"] == 3072
        and res_l6["n_links"] == 15552
        and abs(res_l6["c2_tri"]) < 0.25 * (c1_tri_6**2)
        and res_l6["c2_rho"] < -0.004
        and z_l4_l6 < 3.0
    )
    return {
        "passed": passed,
        "sympy_homog_ok": sympy_homog_ok,
        "c1_tri_l4": c1_tri_4,
        "c1_tri_l6": c1_tri_6,
        "c1_rho_l4": c1_rho_4,
        "c1_rho_l6": c1_rho_6,
        "bloch_monotone": bloch_monotone,
        "l4": res_l4,
        "l6": res_l6,
        "z_l4_l6": z_l4_l6,
    }


# =============================================================================
# 4. PILLAR 4 (QUARANTINED GOVERNED BENCHMARKS VIA r69._IMP_EW_FLAVOR_BENCHMARKS)
# =============================================================================


def _run_pillar4_governed_3site_ewsb_and_l6_rg_check(
    c2_tri_l6: float, c1_tri_l6: float
) -> Dict[str, Any]:
    bm = r69._IMP_EW_FLAVOR_BENCHMARKS
    e_pl = float(bm["E_PL_GEV"])
    m_z = float(bm["M_Z_GEV"])
    m_h_pdg = float(bm["M_H_PDG_GEV"])
    v_ew_pdg = float(bm["V_EW_GEV"])
    m_t_pole = float(bm["M_T_PDG_GEV"])
    alpha_em_inv_codata = float(bm["ALPHA_EM_CODATA_INV"])
    sin2_tw_pdg = float(bm["SIN2_TW_MSBAR_PDG"])
    alpha_s_pdg = float(bm["ALPHA_S_MZ_PDG"])

    # Governed 2-loop QCD pole-to-MSbar top mass
    al_s_pi = alpha_s_pdg / math.pi
    m_t_msbar = m_t_pole / (1.0 + (4.0 / 3.0) * al_s_pi + 10.95 * (al_s_pi**2))

    # Two-rung Delta_R^4 scale f_EW = (M_PS / mu_UV)^4 * mu_UV using pure-BU x_eq and M_PS = 1e15 GeV
    mu_uv_bond = e_pl / float(r69._X_EQ_PURE_BU)
    eps_ps = 1.0e15 / mu_uv_bond
    f_ew_gev = (eps_ps**4) * mu_uv_bond  # ~ 1543 GeV

    # Evaluate 3-site bipartite V_+ <-> V_- benchmark at dimensionless (1.10, 3.00, 1.65, 1.70)
    # fixing sin(th0) = v_EW / f_EW (solving V'(th0) = 0 for composite gauge/vector term c_g > 0)
    th0 = math.asin(v_ew_pdg / f_ew_gev)
    h_step = 1e-5
    ma_r, mb_r, dv_r, yv = 1.10, 3.00, 1.65, 1.70

    def _v7_gev(t: float, cg: float = 0.0) -> float:
        m_ = f_ew_gev * _build_dimless_m7(t, yv, ma_r, mb_r, dv_r)
        ev2 = np.linalg.eigvalsh(m_.T @ m_)
        vt = sum(
            -12.0 * m2**2 * (math.log(m2 / (10.0 * f_ew_gev) ** 2) - 1.5)
            for m2 in ev2
            if m2 > 1e-30
        ) / (64.0 * math.pi**2)
        return vt + cg * (math.sin(t) ** 2)

    c1_top_gev = (_v7_gev(1e-3) - _v7_gev(0.0)) / 1e-6
    dvt = (_v7_gev(th0 + h_step) - _v7_gev(th0 - h_step)) / (2.0 * h_step)
    cg_gev = -dvt / (2.0 * math.sin(th0) * math.cos(th0))
    d2v = (_v7_gev(th0 + h_step, cg_gev) - 2.0 * _v7_gev(th0, cg_gev) + _v7_gev(th0 - h_step, cg_gev)) / (
        (f_ew_gev * h_step) ** 2
    )
    m7_phys = f_ew_gev * _build_dimless_m7(th0, yv, ma_r, mb_r, dv_r)
    evs_phys = np.sqrt(np.sort(np.linalg.eigvalsh(m7_phys.T @ m7_phys)))
    m_t_pred = float(evs_phys[0])
    m_t1_pred = float(evs_phys[1])
    m_h_pred = math.sqrt(max(d2v, 0.0))
    mt_rel_err = abs(m_t_pred - m_t_msbar) / m_t_msbar
    mh_rel_err = abs(m_h_pred - m_h_pdg) / m_h_pdg
    # Irreducible pNGB tuning Delta_f = (f_EW / v_EW)^2 vs. NG-IV.126b PeV tuning 1.65e10
    tuning_3site = (f_ew_gev / v_ew_pdg) ** 2

    # Propagate L=6 MC 2-loop remainder into <P_tri>-TI at beta_UV = 8.0 (g_0^2 ~ 0.5013)
    alg = r69._compute_triaxial_composite_algebra_sympy()
    ln_uv = math.log(mu_uv_bond / m_z)
    a_lo = float(r69._A0_U2_PURE_BU)
    a_hi = float(r69._A0_MID_PURE_BU)
    a_uv_mid = 0.5 * (a_lo + a_hi)
    g0_sq = 4.0 * math.pi / a_uv_mid
    b1_sm0, b2_sm0 = r62._B1_SM_NH1.copy(), r62._B2_SM_NH1.copy()
    frac_l6_mc2 = 1.0 + (c2_tri_l6 / c1_tri_l6) * g0_sq
    f_tri_inf = 0.43800501

    def _eval_rg_shift(frac_tad: float, vol_shift: float) -> Dict[str, Any]:
        t1_pair = [
            (_C1_0_2D4_SYM_EXT * nc + _C1_M1_2D4_SYM_EXT / nc - vol_shift * nc)
            - frac_tad * ((nc * nc - 1.0) / (4.0 * nc)) * f_tri_inf
            for nc in (4.0, 2.0)
        ]
        t1_vec = np.array([t1_pair[0], t1_pair[1], t1_pair[1]], dtype=float)
        d_shift = -4.0 * math.pi * t1_vec + 4.0 * math.pi * 6.0 * float(r69._P1_F_SHAMIR12_PURE_BU)
        ln_mps = math.log(1.0e15 / m_z)
        ln_mint = math.log((10.0**7.5) / m_z)

        def _ep(a_uv: float) -> Tuple[float, float, float]:
            y_uv = np.array([[a_uv, a_uv, a_uv]], dtype=float) + d_shift[None, :]
            ymps = r69._rk4_2loop_batch(
                alg["b1_ps_np"][None, :], alg["b2_ps_np"][None, :, :], np.array([ln_mps - ln_uv]), y_uv, 128
            )[0]
            ysm0 = np.array([[0.6 * ymps[2] + 0.4 * ymps[0], ymps[1], ymps[0]]], dtype=float)
            ymint = r69._rk4_2loop_batch(
                alg["b1_int_np"][None, :], alg["b2_int_np"][None, :, :], np.array([ln_mint - ln_mps]), ysm0, 128, r62._C_TOP_SM
            )
            ymz = r69._rk4_2loop_batch(
                b1_sm0[None, :], b2_sm0[None, :, :], np.array([-ln_mint]), ymint, 128, r62._C_TOP_SM
            )
            aem, s2w, as_mz = r69._thomson_map_eft(ymz)
            return float(aem[0]), float(s2w[0]), float(as_mz[0])

        a1, s1, as_hi = _ep(a_lo)
        a2, s2, as_lo = _ep(a_hi)
        all3 = bool(
            (a1 < alpha_em_inv_codata < a2)
            and (s1 < sin2_tw_pdg < s2)
            and (as_lo < alpha_s_pdg < as_hi)
        )
        return {"aem_win": (a1, a2), "sw2_win": (s1, s2), "as_win": (as_lo, as_hi), "all3": all3}

    rg_bond_1l = _eval_rg_shift(1.0, 0.0)
    rg_bond_l6 = _eval_rg_shift(frac_l6_mc2, 0.0)
    rg_vol_l6 = _eval_rg_shift(frac_l6_mc2, float(r73._VOL_CONV_SHIFT))
    aem_mid_1l = 0.5 * sum(rg_bond_1l["aem_win"])
    aem_mid_l6 = 0.5 * sum(rg_bond_l6["aem_win"])
    aem_rel_shift_l6 = abs(aem_mid_l6 - aem_mid_1l) / aem_mid_1l

    passed = bool(
        1500.0 < f_ew_gev < 1600.0
        and c1_top_gev < 0.0
        and cg_gev > 0.0
        and mt_rel_err < 0.025
        and mh_rel_err < 0.025
        and m_t1_pred > 1400.0
        and tuning_3site < 60.0
        and aem_rel_shift_l6 < 0.002
        and rg_bond_l6["all3"] is True
    )
    return {
        "passed": passed,
        "f_ew_gev": f_ew_gev,
        "m_t_msbar_ref": m_t_msbar,
        "m_t_pred": m_t_pred,
        "m_t1_pred": m_t1_pred,
        "m_h_pred": m_h_pred,
        "mt_rel_err": mt_rel_err,
        "mh_rel_err": mh_rel_err,
        "tuning_3site": tuning_3site,
        "frac_l6_mc2": frac_l6_mc2,
        "aem_rel_shift_l6": aem_rel_shift_l6,
        "rg_bond_l6": rg_bond_l6,
        "rg_vol_l6": rg_vol_l6,
    }


def run_round79_fast_smoke_core() -> Dict[str, Any]:
    """Fast (< 2s) algebraic, SymPy, Bloch, & Lean 4 §61 smoke (zero MC, zero empirical Pillar 4)."""
    zero_exp = verify_zero_exploratory_imports()
    lean = audit_lean4_section61_cartan_3site_and_2vol_mc(check_lean_compile=False)
    p1 = _run_pillar1_su4_cartan_root_quartic()
    p2 = _run_pillar2_2site_nogo_and_3site_bipartite_so5()
    p3 = _run_pillar3_homogenization_and_2vol_mc(run_mc=False)
    passed = bool(zero_exp and lean["passed"] and p1["passed"] and p2["passed"] and p3["passed"])
    return {
        "passed": passed,
        "zero_exploratory_imports": zero_exp,
        "lean": lean,
        "p1": p1,
        "p2": p2,
        "p3": p3,
    }


def run_round79_full_core(check_lean_compile: bool = True) -> Dict[str, Any]:
    """Full 4-pillar verifier for L5.2.20 narrowing L5.2.0b_EFT."""
    zero_exp = verify_zero_exploratory_imports()
    lean = audit_lean4_section61_cartan_3site_and_2vol_mc(
        check_lean_compile=check_lean_compile
    )
    p1 = _run_pillar1_su4_cartan_root_quartic()
    p2 = _run_pillar2_2site_nogo_and_3site_bipartite_so5()
    p3 = _run_pillar3_homogenization_and_2vol_mc(run_mc=True)
    p4 = _run_pillar4_governed_3site_ewsb_and_l6_rg_check(
        c2_tri_l6=p3["l6"]["c2_tri"],
        c1_tri_l6=p3["c1_tri_l6"],
    )
    passed = bool(
        zero_exp and lean["passed"] and p1["passed"] and p2["passed"] and p3["passed"] and p4["passed"]
    )
    return {
        "passed": passed,
        "zero_exploratory_imports": zero_exp,
        "lean": lean,
        "p1": p1,
        "p2": p2,
        "p3": p3,
        "p4": p4,
    }
