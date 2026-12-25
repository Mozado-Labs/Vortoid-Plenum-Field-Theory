r"""VPFT Wave 8 Stage 1 / Round 68 Core Verifier:
Pure Bottom-Up 4D 24-Cell Alexander-McTague Spacetime Crystallization (`NG-IV.123a`),
2-Step Leapfrog Dimer-Block OS Dichotomy (`NG-IV.123b`), Curved Schwarzschild Redshift
Lapse Lock (`rf* -> 1`), Euclidean-to-Lorentzian 1-Tick Transfer Unitarity (`L4.4.11`),
& Native `2D_4^*` Pure-Gauge DEC Tadpoles (`NG-IV.123c(i)`), Exact `L_s = 12` Shamir
Fermion MSbar Matching (`p_1^(f,Shamir,Ls=12) = -0.003639`), and `16`-Weyl Trace /
`Phi_S9_mirror` Branching (`L5.2.14`, `NG-IV.123c(ii)`, Core Lean 4 §50).
======================================================================================
Standalone production module (not eagerly imported in `pft5/__init__.py`, zero `exp_*`
imports, and 100% pure bottom-up: ZERO empirical CODATA/PDG/GeV constants anywhere).
"""
from __future__ import annotations

import ast
import math
import re
import os
import shutil
import subprocess
from itertools import combinations, product
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import sympy as sp

from pft5 import (
    _round20_dewitt_chiral_ctau_shamir_os_and_overlap_qed as r20,
    _round50_alpha_em_chiral_pati_salam_sphaleron_flavor_and_fcnc_closures as r50,
    _round61_conservative_floquet_nogo_zeroproxy_offunity_ctau_unquenched_b4_mc_and_4aether as r61,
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
LEAN4_R68_DECL = (
    "four_dim_24cell_triad_selection_shamir_luscher_positivity_and_plaquette_trace_witness_identities"
)

# Exact pure-BU mathematical reference constants from L5.2.12 / L5.2.13 (zero empirical inputs)
_I_TAD_Z4_EXACT = 0.1549333902310602
_I_TAD_SYM_REF = 0.0915655
_P1_F_Z4_WILSON_REF = 0.006696
_P1_F_2D4_WILSON_REF = 0.003467


# =============================================================================
# 0. AST Import Guard & Core Lean 4 Section 50 Audit
# =============================================================================


def verify_zero_exploratory_imports() -> bool:
    """AST-verify that this pure-BU module has zero imports from exp_* or scratchpad."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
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
    return True


def _strip_lean_comments(text: str) -> str:
    text = re.sub(r"/-.*?-/", "", text, flags=re.S)
    text = re.sub(r"--[^\n]*", "", text)
    return text


def audit_lean4_section50_4d_24cell_shamir_matching(
    check_lean_compile: bool = False,
) -> Dict[str, Any]:
    """Verify Core Lean 4 §50 theorem presence, axiom count >= 52, zero sorry/choice/quot."""
    src = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    no_comments = _strip_lean_comments(src)
    decl_present = f"theorem {LEAN4_R68_DECL}" in no_comments
    print_present = f"#print axioms {LEAN4_R68_DECL}" in no_comments
    zero_sorry = re.search(r"\bsorry\b", no_comments) is None
    zero_admit = re.search(r"\badmit\b", no_comments) is None
    zero_choice = re.search(r"\bClassical\.choice\b", no_comments) is None
    zero_quot = re.search(r"\bQuot\.sound\b", no_comments) is None
    axiom_print_count = len(re.findall(r"^#print axioms\s+", no_comments, flags=re.M))

    lean_compiled = False
    lean_propext_only = False
    if check_lean_compile:
        if not LEAN4_BIN.exists():
            raise FileNotFoundError(f"Lean 4 binary missing at {LEAN4_BIN}")
        proc = subprocess.run(
            [str(LEAN4_BIN), str(VPFT_CORE_LEAN)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        lean_compiled = proc.returncode == 0 and proc.stderr.strip() == ""
        out = proc.stdout.replace("\r\n", "\n")
        decl_blocks = re.findall(
            r"(?m)^'[^'\n]+'\s+(?:depends on axioms:\s*\[[^\]]*\]|does not depend on any axioms)",
            out,
        )
        m_ax = re.search(
            rf"'{re.escape(LEAN4_R68_DECL)}'\s+depends on axioms:\s*\[([^\]]*)\]",
            out,
        )
        ax_set = {tok.strip() for tok in m_ax.group(1).split(",") if tok.strip()} if m_ax else set()
        lean_propext_only = (
            lean_compiled
            and len(decl_blocks) == axiom_print_count
            and m_ax is not None
            and ax_set == {"propext"}
            and ("sorryAx" not in out and "Classical.choice" not in out)
        )

    passed = bool(
        decl_present
        and print_present
        and zero_sorry
        and zero_admit
        and zero_choice
        and zero_quot
        and axiom_print_count >= 52
        and (not check_lean_compile or (lean_compiled and lean_propext_only))
    )
    return {
        "passed": passed,
        "lean_decl_present": decl_present,
        "lean_zero_sorry": zero_sorry,
        "lean_axiom_print_count": axiom_print_count,
        "lean_compiled": lean_compiled,
        "lean_propext_only": lean_propext_only,
    }


# =============================================================================
# 1. EXACT SYMPY ALGEBRAIC KERNELS (USED IN FAST SMOKE + FULL PILLARS)
# =============================================================================


def _landau_triad_quartic_exact(vecs: List[Tuple[sp.Expr, ...]], name: str) -> Dict[str, Any]:
    """Compute exact SymPy rational Alexander-McTague Landau mode coefficients
    (N_vec, N_ord_triads, N_unord_triads, N_ord_quads, c_3^2, c_4, c_3^2 / c_4)
    matching L1.1.4's convention c_3^2 = N_ord_triads^2 / N^3, c_4 = N_ord_quads / N^2.
    """
    n_v = len(vecs)
    v_float = [tuple(round(float(x.evalf()), 10) for x in v) for v in vecs]
    v_map = {vf: i for i, vf in enumerate(v_float)}

    n_ord_triads = 0
    for i in range(n_v):
        vi = v_float[i]
        for j in range(n_v):
            vj = v_float[j]
            need = tuple(round(-(vi[d] + vj[d]), 10) for d in range(len(vi)))
            if need in v_map:
                k = v_map[need]
                if all(sp.simplify(vecs[i][d] + vecs[j][d] + vecs[k][d]) == 0 for d in range(len(vi))):
                    n_ord_triads += 1

    pair_sums: Dict[Tuple[float, ...], int] = {}
    for i in range(n_v):
        vi = v_float[i]
        for j in range(n_v):
            vj = v_float[j]
            ps = tuple(round(vi[d] + vj[d], 10) for d in range(len(vi)))
            pair_sums[ps] = pair_sums.get(ps, 0) + 1
    n_ord_quads = 0
    for ps, cnt in pair_sums.items():
        neg_ps = tuple(round(-x, 10) for x in ps)
        if neg_ps in pair_sums:
            n_ord_quads += cnt * pair_sums[neg_ps]

    c3_sq = sp.Rational(n_ord_triads**2, n_v**3)
    c4 = sp.Rational(n_ord_quads, n_v**2)
    ratio = sp.Rational(c3_sq, c4) if c4 != 0 else sp.Integer(0)
    return {
        "name": name,
        "N_vec": n_v,
        "N_ord_triads": n_ord_triads,
        "N_unord_triads": n_ord_triads // 6,
        "N_ord_quads": n_ord_quads,
        "c3_sq": str(c3_sq),
        "c4": str(c4),
        "c3_sq_over_c4": str(ratio),
        "c3_sq_over_c4_float": float(ratio),
    }


def _compute_4d_alexander_mctague_sympy_table() -> Dict[str, Dict[str, Any]]:
    """Compute exact SymPy rational Alexander-McTague Landau ratios across 3D BCC control
    and all 4D candidate crystal stars (Z^4, BCC x Z_T prism, A_4, D_4 / 2D_4^* 24-cell)."""
    inv_rt2 = 1 / sp.sqrt(2)
    bcc_3d: List[Tuple[sp.Expr, ...]] = []
    for a, b in combinations(range(3), 2):
        for sa in (-1, 1):
            for sb in (-1, 1):
                v = [sp.Integer(0)] * 3
                v[a] = sa * inv_rt2
                v[b] = sb * inv_rt2
                bcc_3d.append(tuple(v))

    z4_star: List[Tuple[sp.Expr, ...]] = []
    for mu in range(4):
        for s in (-1, 1):
            v = [sp.Integer(0)] * 4
            v[mu] = sp.Integer(s)
            z4_star.append(tuple(v))

    prism_star: List[Tuple[sp.Expr, ...]] = [
        (sp.Integer(0), v[0], v[1], v[2]) for v in bcc_3d
    ] + [
        (sp.Integer(1), sp.Integer(0), sp.Integer(0), sp.Integer(0)),
        (sp.Integer(-1), sp.Integer(0), sp.Integer(0), sp.Integer(0)),
    ]

    a4_star_5d: List[Tuple[sp.Expr, ...]] = []
    for i in range(5):
        for j in range(5):
            if i == j:
                continue
            v = [sp.Integer(0)] * 5
            v[i] = inv_rt2
            v[j] = -inv_rt2
            a4_star_5d.append(tuple(v))

    d4_star: List[Tuple[sp.Expr, ...]] = []
    for a, b in combinations(range(4), 2):
        for sa in (-1, 1):
            for sb in (-1, 1):
                v = [sp.Integer(0)] * 4
                v[a] = sa * inv_rt2
                v[b] = sb * inv_rt2
                d4_star.append(tuple(v))

    f4_24cell_star: List[Tuple[sp.Expr, ...]] = list(z4_star)
    half = sp.Rational(1, 2)
    for signs in product((-1, 1), repeat=4):
        f4_24cell_star.append(tuple(s * half for s in signs))

    rows = [
        _landau_triad_quartic_exact(bcc_3d, "3D_BCC_12star"),
        _landau_triad_quartic_exact(z4_star, "4D_Z4_8star"),
        _landau_triad_quartic_exact(prism_star, "4D_BCCxZT_prism_14star"),
        _landau_triad_quartic_exact(a4_star_5d, "4D_A4_20star"),
        _landau_triad_quartic_exact(d4_star, "4D_D4_24cell_24star"),
        _landau_triad_quartic_exact(f4_24cell_star, "4D_2D4star_24cell_F4_24star"),
    ]
    return {r["name"]: r for r in rows}


def _compute_sympy_trace_and_phi_s9_branching() -> Dict[str, Any]:
    """Exact SymPy verification of:
      (1) 16-Weyl Pati-Salam trace equality Tr_{16}(T^2) = (2, 2, 2) (1:1:1, sin^2 = 3/8)
          and k-invariance of the pure-SM 1-loop desert coupling-difference ratio 218/115 != 7/5
          under arbitrary overall trace rescaling a_uv -> k * a_uv (sealing NG-IV.123c(ii));
      (2) Exact Casimir branching 10_{SO(10)} (Phi_S9_mirror) === (6,1,1) (+) (1,2,2).
    """
    # 1. 16-Weyl Pati-Salam Dynkin traces: (4,2,1) + (4bar,1,2)
    # T(4) = 1/2, T(2) = 1/2 => Tr_16(T_SU4^2) = 2*(1/2) + 2*(1/2) = 2,
    # Tr_16(T_SU2L^2) = 4*(1/2) = 2, Tr_16(T_SU2R^2) = 4*(1/2) = 2.
    tr_su4 = sp.Integer(2) * sp.Rational(1, 2) + sp.Integer(2) * sp.Rational(1, 2)
    tr_su2l = sp.Integer(4) * sp.Rational(1, 2)
    tr_su2r = sp.Integer(4) * sp.Rational(1, 2)
    # Hypercharge Y = T_3R + (B-L)/2 on one 16-Weyl generation:
    # Q_L(3,2,+1/6), L_L(1,2,-1/2), u_R^c(3bar,1,-2/3), d_R^c(3bar,1,+1/3), e_R^c(1,1,+1), nu_R^c(1,1,0)
    tr_t3l_sq = sp.Integer(3) * (sp.Rational(1, 4) + sp.Rational(1, 4)) + sp.Integer(1) * (
        sp.Rational(1, 4) + sp.Rational(1, 4)
    )
    tr_q_sq = (
        sp.Integer(3) * (sp.Rational(4, 9) + sp.Rational(1, 9))
        + sp.Integer(1) * (sp.Integer(1) + sp.Integer(0))
        + sp.Integer(3) * (sp.Rational(4, 9) + sp.Rational(1, 9))
        + sp.Integer(1) * (sp.Integer(1) + sp.Integer(0))
    )
    sin2_tw_exact = sp.simplify(tr_t3l_sq / tr_q_sq)

    # Dimensionless 1-loop pure-SM desert ratio k-invariance under a_uv -> k * a_uv (NG-IV.123c(ii)):
    k_sym, a_uv_sym, dt_sym = sp.symbols("k_tr a_uv dt", positive=True)
    b1_sm = sp.Rational(41, 10)
    b2_sm = sp.Rational(-19, 6)
    b3_sm = sp.Integer(-7)
    a1_ir = k_sym * a_uv_sym + b1_sm * dt_sym / (2 * sp.pi)
    a2_ir = k_sym * a_uv_sym + b2_sm * dt_sym / (2 * sp.pi)
    a3_ir = k_sym * a_uv_sym + b3_sm * dt_sym / (2 * sp.pi)
    ratio_sm = sp.simplify((a1_ir - a2_ir) / (a2_ir - a3_ir))
    k_deriv_zero = sp.simplify(sp.diff(ratio_sm, k_sym)) == 0
    # Contrast with canonical SU(5)/SM 1-loop MSSM ratio (33/5 - 1)/(1 - (-3)) = (28/5)/4 = 7/5:
    ratio_sm_exact_ok = (ratio_sm == sp.Rational(218, 115)) and (ratio_sm != sp.Rational(7, 5))

    # 2. Exact SymPy SO(10) -> so(6) (+) so(4) ~= su(4)_c (+) su(2)_L (+) su(2)_R Casimir branching of Phi_S9_mirror
    def _so10_gen(a: int, b: int) -> sp.Matrix:
        m = sp.zeros(10, 10)
        m[a, b] = -sp.I
        m[b, a] = sp.I
        return m

    so6_gens = [_so10_gen(i, j) for i in range(6) for j in range(i + 1, 6)]
    c2_so6 = sum((g * g for g in so6_gens), sp.zeros(10, 10))
    l1 = sp.Rational(1, 2) * (_so10_gen(6, 7) + _so10_gen(8, 9))
    l2 = sp.Rational(1, 2) * (_so10_gen(6, 8) - _so10_gen(7, 9))
    l3 = sp.Rational(1, 2) * (_so10_gen(6, 9) + _so10_gen(7, 8))
    r1 = sp.Rational(1, 2) * (_so10_gen(6, 7) - _so10_gen(8, 9))
    r2 = sp.Rational(1, 2) * (_so10_gen(6, 8) + _so10_gen(7, 9))
    r3 = sp.Rational(1, 2) * (_so10_gen(6, 9) - _so10_gen(7, 8))
    c2_su2l = l1 * l1 + l2 * l2 + l3 * l3
    c2_su2r = r1 * r1 + r2 * r2 + r3 * r3
    comm_lr_zero = all((lg * rg - rg * lg) == sp.zeros(10, 10) for lg in (l1, l2, l3) for rg in (r1, r2, r3))
    diag_so6 = [c2_so6[i, i] for i in range(10)]
    diag_l = [c2_su2l[i, i] for i in range(10)]
    diag_r = [c2_su2r[i, i] for i in range(10)]
    phi_s9_branching_exact = bool(
        comm_lr_zero
        and c2_so6.is_diagonal()
        and c2_su2l.is_diagonal()
        and c2_su2r.is_diagonal()
        and diag_so6 == [5] * 6 + [0] * 4
        and diag_l == [0] * 6 + [sp.Rational(3, 4)] * 4
        and diag_r == [0] * 6 + [sp.Rational(3, 4)] * 4
    )

    # 3. Exact SymPy (P2) Mandelstam-Tamm / Margolus-Levitin orthogonality bound
    om, tau_s = sp.symbols("Omega_0 tau", positive=True)
    overlap_sq = sp.cos(om * tau_s / 2) ** 2
    first_zero = sp.pi / om
    ml_zero_exact = sp.simplify(overlap_sq.subs(tau_s, first_zero)) == 0

    return {
        "tr16_equal_222": (tr_su4 == 2 and tr_su2l == 2 and tr_su2r == 2),
        "sin2_tw_exact": str(sin2_tw_exact),
        "desert_ratio_sm": str(ratio_sm),
        "desert_ratio_k_invariant": bool(k_deriv_zero and ratio_sm_exact_ok),
        "phi_s9_branching_exact": phi_s9_branching_exact,
        "phi_s9_comm_lr_zero": comm_lr_zero,
        "ml_first_zero": str(first_zero),
        "ml_zero_exact": bool(ml_zero_exact),
    }


def run_round68_fast_smoke_core() -> Dict[str, Any]:
    """Fast unmarked smoke check (< 1.5s): AST guard, Core Lean 4 §50 presence,
    exact SymPy 4D Alexander-McTague 64/141 dominance, (P2) ML bound, 16-Weyl 1:1:1
    trace k-invariance, and Phi_S9_mirror (6,1,1)+(1,2,2) Casimir branching."""
    verify_zero_exploratory_imports()
    lean = audit_lean4_section50_4d_24cell_shamir_matching(check_lean_compile=False)
    stars = _compute_4d_alexander_mctague_sympy_table()
    alg = _compute_sympy_trace_and_phi_s9_branching()

    ordering_exact = bool(
        stars["4D_2D4star_24cell_F4_24star"]["c3_sq_over_c4"] == "64/141"
        and stars["4D_D4_24cell_24star"]["c3_sq_over_c4"] == "64/141"
        and stars["4D_A4_20star"]["c3_sq_over_c4"] == "12/31"
        and stars["3D_BCC_12star"]["c3_sq_over_c4"] == "16/45"
        and stars["4D_BCCxZT_prism_14star"]["c3_sq_over_c4"] == "192/805"
        and stars["4D_Z4_8star"]["c3_sq_over_c4"] == "0"
        and (
            stars["4D_2D4star_24cell_F4_24star"]["c3_sq_over_c4_float"]
            > stars["4D_A4_20star"]["c3_sq_over_c4_float"]
            > stars["3D_BCC_12star"]["c3_sq_over_c4_float"]
            > stars["4D_BCCxZT_prism_14star"]["c3_sq_over_c4_float"]
            > stars["4D_Z4_8star"]["c3_sq_over_c4_float"]
        )
    )
    passed = bool(
        lean["passed"]
        and ordering_exact
        and alg["tr16_equal_222"]
        and alg["sin2_tw_exact"] == "3/8"
        and alg["desert_ratio_k_invariant"]
        and alg["phi_s9_branching_exact"]
        and alg["ml_zero_exact"]
    )
    return {
        "passed_all_assertions": passed,
        "lean_decl_present": lean["lean_decl_present"],
        "lean_zero_sorry": lean["lean_zero_sorry"],
        "lean_axiom_print_count": lean["lean_axiom_print_count"],
        "ordering_exact": ordering_exact,
        "ratio_24cell": stars["4D_2D4star_24cell_F4_24star"]["c3_sq_over_c4"],
        "ratio_a4": stars["4D_A4_20star"]["c3_sq_over_c4"],
        "ratio_bcc3d": stars["3D_BCC_12star"]["c3_sq_over_c4"],
        "ratio_prism": stars["4D_BCCxZT_prism_14star"]["c3_sq_over_c4"],
        "ratio_z4": stars["4D_Z4_8star"]["c3_sq_over_c4"],
        "tr16_equal_222": alg["tr16_equal_222"],
        "sin2_tw_exact": alg["sin2_tw_exact"],
        "desert_ratio_sm": alg["desert_ratio_sm"],
        "desert_ratio_k_invariant": alg["desert_ratio_k_invariant"],
        "phi_s9_branching_exact": alg["phi_s9_branching_exact"],
        "ml_first_zero": alg["ml_first_zero"],
    }


# =============================================================================
# 2. PILLAR 1 (L4.4.11 Part 1): 4D ALEXANDER-MCTAGUE & 4D SWIFT-HOHENBERG PDE
# =============================================================================


def _run_4d_swift_hohenberg_evolve(
    n_grid: int,
    psi_init: np.ndarray,
    dt: float,
    n_steps: int,
    w3: float,
    tau_eff: float = 0.05,
    k_star2: float = 4.0,
) -> Tuple[np.ndarray, List[float]]:
    freqs = np.fft.fftfreq(n_grid) * n_grid
    n0, n1, n2, n3 = np.meshgrid(freqs, freqs, freqs, freqs, indexing="ij")
    n_sq = n0**2 + n1**2 + n2**2 + n3**2
    lin_op = tau_eff + ((n_sq - k_star2) ** 2)
    denom = 1.0 + dt * lin_op
    k_cut = n_grid // 3
    dealias = (
        (np.abs(n0) <= k_cut)
        & (np.abs(n1) <= k_cut)
        & (np.abs(n2) <= k_cut)
        & (np.abs(n3) <= k_cut)
    )

    def _fe(field: np.ndarray) -> float:
        fh = np.fft.fftn(field) / float(field.size)
        e_lin = 0.5 * float(np.sum(lin_op * (np.abs(fh) ** 2)))
        e_nl = float(np.mean(-(w3 / 3.0) * (field**3) + 0.25 * (field**4)))
        return e_lin + e_nl

    psi = psi_init.copy()
    psi -= np.mean(psi)
    hist = [_fe(psi)]
    check_steps = {n_steps // 4, n_steps // 2, (3 * n_steps) // 4, n_steps}
    for step in range(1, n_steps + 1):
        nonlin = w3 * (psi**2) - (psi**3)
        nonlin -= np.mean(nonlin)
        psi_h = (np.fft.fftn(psi) + dt * (np.fft.fftn(nonlin) * dealias)) / denom
        psi_h[0, 0, 0, 0] = 0.0
        psi = np.fft.ifftn(psi_h).real
        if step in check_steps:
            hist.append(_fe(psi))
    return psi, hist


def _run_pillar1_4d_alexander_mctague_and_pde() -> Dict[str, Any]:
    stars = _compute_4d_alexander_mctague_sympy_table()

    # 1. 3-step dt-halving convergence verification on 12^4 over fixed physical horizon T = 4.0
    rng_12 = np.random.default_rng(6812)
    psi0_12 = 0.15 * rng_12.standard_normal((12, 12, 12, 12))
    psi0_12 -= np.mean(psi0_12)
    p1, _ = _run_4d_swift_hohenberg_evolve(12, psi0_12, dt=0.20, n_steps=20, w3=1.2, tau_eff=-0.12)
    p2, _ = _run_4d_swift_hohenberg_evolve(12, psi0_12, dt=0.10, n_steps=40, w3=1.2, tau_eff=-0.12)
    p3, _ = _run_4d_swift_hohenberg_evolve(12, psi0_12, dt=0.05, n_steps=80, w3=1.2, tau_eff=-0.12)
    e12_dt = float(np.sqrt(np.mean((p1 - p2) ** 2)))
    e23_dt = float(np.sqrt(np.mean((p2 - p3) ** 2)))
    p_dt = math.log(max(e12_dt, 1e-16) / max(e23_dt, 1e-16), 2.0)

    # 2. Unseeded 16^4 (65,536-site) supercritical (tau_eff = -0.12) 4D spectral Swift-Hohenberg PDE
    #    driving genuine negative-energy finite-amplitude 24-cell crystallization vs w3 = 0 (NG-IV.123a)
    n_grid = 16
    rng_16 = np.random.default_rng(6803)
    psi0_16 = 0.15 * rng_16.standard_normal((n_grid, n_grid, n_grid, n_grid))
    psi0_16 -= np.mean(psi0_16)
    psi_fin, energies = _run_4d_swift_hohenberg_evolve(n_grid, psi0_16, dt=0.15, n_steps=160, w3=1.2, tau_eff=-0.12)
    psi_w0, energies_w0 = _run_4d_swift_hohenberg_evolve(n_grid, psi0_16, dt=0.15, n_steps=160, w3=0.0, tau_eff=-0.12)

    freqs = np.fft.fftfreq(n_grid) * n_grid
    n0, n1, n2, n3 = np.meshgrid(freqs, freqs, freqs, freqs, indexing="ij")
    n_sq = n0**2 + n1**2 + n2**2 + n3**2
    mask_24cell = np.isclose(n_sq, 4.0)
    mask_z4_axial = mask_24cell & (np.maximum.reduce([np.abs(n0), np.abs(n1), np.abs(n2), np.abs(n3)]) == 2)
    mask_diag16 = mask_24cell & (~mask_z4_axial)

    pwr = np.abs(np.fft.fftn(psi_fin) / float(psi_fin.size)) ** 2
    tot_pwr = float(np.sum(pwr))
    bragg_24cell_frac = float(np.sum(pwr[mask_24cell])) / tot_pwr
    bragg_axial8_frac = float(np.sum(pwr[mask_z4_axial])) / tot_pwr
    bragg_diag16_frac = float(np.sum(pwr[mask_diag16])) / tot_pwr
    n_active_24 = int(np.sum(pwr[mask_24cell] > 0.1 * np.mean(pwr[mask_24cell])))

    pwr_w0 = np.abs(np.fft.fftn(psi_w0) / float(psi_w0.size)) ** 2
    n_active_w0 = int(np.sum(pwr_w0[mask_24cell] > 0.1 * np.mean(pwr_w0[mask_24cell])))
    lyap_monotone = all(energies[i + 1] <= energies[i] + 1e-12 for i in range(len(energies) - 1))

    p1_passed = bool(
        stars["4D_2D4star_24cell_F4_24star"]["c3_sq_over_c4"] == "64/141"
        and stars["4D_A4_20star"]["c3_sq_over_c4"] == "12/31"
        and stars["3D_BCC_12star"]["c3_sq_over_c4"] == "16/45"
        and stars["4D_BCCxZT_prism_14star"]["c3_sq_over_c4"] == "192/805"
        and stars["4D_Z4_8star"]["c3_sq_over_c4"] == "0"
        and e23_dt < e12_dt
        and 0.85 < p_dt < 1.20
        and lyap_monotone
        and bragg_24cell_frac > 0.9999
        and bragg_diag16_frac > 0.50
        and n_active_24 >= 19
        and energies[-1] < energies_w0[-1] < 0.0
    )
    return {
        "p1_passed": p1_passed,
        "stars": stars,
        "e12_dt": e12_dt,
        "e23_dt": e23_dt,
        "p_dt": p_dt,
        "lyapunov_monotone": lyap_monotone,
        "energy_init": energies[0],
        "energy_fin": energies[-1],
        "energy_w3_zero_fin": energies_w0[-1],
        "bragg_24cell_frac": bragg_24cell_frac,
        "bragg_axial8_frac": bragg_axial8_frac,
        "bragg_diag16_frac": bragg_diag16_frac,
        "n_active_24": n_active_24,
        "n_active_w0": n_active_w0,
    }


# =============================================================================
# 3. PILLAR 2 (L4.4.11 Part 2): 2-STEP LEAPFROG DIMER-BLOCK OS (NG-IV.123b),
#    SYMMETRIZED 2D_4^* & Phi_S9_mirror c_tau=1 CONVEXITY, & (P2) PEIERLS LOCK
# =============================================================================


def _block_os_hankel_check(
    d_blocks_fn,
    n_k_sp: int,
    n_t_blocks: int,
    n_hankel: int,
    dim_block: int,
    gamma0_block: np.ndarray,
) -> Dict[str, Any]:
    kt = (2.0 * math.pi / float(n_t_blocks)) * np.arange(n_t_blocks, dtype=float)
    exp_pos = np.exp(1j * np.outer(np.arange(1, 2 * n_hankel + 1, dtype=float), kt))
    m_sp = n_k_sp // 2
    ks_pos = (2.0 * math.pi / float(n_k_sp)) * (np.arange(m_sp, dtype=float) + 0.5)

    min_ev_global = 1e9
    n_viol = 0
    n_tot = 0
    for i1 in range(m_sp):
        for i2 in range(i1, m_sp):
            for i3 in range(i2, m_sp):
                k_sp = np.array([ks_pos[i1], ks_pos[i2], ks_pos[i3]], dtype=float)
                d_kt = d_blocks_fn(k_sp, kt)
                g_kt = np.linalg.inv(d_kt)
                g_dn = np.einsum("tn,nij->tij", exp_pos, g_kt) / float(n_t_blocks)
                h_os = np.zeros((n_hankel * dim_block, n_hankel * dim_block), dtype=complex)
                for a in range(n_hankel):
                    for b in range(n_hankel):
                        h_os[
                            a * dim_block : (a + 1) * dim_block,
                            b * dim_block : (b + 1) * dim_block,
                        ] = gamma0_block @ g_dn[a + b]
                h_herm = 0.5 * (h_os + h_os.conj().T)
                ev_min = float(np.min(np.linalg.eigvalsh(h_herm)))
                counts: Dict[int, int] = {}
                for v in (i1, i2, i3):
                    counts[v] = counts.get(v, 0) + 1
                mult = 8 * (6 // math.prod(math.factorial(c) for c in counts.values()))
                n_tot += mult
                if ev_min < -1e-9:
                    n_viol += mult
                if ev_min < min_ev_global:
                    min_ev_global = ev_min

    return {
        "n_tot_bz": n_tot,
        "n_viol": n_viol,
        "pass_frac": float(n_tot - n_viol) / float(n_tot),
        "min_eig": float(min_ev_global),
    }


def _run_pillar2_dimer_os_2d4_ctau_and_p2_peierls() -> Dict[str, Any]:
    gammas, _, p_p, p_m = r61._euclidean_gammas()
    g0, g1, g2, g3 = gammas
    i4 = np.eye(4, dtype=complex)
    sx2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    theta_ferm = np.kron(sx2, g0)

    def _make_2d4_scalar_fn(w_ax: float, w_body: float, m0: float):
        def _fn(k_sp: np.ndarray, kt: np.ndarray) -> np.ndarray:
            c3p = math.cos(0.5 * k_sp[0]) * math.cos(0.5 * k_sp[1]) * math.cos(0.5 * k_sp[2])
            sp_ax = w_ax * sum(1.0 - math.cos(float(k_sp[j])) for j in range(3))
            em_kt = np.exp(-1j * kt)
            diag_v = m0 + sp_ax + w_ax * (1.0 - np.cos(kt)) + w_body
            mats = np.zeros((len(kt), 2, 2), dtype=complex)
            mats[:, 0, 0] = diag_v
            mats[:, 1, 1] = diag_v
            mats[:, 0, 1] = -0.5 * w_body * c3p * (1.0 + em_kt)
            mats[:, 1, 0] = -0.5 * w_body * c3p * (1.0 + np.conj(em_kt))
            return mats

        return _fn

    def _make_2d4_wilson_fn(w_ax: float, w_body: float, r_w: float, m0: float):
        def _fn(k_sp: np.ndarray, kt: np.ndarray) -> np.ndarray:
            c = [math.cos(0.5 * float(k_sp[j])) for j in range(3)]
            s = [math.sin(0.5 * float(k_sp[j])) for j in range(3)]
            c3p = c[0] * c[1] * c[2]
            s_vec = [s[0] * c[1] * c[2], c[0] * s[1] * c[2], c[0] * c[1] * s[2]]
            sp_d = w_ax * sum(
                1j * math.sin(float(k_sp[j])) * gammas[j + 1]
                + r_w * (1.0 - math.cos(float(k_sp[j]))) * i4
                for j in range(3)
            )
            em_kt = np.exp(-1j * kt)
            ep_kt = np.conj(em_kt)
            d_diag = (
                (m0 + w_body * r_w) * i4[None, :, :]
                + sp_d[None, :, :]
                + w_ax
                * (
                    1j * np.sin(kt)[:, None, None] * g0[None, :, :]
                    + r_w * (1.0 - np.cos(kt))[:, None, None] * i4[None, :, :]
                )
            )
            sp_g_sum = s_vec[0] * g1 + s_vec[1] * g2 + s_vec[2] * g3
            d_eo = (
                -0.5 * w_body * r_w * c3p * (1.0 + em_kt)[:, None, None] * i4[None, :, :]
                + 0.25 * w_body * c3p * (1.0 - em_kt)[:, None, None] * g0[None, :, :]
                + 0.25 * w_body * (1.0 + em_kt)[:, None, None] * (1j * sp_g_sum)[None, :, :]
            )
            d_oe = (
                -0.5 * w_body * r_w * c3p * (1.0 + ep_kt)[:, None, None] * i4[None, :, :]
                + 0.25 * w_body * c3p * (ep_kt - 1.0)[:, None, None] * g0[None, :, :]
                + 0.25 * w_body * (1.0 + ep_kt)[:, None, None] * (1j * sp_g_sum)[None, :, :]
            )
            mats = np.zeros((len(kt), 8, 8), dtype=complex)
            mats[:, 0:4, 0:4] = d_diag
            mats[:, 4:8, 4:8] = d_diag
            mats[:, 0:4, 4:8] = d_eo
            mats[:, 4:8, 0:4] = d_oe
            return mats

        return _fn

    def _make_2d4_shamir_fn(w_ax: float, w_body: float, r_w: float, m0_dw: float, mf: float, ls_s: int):
        base_fn = _make_2d4_wilson_fn(w_ax, w_body, r_w, 1.0 - m0_dw)
        p_p_8 = np.kron(np.eye(2, dtype=complex), p_p)
        p_m_8 = np.kron(np.eye(2, dtype=complex), p_m)

        def _fn(k_sp: np.ndarray, kt: np.ndarray) -> np.ndarray:
            d8 = base_fn(k_sp, kt)
            n_tot_d = 8 * ls_s
            mats = np.zeros((len(kt), n_tot_d, n_tot_d), dtype=complex)
            for s in range(ls_s):
                mats[:, 8 * s : 8 * (s + 1), 8 * s : 8 * (s + 1)] = d8
                if s < ls_s - 1:
                    mats[:, 8 * s : 8 * (s + 1), 8 * (s + 1) : 8 * (s + 2)] = -p_m_8[None, :, :]
                    mats[:, 8 * (s + 1) : 8 * (s + 2), 8 * s : 8 * (s + 1)] = -p_p_8[None, :, :]
            mats[:, 0:8, 8 * (ls_s - 1) : n_tot_d] = mf * p_p_8[None, :, :]
            mats[:, 8 * (ls_s - 1) : n_tot_d, 0:8] = mf * p_m_8[None, :, :]
            return mats

        return _fn

    # Note: Pillar 2 uses index 0 as Euclidean time (matching r61/B_4), while Pillar 4 uses index 3 (matching L5.2.13);
    # both conventions are equivalent under full B_4 / W(F_4) axis-permutation symmetry.
    os_sca_16nn = _block_os_hankel_check(_make_2d4_scalar_fn(0.0, 2.0, 0.04), 12, 16, 4, 2, sx2)
    os_sca_24nn = _block_os_hankel_check(_make_2d4_scalar_fn(1.0 / 6.0, 4.0 / 3.0, 0.04), 12, 16, 4, 2, sx2)
    os_wil_24nn_r1 = _block_os_hankel_check(_make_2d4_wilson_fn(1.0 / 6.0, 4.0 / 3.0, 1.0, 0.20), 12, 16, 4, 8, theta_ferm)
    os_wil_16nn_r1 = _block_os_hankel_check(_make_2d4_wilson_fn(0.0, 2.0, 1.0, 0.20), 12, 16, 4, 8, theta_ferm)
    os_wil_16nn_r05 = _block_os_hankel_check(_make_2d4_wilson_fn(0.0, 2.0, 0.5, 0.20), 12, 16, 4, 8, theta_ferm)
    theta_sh4 = np.kron(np.eye(4, dtype=complex), theta_ferm)
    os_sh4_24nn = _block_os_hankel_check(_make_2d4_shamir_fn(1.0 / 6.0, 4.0 / 3.0, 1.0, 0.8, 0.05, 4), 8, 12, 3, 32, theta_sh4)
    os_sh4_16nn = _block_os_hankel_check(_make_2d4_shamir_fn(0.0, 2.0, 0.5, 0.8, 0.05, 4), 8, 12, 3, 32, theta_sh4)

    # Full-BZ symmetrized, exact unimodular (det g_eff^{mu nu} === 1) continuum-matched (c_bos === c_f === c_tau^-1)
    # 2D_4^* sheared free energy (27-scalar bosonic DOF benchmark + 48-Dirac Shamir DW-PV) at L = 6, 8
    def _eval_2d4_ctau_fe(c_tau: float, n_l: int) -> float:
        w0 = c_tau**0.75
        wi = c_tau ** (-0.25)
        # Exact unimodular continuum-matched bosonic weights:
        # 2*wax0*k0^2 + 2*waxi*|k|^2 + (2/3)*(k0^2 + |k|^2) === w0^2 k0^2 + wi^2 |k|^2 (det === 1, c_bos === c_tau^-1)
        wax0 = 0.5 * (w0**2 - 2.0 / 3.0)
        waxi = 0.5 * (wi**2 - 2.0 / 3.0)
        kh = (2.0 * math.pi / float(n_l)) * (np.arange(n_l, dtype=float) + 0.5)
        k0, k1, k2, k3 = np.meshgrid(kh, kh, kh, kh, indexing="ij")
        c0, c1, c2, c3 = np.cos(k0), np.cos(k1), np.cos(k2), np.cos(k3)
        s0, s1, s2, s3 = np.sin(k0), np.sin(k1), np.sin(k2), np.sin(k3)
        pc4 = c0 * c1 * c2 * c3
        wf4 = (
            wax0 * (1.0 - np.cos(2.0 * k0))
            + waxi * (3.0 - np.cos(2.0 * k1) - np.cos(2.0 * k2) - np.cos(2.0 * k3))
            + (4.0 / 3.0) * (1.0 - pc4)
        )
        assert float(np.min(wf4)) > 0.0
        f_1bos = 0.5 * float(np.mean(np.log(wf4)))
        f0 = (1.0 / 6.0) * w0 * np.sin(2.0 * k0) + (2.0 / 3.0) * w0 * s0 * c1 * c2 * c3
        f1 = (1.0 / 6.0) * wi * np.sin(2.0 * k1) + (2.0 / 3.0) * wi * c0 * s1 * c2 * c3
        f2 = (1.0 / 6.0) * wi * np.sin(2.0 * k2) + (2.0 / 3.0) * wi * c0 * c1 * s2 * c3
        f3 = (1.0 / 6.0) * wi * np.sin(2.0 * k3) + (2.0 / 3.0) * wi * c0 * c1 * c2 * s3
        # Constant 4/3 body-diagonal Wilson mass (zero O(delta^2) body-weight inflation)
        mw = (
            (1.0 / 6.0)
            * (
                w0 * (1.0 - np.cos(2.0 * k0))
                + wi * (3.0 - np.cos(2.0 * k1) - np.cos(2.0 * k2) - np.cos(2.0 * k3))
            )
            + (4.0 / 3.0) * (1.0 - pc4)
        )
        ls_dw = 12
        s2_arr = (f0**2 + f1**2 + f2**2 + f3**2).ravel()
        w_arr = ((1.0 - 0.90) + mw).ravel()
        eye_ls = np.eye(ls_dw, dtype=float)[None, :, :]
        b_base = np.zeros((ls_dw, ls_dw), dtype=float)
        for s in range(1, ls_dw):
            b_base[s, s - 1] = -1.0

        def _dw_ld(mass: float) -> float:
            bm = b_base.copy()
            bm[0, ls_dw - 1] = mass
            a_m = w_arr[:, None, None] * eye_ls + bm[None, :, :]
            ata = np.matmul(np.swapaxes(a_m, -1, -2), a_m)
            _, ld = np.linalg.slogdet(s2_arr[:, None, None] * eye_ls + ata)
            return 2.0 * float(np.mean(ld))

        ld_pv = _dw_ld(1.50)
        f_sh_phys = -(_dw_ld(0.08) - ld_pv)
        f_sh_mir = -(_dw_ld(1.20) - ld_pv)
        return 27.0 * f_1bos + 24.0 * (f_sh_phys + f_sh_mir)

    h_fd = 1.0e-3
    ctau_2d4: Dict[int, Dict[str, float]] = {}
    for n_l in (6, 8):
        fm2 = _eval_2d4_ctau_fe(1.0 - 2.0 * h_fd, n_l)
        fm1 = _eval_2d4_ctau_fe(1.0 - h_fd, n_l)
        f0 = _eval_2d4_ctau_fe(1.0, n_l)
        fp1 = _eval_2d4_ctau_fe(1.0 + h_fd, n_l)
        fp2 = _eval_2d4_ctau_fe(1.0 + 2.0 * h_fd, n_l)
        df_4 = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h_fd)
        d2f_4 = (-fm2 + 16.0 * fm1 - 30.0 * f0 + 16.0 * fp1 - fp2) / (12.0 * (h_fd**2))
        ctau_2d4[n_l] = {"df_tot": float(df_4), "d2f_tot": float(d2f_4)}

    # L4.4.10 + dynamical 10-scalar Phi_S9_mirror convexity on L = 6
    _, _, _, _, m10, d10 = r20._build_spin2_projector_and_dedonder()
    h_b4 = 5.0e-3

    def _real_scalar_z4(c_tau: float, n_l: int) -> float:
        w = np.array([c_tau**0.75, c_tau ** (-0.25), c_tau ** (-0.25), c_tau ** (-0.25)], dtype=float)
        u1d = np.arange(n_l, dtype=float) / float(n_l)
        u0, u1, u2, u3 = np.meshgrid(u1d, u1d, u1d, u1d, indexing="ij")
        k_all = 2.0 * math.pi * np.stack([u0.ravel(), u1.ravel(), u2.ravel(), u3.ravel()], axis=-1)
        k_nz = k_all[np.sum(k_all**2, axis=-1) > 1e-12]
        k_hat = (np.exp(1j * k_nz) - 1.0) * w[None, :]
        return float(0.5 * np.sum(np.log(np.sum(np.abs(k_hat) ** 2, axis=-1)))) / float(n_l**4)

    pts_b4 = [1.0 - h_b4, 1.0, 1.0 + h_b4]
    fe_base = [r61._eval_zeroproxy_4d_b4_free_energy(ct, 6, m10, d10)["f_tot"] for ct in pts_b4]
    fe_sca = [_real_scalar_z4(ct, 6) for ct in pts_b4]
    d2f_l4410_base = (fe_base[2] - 2.0 * fe_base[1] + fe_base[0]) / (h_b4**2)
    d2f_1real_sca = (fe_sca[2] - 2.0 * fe_sca[1] + fe_sca[0]) / (h_b4**2)
    d2f_plus_phi_s9 = d2f_l4410_base + 10.0 * d2f_1real_sca

    # (P2) Compact Peierls Z_T vs unfolded Matsubara sidebands
    n_lp = 8
    m_hp = n_lp // 2
    q_chk = 2.0 * math.pi / float(n_lp)
    kh_p = (2.0 * math.pi / float(n_lp)) * (np.arange(m_hp, dtype=float) + 0.5)
    s1_p, c1_p = np.sin(kh_p), np.cos(kh_p)
    h1_p = 1.0 - c1_p
    kp_p, km_p = kh_p + 0.5 * q_chk, kh_p - 0.5 * q_chk
    sp1_p, sm1_p = np.sin(kp_p), np.sin(km_p)
    hp1_p, hm1_p = 1.0 - np.cos(kp_p), 1.0 - np.cos(km_p)
    s2_p = s1_p**2

    def _vp_z4_axis(axis: int) -> float:
        m0_p = 0.25
        s_pair = (s2_p[:, None] + s2_p[None, :]).ravel()
        h_pair = (h1_p[:, None] + h1_p[None, :]).ravel()
        if axis == 1:
            s0 = s2_p[:, None, None] + s2_p[None, :, None] + s_pair[None, None, :]
            w0 = m0_p + h1_p[:, None, None] + h1_p[None, :, None] + h_pair[None, None, :]
            sp_k = s2_p[:, None, None] + (sp1_p**2)[None, :, None] + s_pair[None, None, :]
            sm_k = s2_p[:, None, None] + (sm1_p**2)[None, :, None] + s_pair[None, None, :]
            wp = m0_p + h1_p[:, None, None] + hp1_p[None, :, None] + h_pair[None, None, :]
            wm = m0_p + h1_p[:, None, None] + hm1_p[None, :, None] + h_pair[None, None, :]
            s_dot = s2_p[:, None, None] + (sm1_p * sp1_p)[None, :, None] + s_pair[None, None, :]
        else:
            s0 = s2_p[:, None, None] + s_pair[None, :, None] + s2_p[None, None, :]
            w0 = m0_p + h1_p[:, None, None] + h_pair[None, :, None] + h1_p[None, None, :]
            sp_k = s2_p[:, None, None] + s_pair[None, :, None] + (sp1_p**2)[None, None, :]
            sm_k = s2_p[:, None, None] + s_pair[None, :, None] + (sm1_p**2)[None, None, :]
            wp = m0_p + h1_p[:, None, None] + h_pair[None, :, None] + hp1_p[None, None, :]
            wm = m0_p + h1_p[:, None, None] + h_pair[None, :, None] + hm1_p[None, None, :]
            s_dot = s2_p[:, None, None] + s_pair[None, :, None] + (sm1_p * sp1_p)[None, None, :]
        d0, dp, dm = s0 + w0**2, sp_k + wp**2, sm_k + wm**2
        a2, b2, ab = (c1_p**2)[:, None, None], (s1_p**2)[:, None, None], (c1_p * s1_p)[:, None, None]
        k0s, k0s2 = s1_p[:, None, None], s2_p[:, None, None]
        tr_pm = 4.0 * a2 * (s_dot - 2.0 * k0s2 + wm * wp) + 4.0 * b2 * (s_dot - wm * wp) - 8.0 * ab * k0s * (wm + wp)
        tr_00 = 4.0 * a2 * (s0 - 2.0 * k0s2 + w0**2) + 4.0 * b2 * (s0 - w0**2) - 16.0 * ab * k0s * w0
        return float(np.sum(-(tr_pm / (dm * dp) - tr_00 / (d0**2)))) / (
            float(m_hp**4) * ((2.0 * math.sin(0.5 * q_chk)) ** 2)
        )

    compact_peierls_ze_zb_err = abs(_vp_z4_axis(3) - _vp_z4_axis(1))
    om_t, k0_t = 1.0, 0.73
    exact_cont = math.sinh(om_t) / (2.0 * om_t * (math.cosh(om_t) - math.cos(k0_t)))
    m0_only = 1.0 / (k0_t**2 + om_t**2)
    matsubara_sideband_frac = (exact_cont - m0_only) / exact_cont

    p2_passed = bool(
        os_sca_16nn["n_viol"] == 0
        and os_sca_16nn["min_eig"] >= -1e-13
        and os_sca_24nn["pass_frac"] == 0.0
        and os_sca_24nn["min_eig"] <= -0.015
        and os_wil_24nn_r1["pass_frac"] == 0.0
        and os_wil_24nn_r1["min_eig"] <= -0.15
        and os_wil_16nn_r1["pass_frac"] == 0.0
        and os_wil_16nn_r1["min_eig"] <= -0.15
        and os_wil_16nn_r05["pass_frac"] == 0.0
        and os_wil_16nn_r05["min_eig"] <= -0.20
        and os_sh4_24nn["pass_frac"] == 0.0
        and os_sh4_24nn["min_eig"] <= -0.20
        and os_sh4_16nn["pass_frac"] == 0.0
        and os_sh4_16nn["min_eig"] <= -0.50
        and abs(ctau_2d4[6]["df_tot"]) < 2.0e-10
        and abs(ctau_2d4[8]["df_tot"]) < 2.0e-10
        and ctau_2d4[6]["d2f_tot"] > 7.5
        and ctau_2d4[8]["d2f_tot"] > 7.5
        and d2f_l4410_base > 8.4
        and d2f_plus_phi_s9 > d2f_l4410_base + 3.0
        and compact_peierls_ze_zb_err < 1e-15
        and matsubara_sideband_frac > 0.10
    )
    return {
        "p2_passed": p2_passed,
        "os_sca_16nn": os_sca_16nn,
        "os_sca_24nn": os_sca_24nn,
        "os_wil_24nn_r1": os_wil_24nn_r1,
        "os_wil_16nn_r1": os_wil_16nn_r1,
        "os_wil_16nn_r05": os_wil_16nn_r05,
        "os_sh4_24nn": os_sh4_24nn,
        "os_sh4_16nn": os_sh4_16nn,
        "ctau_2d4": ctau_2d4,
        "d2f_l4410_base": float(d2f_l4410_base),
        "d2f_plus_phi_s9": float(d2f_plus_phi_s9),
        "compact_peierls_ze_zb_err": float(compact_peierls_ze_zb_err),
        "matsubara_sideband_frac": float(matsubara_sideband_frac),
    }


# =============================================================================
# 4. PILLAR 3 (L4.4.11 Part 3): CURVED SCHWARZSCHILD REDSHIFT & LORENTZIAN BRIDGE
# =============================================================================


def _run_pillar3_curved_redshift_and_lorentzian_bridge() -> Dict[str, Any]:
    # --- Part A: 4-grid (L = 6, 8, 10, 12) Curved Schwarzschild Laplace-Beltrami Redshift Lock ---
    def _eval_schwarzschild_lb(l_size: int, eps_phi: float, redshift_frac: float) -> float:
        x_idx = np.arange(l_size, dtype=float)
        phi_x = eps_phi * np.cos(2.0 * math.pi * x_idx / float(l_size))
        c_prop = np.exp(2.0 * (1.0 - redshift_frac) * phi_x)
        # Weak-field isotropic Schwarzschild: ds^2 = e^{2 phi} dt^2 + e^{-2 phi} dx^2 => sqrt(g) = e^{-2 phi},
        # det(g^{mu nu}) = e^{+4 phi} = (sqrt(g))^{-2} EXACTLY for all redshift_frac!
        # At rf = 0 (rigid coordinate clock): g^{00} = e^{-2 phi}, g^{ii} = e^{+2 phi}.
        # At rf = 1 (exact L4.1.1 redshift): g^{00} = g^{ii} = e^{+phi}, curved spatial link weight sqrt(g)*g^{ii} = e^{-phi}.
        sqrt_g = np.exp(-2.0 * phi_x)
        g00_cell = np.exp(1.0 * phi_x) * (c_prop ** (-1.5))
        gii_cell = np.exp(1.0 * phi_x) * (c_prop ** (0.5))
        assert float(np.max(np.abs(g00_cell * (gii_cell**3) - (sqrt_g ** (-2.0))))) < 1e-14
        if redshift_frac == 0.0:
            assert float(np.max(np.abs(g00_cell - np.exp(-2.0 * phi_x)))) < 1e-14
            assert float(np.max(np.abs(gii_cell - np.exp(2.0 * phi_x)))) < 1e-14
        s_inv_half = sqrt_g ** (-0.5)

        k1d = (2.0 * math.pi / float(l_size)) * np.arange(l_size, dtype=float)
        h1d = 4.0 * (np.sin(0.5 * k1d) ** 2)
        h0, h2, h3 = np.meshgrid(h1d, h1d, h1d, indexing="ij")
        h0_f = h0.ravel()
        h23_f = (h2 + h3).ravel()
        n_kt = h0_f.shape[0]

        w_link_x1 = sqrt_g * gii_cell
        k1_mat = np.zeros((l_size, l_size), dtype=float)
        for x in range(l_size):
            xp = (x + 1) % l_size
            wl = 0.5 * (w_link_x1[x] + w_link_x1[xp])
            k1_mat[x, x] += wl
            k1_mat[xp, xp] += wl
            k1_mat[x, xp] -= wl
            k1_mat[xp, x] -= wl
        h1_sym = (s_inv_half[:, None] * k1_mat) * s_inv_half[None, :]

        diag_t = h0_f[:, None] * g00_cell[None, :] + h23_f[:, None] * gii_cell[None, :] + 1.0e-4
        mats = np.broadcast_to(h1_sym, (n_kt, l_size, l_size)).copy()
        idx_d = np.arange(l_size)
        mats[:, idx_d, idx_d] += diag_t
        _, ld = np.linalg.slogdet(mats)
        return 0.5 * 27.0 * float(np.sum(ld)) / float(l_size**4)

    eps_phi = 0.05
    by_l: Dict[int, Dict[str, float]] = {}
    for n_l in (6, 8, 10, 12):
        f_rigid = _eval_schwarzschild_lb(n_l, eps_phi, 0.0)
        f_rs = _eval_schwarzschild_lb(n_l, eps_phi, 1.0)
        rf_pts = np.array([0.85, 0.925, 1.0, 1.075, 1.15], dtype=float)
        f_pts = np.array([_eval_schwarzschild_lb(n_l, eps_phi, float(rf)) for rf in rf_pts])
        poly = np.polyfit(rf_pts, f_pts, 2)
        rf_star = float(-poly[1] / (2.0 * poly[0]))
        by_l[n_l] = {
            "delta_f_rigid_minus_rs": float(f_rigid - f_rs),
            "rf_star": rf_star,
            "abs_err": abs(rf_star - 1.0),
            "curv": float(2.0 * poly[0]),
        }
    p_conv_rf = math.log(by_l[8]["abs_err"] / by_l[12]["abs_err"]) / math.log(12.0 / 8.0)
    rf_rich_10_12 = (144.0 * by_l[12]["rf_star"] - 100.0 * by_l[10]["rf_star"]) / 44.0
    rf_rich_err = abs(rf_rich_10_12 - 1.0)

    # Curved-coframe + Levi-Civita Dirac free-energy response check at L = 6 (rf = 0 vs rf = 1 +- h)
    def _curved_dirac_check(rf: float) -> Tuple[float, float]:
        l_sz = 6
        x_idx = np.arange(l_sz, dtype=float)
        phi_x = eps_phi * np.cos(2.0 * math.pi * x_idx / float(l_sz))
        c_prop = np.exp(2.0 * (1.0 - rf) * phi_x)
        q_val = 2.0 * math.pi / float(l_sz)
        dc_over_c = 2.0 * (1.0 - rf) * (-eps_phi * q_val * np.sin(q_val * x_idx))
        eps_1d = np.zeros((l_sz, 4, 4), dtype=float)
        deps_1d = np.zeros((l_sz, 4, 4, 4), dtype=float)
        for x in range(l_sz):
            e0 = c_prop[x] ** 0.75
            ei = c_prop[x] ** (-0.25)
            eps_1d[x, 0, 0] = e0 - 1.0
            eps_1d[x, 1, 1] = eps_1d[x, 2, 2] = eps_1d[x, 3, 3] = ei - 1.0
            deps_1d[x, 1, 0, 0] = 0.75 * e0 * dc_over_c[x]
            deps_1d[x, 1, 1, 1] = deps_1d[x, 1, 2, 2] = deps_1d[x, 1, 3, 3] = -0.25 * ei * dc_over_c[x]
        f_d = r61._eval_curved_coframe_1d_bloch_slogdet(l_sz, 1.0, eps_1d, deps_1d, q_axis=1, mf=0.35)
        return float(f_d), float(np.max(np.abs(c_prop - 1.0)))

    f_d_rf0, max_cprop_rf0 = _curved_dirac_check(0.0)
    f_d_rf1, max_cprop_rf1 = _curved_dirac_check(1.0)
    f_d_rf1_p, _ = _curved_dirac_check(1.05)
    f_d_rf1_m, _ = _curved_dirac_check(0.95)
    dirac_rf1_parity_err = abs(f_d_rf1_p - f_d_rf1_m)
    dirac_delta_f_abs = abs(f_d_rf0 - f_d_rf1)

    # --- Part B: Euclidean-to-Lorentzian 1-Tick Transfer Unitarity & 3-Species Luminal Bridge ---
    axes_dirs = {
        "100": np.array([1.0, 0.0, 0.0], dtype=float),
        "110": np.array([1.0, 1.0, 0.0], dtype=float) / math.sqrt(2.0),
        "111": np.array([1.0, 1.0, 1.0], dtype=float) / math.sqrt(3.0),
    }
    k_mags = [0.40, 0.20, 0.10, 0.05]

    _, edge_meta, faces, _, _, _ = r50._build_tvor_dec_complex_pure()
    star1_sym = np.array([0.5 if e[2] == 1 else 1.0 for e in edge_meta], dtype=float)
    s1_inv_sqrt = np.diag(1.0 / np.sqrt(star1_sym))
    s2_mat = np.diag(np.full(len(faces), 3.0 / 16.0, dtype=float))
    _, d1_ir = r50._eval_tvor_bloch_d0_d1(np.array([1e-4, 0.0, 0.0]), edge_meta, faces)
    ev_c_ir = np.sort(np.maximum(np.linalg.eigvalsh(s1_inv_sqrt @ d1_ir.conj().T @ s2_mat @ d1_ir @ s1_inv_sqrt), 0.0))
    tvor_em_scale = (1e-4**2) / float(ev_c_ir[2])

    gammas, _, p_p, p_m = r61._euclidean_gammas()
    g0 = gammas[0]
    i4 = np.eye(4, dtype=complex)
    ls_dw = 12
    m0_dw = 0.90
    u0_4 = (1.0 / math.sqrt(2.0)) * np.block([[np.eye(2), np.eye(2)], [np.eye(2), -np.eye(2)]]).astype(complex)
    u0_48 = np.kron(np.eye(ls_dw, dtype=complex), u0_4)
    perm_48 = [4 * s + a for s in range(ls_dw) for a in (0, 1)] + [4 * s + a for s in range(ls_dw) for a in (2, 3)]
    p0_p_48 = np.kron(np.eye(ls_dw, dtype=complex), 0.5 * (i4 + g0))
    p0_m_48 = np.kron(np.eye(ls_dw, dtype=complex), 0.5 * (i4 - g0))

    def _shamir_48_bridge(k_sp: np.ndarray) -> Tuple[float, float, float, float]:
        n_dw = 4 * ls_dw
        b3 = (2.0 - m0_dw) * i4 + sum(
            1j * math.sin(float(k_sp[j])) * gammas[j + 1] + (1.0 - math.cos(float(k_sp[j]))) * i4
            for j in range(3)
        )
        b48 = np.zeros((n_dw, n_dw), dtype=complex)
        for s in range(ls_dw):
            b48[4 * s : 4 * (s + 1), 4 * s : 4 * (s + 1)] = b3
            if s < ls_dw - 1:
                b48[4 * s : 4 * (s + 1), 4 * (s + 1) : 4 * (s + 2)] = -p_m
                b48[4 * (s + 1) : 4 * (s + 2), 4 * s : 4 * (s + 1)] = -p_p
        b_rot = (u0_48.conj().T @ b48 @ u0_48)[np.ix_(perm_48, perm_48)]
        b_pp, b_pm, b_mp, b_mm = b_rot[:24, :24], b_rot[:24, 24:], b_rot[24:, :24], b_rot[24:, 24:]
        bpp_inv = np.linalg.inv(b_pp)
        t_48 = np.block([[bpp_inv, -bpp_inv @ b_pm], [b_mp @ bpp_inv, b_mm - b_mp @ bpp_inv @ b_pm]])
        t_48_h = 0.5 * (t_48 + t_48.conj().T)
        vals, vecs = np.linalg.eigh(t_48_h)
        min_ev_t = float(vals[0])
        energies_1p = -np.log(vals)
        u_lor = (vecs * np.exp(-1j * energies_1p)[None, :]) @ vecs.conj().T
        unit_err = float(np.max(np.abs(u_lor.conj().T @ u_lor - np.eye(n_dw))))
        e_os = float(np.sort(energies_1p[energies_1p > 1e-12])[0])
        z_pole = math.exp(-e_os)
        d_pole = b48 - z_pole * p0_m_48 - (1.0 / z_pole) * p0_p_48
        sv_min = float(np.min(np.linalg.svd(d_pole, compute_uv=False)))
        return e_os, sv_min, unit_err, min_ev_t

    j2 = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=float)
    max_unitarity_err = 0.0
    max_symplectic_err = 0.0
    max_wick_pole_err = 0.0
    min_ev_t48_global = 1e9
    p_conv_by_axis: Dict[str, Tuple[float, float, float]] = {}

    for ax_name, d_hat in axes_dirs.items():
        errs_sh, errs_em, errs_gw = [], [], []
        for km in k_mags:
            kv = km * d_hat
            e_sh, pole_sh, u_err, min_t = _shamir_48_bridge(kv)
            max_unitarity_err = max(max_unitarity_err, u_err)
            max_wick_pole_err = max(max_wick_pole_err, pole_sh)
            min_ev_t48_global = min(min_ev_t48_global, min_t)

            _, d1_k = r50._eval_tvor_bloch_d0_d1(kv, edge_meta, faces)
            ev_em = np.sort(np.maximum(np.linalg.eigvalsh(s1_inv_sqrt @ d1_k.conj().T @ s2_mat @ d1_k @ s1_inv_sqrt), 0.0))
            k_em_sq = float(ev_em[2]) * tvor_em_scale
            s_em = np.array([[1.0 - 0.5 * k_em_sq, 1.0], [-k_em_sq * (1.0 - 0.25 * k_em_sq), 1.0 - 0.5 * k_em_sq]])
            max_symplectic_err = max(max_symplectic_err, float(np.max(np.abs(s_em.T @ j2 @ s_em - j2))))
            e_em = 2.0 * math.asinh(0.5 * math.sqrt(k_em_sq))
            max_wick_pole_err = max(max_wick_pole_err, abs(-4.0 * (math.sinh(0.5 * e_em) ** 2) + k_em_sq))

            tr0 = float(np.trace(r20._kuhn_b4_cm_batch(np.array([[0.0, kv[0], kv[1], kv[2]]]), 1.0)[0]))
            trpi = float(np.trace(r20._kuhn_b4_cm_batch(np.array([[math.pi, kv[0], kv[1], kv[2]]]), 1.0)[0]))
            b_k4 = 0.5 * (trpi - tr0)
            e_gw = math.acosh(1.0 + tr0 / b_k4)
            max_wick_pole_err = max(max_wick_pole_err, abs(tr0 + b_k4 * (1.0 - math.cosh(e_gw))))
            k_gw = 2.0 * tr0 / b_k4
            s_gw = np.array([[1.0 - 0.5 * k_gw, 1.0], [-k_gw * (1.0 - 0.25 * k_gw), 1.0 - 0.5 * k_gw]])
            max_symplectic_err = max(max_symplectic_err, float(np.max(np.abs(s_gw.T @ j2 @ s_gw - j2))))

            errs_sh.append(abs(e_sh / km - 1.0))
            errs_em.append(abs(e_em / km - 1.0))
            errs_gw.append(abs(e_gw / km - 1.0))

        p_conv_by_axis[ax_name] = (
            math.log(errs_sh[2] / errs_sh[3], 2.0),
            math.log(errs_em[2] / errs_em[3], 2.0),
            math.log(errs_gw[2] / errs_gw[3], 2.0),
        )

    all_p_ok = all(1.95 < pv < 2.05 for tup in p_conv_by_axis.values() for pv in tup)
    p3_passed = bool(
        by_l[12]["delta_f_rigid_minus_rs"] > 0.020
        and by_l[12]["curv"] > 0.040
        and by_l[12]["abs_err"] < by_l[10]["abs_err"] < by_l[8]["abs_err"] < by_l[6]["abs_err"]
        and by_l[12]["abs_err"] < 8.0e-3
        and rf_rich_err < 1.0e-3
        and p_conv_rf > 1.80
        and math.isfinite(f_d_rf0)
        and math.isfinite(f_d_rf1)
        and dirac_rf1_parity_err < 1e-11
        and dirac_delta_f_abs > 1.0e-3
        and max_cprop_rf1 == 0.0
        and max_cprop_rf0 > 0.10
        and min_ev_t48_global > 0.12
        and max_unitarity_err < 1e-13
        and max_symplectic_err < 1e-14
        and max_wick_pole_err < 1e-13
        and all_p_ok
    )
    return {
        "p3_passed": p3_passed,
        "schwarzschild_by_L": by_l,
        "p_conv_rf_8_to_12": float(p_conv_rf),
        "rf_rich_10_12": float(rf_rich_10_12),
        "rf_rich_err": float(rf_rich_err),
        "dirac_rf1_parity_err": float(dirac_rf1_parity_err),
        "dirac_delta_f_abs": float(dirac_delta_f_abs),
        "max_cprop_rf0": float(max_cprop_rf0),
        "max_cprop_rf1": float(max_cprop_rf1),
        "min_ev_t48_shamir": float(min_ev_t48_global),
        "max_unitarity_err_shamir_48": float(max_unitarity_err),
        "max_symplectic_err_em_gw": float(max_symplectic_err),
        "max_wick_pole_err": float(max_wick_pole_err),
        "p_conv_by_axis": p_conv_by_axis,
    }


# =============================================================================
# 5. PILLAR 4 (L5.2.14): NATIVE 2D_4^* PURE-GAUGE DEC COMPLEX (NG-IV.123c(i)),
#    VECTORIZED EXACT L_s = 12 SHAMIR FERMION MSbar MATCHING, & TRACE BRANCHING
# =============================================================================


def _build_2d4star_gauge_complex() -> Tuple[
    List[Tuple[int, int, int, int]],
    Dict[Tuple[int, int, int, int], Tuple[int, int]],
    List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int], Tuple[int, int, int, int]]],
]:
    pos_bonds: List[Tuple[int, int, int, int]] = []
    for mu in range(4):
        v = [0, 0, 0, 0]
        v[mu] = 2
        pos_bonds.append(tuple(v))
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            for s3 in (-1, 1):
                pos_bonds.append((1, s1, s2, s3))

    bond_to_signed: Dict[Tuple[int, int, int, int], Tuple[int, int]] = {}
    dir_bonds: List[Tuple[int, int, int, int]] = []
    for idx, b in enumerate(pos_bonds):
        bond_to_signed[b] = (idx, 1)
        nb = (-b[0], -b[1], -b[2], -b[3])
        bond_to_signed[nb] = (idx, -1)
        dir_bonds.append(b)
        dir_bonds.append(nb)

    tri_set = set()
    triangles = []
    for u in dir_bonds:
        for v in dir_bonds:
            diff = (v[0] - u[0], v[1] - u[1], v[2] - u[2], v[3] - u[3])
            if diff not in bond_to_signed:
                continue
            verts = [(0, 0, 0, 0), u, v]
            ckey = min(
                tuple(
                    sorted(
                        (p[0] - p0[0], p[1] - p0[1], p[2] - p0[2], p[3] - p0[3])
                        for p in verts
                        if p != p0
                    )
                )
                for p0 in verts
            )
            if ckey in tri_set:
                continue
            tri_set.add(ckey)
            triangles.append((u, v, diff))
    assert len(pos_bonds) == 12 and len(triangles) == 32
    return pos_bonds, bond_to_signed, triangles


def _eval_2d4star_gauge_bloch(
    k_lat: np.ndarray,
    pos_bonds: List[Tuple[int, int, int, int]],
    bond_to_signed: Dict[Tuple[int, int, int, int], Tuple[int, int]],
    triangles: List[Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    d0 = np.zeros((12, 1), dtype=complex)
    for b_idx, b in enumerate(pos_bonds):
        th = float(np.dot(k_lat, b))
        d0[b_idx, 0] = complex(math.cos(th), math.sin(th)) - 1.0

    d1 = np.zeros((len(triangles), 12), dtype=complex)
    for t_idx, (u, v, diff) in enumerate(triangles):
        b1, s1 = bond_to_signed[u]
        if s1 == 1:
            d1[t_idx, b1] += 1.0
        else:
            th = float(np.dot(k_lat, u))
            d1[t_idx, b1] -= complex(math.cos(th), math.sin(th))
        b2, s2 = bond_to_signed[diff]
        if s2 == 1:
            th = float(np.dot(k_lat, u))
            d1[t_idx, b2] += complex(math.cos(th), math.sin(th))
        else:
            th = float(np.dot(k_lat, v))
            d1[t_idx, b2] -= complex(math.cos(th), math.sin(th))
        b3, s3 = bond_to_signed[(-v[0], -v[1], -v[2], -v[3])]
        if s3 == 1:
            th = float(np.dot(k_lat, v))
            d1[t_idx, b3] += complex(math.cos(th), math.sin(th))
        else:
            d1[t_idx, b3] -= 1.0
    l1 = d1.conj().T @ d1 + d0 @ d0.conj().T
    return d0, d1, l1


def _build_shamir_d_4ls(
    k4: np.ndarray,
    ls: int,
    m0: float,
    mf: float,
    gammas: List[np.ndarray],
    p_p: np.ndarray,
    p_m: np.ndarray,
) -> np.ndarray:
    i4 = np.eye(4, dtype=complex)
    d4 = (1.0 - m0) * i4
    for mu in range(4):
        d4 = d4 + 1j * math.sin(float(k4[mu])) * gammas[mu] + (1.0 - math.cos(float(k4[mu]))) * i4
    n_dw = 4 * ls
    d_mat = np.zeros((n_dw, n_dw), dtype=complex)
    for s in range(ls):
        d_mat[4 * s : 4 * (s + 1), 4 * s : 4 * (s + 1)] = d4
        if s < ls - 1:
            d_mat[4 * s : 4 * (s + 1), 4 * (s + 1) : 4 * (s + 2)] = -p_m
            d_mat[4 * (s + 1) : 4 * (s + 2), 4 * s : 4 * (s + 1)] = -p_p
    d_mat[0:4, 4 * (ls - 1) : n_dw] = mf * p_p
    d_mat[4 * (ls - 1) : n_dw, 0:4] = mf * p_m
    return d_mat


def _shamir_ward_4x4(n_l: int = 4, ls: int = 8, m0: float = 1.0, mf: float = 0.05) -> Tuple[float, float]:
    gammas, _, p_p, p_m = r61._euclidean_gammas()
    i4 = np.eye(4, dtype=complex)
    ks = (2.0 * math.pi / float(n_l)) * (np.arange(n_l, dtype=float) + 0.5)

    def _eval_pi_mat(mass: float, q_int: Tuple[int, int, int, int]) -> np.ndarray:
        qv = [2.0 * math.pi * qi / float(n_l) for qi in q_int]
        s_grid = np.empty((n_l, n_l, n_l, n_l, 4 * ls, 4 * ls), dtype=complex)
        for i0, k0 in enumerate(ks):
            for i1, k1 in enumerate(ks):
                for i2, k2 in enumerate(ks):
                    for i3, k3 in enumerate(ks):
                        dm = _build_shamir_d_4ls(np.array([k0, k1, k2, k3]), ls, m0, mass, gammas, p_p, p_m)
                        s_grid[i0, i1, i2, i3] = np.linalg.inv(dm)
        pi4 = np.zeros((4, 4), dtype=complex)
        tad4 = np.zeros(4, dtype=complex)
        for i0, k0 in enumerate(ks):
            j0 = (i0 + q_int[0]) % n_l
            for i1, k1 in enumerate(ks):
                j1 = (i1 + q_int[1]) % n_l
                for i2, k2 in enumerate(ks):
                    j2 = (i2 + q_int[2]) % n_l
                    for i3, k3 in enumerate(ks):
                        j3 = (i3 + q_int[3]) % n_l
                        sk = s_grid[i0, i1, i2, i3].reshape(ls, 4, ls, 4)
                        skq = s_grid[j0, j1, j2, j3].reshape(ls, 4, ls, 4)
                        k_arr = [k0, k1, k2, k3]
                        vs_k, vs_kq = [], []
                        sk_diag_sum = np.sum(sk[np.arange(ls), :, np.arange(ls), :], axis=0)
                        for mu in range(4):
                            km = k_arr[mu] + 0.5 * qv[mu]
                            v4 = math.cos(km) * gammas[mu] - 1j * math.sin(km) * i4
                            vs_k.append(np.einsum("ab,sbtd->satd", v4, sk).reshape(4 * ls, 4 * ls))
                            vs_kq.append(np.einsum("ab,sbtd->satd", v4, skq).reshape(4 * ls, 4 * ls))
                            t4 = -1j * math.sin(k_arr[mu]) * gammas[mu] + math.cos(k_arr[mu]) * i4
                            tad4[mu] += np.trace(t4 @ sk_diag_sum)
                        for mu in range(4):
                            for nu in range(4):
                                pi4[mu, nu] -= np.sum(vs_k[mu] * vs_kq[nu].T)
        pi4 /= float(n_l**4)
        tad4 /= float(n_l**4)
        for mu in range(4):
            pi4[mu, mu] -= tad4[mu]
        return pi4

    q_test = (1, 1, 0, 1)
    pi_diff = _eval_pi_mat(mf, q_test) - _eval_pi_mat(1.0, q_test)
    qh = np.array([2.0 * math.sin(math.pi * qi / float(n_l)) for qi in q_test], dtype=float)
    ward_err = float(np.max(np.abs(qh @ pi_diff)))

    pi_sp = _eval_pi_mat(mf, (0, 1, 0, 0)) - _eval_pi_mat(1.0, (0, 1, 0, 0))
    pi_tm = _eval_pi_mat(mf, (0, 0, 0, 1)) - _eval_pi_mat(1.0, (0, 0, 0, 1))
    ze_zb_err = float(abs(pi_sp[0, 0].real - pi_tm[0, 0].real))
    return ward_err, ze_zb_err


def _shamir_chiral_trace_batch(
    s2_m: np.ndarray,
    w_m: np.ndarray,
    s2_p: np.ndarray,
    w_p: np.ndarray,
    s_dot: np.ndarray,
    c0: np.ndarray,
    s0: np.ndarray,
    b_mat: np.ndarray,
    same_momenta: bool = False,
) -> np.ndarray:
    """Exact 4*ls x 4*ls Tr[V_0 S_m V_0 S_p] reduced to batched (N, ls, ls) real LAPACK inversions."""
    ls = b_mat.shape[0]
    eye_ls = np.eye(ls, dtype=float)[None, :, :]
    a_m = w_m[:, None, None] * eye_ls + b_mat[None, :, :]
    at_m = np.swapaxes(a_m, -1, -2)
    gl_m = np.linalg.inv(s2_m[:, None, None] * eye_ls + np.matmul(at_m, a_m))
    gr_m = np.linalg.inv(s2_m[:, None, None] * eye_ls + np.matmul(a_m, at_m))
    ml_m = np.matmul(a_m, gl_m)
    mr_m = np.swapaxes(ml_m, -1, -2)

    if same_momenta:
        gl_p, gr_p, ml_p, mr_p = gl_m, gr_m, ml_m, mr_m
    else:
        a_p = w_p[:, None, None] * eye_ls + b_mat[None, :, :]
        at_p = np.swapaxes(a_p, -1, -2)
        gl_p = np.linalg.inv(s2_p[:, None, None] * eye_ls + np.matmul(at_p, a_p))
        gr_p = np.linalg.inv(s2_p[:, None, None] * eye_ls + np.matmul(a_p, at_p))
        ml_p = np.matmul(a_p, gl_p)
        mr_p = np.swapaxes(ml_p, -1, -2)

    tr_gr_gr = np.einsum("nij,nji->n", gr_m, gr_p) + np.einsum("nij,nji->n", gl_m, gl_p)
    tr_gr_gl = np.einsum("nij,nji->n", gr_m, gl_p) + np.einsum("nij,nji->n", gl_m, gr_p)
    tr_ml_mr = np.einsum("nij,nji->n", ml_m, mr_p) + np.einsum("nij,nji->n", mr_m, ml_p)
    tr_ml_ml = np.einsum("nij,nji->n", ml_m, ml_p) + np.einsum("nij,nji->n", mr_m, mr_p)
    tr_cross = (
        np.einsum("nij,nji->n", gr_m, mr_p)
        + np.einsum("nij,nji->n", gl_m, ml_p)
        + np.einsum("nij,nji->n", ml_m, gr_p)
        + np.einsum("nij,nji->n", mr_m, gl_p)
    )
    return (
        2.0 * (c0**2) * ((s_dot - 2.0 * (s0**2)) * tr_gr_gr + tr_ml_mr)
        + 2.0 * (s0**2) * (s_dot * tr_gr_gl - tr_ml_ml)
        - 4.0 * c0 * (s0**2) * tr_cross
    )


def _shamir_vp_octant_fast(n_l: int, q_mom: float, ls: int = 12, m0: float = 1.0, mf: float = 0.0) -> float:
    """Fast symmetry-reduced (k2 <= k3 + reused 00-inversions) 16-fold positive-octant
    1-loop Shamir DW-PV vacuum polarization Pi_{00}(0, q_mom, 0, 0) / qhat^2."""
    assert n_l % 2 == 0
    m_h = n_l // 2
    kh = (2.0 * math.pi / float(n_l)) * (np.arange(m_h, dtype=float) + 0.5)
    s1, c1 = np.sin(kh), np.cos(kh)
    h1 = 1.0 - c1
    kp, km = kh + 0.5 * q_mom, kh - 0.5 * q_mom
    sp1, sm1 = np.sin(kp), np.sin(km)
    hp1, hm1 = 1.0 - np.cos(kp), 1.0 - np.cos(km)
    s2 = s1**2

    b_f = np.zeros((ls, ls), dtype=float)
    for s in range(1, ls):
        b_f[s, s - 1] = -1.0
    b_f[0, ls - 1] = mf
    b_pv = b_f.copy()
    b_pv[0, ls - 1] = 1.0

    # Exploit exact k2 <-> k3 permutation symmetry (m_h*(m_h+1)/2 unique pairs with weight 1 or 2)
    i2_idx, i3_idx = np.triu_indices(m_h)
    w23 = np.where(i2_idx == i3_idx, 1.0, 2.0)
    s23 = s2[i2_idx] + s2[i3_idx]
    h23 = h1[i2_idx] + h1[i3_idx]
    w_flat = np.broadcast_to(w23[None, :], (m_h, len(w23))).ravel()

    acc = 0.0
    for i0 in range(m_h):
        c0_arr = np.full(w_flat.shape[0], c1[i0], dtype=float)
        s0_arr = np.full(w_flat.shape[0], s1[i0], dtype=float)
        s0_sq, h0_v = s2[i0], h1[i0]

        s2_0 = (s0_sq + s2[:, None] + s23[None, :]).ravel()
        w_0 = ((1.0 - m0) + h0_v + h1[:, None] + h23[None, :]).ravel()
        s2_p = (s0_sq + (sp1**2)[:, None] + s23[None, :]).ravel()
        s2_m = (s0_sq + (sm1**2)[:, None] + s23[None, :]).ravel()
        w_p = ((1.0 - m0) + h0_v + hp1[:, None] + h23[None, :]).ravel()
        w_m = ((1.0 - m0) + h0_v + hm1[:, None] + h23[None, :]).ravel()
        s_dot_pm = (s0_sq + (sm1 * sp1)[:, None] + s23[None, :]).ravel()

        tr_f_pm = _shamir_chiral_trace_batch(s2_m, w_m, s2_p, w_p, s_dot_pm, c0_arr, s0_arr, b_f, False)
        tr_f_00 = _shamir_chiral_trace_batch(s2_0, w_0, s2_0, w_0, s2_0, c0_arr, s0_arr, b_f, True)
        tr_pv_pm = _shamir_chiral_trace_batch(s2_m, w_m, s2_p, w_p, s_dot_pm, c0_arr, s0_arr, b_pv, False)
        tr_pv_00 = _shamir_chiral_trace_batch(s2_0, w_0, s2_0, w_0, s2_0, c0_arr, s0_arr, b_pv, True)
        acc += float(np.dot(w_flat, -(tr_f_pm - tr_f_00) + (tr_pv_pm - tr_pv_00)))

    qhat2 = (2.0 * math.sin(0.5 * q_mom)) ** 2
    return acc / (float(m_h**4) * qhat2)


def _run_pillar4_2d4star_pure_gauge_and_ls12_shamir_matching() -> Dict[str, Any]:
    # --- Part A: Native 2D_4^* DEC Pure-Gauge Complex (12 links, 32 equilateral triangles) ---
    pos_bonds, bond_to_signed, triangles = _build_2d4star_gauge_complex()
    a_lat = 8.0 ** (-0.25)

    d0_g, d1_g, _ = _eval_2d4star_gauge_bloch(np.array([0.37, -0.51, 0.29, 0.63]), pos_bonds, bond_to_signed, triangles)
    nilp_err = float(np.linalg.norm(d1_g @ d0_g))

    eps_k = 1.0e-4
    ev_sp = np.sort(
        np.linalg.eigvalsh(
            _eval_2d4star_gauge_bloch(np.array([0.0, a_lat * eps_k, 0.0, 0.0]), pos_bonds, bond_to_signed, triangles)[2]
        )
    )
    ev_tm = np.sort(
        np.linalg.eigvalsh(
            _eval_2d4star_gauge_bloch(np.array([0.0, 0.0, 0.0, a_lat * eps_k]), pos_bonds, bond_to_signed, triangles)[2]
        )
    )
    ze_zb_l1_err = float(np.max(np.abs(ev_sp - ev_tm)))

    k_ir = a_lat * np.array([1.0e-4, 2.0e-4, 3.0e-4, 4.0e-4], dtype=float)
    k_phys2_ir = float(np.sum((k_ir / a_lat) ** 2))
    d0_ir, d1_ir, _ = _eval_2d4star_gauge_bloch(k_ir, pos_bonds, bond_to_signed, triangles)
    c_trans = float(np.sort(np.linalg.eigvalsh(d1_ir.conj().T @ d1_ir))[1] / k_phys2_ir)
    c_long = float(np.real((d0_ir.conj().T @ d0_ir)[0, 0]) / k_phys2_ir)
    alpha_t, alpha_l = 1.0 / c_trans, 1.0 / c_long
    ev_phys_ir = np.sort(np.linalg.eigvalsh(alpha_t * (d1_ir.conj().T @ d1_ir) + alpha_l * (d0_ir @ d0_ir.conj().T)))
    ir_res_ac4 = 0.25 * float(np.sum(1.0 / ev_phys_ir[:4])) * k_phys2_ir

    # 4-grid scalar 2D_4^* Watson tadpole (L = 16, 24, 32, 48)
    sqrt8 = math.sqrt(8.0)
    tad_sca: Dict[int, float] = {}
    for n_l in (16, 24, 32, 48):
        m_h = n_l // 2
        kh = (2.0 * math.pi / float(n_l)) * (np.arange(m_h, dtype=float) + 0.5)
        c1 = np.cos(kh)
        h2 = 1.0 - np.cos(2.0 * kh)
        sum_h2 = h2[:, None, None, None] + h2[None, :, None, None] + h2[None, None, :, None] + h2[None, None, None, :]
        pc4 = c1[:, None, None, None] * c1[None, :, None, None] * c1[None, None, :, None] * c1[None, None, None, :]
        tad_sca[n_l] = float(np.mean(1.0 / (sqrt8 * ((1.0 / 6.0) * sum_h2 + (4.0 / 3.0) * (1.0 - pc4)))))
    i_tad_2d4_scalar = (48.0**2 * tad_sca[48] - 32.0**2 * tad_sca[32]) / (48.0**2 - 32.0**2)

    # 3-grid (L = 8, 12, 16) DEC gauge Hodge acoustic-4 & full-12 tadpoles + L = 8 plaquette trace 11/32
    tad_g_ac4: Dict[int, float] = {}
    tad_g_full12: Dict[int, float] = {}
    c_plaq_num = 0.0
    for n_l in (8, 12, 16):
        m_h = n_l // 2
        kh = (2.0 * math.pi / float(n_l)) * (np.arange(m_h, dtype=float) + 0.5)
        acc_ac4 = acc_full12 = acc_plaq = tot_w = 0.0
        for i0 in range(m_h):
            for i1 in range(i0, m_h):
                for i2 in range(i1, m_h):
                    for i3 in range(i2, m_h):
                        counts: Dict[int, int] = {}
                        for idx_v in (i0, i1, i2, i3):
                            counts[idx_v] = counts.get(idx_v, 0) + 1
                        mult = 24 // math.prod(math.factorial(cv) for cv in counts.values())
                        d0, d1, _ = _eval_2d4star_gauge_bloch(
                            np.array([kh[i0], kh[i1], kh[i2], kh[i3]]), pos_bonds, bond_to_signed, triangles
                        )
                        l1_p = alpha_t * (d1.conj().T @ d1) + alpha_l * (d0 @ d0.conj().T)
                        ev = np.sort(np.maximum(np.linalg.eigvalsh(l1_p), 1e-15))
                        acc_ac4 += float(mult) * 0.25 * float(np.sum(1.0 / ev[:4]))
                        acc_full12 += float(mult) * 0.25 * float(np.sum(1.0 / ev))
                        if n_l == 8:
                            l1_inv = np.linalg.inv(l1_p)
                            acc_plaq += float(mult) * float(np.trace(alpha_t * (d1 @ l1_inv @ d1.conj().T)).real) / 32.0
                        tot_w += float(mult)
        tad_g_ac4[n_l] = acc_ac4 / tot_w
        tad_g_full12[n_l] = acc_full12 / tot_w
        if n_l == 8:
            c_plaq_num = acc_plaq / tot_w
    i_tad_2d4_ac4 = (16.0**2 * tad_g_ac4[16] - 12.0**2 * tad_g_ac4[12]) / (16.0**2 - 12.0**2)
    i_tad_2d4_full12 = (16.0**2 * tad_g_full12[16] - 12.0**2 * tad_g_full12[12]) / (16.0**2 - 12.0**2)
    c_plaq_err = abs(c_plaq_num - 11.0 / 32.0)

    # --- Part B: Exact L_s = 12 Shamir DW-PV Conserved 1-Loop MSbar Matching ---
    ward_sh, ze_zb_sh = _shamir_ward_4x4(n_l=4, ls=8, m0=1.0, mf=0.05)

    # Brute-force 48x48 vs 12x12 chiral-block trace identity check at L_s = 12
    gammas_c, _, p_p_c, p_m_c = r61._euclidean_gammas()
    ls_12 = 12
    b_f12 = np.zeros((ls_12, ls_12), dtype=float)
    for s in range(1, ls_12):
        b_f12[s, s - 1] = -1.0
    k_t0 = np.array([0.41, 0.73, 0.29, 0.57], dtype=float)
    k_tm, k_tp = k_t0.copy(), k_t0.copy()
    k_tm[1] -= 0.225
    k_tp[1] += 0.225
    dm_48 = _build_shamir_d_4ls(k_tm, ls_12, 1.0, 0.0, gammas_c, p_p_c, p_m_c)
    dp_48 = _build_shamir_d_4ls(k_tp, ls_12, 1.0, 0.0, gammas_c, p_p_c, p_m_c)
    v0_48 = np.kron(
        np.eye(ls_12, dtype=complex),
        math.cos(k_t0[0]) * gammas_c[0] - 1j * math.sin(k_t0[0]) * np.eye(4, dtype=complex),
    )
    tr_brute_48 = float(np.trace(v0_48 @ np.linalg.inv(dm_48) @ v0_48 @ np.linalg.inv(dp_48)).real)
    tr_fast_12 = float(
        _shamir_chiral_trace_batch(
            np.array([float(np.sum(np.sin(k_tm) ** 2))]),
            np.array([float(np.sum(1.0 - np.cos(k_tm)))]),
            np.array([float(np.sum(np.sin(k_tp) ** 2))]),
            np.array([float(np.sum(1.0 - np.cos(k_tp)))]),
            np.array([float(np.dot(np.sin(k_tm), np.sin(k_tp)))]),
            np.array([math.cos(k_t0[0])]),
            np.array([math.sin(k_t0[0])]),
            b_f12,
            False,
        )[0]
    )
    trace_12_vs_48_err = abs(tr_brute_48 - tr_fast_12)

    # 3-volume (L = 16, 24, 32) x 3-momentum (q = 0.60, 0.45, 0.30) L_s = 12 Shamir DW-PV Richardson
    c_5_36pi2 = 5.0 / (36.0 * (math.pi**2))
    q_list = (0.60, 0.45, 0.30)
    p1_by_q: List[float] = []
    qh2_list: List[float] = []
    for qv in q_list:
        v16 = _shamir_vp_octant_fast(16, qv, ls=12, m0=1.0, mf=0.0)
        v24 = _shamir_vp_octant_fast(24, qv, ls=12, m0=1.0, mf=0.0)
        v32 = _shamir_vp_octant_fast(32, qv, ls=12, m0=1.0, mf=0.0)
        assert abs(v32 - v24) < abs(v24 - v16)
        v_inf = (32.0**2 * v32 - 24.0**2 * v24) / float(32.0**2 - 24.0**2)
        qh = 2.0 * math.sin(0.5 * qv)
        qh2_list.append(qh**2)
        p1_by_q.append(float(0.5 * (v_inf - (1.0 / (6.0 * (math.pi**2))) * math.log(1.0 / qh) - c_5_36pi2)))
    sl = (p1_by_q[2] - p1_by_q[1]) / (qh2_list[2] - qh2_list[1])
    p1_sh12_lin = float(p1_by_q[2] - sl * qh2_list[2])
    p1_sh12_quad = float(np.polyfit(np.asarray(qh2_list), np.asarray(p1_by_q), 2)[2])
    p1_sh12_lin_quad_diff = abs(p1_sh12_lin - p1_sh12_quad)

    # Pure-BU dimensionless 4D lattice-to-MSbar shifts (N_f^Dirac = 6 in 3-gen Pati-Salam)
    nc_ps = {"SU4": 4.0, "SU2L": 2.0, "SU2R": 2.0}
    t1_wil_ti = {k: 0.044955999 * nc for k, nc in nc_ps.items()}
    t1_sym_ti = {
        k: (0.084347 * nc - 0.044294 / nc) - 0.366262 * (nc**2 - 1.0) / (4.0 * nc) for k, nc in nc_ps.items()
    }
    delta_a_sym_sh12 = {k: -4.0 * math.pi * t1_sym_ti[k] + 4.0 * math.pi * 6.0 * p1_sh12_lin for k in nc_ps}
    delta_a_wil_sh12 = {k: -4.0 * math.pi * t1_wil_ti[k] + 4.0 * math.pi * 6.0 * p1_sh12_lin for k in nc_ps}

    alg = _compute_sympy_trace_and_phi_s9_branching()
    p4_passed = bool(
        nilp_err < 1e-14
        and ze_zb_l1_err < 1e-13
        and abs(ir_res_ac4 - 1.0) < 1e-6
        and c_plaq_err < 1e-14
        and 0.1945 < i_tad_2d4_scalar < 0.1965
        and _I_TAD_SYM_REF < i_tad_2d4_ac4 < _I_TAD_Z4_EXACT < i_tad_2d4_full12
        and ward_sh < 1e-13
        and ze_zb_sh < 1e-14
        and trace_12_vs_48_err < 1e-12
        and -0.0042 < p1_sh12_lin < -0.0031
        and p1_sh12_lin_quad_diff < 5.0e-4
        and p1_sh12_lin < 0.0 < _P1_F_2D4_WILSON_REF < _P1_F_Z4_WILSON_REF
        and alg["tr16_equal_222"]
        and alg["sin2_tw_exact"] == "3/8"
        and alg["desert_ratio_k_invariant"]
        and alg["phi_s9_branching_exact"]
    )
    return {
        "p4_passed": p4_passed,
        "nilp_err": nilp_err,
        "ze_zb_l1_err": ze_zb_l1_err,
        "ir_res_ac4": ir_res_ac4,
        "c_plaq_num": c_plaq_num,
        "c_plaq_err": c_plaq_err,
        "i_tad_2d4_scalar": i_tad_2d4_scalar,
        "i_tad_2d4_ac4": i_tad_2d4_ac4,
        "i_tad_2d4_full12": i_tad_2d4_full12,
        "ward_sh": ward_sh,
        "ze_zb_sh": ze_zb_sh,
        "trace_12_vs_48_err": trace_12_vs_48_err,
        "p1_sh12_by_q": p1_by_q,
        "p1_sh12_lin": p1_sh12_lin,
        "p1_sh12_quad": p1_sh12_quad,
        "p1_sh12_lin_quad_diff": p1_sh12_lin_quad_diff,
        "delta_a_sym_sh12": delta_a_sym_sh12,
        "delta_a_wil_sh12": delta_a_wil_sh12,
        "tr16_equal_222": alg["tr16_equal_222"],
        "sin2_tw_exact": alg["sin2_tw_exact"],
        "desert_ratio_sm": alg["desert_ratio_sm"],
        "desert_ratio_k_invariant": alg["desert_ratio_k_invariant"],
        "phi_s9_branching_exact": alg["phi_s9_branching_exact"],
    }


def run_round68_full_core(check_lean_compile: bool = False) -> Dict[str, Any]:
    """Execute all 4 pure-BU pillars for Wave 8 Stage 1 / Round 68 (`L4.4.11` & `L5.2.14`)."""
    verify_zero_exploratory_imports()
    lean = audit_lean4_section50_4d_24cell_shamir_matching(check_lean_compile=check_lean_compile)
    p1 = _run_pillar1_4d_alexander_mctague_and_pde()
    p2 = _run_pillar2_dimer_os_2d4_ctau_and_p2_peierls()
    p3 = _run_pillar3_curved_redshift_and_lorentzian_bridge()
    p4 = _run_pillar4_2d4star_pure_gauge_and_ls12_shamir_matching()

    passed = bool(lean["passed"] and p1["p1_passed"] and p2["p2_passed"] and p3["p3_passed"] and p4["p4_passed"])
    return {
        "passed_all_assertions": passed,
        "nogo_ids_closed": ("NG-IV.123a", "NG-IV.123b", "NG-IV.123c"),
        "lean": lean,
        "p1": p1,
        "p2": p2,
        "p3": p3,
        "p4": p4,
    }
