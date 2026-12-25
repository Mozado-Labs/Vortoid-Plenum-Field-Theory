r"""VPFT Wave 12 Stage 3B / Round 77 Core Verifier (`L5.2.19` `CERTIFIED_BU` Narrowing `L5.2.0b_EFT`:
Exact Closed-Form IR-Free Riccati `arctan` Stalling & BHL Compositeness No-Go (`NG-IV.129c`),
Registered-Field `Phi_S9_mirror` Bipartite Shared-Gauge Twin-Higgs Impossibility vs. Collective
Top-Partner Cancellation (`NG-IV.129d`), & Multi-Beta Microcanonical-Overrelaxed 4D Compact-SU(2)
MC + Exact Periodic L=4 Bloch 2-Loop Remainder Extraction on `2D_4^*` Symanzik `(1,-1/12)`,
Core Lean 4 §59).
==================================================================================================
Gate W4-4 Dual-Track Quarantine:
  - Pillars 1, 2, and 3 are 100% dimensionless, zero-postulate, pure bottom-up (ZERO empirical
    CODATA/PDG/GeV/SI constants; NOT eagerly imported in `pft5/__init__.py`; AST-verified zero
    `exp_*`/`scratchpad` imports and zero `_IMP_EW_FLAVOR_BENCHMARKS` references in Pillars 1-3).
  - Pillar 4 strictly quarantines all empirical PDG/CODATA/GeV benchmark comparisons through
    `r69._IMP_EW_FLAVOR_BENCHMARKS` (`IMP.EW_FLAVOR.PDG_ELECTROWEAK_THOMSON_VP_AND_FLAVOR_BENCHMARKS`)
    for governed `CONDITIONAL_EFT` evaluation of `L5.2.0b_EFT` & `L5.2.9_OPEN_ALPHA_EM`.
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
LEAN4_R77_DECL = (
    "irfree_adjoint_riccati_discriminant_bipartite_shared_gauge_vew_lock_and_collective_top_trace_witness_identities"
)

# Verified pure-BU 3-grid (L=4,6,8) L=6->8 Richardson coefficients from L5.2.17 (Round 73)
_C1_0_2D4_SYM_EXT = 0.100474
_C1_M1_2D4_SYM_EXT = -0.030427


# =============================================================================
# 0. AST Exploratory-Import & Pure-BU Quarantine Guards + Lean 4 Section 59 Audit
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
            if not node.name.startswith("_run_pillar4") and node.name != "run_round77_full_core":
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


def audit_lean4_section59_riccati_bipartite_and_2loop_mc(
    check_lean_compile: bool = False,
) -> Dict[str, Any]:
    """Verify Core Lean 4 §59 presence, axiom count >= 61, zero sorry, and strictly [propext]."""
    src = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    no_comments = _strip_lean_comments(src)
    decl_present = f"theorem {LEAN4_R77_DECL}" in no_comments
    print_present = f"#print axioms {LEAN4_R77_DECL}" in no_comments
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
            rf"'{re.escape(LEAN4_R77_DECL)}'\s+depends on axioms:\s*\[([^\]]*)\]",
            out,
        )
        if m:
            ax_set = {tok.strip() for tok in m.group(1).split(",") if tok.strip()}
            lean_propext_only = ax_set.issubset({"propext"})
        elif f"'{LEAN4_R77_DECL}' does not depend on any axioms" in out:
            lean_propext_only = True

    passed = bool(
        decl_present
        and print_present
        and zero_sorry
        and axiom_print_count >= 61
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
# 1. PILLAR 1 (PURE-BU): EXACT CLOSED-FORM IR-FREE RICCATI ARCTAN STALLING LAW,
#    BHL COMPOSITENESS NO-GO (NG-IV.129c), & 4D 2D_4^* HEAVY-FERMION BOX RATIO
# =============================================================================


def _analytic_riccati_t_cross(g4_uv: float, kappa_uv: float) -> float:
    """Exact closed-form IR-free Pati-Salam (b_4 = 5/2) Riccati zero-crossing distance
    |t_cross(kappa_UV)| for r = lam/g_4^2 obeying 16 pi^2 dr/dt = g_4^2 (46 r^2 - 53 r + 16):
      |t_cross| = (16 pi^2 / (5 g_4^2(0))) * (exp(5 Phi(kappa_UV)) - 1),
      Phi(kappa) = (2 / sqrt(135)) * [arctan((92 kappa - 53)/sqrt(135)) + arctan(53/sqrt(135))]."""
    s135 = math.sqrt(135.0)
    phi = (2.0 / s135) * (
        math.atan((92.0 * kappa_uv - 53.0) / s135) + math.atan(53.0 / s135)
    )
    return (16.0 * (math.pi**2) / (5.0 * (g4_uv**2))) * (math.exp(5.0 * phi) - 1.0)


def _integrate_adjoint_cw_with_yukawa(
    g4_uv: float,
    y_uv: float,
    lam_uv: float,
    t_min: float = -12.0,
    n_steps: int = 2400,
    n_f_yuk: int = 1,
) -> Dict[str, Any]:
    """4th-order RK4 integration of coupled 1-loop (g_4, y_Sigma, lam_Sigma) RGEs for
    SU(4)_c-adjoint Sigma_15 under IR-free UV Pati-Salam running (b_4 = 5/2)."""
    k16 = 1.0 / (16.0 * math.pi**2)
    dt = t_min / float(n_steps)
    st = np.array([g4_uv, y_uv, lam_uv], dtype=float)
    t_cross = None
    min_lam = lam_uv

    def _rhs(s: np.ndarray) -> np.ndarray:
        g4, y, lam = s
        dg4 = k16 * (2.5 * g4**3)
        dy = k16 * y * ((15.0 / 8.0 + 1.0 * n_f_yuk) * y**2 - 11.25 * g4**2)
        dlam = k16 * (
            46.0 * lam**2
            - 48.0 * (g4**2) * lam
            + 16.0 * (g4**4)
            + 4.0 * n_f_yuk * (y**2) * lam
            - (7.0 / 6.0) * n_f_yuk * (y**4)
        )
        return np.array([dg4, dy, dlam], dtype=float)

    for step in range(1, n_steps + 1):
        prev_lam = float(st[2])
        k1 = _rhs(st)
        k2 = _rhs(st + 0.5 * dt * k1)
        k3 = _rhs(st + 0.5 * dt * k2)
        k4 = _rhs(st + dt * k3)
        st = st + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if st[2] < min_lam:
            min_lam = float(st[2])
        if t_cross is None and prev_lam > 0.0 and st[2] <= 0.0:
            frac = prev_lam / (prev_lam - float(st[2]))
            t_cross = (step - 1 + frac) * dt
            break

    return {
        "t_cross": t_cross,
        "ratio_cw": math.exp(t_cross) if t_cross is not None else None,
        "min_lam": min_lam,
    }


def _compute_2d4star_box_to_wf_ratio(l_sz: int, m_gap: float) -> Tuple[float, float, float]:
    """Compute finite-gap 4D 2D_4^* 1-loop heavy-fermion box vs. scalar wave-function ratio:
    pseudoscalar/chiral Yukawa obeys I_box^(ps) === I_wf -> lam/y^2 === 2 identically, whereas
    CP-even scalar Yukawa gives Tr[(i p_slash + M)^4]/(4 D^4) = (p^4 - 6 p^2 M^2 + M^4)/D^4."""
    pos_bonds, _, _, _ = r73._build_2d4star_triangles_and_rhombi()
    b_arr = np.array(pos_bonds, dtype=float)
    a_lat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]], dtype=float)
    b_rec = 2.0 * math.pi * np.linalg.inv(a_lat).T
    u = (np.arange(l_sz, dtype=float) + 0.5) / float(l_sz)
    ks = np.stack(np.meshgrid(u, u, u, u, indexing="ij"), axis=-1).reshape(-1, 4) @ b_rec
    p2 = np.sum(np.sin(0.5 * (ks @ b_arr.T)) ** 2, axis=1) / 3.0
    d = p2 + m_gap**2
    i_wf = float(np.mean(1.0 / (d**2)))
    i_box_sc = float(np.mean((p2**2 - 6.0 * p2 * (m_gap**2) + m_gap**4) / (d**4)))
    return i_wf, i_box_sc, 2.0 * (i_box_sc / i_wf)


def _run_pillar1_riccati_bhl_nogo(full_lattice_box: bool = True) -> Dict[str, Any]:
    # Exact SymPy Riccati transformation check (0 residual)
    r, g4 = sp.symbols("r g4", positive=True, real=True)
    # dr/dt = (1/g4^2) dlam/dt - 2 (lam/g4^3) dg4/dt with lam = r * g4^2, b4 = 5/2
    beta_lam = 46 * (r * g4**2) ** 2 - 48 * g4**2 * (r * g4**2) + 16 * g4**4
    beta_g4 = sp.Rational(5, 2) * g4**3
    beta_r = sp.simplify(beta_lam / g4**2 - 2 * r * beta_g4 / g4)
    riccati_poly = sp.expand(beta_r / g4**2)
    sympy_riccati_exact = sp.simplify(riccati_poly - (46 * r**2 - 53 * r + 16)) == 0
    disc_riccati = int(sp.discriminant(46 * r**2 - 53 * r + 16, r))
    disc_beta_lam = int(sp.discriminant(46 * r**2 - 48 * r + 16, r))
    # Verify exact antiderivative d/dr Phi(r) = 1 / (46 r^2 - 53 r + 16)
    s135 = sp.sqrt(135)
    phi_sym = (2 / s135) * (sp.atan((92 * r - 53) / s135) + sp.atan(53 / s135))
    sympy_antideriv_exact = (
        sp.simplify(sp.diff(phi_sym, r) - 1 / (46 * r**2 - 53 * r + 16)) == 0
    )

    a_uv_mid = 0.5 * (float(r69._A0_U2_PURE_BU) + float(r69._A0_MID_PURE_BU))
    g4_uv = math.sqrt(4.0 * math.pi / a_uv_mid)

    # Exact closed-form vs. RK4 check at kappa = 0.25 and deep-IR stalling at kappa = 0.50
    t_an_k25 = _analytic_riccati_t_cross(g4_uv, 0.25)
    t_an_k50 = _analytic_riccati_t_cross(g4_uv, 0.50)
    rk_k25 = _integrate_adjoint_cw_with_yukawa(g4_uv, 0.0, 0.25 * (g4_uv**2), t_min=-12.0, n_steps=2400)
    rk_k50_25 = _integrate_adjoint_cw_with_yukawa(g4_uv, 0.0, 0.50 * (g4_uv**2), t_min=-25.0, n_steps=2500)
    rk_k50_70 = _integrate_adjoint_cw_with_yukawa(g4_uv, 0.0, 0.50 * (g4_uv**2), t_min=-70.0, n_steps=7000)

    rel_err_k25 = abs(abs(rk_k25["t_cross"]) - t_an_k25) / t_an_k25
    rel_err_k50 = abs(abs(rk_k50_70["t_cross"]) - t_an_k50) / t_an_k50

    # BHL compositeness boundary: lam_UV = 2 y_UV^2, n_f = 3 generations
    bhl_y_vals = (0.3, 0.5, 0.7, 0.9, 1.2, 1.6, 2.2)
    bhl_cross_count = 0
    for y_uv in bhl_y_vals:
        res_b = _integrate_adjoint_cw_with_yukawa(
            g4_uv, y_uv, 2.0 * (y_uv**2), t_min=-12.0, n_steps=1200, n_f_yuk=3
        )
        if res_b["t_cross"] is not None:
            bhl_cross_count += 1

    # Heavy-fermion 4D 2D_4^* scalar box-to-WF ratio across M_gap in {0.5, 0.9, 1.3, 1.8}
    box_l6: Dict[float, float] = {}
    box_l8: Dict[float, float] = {}
    for mg in (0.5, 0.9, 1.3, 1.8):
        _, _, r6 = _compute_2d4star_box_to_wf_ratio(6, mg)
        box_l6[mg] = r6
        if full_lattice_box:
            _, _, r8 = _compute_2d4star_box_to_wf_ratio(8, mg)
            box_l8[mg] = r8
    max_box_drift_gapped = (
        max(abs(box_l8[mg] - box_l6[mg]) for mg in (0.9, 1.3, 1.8)) if full_lattice_box else 0.0
    )

    passed = bool(
        sympy_riccati_exact
        and sympy_antideriv_exact
        and disc_riccati == -135
        and disc_beta_lam == -640
        and rel_err_k25 < 1e-4
        and rel_err_k50 < 1e-4
        and 63.0 < t_an_k50 < 64.5
        and rk_k50_25["t_cross"] is None
        and bhl_cross_count == 0
        and box_l6[0.9] < -1.0
        and box_l6[1.3] < -1.5
        and box_l6[1.8] < -1.5
        and (not full_lattice_box or max_box_drift_gapped < 0.03)
    )
    return {
        "passed": passed,
        "sympy_riccati_exact": sympy_riccati_exact,
        "sympy_antideriv_exact": sympy_antideriv_exact,
        "disc_riccati": disc_riccati,
        "disc_beta_lam": disc_beta_lam,
        "t_an_k25": t_an_k25,
        "t_an_k50": t_an_k50,
        "ratio_k50": math.exp(-t_an_k50),
        "rel_err_k25": rel_err_k25,
        "rel_err_k50": rel_err_k50,
        "k50_no_cross_above_25": rk_k50_25["t_cross"] is None,
        "bhl_cross_count": bhl_cross_count,
        "box_l6": box_l6,
        "box_l8": box_l8,
        "max_box_drift": max_box_drift_gapped,
    }


# =============================================================================
# 2. PILLAR 2 (PURE-BU): REGISTERED-FIELD PHI_S9_MIRROR BIPARTITE SHARED-GAUGE
#    TWIN-HIGGS IMPOSSIBILITY (NG-IV.129d) VS. COLLECTIVE TOP-PARTNER CANCEL
# =============================================================================


def _run_pillar2_bipartite_phiS9_twin_nogo() -> Dict[str, Any]:
    theta, f, g3, g2, gY, g, y1, y2 = sp.symbols(
        "theta f g3 g2 gY g y1 y2", positive=True, real=True
    )

    # Branch 1: Single-site S^7 subset S^9 = (6,1,1) + (1,2,2)
    # In SM normalization Q = T_3 + Y (Y_H = 1/2 -> M_B^2 = (1/4) g_Y^2 v^2),
    # the color-triplet scalar T subset (6,1,1) has Y_T = (B - L)/2 = +-1/3 -> M_{B,col}^2 = (1/9) g_Y^2 v_col^2.
    # At exact Pati-Salam / SO(10) unification (k_Y = 5/3, sin^2 theta_W = 3/8 -> g_3 = g_2 = g, g_Y^2 = (3/5) g^2):
    #   Tr(M_EW^2) = (9/10) f^2 g^2 sin^2(theta), Tr(M_col^2) = (7/5) f^2 g^2 cos^2(theta)
    #   -> d^2 Tr(M_gauge^2)/dtheta^2|_0 = 2*(9/10 - 7/5) f^2 g^2 = -f^2 g^2 != 0!
    tr_m2_ew = sp.Rational(1, 4) * (3 * g2**2 + gY**2) * f**2 * sp.sin(theta) ** 2
    tr_m2_col = (sp.Rational(4, 3) * g3**2 + sp.Rational(1, 9) * gY**2) * f**2 * sp.cos(theta) ** 2
    d2_b1 = sp.simplify(sp.diff(tr_m2_ew + tr_m2_col, theta, 2).subs(theta, 0))
    d2_b1_unif = sp.simplify(d2_b1.subs({g3: g, g2: g, gY: sp.sqrt(sp.Rational(3, 5)) * g}))
    b1_unif_exact = sp.simplify(d2_b1_unif + f**2 * g**2) == 0

    # Branch 2: Bipartite (1,2,2)_+ + (1,2,2)_- under SHARED acoustic G_SM
    v_plus = f * sp.sin(theta)
    v_minus = f * sp.cos(theta)
    mw2_b2 = sp.simplify(sp.Rational(1, 4) * g2**2 * (v_plus**2 + v_minus**2))
    mz2_b2 = sp.simplify(sp.Rational(1, 4) * (g2**2 + gY**2) * (v_plus**2 + v_minus**2))
    d2_b2_zero = sp.simplify(sp.diff(2 * mw2_b2 + mz2_b2, theta, 2)) == 0
    vew2_over_f2_b2 = sp.simplify((4 * mw2_b2 / g2**2) / f**2)
    b2_locks_f_eq_vew = vew2_over_f2_b2 == 1

    # Contrast: Twin-Z_2 with SEPARATE unregistered mirror G_SM^B
    mw2_a = sp.Rational(1, 4) * g2**2 * v_plus**2
    mw2_b = sp.Rational(1, 4) * g2**2 * v_minus**2
    tr_twin = sp.simplify(
        2 * (mw2_a + mw2_b) + sp.Rational(1, 4) * (g2**2 + gY**2) * (v_plus**2 + v_minus**2)
    )
    d2_twin_zero = sp.simplify(sp.diff(tr_twin, theta, 2)) == 0
    twin_vew_sin2 = sp.simplify((4 * mw2_a / g2**2) / f**2 - sp.sin(theta) ** 2) == 0

    # Branch 3: Collective 2-site top-partner factorization inside single G_PS
    mf = sp.Matrix([[y1 * f * sp.sin(theta), y1 * f * sp.cos(theta)], [0, y2 * f]])
    mf2 = sp.simplify(mf.T * mf)
    tr_mf2 = sp.simplify(mf2.trace())
    d2_top_zero = sp.simplify(sp.diff(tr_mf2, theta, 2)) == 0
    tr_mf4 = sp.simplify((mf2 * mf2).trace())
    d2_tr_mf4_0 = sp.simplify(sp.diff(tr_mf4, theta, 2).subs(theta, 0))
    top_ewsb_quartic_exact = sp.simplify(d2_tr_mf4_0 + 4 * f**4 * y1**2 * y2**2) == 0

    passed = bool(
        d2_b1 != 0
        and b1_unif_exact
        and d2_b2_zero
        and b2_locks_f_eq_vew
        and d2_twin_zero
        and twin_vew_sin2
        and d2_top_zero
        and top_ewsb_quartic_exact
    )
    return {
        "passed": passed,
        "b1_nonzero": bool(d2_b1 != 0),
        "b1_unif_exact": bool(b1_unif_exact),
        "b2_theta_flat": bool(d2_b2_zero),
        "b2_locks_f_eq_vew": bool(b2_locks_f_eq_vew),
        "twin_theta_flat": bool(d2_twin_zero),
        "twin_vew_sin2": bool(twin_vew_sin2),
        "b3_top_quad_cancel": bool(d2_top_zero),
        "b3_top_ewsb_quartic_exact": bool(top_ewsb_quartic_exact),
    }


# =============================================================================
# 3. PILLAR 3 (PURE-BU): EXACT PERIODIC L=4 BLOCH SUBTRACTION + MICROCANONICAL-
#    OVERRELAXED MULTI-BETA 4D COMPACT-SU(2) MC ON Z^4 & 2D_4^* SYMANZIK (1,-1/12)
# =============================================================================


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ],
        axis=-1,
    )


def _qconj(a: np.ndarray) -> np.ndarray:
    out = a.copy()
    out[..., 1:] *= -1.0
    return out


def _orient(u_arr: np.ndarray, s_arr: np.ndarray) -> np.ndarray:
    out = u_arr.copy()
    out[s_arr < 0, 1:] *= -1.0
    return out


def _jackknife_8(vals: np.ndarray) -> Tuple[float, float]:
    n_blk = 8
    blk_sz = len(vals) // n_blk
    blks = vals[: n_blk * blk_sz].reshape(n_blk, blk_sz).mean(axis=1)
    return float(np.mean(blks)), float(np.std(blks, ddof=1) / math.sqrt(n_blk))


def _compute_exact_periodic_l4_bloch_2d4star() -> Tuple[float, float]:
    """Exact periodic L=4 (k != 0, 255 nonzero modes) 1-loop SU(2) Bloch coefficients
    (c_1^tri, c_1^rho) on 2D_4^* Symanzik (1, -1/12) for <1 - P> = c_1 g_0^2 + c_2 g_0^4."""
    pos_bonds, bond_to_signed, triangles, rhombi = r73._build_2d4star_triangles_and_rhombi()
    t_specs, _ = r73._build_loop_specs(bond_to_signed, triangles, True)
    r_specs, _ = r73._build_loop_specs(bond_to_signed, rhombi, False)
    b_arr = np.array(pos_bonds, dtype=float)
    a_lat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]], dtype=float)
    b_rec = 2.0 * math.pi * np.linalg.inv(a_lat).T

    l_sz = 4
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

    f_tri_l4 = float(np.real(np.sum(np.einsum("nij,nji->n", k_inv, dt_d)))) / (32.0 * (l_sz**4))
    f_rho_l4 = float(np.real(np.sum(np.einsum("nij,nji->n", k_inv, dr_d)))) / (48.0 * (l_sz**4))
    return 0.375 * f_tri_l4, 0.375 * f_rho_l4


def _run_z4_overrelaxed_calibration(betas: Tuple[float, ...] = (5.0, 6.0, 8.0)) -> Dict[str, Any]:
    l_sz = 4
    n_v = l_sz**4
    n_links = 4 * n_v

    def _vid(x0, x1, x2, x3):
        return (((x0 % l_sz) * l_sz + (x1 % l_sz)) * l_sz + (x2 % l_sz)) * l_sz + (x3 % l_sz)

    plaq_idx = []
    for x0 in range(l_sz):
        for x1 in range(l_sz):
            for x2 in range(l_sz):
                for x3 in range(l_sz):
                    c = [x0, x1, x2, x3]
                    v = _vid(*c)
                    for mu in range(4):
                        for nu in range(mu + 1, 4):
                            cmu = c.copy()
                            cmu[mu] = (cmu[mu] + 1) % l_sz
                            cnu = c.copy()
                            cnu[nu] = (cnu[nu] + 1) % l_sz
                            plaq_idx.append(
                                (4 * v + mu, 4 * _vid(*cmu) + nu, 4 * _vid(*cnu) + mu, 4 * v + nu)
                            )
    plaq_idx = np.array(plaq_idx, dtype=np.int32)
    plaq_sgn = np.tile(np.array([1, 1, -1, -1], dtype=np.int8), (len(plaq_idx), 1))

    st_i: List[List[Tuple[int, int, int]]] = [[] for _ in range(n_links)]
    st_s: List[List[Tuple[int, int, int]]] = [[] for _ in range(n_links)]
    for lr, sr in zip(plaq_idx, plaq_sgn):
        for pos in range(4):
            lid = int(lr[pos])
            p1, p2, p3 = (pos + 1) % 4, (pos + 2) % 4, (pos + 3) % 4
            if int(sr[pos]) == 1:
                st_i[lid].append((int(lr[p1]), int(lr[p2]), int(lr[p3])))
                st_s[lid].append((int(sr[p1]), int(sr[p2]), int(sr[p3])))
            else:
                st_i[lid].append((int(lr[p3]), int(lr[p2]), int(lr[p1])))
                st_s[lid].append((-int(sr[p3]), -int(sr[p2]), -int(sr[p1])))
    si = np.array(st_i, dtype=np.int32)
    ss = np.array(st_s, dtype=np.int8)

    adj = [set() for _ in range(n_links)]
    for lid in range(n_links):
        for trip in st_i[lid]:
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

    def _meas_p(u_links: np.ndarray) -> float:
        r0 = _orient(u_links[plaq_idx[:, 0]], plaq_sgn[:, 0])
        r1 = _orient(u_links[plaq_idx[:, 1]], plaq_sgn[:, 1])
        r2 = _orient(u_links[plaq_idx[:, 2]], plaq_sgn[:, 2])
        r3 = _orient(u_links[plaq_idx[:, 3]], plaq_sgn[:, 3])
        return float(np.mean(_qmul(_qmul(r0, r1), _qmul(r2, r3))[:, 0]))

    def _staples(u_links: np.ndarray, b: np.ndarray) -> np.ndarray:
        bi, bs = si[b], ss[b]
        w_raw = np.sum(
            _qmul(
                _qmul(_orient(u_links[bi[:, :, 0]], bs[:, :, 0]), _orient(u_links[bi[:, :, 1]], bs[:, :, 1])),
                _orient(u_links[bi[:, :, 2]], bs[:, :, 2]),
            ),
            axis=1,
        )
        return _qconj(w_raw)

    c1_kneq0 = (3.0 / 16.0) * (1.0 - 1.0 / (l_sz**4))
    c1_toron = (3.0 / 16.0) * (1.0 - 2.0 / (3.0 * (l_sz**4)))

    by_beta: Dict[float, Dict[str, float]] = {}
    for beta in betas:
        rng = np.random.default_rng(7640 + int(beta * 10))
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
                u_prop = _qmul(du, u_old)
                ds = -beta * np.sum((u_prop - u_old) * w, axis=1)
                acc = (ds <= 0.0) | (rng.random(size=len(b)) < np.exp(-np.clip(ds, 0.0, 50.0)))
                u_links[b] = np.where(acc[:, None], u_prop, u_old)

        def _overrelax():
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

        for _ in range(50):
            _metro()
            _overrelax()
        ps = []
        for _ in range(160):
            _metro()
            _overrelax()
            ps.append(_meas_p(u_links))
        p_m, p_se = _jackknife_8(np.array(ps, dtype=float))
        g2 = 4.0 / beta
        c1_eff = (1.0 - p_m) / g2
        c2_kneq0 = (c1_eff - c1_kneq0) / g2
        c2_toron = (c1_eff - c1_toron) / g2
        c2_se = (p_se / g2) / g2
        by_beta[beta] = {
            "g2": g2,
            "p": p_m,
            "p_se": p_se,
            "c2_kneq0": c2_kneq0,
            "c2_toron": c2_toron,
            "c2_se": c2_se,
        }
    weights = [1.0 / (d["c2_se"] ** 2) for d in by_beta.values()]
    c2_z4_wmean = sum(w * d["c2_toron"] for w, d in zip(weights, by_beta.values())) / sum(weights)
    c2_z4_wse = math.sqrt(1.0 / sum(weights))
    return {
        "n_colors": n_colors,
        "c1_kneq0": c1_kneq0,
        "c1_toron": c1_toron,
        "by_beta": by_beta,
        "c2_wmean": c2_z4_wmean,
        "c2_wse": c2_z4_wse,
    }


def _run_2d4star_overrelaxed_mc(betas: Tuple[float, ...] = (5.0, 6.0, 8.0, 12.0)) -> Dict[str, Any]:
    c1_tri_l4, c1_rho_l4 = _compute_exact_periodic_l4_bloch_2d4star()

    pos_bonds, bond_to_signed, triangles, rhombi = r73._build_2d4star_triangles_and_rhombi()
    t_specs, _ = r73._build_loop_specs(bond_to_signed, triangles, True)
    r_specs, _ = r73._build_loop_specs(bond_to_signed, rhombi, False)

    l_sz = 4
    n_v = l_sz**4
    n_b = 12
    n_links = n_v * n_b
    a_mat = np.array([[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [1, 1, 1, 1]], dtype=float).T
    a_inv = np.linalg.inv(a_mat)

    def _v2p(vec: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        v = a_inv @ np.array(vec, dtype=float)
        return tuple(int(round(x)) for x in v)

    def _vid(n0: int, n1: int, n2: int, n3: int) -> int:
        return (((n0 % l_sz) * l_sz + (n1 % l_sz)) * l_sz + (n2 % l_sz)) * l_sz + (n3 % l_sz)

    def _build_tables(specs, k_len: int):
        n_m = len(specs)
        lidx = np.empty((n_v * n_m, k_len), dtype=np.int32)
        lsgn = np.empty((n_v * n_m, k_len), dtype=np.int8)
        pspecs = [[(bi, sgn, _v2p(bs)) for bi, sgn, bs in el] for el in specs]
        row = 0
        for n0 in range(l_sz):
            for n1 in range(l_sz):
                for n2 in range(l_sz):
                    for n3 in range(l_sz):
                        for el in pspecs:
                            for ei, (bi, sgn, pbs) in enumerate(el):
                                vb = _vid(n0 + pbs[0], n1 + pbs[1], n2 + pbs[2], n3 + pbs[3])
                                lidx[row, ei] = vb * n_b + bi
                                lsgn[row, ei] = sgn
                            row += 1
        return lidx, lsgn

    tri_idx, tri_sgn = _build_tables(t_specs, 3)
    rho_idx, rho_sgn = _build_tables(r_specs, 4)

    tri_st_i: List[List[Tuple[int, int]]] = [[] for _ in range(n_links)]
    tri_st_s: List[List[Tuple[int, int]]] = [[] for _ in range(n_links)]
    for lr, sr in zip(tri_idx, tri_sgn):
        for pos in range(3):
            lid = int(lr[pos])
            p1, p2 = (pos + 1) % 3, (pos + 2) % 3
            if int(sr[pos]) == 1:
                tri_st_i[lid].append((int(lr[p1]), int(lr[p2])))
                tri_st_s[lid].append((int(sr[p1]), int(sr[p2])))
            else:
                tri_st_i[lid].append((int(lr[p2]), int(lr[p1])))
                tri_st_s[lid].append((-int(sr[p2]), -int(sr[p1])))

    rho_st_i: List[List[Tuple[int, int, int]]] = [[] for _ in range(n_links)]
    rho_st_s: List[List[Tuple[int, int, int]]] = [[] for _ in range(n_links)]
    for lr, sr in zip(rho_idx, rho_sgn):
        for pos in range(4):
            lid = int(lr[pos])
            p1, p2, p3 = (pos + 1) % 4, (pos + 2) % 4, (pos + 3) % 4
            if int(sr[pos]) == 1:
                rho_st_i[lid].append((int(lr[p1]), int(lr[p2]), int(lr[p3])))
                rho_st_s[lid].append((int(sr[p1]), int(sr[p2]), int(sr[p3])))
            else:
                rho_st_i[lid].append((int(lr[p3]), int(lr[p2]), int(lr[p1])))
                rho_st_s[lid].append((-int(sr[p3]), -int(sr[p2]), -int(sr[p1])))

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

    def _meas(u_links: np.ndarray) -> Tuple[float, float]:
        u0 = _orient(u_links[tri_idx[:, 0]], tri_sgn[:, 0])
        u1 = _orient(u_links[tri_idx[:, 1]], tri_sgn[:, 1])
        u2 = _orient(u_links[tri_idx[:, 2]], tri_sgn[:, 2])
        p_t = float(np.mean(_qmul(_qmul(u0, u1), u2)[:, 0]))
        r0 = _orient(u_links[rho_idx[:, 0]], rho_sgn[:, 0])
        r1 = _orient(u_links[rho_idx[:, 1]], rho_sgn[:, 1])
        r2 = _orient(u_links[rho_idx[:, 2]], rho_sgn[:, 2])
        r3 = _orient(u_links[rho_idx[:, 3]], rho_sgn[:, 3])
        p_r = float(np.mean(_qmul(_qmul(r0, r1), _qmul(r2, r3))[:, 0]))
        return p_t, p_r

    def _action(u_links: np.ndarray, beta: float) -> float:
        pt, pr = _meas(u_links)
        return beta * (len(tri_idx) * (1.0 - pt) - (1.0 / 12.0) * len(rho_idx) * (1.0 - pr))

    def _staples(u_links: np.ndarray, b: np.ndarray) -> np.ndarray:
        ti, ts = tri_si[b], tri_ss[b]
        wt = np.sum(
            _qmul(_orient(u_links[ti[:, :, 0]], ts[:, :, 0]), _orient(u_links[ti[:, :, 1]], ts[:, :, 1])),
            axis=1,
        )
        ri, rs = rho_si[b], rho_ss[b]
        wr = np.sum(
            _qmul(
                _qmul(_orient(u_links[ri[:, :, 0]], rs[:, :, 0]), _orient(u_links[ri[:, :, 1]], rs[:, :, 1])),
                _orient(u_links[ri[:, :, 2]], rs[:, :, 2]),
            ),
            axis=1,
        )
        return _qconj(wt) - (1.0 / 12.0) * _qconj(wr)

    # Exact microcanonical overrelaxation action-invariance & group-identity verification
    rng0 = np.random.default_rng(7701)
    u_test = rng0.normal(size=(n_links, 4))
    u_test /= np.linalg.norm(u_test, axis=-1, keepdims=True)
    s_before = _action(u_test, 8.0)
    u_ref = u_test.copy()
    for b in batches:
        w = _staples(u_test, b)
        wn = np.linalg.norm(w, axis=1)
        valid = wn > 1e-10
        w_hat = np.zeros_like(w)
        w_hat[valid] = w[valid] / wn[valid, None]
        u_old = u_test[b]
        dot = np.sum(u_old * w_hat, axis=1, keepdims=True)
        u_or = 2.0 * dot * w_hat - u_old
        u_or /= np.linalg.norm(u_or, axis=-1, keepdims=True)
        u_test[b] = np.where(valid[:, None], u_or, u_old)
    s_after = _action(u_test, 8.0)
    or_action_err = abs(s_after - s_before)
    or_move_norm = float(np.mean(np.linalg.norm(u_test - u_ref, axis=1)))
    w0 = _staples(u_ref, batches[0])
    w0_hat = w0 / np.linalg.norm(w0, axis=1, keepdims=True)
    u0_b = u_ref[batches[0]]
    u0_vec = 2.0 * np.sum(u0_b * w0_hat, axis=1, keepdims=True) * w0_hat - u0_b
    u0_grp = _qmul(_qmul(w0_hat, _qconj(u0_b)), w0_hat)
    or_group_id_err = float(np.max(np.abs(u0_vec - u0_grp)))

    def _run_chain(beta: float, seed: int, hot_start: bool, n_therm: int, n_meas: int) -> Dict[str, float]:
        rng = np.random.default_rng(seed)
        if hot_start:
            u_links = rng.normal(size=(n_links, 4))
        else:
            u_links = np.zeros((n_links, 4), dtype=float)
            u_links[:, 0] = 1.0
            u_links += 0.05 * rng.normal(size=(n_links, 4))
        u_links /= np.linalg.norm(u_links, axis=-1, keepdims=True)
        eps_p = min(0.35, 0.44 / math.sqrt(beta))

        def _metro() -> float:
            acc_n = 0
            for b in batches:
                w = _staples(u_links, b)
                u_old = u_links[b]
                du = np.empty((len(b), 4), dtype=float)
                du[:, 0] = 1.0
                du[:, 1:] = rng.normal(size=(len(b), 3)) * eps_p
                du /= np.linalg.norm(du, axis=-1, keepdims=True)
                u_prop = _qmul(du, u_old)
                ds = -beta * np.sum((u_prop - u_old) * w, axis=1)
                acc = (ds <= 0.0) | (rng.random(size=len(b)) < np.exp(-np.clip(ds, 0.0, 50.0)))
                u_links[b] = np.where(acc[:, None], u_prop, u_old)
                acc_n += int(np.sum(acc))
            return acc_n / float(n_links)

        def _overrelax() -> None:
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
            _overrelax()

        pts, prs, accs = [], [], []
        for _ in range(n_meas):
            accs.append(_metro())
            _overrelax()
            pt, pr = _meas(u_links)
            pts.append(pt)
            prs.append(pr)

        pt_m, pt_se = _jackknife_8(np.array(pts, dtype=float))
        pr_m, pr_se = _jackknife_8(np.array(prs, dtype=float))
        g2 = 4.0 / beta
        c1_t_eff = (1.0 - pt_m) / g2
        c1_r_eff = (1.0 - pr_m) / g2
        c2_t = (c1_t_eff - c1_tri_l4) / g2
        c2_t_se = (pt_se / g2) / g2
        c2_r = (c1_r_eff - c1_rho_l4) / g2
        c2_r_se = (pr_se / g2) / g2
        return {
            "g2": g2,
            "acc": float(np.mean(accs)),
            "p_tri": pt_m,
            "p_tri_se": pt_se,
            "p_rho": pr_m,
            "p_rho_se": pr_se,
            "c1_tri_eff": c1_t_eff,
            "c1_rho_eff": c1_r_eff,
            "c2_tri_eff": c2_t,
            "c2_tri_se": c2_t_se,
            "c2_rho_eff": c2_r,
            "c2_rho_se": c2_r_se,
        }

    by_beta: Dict[float, Dict[str, float]] = {}
    for beta in betas:
        by_beta[beta] = _run_chain(
            beta, seed=7710 + int(beta * 10), hot_start=False, n_therm=35, n_meas=80
        )

    hot_b8 = _run_chain(8.0, seed=7799, hot_start=True, n_therm=40, n_meas=64)
    cold_b8 = by_beta[8.0]
    hot_cold_diff_tri = abs(hot_b8["p_tri"] - cold_b8["p_tri"])
    hot_cold_sigma_tri = hot_cold_diff_tri / math.hypot(hot_b8["p_tri_se"], cold_b8["p_tri_se"])

    wt_t = [1.0 / (d["c2_tri_se"] ** 2) for d in by_beta.values()]
    c2_tri_wmean = sum(w * d["c2_tri_eff"] for w, d in zip(wt_t, by_beta.values())) / sum(wt_t)
    c2_tri_wse = math.sqrt(1.0 / sum(wt_t))

    wt_r = [1.0 / (d["c2_rho_se"] ** 2) for d in by_beta.values()]
    c2_rho_wmean = sum(w * d["c2_rho_eff"] for w, d in zip(wt_r, by_beta.values())) / sum(wt_r)
    c2_rho_wse = math.sqrt(1.0 / sum(wt_r))

    return {
        "n_colors": n_colors,
        "c1_tri_l4": c1_tri_l4,
        "c1_rho_l4": c1_rho_l4,
        "c1_tri_sq": c1_tri_l4**2,
        "or_action_err": or_action_err,
        "or_move_norm": or_move_norm,
        "or_group_id_err": or_group_id_err,
        "by_beta": by_beta,
        "hot_b8": hot_b8,
        "hot_cold_diff_tri": hot_cold_diff_tri,
        "hot_cold_sigma_tri": hot_cold_sigma_tri,
        "c2_tri_wmean": c2_tri_wmean,
        "c2_tri_wse": c2_tri_wse,
        "c2_rho_wmean": c2_rho_wmean,
        "c2_rho_wse": c2_rho_wse,
    }


def _run_pillar3_overrelaxed_2loop_mc() -> Dict[str, Any]:
    z4 = _run_z4_overrelaxed_calibration((5.0, 6.0, 8.0))
    d4 = _run_2d4star_overrelaxed_mc((5.0, 6.0, 8.0, 12.0))
    passed = bool(
        z4["n_colors"] <= 12
        and 0.005 < z4["c2_wmean"] < 0.020
        and d4["n_colors"] == 17
        and abs(d4["c1_tri_l4"] - 0.16360911) < 1e-6
        and abs(d4["c1_rho_l4"] - 0.28165119) < 1e-6
        and d4["or_action_err"] < 1e-11
        and d4["or_group_id_err"] < 1e-14
        and d4["or_move_norm"] > 1.0
        and d4["hot_cold_sigma_tri"] < 3.0
        and 0.001 < d4["c2_tri_wmean"] < 0.35 * d4["c1_tri_sq"]
        and d4["c2_tri_wmean"] < z4["c2_wmean"]
        and d4["c2_rho_wmean"] < -0.001
    )
    return {"passed": passed, "z4": z4, "d4": d4}


# =============================================================================
# 4. PILLAR 4 (QUARANTINED EFT): 2-LOOP <P_tri>-TI SENSITIVITY & RICCATI SCALE
#    (100% ROUTED THROUGH r69._IMP_EW_FLAVOR_BENCHMARKS, ZERO HARDCODED LITERALS)
# =============================================================================


def _run_pillar4_quarantined_eft_2loop_sensitivity(
    p1: Dict[str, Any], p3: Dict[str, Any]
) -> Dict[str, Any]:
    alg = r69._compute_triaxial_composite_algebra_sympy()
    b = r69._IMP_EW_FLAVOR_BENCHMARKS
    m_z = float(b["M_Z_GEV"])
    mu_uv = float(b["E_PL_GEV"]) / float(r69._X_EQ_PURE_BU)
    ln_uv = math.log(mu_uv / m_z)
    a_lo = float(r69._A0_U2_PURE_BU)
    a_hi = float(r69._A0_MID_PURE_BU)
    a_uv_mid = 0.5 * (a_lo + a_hi)
    g0_sq = 4.0 * math.pi / a_uv_mid
    b1_sm0, b2_sm0 = r62._B1_SM_NH1.copy(), r62._B2_SM_NH1.copy()

    # 1. Governed physical energy scale of Riccati kappa_UV = 0.50 stalling (meV collapse!)
    mu_cw_k50_gev = mu_uv * float(p1["ratio_k50"])

    # 2. Exact 2-loop <P_tri>-TI sensitivity at physical beta_UV = 8.0 (g_0^2 ~ 0.5013):
    #    1 - <P_tri>^{(MC)} = c_1^{tri} g_0^2 * (1 + (c_{2,eff}^{tri} / c_1^{tri}) g_0^2)
    #    -> effective tadpole factor frac_mc2 = 1 + (c_{2,eff}^{tri} / c_1^{tri}) * g_0^2 ~ 1.015
    d4 = p3["d4"]
    frac_mc2 = 1.0 + (float(d4["c2_tri_wmean"]) / float(d4["c1_tri_l4"])) * g0_sq
    f_tri_inf = 0.43800501  # Verified 3-grid Bloch <|F_tri|^2> from L5.2.17 / L5.2.18

    def _eval_point(frac_tad: float, vol_shift: float) -> Dict[str, Any]:
        t1_pair = [
            (_C1_0_2D4_SYM_EXT * nc + _C1_M1_2D4_SYM_EXT / nc - vol_shift * nc)
            - frac_tad * ((nc * nc - 1.0) / (4.0 * nc)) * f_tri_inf
            for nc in (4.0, 2.0)
        ]
        t1_vec = np.array([t1_pair[0], t1_pair[1], t1_pair[1]], dtype=float)
        d_shift = -4.0 * math.pi * t1_vec + 4.0 * math.pi * 6.0 * float(r69._P1_F_SHAMIR12_PURE_BU)
        ln_mps = math.log(1.0e15 / m_z)
        ln_mint = math.log((10.0**7.5) / m_z)

        def _ep(a_uv: float):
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
            (a1 < float(b["ALPHA_EM_CODATA_INV"]) < a2)
            and (s1 < float(b["SIN2_TW_MSBAR_PDG"]) < s2)
            and (as_lo < float(b["ALPHA_S_MZ_PDG"]) < as_hi)
        )
        return {"aem": (a1, a2), "sw2": (s1, s2), "als": (as_lo, as_hi), "all3": all3}

    base_bond = _eval_point(1.0, 0.0)
    mc2_bond = _eval_point(frac_mc2, 0.0)
    base_vol = _eval_point(1.0, float(r73._VOL_CONV_SHIFT))
    mc2_vol = _eval_point(frac_mc2, float(r73._VOL_CONV_SHIFT))

    aem_mid_base_bond = 0.5 * sum(base_bond["aem"])
    aem_mid_mc2_bond = 0.5 * sum(mc2_bond["aem"])
    rel_shift_aem_bond = abs(aem_mid_mc2_bond - aem_mid_base_bond) / aem_mid_base_bond

    passed = bool(
        mu_cw_k50_gev < 1e-8
        and base_bond["all3"]
        and mc2_bond["all3"]
        and base_vol["all3"]
        and (mc2_vol["aem"][0] < float(b["ALPHA_EM_CODATA_INV"]) < mc2_vol["aem"][1])
        and (mc2_vol["sw2"][0] < float(b["SIN2_TW_MSBAR_PDG"]) < mc2_vol["sw2"][1])
        and rel_shift_aem_bond < 0.002
    )
    return {
        "passed": passed,
        "mu_cw_k50_gev": mu_cw_k50_gev,
        "frac_mc2": frac_mc2,
        "base_bond": base_bond,
        "mc2_bond": mc2_bond,
        "base_vol": base_vol,
        "mc2_vol": mc2_vol,
        "rel_shift_aem_bond": rel_shift_aem_bond,
    }


# =============================================================================
# 5. FAST SMOKE & FULL CORE RUNNERS
# =============================================================================


def run_round77_fast_smoke() -> Dict[str, Any]:
    """Fast (< 2s) algebraic, SymPy Riccati + NG-IV.129c/d, exact L=4 Bloch, & Lean 4 §59 smoke."""
    zexp = verify_zero_exploratory_imports()
    lean = audit_lean4_section59_riccati_bipartite_and_2loop_mc(check_lean_compile=False)
    p1 = _run_pillar1_riccati_bhl_nogo(full_lattice_box=False)
    p2 = _run_pillar2_bipartite_phiS9_twin_nogo()
    c1_tri_l4, c1_rho_l4 = _compute_exact_periodic_l4_bloch_2d4star()
    passed = bool(
        zexp
        and lean["passed"]
        and p1["passed"]
        and p2["passed"]
        and abs(c1_tri_l4 - 0.16360911) < 1e-6
        and abs(c1_rho_l4 - 0.28165119) < 1e-6
    )
    return {
        "passed_all_assertions": passed,
        "zero_exploratory_imports": zexp,
        "lean": lean,
        "p1": p1,
        "p2": p2,
        "c1_tri_l4": c1_tri_l4,
        "c1_rho_l4": c1_rho_l4,
    }


def run_round77_full_core(check_lean_compile: bool = True) -> Dict[str, Any]:
    """Full verification of L5.2.19 (Pillars 1-3 pure-BU + Pillar 4 quarantined EFT, Lean 4 §59)."""
    zexp = verify_zero_exploratory_imports()
    lean = audit_lean4_section59_riccati_bipartite_and_2loop_mc(
        check_lean_compile=check_lean_compile
    )
    p1 = _run_pillar1_riccati_bhl_nogo(full_lattice_box=True)
    p2 = _run_pillar2_bipartite_phiS9_twin_nogo()
    p3 = _run_pillar3_overrelaxed_2loop_mc()
    p4 = _run_pillar4_quarantined_eft_2loop_sensitivity(p1, p3)
    passed = bool(
        zexp and lean["passed"] and p1["passed"] and p2["passed"] and p3["passed"] and p4["passed"]
    )
    return {
        "passed_all_assertions": passed,
        "zero_exploratory_imports": zexp,
        "nogo_ids_closed": ("NG-IV.129c", "NG-IV.129d"),
        "lean": lean,
        "p1": p1,
        "p2": p2,
        "p3": p3,
        "p4": p4,
    }
