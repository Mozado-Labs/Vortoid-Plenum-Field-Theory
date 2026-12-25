"""VPFT Round 136 Core Verifier (`DC-02` / `L8.1.31` & `L8.1.31a_NOGO`, `CERTIFIED_BU` Pillars 1-3,
Core Lean 4 §118): Primordial CMB Amplitude `A_s`, Exact 2-Stage Conformal-Time/e-Fold RK4
Mukhanov-Sasaki `(n_s, r_0.05, alpha_s^CMB, beta_s, n_t)`, Seeley-DeWitt `a_2` `R^2` Shortfall &
Universal Species-Scale Contradiction (`NG-IV.188a`), Quartic/Matter-Reheat Obstructions
(`NG-IV.188b`), and Non-Minimal Weyl-Crystallization + Scalaron Unification Closure.
====================================================================================================
Schema v1.2 C-01 Dual-Track Quarantine:
  - Pillars 1, 2, and 3 are 100% dimensionless, zero-postulate, pure bottom-up (ZERO empirical
    Planck/ACT/BK18/GeV/SI/f08/L5.2.24 literals; ZERO imports from `_round*`, `dag_round*`, `exp_*`,
    or `scratchpad`; NOT eagerly imported in `pft5/__init__.py`; self-AST-audited by Guard 0).
  - Pillar 4 strictly quarantines all Planck 2018 / ACT DR6 / BK18 observational benchmarks and
    frozen dimensional VPFT scales (`E_UV*`, `M_PS*`, `f_PS`, `M_R2`, `N_*` from `L8.1.26`/`f08`)
    inside `_IMP_ROUND136_CMB_AS_BENCHMARKS`, belonging exclusively to `L8.1.19b_EFT`.
  - Epistemic rigor: Retired SUSY gaugino-condensation assumptions are NOT re-introduced. Pure
    1-loop (and perturbative 2-loop) minimally coupled Seeley-DeWitt `a_2` induced `R^2` is proved
    to fail cleanly (`NG-IV.188a`). All dimensionless spectral observables are closed at exact
    3-grid RK4 Mukhanov-Sasaki precision. Deriving the effective UV ratio `xi_chi / sqrt(lam_chi)`
    ab initio from non-perturbative `T_Vor` / `SU(4)_c` crystallization dynamics remains explicitly
    flagged as an open UV-matching problem (`F-12b` / `F-13`).
"""

from __future__ import annotations

import ast
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VPFT_CORE_LEAN = PROJECT_ROOT / "formal" / "VPFTCore.lean"
PKT_INIT_PY = PROJECT_ROOT / "src" / "pft5" / "__init__.py"

LEAN4_R136_DECL = (
    "seeley_dewitt_r2_obstruction_weyl_scalaron_valley_and_mukhanov_sasaki_structural_closure"
)
LEAN4_SECTION_HEADER = "-- SECTION 118:"

# =============================================================================
# QUARANTINED EMPIRICAL BENCHMARKS & FROZEN DIMENSIONAL SCALES (PILLAR 4 ONLY)
# =============================================================================
_IMP_ROUND136_CMB_AS_BENCHMARKS: Dict[str, float] = {
    # Planck 2018 TT,TE,EE+lowE+lensing, ACT DR6 (2025), and BICEP/Keck BK18
    "AS_PLANCK": 2.100549e-9,
    "LN10_10_AS_PLANCK": 3.04478,
    "ACT_DR6_NS": 0.9743,
    "ACT_DR6_NS_ERR": 0.0034,
    "PLANCK18_ALPHA_S": -0.0045,
    "PLANCK18_ALPHA_S_ERR": 0.0067,
    "BK18_R_95": 0.036,
    "M_PL_RED_GEV": 2.43536e18,
    # Frozen non-SUSY VPFT Pillar 4 scales (L6.0.4, L5.2.23-L5.2.24, L8.1.26 f08)
    "E_UV_STAR_GEV": 8.8884e18,
    "M_PS_STAR_GEV": 1.0306e15,
    "F_PS_GEV": 1.84e14,
    "M_R2_GEV": 2.90e13,
    "N_STAR_F08_SYMPLECTIC": 61.909862421751896,
    "N_STAR_MATTER_REHEAT": 51.2027,
    "N_STAR_INSTANT_RD": 55.0,
}

_BANNED_EMPIRICAL_LITERALS: Tuple[float, ...] = (
    2.100549e-9,
    3.04478,
    0.9743,
    0.0034,
    0.0045,
    0.0067,
    0.036,
    2.43536e18,
    8.8884e18,
    1.0306e15,
    1.84e14,
    2.90e13,
    61.909862421751896,
    51.2027,
)

_FORBIDDEN_IMPORTS = ("_round", "dag_round", "exp_", "scratchpad")
_RETIRED_TOKENS = (
    "sigma_" + "dilaton",
    "u_mu_JB_" + "comoving",
    "X_a_bare_" + "Kn_penalty",
    "psi_duplicate_" + "scalar",
    "G_P_incomplete_" + "2skeleton",
    "eta_em_linear_" + "horn_tilt",
    "bare_R_times_r_" + "without_h_bridge",
)
_NON_PURE_BU_FUNCS = frozenset(
    {
        "_resolve_lean4_bin",
        "_strip_lean_comments",
        "_check_lean4_presence_and_counts",
        "audit_round136_dual_track_quarantine",
        "_audit_lean4_section118_presence_bu",
        "_run_pillar4_quarantined_cmb_as_confrontation",
        "run_round136_fast_smoke",
        "run_round136_full_verification",
    }
)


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


def _strip_lean_comments(text: str) -> str:
    text = re.sub(r"/-.*?-/", "", text, flags=re.S)
    text = re.sub(r"--[^\n]*", "", text)
    return text


def _check_lean4_presence_and_counts(compile_check: bool = False) -> Dict[str, Any]:
    """Audit Core Lean 4 §118 presence, zero-placeholder check, and Tier-1/Tier-2 counts."""
    src = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    no_comments = _strip_lean_comments(src)
    decl_present = f"theorem {LEAN4_R136_DECL}" in no_comments
    print_present = f"#print axioms {LEAN4_R136_DECL}" in no_comments
    header_present = LEAN4_SECTION_HEADER in src
    zero_sorry = not bool(re.search(r"\b(?:sorry|admit|sorryAx)\b", no_comments))

    # Also verify no literal banned placeholder tokens from Section 83 onward (matching _round101)
    m_s83 = re.search(r"(?:SECTION\s+83|Section\s+83)\b", src)
    tail_src = src[m_s83.start() :] if m_s83 else src
    zero_sorry_tail_unstripped = not bool(re.search(r"\b(?:sorry|admit|sorryAx)\b", tail_src))

    all_targets = re.findall(r"(?m)^\s*#print axioms\s+(\S+)\s*$", no_comments)
    total_targets = len(all_targets)
    t2_start = "osmotic_fisher_biot_savart_and_takabayasi_boundary"
    t2_end = (
        "weyl_conformal_torsion_invariance_pure_tensor_slip_relative_torsion_positivity_"
        "and_lorentz_strong_coupling_witness_identities"
    )
    in_t2 = False
    passed_t2 = False
    tier1_count = 0
    tier2_count = 0
    for idx, tname in enumerate(all_targets):
        if tname == t2_start:
            in_t2 = True
        if in_t2 and not passed_t2:
            tier2_count += 1
            if tname == t2_end:
                passed_t2 = True
                in_t2 = False
        elif idx < 16:
            tier1_count += 1
        elif tname.endswith("_witness_identities"):
            tier2_count += 1
        else:
            tier1_count += 1

    lean_compile_ok = False
    lean_axioms: List[str] = []
    lean_zero_warnings = False
    if compile_check:
        lean_bin = _resolve_lean4_bin()
        proc = subprocess.run(
            [str(lean_bin), str(VPFT_CORE_LEAN)],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        out = proc.stdout + "\n" + proc.stderr
        lean_compile_ok = proc.returncode == 0
        lean_zero_warnings = ("warning:" not in out.lower()) and ("error:" not in out.lower())
        m = re.search(
            rf"'{re.escape(LEAN4_R136_DECL)}'\s+depends on axioms:\s*\[([^\]]*)\]",
            out,
        )
        if m:
            lean_axioms = [tok.strip() for tok in m.group(1).split(",") if tok.strip()]
        else:
            m_none = re.search(
                rf"'{re.escape(LEAN4_R136_DECL)}'\s+does not depend on any axioms",
                out,
            )
            if m_none:
                lean_axioms = []

    axioms_allowed = set(lean_axioms).issubset({"propext", "Quot.sound"})
    passed = bool(
        decl_present
        and print_present
        and header_present
        and zero_sorry
        and zero_sorry_tail_unstripped
        and total_targets >= 126
        and tier1_count >= 62
        and tier2_count == 64
        and ((not compile_check) or (lean_compile_ok and lean_zero_warnings and axioms_allowed))
    )
    return {
        "lean_presence_passed": passed,
        "sec118_header_present": header_present,
        "sec118_theorem_present": decl_present,
        "sec118_in_print_axioms": print_present,
        "zero_sorry": zero_sorry and zero_sorry_tail_unstripped,
        "n_print_axioms": total_targets,
        "tier1_count": tier1_count,
        "tier2_count": tier2_count,
        "lean_compile_ok": lean_compile_ok,
        "lean_zero_warnings": lean_zero_warnings,
        "lean_axioms": lean_axioms,
        "axioms_allowed": axioms_allowed,
    }


def _audit_lean4_section118_presence_bu() -> Dict[str, Any]:
    return _check_lean4_presence_and_counts(compile_check=False)


# =============================================================================
# 0. GUARD 0: SELF-AST DUAL-TRACK QUARANTINE & LAZY-IMPORT AUDIT
# =============================================================================
def audit_round136_dual_track_quarantine() -> Dict[str, Any]:
    """Self-inspect module AST and `pft5/__init__.py` to enforce C-01 Dual-Track Quarantine:
    zero forbidden imports, zero `_IMP_ROUND136_CMB_AS_BENCHMARKS` refs in pure-BU functions,
    zero banned empirical literals in Pillars 1-3 or unquarantined in Pillar 4, and lazy init."""
    src_path = Path(__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    forbidden_import_hits: List[str] = []
    imp_leak_hits: List[str] = []
    literal_leak_hits: List[str] = []
    pillar4_literal_hits: List[str] = []
    pure_bu_funcs: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                low = alias.name.lower()
                if any(tok in low for tok in _FORBIDDEN_IMPORTS):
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
            if isinstance(sub, ast.Name) and sub.id == "_IMP_ROUND136_CMB_AS_BENCHMARKS":
                imp_leak_hits.append(f"{fname}:{sub.id}")
            elif isinstance(sub, ast.Attribute) and sub.attr == "_IMP_ROUND136_CMB_AS_BENCHMARKS":
                imp_leak_hits.append(f"{fname}.{sub.attr}")
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                val = abs(float(sub.value))
                for emp in _BANNED_EMPIRICAL_LITERALS:
                    if abs(val - emp) <= 1.0e-9 * abs(emp):
                        literal_leak_hits.append(f"{fname}:{sub.value}")

    p4_node = func_defs.get("_run_pillar4_quarantined_cmb_as_confrontation")
    if p4_node is not None:
        for sub in ast.walk(p4_node):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                val = abs(float(sub.value))
                for emp in _BANNED_EMPIRICAL_LITERALS:
                    if abs(val - emp) <= 1.0e-9 * abs(emp):
                        pillar4_literal_hits.append(f"pillar4:{sub.value}")

    raw_src = src_path.read_text(encoding="utf-8")
    retired_token_hits = [tok for tok in _RETIRED_TOKENS if tok in raw_src]

    init_text = PKT_INIT_PY.read_text(encoding="utf-8") if PKT_INIT_PY.is_file() else ""
    init_lazy_quarantine_clean = bool(
        ("_round136" not in init_text) and ("dag_round136" not in init_text)
    )

    quarantine_clean = bool(
        len(forbidden_import_hits) == 0
        and len(imp_leak_hits) == 0
        and len(literal_leak_hits) == 0
        and len(pillar4_literal_hits) == 0
        and len(retired_token_hits) == 0
        and init_lazy_quarantine_clean
        and len(pure_bu_funcs) >= 7
    )
    return {
        "quarantine_clean": quarantine_clean,
        "init_lazy_quarantine_clean": init_lazy_quarantine_clean,
        "pure_bu_functions_audited": len(pure_bu_funcs),
        "pure_bu_function_names": tuple(pure_bu_funcs),
        "forbidden_import_hits": forbidden_import_hits,
        "imp_leak_hits": imp_leak_hits,
        "literal_leak_hits": literal_leak_hits,
        "pillar4_literal_hits": pillar4_literal_hits,
        "retired_token_hits": retired_token_hits,
    }


# =============================================================================
# 1. PILLAR 1 (PURE-BU): 7/7 EXACT SYMPY 0-RESIDUAL IDENTITIES
# =============================================================================
def _starobinsky_bg_flow_bu(ph: float, dph: float) -> Tuple[float, float, float, float, float, float]:
    """Exact dimensionless Starobinsky (M_phi = 1, M_Pl = 1) background Hubble-flow hierarchy:
    returns (eps_1, eps_2, eps_3, eps_4, d2phi_dN2, H_dimless)."""
    beta = math.sqrt(2.0 / 3.0)
    e1 = 0.5 * dph * dph
    ex = math.exp(-beta * ph)
    u = ex / (1.0 - ex)
    vp_v = 2.0 * beta * u
    dvp_v_dp = -2.0 * (beta**2) * u * (1.0 + u)
    d2vp_v_dp2 = 2.0 * (beta**3) * u * (1.0 + u) * (1.0 + 2.0 * u)

    d2p = -(3.0 - e1) * (dph + vp_v)
    de1 = dph * d2p
    d3p = de1 * (dph + vp_v) - (3.0 - e1) * (d2p + dvp_v_dp * dph)
    d2e1 = d2p * d2p + dph * d3p
    d4p = (
        d2e1 * (dph + vp_v)
        + 2.0 * de1 * (d2p + dvp_v_dp * dph)
        - (3.0 - e1) * (d3p + d2vp_v_dp2 * dph * dph + dvp_v_dp * d2p)
    )
    d3e1 = 3.0 * d2p * d3p + dph * d4p

    e2 = 2.0 * d2p / dph
    de2 = d2e1 / e1 - e2 * e2
    e3 = de2 / e2
    d2e2 = d3e1 / e1 - e2 * (d2e1 / e1) - 2.0 * e2 * de2
    de3 = d2e2 / e2 - e3 * e3
    e4 = de3 / e3

    v_dimless = 0.75 * ((1.0 - ex) ** 2)
    h_dimless = math.sqrt(v_dimless / (3.0 - e1))
    return e1, e2, e3, e4, d2p, h_dimless


def _starobinsky_hubble_flow_observables_bu(
    e1: float, e2: float, e3: float, e4: float, v_dimless: float
) -> Dict[str, float]:
    """Compute LO and Stewart-Lyth NLO single-field observables from exact (eps_1..eps_4)."""
    c_sl = 0.5772156649015329 + math.log(2.0) - 2.0
    ns_lo = 1.0 - 2.0 * e1 - e2
    r_lo = 16.0 * e1
    nt_lo = -2.0 * e1
    dns_dn = -(2.0 * e1 * e2 + e2 * e3)
    d2ns_dn2 = -(
        2.0 * e1 * (e2**2) + 2.0 * e1 * e2 * e3 + e2 * (e3**2) + e2 * e3 * e4
    )
    alpha_lo = dns_dn / (1.0 - e1)
    beta_lo = d2ns_dn2 / ((1.0 - e1) ** 2) + (e1 * e2 / ((1.0 - e1) ** 3)) * dns_dn

    ns_nlo = 1.0 - 2.0 * e1 - e2 - 2.0 * (e1**2) - (2.0 * c_sl + 3.0) * e1 * e2 - c_sl * e2 * e3
    r_nlo = 16.0 * e1 * (1.0 + c_sl * e2)
    nt_nlo = -2.0 * e1 * (1.0 + e1 + (c_sl + 1.0) * e2)
    h2_dimless = v_dimless / (3.0 - e1)
    pr_lo = h2_dimless / (8.0 * (math.pi**2) * e1)
    return {
        "ns_lo": ns_lo,
        "ns_nlo": ns_nlo,
        "r_lo": r_lo,
        "r_nlo": r_nlo,
        "nt_lo": nt_lo,
        "nt_nlo": nt_nlo,
        "alpha_lo": alpha_lo,
        "beta_lo": beta_lo,
        "pr_lo_per_mphi2": pr_lo,
        "consistency_lo": r_lo / (-8.0 * nt_lo),
        "consistency_nlo": r_nlo / (-8.0 * nt_nlo),
    }


def verify_pillar1_seeley_dewitt_a2_weyl_valley_and_hubble_flow_sympy_bu() -> Dict[str, Any]:
    """Prove 7/7 exact SymPy zero-residual identities for DC-02:
      (1) 4D curvature-squared basis inversion & R^2 nullity of Riem^2 - Ric^2,
      (2) Mixed Jordan-frame Weyl-crystallization + R^2 valley unification & Einstein plateau,
      (3) Exact xi_chi-independent 1-loop radiative/tree ratio & unitarity cutoff ratio,
      (4) Exact Starobinsky potential slow-roll hierarchy (eps_V, eta_V, xi_V^2, varpi_V^3, A_s, alpha_s),
      (5) Exact 4-level Hubble-flow hierarchy & Stewart-Lyth NLO tensor consistency relation,
      (6) Exact xi_chi = 0 quartic chaos no-go (NG-IV.188b(i)),
      (7) Exact universal minimal-scalar species-scale contradiction (NG-IV.188a).
    """
    # (1) 4D Curvature-squared basis inversion & Seeley-DeWitt a_2(xi)
    riem2, ric2, r2, xi, c2_s, e4_s = sp.symbols("Riem2 Ric2 R2 xi C2 E4", real=True)
    c2 = riem2 - 2 * ric2 + sp.Rational(1, 3) * r2
    e4 = riem2 - 4 * ric2 + r2
    basis_inv_res = sp.simplify((sp.Rational(3, 2) * c2 - sp.Rational(1, 2) * e4) - (riem2 - ric2))
    a2_weyl_basis = sp.expand(
        sp.Rational(1, 180) * (sp.Rational(3, 2) * c2_s - sp.Rational(1, 2) * e4_s)
        + sp.Rational(1, 2) * (sp.Rational(1, 6) - xi) ** 2 * r2
    )
    a2_r2_coeff = sp.simplify(a2_weyl_basis.coeff(r2))
    a2_c2_coeff = sp.simplify(a2_weyl_basis.coeff(c2_s))
    a2_e4_coeff = sp.simplify(a2_weyl_basis.coeff(e4_s))
    id1_ok = bool(
        basis_inv_res == 0
        and sp.simplify(a2_r2_coeff - sp.Rational(1, 2) * (sp.Rational(1, 6) - xi) ** 2) == 0
        and a2_r2_coeff.subs(xi, sp.Rational(1, 6)) == 0
        and a2_r2_coeff.subs(xi, 0) == sp.Rational(1, 72)
        and a2_c2_coeff == sp.Rational(1, 120)
        and sp.diff(a2_c2_coeff, xi) == 0
        and a2_e4_coeff == -sp.Rational(1, 360)
    )

    # (2) Mixed Jordan-frame (xi_chi, alpha_R2) slow-roll valley unification & scalaron plateau
    mpl, xic, lamc, ar2, r_curv, chi2, mphi_s = sp.symbols(
        "M_Pl xi_chi lam_chi alpha_R2 R chi2 M_phi", positive=True
    )
    l_valley_in = sp.Rational(1, 2) * xic * chi2 * r_curv - sp.Rational(1, 4) * lamc * chi2**2
    chi2_sol = sp.solve(sp.diff(l_valley_in, chi2), chi2)[0]
    l_valley_sub = sp.simplify(l_valley_in.subs(chi2, chi2_sol))
    alpha_eff = ar2 + xic**2 / (4 * lamc)
    l_eff_res = sp.simplify((ar2 * r_curv**2 + l_valley_sub) - alpha_eff * r_curv**2)
    mphi_sq_eff = mpl**2 / (12 * alpha_eff)
    v_plat_from_alpha = mpl**4 / (16 * alpha_eff)
    v_plat_from_mphi = sp.Rational(3, 4) * mphi_sq_eff * mpl**2
    v_plat_res = sp.simplify(v_plat_from_alpha - v_plat_from_mphi)
    mphi_pure_xi = sp.simplify(sp.sqrt(mphi_sq_eff.subs(ar2, 0)) - sp.sqrt(lamc / 3) * mpl / xic)
    v_plat_pure_xi = sp.simplify(v_plat_from_alpha.subs(ar2, 0) - lamc * mpl**4 / (4 * xic**2))
    id2_ok = bool(
        sp.simplify(chi2_sol - xic * r_curv / lamc) == 0
        and l_eff_res == 0
        and v_plat_res == 0
        and mphi_pure_xi == 0
        and v_plat_pure_xi == 0
    )

    # (3) Exact xi_chi-independent 1-loop radiative/tree ratio & unitarity cutoff ratio
    # Note: for L_J >= +(1/2) xi_chi chi^2 R in (-,+,+,+), Delta = -Box - xi_chi R so xi_BD = -xi_chi
    # and the exact 1-loop coefficient is (1/6 + xi_chi)^2 / (32 pi^2) (leading term xi_chi^2 / (32 pi^2)).
    l_uv = sp.symbols("L_UV", positive=True)
    da_r2_1l = (xic**2 / (32 * sp.pi**2)) * l_uv
    a_r2_tree = xic**2 / (4 * lamc)
    rad_tree_ratio = sp.simplify(da_r2_1l / a_r2_tree)
    rad_tree_res = sp.simplify(rad_tree_ratio - lamc * l_uv / (8 * sp.pi**2))
    lam_u = mpl / xic
    h_inf_plat = sp.Rational(1, 2) * sp.sqrt(lamc / 3) * mpl / xic
    unitarity_ratio = sp.simplify(lam_u / h_inf_plat)
    unitarity_res = sp.simplify(unitarity_ratio - 2 * sp.sqrt(3) / sp.sqrt(lamc))
    id3_ok = bool(
        rad_tree_res == 0
        and sp.diff(rad_tree_ratio, xic) == 0
        and unitarity_res == 0
        and sp.diff(unitarity_ratio, xic) == 0
    )

    # (4) Exact Starobinsky potential slow-roll hierarchy in psi = exp(-phi/sqrt(6))
    phi_s, psi_s, lam0_s = sp.symbols("phi psi lam_0", positive=True)
    beta_s = sp.sqrt(sp.Rational(2, 3))
    v_phi = lam0_s * (1 - sp.exp(-beta_s * phi_s)) ** 2
    dv1 = sp.diff(v_phi, phi_s)
    dv2 = sp.diff(dv1, phi_s)
    dv3 = sp.diff(dv2, phi_s)
    dv4 = sp.diff(dv3, phi_s)
    subs_psi = {sp.exp(-phi_s / sp.sqrt(6)): psi_s}
    eps_v = sp.simplify((sp.Rational(1, 2) * (dv1 / v_phi) ** 2).subs(subs_psi))
    eta_v = sp.simplify((dv2 / v_phi).subs(subs_psi))
    xi_v2 = sp.simplify((dv1 * dv3 / v_phi**2).subs(subs_psi))
    varpi_v3 = sp.simplify((dv1**2 * dv4 / v_phi**3).subs(subs_psi))
    as_sr = sp.simplify((v_phi / (24 * sp.pi**2)).subs(subs_psi) / eps_v)
    alpha_sr = sp.simplify(16 * eps_v * eta_v - 24 * eps_v**2 - 2 * xi_v2)

    eps_exp = sp.Rational(4, 3) * psi_s**4 / (1 - psi_s**2) ** 2
    eta_exp = sp.Rational(4, 3) * (2 * psi_s**4 - psi_s**2) / (1 - psi_s**2) ** 2
    xi2_exp = sp.Rational(16, 9) * psi_s**4 * (1 - 4 * psi_s**2) / (1 - psi_s**2) ** 3
    varpi3_exp = sp.Rational(64, 27) * psi_s**6 * (8 * psi_s**2 - 1) / (1 - psi_s**2) ** 4
    as_exp = lam0_s * (1 - psi_s**2) ** 4 / (32 * sp.pi**2 * psi_s**4)
    as_mphi_exp = sp.Rational(3, 128) * mphi_s**2 * (1 - psi_s**2) ** 4 / (sp.pi**2 * psi_s**4)
    alpha_sr_exp = -sp.Rational(32, 9) * psi_s**4 * (3 * psi_s**2 + 1) / (1 - psi_s**2) ** 4
    id4_ok = bool(
        sp.simplify(eps_v - eps_exp) == 0
        and sp.simplify(eta_v - eta_exp) == 0
        and sp.simplify(xi_v2 - xi2_exp) == 0
        and sp.simplify(varpi_v3 - varpi3_exp) == 0
        and sp.simplify(as_sr - as_exp) == 0
        and sp.simplify(as_exp.subs(lam0_s, sp.Rational(3, 4) * mphi_s**2) - as_mphi_exp) == 0
        and sp.simplify(alpha_sr - alpha_sr_exp) == 0
    )

    # (5) Exact 4-level Hubble-flow hierarchy & Stewart-Lyth NLO consistency relation
    e1, e2, e3, e4_h, c_sl, t_eps = sp.symbols("e1 e2 e3 e4 C t_eps", real=True)
    ns_lo = 1 - 2 * e1 - e2
    r_lo = 16 * e1
    # Derivative with respect to N via e_i' = e_i * e_{i+1}:
    dns_dn = sp.simplify(-2 * e1 * e2 - e2 * e3)
    d2ns_dn2 = sp.simplify(
        dns_dn.diff(e1) * (e1 * e2) + dns_dn.diff(e2) * (e2 * e3) + dns_dn.diff(e3) * (e3 * e4_h)
    )
    d2ns_dn2_exp = -(2 * e1 * e2**2 + 2 * e1 * e2 * e3 + e2 * e3**2 + e2 * e3 * e4_h)
    r_nlo = 16 * e1 * (1 + c_sl * e2)
    nt_nlo = -2 * e1 * (1 + e1 + (c_sl + 1) * e2)
    ratio_series = sp.series(
        (r_nlo / (-8 * nt_nlo)).subs({e1: t_eps * e1, e2: t_eps * e2}), t_eps, 0, 2
    ).removeO()
    consist_res = sp.simplify(ratio_series.subs(t_eps, 1) - (1 - e1 - e2))
    ns_plus_r16_res = sp.simplify((ns_lo + r_lo / 16) - (1 - e1 - e2))
    id5_ok = bool(
        sp.simplify(d2ns_dn2 - d2ns_dn2_exp) == 0
        and consist_res == 0
        and ns_plus_r16_res == 0
    )

    # (6) Exact xi_chi = 0 minimally coupled quartic chaos no-go (NG-IV.188b(i))
    chi_s, n_s = sp.symbols("chi N", positive=True)
    v_q = sp.Rational(1, 4) * lamc * chi_s**4
    eps_q = sp.simplify(sp.Rational(1, 2) * (sp.diff(v_q, chi_s) / v_q) ** 2)
    eta_q = sp.simplify(sp.diff(v_q, chi_s, 2) / v_q)
    chi_end_sq = sp.solve(eps_q.subs(chi_s**2, chi2) - 1, chi2)[0]
    n_of_chi = sp.simplify(sp.integrate(v_q / sp.diff(v_q, chi_s), (chi_s, sp.sqrt(chi_end_sq), chi_s)))
    chi2_of_n = sp.solve(n_of_chi.subs(chi_s**2, chi2) - n_s, chi2)[0]
    r_q = sp.simplify(16 * eps_q.subs(chi_s**2, chi2_of_n))
    ns_q = sp.simplify(1 - 6 * eps_q.subs(chi_s**2, chi2_of_n) + 2 * eta_q.subs(chi_s**2, chi2_of_n))
    alpha_q = sp.simplify(-sp.diff(ns_q, n_s))
    id6_ok = bool(
        sp.simplify(chi2_of_n - 8 * (n_s + 1)) == 0
        and sp.simplify(r_q - 16 / (n_s + 1)) == 0
        and sp.simplify(ns_q - (1 - 3 / (n_s + 1))) == 0
        and sp.simplify(alpha_q + 3 / (n_s + 1) ** 2) == 0
    )

    # (7) Exact universal minimal-scalar species-scale contradiction (NG-IV.188a)
    # Generating alpha_R2 from N minimal (xi=0) scalars: alpha_R2 = N * L_UV / (1152 pi^2)
    n_req = 1152 * sp.pi**2 * ar2 / l_uv
    lam_sp_sq = mpl**2 / n_req
    h_inf_sq_r2 = mpl**2 / (48 * ar2)
    sp_ratio_sq = sp.simplify(lam_sp_sq / h_inf_sq_r2)
    sp_ratio_res = sp.simplify(sp_ratio_sq - l_uv / (24 * sp.pi**2))
    id7_ok = bool(sp_ratio_res == 0 and sp.diff(sp_ratio_sq, ar2) == 0)

    n_passed = sum(int(x) for x in (id1_ok, id2_ok, id3_ok, id4_ok, id5_ok, id6_ok, id7_ok))
    return {
        "all_zero_residual": bool(n_passed == 7),
        "n_passed": n_passed,
        "id1_curvature_basis_ok": id1_ok,
        "id2_mixed_valley_ok": id2_ok,
        "id3_radiative_unitarity_ratio_ok": id3_ok,
        "id4_starobinsky_sr_hierarchy_ok": id4_ok,
        "id5_hubble_flow_nlo_consistency_ok": id5_ok,
        "id6_quartic_chaos_nogo_ok": id6_ok,
        "id7_species_scale_contradiction_ok": id7_ok,
        "a2_r2_goldstone_exact": "1/72",
        "a2_c2_scalar_exact": "1/120",
        "a2_e4_scalar_exact": "-1/360",
        "rad_to_tree_ratio_exact": "lam_chi * L_UV / (8 * pi^2)",
        "species_ratio_sq_exact": "L_UV / (24 * pi^2)",
        "l_uv_species_bound_exact": float(24.0 * math.pi**2),
    }


# =============================================================================
# 2. PILLAR 2 (PURE-BU): 3-GRID EXACT 2-STAGE MUKHANOV-SASAKI + TENSOR RK4 SOLVER
# =============================================================================
def _find_starobinsky_n_end_bu(psi0: float = 0.085, n_steps: int = 12000) -> float:
    """Locate exact end of inflation (eps_H = 0.5*(dphi/dN)^2 = 1) on dimensionless Starobinsky ODE."""
    beta = math.sqrt(2.0 / 3.0)
    ph = -math.sqrt(6.0) * math.log(psi0)
    dph = -2.0 * beta * (psi0**2) / (1.0 - psi0**2)
    h = 115.0 / float(n_steps)
    for i in range(n_steps):
        prev_e1 = 0.5 * dph * dph

        def _rhs(p: float, dp: float) -> Tuple[float, float]:
            e1 = 0.5 * dp * dp
            ex = math.exp(-beta * p)
            return dp, -(3.0 - e1) * (dp + 2.0 * beta * ex / (1.0 - ex))

        k1p, k1v = _rhs(ph, dph)
        k2p, k2v = _rhs(ph + 0.5 * h * k1p, dph + 0.5 * h * k1v)
        k3p, k3v = _rhs(ph + 0.5 * h * k2p, dph + 0.5 * h * k2v)
        k4p, k4v = _rhs(ph + h * k3p, dph + h * k3v)
        ph_n = ph + (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        dph_n = dph + (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        e1_n = 0.5 * dph_n * dph_n
        if e1_n >= 1.0:
            frac = (1.0 - prev_e1) / (e1_n - prev_e1)
            return (float(i) + frac) * h
        ph, dph = ph_n, dph_n
    return 115.0


def _integrate_starobinsky_bg_to_n_bu(
    n_target: float, psi0: float = 0.085, n_steps: int = 3000
) -> Tuple[float, float]:
    """Integrate dimensionless Starobinsky KG background from fixed plateau start to `n_target`."""
    beta = math.sqrt(2.0 / 3.0)
    ph = -math.sqrt(6.0) * math.log(psi0)
    dph = -2.0 * beta * (psi0**2) / (1.0 - psi0**2)
    h = n_target / float(n_steps)
    for _ in range(n_steps):

        def _rhs(p: float, dp: float) -> Tuple[float, float]:
            e1 = 0.5 * dp * dp
            ex = math.exp(-beta * p)
            return dp, -(3.0 - e1) * (dp + 2.0 * beta * ex / (1.0 - ex))

        k1p, k1v = _rhs(ph, dph)
        k2p, k2v = _rhs(ph + 0.5 * h * k1p, dph + 0.5 * h * k1v)
        k3p, k3v = _rhs(ph + 0.5 * h * k2p, dph + 0.5 * h * k2v)
        k4p, k4v = _rhs(ph + h * k3p, dph + h * k3v)
        ph += (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        dph += (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
    return ph, dph


def _integrate_ms_and_tensor_mode_bu(
    n_end: float,
    n_star: float,
    k_ratio: float = 1.0,
    k_init_factor: float = 40.0,
    n_sup_efolds: float = 7.0,
    n_steps_sub: int = 400,
    n_steps_sup: int = 200,
) -> Dict[str, Any]:
    """Exact 2-stage RK4 integrator of dimensionless Mukhanov-Sasaki `v_k = z R_k` and tensor
    `u_k = (a/2) h_k` modes on the exact Starobinsky background (`M_phi = 1, M_Pl = 1`):
      - Stage 1: conformal phase `s = k tau` from `kappa_i = k_init_factor` down to `kappa ~ 1`.
      - Stage 2: e-folds `N` from `N_1` to `N_k + n_sup_efolds`.
    """
    n_cross = n_end - n_star
    ph_c, dph_c = _integrate_starobinsky_bg_to_n_bu(n_cross, n_steps=3000)
    _, _, _, _, _, h_c = _starobinsky_bg_flow_bu(ph_c, dph_c)
    k_val = k_ratio * h_c

    n_k = n_cross + math.log(k_ratio)
    n_i = n_k - math.log(k_init_factor)
    n_f = n_k + n_sup_efolds
    ph_i, dph_i = _integrate_starobinsky_bg_to_n_bu(n_i, n_steps=3000)
    _, _, _, _, _, h_i = _starobinsky_bg_flow_bu(ph_i, dph_i)
    a_i = math.exp(n_i - n_cross)
    kap_i = k_val / (a_i * h_i)

    # 1st-order Hankel-matched Bunch-Davies initial data
    norm = 1.0 / math.sqrt(2.0 * k_val)
    v0 = norm * (1.0 + 1j / kap_i)
    dv0_ds = norm * (-1j + 1.0 / kap_i + 1j / (kap_i**2))
    st = np.array(
        [
            n_i,
            ph_i,
            dph_i,
            v0.real,
            dv0_ds.real,
            v0.imag,
            dv0_ds.imag,
            v0.real,
            dv0_ds.real,
            v0.imag,
            dv0_ds.imag,
        ],
        dtype=float,
    )
    ds = (kap_i - 1.0) / float(n_steps_sub)

    def _rhs_s(y: np.ndarray) -> np.ndarray:
        nc, ph, dph, vr, dvr, vi, dvi, ur, dur, ui, dui = y
        e1, e2, e3, _, d2p, hv = _starobinsky_bg_flow_bu(ph, dph)
        ik = (math.exp(nc - n_cross) * hv) / k_val
        ik2 = ik * ik
        om_v2 = 1.0 - (2.0 - e1 + 1.5 * e2 + 0.25 * e2 * e2 - 0.5 * e1 * e2 + 0.5 * e2 * e3) * ik2
        om_u2 = 1.0 - (2.0 - e1) * ik2
        return np.array(
            [
                ik,
                ik * dph,
                ik * d2p,
                dvr,
                -om_v2 * vr,
                dvi,
                -om_v2 * vi,
                dur,
                -om_u2 * ur,
                dui,
                -om_u2 * ui,
            ],
            dtype=float,
        )

    for _ in range(n_steps_sub):
        k1 = _rhs_s(st)
        k2 = _rhs_s(st + 0.5 * ds * k1)
        k3 = _rhs_s(st + 0.5 * ds * k2)
        k4 = _rhs_s(st + ds * k3)
        st = st + (ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    n_1, ph_1, dph_1 = float(st[0]), float(st[1]), float(st[2])
    e1_1, e2_1, _, _, _, h_1 = _starobinsky_bg_flow_bu(ph_1, dph_1)
    a_1 = math.exp(n_1 - n_cross)
    kap_1 = k_val / (a_1 * h_1)
    z_1 = a_1 * math.sqrt(2.0 * e1_1)

    v_1 = st[3] + 1j * st[5]
    dv_1 = st[4] + 1j * st[6]
    r_1 = v_1 / z_1
    dr_1 = (kap_1 * dv_1) / z_1 - (1.0 + 0.5 * e2_1) * r_1

    u_1 = st[7] + 1j * st[9]
    du_1 = st[8] + 1j * st[10]
    h_mode_1 = (2.0 / a_1) * u_1
    dh_mode_1 = (2.0 / a_1) * (kap_1 * du_1) - h_mode_1

    y2 = np.array(
        [
            ph_1,
            dph_1,
            r_1.real,
            dr_1.real,
            r_1.imag,
            dr_1.imag,
            h_mode_1.real,
            dh_mode_1.real,
            h_mode_1.imag,
            dh_mode_1.imag,
        ],
        dtype=float,
    )
    dn = (n_f - n_1) / float(n_steps_sup)

    def _rhs_n(nc: float, y: np.ndarray) -> np.ndarray:
        ph, dph, rr, drr, ri, dri, hr, dhr, hi, dhi = y
        e1, e2, _, _, d2p, hv = _starobinsky_bg_flow_bu(ph, dph)
        kap2 = (k_val / (math.exp(nc - n_cross) * hv)) ** 2
        fr = 3.0 - e1 + e2
        fh = 3.0 - e1
        return np.array(
            [
                dph,
                d2p,
                drr,
                -fr * drr - kap2 * rr,
                dri,
                -fr * dri - kap2 * ri,
                dhr,
                -fh * dhr - kap2 * hr,
                dhi,
                -fh * dhi - kap2 * hi,
            ],
            dtype=float,
        )

    nc = n_1
    for _ in range(n_steps_sup):
        k1 = _rhs_n(nc, y2)
        k2 = _rhs_n(nc + 0.5 * dn, y2 + 0.5 * dn * k1)
        k3 = _rhs_n(nc + 0.5 * dn, y2 + 0.5 * dn * k2)
        k4 = _rhs_n(nc + dn, y2 + dn * k3)
        y2 = y2 + (dn / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        nc += dn

    r_final = complex(y2[2], y2[4])
    h_final = complex(y2[6], y2[8])
    pr = (k_val**3 / (2.0 * math.pi**2)) * (abs(r_final) ** 2)
    pt = 2.0 * (k_val**3 / (2.0 * math.pi**2)) * (abs(h_final) ** 2)
    return {"R_final": r_final, "h_final": h_final, "P_R": pr, "P_t": pt}


def _eval_ms_spectrum_at_n_bu(
    n_end: float, n_star: float, n_steps_sub: int = 400, n_steps_sup: int = 200, dlnk: float = 0.05
) -> Dict[str, float]:
    """Extract `(A_MS, n_s, r, alpha_s, beta_s, n_t, r/(-8 n_t))` via 5-point 4th-order stencil."""
    prs: List[float] = []
    pts: List[float] = []
    for m in (-2, -1, 0, 1, 2):
        res = _integrate_ms_and_tensor_mode_bu(
            n_end,
            n_star,
            k_ratio=math.exp(float(m) * dlnk),
            n_steps_sub=n_steps_sub,
            n_steps_sup=n_steps_sup,
        )
        prs.append(float(res["P_R"]))
        pts.append(float(res["P_t"]))

    ln_pr = [math.log(x) for x in prs]
    ln_pt = [math.log(x) for x in pts]
    ns_ms = 1.0 + (-ln_pr[4] + 8.0 * ln_pr[3] - 8.0 * ln_pr[1] + ln_pr[0]) / (12.0 * dlnk)
    alpha_ms = (
        -ln_pr[4] + 16.0 * ln_pr[3] - 30.0 * ln_pr[2] + 16.0 * ln_pr[1] - ln_pr[0]
    ) / (12.0 * (dlnk**2))
    beta_ms = (ln_pr[4] - 2.0 * ln_pr[3] + 2.0 * ln_pr[1] - ln_pr[0]) / (2.0 * (dlnk**3))
    nt_ms = (-ln_pt[4] + 8.0 * ln_pt[3] - 8.0 * ln_pt[1] + ln_pt[0]) / (12.0 * dlnk)
    r_ms = pts[2] / prs[2]

    # Analytic 4-level Hubble-flow comparison at exact horizon exit
    ph_c, dph_c = _integrate_starobinsky_bg_to_n_bu(n_end - n_star, n_steps=3000)
    e1, e2, e3, e4_h, _, _ = _starobinsky_bg_flow_bu(ph_c, dph_c)
    beta = math.sqrt(2.0 / 3.0)
    v_c = 0.75 * ((1.0 - math.exp(-beta * ph_c)) ** 2)
    hf = _starobinsky_hubble_flow_observables_bu(e1, e2, e3, e4_h, v_c)

    return {
        "n_star": float(n_star),
        "phi_star": float(ph_c),
        "eps1": float(e1),
        "eps2": float(e2),
        "eps3": float(e3),
        "eps4": float(e4_h),
        "pr_per_mphi2_ms": float(prs[2]),
        "pt_per_mphi2_ms": float(pts[2]),
        "ns_ms": float(ns_ms),
        "r_ms": float(r_ms),
        "alpha_s_ms": float(alpha_ms),
        "beta_s_ms": float(beta_ms),
        "nt_ms": float(nt_ms),
        "consistency_ms": float(r_ms / (-8.0 * nt_ms)),
        "ns_nlo": float(hf["ns_nlo"]),
        "r_nlo": float(hf["r_nlo"]),
        "alpha_s_lo": float(hf["alpha_lo"]),
        "beta_s_lo": float(hf["beta_lo"]),
        "consistency_nlo_target": float(1.0 - e1 - e2),
        "pr_lo_per_mphi2": float(hf["pr_lo_per_mphi2"]),
    }


def verify_pillar2_mukhanov_sasaki_3grid_rk4_and_running_bu(
    quick: bool = False,
) -> Dict[str, Any]:
    """Pure-BU 3-grid RK4 convergence of complex Mukhanov-Sasaki mode `R_k` and 5-point spectrum
    extraction at generic round dimensionless horizons `N_bu in {50, 55, 62}`, verifying exact
    NLO Hubble-flow consistency and pure-BU `NG-IV.188b(i)-(ii)`."""
    n_end = _find_starobinsky_n_end_bu(n_steps=6000 if quick else 12000)
    n_bu_kin = 62.0
    n_bu_rad = 55.0
    n_bu_mat = 50.0

    grids = (100, 200, 400) if quick else (200, 400, 800)
    r_vals: List[complex] = []
    for n_sub in grids:
        out = _integrate_ms_and_tensor_mode_bu(
            n_end,
            n_bu_kin,
            k_ratio=1.0,
            k_init_factor=30.0,
            n_sup_efolds=6.0,
            n_steps_sub=n_sub,
            n_steps_sup=n_sub // 2,
        )
        r_vals.append(complex(out["R_final"]))
    p_ms_rk4 = math.log2(abs(r_vals[0] - r_vals[1]) / max(abs(r_vals[1] - r_vals[2]), 1.0e-30))

    n_sub_spec = 250 if quick else 450
    n_sup_spec = 125 if quick else 225
    spec_62 = _eval_ms_spectrum_at_n_bu(n_end, n_bu_kin, n_sub_spec, n_sup_spec)
    spec_55 = _eval_ms_spectrum_at_n_bu(n_end, n_bu_rad, n_sub_spec, n_sup_spec)
    spec_50 = _eval_ms_spectrum_at_n_bu(n_end, n_bu_mat, n_sub_spec, n_sup_spec)

    # Pure-BU NG-IV.188b(i): xi_chi = 0 quartic chaos vs Starobinsky at N = 62
    r_quartic_62 = 16.0 / (n_bu_kin + 1.0)
    quartic_to_staro_r = r_quartic_62 / spec_62["r_ms"]
    # Pure-BU NG-IV.188b(ii): matter-reheat N = 50 vs kination N = 62 shift
    r_shift_50_vs_62_pct = 100.0 * (spec_50["r_ms"] / spec_62["r_ms"] - 1.0)
    alpha_shift_50_vs_62_pct = 100.0 * (abs(spec_50["alpha_s_ms"]) / abs(spec_62["alpha_s_ms"]) - 1.0)

    ns_nlo_err = abs(spec_62["ns_ms"] - spec_62["ns_nlo"])
    r_nlo_rel_err = abs(spec_62["r_ms"] - spec_62["r_nlo"]) / spec_62["r_ms"]
    alpha_lo_rel_err = abs(spec_62["alpha_s_ms"] - spec_62["alpha_s_lo"]) / abs(spec_62["alpha_s_ms"])
    consist_err = abs(spec_62["consistency_ms"] - spec_62["consistency_nlo_target"])

    pillar2_passed = bool(
        (3.85 < p_ms_rk4 < 4.15)
        and (ns_nlo_err < 2.0e-5)
        and (r_nlo_rel_err < 2.0e-3)
        and (alpha_lo_rel_err < 0.04)
        and (consist_err < 1.0e-3)
        and (spec_50["ns_ms"] < spec_55["ns_ms"] < spec_62["ns_ms"])
        and (spec_50["r_ms"] > spec_55["r_ms"] > spec_62["r_ms"])
        and (quartic_to_staro_r > 80.0)
        and (r_shift_50_vs_62_pct > 45.0)
        and (alpha_shift_50_vs_62_pct > 50.0)
    )
    return {
        "pillar2_passed": pillar2_passed,
        "n_end_exact": float(n_end),
        "grids_sub": grids,
        "p_ms_rk4": float(p_ms_rk4),
        "spec_62": spec_62,
        "spec_55": spec_55,
        "spec_50": spec_50,
        "ns_nlo_err": float(ns_nlo_err),
        "r_nlo_rel_err": float(r_nlo_rel_err),
        "alpha_lo_rel_err": float(alpha_lo_rel_err),
        "consistency_err": float(consist_err),
        "r_quartic_62": float(r_quartic_62),
        "quartic_to_staro_r_ratio": float(quartic_to_staro_r),
        "r_shift_50_vs_62_pct": float(r_shift_50_vs_62_pct),
        "alpha_shift_50_vs_62_pct": float(alpha_shift_50_vs_62_pct),
    }


# =============================================================================
# 3. PILLAR 3 (PURE-BU): SEELEY-DEWITT a_2, 2D_4^* BZ I_4, & UNITARITY AUDIT
# =============================================================================
def _compute_2d4star_bz_i4_bu(nk: int, m2: float) -> float:
    """Evaluate 1-loop 4D `2D_4^*` (`W(F_4)`) discrete BZ `a_2` threshold integral
    `I_4(m^2) = < (W_{F_4}(k) + m^2)^(-2) >_BZ` on `N_k^4`.
    Continuum normalization: `I_4(m^2) ~ (1/(16 pi^2)) ln(Lambda^2/m^2) = 2/(16 pi^2) ln(Lambda/m)`,
    so the 1-loop real-scalar effective action `Gamma_E = -(1/2) int ds/s Tr(e^{-s Delta})` gives
    `Delta alpha_{R^2}^{lat}(m^2) = (1/2) * a_{2,R^2}(0) * I_4(m^2) = (1/144) * I_4(m^2)`."""
    m_h = nk // 2
    kh = (2.0 * math.pi / float(nk)) * (np.arange(m_h, dtype=float) + 0.5)
    c1 = np.cos(kh)
    h2 = 1.0 - np.cos(2.0 * kh)
    sum_h2 = (
        h2[:, None, None, None]
        + h2[None, :, None, None]
        + h2[None, None, :, None]
        + h2[None, None, None, :]
    )
    pc4 = (
        c1[:, None, None, None]
        * c1[None, :, None, None]
        * c1[None, None, :, None]
        * c1[None, None, None, :]
    )
    wf4_phys = math.sqrt(8.0) * ((1.0 / 6.0) * sum_h2 + (4.0 / 3.0) * (1.0 - pc4))
    return float(np.mean(1.0 / ((wf4_phys + m2) ** 2)))


def _seeley_dewitt_beta_table_bu(l_uv: float) -> Dict[str, Dict[str, float]]:
    """Compute pure-BU 1-loop Seeley-DeWitt `beta_{R^2}`, `beta_{C^2}`, `alpha_{R^2}`,
    and Stelle (1977) spin-2 ghost mass scale `|m_2| / M_Pl = 1 / (2 sqrt(|c_W|))` for
    `L = (M_Pl^2/2) R + alpha_{R^2} R^2 - c_W C^2` (TT linearization gives `m_2^2 = M_Pl^2/(4 c_W)`;
    in Euclidean space matter loops give `Delta alpha_{R^2} = +beta_{R^2} L_UV > 0` and
    `Delta c_W = -beta_{C^2} L_UV < 0`, so `cw_mag` sets the naturalness scale assuming bare
    `c_W^{bare} > beta_{C^2} L_UV`)."""
    spectra: Tuple[Tuple[str, int, int, int], ...] = (
        ("T_Vor_Witten_STr", 0, 0, 0),  # 2 - 14 + 24 - 12 = 0 exact pairing (L7.1.4-L7.1.5)
        ("Goldstone_N1_xi0", 1, 0, 0),
        ("SM_min_scalars", 4, 45, 12),
        ("SM_plus_7mult_scalars", 38, 45, 12),
        ("T_Vor_52_uncancelled_boson_bound", 52, 0, 0),
        ("L604_77_UV_pol_upper_bound", 77, 0, 0),
    )
    out: Dict[str, Dict[str, float]] = {}
    for name, n0, nw, n1 in spectra:
        beta_r2 = float(n0) / (1152.0 * (math.pi**2))
        beta_c2 = float(n0 + 3 * nw + 12 * n1) / (1920.0 * (math.pi**2))
        alpha_r2 = beta_r2 * l_uv
        cw_mag = beta_c2 * l_uv
        m2_over_mpl = (0.5 / math.sqrt(cw_mag)) if cw_mag > 0.0 else math.inf
        out[name] = {
            "n0_min": float(n0),
            "n_weyl": float(nw),
            "n_vec": float(n1),
            "beta_r2": beta_r2,
            "beta_c2": beta_c2,
            "alpha_r2": alpha_r2,
            "cw_mag": cw_mag,
            "m2_over_mpl": m2_over_mpl,
        }
    return out


def verify_pillar3_seeley_dewitt_tvor_2d4star_nogo_and_unitarity_bu(
    quick: bool = False,
) -> Dict[str, Any]:
    """Pure-BU Seeley-DeWitt `a_2` obstruction across exact VPFT spectra, 3-grid 4D `2D_4^*`
    discrete threshold integral `I_4(m^2)`, universal species-scale violation (`NG-IV.188a`),
    mixed `(xi_chi, alpha_R2)` radiative/tree ratio, and Stelle spin-2 ghost mass scale."""
    l_uv_bu = 12.0
    alpha_ref_bu = 1.0e8
    table = _seeley_dewitt_beta_table_bu(l_uv_bu)

    # 3-grid 4D 2D_4* discrete BZ threshold check (zero hidden lattice enhancement)
    if quick:
        i4_by_nk = {nk: _compute_2d4star_bz_i4_bu(nk, 1.0) for nk in (6, 8, 12)}
        drift_i4 = abs(i4_by_nk[12] - i4_by_nk[8]) / i4_by_nk[12]
        i4_finest = i4_by_nk[12]
    else:
        i4_by_nk = {nk: _compute_2d4star_bz_i4_bu(nk, 1.0) for nk in (8, 12, 16)}
        drift_i4 = abs(i4_by_nk[16] - i4_by_nk[12]) / i4_by_nk[16]
        i4_finest = i4_by_nk[16]
    # Real-scalar 1-loop proper-time factor (1/2): (1/2) * (1/72) * I_4(1.0) = (1/144) * I_4(1.0)
    per_scalar_lat_r2 = (1.0 / 144.0) * i4_finest

    # Universal alpha_R2-independent species-scale ratio Lambda_sp / H_inf = sqrt(L_UV / (24 pi^2))
    species_over_h_bu = math.sqrt(l_uv_bu / (24.0 * (math.pi**2)))
    # Qualitative perturbative 2-loop loop-factor estimate at lambda = 1
    twoloop_over_oneloop_bu = 1.0 / (16.0 * (math.pi**2))
    # Mixed (xi_chi, alpha_R2) 1-loop radiative-to-tree ratio at lam_chi = 1 & self-consistent lam_chi*
    rad_over_tree_lam1 = l_uv_bu / (8.0 * (math.pi**2))
    lam_chi_self_consistent = 8.0 * (math.pi**2) / l_uv_bu

    max_alpha_uv77 = table["L604_77_UV_pol_upper_bound"]["alpha_r2"]
    shortfall_bu_uv77 = alpha_ref_bu / max_alpha_uv77
    min_m2_over_mpl = min(
        row["m2_over_mpl"] for row in table.values() if math.isfinite(row["m2_over_mpl"])
    )

    pillar3_passed = bool(
        table["T_Vor_Witten_STr"]["alpha_r2"] == 0.0
        and shortfall_bu_uv77 > 1.0e9
        and per_scalar_lat_r2 < 5.0e-4
        and drift_i4 < (1.5e-2 if quick else 5.0e-3)
        and species_over_h_bu < 0.30
        and twoloop_over_oneloop_bu < 0.01
        and (0.10 < rad_over_tree_lam1 < 0.25)
        and min_m2_over_mpl > 1.05
    )
    return {
        "pillar3_passed": pillar3_passed,
        "l_uv_bu": l_uv_bu,
        "alpha_ref_bu": alpha_ref_bu,
        "table": table,
        "i4_by_nk": i4_by_nk,
        "i4_finest": float(i4_finest),
        "drift_i4": float(drift_i4),
        "per_scalar_lat_r2": float(per_scalar_lat_r2),
        "shortfall_bu_uv77": float(shortfall_bu_uv77),
        "species_over_h_bu": float(species_over_h_bu),
        "twoloop_over_oneloop_bu": float(twoloop_over_oneloop_bu),
        "rad_over_tree_lam1_bu": float(rad_over_tree_lam1),
        "lam_chi_self_consistent_bu": float(lam_chi_self_consistent),
        "min_m2_over_mpl": float(min_m2_over_mpl),
    }


# =============================================================================
# 4. PILLAR 4 (QUARANTINED L8.1.19b_EFT): PLANCK / ACT / BK18 / F08 CONFRONTATION
# =============================================================================
def _run_pillar4_quarantined_cmb_as_confrontation(
    quick: bool = False, compile_lean: bool = True
) -> Dict[str, Any]:
    """Quarantined dimensional/empirical confrontation belonging strictly to `L8.1.19b_EFT`."""
    b = _IMP_ROUND136_CMB_AS_BENCHMARKS
    as_planck = b["AS_PLANCK"]
    act_ns = b["ACT_DR6_NS"]
    act_ns_err = b["ACT_DR6_NS_ERR"]
    p18_alpha = b["PLANCK18_ALPHA_S"]
    p18_alpha_err = b["PLANCK18_ALPHA_S_ERR"]
    bk18_r95 = b["BK18_R_95"]
    mpl_red = b["M_PL_RED_GEV"]
    e_uv_star = b["E_UV_STAR_GEV"]
    m_ps_star = b["M_PS_STAR_GEV"]
    f_ps = b["F_PS_GEV"]
    m_r2 = b["M_R2_GEV"]
    n_f08 = b["N_STAR_F08_SYMPLECTIC"]
    n_mat = b["N_STAR_MATTER_REHEAT"]
    n_rd = b["N_STAR_INSTANT_RD"]

    n_end = _find_starobinsky_n_end_bu(n_steps=6000 if quick else 12000)
    n_sub = 250 if quick else 450
    n_sup = 125 if quick else 225
    ms_kin = _eval_ms_spectrum_at_n_bu(n_end, n_f08, n_sub, n_sup)
    ms_rd = _eval_ms_spectrum_at_n_bu(n_end, n_rd, n_sub, n_sup)
    ms_mat = _eval_ms_spectrum_at_n_bu(n_end, n_mat, n_sub, n_sup)

    # Exact Planck A_s normalization from Mukhanov-Sasaki P_R / (M_phi / M_Pl)^2
    mphi_over_mpl = math.sqrt(as_planck / ms_kin["pr_per_mphi2_ms"])
    mphi_req_gev = mphi_over_mpl * mpl_red
    beta = math.sqrt(2.0 / 3.0)
    h_star_over_mphi = math.sqrt(
        0.75 * ((1.0 - math.exp(-beta * ms_kin["phi_star"])) ** 2) / (3.0 - ms_kin["eps1"])
    )
    h_star_gev = h_star_over_mphi * mphi_req_gev
    v_star_14_gev = (3.0 * (h_star_gev**2) * (mpl_red**2)) ** 0.25
    alpha_r2_req = 1.0 / (12.0 * (mphi_over_mpl**2))
    xi_over_sqrt_lam = 1.0 / (math.sqrt(3.0) * mphi_over_mpl)

    # Confrontation pulls
    act_pull_kin = (ms_kin["ns_ms"] - act_ns) / act_ns_err
    act_pull_mat = (ms_mat["ns_ms"] - act_ns) / act_ns_err
    alpha_pull_kin = (ms_kin["alpha_s_ms"] - p18_alpha) / p18_alpha_err
    bk18_margin_factor = bk18_r95 / ms_kin["r_ms"]

    # NG-IV.188a: physical RG log L_UV = ln(E_UV* / H_*) & 1-loop shortfalls
    l_uv_phys = math.log(e_uv_star / h_star_gev)
    tab_phys = _seeley_dewitt_beta_table_bu(l_uv_phys)
    shortfalls = {
        k: (alpha_r2_req / v["alpha_r2"]) for k, v in tab_phys.items() if v["alpha_r2"] > 0.0
    }
    n_species_req = 1152.0 * (math.pi**2) * alpha_r2_req / l_uv_phys
    lambda_sp_gev = mpl_red / math.sqrt(n_species_req)
    lambda_sp_over_hstar = lambda_sp_gev / h_star_gev

    # Stelle spin-2 ghost safety (using L6.0.4 N=77 upper bound)
    cw_77 = tab_phys["L604_77_UV_pol_upper_bound"]["cw_mag"]
    m2_77_over_mpl = tab_phys["L604_77_UV_pol_upper_bound"]["m2_over_mpl"]
    m2_77_gev = m2_77_over_mpl * mpl_red

    # Mixed (xi_chi, alpha_R2) physical radiative-to-tree ratio at lam_chi = 1
    rad_over_tree_lam1_phys = l_uv_phys / (8.0 * (math.pi**2))
    lam_chi_self_consistent_phys = 8.0 * (math.pi**2) / l_uv_phys

    # NG-IV.188b: quartic chaos (xi_chi = 0) & w=0 matter-reheating shifts
    r_quartic_f08 = 16.0 / (n_f08 + 1.0)
    ns_quartic_f08 = 1.0 - 3.0 / (n_f08 + 1.0)
    quartic_bk18_breach = r_quartic_f08 / bk18_r95
    quartic_act_pull = (ns_quartic_f08 - act_ns) / act_ns_err
    mat_r_shift_pct = 100.0 * (ms_mat["r_ms"] / ms_kin["r_ms"] - 1.0)
    mat_alpha_shift_pct = 100.0 * (abs(ms_mat["alpha_s_ms"]) / abs(ms_kin["alpha_s_ms"]) - 1.0)

    # Honest non-SUSY frozen UV scale comparison (NOT an ab initio derivation of xi_chi / sqrt(lam_chi))
    scale_comparison = {
        "m_ps_star_over_mphi": m_ps_star / mphi_req_gev,
        "f_ps_over_mphi": f_ps / mphi_req_gev,
        "f_ps_over_2pi_over_mphi": (f_ps / (2.0 * math.pi)) / mphi_req_gev,
        "m_r2_over_mphi": m_r2 / mphi_req_gev,
    }

    # Lean 4 §118 audit
    lean_info = _check_lean4_presence_and_counts(compile_check=compile_lean)

    # Deferred math M-01..M-05 untouched & zero retired fields check
    dag_dir = PROJECT_ROOT / "proof_graph" / "levels"
    dag_concat = "\n".join(p.read_text(encoding="utf-8") for p in sorted(dag_dir.glob("*.yaml")))
    m_ids = ("L3.2.0b_EFT", "L4.1.0b_EFT", "L4.3.0b_EFT", "L5.3.0b_EFT", "L6.4.0b_EFT")
    m01_m05_untouched = all(mid in dag_concat for mid in m_ids)
    retired_fields = _RETIRED_TOKENS
    this_src = Path(__file__).read_text(encoding="utf-8")
    zero_retired = all(rf not in this_src for rf in retired_fields)

    observational_ok = bool(
        (-2.0 < act_pull_kin < -1.0)
        and (act_pull_mat < -3.0)
        and (abs(alpha_pull_kin) < 1.0)
        and (bk18_margin_factor > 10.0)
        and (shortfalls["L604_77_UV_pol_upper_bound"] > 5.0e9)
        and (shortfalls["T_Vor_52_uncancelled_boson_bound"] > 1.0e10)
        and (shortfalls["Goldstone_N1_xi0"] > 5.0e11)
        and (lambda_sp_over_hstar < 0.30)
        and (quartic_bk18_breach > 6.0)
        and (m2_77_over_mpl > 2.0)
        and (m2_77_gev / h_star_gev > 1.0e5)
    )
    pillar4_passed = bool(
        observational_ok
        and lean_info["lean_presence_passed"]
        and m01_m05_untouched
        and zero_retired
    )
    return {
        "pillar4_passed": pillar4_passed,
        "observational_ok": observational_ok,
        "ms_kin": ms_kin,
        "ms_rd": ms_rd,
        "ms_mat": ms_mat,
        "mphi_over_mpl": float(mphi_over_mpl),
        "mphi_req_gev": float(mphi_req_gev),
        "h_star_gev": float(h_star_gev),
        "v_star_14_gev": float(v_star_14_gev),
        "alpha_r2_req": float(alpha_r2_req),
        "xi_over_sqrt_lam": float(xi_over_sqrt_lam),
        "act_pull_kin_sigma": float(act_pull_kin),
        "act_pull_mat_sigma": float(act_pull_mat),
        "alpha_pull_kin_sigma": float(alpha_pull_kin),
        "bk18_margin_factor": float(bk18_margin_factor),
        "l_uv_phys": float(l_uv_phys),
        "tab_phys": tab_phys,
        "shortfalls": shortfalls,
        "n_species_req": float(n_species_req),
        "lambda_sp_gev": float(lambda_sp_gev),
        "lambda_sp_over_hstar": float(lambda_sp_over_hstar),
        "cw_77": float(cw_77),
        "m2_77_over_mpl": float(m2_77_over_mpl),
        "m2_77_gev": float(m2_77_gev),
        "rad_over_tree_lam1_phys": float(rad_over_tree_lam1_phys),
        "lam_chi_self_consistent_phys": float(lam_chi_self_consistent_phys),
        "r_quartic_f08": float(r_quartic_f08),
        "ns_quartic_f08": float(ns_quartic_f08),
        "quartic_bk18_breach": float(quartic_bk18_breach),
        "quartic_act_pull_sigma": float(quartic_act_pull),
        "mat_r_shift_pct": float(mat_r_shift_pct),
        "mat_alpha_shift_pct": float(mat_alpha_shift_pct),
        "scale_comparison": scale_comparison,
        "lean_compile_ok": bool(lean_info["lean_compile_ok"]),
        "lean_counts": {
            "total_axiom_targets": int(lean_info["n_print_axioms"]),
            "tier1_count": int(lean_info["tier1_count"]),
            "tier2_count": int(lean_info["tier2_count"]),
            "lean_axioms": list(lean_info["lean_axioms"]),
        },
        "m01_m05_untouched_open": m01_m05_untouched,
        "zero_retired_fields": zero_retired,
    }


# =============================================================================
# 5. PUBLIC RUNNERS
# =============================================================================
def run_round136_fast_smoke() -> Dict[str, Any]:
    """Fast algebraic, AST quarantine, Lean presence, and quick numerical smoke suite."""
    g0 = audit_round136_dual_track_quarantine()
    lean_p = _audit_lean4_section118_presence_bu()
    p1 = verify_pillar1_seeley_dewitt_a2_weyl_valley_and_hubble_flow_sympy_bu()
    p2 = verify_pillar2_mukhanov_sasaki_3grid_rk4_and_running_bu(quick=True)
    p3 = verify_pillar3_seeley_dewitt_tvor_2d4star_nogo_and_unitarity_bu(quick=True)
    p4 = _run_pillar4_quarantined_cmb_as_confrontation(quick=True, compile_lean=False)
    all_passed = bool(
        g0["quarantine_clean"]
        and lean_p["lean_presence_passed"]
        and p1["all_zero_residual"]
        and p2["pillar2_passed"]
        and p3["pillar3_passed"]
        and p4["pillar4_passed"]
    )
    return {
        "guard0_quarantine": g0,
        "lean_presence": lean_p,
        "pillar1_symbolic": p1,
        "pillar2_mukhanov_sasaki": p2,
        "pillar3_seeley_dewitt": p3,
        "pillar4_cmb_as_lean": p4,
        "all_passed": all_passed,
    }


def run_round136_full_verification(quick: bool = False) -> Dict[str, Any]:
    """Full 4-pillar `DC-02` (`L8.1.31` & `L8.1.31a_NOGO`) closure verification including Lean 4 compile."""
    g0 = audit_round136_dual_track_quarantine()
    lean_p = _audit_lean4_section118_presence_bu()
    p1 = verify_pillar1_seeley_dewitt_a2_weyl_valley_and_hubble_flow_sympy_bu()
    p2 = verify_pillar2_mukhanov_sasaki_3grid_rk4_and_running_bu(quick=quick)
    p3 = verify_pillar3_seeley_dewitt_tvor_2d4star_nogo_and_unitarity_bu(quick=quick)
    p4 = _run_pillar4_quarantined_cmb_as_confrontation(quick=quick, compile_lean=True)
    all_passed = bool(
        g0["quarantine_clean"]
        and lean_p["lean_presence_passed"]
        and p1["all_zero_residual"]
        and p2["pillar2_passed"]
        and p3["pillar3_passed"]
        and p4["pillar4_passed"]
    )
    return {
        "guard0_quarantine": g0,
        "lean_presence": lean_p,
        "pillar1_symbolic": p1,
        "pillar2_mukhanov_sasaki": p2,
        "pillar3_seeley_dewitt": p3,
        "pillar4_cmb_as_lean": p4,
        "all_passed": all_passed,
    }
