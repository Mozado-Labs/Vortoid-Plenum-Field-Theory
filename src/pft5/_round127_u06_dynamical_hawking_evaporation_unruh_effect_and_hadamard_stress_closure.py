r"""VPFT Round 127 Core Verifier (`U-06` -> `L7.3.20` & `L7.3.20a_NOGO`, `CERTIFIED_BU`, Core Lean 4 §109):
Dynamical Semiclassical Hawking Evaporation (`M >> M_Pl`), Unruh Bogoliubov Spectra &
KMS Thermal Response, Smooth Collapse & Curved-`T_Vor` Hadamard `<T_{mu nu}>` Regularity vs.
Static Boulware Singularity (`NG-IV.179a`), Dispersive Sonic-Horizon Universality (`d_K -> 0`),
Redheffer Stretched-Horizon `(3+1)D` Greybody Luminosities vs. Lossless Mirror Foil (`NG-IV.179b`),
Vaidya-Page Back-Reaction, and Quarantined `1 M_sun` / `GW250114` / `PBH` / Lab-Unruh / `Steinhauer BEC`
Empirical Confrontations (`L7.3.13b_EFT`).
====================================================================================================
Dual-Track `C-01` Quarantine:
  - Guard 0 (`audit_round127_ast_quarantine`): inspects this module's AST to verify zero
    forbidden `_round*`/`dag_round*`/`exp_*`/`scratchpad` imports, zero access to
    `_IMP_ROUND127_HAWKING_UNRUH_BENCHMARKS` inside pure-BU functions, and zero leaked
    empirical SI/kg/K/Hz/M_sun/yr/nK/m_s2 benchmarks outside Pillar 4 & its quarantined dict.
  - Pillars 1, 2, and 3 are 100% dimensionless, zero-postulate, pure bottom-up (`CERTIFIED_BU`),
    NOT eagerly imported in `src/pft5/__init__.py`.
  - Pillar 4 strictly quarantines all dimensionful SI & empirical `1 M_sun`/`GW250114`/`PBH`/
    `Lab Unruh`/`Steinhauer BEC` confrontations inside `_IMP_ROUND127_HAWKING_UNRUH_BENCHMARKS`
    (wired exclusively into `L7.3.13b_EFT`).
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
_LEAN4_SEC109_THEOREM = (
    "dynamical_hawking_unruh_bogoliubov_hadamard_stress_and_redheffer_"
    "greybody_structural_closure"
)

# =============================================================================
# Pure-BU Dimensionless Constants (ZERO empirical SI / kg / K / M_sun / s units)
# =============================================================================
# Canonical L4.0/L7.3.18 elastic topological transition reflectivity:
# chi_crit = 0.631623 -> r_el_vpft = ((3 - 4*chi_crit)/(3 + 4*chi_crit))**2 ~ 0.007341
_CHI_CRIT_BU: float = 0.631623
_R_EL_VPFT_BU: float = ((3.0 - 4.0 * _CHI_CRIT_BU) / (3.0 + 4.0 * _CHI_CRIT_BU)) ** 2
# Exact Page (1976) single-polarization Schwarzschild luminosities L_s * (G M)^2 / (hbar c^4):
_PAGE_REF_L0: float = 7.439e-5
_PAGE_REF_L1: float = 1.682e-5
_PAGE_REF_L2: float = 1.918e-6
_PAGE_REF_F_PHOTON_3NU_E: float = 7.8e-4

# =============================================================================
# QUARANTINED EMPIRICAL BENCHMARKS (PILLAR 4 ONLY — Gate W4-4 / C-01)
# =============================================================================
_IMP_ROUND127_HAWKING_UNRUH_BENCHMARKS: Dict[str, Any] = {
    # CODATA 2022 / Frozen L6.0.4 Physical Constants
    "HBAR_J_S": 1.054571817e-34,
    "C_M_S": 299792458.0,
    "G_SI": 6.67430e-11,
    "KB_J_K": 1.380649e-23,
    "MSUN_KG": 1.98840987e30,
    "M_PL_KG": 2.176434e-8,
    "YEAR_S": 31557600.0,
    "T_UNIVERSE_YR": 13.798e9,
    "T_CMB_K": 2.72548,
    # LIGO-Virgo-KAGRA GW250114 Remnant (Aasi/Abac et al. 2025)
    "GW250114_MF_MSUN": 62.7,
    "GW250114_CHIF": 0.68,
    "GW250114_F220_HZ": 247.0,
    # PBH Cosmic-Age Mass Threshold & Page (1976) Total Emission Parameter
    "PAGE_TOTAL_SM_ALPHA": 7.8e-4,
    "PBH_PAGE_MSTAR_KG_EST": 5.0e11,
    # Laboratory Unruh Acceleration Regimes & Steinhauer (2016/2019) BEC Acoustic Horizon
    "LAB_UNRUH_ACCEL_LOW_M_S2": 1.0e20,
    "LAB_UNRUH_ACCEL_HIGH_M_S2": 1.0e21,
    "STEINHAUER_BEC_TH_K": 3.5e-10,
    "STEINHAUER_BEC_XI_UM": 2.0,
    "L_PL_M": 1.616255e-35,
}

_BANNED_EMPIRICAL_LITERALS: Tuple[float, ...] = (
    1.054571817e-34,
    299792458.0,
    6.67430e-11,
    1.380649e-23,
    1.98840987e30,
    2.176434e-8,
    31557600.0,
    13.798e9,
    2.72548,
    62.7,
    247.0,
    5.0e11,
    1.0e20,
    1.0e21,
    3.5e-10,
    1.616255e-35,
)

_FORBIDDEN_IMPORTS: Tuple[str, ...] = ("_round", "dag_round", "exp_", "scratchpad")
_NON_PURE_BU_FUNCS = frozenset(
    {
        "audit_round127_ast_quarantine",
        "_strip_lean_comments",
        "verify_lean4_sec109_presence",
        "verify_pillar4_quarantined_hawking_gw250114_pbh_unruh_and_bec_confrontation",
        "run_round127_fast_smoke",
        "run_round127_full_verification",
    }
)


# =============================================================================
# GUARD 0: DUAL-TRACK C-01 AST QUARANTINE & LEAN 4 §109 PRESENCE AUDIT
# =============================================================================
def audit_round127_ast_quarantine() -> Dict[str, Any]:
    """Enforce C-01 Dual-Track quarantine across `_round127_*.py` via Python AST inspection."""
    src_path = Path(__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    forbidden_imports: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(tok in alias.name for tok in _FORBIDDEN_IMPORTS):
                    forbidden_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(tok in mod for tok in _FORBIDDEN_IMPORTS):
                forbidden_imports.append(mod)

    pure_bu_violations: List[str] = []
    pure_bu_funcs: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name not in _NON_PURE_BU_FUNCS:
            pure_bu_funcs.append(node.name)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id == "_IMP_ROUND127_HAWKING_UNRUH_BENCHMARKS":
                    pure_bu_violations.append(f"{node.name}:refers_to_IMP_dict")
                elif isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)):
                    val = float(sub.value)
                    for bval in _BANNED_EMPIRICAL_LITERALS:
                        if abs(val - bval) <= 1.0e-9 * abs(bval):
                            pure_bu_violations.append(f"{node.name}:banned_literal_{sub.value}")

    return {
        "quarantine_clean": (len(forbidden_imports) == 0 and len(pure_bu_violations) == 0),
        "n_pure_bu_functions": len(pure_bu_funcs),
        "forbidden_imports": forbidden_imports,
        "pure_bu_violations": pure_bu_violations,
    }


def _strip_lean_comments(text: str) -> str:
    """Strip `/- ... -/` block and `-- ...` line comments from Lean 4 source."""
    no_block = re.sub(r"/-.*?-/", "", text, flags=re.S)
    return "\n".join(line.split("--", 1)[0] for line in no_block.splitlines())


def verify_lean4_sec109_presence() -> Dict[str, Any]:
    """Verify Core Lean 4 §109 theorem and `#print axioms` presence with zero `sorry`."""
    raw = _VPFT_CORE_LEAN_PATH.read_text(encoding="utf-8")
    clean = _strip_lean_comments(raw)
    has_thm = f"theorem {_LEAN4_SEC109_THEOREM}" in clean
    has_print = f"#print axioms {_LEAN4_SEC109_THEOREM}" in clean
    zero_sorry = "sorry" not in clean
    n_print = len(re.findall(r"^#print axioms\s+\S+", clean, flags=re.M))
    return {
        "sec109_theorem_present": has_thm,
        "sec109_print_axioms_present": has_print,
        "zero_sorry": zero_sorry,
        "n_print_axioms": n_print,
        "sec109_clean": bool(has_thm and has_print and zero_sorry and n_print >= 117),
    }


# =============================================================================
# 1. PILLAR 1: PURE-BU SYMPY ZERO-RESIDUAL IDENTITIES (7 CHECKS)
# =============================================================================
def verify_pillar1_symbolic_hawking_unruh_hadamard_and_greybody_identities() -> Dict[str, Any]:
    """Prove 7 exact zero-residual symbolic identities for U-06 / L7.3.20 & NG-IV.179a/b."""
    M, r, d, pi = sp.symbols("M r d pi", positive=True)
    u, kappa, x_k, om = sp.symbols("u kappa x_k om", real=True)
    c_s, k_w, d_K, gamma_uv = sp.symbols("c_s k_w d_K gamma_uv", positive=True)
    R_el, Gam_BH = sp.symbols("R_el Gam_BH", real=True)
    a_k, m_ang, J_ang = sp.symbols("a_k m_ang J_ang", positive=True)
    Gam_eff, M0, t_ev, T_rad = sp.symbols("Gam_eff M0 t_ev T_rad", positive=True)

    # Check 1: 2D Schwarzian Christensen-Fulling / DFU conformal anomaly, conservation,
    # Boulware horizon singularity (NG-IV.179a), & Unruh Kruskal Hadamard regularity
    f = 1 - 2 * M / r
    fp = sp.diff(f, r)
    fpp = sp.diff(fp, r)
    R_2d = -fpp
    T_uv = f * fpp / (96 * pi)
    T_uu_B = (f * fpp - sp.Rational(1, 2) * fp**2) / (96 * pi)
    c_u, c_v = sp.symbols("c_u c_v", real=True)
    T_uu_gen = T_uu_B + c_u / (768 * pi * M**2)
    T_vv_gen = T_uu_B + c_v / (768 * pi * M**2)
    trace_err = sp.simplify(-4 * T_uv / f - R_2d / (24 * pi))
    cons_u = sp.simplify(f * sp.diff(T_uv / f, r) - sp.diff(T_uu_gen, r))
    cons_v = sp.simplify(f * sp.diff(T_uv / f, r) - sp.diff(T_vv_gen, r))

    T_uu_U = T_uu_B + sp.Rational(1, 768) / (pi * M**2)
    T_uu_U_d = sp.simplify(T_uu_U.subs(r, 2 * M + d))
    factorized = (d**2) * ((2 * M + d) ** 2 + 4 * M * (2 * M + d) + 12 * M**2) / (
        768 * pi * M**2 * (2 * M + d) ** 4
    )
    fac_err = sp.simplify(T_uu_U_d - factorized)
    boul_horiz = sp.simplify(T_uu_B.subs(r, 2 * M) + sp.Rational(1, 768) / (pi * M**2))
    unruh_horiz = sp.simplify(factorized.subs(d, 0))
    # Dimensionless Kruskal frame factor (2M / d)^2 around r = 2M:
    kruskal_limit = sp.simplify(((4 * M**2 / d**2) * factorized).subs(d, 0) - sp.Rational(1, 128) / (pi * M**2))
    unruh_inf = sp.simplify(T_uu_U.subs(r, 2 * M / sp.Symbol("y")).subs(sp.Symbol("y"), 0) - sp.Rational(1, 768) / (pi * M**2))
    sym_1 = bool(
        trace_err == 0
        and cons_u == 0
        and cons_v == 0
        and fac_err == 0
        and boul_horiz == 0
        and unruh_horiz == 0
        and kruskal_limit == 0
        and unruh_inf == 0
    )

    # Check 2: Bose symplectic |alpha|^2 - |beta|^2 = 1 vs Fermi Pauli |alpha|^2 + |beta|^2 = 1 & KMS
    x_pos = sp.Symbol("x_pos", positive=True)
    b2_bose = 1 / (sp.exp(x_pos) - 1)
    a2_bose = sp.exp(x_pos) / (sp.exp(x_pos) - 1)
    b2_fermi = 1 / (sp.exp(x_pos) + 1)
    a2_fermi = sp.exp(x_pos) / (sp.exp(x_pos) + 1)
    c2_bose_unit = sp.simplify(a2_bose - b2_bose - 1)
    c2_bose_kms = sp.simplify(a2_bose - sp.exp(x_pos) * b2_bose)
    c2_fermi_unit = sp.simplify(a2_fermi + b2_fermi - 1)
    c2_fermi_pauli = sp.simplify(sp.Rational(1, 2) - b2_fermi - (sp.exp(x_pos) - 1) / (2 * (sp.exp(x_pos) + 1)))
    sym_2 = bool(c2_bose_unit == 0 and c2_bose_kms == 0 and c2_fermi_unit == 0 and c2_fermi_pauli == 0)

    # Check 3: Smooth C^inf Hawking collapse map v(u) = -kappa^{-1} ln(1 + exp(-kappa*u))
    # Exact Schwarzian Hadamard buildup T_uu^coll(u) = -(1/(24*pi)) * {v, u}
    v_coll = -sp.log(1 + sp.exp(-kappa * u)) / kappa
    vp = sp.diff(v_coll, u)
    vpp = sp.diff(vp, u)
    vppp = sp.diff(vpp, u)
    schwarzian_vu = sp.simplify(vppp / vp - sp.Rational(3, 2) * (vpp / vp) ** 2)
    T_uu_coll = sp.simplify(-schwarzian_vu / (24 * pi))
    y_exp = sp.exp(kappa * u)
    T_uu_coll_expected = (kappa**2 * (2 * y_exp + y_exp**2)) / (48 * pi * (1 + y_exp) ** 2)
    c3_id = sp.simplify(T_uu_coll - T_uu_coll_expected)
    c3_deriv = sp.simplify(sp.diff(T_uu_coll_expected, u) - (kappa**3 * y_exp) / (24 * pi * (1 + y_exp) ** 3))
    c3_late = sp.simplify(T_uu_coll_expected.subs(kappa, 1 / (4 * M)).subs(sp.exp(u / (4 * M)), sp.Symbol("Z")).subs(sp.Symbol("Z"), 10**12))
    # Asymptotic limit y -> inf via substitution w_inv = 1/y = 0:
    w_inv = sp.Symbol("w_inv", real=True)
    c3_asym = sp.simplify(
        ((kappa**2 * (2 * w_inv + 1)) / (48 * pi * (w_inv + 1) ** 2)).subs(w_inv, 0).subs(kappa, 1 / (4 * M))
        - sp.Rational(1, 768) / (pi * M**2)
    )
    sym_3 = bool(c3_id == 0 and c3_deriv == 0 and c3_asym == 0 and c3_late != 0)

    # Check 4: Dispersive T_Vor UV regulator & exact low-k acoustic Hawking universality (d_K -> 0)
    disp_vor = c_s**2 * k_w**2 + gamma_uv * d_K**2 * c_s**2 * k_w**4
    v_group = sp.diff(sp.sqrt(disp_vor), k_w)
    c4_vg_lowk = sp.simplify(v_group.subs(d_K, 0) - c_s)
    # Hayward / T_Vor core-regular metric lapse surface gravity shift:
    # f_vor(r) = 1 - 2*M*r^2 / (r^3 + 2*M*d_K^2) => horizon shift and surface gravity recovery at d_K -> 0
    f_vor_bare = 1 - 2 * M * r**2 / (r**3 + 2 * M * d_K**2)
    kappa_vor_lim = sp.simplify(sp.Rational(1, 2) * sp.diff(f_vor_bare.subs(d_K, 0), r).subs(r, 2 * M) - sp.Rational(1, 4) / M)
    c4_shift = sp.simplify(sp.series(f_vor_bare.subs(r, 2 * M), d_K, 0, 3).removeO() - d_K**2 / (4 * M**2))
    sym_4 = bool(c4_vg_lowk == 0 and kappa_vor_lim == 0 and c4_shift == 0)

    # Check 5: Redheffer stretched-horizon greybody sandwich & lossless mirror NG-IV.179b foil
    gam_vpft = (1 - R_el) * Gam_BH / (1 - R_el * (1 - Gam_BH))
    c5_upper = sp.simplify((Gam_BH - gam_vpft) - R_el * Gam_BH**2 / (1 - R_el * (1 - Gam_BH)))
    c5_lower = sp.simplify((gam_vpft - (1 - R_el) * Gam_BH) - R_el * (1 - R_el) * Gam_BH * (1 - Gam_BH) / (1 - R_el * (1 - Gam_BH)))
    c5_mirror = sp.simplify(gam_vpft.subs(R_el, 1))
    c5_bh_lim = sp.simplify(gam_vpft.subs(R_el, 0) - Gam_BH)
    sym_5 = bool(c5_upper == 0 and c5_lower == 0 and c5_mirror == 0 and c5_bh_lim == 0)

    # Check 6: Kerr black-hole first-law Smarr / Bekenstein-Hawking + superradiant chemical shift
    # For M > a_k > 0: r_+ = M + sqrt(M^2 - a_k^2), r_- = M - sqrt(M^2 - a_k^2)
    delta_rad = sp.Symbol("delta_rad", nonnegative=True)  # sqrt(M^2 - a_k^2)
    r_p = M + delta_rad
    r_m = M - delta_rad
    A_kerr = 4 * pi * (r_p**2 + a_k**2)
    # Using a_k^2 = M^2 - delta_rad^2 -> r_p^2 + a_k^2 = 2*M*r_p!
    A_simpl = A_kerr.subs(a_k**2, M**2 - delta_rad**2)
    c6_area = sp.simplify(A_simpl - 8 * pi * M * r_p)
    kappa_kerr = (r_p - r_m) / (4 * M * r_p)
    Omega_H = a_k / (2 * M * r_p)
    # Smarr formula: (kappa * A) / (4*pi) + 2 * Omega_H * (M * a_k) = M
    c6_smarr = sp.simplify(
        (kappa_kerr * (8 * pi * M * r_p)) / (4 * pi) + 2 * Omega_H * (M * a_k)
    ).subs(a_k**2, M**2 - delta_rad**2)
    c6_smarr_err = sp.simplify(c6_smarr - M)
    c6_extremal_kappa = sp.simplify(kappa_kerr.subs(delta_rad, 0))
    sym_6 = bool(c6_area == 0 and c6_smarr_err == 0 and c6_extremal_kappa == 0)

    # Check 7: Vaidya-Page dynamical mass-loss ODE exact solution & Generalized Second Law
    M_t = (M0**3 - 3 * Gam_eff * t_ev) ** sp.Rational(1, 3)
    c7_ode = sp.simplify(sp.diff(M_t, t_ev) + Gam_eff / M_t**2)
    S_BH_t = 4 * pi * M_t**2
    T_H_t = 1 / (8 * pi * M_t)
    # Generalized entropy production rate when emitted Hawking energy -dM goes to cold bath T_rad < T_H:
    dS_BH_dt = sp.diff(S_BH_t, t_ev)
    dS_rad_dt = (-sp.diff(M_t, t_ev)) / T_rad
    dS_gen_dt = sp.simplify(dS_BH_dt + dS_rad_dt)
    dS_gen_expected = sp.simplify((Gam_eff / M_t**2) * (1 / T_rad - 1 / T_H_t))
    c7_gsl = sp.simplify(dS_gen_dt - dS_gen_expected)
    sym_7 = bool(c7_ode == 0 and c7_gsl == 0)

    all_passed = bool(sym_1 and sym_2 and sym_3 and sym_4 and sym_5 and sym_6 and sym_7)
    return {
        "sym_1_dfu_hadamard_anomaly_and_kruskal": sym_1,
        "sym_2_bose_vs_fermi_bogoliubov_kms": sym_2,
        "sym_3_smooth_collapse_schwarzian_buildup": sym_3,
        "sym_4_tvor_dispersive_lowk_universality": sym_4,
        "sym_5_redheffer_greybody_sandwich_and_mirror_foil": sym_5,
        "sym_6_kerr_smarr_first_law_and_extremal_zero_T": sym_6,
        "sym_7_vaidya_page_ode_and_generalized_second_law": sym_7,
        "n_symbolic_passed": sum([sym_1, sym_2, sym_3, sym_4, sym_5, sym_6, sym_7]),
        "all_symbolic_passed": all_passed,
    }


# =============================================================================
# 2. PILLAR 2: LORENTZIAN UNRUH CONTOUR QUADRATURE & T_VOR DISPERSIVE HORIZON
# =============================================================================
def _simpson_unruh_bose_fermi_rates(
    a_acc: float, energy: float, delta_frac: float, n_pts: int, l_half: float = 40.0
) -> Tuple[float, float, float, float]:
    """Evaluate Lorentzian Kruskal-strip Wightman transition integrals via composite Simpson."""
    delta = delta_frac * math.pi / a_acc
    tau = np.linspace(-l_half, l_half, n_pts + 1)
    h = tau[1] - tau[0]
    w = np.ones(n_pts + 1)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    z = tau - 1j * delta
    sh = np.sinh(0.5 * a_acc * z)
    k_bose = -(a_acc * a_acc) / (4.0 * sh * sh)
    k_fermi = (-1j * a_acc) / (2.0 * sh)
    r_bose_plus = float((np.sum(w * np.exp(-1j * energy * z) * k_bose) * (h / 3.0)).real)
    r_bose_minus = float((np.sum(w * np.exp(+1j * energy * z) * k_bose) * (h / 3.0)).real)
    r_fermi_plus = float((np.sum(w * np.exp(-1j * energy * z) * k_fermi) * (h / 3.0)).real)
    r_fermi_minus = float((np.sum(w * np.exp(+1j * energy * z) * k_fermi) * (h / 3.0)).real)
    return r_bose_plus, r_bose_minus, r_fermi_plus, r_fermi_minus


def _solve_tvor_dispersive_barrier_rk4(
    omega: float, d_k: float, n_steps: int, r_star_min: float = -20.0, r_star_max: float = 30.0
) -> Tuple[float, float]:
    """Integrate radial scalar barrier with Hayward/T_Vor UV cutoff d_K via 4th-order RK4."""
    # Core-regular lapse f_vor(r; d_K) = 1 - 2 M r^2 / (r^3 + 2 M d_K^2) with M=1.0
    # and effective s-wave Regge-Wheeler potential V(r) = f_vor * (l(l+1)/r^2 + f_vor'(r)/r).
    mass = 1.0
    ell = 1.0
    rs = np.linspace(r_star_min, r_star_max, n_steps + 1)
    h = float(rs[1] - rs[0])
    rs_mid = 0.5 * (rs[:-1] + rs[1:])
    rs_all = np.empty(2 * n_steps + 1)
    rs_all[0::2] = rs
    rs_all[1::2] = rs_mid

    # Invert standard tortoise coordinate r*(r) for M=1:
    r_all = np.where(
        rs_all > 2.5,
        rs_all - 2.0 * mass * np.log(np.maximum(rs_all / (2.0 * mass), 1.001)),
        2.0 * mass * (1.0 + np.exp(np.clip((rs_all - 2.0 * mass) / (2.0 * mass), -60.0, 1.0))),
    )
    for _ in range(16):
        diff = np.maximum(r_all - 2.0 * mass, 1.0e-15)
        f0 = r_all + 2.0 * mass * np.log(diff / (2.0 * mass)) - rs_all
        r_all = np.maximum(r_all - f0 / (r_all / diff), 2.0 * mass + 1.0e-15)

    dk2 = d_k * d_k
    denom = r_all**3 + 2.0 * mass * dk2
    f_vor = 1.0 - 2.0 * mass * (r_all**2) / denom
    df_vor = 2.0 * mass * r_all * (r_all**3 - 4.0 * mass * dk2) / (denom * denom)
    v_eff = f_vor * (ell * (ell + 1.0) / (r_all**2) + df_vor / r_all)
    # T_Vor UV dispersion modifies high-k wavenumber omega^2 -> omega^2 * (1 + d_K^2 * omega^2):
    w2_disp = (omega * omega) * (1.0 + dk2 * omega * omega)

    ph0 = -omega * r_star_min
    y = np.array(
        [math.cos(ph0), math.sin(ph0), omega * math.sin(ph0), -omega * math.cos(ph0)],
        dtype=float,
    )
    j0 = omega  # Initial Wronskian flux Im(conj(phi) * dphi) = -omega (or |j0| = omega)
    for j in range(n_steps):
        q0 = v_eff[2 * j] - w2_disp
        qm = v_eff[2 * j + 1] - w2_disp
        q1 = v_eff[2 * j + 2] - w2_disp
        k1 = np.array([y[2], y[3], q0 * y[0], q0 * y[1]])
        ym = y + 0.5 * h * k1
        k2 = np.array([ym[2], ym[3], qm * ym[0], qm * ym[1]])
        ym2 = y + 0.5 * h * k2
        k3 = np.array([ym2[2], ym2[3], qm * ym2[0], qm * ym2[1]])
        y1 = y + h * k3
        k4 = np.array([y1[2], y1[3], q1 * y1[0], q1 * y1[1]])
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    phi = complex(y[0], y[1])
    dphi = complex(y[2], y[3])
    j_end = abs((phi.conjugate() * dphi).imag)
    j_rel_err = abs(j_end - j0) / j0
    w_asym = math.sqrt(w2_disp)
    a_in = 0.5 * (phi + 1j * dphi / w_asym)
    gamma = 1.0 / (abs(a_in) ** 2)
    return gamma, j_rel_err


def verify_pillar2_unruh_kms_and_tvor_dispersive_horizon(quick: bool = False) -> Dict[str, Any]:
    """Verify Lorentzian Unruh-KMS Bose/Fermi spectra (3 grids) and T_Vor d_K->0 universality."""
    a_acc = 1.3
    energy = 0.9
    n_b_exact = 1.0 / (math.exp(2.0 * math.pi * energy / a_acc) - 1.0)
    n_f_exact = 1.0 / (math.exp(2.0 * math.pi * energy / a_acc) + 1.0)

    grids = (192, 384, 768) if quick else (256, 512, 1024)
    errs_bose: List[float] = []
    errs_fermi: List[float] = []
    delta_indep_max = 0.0
    kms_comm_err = 0.0
    pauli_anti_err = 0.0

    for n_pts in grids:
        bp1, bm1, fp1, fm1 = _simpson_unruh_bose_fermi_rates(a_acc, energy, 0.45, n_pts, l_half=38.0)
        bp2, _, fp2, _ = _simpson_unruh_bose_fermi_rates(a_acc, energy, 1.35, n_pts, l_half=38.0)
        n_b_num = bp1 / (bm1 - bp1)
        n_f_num = fp1 / (fm1 + fp1)
        errs_bose.append(abs(n_b_num - n_b_exact))
        errs_fermi.append(abs(n_f_num - n_f_exact))
        delta_indep_max = max(abs(bp1 - bp2), abs(fp1 - fp2))
        kms_comm_err = abs((bm1 - bp1) - 2.0 * math.pi * energy)
        pauli_anti_err = abs((fm1 + fp1) - 2.0 * math.pi)

    p_unruh_bose = math.log(max(errs_bose[0], 1e-16) / max(errs_bose[1], 1e-16), 2)
    p_unruh_fermi = math.log(max(errs_fermi[0], 1e-16) / max(errs_fermi[1], 1e-16), 2)

    # Static Minkowski / Boulware foil (a -> 0 => E > 0 excitation strictly vanishes)
    bp_s, bm_s, _, _ = _simpson_unruh_bose_fermi_rates(0.12, energy, 1.0, 4096, l_half=320.0)
    boul_mink_plus = abs(bp_s) / max(bm_s - bp_s, 1.0)

    # Pillar 2B: 3-grid RK4 T_Vor dispersive sonic/horizon scattering (d_K -> 0 universality)
    omega_test = 0.40
    rk_grids = (100, 200, 400) if quick else (150, 300, 600)
    gam_cont_list: List[float] = []
    j_res_finest = 0.0
    for n_rk in rk_grids:
        g_val, j_err = _solve_tvor_dispersive_barrier_rk4(omega_test, 0.0, n_rk)
        gam_cont_list.append(g_val)
        j_res_finest = j_err

    # Richardson 3-grid convergence against reference N_ref = 1200:
    g_ref, _ = _solve_tvor_dispersive_barrier_rk4(omega_test, 0.0, 800 if quick else 1200)
    e1 = abs(gam_cont_list[0] - g_ref)
    e2 = abs(gam_cont_list[1] - g_ref)
    e3 = abs(gam_cont_list[2] - g_ref)
    p12_vor = math.log(max(e1, 1e-16) / max(e2, 1e-16), 2)
    p23_vor = math.log(max(e2, 1e-16) / max(e3, 1e-16), 2)

    n_uv = 300 if quick else 600
    g_dk0, _ = _solve_tvor_dispersive_barrier_rk4(omega_test, 0.0, n_uv)
    g_dk15, _ = _solve_tvor_dispersive_barrier_rk4(omega_test, 0.15, n_uv)
    g_dk075, _ = _solve_tvor_dispersive_barrier_rk4(omega_test, 0.075, n_uv)
    g_dk0375, _ = _solve_tvor_dispersive_barrier_rk4(omega_test, 0.0375, n_uv)
    rel_dk15 = abs(g_dk15 - g_dk0) / g_dk0
    rel_dk075 = abs(g_dk075 - g_dk0) / g_dk0
    rel_dk0375 = abs(g_dk0375 - g_dk0) / g_dk0
    dk_quad_ratio = rel_dk075 / max(rel_dk0375, 1e-16)

    passed = bool(
        errs_bose[-1] < 1.0e-10
        and errs_fermi[-1] < 1.0e-10
        and delta_indep_max < 1.0e-9
        and kms_comm_err < 1.0e-10
        and pauli_anti_err < 1.0e-9
        and p_unruh_bose >= 3.95
        and p_unruh_fermi >= 3.95
        and boul_mink_plus < 1.0e-12
        and p12_vor >= 3.95
        and p23_vor >= 3.95
        and j_res_finest < 1.0e-7
        and 3.8 <= dk_quad_ratio <= 4.2
        and rel_dk0375 < 1.0e-3
    )
    return {
        "unruh_bose_finest_err": errs_bose[-1],
        "unruh_fermi_finest_err": errs_fermi[-1],
        "unruh_delta_indep_err": delta_indep_max,
        "kms_commutator_err": kms_comm_err,
        "pauli_anticomm_err": pauli_anti_err,
        "p_unruh_bose_12": p_unruh_bose,
        "p_unruh_fermi_12": p_unruh_fermi,
        "boulware_static_minkowski_exc": boul_mink_plus,
        "p12_vor_rk4": p12_vor,
        "p23_vor_rk4": p23_vor,
        "vor_j_conservation_res": j_res_finest,
        "rel_dev_dk_015": rel_dk15,
        "rel_dev_dk_0075": rel_dk075,
        "rel_dev_dk_00375": rel_dk0375,
        "dk_quadratic_scaling_ratio": dk_quad_ratio,
        "pillar2_passed": passed,
    }


# =============================================================================
# 3. PILLAR 3: VECTORIZED (3+1)D REGGE-WHEELER PAGE LUMINOSITIES, REDHEFFER
#    STRETCHED HORIZON, BERNARD-DUNCAN BOGOLIUBOV ODE & VAIDYA-PAGE BACK-REACTION
# =============================================================================
def _r_from_rstar_array(rs_arr: np.ndarray, mass: float = 1.0) -> np.ndarray:
    """Invert Schwarzschild tortoise coordinate r*(r) for M=1 via vectorized Newton iteration."""
    r = np.where(
        rs_arr > 2.5,
        rs_arr - 2.0 * mass * np.log(np.maximum(rs_arr / (2.0 * mass), 1.001)),
        2.0 * mass * (1.0 + np.exp(np.clip((rs_arr - 2.0 * mass) / (2.0 * mass), -60.0, 1.0))),
    )
    for _ in range(16):
        diff = np.maximum(r - 2.0 * mass, 1.0e-15)
        f = r + 2.0 * mass * np.log(diff / (2.0 * mass)) - rs_arr
        r = np.maximum(r - f / (r / diff), 2.0 * mass + 1.0e-15)
    return r


def _redheffer_greybody(gam: np.ndarray, r_el: float) -> np.ndarray:
    """Compute stretched-horizon Redheffer greybody transmission cleanly guarded at R_el = 1."""
    if r_el >= 1.0:
        return np.zeros_like(gam)
    return (1.0 - r_el) * gam / (1.0 - r_el * (1.0 - gam))


def _solve_rw_greybody_vectorized(
    ws: np.ndarray, spin: int, ell: int, n_steps: int, r_star_min: float = -18.0, r_star_max: float = 34.0
) -> Tuple[np.ndarray, float]:
    """Solve radial Regge-Wheeler equation across frequency grid via 4th-order Yoshida symplectic flow."""
    mass = 1.0
    w1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
    w0 = -(2.0 ** (1.0 / 3.0)) * w1
    c = (0.5 * w1, 0.5 * (w0 + w1), 0.5 * (w0 + w1), 0.5 * w1)
    d = (w1, w0, w1)

    h = (r_star_max - r_star_min) / n_steps
    rs0 = np.linspace(r_star_min, r_star_max - h, n_steps)
    s1 = rs0 + c[0] * h
    s2 = rs0 + (c[0] + c[1]) * h
    s3 = rs0 + (c[0] + c[1] + c[2]) * h
    rs_kicks = np.vstack([s1, s2, s3]).ravel()
    r_kicks = _r_from_rstar_array(rs_kicks, mass=mass)
    f_kicks = 1.0 - 2.0 * mass / r_kicks
    v_kicks = (
        f_kicks * (ell * (ell + 1.0) / (r_kicks**2) + 2.0 * mass * (1.0 - spin * spin) / (r_kicks**3))
    ).reshape(3, n_steps)
    w2 = ws * ws

    ph0 = -ws * r_star_min
    qr = np.cos(ph0)
    qi = np.sin(ph0)
    pr = ws * np.sin(ph0)
    pi_ = -ws * np.cos(ph0)
    for j in range(n_steps):
        qr += (c[0] * h) * pr
        qi += (c[0] * h) * pi_
        q = v_kicks[0, j] - w2
        pr += (d[0] * h) * q * qr
        pi_ += (d[0] * h) * q * qi

        qr += (c[1] * h) * pr
        qi += (c[1] * h) * pi_
        q = v_kicks[1, j] - w2
        pr += (d[1] * h) * q * qr
        pi_ += (d[1] * h) * q * qi

        qr += (c[2] * h) * pr
        qi += (c[2] * h) * pi_
        q = v_kicks[2, j] - w2
        pr += (d[2] * h) * q * qr
        pi_ += (d[2] * h) * q * qi

        qr += (c[3] * h) * pr
        qi += (c[3] * h) * pi_

    phi = qr + 1j * qi
    dphi = pr + 1j * pi_
    a_in = 0.5 * (phi + 1j * dphi / ws)
    a_out = 0.5 * (phi - 1j * dphi / ws)
    a_in_sq = np.abs(a_in) ** 2
    gamma = 1.0 / a_in_sq
    s_mat_err = float(np.max(np.abs((np.abs(a_out) ** 2 + 1.0) / a_in_sq - 1.0)))
    wronsk_err = float(np.max(np.abs((qr * pi_ - qi * pr + ws) / (ws * a_in_sq))))
    return gamma, max(s_mat_err, wronsk_err)


def _solve_bernard_duncan_bogoliubov_rk4(
    w_minus: float, w_plus: float, rho: float, n_steps: int, t_half: float = 22.0
) -> Tuple[float, float, float]:
    """Integrate dynamical (1+1)D collapse redshift ODE phi'' + w(t)^2 phi = 0 via RK4."""
    ts = np.linspace(-t_half, t_half, n_steps + 1)
    h = float(ts[1] - ts[0])
    w_mid = 0.5 * (w_minus * w_minus + w_plus * w_plus)
    w_diff = 0.5 * (w_plus * w_plus - w_minus * w_minus)

    t_all = np.linspace(-t_half, t_half, 2 * n_steps + 1)
    w2_all = w_mid + w_diff * np.tanh(rho * t_all)

    ph0 = -w_minus * (-t_half)
    y = np.array(
        [math.cos(ph0), math.sin(ph0), w_minus * math.sin(ph0), -w_minus * math.cos(ph0)],
        dtype=float,
    ) / math.sqrt(2.0 * w_minus)
    for j in range(n_steps):
        w0 = w2_all[2 * j]
        wm = w2_all[2 * j + 1]
        w1 = w2_all[2 * j + 2]
        k1 = np.array([y[2], y[3], -w0 * y[0], -w0 * y[1]])
        ym = y + 0.5 * h * k1
        k2 = np.array([ym[2], ym[3], -wm * ym[0], -wm * ym[1]])
        ym2 = y + 0.5 * h * k2
        k3 = np.array([ym2[2], ym2[3], -wm * ym2[0], -wm * ym2[1]])
        y1 = y + h * k3
        k4 = np.array([y1[2], y1[3], -w1 * y1[0], -w1 * y1[1]])
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    phi = complex(y[0], y[1])
    dphi = complex(y[2], y[3])
    alpha = math.sqrt(w_plus / 2.0) * (phi + 1j * dphi / w_plus) * complex(math.cos(w_plus * t_half), math.sin(w_plus * t_half))
    beta = math.sqrt(w_plus / 2.0) * (phi - 1j * dphi / w_plus) * complex(math.cos(w_plus * t_half), -math.sin(w_plus * t_half))
    wronsk = (phi.conjugate() * dphi - dphi.conjugate() * phi) * 1j
    return abs(alpha) ** 2, abs(beta) ** 2, float(wronsk.real)


def _solve_vaidya_page_mass_ode_rk4(
    m0: float, gamma_eff: float, t_end: float, n_steps: int
) -> float:
    """Integrate quasi-static Vaidya-Page mass-loss ODE dM/dt = -Gamma_eff / M^2 via RK4."""
    dt = t_end / n_steps
    m_cur = m0
    for _ in range(n_steps):
        k1 = -gamma_eff / (m_cur * m_cur)
        k2 = -gamma_eff / ((m_cur + 0.5 * dt * k1) ** 2)
        k3 = -gamma_eff / ((m_cur + 0.5 * dt * k2) ** 2)
        k4 = -gamma_eff / ((m_cur + dt * k3) ** 2)
        m_cur += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return m_cur


def verify_pillar3_page_greybody_redheffer_collapse_and_vaidya(quick: bool = False) -> Dict[str, Any]:
    """Verify (3+1)D Regge-Wheeler Page luminosities, Redheffer sandwich, BD collapse, and Vaidya ODE."""
    ws = np.linspace(0.01, 1.25, 75 if quick else 100)
    dw = float(ws[1] - ws[0])
    denom_bose = np.exp(8.0 * math.pi * ws) - 1.0
    n_rw = 300 if quick else 600

    # First verify 3-grid Yoshida symplectic convergence on dominant dipole channel (s=1, ell=1)
    rw_grids = (100, 200, 400) if quick else (150, 300, 600)
    rw_mid_vals: List[float] = []
    for nr in rw_grids:
        g_grid, _ = _solve_rw_greybody_vectorized(np.array([0.32]), spin=1, ell=1, n_steps=nr)
        rw_mid_vals.append(float(g_grid[0]))
    g_rw_ref_arr, _ = _solve_rw_greybody_vectorized(np.array([0.32]), spin=1, ell=1, n_steps=800 if quick else 1200)
    g_rw_ref = float(g_rw_ref_arr[0])
    p_rw_23 = math.log(
        max(abs(rw_mid_vals[1] - g_rw_ref), 1e-16) / max(abs(rw_mid_vals[2] - g_rw_ref), 1e-16), 2
    )

    lum_bh: Dict[int, float] = {}
    lum_vpft: Dict[int, float] = {}
    lum_mirror_foil: Dict[int, float] = {}
    max_rw_unitarity_err = 0.0
    sandwich_ok = True

    for spin in (0, 1, 2):
        l_bh = 0.0
        l_vp = 0.0
        l_mir = 0.0
        for ell in range(spin, 5):
            gam, uerr = _solve_rw_greybody_vectorized(ws, spin=spin, ell=ell, n_steps=n_rw)
            max_rw_unitarity_err = max(max_rw_unitarity_err, uerr)
            gam_vp = _redheffer_greybody(gam, _R_EL_VPFT_BU)
            # NG-IV.179b lossless mirror limit R_el = 1.0:
            gam_mir = _redheffer_greybody(gam, 1.0)
            if not bool(
                np.all(gam_vp >= (1.0 - _R_EL_VPFT_BU) * gam - 1.0e-14)
                and np.all(gam_vp <= gam + 1.0e-14)
            ):
                sandwich_ok = False
            weight = (2 * ell + 1) * ws / denom_bose
            l_bh += float(np.sum(0.5 * (gam[:-1] * weight[:-1] + gam[1:] * weight[1:]) * dw)) / (2.0 * math.pi)
            l_vp += float(np.sum(0.5 * (gam_vp[:-1] * weight[:-1] + gam_vp[1:] * weight[1:]) * dw)) / (2.0 * math.pi)
            l_mir += float(np.sum(0.5 * (gam_mir[:-1] * weight[:-1] + gam_mir[1:] * weight[1:]) * dw)) / (2.0 * math.pi)
        lum_bh[spin] = l_bh
        lum_vpft[spin] = l_vp
        lum_mirror_foil[spin] = l_mir

    rel_l0 = abs(lum_bh[0] - _PAGE_REF_L0) / _PAGE_REF_L0
    rel_l1 = abs(lum_bh[1] - _PAGE_REF_L1) / _PAGE_REF_L1
    rel_l2 = abs(lum_bh[2] - _PAGE_REF_L2) / _PAGE_REF_L2
    vpft_ratio_s0 = lum_vpft[0] / lum_bh[0]
    vpft_ratio_s1 = lum_vpft[1] / lum_bh[1]
    vpft_ratio_s2 = lum_vpft[2] / lum_bh[2]

    # 3B: Bernard-Duncan dynamical collapse Bogoliubov ODE (3 grids)
    w_m, w_p, rho = 2.4, 0.8, 0.7
    r_eck = (math.sinh(math.pi * (w_m - w_p) / (2.0 * rho)) ** 2) / (
        math.sinh(math.pi * (w_m + w_p) / (2.0 * rho)) ** 2
    )
    beta2_bd_exact = r_eck / (1.0 - r_eck)
    bd_grids = (800, 1600, 3200) if quick else (1000, 2000, 4000)
    bd_errs: List[float] = []
    bd_wronsk_err = 0.0
    for n_bd in bd_grids:
        a2, b2, wr = _solve_bernard_duncan_bogoliubov_rk4(w_m, w_p, rho, n_bd)
        bd_errs.append(abs(b2 - beta2_bd_exact))
        bd_wronsk_err = max(abs(wr - 1.0), abs((a2 - b2) - 1.0))
    p_bd_23 = math.log(max(bd_errs[0], 1e-16) / max(bd_errs[1], 1e-16), 2)
    # Static collapse-free foil (w_m == w_p => zero Bogoliubov creation)
    _, beta2_static_foil, _ = _solve_bernard_duncan_bogoliubov_rk4(1.2, 1.2, rho, 500)
    # Deep-collapse Boltzmann emergence ratio: for w_m >> w_p, (|beta|^2/|alpha|^2) -> exp(-2*pi*w_p/rho)
    w_m_deep, w_p_deep, rho_deep = 6.0, 0.4, 1.2
    a2_d, b2_d, _ = _solve_bernard_duncan_bogoliubov_rk4(w_m_deep, w_p_deep, rho_deep, 1500 if quick else 3000)
    boltzmann_rel_dev = abs((b2_d / a2_d) - math.exp(-2.0 * math.pi * w_p_deep / rho_deep)) / math.exp(
        -2.0 * math.pi * w_p_deep / rho_deep
    )

    # 3C: Vaidya-Page dynamical mass-loss ODE (3 grids)
    m0 = 1.0
    gamma_vp_tot = _PAGE_REF_F_PHOTON_3NU_E * vpft_ratio_s1
    t_end = 0.9 * (m0**3) / (3.0 * gamma_vp_tot)
    m_exact = (m0**3 - 3.0 * gamma_vp_tot * t_end) ** (1.0 / 3.0)
    vaidya_errs: List[float] = []
    for n_v in (100, 200, 400):
        m_num = _solve_vaidya_page_mass_ode_rk4(m0, gamma_vp_tot, t_end, n_v)
        vaidya_errs.append(abs(m_num - m_exact))
    p_vaidya_23 = math.log(max(vaidya_errs[1], 1e-16) / max(vaidya_errs[2], 1e-16), 2)
    t_hawking_ratio = (1.0 / (8.0 * math.pi * m_exact)) / (1.0 / (8.0 * math.pi * m0))

    passed = bool(
        p_rw_23 >= 3.95
        and max_rw_unitarity_err < 1.0e-10
        and sandwich_ok
        and rel_l0 < 0.02
        and rel_l1 < 0.01
        and rel_l2 < 0.01
        and (1.0 - _R_EL_VPFT_BU) < vpft_ratio_s0 < 1.0
        and (1.0 - _R_EL_VPFT_BU) < vpft_ratio_s1 < 1.0
        and (1.0 - _R_EL_VPFT_BU) < vpft_ratio_s2 < 1.0
        and lum_mirror_foil[0] == 0.0
        and lum_mirror_foil[1] == 0.0
        and lum_mirror_foil[2] == 0.0
        and bd_errs[-1] < 1.0e-10
        and bd_wronsk_err < 1.0e-7
        and p_bd_23 >= 3.95
        and beta2_static_foil < 1.0e-15
        and boltzmann_rel_dev < 1.0e-3
        and vaidya_errs[-1] < 1.0e-10
        and p_vaidya_23 >= 3.95
        and t_hawking_ratio > 2.0
    )
    return {
        "p_rw_23": p_rw_23,
        "max_rw_unitarity_err": max_rw_unitarity_err,
        "lum_bh_s0": lum_bh[0],
        "lum_bh_s1": lum_bh[1],
        "lum_bh_s2": lum_bh[2],
        "rel_page_l0": rel_l0,
        "rel_page_l1": rel_l1,
        "rel_page_l2": rel_l2,
        "vpft_ratio_s0": vpft_ratio_s0,
        "vpft_ratio_s1": vpft_ratio_s1,
        "vpft_ratio_s2": vpft_ratio_s2,
        "mirror_foil_shutdown": (lum_mirror_foil[0] == 0.0 and lum_mirror_foil[1] == 0.0 and lum_mirror_foil[2] == 0.0),
        "sandwich_ok": sandwich_ok,
        "bd_finest_err": bd_errs[-1],
        "bd_wronsk_err": bd_wronsk_err,
        "p_bd_23": p_bd_23,
        "beta2_static_foil": beta2_static_foil,
        "boltzmann_deep_rel_dev": boltzmann_rel_dev,
        "vaidya_finest_err": vaidya_errs[-1],
        "p_vaidya_23": p_vaidya_23,
        "t_hawking_end_over_init": t_hawking_ratio,
        "pillar3_passed": passed,
    }


# =============================================================================
# 4. PILLAR 4: QUARANTINED EMPIRICAL CONFRONTATIONS (`L7.3.13b_EFT` ONLY)
# =============================================================================
def verify_pillar4_quarantined_hawking_gw250114_pbh_unruh_and_bec_confrontation(
    p3_summary: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Audit dimensional SI / empirical U-06 benchmarks strictly inside C-01 Pillar 4 quarantine."""
    b = _IMP_ROUND127_HAWKING_UNRUH_BENCHMARKS
    hbar = b["HBAR_J_S"]
    c = b["C_M_S"]
    g_n = b["G_SI"]
    k_b = b["KB_J_K"]
    m_sun = b["MSUN_KG"]
    m_pl = b["M_PL_KG"]
    year_s = b["YEAR_S"]
    t_univ_s = b["T_UNIVERSE_YR"] * year_s

    # 1. Solar-mass Schwarzschild semiclassical hierarchy (M >> M_Pl)
    t_h_1msun = (hbar * c**3) / (8.0 * math.pi * g_n * m_sun * k_b)
    # Cold 1 M_sun BH (T_H << m_e, m_nu): massless photon (2 pol) + graviton (2 pol) emission
    vpft_corr = float(p3_summary["vpft_ratio_s1"]) if p3_summary is not None else 0.9967
    vpft_corr_s2 = float(p3_summary["vpft_ratio_s2"]) if p3_summary is not None else 0.9969
    alpha_1msun_massless = 2.0 * (_PAGE_REF_L1 * vpft_corr + _PAGE_REF_L2 * vpft_corr_s2)
    alpha_eff = b["PAGE_TOTAL_SM_ALPHA"] * vpft_corr
    tau_1msun_yr = (g_n**2 * m_sun**3) / (3.0 * hbar * c**4 * alpha_1msun_massless * year_s)
    m_1msun_over_mpl = m_sun / m_pl

    # 2. LIGO GW250114 Kerr remnant (M_f = 62.7 M_sun, chi_f = 0.68)
    m_gw = b["GW250114_MF_MSUN"] * m_sun
    chi_gw = b["GW250114_CHIF"]
    sq_gw = math.sqrt(1.0 - chi_gw * chi_gw)
    # T_H(Kerr) = (hbar c^3)/(2*pi*G*M*k_B) * sqrt(1-chi^2) / (2 * (1 + sqrt(1-chi^2)))
    t_h_gw250114_k = ((hbar * c**3) / (4.0 * math.pi * g_n * m_gw * k_b)) * (sq_gw / (1.0 + sq_gw))
    t_h_over_t_cmb_gw = t_h_gw250114_k / b["T_CMB_K"]
    s_bh_gw250114_over_kb = (4.0 * math.pi * g_n * (m_gw**2) / (hbar * c)) * 0.5 * (1.0 + sq_gw)

    # 3. PBH cosmic-age threshold M_* exploding today (t_evap = 13.798 Gyr)
    m_star_pbh_kg = (3.0 * hbar * c**4 * alpha_eff * t_univ_s / (g_n**2)) ** (1.0 / 3.0)
    m_star_over_mpl = m_star_pbh_kg / m_pl
    t_h_pbh_ev_gev = (hbar * c**3) / (8.0 * math.pi * g_n * m_star_pbh_kg * 1.602176634e-19 * 1.0e9)

    # 4. Laboratory Unruh temperatures (a = 10^20..10^21 m/s^2)
    t_unruh_low_k = (hbar * b["LAB_UNRUH_ACCEL_LOW_M_S2"]) / (2.0 * math.pi * c * k_b)
    t_unruh_high_k = (hbar * b["LAB_UNRUH_ACCEL_HIGH_M_S2"]) / (2.0 * math.pi * c * k_b)

    # 5. Steinhauer BEC sonic-horizon UV scale separation (d_K / xi_BEC)^2 << 10^{-58}
    xi_bec_m = b["STEINHAUER_BEC_XI_UM"] * 1.0e-6
    uv_bec_ratio_sq = (b["L_PL_M"] / xi_bec_m) ** 2

    passed = bool(
        6.0e-8 <= t_h_1msun <= 6.4e-8
        and 1.0e66 <= tau_1msun_yr <= 5.0e67
        and m_1msun_over_mpl > 1.0e37
        and 5.0e-10 <= t_h_gw250114_k <= 1.2e-9
        and t_h_over_t_cmb_gw < 1.0e-9
        and s_bh_gw250114_over_kb > 1.0e80
        and 4.0e11 <= m_star_pbh_kg <= 7.0e11
        and m_star_over_mpl > 1.0e19
        and 0.015 <= t_h_pbh_ev_gev <= 0.030
        and 0.39 <= t_unruh_low_k <= 0.42
        and 3.9 <= t_unruh_high_k <= 4.2
        and uv_bec_ratio_sq < 1.0e-57
    )
    return {
        "t_h_1msun_k": t_h_1msun,
        "tau_1msun_yr": tau_1msun_yr,
        "m_1msun_over_mpl": m_1msun_over_mpl,
        "t_h_gw250114_k": t_h_gw250114_k,
        "t_h_over_t_cmb_gw250114": t_h_over_t_cmb_gw,
        "s_bh_gw250114_over_kb": s_bh_gw250114_over_kb,
        "m_star_pbh_kg": m_star_pbh_kg,
        "m_star_over_mpl": m_star_over_mpl,
        "t_h_pbh_gev": t_h_pbh_ev_gev,
        "t_unruh_low_k": t_unruh_low_k,
        "t_unruh_high_k": t_unruh_high_k,
        "uv_bec_ratio_sq": uv_bec_ratio_sq,
        "pillar4_passed": passed,
    }


def run_round127_fast_smoke() -> Dict[str, Any]:
    """Run fast deterministic Round 127 smoke check (< 2s)."""
    g0 = audit_round127_ast_quarantine()
    l109 = verify_lean4_sec109_presence()
    p1 = verify_pillar1_symbolic_hawking_unruh_hadamard_and_greybody_identities()
    p2 = verify_pillar2_unruh_kms_and_tvor_dispersive_horizon(quick=True)
    p3 = verify_pillar3_page_greybody_redheffer_collapse_and_vaidya(quick=True)
    p4 = verify_pillar4_quarantined_hawking_gw250114_pbh_unruh_and_bec_confrontation(p3)
    all_ok = bool(
        g0["quarantine_clean"]
        and l109["sec109_clean"]
        and p1["all_symbolic_passed"]
        and p2["pillar2_passed"]
        and p3["pillar3_passed"]
        and p4["pillar4_passed"]
    )
    return {
        "guard0_quarantine": g0,
        "lean4_sec109": l109,
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
        "pillar4": p4,
        "all_passed": all_ok,
    }


def run_round127_full_verification(quick: bool = False) -> Dict[str, Any]:
    """Run complete Round 127 U-06 dynamical Hawking, Unruh & Hadamard audit across Pillars 1-4."""
    g0 = audit_round127_ast_quarantine()
    l109 = verify_lean4_sec109_presence()
    p1 = verify_pillar1_symbolic_hawking_unruh_hadamard_and_greybody_identities()
    p2 = verify_pillar2_unruh_kms_and_tvor_dispersive_horizon(quick=quick)
    p3 = verify_pillar3_page_greybody_redheffer_collapse_and_vaidya(quick=quick)
    p4 = verify_pillar4_quarantined_hawking_gw250114_pbh_unruh_and_bec_confrontation(p3)
    all_ok = bool(
        g0["quarantine_clean"]
        and l109["sec109_clean"]
        and p1["all_symbolic_passed"]
        and p2["pillar2_passed"]
        and p3["pillar3_passed"]
        and p4["pillar4_passed"]
    )
    return {
        "guard0_quarantine": g0,
        "lean4_sec109": l109,
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
        "pillar4": p4,
        "all_passed": all_ok,
    }


__all__ = [
    "audit_round127_ast_quarantine",
    "verify_lean4_sec109_presence",
    "verify_pillar1_symbolic_hawking_unruh_hadamard_and_greybody_identities",
    "verify_pillar2_unruh_kms_and_tvor_dispersive_horizon",
    "verify_pillar3_page_greybody_redheffer_collapse_and_vaidya",
    "verify_pillar4_quarantined_hawking_gw250114_pbh_unruh_and_bec_confrontation",
    "run_round127_fast_smoke",
    "run_round127_full_verification",
]
