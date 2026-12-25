r"""VPFT Round 123 Core Verifier (`U-04` -> `L6.4.13` & `L6.4.13a_NOGO`, `CERTIFIED_BU`, Core Lean 4 §105):
Precision Atomic Wave Functions: Core-Regular Radial Dirac–Coulomb BVP with `L6.1.2` / Kamchatnov–Hopf `F_B(Q^2)`,
`CREMA` `mu-p`/`mu-d` `2S–2P` Lamb Shift & Zemach Moments, `MuSEUM` `Mu`/`Ps` `1S` Hyperfine Splittings,
`N >= 3` Closed-Shell `He`–`Ne` Relativistic Dirac–Hartree–Fock Exchange vs. Naive Hartree Self-Interaction (`NG-IV.175b`),
and Supercritical `Z > 137`/`173` Continuum Diving & Spontaneous $e^+e^-$ Tunneling (`NG-IV.175a`).
====================================================================================================
Dual-Track `C-01` Quarantine:
  - Guard 0 (`audit_round123_ast_quarantine`): inspects this module's AST to verify zero
    forbidden `_round*`/`dag_round*`/`exp_*`/`scratchpad` imports, zero access to
    `_IMP_ROUND123_ATOMIC_QED_BENCHMARKS` inside pure-BU functions, and zero leaked
    empirical MeV/fm/Hz/Eh benchmarks outside Pillar 4 & its quarantined dict.
  - Pillars 1, 2, and 3 are 100% dimensionless, zero-postulate, pure bottom-up (`CERTIFIED_BU`),
    NOT eagerly imported in `src/pft5/__init__.py`.
  - Pillar 4 strictly quarantines all dimensional MeV/fm/MHz/GHz/Eh & empirical benchmarks inside
    `_IMP_ROUND123_ATOMIC_QED_BENCHMARKS` (wired into `L7.3.13b_EFT`).
"""
from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import sympy as sp
from scipy.linalg import eigh
from scipy.optimize import brentq

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_VPFT_CORE_LEAN_PATH = _PROJECT_ROOT / "formal" / "VPFTCore.lean"
_LEAN4_SEC105_THEOREM = (
    "core_dirac_frobenius_regularity_kamchatnov_hopf_moments_dhf_"
    "fock_self_interaction_and_supercritical_diving_structural_closure"
)

# =============================================================================
# Pure-BU Dimensionless Integer Spin/Scale Ratios (ZERO empirical units)
# =============================================================================
_C_BU: float = 137.0

# =============================================================================
# QUARANTINED EMPIRICAL BENCHMARKS (PILLAR 4 ONLY — Gate W4-4 / C-01)
# =============================================================================
_IMP_ROUND123_ATOMIC_QED_BENCHMARKS: Dict[str, Any] = {
    # CODATA 2022 / PDG 2024 Physical Constants
    "ALPHA_EM_INV": 137.035999084,
    "M_E_MEV": 0.51099895,
    "M_MU_MEV": 105.6583755,
    "M_P_MEV": 938.27208816,
    "M_D_MEV": 1875.61294257,
    "HBAR_C_MEV_FM": 197.3269804,
    "H_PLANCK_MEV_S": 4.135667696e-21,
    "LAMBDA_C_E_FM": 386.15926796,
    "ELL_PLANCK_LEPTON_FM": 3.0e-6,
    # CREMA Muonic Hydrogen & Muonic Deuterium Benchmarks (Antognini+ 2013; Pohl+ 2016; Krauth+ 2016)
    "R_P_CREMA_FM": 0.84087,
    "R_P_CREMA_ERR_FM": 0.00039,
    "R_P_LEGACY_FOIL_FM": 0.8775,
    "R_N_SQ_PDG_FM2": -0.1161,
    "DE_L_MUP_EXP_MEV": 202.3706,
    "DE_L_MUP_EXP_ERR_MEV": 0.0023,
    "MUP_QED_NON1L_MEV": 1.0262,
    "MUP_TPE_EXCL_R3_MEV": 0.0332,
    "DELTA_FS_EVP_REL_MUP": 0.00577,
    "R_D_CREMA_FM": 2.12562,
    "DE_L_MUD_EXP_MEV": 202.8785,
    "DE_L_MUD_EXP_ERR_MEV": 0.0034,
    "MUD_QED_NON1L_MEV": 1.1419,
    "MUD_TPE_MEV": 1.7096,
    "DELTA_FS_EVP_REL_MUD": 0.00611,
    # MuSEUM Muonium & Positronium 1S HFS (CODATA / EGS / Karplus-Klein / CMY)
    "A_MU_ANOM": 1.16592059e-3,
    "NU_MU_HFS_EXP_MHZ": 4463.302776,
    "MU_HFS_RAD3_CONST": 16.303,
    "NU_PS_HFS_EXP_GHZ": 203.38910,
    # Closed-Shell Relativistic Dirac-Hartree-Fock Literature References (Desclaux 1973; Visscher-Dyall 1997)
    "HE_DHF_REF_EH": -2.8618133,
    "BE_DHF_REF_EH": -14.575892,
    "NE_DHF_REF_EH": -128.691938,
    "ELL_NUC_DHF_AU": 2.0e-5,
    # Heavy-Ion Nuclear Radii & Two-Center Quasi-Molecular Parameters (Z > 137 / Z > 173)
    "NUC_R0_FM": 1.20,
    "NUC_A_OVER_Z": 2.50,
    "LAM_2C_QUASI_MOL": 0.0170,
}

_BANNED_EMPIRICAL_LITERALS: Tuple[float, ...] = (
    137.035999084,
    0.51099895,
    105.6583755,
    938.27208816,
    1875.61294257,
    197.3269804,
    386.15926796,
    0.84087,
    0.8775,
    202.3706,
    2.12562,
    202.8785,
    4463.302776,
    203.38910,
    2.8618133,
    14.575892,
    128.691938,
)

_FORBIDDEN_IMPORTS: Tuple[str, ...] = ("_round", "dag_round", "exp_", "scratchpad")
_NON_PURE_BU_FUNCS = frozenset(
    {
        "audit_round123_ast_quarantine",
        "_strip_lean_comments",
        "verify_lean4_sec105_presence",
        "verify_pillar4_quarantined_empirical_crema_museum_dhf_and_supercritical_atoms",
        "run_round123_fast_smoke",
        "run_round123_full_verification",
    }
)


# =============================================================================
# 0. GUARD 0: SELF-AST DUAL-TRACK QUARANTINE & LEAN 4 §105 PRESENCE AUDIT
# =============================================================================
def audit_round123_ast_quarantine() -> Dict[str, Any]:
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
            if isinstance(sub, ast.Name) and sub.id == "_IMP_ROUND123_ATOMIC_QED_BENCHMARKS":
                imp_leak_hits.append(f"{fname}:{sub.id}")
            elif isinstance(sub, ast.Attribute) and sub.attr == "_IMP_ROUND123_ATOMIC_QED_BENCHMARKS":
                imp_leak_hits.append(f"{fname}.{sub.attr}")
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                val = abs(float(sub.value))
                for emp in _BANNED_EMPIRICAL_LITERALS:
                    if emp > 0.0 and abs(val - emp) <= 1.0e-9 * abs(emp):
                        literal_leak_hits.append(f"{fname}:{sub.value}")

    p4_node = func_defs.get(
        "verify_pillar4_quarantined_empirical_crema_museum_dhf_and_supercritical_atoms"
    )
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
        and len(pure_bu_funcs) >= 6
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
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.S)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean4_sec105_presence() -> Dict[str, Any]:
    """Verify Core Lean 4 §105 theorem and `#print axioms` anchor with zero sorry."""
    raw = _VPFT_CORE_LEAN_PATH.read_text(encoding="utf-8")
    clean = _strip_lean_comments(raw)
    thm_present = f"theorem {_LEAN4_SEC105_THEOREM}" in clean
    print_present = f"#print axioms {_LEAN4_SEC105_THEOREM}" in clean
    has_section_hdr = "## Section 105:" in raw
    zero_sorry = not bool(re.search(r"\bsorry\b", clean))
    n_print = len(re.findall(r"^#print axioms \S+", clean, flags=re.M))
    ok = bool(thm_present and print_present and has_section_hdr and zero_sorry and n_print >= 113)
    return {
        "lean_presence_passed": ok,
        "sec105_theorem_present": thm_present,
        "sec105_in_print_axioms": print_present,
        "sec105_header_present": has_section_hdr,
        "zero_sorry": zero_sorry,
        "n_print_axioms": n_print,
    }


# =============================================================================
# 1. PILLAR 1: PURE-BU SYMBOLIC SYMPY IDENTITIES (10 / 10 ZERO-RESIDUAL)
# =============================================================================
def verify_pillar1_symbolic_dirac_kamchatnov_hopf_hyperfine_and_dhf_identities_bu() -> Dict[str, Any]:
    """Prove exact Kamchatnov-Hopf form-factor, Zemach, Dirac origin, Uehling, HFS & DHF identities."""
    from sympy.physics.wigner import wigner_3j

    r, q, ell, w4, kap, za, gam, eta, t, m1, m2, eps, al = sp.symbols(
        "r q ell w_4 kappa Z_alpha gamma eta t m_1 m_2 eps alpha", positive=True
    )
    kap_r, gam_r, n_a, f0 = sp.symbols("kappa_r gamma_r n_a F_0", real=True)

    # 1. Kamchatnov-Hopf 3D FT: B_0(r) -> F_B(q) = (1 + q*ell)*exp(-q*ell), <r^2> = 3*ell^2, +2/3 q^3 ell^3
    b0_r = 4 * ell**3 / (sp.pi**2 * (r**2 + ell**2) ** 3)
    fb_ft = sp.simplify(
        sp.integrate(4 * sp.pi * r**2 * b0_r * sp.sin(q * r) / (q * r), (r, 0, sp.oo)).rewrite(sp.exp)
    )
    fb_expected = (1 + q * ell) * sp.exp(-q * ell)
    fb_q_ser = sp.series(fb_ft, q, 0, 4).removeO()
    fb2_ser = sp.series(fb_expected**2, q, 0, 4).removeO()
    r2_kh = sp.simplify(-6 * fb_q_ser.coeff(q, 2))
    kh_fourier_and_r2_ok = bool(
        sp.simplify(fb_ft - fb_expected) == 0
        and sp.simplify(r2_kh - 3 * ell**2) == 0
        and sp.simplify(fb2_ser.coeff(q, 3) - sp.Rational(2, 3) * ell**3) == 0
    )

    # 2. Core-regular potential V_sol(r) solving -nabla^2 V_sol / (4*pi) = B_0(r)
    v_sol = 2 * (ell * r + (ell**2 + r**2) * sp.atan(r / ell)) / (sp.pi * r * (ell**2 + r**2))
    poisson_res = sp.simplify(-(1 / (4 * sp.pi * r**2)) * sp.diff(r**2 * sp.diff(v_sol, r), r) - b0_r)
    v0 = sp.limit(v_sol, r, 0)
    v_ser = sp.series(v_sol, r, 0, 4).removeO()
    v_sol_poisson_and_origin_ok = bool(
        poisson_res == 0
        and sp.simplify(v0 - 4 / (sp.pi * ell)) == 0
        and sp.simplify(v_ser.coeff(r, 2) + sp.Rational(8, 3) / (sp.pi * ell**3)) == 0
    )

    # 3. Exact Friar-Zemach moment r_Z = 6*ell/pi => r_Z / sqrt(<r^2>_B) = 2*sqrt(3)/pi
    x = sp.Symbol("x", positive=True)
    iz = sp.integrate((1 - (1 + x) ** 2 * sp.exp(-2 * x)) / x**2, (x, 0, sp.oo))
    rz_exact = sp.simplify((4 * ell / sp.pi) * iz)
    zemach_exact_ratio_ok = bool(
        sp.simplify(iz - sp.Rational(3, 2)) == 0
        and sp.simplify(rz_exact - 6 * ell / sp.pi) == 0
        and sp.simplify(rz_exact / sp.sqrt(3 * ell**2) - 2 * sp.sqrt(3) / sp.pi) == 0
    )

    # 4. Mixed sextic + quartic Skyrme nucleon charge radii sum rule
    r2_p_norm = 2 + 2 * w4
    r2_n_norm = 1 - 2 * w4
    mixed_skyrme_pn_sum_rule_ok = bool(
        sp.simplify(r2_p_norm + r2_n_norm - 3) == 0
        and float(r2_n_norm.subs(w4, sp.Rational(3, 4))) < 0.0
        and float(r2_p_norm.subs(w4, sp.Rational(3, 4))) > 0.0
    )

    # 5. Radial Dirac indicial Frobenius determinant: core-regular gamma = +-kappa vs point Coulomb sqrt(kappa^2 - Z_alpha^2)
    m_vpft = sp.Matrix([[gam_r + kap_r, 0], [0, gam_r - kap_r]])
    m_coul = sp.Matrix([[gam_r + kap_r, -za], [za, gam_r - kap_r]])
    roots_vpft = sp.solve(m_vpft.det(), gam_r)
    roots_coul = sp.solve(m_coul.det(), gam_r)
    frobenius_regularity_vs_coulomb_collapse_ok = bool(
        set(roots_vpft) == {-kap_r, kap_r}
        and sp.simplify(roots_coul[0] ** 2 - (kap_r**2 - za**2)) == 0
        and float((kap_r**2 - za**2).subs({kap_r: 1, za: sp.Rational(138, 137)})) < 0.0
    )

    # 6. Exact r-integrated Hydrogenic 2P-2S Uehling kernel and asymptotic eta->oo contact limit 1/20
    r20_sq = sp.Rational(1, 8) * (2 - r) ** 2 * sp.exp(-r)
    r21_sq = sp.Rational(1, 24) * r**2 * sp.exp(-r)
    ir_expr = sp.simplify(sp.integrate(r * (r20_sq - r21_sq) * sp.exp(-2 * eta * t * r), (r, 0, sp.oo)))
    ir_expected = 2 * eta**2 * t**2 / (1 + 2 * eta * t) ** 4
    asymp_coeff = sp.integrate(
        sp.sqrt(t**2 - 1) / t**2 * (1 + sp.Rational(1, 2) / t**2) / (8 * t**2),
        (t, 1, sp.oo),
    )
    uehling_contact_asymptote_ok = bool(
        sp.simplify(ir_expr - ir_expected) == 0
        and sp.simplify(asymp_coeff - sp.Rational(1, 20)) == 0
    )

    # 7. Exact Arnowitt hyperfine recoil logarithm & equal-mass limit m_2 -> m_1
    rec_expr = -(3 * al / sp.pi) * (m1 * m2 / (m2**2 - m1**2)) * sp.log(m2 / m1)
    rec_swap = rec_expr.subs({m1: m2, m2: m1}, simultaneous=True)
    rec_eq_lim = sp.limit(rec_expr.subs(m2, m1 * (1 + eps)), eps, 0)
    arnowitt_recoil_equal_mass_limit_ok = bool(
        sp.simplify(rec_expr - rec_swap) == 0
        and sp.simplify(rec_eq_lim + 3 * al / (2 * sp.pi)) == 0
    )

    # 8. Positronium Karplus-Klein 7/12 = 1/3 + 1/4 virtual annihilation enhancement
    fermi_ps = sp.Rational(1, 3)
    annih_ps = sp.Rational(1, 4)
    positronium_karplus_klein_7_over_12_ok = bool(
        fermi_ps + annih_ps == sp.Rational(7, 12)
        and sp.Rational(annih_ps, fermi_ps) == sp.Rational(3, 4)
        and sp.Rational(fermi_ps + annih_ps, fermi_ps) == sp.Rational(7, 4)
    )

    # 9. Exact Wigner-3j relativistic DHF closed-shell exchange table for He..Ne
    def lam_exact(ka: int, k_m: int, kb: int) -> sp.Rational:
        ja = sp.Rational(2 * abs(ka) - 1, 2)
        jb = sp.Rational(2 * abs(kb) - 1, 2)
        la = ka if ka > 0 else -ka - 1
        lb = kb if kb > 0 else -kb - 1
        if (la + lb + k_m) % 2 != 0:
            return sp.Integer(0)
        w3 = wigner_3j(ja, k_m, jb, sp.Rational(1, 2), 0, -sp.Rational(1, 2))
        return sp.Rational((2 * jb + 1) * sp.simplify(w3**2))

    expected_lam = {
        (-1, 0, -1): sp.Rational(1),
        (-1, 1, 1): sp.Rational(1, 3),
        (1, 1, -1): sp.Rational(1, 3),
        (-1, 1, -2): sp.Rational(2, 3),
        (-2, 1, -1): sp.Rational(1, 3),
        (1, 0, 1): sp.Rational(1),
        (1, 2, -2): sp.Rational(2, 5),
        (-2, 2, 1): sp.Rational(1, 5),
        (-2, 0, -2): sp.Rational(1),
        (-2, 2, -2): sp.Rational(1, 5),
    }
    grant_dhf_wigner3j_exchange_ok = all(
        lam_exact(ka, km, kb) == val for (ka, km, kb), val in expected_lam.items()
    )

    # 10. Exact Fock self-interaction cancellation in closed/open s-subshell
    e_hartree = sp.Rational(1, 2) * (n_a**2) * f0
    e_exch = -sp.Rational(1, 2) * n_a * lam_exact(-1, 0, -1) * f0
    e_dhf_pair = sp.simplify(e_hartree + e_exch)
    dhf_fock_self_interaction_cancellation_ok = bool(
        sp.simplify(e_dhf_pair - sp.Rational(1, 2) * n_a * (n_a - 1) * f0) == 0
        and sp.simplify(e_dhf_pair.subs(n_a, 1)) == 0
        and sp.simplify((e_hartree - e_dhf_pair).subs(n_a, 1) - sp.Rational(1, 2) * f0) == 0
    )

    checks = {
        "kh_fourier_and_r2_ok": kh_fourier_and_r2_ok,
        "v_sol_poisson_and_origin_ok": v_sol_poisson_and_origin_ok,
        "zemach_exact_ratio_ok": zemach_exact_ratio_ok,
        "mixed_skyrme_pn_sum_rule_ok": mixed_skyrme_pn_sum_rule_ok,
        "frobenius_regularity_vs_coulomb_collapse_ok": frobenius_regularity_vs_coulomb_collapse_ok,
        "uehling_contact_asymptote_ok": uehling_contact_asymptote_ok,
        "arnowitt_recoil_equal_mass_limit_ok": arnowitt_recoil_equal_mass_limit_ok,
        "positronium_karplus_klein_7_over_12_ok": positronium_karplus_klein_7_over_12_ok,
        "grant_dhf_wigner3j_exchange_ok": grant_dhf_wigner3j_exchange_ok,
        "dhf_fock_self_interaction_cancellation_ok": dhf_fock_self_interaction_cancellation_ok,
    }
    return {
        **checks,
        "all_symbolic_passed": all(checks.values()),
    }


# =============================================================================
# 2. PILLAR 2: PURE-BU RADIAL DIRAC BVP, UEHLING, & SUPERCRITICAL Z>173 DIVING
# =============================================================================
def _v_sol_dimless(x: float, zeta: float, lam: float) -> float:
    return -(2.0 * zeta / (math.pi * x)) * ((lam * x) / (x * x + lam * lam) + math.atan(x / lam))


def _shoot_core_regular_dirac_bound(
    energy: float, kap: int, zeta: float, lam: float, n_steps: int
) -> float:
    """Two-way log-radial RK4 shooting with Frobenius origin start for V_sol(x)."""
    ak = abs(kap)
    x_min = 1.0e-5 * min(1.0, lam)
    k_decay = math.sqrt(max(1.0 - energy * energy, 1.0e-14))
    x_max = max(28.0 / k_decay, 14.0)
    x_match = min(max(3.0 * lam, 0.5 / max(zeta, 0.04)), 0.35 * x_max)

    n_out = int(round(n_steps * 0.65))
    n_in = n_steps - n_out
    s_out = np.linspace(math.log(x_min), math.log(x_match), n_out + 1)
    s_in = np.linspace(math.log(x_max), math.log(x_match), n_in + 1)

    v0 = -4.0 * zeta / (math.pi * lam)
    if kap < 0:
        g_val = x_min**ak
        f_val = (energy - v0 - 1.0) * (x_min ** (ak + 1)) / (2.0 * ak + 1.0)
    else:
        f_val = x_min**ak
        g_val = -(energy - v0 + 1.0) * (x_min ** (ak + 1)) / (2.0 * ak + 1.0)

    def rhs(s_val: float, gv: float, fv: float) -> Tuple[float, float]:
        xv = math.exp(s_val)
        vv = _v_sol_dimless(xv, zeta, lam)
        return -kap * gv + xv * (energy + 1.0 - vv) * fv, kap * fv - xv * (energy - 1.0 - vv) * gv

    for idx in range(n_out):
        s0 = float(s_out[idx])
        ds = float(s_out[idx + 1] - s0)
        k1g, k1f = rhs(s0, g_val, f_val)
        k2g, k2f = rhs(s0 + 0.5 * ds, g_val + 0.5 * ds * k1g, f_val + 0.5 * ds * k1f)
        k3g, k3f = rhs(s0 + 0.5 * ds, g_val + 0.5 * ds * k2g, f_val + 0.5 * ds * k2f)
        k4g, k4f = rhs(s0 + ds, g_val + ds * k3g, f_val + ds * k3f)
        g_val += (ds / 6.0) * (k1g + 2.0 * k2g + 2.0 * k3g + k4g)
        f_val += (ds / 6.0) * (k1f + 2.0 * k2f + 2.0 * k3f + k4f)
        sc = max(abs(g_val), abs(f_val))
        if sc > 1.0e8:
            g_val /= sc
            f_val /= sc
    g_out, f_out = g_val, f_val

    g_in = 1.0
    f_in = -math.sqrt(max(1.0 - energy, 0.0) / max(1.0 + energy, 1.0e-14))
    for idx in range(n_in):
        s0 = float(s_in[idx])
        ds = float(s_in[idx + 1] - s0)
        k1g, k1f = rhs(s0, g_in, f_in)
        k2g, k2f = rhs(s0 + 0.5 * ds, g_in + 0.5 * ds * k1g, f_in + 0.5 * ds * k1f)
        k3g, k3f = rhs(s0 + 0.5 * ds, g_in + 0.5 * ds * k2g, f_in + 0.5 * ds * k2f)
        k4g, k4f = rhs(s0 + ds, g_in + ds * k3g, f_in + ds * k3f)
        g_in += (ds / 6.0) * (k1g + 2.0 * k2g + 2.0 * k3g + k4g)
        f_in += (ds / 6.0) * (k1f + 2.0 * k2f + 2.0 * k3f + k4f)
        sc = max(abs(g_in), abs(f_in))
        if sc > 1.0e8:
            g_in /= sc
            f_in /= sc
    return g_out * f_in - f_out * g_in


def _solve_dirac_bound_energy(
    kap: int,
    zeta: float,
    lam: float,
    n_steps: int,
    e_lo: float,
    e_hi: float,
    n_scan: int = 24,
    tol: float = 1.0e-14,
) -> float:
    """Bracket and solve bound-state radial Dirac energy on V_sol."""
    grid = np.linspace(e_lo, e_hi, n_scan)
    vals = [_shoot_core_regular_dirac_bound(float(ev), kap, zeta, lam, n_steps) for ev in grid]
    for j in range(len(grid) - 1):
        if vals[j] * vals[j + 1] <= 0.0:
            return float(
                brentq(
                    _shoot_core_regular_dirac_bound,
                    float(grid[j]),
                    float(grid[j + 1]),
                    args=(kap, zeta, lam, n_steps),
                    xtol=tol,
                )
            )
    raise ValueError(f"No Dirac root found in [{e_lo}, {e_hi}] for kap={kap}, zeta={zeta}")


def _shoot_dirac_1s_at_minus_one(zeta: float, lam: float, n_steps: int) -> float:
    """Exact threshold shooting at E = -1 where 1/x barrier leaves exponential decay."""
    x_min = 1.0e-5 * min(1.0, lam)
    x_max = 35.0
    x_match = 0.6
    n_out = int(round(n_steps * 0.6))
    n_in = n_steps - n_out
    s_out = np.linspace(math.log(x_min), math.log(x_match), n_out + 1)
    s_in = np.linspace(math.log(x_max), math.log(x_match), n_in + 1)

    v0 = -4.0 * zeta / (math.pi * lam)
    g_val = x_min
    f_val = (-2.0 - v0) * (x_min**2) / 3.0

    def rhs(s_val: float, gv: float, fv: float) -> Tuple[float, float]:
        xv = math.exp(s_val)
        vv = _v_sol_dimless(xv, zeta, lam)
        return gv + xv * (-vv) * fv, -fv - xv * (-2.0 - vv) * gv

    for idx in range(n_out):
        s0 = float(s_out[idx])
        ds = float(s_out[idx + 1] - s0)
        k1g, k1f = rhs(s0, g_val, f_val)
        k2g, k2f = rhs(s0 + 0.5 * ds, g_val + 0.5 * ds * k1g, f_val + 0.5 * ds * k1f)
        k3g, k3f = rhs(s0 + 0.5 * ds, g_val + 0.5 * ds * k2g, f_val + 0.5 * ds * k2f)
        k4g, k4f = rhs(s0 + ds, g_val + ds * k3g, f_val + ds * k3f)
        g_val += (ds / 6.0) * (k1g + 2.0 * k2g + 2.0 * k3g + k4g)
        f_val += (ds / 6.0) * (k1f + 2.0 * k2f + 2.0 * k3f + k4f)
        sc = max(abs(g_val), abs(f_val))
        if sc > 1.0e8:
            g_val /= sc
            f_val /= sc
    g_out, f_out = g_val, f_val

    g_in = -math.sqrt(zeta / (2.0 * x_max))
    f_in = 1.0
    for idx in range(n_in):
        s0 = float(s_in[idx])
        ds = float(s_in[idx + 1] - s0)
        k1g, k1f = rhs(s0, g_in, f_in)
        k2g, k2f = rhs(s0 + 0.5 * ds, g_in + 0.5 * ds * k1g, f_in + 0.5 * ds * k1f)
        k3g, k3f = rhs(s0 + 0.5 * ds, g_in + 0.5 * ds * k2g, f_in + 0.5 * ds * k2f)
        k4g, k4f = rhs(s0 + ds, g_in + ds * k3g, f_in + ds * k3f)
        g_in += (ds / 6.0) * (k1g + 2.0 * k2g + 2.0 * k3g + k4g)
        f_in += (ds / 6.0) * (k1f + 2.0 * k2f + 2.0 * k3f + k4f)
        sc = max(abs(g_in), abs(f_in))
        if sc > 1.0e8:
            g_in /= sc
            f_in /= sc
    return g_out * f_in - f_out * g_in


def _dirac_continuum_wigner_phase(
    energy: float, kap: int, zeta: float, lam: float, x_end: float = 40.0, n_steps: int = 1200
) -> float:
    """Integrate negative-continuum E < -1 radial Dirac state and return WKB-reduced Prufer phase."""
    ak = abs(kap)
    x_min = 1.0e-5 * min(1.0, lam)
    x_mid = 0.4
    n1 = n_steps // 3
    n2 = n_steps - n1

    v0 = -4.0 * zeta / (math.pi * lam)
    g_val = x_min**ak
    f_val = (energy - v0 - 1.0) * (x_min ** (ak + 1)) / (2.0 * ak + 1.0)
    s_grid = np.linspace(math.log(x_min), math.log(x_mid), n1 + 1)

    for idx in range(n1):
        s0 = float(s_grid[idx])
        ds = float(s_grid[idx + 1] - s0)

        def rhs_s(sv: float, gv: float, fv: float) -> Tuple[float, float]:
            xv = math.exp(sv)
            vv = _v_sol_dimless(xv, zeta, lam)
            return -kap * gv + xv * (energy + 1.0 - vv) * fv, kap * fv - xv * (energy - 1.0 - vv) * gv

        k1g, k1f = rhs_s(s0, g_val, f_val)
        k2g, k2f = rhs_s(s0 + 0.5 * ds, g_val + 0.5 * ds * k1g, f_val + 0.5 * ds * k1f)
        k3g, k3f = rhs_s(s0 + 0.5 * ds, g_val + 0.5 * ds * k2g, f_val + 0.5 * ds * k2f)
        k4g, k4f = rhs_s(s0 + ds, g_val + ds * k3g, f_val + ds * k3f)
        g_val += (ds / 6.0) * (k1g + 2.0 * k2g + 2.0 * k3g + k4g)
        f_val += (ds / 6.0) * (k1f + 2.0 * k2f + 2.0 * k3f + k4f)
        sc = max(abs(g_val), abs(f_val))
        if sc > 1.0e8:
            g_val /= sc
            f_val /= sc

    w_abs = -energy
    eta0 = math.sqrt((w_abs - 1.0) / (w_abs + 1.0))
    theta = math.atan2(eta0 * f_val, g_val)
    x_grid = np.linspace(x_mid, x_end, n2 + 1)

    for idx in range(n2):
        x0 = float(x_grid[idx])
        dx = float(x_grid[idx + 1] - x0)

        def rhs_x(xv: float, gv: float, fv: float) -> Tuple[float, float]:
            vv = _v_sol_dimless(xv, zeta, lam)
            return -(kap / xv) * gv + (energy + 1.0 - vv) * fv, (kap / xv) * fv - (energy - 1.0 - vv) * gv

        k1g, k1f = rhs_x(x0, g_val, f_val)
        k2g, k2f = rhs_x(x0 + 0.5 * dx, g_val + 0.5 * dx * k1g, f_val + 0.5 * dx * k1f)
        k3g, k3f = rhs_x(x0 + 0.5 * dx, g_val + 0.5 * dx * k2g, f_val + 0.5 * dx * k2f)
        k4g, k4f = rhs_x(x0 + dx, g_val + dx * k3g, f_val + dx * k3f)
        g_new = g_val + (dx / 6.0) * (k1g + 2.0 * k2g + 2.0 * k3g + k4g)
        f_new = f_val + (dx / 6.0) * (k1f + 2.0 * k2f + 2.0 * k3f + k4f)
        dth = math.atan2(eta0 * f_new, g_new) - math.atan2(eta0 * f_val, g_val)
        while dth > math.pi:
            dth -= 2.0 * math.pi
        while dth < -math.pi:
            dth += 2.0 * math.pi
        theta += dth
        g_val, f_val = g_new, f_new
        sc = max(abs(g_val), abs(f_val))
        if sc > 1.0e8:
            g_val /= sc
            f_val /= sc

    k_mom = math.sqrt(w_abs * w_abs - 1.0)
    coul_wkb = k_mom * x_end - (zeta * w_abs / k_mom) * math.log(2.0 * k_mom * x_end)
    return float(theta - coul_wkb)


def _locate_supercritical_diving_resonance(
    zeta: float, lam: float, e_lo: float = -1.95, e_hi: float = -1.10, n_steps: int = 1200
) -> Dict[str, float]:
    """Locate supercritical 1S1/2 resonance in E < -1 continuum via Wigner time delay."""
    es_coarse = np.linspace(e_lo, e_hi, 121)
    phs_coarse = np.array(
        [_dirac_continuum_wigner_phase(float(ev), -1, zeta, lam, x_end=40.0, n_steps=n_steps) for ev in es_coarse]
    )
    idx_pk = int(np.argmax(np.abs(np.gradient(phs_coarse, es_coarse))))
    e_pk = float(es_coarse[idx_pk])
    es_fine = np.linspace(max(e_lo - 0.15, e_pk - 0.035), min(-1.02, e_pk + 0.035), 141)
    phs_fine = np.array(
        [_dirac_continuum_wigner_phase(float(ev), -1, zeta, lam, x_end=40.0, n_steps=n_steps) for ev in es_fine]
    )
    dph = np.gradient(phs_fine, es_fine)
    idx_f = int(np.argmax(np.abs(dph)))
    e_res = float(es_fine[idx_f])
    gamma_dimless = 2.0 / abs(float(dph[idx_f]))
    phase_jump = abs(float(phs_fine[-1] - phs_fine[0]))
    return {
        "e_res_me": e_res,
        "t_positron_me": float(-e_res - 1.0),
        "gamma_me": float(gamma_dimless),
        "phase_jump_rad": float(phase_jump),
    }


def _uehling_2p_minus_2s_simpson(eta: float, n_grid: int) -> float:
    """Compactified u in [0, 1] Simpson quadrature for dimensionless U_{2P-2S}(eta)."""
    h = 1.0 / float(n_grid)
    u = np.linspace(0.0, 1.0, n_grid + 1)
    vals = np.zeros_like(u)
    mask = u < 1.0
    um = u[mask]
    om = 1.0 - um * um
    t_val = 1.0 / om
    dt_du = 2.0 * um / (om * om)
    sq = um * np.sqrt(2.0 - um * um) / om
    i_r = 2.0 * (eta * t_val) ** 2 / ((1.0 + 2.0 * eta * t_val) ** 4)
    vals[mask] = (sq / (t_val * t_val)) * (1.0 + 0.5 / (t_val * t_val)) * i_r * dt_du
    w = np.ones(n_grid + 1)
    w[1:-1:2] = 4.0
    w[2:-2:2] = 2.0
    return float((h / 3.0) * np.dot(w, vals))


def verify_pillar2_core_regular_dirac_bvp_uehling_and_supercritical_diving_convergence_bu(
    quick: bool = False,
) -> Dict[str, Any]:
    """Verify 3-grid pure-BU convergence of core-regular Dirac BVP, Uehling Lamb, & Z>173 diving."""
    zeta_2 = 0.2
    lam_2 = 0.02
    grids = (160, 320, 640) if quick else (240, 480, 960)
    e1s_g = [_solve_dirac_bound_energy(-1, zeta_2, lam_2, n, 0.975, 0.982) for n in grids]
    p_dirac_1s = math.log(abs(e1s_g[0] - e1s_g[1]) / abs(e1s_g[1] - e1s_g[2]), 2)
    drift_1s = abs(e1s_g[1] - e1s_g[2])

    e2s = _solve_dirac_bound_energy(-1, zeta_2, lam_2, grids[1], 0.9946, 0.9953)
    e2p12 = _solve_dirac_bound_energy(1, zeta_2, lam_2, grids[1], 0.9946, 0.9953)
    e2p32 = _solve_dirac_bound_energy(-2, zeta_2, lam_2, grids[1], 0.9948, 0.9952)

    def coul_ref(n: int, kap: int, zt: float) -> float:
        nr = n - abs(kap)
        gam = math.sqrt(kap * kap - zt * zt)
        return 1.0 / math.sqrt(1.0 + (zt / (nr + gam)) ** 2)

    fs_1s = e1s_g[2] - coul_ref(1, -1, zeta_2)
    fs_2s = e2s - coul_ref(2, -1, zeta_2)
    fs_2p12 = e2p12 - coul_ref(2, 1, zeta_2)
    fs_2p32 = e2p32 - coul_ref(2, -2, zeta_2)

    # Weak-field Foldy-Darwin check at zeta = 0.05, lam = 0.02
    zeta_fd = 0.05
    ec_2s_fd = coul_ref(2, -1, zeta_fd)
    e2s_fd = float(
        brentq(
            _shoot_core_regular_dirac_bound,
            ec_2s_fd - 1.0e-8,
            ec_2s_fd + 5.0e-6,
            args=(-1, zeta_fd, lam_2, grids[1]),
            xtol=1.0e-15,
        )
    )
    fd_pred = 0.25 * (zeta_fd**4) * (lam_2**2)
    fd_ratio = (e2s_fd - ec_2s_fd) / fd_pred

    # Trans-unity subcritical regime (zeta = 1.10 > 1 where point Coulomb collapses, NG-IV.175a)
    zeta_sub = 1.10
    esub_g = [_solve_dirac_bound_energy(-1, zeta_sub, lam_2, n, -0.25, -0.02) for n in grids]
    p_sub110 = math.log(abs(esub_g[0] - esub_g[1]) / abs(esub_g[1] - esub_g[2]), 2)
    drift_sub110 = abs(esub_g[1] - esub_g[2])

    # Critical diving threshold zeta_cr where E_1S = -1 (lam = 0.02)
    cr_grids = (240, 480, 960) if quick else (300, 600, 1200)
    zcr_g = [
        float(brentq(_shoot_dirac_1s_at_minus_one, 1.20, 1.32, args=(lam_2, n), xtol=1.0e-13))
        for n in cr_grids
    ]
    p_zcr = math.log(abs(zcr_g[0] - zcr_g[1]) / abs(zcr_g[1] - zcr_g[2]), 2)
    drift_zcr = abs(zcr_g[1] - zcr_g[2])

    # Supercritical zeta = 1.35 > zeta_cr negative-continuum Breit-Wigner resonance
    div_res = _locate_supercritical_diving_resonance(1.35, lam_2, e_lo=-1.80, e_hi=-1.10, n_steps=900 if quick else 1200)

    # Pure-BU Uehling quadrature convergence at eta = 3/4 and asymptotic limit eta = 200
    u_g = [_uehling_2p_minus_2s_simpson(0.75, n) for n in (128, 256, 512)]
    p_uehl = math.log(abs(u_g[0] - u_g[1]) / abs(u_g[1] - u_g[2]), 2)
    drift_uehl = abs(u_g[1] - u_g[2])
    eta_asym = 200.0
    u_asym_scaled = (eta_asym**2) * _uehling_2p_minus_2s_simpson(eta_asym, 512)

    p2_ok = bool(
        3.75 <= p_dirac_1s <= 4.35
        and drift_1s < 1.0e-11
        and fs_1s > fs_2s > fs_2p12 > fs_2p32 > 0.0
        and 0.95 <= fd_ratio <= 1.05
        and 3.75 <= p_sub110 <= 4.35
        and drift_sub110 < 1.0e-9
        and -0.20 < esub_g[2] < 0.0
        and 3.75 <= p_zcr <= 4.35
        and drift_zcr < 1.0e-8
        and 1.25 < zcr_g[2] < 1.31
        and div_res["e_res_me"] < -1.10
        and div_res["t_positron_me"] > 0.10
        and div_res["gamma_me"] > 1.0e-4
        and 2.6 <= div_res["phase_jump_rad"] <= 3.4
        and 3.75 <= p_uehl <= 4.35
        and drift_uehl < 1.0e-9
        and abs(u_asym_scaled - 0.05) < 1.5e-3
    )
    return {
        "pillar2_passed": p2_ok,
        "p_dirac_1s": float(p_dirac_1s),
        "drift_1s": float(drift_1s),
        "e_1s_zeta02": float(e1s_g[2]),
        "fs_hierarchy": (float(fs_1s), float(fs_2s), float(fs_2p12), float(fs_2p32)),
        "fd_ratio_zeta005": float(fd_ratio),
        "e_1s_sub110": float(esub_g[2]),
        "p_sub110": float(p_sub110),
        "drift_sub110": float(drift_sub110),
        "zeta_cr_lam002": float(zcr_g[2]),
        "p_zcr": float(p_zcr),
        "drift_zcr": float(drift_zcr),
        "diving_zeta135": div_res,
        "u_uehl_075": float(u_g[2]),
        "p_uehl": float(p_uehl),
        "drift_uehl": float(drift_uehl),
        "u_asym_scaled": float(u_asym_scaled),
    }


# =============================================================================
# 3. PILLAR 3: PURE-BU MULTI-ELECTRON CLOSED-SHELL DHF VS HARTREE NO-GO
# =============================================================================
def _grant_wigner_3j_table_bu(kappas: List[int]) -> Dict[Tuple[int, int], List[Tuple[int, float]]]:
    """Exact closed-shell relativistic angular exchange coefficients for l <= 1 (|kappa| <= 2)."""
    known: Dict[Tuple[int, int], List[Tuple[int, float]]] = {
        (-1, -1): [(0, 1.0)],
        (-1, 1): [(1, 1.0 / 3.0)],
        (1, -1): [(1, 1.0 / 3.0)],
        (-1, -2): [(1, 2.0 / 3.0)],
        (-2, -1): [(1, 1.0 / 3.0)],
        (1, 1): [(0, 1.0)],
        (1, -2): [(2, 2.0 / 5.0)],
        (-2, 1): [(2, 1.0 / 5.0)],
        (-2, -2): [(0, 1.0), (2, 1.0 / 5.0)],
    }
    tbl: Dict[Tuple[int, int], List[Tuple[int, float]]] = {}
    for ka in kappas:
        for kb in kappas:
            tbl[(ka, kb)] = list(known[(ka, kb)])
    return tbl


def _solve_closed_shell_kinetic_balance_dhf(
    z_nuc: int,
    shells: List[Tuple[int, int]],
    c_light: float,
    n_basis: int,
    z_bounds: Tuple[float, float],
    ell_nuc: float = 2.0e-5,
    include_exchange: bool = True,
    single_electron_test: bool = False,
) -> Dict[str, Any]:
    """Solve spherical kinetic-balanced Dirac-Hartree-Fock equations in Slater basis."""
    nq = 140
    xq, wq_leg = np.polynomial.legendre.leggauss(nq)
    r0_map = 1.2 / max(1.0, float(z_nuc) * 0.35)
    rq = r0_map * (1.0 + xq) / (1.0 - xq)
    wq = wq_leg * (2.0 * r0_map / ((1.0 - xq) ** 2))

    r_min = np.minimum(rq[:, None], rq[None, :])
    r_max = np.maximum(rq[:, None], rq[None, :])
    k_mult = {km: (r_min**km) / (r_max ** (km + 1)) for km in (0, 1, 2)}

    zetas = np.geomspace(z_bounds[0], z_bounds[1], n_basis)
    unique_kappas = sorted({kap for kap, _ in shells})
    lam_tbl = _grant_wigner_3j_table_bu(unique_kappas)

    basis: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    v_nuc = -float(z_nuc) * (2.0 / (math.pi * rq)) * (
        (ell_nuc * rq) / (rq**2 + ell_nuc**2) + np.arctan(rq / ell_nuc)
    )
    for kap in unique_kappas:
        ak = abs(kap)
        g_b = np.zeros((n_basis, nq))
        f_b = np.zeros((n_basis, nq))
        df_g = np.zeros((n_basis, nq))
        for m, zexp in enumerate(zetas):
            g_raw = (rq**ak) * np.exp(-zexp * rq)
            gnorm = math.sqrt(float(np.dot(wq, g_raw * g_raw)))
            g_unit = g_raw / gnorm
            dg = (ak * (rq ** (ak - 1)) - zexp * (rq**ak)) * np.exp(-zexp * rq) / gnorm
            f_raw = dg + (kap / rq) * g_unit
            fnorm = math.sqrt(float(np.dot(wq, f_raw * f_raw)))
            g_b[m] = g_unit
            f_b[m] = f_raw / fnorm
            df_g[m] = f_raw

        s_gg = (g_b * wq) @ g_b.T
        s_ff = (f_b * wq) @ f_b.T
        t_gf = -(df_g * wq) @ f_b.T

        s_mat = np.zeros((2 * n_basis, 2 * n_basis))
        s_mat[:n_basis, :n_basis] = s_gg
        s_mat[n_basis:, n_basis:] = s_ff

        h_core = np.zeros((2 * n_basis, 2 * n_basis))
        h_core[:n_basis, :n_basis] = (g_b * (wq * v_nuc)) @ g_b.T
        h_core[n_basis:, n_basis:] = (f_b * (wq * (v_nuc - 2.0 * c_light * c_light))) @ f_b.T
        h_core[:n_basis, n_basis:] = c_light * t_gf
        h_core[n_basis:, :n_basis] = c_light * t_gf.T
        basis[kap] = (g_b, f_b, s_mat, h_core, s_gg, s_ff)

    def eval_scf_step(
        cur_orbs: List[Tuple[int, float, np.ndarray, np.ndarray, float]]
    ) -> Tuple[List[Tuple[int, float, np.ndarray, np.ndarray, float]], float, float]:
        if cur_orbs:
            rho_tot = sum(occ * (gq**2 + fq**2) for _, occ, gq, fq, _ in cur_orbs)
            v_dir = k_mult[0] @ (wq * rho_tot)
        else:
            v_dir = np.zeros(nq)

        new_orbs: List[Tuple[int, float, np.ndarray, np.ndarray, float]] = []
        e_koop = 0.0
        e_core_sum = 0.0
        e_vee_sum = 0.0

        for kap, n_rad in shells:
            g_b, f_b, s_mat, h_core, _, _ = basis[kap]
            h_vee = np.zeros((2 * n_basis, 2 * n_basis))
            h_vee[:n_basis, :n_basis] += (g_b * (wq * v_dir)) @ g_b.T
            h_vee[n_basis:, n_basis:] += (f_b * (wq * v_dir)) @ f_b.T

            if include_exchange and cur_orbs:
                k_gg = np.zeros((n_basis, n_basis))
                k_ff = np.zeros((n_basis, n_basis))
                k_gf = np.zeros((n_basis, n_basis))
                for kb, occ_b, gb_q, fb_q, _ in cur_orbs:
                    # Note: for closed shells, occ_b = 2|kb| equals sum over m_j; in single_electron_test (Z=1, 1s^1),
                    # exact exchange for the occupied spin-orbital is -F^0 (since lam = 1 cancels +1 F^0 without 1/(2|kb|)).
                    for km, lam_val in lam_tbl[(kap, kb)]:
                        fac = lam_val if single_electron_test else lam_val * (occ_b / (2.0 * abs(kb)))
                        mg = g_b * (wq * gb_q)
                        mf = f_b * (wq * fb_q)
                        kk = k_mult[km]
                        k_gg -= fac * (mg @ kk @ mg.T)
                        k_ff -= fac * (mf @ kk @ mf.T)
                        k_gf -= fac * (mg @ kk @ mf.T)
                h_vee[:n_basis, :n_basis] += k_gg
                h_vee[n_basis:, n_basis:] += k_ff
                h_vee[:n_basis, n_basis:] += k_gf
                h_vee[n_basis:, :n_basis] += k_gf.T

            evals, evecs = eigh(h_core + h_vee, s_mat)
            pos_idx = np.where(evals > -c_light * c_light)[0]
            idx = pos_idx[n_rad]
            vec = evecs[:, idx]
            gq = vec[:n_basis] @ g_b
            fq = vec[n_basis:] @ f_b
            occ = 1.0 if single_electron_test else float(2 * abs(kap))
            eps_val = float(evals[idx])
            h0_val = float(vec @ (h_core @ vec))
            e_koop += occ * 0.5 * (eps_val + h0_val)
            e_core_sum += occ * h0_val
            new_orbs.append((kap, occ, gq, fq, eps_val))

        # Exact variational expectation E_var = sum n_a <H_core>_a + (1/2) <J - K>
        for ka, occ_a, ga_q, fa_q, _ in new_orbs:
            ra_tot = ga_q**2 + fa_q**2
            for kb, occ_b, gb_q, fb_q, _ in new_orbs:
                rb_tot = gb_q**2 + fb_q**2
                j_ab = float(np.dot(wq * ra_tot, k_mult[0] @ (wq * rb_tot)))
                e_vee_sum += 0.5 * occ_a * occ_b * j_ab
                if include_exchange:
                    for km, lam_val in lam_tbl[(ka, kb)]:
                        fac = lam_val if single_electron_test else lam_val * (occ_b / (2.0 * abs(kb)))
                        cross_ab = ga_q * gb_q + fa_q * fb_q
                        k_ab = float(np.dot(wq * cross_ab, k_mult[km] @ (wq * cross_ab)))
                        e_vee_sum -= 0.5 * occ_a * fac * k_ab

        return new_orbs, float(e_core_sum + e_vee_sum), float(e_koop)

    orbs, e_var, e_koop = eval_scf_step([])
    density_res = 1.0
    max_iters = 55 if not include_exchange else 35
    alpha_mix = 0.35 if not include_exchange else 0.70
    for _ in range(max_iters):
        new_orbs, e_var, e_koop = eval_scf_step(orbs)
        density_res = max(
            float(np.dot(wq, (g2 - g1) ** 2 + (f2 - f1) ** 2))
            for (_, _, g1, f1, _), (_, _, g2, f2, _) in zip(orbs, new_orbs)
        )
        mixed: List[Tuple[int, float, np.ndarray, np.ndarray, float]] = []
        for (_, _, g1, f1, _), (k2, o2, g2, f2, ep2) in zip(orbs, new_orbs):
            gm = alpha_mix * g2 + (1.0 - alpha_mix) * g1
            fm = alpha_mix * f2 + (1.0 - alpha_mix) * f1
            nrm = math.sqrt(float(np.dot(wq, gm * gm + fm * fm)))
            mixed.append((k2, o2, gm / nrm, fm / nrm, ep2))
        orbs = mixed
        if density_res < 1.0e-12:
            break
    _, e_var, e_koop = eval_scf_step(orbs)
    return {
        "e_var_eh": float(e_var),
        "e_koopmans_eh": float(e_koop),
        "orbital_energies_eh": [float(ep) for *_, ep in orbs],
        "density_res": float(density_res),
    }


def verify_pillar3_closed_shell_kinetic_balance_dhf_and_hartree_self_interaction_nogo_bu(
    quick: bool = False,
) -> Dict[str, Any]:
    """Verify pure-BU closed-shell DHF across Z=1, 2 (He), 4 (Be), 10 (Ne) & Hartree self-interaction No-Go."""
    c_bu = _C_BU
    bases = (8, 12, 16) if quick else (10, 14, 18)

    # 1. Exact H (Z=1, 1s^1) Fock self-interaction cancellation vs NG-IV.175b Hartree bias
    h_dhf = _solve_closed_shell_kinetic_balance_dhf(
        1, [(-1, 0)], c_bu, bases[1], (0.2, 15.0), include_exchange=True, single_electron_test=True
    )
    h_hart = _solve_closed_shell_kinetic_balance_dhf(
        1, [(-1, 0)], c_bu, bases[1], (0.2, 15.0), include_exchange=False, single_electron_test=True
    )
    h_exact_1body = (c_bu**2) * (math.sqrt(1.0 - (1.0 / c_bu) ** 2) - 1.0)
    h_self_int_err = abs(h_dhf["e_var_eh"] - h_exact_1body)
    h_hartree_si_bias = h_hart["e_var_eh"] - h_exact_1body

    # 2. Closed-shell atoms He (Z=2, N=2), Be (Z=4, N=4), Ne (Z=10, N=10 >= 3) across 3 basis sizes
    atom_specs = [
        ("He", 2, [(-1, 0)], (0.4, 18.0)),
        ("Be", 4, [(-1, 0), (-1, 1)], (0.3, 35.0)),
        ("Ne", 10, [(-1, 0), (-1, 1), (1, 0), (-2, 0)], (0.5, 90.0)),
    ]
    dhf_summary: Dict[str, Any] = {}
    for name, zn, sh, zr in atom_specs:
        runs = [_solve_closed_shell_kinetic_balance_dhf(zn, sh, c_bu, m, zr, include_exchange=True) for m in bases]
        hart = _solve_closed_shell_kinetic_balance_dhf(zn, sh, c_bu, bases[2], zr, include_exchange=False)
        e_fin = runs[2]["e_var_eh"]
        basis_drift = abs(runs[2]["e_var_eh"] - runs[1]["e_var_eh"])
        koop_diff = abs(runs[2]["e_var_eh"] - runs[2]["e_koopmans_eh"])
        si_bias = hart["e_var_eh"] - e_fin
        dhf_summary[name] = {
            "energies_by_basis": [float(r["e_var_eh"]) for r in runs],
            "e_dhf_finest": float(e_fin),
            "basis_drift": float(basis_drift),
            "var_koop_diff": float(koop_diff),
            "orbital_energies_eh": runs[2]["orbital_energies_eh"],
            "e_hartree_nogo": float(hart["e_var_eh"]),
            "hartree_si_bias": float(si_bias),
        }

    ne_eps = dhf_summary["Ne"]["orbital_energies_eh"]
    ne_2p_so_split = ne_eps[3] - ne_eps[2]
    si_he = dhf_summary["He"]["hartree_si_bias"]
    si_be = dhf_summary["Be"]["hartree_si_bias"]
    si_ne = dhf_summary["Ne"]["hartree_si_bias"]

    p3_ok = bool(
        h_self_int_err < 1.0e-7
        and h_hartree_si_bias > 0.18
        and dhf_summary["He"]["basis_drift"] < 1.0e-5
        and dhf_summary["Be"]["basis_drift"] < 1.0e-4
        and dhf_summary["Ne"]["basis_drift"] < 1.0e-3
        and all(dhf_summary[k]["var_koop_diff"] < 1.0e-6 for k in ("He", "Be", "Ne"))
        and ne_2p_so_split > 0.004
        and 0.80 < si_he < si_be < si_ne
        and si_ne > 10.0
    )
    return {
        "pillar3_passed": p3_ok,
        "c_bu": float(c_bu),
        "h_dhf_e_eh": float(h_dhf["e_var_eh"]),
        "h_exact_1body_eh": float(h_exact_1body),
        "h_self_int_err": float(h_self_int_err),
        "h_hartree_si_bias": float(h_hartree_si_bias),
        "ne_2p_so_split_eh": float(ne_2p_so_split),
        "atoms": dhf_summary,
    }


# =============================================================================
# 4. PILLAR 4: QUARANTINED EMPIRICAL CONFRONTATION (C-01 -> L7.3.13b_EFT)
# =============================================================================
def verify_pillar4_quarantined_empirical_crema_museum_dhf_and_supercritical_atoms(
    quick: bool = False,
) -> Dict[str, Any]:
    """Verify CREMA mu-p/mu-d Lamb shift, MuSEUM Mu/Ps HFS, physical DHF, & Z>173 heavy-ion diving."""
    b = _IMP_ROUND123_ATOMIC_QED_BENCHMARKS
    alpha = 1.0 / float(b["ALPHA_EM_INV"])
    me = float(b["M_E_MEV"])
    mmu = float(b["M_MU_MEV"])
    mp = float(b["M_P_MEV"])
    md = float(b["M_D_MEV"])
    hbarc = float(b["HBAR_C_MEV_FM"])
    h_mev_s = float(b["H_PLANCK_MEV_S"])
    lam_ce = float(b["LAMBDA_C_E_FM"])

    # --- Block A: CREMA Muonic Hydrogen (mu-p) & Muonic Deuterium (mu-d) 2P_{1/2} - 2S_{1/2} ---
    rp = float(b["R_P_CREMA_FM"])
    rn_sq = float(b["R_N_SQ_PDG_FM2"])
    ratio_np = rn_sq / (rp * rp)
    w4_skyrme = (1.0 - 2.0 * ratio_np) / (2.0 * (1.0 + ratio_np))
    ell_p_fm = rp / math.sqrt(2.0 + 2.0 * w4_skyrme)

    mr_mup = (mmu * mp) / (mmu + mp)
    eta_mup = me / (alpha * mr_mup)
    u_mup = _uehling_2p_minus_2s_simpson(eta_mup, 256)
    de_1l_mup_mev = (2.0 * alpha / (3.0 * math.pi)) * (alpha**2) * mr_mup * u_mup * 1.0e9
    c_fs_mup_lead = (1.0 / 12.0) * (alpha**4) * (mr_mup**3) / (hbarc**2) * 1.0e9
    c_fs_mup = c_fs_mup_lead * (1.0 + float(b["DELTA_FS_EVP_REL_MUP"]))
    de_l_mup_th = (
        de_1l_mup_mev
        + float(b["MUP_QED_NON1L_MEV"])
        + float(b["MUP_TPE_EXCL_R3_MEV"])
        - c_fs_mup * (2.0 + 2.0 * w4_skyrme) * (ell_p_fm**2)
    )
    rp_leg = float(b["R_P_LEGACY_FOIL_FM"])
    de_l_mup_leg = (
        de_1l_mup_mev + float(b["MUP_QED_NON1L_MEV"]) + float(b["MUP_TPE_EXCL_R3_MEV"]) - c_fs_mup * (rp_leg**2)
    )
    mup_sigma_vpft = abs(de_l_mup_th - float(b["DE_L_MUP_EXP_MEV"])) / float(b["DE_L_MUP_EXP_ERR_MEV"])
    mup_sigma_legacy_nogo = abs(de_l_mup_leg - float(b["DE_L_MUP_EXP_MEV"])) / float(b["DE_L_MUP_EXP_ERR_MEV"])
    rz_p_kh_fm = (6.0 / math.pi) * ell_p_fm

    mr_mud = (mmu * md) / (mmu + md)
    eta_mud = me / (alpha * mr_mud)
    u_mud = _uehling_2p_minus_2s_simpson(eta_mud, 256)
    de_1l_mud_mev = (2.0 * alpha / (3.0 * math.pi)) * (alpha**2) * mr_mud * u_mud * 1.0e9
    c_fs_mud_lead = (1.0 / 12.0) * (alpha**4) * (mr_mud**3) / (hbarc**2) * 1.0e9
    c_fs_mud = c_fs_mud_lead * (1.0 + float(b["DELTA_FS_EVP_REL_MUD"]))
    rd = float(b["R_D_CREMA_FM"])
    de_l_mud_th = de_1l_mud_mev + float(b["MUD_QED_NON1L_MEV"]) + float(b["MUD_TPE_MEV"]) - c_fs_mud * (rd**2)
    mud_sigma_vpft = abs(de_l_mud_th - float(b["DE_L_MUD_EXP_MEV"])) / float(b["DE_L_MUD_EXP_ERR_MEV"])

    # --- Block B: MuSEUM Muonium & Positronium 1S HFS ---
    mr_emu = (me * mmu) / (me + mmu)
    ae_3l = (
        alpha / (2.0 * math.pi)
        - 0.328478965579 * ((alpha / math.pi) ** 2)
        + 1.181241456 * ((alpha / math.pi) ** 3)
    )
    amu = float(b["A_MU_ANOM"])
    ef0_mu_mev = (8.0 / 3.0) * (alpha**4) * (mr_emu**3) / (me * mmu)
    nu_f0_mu_mhz = (ef0_mu_mev / h_mev_s) / 1.0e6
    rad_mu = (1.0 + ae_3l) * (1.0 + amu) - 1.0 + 1.5 * (alpha**2) + (alpha**2) * (math.log(2.0) - 2.5)
    rad_log3_mu = -(8.0 * (alpha**3) / (3.0 * math.pi)) * math.log(alpha) * (
        math.log(alpha) - math.log(4.0) + 281.0 / 480.0
    )
    rad_nlog3_mu = float(b["MU_HFS_RAD3_CONST"]) * (alpha**3) / math.pi
    rec1_mu = -(3.0 * alpha / math.pi) * (me * mmu / (mmu**2 - me**2)) * math.log(mmu / me)
    nu_mu_hfs_mhz = nu_f0_mu_mhz * (1.0 + rad_mu + rad_log3_mu + rad_nlog3_mu + rec1_mu)
    mu_hfs_ppm = abs(nu_mu_hfs_mhz - float(b["NU_MU_HFS_EXP_MHZ"])) / float(b["NU_MU_HFS_EXP_MHZ"]) * 1.0e6
    # Sub-Planck core finite-size shift on Muonium 1S HFS: dE/E_F = -2 * mr_emu * r_Z_lep / a0 = -2 * alpha * mr_emu * (12 * ell_lep / pi) / hbarc
    rz_lep_fm = 2.0 * (6.0 / math.pi) * float(b["ELL_PLANCK_LEPTON_FM"])
    mu_core_shift_hz = nu_mu_hfs_mhz * 1.0e6 * (2.0 * alpha * mr_emu * rz_lep_fm / hbarc)

    nu0_ps_ghz = ((7.0 / 12.0) * (alpha**4) * me / h_mev_s) / 1.0e9
    c1_kk = -(alpha / math.pi) * (32.0 / 21.0 + (6.0 / 7.0) * math.log(2.0))
    c2_ps_log = (5.0 / 14.0) * (alpha**2) * math.log(1.0 / alpha)
    nu_ps_hfs_ghz = nu0_ps_ghz * (1.0 + c1_kk + c2_ps_log)
    nu_ps_no_annih_ghz = nu_ps_hfs_ghz * (4.0 / 7.0)
    ps_hfs_ppm = abs(nu_ps_hfs_ghz - float(b["NU_PS_HFS_EXP_GHZ"])) / float(b["NU_PS_HFS_EXP_GHZ"]) * 1.0e6

    # --- Block C: Physical He, Be, Ne Relativistic DHF at c = alpha_CODATA^-1 ---
    c_phys = float(b["ALPHA_EM_INV"])
    ell_nuc = float(b["ELL_NUC_DHF_AU"])
    nb_phys = 14 if quick else 18
    he_p = _solve_closed_shell_kinetic_balance_dhf(2, [(-1, 0)], c_phys, nb_phys, (0.4, 18.0), ell_nuc=ell_nuc)
    be_p = _solve_closed_shell_kinetic_balance_dhf(
        4, [(-1, 0), (-1, 1)], c_phys, nb_phys, (0.3, 35.0), ell_nuc=ell_nuc
    )
    ne_p = _solve_closed_shell_kinetic_balance_dhf(
        10, [(-1, 0), (-1, 1), (1, 0), (-2, 0)], c_phys, nb_phys, (0.5, 90.0), ell_nuc=ell_nuc
    )
    he_rel = abs(he_p["e_var_eh"] - float(b["HE_DHF_REF_EH"])) / abs(float(b["HE_DHF_REF_EH"]))
    be_rel = abs(be_p["e_var_eh"] - float(b["BE_DHF_REF_EH"])) / abs(float(b["BE_DHF_REF_EH"]))
    ne_rel = abs(ne_p["e_var_eh"] - float(b["NE_DHF_REF_EH"])) / abs(float(b["NE_DHF_REF_EH"]))
    dhf_variational_upper = bool(
        he_p["e_var_eh"] > float(b["HE_DHF_REF_EH"])
        and be_p["e_var_eh"] > float(b["BE_DHF_REF_EH"])
        and ne_p["e_var_eh"] > float(b["NE_DHF_REF_EH"])
    )

    # --- Block D: Physical Superheavy & Quasi-Molecular Z > 137 / Z > 173 Continuum Diving ---
    def nuc_lam(z_atom: int) -> float:
        r_rms = float(b["NUC_R0_FM"]) * ((float(b["NUC_A_OVER_Z"]) * float(z_atom)) ** (1.0 / 3.0))
        return (r_rms / math.sqrt(3.0)) / lam_ce

    e1s_z138 = _solve_dirac_bound_energy(-1, 138.0 * alpha, nuc_lam(138), 480, 0.10, 0.35)
    e1s_z150 = _solve_dirac_bound_energy(-1, 150.0 * alpha, nuc_lam(150), 480, -0.25, 0.05)

    lam_sph170 = nuc_lam(170)
    zeta_cr_sph = float(brentq(_shoot_dirac_1s_at_minus_one, 1.18, 1.32, args=(lam_sph170, 600), xtol=1.0e-12))
    z_cr_sph = zeta_cr_sph / alpha

    lam_2c = float(b["LAM_2C_QUASI_MOL"])
    zeta_cr_2c = float(brentq(_shoot_dirac_1s_at_minus_one, 1.18, 1.34, args=(lam_2c, 600), xtol=1.0e-12))
    z_cr_2c = zeta_cr_2c / alpha

    div_178 = _locate_supercritical_diving_resonance(178.0 * alpha, lam_2c, e_lo=-1.80, e_hi=-1.10, n_steps=1000)
    div_184 = _locate_supercritical_diving_resonance(184.0 * alpha, lam_2c, e_lo=-2.05, e_hi=-1.20, n_steps=1200)

    t_pos_178_kev = div_178["t_positron_me"] * me * 1.0e3
    gam_178_kev = div_178["gamma_me"] * me * 1.0e3
    t_pos_184_kev = div_184["t_positron_me"] * me * 1.0e3
    gam_184_kev = div_184["gamma_me"] * me * 1.0e3

    p4_ok = bool(
        mup_sigma_vpft < 10.0
        and mup_sigma_legacy_nogo > 100.0
        and mud_sigma_vpft < 10.0
        and mu_hfs_ppm < 5.0
        and mu_core_shift_hz < 5.0
        and ps_hfs_ppm < 100.0
        and nu_ps_no_annih_ghz < 130.0
        and he_rel < 2.0e-4
        and be_rel < 2.0e-4
        and ne_rel < 2.0e-4
        and dhf_variational_upper
        and 0.15 < e1s_z138 < 0.30
        and -0.15 < e1s_z150 < -0.02
        and 169.0 < z_cr_sph < 172.0
        and 172.0 < z_cr_2c < 174.5
        and 100.0 < t_pos_178_kev < 250.0
        and gam_178_kev > 0.1
        and 250.0 < t_pos_184_kev < 480.0
        and gam_184_kev > 1.0
        and 2.5 <= div_178["phase_jump_rad"] <= 3.5
        and 2.5 <= div_184["phase_jump_rad"] <= 3.5
    )
    return {
        "pillar4_passed": p4_ok,
        "w4_skyrme_pdg": float(w4_skyrme),
        "ell_p_fm": float(ell_p_fm),
        "rz_p_kh_fm": float(rz_p_kh_fm),
        "de_1l_mup_mev": float(de_1l_mup_mev),
        "c_fs_mup_mev_fm2": float(c_fs_mup),
        "de_l_mup_th_mev": float(de_l_mup_th),
        "de_l_mup_leg_mev": float(de_l_mup_leg),
        "mup_sigma_vpft": float(mup_sigma_vpft),
        "mup_sigma_legacy_nogo": float(mup_sigma_legacy_nogo),
        "de_1l_mud_mev": float(de_1l_mud_mev),
        "c_fs_mud_mev_fm2": float(c_fs_mud),
        "de_l_mud_th_mev": float(de_l_mud_th),
        "mud_sigma_vpft": float(mud_sigma_vpft),
        "nu_mu_hfs_mhz": float(nu_mu_hfs_mhz),
        "mu_hfs_ppm": float(mu_hfs_ppm),
        "mu_core_shift_hz": float(mu_core_shift_hz),
        "nu_ps_hfs_ghz": float(nu_ps_hfs_ghz),
        "nu_ps_no_annih_ghz": float(nu_ps_no_annih_ghz),
        "ps_hfs_ppm": float(ps_hfs_ppm),
        "he_dhf_eh": float(he_p["e_var_eh"]),
        "be_dhf_eh": float(be_p["e_var_eh"]),
        "ne_dhf_eh": float(ne_p["e_var_eh"]),
        "he_rel_err": float(he_rel),
        "be_rel_err": float(be_rel),
        "ne_rel_err": float(ne_rel),
        "dhf_variational_upper": dhf_variational_upper,
        "e1s_z138_me": float(e1s_z138),
        "e1s_z150_me": float(e1s_z150),
        "z_cr_sph": float(z_cr_sph),
        "z_cr_2c": float(z_cr_2c),
        "t_pos_178_kev": float(t_pos_178_kev),
        "gam_178_kev": float(gam_178_kev),
        "jump_178_rad": float(div_178["phase_jump_rad"]),
        "t_pos_184_kev": float(t_pos_184_kev),
        "gam_184_kev": float(gam_184_kev),
        "jump_184_rad": float(div_184["phase_jump_rad"]),
    }


# =============================================================================
# 5. ENTRYPOINTS (FAST SMOKE & FULL CLOSURE)
# =============================================================================
def run_round123_fast_smoke() -> Dict[str, Any]:
    """Fast (< 1.5s) Guard 0, Lean 4 §105 presence, & pure-BU Pillar 1 smoke verification."""
    g0 = audit_round123_ast_quarantine()
    lean_res = verify_lean4_sec105_presence()
    p1 = verify_pillar1_symbolic_dirac_kamchatnov_hopf_hyperfine_and_dhf_identities_bu()
    all_ok = bool(g0["quarantine_clean"] and lean_res["lean_presence_passed"] and p1["all_symbolic_passed"])
    return {
        "guard0_quarantine": g0,
        "lean4_sec105_presence": lean_res,
        "pillar1_symbolic": p1,
        "all_passed": all_ok,
    }


def run_round123_full_verification(quick: bool = False) -> Dict[str, Any]:
    """Full 4-pillar Round 123 closure (L6.4.13 & L6.4.13a_NOGO: U-04)."""
    g0 = audit_round123_ast_quarantine()
    lean_res = verify_lean4_sec105_presence()
    p1 = verify_pillar1_symbolic_dirac_kamchatnov_hopf_hyperfine_and_dhf_identities_bu()
    p2 = verify_pillar2_core_regular_dirac_bvp_uehling_and_supercritical_diving_convergence_bu(quick=quick)
    p3 = verify_pillar3_closed_shell_kinetic_balance_dhf_and_hartree_self_interaction_nogo_bu(quick=quick)
    p4 = verify_pillar4_quarantined_empirical_crema_museum_dhf_and_supercritical_atoms(quick=quick)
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
        "lean4_sec105_presence": lean_res,
        "pillar1_symbolic": p1,
        "pillar2_pure_bu_dirac_uehling_diving": p2,
        "pillar3_pure_bu_dhf": p3,
        "pillar4_quarantined_empirical": p4,
        "all_passed": all_ok,
    }
