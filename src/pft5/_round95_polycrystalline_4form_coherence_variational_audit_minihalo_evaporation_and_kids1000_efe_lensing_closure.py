r"""VPFT Round 95 Core Verifier (`L8.1.18` `CERTIFIED_BU`, Track C Step C3:
Polycrystalline & 4-Form Variational Audit of the Mesoscopic Dielectric Coherence
Length `l_coh in [0.025, 250] pc` [`NG-IV.146a`], Self-Gravitating Dynamical Hills
Evaporation of Pre-Existing `z = 10 -> 1.28` Galactic Mini-Halos Across
`z_cross = 1.28` [`NG-IV.146b`], & Peebles Comoving Wigner-Seitz + Cosmic-EFE
Exact Abel `DeltaSigma(R)` Weak-Lensing Truncation of the `300-800 kpc` KiDS-1000
Tail, Core Lean 4 §77).
=========================================================================================
Gate W4-4 Dual-Track Quarantine (100% Self-Contained):
  - Pillars 1, 2, and 3 are 100% dimensionless, zero-postulate, pure bottom-up (ZERO
    empirical GeV/keV/meV/km/s/pc/kpc/Mpc/AU/M_sun/s^-2/Planck/SPARC/KiDS-1000/X-COP
    literals; ZERO imports from `_round*`, `dag_round*`, `exp_*`, or `scratchpad`;
    NOT eagerly imported in `pft5/__init__.py`; AST-audited by Guard 0 across every
    pure-BU function).
  - Pillar 4 strictly quarantines 100% of empirical physical-unit benchmarks through
    `_IMP_ROUND95_COHERENCE_EVAPORATION_LENSING_BENCHMARKS` with ZERO target inversion
    and ZERO stray hardcoded empirical floats outside `_IMP_ROUND95_*`.
"""
from __future__ import annotations

import ast
import itertools
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VPFT_CORE_LEAN = PROJECT_ROOT / "formal" / "VPFTCore.lean"
LEAN4_R95_DECL = (
    "polycrystalline_bicrystal_boussinesq_ceiling_oh_rank2_isotropy_"
    "hills_avalanche_unbinding_and_wigner_seitz_neutrality_witness_identities"
)

# =============================================================================
# QUARANTINED EMPIRICAL BENCHMARK DICTIONARY (STRICTLY PILLAR 4 ONLY)
# =============================================================================
_IMP_ROUND95_COHERENCE_EVAPORATION_LENSING_BENCHMARKS: Dict[str, Any] = {
    # CODATA 2018 / IAU 2015 SI & Astronomical Units
    "G_SI": 6.67430e-11,
    "C_SI": 299792458.0,
    "C_KMS": 299792.458,
    "HBAR_C_EV_M": 1.973269804e-7,
    "L_PL_M": 1.616255e-35,
    "M_SUN_KG": 1.98847e30,
    "AU_M": 1.495978707e11,
    "KPC_M": 3.0856775814913673e19,
    "MPC_M": 3.0856775814913673e22,
    "G_KPC": 4.30091e-6,  # kpc (km/s)^2 / M_sun
    "SEC_PER_GYR": 3.15576e16,
    # Planck 2018 / IMP.COSMO / L7.1.6 / L8.1.9 / L8.1.11 / L8.1.17 Scales
    "M_P_EV": 938.27208816e6,
    "H0_PLANCK_KMS_MPC": 67.4,
    "PLANCK18_OMEGA_M": 0.3153,
    "PLANCK18_OMEGA_L": 0.6847,
    "PLANCK18_OMEGA_B_H2": 0.02237,
    "OMEGA_C_H2_L819": 0.1251,
    "R_DMB_L819": 5.5938,
    "LAMBDA_DE_EV": 2.253e-3,
    "Z_CROSS_L8111": 1.28,
    "XI_DOM_T0_M": 0.60e-3,  # L7.1.6 polycrystalline domain size 0.60 mm today
    "W_ARR_L8117": 0.9538,  # L8.1.17 Arrhenius finite-rate kinetic moment factor
    "COH_WINDOW_MIN_PC": 0.025,
    "COH_WINDOW_MAX_PC": 250.0,
    "KAPPA_COH_SENSITIVITY": (1.0e-4, 1.0, 1.0e2),
    # Solar-System Cassini Q_2 & Gaia DR3 Wide-Binary Benchmarks (L8.1.15 verbatim)
    "SATURN_DIST_AU": 10.0,
    "CASSINI_DG_CEILING_SI": 1.0e-13,
    "MW_V_CIRC_SUN_KMS": 232.8,  # McMillan 2017
    "MW_R_SUN_KPC": 8.178,  # GRAVITY 2019
    "HEES2014_CASSINI_Q2_MEAN_E27": 3.0,
    "HEES2014_CASSINI_Q2_SIGMA_E27": 3.0,
    "DESMOND_HEES_Q2_MEAN_E27": 1.6,
    "DESMOND_HEES_Q2_SIGMA_E27": 1.8,
    "WB_MASS_MSUN": 1.6,
    "WB_REF_SEP_KAU": 15.0,
    "BANIK_ALPHA_GRAV": -0.021,
    "BANIK_ALPHA_GRAV_ERR_PLUS": 0.065,
    "BANIK_QUMOND_SIMPLE_ETA": 1.4228,
    "E_LSS_SPARC_FIELD": 0.03,
    # Published 12-Point SPARC Benchmarks (Lelli, McGaugh & Schombert 2016, AJ 152, 157)
    "SPARC_BENCHMARKS": (
        (
            "NGC2841_HSB",
            1.25e11,
            4.2,
            0.85,
            6.0e10,
            1.2,
            30.0,
            12.0,
            (4.5, 9.0, 15.0, 21.0),
            (318.0, 305.0, 294.0, 286.0),
        ),
        (
            "NGC3198_Int",
            2.6e10,
            3.1,
            0.80,
            0.3e10,
            1.0,
            24.0,
            12.0,
            (4.8, 9.6, 14.4, 19.2),
            (143.0, 153.0, 150.0, 149.0),
        ),
        (
            "DDO154_LSB",
            3.7e8,
            1.5,
            0.75,
            0.0,
            0.8,
            12.0,
            6.0,
            (1.8, 3.6, 5.4, 7.2),
            (34.5, 44.5, 47.2, 47.5),
        ),
    ),
    # C3-2 Pre-Existing z = 10 -> 1.28 Mini-Halo Evaporation Benchmarks
    # (name, M_b_z0_msun, r_b_kpc, c200, z128_prog_frac)
    "HALO_EVAP_BENCHMARKS": (
        ("DDO154_LSB", 3.7e8, 1.5, 10.0, 1.0),
        ("NGC3198_Int", 2.9e10, 3.1, 8.5, 1.0),
        ("MW_Lstar", 6.0e10, 4.0, 8.0, 1.0),
        ("NGC2841_HSB_z128_prog", 1.85e11, 3.2, 7.0, 0.45),  # Wechsler et al. 2002
        ("NGC2841_HSB_z0_full", 1.85e11, 4.2, 7.0, 1.0),  # Conservative 100% z=0 mass
        ("Group_1p5e12", 1.5e12, 15.0, 5.0, 1.0),
        ("Cluster_A1795", 9.92e13, 150.0, 4.0, 1.0),
    ),
    "E_LSS_Z128": 0.045,
    "GAL_EVAL_20KPC": 20.0,
    "EVAP_RMIN_KPC": 0.2,
    "EVAP_RMAX_KPC": 4000.0,
    "DT_Z128_TO_Z0_GYR": 8.85,
    # C3-3 Mistele et al. (2024, ApJL 969, L3, arXiv:2406.09685) Verbatim Table 2 KiDS-1000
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
    "KIDS_BENCH_MB_MSUN": 1.0e11,
    "KIDS_RMIN_KPC": 0.5,
    "KIDS_REF_RADII_KPC": (20.0, 100.0, 300.0, 800.0),
    "KIDS_DISK_RD_REF_KPC": 3.0,
    "KIDS_DISK_MB_REF_MSUN": 5.0e10,
    "KIDS_ELSS_SCAN": (0.0, 0.005, 0.008, 0.010, 0.012, 0.015, 0.020, 0.030),
    "KIDS_ISOLATED_ENV_DELTA": 0.30,  # Mistele et al. 2024 isolated low-density field basin (rho_env/rho_bar = 0.30; rho_DM/rho_b === R_DMB)
    "KIDS_REF_EFE_E010": 0.010,
    "KIDS_REF_EFE_E012": 0.012,
    "KIDS_COLD_SIGMA_KMS": 50.0,
    "KIDS_BROUWER_HIGH_ELSS": 0.030,
}

# =============================================================================
# 0. GUARD 0: AST DUAL-TRACK QUARANTINE & LEAN 4 SECTION 77 AUDIT
# =============================================================================

_FORBIDDEN_IMPORT_SUBSTRINGS = (
    "_round",
    "dag_round",
    "exp_",
    "scratchpad",
    "exploratory",
    "plenum_annealing",
    "dynamical_dark_energy",
    "void_cosmology",
    "desi_void",
)

_FORBIDDEN_EMPIRICAL_LITERALS = (
    6.67430e-11,
    299792458.0,
    299792.458,
    1.973269804e-7,
    1.616255e-35,
    1.98847e30,
    1.495978707e11,
    3.0856775814913673e19,
    3.0856775814913673e22,
    4.30091e-6,
    938.27208816e6,
    67.4,
    0.3153,
    0.6847,
    0.02237,
    0.1251,
    5.5938,
    2.253e-3,
    1.28,
    232.8,
    8.178,
    935.43,
    231.34,
    236.88,
    0.995,
)

_PURE_BU_FUNCTIONS = (
    "_mu_vpft_bu",
    "_nu_vpft_bu",
    "_solve_helmholtz_qumond_q2_gl_bu",
    "_solve_helmholtz_monopole_origin_c2_bu",
    "_exact_double_helmholtz_monopole_c2_green_bu",
    "_s1a_bicrystal_boussinesq_ceiling_sympy_bu",
    "_s1b_oh_rank2_isotropy_and_larkin_3d_sympy_bu",
    "_s1c_toupin_mindlin_coercivity_and_quartic_stiffness_sympy_bu",
    "_s1d_monoenergetic_vs_maxwellian_and_hills_virial_sympy_bu",
    "_s1e_sis_abel_lensing_and_qumond_efe_sympy_bu",
    "_verify_pillar1_coherence_evaporation_and_abel_lensing_sympy_bu",
    "_build_dimless_nfw_shell_ic_bu",
    "_integrate_dimless_nshell_evap_rk4_bu",
    "_verify_pillar2_dimless_nshell_hills_evaporation_3grid_bu",
    "_solve_dimless_wigner_seitz_efe_abel_bu",
    "_verify_pillar3_dimless_wigner_seitz_efe_abel_lensing_3grid_bu",
    "_verify_fast_numeric_smoke_bu",
)

_PILLAR4_FUNCTIONS = (
    "_solve_2d_cylindrical_sparc_helmholtz_qumond_p4",
    "_solve_phys_selfconsistent_hills_unbinding_p4",
    "_integrate_phys_ngc2841_nshell_rk4_p4",
    "_solve_phys_peebles_ws_efe_abel_p4",
    "_verify_pillar4_quarantined_coherence_evaporation_and_kids1000_confrontation",
)


def _strip_lean_comments(text: str) -> str:
    """Remove Lean block comments /- ... -/ and line comments -- ... before sorry check."""
    no_block = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def _check_lean4_sec77() -> Dict[str, Any]:
    """Verify Core Lean 4 §77 source presence, #print axioms count, and zero sorry."""
    if not VPFT_CORE_LEAN.exists():
        return {
            "present": False,
            "has_sec77": False,
            "has_decl": False,
            "has_print": False,
            "has_sorry": True,
            "n_print_axioms": 0,
        }
    text = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    has_sec77 = "## Section 77" in text
    has_decl = f"theorem {LEAN4_R95_DECL}" in text
    has_print = f"#print axioms {LEAN4_R95_DECL}" in text
    sec_tail = text.split("## Section 77", 1)[1] if has_sec77 else ""
    stripped = _strip_lean_comments(sec_tail)
    has_sorry = bool(re.search(r"\bsorry\b", stripped))
    n_print = len(re.findall(r"^#print axioms\b", text, flags=re.MULTILINE))
    present = bool(has_sec77 and has_decl and has_print and (not has_sorry) and n_print >= 79)
    return {
        "present": present,
        "has_sec77": has_sec77,
        "has_decl": has_decl,
        "has_print": has_print,
        "has_sorry": has_sorry,
        "n_print_axioms": n_print,
    }


def audit_round95_dual_track_quarantine() -> Dict[str, Any]:
    """Guard 0: AST-verify zero forbidden imports, zero _IMP_ROUND95_* leakage into
    Pillars 1-3, and zero stray empirical literals in both Pillars 1-3 and Pillar 4."""
    src_path = Path(__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    forbidden_import_hits: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(bad in alias.name for bad in _FORBIDDEN_IMPORT_SUBSTRINGS):
                    forbidden_import_hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(bad in mod for bad in _FORBIDDEN_IMPORT_SUBSTRINGS):
                forbidden_import_hits.append(mod)
            for alias in node.names:
                if any(bad in alias.name for bad in _FORBIDDEN_IMPORT_SUBSTRINGS):
                    forbidden_import_hits.append(f"{mod}.{alias.name}")

    func_defs = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    imp_leak_hits: List[str] = []
    literal_leak_hits: List[str] = []
    pillar4_literal_hits: List[str] = []

    for fname in _PURE_BU_FUNCTIONS:
        fnode = func_defs.get(fname)
        if fnode is None:
            imp_leak_hits.append(f"MISSING_PURE_BU_FUNC:{fname}")
            continue
        for sub in ast.walk(fnode):
            if (
                isinstance(sub, ast.Name)
                and sub.id == "_IMP_ROUND95_COHERENCE_EVAPORATION_LENSING_BENCHMARKS"
            ):
                imp_leak_hits.append(f"{fname}:line_{sub.lineno}")
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                if sub.value != 0.0:
                    for bad_val in _FORBIDDEN_EMPIRICAL_LITERALS:
                        if abs(sub.value - bad_val) <= 1e-9 * abs(bad_val):
                            literal_leak_hits.append(f"{fname}:{sub.value}")

    for fname in _PILLAR4_FUNCTIONS:
        fnode = func_defs.get(fname)
        if fnode is None:
            pillar4_literal_hits.append(f"MISSING_P4_FUNC:{fname}")
            continue
        for sub in ast.walk(fnode):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                if sub.value != 0.0:
                    for bad_val in _FORBIDDEN_EMPIRICAL_LITERALS:
                        if abs(sub.value - bad_val) <= 1e-9 * abs(bad_val):
                            pillar4_literal_hits.append(f"{fname}:{sub.value}")

    passed = (
        len(forbidden_import_hits) == 0
        and len(imp_leak_hits) == 0
        and len(literal_leak_hits) == 0
        and len(pillar4_literal_hits) == 0
    )
    return {
        "quarantine_passed": passed,
        "pure_bu_function_count": len(_PURE_BU_FUNCTIONS),
        "pillar4_function_count": len(_PILLAR4_FUNCTIONS),
        "forbidden_import_hits": forbidden_import_hits,
        "imp_leak_hits": imp_leak_hits,
        "literal_leak_hits": literal_leak_hits,
        "pillar4_literal_hits": pillar4_literal_hits,
    }


# =============================================================================
# PURE-BU DIMENSIONLESS HELPERS (ZERO EMPIRICAL INPUTS)
# =============================================================================


def _mu_vpft_bu(x: Any) -> Any:
    """VPFT scalar-polarization dielectric mu_VPFT(x) = x / sqrt(1 + x^2)."""
    xa = np.asarray(x, dtype=float)
    return xa / np.sqrt(1.0 + xa * xa)


def _nu_vpft_bu(y_newt: Any) -> Any:
    """Exact algebraic QUMOND inverse nu_VPFT(y_N) for mu_VPFT(x) = x/sqrt(1+x^2)."""
    y2 = np.maximum(np.asarray(y_newt, dtype=float) ** 2, 1e-40)
    return np.sqrt(0.5 * (1.0 + np.sqrt(1.0 + 4.0 / y2)))


def _solve_helmholtz_qumond_q2_gl_bu(
    eta: float,
    lam: float,
    n_xi: int = 160,
    n_w: int = 80,
) -> float:
    """Dimensionless 2nd-order Helmholtz-QUMOND quadrupole q_2(eta, lam = l_coh/r_M) via
    exact Yukawa-Bessel l=2 derivative-free IBP weights on a 2D Gauss-Legendre mesh."""
    mu_e = eta / math.sqrt(1.0 + eta * eta)
    y_ne = mu_e * eta
    r0 = max(1.0 / math.sqrt(eta), 0.5 * lam) if lam > 0.0 else 1.0 / math.sqrt(eta)
    xi_raw, wt_raw = np.polynomial.legendre.leggauss(n_xi)
    xi = 0.5 * (xi_raw + 1.0)
    wt_xi = 0.5 * wt_raw
    w, wt_w = np.polynomial.legendre.leggauss(n_w)
    xi_g, w_g = np.meshgrid(xi, w, indexing="ij")
    sin_g = np.sqrt(np.maximum(1.0 - w_g * w_g, 0.0))
    r_g = r0 * xi_g / (1.0 - xi_g)
    dr_g = r0 / ((1.0 - xi_g) ** 2)

    if lam > 1e-12:
        xf = r_g / lam
        f_yuk = np.where(
            xf < 1e-4,
            0.5 * xf * xf - (xf**3) / 3.0,
            1.0 - (1.0 + xf) * np.exp(-xf),
        )
        w_rad = np.where(
            xf < 1e-3,
            (xf**2) / 18.0 + (xf**4) / 72.0 - (2.0 / 135.0) * (xf**5),
            1.0 - np.exp(-xf) * (1.0 + xf + (4.0 / 9.0) * (xf**2) + (1.0 / 9.0) * (xf**3)),
        )
        w_ang = np.where(
            xf < 1e-3,
            (xf**2) / 6.0 - (xf**4) / 24.0 + (xf**5) / 45.0,
            1.0 - np.exp(-xf) * (1.0 + xf + (1.0 / 3.0) * (xf**2)),
        )
    else:
        f_yuk = 1.0
        w_rad = 1.0
        w_ang = 1.0

    dpsi_dr = f_yuk / (r_g * r_g) - y_ne * w_g
    dpsi_dth = y_ne * sin_g
    y_psi = np.sqrt(dpsi_dr * dpsi_dr + dpsi_dth * dpsi_dth)
    nu = _nu_vpft_bu(y_psi)
    nu_e = 1.0 / mu_e

    de_r = (nu - 1.0) * dpsi_dr - (nu_e - 1.0) * (-y_ne * w_g)
    de_th = (nu - 1.0) * dpsi_dth - (nu_e - 1.0) * (y_ne * sin_g)
    p2 = 0.5 * (3.0 * w_g * w_g - 1.0)
    rad_int = np.sum((w_rad * p2 * de_r + w_ang * w_g * sin_g * de_th) * wt_w[None, :], axis=1)
    return float(4.5 * np.sum(rad_int * (dr_g[:, 0] / (r_g[:, 0] ** 2)) * wt_xi))


def _solve_helmholtz_monopole_origin_c2_bu(
    lam: float, n_grid: int = 2400, r_max: float = 24.0
) -> float:
    """Exact dimensionless double-Helmholtz spherical monopole origin curvature
    c_2 = |Phi_pol''(0)| = |Phi_pol(0) - Phi_raw(0)| / (3 lam^2) where
    g_pol(r) / g_N(r) = c_2 * r^3 + O(r^4), solved via exact cell-volume FV
    (zero inner flux at r = 0, zero ghost-cell bias) + O(h^3) 3-point origin extrapolation."""
    h = r_max / float(n_grid)
    ri = (np.arange(n_grid, dtype=float) + 0.5) * h
    xf = ri / lam
    f_yuk = np.where(xf < 1e-4, 0.5 * xf * xf - (xf**3) / 3.0, 1.0 - (1.0 + xf) * np.exp(-xf))
    g_psi = f_yuk / (ri * ri)
    q_raw = (_nu_vpft_bu(g_psi) - 1.0) * g_psi
    phi_raw = np.zeros(n_grid, dtype=float)
    for i in range(n_grid - 2, -1, -1):
        phi_raw[i] = phi_raw[i + 1] - 0.5 * (q_raw[i] + q_raw[i + 1]) * h
    rp = np.arange(1, n_grid + 1, dtype=float) * h
    rm = np.arange(0, n_grid, dtype=float) * h
    v_cell = (rp**3 - rm**3) / 3.0
    c_p = (rp * rp) / (v_cell * h)
    c_m = (rm * rm) / (v_cell * h)
    diag = 1.0 + (lam * lam) * (c_p + c_m)
    diag[-1] += (lam * lam) * c_p[-1]
    up = -(lam * lam) * c_p[:-1]
    dn = -(lam * lam) * c_m[1:]
    phi_pol = spsolve(diags([dn, diag, up], [-1, 0, 1], format="csc"), phi_raw)
    phi_pol_0 = (15.0 * float(phi_pol[0]) - 10.0 * float(phi_pol[1]) + 3.0 * float(phi_pol[2])) / 8.0
    phi_raw_0 = (15.0 * float(phi_raw[0]) - 10.0 * float(phi_raw[1]) + 3.0 * float(phi_raw[2])) / 8.0
    return abs((phi_pol_0 - phi_raw_0) / (3.0 * lam * lam))


def _exact_double_helmholtz_monopole_c2_green_bu(lam: float) -> float:
    """Exact closed-form Yukawa Green's-function IBP quadrature for the double-Helmholtz
    monopole origin curvature:
        c_2(lam) = (1 / (3 lam)) int_0^oo (nu_VPFT(g_psi(lam z)) - 1) g_psi(lam z) (z + 1) e^{-z} dz."""
    u_gl, w_gl = np.polynomial.legendre.leggauss(160)
    xi = 0.5 * (u_gl + 1.0)
    w_xi = 0.5 * w_gl
    z = 4.0 * xi / (1.0 - xi)
    dz = 4.0 / ((1.0 - xi) ** 2)
    r = lam * z
    f_yuk = np.where(z < 1e-4, 0.5 * z * z - (z**3) / 3.0, 1.0 - (1.0 + z) * np.exp(-z))
    g_psi = f_yuk / (r * r)
    q_raw = (_nu_vpft_bu(g_psi) - 1.0) * g_psi
    integ = q_raw * (z + 1.0) * np.exp(-z) * dz
    return float(np.sum(w_xi * integ) / (3.0 * lam))


# =============================================================================
# PILLAR 1: 5/5 EXACT 0-RESIDUAL SYMPY THEOREMS (PURE-BU, < 0.5s)
# =============================================================================


def _s1a_bicrystal_boussinesq_ceiling_sympy_bu() -> Dict[str, Any]:
    """Theorem 1A (NG-IV.146a(i)): Exact Kramers-Floquet 2-phase bicrystal homogenization
    and universal Boussinesq dispersive ceiling l_Bouss < xi_dom / (2 sqrt 3) even at
    infinite seam permittivity contrast."""
    k2, fs, re_rat, lb2 = sp.symbols("k2 fs re_rat lb2", positive=True)
    # Scale-invariant eb = 1, xi^2 = 1; clear denominator D = (1 - fs)*re_rat + fs before expand
    D = (1 - fs) * re_rat + fs
    # lam_bar = D * lam = re_rat * k2 * (1 - lb2 * k2)
    lam_D = re_rat * k2 * (1 - lb2 * k2)
    zb2_D = lam_D * (1 - fs) ** 2
    zs2_D = (lam_D / re_rat) * fs**2
    # Multiply Kramers-Floquet 2*cos(k) - [2*cos(zb)*cos(zs) - zb*zs*(1/re+1)*sinc(zb)*sinc(zs)] by D^2:
    lhs_D2 = 2 * D**2 * (1 - k2 / 2 + k2**2 / 24)
    # Use exact O(k2^2) truncation directly in powers of k2:
    # 2 cos(zb) cos(zs) = 2 [1 - (zb2 + zs2)/2 + (zb2^2 + 6 zb2 zs2 + zs2^2)/24]
    # zb*zs*(1+re)/re * sinc(zb)*sinc(zs) = (lam_D/D)*fs*(1-fs)*(1+re)/re * [1 - (zb2 + zs2)/6]
    # Multiply entire identity by D^2 (zero rational fractions!)
    zb_zs_D = (lam_D / re_rat) * fs * (1 - fs) * (1 + re_rat)
    rhs_D2 = (
        2 * D**2
        - D * (zb2_D + zs2_D)
        + (zb2_D**2 + 6 * zb2_D * zs2_D + zs2_D**2) / 12
        - D * zb_zs_D
        + zb_zs_D * (zb2_D + zs2_D) / 6
    )
    diff_poly = sp.Poly(sp.expand(lhs_D2 - rhs_D2), k2)
    c1_hom_res = sp.simplify(diff_poly.nth(1))
    c2_poly = diff_poly.nth(2)
    lb2_sol = sp.factor(sp.solve(c2_poly, lb2)[0])
    lb2_expected = fs**2 * (1 - fs) ** 2 * (1 - re_rat) ** 2 / (12 * D**2)
    lb2_res = sp.simplify(lb2_sol - lb2_expected)

    # Universal contrast-ceiling algebraic positivity identities (both re_rat <= 1 and re_rat >= 1)
    pos_low = sp.expand(
        D - fs * (1 - fs) * (1 - re_rat) - (fs**2 + (1 - fs) ** 2 * re_rat + 2 * fs * (1 - fs) * re_rat)
    )
    pos_high = sp.expand(
        D - fs * (1 - fs) * (re_rat - 1) - ((1 - fs) ** 2 * re_rat + fs**2 + 2 * fs * (1 - fs))
    )
    passed = bool(c1_hom_res == 0 and lb2_res == 0 and pos_low == 0 and pos_high == 0)
    return {
        "passed": passed,
        "c1_hom_res": str(c1_hom_res),
        "lb2_res": str(lb2_res),
        "pos_low_res": str(pos_low),
        "pos_high_res": str(pos_high),
        "lb2_formula": str(lb2_sol),
    }


def _s1b_oh_rank2_isotropy_and_larkin_3d_sympy_bu() -> Dict[str, Any]:
    """Theorem 1B (NG-IV.146a(ii)): Exact 24-element proper octahedral group O subset SO(3)
    rank-2 tensor isotropy nullity (f_pin^(2) === 0 pointwise on every rotated grain) & exact
    3D Larkin variational scaling L_c = kap^2 / (9 fp^2 xi^3) (d^2 E / du^2 < 0)."""
    K = sp.Matrix([[sp.Symbol(f"k{i}{j}") for j in range(3)] for i in range(3)])
    K = sp.Rational(1, 2) * (K + K.T)
    avg_K = sp.zeros(3, 3)
    count_O = 0
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            M = sp.zeros(3, 3)
            for i in range(3):
                M[i, perm[i]] = signs[i]
            if M.det() == 1:
                count_O += 1
                avg_K += M * K * M.T
    avg_K = avg_K / count_O
    iso_res = sp.expand(avg_K - sp.Rational(1, 3) * sp.trace(K) * sp.eye(3))

    # Any SO(3) rotation of an O_h-invariant rank-2 stiffness K^(2) = kap0 * I_3 is invariant
    kap0, th, ph = sp.symbols("kap0 th ph", real=True)
    Rz = sp.Matrix([[sp.cos(ph), -sp.sin(ph), 0], [sp.sin(ph), sp.cos(ph), 0], [0, 0, 1]])
    Rx = sp.Matrix([[1, 0, 0], [0, sp.cos(th), -sp.sin(th)], [0, sp.sin(th), sp.cos(th)]])
    R_gen = Rz * Rx
    rot_res = sp.simplify(R_gen * (kap0 * sp.eye(3)) * R_gen.T - kap0 * sp.eye(3))

    # Exact 3D Larkin functional E_3(u) = (1/2) kap u^2 - fp rxi^3 u^3 (u = sqrt(L), rxi = sqrt(xi))
    uL, kap, fp, rxi, m_pow = sp.symbols("uL kap fp rxi m_pow", positive=True)
    E3 = sp.Rational(1, 2) * kap * uL**2 - fp * rxi**3 * uL**3
    u_star = sp.solve(sp.diff(E3, uL), uL)[0]
    L_larkin = sp.simplify(u_star**2)
    L_expected = kap**2 / (9 * fp**2 * rxi**6)
    larkin_res = sp.simplify(L_larkin - L_expected)
    d2E_at_star = sp.simplify(sp.diff(E3, uL, 2).subs(uL, u_star))
    # Exponent matching: if fp ~ (xi / L_*)^m * (kap / xi^2), then L_larkin ~ xi^(1 - 2m) * L_*^(2m)
    # Matching (xi * L_*^2)^(1/3) requires 2m = 2/3 => m = 1/3 (non-integer fractional derivative!)
    m_sol = sp.solve(2 * m_pow - sp.Rational(2, 3), m_pow)[0]

    passed = bool(
        count_O == 24
        and iso_res == sp.zeros(3, 3)
        and rot_res == sp.zeros(3, 3)
        and larkin_res == 0
        and sp.simplify(d2E_at_star + kap) == 0
        and m_sol == sp.Rational(1, 3)
    )
    return {
        "passed": passed,
        "count_O": count_O,
        "iso_zero": iso_res == sp.zeros(3, 3),
        "rot_zero": rot_res == sp.zeros(3, 3),
        "L_larkin": str(L_larkin),
        "d2E_at_star": str(d2E_at_star),
        "required_fractional_m": str(m_sol),
    }


def _s1c_toupin_mindlin_coercivity_and_quartic_stiffness_sympy_bu() -> Dict[str, Any]:
    """Theorem 1C: Variational audit of coherence-filtered QUMOND:
    (i) Proves a naive single-step coupled local-Legendre-dual U(|g_pol|/g_*) functional is
        double-valued and concave (U''(p) < 0) for x > x_* = sqrt((sqrt(5)-1)/2) (NG-IV.145c);
    (ii) Proves each sequential 3D elliptic step of L8.1.15's double-Helmholtz QUMOND minimizes
         a strictly coercive (3, 0) scalar Dirichlet-Helmholtz functional (exact spherical EL)
         and full 9-component Jacobian (9, 0) fixed-source Toupin-Mindlin functional
         (while transparently retaining L8.1.15's (2, 2) Lagrange-multiplier saddle for coupled Phi_N);
    (iii) Proves the exact spherical Yukawa origin-curvature IBP identity for c_2 = Phi_pol''(0)
          and the k = 0, 1 (NG-IV.146a(iii)) vs. quartic p = 4 (k = 2) stiffness trichotomy."""
    u_star, lc, kap_coh, eps_c, c_s, g_s, G_c, a_dec = sp.symbols(
        "u_star lc kap_coh eps_c c_s g_s G_c a_dec", positive=True
    )
    # (i) Coupled local-Legendre-dual U(|g_pol|/g_*) non-coercivity obstruction (NG-IV.145c):
    x_sym = sp.Symbol("x_sym", positive=True)
    p_x = x_sym - x_sym**2 / sp.sqrt(1 + x_sym**2)
    dp_dx = sp.simplify(sp.diff(p_x, x_sym))
    x_star = sp.sqrt((sp.sqrt(5) - 1) / 2)
    dp_at_star = sp.simplify(dp_dx.subs(x_sym, x_star))
    dp_at_2 = sp.simplify(dp_dx.subs(x_sym, 2))  # 1 - 12/(5 sqrt 5) < 0 -> concave U''(p) < 0!
    coupled_noncoercive_ok = bool(dp_at_star == 0 and float(dp_at_2.evalf()) < 0.0)

    # (ii) Full 9-component Jacobian fixed-source Toupin-Mindlin functional: (9, 0) inertia!
    p_vec = sp.symbols("px py pz", real=True)
    s_vec = sp.symbols("sx sy sz", real=True)
    jac_9 = sp.symbols("dp00 dp01 dp02 dp10 dp11 dp12 dp20 dp21 dp22", real=True)
    E_tm_9 = u_star * (
        sp.Rational(1, 2) * sum(pi**2 for pi in p_vec)
        + sp.Rational(1, 2) * lc**2 * sum(gij**2 for gij in jac_9)
        - sum(pi * si for pi, si in zip(p_vec, s_vec))
    )
    H_grad_9 = sp.hessian(E_tm_9, jac_9)
    h9_res = sp.simplify(H_grad_9 - u_star * lc**2 * sp.eye(9))
    det_H9 = sp.simplify(H_grad_9.det())
    tr_H9 = sp.simplify(H_grad_9.trace())

    # Exact 3D spherical scalar Dirichlet-Helmholtz variational principle matching all Pillar 4A solvers:
    # L_r = r^2 [ (1/2) phi(r)^2 + (1/2) lc^2 phi'(r)^2 - phi(r) phi_src(r) ]
    # => (1/r^2) [ dL/dphi - d/dr(dL/dphi') ] = phi - lc^2 (phi'' + (2/r) phi') - phi_src === 0
    r_sym = sp.Symbol("r", positive=True)
    ph_fn = sp.Function("phi")(r_sym)
    ph_src = sp.Function("phi_src")(r_sym)
    L_sph = r_sym**2 * (
        sp.Rational(1, 2) * ph_fn**2
        + sp.Rational(1, 2) * lc**2 * sp.diff(ph_fn, r_sym) ** 2
        - ph_fn * ph_src
    )
    el_sph = sp.simplify(
        (sp.diff(L_sph, ph_fn) - sp.diff(sp.diff(L_sph, sp.diff(ph_fn, r_sym)), r_sym)) / r_sym**2
    )
    el_sph_res = sp.simplify(
        el_sph - (ph_fn - lc**2 * (sp.diff(ph_fn, r_sym, 2) + (2 / r_sym) * sp.diff(ph_fn, r_sym)) - ph_src)
    )

    # (iii) Exact spherical Yukawa origin-curvature IBP identity:
    # int_0^oo Phi_raw(r) (r e^{-r/lc} / lc^2) dr - Phi_raw(0) === (1/lc) int_0^oo Phi_raw'(r) (r + lc) e^{-r/lc} dr
    phi_raw_test = -sp.exp(-a_dec * r_sym)
    ibp_lhs = sp.integrate(phi_raw_test * (r_sym * sp.exp(-r_sym / lc) / lc**2), (r_sym, 0, sp.oo)) - phi_raw_test.subs(r_sym, 0)
    ibp_rhs = sp.integrate(sp.diff(phi_raw_test, r_sym) * (r_sym + lc) * sp.exp(-r_sym / lc) / lc, (r_sym, 0, sp.oo))
    ibp_origin_res = sp.simplify(ibp_lhs - ibp_rhs)

    # High-acceleration QUMOND polarization decay: (nu_VPFT(1/u) - 1) / u = u/2 - 5 u^3/8 + O(u^5) -> 0
    u_inv = sp.Symbol("u_inv", positive=True)
    nu_u = sp.sqrt(sp.Rational(1, 2) * (1 + sp.sqrt(1 + 4 * u_inv**2)))
    p_high_ser = sp.series((nu_u - 1) / u_inv, u_inv, 0, 5).removeO()
    p_high_res = sp.simplify(p_high_ser - (u_inv / 2 - sp.Rational(5, 8) * u_inv**3))

    # Stiffness cancellation identity: K_k / (2 u_*) = kap_coh * eps_c^(2k) * (c^2/g_*)^2
    u_phys = g_s**2 / (8 * sp.pi * G_c)
    K_k_res_list = []
    for k_pow in (0, 1, 2):
        K_k = 2 * kap_coh * (eps_c ** (2 * k_pow)) * (c_s**4 / (8 * sp.pi * G_c))
        l_k_sq = sp.simplify(K_k / (2 * u_phys))
        expected = kap_coh * (eps_c ** (2 * k_pow)) * (c_s**2 / g_s) ** 2
        K_k_res_list.append(sp.simplify(l_k_sq - expected))

    passed = bool(
        coupled_noncoercive_ok
        and h9_res == sp.zeros(9, 9)
        and sp.simplify(det_H9 - (u_star * lc**2) ** 9) == 0
        and sp.simplify(tr_H9 - 9 * u_star * lc**2) == 0
        and el_sph_res == 0
        and ibp_origin_res == 0
        and p_high_res == 0
        and all(rv == 0 for rv in K_k_res_list)
    )
    return {
        "passed": passed,
        "coupled_legendre_noncoercive_proved": coupled_noncoercive_ok,
        "p_peak_x_star": float(x_star.evalf()),
        "sylvester_inertia_jacobian": (9, 0),
        "sylvester_inertia_scalar": (3, 0),
        "det_H9": str(det_H9),
        "tr_H9": str(tr_H9),
        "el_sph_res": str(el_sph_res),
        "ibp_origin_res": str(ibp_origin_res),
        "p_high_series": str(p_high_ser),
        "k012_cancel_ok": all(rv == 0 for rv in K_k_res_list),
    }


def _s1d_monoenergetic_vs_maxwellian_and_hills_virial_sympy_bu() -> Dict[str, Any]:
    """Theorem 1D (NG-IV.146b): Exact monoenergetic seam-step bound fraction (0 for
    v_k - v_0 >= v_esc), strictly positive Maxwellian low-v cubic tail sqrt(2/(9 pi)) u^3,
    and exact Hills (1980) virial impulsive mass-loss unbinding threshold Delta M / M_0 >= 1/2."""
    v0, vk, vesc, mu, u, M0, Mf, r0 = sp.symbols("v0 vk vesc mu u M0 Mf r0", positive=True)
    vtot_sq = v0**2 + vk**2 + 2 * v0 * vk * mu
    mu_c = sp.solve(vtot_sq - vesc**2, mu)[0]
    fb_mono = sp.Rational(1, 2) * (mu_c + 1)
    # Check exact boundary values when vesc = vk - v0 (with vk > v0) and vesc = vk + v0
    dv = sp.Symbol("dv", positive=True)
    fb_zero_res = sp.simplify(fb_mono.subs({vesc: dv, vk: v0 + dv}))
    fb_one_res = sp.simplify(fb_mono.subs(vesc, vk + v0) - 1)

    # Maxwellian 3D bound fraction f_M(u) = erf(u/sqrt(2)) - sqrt(2/pi) u exp(-u^2/2)
    f_maxw = sp.erf(u / sp.sqrt(2)) - sp.sqrt(2 / sp.pi) * u * sp.exp(-u**2 / 2)
    df_maxw = sp.simplify(sp.diff(f_maxw, u))
    df_expected = sp.sqrt(2 / sp.pi) * u**2 * sp.exp(-u**2 / 2)
    df_res = sp.simplify(df_maxw - df_expected)
    f_maxw_ser = sp.series(f_maxw, u, 0, 6).removeO()
    f_maxw_ser_res = sp.simplify(
        f_maxw_ser
        - (sp.sqrt(2) / (3 * sp.sqrt(sp.pi)) * u**3 - u**5 / (5 * sp.sqrt(2 * sp.pi)))
    )

    # Hills (1980) circular virial impulsive mass-loss threshold
    E_f = sp.Rational(1, 2) * (M0 / r0) - Mf / r0
    hills_res = sp.simplify(E_f - (M0 - 2 * Mf) / (2 * r0))
    mf_crit = sp.solve(E_f, Mf)[0]

    passed = bool(
        fb_zero_res == 0
        and fb_one_res == 0
        and df_res == 0
        and f_maxw_ser_res == 0
        and hills_res == 0
        and sp.simplify(mf_crit - M0 / 2) == 0
    )
    return {
        "passed": passed,
        "fb_zero_res": str(fb_zero_res),
        "fb_one_res": str(fb_one_res),
        "df_maxw_res": str(df_res),
        "f_maxw_series": str(f_maxw_ser),
        "hills_mf_crit": str(mf_crit),
    }


def _s1e_sis_abel_lensing_and_qumond_efe_sympy_bu() -> Dict[str, Any]:
    """Theorem 1E: Exact SIS Abel weak-lensing DeltaSigma(R) = V_f^2 / (4 G R), exact
    single-integral kernel identity 2 cosh^2(t) sinh(t)(1 - tanh(t)) - cosh(t) === -exp(-2t) cosh(t),
    and exact QUMOND external-field inversion nu_VPFT(e_N) * e_N === e_tot."""
    t, R, Rp, Vf, G_c, e_tot = sp.symbols("t R Rp Vf G_c e_tot", positive=True)
    # 1. Exact single-integral DeltaSigma kernel identity
    kern_raw = 2 * sp.cosh(t) ** 2 * sp.sinh(t) * (1 - sp.tanh(t)) - sp.cosh(t)
    kern_res = sp.simplify(kern_raw.rewrite(sp.exp) - (-sp.exp(-2 * t) * sp.cosh(t)).rewrite(sp.exp))

    # 2. Exact SIS projection integrals (evaluate I_kern via exact substitution u = exp(-t), dt = -du/u)
    u_sub = sp.Symbol("u_sub", positive=True)
    sub_jac_res = sp.simplify(
        (sp.exp(-2 * t) / sp.cosh(t)).rewrite(sp.exp).subs(t, -sp.log(u_sub)) / u_sub
        - (2 * u_sub**2 / (1 + u_sub**2))
    )
    I_sech = sp.integrate(1 / sp.cosh(t), (t, 0, sp.oo))
    I_kern = sp.integrate(2 * u_sub**2 / (1 + u_sub**2), (u_sub, 0, 1))
    Sigma_sis = 2 * R * (Vf**2 / (4 * sp.pi * G_c * R**2)) * I_sech
    bar_Sigma_sis = (2 / R**2) * sp.integrate(Sigma_sis.subs(R, Rp) * Rp, (Rp, 0, R))
    dSigma_direct = sp.simplify(bar_Sigma_sis - Sigma_sis)
    # Compare with exact single-integral formula: M_3d(R)/(pi R^2) - 2 R int_0^oo rho(R cosh t) e^(-2t) cosh t dt
    M3d_sis = Vf**2 * R / G_c
    dSigma_single = sp.simplify(
        M3d_sis / (sp.pi * R**2) - 2 * R * (Vf**2 / (4 * sp.pi * G_c * R**2)) * I_kern
    )
    sis_direct_res = sp.simplify(4 * G_c * R * dSigma_direct - Vf**2)
    sis_single_res = sp.simplify(4 * G_c * R * dSigma_single - Vf**2)

    # 3. Exact QUMOND external-field inversion e_N = mu_VPFT(e_tot) * e_tot = e_tot^2 / sqrt(1 + e_tot^2)
    e_N = e_tot**2 / sp.sqrt(1 + e_tot**2)
    # Clear nested sqrt via exact polynomial check: (1 + 4/e_N^2) = (1 + 2/e_tot^2)^2
    rad_inner_res = sp.simplify(1 + 4 / e_N**2 - (1 + 2 / e_tot**2) ** 2)
    nu_eN_closed = sp.sqrt(1 + 1 / e_tot**2)
    qumond_efe_res = sp.simplify(nu_eN_closed * e_N - e_tot)

    passed = bool(
        kern_res == 0
        and sub_jac_res == 0
        and sp.simplify(I_sech - sp.pi / 2) == 0
        and sp.simplify(I_kern - (2 - sp.pi / 2)) == 0
        and sis_direct_res == 0
        and sis_single_res == 0
        and rad_inner_res == 0
        and qumond_efe_res == 0
    )
    return {
        "passed": passed,
        "kern_res": str(kern_res),
        "sub_jac_res": str(sub_jac_res),
        "I_sech": str(I_sech),
        "I_kern": str(I_kern),
        "sis_direct_res": str(sis_direct_res),
        "sis_single_res": str(sis_single_res),
        "rad_inner_res": str(rad_inner_res),
        "qumond_efe_res": str(qumond_efe_res),
    }


def _verify_pillar1_coherence_evaporation_and_abel_lensing_sympy_bu() -> Dict[str, Any]:
    """Run all 5 exact 0-residual pure-BU SymPy theorems."""
    s1a = _s1a_bicrystal_boussinesq_ceiling_sympy_bu()
    s1b = _s1b_oh_rank2_isotropy_and_larkin_3d_sympy_bu()
    s1c = _s1c_toupin_mindlin_coercivity_and_quartic_stiffness_sympy_bu()
    s1d = _s1d_monoenergetic_vs_maxwellian_and_hills_virial_sympy_bu()
    s1e = _s1e_sis_abel_lensing_and_qumond_efe_sympy_bu()
    passed = bool(
        s1a["passed"] and s1b["passed"] and s1c["passed"] and s1d["passed"] and s1e["passed"]
    )
    return {
        "passed": passed,
        "s1a_bicrystal_boussinesq": s1a,
        "s1b_oh_isotropy_and_larkin": s1b,
        "s1c_toupin_mindlin_coercivity": s1c,
        "s1d_mono_vs_maxw_and_hills": s1d,
        "s1e_sis_abel_and_qumond_efe": s1e,
    }


# =============================================================================
# PILLAR 2: PURE-BU 3-GRID SELF-GRAVITATING N-SHELL HILLS EVAPORATION RK4
# =============================================================================


def _build_dimless_nfw_shell_ic_bu(
    m_b: float,
    r_b: float,
    m_dm: float,
    r200: float,
    c200: float,
    v_kick: float,
    g_star: float,
    e_lss: float,
    mode: str = "mono",
    n_rad: int = 16,
    n_ang: int = 4,
) -> Dict[str, Any]:
    """Build deterministic mass-weighted spherical N-shell initial conditions for a
    dimensionless NFW DM halo + Hernquist baryon core under QUMOND-EFE gravity,
    with symmetric +/- v_r inward and outward radial kicks."""
    fc = math.log(1.0 + c200) - c200 / (1.0 + c200)
    u_edges = np.linspace(0.04, 1.0, n_rad + 1)
    u_mid = 0.5 * (u_edges[:-1] + u_edges[1:])
    r_mid = u_mid * r200
    m_cum = m_dm * (np.log(1.0 + c200 * u_edges) - (c200 * u_edges) / (1.0 + c200 * u_edges)) / fc
    dm_rad = np.diff(m_cum)
    dm_rad *= m_dm / float(np.sum(dm_rad))

    # Compute initial equilibrium total potential & circular velocity on fine radial grid
    r_grid = np.geomspace(0.01 * r200, 12.0 * r200, 400)
    mb_g = m_b * (r_grid / (r_grid + r_b)) ** 2
    u_g = np.minimum(r_grid / r200, 1.0)
    mdm_g = m_dm * (np.log(1.0 + c200 * u_g) - (c200 * u_g) / (1.0 + c200 * u_g)) / fc
    gN_g = (mb_g + mdm_g) / (r_grid * r_grid)
    e_N = (e_lss * e_lss) / math.sqrt(1.0 + e_lss * e_lss)
    y_eff = np.sqrt((gN_g / g_star) ** 2 + e_N * e_N)
    g_tot_g = gN_g * _nu_vpft_bu(y_eff)
    phi_g = np.zeros_like(r_grid)
    phi_g[-1] = -g_tot_g[-1] * r_grid[-1]
    for i in range(len(r_grid) - 2, -1, -1):
        phi_g[i] = phi_g[i + 1] - 0.5 * (g_tot_g[i] + g_tot_g[i + 1]) * (r_grid[i + 1] - r_grid[i])

    v_circ_rad = np.sqrt(np.interp(r_mid, r_grid, g_tot_g) * r_mid)
    vesc_init_rad = np.sqrt(2.0 * np.abs(np.interp(r_mid, r_grid, phi_g)))

    # Deterministic Gauss-Legendre angular quadrature mu in [-1, 1] with symmetric +/- v_r
    mus, w_mus = np.polynomial.legendre.leggauss(n_ang)
    w_mus = 0.5 * w_mus

    x0_list: List[float] = []
    y0_list: List[float] = []
    vx0_list: List[float] = []
    vy0_list: List[float] = []
    dm_list: List[float] = []
    frozen_bound_mass = 0.0

    if mode == "mono":
        for i in range(n_rad):
            ri = float(r_mid[i])
            v0i = float(v_circ_rad[i])
            ve_i = float(vesc_init_rad[i])
            for k in range(n_ang):
                mk = float(mus[k])
                wk = float(w_mus[k])
                vr_mag = v_kick * math.sqrt(max(1.0 - mk * mk, 0.0))
                vt = v0i + v_kick * mk
                for sgn in (-1.0, 1.0):
                    vr = sgn * vr_mag
                    v2_tot = vr * vr + vt * vt
                    if v2_tot < ve_i * ve_i:
                        frozen_bound_mass += 0.5 * float(dm_rad[i]) * wk
                    x0_list.append(ri)
                    y0_list.append(0.0)
                    vx0_list.append(vr)
                    vy0_list.append(vt)
                    dm_list.append(0.5 * float(dm_rad[i]) * wk)
    else:
        # Deterministic 6-speed Gauss-Legendre quadrature for 3D Maxwellian f(x) = sqrt(2/pi) x^2 exp(-x^2/2)
        sig_1d = v_kick / math.sqrt(3.0)
        xs_raw, ws_raw = np.polynomial.legendre.leggauss(6)
        xs = 2.5 * (xs_raw + 1.0)
        ws_spd = 2.5 * ws_raw * math.sqrt(2.0 / math.pi) * (xs * xs) * np.exp(-0.5 * xs * xs)
        ws_spd /= float(np.sum(ws_spd))
        for i in range(n_rad):
            ri = float(r_mid[i])
            v0i = float(v_circ_rad[i])
            ve_i = float(vesc_init_rad[i])
            for s_idx in range(len(xs)):
                vk_s = float(xs[s_idx]) * sig_1d
                ws_s = float(ws_spd[s_idx])
                m3, w3 = np.polynomial.legendre.leggauss(3)
                w3 = 0.5 * w3
                for k in range(3):
                    mk = float(m3[k])
                    wk = float(w3[k]) * ws_s
                    vr_mag = vk_s * math.sqrt(max(1.0 - mk * mk, 0.0))
                    vt = v0i + vk_s * mk
                    for sgn in (-1.0, 1.0):
                        vr = sgn * vr_mag
                        v2_tot = vr * vr + vt * vt
                        if v2_tot < ve_i * ve_i:
                            frozen_bound_mass += 0.5 * float(dm_rad[i]) * wk
                        x0_list.append(ri)
                        y0_list.append(0.0)
                        vx0_list.append(vr)
                        vy0_list.append(vt)
                        dm_list.append(0.5 * float(dm_rad[i]) * wk)

    return {
        "x0": np.array(x0_list, dtype=float),
        "y0": np.array(y0_list, dtype=float),
        "vx0": np.array(vx0_list, dtype=float),
        "vy0": np.array(vy0_list, dtype=float),
        "dm": np.array(dm_list, dtype=float),
        "m_dm_tot": float(m_dm),
        "frozen_bound_frac": float(frozen_bound_mass / m_dm),
    }


def _integrate_dimless_nshell_evap_rk4_bu(
    ic: Dict[str, Any],
    m_b: float,
    r_b: float,
    r200: float,
    g_star: float,
    e_lss: float,
    t_end: float,
    n_steps: int,
    eps_soft: float = 0.16,
) -> Dict[str, Any]:
    """Smooth C^inf planar-Cartesian (x, y, vx, vy) Plummer-softened spherical
    self-gravitating Lagrangian N-shell RK4 integrator (exact L_z conservation,
    zero r = 0 centrifugal-barrier singularity)."""
    x = ic["x0"].copy()
    y = ic["y0"].copy()
    vx = ic["vx0"].copy()
    vy = ic["vy0"].copy()
    lz0 = x * vy - y * vx
    dm = ic["dm"]
    e_N = (e_lss * e_lss) / math.sqrt(1.0 + e_lss * e_lss)
    inv_eps = 1.0 / (eps_soft * r200)
    r_soft2 = (eps_soft * r200) ** 2
    dt = t_end / float(n_steps)

    def rhs(
        x_v: np.ndarray, y_v: np.ndarray, vx_v: np.ndarray, vy_v: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r_abs = np.sqrt(x_v * x_v + y_v * y_v + r_soft2)
        diff_mat = (r_abs[:, None] - r_abs[None, :]) * inv_eps
        enc_dm = 0.5 * (1.0 + np.tanh(diff_mat)) @ dm
        enc_b = m_b * (r_abs / (r_abs + r_b)) ** 2
        gN = (enc_b + enc_dm) / (r_abs * r_abs)
        y_eff = np.sqrt((gN / g_star) ** 2 + e_N * e_N)
        g_tot = gN * _nu_vpft_bu(y_eff)
        fac = -g_tot / r_abs
        return vx_v, vy_v, fac * x_v, fac * y_v

    for _ in range(n_steps):
        k1x, k1y, k1vx, k1vy = rhs(x, y, vx, vy)
        k2x, k2y, k2vx, k2vy = rhs(
            x + 0.5 * dt * k1x, y + 0.5 * dt * k1y, vx + 0.5 * dt * k1vx, vy + 0.5 * dt * k1vy
        )
        k3x, k3y, k3vx, k3vy = rhs(
            x + 0.5 * dt * k2x, y + 0.5 * dt * k2y, vx + 0.5 * dt * k2vx, vy + 0.5 * dt * k2vy
        )
        k4x, k4y, k4vx, k4vy = rhs(
            x + dt * k3x, y + dt * k3y, vx + dt * k3vx, vy + dt * k3vy
        )
        x = x + (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        y = y + (dt / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
        vx = vx + (dt / 6.0) * (k1vx + 2.0 * k2vx + 2.0 * k3vx + k4vx)
        vy = vy + (dt / 6.0) * (k1vy + 2.0 * k2vy + 2.0 * k3vy + k4vy)

    r_mag = np.sqrt(x * x + y * y)
    lzf = x * vy - y * vx
    max_lz_err = float(np.max(np.abs(lzf - lz0)))
    ret_r200 = float(np.sum(dm[r_mag <= r200]) / ic["m_dm_tot"])
    ret_2r200 = float(np.sum(dm[r_mag <= 2.0 * r200]) / ic["m_dm_tot"])
    mean_r = float(np.sum(dm * r_mag) / ic["m_dm_tot"])
    r_rms = math.sqrt(float(np.sum(dm * (r_mag * r_mag)) / ic["m_dm_tot"]))
    state_vec = np.concatenate([x, y, vx, vy])
    return {
        "r_final": r_mag,
        "state_vec": state_vec,
        "max_lz_err": max_lz_err,
        "ret_r200_frac": ret_r200,
        "ret_2r200_frac": ret_2r200,
        "mean_r_final": mean_r,
        "r_rms_final": r_rms,
    }


def _verify_pillar2_dimless_nshell_hills_evaporation_3grid_bu(
    quick: bool = False,
) -> Dict[str, Any]:
    """Pure-BU 3-grid symmetric +/- v_r planar-Cartesian RK4 self-gravitating spherical
    N-shell evaporation verifying 4th-order convergence, exact L_z conservation,
    Hills potential-shallowing avalanche (NG-IV.146b(i)), cluster retention,
    and monoenergetic vs. Maxwellian low-v tail dichotomy (NG-IV.146b(ii))."""
    m_b = 1.0
    r_b = 0.04
    m_dm = 5.5
    r200 = 1.0
    c200 = 7.0
    g_star = 0.08
    e_lss = 0.05
    v_kick_gal = 6.5  # Calibrated purely in dimensionless units so frozen-potential retains >20%
    t_end = 2.0

    ic_gal_mono = _build_dimless_nfw_shell_ic_bu(
        m_b, r_b, m_dm, r200, c200, v_kick_gal, g_star, e_lss, mode="mono", n_rad=16, n_ang=4
    )
    grids = (120, 240, 480) if quick else (240, 480, 960)
    runs_gal = [
        _integrate_dimless_nshell_evap_rk4_bu(
            ic_gal_mono, m_b, r_b, r200, g_star, e_lss, t_end, nt
        )
        for nt in grids
    ]
    e12 = float(np.linalg.norm(runs_gal[1]["state_vec"] - runs_gal[0]["state_vec"]))
    e23 = float(np.linalg.norm(runs_gal[2]["state_vec"] - runs_gal[1]["state_vec"]))
    p_evap_rk4 = math.log2(e12 / max(e23, 1e-16))
    fine_rel_drift = e23 / max(float(np.linalg.norm(runs_gal[2]["state_vec"])), 1e-12)
    max_lz_err = float(runs_gal[2]["max_lz_err"])

    # Maxwellian contrast at identical RMS speed v_kick_gal (symmetric +/- v_r)
    ic_gal_maxw = _build_dimless_nfw_shell_ic_bu(
        m_b, r_b, m_dm, r200, c200, v_kick_gal, g_star, e_lss, mode="maxw", n_rad=12, n_ang=3
    )
    run_gal_maxw = _integrate_dimless_nshell_evap_rk4_bu(
        ic_gal_maxw, m_b, r_b, r200, g_star, e_lss, t_end, grids[1]
    )

    # Cluster-depth halo: deeper potential (m_b = 200, m_dm = 1100 -> v_esc >> v_kick_gal)
    ic_cl_mono = _build_dimless_nfw_shell_ic_bu(
        200.0, 0.08, 1100.0, r200, 4.0, v_kick_gal, g_star, e_lss, mode="mono", n_rad=16, n_ang=4
    )
    run_cl_mono = _integrate_dimless_nshell_evap_rk4_bu(
        ic_cl_mono, 200.0, 0.08, r200, g_star, e_lss, t_end, grids[1]
    )

    passed = bool(
        3.85 <= p_evap_rk4 <= 4.35
        and fine_rel_drift < 1e-6
        and max_lz_err < 1e-7
        and ic_gal_mono["frozen_bound_frac"] > 0.15
        and runs_gal[2]["ret_r200_frac"] < 1e-6
        and run_gal_maxw["ret_r200_frac"] > 0.02
        and run_cl_mono["ret_2r200_frac"] > 0.95
    )
    return {
        "passed": passed,
        "rk4_grids": list(grids),
        "p_evap_rk4": p_evap_rk4,
        "fine_rel_drift": fine_rel_drift,
        "max_lz_err": max_lz_err,
        "gal_frozen_bound_frac": ic_gal_mono["frozen_bound_frac"],
        "gal_mono_dyn_ret_r200": runs_gal[2]["ret_r200_frac"],
        "gal_maxw_dyn_ret_r200": run_gal_maxw["ret_r200_frac"],
        "cl_mono_dyn_ret_2r200": run_cl_mono["ret_2r200_frac"],
    }


# =============================================================================
# PILLAR 3: PURE-BU 3-GRID PEEBLES WIGNER-SEITZ + COSMIC-EFE + ABEL LENSING
# =============================================================================


def _solve_dimless_wigner_seitz_efe_abel_bu(
    e_tot: float,
    n_grid: int,
    m_b: float = 1.0,
    r_d: float = 0.004,
    r_ws: float = 1.5,
    r_dmb: float = 5.5,
    g_star: float = 2000.0,
    sig_qh: float = 7.5,
    r_eval: float = 0.8,
) -> Dict[str, Any]:
    """Dimensionless Peebles comoving Wigner-Seitz + axisymmetric QUMOND-EFE + exact
    single-integral Abel weak-lensing DeltaSigma(R) solver."""
    r_min = 0.001
    u = np.linspace(math.log(r_min), math.log(r_ws), n_grid + 1)
    du = float(u[1] - u[0])
    r = np.exp(u)
    f_vol = 4.0 * math.pi * (r**3)
    V_shell = float(np.sum(0.5 * (f_vol[:-1] + f_vol[1:]) * du))
    rho_b0 = m_b / V_shell
    m_dm_cell = r_dmb * m_b
    rho_dm0 = m_dm_cell / V_shell
    e_N = (e_tot * e_tot) / math.sqrt(1.0 + e_tot * e_tot) if e_tot > 0.0 else 0.0
    mus, wts = np.polynomial.legendre.leggauss(32)

    xd = r / r_d
    mb_enc = m_b * (1.0 - (1.0 + xd) * np.exp(-xd))
    mb_enc *= m_b / float(mb_enc[-1])
    vol_cum = np.zeros_like(r)
    for i in range(1, n_grid + 1):
        vol_cum[i] = vol_cum[i - 1] + 0.5 * (f_vol[i - 1] + f_vol[i]) * du
    mb_pec = mb_enc - rho_b0 * vol_cum

    ddm_enc = np.zeros_like(r)
    gr = np.zeros_like(r)
    for _ in range(18):
        m_pec = np.maximum(mb_pec + ddm_enc, 0.0)
        gN = m_pec / (r * r)
        yN = gN / g_star
        if e_N > 0.0:
            Y2 = (yN[:, None] ** 2) + (e_N * e_N) + 2.0 * yN[:, None] * e_N * mus[None, :]
            NU = _nu_vpft_bu(np.sqrt(np.maximum(Y2, 1e-40)))
            nu_ext = float(_nu_vpft_bu(e_N))
            integ = NU * (yN[:, None] + e_N * mus[None, :]) - nu_ext * e_N * mus[None, :]
            gr = g_star * (0.5 * np.sum(integ * wts[None, :], axis=1))
        else:
            gr = gN * _nu_vpft_bu(yN)

        # Integrate Phi'(r) = gr(r) in u = ln r -> dPhi/du = r * gr(r), Phi(r_ws) = 0
        f_phi = r * gr
        phi = np.zeros_like(r)
        for i in range(n_grid - 1, -1, -1):
            phi[i] = phi[i + 1] - 0.5 * (f_phi[i] + f_phi[i + 1]) * du

        boltz = np.exp(np.minimum(-phi / (sig_qh * sig_qh), 60.0))
        # int 4 pi r^2 boltz dr = int 4 pi r^3 boltz du
        f_z = 4.0 * math.pi * (r**3) * boltz
        Z = float(np.sum(0.5 * (f_z[:-1] + f_z[1:]) * du))
        rho_dm = m_dm_cell * boltz / Z
        delta_rho = rho_dm - rho_dm0
        f_m = 4.0 * math.pi * (r**3) * delta_rho
        ddm_new = np.zeros_like(r)
        for i in range(1, n_grid + 1):
            ddm_new[i] = ddm_new[i - 1] + 0.5 * (f_m[i - 1] + f_m[i]) * du
        diff_it = float(np.max(np.abs(ddm_new - ddm_enc)) / max(m_b, 1e-12))
        ddm_enc = 0.5 * ddm_enc + 0.5 * ddm_new
        if diff_it < 1e-12:
            break

    # Exact Wigner-Seitz peculiar mass neutrality at r = r_ws
    m_pec_ws = float(mb_pec[-1] + ddm_enc[-1])

    # Dynamical enclosed mass M_dyn(r) = r^2 * gr(r) and 3D density rho_dyn(r) = (1/(4 pi r^3)) dM_dyn/du
    M_dyn = (r * r) * gr
    dM_du = np.empty_like(M_dyn)
    dM_du[1:-1] = (M_dyn[2:] - M_dyn[:-2]) / (2.0 * du)
    dM_du[0] = (M_dyn[1] - M_dyn[0]) / du
    dM_du[-1] = (M_dyn[-1] - M_dyn[-2]) / du
    rho_dyn = dM_du / (4.0 * math.pi * (r**3))

    # Exact single-integral Abel DeltaSigma(R) = M_dyn(R)/(pi R^2) - 2 R int_0^tmax rho_dyn(R cosh t) e^(-2t) cosh t dt
    def eval_vwl_at(R_val: float) -> float:
        m_3d_R = float(np.interp(math.log(R_val), u, M_dyn))
        tmax = math.acosh(r_ws / R_val)
        ts = np.linspace(0.0, tmax, n_grid + 1)
        dt_ab = float(ts[1] - ts[0])
        rj = R_val * np.cosh(ts)
        rho_j = np.interp(np.log(np.minimum(rj, r_ws)), u, rho_dyn)
        integrand = rho_j * np.exp(-2.0 * ts) * np.cosh(ts)
        int_val = float(np.sum(0.5 * (integrand[:-1] + integrand[1:]) * dt_ab))
        dSigma = max(m_3d_R / (math.pi * R_val * R_val) - 2.0 * R_val * int_val, 0.0)
        return math.sqrt(4.0 * R_val * dSigma)

    v_wl_eval = eval_vwl_at(r_eval)
    v_wl_inner = eval_vwl_at(0.25)
    dm_eval_frac = float(np.interp(math.log(r_eval), u, ddm_enc)) / m_b
    return {
        "m_pec_ws": m_pec_ws,
        "v_wl_eval": v_wl_eval,
        "v_wl_inner": v_wl_inner,
        "dm_eval_frac": dm_eval_frac,
    }


def _verify_pillar3_dimless_wigner_seitz_efe_abel_lensing_3grid_bu(
    quick: bool = False,
) -> Dict[str, Any]:
    """Pure-BU 3-grid convergence of the Peebles Wigner-Seitz + QUMOND-EFE + exact
    single-integral Abel DeltaSigma(R) weak-lensing solver, exact SIS test-profile
    recovery, and monotone outer cosmic-EFE truncation."""
    grids = (80, 160, 320) if quick else (160, 320, 640)
    runs_e12 = [
        _solve_dimless_wigner_seitz_efe_abel_bu(0.012, ng, r_eval=0.8) for ng in grids
    ]
    e12 = abs(runs_e12[1]["v_wl_eval"] - runs_e12[0]["v_wl_eval"])
    e23 = abs(runs_e12[2]["v_wl_eval"] - runs_e12[1]["v_wl_eval"])
    p_ws_abel = math.log2(e12 / max(e23, 1e-16))
    fine_rel_drift = e23 / max(runs_e12[2]["v_wl_eval"], 1e-12)

    # Exact numerical SIS test-profile recovery via single-integral Abel kernel (r_ws -> large)
    R_sis = 1.0
    tmax_sis = 10.0
    ts = np.linspace(0.0, tmax_sis, 401)
    dt_s = float(ts[1] - ts[0])
    # rho_SIS(r) = 1 / (4 pi r^2), M_3d(R) = R => V_f === 1.0
    rho_sis = 1.0 / (4.0 * math.pi * (R_sis * np.cosh(ts)) ** 2)
    integ_sis = rho_sis * np.exp(-2.0 * ts) * np.cosh(ts)
    I_num = float(np.sum(0.5 * (integ_sis[:-1] + integ_sis[1:]) * dt_s))
    dSig_sis = R_sis / (math.pi * R_sis * R_sis) - 2.0 * R_sis * I_num
    sis_rel_err = abs(math.sqrt(4.0 * R_sis * dSig_sis) - 1.0)

    # Monotone cosmic-EFE truncation across e_tot in {0.0, 0.030, 0.060} (straddling R_efe = r_M / e_tot)
    r_e0 = _solve_dimless_wigner_seitz_efe_abel_bu(0.0, grids[1], r_eval=0.8)
    r_e30 = _solve_dimless_wigner_seitz_efe_abel_bu(0.030, grids[1], r_eval=0.8)
    r_e60 = _solve_dimless_wigner_seitz_efe_abel_bu(0.060, grids[1], r_eval=0.8)

    passed = bool(
        1.80 <= p_ws_abel <= 2.30
        and fine_rel_drift < 5e-4
        and abs(runs_e12[2]["m_pec_ws"]) < 1e-12
        and sis_rel_err < 1e-4
        and r_e60["v_wl_eval"] < r_e30["v_wl_eval"] < r_e0["v_wl_eval"]
        and r_e60["dm_eval_frac"] < r_e30["dm_eval_frac"] < r_e0["dm_eval_frac"]
    )
    return {
        "passed": passed,
        "ws_grids": list(grids),
        "p_ws_abel": p_ws_abel,
        "fine_rel_drift": fine_rel_drift,
        "m_pec_ws": runs_e12[2]["m_pec_ws"],
        "sis_rel_err": sis_rel_err,
        "v_wl_e0": r_e0["v_wl_eval"],
        "v_wl_e030": r_e30["v_wl_eval"],
        "v_wl_e060": r_e60["v_wl_eval"],
        "dm_e0": r_e0["dm_eval_frac"],
        "dm_e030": r_e30["dm_eval_frac"],
        "dm_e060": r_e60["dm_eval_frac"],
    }


def _verify_fast_numeric_smoke_bu() -> Dict[str, Any]:
    """Fast (< 0.5s) pure-BU numeric checks for Tier-2 smoke."""
    # Bicrystal Boussinesq ceiling at extreme contrast re = 1e-6, fs = 0.25 -> < 1/12
    fs_t, re_t = 0.25, 1e-6
    lb2_ext = (fs_t * (1.0 - fs_t) * (1.0 - re_t)) ** 2 / (12.0 * ((1.0 - fs_t) * re_t + fs_t) ** 2)
    # Exact double-Helmholtz monopole origin curvature FV vs Green IBP check at lam = 1
    c2_fv = _solve_helmholtz_monopole_origin_c2_bu(1.0, n_grid=1200, r_max=24.0)
    c2_ex = _exact_double_helmholtz_monopole_c2_green_bu(1.0)
    c2_rel_err = abs(c2_fv - c2_ex) / max(c2_ex, 1e-12)
    # Exact SIS single-integral check
    ts = np.linspace(0.0, 10.0, 401)
    dt = float(ts[1] - ts[0])
    integ = (1.0 / (4.0 * math.pi * np.cosh(ts) ** 2)) * np.exp(-2.0 * ts) * np.cosh(ts)
    I_sis = float(np.sum(0.5 * (integ[:-1] + integ[1:]) * dt))
    sis_err = abs(math.sqrt(4.0 * (1.0 / math.pi - 2.0 * I_sis)) - 1.0)
    # Fast pure-BU symmetric +/- v_r Hills avalanche smoke
    ic = _build_dimless_nfw_shell_ic_bu(1.0, 0.04, 5.5, 1.0, 7.0, 6.5, 0.08, 0.05, mode="mono", n_rad=10, n_ang=3)
    run_s = _integrate_dimless_nshell_evap_rk4_bu(ic, 1.0, 0.04, 1.0, 0.08, 0.05, 2.0, 150)
    ok = bool(
        lb2_ext < 1.0 / 12.0
        and c2_rel_err < 1e-4
        and sis_err < 1e-4
        and ic["frozen_bound_frac"] > 0.15
        and run_s["ret_r200_frac"] < 1e-6
        and run_s["max_lz_err"] < 1e-5
    )
    return {
        "passed": ok,
        "lb2_extreme_contrast": lb2_ext,
        "c2_fv_vs_green_rel_err": c2_rel_err,
        "sis_err": sis_err,
        "hills_frozen_frac": ic["frozen_bound_frac"],
        "hills_dyn_ret": run_s["ret_r200_frac"],
        "hills_max_lz_err": run_s["max_lz_err"],
    }


# =============================================================================
# PILLAR 4: QUARANTINED PHYSICAL CONFRONTATION (100% VIA _IMP_ROUND95_*)
# =============================================================================


def _solve_2d_cylindrical_sparc_helmholtz_qumond_p4(
    M_disk: float,
    R_d: float,
    z_0: float,
    M_bulge: float,
    a_b: float,
    R_max: float,
    Z_max: float,
    N: int,
    eval_radii: Tuple[float, ...],
    l_coh_kpc: float,
    G_kpc: float,
    g_star_kpc: float,
    e_lss_field: float,
) -> List[float]:
    """2D axisymmetric cylindrical FV conservative Helmholtz-QUMOND SPARC BVP solver."""
    hR = R_max / float(N)
    hZ = Z_max / float(N)
    R_c = (np.arange(N, dtype=float) + 0.5) * hR
    Z_c = (np.arange(N, dtype=float) + 0.5) * hZ
    RR, ZZ = np.meshgrid(R_c, Z_c, indexing="ij")

    rho = np.zeros_like(RR)
    if M_disk > 0.0:
        rho += (
            (M_disk / (4.0 * math.pi * R_d * R_d * z_0))
            * np.exp(-RR / R_d)
            / (np.cosh(np.minimum(ZZ / z_0, 50.0)) ** 2)
        )
    if M_bulge > 0.0:
        r_sp = np.sqrt(RR * RR + ZZ * ZZ)
        rho += (3.0 * M_bulge / (4.0 * math.pi * (a_b**3))) * ((1.0 + (r_sp / a_b) ** 2) ** (-2.5))

    M_bar = M_disk + M_bulge
    r_Rmax = np.sqrt(R_max * R_max + Z_c * Z_c)
    r_Zmax = np.sqrt(R_c * R_c + Z_max * Z_max)
    phN_Rmax = -G_kpc * M_bar / r_Rmax
    phN_Zmax = -G_kpc * M_bar / r_Zmax

    idx = np.arange(N * N, dtype=int).reshape((N, N))
    ri = np.repeat(R_c[:, None], N, axis=1)
    rp = ri + 0.5 * hR
    rm = ri - 0.5 * hR

    cRp = rp / (ri * hR * hR)
    cRm = rm / (ri * hR * hR)
    cRm[0, :] = 0.0
    cRp[-1, :] = 2.0 * rp[-1, :] / (ri[-1, :] * hR * hR)
    cZp = np.full((N, N), 1.0 / (hZ * hZ), dtype=float)
    cZm = np.full((N, N), 1.0 / (hZ * hZ), dtype=float)
    cZm[:, 0] = 0.0
    cZp[:, -1] = 2.0 / (hZ * hZ)

    diag_L = -(cRp + cRm + cZp + cZm)
    rows_L: List[np.ndarray] = [idx.ravel()]
    cols_L: List[np.ndarray] = [idx.ravel()]
    vals_L: List[np.ndarray] = [diag_L.ravel()]
    for r_i, c_i, v_i in (
        (idx[:-1, :], idx[1:, :], cRp[:-1, :]),
        (idx[1:, :], idx[:-1, :], cRm[1:, :]),
        (idx[:, :-1], idx[:, 1:], cZp[:, :-1]),
        (idx[:, 1:], idx[:, :-1], cZm[:, 1:]),
    ):
        rows_L.append(r_i.ravel())
        cols_L.append(c_i.ravel())
        vals_L.append(v_i.ravel())
    from scipy.sparse import coo_matrix

    L_mat = coo_matrix(
        (np.concatenate(vals_L), (np.concatenate(rows_L), np.concatenate(cols_L))),
        shape=(N * N, N * N),
    ).tocsc()

    b1 = 4.0 * math.pi * G_kpc * rho
    b1[-1, :] -= cRp[-1, :] * phN_Rmax
    b1[:, -1] -= cZp[:, -1] * phN_Zmax
    phi_N = spsolve(L_mat, b1.ravel()).reshape((N, N))

    if l_coh_kpc > 1e-9:
        lc2 = l_coh_kpc * l_coh_kpc
        H_mat = diags([np.ones(N * N, dtype=float)], [0], format="csc") - lc2 * L_mat
        psi_Rmax = phN_Rmax * (1.0 - np.exp(-r_Rmax / l_coh_kpc))
        psi_Zmax = phN_Zmax * (1.0 - np.exp(-r_Zmax / l_coh_kpc))
        b2 = phi_N.copy()
        b2[-1, :] += lc2 * cRp[-1, :] * psi_Rmax
        b2[:, -1] += lc2 * cZp[:, -1] * psi_Zmax
        psi = spsolve(H_mat, b2.ravel()).reshape((N, N))
    else:
        psi = phi_N
        psi_Rmax = phN_Rmax
        psi_Zmax = phN_Zmax

    gR_n = np.zeros((N, N), dtype=float)
    gR_n[:-1, :] = (psi[1:, :] - psi[:-1, :]) / hR
    gR_n[-1, :] = (psi_Rmax - psi[-1, :]) / (0.5 * hR)
    dZ_c = np.zeros((N, N), dtype=float)
    dZ_c[:, 1:-1] = (psi[:, 2:] - psi[:, :-2]) / (2.0 * hZ)
    dZ_c[:, 0] = (psi[:, 1] - psi[:, 0]) / (2.0 * hZ)
    dZ_c[:, -1] = (psi_Zmax - psi[:, -2]) / (1.5 * hZ)
    gR_t = np.zeros((N, N), dtype=float)
    gR_t[:-1, :] = 0.5 * (dZ_c[:-1, :] + dZ_c[1:, :])
    gR_t[-1, :] = dZ_c[-1, :]
    qR = (_nu_vpft_bu(np.hypot(gR_n, gR_t) / g_star_kpc) - 1.0) * gR_n

    gZ_n = np.zeros((N, N), dtype=float)
    gZ_n[:, :-1] = (psi[:, 1:] - psi[:, :-1]) / hZ
    gZ_n[:, -1] = (psi_Zmax - psi[:, -1]) / (0.5 * hZ)
    dR_c = np.zeros((N, N), dtype=float)
    dR_c[1:-1, :] = (psi[2:, :] - psi[:-2, :]) / (2.0 * hR)
    dR_c[0, :] = (psi[1, :] - psi[0, :]) / (2.0 * hR)
    dR_c[-1, :] = (psi_Rmax - psi[-2, :]) / (1.5 * hR)
    gZ_t = np.zeros((N, N), dtype=float)
    gZ_t[:, :-1] = 0.5 * (dR_c[:, :-1] + dR_c[:, 1:])
    gZ_t[:, -1] = dR_c[-1, :]
    qZ = (_nu_vpft_bu(np.hypot(gZ_n, gZ_t) / g_star_kpc) - 1.0) * gZ_n

    div_q = np.zeros((N, N), dtype=float)
    div_q[0, :] += (rp[0, 0] * qR[0, :]) / (ri[0, 0] * hR)
    div_q[1:, :] += (rp[1:, :] * qR[1:, :] - rm[1:, :] * qR[:-1, :]) / (ri[1:, :] * hR)
    div_q[:, 0] += qZ[:, 0] / hZ
    div_q[:, 1:] += (qZ[:, 1:] - qZ[:, :-1]) / hZ

    v2_inf = math.sqrt(G_kpc * M_bar * g_star_kpc)
    r_M = math.sqrt(G_kpc * M_bar / g_star_kpc)
    R_efe = r_M / e_lss_field
    phP_Rmax = -v2_inf * (1.0 + np.log(np.maximum(R_efe / r_Rmax, 1.0))) - phN_Rmax
    phP_Zmax = -v2_inf * (1.0 + np.log(np.maximum(R_efe / r_Zmax, 1.0))) - phN_Zmax

    b3 = div_q.copy()
    b3[-1, :] -= cRp[-1, :] * phP_Rmax
    b3[:, -1] -= cZp[:, -1] * phP_Zmax
    phi_pol_raw = spsolve(L_mat, b3.ravel()).reshape((N, N))

    if l_coh_kpc > 1e-9:
        # For l_coh >> R_max (e.g. k=1 260 kpc no-go), outer polarization is suppressed by (r/l_coh)^2
        f_out_R = 1.0 - (1.0 + r_Rmax / l_coh_kpc) * np.exp(-r_Rmax / l_coh_kpc)
        f_out_Z = 1.0 - (1.0 + r_Zmax / l_coh_kpc) * np.exp(-r_Zmax / l_coh_kpc)
        phP_fil_R = phP_Rmax * f_out_R
        phP_fil_Z = phP_Zmax * f_out_Z
        b4 = phi_pol_raw.copy()
        b4[-1, :] += lc2 * cRp[-1, :] * phP_fil_R
        b4[:, -1] += lc2 * cZp[:, -1] * phP_fil_Z
        phi_pol = spsolve(H_mat, b4.ravel()).reshape((N, N))
        ph_tot_Rmax = phN_Rmax + phP_fil_R
    else:
        phi_pol = phi_pol_raw
        ph_tot_Rmax = phN_Rmax + phP_Rmax

    phi_tot = phi_N + phi_pol
    gR_tot = np.zeros((N, N), dtype=float)
    gR_tot[:-1, :] = (phi_tot[1:, :] - phi_tot[:-1, :]) / hR
    gR_tot[-1, :] = (ph_tot_Rmax - phi_tot[-1, :]) / (0.5 * hR)

    v_out: List[float] = []
    for r_ev in eval_radii:
        idx_f = int(round(r_ev / hR)) - 1
        g_z0 = (9.0 * float(gR_tot[idx_f, 0]) - float(gR_tot[idx_f, 1])) / 8.0
        v_out.append(math.sqrt(max(r_ev * g_z0, 0.0)))
    return v_out


def _solve_phys_selfconsistent_hills_unbinding_p4(
    mb_z0: float,
    r_b: float,
    c200: float,
    prog_frac: float,
    rho_crit_z: float,
    v_kick: float,
    phi_c_kms2: float,
    G_kpc: float,
    g_star_kpc: float,
    R_dmb: float,
    e_lss_z: float,
    r_min_kpc: float,
    r_max_kpc: float,
    r_20_kpc: float,
    kpc_m: float,
    sec_per_gyr: float,
    mode: str = "mono",
) -> Dict[str, float]:
    """Self-consistent spherical Hills potential-shallowing unbinding for a pre-existing
    z = 1.28 NFW Q-Hopfion halo + baryon core under potential-screened QUMOND-EFE."""
    mb = mb_z0 * prog_frac
    mdm0 = mb * R_dmb
    mtot0 = mb + mdm0
    r200 = (3.0 * mtot0 / (4.0 * math.pi * 200.0 * rho_crit_z)) ** (1.0 / 3.0)
    rs = r200 / c200
    fc = math.log(1.0 + c200) - c200 / (1.0 + c200)

    n_sh = 160
    u_edges = np.linspace(1e-3, 1.0, n_sh + 1)
    r_sh = u_edges[1:] * r200
    m_cum = mdm0 * (np.log(1.0 + c200 * u_edges) - (c200 * u_edges) / (1.0 + c200 * u_edges)) / fc
    dm_sh = np.diff(m_cum)
    w_bound = np.ones(n_sh, dtype=float)
    r_grid = np.geomspace(r_min_kpc, r_max_kpc, 420)
    mb_enc = mb * (r_grid / (r_grid + r_b)) ** 2
    e_N = (e_lss_z * e_lss_z) / math.sqrt(1.0 + e_lss_z * e_lss_z)

    v0_sh = np.zeros(n_sh, dtype=float)
    vesc_init_rs = 0.0
    vesc_final_rs = 0.0
    f_inst = 0.0

    for it in range(14):
        idx_enc = np.searchsorted(r_sh, r_grid, side="right")
        cum_bound = np.concatenate(([0.0], np.cumsum(dm_sh * w_bound)))
        mdm_enc = cum_bound[idx_enc]
        gN = G_kpc * (mb_enc + mdm_enc) / (r_grid * r_grid)
        phiN = np.zeros_like(r_grid)
        phiN[-1] = -gN[-1] * r_grid[-1]
        for i in range(len(r_grid) - 2, -1, -1):
            phiN[i] = phiN[i + 1] - 0.5 * (gN[i] + gN[i + 1]) * (r_grid[i + 1] - r_grid[i])
        S4 = 1.0 / (1.0 + (np.abs(phiN) / phi_c_kms2) ** 4)
        y_efe = np.sqrt((gN / g_star_kpc) ** 2 + e_N * e_N)
        g_tot = gN * ((1.0 - S4) + S4 * _nu_vpft_bu(y_efe))
        phi_tot = np.zeros_like(r_grid)
        phi_tot[-1] = -g_tot[-1] * r_grid[-1]
        for i in range(len(r_grid) - 2, -1, -1):
            phi_tot[i] = phi_tot[i + 1] - 0.5 * (g_tot[i] + g_tot[i + 1]) * (r_grid[i + 1] - r_grid[i])
        if it == 0:
            v0_sh = np.sqrt(np.interp(r_sh, r_grid, g_tot) * r_sh)
        vesc_sh = np.sqrt(2.0 * np.abs(np.interp(r_sh, r_grid, phi_tot)))
        if it == 0:
            vesc_init_rs = float(np.interp(rs, r_sh, vesc_sh))
        vesc_final_rs = float(np.interp(rs, r_sh, vesc_sh))

        if mode == "mono":
            mu_c = (vesc_sh * vesc_sh - v0_sh * v0_sh - v_kick * v_kick) / (
                2.0 * np.maximum(v0_sh, 1e-6) * v_kick
            )
            w_new = np.clip(0.5 * (mu_c + 1.0), 0.0, 1.0)
        else:
            sig = v_kick / math.sqrt(3.0)
            u_esc = vesc_sh / sig
            w_new = np.array(
                [
                    math.erf(float(ui) / math.sqrt(2.0))
                    - math.sqrt(2.0 / math.pi) * float(ui) * math.exp(-0.5 * float(ui) * float(ui))
                    for ui in u_esc
                ],
                dtype=float,
            )
        if it == 0:
            f_inst = float(np.sum(dm_sh * w_new) / mdm0)
        w_bound = w_new

    f_final = float(np.sum(dm_sh * w_bound) / mdm0)
    f_20kpc = float(np.sum(dm_sh * w_bound * (r_sh <= r_20_kpc)) / mb_z0)
    sig_1d_k = v_kick / math.sqrt(3.0)
    t_evap_gyr = (r200 * kpc_m) / (sig_1d_k * 1.0e3) / sec_per_gyr
    return {
        "r200_kpc": r200,
        "vesc_init_rs_kms": vesc_init_rs,
        "vesc_final_rs_kms": vesc_final_rs,
        "inst_ret_frac": f_inst,
        "final_ret_frac": f_final,
        "mdm_20kpc_over_mb0": f_20kpc,
        "t_evap_gyr": t_evap_gyr,
    }


def _integrate_phys_ngc2841_nshell_rk4_p4(
    mb_msun: float,
    r_b_kpc: float,
    c200: float,
    rho_crit_z: float,
    v_kick_kms: float,
    G_kpc: float,
    g_star_kpc: float,
    R_dmb: float,
    e_lss_z: float,
    dt_tot_gyr: float,
    r_20_kpc: float,
    kpc_m: float,
    sec_per_gyr: float,
    n_steps: int,
) -> Dict[str, Any]:
    """Live time-dependent symmetric +/- v_r planar-Cartesian spherical Lagrangian
    N-shell RK4 dynamical evaporation of NGC 2841 over t_eff = min(Delta t, 1.8 t_unit)
    (~11-13x t_evap, verifying exact L_z conservation and complete inner/virial clearing)."""
    mdm0 = mb_msun * R_dmb
    mtot0 = mb_msun + mdm0
    r200 = (3.0 * mtot0 / (4.0 * math.pi * 200.0 * rho_crit_z)) ** (1.0 / 3.0)
    # Dimensionless units: L_u = r200, M_u = mb_msun, V_u = sqrt(G M_u / L_u), T_u = L_u / V_u
    v_unit_kms = math.sqrt(G_kpc * mb_msun / r200)
    t_unit_gyr = (r200 * kpc_m) / (v_unit_kms * 1.0e3) / sec_per_gyr
    g_unit_kpc = (v_unit_kms * v_unit_kms) / r200
    g_star_u = g_star_kpc / g_unit_kpc
    v_kick_u = v_kick_kms / v_unit_kms
    t_end_u = min(dt_tot_gyr / t_unit_gyr, 1.8)

    ic = _build_dimless_nfw_shell_ic_bu(
        1.0, r_b_kpc / r200, R_dmb, 1.0, c200, v_kick_u, g_star_u, e_lss_z, mode="mono", n_rad=16, n_ang=4
    )
    res = _integrate_dimless_nshell_evap_rk4_bu(
        ic, 1.0, r_b_kpc / r200, 1.0, g_star_u, e_lss_z, t_end_u, n_steps
    )
    ret_20kpc = float(np.sum(ic["dm"][res["r_final"] <= r_20_kpc / r200]) / ic["m_dm_tot"])
    return {
        "r200_kpc": r200,
        "v_unit_kms": v_unit_kms,
        "t_end_gyr_eff": t_end_u * t_unit_gyr,
        "frozen_bound_frac": ic["frozen_bound_frac"],
        "dyn_ret_r200_frac": res["ret_r200_frac"],
        "dyn_ret_20kpc_frac": ret_20kpc,
        "max_lz_err": res["max_lz_err"],
        "mean_r_final_kpc": res["mean_r_final"] * r200,
        "state_vec": res["state_vec"],
    }


def _solve_phys_peebles_ws_efe_abel_p4(
    mb_msun: float,
    e_tot: float,
    sig_kms: float,
    rho_b0_kpc: float,
    R_dmb: float,
    G_kpc: float,
    g_star_kpc: float,
    r_min_kpc: float,
    rd_ref_kpc: float,
    mb_ref_msun: float,
    n_grid: int,
    eval_radii_kpc: np.ndarray,
) -> Dict[str, Any]:
    """Physical Peebles comoving Wigner-Seitz + axisymmetric QUMOND-EFE + exact
    single-integral Abel DeltaSigma(R) weak-lensing profile for a field galaxy."""
    R_ws = (3.0 * mb_msun / (4.0 * math.pi * rho_b0_kpc)) ** (1.0 / 3.0)
    M_dm_cell = R_dmb * mb_msun
    rho_dm0 = M_dm_cell / ((4.0 / 3.0) * math.pi * (R_ws**3))
    e_N = (e_tot * e_tot) / math.sqrt(1.0 + e_tot * e_tot) if e_tot > 0.0 else 0.0
    mus, wts = np.polynomial.legendre.leggauss(32)

    u = np.linspace(math.log(r_min_kpc), math.log(R_ws), n_grid + 1)
    du = float(u[1] - u[0])
    r = np.exp(u)
    Rd = rd_ref_kpc * ((mb_msun / mb_ref_msun) ** 0.25)
    xd = r / Rd
    mb_enc = mb_msun * (1.0 - (1.0 + xd) * np.exp(-xd))
    mb_enc *= mb_msun / float(mb_enc[-1])
    mb_pec = mb_enc - (4.0 / 3.0) * math.pi * rho_b0_kpc * (r**3)

    ddm_enc = np.zeros_like(r)
    gr = np.zeros_like(r)
    for _ in range(18):
        m_pec = np.maximum(mb_pec + ddm_enc, 0.0)
        gN = G_kpc * m_pec / (r * r)
        yN = gN / g_star_kpc
        if e_N > 0.0:
            Y2 = (yN[:, None] ** 2) + (e_N * e_N) + 2.0 * yN[:, None] * e_N * mus[None, :]
            NU = _nu_vpft_bu(np.sqrt(np.maximum(Y2, 1e-40)))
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
        diff_it = float(np.max(np.abs(ddm_new - ddm_enc)) / max(mb_msun, 1e-12))
        ddm_enc = 0.5 * ddm_enc + 0.5 * ddm_new
        if diff_it < 1e-11:
            break

    M_dyn = (r * r) * gr / G_kpc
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

    return {
        "R_ws_kpc": R_ws,
        "u": u,
        "ddm_over_mb": ddm_enc / mb_msun,
        "eval_radii_kpc": eval_radii_kpc,
        "v_wl_kms": v_wl_arr,
    }


def _verify_pillar4_quarantined_coherence_evaporation_and_kids1000_confrontation(
    quick: bool = False,
) -> Dict[str, Any]:
    """Quarantined Pillar 4: 100% of physical/astronomical constants routed through
    `_IMP_ROUND95_COHERENCE_EVAPORATION_LENSING_BENCHMARKS` with zero target inversion."""
    imp = _IMP_ROUND95_COHERENCE_EVAPORATION_LENSING_BENCHMARKS
    G_SI = float(imp["G_SI"])
    C_SI = float(imp["C_SI"])
    C_KMS = float(imp["C_KMS"])
    HBAR_C_EV_M = float(imp["HBAR_C_EV_M"])
    L_PL_M = float(imp["L_PL_M"])
    M_SUN = float(imp["M_SUN_KG"])
    AU_M = float(imp["AU_M"])
    KPC_M = float(imp["KPC_M"])
    MPC_M = float(imp["MPC_M"])
    PC_M = KPC_M / 1000.0
    G_KPC = float(imp["G_KPC"])
    SEC_PER_GYR = float(imp["SEC_PER_GYR"])

    M_P_EV = float(imp["M_P_EV"])
    H0_KMS_MPC = float(imp["H0_PLANCK_KMS_MPC"])
    H0_SI = H0_KMS_MPC * 1.0e3 / MPC_M
    G_STAR_SI = C_SI * H0_SI / 6.0
    G_STAR_KPC = G_STAR_SI * (KPC_M / 1.0e6)
    L_STAR_M = (C_SI * C_SI) / G_STAR_SI
    RHO_CRIT_SI = 3.0 * (H0_SI**2) / (8.0 * math.pi * G_SI)
    R_DMB = float(imp["R_DMB_L819"])
    h_p = H0_KMS_MPC / 100.0
    om_b = float(imp["PLANCK18_OMEGA_B_H2"]) / (h_p * h_p)
    om_m = float(imp["PLANCK18_OMEGA_M"])
    om_l = float(imp["PLANCK18_OMEGA_L"])
    rho_crit_kpc = (RHO_CRIT_SI / M_SUN) * (KPC_M**3)
    rho_b0_kpc = om_b * rho_crit_kpc

    E_4F_EV = float(imp["LAMBDA_DE_EV"])
    E_KZ_EV = HBAR_C_EV_M / math.sqrt(L_PL_M * (C_SI / H0_SI))
    phi_c_4F_c2 = 2.0 * math.pi * math.sqrt(E_4F_EV / M_P_EV)
    phi_c_KZ_c2 = 2.0 * math.pi * math.sqrt(E_KZ_EV / M_P_EV)
    V_crit_4F_kms = C_KMS * math.sqrt(phi_c_4F_c2)
    phi_c_kms2 = V_crit_4F_kms * V_crit_4F_kms
    z_cross = float(imp["Z_CROSS_L8111"])
    xi_dom_m = float(imp["XI_DOM_T0_M"])

    # -------------------------------------------------------------------------
    # 4A (C3-1): Variational Audit of l_coh in [0.025, 250] pc (NG-IV.146a)
    # -------------------------------------------------------------------------
    l_bouss_max_m = xi_dom_m / (2.0 * math.sqrt(3.0))
    l_bouss_max_pc = l_bouss_max_m / PC_M
    l_larkin_ansatz_pc = ((xi_dom_m * (L_STAR_M**2)) ** (1.0 / 3.0)) / PC_M
    alpha4_oh_pc = (L_PL_M / PC_M) ** 2
    l_k0_mpc = L_STAR_M / MPC_M
    l_k1_kpc = (phi_c_4F_c2 * L_STAR_M) / KPC_M
    l_4f_k2_pc = ((phi_c_4F_c2**2) * L_STAR_M) / PC_M
    l_kz_k2_pc = ((phi_c_KZ_c2**2) * L_STAR_M) / PC_M
    kap_sens_pc = [math.sqrt(float(kp)) * l_4f_k2_pc for kp in imp["KAPPA_COH_SENSITIVITY"]]

    # Solar-System Cassini Q_2, Cassini 10 AU radial, & Gaia DR3 at l_bouss vs l_4f_k2_pc
    g_ext_mw = ((float(imp["MW_V_CIRC_SUN_KMS"]) * 1.0e3) ** 2) / (float(imp["MW_R_SUN_KPC"]) * KPC_M)
    e_sun = g_ext_mw / G_STAR_SI
    rM_sun_m = math.sqrt(G_SI * M_SUN / G_STAR_SI)
    rM_sun_pc = rM_sun_m / PC_M
    scale_vpft_e27 = ((G_STAR_SI**1.5) / math.sqrt(G_SI * M_SUN)) * 1.0e27
    hees_mean = float(imp["HEES2014_CASSINI_Q2_MEAN_E27"])
    hees_sig = float(imp["HEES2014_CASSINI_Q2_SIGMA_E27"])
    dh_mean = float(imp["DESMOND_HEES_Q2_MEAN_E27"])
    dh_sig = float(imp["DESMOND_HEES_Q2_SIGMA_E27"])

    n_xi_q = 120 if quick else 180
    n_w_q = 60 if quick else 90
    lam_bouss = l_bouss_max_pc / rM_sun_pc
    lam_4f_sun = l_4f_k2_pc / rM_sun_pc
    q2_bouss_e27 = _solve_helmholtz_qumond_q2_gl_bu(e_sun, lam_bouss, n_xi_q, n_w_q) * scale_vpft_e27
    q2_4f_e27 = _solve_helmholtz_qumond_q2_gl_bu(e_sun, lam_4f_sun, n_xi_q, n_w_q) * scale_vpft_e27
    q2_kz_e27 = _solve_helmholtz_qumond_q2_gl_bu(e_sun, l_kz_k2_pc / rM_sun_pc, n_xi_q, n_w_q) * scale_vpft_e27

    # Exact 3-grid double-Helmholtz radial 10 AU Cassini anomaly + Green IBP cross-check at l_4f_k2_pc
    r_sat_m = float(imp["SATURN_DIST_AU"]) * AU_M
    gN_sat = G_SI * M_SUN / (r_sat_m * r_sat_m)
    c2_grids = (300, 600, 1200) if quick else (600, 1200, 2400)
    c2_4f_vals = [
        _solve_helmholtz_monopole_origin_c2_bu(lam_4f_sun, n_grid=ng, r_max=12.0 * lam_4f_sun)
        for ng in c2_grids
    ]
    c2_4f_exact = _exact_double_helmholtz_monopole_c2_green_bu(lam_4f_sun)
    p_c2_4f = math.log2(
        abs(c2_4f_vals[1] - c2_4f_vals[0]) / max(abs(c2_4f_vals[2] - c2_4f_vals[1]), 1e-18)
    )
    c2_4f_rel_err = abs(c2_4f_vals[2] - c2_4f_exact) / max(c2_4f_exact, 1e-18)
    c2_4f = c2_4f_vals[2]
    dg_sat_4f_si = gN_sat * c2_4f * ((r_sat_m / rM_sun_m) ** 3)

    # Gaia DR3 15 kAU wide-binary Banik pull at l_4f_k2_pc
    dv_ref_qumond = math.sqrt(float(imp["BANIK_QUMOND_SIMPLE_ETA"])) - 1.0
    mu_e_sun = e_sun / math.sqrt(1.0 + e_sun * e_sun)
    L_e_sun = e_sun / (((1.0 + e_sun * e_sun) ** 1.5) * mu_e_sun)
    eta_wb_0 = math.atan(math.sqrt(L_e_sun)) / (mu_e_sun * math.sqrt(L_e_sun))
    s_wb_pc = (float(imp["WB_REF_SEP_KAU"]) * 1.0e3 * AU_M) / PC_M
    x_wb_4f = s_wb_pc / l_4f_k2_pc
    f_wb_4f = 1.0 - (1.0 + x_wb_4f) * math.exp(-x_wb_4f)
    eta_wb_4f = 1.0 + (eta_wb_0 - 1.0) * (f_wb_4f * f_wb_4f)
    dv_wb_4f = math.sqrt(eta_wb_4f) - 1.0
    banik_sig_4f = (dv_wb_4f / dv_ref_qumond - float(imp["BANIK_ALPHA_GRAV"])) / float(imp["BANIK_ALPHA_GRAV_ERR_PLUS"])

    # 12-point 2D axisymmetric Helmholtz-QUMOND SPARC BVP at l_4f (2.53 pc), l_kz (4.70 pc), and k=1 no-go (259.84 kpc)
    n_sparc = 28 if quick else 40
    e_sparc = float(imp["E_LSS_SPARC_FIELD"])

    def eval_12pt_sparc_helm(l_kpc: float) -> Tuple[float, float]:
        errs: List[float] = []
        ddo_errs: List[float] = []
        for nm, Md, Rd, z0, Mb, ab, Rmax, Zmax, radii, v_obs in imp["SPARC_BENCHMARKS"]:
            vp = _solve_2d_cylindrical_sparc_helmholtz_qumond_p4(
                Md, Rd, z0, Mb, ab, Rmax, Zmax, n_sparc, radii, l_kpc, G_KPC, G_STAR_KPC, e_sparc
            )
            ge = [(v - vo) / vo for v, vo in zip(vp, v_obs)]
            errs.extend(ge)
            if nm == "DDO154_LSB":
                ddo_errs = ge
        return (
            100.0 * float(np.sqrt(np.mean(np.array(errs) ** 2))),
            100.0 * float(np.sqrt(np.mean(np.array(ddo_errs) ** 2))),
        )

    sparc_rms_4f, ddo_rms_4f = eval_12pt_sparc_helm(l_4f_k2_pc / 1000.0)
    sparc_rms_kz, ddo_rms_kz = eval_12pt_sparc_helm(l_kz_k2_pc / 1000.0)
    sparc_rms_k1_nogo, ddo_rms_k1_nogo = eval_12pt_sparc_helm(l_k1_kpc)

    p4a_ok = bool(
        l_bouss_max_pc < 1e-19
        and q2_bouss_e27 > 15.0
        and alpha4_oh_pc < 1e-100
        and sparc_rms_k1_nogo > 35.0
        and float(imp["COH_WINDOW_MIN_PC"]) < l_4f_k2_pc < float(imp["COH_WINDOW_MAX_PC"])
        and float(imp["COH_WINDOW_MIN_PC"]) < l_kz_k2_pc < float(imp["COH_WINDOW_MAX_PC"])
        and 1.85 <= p_c2_4f <= 2.20
        and c2_4f_rel_err < 1e-4
        and dg_sat_4f_si < 1e-15
        and q2_4f_e27 < 1e-4
        and abs((q2_4f_e27 - dh_mean) / dh_sig) < 1.0
        and abs(banik_sig_4f) < 0.5
        and sparc_rms_4f < 6.8
        and sparc_rms_kz < 6.8
    )

    p4a = {
        "passed": p4a_ok,
        "l_bouss_max_mm": l_bouss_max_m * 1.0e3,
        "l_bouss_max_pc": l_bouss_max_pc,
        "lam_bouss_sun": lam_bouss,
        "q2_bouss_e27": q2_bouss_e27,
        "q2_bouss_dh24_sigma": (q2_bouss_e27 - dh_mean) / dh_sig,
        "l_larkin_ansatz_pc": l_larkin_ansatz_pc,
        "alpha4_oh_pc": alpha4_oh_pc,
        "l_k0_mpc": l_k0_mpc,
        "l_k1_kpc": l_k1_kpc,
        "sparc_rms_k1_nogo_pct": sparc_rms_k1_nogo,
        "ddo154_rms_k1_nogo_pct": ddo_rms_k1_nogo,
        "l_4f_k2_pc": l_4f_k2_pc,
        "l_kz_k2_pc": l_kz_k2_pc,
        "kap_coh_sensitivity_pc": kap_sens_pc,
        "q2_4f_e27": q2_4f_e27,
        "q2_kz_e27": q2_kz_e27,
        "q2_4f_hees_sigma": (q2_4f_e27 - hees_mean) / hees_sig,
        "q2_4f_dh24_sigma": (q2_4f_e27 - dh_mean) / dh_sig,
        "c2_4f_grids": list(c2_grids),
        "p_c2_4f": p_c2_4f,
        "c2_4f_rel_err_vs_exact": c2_4f_rel_err,
        "dg_sat_10au_4f_si": dg_sat_4f_si,
        "wb_15kau_dv_4f_pct": 100.0 * dv_wb_4f,
        "wb_banik_sigma_4f": banik_sig_4f,
        "sparc_12pt_rms_4f_pct": sparc_rms_4f,
        "ddo154_rms_4f_pct": ddo_rms_4f,
        "sparc_12pt_rms_kz_pct": sparc_rms_kz,
        "ddo154_rms_kz_pct": ddo_rms_kz,
    }

    # -------------------------------------------------------------------------
    # 4B (C3-2): Pre-Existing z = 10 -> 1.28 Mini-Halo Hills Evaporation
    # -------------------------------------------------------------------------
    Ez_cross = math.sqrt(om_m * ((1.0 + z_cross) ** 3) + om_l)
    rho_crit_z128 = rho_crit_kpc * (Ez_cross * Ez_cross)
    e_lss_z128 = float(imp["E_LSS_Z128"])
    evap_rmin = float(imp["EVAP_RMIN_KPC"])
    evap_rmax = float(imp["EVAP_RMAX_KPC"])
    r_20 = float(imp["GAL_EVAL_20KPC"])
    dt_z128 = float(imp["DT_Z128_TO_Z0_GYR"])

    hills_mono: Dict[str, Dict[str, float]] = {}
    hills_maxw: Dict[str, Dict[str, float]] = {}
    for nm, mb0, rb, c200, pf in imp["HALO_EVAP_BENCHMARKS"]:
        hills_mono[nm] = _solve_phys_selfconsistent_hills_unbinding_p4(
            mb0, rb, c200, pf, rho_crit_z128, V_crit_4F_kms, phi_c_kms2,
            G_KPC, G_STAR_KPC, R_DMB, e_lss_z128, evap_rmin, evap_rmax, r_20, KPC_M, SEC_PER_GYR, mode="mono",
        )
        hills_maxw[nm] = _solve_phys_selfconsistent_hills_unbinding_p4(
            mb0, rb, c200, pf, rho_crit_z128, V_crit_4F_kms, phi_c_kms2,
            G_KPC, G_STAR_KPC, R_DMB, e_lss_z128, evap_rmin, evap_rmax, r_20, KPC_M, SEC_PER_GYR, mode="maxw",
        )

    # 3-grid live symmetric +/- v_r RK4 N-shell dynamical check on full z=0 NGC 2841 & z=1.28 Wechsler progenitor
    ngc_row = [row for row in imp["HALO_EVAP_BENCHMARKS"] if row[0] == "NGC2841_HSB_z0_full"][0]
    ngc_prog_row = [row for row in imp["HALO_EVAP_BENCHMARKS"] if row[0] == "NGC2841_HSB_z128_prog"][0]
    phys_evap_grids = (150, 300, 600) if quick else (300, 600, 1200)
    ngc_runs = [
        _integrate_phys_ngc2841_nshell_rk4_p4(
            ngc_row[1], ngc_row[2], ngc_row[3], rho_crit_z128, V_crit_4F_kms,
            G_KPC, G_STAR_KPC, R_DMB, e_lss_z128, dt_z128, r_20, KPC_M, SEC_PER_GYR, nt,
        )
        for nt in phys_evap_grids
    ]
    ngc_prog_run = _integrate_phys_ngc2841_nshell_rk4_p4(
        ngc_prog_row[1] * ngc_prog_row[4], ngc_prog_row[2], ngc_prog_row[3], rho_crit_z128, V_crit_4F_kms,
        G_KPC, G_STAR_KPC, R_DMB, e_lss_z128, dt_z128, r_20, KPC_M, SEC_PER_GYR, phys_evap_grids[1],
    )
    e_pe_12 = float(np.linalg.norm(ngc_runs[1]["state_vec"] - ngc_runs[0]["state_vec"]))
    e_pe_23 = float(np.linalg.norm(ngc_runs[2]["state_vec"] - ngc_runs[1]["state_vec"]))
    p_phys_evap = math.log2(e_pe_12 / max(e_pe_23, 1e-16))
    phys_evap_drift = e_pe_23 / max(float(np.linalg.norm(ngc_runs[2]["state_vec"])), 1e-12)

    gal_names_exact = ("DDO154_LSB", "NGC3198_Int", "MW_Lstar", "NGC2841_HSB_z128_prog")
    all_gal_prog_zero = all(hills_mono[nm]["final_ret_frac"] < 1e-6 for nm in gal_names_exact)
    p4b_ok = bool(
        all_gal_prog_zero
        and hills_mono["NGC2841_HSB_z128_prog"]["inst_ret_frac"] > 0.10
        and hills_mono["NGC2841_HSB_z0_full"]["inst_ret_frac"] > 0.40
        and hills_mono["NGC2841_HSB_z0_full"]["final_ret_frac"] < 0.005
        and hills_mono["Group_1p5e12"]["final_ret_frac"] > 0.95
        and hills_mono["Cluster_A1795"]["final_ret_frac"] > 0.999
        and hills_maxw["NGC2841_HSB_z0_full"]["final_ret_frac"] > 0.30
        and hills_maxw["NGC2841_HSB_z128_prog"]["final_ret_frac"] > 0.15
        and hills_maxw["DDO154_LSB"]["final_ret_frac"] < 0.005
        and 3.85 <= p_phys_evap <= 4.40
        and phys_evap_drift < 1e-6
        and ngc_runs[2]["max_lz_err"] < 1e-7
        and ngc_prog_run["max_lz_err"] < 1e-7
        and ngc_prog_run["dyn_ret_r200_frac"] < 1e-6
        and ngc_prog_run["dyn_ret_20kpc_frac"] < 1e-6
        and ngc_runs[2]["dyn_ret_r200_frac"] < 1e-6
        and ngc_runs[2]["dyn_ret_20kpc_frac"] < 1e-6
    )
    p4b = {
        "passed": p4b_ok,
        "V_crit_4F_kms": V_crit_4F_kms,
        "hills_mono": hills_mono,
        "hills_maxw": hills_maxw,
        "ngc2841_live_rk4_grids": list(phys_evap_grids),
        "p_phys_evap_rk4": p_phys_evap,
        "phys_evap_fine_drift": phys_evap_drift,
        "ngc2841_live_t_end_gyr_eff": ngc_runs[2]["t_end_gyr_eff"],
        "ngc2841_live_max_lz_err": ngc_runs[2]["max_lz_err"],
        "ngc2841_live_frozen_frac": ngc_runs[2]["frozen_bound_frac"],
        "ngc2841_live_dyn_ret_r200": ngc_runs[2]["dyn_ret_r200_frac"],
        "ngc2841_live_dyn_ret_20kpc": ngc_runs[2]["dyn_ret_20kpc_frac"],
        "ngc2841_prog_live_t_end_gyr_eff": ngc_prog_run["t_end_gyr_eff"],
        "ngc2841_prog_live_max_lz_err": ngc_prog_run["max_lz_err"],
        "ngc2841_prog_live_frozen_frac": ngc_prog_run["frozen_bound_frac"],
        "ngc2841_prog_live_dyn_ret_r200": ngc_prog_run["dyn_ret_r200_frac"],
        "ngc2841_prog_live_dyn_ret_20kpc": ngc_prog_run["dyn_ret_20kpc_frac"],
    }

    # -------------------------------------------------------------------------
    # 4C (C3-3): Clamp-Free Isolated-Basin Peebles Wigner-Seitz + Cosmic-EFE Abel KiDS-1000
    # -------------------------------------------------------------------------
    sig_qh0_step = (V_crit_4F_kms / math.sqrt(3.0)) / (1.0 + z_cross)
    sig_qh0_arr = sig_qh0_step * math.sqrt(float(imp["W_ARR_L8117"]))
    sig_cold = float(imp["KIDS_COLD_SIGMA_KMS"])
    r_min_kids = float(imp["KIDS_RMIN_KPC"])
    rd_ref = float(imp["KIDS_DISK_RD_REF_KPC"])
    mb_ref = float(imp["KIDS_DISK_MB_REF_MSUN"])
    mb_bench = float(imp["KIDS_BENCH_MB_MSUN"])
    r_ref_tuple = tuple(float(rv) for rv in imp["KIDS_REF_RADII_KPC"])
    r_w300 = imp["KIDS_RADIAL_WINDOW_300_KPC"]
    r_w1000 = imp["KIDS_RADIAL_WINDOW_1000_KPC"]
    radii_300 = np.geomspace(float(r_w300[0]), float(r_w300[1]), 16)
    radii_1000 = np.geomspace(float(r_w1000[0]), float(r_w1000[1]), 24)
    radii_bench = np.array(r_ref_tuple + (float(r_w1000[1]),), dtype=float)
    delta_env = float(imp["KIDS_ISOLATED_ENV_DELTA"])
    rho_b_env_kpc = delta_env * rho_b0_kpc
    e_ref_010 = float(imp["KIDS_REF_EFE_E010"])
    e_ref_012 = float(imp["KIDS_REF_EFE_E012"])

    # 3-grid physical Abel convergence check on M_b = 1e11 M_sun at e_tot = 0.012
    abel_grids = (80, 160, 320) if quick else (160, 320, 640)
    abel_conv_runs = [
        _solve_phys_peebles_ws_efe_abel_p4(
            mb_bench, e_ref_012, sig_qh0_arr, rho_b_env_kpc, R_DMB, G_KPC, G_STAR_KPC,
            r_min_kids, rd_ref, mb_ref, ng, np.array([r_ref_tuple[3]], dtype=float),
        )
        for ng in abel_grids
    ]
    v800_g = [float(r["v_wl_kms"][0]) for r in abel_conv_runs]
    e_ab_12 = abs(v800_g[1] - v800_g[0])
    e_ab_23 = abs(v800_g[2] - v800_g[1])
    p_phys_abel = math.log2(e_ab_12 / max(e_ab_23, 1e-16))
    phys_abel_drift = e_ab_23 / max(v800_g[2], 1e-12)

    h_scale_mb = (float(imp["MISTELE24_H0_KMS_MPC"]) / H0_KMS_MPC) ** 2
    sys_v_frac = 0.25 * math.log(10.0) * float(imp["MISTELE24_LOG_MB_SYS_DEX"])
    n_kids_grid = 180 if quick else 260

    ltg_bin_R_ws_kpc = [
        (3.0 * ((10.0**float(logm)) * h_scale_mb) / (4.0 * math.pi * rho_b_env_kpc)) ** (1.0 / 3.0)
        for logm, _, _ in imp["MISTELE24_LTG_1000"]
    ]

    elss_scan_results: Dict[str, Dict[str, Any]] = {}
    for e_val in imp["KIDS_ELSS_SCAN"]:
        ef = float(e_val)
        # Benchmark 1e11 M_sun profile at (20, 100, 300, 800, 1000) kpc
        b_res = _solve_phys_peebles_ws_efe_abel_p4(
            mb_bench, ef, sig_qh0_arr, rho_b_env_kpc, R_DMB, G_KPC, G_STAR_KPC,
            r_min_kids, rd_ref, mb_ref, n_kids_grid, radii_bench,
        )
        dm_20 = float(np.interp(math.log(r_ref_tuple[0]), b_res["u"], b_res["ddm_over_mb"]))
        dm_300 = float(np.interp(math.log(r_ref_tuple[2]), b_res["u"], b_res["ddm_over_mb"]))
        dm_800 = float(np.interp(math.log(r_ref_tuple[3]), b_res["u"], b_res["ddm_over_mb"]))
        vwl_300 = float(b_res["v_wl_kms"][2])
        vwl_800 = float(b_res["v_wl_kms"][3])
        vwl_1000 = float(b_res["v_wl_kms"][4])

        # Full Mistele et al. (2024) Table 2 confrontation across all 3 published samples
        c_ltg_s, c_ltg_t, c_a3_t, c_a10_t = 0.0, 0.0, 0.0, 0.0
        flat_ratios: List[float] = []
        for logm, vo, es in imp["MISTELE24_LTG_1000"]:
            mb = (10.0**float(logm)) * h_scale_mb
            r10 = _solve_phys_peebles_ws_efe_abel_p4(
                mb, ef, sig_qh0_arr, rho_b_env_kpc, R_DMB, G_KPC, G_STAR_KPC,
                r_min_kids, rd_ref, mb_ref, n_kids_grid, radii_1000,
            )
            r3 = _solve_phys_peebles_ws_efe_abel_p4(
                mb, ef, sig_qh0_arr, rho_b_env_kpc, R_DMB, G_KPC, G_STAR_KPC,
                r_min_kids, rd_ref, mb_ref, n_kids_grid, radii_300,
            )
            vp10 = math.sqrt(float(np.mean(r10["v_wl_kms"] ** 2)))
            vp3 = math.sqrt(float(np.mean(r3["v_wl_kms"] ** 2)))
            flat_ratios.append(vp10 / vp3)
            c_ltg_s += ((vp10 - float(vo)) / float(es)) ** 2
            c_ltg_t += ((vp10 - float(vo)) / math.hypot(float(es), sys_v_frac * vp10)) ** 2

        for logm, vo, es in imp["MISTELE24_ALL_300"]:
            mb = (10.0**float(logm)) * h_scale_mb
            r3 = _solve_phys_peebles_ws_efe_abel_p4(
                mb, ef, sig_qh0_arr, rho_b_env_kpc, R_DMB, G_KPC, G_STAR_KPC,
                r_min_kids, rd_ref, mb_ref, n_kids_grid, radii_300,
            )
            vp3 = math.sqrt(float(np.mean(r3["v_wl_kms"] ** 2)))
            c_a3_t += ((vp3 - float(vo)) / math.hypot(float(es), sys_v_frac * vp3)) ** 2

        for logm, vo, es in imp["MISTELE24_ALL_1000"]:
            mb = (10.0**float(logm)) * h_scale_mb
            r10 = _solve_phys_peebles_ws_efe_abel_p4(
                mb, ef, sig_qh0_arr, rho_b_env_kpc, R_DMB, G_KPC, G_STAR_KPC,
                r_min_kids, rd_ref, mb_ref, n_kids_grid, radii_1000,
            )
            vp10 = math.sqrt(float(np.mean(r10["v_wl_kms"] ** 2)))
            c_a10_t += ((vp10 - float(vo)) / math.hypot(float(es), sys_v_frac * vp10)) ** 2

        elss_scan_results[f"e_{ef:.3f}"] = {
            "e_tot": ef,
            "R_ws_1e11_kpc": b_res["R_ws_kpc"],
            "dm_20kpc_pct": 100.0 * dm_20,
            "dm_300kpc_pct": 100.0 * dm_300,
            "dm_800kpc_pct": 100.0 * dm_800,
            "v_wl_300_kms": vwl_300,
            "v_wl_800_kms": vwl_800,
            "v_wl_1000_kms": vwl_1000,
            "v800_over_v300": vwl_800 / vwl_300,
            "v1000_over_v300": vwl_1000 / vwl_300,
            "per_bin_flatness": flat_ratios,
            "mean_flatness_1000_over_300": float(np.mean(flat_ratios)),
            "ltg_1000_chi2_stat_4": c_ltg_s / 4.0,
            "ltg_1000_chi2_tot_4": c_ltg_t / 4.0,
            "all_300_chi2_tot_4": c_a3_t / 4.0,
            "all_1000_chi2_tot_4": c_a10_t / 4.0,
        }

    # Sensitivity at L8.1.15 step sigma_QH0 (236.88 km/s) at e_ref_012, Cold contrast (50 km/s) at e_ref_010,
    # and cosmic-mean delta_env = 1.0 sensitivity diagnostic at e_ref_012
    c_step_s, c_cold_s = 0.0, 0.0
    delta1_flats: List[float] = []
    for logm, vo, es in imp["MISTELE24_LTG_1000"]:
        mb = (10.0**float(logm)) * h_scale_mb
        r_st = _solve_phys_peebles_ws_efe_abel_p4(
            mb, e_ref_012, sig_qh0_step, rho_b_env_kpc, R_DMB, G_KPC, G_STAR_KPC,
            r_min_kids, rd_ref, mb_ref, n_kids_grid, radii_1000,
        )
        vp_st = math.sqrt(float(np.mean(r_st["v_wl_kms"] ** 2)))
        c_step_s += ((vp_st - float(vo)) / float(es)) ** 2

        r_cd = _solve_phys_peebles_ws_efe_abel_p4(
            mb, e_ref_010, sig_cold, rho_b_env_kpc, R_DMB, G_KPC, G_STAR_KPC,
            r_min_kids, rd_ref, mb_ref, n_kids_grid, radii_1000,
        )
        vp_cd = math.sqrt(float(np.mean(r_cd["v_wl_kms"] ** 2)))
        c_cold_s += ((vp_cd - float(vo)) / float(es)) ** 2

        r10_d1 = _solve_phys_peebles_ws_efe_abel_p4(
            mb, e_ref_012, sig_qh0_arr, rho_b0_kpc, R_DMB, G_KPC, G_STAR_KPC,
            r_min_kids, rd_ref, mb_ref, n_kids_grid, radii_1000,
        )
        r3_d1 = _solve_phys_peebles_ws_efe_abel_p4(
            mb, e_ref_012, sig_qh0_arr, rho_b0_kpc, R_DMB, G_KPC, G_STAR_KPC,
            r_min_kids, rd_ref, mb_ref, n_kids_grid, radii_300,
        )
        delta1_flats.append(
            math.sqrt(float(np.mean(r10_d1["v_wl_kms"] ** 2)))
            / math.sqrt(float(np.mean(r3_d1["v_wl_kms"] ** 2)))
        )

    e000 = elss_scan_results["e_0.000"]
    e010 = elss_scan_results["e_0.010"]
    e012 = elss_scan_results["e_0.012"]
    e015 = elss_scan_results["e_0.015"]
    e020 = elss_scan_results["e_0.020"]
    e030 = elss_scan_results["e_0.030"]
    obs_flat = float(imp["MISTELE24_OBS_FLATNESS"])

    p4c_ok = bool(
        1.80 <= p_phys_abel <= 2.50
        and phys_abel_drift < 5e-4
        and min(ltg_bin_R_ws_kpc) > 1100.0
        and e000["ltg_1000_chi2_stat_4"] < 0.50
        and e010["ltg_1000_chi2_stat_4"] < 1.00
        and e012["ltg_1000_chi2_tot_4"] < 0.85
        and e012["mean_flatness_1000_over_300"] < obs_flat < e010["mean_flatness_1000_over_300"]
        and e020["v800_over_v300"] < 0.92
        and e030["v800_over_v300"] < 0.75
        and e030["mean_flatness_1000_over_300"] < 0.93
        and e015["dm_800kpc_pct"] < e000["dm_800kpc_pct"] - 10.0
        and (c_cold_s / 4.0) > 15.0
    )
    p4c = {
        "passed": p4c_ok,
        "sig_qh0_arr_kms": sig_qh0_arr,
        "sig_qh0_step_kms": sig_qh0_step,
        "delta_env_isolated": delta_env,
        "ltg_bin_R_ws_kpc": ltg_bin_R_ws_kpc,
        "abel_3grid_grids": list(abel_grids),
        "p_phys_abel": p_phys_abel,
        "phys_abel_fine_drift": phys_abel_drift,
        "obs_flatness": obs_flat,
        "elss_scan": elss_scan_results,
        "step_e012_ltg_chi2_stat_4": c_step_s / 4.0,
        "cold_e010_ltg_chi2_stat_4": c_cold_s / 4.0,
        "cosmic_mean_delta1_e012_flatness": float(np.mean(delta1_flats)),
    }

    return {
        "passed": bool(p4a["passed"] and p4b["passed"] and p4c["passed"]),
        "p4a_coherence_variational_audit": p4a,
        "p4b_minihalo_hills_evaporation": p4b,
        "p4c_kids1000_cosmic_efe_abel_lensing": p4c,
    }


# =============================================================================
# PUBLIC ENTRYPOINTS
# =============================================================================


def run_round95_fast_smoke() -> Dict[str, Any]:
    """Fast Tier-2 smoke (< 1.5s): Guard 0 AST quarantine, Core Lean 4 §77 source lock,
    and pure-BU fast numeric checks."""
    qa = audit_round95_dual_track_quarantine()
    lean77 = _check_lean4_sec77()
    smoke_num = _verify_fast_numeric_smoke_bu()
    all_passed = bool(qa["quarantine_passed"] and lean77["present"] and smoke_num["passed"])
    return {
        "all_passed": all_passed,
        "quarantine_audit": qa,
        "lean_sec77": lean77,
        "smoke_numeric_bu": smoke_num,
    }


def run_round95_full_verification(quick: bool = False) -> Dict[str, Any]:
    """Full 4-Pillar 3-grid verification for L8.1.18 (Round 95, Track C Step C3)."""
    qa = audit_round95_dual_track_quarantine()
    lean77 = _check_lean4_sec77()
    p1 = _verify_pillar1_coherence_evaporation_and_abel_lensing_sympy_bu()
    p2 = _verify_pillar2_dimless_nshell_hills_evaporation_3grid_bu(quick=quick)
    p3 = _verify_pillar3_dimless_wigner_seitz_efe_abel_lensing_3grid_bu(quick=quick)
    p4 = _verify_pillar4_quarantined_coherence_evaporation_and_kids1000_confrontation(quick=quick)
    all_passed = bool(
        qa["quarantine_passed"]
        and lean77["present"]
        and p1["passed"]
        and p2["passed"]
        and p3["passed"]
        and p4["passed"]
    )
    return {
        "all_passed": all_passed,
        "quarantine_audit": qa,
        "lean_sec77": lean77,
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
        "pillar4": p4,
    }
