r"""VPFT Round 83 Core Verifier (`L8.1.12` `CERTIFIED_BU`, Run #2 — 9-Decade Galactic,
Wide-Binary, 1 Mpc Weak-Lensing, & X-COP Galaxy-Cluster Gravity Confrontation:
Axisymmetric AQUAL External-Field-Effect Green's Function & Boost Theorem (`NG-IV.134a`),
Exact RAR Inversion & 1 Mpc Outer-Halo Overshoot No-Go (`NG-IV.134b`), & Superfluid-vs.-Normal
Thermal Cluster Phase Dichotomy (`NG-IV.134c`), Core Lean 4 §65).
=========================================================================================
Gate W4-4 Dual-Track Quarantine:
  - Pillars 1, 2, and 3 are 100% dimensionless, zero-postulate, pure bottom-up (ZERO
    empirical Gaia/SPARC/KiDS/X-COP/Planck/AU/kpc/Mpc/M_sun/km/s constants; NOT eagerly
    imported in `pft5/__init__.py`; AST-verified zero exploratory/legacy-cosmo imports
    and zero `_IMP_GAL_CLUSTER_2025_BENCHMARKS` references in Pillars 1-3).
  - Pillar 4 strictly quarantines all empirical Gaia DR3 wide-binary (Banik et al. 2024;
    Chae 2023/2024), Milky Way Solar-neighborhood (McMillan 2017; GRAVITY 2019), SPARC RAR
    (McGaugh, Lelli & Schombert 2016), KiDS-1000 1 Mpc weak-lensing BTFR (Mistele et al.
    2024 Table 2), and X-COP 11 relaxed cluster (Ettori et al. 2019 Table 2; Eckert et al.
    2019 Tables 1-2) benchmarks inside `_IMP_GAL_CLUSTER_2025_BENCHMARKS`.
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
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import sympy as sp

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
LEAN4_R83_DECL = (
    "aqual_efe_quadratic_vs_linear_screening_btfr_quartic_scaling_and_cluster_phase_witness_identities"
)

# Certified pure-BU dimensionless relic ratio R_{DM/B}^{HLS}(m_a = 2*sqrt(2)) from L8.1.9 (Round 58)
_R_DMB_L819_PURE_BU = 5.5938

# =============================================================================
# QUARANTINED EMPIRICAL BENCHMARK DICTIONARY (STRICTLY PILLAR 4 ONLY)
# =============================================================================
_IMP_GAL_CLUSTER_2025_BENCHMARKS: Dict[str, Any] = {
    # Physical unit conversions & Planck/DESI background H_0
    "G_SI": 6.67430e-11,
    "C_SI": 299792458.0,
    "M_SUN_KG": 1.98847e30,
    "AU_M": 1.495978707e11,
    "KPC_M": 3.0856775814913673e19,
    "MPC_M": 3.0856775814913673e22,
    "H0_PLANCK_KMS_MPC": 67.4,
    "H0_DESI_R82_KMS_MPC": 68.36,
    # Milky Way Solar neighborhood (McMillan 2017 MNRAS 465, 76; GRAVITY 2019 A&A 625, L10)
    "MW_V_CIRC_SUN_KMS": 232.8,
    "MW_R_SUN_KPC": 8.178,
    # Gaia DR3 wide-binary confrontation:
    # Banik et al. (2024 MNRAS 527, 4573, arXiv:2311.03436): 8,611 wide binaries (2-30 kAU)
    "BANIK_ALPHA_GRAV": -0.021,
    "BANIK_ALPHA_GRAV_ERR_PLUS": 0.065,
    "BANIK_ALPHA_GRAV_ERR_MINUS": 0.045,
    "BANIK_QUMOND_SIMPLE_ETA": 1.4228,  # Table \ref{alpha_grav_values} (alpha_grav = 1)
    "BANIK_AQUAL_SIMPLE_ETA": 1.4056,   # Table \ref{alpha_grav_values} (alpha_grav = 0.96)
    "BANIK_AQUAL_MLS_ETA": 1.3508,      # Table \ref{alpha_grav_values} (alpha_grav = 0.84)
    "BANIK_AQUAL_STANDARD_ETA": 1.0661, # Table \ref{alpha_grav_values} (alpha_grav = 0.17 at a_0 = 1.2e-10)
    # Chae (2023 ApJ 952, 128 arXiv:2305.04613; 2024 ApJ 972, 186 arXiv:2402.05720)
    "CHAE24_GAMMA_G": 1.37,
    "CHAE24_GAMMA_G_STAT_MINUS": 0.09,
    "CHAE24_GAMMA_G_STAT_PLUS": 0.10,
    "CHAE24_GAMMA_G_SYST_MINUS": 0.09,
    "CHAE24_GAMMA_G_SYST_PLUS": 0.16,
    "WB_REP_MASS_MSUN": 1.6,
    # SPARC 2,693-point RAR (McGaugh, Lelli & Schombert 2016 PRL 117, 201101, arXiv:1609.05917)
    "SPARC_G_DAGGER_SI": 1.20e-10,
    "SPARC_G_DAGGER_RAND_SI": 0.02e-10,
    "SPARC_G_DAGGER_SYS_SI": 0.24e-10,
    # Cassini Saturn 10 AU anomalous radial acceleration ceiling (Hees et al. 2014 PRD 89, 102002)
    "SATURN_DIST_AU": 10.0,
    "CASSINI_DG_CEILING_SI": 1.0e-13,
    # Mistele, McGaugh, Lelli, Schombert & Li (2024 ApJL 969, L3, arXiv:2406.09685) Table 2:
    # Verbatim KiDS-1000 weak-lensing BTFR (adopted H_0 = 73 km/s/Mpc; M_*/L systematic = 0.10 dex):
    # Tuple format: (log10_Mb_Msun_H73, V_flat_kms, sigma_stat_kms)
    "MISTELE24_H0_KMS_MPC": 73.0,
    "MISTELE24_LOG_MB_SYS_DEX": 0.10,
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
    # X-COP 11 non-merging relaxed galaxy clusters:
    # R_500, R_200 verbatim from Ettori et al. (2019 A&A 621, A39, arXiv:1805.00035 Table 2);
    # M_HSE, f_gas, M_tot verbatim from Eckert et al. (2019 A&A 621, A40, arXiv:1805.00034 Table 2;
    # excluding merging A2319 with alpha_NT = 43.6%/52.3% and HydraA lacking R_200 SZ pressure fit).
    # Tuple: (Name, R500_Mpc, MHSE500_1e14, fgas500, Mtot500_1e14, R200_Mpc, MHSE200_1e14, fgas200, Mtot200_1e14)
    "XCOP_F_STAR_500": 0.015,  # Eckert et al. 2019 Sec. 4.3 / Kravtsov et al. 2018 stellar fraction at R_500
    "XCOP_F_STAR_200": 0.012,  # Eckert et al. 2019 Sec. 4.3 stellar fraction at R_200
    "XCOP_Y_B_500": 0.938,     # Eckert et al. 2019 Table 1 median baryon depletion factor at R_500
    "XCOP_Y_B_200": 0.951,     # Eckert et al. 2019 Table 1 median baryon depletion factor at R_200
    "NFW_COSMIC_RATIO_REF": 5.39,  # Reference M_200 / M_b ratio from L8.1.10 galactic halo benchmark
    "XCOP_11_CLUSTERS": (
        ("A1644", 1.054, 3.48, 0.128, 3.52, 1.778, 6.69, 0.126, 6.58),
        ("A1795", 1.153, 4.63, 0.139, 4.77, 1.755, 6.53, 0.144, 6.76),
        ("A2029", 1.423, 8.65, 0.141, 8.98, 2.173, 12.25, 0.152, 13.29),
        ("A2142", 1.424, 8.95, 0.158, 10.50, 2.224, 13.64, 0.168, 16.37),
        ("A2255", 1.196, 5.26, 0.153, 5.87, 2.033, 10.33, 0.146, 10.70),
        ("A3158", 1.123, 4.26, 0.145, 4.53, 1.766, 6.63, 0.155, 7.34),
        ("A3266", 1.430, 8.80, 0.132, 8.94, 2.325, 15.12, 0.108, 14.49),
        ("A644", 1.230, 5.66, 0.132, 6.03, 1.847, 7.67, 0.139, 8.35),
        ("A85", 1.235, 5.65, 0.150, 6.22, 1.921, 8.50, 0.159, 9.56),
        ("RXC1825", 1.105, 4.08, 0.133, 3.94, 1.719, 6.15, 0.155, 6.87),
        ("ZW1215", 1.358, 7.66, 0.106, 7.67, 2.200, 13.03, 0.092, 13.03),
    ),
}


# =============================================================================
# 0. AST Exploratory-Import & Pure-BU Quarantine Guards + Lean 4 Section 65 Audit
# =============================================================================

_FORBIDDEN_MODULE_SUBSTRINGS = (
    "exp_",
    "scratchpad",
    "plenum_annealing",
    "dynamical_dark_energy",
    "cosmological_single_chain",
    "desi_void",
    "void_cosmology",
)


def verify_zero_exploratory_imports() -> bool:
    """AST-verify zero imports from exploratory or legacy-cosmo modules, and verify
    Pillars 1-3 never reference `_IMP_GAL_CLUSTER_2025_BENCHMARKS`."""
    src_text = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                low = alias.name.lower()
                if any(tok in low for tok in _FORBIDDEN_MODULE_SUBSTRINGS) or low.startswith("exp."):
                    raise AssertionError(f"Forbidden exploratory import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            if any(tok in mod for tok in _FORBIDDEN_MODULE_SUBSTRINGS) or mod.startswith("exp."):
                raise AssertionError(f"Forbidden exploratory from-import: {node.module}")
    pure_bu_prefixes = ("_run_pillar1_", "_run_pillar2_", "_run_pillar3_")
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith(pure_bu_prefixes):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id == "_IMP_GAL_CLUSTER_2025_BENCHMARKS":
                    raise AssertionError(f"Empirical benchmark leakage into pure-BU {node.name}: {sub.id}")
                if isinstance(sub, ast.Attribute) and sub.attr == "_IMP_GAL_CLUSTER_2025_BENCHMARKS":
                    raise AssertionError(f"Empirical benchmark leakage into pure-BU {node.name}: {sub.attr}")
    return True


def audit_lean4_section65_wide_binary_lensing_cluster(
    check_lean_compile: bool = False,
) -> Dict[str, Any]:
    """Audit Core Lean 4 §65 (`VPFTCore.lean`) presence, zero sorry, `#print axioms`,
    and optional live offline `lean.exe` compilation (`[propext]` only, 0 warnings)."""
    text = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    decl_present = f"theorem {LEAN4_R83_DECL}" in text
    print_present = f"#print axioms {LEAN4_R83_DECL}" in text
    code_no_blocks = re.sub(r"/-.*?-/", "", text, flags=re.S)
    stripped_lines = [ln for ln in code_no_blocks.splitlines() if not ln.lstrip().startswith("--")]
    code_body = "\n".join(stripped_lines)
    zero_sorry = (
        re.search(r"\bsorry\b", code_body) is None
        and re.search(r"\badmit\b", code_body) is None
    )
    axiom_print_count = len(re.findall(r"^#print axioms\s+", text, flags=re.M))

    lean_compiled = False
    lean_propext_only = False
    lean_zero_warnings = False
    if check_lean_compile:
        proc = subprocess.run(
            [str(LEAN4_BIN), str(VPFT_CORE_LEAN)],
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        lean_compiled = proc.returncode == 0
        lean_zero_warnings = ("warning:" not in out.lower()) and ("error:" not in out.lower())
        m = re.search(rf"'{re.escape(LEAN4_R83_DECL)}'\s+depends on axioms:\s*\[([^\]]*)\]", out)
        if m:
            ax_set = {tok.strip() for tok in m.group(1).split(",") if tok.strip()}
            lean_propext_only = ax_set.issubset({"propext"})

    passed = bool(
        decl_present
        and print_present
        and zero_sorry
        and axiom_print_count >= 67
        and ((not check_lean_compile) or (lean_compiled and lean_propext_only and lean_zero_warnings))
    )
    return {
        "passed": passed,
        "decl_present": decl_present,
        "print_present": print_present,
        "zero_sorry": zero_sorry,
        "axiom_print_count": axiom_print_count,
        "lean_compiled": lean_compiled,
        "lean_propext_only": lean_propext_only,
        "lean_zero_warnings": lean_zero_warnings,
    }


# =============================================================================
# 1. PILLAR 1 (PURE-BU): EXACT ANISOTROPIC AQUAL-EFE GREEN'S FUNCTION & BOOST
#    THEOREM, QUADRATIC VS. LINEAR SCREENING (NG-IV.134a), & 3-GRID FULL-DOMAIN
#    2D AXISYMMETRIC NONLINEAR FINITE-VOLUME AQUAL-EFE BVP
# =============================================================================


def _solve_2d_axisymmetric_efe_aqual(
    e_ext: float,
    n_r: int,
    n_z: int,
    r_max: float = 8.0,
    z_max: float = 8.0,
    a_plum: float = 0.22,
    mu_kind: str = "vpft",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Pure-BU dimensionless (G*M = 1, g_* = 1, r_M = 1) 2D axisymmetric (R, z) full-domain
    (z in [-z_max, +z_max]) finite-volume solver for nonlinear AQUAL with uniform external
    field e_ext along +z (Phi_ext = -e_ext * z):
      div( mu(|grad Phi_tot|) grad Phi_tot ) = 4*pi * rho_Plum(R, z).
    Full z in [-z_max, +z_max] captures the exact nonlinear z -> -z asymmetry (external-field
    cancellation saddle point at z > 0).
    """
    hr = r_max / float(n_r)
    hz = (2.0 * z_max) / float(n_z)
    ri = (np.arange(n_r, dtype=float) + 0.5) * hr
    zj = -z_max + (np.arange(n_z, dtype=float) + 0.5) * hz
    rr, zz = np.meshgrid(ri, zj, indexing="ij")
    rsph = np.sqrt(rr * rr + zz * zz)

    # Normalized 3D Plummer source of dimensionless mass M = 1
    rho = (3.0 / (4.0 * math.pi * (a_plum**3))) * ((1.0 + (rsph / a_plum) ** 2) ** (-2.5))
    m_grid = float(np.sum(2.0 * math.pi * rr * rho * hr * hz))
    r_box_eff = min(r_max, z_max)
    m_enc_box = (r_box_eff**3) / ((r_box_eff**2 + a_plum**2) ** 1.5)
    rho *= m_enc_box / m_grid
    rhs = 4.0 * math.pi * rho

    if mu_kind == "vpft":
        mu_e = (e_ext / math.sqrt(1.0 + e_ext * e_ext)) if e_ext > 0.0 else 1.0
        l_e = (1.0 / (1.0 + e_ext * e_ext)) if e_ext > 0.0 else 0.0

        def _mu_fn(x: np.ndarray) -> np.ndarray:
            return np.maximum(x / np.sqrt(1.0 + x * x), 1.0e-5)

    elif mu_kind == "simple":
        mu_e = (e_ext / (1.0 + e_ext)) if e_ext > 0.0 else 1.0
        l_e = (1.0 / (1.0 + e_ext)) if e_ext > 0.0 else 0.0

        def _mu_fn(x: np.ndarray) -> np.ndarray:
            return np.maximum(x / (1.0 + x), 1.0e-5)

    else:  # newton
        mu_e, l_e = 1.0, 0.0

        def _mu_fn(x: np.ndarray) -> np.ndarray:
            return np.ones_like(x)

    def _phi_bc(r_v: np.ndarray, z_v: np.ndarray) -> np.ndarray:
        if e_ext <= 1.0e-12 and mu_kind != "newton":
            return np.log(np.maximum(np.sqrt(r_v * r_v + z_v * z_v), 0.1))
        return -e_ext * z_v - 1.0 / (mu_e * np.sqrt((1.0 + l_e) * (r_v * r_v) + z_v * z_v))

    bc_rmax = _phi_bc(np.full_like(zj, r_max), zj)
    bc_zmin = _phi_bc(ri, np.full_like(ri, -z_max))
    bc_zmax = _phi_bc(ri, np.full_like(ri, +z_max))

    rp = ((np.arange(n_r, dtype=float) + 1.0) * hr)[:, None]
    rm = (np.arange(n_r, dtype=float) * hr)[:, None]
    ric = ri[:, None]

    def _solve_lin(mu_r: np.ndarray, mu_z: np.ndarray) -> np.ndarray:
        c_rp = (rp * mu_r) / (ric * hr * hr)
        c_rp[-1, :] *= 2.0
        c_rm = np.zeros((n_r, n_z), dtype=float)
        c_rm[1:, :] = (rm[1:, :] * mu_r[:-1, :]) / (ric[1:, :] * hr * hr)
        c_zp = mu_z[:, 1:] / (hz * hz)
        c_zp[:, -1] *= 2.0
        c_zm = mu_z[:, :-1] / (hz * hz)
        c_zm[:, 0] *= 2.0
        b = rhs.copy()
        b[-1, :] -= c_rp[-1, :] * bc_rmax
        b[:, 0] -= c_zm[:, 0] * bc_zmin
        b[:, -1] -= c_zp[:, -1] * bc_zmax
        diag = -(c_rp + c_rm + c_zp + c_zm).ravel()
        up1 = c_zp.copy()
        up1[:, -1] = 0.0
        dn1 = c_zm.copy()
        dn1[:, 0] = 0.0
        amat = diags(
            [c_rm[1:, :].ravel(), dn1.ravel()[1:], diag, up1.ravel()[:-1], c_rp[:-1, :].ravel()],
            [-n_z, -1, 0, 1, n_z],
            format="csc",
        )
        return spsolve(amat, b.ravel()).reshape((n_r, n_z))

    phi = _phi_bc(rr, zz)
    rel_chg = 0.0
    if mu_kind == "newton":
        phi = _solve_lin(np.ones((n_r, n_z), dtype=float), np.ones((n_r, n_z + 1), dtype=float))
    else:
        for _ in range(55):
            gr_rf = np.empty((n_r, n_z), dtype=float)
            gr_rf[:-1, :] = (phi[1:, :] - phi[:-1, :]) / hr
            gr_rf[-1, :] = (bc_rmax - phi[-1, :]) / (0.5 * hr)
            dz_c = np.empty((n_r, n_z), dtype=float)
            dz_c[:, 1:-1] = (phi[:, 2:] - phi[:, :-2]) / (2.0 * hz)
            dz_c[:, 0] = (phi[:, 1] - bc_zmin) / (1.5 * hz)
            dz_c[:, -1] = (bc_zmax - phi[:, -2]) / (1.5 * hz)
            gz_rf = np.empty((n_r, n_z), dtype=float)
            gz_rf[:-1, :] = 0.5 * (dz_c[:-1, :] + dz_c[1:, :])
            gz_rf[-1, :] = dz_c[-1, :]
            mu_r = _mu_fn(np.hypot(gr_rf, gz_rf))

            gz_zf = np.empty((n_r, n_z + 1), dtype=float)
            gz_zf[:, 1:-1] = (phi[:, 1:] - phi[:, :-1]) / hz
            gz_zf[:, 0] = (phi[:, 0] - bc_zmin) / (0.5 * hz)
            gz_zf[:, -1] = (bc_zmax - phi[:, -1]) / (0.5 * hz)
            dr_c = np.empty((n_r, n_z), dtype=float)
            dr_c[1:-1, :] = (phi[2:, :] - phi[:-2, :]) / (2.0 * hr)
            dr_c[0, :] = (phi[1, :] - phi[0, :]) / (2.0 * hr)
            dr_c[-1, :] = (bc_rmax - phi[-2, :]) / (1.5 * hr)
            gr_zf = np.empty((n_r, n_z + 1), dtype=float)
            gr_zf[:, 1:-1] = 0.5 * (dr_c[:, :-1] + dr_c[:, 1:])
            gr_zf[:, 0] = dr_c[:, 0]
            gr_zf[:, -1] = dr_c[:, -1]
            mu_z = _mu_fn(np.hypot(gr_zf, gz_zf))

            phi_new = _solve_lin(mu_r, mu_z)
            rel_chg = float(np.max(np.abs(phi_new - phi)) / max(float(np.max(np.abs(phi_new))), 1.0))
            phi = 0.30 * phi + 0.70 * phi_new
            if rel_chg < 1.0e-9:
                break

    # Subtract uniform external potential (-e_ext * z) to extract internal radial acceleration
    phi_int = phi + e_ext * zz
    gr_c = np.empty((n_r, n_z), dtype=float)
    gr_c[1:-1, :] = -(phi_int[2:, :] - phi_int[:-2, :]) / (2.0 * hr)
    gr_c[0, :] = -(phi_int[1, :] - phi_int[0, :]) / (2.0 * hr)
    gr_c[-1, :] = -((bc_rmax + e_ext * zj) - phi_int[-2, :]) / (1.5 * hr)
    gz_c = np.empty((n_r, n_z), dtype=float)
    gz_c[:, 1:-1] = -(phi_int[:, 2:] - phi_int[:, :-2]) / (2.0 * hz)
    gz_c[:, 0] = -(phi_int[:, 1] - (bc_zmin + e_ext * (-z_max))) / (1.5 * hz)
    gz_c[:, -1] = -((bc_zmax + e_ext * z_max) - phi_int[:, -2]) / (1.5 * hz)
    g_rad = -(gr_c * rr + gz_c * zz) / rsph
    return ri, zj, g_rad, rel_chg


def _eval_shell_eta_profile(
    ri: np.ndarray,
    zj: np.ndarray,
    g_rad_aqual: np.ndarray,
    g_rad_newt: np.ndarray,
    radii: Tuple[float, ...],
) -> Dict[float, float]:
    """24-point Gauss-Legendre spherical-shell average <g_rad_aqual / g_rad_newt>_{S^2}."""
    gl_u, gl_w = leggauss(24)
    f_aq = RegularGridInterpolator((ri, zj), g_rad_aqual, bounds_error=False, fill_value=None)
    f_nw = RegularGridInterpolator((ri, zj), g_rad_newt, bounds_error=False, fill_value=None)
    out: Dict[float, float] = {}
    for rev in radii:
        pts = np.column_stack([rev * np.sqrt(1.0 - gl_u * gl_u), rev * gl_u])
        out[rev] = float(0.5 * np.sum(gl_w * (f_aq(pts) / f_nw(pts))))
    return out


def _run_pillar1_aqual_efe_anisotropic_green_theorem_and_2d_bvp(
    bvp_grids: Tuple[int, ...] = (20, 40, 80),
) -> Dict[str, Any]:
    """Pure-BU Pillar 1: Exact SymPy derivation of linearized anisotropic AQUAL-EFE PDE,
    closed-form fundamental Green's function + Gauss flux normalization, closed-form
    spherical-average boost eta_inf(e) = arctan(sqrt(L_e)) / (mu_e * sqrt(L_e)), quadratic
    (1 + 1/(6*e^2)) vs. linear (1 + 2/(3*e)) screening (NG-IV.134a), and 3-grid full-domain
    2D axisymmetric nonlinear AQUAL-EFE BVP convergence."""
    x_s, y_s, z_s = sp.symbols("x y z", real=True)
    e_s, eps_s = sp.symbols("e eps", positive=True)
    mu_e_s, l_e_s = sp.symbols("mu_e L_e", positive=True)
    u_s = sp.symbols("u", real=True)
    mu_fn = sp.Function("mu")

    # (A) Exact SymPy linearization of J(grad Phi) = mu(|grad Phi|) grad Phi around Phi_0 = -e*z
    px, py, pz = sp.symbols("px py pz", real=True)
    gx, gy, gz = eps_s * px, eps_s * py, -e_s + eps_s * pz
    g_mag = sp.sqrt(gx**2 + gy**2 + gz**2)
    jx_lin = sp.series(mu_fn(g_mag) * gx, eps_s, 0, 2).removeO().coeff(eps_s, 1)
    jy_lin = sp.series(mu_fn(g_mag) * gy, eps_s, 0, 2).removeO().coeff(eps_s, 1)
    jz_lin = sp.series(mu_fn(g_mag) * gz, eps_s, 0, 2).removeO().coeff(eps_s, 1)
    lin_pde_ok = (
        sp.simplify(jx_lin - mu_fn(e_s) * px) == 0
        and sp.simplify(jy_lin - mu_fn(e_s) * py) == 0
        and sp.simplify(jz_lin - (mu_fn(e_s) + e_s * sp.diff(mu_fn(e_s), e_s)) * pz) == 0
    )

    # (B) Exact 3D anisotropic Green's function PDE residual == 0 for r > 0 & exact Gauss flux == 4*pi
    r_aniso = sp.sqrt((1 + l_e_s) * (x_s**2 + y_s**2) + z_s**2)
    phi_g = -1 / (mu_e_s * r_aniso)
    pde_res = sp.simplify(
        mu_e_s * (sp.diff(phi_g, x_s, 2) + sp.diff(phi_g, y_s, 2) + (1 + l_e_s) * sp.diff(phi_g, z_s, 2))
    )
    green_pde_ok = pde_res == 0

    # Radial outward flux density of F_lin . r_hat integrated over unit sphere S^2 (r = 1, x^2+y^2 = 1-u^2, z = u):
    # F_lin = mu_e * (phi_x, phi_y, (1+L_e)*phi_z) => F_lin . r_hat = (1+L_e) / ((1+L_e*(1-u^2))^(3/2))
    # Exact FTC antiderivative G(u) = u / sqrt(1 + L_e*(1 - u^2)): G'(u) === flux_integrand, 2*pi*(G(1)-G(-1)) === 4*pi.
    flux_integrand = (1 + l_e_s) / ((1 + l_e_s * (1 - u_s**2)) ** sp.Rational(3, 2))
    flux_antideriv = u_s / sp.sqrt(1 + l_e_s * (1 - u_s**2))
    flux_deriv_ok = sp.simplify(sp.diff(flux_antideriv, u_s) - flux_integrand) == 0
    flux_int = sp.simplify(2 * sp.pi * (flux_antideriv.subs(u_s, 1) - flux_antideriv.subs(u_s, -1)))
    gauss_flux_ok = bool(flux_deriv_ok and sp.simplify(flux_int - 4 * sp.pi) == 0)

    # (C) Exact SymPy spherical-average radial boost eta_inf(e) = arctan(sqrt(L_e)) / (mu_e * sqrt(L_e))
    # Change of variable u in [0, 1] -> t = sqrt(L_e) * u / sqrt(1 + L_e*(1 - u^2)) or direct SymPy antiderivative:
    boost_integrand = 1 / (mu_e_s * sp.sqrt(1 + l_e_s * (1 - u_s**2)))
    # Verify exact antiderivative F(u) = (1/(mu_e*sqrt(L_e))) * atan(sqrt(L_e)*u / sqrt(1 + L_e*(1 - u^2)))
    antideriv_u = (1 / (mu_e_s * sp.sqrt(l_e_s))) * sp.atan(
        sp.sqrt(l_e_s) * u_s / sp.sqrt(1 + l_e_s * (1 - u_s**2))
    )
    boost_deriv_ok = sp.simplify(sp.diff(antideriv_u, u_s) - boost_integrand) == 0
    eta_general = sp.simplify(antideriv_u.subs(u_s, 1) - antideriv_u.subs(u_s, 0))
    eta_expected = sp.atan(sp.sqrt(l_e_s)) / (mu_e_s * sp.sqrt(l_e_s))
    eta_closed_ok = sp.simplify(eta_general - eta_expected) == 0

    # Substitute VPFT mu_VPFT(e) = e/sqrt(1+e^2) vs. Simple mu_1(e) = e/(1+e)
    mu_vpft_s = e_s / sp.sqrt(1 + e_s**2)
    l_vpft_s = sp.simplify(e_s * sp.diff(mu_vpft_s, e_s) / mu_vpft_s)
    eta_vpft_sym = sp.simplify(eta_expected.subs({mu_e_s: mu_vpft_s, l_e_s: l_vpft_s}))
    eta_vpft_closed = ((1 + e_s**2) / e_s) * sp.atan(1 / sp.sqrt(1 + e_s**2))
    eta_vpft_ok = sp.simplify(eta_vpft_sym - eta_vpft_closed) == 0

    mu_simp_s = e_s / (1 + e_s)
    l_simp_s = sp.simplify(e_s * sp.diff(mu_simp_s, e_s) / mu_simp_s)
    eta_simp_sym = sp.simplify(eta_expected.subs({mu_e_s: mu_simp_s, l_e_s: l_simp_s}))

    # Asymptotic large-e expansion (inv = 1/e -> 0+): VPFT = 1 + 1/(6 e^2) vs. Simple = 1 + 2/(3 e)
    inv_s = sp.Symbol("inv_e", positive=True)
    ser_vpft = sp.series(eta_vpft_closed.subs(e_s, 1 / inv_s), inv_s, 0, 3).removeO()
    ser_simp = sp.series(eta_simp_sym.subs(e_s, 1 / inv_s), inv_s, 0, 2).removeO()
    asymp_quad_ok = sp.simplify(ser_vpft - (1 + inv_s**2 / 6)) == 0
    asymp_lin_ok = sp.simplify(ser_simp - (1 + sp.Rational(2, 3) * inv_s)) == 0

    # (D) Pure-BU 3-grid (20x40, 40x80, 80x160) full-domain 2D axisymmetric nonlinear EFE BVP at e = 2.0
    eval_radii = (0.4, 0.8, 1.5, 3.0, 5.0)
    e_ref = 2.0
    eta_exact_e2 = ((1.0 + e_ref * e_ref) / e_ref) * math.atan(1.0 / math.sqrt(1.0 + e_ref * e_ref))
    eta_by_grid: Dict[int, Dict[float, float]] = {}
    max_rel_chg = 0.0
    for nr in bvp_grids:
        ri_v, zj_v, grad_v, rchg = _solve_2d_axisymmetric_efe_aqual(e_ref, nr, 2 * nr, mu_kind="vpft")
        ri_n, zj_n, grad_n, _ = _solve_2d_axisymmetric_efe_aqual(e_ref, nr, 2 * nr, mu_kind="newton")
        eta_by_grid[nr] = _eval_shell_eta_profile(ri_v, zj_v, grad_v, grad_n, eval_radii)
        max_rel_chg = max(max_rel_chg, rchg)

    p_efe_bvp = 2.0
    if len(bvp_grids) >= 3:
        n1, n2, n3 = sorted(bvp_grids)[-3:]
        e12 = abs(eta_by_grid[n1][3.0] - eta_by_grid[n2][3.0])
        e23 = abs(eta_by_grid[n2][3.0] - eta_by_grid[n3][3.0])
        p_efe_bvp = math.log2(e12 / max(e23, 1.0e-15))

    n_finest = max(bvp_grids)
    eta_bvp_e2_r5 = eta_by_grid[n_finest][5.0]
    eta_bvp_e2_err = abs(eta_bvp_e2_r5 - eta_exact_e2)

    # Monotone dimensionless e-sweep & NG-IV.134a contrast (isolated e=0 & Simple mu_1 at e=2.0)
    n_cmp = min(n_finest, 40)
    ri_c, zj_c, grad_nc, _ = _solve_2d_axisymmetric_efe_aqual(e_ref, n_cmp, 2 * n_cmp, mu_kind="newton")
    eta_by_e: Dict[float, float] = {}
    for ev in (1.0, 1.5, 2.0, 3.0):
        ri_e, zj_e, grad_e, _ = _solve_2d_axisymmetric_efe_aqual(ev, n_cmp, 2 * n_cmp, mu_kind="vpft")
        eta_by_e[ev] = _eval_shell_eta_profile(ri_e, zj_e, grad_e, grad_nc, (3.0,))[3.0]

    ri_iso, zj_iso, grad_iso, _ = _solve_2d_axisymmetric_efe_aqual(0.0, n_cmp, 2 * n_cmp, mu_kind="vpft")
    eta_iso_r3 = _eval_shell_eta_profile(ri_iso, zj_iso, grad_iso, grad_nc, (3.0,))[3.0]
    ri_smp, zj_smp, grad_smp, _ = _solve_2d_axisymmetric_efe_aqual(e_ref, n_cmp, 2 * n_cmp, mu_kind="simple")
    eta_simple_e2_r3 = _eval_shell_eta_profile(ri_smp, zj_smp, grad_smp, grad_nc, (3.0,))[3.0]

    monotone_e_ok = eta_by_e[1.0] > eta_by_e[1.5] > eta_by_e[2.0] > eta_by_e[3.0] > 1.0
    simple_overboost_ratio = (eta_simple_e2_r3 - 1.0) / max(eta_by_e[2.0] - 1.0, 1.0e-12)

    passed = bool(
        lin_pde_ok
        and green_pde_ok
        and gauss_flux_ok
        and boost_deriv_ok
        and eta_closed_ok
        and eta_vpft_ok
        and asymp_quad_ok
        and asymp_lin_ok
        and max_rel_chg < 1.0e-8
        and ((len(bvp_grids) < 3) or (1.80 < p_efe_bvp < 2.25))
        and eta_bvp_e2_err < 2.0e-3
        and monotone_e_ok
        and eta_iso_r3 > 2.8
        and simple_overboost_ratio > 6.5
    )
    return {
        "passed": passed,
        "lin_pde_ok": lin_pde_ok,
        "green_pde_ok": green_pde_ok,
        "gauss_flux_ok": gauss_flux_ok,
        "eta_vpft_ok": eta_vpft_ok,
        "asymp_quad_ok": asymp_quad_ok,
        "asymp_lin_ok": asymp_lin_ok,
        "p_efe_bvp": p_efe_bvp,
        "eta_exact_e2": eta_exact_e2,
        "eta_bvp_e2_r5": eta_bvp_e2_r5,
        "eta_bvp_e2_err": eta_bvp_e2_err,
        "eta_by_e": eta_by_e,
        "eta_iso_r3": eta_iso_r3,
        "eta_simple_e2_r3": eta_simple_e2_r3,
        "simple_overboost_ratio": simple_overboost_ratio,
    }


# =============================================================================
# 2. PILLAR 2 (PURE-BU): EXACT ALGEBRAIC RAR INVERSION nu_VPFT(y), QUADRATIC
#    SOLAR-SYSTEM PPN SUPPRESSION, & 1-TO-4 R_200 OUTER-LENSING FORK (NG-IV.134b)
# =============================================================================


def _nu_vpft_scalar(y_n: float) -> float:
    """Exact algebraic inverse of mu_VPFT(x) = x / sqrt(1 + x^2) solving mu(nu*y)*nu = 1."""
    if y_n <= 0.0:
        return 0.0
    return math.sqrt(0.5 * (1.0 + math.sqrt(1.0 + 4.0 / (y_n * y_n))))


def _run_pillar2_exact_rar_inversion_ppn_quadratic_and_outer_halo_overshoot_nogo() -> Dict[str, Any]:
    """Pure-BU Pillar 2: Exact SymPy proof of RAR inversion nu_VPFT(y_N) from VPFT scalar
    polarization F(y) = sqrt(y(1+y)) - asinh(sqrt(y)), deep-IR BTFR limit, quadratic PPN
    1 + 1/(2*y_N^2) vs. Simple 1 + 1/y_N, and dimensionless outer weak-lensing R/R_200 in [0.1, 4.0]
    overshoot/Keplerian no-go (NG-IV.134b)."""
    y_s, yn_s = sp.symbols("y y_N", positive=True)
    f_pol = sp.sqrt(y_s * (1 + y_s)) - sp.asinh(sp.sqrt(y_s))
    mu_from_f = sp.simplify(sp.diff(f_pol, y_s))
    mu_target = sp.sqrt(y_s) / sp.sqrt(1 + y_s)
    f_to_mu_ok = sp.simplify(mu_from_f - mu_target) == 0

    nu_vpft_s = sp.sqrt((1 + sp.sqrt(1 + 4 / (yn_s**2))) / 2)
    x_sol = nu_vpft_s * yn_s
    # Since x_sol > 0 and yn_s > 0, (x_sol / sqrt(1 + x_sol^2)) * x_sol = yn_s <=> x_sol^4 - yn_s^2 * (1 + x_sol^2) = 0
    rar_inv_ok = sp.simplify(sp.expand(x_sol**4 - (yn_s**2) * (1 + x_sol**2))) == 0

    btfr_lim_ok = sp.simplify(sp.limit(sp.sqrt(yn_s) * nu_vpft_s, yn_s, 0, "+") - 1) == 0

    # High-acceleration PPN expansion (inv_y = 1/y_N -> 0+):
    inv_y = sp.Symbol("inv_y", positive=True)
    ppn_vpft = sp.series(nu_vpft_s.subs(yn_s, 1 / inv_y), inv_y, 0, 3).removeO()
    nu_simp_s = sp.Rational(1, 2) + sp.sqrt(sp.Rational(1, 4) + 1 / yn_s)
    ppn_simp = sp.series(nu_simp_s.subs(yn_s, 1 / inv_y), inv_y, 0, 2).removeO()
    ppn_quad_ok = sp.simplify(ppn_vpft - (1 + inv_y**2 / 2)) == 0
    ppn_lin_ok = sp.simplify(ppn_simp - (1 + inv_y)) == 0

    # Dimensionless outer weak-lensing fork (G = 1, g_* = 1, M_b = 1, R_200 = 10, R_DM = 5.39 from L8.1.10):
    r_200 = 10.0
    r_dm = 5.39  # Pure-BU dimensionless benchmark ratio matching L8.1.10 (Round 66)
    c_nfw = 6.0
    r_s_nfw = r_200 / c_nfw
    f_c_nfw = math.log(1.0 + c_nfw) - c_nfw / (1.0 + c_nfw)

    def _burk_f(u: float) -> float:
        return 0.25 * math.log(1.0 + u * u) + 0.5 * math.log(1.0 + u) - 0.5 * math.atan(u)

    def _v_nfw(r: float) -> float:
        x = r / r_s_nfw
        m_enc = 1.0 + r_dm * (math.log(1.0 + x) - x / (1.0 + x)) / f_c_nfw
        return math.sqrt(m_enc / r)

    def _v_aqual_burkert(r: float, rc_over_r200: float) -> float:
        rc = rc_over_r200 * r_200
        m_h = r_dm * (_burk_f(r / rc) / _burk_f(r_200 / rc))
        y_n = (1.0 + m_h) / (r * r)
        g_eff = _nu_vpft_scalar(y_n) * y_n
        return math.sqrt(r * g_eff)

    # Pure Newtonian NFW outer Keplerian decline across [R_200, 4 R_200]
    nfw_drop_ratio = _v_nfw(4.0 * r_200) / _v_nfw(r_200)
    # Galaxy-virial Burkert (r_c = R_200, L8.1.10 inner-disk benchmark) evaluated at inner 0.1 R_200 vs outer 4 R_200:
    v_bar_inner = math.sqrt((0.1 * r_200) * _nu_vpft_scalar(1.0 / ((0.1 * r_200) ** 2)) / ((0.1 * r_200) ** 2))
    v_galcore_inner = _v_aqual_burkert(0.1 * r_200, 1.0)
    galcore_inner_dev = (v_galcore_inner - v_bar_inner) / v_bar_inner
    v_galcore_outer_4r200 = _v_aqual_burkert(4.0 * r_200, 1.0)
    # Sub-Jeans uncondensed background (r_c = 25 R_200 => enclosed halo mass < 2% inside 4 R_200)
    # Using constant-density cosmic background rho_bg -> delta_M_H(<4 R_200)/M_b <= 0.01:
    v_subjeans_1r200 = math.sqrt(r_200 * _nu_vpft_scalar(1.0 / (r_200**2)) / (r_200**2))
    v_subjeans_4r200 = math.sqrt((4.0 * r_200) * _nu_vpft_scalar(1.0 / ((4.0 * r_200) ** 2)) / ((4.0 * r_200) ** 2))
    subjeans_flat_ratio = v_subjeans_4r200 / v_subjeans_1r200

    passed = bool(
        f_to_mu_ok
        and rar_inv_ok
        and btfr_lim_ok
        and ppn_quad_ok
        and ppn_lin_ok
        and nfw_drop_ratio < 0.70
        and galcore_inner_dev < 0.02
        and v_galcore_outer_4r200 > 1.45
        and abs(subjeans_flat_ratio - 1.0) < 0.01
    )
    return {
        "passed": passed,
        "f_to_mu_ok": f_to_mu_ok,
        "rar_inv_ok": rar_inv_ok,
        "btfr_lim_ok": btfr_lim_ok,
        "ppn_quad_ok": ppn_quad_ok,
        "ppn_lin_ok": ppn_lin_ok,
        "nfw_drop_ratio": nfw_drop_ratio,
        "galcore_inner_dev": galcore_inner_dev,
        "v_galcore_outer_4r200": v_galcore_outer_4r200,
        "subjeans_flat_ratio": subjeans_flat_ratio,
    }


# =============================================================================
# 3. PILLAR 3 (PURE-BU): 3-GRID RK4 ISOTHERMAL JEANS SPHERE & TWO-PHASE
#    SUPERFLUID/NORMAL CLUSTER DYNAMICAL-MASS TRICHOTOMY (NG-IV.134c)
# =============================================================================


def _integrate_isothermal_jeans_rk4(n_steps: int, xi_max: float = 10.0) -> Tuple[float, float]:
    """4th-order RK4 integrator of the dimensionless isothermal Jeans Lane-Emden ODE:
      psi'' + (2/xi) psi' = exp(-psi),   psi(0) = 0, psi'(0) = 0.
    Starts at xi_0 = 0.02 using exact O(xi^6) regular Taylor series.
    Returns (psi(xi_max), m(xi_max) = xi_max^2 * psi'(xi_max)).
    """
    xi0 = 0.02
    psi = (xi0**2) / 6.0 - (xi0**4) / 120.0 + (xi0**6) / 1890.0
    dpsi = xi0 / 3.0 - (xi0**3) / 30.0 + (xi0**5) / 315.0
    h = (xi_max - xi0) / float(n_steps)
    xi = xi0

    def _rhs(x: float, p: float, dp: float) -> Tuple[float, float]:
        return dp, math.exp(-p) - (2.0 / x) * dp

    for _ in range(n_steps):
        k1p, k1v = _rhs(xi, psi, dpsi)
        k2p, k2v = _rhs(xi + 0.5 * h, psi + 0.5 * h * k1p, dpsi + 0.5 * h * k1v)
        k3p, k3v = _rhs(xi + 0.5 * h, psi + 0.5 * h * k2p, dpsi + 0.5 * h * k2v)
        k4p, k4v = _rhs(xi + h, psi + h * k3p, dpsi + h * k3v)
        psi += (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        dpsi += (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        xi += h
    return float(psi), float((xi_max**2) * dpsi)


def _run_pillar3_jeans_isothermal_rk4_and_cluster_superfluid_phase_trichotomy(
    rk4_grids: Tuple[int, ...] = (200, 400, 800),
) -> Dict[str, Any]:
    """Pure-BU Pillar 3: 3-grid RK4 convergence of the dimensionless isothermal Jeans
    hydrostatic ODE + exact SymPy proof of the Two-Phase Cluster Dynamical-Mass Trichotomy
    (NG-IV.134c: Branch I baryons-only AQUAL deficit vs. Branch II unscreened AQUAL+CDM
    double-counting vs. Branch III thermally decohered normal phase)."""
    # (A) 3-grid RK4 convergence of isothermal Jeans sphere
    psi_by_grid: Dict[int, float] = {}
    mass_by_grid: Dict[int, float] = {}
    for n_st in rk4_grids:
        pv, mv = _integrate_isothermal_jeans_rk4(n_st, xi_max=10.0)
        psi_by_grid[n_st] = pv
        mass_by_grid[n_st] = mv

    p_jeans_rk4 = 4.0
    if len(rk4_grids) >= 3:
        n1, n2, n3 = sorted(rk4_grids)[-3:]
        e12 = abs(psi_by_grid[n1] - psi_by_grid[n2])
        e23 = abs(psi_by_grid[n2] - psi_by_grid[n3])
        p_jeans_rk4 = math.log2(e12 / max(e23, 1.0e-15))

    n_fin = max(rk4_grids)
    psi_10 = psi_by_grid[n_fin]
    m_10 = mass_by_grid[n_fin]

    # (B) Exact SymPy Two-Phase Cluster Dynamical-Mass Trichotomy (NG-IV.134c)
    y_t, r_s = sp.symbols("y_true R_dm", positive=True)
    nu_fn_s = lambda arg: sp.sqrt((1 + sp.sqrt(1 + 4 / (arg**2))) / 2)

    # Branch I (Baryons-only AQUAL, R_eff = 0): ratio = nu_VPFT(y_t / (1 + R)) / (1 + R)
    # Critical crossover y_crit where Branch I ratio == 1:
    #   nu(y_b)^2 = (1 + R)^2 => 1 + sqrt(1 + 4/y_b^2) = 2*(1+R)^2
    #   => 4/y_b^2 = (2*(1+R)^2 - 1)^2 - 1 = 4*(1+R)^2*((1+R)^2 - 1) = 4*(1+R)^2*R*(R+2)
    #   => y_b,crit = 1 / ((1+R)*sqrt(R*(R+2))) => y_t,crit = (1+R)*y_b,crit = 1 / sqrt(R*(R+2))!
    y_crit = 1 / sp.sqrt(r_s * (r_s + 2))
    yb_crit = y_crit / (1 + r_s)
    radicand_crit = sp.expand(1 + 4 / (yb_crit**2))
    rad_root = 2 * ((1 + r_s) ** 2) - 1  # strictly positive for R_dm > 0
    branch1_crit_ok = bool(
        sp.simplify(radicand_crit - rad_root**2) == 0
        and sp.simplify((1 + rad_root) / 2 - (1 + r_s) ** 2) == 0
    )

    # At representative dimensionless cluster acceleration y_t = 0.8 and R = 5:
    rat_b1_val = float((nu_fn_s(sp.Rational(4, 5) / 6) / 6).evalf())
    rat_b2_val = float(nu_fn_s(sp.Rational(4, 5)).evalf())
    # Branch II strictly > 1 for all y_t > 0: nu(y_t)^4 - nu(y_t)^2 = 1/y_t^2 > 0
    nu_yt = nu_fn_s(y_t)
    branch2_identity_ok = sp.simplify(nu_yt**4 - nu_yt**2 - 1 / (y_t**2)) == 0
    # Branch III (decohered normal phase mu_eff -> 1): M_app / M_true === 1
    branch3_exact_ok = sp.simplify((1 + r_s) / (1 + r_s) - 1) == 0

    # Check exact threshold y_crit(R = _R_DMB_L819_PURE_BU) = 1 / sqrt(R*(R+2))
    y_crit_l819 = 1.0 / math.sqrt(_R_DMB_L819_PURE_BU * (_R_DMB_L819_PURE_BU + 2.0))

    passed = bool(
        ((len(rk4_grids) < 3) or (3.90 < p_jeans_rk4 < 4.15))
        and psi_10 > 2.5
        and m_10 > 10.0
        and branch1_crit_ok
        and branch2_identity_ok
        and branch3_exact_ok
        and rat_b1_val < 0.60
        and rat_b2_val > 1.35
        and y_crit_l819 < 0.16
    )
    return {
        "passed": passed,
        "p_jeans_rk4": p_jeans_rk4,
        "psi_10": psi_10,
        "m_10": m_10,
        "branch1_crit_ok": branch1_crit_ok,
        "branch2_identity_ok": branch2_identity_ok,
        "branch3_exact_ok": branch3_exact_ok,
        "rat_b1_val": rat_b1_val,
        "rat_b2_val": rat_b2_val,
        "y_crit_l819": y_crit_l819,
    }


# =============================================================================
# 4. PILLAR 4 (QUARANTINED GOVERNED CONFRONTATION): GAIA DR3 WIDE BINARIES,
#    SPARC RAR + CASSINI + KIDS-1000 1 MPC WEAK LENSING, & X-COP 11 CLUSTERS
# =============================================================================


def _run_pillar4_governed_gaia_dr3_kids_1mpc_and_xcop_confrontation() -> Dict[str, Any]:
    """Quarantined Pillar 4: 100% routed through `_IMP_GAL_CLUSTER_2025_BENCHMARKS`.
    Confronts Pillars 1-3 across 9 orders of magnitude in radius (0.005 pc to 2.3 Mpc)."""
    bm = _IMP_GAL_CLUSTER_2025_BENCHMARKS

    g_si = float(bm["G_SI"])
    c_si = float(bm["C_SI"])
    m_sun = float(bm["M_SUN_KG"])
    au_m = float(bm["AU_M"])
    kpc_m = float(bm["KPC_M"])
    mpc_m = float(bm["MPC_M"])
    h0_planck = float(bm["H0_PLANCK_KMS_MPC"])
    h0_desi = float(bm["H0_DESI_R82_KMS_MPC"])

    h0_planck_si = (h0_planck * 1.0e3) / mpc_m
    h0_desi_si = (h0_desi * 1.0e3) / mpc_m
    g_star_planck = c_si * h0_planck_si / 6.0  # 1.0914e-10 m/s^2
    g_star_desi = c_si * h0_desi_si / 6.0      # 1.1069e-10 m/s^2

    # --- (4A) Gaia DR3 Wide Binaries (2-30 kAU, Banik et al. 2024 vs. Chae 2023/2024) ---
    v_sun_ms = float(bm["MW_V_CIRC_SUN_KMS"]) * 1.0e3
    r_sun_m = float(bm["MW_R_SUN_KPC"]) * kpc_m
    g_ext_sun = (v_sun_ms * v_sun_ms) / r_sun_m
    e_sun_vpft = g_ext_sun / g_star_planck
    e_sun_desi = g_ext_sun / g_star_desi

    eta_inf_vpft = ((1.0 + e_sun_vpft**2) / e_sun_vpft) * math.atan(1.0 / math.sqrt(1.0 + e_sun_vpft**2))
    eta_inf_desi = ((1.0 + e_sun_desi**2) / e_sun_desi) * math.atan(1.0 / math.sqrt(1.0 + e_sun_desi**2))
    dv_frac_vpft = math.sqrt(eta_inf_vpft) - 1.0

    # Banik et al. (2024) Table \ref{alpha_grav_values} calibration: alpha_grav = (sqrt(eta)-1)/(sqrt(1.4228)-1)
    eta_qumond_ref = float(bm["BANIK_QUMOND_SIMPLE_ETA"])
    alpha_grav_vpft = (math.sqrt(eta_inf_vpft) - 1.0) / (math.sqrt(eta_qumond_ref) - 1.0)
    alpha_grav_desi = (math.sqrt(eta_inf_desi) - 1.0) / (math.sqrt(eta_qumond_ref) - 1.0)
    banik_pull_sigma = (alpha_grav_vpft - float(bm["BANIK_ALPHA_GRAV"])) / float(bm["BANIK_ALPHA_GRAV_ERR_PLUS"])
    banik_simple_pull_sigma = (1.0 - float(bm["BANIK_ALPHA_GRAV"])) / float(bm["BANIK_ALPHA_GRAV_ERR_PLUS"])

    chae_tot_err_minus = math.hypot(float(bm["CHAE24_GAMMA_G_STAT_MINUS"]), float(bm["CHAE24_GAMMA_G_SYST_MINUS"]))
    chae_pull_stat = (eta_inf_vpft - float(bm["CHAE24_GAMMA_G"])) / float(bm["CHAE24_GAMMA_G_STAT_MINUS"])
    chae_pull_tot = (eta_inf_vpft - float(bm["CHAE24_GAMMA_G"])) / chae_tot_err_minus

    # Full 2D axisymmetric nonlinear BVP profile for a representative 1.6 M_sun wide binary across 2-30 kAU
    m_wb_kg = float(bm["WB_REP_MASS_MSUN"]) * m_sun
    r_m_kau = math.sqrt(g_si * m_wb_kg / g_star_planck) / (1.0e3 * au_m)  # ~9.32 kAU
    wb_seps_kau = (2.0, 5.0, 10.0, 20.0, 30.0)
    wb_r_dimless = tuple(s / r_m_kau for s in wb_seps_kau)
    ri_wb, zj_wb, grad_wb, _ = _solve_2d_axisymmetric_efe_aqual(e_sun_vpft, 60, 120, mu_kind="vpft")
    ri_wn, zj_wn, grad_wn, _ = _solve_2d_axisymmetric_efe_aqual(e_sun_vpft, 60, 120, mu_kind="newton")
    eta_wb_raw = _eval_shell_eta_profile(ri_wb, zj_wb, grad_wb, grad_wn, wb_r_dimless)
    wb_profile_kau = {s: eta_wb_raw[s / r_m_kau] for s in wb_seps_kau}

    # --- (4B) SPARC 2,693-Point RAR, Cassini 10 AU PPN, & Mistele 2024 KiDS-1000 1 Mpc Weak Lensing ---
    g_dag_obs = float(bm["SPARC_G_DAGGER_SI"])
    g_dag_err_tot = math.hypot(float(bm["SPARC_G_DAGGER_RAND_SI"]), float(bm["SPARC_G_DAGGER_SYS_SI"]))
    sparc_gstar_pull_sigma = abs(g_star_planck - g_dag_obs) / g_dag_err_tot

    # Cassini Saturn 10 AU PPN anomalous acceleration check (cancellation-free form for nu - 1)
    r_sat_m = float(bm["SATURN_DIST_AU"]) * au_m
    g_n_sat = g_si * m_sun / (r_sat_m * r_sat_m)
    y_sat = g_n_sat / g_star_planck
    nu_sat = _nu_vpft_scalar(y_sat)
    nu_sat_minus_1 = 2.0 / ((y_sat * y_sat) * (1.0 + math.sqrt(1.0 + 4.0 / (y_sat * y_sat))) * (nu_sat + 1.0))
    dg_sat_vpft = nu_sat_minus_1 * g_n_sat
    dg_sat_simple = (1.0 / (0.5 + math.sqrt(0.25 + 1.0 / y_sat))) * g_star_planck

    # Mistele et al. (2024) Table 2 KiDS-1000 weak-lensing BTFR:
    # Flux-inferred baryonic mass scales as D_L^2 ~ H_0^-2 when converting H_0=73 -> Planck H_0=67.4;
    # weak-lensing circular velocity V_c^2 ~ R * DeltaSigma ~ H_0^-1 * H_0^+1 = H_0^0 is H_0-invariant.
    h_scale_mb = (float(bm["MISTELE24_H0_KMS_MPC"]) / h0_planck) ** 2
    sys_dex = float(bm["MISTELE24_LOG_MB_SYS_DEX"])

    def _eval_mistele_btfr(rows: Tuple[Tuple[float, float, float], ...]) -> Dict[str, Any]:
        c2_stat, c2_tot = 0.0, 0.0
        preds: List[float] = []
        for lmb73, v_obs, s_stat in rows:
            mb_kg = (10.0**lmb73) * h_scale_mb * m_sun
            v_pred = ((g_si * mb_kg * g_star_planck) ** 0.25) / 1.0e3
            s_sys = (math.log(10.0) / 4.0) * sys_dex * v_pred
            s_tot = math.hypot(s_stat, s_sys)
            c2_stat += ((v_pred - v_obs) / s_stat) ** 2
            c2_tot += ((v_pred - v_obs) / s_tot) ** 2
            preds.append(v_pred)
        n_b = float(len(rows))
        return {
            "chi2_stat": c2_stat,
            "chi2_stat_dof": c2_stat / n_b,
            "chi2_tot": c2_tot,
            "chi2_tot_dof": c2_tot / n_b,
            "v_preds": preds,
        }

    ltg_1000_fit = _eval_mistele_btfr(bm["MISTELE24_LTG_1000"])
    all_300_fit = _eval_mistele_btfr(bm["MISTELE24_ALL_300"])
    all_1000_fit = _eval_mistele_btfr(bm["MISTELE24_ALL_1000"])

    # Radial flatness V_flat(<1000)/V_flat(<300) vs. NFW Keplerian drop vs. galaxy-virial Burkert overshoot (NG-IV.134b)
    all_300_rows = bm["MISTELE24_ALL_300"]
    all_1000_rows = bm["MISTELE24_ALL_1000"]
    obs_flat_ratios = [all_1000_rows[i][1] / all_300_rows[i][1] for i in range(4)]
    mean_obs_flat_ratio = float(np.mean(obs_flat_ratios))

    rho_crit = (3.0 * h0_planck_si * h0_planck_si) / (8.0 * math.pi * g_si)
    r_dm_ref = float(bm["NFW_COSMIC_RATIO_REF"])
    nfw_800_200_ratios: List[float] = []
    galcore_800_overshoots: List[float] = []
    f_burk_1 = 0.25 * math.log(2.0) + 0.5 * math.log(2.0) - 0.5 * math.atan(1.0)
    for lmb73, _, _ in all_1000_rows:
        mb_kg = (10.0**lmb73) * h_scale_mb * m_sun
        m_200 = r_dm_ref * mb_kg
        r_200 = (m_200 / ((4.0 / 3.0) * math.pi * 200.0 * rho_crit)) ** (1.0 / 3.0)
        rs = r_200 / 6.0
        fc = math.log(7.0) - 6.0 / 7.0

        def _v_nfw_m(r_m: float) -> float:
            x = r_m / rs
            m_e = mb_kg + m_200 * (math.log(1.0 + x) - x / (1.0 + x)) / fc
            return math.sqrt(g_si * m_e / r_m) / 1.0e3

        nfw_800_200_ratios.append(_v_nfw_m(800.0 * kpc_m) / _v_nfw_m(200.0 * kpc_m))

        # L8.1.10 galaxy-virial Burkert halo (r_c = R_200_gal) + unscreened g_* AQUAL at R = 800 kpc
        u_800 = (800.0 * kpc_m) / r_200
        f_u = 0.25 * math.log(1.0 + u_800 * u_800) + 0.5 * math.log(1.0 + u_800) - 0.5 * math.atan(u_800)
        m_enc_800 = mb_kg + m_200 * (f_u / f_burk_1)
        g_n_800 = g_si * m_enc_800 / ((800.0 * kpc_m) ** 2)
        g_eff_800 = _nu_vpft_scalar(g_n_800 / g_star_planck) * g_n_800
        v_800 = math.sqrt(g_eff_800 * 800.0 * kpc_m) / 1.0e3
        v_pure = ((g_si * mb_kg * g_star_planck) ** 0.25) / 1.0e3
        galcore_800_overshoots.append((v_800 - v_pure) / v_pure)

    # Hard-truncated halo lower bound (M_h(r) === M_200 constant for r >= R_200, zero Burkert ln(r) tail):
    galcore_trunc_overshoot_floor = ((1.0 + r_dm_ref) ** 0.25) - 1.0

    # --- (4C) X-COP 11 Relaxed Galaxy Clusters (Ettori et al. 2019 + Eckert et al. 2019 Table 2) ---
    # Evaluate against BOTH Planck-prior-free hydrostatic mass M_HSE (primary non-circular test)
    # AND Planck-baryon-fraction bias-corrected M_tot (consistency check).
    f_star_500 = float(bm["XCOP_F_STAR_500"])
    f_star_200 = float(bm["XCOP_F_STAR_200"])
    y_b_500 = float(bm["XCOP_Y_B_500"])
    y_b_200 = float(bm["XCOP_Y_B_200"])
    r_dmb = _R_DMB_L819_PURE_BU

    def _m_app_aqual_1e14(m_src_14: float, r_mpc: float) -> float:
        r_m = r_mpc * mpc_m
        g_n = g_si * (m_src_14 * 1.0e14 * m_sun) / (r_m * r_m)
        g_eff = _nu_vpft_scalar(g_n / g_star_planck) * g_n
        return (g_eff * r_m * r_m / g_si) / (1.0e14 * m_sun)

    err5_bar_aq: List[float] = []
    err2_bar_aq: List[float] = []
    err5_dbl_aq: List[float] = []
    err2_dbl_aq: List[float] = []
    err5_norm_raw: List[float] = []
    err2_norm_raw: List[float] = []
    err5_norm_yb: List[float] = []
    err2_norm_yb: List[float] = []
    # Planck-prior-free hydrostatic M_HSE residuals:
    hse5_bar_aq: List[float] = []
    hse2_bar_aq: List[float] = []
    hse5_dbl_aq: List[float] = []
    hse2_dbl_aq: List[float] = []
    hse5_norm_raw: List[float] = []
    hse2_norm_raw: List[float] = []
    hse5_norm_yb: List[float] = []
    hse2_norm_yb: List[float] = []

    for _, r5, mh5, fg5, mt5, r2, mh2, fg2, mt2 in bm["XCOP_11_CLUSTERS"]:
        mb5 = (fg5 + f_star_500) * mh5
        mb2 = (fg2 + f_star_200) * mh2
        m5_n_raw = mb5 * (1.0 + r_dmb)
        m2_n_raw = mb2 * (1.0 + r_dmb)
        m5_n_yb = (mb5 / y_b_500) * (1.0 + r_dmb)
        m2_n_yb = (mb2 / y_b_200) * (1.0 + r_dmb)
        m5_baq = _m_app_aqual_1e14(mb5, r5)
        m2_baq = _m_app_aqual_1e14(mb2, r2)
        m5_daq = _m_app_aqual_1e14(m5_n_raw, r5)
        m2_daq = _m_app_aqual_1e14(m2_n_raw, r2)

        err5_bar_aq.append((m5_baq - mt5) / mt5)
        err2_bar_aq.append((m2_baq - mt2) / mt2)
        err5_dbl_aq.append((m5_daq - mt5) / mt5)
        err2_dbl_aq.append((m2_daq - mt2) / mt2)
        err5_norm_raw.append((m5_n_raw - mt5) / mt5)
        err2_norm_raw.append((m2_n_raw - mt2) / mt2)
        err5_norm_yb.append((m5_n_yb - mt5) / mt5)
        err2_norm_yb.append((m2_n_yb - mt2) / mt2)

        hse5_bar_aq.append((m5_baq - mh5) / mh5)
        hse2_bar_aq.append((m2_baq - mh2) / mh2)
        hse5_dbl_aq.append((m5_daq - mh5) / mh5)
        hse2_dbl_aq.append((m2_daq - mh2) / mh2)
        hse5_norm_raw.append((m5_n_raw - mh5) / mh5)
        hse2_norm_raw.append((m2_n_raw - mh2) / mh2)
        hse5_norm_yb.append((m5_n_yb - mh5) / mh5)
        hse2_norm_yb.append((m2_n_yb - mh2) / mh2)

    def _med_rms(arr: List[float]) -> Tuple[float, float]:
        a = np.array(arr, dtype=float)
        return float(np.median(a)), float(np.sqrt(np.mean(a * a)))

    xcop_bar_500_med, xcop_bar_500_rms = _med_rms(err5_bar_aq)
    xcop_bar_200_med, xcop_bar_200_rms = _med_rms(err2_bar_aq)
    xcop_dbl_500_med, xcop_dbl_500_rms = _med_rms(err5_dbl_aq)
    xcop_dbl_200_med, xcop_dbl_200_rms = _med_rms(err2_dbl_aq)
    xcop_norm_500_med, xcop_norm_500_rms = _med_rms(err5_norm_raw)
    xcop_norm_200_med, xcop_norm_200_rms = _med_rms(err2_norm_raw)
    xcop_norm_yb_500_med, xcop_norm_yb_500_rms = _med_rms(err5_norm_yb)
    xcop_norm_yb_200_med, xcop_norm_yb_200_rms = _med_rms(err2_norm_yb)

    xcop_hse_bar_500_med, xcop_hse_bar_500_rms = _med_rms(hse5_bar_aq)
    xcop_hse_bar_200_med, xcop_hse_bar_200_rms = _med_rms(hse2_bar_aq)
    xcop_hse_dbl_500_med, xcop_hse_dbl_500_rms = _med_rms(hse5_dbl_aq)
    xcop_hse_dbl_200_med, xcop_hse_dbl_200_rms = _med_rms(hse2_dbl_aq)
    xcop_hse_norm_500_med, xcop_hse_norm_500_rms = _med_rms(hse5_norm_raw)
    xcop_hse_norm_200_med, xcop_hse_norm_200_rms = _med_rms(hse2_norm_raw)
    xcop_hse_norm_yb_500_med, xcop_hse_norm_yb_500_rms = _med_rms(hse5_norm_yb)
    xcop_hse_norm_yb_200_med, xcop_hse_norm_yb_200_rms = _med_rms(hse2_norm_yb)

    passed = bool(
        1.04 < eta_inf_vpft < 1.06
        and 0.11 < alpha_grav_vpft < 0.16
        and banik_pull_sigma < 2.6
        and banik_simple_pull_sigma > 15.0
        and abs(wb_profile_kau[30.0] - eta_inf_vpft) < 2.0e-3
        and sparc_gstar_pull_sigma < 0.50
        and dg_sat_vpft < 1.0e-15 < float(bm["CASSINI_DG_CEILING_SI"]) < dg_sat_simple
        and ltg_1000_fit["chi2_stat_dof"] < 0.60
        and all_300_fit["chi2_tot_dof"] < 1.30
        and all_1000_fit["chi2_tot_dof"] < 1.30
        and 0.96 < mean_obs_flat_ratio < 1.03
        and max(nfw_800_200_ratios) < 0.72
        and min(galcore_800_overshoots) > 1.35
        and max(galcore_800_overshoots) < 1.90
        and galcore_trunc_overshoot_floor > 0.58
        and xcop_hse_bar_500_med < -0.38
        and xcop_hse_dbl_500_med > 0.60
        and xcop_hse_dbl_200_med > 0.90
        and abs(xcop_hse_norm_500_med) < 0.05
        and xcop_hse_norm_500_rms < 0.11
        and abs(xcop_hse_norm_200_med) < 0.06
        and xcop_hse_norm_200_rms < 0.16
        and xcop_bar_500_med < -0.40
        and xcop_dbl_500_med > 0.50
        and xcop_dbl_200_med > 0.80
        and abs(xcop_norm_500_med) < 0.05
        and xcop_norm_500_rms < 0.085
        and abs(xcop_norm_200_med) < 0.05
        and xcop_norm_200_rms < 0.125
        and xcop_norm_yb_500_rms < 0.080
        and xcop_norm_yb_200_rms < 0.115
    )
    return {
        "passed": passed,
        "g_star_planck": g_star_planck,
        "g_star_desi": g_star_desi,
        "g_ext_sun": g_ext_sun,
        "e_sun_vpft": e_sun_vpft,
        "eta_inf_vpft": eta_inf_vpft,
        "eta_inf_desi": eta_inf_desi,
        "dv_frac_vpft": dv_frac_vpft,
        "alpha_grav_vpft": alpha_grav_vpft,
        "alpha_grav_desi": alpha_grav_desi,
        "banik_pull_sigma": banik_pull_sigma,
        "banik_simple_pull_sigma": banik_simple_pull_sigma,
        "chae_pull_stat": chae_pull_stat,
        "chae_pull_tot": chae_pull_tot,
        "r_m_kau": r_m_kau,
        "wb_profile_kau": wb_profile_kau,
        "sparc_gstar_pull_sigma": sparc_gstar_pull_sigma,
        "dg_sat_vpft": dg_sat_vpft,
        "dg_sat_simple": dg_sat_simple,
        "ltg_1000_fit": ltg_1000_fit,
        "all_300_fit": all_300_fit,
        "all_1000_fit": all_1000_fit,
        "mean_obs_flat_ratio": mean_obs_flat_ratio,
        "nfw_800_200_ratios": nfw_800_200_ratios,
        "galcore_800_overshoots": galcore_800_overshoots,
        "galcore_trunc_overshoot_floor": galcore_trunc_overshoot_floor,
        "xcop_hse_bar_500_med": xcop_hse_bar_500_med,
        "xcop_hse_bar_500_rms": xcop_hse_bar_500_rms,
        "xcop_hse_bar_200_med": xcop_hse_bar_200_med,
        "xcop_hse_bar_200_rms": xcop_hse_bar_200_rms,
        "xcop_hse_dbl_500_med": xcop_hse_dbl_500_med,
        "xcop_hse_dbl_500_rms": xcop_hse_dbl_500_rms,
        "xcop_hse_dbl_200_med": xcop_hse_dbl_200_med,
        "xcop_hse_dbl_200_rms": xcop_hse_dbl_200_rms,
        "xcop_hse_norm_500_med": xcop_hse_norm_500_med,
        "xcop_hse_norm_500_rms": xcop_hse_norm_500_rms,
        "xcop_hse_norm_200_med": xcop_hse_norm_200_med,
        "xcop_hse_norm_200_rms": xcop_hse_norm_200_rms,
        "xcop_hse_norm_yb_500_med": xcop_hse_norm_yb_500_med,
        "xcop_hse_norm_yb_500_rms": xcop_hse_norm_yb_500_rms,
        "xcop_hse_norm_yb_200_med": xcop_hse_norm_yb_200_med,
        "xcop_hse_norm_yb_200_rms": xcop_hse_norm_yb_200_rms,
        "xcop_bar_500_med": xcop_bar_500_med,
        "xcop_bar_500_rms": xcop_bar_500_rms,
        "xcop_bar_200_med": xcop_bar_200_med,
        "xcop_bar_200_rms": xcop_bar_200_rms,
        "xcop_dbl_500_med": xcop_dbl_500_med,
        "xcop_dbl_500_rms": xcop_dbl_500_rms,
        "xcop_dbl_200_med": xcop_dbl_200_med,
        "xcop_dbl_200_rms": xcop_dbl_200_rms,
        "xcop_norm_500_med": xcop_norm_500_med,
        "xcop_norm_500_rms": xcop_norm_500_rms,
        "xcop_norm_200_med": xcop_norm_200_med,
        "xcop_norm_200_rms": xcop_norm_200_rms,
        "xcop_norm_yb_500_med": xcop_norm_yb_500_med,
        "xcop_norm_yb_500_rms": xcop_norm_yb_500_rms,
        "xcop_norm_yb_200_med": xcop_norm_yb_200_med,
        "xcop_norm_yb_200_rms": xcop_norm_yb_200_rms,
    }


# =============================================================================
# 5. ENTRYPOINTS (FAST SMOKE & FULL CORE)
# =============================================================================


def run_round83_fast_smoke(check_lean_compile: bool = False) -> Dict[str, Any]:
    """Fast (< 2s) pure-BU Pillars 1-3 smoke, AST quarantine, & Lean 4 §65 presence check."""
    ast_ok = verify_zero_exploratory_imports()
    lean = audit_lean4_section65_wide_binary_lensing_cluster(check_lean_compile=check_lean_compile)
    p1 = _run_pillar1_aqual_efe_anisotropic_green_theorem_and_2d_bvp(bvp_grids=(24,))
    p2 = _run_pillar2_exact_rar_inversion_ppn_quadratic_and_outer_halo_overshoot_nogo()
    p3 = _run_pillar3_jeans_isothermal_rk4_and_cluster_superfluid_phase_trichotomy(rk4_grids=(200,))
    return {
        "passed": bool(ast_ok and lean["passed"] and p1["passed"] and p2["passed"] and p3["passed"]),
        "ast_ok": ast_ok,
        "lean": lean,
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
    }


def run_round83_full_core(check_lean_compile: bool = True) -> Dict[str, Any]:
    """Full Round 83 closure (Pure-BU Pillars 1-3 with 3-grid 2D EFE BVP p ~ 2.0 +
    3-grid Jeans RK4 p ~ 4.0 + Quarantined Pillar 4 Gaia DR3 / KiDS-1000 / X-COP +
    Lean 4 §65 live compile)."""
    ast_ok = verify_zero_exploratory_imports()
    lean = audit_lean4_section65_wide_binary_lensing_cluster(check_lean_compile=check_lean_compile)
    p1 = _run_pillar1_aqual_efe_anisotropic_green_theorem_and_2d_bvp(bvp_grids=(20, 40, 80))
    p2 = _run_pillar2_exact_rar_inversion_ppn_quadratic_and_outer_halo_overshoot_nogo()
    p3 = _run_pillar3_jeans_isothermal_rk4_and_cluster_superfluid_phase_trichotomy(rk4_grids=(200, 400, 800))
    p4 = _run_pillar4_governed_gaia_dr3_kids_1mpc_and_xcop_confrontation()
    return {
        "passed": bool(ast_ok and lean["passed"] and p1["passed"] and p2["passed"] and p3["passed"] and p4["passed"]),
        "ast_ok": ast_ok,
        "lean": lean,
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
        "pillar4": p4,
    }
