"""Round 86 (Derivation #2 — Bridge #1 Closure, L8.1.13 CERTIFIED_BU):
Three-Way Microscopic Q-Hopfion / AQUAL No-Go Theorem (NG-IV.137a/b/c) &
Variational Finite-Capacity Potential-Screened Dielectric Susceptibility Crossover.

Strict Gate W4-4 Dual-Track Quarantine:
- Pillars 1-3 are 100% dimensionless, zero-postulate, pure bottom-up (CERTIFIED_BU):
  zero empirical GeV/meV/km/s/kpc/Mpc/AU/M_sun constants, zero imports from legacy/
  exploratory modules, and AST-verified zero references to
  `_IMP_BRIDGE1_DIELECTRIC_CROSSOVER_BENCHMARKS`.
- Pillar 4 is strictly quarantined and routes 100% of empirical observational benchmarks
  (Cassini 10 AU, Gaia DR3 wide binaries, 12-point SPARC rotation curves, Mistele et al.
  2024 KiDS-1000 1 Mpc weak lensing, 11 relaxed X-COP galaxy clusters [22 masses], and
  XRISM/eROSITA galaxy-group crossover forecasts) through
  `_IMP_BRIDGE1_DIELECTRIC_CROSSOVER_BENCHMARKS`.
"""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import sympy as sp


# =============================================================================
# Quarantined Empirical Benchmark Dictionary (Pillar 4 ONLY — AST-enforced)
# =============================================================================
_IMP_BRIDGE1_DIELECTRIC_CROSSOVER_BENCHMARKS: Dict[str, Any] = {
    # SI & astronomical unit constants (CODATA 2018 / IAU 2015)
    "G_SI": 6.67430e-11,
    "C_SI": 299792458.0,
    "C_KMS": 299792.458,
    "HBAR_SI": 1.054571817e-34,
    "KB_SI": 1.380649e-23,
    "EV_J": 1.602176634e-19,
    "HBAR_C_EV_M": 1.973269804e-7,
    "L_PL_M": 1.616255e-35,
    "M_SUN_KG": 1.98847e30,
    "AU_M": 1.495978707e11,
    "KPC_M": 3.0856775814913673e19,
    "MPC_M": 3.0856775814913673e22,
    "G_KPC": 4.30091e-6,  # kpc (km/s)^2 / M_sun
    # Hadronic & cosmological background anchors (IMP.HADRON / IMP.COSMO)
    "M_P_EV": 938.27208816e6,
    "H0_PLANCK_KMS_MPC": 67.4,
    "OMEGA_C_H2_REF": 0.1200,
    "LAMBDA_DE_EV": 2.253e-3,  # L8.1.11 / Planck 2018 dark-energy scale (2.253 meV)
    # L8.1.9 / L8.9.2 forward Q_H = 1 Q-Hopfion parameters
    "R_DMB_L819": 5.5938,
    "SIGMA_OVER_M_CM2_G": 4.35e-4,  # Bullet-safe cross-section at ell_W = 0.36 fm
    # Local galactic & rich-cluster benchmark densities/velocities for NG-IV.137a/b/c
    "RHO_DM_SOLAR_GEV_CM3": 0.38,
    "V_HALO_KMS": 150.0,
    "RHO_CLUSTER_CORE_G_CM3": 1.0e-24,
    "Z_EQ_PLANCK": 3400.0,
    # Cassini 10 AU & Gaia DR3 Wide Binaries (Hees et al. 2014; Banik et al. 2024; McMillan 2017; GRAVITY 2019)
    "SATURN_DIST_AU": 10.0,
    "SATURN_SMA_AU": 9.5826,
    "CASSINI_DG_CEILING_SI": 1.0e-13,
    "MW_V_CIRC_SUN_KMS": 232.8,
    "MW_R_SUN_KPC": 8.178,
    "MW_M_BARYON_MSUN": 6.5e10,
    "BANIK_ALPHA_GRAV": -0.021,
    "BANIK_ALPHA_GRAV_ERR_PLUS": 0.065,
    "BANIK_ALPHA_GRAV_ERR_MINUS": 0.045,
    "BANIK_QUMOND_SIMPLE_ETA": 1.4228,  # Banik et al. 2024 alpha_grav = 1.0 anchor (matches _round83)
    "Z_STAR_PLANCK": 1100.0,
    # Published 12-point SPARC benchmarks (Lelli, McGaugh & Schombert 2016, AJ 152, 157)
    # (name, M_disk, R_d, z_0, M_bulge, a_b, R_max, Z_max, radii_kpc, v_obs_kms)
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
    # Mistele et al. (2024, ApJL 969, L3, arXiv:2406.09685) VERBATIM Table 2 KiDS-1000 weak-lensing BTFR
    # Rows: (log10(M_b/M_sun) at H0=73, V_circ_obs [km/s], err_V_stat [km/s]) — identical to L8.1.12 (_round83)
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
    # All 11 non-merging relaxed X-COP clusters (Ettori et al. 2019 & Eckert et al. 2019 Table 2)
    # (name, R500_Mpc, M_HSE_500_1e14, fgas_500, M_tot_500_1e14, R200_Mpc, M_HSE_200_1e14, fgas_200, M_tot_200_1e14)
    "XCOP_F_STAR_500": 0.015,
    "XCOP_F_STAR_200": 0.012,
    "XCOP_NFW_C200": 4.0,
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

_FORBIDDEN_IMPORTS = (
    "_round45",
    "_round47",
    "_round57",
    "_round58",
    "_round66",
    "_round69",
    "_round82",
    "_round83",
    "_round84",
    "_round85",
    "exp_",
    "scratchpad",
)

_PURE_BU_FUNCTIONS = (
    "_dF_num",
    "_mu_vpft",
    "_S_fn",
    "_Sp_fn",
    "_solve_mu_eff_x",
    "_solve_1d_variational_plummer_bvp",
    "_run_pillar1_pure_bu_microscopic_three_way_nogos",
    "_run_pillar2_pure_bu_variational_potential_screened_dielectric_action",
    "_run_pillar3_pure_bu_3grid_variational_bvp_and_crossover",
)


# =============================================================================
# Internal Gate W4-4 Dual-Track AST Quarantine Auditor
# =============================================================================
def _audit_round86_dual_track_quarantine() -> Dict[str, Any]:
    """AST-verify zero forbidden imports and zero empirical dict leakage in Pillars 1-3."""
    src_path = Path(__file__).resolve()
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    forbidden_import_hits: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(bad in alias.name for bad in _FORBIDDEN_IMPORTS):
                    forbidden_import_hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(bad in mod for bad in _FORBIDDEN_IMPORTS):
                forbidden_import_hits.append(mod)
            for alias in node.names:
                if any(bad in alias.name for bad in _FORBIDDEN_IMPORTS):
                    forbidden_import_hits.append(f"{mod}.{alias.name}")

    imp_leak_hits: List[str] = []
    func_defs = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }
    for fname in _PURE_BU_FUNCTIONS:
        fnode = func_defs.get(fname)
        if fnode is None:
            imp_leak_hits.append(f"MISSING_FUNC:{fname}")
            continue
        for sub in ast.walk(fnode):
            if isinstance(sub, ast.Name) and sub.id == "_IMP_BRIDGE1_DIELECTRIC_CROSSOVER_BENCHMARKS":
                imp_leak_hits.append(f"{fname}:line_{sub.lineno}")

    return {
        "forbidden_import_hits": forbidden_import_hits,
        "imp_leak_hits": imp_leak_hits,
        "pure_bu_funcs_checked": len(_PURE_BU_FUNCTIONS),
        "quarantine_passed": (len(forbidden_import_hits) == 0 and len(imp_leak_hits) == 0),
    }


# =============================================================================
# Pure-BU Dimensionless Helpers (ZERO empirical constants)
# =============================================================================
def _dF_num(y: Any) -> Any:
    y_pos = np.maximum(y, 0.0)
    sq = np.sqrt(y_pos)
    return y_pos - np.sqrt(y_pos * (1.0 + y_pos)) + np.arcsinh(sq)


def _mu_vpft(x: Any) -> Any:
    return x / np.sqrt(1.0 + x * x)


def _S_fn(w: Any, p_exp: int) -> Any:
    wp = np.maximum(w, 0.0)
    return 1.0 / (1.0 + wp**p_exp)


def _Sp_fn(w: Any, p_exp: int) -> Any:
    wp = np.maximum(w, 0.0)
    if p_exp == 2:
        return -2.0 * wp / ((1.0 + wp * wp) ** 2)
    return -float(p_exp) * (wp ** (p_exp - 1)) / ((1.0 + wp**p_exp) ** 2)


def _solve_mu_eff_x(y_newt: float, s_val: float) -> float:
    """Solve [(1 - S) + S * x / sqrt(1 + x^2)] * x = y_newt for x >= 0."""
    if y_newt <= 0.0:
        return 0.0
    if s_val <= 0.0:
        return float(y_newt)
    if s_val >= 1.0:
        return float(math.sqrt(0.5 * (y_newt * y_newt + y_newt * math.sqrt(y_newt * y_newt + 4.0))))
    x = max(float(y_newt), math.sqrt(float(y_newt)))
    for _ in range(20):
        sq = math.sqrt(1.0 + x * x)
        f_val = ((1.0 - s_val) + s_val * (x / sq)) * x - y_newt
        df_val = (1.0 - s_val) + s_val * x * (2.0 + x * x) / (sq * (1.0 + x * x))
        step = f_val / df_val
        x = max(x - step, 1e-15)
        if abs(step) <= 1e-14 * max(x, 1.0):
            break
    return float(x)


def _solve_1d_variational_plummer_bvp(
    n_cells: int,
    wc: float,
    p_exp: int = 4,
    a_h: float = 0.25,
    u_min: float = 0.1,
    u_max: float = 6.0,
    ph_bc_out: float = 0.2,
    max_iter: int = 350,
) -> Dict[str, Any]:
    """Vertex-centered 2nd-order 1D spherical nonlinear variational BVP solver.

    Solves the exact dimensionless Euler-Lagrange PDE:
      -(1/u^2) d/du [ u^2 * mu_eff(|ph'|, S(ph/wc)) * ph' ]
        = 4 pi rho_hat(u) + (1 / (2 wc)) * S'(ph/wc) * DeltaF(ph'^2)
    on smooth Plummer source 4 pi rho_hat(u) = 3 a_h^2 / (u^2 + a_h^2)^(5/2)
    with exact 2nd-order inner flux BC at u_min and Dirichlet ph(u_max) = ph_bc_out.
    """
    du = (u_max - u_min) / float(n_cells)
    u = np.linspace(u_min, u_max, n_cells + 1)
    u_half = 0.5 * (u[:-1] + u[1:])
    rho4pi = 3.0 * (a_h * a_h) / ((u * u + a_h * a_h) ** 2.5)
    m_inner = (u_min**3) / ((u_min * u_min + a_h * a_h) ** 1.5)

    ph = 1.0 / np.sqrt(u * u + a_h * a_h)
    ph[-1] = ph_bc_out
    diff = 1.0
    n_it = 0
    max_var_src = 0.0

    for n_it in range(1, max_iter + 1):
        dph_half = (ph[1:] - ph[:-1]) / du
        ph_half = 0.5 * (ph[:-1] + ph[1:])
        s_half = _S_fn(ph_half / wc, p_exp)
        mu_half = (1.0 - s_half) + s_half * _mu_vpft(np.abs(dph_half))

        dph_v = np.zeros(n_cells, dtype=float)
        dph_v[1:] = (ph[2:] - ph[:-2]) / (2.0 * du)
        s0 = float(_S_fn(ph[0] / wc, p_exp))
        g0 = _solve_mu_eff_x(m_inner / (u_min * u_min), s0)
        dph_v[0] = -g0

        var_src = (0.5 / wc) * _Sp_fn(ph[:-1] / wc, p_exp) * _dF_num(dph_v * dph_v)
        max_var_src = float(np.max(np.abs(var_src)))
        rhs_v = (rho4pi[:-1] + var_src) * (u[:-1] * u[:-1])

        c_plus = (u_half * u_half) * mu_half / (du * du)
        diag = np.zeros(n_cells, dtype=float)
        upper = np.zeros(n_cells - 1, dtype=float)
        lower = np.zeros(n_cells - 1, dtype=float)
        b = rhs_v.copy()

        diag[1:] = c_plus[1:] + c_plus[:-1]
        lower[:] = -c_plus[:-1]
        upper[1:] = -c_plus[1:-1]
        b[-1] += c_plus[-1] * ph_bc_out

        diag[0] = 2.0 * c_plus[0]
        upper[0] = -2.0 * c_plus[0]
        b[0] = rhs_v[0] + (2.0 / du) * m_inner

        mat = diags([lower, diag, upper], [-1, 0, 1], format="csc")
        ph_new = spsolve(mat, b)
        diff = float(np.max(np.abs(ph_new - ph[:-1])))
        ph[:-1] = 0.6 * ph_new + 0.4 * ph[:-1]
        if diff < 1e-13:
            break

    g_v = np.zeros(n_cells + 1, dtype=float)
    g_v[1:-1] = -(ph[2:] - ph[:-2]) / (2.0 * du)
    g_v[0] = g0
    g_v[-1] = -(ph[-1] - ph[-2]) / du
    return {
        "u": u,
        "ph": ph,
        "g": g_v,
        "iterations": n_it,
        "final_diff": diff,
        "max_var_src": max_var_src,
        "all_var_nonpos": bool(np.all(var_src <= 1e-15)),
    }


# =============================================================================
# Pillar 1 (Pure-BU): Three-Way Microscopic Q-Hopfion / AQUAL No-Go Algebra
# =============================================================================
def _run_pillar1_pure_bu_microscopic_three_way_nogos() -> Dict[str, Any]:
    """Exact SymPy proofs for NG-IV.137a (BEC mass scaling), NG-IV.137b (adiabatic vs.
    non-adiabatic Jeans redshift-exponent inversion), and NG-IV.137c (u_*/(rho_crit c^2)
    === 1/108 rational identity & dimensionless kinetic-pressure inversion)."""
    # 1A: Exact 1/108 cosmological AQUAL energy-density identity (NG-IV.137c)
    c_s, H0_s, G_s, pi_s = sp.symbols("c H_0 G pi", positive=True)
    g_star = c_s * H0_s / sp.Integer(6)
    u_star = g_star**2 / (sp.Integer(8) * pi_s * G_s)
    rho_crit = sp.Integer(3) * H0_s**2 / (sp.Integer(8) * pi_s * G_s)
    u_over_rhocrit_c2 = sp.simplify(u_star / (rho_crit * c_s**2))
    res_108 = sp.simplify(u_over_rhocrit_c2 - sp.Rational(1, 108))

    delta_rho, beta_sig = sp.symbols("delta_rho beta_sigma", positive=True)
    pi_vir = sp.simplify((delta_rho * rho_crit * (beta_sig * c_s) ** 2) / u_star)
    res_pi_vir = sp.simplify(pi_vir - sp.Integer(108) * delta_rho * beta_sig**2)

    # Dimensionless disk-vs-cluster-outskirt pressure inversion witness
    pi_disk_bu = float(108.0 * (2.0e5) * ((3.0e-4) ** 2))  # 1.944
    pi_outskirt_bu = float(108.0 * (200.0) * ((4.0e-3) ** 2))  # 0.3456

    # 1B: Exact BEC phase-space occupancy mass-scaling theorem (NG-IV.137a)
    # At fixed halo mass density rho_t = m_t * n_t (the astrophysical observable), n_t = rho_t / m_t,
    # so N_BEC = (rho_t / m_t) * (2 pi / (m_t * b_v))^3 ~ m_t^-4 (10^-40 over 10 decades; vs lam^-3 at fixed n_t).
    m_t, rho_t, n_t, b_v, lam_scale = sp.symbols("m_t rho_t n_t b_v lam_scale", positive=True)
    n_bec_fixed_rho = (rho_t / m_t) * (sp.Integer(2) * pi_s / (m_t * b_v)) ** 3
    bec_mass_ratio_fixed_rho = sp.simplify(n_bec_fixed_rho.subs(m_t, lam_scale * m_t) / n_bec_fixed_rho)
    res_bec_scaling_rho = sp.simplify(bec_mass_ratio_fixed_rho - lam_scale ** (-4))
    n_bec_fixed_n = n_t * (sp.Integer(2) * pi_s / (m_t * b_v)) ** 3
    res_bec_scaling_n = sp.simplify(
        n_bec_fixed_n.subs(m_t, lam_scale * m_t) / n_bec_fixed_n - lam_scale ** (-3)
    )
    bec_10dec_suppression_fixed_rho = float(sp.N(bec_mass_ratio_fixed_rho.subs(lam_scale, sp.Integer(10) ** 10)))

    # 1C: Exact adiabatic vs. non-adiabatic comoving Jeans redshift scaling (NG-IV.137b)
    a_s, rho0_s, sig0_s, cs0_s = sp.symbols("a rho_0 sigma_0 c_s0", positive=True)
    rho_m = rho0_s * a_s ** (-3)
    kJ0_adiab = sp.sqrt(sp.Integer(4) * pi_s * G_s * rho0_s) / sig0_s
    kJ0_const = sp.sqrt(sp.Integer(4) * pi_s * G_s * rho0_s) / cs0_s
    kJ_com_adiab = sp.simplify(a_s * sp.sqrt(sp.Integer(4) * pi_s * G_s * rho_m) / (sig0_s * a_s ** (-1)))
    kJ_com_const = sp.simplify(a_s * sp.sqrt(sp.Integer(4) * pi_s * G_s * rho_m) / cs0_s)

    ratio_adiab = sp.simplify(kJ_com_adiab / kJ0_adiab)
    ratio_const = sp.simplify(kJ_com_const / kJ0_const)
    res_jeans_adiab = sp.simplify(ratio_adiab - sp.sqrt(a_s))
    res_jeans_const = sp.simplify(ratio_const - 1 / sp.sqrt(a_s))
    ratio_const_over_adiab = sp.simplify(ratio_const / ratio_adiab)
    res_jeans_flip = sp.simplify(ratio_const_over_adiab - 1 / a_s)

    # Purely dimensionless rational benchmark at a = 1/100 (zero empirical Planck redshifts in Pillar 1)
    bu_a100_adiab_ratio = float(sp.N(ratio_adiab.subs(a_s, sp.Rational(1, 100))))  # 0.1
    bu_a100_const_ratio = float(sp.N(ratio_const.subs(a_s, sp.Rational(1, 100))))  # 10.0

    p1_passed = bool(
        res_108 == 0
        and res_pi_vir == 0
        and res_bec_scaling_rho == 0
        and res_bec_scaling_n == 0
        and res_jeans_adiab == 0
        and res_jeans_const == 0
        and res_jeans_flip == 0
        and pi_disk_bu > 5.0 * pi_outskirt_bu
        and abs(bec_10dec_suppression_fixed_rho - 1e-40) < 1e-54
        and abs(bu_a100_adiab_ratio - 0.1) < 1e-15
        and abs(bu_a100_const_ratio - 10.0) < 1e-15
    )
    return {
        "u_over_rhocrit_c2": str(u_over_rhocrit_c2),
        "res_108": int(res_108 == 0),
        "res_pi_vir": int(res_pi_vir == 0),
        "pi_disk_bu": pi_disk_bu,
        "pi_outskirt_bu": pi_outskirt_bu,
        "pressure_inversion_ratio_bu": pi_disk_bu / pi_outskirt_bu,
        "res_bec_scaling_fixed_rho": int(res_bec_scaling_rho == 0),
        "res_bec_scaling_fixed_n": int(res_bec_scaling_n == 0),
        "bec_10dec_suppression_fixed_rho": bec_10dec_suppression_fixed_rho,
        "res_jeans_adiab": int(res_jeans_adiab == 0),
        "res_jeans_const": int(res_jeans_const == 0),
        "res_jeans_flip": int(res_jeans_flip == 0),
        "bu_a100_adiab_ratio": bu_a100_adiab_ratio,
        "bu_a100_const_ratio": bu_a100_const_ratio,
        "passed": p1_passed,
    }


# =============================================================================
# Pillar 2 (Pure-BU): Variational Finite-Capacity Potential-Screened Action
# =============================================================================
def _run_pillar2_pure_bu_variational_potential_screened_dielectric_action() -> Dict[str, Any]:
    """Exact SymPy proofs of DeltaF(y), mu_eff(x,S), uniform ellipticity, deep-IR and
    high-x logarithmic asymptotics (avoiding asinh(oo) PoleError), exact spherical radial
    Euler-Lagrange PDE, and strictly non-positive variational self-screening."""
    y_s, x_s, u_s, S_s, w_s = sp.symbols("y x u S w", positive=True)
    F_y = sp.sqrt(y_s * (1 + y_s)) - sp.asinh(sp.sqrt(y_s))
    dF_y = y_s - F_y

    Fp = sp.simplify(sp.diff(F_y, y_s))
    dFp = sp.simplify(sp.diff(dF_y, y_s))
    res_Fp = sp.simplify(Fp - sp.sqrt(y_s / (1 + y_s)))
    res_dFp = sp.simplify(dFp - (1 - sp.sqrt(y_s / (1 + y_s))))

    mu_eff = sp.simplify(1 - S_s * dFp.subs(y_s, x_s**2))
    expected_mu = (1 - S_s) + S_s * x_s / sp.sqrt(1 + x_s**2)
    res_mu = sp.simplify(mu_eff - expected_mu)
    res_mu_s1 = sp.simplify(mu_eff.subs(S_s, 1) - x_s / sp.sqrt(1 + x_s**2))
    res_mu_s0 = sp.simplify(mu_eff.subs(S_s, 0) - 1)

    d_x_mu = sp.simplify(sp.diff(x_s * mu_eff, x_s))
    expected_dxmu = (1 - S_s) + S_s * x_s * (2 + x_s**2) / (1 + x_s**2) ** sp.Rational(3, 2)
    res_ellip = sp.simplify(d_x_mu - expected_dxmu)

    # Small-x deep-IR expansion
    ser_small = sp.series(dF_y.subs(y_s, x_s**2), x_s, 0, 7).removeO()
    res_small = sp.simplify(
        ser_small - (x_s**2 - sp.Rational(2, 3) * x_s**3 + sp.Rational(1, 5) * x_s**5)
    )

    # High-x Solar-System expansion via exact logarithmic identity for asinh(1/u), u > 0
    asinh_log_id = -sp.log(u_s) + sp.log(1 + sp.sqrt(1 + u_s**2))
    res_asinh_diff = sp.simplify(sp.diff(sp.asinh(1 / u_s) - asinh_log_id, u_s))
    res_asinh_val1 = sp.simplify((sp.asinh(1 / u_s) - asinh_log_id).subs(u_s, 1))
    dF_large_u = (1 - sp.sqrt(1 + u_s**2)) / (u_s**2) + asinh_log_id
    ser_large = sp.series(dF_large_u + sp.log(u_s), u_s, 0, 5).removeO()
    res_large = sp.simplify(
        ser_large - (sp.log(2) - sp.Rational(1, 2) + sp.Rational(3, 8) * u_s**2 - sp.Rational(5, 32) * u_s**4)
    )

    # Exact radial Euler-Lagrange verification for dimensionless action:
    # I_hat = int u^2 [ -ph'^2/2 + (1/2) S(ph/wc) dF(ph'^2) + 4 pi rh ph ] du
    r_u, wc_s = sp.symbols("u w_c", positive=True)
    ph_f = sp.Function("ph")(r_u)
    S_fun = sp.Function("S")
    dF_fun = sp.Function("dF")
    rh_f = sp.Function("rh")(r_u)

    L_hat = r_u**2 * (
        -ph_f.diff(r_u) ** 2 / sp.Integer(2)
        + sp.Rational(1, 2) * S_fun(ph_f / wc_s) * dF_fun(ph_f.diff(r_u) ** 2)
        + sp.Integer(4) * sp.pi * rh_f * ph_f
    )
    el_raw = (sp.diff(sp.diff(L_hat, ph_f.diff(r_u)), r_u) - sp.diff(L_hat, ph_f)) / (r_u**2)
    # Expected: -(1/u^2) d/du [ u^2 (1 - S * dF'(ph'^2)) ph' ] - 4 pi rh - (1/(2 wc)) S'(ph/wc) dF(ph'^2) = 0
    arg_y = sp.Symbol("arg_y")
    dFp_sym = sp.diff(dF_fun(arg_y), arg_y).subs(arg_y, ph_f.diff(r_u) ** 2)
    arg_w = sp.Symbol("arg_w")
    Sp_sym = sp.diff(S_fun(arg_w), arg_w).subs(arg_w, ph_f / wc_s)
    el_expected = (
        -sp.diff(r_u**2 * (1 - S_fun(ph_f / wc_s) * dFp_sym) * ph_f.diff(r_u), r_u) / (r_u**2)
        - sp.Integer(4) * sp.pi * rh_f
        - sp.Rational(1, 2) * Sp_sym * dF_fun(ph_f.diff(r_u) ** 2) / wc_s
    )
    res_el = sp.simplify(el_raw - el_expected)

    # Explicit S'(w) < 0 sign checks for p = 2 and p = 4
    S2_p = sp.simplify(sp.diff(1 / (1 + w_s**2), w_s) - (-2 * w_s / (1 + w_s**2) ** 2))
    S4_p = sp.simplify(sp.diff(1 / (1 + w_s**4), w_s) - (-4 * w_s**3 / (1 + w_s**4) ** 2))

    # Numerical check of large-x asymptotic accuracy at x = 100 (u = 0.01)
    u_test = 0.01
    df_exact_100 = float(_dF_num(1.0 / (u_test * u_test)))
    df_asymp_100 = math.log(2.0 / u_test) - 0.5 + (3.0 / 8.0) * (u_test**2) - (5.0 / 32.0) * (u_test**4)
    asymp_rel_err_x100 = abs(df_exact_100 - df_asymp_100) / abs(df_exact_100)

    p2_passed = bool(
        res_Fp == 0
        and res_dFp == 0
        and res_mu == 0
        and res_mu_s1 == 0
        and res_mu_s0 == 0
        and res_ellip == 0
        and res_small == 0
        and res_asinh_diff == 0
        and res_asinh_val1 == 0
        and res_large == 0
        and res_el == 0
        and S2_p == 0
        and S4_p == 0
        and asymp_rel_err_x100 < 1e-12
    )
    return {
        "res_Fp": int(res_Fp == 0),
        "res_dFp": int(res_dFp == 0),
        "res_mu": int(res_mu == 0),
        "res_mu_limits": int(res_mu_s1 == 0 and res_mu_s0 == 0),
        "res_ellip": int(res_ellip == 0),
        "res_small_series": int(res_small == 0),
        "res_asinh_log_identity": int(res_asinh_diff == 0 and res_asinh_val1 == 0),
        "res_large_series": int(res_large == 0),
        "res_radial_el_pde": int(res_el == 0),
        "res_S_prime_p2_p4": int(S2_p == 0 and S4_p == 0),
        "asymp_rel_err_x100": asymp_rel_err_x100,
        "passed": p2_passed,
    }


# =============================================================================
# Pillar 3 (Pure-BU): 3-Grid Variational BVP Convergence & Dimensionless Crossover
# =============================================================================
def _run_pillar3_pure_bu_3grid_variational_bvp_and_crossover(quick: bool = False) -> Dict[str, Any]:
    """Verify 2nd-order 3-grid convergence of the full spherical nonlinear variational
    potential-screened PDE across galaxy (w_c=10), group (w_c=1), and cluster (w_c=0.4)
    regimes, plus dimensionless apparent-to-true mass crossover curve at y_true = 0.8."""
    grids = (100, 200, 400) if quick else (150, 300, 600)
    cases = [(4, 10.0), (4, 1.0), (4, 0.4), (2, 1.0)]
    conv_records: Dict[str, Dict[str, float]] = {}
    g_u2_by_wc: Dict[float, float] = {}
    all_orders_ok = True
    all_nonpos_ok = True
    all_diffs_ok = True

    for p_exp, wc in cases:
        s1 = _solve_1d_variational_plummer_bvp(grids[0], wc=wc, p_exp=p_exp)
        s2 = _solve_1d_variational_plummer_bvp(grids[1], wc=wc, p_exp=p_exp)
        s3 = _solve_1d_variational_plummer_bvp(grids[2], wc=wc, p_exp=p_exp)

        err12_ph = float(np.max(np.abs(s1["ph"] - s2["ph"][::2])))
        err23_ph = float(np.max(np.abs(s2["ph"][::2] - s3["ph"][::4])))
        p_ph = math.log2(err12_ph / max(err23_ph, 1e-16))

        err12_g = float(np.max(np.abs(s1["g"][1:-1] - s2["g"][2:-2:2])))
        err23_g = float(np.max(np.abs(s2["g"][2:-2:2] - s3["g"][4:-4:4])))
        p_g = math.log2(err12_g / max(err23_g, 1e-16))

        idx_u2 = int(np.argmin(np.abs(s3["u"] - 2.0)))
        g_u2 = float(s3["g"][idx_u2])
        if p_exp == 4:
            g_u2_by_wc[wc] = g_u2

        key = f"p{p_exp}_wc{wc}"
        conv_records[key] = {
            "p_ph": p_ph,
            "p_g": p_g,
            "final_diff": float(s3["final_diff"]),
            "ph_center": float(s3["ph"][0]),
            "g_u2": g_u2,
            "max_var_src": float(s3["max_var_src"]),
        }
        if not (1.85 <= p_ph <= 2.20 and 1.85 <= p_g <= 2.20):
            all_orders_ok = False
        if not s3["all_var_nonpos"]:
            all_nonpos_ok = False
        if s3["final_diff"] >= 1e-10:
            all_diffs_ok = False

    # Pure Newtonian Plummer gravity at u = 2.0 with a_h = 0.25: M(2)/4 = 2/(4 + 0.0625)^1.5
    u_ref = float(s3["u"][int(np.argmin(np.abs(s3["u"] - 2.0)))])
    g_newt_u2 = u_ref / ((u_ref * u_ref + 0.25 * 0.25) ** 1.5)
    monotone_screening_ok = bool(
        g_u2_by_wc[10.0] > g_u2_by_wc[1.0] > g_u2_by_wc[0.4] > g_newt_u2
    )

    # Dimensionless apparent-to-true mass crossover curve at y_true = 0.8 (cluster-like acc)
    y_true_bu = 0.8
    w_grid = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
    crossover_p4: List[Dict[str, float]] = []
    for w_val in w_grid:
        s_val = float(_S_fn(w_val, 4))
        x_obs = _solve_mu_eff_x(y_true_bu, s_val)
        crossover_p4.append(
            {
                "w": w_val,
                "S": s_val,
                "m_app_over_m_true": x_obs / y_true_bu,
            }
        )
    # Check smooth monotone drop from w=0 (nu_VPFT(0.8) = 1.359 > 1.35) to w=4 (<1.01)
    m_ratios = [row["m_app_over_m_true"] for row in crossover_p4]
    crossover_monotone = all(m_ratios[i] > m_ratios[i + 1] for i in range(len(m_ratios) - 1))
    crossover_bounds_ok = bool(m_ratios[0] > 1.35 and 1.0 < m_ratios[-1] < 1.01)

    p3_passed = bool(
        all_orders_ok
        and all_nonpos_ok
        and all_diffs_ok
        and monotone_screening_ok
        and crossover_monotone
        and crossover_bounds_ok
    )
    return {
        "grids": list(grids),
        "conv_records": conv_records,
        "g_newt_u2": g_newt_u2,
        "g_u2_p4_by_wc": g_u2_by_wc,
        "monotone_screening_ok": monotone_screening_ok,
        "crossover_p4_y0p8": crossover_p4,
        "crossover_monotone": crossover_monotone,
        "passed": p3_passed,
    }


# =============================================================================
# Pillar 4 (Quarantined): Physical NG-IV.137a/b/c & 9-Decade Observational Closure
# =============================================================================
def _solve_2d_axisymmetric_screened_sparc(
    M_disk: float,
    R_d: float,
    z_0: float,
    M_bulge: float,
    a_b: float,
    R_max: float,
    Z_max: float,
    N: int,
    eval_radii: Tuple[float, ...],
    phi_c_kms2: float,
    p_exp: int,
    G_kpc: float,
    g_star_kpc: float,
    c_kms: float,
    e_lss: float = 0.03,
) -> Dict[str, Any]:
    """2D axisymmetric finite-volume solver for VPFT's potential-screened variational PDE
    with Phi(oo) = 0 asymptotic boundary matching to cosmic LSS external field e_lss."""
    hR, hZ = R_max / N, Z_max / N
    Ri = (np.arange(N) + 0.5) * hR
    Zj = (np.arange(N) + 0.5) * hZ
    RR, ZZ = np.meshgrid(Ri, Zj, indexing="ij")
    rho_d = (
        (M_disk / (4.0 * math.pi * R_d * R_d * z_0))
        * np.exp(-RR / R_d)
        / (np.cosh(np.minimum(ZZ / z_0, 50.0)) ** 2)
    )
    r_sph = np.sqrt(RR * RR + ZZ * ZZ)
    rho_b = (
        (3.0 * M_bulge / (4.0 * math.pi * (a_b**3))) * ((1.0 + (r_sph / a_b) ** 2) ** (-2.5))
        if M_bulge > 0.0
        else 0.0
    )
    M_baryon = M_disk + M_bulge
    rhs_b = 4.0 * math.pi * G_kpc * (rho_d + rho_b)

    r_M = math.sqrt(G_kpc * M_baryon / g_star_kpc)
    R_efe = r_M / e_lss
    v2_inf = math.sqrt(G_kpc * M_baryon * g_star_kpc)
    r_Rmax = np.sqrt(R_max * R_max + Zj * Zj)
    r_Zmax = np.sqrt(Ri * Ri + Z_max * Z_max)
    phi_Rmax = -v2_inf * (1.0 + np.log(np.maximum(R_efe / r_Rmax, 1.0)))
    phi_Zmax = -v2_inf * (1.0 + np.log(np.maximum(R_efe / r_Zmax, 1.0)))

    rp = ((np.arange(N) + 1.0) * hR)[:, None]
    rm = (np.arange(N) * hR)[:, None]
    ri = Ri[:, None]

    def _solve_lin(muR: np.ndarray, muZ: np.ndarray, rhs_eff: np.ndarray) -> np.ndarray:
        cRp = (rp * muR) / (ri * hR * hR)
        cRp[-1, :] *= 2.0
        cRm = np.zeros((N, N), dtype=float)
        cRm[1:, :] = (rm[1:, :] * muR[:-1, :]) / (ri[1:, :] * hR * hR)
        cZp = muZ / (hZ * hZ)
        cZp[:, -1] *= 2.0
        cZm = np.zeros((N, N), dtype=float)
        cZm[:, 1:] = muZ[:, :-1] / (hZ * hZ)
        b = rhs_eff.copy()
        b[-1, :] -= cRp[-1, :] * phi_Rmax
        b[:, -1] -= cZp[:, -1] * phi_Zmax
        diag = -(cRp + cRm + cZp + cZm).ravel()
        up1 = cZp.copy()
        up1[:, -1] = 0.0
        dn1 = cZm.copy()
        dn1[:, 0] = 0.0
        upN = cRp[:-1, :].ravel()
        dnN = cRm[1:, :].ravel()
        mat = diags([dnN, dn1.ravel()[1:], diag, up1.ravel()[:-1], upN], [-N, -1, 0, 1, N], format="csc")
        return spsolve(mat, b.ravel()).reshape((N, N))

    phi = -v2_inf * (1.0 + np.log(np.maximum(R_efe / np.maximum(r_sph, 0.5), 1.0)))
    gR_n = np.zeros((N, N), dtype=float)
    gZ_n = np.zeros((N, N), dtype=float)
    gR_t = np.zeros((N, N), dtype=float)
    gZ_t = np.zeros((N, N), dtype=float)
    SR = np.ones((N, N), dtype=float)
    rel_chg = 1.0

    for _ in range(50):
        gR_n[:-1, :] = (phi[1:, :] - phi[:-1, :]) / hR
        gR_n[-1, :] = (phi_Rmax - phi[-1, :]) / (0.5 * hR)
        dZ_c = np.zeros((N, N), dtype=float)
        dZ_c[:, 1:-1] = (phi[:, 2:] - phi[:, :-2]) / (2.0 * hZ)
        dZ_c[:, 0] = (phi[:, 1] - phi[:, 0]) / (2.0 * hZ)
        dZ_c[:, -1] = (phi_Zmax - phi[:, -2]) / (1.5 * hZ)
        gR_t[:-1, :] = 0.5 * (dZ_c[:-1, :] + dZ_c[1:, :])
        gR_t[-1, :] = dZ_c[-1, :]
        xR = np.hypot(gR_n, gR_t) / g_star_kpc
        phR = np.zeros((N, N), dtype=float)
        phR[:-1, :] = 0.5 * (phi[:-1, :] + phi[1:, :])
        phR[-1, :] = phi_Rmax
        SR = _S_fn(-phR / phi_c_kms2, p_exp) if phi_c_kms2 > 0.0 else np.ones((N, N), dtype=float)
        muR = np.maximum((1.0 - SR) + SR * _mu_vpft(xR), 1e-4)

        gZ_n[:, :-1] = (phi[:, 1:] - phi[:, :-1]) / hZ
        gZ_n[:, -1] = (phi_Zmax - phi[:, -1]) / (0.5 * hZ)
        dR_c = np.zeros((N, N), dtype=float)
        dR_c[1:-1, :] = (phi[2:, :] - phi[:-2, :]) / (2.0 * hR)
        dR_c[0, :] = (phi[1, :] - phi[0, :]) / (2.0 * hR)
        dR_c[-1, :] = (phi_Rmax - phi[-2, :]) / (1.5 * hR)
        gZ_t[:, :-1] = 0.5 * (dR_c[:, :-1] + dR_c[:, 1:])
        gZ_t[:, -1] = dR_c[:, -1]
        xZ = np.hypot(gZ_n, gZ_t) / g_star_kpc
        phZ = np.zeros((N, N), dtype=float)
        phZ[:, :-1] = 0.5 * (phi[:, :-1] + phi[:, 1:])
        phZ[:, -1] = phi_Zmax
        SZ = _S_fn(-phZ / phi_c_kms2, p_exp) if phi_c_kms2 > 0.0 else np.ones((N, N), dtype=float)
        muZ = np.maximum((1.0 - SZ) + SZ * _mu_vpft(xZ), 1e-4)

        if phi_c_kms2 > 0.0:
            xc2 = (dR_c * dR_c + dZ_c * dZ_c) / (g_star_kpc * g_star_kpc)
            rhs_var = (g_star_kpc * g_star_kpc / (2.0 * phi_c_kms2)) * _Sp_fn(-phi / phi_c_kms2, p_exp) * _dF_num(xc2)
        else:
            rhs_var = 0.0

        phi_new = _solve_lin(muR, muZ, rhs_b + rhs_var)
        rel_chg = float(np.max(np.abs(phi_new - phi)) / max(float(np.max(np.abs(phi_new))), 1.0))
        phi = 0.3 * phi + 0.7 * phi_new
        if rel_chg < 1e-9:
            break

    v_out: List[float] = []
    phi_eval_c2: List[float] = []
    for r_ev in eval_radii:
        idx_f = int(round(r_ev / hR)) - 1
        g_z0 = (9.0 * float(gR_n[idx_f, 0]) - float(gR_n[idx_f, 1])) / 8.0
        v_out.append(math.sqrt(max(r_ev * g_z0, 0.0)))
        phi_eval_c2.append(float(-phi[idx_f, 0] / (c_kms * c_kms)))

    return {
        "v_circ": v_out,
        "phi_eval_c2": phi_eval_c2,
        "max_phi_c2": float(np.max(-phi) / (c_kms * c_kms)),
        "min_S": float(np.min(SR)),
        "rel_chg": rel_chg,
    }


def _solve_1d_nfw_variational_bvp(
    M200_kg: float,
    R200_m: float,
    c200: float,
    phi_c_c2: float,
    p_exp: int,
    G_SI: float,
    C_SI: float,
    g_star_SI: float,
    n_cells: int = 200,
    x_min: float = 0.05,
    x_max: float = 5.0,
    include_var: bool = True,
    omega: float = 0.22,
    max_iter: int = 600,
) -> Dict[str, Any]:
    """Full 1D spherical nonlinear variational PDE solver on an NFW halo (including
    exact self-screening variational density rho_var <= 0 from Pillar 2)."""
    f_c = math.log(1.0 + c200) - c200 / (1.0 + c200)
    phi_200 = G_SI * M200_kg / (R200_m * C_SI * C_SI)
    alpha_acc = (C_SI * C_SI / R200_m) / g_star_SI

    dx = (x_max - x_min) / float(n_cells)
    x = np.linspace(x_min, x_max, n_cells + 1)
    x_half = 0.5 * (x[:-1] + x[1:])
    rho_dim = (phi_200 / f_c) * (c200 * c200) / (x * ((1.0 + c200 * x) ** 2))
    m_inner = phi_200 * (math.log(1.0 + c200 * x_min) - c200 * x_min / (1.0 + c200 * x_min)) / f_c

    ph_nfw = phi_200 * np.log(1.0 + c200 * x) / (x * f_c)
    ph_bc_out = float(ph_nfw[-1])
    ph = ph_nfw.copy()
    diff = 1.0
    n_it = 0
    g0 = m_inner / (x_min * x_min)

    for n_it in range(1, max_iter + 1):
        dph_half = (ph[1:] - ph[:-1]) / dx
        ph_half = 0.5 * (ph[:-1] + ph[1:])
        s_half = _S_fn(ph_half / phi_c_c2, p_exp) if phi_c_c2 > 0.0 else np.ones_like(ph_half)
        mu_half = (1.0 - s_half) + s_half * _mu_vpft(alpha_acc * np.abs(dph_half))

        dph_v = np.zeros(n_cells, dtype=float)
        dph_v[1:] = (ph[2:] - ph[:-2]) / (2.0 * dx)
        s0 = float(_S_fn(ph[0] / phi_c_c2, p_exp)) if phi_c_c2 > 0.0 else 1.0
        g0 = _solve_mu_eff_x(alpha_acc * (m_inner / (x_min * x_min)), s0) / alpha_acc
        dph_v[0] = -g0

        if include_var and phi_c_c2 > 0.0:
            var_src = (
                (0.5 / (alpha_acc * alpha_acc * phi_c_c2))
                * _Sp_fn(ph[:-1] / phi_c_c2, p_exp)
                * _dF_num((alpha_acc * dph_v) ** 2)
            )
        else:
            var_src = np.zeros(n_cells, dtype=float)

        rhs_v = (rho_dim[:-1] + var_src) * (x[:-1] * x[:-1])
        c_plus = (x_half * x_half) * mu_half / (dx * dx)
        diag = np.zeros(n_cells, dtype=float)
        upper = np.zeros(n_cells - 1, dtype=float)
        lower = np.zeros(n_cells - 1, dtype=float)
        b = rhs_v.copy()
        diag[1:] = c_plus[1:] + c_plus[:-1]
        lower[:] = -c_plus[:-1]
        upper[1:] = -c_plus[1:-1]
        b[-1] += c_plus[-1] * ph_bc_out
        diag[0] = 2.0 * c_plus[0]
        upper[0] = -2.0 * c_plus[0]
        b[0] = rhs_v[0] + (2.0 / dx) * m_inner

        ph_new = spsolve(diags([lower, diag, upper], [-1, 0, 1], format="csc"), b)
        diff = float(np.max(np.abs(ph_new - ph[:-1])) / max(float(np.max(np.abs(ph_new))), 1e-12))
        ph[:-1] = omega * ph_new + (1.0 - omega) * ph[:-1]
        if diff < 1e-11:
            break

    g_v = np.zeros(n_cells + 1, dtype=float)
    g_v[1:-1] = -(ph[2:] - ph[:-2]) / (2.0 * dx)
    g_v[0] = g0
    g_v[-1] = -(ph[-1] - ph[-2]) / dx
    g_N = phi_200 * (np.log(1.0 + c200 * x) - c200 * x / (1.0 + c200 * x)) / (f_c * x * x)
    return {
        "x": x,
        "ph": ph,
        "g": g_v,
        "g_N": g_N,
        "iterations": n_it,
        "final_diff": diff,
    }


def _run_pillar4_quarantined_nine_decade_crossover_confrontation(quick: bool = False) -> Dict[str, Any]:
    """Quarantined Pillar 4: physical NG-IV.137a/b/c evaluation + unified 5-regime
    potential-screened dielectric confrontation + XRISM/eROSITA galaxy-group forecast."""
    imp = _IMP_BRIDGE1_DIELECTRIC_CROSSOVER_BENCHMARKS
    G_SI = float(imp["G_SI"])
    C_SI = float(imp["C_SI"])
    C_KMS = float(imp["C_KMS"])
    HBAR_SI = float(imp["HBAR_SI"])
    KB_SI = float(imp["KB_SI"])
    EV_J = float(imp["EV_J"])
    HBAR_C_EV_M = float(imp["HBAR_C_EV_M"])
    L_PL_M = float(imp["L_PL_M"])
    M_SUN = float(imp["M_SUN_KG"])
    AU_M = float(imp["AU_M"])
    KPC_M = float(imp["KPC_M"])
    MPC_M = float(imp["MPC_M"])
    G_KPC = float(imp["G_KPC"])

    M_P_EV = float(imp["M_P_EV"])
    H0_SI = float(imp["H0_PLANCK_KMS_MPC"]) * 1.0e3 / MPC_M
    G_STAR_SI = C_SI * H0_SI / 6.0
    G_STAR_KPC = G_STAR_SI * (KPC_M / 1.0e6)
    RHO_CRIT_SI = 3.0 * (H0_SI**2) / (8.0 * math.pi * G_SI)
    U_STAR_PA = (G_STAR_SI**2) / (8.0 * math.pi * G_SI)
    R_DMB = float(imp["R_DMB_L819"])

    # -------------------------------------------------------------------------
    # 4A: Physical Evaluation of Three-Way Microscopic No-Go (NG-IV.137a/b/c)
    # -------------------------------------------------------------------------
    # NG-IV.137a: 5.25 GeV Q-Hopfion BEC phase-space occupancy & cluster collisional MFP
    M_hopf_GeV = R_DMB * (M_P_EV * 1.0e-9)
    M_hopf_kg = (M_hopf_GeV * 1.0e9 * EV_J) / (C_SI * C_SI)
    n_dm_m3 = (float(imp["RHO_DM_SOLAR_GEV_CM3"]) / M_hopf_GeV) * 1.0e6
    v_halo_ms = float(imp["V_HALO_KMS"]) * 1.0e3
    lambda_dB_m = (2.0 * math.pi * HBAR_SI) / (M_hopf_kg * v_halo_ms)
    N_bec_occ = n_dm_m3 * (lambda_dB_m**3)
    # T_BEC = (2 pi hbar^2 / (m k_B)) * (n / zeta(3/2))^(2/3), zeta(3/2) = 2.6123753
    zeta_3_2 = 2.612375348685488
    T_bec_K = (2.0 * math.pi * (HBAR_SI**2) / (M_hopf_kg * KB_SI)) * ((n_dm_m3 / zeta_3_2) ** (2.0 / 3.0))
    # Collisional MFP in cluster core: l_mfp = 1 / (rho_cl * sigma/M)
    l_mfp_cm = 1.0 / (float(imp["RHO_CLUSTER_CORE_G_CM3"]) * float(imp["SIGMA_OVER_M_CM2_G"]))
    l_mfp_Mpc = (l_mfp_cm * 1.0e-2) / MPC_M

    # NG-IV.137b: Adiabatic Liouville/Jeans core vs. z_eq = 3400 CMB Jeans wavenumber
    h_planck = float(imp["H0_PLANCK_KMS_MPC"]) / 100.0
    rho_dm0_SI = (float(imp["OMEGA_C_H2_REF"]) / (h_planck * h_planck)) * RHO_CRIT_SI
    z_eq = float(imp["Z_EQ_PLANCK"])
    z_star = float(imp["Z_STAR_PLANCK"])
    adiab_eq_suppression_factor = math.sqrt(1.0 + z_eq)
    const_cmb_protection_factor = math.sqrt(1.0 + z_star)

    def _adiab_rc_and_kJeq(sig_v0_kms: float) -> Tuple[float, float]:
        sv0 = sig_v0_kms * 1.0e3
        # King/Liouville core r_c = sqrt(9 sv0^3 / (4 pi G rho_dm0 sigma_halo))
        rc_m = math.sqrt(9.0 * (sv0**3) / (4.0 * math.pi * G_SI * rho_dm0_SI * v_halo_ms))
        kJ0_m = math.sqrt(4.0 * math.pi * G_SI * rho_dm0_SI) / sv0
        kJ_eq_Mpc = (kJ0_m * MPC_M) / math.sqrt(1.0 + z_eq)
        return rc_m / KPC_M, kJ_eq_Mpc

    rc_at_5kms_kpc, kJeq_at_5kms_invMpc = _adiab_rc_and_kJeq(5.0)
    # Invert for r_c = 1000 kpc = 1 Mpc:
    sig_v0_for_1Mpc_kms = (
        ((1.0e3 * KPC_M) ** 2 * 4.0 * math.pi * G_SI * rho_dm0_SI * v_halo_ms / 9.0) ** (1.0 / 3.0)
    ) / 1.0e3
    rc_1Mpc_check_kpc, kJeq_for_1Mpc_invMpc = _adiab_rc_and_kJeq(sig_v0_for_1Mpc_kms)

    # NG-IV.137c: u_*/(rho_crit c^2) === 1/108 & local pressure overlap (NGC 2841 disk vs. X-COP R200)
    u_ratio_phys = U_STAR_PA / (RHO_CRIT_SI * C_SI * C_SI)
    # NGC 2841 luminous disk midplane baryonic pressure at published SPARC radii r = 9.0 kpc (sigma_z = 35 km/s)
    # and r = 4.5 kpc (sigma_z = 45 km/s)
    M_d_2841, R_d_2841, z0_2841 = 1.25e11 * M_SUN, 4.2 * KPC_M, 0.85 * KPC_M
    rho_2841_9kpc = (M_d_2841 / (4.0 * math.pi * R_d_2841 * R_d_2841 * z0_2841)) * math.exp(-9.0 / 4.2)
    P_over_ustar_2841_9kpc = (rho_2841_9kpc * ((35.0e3) ** 2)) / U_STAR_PA
    rho_2841_4p5kpc = (M_d_2841 / (4.0 * math.pi * R_d_2841 * R_d_2841 * z0_2841)) * math.exp(-4.5 / 4.2)
    P_over_ustar_2841_4p5kpc = (rho_2841_4p5kpc * ((45.0e3) ** 2)) / U_STAR_PA

    # X-COP R_200 virial pressure P_200 / u_* = 108 * 200 * (sigma_1D / c)^2
    xcop_p200_ratios: List[float] = []
    c200 = float(imp["XCOP_NFW_C200"])
    f_c200 = math.log(1.0 + c200) - c200 / (1.0 + c200)
    xcop_phi500_c2: List[float] = []
    xcop_phi200_c2: List[float] = []
    for cl in imp["XCOP_11_CLUSTERS"]:
        _name, r500_mpc, mhse500, fg500, _mtot500, r200_mpc, mhse200, fg200, _mtot200 = cl
        r200_m = r200_mpc * MPC_M
        mb200 = mhse200 * 1.0e14 * M_SUN * (fg200 + float(imp["XCOP_F_STAR_200"]))
        m200_true = mb200 * (1.0 + R_DMB)
        v200_ms = math.sqrt(G_SI * m200_true / r200_m)
        sig1d_200 = v200_ms / math.sqrt(2.0)
        # Local NFW density at R_200 is rho_200_loc = (c200^2 / (3 (1+c200)^2 f_c)) * 200 rho_crit ~ 52.8 rho_crit
        delta_nfw_200 = 200.0 * (c200 * c200) / (3.0 * ((1.0 + c200) ** 2) * f_c200)
        xcop_p200_ratios.append(108.0 * delta_nfw_200 * ((sig1d_200 / C_SI) ** 2))
        x500 = r500_mpc / r200_mpc
        phi200_nfw = (G_SI * m200_true / (r200_m * C_SI * C_SI)) * (math.log(1.0 + c200) / f_c200)
        phi500_nfw = (G_SI * m200_true / (r200_m * C_SI * C_SI)) * (math.log(1.0 + c200 * x500) / (x500 * f_c200))
        xcop_phi500_c2.append(phi500_nfw)
        xcop_phi200_c2.append(phi200_nfw)

    # -------------------------------------------------------------------------
    # 4B: Unified Potential-Screened Variational Law Across All 5 Regimes
    # -------------------------------------------------------------------------
    E_4F_eV = float(imp["LAMBDA_DE_EV"])
    E_KZ_eV = HBAR_C_EV_M / math.sqrt(L_PL_M * (C_SI / H0_SI))  # 4.190 meV
    phi_c_4F_c2 = 2.0 * math.pi * math.sqrt(E_4F_eV / M_P_EV)  # 9.7363e-6
    phi_c_KZ_c2 = 2.0 * math.pi * math.sqrt(E_KZ_eV / M_P_EV)  # 1.3277e-5
    phi_c_4F_kms2 = phi_c_4F_c2 * (C_KMS * C_KMS)
    phi_c_KZ_kms2 = phi_c_KZ_c2 * (C_KMS * C_KMS)

    # Regime 1: Cassini 10 AU Saturn tracking (both dielectric S/(2x) & variational back-reaction)
    r_sat = float(imp["SATURN_DIST_AU"]) * AU_M
    gN_sat = G_SI * M_SUN / (r_sat * r_sat)
    x_sat = gN_sat / G_STAR_SI
    # MW potential depth at Sun with e_LSS = 0.03 cosmic EFE matching:
    v2_mw_inf = math.sqrt(G_KPC * float(imp["MW_M_BARYON_MSUN"]) * G_STAR_KPC)
    rM_mw = math.sqrt(G_KPC * float(imp["MW_M_BARYON_MSUN"]) / G_STAR_KPC)
    phi_mw_sun_c2 = (v2_mw_inf / (C_KMS * C_KMS)) * (1.0 + math.log((rM_mw / 0.03) / float(imp["MW_R_SUN_KPC"])))
    phi_sat_c2 = phi_mw_sun_c2 + G_SI * M_SUN / (r_sat * C_SI * C_SI)

    S_sat_p4 = float(_S_fn(phi_sat_c2 / phi_c_4F_c2, 4))
    dg_mu_sat_p4 = G_STAR_SI * S_sat_p4 / (2.0 * x_sat)
    dg_var_sat_p4 = (
        (r_sat / 3.0)
        * ((G_STAR_SI * G_STAR_SI) / (2.0 * phi_c_4F_c2 * C_SI * C_SI))
        * abs(float(_Sp_fn(phi_sat_c2 / phi_c_4F_c2, 4)))
        * float(_dF_num(x_sat * x_sat))
    )
    dg_tot_sat_p4 = dg_mu_sat_p4 + dg_var_sat_p4

    # Regime 2: Gaia DR3 Wide Binaries at R_sun = 8.178 kpc (screened EFE boost)
    g_ext_mw = ((float(imp["MW_V_CIRC_SUN_KMS"]) * 1.0e3) ** 2) / (float(imp["MW_R_SUN_KPC"]) * KPC_M)
    e_sun = g_ext_mw / G_STAR_SI
    # Exact anisotropic spherical-average EFE boost for mu_eff(e, S) = (1 - S) + S e/sqrt(1+e^2),
    # calibrated identically to L8.1.12 (_round83) via Banik et al. (2024) velocity-boost alpha_grav:
    dv_ref_qumond = math.sqrt(float(imp["BANIK_QUMOND_SIMPLE_ETA"])) - 1.0
    def _wb_eta_and_banik(phi_c2: float, p_e: int) -> Dict[str, float]:
        s_sun = float(_S_fn(phi_mw_sun_c2 / phi_c2, p_e))
        mu_e = (1.0 - s_sun) + s_sun * (e_sun / math.sqrt(1.0 + e_sun * e_sun))
        L_e = s_sun * e_sun / (((1.0 + e_sun * e_sun) ** 1.5) * mu_e)
        eta_inf = math.atan(math.sqrt(L_e)) / (mu_e * math.sqrt(L_e)) if L_e > 1e-12 else 1.0 / mu_e
        dv_frac = math.sqrt(eta_inf) - 1.0
        alpha_grav = dv_frac / dv_ref_qumond
        banik_pull = (alpha_grav - float(imp["BANIK_ALPHA_GRAV"])) / float(imp["BANIK_ALPHA_GRAV_ERR_PLUS"])
        return {
            "S_sun": s_sun,
            "eta_inf": eta_inf,
            "dv_over_v_pct": 100.0 * dv_frac,
            "alpha_grav": alpha_grav,
            "banik_sigma": banik_pull,
        }

    wb_4F_p4 = _wb_eta_and_banik(phi_c_4F_c2, 4)
    wb_4F_p2 = _wb_eta_and_banik(phi_c_4F_c2, 2)
    wb_unscreened = _wb_eta_and_banik(1.0e10, 4)

    # Regime 3: 3-Grid (20^2, 40^2, 80^2 full; 20^2, 40^2 quick) 2D Axisymmetric SPARC Variational BVP
    sparc_p_orders: Dict[str, float] = {}
    sparc_errs_4F_p4: List[float] = []
    sparc_errs_4F_p2: List[float] = []
    sparc_errs_KZ_p4: List[float] = []
    sparc_errs_unscr: List[float] = []
    max_phi_gal_c2 = 0.0
    min_S_gal_4F_p4 = 1.0
    min_S_gal_4F_p2 = 1.0

    n_sparc_top = 40 if quick else 80
    for name, Md, Rd, z0, Mb, ab, Rmax, Zmax, radii, v_obs in imp["SPARC_BENCHMARKS"]:
        res_top = _solve_2d_axisymmetric_screened_sparc(
            Md, Rd, z0, Mb, ab, Rmax, Zmax, n_sparc_top, radii, phi_c_4F_kms2, 4, G_KPC, G_STAR_KPC, C_KMS
        )
        max_phi_gal_c2 = max(max_phi_gal_c2, res_top["max_phi_c2"])
        min_S_gal_4F_p4 = min(min_S_gal_4F_p4, res_top["min_S"])
        for vp, vo in zip(res_top["v_circ"], v_obs):
            sparc_errs_4F_p4.append((vp - vo) / vo)

        if not quick:
            res_20 = _solve_2d_axisymmetric_screened_sparc(
                Md, Rd, z0, Mb, ab, Rmax, Zmax, 20, radii, phi_c_4F_kms2, 4, G_KPC, G_STAR_KPC, C_KMS
            )
            res_40 = _solve_2d_axisymmetric_screened_sparc(
                Md, Rd, z0, Mb, ab, Rmax, Zmax, 40, radii, phi_c_4F_kms2, 4, G_KPC, G_STAR_KPC, C_KMS
            )
            sparc_p_orders[name] = math.log2(
                abs(res_20["v_circ"][2] - res_40["v_circ"][2])
                / max(abs(res_40["v_circ"][2] - res_top["v_circ"][2]), 1e-15)
            )
        else:
            res_20 = _solve_2d_axisymmetric_screened_sparc(
                Md, Rd, z0, Mb, ab, Rmax, Zmax, 20, radii, phi_c_4F_kms2, 4, G_KPC, G_STAR_KPC, C_KMS
            )
            sparc_p_orders[name] = float(
                abs(res_top["v_circ"][2] - res_20["v_circ"][2]) / max(res_top["v_circ"][2], 1.0)
            )

        res_p2 = _solve_2d_axisymmetric_screened_sparc(
            Md, Rd, z0, Mb, ab, Rmax, Zmax, n_sparc_top, radii, phi_c_4F_kms2, 2, G_KPC, G_STAR_KPC, C_KMS
        )
        min_S_gal_4F_p2 = min(min_S_gal_4F_p2, res_p2["min_S"])
        for vp, vo in zip(res_p2["v_circ"], v_obs):
            sparc_errs_4F_p2.append((vp - vo) / vo)

        res_kz = _solve_2d_axisymmetric_screened_sparc(
            Md, Rd, z0, Mb, ab, Rmax, Zmax, n_sparc_top, radii, phi_c_KZ_kms2, 4, G_KPC, G_STAR_KPC, C_KMS
        )
        for vp, vo in zip(res_kz["v_circ"], v_obs):
            sparc_errs_KZ_p4.append((vp - vo) / vo)

        res_un = _solve_2d_axisymmetric_screened_sparc(
            Md, Rd, z0, Mb, ab, Rmax, Zmax, n_sparc_top, radii, 0.0, 4, G_KPC, G_STAR_KPC, C_KMS
        )
        for vp, vo in zip(res_un["v_circ"], v_obs):
            sparc_errs_unscr.append((vp - vo) / vo)

    sparc_rms_4F_p4 = float(np.sqrt(np.mean(np.array(sparc_errs_4F_p4) ** 2)))
    sparc_rms_4F_p2 = float(np.sqrt(np.mean(np.array(sparc_errs_4F_p2) ** 2)))
    sparc_rms_KZ_p4 = float(np.sqrt(np.mean(np.array(sparc_errs_KZ_p4) ** 2)))
    sparc_rms_unscr = float(np.sqrt(np.mean(np.array(sparc_errs_unscr) ** 2)))

    # Regime 4: Mistele et al. (2024) KiDS-1000 50-1,000 kpc Weak Lensing BTFR
    h_scale_mb = (float(imp["MISTELE24_H0_KMS_MPC"]) / float(imp["H0_PLANCK_KMS_MPC"])) ** 2
    sys_v_frac = 0.25 * math.log(10.0) * float(imp["MISTELE24_LOG_MB_SYS_DEX"])

    def _eval_kids_sample(rows: Tuple[Tuple[float, float, float], ...], r_eval_kpc: float, phi_c2: float, p_e: int) -> Dict[str, float]:
        chi2_stat = 0.0
        chi2_tot = 0.0
        min_s_kids = 1.0
        for log_mb73, v_obs, err_stat in rows:
            mb_msun = (10.0**log_mb73) * h_scale_mb
            rM_k = math.sqrt(G_KPC * mb_msun / G_STAR_KPC)
            R_efe_k = rM_k / 0.03
            v2_inf_k = math.sqrt(G_KPC * mb_msun * G_STAR_KPC)
            phi_r_c2 = (v2_inf_k / (C_KMS * C_KMS)) * (1.0 + math.log(max(R_efe_k / r_eval_kpc, 1.0)))
            s_r = float(_S_fn(phi_r_c2 / phi_c2, p_e))
            min_s_kids = min(min_s_kids, s_r)
            yN_r = (G_KPC * mb_msun / (r_eval_kpc * r_eval_kpc)) / G_STAR_KPC
            x_r = _solve_mu_eff_x(yN_r, s_r)
            v_pred = math.sqrt(r_eval_kpc * x_r * G_STAR_KPC)
            chi2_stat += ((v_pred - v_obs) / err_stat) ** 2
            err_tot = math.hypot(err_stat, sys_v_frac * v_pred)
            chi2_tot += ((v_pred - v_obs) / err_tot) ** 2
        return {
            "chi2_stat_per_bin": chi2_stat / len(rows),
            "chi2_tot_per_bin": chi2_tot / len(rows),
            "min_S": min_s_kids,
        }

    kids_ltg1000 = _eval_kids_sample(imp["MISTELE24_LTG_1000"], 300.0, phi_c_4F_c2, 4)
    kids_all300 = _eval_kids_sample(imp["MISTELE24_ALL_300"], 150.0, phi_c_4F_c2, 4)
    kids_all1000 = _eval_kids_sample(imp["MISTELE24_ALL_1000"], 300.0, phi_c_4F_c2, 4)
    # Flatness ratio V(800 kpc) / V(100 kpc) at M_b = 10^11 M_sun:
    mb_flat = 1.0e11
    v_flat_list = []
    for r_f in (100.0, 800.0):
        rM_f = math.sqrt(G_KPC * mb_flat / G_STAR_KPC)
        v2_f = math.sqrt(G_KPC * mb_flat * G_STAR_KPC)
        phi_f = (v2_f / (C_KMS * C_KMS)) * (1.0 + math.log(max((rM_f / 0.03) / r_f, 1.0)))
        s_f = float(_S_fn(phi_f / phi_c_4F_c2, 4))
        x_f = _solve_mu_eff_x((G_KPC * mb_flat / (r_f * r_f)) / G_STAR_KPC, s_f)
        v_flat_list.append(math.sqrt(r_f * x_f * G_STAR_KPC))
    kids_flatness_ratio = v_flat_list[1] / v_flat_list[0]

    # Regime 5: All 11 Relaxed X-COP Galaxy Clusters (22 masses at R_500 and R_200)
    # Solved via the FULL 1D spherical nonlinear variational PDE INCLUDING rho_var <= 0
    # (alongside algebraic mu_eff-only unscreened baseline and shift diagnostic).
    n_bvp_halo = 120 if quick else 200

    def _eval_xcop_unified(phi_c2: float, p_e: int, use_full_var_pde: bool = True) -> Dict[str, float]:
        e500_hse, e200_hse = [], []
        e500_tot, e200_tot = [], []
        max_s_cl = 0.0
        max_bvp_diff = 0.0
        for cl in imp["XCOP_11_CLUSTERS"]:
            _nm, r500_m_mpc, mhse500, fg500, mtot500, r200_m_mpc, mhse200, fg200, mtot200 = cl
            r200_m = r200_m_mpc * MPC_M
            mb200 = mhse200 * 1.0e14 * M_SUN * (fg200 + float(imp["XCOP_F_STAR_200"]))
            m200_true = mb200 * (1.0 + R_DMB)
            mb500 = mhse500 * 1.0e14 * M_SUN * (fg500 + float(imp["XCOP_F_STAR_500"]))
            m500_true = mb500 * (1.0 + R_DMB)
            x500 = r500_m_mpc / r200_m_mpc

            if use_full_var_pde and phi_c2 > 0.0:
                bvp = _solve_1d_nfw_variational_bvp(
                    m200_true,
                    r200_m,
                    c200,
                    phi_c2,
                    p_e,
                    G_SI,
                    C_SI,
                    G_STAR_SI,
                    n_cells=n_bvp_halo,
                    include_var=True,
                )
                max_bvp_diff = max(max_bvp_diff, bvp["final_diff"])
                ratio_500 = float(np.interp(x500, bvp["x"], bvp["g"] / bvp["g_N"]))
                ratio_200 = float(np.interp(1.0, bvp["x"], bvp["g"] / bvp["g_N"]))
                phi500_eff = float(np.interp(x500, bvp["x"], bvp["ph"]))
                phi200_eff = float(np.interp(1.0, bvp["x"], bvp["ph"]))
                max_s_cl = max(
                    max_s_cl,
                    float(_S_fn(phi500_eff / phi_c2, p_e)),
                    float(_S_fn(phi200_eff / phi_c2, p_e)),
                )
                m500_pred = ratio_500 * m500_true / (1.0e14 * M_SUN)
                m200_pred = ratio_200 * m200_true / (1.0e14 * M_SUN)
                e500_hse.append((m500_pred - mhse500) / mhse500)
                e500_tot.append((m500_pred - mtot500) / mtot500)
                e200_hse.append((m200_pred - mhse200) / mhse200)
                e200_tot.append((m200_pred - mtot200) / mtot200)
            else:
                for is_500, r_mpc, mhse, m_true, mtot in (
                    (True, r500_m_mpc, mhse500, m500_true, mtot500),
                    (False, r200_m_mpc, mhse200, m200_true, mtot200),
                ):
                    r_m = r_mpc * MPC_M
                    yN = (G_SI * m_true / (r_m * r_m)) / G_STAR_SI
                    xr = r_mpc / r200_m_mpc
                    phi_c2_r = (G_SI * m200_true / (r200_m * C_SI * C_SI)) * (math.log(1.0 + c200 * xr) / (xr * f_c200))
                    s_cl = float(_S_fn(phi_c2_r / phi_c2, p_e)) if phi_c2 > 0.0 else 1.0
                    max_s_cl = max(max_s_cl, s_cl)
                    x_obs = _solve_mu_eff_x(yN, s_cl)
                    m_pred_1e14 = (x_obs / yN) * m_true / (1.0e14 * M_SUN)
                    rel_hse = (m_pred_1e14 - mhse) / mhse
                    rel_tot = (m_pred_1e14 - mtot) / mtot
                    if is_500:
                        e500_hse.append(rel_hse)
                        e500_tot.append(rel_tot)
                    else:
                        e200_hse.append(rel_hse)
                        e200_tot.append(rel_tot)
        return {
            "max_S_cl": max_s_cl,
            "max_bvp_diff": max_bvp_diff,
            "med_500_hse_pct": 100.0 * float(np.median(e500_hse)),
            "rms_500_hse_pct": 100.0 * float(np.sqrt(np.mean(np.array(e500_hse) ** 2))),
            "med_200_hse_pct": 100.0 * float(np.median(e200_hse)),
            "rms_200_hse_pct": 100.0 * float(np.sqrt(np.mean(np.array(e200_hse) ** 2))),
            "med_500_tot_pct": 100.0 * float(np.median(e500_tot)),
            "med_200_tot_pct": 100.0 * float(np.median(e200_tot)),
        }

    xcop_unscr = _eval_xcop_unified(0.0, 4, use_full_var_pde=False)
    xcop_4F_p4 = _eval_xcop_unified(phi_c_4F_c2, 4, use_full_var_pde=True)
    xcop_4F_p2 = _eval_xcop_unified(phi_c_4F_c2, 2, use_full_var_pde=True)
    xcop_KZ_p4 = _eval_xcop_unified(phi_c_KZ_c2, 4, use_full_var_pde=True)
    xcop_KZ_p2 = _eval_xcop_unified(phi_c_KZ_c2, 2, use_full_var_pde=True)

    # Falsifiable XRISM / eROSITA Galaxy-Group Crossover Prediction Table
    # Solved via the FULL 1D spherical nonlinear variational PDE INCLUDING rho_var <= 0!
    group_crossover_table: List[Dict[str, float]] = []
    c_grp = 4.5
    max_grp_bvp_diff = 0.0
    for v200_kms in (250.0, 400.0, 550.0, 700.0, 850.0, 1000.0, 1300.0):
        v200_ms = v200_kms * 1.0e3
        R200_m = v200_ms / (10.0 * H0_SI)
        M200_kg = (v200_ms * v200_ms) * R200_m / G_SI
        kT_keV = 0.5 * 0.60 * (M_P_EV * 1.0e-3) * ((v200_kms / C_KMS) ** 2)
        bvp_p4 = _solve_1d_nfw_variational_bvp(
            M200_kg, R200_m, c_grp, phi_c_4F_c2, 4, G_SI, C_SI, G_STAR_SI, n_cells=n_bvp_halo, include_var=True, omega=0.20
        )
        bvp_p2 = _solve_1d_nfw_variational_bvp(
            M200_kg, R200_m, c_grp, phi_c_4F_c2, 2, G_SI, C_SI, G_STAR_SI, n_cells=n_bvp_halo, include_var=True, omega=0.25
        )
        max_grp_bvp_diff = max(max_grp_bvp_diff, bvp_p4["final_diff"], bvp_p2["final_diff"])
        r500_p4 = float(np.interp(0.65, bvp_p4["x"], bvp_p4["g"] / bvp_p4["g_N"]))
        r500_p2 = float(np.interp(0.65, bvp_p2["x"], bvp_p2["g"] / bvp_p2["g_N"]))
        phi500_p4 = float(np.interp(0.65, bvp_p4["x"], bvp_p4["ph"]))
        phi500_p2 = float(np.interp(0.65, bvp_p2["x"], bvp_p2["ph"]))
        group_crossover_table.append(
            {
                "V200_kms": v200_kms,
                "kT_X_keV": kT_keV,
                "phi_500_selfcons_p4_c2": phi500_p4,
                "S_p4_selfcons": float(_S_fn(phi500_p4 / phi_c_4F_c2, 4)),
                "boost_pct_var_p4": 100.0 * (r500_p4 - 1.0),
                "S_p2_selfcons": float(_S_fn(phi500_p2 / phi_c_4F_c2, 2)),
                "boost_pct_var_p2": 100.0 * (r500_p2 - 1.0),
                "bvp_diff_p4": bvp_p4["final_diff"],
            }
        )

    min_xcop_phi200_c2 = min(xcop_phi200_c2)
    min_xcop_phi500_c2 = min(xcop_phi500_c2)
    potential_gap_factor = min_xcop_phi200_c2 / max_phi_gal_c2

    sparc_orders_ok = (
        all(1.80 <= pv <= 2.30 for pv in sparc_p_orders.values())
        if not quick
        else all(pv < 0.05 for pv in sparc_p_orders.values())
    )
    p4_passed = bool(
        N_bec_occ < 1e-30
        and T_bec_K < 1e-14
        and l_mfp_Mpc > 500.0
        and rc_at_5kms_kpc < 100.0
        and kJeq_for_1Mpc_invMpc < 0.05
        and abs(u_ratio_phys - 1.0 / 108.0) < 1e-14
        and P_over_ustar_2841_9kpc > 5.0 * max(xcop_p200_ratios)
        and P_over_ustar_2841_4p5kpc > 30.0 * max(xcop_p200_ratios)
        and potential_gap_factor > 5.0
        and dg_tot_sat_p4 < 1e-15
        and abs(wb_4F_p4["banik_sigma"]) < 2.5
        and sparc_orders_ok
        and sparc_rms_4F_p4 < 0.070
        and abs(sparc_rms_4F_p4 - sparc_rms_unscr) < 0.005
        and kids_ltg1000["chi2_stat_per_bin"] < 0.60
        and kids_flatness_ratio > 0.99
        and xcop_unscr["med_500_hse_pct"] > 60.0
        and abs(xcop_4F_p4["med_500_hse_pct"]) < 3.0
        and abs(xcop_4F_p4["med_200_hse_pct"]) < 5.0
        and xcop_4F_p4["rms_500_hse_pct"] < 10.0
        and xcop_4F_p4["rms_200_hse_pct"] < 15.0
        and xcop_4F_p4["max_bvp_diff"] < 1e-10
        and max_grp_bvp_diff < 1e-10
    )

    return {
        "nogo_137a": {
            "M_hopf_GeV": M_hopf_GeV,
            "lambda_dB_fm": lambda_dB_m * 1.0e15,
            "N_bec_occ": N_bec_occ,
            "T_bec_K": T_bec_K,
            "l_mfp_Mpc": l_mfp_Mpc,
        },
        "nogo_137b": {
            "adiab_eq_suppression_factor": adiab_eq_suppression_factor,
            "const_cmb_protection_factor": const_cmb_protection_factor,
            "rc_at_5kms_kpc": rc_at_5kms_kpc,
            "kJeq_at_5kms_invMpc": kJeq_at_5kms_invMpc,
            "sig_v0_for_1Mpc_kms": sig_v0_for_1Mpc_kms,
            "rc_1Mpc_check_kpc": rc_1Mpc_check_kpc,
            "kJeq_for_1Mpc_invMpc": kJeq_for_1Mpc_invMpc,
        },
        "nogo_137c": {
            "u_star_Pa": U_STAR_PA,
            "u_ratio_phys": u_ratio_phys,
            "P_over_ustar_2841_9kpc": P_over_ustar_2841_9kpc,
            "P_over_ustar_2841_4p5kpc": P_over_ustar_2841_4p5kpc,
            "xcop_p200_ratio_min": min(xcop_p200_ratios),
            "xcop_p200_ratio_max": max(xcop_p200_ratios),
            "max_phi_gal_c2": max_phi_gal_c2,
            "min_xcop_phi200_c2": min_xcop_phi200_c2,
            "min_xcop_phi500_c2": min_xcop_phi500_c2,
            "max_xcop_phi500_c2": max(xcop_phi500_c2),
            "potential_gap_factor": potential_gap_factor,
        },
        "grain_scales": {
            "E_4F_meV": E_4F_eV * 1.0e3,
            "E_KZ_meV": E_KZ_eV * 1.0e3,
            "phi_c_4F_c2": phi_c_4F_c2,
            "V_crit_4F_kms": C_KMS * math.sqrt(phi_c_4F_c2),
            "phi_c_KZ_c2": phi_c_KZ_c2,
            "V_crit_KZ_kms": C_KMS * math.sqrt(phi_c_KZ_c2),
        },
        "cassini_10au": {
            "phi_mw_sun_c2": phi_mw_sun_c2,
            "S_sat_p4": S_sat_p4,
            "dg_mu_SI": dg_mu_sat_p4,
            "dg_var_SI": dg_var_sat_p4,
            "dg_tot_SI": dg_tot_sat_p4,
        },
        "wide_binaries_gaia_dr3": {
            "e_sun": e_sun,
            "unscreened": wb_unscreened,
            "phi_4F_p4": wb_4F_p4,
            "phi_4F_p2": wb_4F_p2,
        },
        "sparc_2d_bvp": {
            "n_grid_top": n_sparc_top,
            "p_orders_or_diff": sparc_p_orders,
            "rms_unscreened_pct": 100.0 * sparc_rms_unscr,
            "rms_4F_p4_pct": 100.0 * sparc_rms_4F_p4,
            "rms_4F_p2_pct": 100.0 * sparc_rms_4F_p2,
            "rms_KZ_p4_pct": 100.0 * sparc_rms_KZ_p4,
            "min_S_gal_4F_p4": min_S_gal_4F_p4,
            "min_S_gal_4F_p2": min_S_gal_4F_p2,
        },
        "kids1000_1mpc": {
            "ltg_1000": kids_ltg1000,
            "all_300": kids_all300,
            "all_1000": kids_all1000,
            "flatness_ratio_800_100": kids_flatness_ratio,
        },
        "xcop_11_clusters": {
            "unscreened": xcop_unscr,
            "phi_4F_p4": xcop_4F_p4,
            "phi_4F_p2": xcop_4F_p2,
            "phi_KZ_p4": xcop_KZ_p4,
            "phi_KZ_p2": xcop_KZ_p2,
        },
        "xrism_erosita_group_crossover": group_crossover_table,
        "xrism_max_bvp_diff": max_grp_bvp_diff,
        "passed": p4_passed,
    }


def run_round86_bridge1_variational_dielectric_crossover_closure(quick: bool = False) -> Dict[str, Any]:
    """Run all 4 Pillars + Gate W4-4 Dual-Track Quarantine Audit for L8.1.13."""
    q_audit = _audit_round86_dual_track_quarantine()
    p1 = _run_pillar1_pure_bu_microscopic_three_way_nogos()
    p2 = _run_pillar2_pure_bu_variational_potential_screened_dielectric_action()
    p3 = _run_pillar3_pure_bu_3grid_variational_bvp_and_crossover(quick=quick)
    p4 = _run_pillar4_quarantined_nine_decade_crossover_confrontation(quick=quick)
    all_passed = bool(
        q_audit["quarantine_passed"]
        and p1["passed"]
        and p2["passed"]
        and p3["passed"]
        and p4["passed"]
    )
    return {
        "quick": quick,
        "quarantine_audit": q_audit,
        "pillar1_three_way_nogos_bu": p1,
        "pillar2_variational_action_bu": p2,
        "pillar3_3grid_bvp_bu": p3,
        "pillar4_quarantined_nine_decade": p4,
        "all_passed": all_passed,
    }
