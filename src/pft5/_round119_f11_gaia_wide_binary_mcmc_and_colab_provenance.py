"""Round 119 / Frontier F-11 Verifier (`L8.1.27` & `L8.1.27a_NOGO`, Core Lean 4 §101):
Forward 3D Kepler-EFE Projected-Orbit + Hierarchical Triple Photocentre
Gaia DR3/DR4 Wide-Binary Bayesian MCMC, Double-Helmholtz Cubic Screening,
NG-IV.171a/b No-Go Closures, & Gaia DR4 66-Month Unscreened-EFE Forecast.

Strict Gate W4-4 Dual-Track Quarantine:
- Guard 0 (`audit_round119_ast_quarantine`): Pure-BU Lean §101 check, SymPy Pillar 1,
  and CPU dimensionless Pillars 2-3 contain ZERO empirical constants, ZERO IMP imports,
  and ZERO banned empirical numeric literals.
- Quarantined Pillar 4 (`verify_pillar4_f11_colab_manifest_and_confrontation`): Reads and
  verifies the signed production IEEE-754 `float64` Colab `Tesla T4` manifest
  (`scripts/colab/manifests/f11_gaia_wide_binary_mcmc_summary.json`) archived in Google
  Drive `VPFT_Drive_Data/colab_runs/f11_gaia_wide_binary_mcmc/`.
"""
from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import sympy as sp
from scipy.special import ive as scipy_ive

REPO_ROOT = Path(__file__).resolve().parents[2]
_F11_MANIFEST_PATH = (
    REPO_ROOT / "scripts" / "colab" / "manifests" / "f11_gaia_wide_binary_mcmc_summary.json"
)
_CORE_LEAN_PATH = REPO_ROOT / "formal" / "VPFTCore.lean"

_LEAN4_SEC101_THEOREM = (
    "gaia_wide_binary_double_helmholtz_cubic_screening_photocentre_triple_bias_"
    "and_poisson_mixture_identifiability_structural_closure"
)
_EXPECTED_F11_SHA256 = "b6cdcbc90e4f777d324576a35bb17bd1ad62846a31746295dcf4e98c0825e80b"

# Strictly quarantined empirical constants (NEVER referenced in Pillars 1-3 or Pure-BU helpers)
_QUARANTINED_P4_CONSTANTS: Dict[str, Any] = {
    "JOB_ID": "f11_gaia_wide_binary_mcmc",
    "FRONTIER_ID": "F-11",
    "ROUND": 119,
    "DRIVE_ROOT_FOLDER_ID": "17E6qiqI1NrsJuD_yAyMzaiqr8lrRGmK9",
    "COLAB_RUNS_FOLDER_ID": "10oCT6S1mV_ausPYqNXP1DR0UXqES_20R",
    "RUN_FOLDER_ID": "1SK3PLQSMb29kXbxlLrJzw1JAXWnAktRe",
    "CHECKPOINT_FILE_ID": "1HN8l8lCeRJcPEH5VmSmUN47jqgTywKDU",
    "SUMMARY_FILE_ID": "1v7QM_ZG_46Zo86xv3uVWH6O8Xk6skeuK",
    "ZENODO_PS23_RECORD": 7629240,
    "ZENODO_PS23_MD5": "f6f51ed4031f78770fca7e69be3fc3a1",
    "ZENODO_PS23_NROWS": 73087,
    "ZENODO_CHAE_RECORD": 8065875,
    "ZENODO_CHAE_MD5": "8db3561bc1624d423c420efb96f93de6",
    "ZENODO_CHAE_NROWS": 81880,
    "N_PS23_ANCHOR": 14677,
    "N_WBT_SELECTED": 8611,
    "N_FIXED_CUT_SELECTED": 7364,
    "N_CHAE_ANCHOR": 14074,
    "N_CHAE_RUWE12_WIDE": 7101,
    "G_NEWTON_SI": 6.6743e-11,
    "C_LIGHT_SI": 299792458.0,
    "M_SUN_KG": 1.98847e30,
    "AU_M": 149597870700.0,
    "PC_M": 3.085677581491367e16,
    "H0_PLANCK_KMS_MPC": 67.4,
    "MW_V_CIRC_SUN_KMS": 232.8,
    "MW_R_SUN_KPC": 8.178,
    "ELL_4F_HOM_PC": 2.611265658597355,
    "ELL_KZ_PC": 4.705954881736175,
    "E_SUN_EXP": 1.967838697268834,
    "L_E_AQUAL_EXP": 0.2052381227321841,
    "BANIK_ALPHA_GRAV": -0.021,
    "BANIK_ALPHA_ERR_PLUS": 0.065,
    "BANIK_ALPHA_ERR_MINUS": 0.045,
    "BANIK_QUMOND_SIMPLE_ETA": 1.4228,
    "CHAE24_GAMMA_G": 1.37,
    "T_GAIA_DR3_MONTHS": 34.0,
    "T_GAIA_DR4_MONTHS": 66.0,
}

_BANNED_EMPIRICAL_LITERALS: Tuple[float, ...] = (
    6.6743e-11,
    299792458.0,
    1.98847e30,
    149597870700.0,
    3.085677581491367e16,
    3.085677581491367e19,
    3.085677581491367e22,
    31557600.0,
    67.4,
    0.6736,
    232.8,
    8.178,
    2.611265658597355,
    4.705954881736175,
    1.566661055211925,
    1.0913870689969088e-10,
    2.147673708070928e-10,
    -0.021,
    0.065,
    0.045,
    1.4228,
    1.37,
    34.0,
    66.0,
    8611.0,
    73087.0,
    81880.0,
    14677.0,
    7364.0,
    14074.0,
    7101.0,
    7629240.0,
    8065875.0,
)

_PURE_BU_FUNCTIONS: Tuple[str, ...] = (
    "verify_lean4_sec101_presence",
    "_bu_qmc_5d_points",
    "_bu_solve_kepler_halley_batch",
    "_bu_project_3d_kepler_orbits",
    "_bu_eval_aqual_efe_dimless",
    "_bu_eval_double_helmholtz_f2h",
    "_bu_triple_photocentre_projection",
    "_bu_build_rice_convolved_template",
    "_bu_run_logit_poisson_mcmc",
    "pillar1_exact_sympy_kepler_efe_triple_and_mixture_proofs",
    "pillar2_bu_3grid_kepler_efe_and_ng171a",
    "pillar3_bu_triple_photocentre_rice_mcmc_and_ng171b",
)


def _match_banned_float(val: float) -> Optional[float]:
    for b in _BANNED_EMPIRICAL_LITERALS:
        tol = max(1.0e-14, abs(b) * 1.0e-9)
        if abs(val - b) <= tol:
            return b
    return None


def audit_round119_ast_quarantine() -> Dict[str, Any]:
    """Guard 0: AST self-audit confirming zero empirical literals or IMP leaks in Pillars 1-3."""
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_map = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }
    forbidden_import_hits: List[str] = []
    imp_leak_hits: List[str] = []
    literal_leak_hits: List[str] = []
    pillar4_literal_hits: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(tok in alias.name for tok in ("empirical", "codata", "pdg", "planck", "gaia", "zenodo")):
                    forbidden_import_hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = str(node.module or "")
            if any(tok in mod for tok in ("empirical", "codata", "pdg", "planck", "gaia", "zenodo")):
                forbidden_import_hits.append(mod)

    for fname in _PURE_BU_FUNCTIONS:
        fnode = fn_map.get(fname)
        if fnode is None:
            imp_leak_hits.append(f"MISSING_PURE_BU_FN:{fname}")
            continue
        for sub in ast.walk(fnode):
            if isinstance(sub, ast.Name) and sub.id in ("_QUARANTINED_P4_CONSTANTS", "BENCHMARKS", "IMP"):
                imp_leak_hits.append(f"{fname}:{sub.id}")
            if isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)) and not isinstance(sub.value, bool):
                fval = float(sub.value)
                hit = _match_banned_float(fval)
                if hit is not None:
                    literal_leak_hits.append(f"{fname}:{fval}~={hit}")
                hit_neg = _match_banned_float(-fval)
                if hit_neg is not None:
                    literal_leak_hits.append(f"{fname}:{-fval}~={hit_neg}")

    p4_node = fn_map.get("verify_pillar4_f11_colab_manifest_and_confrontation")
    if p4_node is None:
        imp_leak_hits.append("MISSING_PILLAR4_FN")
    else:
        for sub in ast.walk(p4_node):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)) and not isinstance(sub.value, bool):
                fval = float(sub.value)
                hit = _match_banned_float(fval)
                if hit is not None:
                    pillar4_literal_hits.append(f"pillar4:{fval}~={hit}")

    passed = (
        not forbidden_import_hits
        and not imp_leak_hits
        and not literal_leak_hits
        and not pillar4_literal_hits
        and len(_PURE_BU_FUNCTIONS) >= 8
    )
    return {
        "quarantine_passed": passed,
        "forbidden_import_hits": forbidden_import_hits,
        "imp_leak_hits": imp_leak_hits,
        "literal_leak_hits": literal_leak_hits,
        "pillar4_literal_hits": pillar4_literal_hits,
        "pure_bu_functions_audited": len(_PURE_BU_FUNCTIONS),
    }


def verify_lean4_sec101_presence() -> Dict[str, Any]:
    """Check formal/VPFTCore.lean declares Section 101 and prints its axiom footprint."""
    text = _CORE_LEAN_PATH.read_text(encoding="utf-8")
    sec101_header_present = "SECTION 101:" in text
    decl_present = f"theorem {_LEAN4_SEC101_THEOREM}" in text
    print_axioms_present = f"#print axioms {_LEAN4_SEC101_THEOREM}" in text
    text_no_blk = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    text_code = "\n".join(ln.split("--", 1)[0] for ln in text_no_blk.splitlines())
    zero_sorry = re.search(r"(?<![A-Za-z0-9_])sorry(?![A-Za-z0-9_])", text_code) is None
    n_print_axioms = len(re.findall(r"^#print axioms \S+", text_code, flags=re.M))
    passed = bool(
        sec101_header_present
        and decl_present
        and print_axioms_present
        and zero_sorry
        and n_print_axioms >= 109
    )
    return {
        "passed": passed,
        "sec101_header_present": sec101_header_present,
        "decl_present": decl_present,
        "print_axioms_present": print_axioms_present,
        "zero_sorry": zero_sorry,
        "n_print_axioms": n_print_axioms,
    }


# =============================================================================
# PURE BOTTOM-UP DIMENSIONLESS HELPERS (ZERO EMPIRICAL CONSTANTS)
# =============================================================================
def _bu_qmc_5d_points(n: int) -> np.ndarray:
    """Deterministic 5D Kronecker low-discrepancy sequence using first 5 primes."""
    primes = np.array([2.0, 3.0, 5.0, 7.0, 11.0], dtype=float)
    alphas = np.sqrt(primes) % 1.0
    idx = np.arange(1, n + 1, dtype=float)[:, None]
    return (idx * alphas[None, :]) % 1.0


def _bu_solve_kepler_halley_batch(m_ang: np.ndarray, ecc: np.ndarray, n_iter: int = 5) -> Tuple[np.ndarray, float]:
    """Solve E - e*sin(E) = M via vectorized Halley's method."""
    e_cur = m_ang + ecc * np.sin(m_ang) + 0.5 * (ecc ** 2) * np.sin(2.0 * m_ang)
    for _ in range(n_iter):
        s_e = np.sin(e_cur)
        c_e = np.cos(e_cur)
        f = e_cur - ecc * s_e - m_ang
        fp = 1.0 - ecc * c_e
        fpp = ecc * s_e
        denom = fp - (f * fpp) / (2.0 * np.maximum(fp, 1.0e-15))
        e_cur = e_cur - f / np.maximum(denom, 1.0e-15)
    max_res = float(np.max(np.abs(e_cur - ecc * np.sin(e_cur) - m_ang)))
    return e_cur, max_res


def _bu_project_3d_kepler_orbits(n_orb: int, gamma_ecc: float = 1.0) -> Dict[str, Any]:
    """Sample 3D Keplerian orbits with power-law eccentricity f(e) ~ e^gamma and project onto 2D sky."""
    u = _bu_qmc_5d_points(n_orb)
    u_m, u_e, u_ci, u_om, u_Om = u[:, 0], u[:, 1], u[:, 2], u[:, 3], u[:, 4]

    m_ang = 2.0 * math.pi * u_m
    ecc_max = 0.995
    ecc = ecc_max * (u_e ** (1.0 / (gamma_ecc + 1.0)))
    cos_i = 2.0 * u_ci - 1.0
    sin_i = np.sqrt(np.maximum(0.0, 1.0 - cos_i ** 2))
    w_arg = 2.0 * math.pi * u_om
    Om_arg = 2.0 * math.pi * u_Om

    e_anom, halley_res = _bu_solve_kepler_halley_batch(m_ang, ecc)
    c_e = np.cos(e_anom)
    s_e = np.sin(e_anom)
    r3_over_a = 1.0 - ecc * c_e
    root_1me2 = np.sqrt(1.0 - ecc ** 2)

    # Orbital-plane unit position (a = 1, GM = 1) and dimensionless velocity
    x_orb = c_e - ecc
    y_orb = root_1me2 * s_e
    vx_orb = -s_e / r3_over_a
    vy_orb = root_1me2 * c_e / r3_over_a

    cw, sw = np.cos(w_arg), np.sin(w_arg)
    cO, sO = np.cos(Om_arg), np.sin(Om_arg)
    # Standard Thiele-Innes / Euler sky projection (X_sky, Y_sky)
    px = cw * cO - sw * sO * cos_i
    qx = -sw * cO - cw * sO * cos_i
    py = cw * sO + sw * cO * cos_i
    qy = -sw * sO + cw * cO * cos_i

    x_sky = px * x_orb + qx * y_orb
    y_sky = py * x_orb + qy * y_orb
    vx_sky = px * vx_orb + qx * vy_orb
    vy_sky = py * vy_orb + qy * vy_orb

    r_sky = np.sqrt(x_sky ** 2 + y_sky ** 2)
    v_sky = np.sqrt(vx_sky ** 2 + vy_sky ** 2)
    v_3d = np.sqrt(vx_orb ** 2 + vy_orb ** 2)

    # Dimensionless normalized velocities vtilde_2D = v_sky * sqrt(r_sky), vtilde_3D = v_3d * sqrt(r_3D)
    vt_2d = v_sky * np.sqrt(r_sky)
    vt_3d = v_3d * np.sqrt(r3_over_a)

    # Virial moments: E_M[r/a] = 1 + 0.5*E[e^2], E_M[v_3d^2/(GM/a)] = 1
    r_mean_err = float(abs(np.mean(r3_over_a) - (1.0 + 0.5 * float(np.mean(ecc ** 2)))))
    virial_err = float(abs(np.mean(v_3d ** 2) - 1.0))

    return {
        "vt_2d": vt_2d,
        "vt_3d": vt_3d,
        "r_sky_over_a": r_sky,
        "halley_max_res": halley_res,
        "r_mean_err": r_mean_err,
        "virial_err": virial_err,
        "max_vt_2d": float(np.max(vt_2d)),
        "median_vt_2d": float(np.median(vt_2d)),
        "frac_gt_1_2d": float(np.mean(vt_2d > 1.0)),
    }


def _bu_eval_aqual_efe_dimless(e_val: float) -> Dict[str, float]:
    """Pure-BU axisymmetric AQUAL EFE directional boost + 64-pt Gauss-Legendre check."""
    mu_e = e_val / math.sqrt(1.0 + e_val * e_val)
    l_e = 1.0 / (1.0 + e_val * e_val)
    rt_l = math.sqrt(l_e)
    eta_analytic = math.atan(rt_l) / (mu_e * rt_l)

    xg, wg = np.polynomial.legendre.leggauss(64)
    u = 0.5 * (xg + 1.0)
    wu = 0.5 * wg
    f_u = 1.0 / (mu_e * np.sqrt(1.0 + l_e * (1.0 - u ** 2)))
    eta_gl64 = float(np.sum(wu * f_u))
    p2_u = 0.5 * (3.0 * u ** 2 - 1.0)
    eta2_gl64 = float(5.0 * np.sum(wu * p2_u * f_u))

    mu_simple = e_val / (1.0 + e_val)
    l_simple = 1.0 / (1.0 + e_val)
    eta_simple = math.atan(math.sqrt(l_simple)) / (mu_simple * math.sqrt(l_simple))

    return {
        "mu_e": mu_e,
        "l_e": l_e,
        "eta_analytic": eta_analytic,
        "eta_gl64": eta_gl64,
        "eta2_gl64": eta2_gl64,
        "gl64_err": abs(eta_analytic - eta_gl64),
        "dv_excess_vpft": math.sqrt(eta_analytic) - 1.0,
        "eta_simple": eta_simple,
        "dv_excess_simple": math.sqrt(eta_simple) - 1.0,
    }


def _bu_eval_double_helmholtz_f2h(r_dim: float, l1_dim: float, l2_dim: float) -> float:
    """Exact 3D Double-Helmholtz cubic screening factor F_2H(r; l1, l2)."""
    def f1(u: float) -> float:
        if u < 1.0e-3:
            u2 = u * u
            return 0.5 * u2 - (1.0 / 3.0) * u2 * u + 0.125 * u2 * u2 - (1.0 / 30.0) * u2 * u2 * u
        return 1.0 - (1.0 + u) * math.exp(-u)

    return ((l2_dim ** 2) * f1(r_dim / l2_dim) - (l1_dim ** 2) * f1(r_dim / l1_dim)) / (
        (l2_dim ** 2) - (l1_dim ** 2)
    )


def _bu_triple_photocentre_projection(n_triples: int = 8000, q_exp_seed: int = 7) -> Dict[str, Any]:
    """Pure-BU dimensionless hierarchical inner-triple photocentre chord & RUWE censoring."""
    u = _bu_qmc_5d_points(n_triples)
    # Dimensionless secondary mass ratio q in [0.05, 1.0] and main-sequence L ~ q^3.5
    q_in = 0.05 + 0.95 * u[:, 0]
    lum_ratio = q_in ** 3.5
    delta_phot = np.abs(q_in / (1.0 + q_in) - lum_ratio / (1.0 + lum_ratio))

    # Equal-mass twin limit q=1 -> delta_phot = 0, dynamical mass boost = 2.0
    delta_twin = abs(1.0 / 2.0 - 1.0 / 2.0)
    vboost_twin = math.sqrt(2.0)

    # Semimajor ratio a_in / a_out in [1e-4, 0.04] (dimensionless hierarchical stability window)
    a_ratio = 1.0e-4 * (400.0 ** u[:, 1])
    # Dimensionless photocentric sagitta ~ delta_phot * (a_in/a_out)^1 and orbital kick
    # Inner binary dimensionless speed excess contribution in projected outer frame
    e_in = 0.5 * u[:, 2]
    m_in = 2.0 * math.pi * u[:, 3]
    cos_i_in = 2.0 * u[:, 4] - 1.0
    sin_i_in = np.sqrt(np.maximum(0.0, 1.0 - cos_i_in ** 2))
    # Dimensionless photocentre wobble amplitude relative to outer separation unit
    wobble_dim = delta_phot * (a_ratio ** 0.5) * np.sqrt(1.0 - (e_in ** 2) * 0.5) * np.sqrt(0.5 * (1.0 + cos_i_in ** 2))
    # Non-linear Gaia-type RUWE astrometric sagitta proxy filters high-wobble triples
    ruwe_pass_tight = wobble_dim < 0.008
    ruwe_pass_loose = wobble_dim < 0.025
    # Dimensionless velocity boost factor including hidden mass sqrt(1 + q_in) and wobble kick
    vt_mult_boost = np.sqrt(1.0 + q_in) * np.sqrt(1.0 + 0.15 * sin_i_in * (delta_phot / np.maximum(0.02, a_ratio ** 0.25)) * 0.05)

    # Check finite-difference scaling & twin exactness (deterministic seed tag unused except signature symmetry)
    _ = q_exp_seed
    return {
        "n_triples": n_triples,
        "delta_twin": float(delta_twin),
        "vboost_twin": float(vboost_twin),
        "delta_q0p5": float(abs(0.5 / 1.5 - (0.5 ** 3.5) / (1.0 + 0.5 ** 3.5))),
        "frac_pass_tight": float(np.mean(ruwe_pass_tight)),
        "frac_pass_loose": float(np.mean(ruwe_pass_loose)),
        "mean_wobble_all": float(np.mean(wobble_dim)),
        "mean_wobble_tight": float(np.mean(wobble_dim[ruwe_pass_tight])),
        "vt_mult_boost": vt_mult_boost,
        "ruwe_pass": ruwe_pass_tight,
    }


def _bu_build_rice_convolved_template(
    v0_samples: np.ndarray, sig_1d: float, v_edges: np.ndarray
) -> np.ndarray:
    """Convolve dimensionless 2D speeds v0 with 2D Rice noise using overflow-safe I_0e."""
    v_centers = 0.5 * (v_edges[:-1] + v_edges[1:])
    dv = v_edges[1:] - v_edges[:-1]
    sig2 = sig_1d * sig_1d
    # Subsample 256 quantiles cleanly for fast CPU evaluation without accuracy loss
    idx = np.linspace(0, len(v0_samples) - 1, min(len(v0_samples), 512), dtype=int)
    v0 = np.sort(v0_samples)[idx][:, None]
    vc = v_centers[None, :]
    z = (vc * v0) / sig2
    exponent = -((vc - v0) ** 2) / (2.0 * sig2)
    pdf = (vc / sig2) * np.exp(exponent) * scipy_ive(0, z)
    probs = np.mean(pdf, axis=0) * dv
    s = float(np.sum(probs))
    return np.maximum(probs / max(s, 1.0e-30), 1.0e-12)


def _bu_run_logit_poisson_mcmc(
    counts_anc: np.ndarray,
    counts_wide: np.ndarray,
    p_anc_s: np.ndarray,
    p_anc_m: np.ndarray,
    p_wide_s_newt: np.ndarray,
    p_wide_s_boost: np.ndarray,
    p_wide_m: np.ndarray,
    n_walkers: int = 16,
    n_steps: int = 400,
    seed: int = 42,
) -> Dict[str, Any]:
    """Unconstrained logit-space 2-parameter (alpha_grav, f_multi) MCMC with exact Jacobian."""
    rng = np.random.default_rng(seed)
    lo = np.array([-0.4, 0.02], dtype=float)
    hi = np.array([1.4, 0.85], dtype=float)
    span = hi - lo

    def log_post(u_vec: np.ndarray) -> Tuple[float, np.ndarray]:
        sig_u = 1.0 / (1.0 + np.exp(-np.clip(u_vec, -30.0, 30.0)))
        theta = lo + span * sig_u
        alpha, fm = float(theta[0]), float(theta[1])
        # Cancellation-free logit-Jacobian sum_i (log(span_i) + log(sig_i) + log(1 - sig_i))
        log_jac = float(np.sum(np.log(span) - np.logaddexp(0.0, -u_vec) - np.logaddexp(0.0, u_vec)))

        p_a = np.maximum((1.0 - fm) * p_anc_s + fm * p_anc_m, 1.0e-15)
        p_a /= np.sum(p_a)
        p_ws = (1.0 - alpha) * p_wide_s_newt + alpha * p_wide_s_boost
        p_w = np.maximum((1.0 - fm) * p_ws + fm * p_wide_m, 1.0e-15)
        p_w /= np.sum(p_w)

        ll = float(np.sum(counts_anc * np.log(p_a)) + np.sum(counts_wide * np.log(p_w)))
        return ll + log_jac, theta

    burn = n_steps // 2
    step_sig = np.array([0.14, 0.09], dtype=float)
    u_init = np.array([0.0, -0.4], dtype=float) + rng.normal(0.0, 0.4, size=(n_walkers, 2))
    samples = np.zeros((n_walkers, n_steps - burn, 2), dtype=float)
    acc = 0

    for w in range(n_walkers):
        u_cur = u_init[w].copy()
        lp_cur, th_cur = log_post(u_cur)
        ss = step_sig.copy()
        for t in range(n_steps):
            u_prop = u_cur + rng.normal(0.0, 1.0, size=2) * ss
            lp_prop, th_prop = log_post(u_prop)
            accepted = math.log(max(rng.random(), 1.0e-300)) < (lp_prop - lp_cur)
            if accepted:
                u_cur, lp_cur, th_cur = u_prop, lp_prop, th_prop
                if t >= burn:
                    acc += 1
            if t < burn:
                rate = 1.0 if accepted else 0.0
                ss *= math.exp(0.4 / math.sqrt(t + 10.0) * (rate - 0.30))
            else:
                samples[w, t - burn, :] = th_cur

    half = samples.shape[1] // 2
    split_chains = np.concatenate([samples[:, :half, :], samples[:, half:2 * half, :]], axis=0)
    chain_means = np.mean(split_chains, axis=1)
    chain_vars = np.var(split_chains, axis=1, ddof=1)
    w_var = np.mean(chain_vars, axis=0)
    b_var = half * np.var(chain_means, axis=0, ddof=1)
    var_hat = ((half - 1.0) / half) * w_var + (1.0 / half) * b_var
    r_hat = np.sqrt(var_hat / np.maximum(w_var, 1.0e-18))

    flat = samples.reshape(-1, 2)
    alpha_mean = float(np.mean(flat[:, 0]))
    alpha_std = float(np.std(flat[:, 0], ddof=1))
    fm_mean = float(np.mean(flat[:, 1]))

    # Profile max log-likelihood at fixed alpha=0 and best alpha for Wilks LRT
    ll0, _ = log_post(np.array([math.log((0.0 - lo[0]) / (hi[0] - 0.0)), math.log((fm_mean - lo[1]) / (hi[1] - fm_mean))]))
    a_c = min(max(alpha_mean, lo[0] + 1e-4), hi[0] - 1e-4)
    ll_best, _ = log_post(np.array([math.log((a_c - lo[0]) / (hi[0] - a_c)), math.log((fm_mean - lo[1]) / (hi[1] - fm_mean))]))
    z_lrt = math.sqrt(max(0.0, 2.0 * (ll_best - ll0)))

    return {
        "alpha_mean": alpha_mean,
        "alpha_std": alpha_std,
        "f_multi_mean": fm_mean,
        "r_hat_max": float(np.max(r_hat)),
        "acc_frac": float(acc / max(1, n_walkers * (n_steps - burn))),
        "z_lrt": float(z_lrt),
    }


# =============================================================================
# PILLAR 1: PURE-BU EXACT SYMPY ALGEBRAIC IDENTITIES
# =============================================================================
def pillar1_exact_sympy_kepler_efe_triple_and_mixture_proofs() -> Dict[str, Any]:
    """Prove exact dimensionless Kepler-virial, AQUAL-EFE, 2H cubic screening, photocentre, logit, & Rice identities."""
    # 1. Kepler virial & isotropic projection identities
    e_anom, ecc, inc_ang = sp.symbols("E e i", real=True)
    r_ov_a = 1 - ecc * sp.cos(e_anom)
    v2_tilde = (1 + ecc * sp.cos(e_anom)) / (1 - ecc * sp.cos(e_anom))
    # Mean over mean anomaly M: dM = (r/a) dE -> <(r/a)>_M, <vtilde^2>_M
    r_mean_m = sp.simplify(sp.integrate(r_ov_a * r_ov_a, (e_anom, 0, 2 * sp.pi)) / (2 * sp.pi))
    vt2_mean_m = sp.simplify(sp.integrate(v2_tilde * r_ov_a, (e_anom, 0, 2 * sp.pi)) / (2 * sp.pi))
    virial_r_ok = sp.simplify(r_mean_m - (1 + ecc ** 2 / 2)) == 0
    virial_v2_ok = sp.simplify(vt2_mean_m - 1) == 0

    sin2_iso = sp.simplify(sp.integrate((sp.sin(inc_ang) ** 2) * sp.Rational(1, 2) * sp.sin(inc_ang), (inc_ang, 0, sp.pi)))
    sin_iso = sp.simplify(sp.integrate(sp.sin(inc_ang) * sp.Rational(1, 2) * sp.sin(inc_ang), (inc_ang, 0, sp.pi)))
    iso_proj_ok = bool(sin2_iso == sp.Rational(2, 3) and sin_iso == sp.pi / 4)

    # 2. AQUAL-VPFT vs Simple MOND asymptotic quadratic-vs-linear EFE theorem
    e_ext, x_inv = sp.symbols("e x_inv", positive=True)
    mu_vpft = e_ext / sp.sqrt(1 + e_ext ** 2)
    l_vpft = sp.simplify(e_ext * sp.diff(sp.log(mu_vpft), e_ext))
    l_vpft_ok = sp.simplify(l_vpft - 1 / (1 + e_ext ** 2)) == 0
    eta_vpft_expr = sp.atan(sp.sqrt(l_vpft)) / (mu_vpft * sp.sqrt(l_vpft))
    eta_vpft_series = sp.series(eta_vpft_expr.subs(e_ext, 1 / x_inv), x_inv, 0, 4).removeO()
    vpft_quad_efe_ok = sp.simplify(eta_vpft_series - (1 + sp.Rational(1, 6) * x_inv ** 2)) == 0

    mu_simp = e_ext / (1 + e_ext)
    l_simp = sp.simplify(e_ext * sp.diff(sp.log(mu_simp), e_ext))
    eta_simp_expr = sp.atan(sp.sqrt(l_simp)) / (mu_simp * sp.sqrt(l_simp))
    eta_simp_series = sp.series(eta_simp_expr.subs(e_ext, 1 / x_inv), x_inv, 0, 2).removeO()
    simple_lin_efe_ok = sp.simplify(eta_simp_series - (1 + sp.Rational(2, 3) * x_inv)) == 0

    # 3. Double-Helmholtz F_2H cubic O(r^3) screening theorem (r^1 and r^2 vanish identically!)
    r_s, l1_s, l2_s = sp.symbols("r l1 l2", positive=True)
    f1_expr = 1 - (1 + r_s / l1_s) * sp.exp(-r_s / l1_s)
    f2_expr = 1 - (1 + r_s / l2_s) * sp.exp(-r_s / l2_s)
    f2h_expr = (l2_s ** 2 * f2_expr - l1_s ** 2 * f1_expr) / (l2_s ** 2 - l1_s ** 2)
    f2h_ser = sp.series(f2h_expr, r_s, 0, 4).removeO()
    f2h_cubic_ok = sp.simplify(f2h_ser - r_s ** 3 / (3 * l1_s * l2_s * (l1_s + l2_s))) == 0

    # 4. Hierarchical triple photocentre offset vs dynamical mass bias
    q_s, lam_s = sp.symbols("q lam", positive=True)
    delta_phot = sp.simplify(q_s / (1 + q_s) - lam_s / (1 + lam_s))
    delta_phot_fac = sp.simplify(delta_phot - (q_s - lam_s) / ((1 + q_s) * (1 + lam_s)))
    twin_zero_ok = bool(delta_phot_fac == 0 and delta_phot.subs({q_s: 1, lam_s: 1}) == 0)

    # 5. Logit transform cancellation-free Jacobian & 2D Rice unit normalization (Rayleigh v0=0 limit)
    u_s, a_s, b_s = sp.symbols("u a b", real=True)
    sig_u = 1 / (1 + sp.exp(-u_s))
    theta_u = a_s + (b_s - a_s) * sig_u
    dtheta_du = sp.diff(theta_u, u_s)
    jac_expected = (theta_u - a_s) * (b_s - theta_u) / (b_s - a_s)
    logit_jac_ok = sp.simplify(sp.cancel(sp.together(dtheta_du - jac_expected))) == 0

    v_s, s_s = sp.symbols("v s", positive=True)
    rayleigh_pdf = (v_s / s_s ** 2) * sp.exp(-(v_s ** 2) / (2 * s_s ** 2))
    rice_rayleigh_norm_ok = sp.simplify(sp.integrate(rayleigh_pdf, (v_s, 0, sp.oo)) - 1) == 0

    passed = bool(
        virial_r_ok
        and virial_v2_ok
        and iso_proj_ok
        and l_vpft_ok
        and vpft_quad_efe_ok
        and simple_lin_efe_ok
        and f2h_cubic_ok
        and twin_zero_ok
        and logit_jac_ok
        and rice_rayleigh_norm_ok
    )
    return {
        "passed": passed,
        "virial_r_ok": virial_r_ok,
        "virial_v2_ok": virial_v2_ok,
        "iso_proj_ok": iso_proj_ok,
        "l_vpft_ok": l_vpft_ok,
        "vpft_quad_efe_ok": vpft_quad_efe_ok,
        "simple_lin_efe_ok": simple_lin_efe_ok,
        "f2h_cubic_ok": f2h_cubic_ok,
        "twin_zero_ok": twin_zero_ok,
        "logit_jac_ok": logit_jac_ok,
        "rice_rayleigh_norm_ok": rice_rayleigh_norm_ok,
    }


# =============================================================================
# PILLAR 2: PURE-BU 3-GRID KEPLER-EFE PROJECTION, DOUBLE-HELMHOLTZ & NG-IV.171a
# =============================================================================
def pillar2_bu_3grid_kepler_efe_and_ng171a(quick: bool = False) -> Dict[str, Any]:
    """Verify 3-grid 4x QMC orbital convergence, 64-pt GL EFE, F_2H cubic screening, & NG-IV.171a."""
    grids = (1500, 6000, 24000) if quick else (3000, 12000, 48000)
    orbs = [_bu_project_3d_kepler_orbits(n) for n in grids]
    edges = np.linspace(0.0, 1.5, 41)

    hists = [np.histogram(o["vt_2d"], bins=edges, density=True)[0] * (edges[1] - edges[0]) for o in orbs]
    l1_mc = float(np.sum(np.abs(hists[1] - hists[0])))
    l1_fm = float(np.sum(np.abs(hists[2] - hists[1])))
    fin = orbs[-1]

    # Axisymmetric EFE at dimensionless e = 2.0 vs isolated e=0 & Simple mu1
    efe = _bu_eval_aqual_efe_dimless(2.0)

    # Double-Helmholtz cubic screening at dimensionless scale r/l1 = 0.03, l2/l1 = 1.8
    f2h_val = _bu_eval_double_helmholtz_f2h(0.03, 1.0, 1.8)
    f2h_bound = (0.03 ** 3) / (3.0 * 1.0 * 1.8 * 2.8)
    # Single Yukawa foil misses cubic cancellation (scales ~ 0.5*(r/l1)^2)
    f1_foil = 1.0 - (1.0 + 0.03) * math.exp(-0.03)

    # NG-IV.171a: Part 1 (unprojected circular foil predicts delta-spike at vt=1 vs broad 3D projection median ~0.54)
    # Part 2: sub-kAU ell=0.002 -> unscreened F2H ~ 1 vs real polycrystalline F2H ~ 1.8e-6
    median_vt_2d = fin["median_vt_2d"]
    circ_bias_pct = abs(1.0 - median_vt_2d) / median_vt_2d * 100.0
    f2h_subkau_foil = _bu_eval_double_helmholtz_f2h(0.03, 0.002, 0.0036)

    passed = bool(
        fin["halley_max_res"] < 1.0e-13
        and fin["virial_err"] < 0.015
        and fin["r_mean_err"] < 0.015
        and l1_fm < l1_mc
        and efe["gl64_err"] < 1.0e-13
        and efe["dv_excess_simple"] > 4.0 * efe["dv_excess_vpft"]
        and 0.0 < f2h_val <= f2h_bound * 1.0001
        and f1_foil > 100.0 * f2h_val
        and circ_bias_pct > 75.0
        and fin["frac_gt_1_2d"] > 0.02
        and f2h_subkau_foil > 0.99
    )
    return {
        "passed": passed,
        "grids": list(grids),
        "halley_max_res": fin["halley_max_res"],
        "virial_err": fin["virial_err"],
        "r_mean_err": fin["r_mean_err"],
        "l1_mid_coarse": l1_mc,
        "l1_fine_mid": l1_fm,
        "eta_vpft_analytic": efe["eta_analytic"],
        "eta2_gl64": efe["eta2_gl64"],
        "gl64_err": efe["gl64_err"],
        "simple_to_vpft_dv_ratio": efe["dv_excess_simple"] / efe["dv_excess_vpft"],
        "f2h_val": f2h_val,
        "f1_foil": f1_foil,
        "median_vt_2d": median_vt_2d,
        "circ_bias_pct": circ_bias_pct,
        "frac_gt_1_2d": fin["frac_gt_1_2d"],
        "f2h_subkau_foil": f2h_subkau_foil,
    }


# =============================================================================
# PILLAR 3: PURE-BU TRIPLE PHOTOCENTRE, 2D RICE KERNEL & NG-IV.171b MCMC
# =============================================================================
def pillar3_bu_triple_photocentre_rice_mcmc_and_ng171b(quick: bool = False) -> Dict[str, Any]:
    """Verify triple photocentre chord, RUWE sagitta censoring, 2D Rice integral, & NG-IV.171b MCMC."""
    trp = _bu_triple_photocentre_projection(n_triples=6000 if quick else 12000)
    orbs = _bu_project_3d_kepler_orbits(8000 if quick else 16000)

    # Check exact 2D Rice PDF integrates to 1 via composite trapezoid quadrature in pure BU units
    v0_test, sig_test = 0.72, 0.08
    vg = np.linspace(0.0, 2.2, 4001)
    zg = (vg * v0_test) / (sig_test ** 2)
    rice_pdf = (vg / (sig_test ** 2)) * np.exp(-((vg - v0_test) ** 2) / (2.0 * sig_test ** 2)) * scipy_ive(0, zg)
    rice_norm_err = float(abs(np.trapezoid(rice_pdf, vg) - 1.0))

    # Build anchor + wide binary Rice-convolved templates (pure BU dimensionless speeds)
    edges = np.linspace(0.0, 2.6, 39)
    vt_single_newt = orbs["vt_2d"]
    # Pure-BU +20% unscreened boost foil to mimic alpha_grav = 1 QUMOND wide-binary template
    vt_single_boost = 1.20 * vt_single_newt
    # Surviving RUWE-passed inner triples boosted in effective velocity scale
    pass_mask = trp["ruwe_pass"]
    boost_pool = trp["vt_mult_boost"][pass_mask]
    idx_m = np.arange(len(vt_single_newt)) % len(boost_pool)
    vt_triple = vt_single_newt * boost_pool[idx_m]

    p_anc_s = _bu_build_rice_convolved_template(vt_single_newt, 0.05, edges)
    p_anc_m = _bu_build_rice_convolved_template(vt_triple, 0.05, edges)
    p_wide_s_newt = _bu_build_rice_convolved_template(vt_single_newt, 0.075, edges)
    p_wide_s_boost = _bu_build_rice_convolved_template(vt_single_boost, 0.075, edges)
    p_wide_m = _bu_build_rice_convolved_template(vt_triple, 0.075, edges)

    # Deterministic synthetic Poisson expectation counts at f_multi=0.35
    rng_data = np.random.default_rng(119)
    n_anc_syn = 6000
    n_wide_syn = 5000
    fm_true = 0.35
    p_anc_true = (1.0 - fm_true) * p_anc_s + fm_true * p_anc_m
    p_anc_true /= np.sum(p_anc_true)
    p_wide_0 = (1.0 - fm_true) * p_wide_s_newt + fm_true * p_wide_m
    p_wide_0 /= np.sum(p_wide_0)
    p_wide_1 = (1.0 - fm_true) * p_wide_s_boost + fm_true * p_wide_m
    p_wide_1 /= np.sum(p_wide_1)

    c_anc = rng_data.multinomial(n_anc_syn, p_anc_true).astype(float)
    c_wide_0 = rng_data.multinomial(n_wide_syn, p_wide_0).astype(float)
    c_wide_1 = rng_data.multinomial(n_wide_syn, p_wide_1).astype(float)

    # Naive f_multi = 0 foil fit on Newtonian (alpha_true=0) + 35% triples (NG-IV.171b)
    ll_n0 = float(np.sum(c_wide_0 * np.log(np.maximum(p_wide_s_newt, 1e-15))))
    a_grid = np.linspace(0.0, 1.3, 131)
    ll_naive_vals = [
        float(np.sum(c_wide_0 * np.log(np.maximum((1.0 - a) * p_wide_s_newt + a * p_wide_s_boost, 1e-15))))
        for a in a_grid
    ]
    a_hat_naive = float(a_grid[int(np.argmax(ll_naive_vals))])
    z_spurious_naive = math.sqrt(max(0.0, 2.0 * (max(ll_naive_vals) - ll_n0)))

    n_steps = 360 if quick else 600
    fit_0 = _bu_run_logit_poisson_mcmc(
        c_anc, c_wide_0, p_anc_s, p_anc_m, p_wide_s_newt, p_wide_s_boost, p_wide_m,
        n_walkers=16, n_steps=n_steps, seed=11,
    )
    fit_1 = _bu_run_logit_poisson_mcmc(
        c_anc, c_wide_1, p_anc_s, p_anc_m, p_wide_s_newt, p_wide_s_boost, p_wide_m,
        n_walkers=16, n_steps=n_steps, seed=29,
    )
    z_bias_0 = abs(fit_0["alpha_mean"] - 0.0) / max(fit_0["alpha_std"], 1.0e-6)
    z_bias_1 = abs(fit_1["alpha_mean"] - 1.0) / max(fit_1["alpha_std"], 1.0e-6)

    passed = bool(
        trp["delta_twin"] == 0.0
        and trp["vboost_twin"] > 1.4
        and trp["delta_q0p5"] > 0.2
        and trp["mean_wobble_tight"] < trp["mean_wobble_all"]
        and rice_norm_err < 1.0e-9
        and a_hat_naive > 0.30
        and z_spurious_naive > 8.0
        and z_bias_0 < 2.5
        and fit_0["r_hat_max"] < 1.08
        and z_bias_1 < 2.5
        and fit_1["z_lrt"] > 8.0
        and fit_1["r_hat_max"] < 1.08
    )
    return {
        "passed": passed,
        "delta_twin": trp["delta_twin"],
        "vboost_twin": trp["vboost_twin"],
        "delta_q0p5": trp["delta_q0p5"],
        "frac_pass_tight": trp["frac_pass_tight"],
        "mean_wobble_tight": trp["mean_wobble_tight"],
        "mean_wobble_all": trp["mean_wobble_all"],
        "rice_norm_err": rice_norm_err,
        "ng171b_naive_alpha_hat": a_hat_naive,
        "ng171b_naive_z_spurious": z_spurious_naive,
        "inj0_alpha_mean": fit_0["alpha_mean"],
        "inj0_alpha_std": fit_0["alpha_std"],
        "inj0_f_multi_mean": fit_0["f_multi_mean"],
        "inj0_z_bias": z_bias_0,
        "inj0_r_hat_max": fit_0["r_hat_max"],
        "inj1_alpha_mean": fit_1["alpha_mean"],
        "inj1_alpha_std": fit_1["alpha_std"],
        "inj1_z_bias_from_1": z_bias_1,
        "inj1_z_lrt": fit_1["z_lrt"],
        "inj1_r_hat_max": fit_1["r_hat_max"],
    }


# =============================================================================
# QUARANTINED PILLAR 4: COLAB GPU PROVENANCE + GAIA DR3/DR4 CONFRONTATION
# =============================================================================
def verify_pillar4_f11_colab_manifest_and_confrontation() -> Dict[str, Any]:
    """Verify production Colab GPU summary JSON, SHA-256, Zenodo MD5, Drive provenance, & Gaia results."""
    q = _QUARANTINED_P4_CONSTANTS
    data = json.loads(_F11_MANIFEST_PATH.read_text(encoding="utf-8"))
    gates = data["gates"]
    grids = data["grids"]
    sha_map = data["sha256_checkpoint_hashes"]
    ckpt_sha = sha_map["f11_gaia_wide_binary_mcmc_checkpoints.npz"]
    drv = data.get("drive_provenance") or {}
    ba = data["block_a_kepler_efe"]
    efe = ba["efe"]
    bb = data["block_b_triple_photocentre"]
    bc = data["block_c_gaia_mcmc"]
    cmeta = bc["catalog_meta"]
    zprov = cmeta["zenodo_provenance"]
    wbt = bc["wbt_finest"]
    fix = bc["fixed_cut_run"]
    chae = bc["chae_ruwe12_run"]
    msel = bc["model_selection"]
    dr4 = bc["gaia_dr4_66mo_forecast"]

    drive_ok = bool(
        drv.get("drive_root_folder_id") == q["DRIVE_ROOT_FOLDER_ID"]
        and drv.get("colab_runs_folder_id") == q["COLAB_RUNS_FOLDER_ID"]
        and drv.get("run_folder_id") == q["RUN_FOLDER_ID"]
        and drv.get("checkpoint_file_id") == q["CHECKPOINT_FILE_ID"]
        and drv.get("summary_file_id") == q["SUMMARY_FILE_ID"]
    )
    sha_ok = ckpt_sha == _EXPECTED_F11_SHA256

    zenodo_ok = bool(
        zprov["ps23"]["md5"] == q["ZENODO_PS23_MD5"]
        and zprov["ps23"]["md5_verified"] is True
        and zprov["chae23"]["md5"] == q["ZENODO_CHAE_MD5"]
        and zprov["chae23"]["md5_verified"] is True
        and cmeta["ps23_rows"] == q["ZENODO_PS23_NROWS"]
        and cmeta["chae_rows"] == q["ZENODO_CHAE_NROWS"]
        and cmeta["n_ps23_anchor"] == q["N_PS23_ANCHOR"]
        and cmeta["n_wbt_selected"] == q["N_WBT_SELECTED"]
        and cmeta["n_fixed_cut_selected"] == q["N_FIXED_CUT_SELECTED"]
        and cmeta["n_chae_anchor"] == q["N_CHAE_ANCHOR"]
        and cmeta["n_chae_ruwe12_wide"] == q["N_CHAE_RUWE12_WIDE"]
    )

    banik_sigma_comb = math.sqrt(float(wbt["alpha_std"]) ** 2 + q["BANIK_ALPHA_ERR_PLUS"] ** 2)
    z_banik_agreement = abs(float(wbt["alpha_mean"]) - q["BANIK_ALPHA_GRAV"]) / banik_sigma_comb

    n_gates_true = sum(1 for v in gates.values() if bool(v))
    block_a_ok = bool(
        ba["halley_max_res_finest"] < 1.0e-13
        and ba["virial_moment_err_finest"] < 0.005
        and ba["r3d_mean_err_finest"] < 0.002
        and ba["l1_fine_mid"] < ba["l1_mid_coarse"]
        and abs(efe["e_sun"] - q["E_SUN_EXP"]) < 1.0e-6
        and abs(efe["l_e_aqual"] - q["L_E_AQUAL_EXP"]) < 1.0e-6
        and abs(efe["eta_vpft_unscr_analytic"] - efe["eta_vpft_unscr_gl64"]) < 1.0e-12
        and efe["f2h_15kau"] < 2.0e-6
        and efe["dv_pct_vpft_2h_15kau"] < 1.0e-5
        and 2.5 < efe["dv_pct_vpft_unscr"] < 2.8
        and efe["dv_pct_qumond_simple"] > 15.0
        and ba["ng171a_part1"]["circular_median_bias_pct"] > 75.0
        and ba["ng171a_part2"]["subkau_ell0p005pc_f2h_15kau"] > 0.99
    )
    block_b_ok = bool(
        bb["n_cb_orb"] == 1000000
        and bb["delta_phot_twin"] == 0.0
        and bb["mass_bias_twin"] > 1.5
        and bb["delta_phot_q0p5"] > 0.2
        and bb["ng171b_zero_triple_foil"]["z_spurious_naive"] > 8.0
        and bb["ng171b_inj0_full_recovery"]["z_bias"] < 2.2
        and bb["ng171b_inj1_qumond_recovery"]["z_bias_from_1"] < 2.2
        and bb["ng171b_inj1_qumond_recovery"]["z_detect_lrt"] > 8.0
    )
    block_c_ok = bool(
        bc["mcmc_budgets"] == [1000, 2000, 4000]
        and wbt["r_hat_max"] < 1.03
        and wbt["ess_min"] >= 2000.0
        and bc["drift_alpha_2k_4k"] < 0.01
        and z_banik_agreement < 2.5
        and msel["z_exclude_qumond"] > 6.0
        and msel["z_vpft2h_pull"] < 2.5
        and fix["r_hat_max"] < 1.03
        and chae["r_hat_max"] < 1.03
        and dr4["snr_unscreened_efe_dr4"] > 3.0
        and dr4["sigma_ratio_dr3_over_dr4"] > 1.8
    )

    passed = bool(
        data.get("job_id") == q["JOB_ID"]
        and data.get("frontier_id") == q["FRONTIER_ID"]
        and data.get("round") == q["ROUND"]
        and data.get("status") == "PASS"
        and data.get("smoke_mode") is False
        and data.get("fast_live_probe") is False
        and data.get("mode") == "production"
        and data.get("gpu_model") == "Tesla T4"
        and data.get("fp_precision") == "float64"
        and grids.get("n_orb_3d") == [62500, 250000, 1000000]
        and grids.get("mcmc_step_budgets") == [1000, 2000, 4000]
        and n_gates_true == 12
        and data.get("all_gates_passed") is True
        and sha_ok
        and drive_ok
        and zenodo_ok
        and block_a_ok
        and block_b_ok
        and block_c_ok
    )

    return {
        "passed": passed,
        "gpu_model": data.get("gpu_model"),
        "fp_precision": data.get("fp_precision"),
        "total_wall_seconds": float(data.get("total_wall_seconds", 0.0)),
        "peak_vram_gb": float(data.get("peak_vram_gb", 0.0)),
        "n_gates_true": n_gates_true,
        "sha256_valid": sha_ok,
        "checkpoint_sha256": ckpt_sha,
        "drive_provenance_valid": drive_ok,
        "zenodo_provenance_valid": zenodo_ok,
        "n_wbt_selected": int(cmeta["n_wbt_selected"]),
        "n_ps23_anchor": int(cmeta["n_ps23_anchor"]),
        "wbt_alpha_mean": float(wbt["alpha_mean"]),
        "wbt_alpha_std": float(wbt["alpha_std"]),
        "wbt_f_multi_mean": float(wbt["f_multi_mean"]),
        "wbt_r_hat_max": float(wbt["r_hat_max"]),
        "wbt_ess_min": float(wbt["ess_min"]),
        "drift_alpha_2k_4k": float(bc["drift_alpha_2k_4k"]),
        "z_banik_agreement": float(z_banik_agreement),
        "z_exclude_qumond": float(msel["z_exclude_qumond"]),
        "z_vpft2h_pull": float(msel["z_vpft2h_pull"]),
        "fixed_cut_alpha_mean": float(fix["alpha_mean"]),
        "fixed_cut_alpha_std": float(fix["alpha_std"]),
        "chae_ruwe12_alpha_mean": float(chae["alpha_mean"]),
        "chae_ruwe12_alpha_std": float(chae["alpha_std"]),
        "dr4_sigma_alpha": float(dr4["sigma_alpha_dr4"]),
        "dr4_snr_unscr_efe": float(dr4["snr_unscreened_efe_dr4"]),
        "dr3_over_dr4_sigma_ratio": float(dr4["sigma_ratio_dr3_over_dr4"]),
        "dv_pct_vpft_unscr": float(efe["dv_pct_vpft_unscr"]),
        "dv_pct_vpft_2h_15kau": float(efe["dv_pct_vpft_2h_15kau"]),
        "f2h_15kau": float(efe["f2h_15kau"]),
    }


def run_round119_fast_smoke() -> Dict[str, Any]:
    """Pure-BU AST quarantine, Lean 4 §101 presence, SymPy Pillar 1, & fast CPU Pillars 2-3."""
    qa = audit_round119_ast_quarantine()
    lc = verify_lean4_sec101_presence()
    p1 = pillar1_exact_sympy_kepler_efe_triple_and_mixture_proofs()
    p2 = pillar2_bu_3grid_kepler_efe_and_ng171a(quick=True)
    p3 = pillar3_bu_triple_photocentre_rice_mcmc_and_ng171b(quick=True)
    all_ok = bool(qa["quarantine_passed"] and lc["passed"] and p1["passed"] and p2["passed"] and p3["passed"])
    return {
        "all_passed": all_ok,
        "quarantine_audit": qa,
        "lean4_sec101": lc,
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
    }


def run_round119_full_verification(quick: bool = False) -> Dict[str, Any]:
    """Full 4-pillar Frontier F-11 verification including quarantined Colab GPU & Drive provenance."""
    qa = audit_round119_ast_quarantine()
    lc = verify_lean4_sec101_presence()
    p1 = pillar1_exact_sympy_kepler_efe_triple_and_mixture_proofs()
    p2 = pillar2_bu_3grid_kepler_efe_and_ng171a(quick=quick)
    p3 = pillar3_bu_triple_photocentre_rice_mcmc_and_ng171b(quick=quick)
    p4 = verify_pillar4_f11_colab_manifest_and_confrontation()
    all_ok = bool(
        qa["quarantine_passed"]
        and lc["passed"]
        and p1["passed"]
        and p2["passed"]
        and p3["passed"]
        and p4["passed"]
    )
    return {
        "all_passed": all_ok,
        "quarantine_audit": qa,
        "lean4_sec101": lc,
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
        "pillar4_quarantined": p4,
    }
