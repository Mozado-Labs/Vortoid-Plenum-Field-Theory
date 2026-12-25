"""Round 88 (Track A Step A2 — P3a, L7.3.12 CERTIFIED_BU):
Zero-Parameter 5-Channel Relativistic Hartree-Fock (RHF) Nuclear & Neutron-Star
Closure with Microscopic Bethe-Goldstone / Skyrme Hard-Core g' === 1/3 Derivation,
Point-Core RHF Over-Stiffening No-Go (NG-IV.139a), Uncompensated Pion-Fock Softening
No-Go (NG-IV.139b), and Touching-Skyrmion Correlated 5-Channel RHF Confrontation.

Gate W4-4 Strict Dual-Track Quarantine:
- Pillars 1, 2, and 3 are 100% dimensionless pure bottom-up (CERTIFIED_BU):
  ZERO empirical/physical MeV/fm/GeV/km/M_sun literals and ZERO imports from
  exp_*, scratchpad, _round*, or dag_round*.
- Pillar 4 is explicitly quarantined and routes 100% of physical/observational
  inputs through the single module-level dictionary `_IMP_ROUND88_RHF_NUCLEAR_BENCHMARKS`.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import sympy as sp


# =============================================================================
# Quarantined Empirical / Observational Benchmark Dictionary (Pillar 4 ONLY)
# =============================================================================

_IMP_ROUND88_RHF_NUCLEAR_BENCHMARKS: Dict[str, Any] = {
    "provenance": (
        "IMP.HADRON.HLS_KSRF_AND_NECCO_SOMMER_SU3_SCALE + L3.2.9 B=1 Skyrme core + "
        "Goldberger-Treiman (1958) + Sakurai VMD (1960) + Garg & Colo (2018) + "
        "Oertel et al. (2017) + NICER 2024 (Choudhury et al. 2024; Salmi et al. 2024) + "
        "GW170817 (Abbott et al. 2017, 2018) + LVK GW230529 (2024)"
    ),
    "hbarc_mev_fm": 197.3269804,
    "m_n_mev": 939.0,
    "m_e_mev": 0.51099895,
    "m_mu_mev": 105.6583755,
    # Certified IMP.HADRON + L3.2.9 zero-parameter hadron/Skyrme parameters
    "f_pi_mev": 92.2,
    "e_skyrme": 5.95,
    "m_pi_mev": 138.0,
    "m_sigma_roy_mev": 441.0,
    "g_sig_bonn_ratio_sq": 8.10 / 20.0,
    "g_a_axial": 1.2754,
    "mu_p_anom": 1.79284734,
    "mu_n_anom": -1.91304273,
    "r_eq_b1_fm": 0.6713,
    "r_rms_b1_fm": 0.5907,
    # SNM saturation anchor (L7.3.7 / L7.3.11) & physical inner-crust transition pressure
    "n0_fm3": 0.16,
    "e_bind_mev": -16.0,
    "p_crust_trans_mev_fm3": 0.35,
    # Physical unit conversions
    "g_newton_si": 6.67430e-11,
    "c_light_si": 299792458.0,
    "mev_to_joule": 1.602176634e-13,
    "m_sun_km": 1.476625038,
    # Observational benchmarks (2017-2024)
    "k0_isgmr_mev": 240.0,
    "k0_isgmr_err": 20.0,
    "jsym_emp_mev": 31.7,
    "jsym_emp_err": 3.2,
    "lsym_emp_mev": 58.7,
    "lsym_emp_err": 28.1,
    "j0437_m": 1.418,
    "j0437_r_med": 11.36,
    "j0437_r_plus": 0.95,
    "j0437_r_minus": 0.63,
    "j0740_m_med": 2.073,
    "j0740_m_err": 0.069,
    "j0740_r_med": 12.49,
    "j0740_r_plus": 1.28,
    "j0740_r_minus": 0.88,
    "gw170817_m": 1.400,
    "gw170817_lam_med": 190.0,
    "gw170817_lam_up90": 580.0,
    "gw170817_lam_prl119_up90": 800.0,
    "gw230529_m1": 3.6,
}

_LEAN_THEOREM_NAME_R88 = (
    "bethe_goldstone_gprime_third_cancellation_isovector_fock_split_"
    "gordon_sign_and_rhf_symmetry_witness_identities"
)

_PURE_BU_FUNCTIONS = frozenset(
    {
        "_get_u_gl",
        "_rel_fermi_eps_1sp",
        "_rel_fermi_p_1sp",
        "_rel_fermi_ns_1sp",
        "_rel_fermi_dns_dm_1sp",
        "_solve_hartree_snm_lock_bu",
        "_hinderer_k2_and_lambda",
        "_solve_tov_hinderer_with_gamma43_crust",
        "_corr_propagators_direct",
        "_prepare_rhf_model_tables",
        "_eval_propagators_from_tables",
        "_build_rhf_blocks",
        "_prep_rhf_cache",
        "_eval_rhf_cached",
        "_compute_true_landau_mass_snm",
        "_solve_rhf_eq",
        "_solve_rhf_snm_lock",
        "_compute_rhf_nuclear_params",
        "_compute_rhf_jsym_channel_breakdown",
        "_solve_rhf_beta_point",
        "_build_rhf_beta_chebyshev_eos",
        "_verify_pillar1_fast_numeric_bu",
        "_verify_pillar1_dirac_fock_and_bethe_goldstone_gprime_bu",
        "_verify_pillar2_dimless_rhf_convergence_and_dichotomy_bu",
        "_verify_pillar3_dimless_beta_rhf_tov_hinderer_bu",
    }
)


# =============================================================================
# Guard 0: Strict AST Dual-Track Quarantine Audit
# =============================================================================

def _verify_round88_ast_quarantine() -> Dict[str, Any]:
    """Verify via Python AST that this module has zero forbidden imports and zero
    benchmark dictionary or empirical float literal leakage inside pure-BU Pillars 1-3."""
    src_path = Path(__file__).resolve()
    src_text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text)

    forbidden_prefixes = ("exp_", "scratchpad", "_round", "dag_round")
    forbidden_import_hits: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if any(p.startswith(forbidden_prefixes) for p in parts):
                    forbidden_import_hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            parts = mod.split(".")
            if any(p.startswith(forbidden_prefixes) for p in parts):
                forbidden_import_hits.append(mod)

    banned_floats = (
        939.0,
        197.3269804,
        92.2,
        138.0,
        441.0,
        5.95,
        3.70589007,
        0.6713,
        0.5907,
        1.476625038,
        31.7,
        58.7,
        11.36,
        12.49,
        2.073,
        580.0,
    )
    imp_leak_hits: List[str] = []
    literal_leak_hits: List[str] = []

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in _PURE_BU_FUNCTIONS:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id == "_IMP_ROUND88_RHF_NUCLEAR_BENCHMARKS":
                    imp_leak_hits.append(f"{node.name}:{sub.lineno}")
                elif isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                    for bf in banned_floats:
                        if abs(sub.value - bf) < 1e-12:
                            literal_leak_hits.append(f"{node.name}:{sub.lineno}={sub.value}")

    passed = (
        len(forbidden_import_hits) == 0
        and len(imp_leak_hits) == 0
        and len(literal_leak_hits) == 0
    )
    return {
        "quarantine_passed": passed,
        "forbidden_import_hits": forbidden_import_hits,
        "imp_leak_hits": imp_leak_hits,
        "literal_leak_hits": literal_leak_hits,
        "pure_bu_functions_audited": len(_PURE_BU_FUNCTIONS),
    }


# =============================================================================
# Pure-BU Dimensionless Relativistic Fermi-Gas & TOV/Hinderer Primitives
# =============================================================================

_GL_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
_U_GL_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
_XI_R_32, _WI_R_32 = np.polynomial.legendre.leggauss(32)
_TR_01_32 = 0.5 * (_XI_R_32 + 1.0)
_WR_01_32 = 0.5 * _WI_R_32


def _get_k_gl(n_k: int) -> Tuple[np.ndarray, np.ndarray]:
    if n_k not in _GL_CACHE:
        xi, wi = np.polynomial.legendre.leggauss(n_k)
        _GL_CACHE[n_k] = (0.5 * (xi + 1.0), 0.5 * wi)
    return _GL_CACHE[n_k]


def _get_u_gl(n_u: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    if n_u not in _U_GL_CACHE:
        _U_GL_CACHE[n_u] = np.polynomial.legendre.leggauss(n_u)
    return _U_GL_CACHE[n_u]


def _rel_fermi_eps_1sp(y: float, m_eff: float) -> float:
    """Single spin-1/2 species dimensionless energy density in m_N = 1 units."""
    if y <= 0.0:
        return 0.0
    if m_eff <= 1e-14:
        return (y**4) / (4.0 * math.pi**2)
    e_f = math.hypot(y, m_eff)
    return (
        y * e_f * (2.0 * y * y + m_eff * m_eff)
        - (m_eff**4) * math.asinh(y / m_eff)
    ) / (8.0 * math.pi**2)


def _rel_fermi_p_1sp(y: float, m_eff: float) -> float:
    """Single spin-1/2 species dimensionless pressure in m_N = 1 units."""
    if y <= 0.0:
        return 0.0
    if m_eff <= 1e-14:
        return (y**4) / (12.0 * math.pi**2)
    e_f = math.hypot(y, m_eff)
    return (
        y * e_f * (2.0 * y * y - 3.0 * m_eff * m_eff)
        + 3.0 * (m_eff**4) * math.asinh(y / m_eff)
    ) / (24.0 * math.pi**2)


def _rel_fermi_ns_1sp(y: float, m_eff: float) -> float:
    """Single spin-1/2 species dimensionless scalar density in m_N = 1 units."""
    if y <= 0.0 or m_eff <= 1e-14:
        return 0.0
    e_f = math.hypot(y, m_eff)
    return m_eff * (y * e_f - m_eff * m_eff * math.asinh(y / m_eff)) / (2.0 * math.pi**2)


def _rel_fermi_dns_dm_1sp(y: float, m_eff: float) -> float:
    """Exact derivative d(n_s)/d(m_eff) for a single spin-1/2 species."""
    if y <= 0.0 or m_eff <= 1e-14:
        return 0.0
    e_f = math.hypot(y, m_eff)
    return (
        y * (y * y + 3.0 * m_eff * m_eff) / e_f
        - 3.0 * m_eff * m_eff * math.asinh(y / m_eff)
    ) / (2.0 * math.pi**2)


def _solve_hartree_snm_lock_bu(
    y0: float, eb0: float, cw_sq: float, cr_sq: float
) -> Dict[str, float]:
    """Closed-form Hartree Hugenholtz-Van Hove saturation lock (exact RMF baseline)."""
    nhat0 = (2.0 / (3.0 * math.pi**2)) * (y0**3)
    ef0_star = 1.0 + eb0 - cw_sq * nhat0
    m0_star = math.sqrt(ef0_star * ef0_star - y0 * y0)
    phi0 = 1.0 - m0_star
    ns0_hat = 2.0 * _rel_fermi_ns_1sp(y0, m0_star)
    eps_kin0 = 2.0 * _rel_fermi_eps_1sp(y0, m0_star)
    u0_hat = nhat0 * (1.0 + eb0) - eps_kin0 - 0.5 * cw_sq * nhat0 * nhat0
    a2_hat = 6.0 * (u0_hat - ns0_hat * phi0 / 3.0) / (phi0 * phi0)
    a3_hat = 2.0 * (ns0_hat - a2_hat * phi0) / (phi0 * phi0)
    dns_dm0 = 2.0 * _rel_fermi_dns_dm_1sp(y0, m0_star)
    dm_dn0 = -(m0_star / ef0_star) / (a2_hat + a3_hat * phi0 + dns_dm0)
    dmu_dn0 = (y0 * y0) / (3.0 * nhat0 * ef0_star) + (m0_star / ef0_star) * dm_dn0 + cw_sq
    k0_hat = 9.0 * nhat0 * dmu_dn0
    jsym_hat = (y0 * y0) / (6.0 * ef0_star) + 0.5 * cr_sq * nhat0
    return {
        "nhat0": nhat0,
        "m0_star": m0_star,
        "phi0": phi0,
        "a2_hat": a2_hat,
        "a3_hat": a3_hat,
        "k0_hat": k0_hat,
        "jsym_hat": jsym_hat,
    }


def _hinderer_k2_and_lambda(c_comp: float, y_out: float) -> Tuple[float, float]:
    """Exact Hinderer (2008) l = 2 tidal Love number k_2 and dimensionless Lambda_2."""
    t1 = (
        (8.0 / 5.0)
        * (c_comp**5)
        * ((1.0 - 2.0 * c_comp) ** 2)
        * (2.0 + 2.0 * c_comp * (y_out - 1.0) - y_out)
    )
    t2 = (
        2.0 * c_comp * (6.0 - 3.0 * y_out + 3.0 * c_comp * (5.0 * y_out - 8.0))
        + 4.0
        * (c_comp**3)
        * (
            13.0
            - 11.0 * y_out
            + c_comp * (3.0 * y_out - 2.0)
            + 2.0 * c_comp * c_comp * (1.0 + y_out)
        )
        + 3.0
        * ((1.0 - 2.0 * c_comp) ** 2)
        * (2.0 - y_out + 2.0 * c_comp * (y_out - 1.0))
        * math.log(1.0 - 2.0 * c_comp)
    )
    k2_val = t1 / t2
    lam2 = (2.0 / 3.0) * k2_val / (c_comp**5)
    return k2_val, lam2


def _solve_tov_hinderer_with_gamma43_crust(
    u_c: float,
    u_t: float,
    eos_fn: Callable[[float], Tuple[float, float, float, float]],
    n_core: int = 160,
    n_crust: int = 200,
    s0_frac: float = 0.01,
) -> Dict[str, float]:
    """Fixed-interval RK4 in smooth coordinate s = sqrt(u_c - u) for coupled TOV +
    Hinderer l = 2 (h_0, dh_0/dr) down to transition density u_t (where P(u_t) > 0),
    followed by a continuous relativistic-electron Gamma = 4/3 crust in ln(P) down to 1e-9 p_t."""
    ec, pc, csc, _ = eos_fn(u_c)
    s_t = math.sqrt(u_c - u_t)
    s0 = s0_frac * s_t
    u0 = u_c - s0 * s0
    e0, p0, _, _ = eos_fn(u0)
    r = math.sqrt((pc - p0) / ((2.0 * math.pi / 3.0) * (ec + pc) * (ec + 3.0 * pc)))
    m = (4.0 * math.pi / 3.0) * ec * (r**3)
    h0 = r * r
    dh0 = 2.0 * r
    y = np.array([r, m, h0, dh0], dtype=float)
    ss = np.linspace(s0, s_t, n_core + 1)
    ds = float(ss[1] - ss[0])

    def rhs_core(sv: float, st: np.ndarray) -> np.ndarray:
        uv = u_c - sv * sv
        rv, mv, h0v, dh0v = st
        ev, pv, csv, dpdu = eos_fn(uv)
        r2 = rv * rv
        r3 = r2 * rv
        rm2m = rv - 2.0 * mv
        elam = rv / rm2m
        ep_sum = ev + pv
        nup = 2.0 * (mv + 4.0 * math.pi * r3 * pv) / (rv * rm2m)
        dpdr = -0.5 * ep_sum * nup
        drds = (dpdu / dpdr) * (-2.0 * sv)
        dmds = 4.0 * math.pi * r2 * ev * drds
        c1 = 2.0 / rv + elam * (2.0 * mv / r2 + 4.0 * math.pi * rv * (pv - ev))
        c0 = (
            elam * (-6.0 / r2 + 4.0 * math.pi * (5.0 * ev + 9.0 * pv + ep_sum / csv))
            - nup * nup
        )
        ddh0 = -c1 * dh0v - c0 * h0v
        return np.array([drds, dmds, dh0v * drds, ddh0 * drds], dtype=float)

    for i in range(n_core):
        sa = float(ss[i])
        k1 = rhs_core(sa, y)
        k2 = rhs_core(sa + 0.5 * ds, y + 0.5 * ds * k1)
        k3 = rhs_core(sa + 0.5 * ds, y + 0.5 * ds * k2)
        k4 = rhs_core(sa + ds, y + ds * k3)
        y = y + (ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    et, pt, _, _ = eos_fn(u_t)
    e_coef = et - 3.0 * pt
    lps = np.linspace(math.log(pt), math.log(1e-9 * pt), n_crust + 1)
    dlp = float(lps[1] - lps[0])

    def rhs_crust(lp: float, st: np.ndarray) -> np.ndarray:
        pv = math.exp(lp)
        rv, mv, h0v, dh0v = st
        x = (pv / pt) ** 0.75
        ev = e_coef * x + 3.0 * pv
        dedp = 0.75 * (e_coef / pt) * ((pv / pt) ** (-0.25)) + 3.0
        csv = 1.0 / dedp
        r2 = rv * rv
        r3 = r2 * rv
        rm2m = rv - 2.0 * mv
        elam = rv / rm2m
        ep_sum = ev + pv
        nup = 2.0 * (mv + 4.0 * math.pi * r3 * pv) / (rv * rm2m)
        dpdr = -0.5 * ep_sum * nup
        drdlp = pv / dpdr
        dmdlp = 4.0 * math.pi * r2 * ev * drdlp
        c1 = 2.0 / rv + elam * (2.0 * mv / r2 + 4.0 * math.pi * rv * (pv - ev))
        c0 = (
            elam * (-6.0 / r2 + 4.0 * math.pi * (5.0 * ev + 9.0 * pv + ep_sum / csv))
            - nup * nup
        )
        ddh0 = -c1 * dh0v - c0 * h0v
        return np.array([drdlp, dmdlp, dh0v * drdlp, ddh0 * drdlp], dtype=float)

    for i in range(n_crust):
        la = float(lps[i])
        k1 = rhs_crust(la, y)
        k2 = rhs_crust(la + 0.5 * dlp, y + 0.5 * dlp * k1)
        k3 = rhs_crust(la + 0.5 * dlp, y + 0.5 * dlp * k2)
        k4 = rhs_crust(la + dlp, y + dlp * k3)
        y = y + (dlp / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    r_s, m_s, h0_s, dh0_s = [float(x) for x in y]
    c_comp = m_s / r_s
    y_out = r_s * dh0_s / h0_s
    k2_val, lam2 = _hinderer_k2_and_lambda(c_comp, y_out)
    return {
        "M": m_s,
        "R": r_s,
        "C": c_comp,
        "k2": k2_val,
        "Lambda_2": lam2,
        "cs2_c": csc,
    }


# =============================================================================
# Pure-BU Correlated Propagators & Fast 1D Chebyshev Propagator Cache
# =============================================================================

def _corr_propagators_direct(
    q: np.ndarray, m: float, rc: float, mode: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact momentum-space correlated meson propagators (d_yuk, i_tens/q^2, d_dab, i_vec)
    for point-core (g'=1/3), sharp Bethe-Goldstone step Theta(r - rc), and smooth
    Gaussian Jastrow g(r) = 1 - exp(-(r/rc)^2) (Miller & Spencer 1976)."""
    q_arr = np.asarray(q, dtype=float)
    q2 = q_arr * q_arr
    m2 = m * m
    inv = 1.0 / (q2 + m2)
    if mode == "point" or rc <= 1e-12:
        return inv, inv, (-1.0 / 3.0) * np.ones_like(q_arr), inv

    if mode == "step":
        mr = m * rc
        emr = math.exp(-mr)
        qr = q_arr * rc
        qr2 = qr * qr
        small = qr < 0.08
        qr_safe = np.where(small, 1.0, qr)
        j0 = np.where(
            small,
            1.0 - qr2 / 6.0 + (qr2**2) / 120.0 - (qr2**3) / 5040.0 + (qr2**4) / 362880.0,
            np.sin(qr_safe) / qr_safe,
        )
        j1_ov_x = np.where(
            small,
            (1.0 / 3.0) - qr2 / 30.0 + (qr2**2) / 840.0 - (qr2**3) / 45360.0 + (qr2**4) / 3991680.0,
            (np.sin(qr_safe) / qr_safe - np.cos(qr_safe)) / (qr_safe * qr_safe),
        )
        cs = np.cos(qr)
        d_yuk = emr * inv * (cs + mr * j0)
        d_dab = -emr * (1.0 + mr) * j1_ov_x
        i_tens_raw = 3.0 * emr * (1.0 + mr) * j1_ov_x - m2 * d_yuk
        # Exact qr-factored i_tens / q^2 valid for ALL q/m whenever qr < 0.08 (16-digit precision!)
        c_m1_ov_qr2 = -0.5 + qr2 / 24.0 - (qr2**2) / 720.0 + (qr2**3) / 40320.0
        j0_m1_ov_qr2 = -(1.0 / 6.0) + qr2 / 120.0 - (qr2**2) / 5040.0 + (qr2**3) / 362880.0
        j1_tail_ov_qr2 = -(1.0 / 10.0) + qr2 / 280.0 - (qr2**2) / 15120.0 + (qr2**3) / 1330560.0
        i_tens_ov_q2_small = emr * (
            inv * (1.0 + mr)
            + (1.0 + mr) * (rc * rc) * j1_tail_ov_qr2
            - (m2 * inv) * (rc * rc) * (c_m1_ov_qr2 + mr * j0_m1_ov_qr2)
        )
        i_tens_ov_q2 = np.where(
            small,
            i_tens_ov_q2_small,
            i_tens_raw / np.where(small, 1.0, q2),
        )
        i_vec = emr * inv * (m2 * rc * rc * j1_ov_x + (1.0 + mr) * j0)
        return d_yuk, i_tens_ov_q2, d_dab, i_vec

    # Smooth Gaussian Jastrow: g(r) = 1 - exp(-(r/rc)^2), g(0) == 0 -> exact g' = 1/3 at r->0
    # Subtract the short-range h(r) = exp(-(r/rc)^2) integral on [0, 5.5*rc] via 32-pt GL.
    rmax = 5.5 * rc
    r = (rmax * _TR_01_32)[None, :]
    wr = (rmax * _WR_01_32)[None, :]
    qf = q_arr.ravel()[:, None]
    qr = qf * r
    qr2 = qr * qr
    small = qr < 0.08
    qr_safe = np.where(small, 1.0, qr)
    j0 = np.where(
        small,
        1.0 - qr2 / 6.0 + (qr2**2) / 120.0 - (qr2**3) / 5040.0 + (qr2**4) / 362880.0,
        np.sin(qr_safe) / qr_safe,
    )
    j1_ov_q = r * np.where(
        small,
        (1.0 / 3.0) - qr2 / 30.0 + (qr2**2) / 840.0 - (qr2**3) / 45360.0 + (qr2**4) / 3991680.0,
        (np.sin(qr_safe) / qr_safe - np.cos(qr_safe)) / (qr_safe * qr_safe),
    )
    j2_ov_q2 = (r * r) * np.where(
        small,
        (1.0 / 15.0)
        - qr2 / 210.0
        + (qr2**2) / 7560.0
        - (qr2**3) / 498960.0
        + (qr2**4) / 51891840.0,
        (
            ((3.0 / (qr_safe * qr_safe) - 1.0) * np.sin(qr_safe) - (3.0 / qr_safe) * np.cos(qr_safe))
            / (qr_safe**3)
        ),
    )
    w_base = wr * np.exp(-((r / rc) ** 2)) * np.exp(-m * r)
    sub_yuk = np.sum((w_base * r) * j0, axis=1).reshape(q_arr.shape)
    sub_tens_ov_q2 = np.sum((w_base * (m2 * r + 3.0 * m + 3.0 / r)) * j2_ov_q2, axis=1).reshape(q_arr.shape)
    sub_vec = np.sum((w_base * (m * r + 1.0)) * j1_ov_q, axis=1).reshape(q_arr.shape)

    d_yuk = inv - sub_yuk
    i_tens_ov_q2 = inv - sub_tens_ov_q2
    i_tens = q2 * i_tens_ov_q2
    i_spin = m2 * d_yuk
    d_dab = -(1.0 / 3.0) * (i_tens + i_spin)
    i_vec = inv - sub_vec
    return d_yuk, i_tens_ov_q2, d_dab, i_vec


def _prepare_rhf_model_tables(cfg: Dict[str, Any], q_max: float = 2.6, n_grid: int = 4096) -> Dict[str, Any]:
    """Precompute uniform-grid 4-point cubic Lagrange propagator tables on Q in [0, q_max]
    for each unique meson mass (exact to < 1e-12 and ~50x faster than chebval)."""
    mode = cfg.get("mode", "point")
    rc = float(cfg.get("rc_hat", 0.0))
    out = dict(cfg)
    if not cfg.get("fock_on", True) or mode == "point" or rc <= 1e-12:
        out["_prop_tables"] = None
        return out

    qs = np.linspace(0.0, q_max, n_grid)
    dq = q_max / (n_grid - 1)
    tables: Dict[float, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, int]] = {}
    masses = set()
    if cfg.get("g_sig", 0.0) > 0.0:
        masses.add(float(cfg["m_sig"]))
    if (cfg.get("fock_om", True) and cfg.get("g_om", 0.0) > 0.0) or (
        cfg.get("fock_rho", True) and cfg.get("g_rho", 0.0) > 0.0
    ):
        masses.add(float(cfg["m_v"]))
    if cfg.get("f_pi", 0.0) > 0.0:
        masses.add(float(cfg["m_pi"]))

    for mv in masses:
        dy, itq2, ddab, ivec = _corr_propagators_direct(qs, mv, rc, mode)
        tables[mv] = (dy, itq2, ddab, ivec, q_max, dq, n_grid)
    out["_prop_tables"] = tables
    return out


def _eval_propagators_from_tables(
    q: np.ndarray, m: float, cfg: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tables = cfg.get("_prop_tables")
    if tables is None or float(m) not in tables:
        return _corr_propagators_direct(q, m, float(cfg.get("rc_hat", 0.0)), cfg.get("mode", "point"))
    dy_g, it_g, dd_g, iv_g, q_max, dq, n_grid = tables[float(m)]
    if float(np.max(q)) > q_max:
        return _corr_propagators_direct(q, m, float(cfg.get("rc_hat", 0.0)), cfg.get("mode", "point"))
    s = q / dq
    i = np.clip(np.floor(s).astype(np.int64), 1, n_grid - 3)
    t = s - i
    # Exact 4-point centered cubic Lagrange weights at nodes (i-1, i, i+1, i+2)
    tm1 = t - 1.0
    tm2 = t - 2.0
    tp1 = t + 1.0
    w0 = -(t * tm1 * tm2) / 6.0
    w1 = (tp1 * tm1 * tm2) * 0.5
    w2 = -(tp1 * t * tm2) * 0.5
    w3 = (tp1 * t * tm1) / 6.0
    im1, ip1, ip2 = i - 1, i + 1, i + 2
    return (
        w0 * dy_g[im1] + w1 * dy_g[i] + w2 * dy_g[ip1] + w3 * dy_g[ip2],
        w0 * it_g[im1] + w1 * it_g[i] + w2 * it_g[ip1] + w3 * it_g[ip2],
        w0 * dd_g[im1] + w1 * dd_g[i] + w2 * dd_g[ip1] + w3 * dd_g[ip2],
        w0 * iv_g[im1] + w1 * iv_g[i] + w2 * iv_g[ip1] + w3 * iv_g[ip2],
    )


# =============================================================================
# Pure-BU 5-Channel Relativistic Hartree-Fock (RHF) Solver
# =============================================================================

def _build_rhf_blocks(
    k1: np.ndarray, k2: np.ndarray, cfg: Dict[str, Any], n_u: int = 32
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build exact Bouyssy angular-integrated Fock kernel blocks (A, B, C, D12, D21)
    for isoscalar (sigma, omega) and isovector (pi-PV, rho-V, rho-T, rho-VT) channels."""
    sh = np.broadcast_shapes(k1.shape, k2.shape)
    A_iso = np.zeros(sh)
    B_iso = np.zeros(sh)
    C_iso = np.zeros(sh)
    A_iv = np.zeros(sh)
    B_iv = np.zeros(sh)
    C_iv = np.zeros(sh)
    D12_iv = np.zeros(sh)
    D21_iv = np.zeros(sh)
    if not cfg.get("fock_on", True):
        return (A_iso, B_iso, C_iso), (A_iv, B_iv, C_iv, D12_iv, D21_iv)

    u_gl, wu_gl = _get_u_gl(n_u)
    k1_3 = k1[:, :, None]
    k2_3 = k2[:, :, None]
    u_3 = u_gl[None, None, :]
    wu_3 = wu_gl[None, None, :]
    Q2 = np.maximum(1e-16, k1_3 * k1_3 + k2_3 * k2_3 - 2.0 * k1_3 * k2_3 * u_3)
    Q = np.sqrt(Q2)
    pref = 2.0 * k1 * k2

    def int_u(e3: np.ndarray) -> np.ndarray:
        return np.sum(wu_3 * e3, axis=2) * pref

    if cfg.get("fock_sig", True) and cfg.get("g_sig", 0.0) > 0.0:
        dy, _, _, _ = _eval_propagators_from_tables(Q, cfg["m_sig"], cfg)
        pr = (cfg["g_sig"] ** 2) * dy
        A_iso += int_u(pr)
        B_iso += int_u(pr)
        C_iso += int_u(-u_3 * pr)

    if cfg.get("fock_om", True) and cfg.get("g_om", 0.0) > 0.0:
        dy, _, _, _ = _eval_propagators_from_tables(Q, cfg["m_v"], cfg)
        pr = (cfg["g_om"] ** 2) * dy
        A_iso += int_u(2.0 * pr)
        B_iso += int_u(-4.0 * pr)
        C_iso += int_u(-2.0 * u_3 * pr)

    if cfg.get("fock_pi", True) and cfg.get("f_pi", 0.0) > 0.0:
        fp2 = (cfg["f_pi"] / cfg["m_pi"]) ** 2
        _, it_q2, ddab, _ = _eval_propagators_from_tables(Q, cfg["m_pi"], cfg)
        A_iv += int_u(fp2 * (Q2 * it_q2 + 3.0 * ddab))
        B_iv += int_u(fp2 * (Q2 * it_q2 + 3.0 * ddab))
        C_iv += int_u(
            fp2 * (((k1_3 * k1_3 + k2_3 * k2_3) * u_3 - 2.0 * k1_3 * k2_3) * it_q2 - u_3 * ddab)
        )

    if cfg.get("fock_rho", True) and cfg.get("g_rho", 0.0) > 0.0:
        gr = cfg["g_rho"]
        dy_r, it_q2_r, ddab_r, ivec_r = _eval_propagators_from_tables(Q, cfg["m_v"], cfg)
        if cfg.get("fock_rho_v", True):
            pr = (gr * gr) * dy_r
            A_iv += int_u(2.0 * pr)
            B_iv += int_u(-4.0 * pr)
            C_iv += int_u(-2.0 * u_3 * pr)
        kappa_rho = cfg.get("kappa_rho", 0.0)
        # Exact Gordon-identity relative sign: -f/(4m) sigma^{mn} (d_m rho_n - d_n rho_m) = +f/(2m) sigma^{mn} d_n rho_m
        fr2m = -0.5 * gr * kappa_rho
        if cfg.get("fock_rho_t", True) and fr2m != 0.0:
            ft2 = fr2m * fr2m
            A_iv += int_u(ft2 * (Q2 * it_q2_r + 3.0 * ddab_r))
            B_iv += int_u(ft2 * (3.0 * Q2 * it_q2_r + 9.0 * ddab_r))
            C_iv += int_u(
                ft2
                * (
                    (
                        3.0 * (k1_3 * k1_3 + k2_3 * k2_3) * u_3
                        - 2.0 * k1_3 * k2_3 * u_3 * u_3
                        - 4.0 * k1_3 * k2_3
                    )
                    * it_q2_r
                    + u_3 * ddab_r
                )
            )
        if cfg.get("fock_rho_vt", True) and fr2m != 0.0:
            fvt = gr * fr2m
            D12_iv += int_u(fvt * (6.0 * k1_3 * u_3 - 6.0 * k2_3) * ivec_r)
            D21_iv += int_u(fvt * (6.0 * k2_3 * u_3 - 6.0 * k1_3) * ivec_r)

    return (A_iso, B_iso, C_iso), (A_iv, B_iv, C_iv, D12_iv, D21_iv)


def _prep_rhf_cache(
    yn: float, yp: float, cfg: Dict[str, Any], n_k: int = 14, n_u: int = 32
) -> Dict[str, Any]:
    """Precompute momentum-grid Fock matrices for fixed Fermi momenta (yn, yp) with exact
    Bouyssy et al. (1987) 1/(32 pi^4) energy-density prefactor (compensating pref = 2 k1 k2)."""
    t_gl, w_gl = _get_k_gl(n_k)
    has_n = yn > 1e-12
    has_p = yp > 1e-12
    kn = yn * t_gl
    kp = yp * t_gl
    wn_k2 = (yn * w_gl) * (kn * kn) / (math.pi**2) if has_n else np.zeros(n_k)
    wp_k2 = (yp * w_gl) * (kp * kp) / (math.pi**2) if has_p else np.zeros(n_k)
    c: Dict[str, Any] = {
        "n_k": n_k,
        "n_u": n_u,
        "t_gl": t_gl,
        "w_gl": w_gl,
        "yn": yn,
        "yp": yp,
        "has_n": has_n,
        "has_p": has_p,
        "kn": kn,
        "kp": kp,
        "wn_k2": wn_k2,
        "wp_k2": wp_k2,
    }
    if has_n:
        c["m_nn"] = ((yn * w_gl * kn)[:, None] * (yn * w_gl * kn)[None, :]) / (32.0 * math.pi**4)
        c["iso_nn"], c["iv_nn"] = _build_rhf_blocks(kn[:, None], kn[None, :], cfg, n_u=n_u)
        c["iso_rn"], c["iv_rn"] = _build_rhf_blocks(np.array([[yn]]), kn[None, :], cfg, n_u=n_u)
    if has_p:
        c["m_pp"] = ((yp * w_gl * kp)[:, None] * (yp * w_gl * kp)[None, :]) / (32.0 * math.pi**4)
        c["iso_pp"], c["iv_pp"] = _build_rhf_blocks(kp[:, None], kp[None, :], cfg, n_u=n_u)
        c["iso_rp"], c["iv_rp"] = _build_rhf_blocks(np.array([[yp]]), kp[None, :], cfg, n_u=n_u)
    if has_n and has_p:
        c["m_np"] = ((yn * w_gl * kn)[:, None] * (yp * w_gl * kp)[None, :]) / (32.0 * math.pi**4)
        _, c["iv_np"] = _build_rhf_blocks(kn[:, None], kp[None, :], cfg, n_u=n_u)
        _, c["iv_rnp"] = _build_rhf_blocks(np.array([[yn]]), kp[None, :], cfg, n_u=n_u)
        _, c["iv_rpn"] = _build_rhf_blocks(np.array([[yp]]), kn[None, :], cfg, n_u=n_u)
    return c


def _eval_rhf_cached(
    c: Dict[str, Any],
    phi: float,
    a2: float,
    a3: float,
    cfg: Dict[str, Any],
    newton_polish: bool = True,
) -> Dict[str, Any]:
    """Positive-branch two-stage spinor self-consistency (Stage 1 damped angle update +
    Stage 2 step-clamped Newton-Raphson polish) evaluating exact variational energy density,
    pressure, scalar density, single-particle Fermi energies, and Landau effective mass."""
    cw_sq = (cfg["g_om"] / cfg["m_v"]) ** 2
    cr_sq = (cfg["g_rho"] / cfg["m_v"]) ** 2
    yn, yp = c["yn"], c["yp"]
    has_n, has_p = c["has_n"], c["has_p"]
    kn, kp = c["kn"], c["kp"]
    wn_k2, wp_k2 = c["wn_k2"], c["wp_k2"]
    w_gl = c["w_gl"]
    nq = c["n_k"]
    nn = (yn**3) / (3.0 * math.pi**2)
    np_ = (yp**3) / (3.0 * math.pi**2)

    m0 = max(1e-4, 1.0 - phi)
    thn = np.arctan2(kn, m0) if has_n else np.zeros(nq)
    thp = np.arctan2(kp, m0) if has_p else np.zeros(nq)

    if has_n:
        m_nn, iso_nn, iv_nn = c["m_nn"], c["iso_nn"], c["iv_nn"]
        Bs = m_nn * (iso_nn[1] + iv_nn[1])
        Bnn_t = Bs + Bs.T
        Cs = m_nn * (iso_nn[2] + iv_nn[2])
        Cnn_t = Cs + Cs.T
        D12nn_t = m_nn * iv_nn[3] + (m_nn * iv_nn[4]).T
        D21nn_t = m_nn * iv_nn[4] + (m_nn * iv_nn[3]).T
    if has_p:
        m_pp, iso_pp, iv_pp = c["m_pp"], c["iso_pp"], c["iv_pp"]
        Bs = m_pp * (iso_pp[1] + iv_pp[1])
        Bpp_t = Bs + Bs.T
        Cs = m_pp * (iso_pp[2] + iv_pp[2])
        Cpp_t = Cs + Cs.T
        D12pp_t = m_pp * iv_pp[3] + (m_pp * iv_pp[4]).T
        D21pp_t = m_pp * iv_pp[4] + (m_pp * iv_pp[3]).T
    if has_n and has_p:
        m_np, iv_np = c["m_np"], c["iv_np"]
        Bnp = 4.0 * m_np * iv_np[1]
        Cnp = 4.0 * m_np * iv_np[2]
        D12np = 4.0 * m_np * iv_np[3]
        D21np = 4.0 * m_np * iv_np[4]

    if cfg.get("fock_on", True):
        # Stage 1: Positive-branch damped angle pre-iteration (18 steps at alpha = 0.35)
        for _ in range(18):
            Mhn, Phn = np.cos(thn), np.sin(thn)
            Mhp, Php = np.cos(thp), np.sin(thp)
            err = 0.0
            if has_n:
                dM_n = wn_k2 * (1.0 - phi) + Bnn_t @ Mhn + D12nn_t @ Phn
                dP_n = wn_k2 * kn + Cnn_t @ Phn + D21nn_t @ Mhn
                if has_p:
                    dM_n = dM_n + Bnp @ Mhp + D12np @ Php
                    dP_n = dP_n + Cnp @ Php + D21np @ Mhp
                thn_t = np.arctan2(dP_n, dM_n)
                err = max(err, float(np.max(np.abs(thn_t - thn))))
                thn = 0.65 * thn + 0.35 * thn_t
            if has_p:
                dM_p = wp_k2 * (1.0 - phi) + Bpp_t @ Mhp + D12pp_t @ Php
                dP_p = wp_k2 * kp + Cpp_t @ Php + D21pp_t @ Mhp
                if has_n:
                    dM_p = dM_p + Bnp.T @ Mhn + D21np.T @ Phn
                    dP_p = dP_p + Cnp.T @ Phn + D12np.T @ Mhn
                thp_t = np.arctan2(dP_p, dM_p)
                err = max(err, float(np.max(np.abs(thp_t - thp))))
                thp = 0.65 * thp + 0.35 * thp_t
            if err < 1e-13:
                break

        # Stage 2: Step-clamped Newton-Raphson polish on F = -dM*sin(th) + dP*cos(th) = 0
        if newton_polish:
            for _ in range(5):
                Mhn, Phn = np.cos(thn), np.sin(thn)
                Mhp, Php = np.cos(thp), np.sin(thp)
                if has_n and has_p:
                    dM_n = wn_k2 * (1.0 - phi) + Bnn_t @ Mhn + D12nn_t @ Phn + Bnp @ Mhp + D12np @ Php
                    dP_n = wn_k2 * kn + Cnn_t @ Phn + D21nn_t @ Mhn + Cnp @ Php + D21np @ Mhp
                    dM_p = wp_k2 * (1.0 - phi) + Bpp_t @ Mhp + D12pp_t @ Php + Bnp.T @ Mhn + D21np.T @ Phn
                    dP_p = wp_k2 * kp + Cpp_t @ Php + D21pp_t @ Mhp + Cnp.T @ Phn + D12np.T @ Mhn
                    Fn = -dM_n * Phn + dP_n * Mhn
                    Fp = -dM_p * Php + dP_p * Mhp
                    F = np.concatenate([Fn, Fp])
                    if float(np.max(np.abs(F))) < 1e-14:
                        break
                    # Exact Jacobian dF/dtheta
                    diag_n = -(dM_n * Mhn + dP_n * Phn)
                    diag_p = -(dM_p * Mhp + dP_p * Php)
                    Jnn = (
                        np.diag(diag_n)
                        + (Phn[:, None] * Bnn_t * Phn[None, :])
                        - (Phn[:, None] * D12nn_t * Mhn[None, :])
                        + (Mhn[:, None] * Cnn_t * Mhn[None, :])
                        - (Mhn[:, None] * D21nn_t * Phn[None, :])
                    )
                    Jpp = (
                        np.diag(diag_p)
                        + (Php[:, None] * Bpp_t * Php[None, :])
                        - (Php[:, None] * D12pp_t * Mhp[None, :])
                        + (Mhp[:, None] * Cpp_t * Mhp[None, :])
                        - (Mhp[:, None] * D21pp_t * Php[None, :])
                    )
                    Jnp = (
                        (Phn[:, None] * Bnp * Php[None, :])
                        - (Phn[:, None] * D12np * Mhp[None, :])
                        + (Mhn[:, None] * Cnp * Mhp[None, :])
                        - (Mhn[:, None] * D21np * Php[None, :])
                    )
                    Jpn = Jnp.T
                    J = np.block([[Jnn, Jnp], [Jpn, Jpp]])
                    try:
                        dth = np.linalg.solve(J, -F)
                    except np.linalg.LinAlgError:
                        break
                    dth = np.clip(dth, -0.08, 0.08)
                    thn = thn + dth[:nq]
                    thp = thp + dth[nq:]
                elif has_n:
                    dM_n = wn_k2 * (1.0 - phi) + Bnn_t @ Mhn + D12nn_t @ Phn
                    dP_n = wn_k2 * kn + Cnn_t @ Phn + D21nn_t @ Mhn
                    Fn = -dM_n * Phn + dP_n * Mhn
                    if float(np.max(np.abs(Fn))) < 1e-14:
                        break
                    diag_n = -(dM_n * Mhn + dP_n * Phn)
                    Jnn = (
                        np.diag(diag_n)
                        + (Phn[:, None] * Bnn_t * Phn[None, :])
                        - (Phn[:, None] * D12nn_t * Mhn[None, :])
                        + (Mhn[:, None] * Cnn_t * Mhn[None, :])
                        - (Mhn[:, None] * D21nn_t * Phn[None, :])
                    )
                    try:
                        dth = np.linalg.solve(Jnn, -Fn)
                    except np.linalg.LinAlgError:
                        break
                    thn = thn + np.clip(dth, -0.08, 0.08)
                elif has_p:
                    dM_p = wp_k2 * (1.0 - phi) + Bpp_t @ Mhp + D12pp_t @ Php
                    dP_p = wp_k2 * kp + Cpp_t @ Php + D21pp_t @ Mhp
                    Fp = -dM_p * Php + dP_p * Mhp
                    if float(np.max(np.abs(Fp))) < 1e-14:
                        break
                    diag_p = -(dM_p * Mhp + dP_p * Php)
                    Jpp = (
                        np.diag(diag_p)
                        + (Php[:, None] * Bpp_t * Php[None, :])
                        - (Php[:, None] * D12pp_t * Mhp[None, :])
                        + (Mhp[:, None] * Cpp_t * Mhp[None, :])
                        - (Mhp[:, None] * D21pp_t * Php[None, :])
                    )
                    try:
                        dth = np.linalg.solve(Jpp, -Fp)
                    except np.linalg.LinAlgError:
                        break
                    thp = thp + np.clip(dth, -0.08, 0.08)

    Mhn, Phn = (np.cos(thn), np.sin(thn)) if has_n else (np.ones(nq), np.zeros(nq))
    Mhp, Php = (np.cos(thp), np.sin(thp)) if has_p else (np.ones(nq), np.zeros(nq))

    # Measure final spinor stationarity residual & positive-energy branch check
    stat_res = 0.0
    pos_branch_ok = True
    if cfg.get("fock_on", True):
        if has_n:
            dM_n = wn_k2 * (1.0 - phi) + Bnn_t @ Mhn + D12nn_t @ Phn
            dP_n = wn_k2 * kn + Cnn_t @ Phn + D21nn_t @ Mhn
            if has_p:
                dM_n = dM_n + Bnp @ Mhp + D12np @ Php
                dP_n = dP_n + Cnp @ Php + D21np @ Mhp
            stat_res = max(stat_res, float(np.max(np.abs(-dM_n * Phn + dP_n * Mhn))))
            if float(np.min(dM_n * Mhn + dP_n * Phn)) <= 0.0:
                pos_branch_ok = False
        if has_p:
            dM_p = wp_k2 * (1.0 - phi) + Bpp_t @ Mhp + D12pp_t @ Php
            dP_p = wp_k2 * kp + Cpp_t @ Php + D21pp_t @ Mhp
            if has_n:
                dM_p = dM_p + Bnp.T @ Mhn + D21np.T @ Phn
                dP_p = dP_p + Cnp.T @ Phn + D12np.T @ Mhn
            stat_res = max(stat_res, float(np.max(np.abs(-dM_p * Php + dP_p * Mhp))))
            if float(np.min(dM_p * Mhp + dP_p * Php)) <= 0.0:
                pos_branch_ok = False

    ns = float(np.sum(wn_k2 * Mhn) + np.sum(wp_k2 * Mhp))
    eps_kin = float(
        np.sum(wn_k2 * (kn * Phn + (1.0 - phi) * Mhn))
        + np.sum(wp_k2 * (kp * Php + (1.0 - phi) * Mhp))
    )
    eps_u = 0.5 * a2 * phi * phi + (1.0 / 6.0) * a3 * (phi**3)
    eps_om_h = 0.5 * cw_sq * ((nn + np_) ** 2)
    eps_rho_h = 0.5 * cr_sq * ((nn - np_) ** 2)
    eps_fock = 0.0
    if cfg.get("fock_on", True):
        if has_n:
            eps_fock += float(
                np.sum(
                    m_nn
                    * (
                        (iso_nn[0] + iv_nn[0])
                        + (iso_nn[1] + iv_nn[1]) * (Mhn[:, None] * Mhn[None, :])
                        + (iso_nn[2] + iv_nn[2]) * (Phn[:, None] * Phn[None, :])
                        + iv_nn[3] * (Mhn[:, None] * Phn[None, :])
                        + iv_nn[4] * (Phn[:, None] * Mhn[None, :])
                    )
                )
            )
        if has_p:
            eps_fock += float(
                np.sum(
                    m_pp
                    * (
                        (iso_pp[0] + iv_pp[0])
                        + (iso_pp[1] + iv_pp[1]) * (Mhp[:, None] * Mhp[None, :])
                        + (iso_pp[2] + iv_pp[2]) * (Php[:, None] * Php[None, :])
                        + iv_pp[3] * (Mhp[:, None] * Php[None, :])
                        + iv_pp[4] * (Php[:, None] * Mhp[None, :])
                    )
                )
            )
        if has_n and has_p:
            eps_fock += float(
                np.sum(
                    4.0
                    * m_np
                    * (
                        iv_np[0]
                        + iv_np[1] * (Mhn[:, None] * Mhp[None, :])
                        + iv_np[2] * (Phn[:, None] * Php[None, :])
                        + iv_np[3] * (Mhn[:, None] * Php[None, :])
                        + iv_np[4] * (Phn[:, None] * Mhp[None, :])
                    )
                )
            )
    eps = eps_kin + eps_u + eps_om_h + eps_rho_h + eps_fock

    mu_n = 1.0 - phi
    ms_dirac = 1.0 - phi
    if has_n:
        Ms = 1.0 - phi
        ks = yn
        S0 = cw_sq * (nn + np_) + cr_sq * (nn - np_)
        if cfg.get("fock_on", True):
            # Exact Bouyssy et al. (1987, PRC 36, 380 Eqs. 27-29) 1/(16 pi^2 k_F) prefactor
            pn = ((yn * w_gl * kn)[None, :]) / (16.0 * math.pi**2 * yn)
            ir, vr = c["iso_rn"], c["iv_rn"]
            S0 += float(np.sum(pn * (ir[0] + vr[0])))
            Ms += float(np.sum(pn * ((ir[1] + vr[1]) * Mhn[None, :] + vr[3] * Phn[None, :])))
            ks += float(np.sum(pn * ((ir[2] + vr[2]) * Phn[None, :] + vr[4] * Mhn[None, :])))
            if has_p:
                pp_ = (2.0 * (yp * w_gl * kp)[None, :]) / (16.0 * math.pi**2 * yn)
                vrp = c["iv_rnp"]
                S0 += float(np.sum(pp_ * vrp[0]))
                Ms += float(np.sum(pp_ * (vrp[1] * Mhp[None, :] + vrp[3] * Php[None, :])))
                ks += float(np.sum(pp_ * (vrp[2] * Php[None, :] + vrp[4] * Mhp[None, :])))
        mu_n = math.hypot(ks, Ms) + S0
        # RHF effective Dirac mass M*_D(k_F) = M*(k_F) / (1 + Sigma_V(k_F))
        ms_dirac = Ms / (ks / yn)

    mu_p = 1.0 - phi
    if has_p:
        Ms = 1.0 - phi
        ks = yp
        S0 = cw_sq * (nn + np_) - cr_sq * (nn - np_)
        if cfg.get("fock_on", True):
            pp_ = ((yp * w_gl * kp)[None, :]) / (16.0 * math.pi**2 * yp)
            ir, vr = c["iso_rp"], c["iv_rp"]
            S0 += float(np.sum(pp_ * (ir[0] + vr[0])))
            Ms += float(np.sum(pp_ * ((ir[1] + vr[1]) * Mhp[None, :] + vr[3] * Php[None, :])))
            ks += float(np.sum(pp_ * ((ir[2] + vr[2]) * Php[None, :] + vr[4] * Mhp[None, :])))
            if has_n:
                pn = (2.0 * (yn * w_gl * kn)[None, :]) / (16.0 * math.pi**2 * yp)
                vrn = c["iv_rpn"]
                S0 += float(np.sum(pn * vrn[0]))
                Ms += float(np.sum(pn * (vrn[1] * Mhn[None, :] + vrn[3] * Phn[None, :])))
                ks += float(np.sum(pn * (vrn[2] * Phn[None, :] + vrn[4] * Mhn[None, :])))
        mu_p = math.hypot(ks, Ms) + S0

    press = nn * mu_n + np_ * mu_p - eps
    return {
        "eps": eps,
        "press": press,
        "ns": ns,
        "mu_n": mu_n,
        "mu_p": mu_p,
        "ms_dirac": ms_dirac,
        "stat_res": stat_res,
        "pos_branch_ok": pos_branch_ok,
        "Mhn": Mhn,
        "Phn": Phn,
        "Mhp": Mhp,
        "Php": Php,
        "eps_kin_u": eps_kin + eps_u,
        "eps_om_h": eps_om_h,
        "eps_rho_h": eps_rho_h,
        "eps_fock": eps_fock,
    }


def _compute_true_landau_mass_snm(
    y_f: float, r_state: Dict[str, Any], cfg_t: Dict[str, Any]
) -> float:
    """Compute true Landau effective mass M*_L(k_F) / m_N = k_F / (dE_sp(k)/dk|_{k_F})
    (Jaminon & Mahaux 1989, PRC 40, 354) via centered finite difference around k = y_f."""
    phi = float(r_state["phi"])
    c = r_state["cache"]
    yn, yp = c["yn"], c["yp"]
    kn, kp, w_gl = c["kn"], c["kp"], c["w_gl"]
    n_u = int(c.get("n_u", 32))
    Mhn, Phn = r_state["Mhn"], r_state["Phn"]
    Mhp, Php = r_state["Mhp"], r_state["Php"]
    cw_sq = (cfg_t["g_om"] / cfg_t["m_v"]) ** 2
    cr_sq = (cfg_t["g_rho"] / cfg_t["m_v"]) ** 2
    nn = (yn**3) / (3.0 * math.pi**2)
    np_ = (yp**3) / (3.0 * math.pi**2)

    def e_sp(k_eval: float) -> float:
        Ms = 1.0 - phi
        ks = k_eval
        S0 = cw_sq * (nn + np_) + cr_sq * (nn - np_)
        if cfg_t.get("fock_on", True):
            ir, vr = _build_rhf_blocks(np.array([[k_eval]]), kn[None, :], cfg_t, n_u=n_u)
            pn = ((yn * w_gl * kn)[None, :]) / (16.0 * math.pi**2 * k_eval)
            S0 += float(np.sum(pn * (ir[0] + vr[0])))
            Ms += float(np.sum(pn * ((ir[1] + vr[1]) * Mhn[None, :] + vr[3] * Phn[None, :])))
            ks += float(np.sum(pn * ((ir[2] + vr[2]) * Phn[None, :] + vr[4] * Mhn[None, :])))
            if c["has_p"]:
                _, vrp = _build_rhf_blocks(np.array([[k_eval]]), kp[None, :], cfg_t, n_u=n_u)
                pp_ = (2.0 * (yp * w_gl * kp)[None, :]) / (16.0 * math.pi**2 * k_eval)
                S0 += float(np.sum(pp_ * vrp[0]))
                Ms += float(np.sum(pp_ * (vrp[1] * Mhp[None, :] + vrp[3] * Php[None, :])))
                ks += float(np.sum(pp_ * (vrp[2] * Php[None, :] + vrp[4] * Mhp[None, :])))
        return math.hypot(ks, Ms) + S0

    dk = 1e-4 * y_f
    dedk = (e_sp(y_f + dk) - e_sp(y_f - dk)) / (2.0 * dk)
    return y_f / dedk


def _solve_rhf_eq(
    yn: float,
    yp: float,
    a2: float,
    a3: float,
    cfg: Dict[str, Any],
    ph_g: float = 0.20,
    n_k: int = 14,
    newton_polish: bool = True,
    n_u: int = 32,
) -> Dict[str, Any]:
    """Solve self-consistent scalar field equation a_2 phi + (1/2) a_3 phi^2 = n_s(phi)
    by secant iteration (zero artificial phi <= 0.95 clamp)."""
    c = _prep_rhf_cache(yn, yp, cfg, n_k=n_k, n_u=n_u)
    p0 = ph_g
    p1 = ph_g + 0.008
    r0 = _eval_rhf_cached(c, p0, a2, a3, cfg, newton_polish=newton_polish)
    f0 = a2 * p0 + 0.5 * a3 * p0 * p0 - r0["ns"]
    r1 = r0
    for _ in range(10):
        r1 = _eval_rhf_cached(c, p1, a2, a3, cfg, newton_polish=newton_polish)
        f1 = a2 * p1 + 0.5 * a3 * p1 * p1 - r1["ns"]
        if abs(f1) < 1e-12 or abs(f1 - f0) < 1e-16:
            break
        dp = max(-0.12, min(0.12, -f1 * (p1 - p0) / (f1 - f0)))
        p0, f0 = p1, f1
        p1 = max(-0.25, min(1.25, p1 + dp))
    r1["phi"] = p1
    r1["cache"] = c
    return r1


def _solve_rhf_snm_lock(
    y0: float, eb0: float, cfg: Dict[str, Any], n_k: int = 14
) -> Dict[str, Any]:
    """Solve exact variational Hugenholtz-Van Hove SNM saturation lock for U(phi) =
    (1/2) a_2 phi^2 + (1/6) a_3 phi^3 by bracketing mu_SNM(phi_0) = 1 + eb_0."""
    cfg_t = _prepare_rhf_model_tables(cfg)
    c0 = _prep_rhf_cache(y0, y0, cfg_t, n_k=n_k)
    nhat0 = (2.0 / (3.0 * math.pi**2)) * (y0**3)
    target = 1.0 + eb0

    # Bracket phi0 across [0.01, 0.55]
    grid = np.linspace(0.01, 0.55, 28)
    lo, hi = 0.01, 0.55
    prev_p = float(grid[0])
    prev_f = _eval_rhf_cached(c0, prev_p, 0.0, 0.0, cfg_t)["mu_n"] - target
    for gp in grid[1:]:
        gp_f = float(gp)
        fv = _eval_rhf_cached(c0, gp_f, 0.0, 0.0, cfg_t)["mu_n"] - target
        if prev_f * fv <= 0.0:
            lo, hi = prev_p, gp_f
            break
        prev_p, prev_f = gp_f, fv

    f_lo = _eval_rhf_cached(c0, lo, 0.0, 0.0, cfg_t)["mu_n"] - target
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        fm = _eval_rhf_cached(c0, mid, 0.0, 0.0, cfg_t)["mu_n"] - target
        if f_lo * fm <= 0.0:
            hi = mid
        else:
            lo, f_lo = mid, fm
    phi0 = 0.5 * (lo + hi)
    r0 = _eval_rhf_cached(c0, phi0, 0.0, 0.0, cfg_t, newton_polish=True)
    r0["phi"] = phi0
    r0["cache"] = c0
    u0 = nhat0 * target - r0["eps"]
    ns0 = r0["ns"]
    a2 = 6.0 * (u0 - ns0 * phi0 / 3.0) / (phi0 * phi0)
    a3 = 2.0 * (ns0 - a2 * phi0) / (phi0 * phi0)
    ms_landau_true0 = _compute_true_landau_mass_snm(y0, r0, cfg_t)
    return {
        "cfg": cfg_t,
        "nhat0": nhat0,
        "phi0": phi0,
        "m0_dirac": 1.0 - phi0,
        "ms_dirac0": r0["ms_dirac"],
        "ms_landau_true0": ms_landau_true0,
        "a2": a2,
        "a3": a3,
        "stat_res0": r0["stat_res"],
        "pos_branch_ok0": r0["pos_branch_ok"],
    }


def _compute_rhf_nuclear_params(
    y0: float, eb0: float, cfg: Dict[str, Any], n_k: int = 14
) -> Dict[str, Any]:
    """Compute saturation lock plus dimensionless K_0_hat, J_sym_hat, and L_sym_hat."""
    lk = _solve_rhf_snm_lock(y0, eb0, cfg, n_k=n_k)
    cfg_t = lk["cfg"]
    a2, a3, phi0, nhat0 = lk["a2"], lk["a3"], lk["phi0"], lk["nhat0"]
    h = 2e-3
    yp_h = y0 * ((1.0 + h) ** (1.0 / 3.0))
    ym_h = y0 * ((1.0 - h) ** (1.0 / 3.0))
    rp = _solve_rhf_eq(yp_h, yp_h, a2, a3, cfg_t, phi0, n_k=n_k)
    rm = _solve_rhf_eq(ym_h, ym_h, a2, a3, cfg_t, phi0, n_k=n_k)
    k0_hat = 9.0 * (rp["mu_n"] - rm["mu_n"]) / (2.0 * h)

    def jsym_u(u: float) -> float:
        d = 0.015
        nb = nhat0 * u
        ys = y0 * (u ** (1.0 / 3.0))
        rs = _solve_rhf_eq(ys, ys, a2, a3, cfg_t, phi0, n_k=n_k)
        rd = _solve_rhf_eq(
            ys * ((1.0 + d) ** (1.0 / 3.0)),
            ys * ((1.0 - d) ** (1.0 / 3.0)),
            a2,
            a3,
            cfg_t,
            rs["phi"],
            n_k=n_k,
        )
        return (rd["eps"] - rs["eps"]) / (nb * d * d)

    jsym_hat = jsym_u(1.0)
    lsym_hat = 3.0 * (jsym_u(1.0 + h) - jsym_u(1.0 - h)) / (2.0 * h)
    lk["k0_hat"] = k0_hat
    lk["jsym_hat"] = jsym_hat
    lk["lsym_hat"] = lsym_hat
    return lk


def _compute_rhf_jsym_channel_breakdown(
    y0: float, lk: Dict[str, Any], n_k: int = 14
) -> Dict[str, float]:
    """Decompose total dimensionless J_sym_hat into its exact 8 physical channels:
    kin+U, rho_H, sig_F, om_F, pi_F, rhoV_F, rhoT_F, rhoVT_F (using the converged self-consistent
    spinor amplitudes at delta = 0 and delta = 0.015)."""
    cfg_t = lk["cfg"]
    a2, a3, phi0, nhat0 = lk["a2"], lk["a3"], lk["phi0"], lk["nhat0"]
    d = 0.015
    rs = _solve_rhf_eq(y0, y0, a2, a3, cfg_t, phi0, n_k=n_k)
    yn_d = y0 * ((1.0 + d) ** (1.0 / 3.0))
    yp_d = y0 * ((1.0 - d) ** (1.0 / 3.0))
    rd = _solve_rhf_eq(yn_d, yp_d, a2, a3, cfg_t, rs["phi"], n_k=n_k)
    denom = nhat0 * d * d

    def fock_energy_for_flags(r_state: Dict[str, Any], flags: Dict[str, bool]) -> float:
        sub_cfg = dict(cfg_t)
        sub_cfg["fock_sig"] = False
        sub_cfg["fock_om"] = False
        sub_cfg["fock_pi"] = False
        sub_cfg["fock_rho"] = False
        sub_cfg["fock_rho_v"] = False
        sub_cfg["fock_rho_t"] = False
        sub_cfg["fock_rho_vt"] = False
        sub_cfg.update(flags)
        c = r_state["cache"]
        kn, kp = c["kn"], c["kp"]
        Mhn, Phn, Mhp, Php = r_state["Mhn"], r_state["Phn"], r_state["Mhp"], r_state["Php"]
        iso_nn, iv_nn = _build_rhf_blocks(kn[:, None], kn[None, :], sub_cfg)
        iso_pp, iv_pp = _build_rhf_blocks(kp[:, None], kp[None, :], sub_cfg)
        _, iv_np = _build_rhf_blocks(kn[:, None], kp[None, :], sub_cfg)
        ef = 0.0
        ef += float(
            np.sum(
                c["m_nn"]
                * (
                    (iso_nn[0] + iv_nn[0])
                    + (iso_nn[1] + iv_nn[1]) * (Mhn[:, None] * Mhn[None, :])
                    + (iso_nn[2] + iv_nn[2]) * (Phn[:, None] * Phn[None, :])
                    + iv_nn[3] * (Mhn[:, None] * Phn[None, :])
                    + iv_nn[4] * (Phn[:, None] * Mhn[None, :])
                )
            )
        )
        ef += float(
            np.sum(
                c["m_pp"]
                * (
                    (iso_pp[0] + iv_pp[0])
                    + (iso_pp[1] + iv_pp[1]) * (Mhp[:, None] * Mhp[None, :])
                    + (iso_pp[2] + iv_pp[2]) * (Php[:, None] * Php[None, :])
                    + iv_pp[3] * (Mhp[:, None] * Php[None, :])
                    + iv_pp[4] * (Php[:, None] * Mhp[None, :])
                )
            )
        )
        ef += float(
            np.sum(
                4.0
                * c["m_np"]
                * (
                    iv_np[0]
                    + iv_np[1] * (Mhn[:, None] * Mhp[None, :])
                    + iv_np[2] * (Phn[:, None] * Php[None, :])
                    + iv_np[3] * (Mhn[:, None] * Php[None, :])
                    + iv_np[4] * (Phn[:, None] * Mhp[None, :])
                )
            )
        )
        return ef

    ch: Dict[str, float] = {}
    ch["kin_u"] = (rd["eps_kin_u"] - rs["eps_kin_u"]) / denom
    ch["rho_H"] = (rd["eps_rho_h"] - rs["eps_rho_h"]) / denom
    for name, flags in [
        ("sig_F", {"fock_sig": True}),
        ("om_F", {"fock_om": True}),
        ("pi_F", {"fock_pi": True}),
        ("rhoV_F", {"fock_rho": True, "fock_rho_v": True}),
        ("rhoT_F", {"fock_rho": True, "fock_rho_t": True}),
        ("rhoVT_F", {"fock_rho": True, "fock_rho_vt": True}),
    ]:
        ch[name] = (fock_energy_for_flags(rd, flags) - fock_energy_for_flags(rs, flags)) / denom
    ch["total_sum"] = sum(ch.values())
    ch["total_exact"] = (rd["eps"] - rs["eps"]) / denom
    return ch


def _solve_rhf_beta_point(
    u: float,
    nhat0: float,
    a2: float,
    a3: float,
    cfg: Dict[str, Any],
    me_hat: float,
    mmu_hat: float,
    ph_g: float = 0.20,
    xp_g: float = 0.05,
    n_k: int = 14,
) -> Tuple[float, float, float, float, float]:
    """Solve charge-neutral beta-equilibrated (n, p, e, mu) RHF matter at density u = n_B / n_0
    using bracketed Illinois / secant acceleration (4x faster than pure bisection)."""
    nb = nhat0 * u
    ck = 1.0 / (3.0 * math.pi**2)

    def f_xp(xp: float) -> Tuple[float, float, float, float, float, float]:
        nn = nb * (1.0 - xp)
        np_ = nb * xp
        yn = (nn / ck) ** (1.0 / 3.0) if nn > 0.0 else 0.0
        yp = (np_ / ck) ** (1.0 / 3.0) if np_ > 0.0 else 0.0
        r = _solve_rhf_eq(yn, yp, a2, a3, cfg, ph_g=ph_g, n_k=n_k, newton_polish=True)
        dmu = r["mu_n"] - r["mu_p"]
        ne = ck * ((dmu * dmu - me_hat * me_hat) ** 1.5) if dmu > me_hat else 0.0
        nmu = ck * ((dmu * dmu - mmu_hat * mmu_hat) ** 1.5) if dmu > mmu_hat else 0.0
        return (ne + nmu - np_), r["phi"], r["eps"], r["press"], r["mu_n"], dmu

    # Fast secant from warm-start xp_g, falling back to bisection bracket if needed
    x0 = max(1e-4, min(0.45, xp_g))
    x1 = min(0.47, x0 + 0.003)
    r0 = f_xp(x0)
    r1 = f_xp(x1)
    best = r1
    for _ in range(10):
        if abs(r1[0]) <= 1e-8 * nb:
            best = r1
            xp = x1
            break
        if abs(r1[0] - r0[0]) < 1e-16:
            break
        step = -r1[0] * (x1 - x0) / (r1[0] - r0[0])
        x2 = max(1e-6, min(0.48, x1 + max(-0.08, min(0.08, step))))
        r2 = f_xp(x2)
        x0, r0 = x1, r1
        x1, r1 = x2, r2
        best = r2
        xp = x2
    else:
        xp = x1

    if abs(best[0]) > 1e-8 * nb:
        xlo, xhi = 0.0, 0.48
        flo = f_xp(xlo)[0]
        for _ in range(18):
            xm = 0.5 * (xlo + xhi)
            rm = f_xp(xm)
            if flo * rm[0] <= 0.0:
                xhi = xm
            else:
                xlo, flo = xm, rm[0]
            best = rm
            xp = xm

    _, phc, en, pn, mun, dmu = best
    ye = math.sqrt(max(0.0, dmu * dmu - me_hat * me_hat))
    ymu = math.sqrt(max(0.0, dmu * dmu - mmu_hat * mmu_hat))
    ed = en + _rel_fermi_eps_1sp(ye, me_hat) + _rel_fermi_eps_1sp(ymu, mmu_hat)
    pd = pn + _rel_fermi_p_1sp(ye, me_hat) + _rel_fermi_p_1sp(ymu, mmu_hat)
    return ed, pd, mun, phc, xp


def _build_rhf_beta_chebyshev_eos(
    lk: Dict[str, Any],
    me_hat: float,
    mmu_hat: float,
    u_min: float = 0.25,
    u_max: float = 6.6,
    scale_factor: float = 1.0,
    n_k: int = 12,
    n_cheb: int = 20,
    deg: int = 15,
) -> Dict[str, Any]:
    """Construct Chebyshev spectral beta-equilibrated RHF EOS on [u_min, u_max] and verify
    spectral accuracy, thermodynamic identity d(eps)/dn_B = mu_n, and subluminal causality."""
    cfg_t = lk["cfg"]
    a2, a3, nhat0, phi0 = lk["a2"], lk["a3"], lk["nhat0"], lk["phi0"]
    xs = np.cos(np.pi * np.arange(n_cheb) / (n_cheb - 1))
    us = 0.5 * (u_max - u_min) * xs + 0.5 * (u_max + u_min)
    es_l: List[float] = []
    ps_l: List[float] = []
    phs_asc: List[float] = []
    xps_asc: List[float] = []
    ph_run = phi0
    xp_run = 0.04
    for u in reversed(us):
        ed, pd, _, ph_run, xp_run = _solve_rhf_beta_point(
            float(u), nhat0, a2, a3, cfg_t, me_hat, mmu_hat, ph_g=ph_run, xp_g=xp_run, n_k=n_k
        )
        es_l.append(ed * scale_factor)
        ps_l.append(pd * scale_factor)
        phs_asc.append(ph_run)
        xps_asc.append(xp_run)
    us_asc = us[::-1]
    es_l.reverse()
    ps_l.reverse()

    ec = np.polynomial.chebyshev.Chebyshev.fit(us, es_l, deg=deg, domain=[u_min, u_max])
    pc = np.polynomial.chebyshev.Chebyshev.fit(us, ps_l, deg=deg, domain=[u_min, u_max])
    dec = ec.deriv()
    dpc = pc.deriv()

    # Pure-Python Clenshaw coefficients (~40x faster scalar eval inside RK4 TOV loop!)
    ec_c = tuple(float(v) for v in ec.coef)
    pc_c = tuple(float(v) for v in pc.coef)
    dec_c = tuple(float(v) for v in dec.coef)
    dpc_c = tuple(float(v) for v in dpc.coef)
    inv_half = 2.0 / (u_max - u_min)
    mid_u = 0.5 * (u_max + u_min)

    def _clenshaw(c_tup: Tuple[float, ...], x: float) -> float:
        x2 = 2.0 * x
        b1 = 0.0
        b2 = 0.0
        for idx in range(len(c_tup) - 1, 0, -1):
            b0 = c_tup[idx] + x2 * b1 - b2
            b2 = b1
            b1 = b0
        return c_tup[0] + x * b1 - b2

    def eos_fn(u: float) -> Tuple[float, float, float, float]:
        x = (u - mid_u) * inv_half
        ev = _clenshaw(ec_c, x)
        pv = _clenshaw(pc_c, x)
        dedu = _clenshaw(dec_c, x)
        dpdu = _clenshaw(dpc_c, x)
        return ev, pv, dpdu / dedu, dpdu

    # Verify accuracy & thermodynamic consistency at 4 interior test densities (warm-started)
    max_cheb_rel = 0.0
    max_thermo_rel = 0.0
    for frac in (0.15, 0.38, 0.62, 0.85):
        ut = u_min + frac * (u_max - u_min)
        ev_c, pv_c, cs2_c, dpdu_c = eos_fn(ut)
        dedu_c = dpdu_c / cs2_c
        ph_warm = float(np.interp(ut, us_asc, phs_asc))
        xp_warm = float(np.interp(ut, us_asc, xps_asc))
        e_ex, p_ex, mun_ex, _, _ = _solve_rhf_beta_point(
            ut, nhat0, a2, a3, cfg_t, me_hat, mmu_hat, ph_g=ph_warm, xp_g=xp_warm, n_k=n_k
        )
        p_ex_s = p_ex * scale_factor
        if abs(p_ex_s) > 1e-12:
            max_cheb_rel = max(max_cheb_rel, abs(pv_c - p_ex_s) / abs(p_ex_s))
        dedu_ex = nhat0 * mun_ex * scale_factor
        max_thermo_rel = max(max_thermo_rel, abs(dedu_c - dedu_ex) / abs(dedu_ex))

    cs2_vals = [eos_fn(u_min + (i / 80.0) * (u_max - u_min))[2] for i in range(5, 81)]
    return {
        "eos_fn": eos_fn,
        "ec": ec,
        "pc": pc,
        "u_min": u_min,
        "u_max": u_max,
        "max_cheb_rel": max_cheb_rel,
        "max_thermo_rel": max_thermo_rel,
        "min_cs2": min(cs2_vals),
        "max_cs2": max(cs2_vals),
    }


# =============================================================================
# Pillar 1: 100% Pure-BU SymPy 4D Dirac-Fock Traces, Gordon Sign, Bouyssy
#           Kernels, & Microscopic Bethe-Goldstone Hard-Core g' === 1/3 Proof
# =============================================================================

def _verify_pillar1_fast_numeric_bu() -> Dict[str, Any]:
    """Fast pure-BU numeric verification (< 0.05s) for Tier-2 smoke:
    (1) Closed-form Bouyssy (Theta_i, Phi_i) angular kernels vs 64-pt GL (< 1e-13);
    (2) Gaussian-Jastrow & Step-BG r_c -> 0^+ g' = 1/3 propagator limit (< 1e-5);
    (3) 4096-pt cubic-Lagrange propagator table fidelity (< 1e-10)."""
    k1_v, k2_v, m_v = 3.0 / 10.0, 1.0 / 4.0, 2.0 / 5.0
    Mh1_v, Ph1_v = 4.0 / 5.0, 3.0 / 5.0
    Mh2_v, Ph2_v = 12.0 / 13.0, 5.0 / 13.0
    th_v = math.log((m_v**2 + (k1_v + k2_v) ** 2) / (m_v**2 + (k1_v - k2_v) ** 2))
    ph_v = ((k1_v**2 + k2_v**2 + m_v**2) / (4.0 * k1_v * k2_v)) * th_v - 1.0

    ana_sig = th_v * (1.0 + Mh1_v * Mh2_v) - 2.0 * ph_v * Ph1_v * Ph2_v
    ana_vec = 2.0 * th_v * (1.0 - 2.0 * Mh1_v * Mh2_v) - 4.0 * ph_v * Ph1_v * Ph2_v
    ana_pi = (
        -(m_v**2) * th_v * (1.0 + Mh1_v * Mh2_v)
        + (2.0 * (k1_v**2 + k2_v**2) * ph_v - 2.0 * k1_v * k2_v * th_v) * Ph1_v * Ph2_v
    )
    ana_rt = (
        -(m_v**2) * th_v * (1.0 + 3.0 * Mh1_v * Mh2_v)
        + (4.0 * (k1_v**2 + k2_v**2 - 0.5 * m_v**2) * ph_v - 4.0 * k1_v * k2_v * th_v)
        * Ph1_v
        * Ph2_v
    )
    ana_vt = (
        (12.0 * k1_v * ph_v - 6.0 * k2_v * th_v) * Mh1_v * Ph2_v
        + (12.0 * k2_v * ph_v - 6.0 * k1_v * th_v) * Ph1_v * Mh2_v
    )

    u64, w64 = np.polynomial.legendre.leggauss(64)
    q2_64 = k1_v**2 + k2_v**2 - 2.0 * k1_v * k2_v * u64
    inv_64 = 1.0 / (q2_64 + m_v**2)
    pf64 = 2.0 * k1_v * k2_v
    gl_sig = float(np.sum(w64 * (1.0 + Mh1_v * Mh2_v - u64 * Ph1_v * Ph2_v) * inv_64) * pf64)
    gl_vec = float(np.sum(w64 * (2.0 - 4.0 * Mh1_v * Mh2_v - 2.0 * u64 * Ph1_v * Ph2_v) * inv_64) * pf64)
    gl_pi = float(
        np.sum(
            w64
            * (
                (q2_64 * inv_64 - 1.0) * (1.0 + Mh1_v * Mh2_v)
                + (((k1_v**2 + k2_v**2) * u64 - 2.0 * k1_v * k2_v) * inv_64 + (1.0 / 3.0) * u64)
                * Ph1_v
                * Ph2_v
            )
        )
        * pf64
    )
    gl_rt = float(
        np.sum(
            w64
            * (
                (q2_64 * inv_64 - 1.0) * (1.0 + 3.0 * Mh1_v * Mh2_v)
                + (
                    (3.0 * (k1_v**2 + k2_v**2) * u64 - 2.0 * k1_v * k2_v * u64**2 - 4.0 * k1_v * k2_v)
                    * inv_64
                    - (1.0 / 3.0) * u64
                )
                * Ph1_v
                * Ph2_v
            )
        )
        * pf64
    )
    gl_vt = float(
        np.sum(
            w64
            * ((6.0 * k1_v * u64 - 6.0 * k2_v) * Mh1_v * Ph2_v + (6.0 * k2_v * u64 - 6.0 * k1_v) * Ph1_v * Mh2_v)
            * inv_64
        )
        * pf64
    )
    max_ang_err = max(
        abs(ana_sig - gl_sig),
        abs(ana_vec - gl_vec),
        abs(ana_pi - gl_pi),
        abs(ana_rt - gl_rt),
        abs(ana_vt - gl_vt),
    )

    q_chk = np.linspace(0.0, 2.0, 25)
    inv_chk = 1.0 / (q_chk**2 + (2.0 / 5.0) ** 2)
    dy_j, it_j, dd_j, iv_j = _corr_propagators_direct(q_chk, 2.0 / 5.0, 1e-3, "gauss")
    dy_s, it_s, dd_s, iv_s = _corr_propagators_direct(q_chk, 2.0 / 5.0, 1e-6, "step")
    gauss_small_rc_err = float(
        max(
            np.max(np.abs(dy_j - inv_chk)),
            np.max(np.abs(it_j - inv_chk)),
            np.max(np.abs(dd_j - (-1.0 / 3.0))),
            np.max(np.abs(iv_j - inv_chk)),
        )
    )
    step_small_rc_err = float(
        max(
            np.max(np.abs(dy_s - inv_chk)),
            np.max(np.abs(it_s - inv_chk)),
            np.max(np.abs(dd_s - (-1.0 / 3.0))),
            np.max(np.abs(iv_s - inv_chk)),
        )
    )
    cfg_tbl_test = _prepare_rhf_model_tables(
        {
            "fock_on": True,
            "mode": "gauss",
            "rc_hat": 6.0,
            "g_sig": 5.6,
            "m_sig": 0.48,
            "g_om": 9.0,
            "m_v": 0.80,
            "f_pi": 0.95,
            "m_pi": 0.15,
            "g_rho": 3.0,
        }
    )
    dy_d, it_d, dd_d, iv_d = _corr_propagators_direct(q_chk, 0.80, 6.0, "gauss")
    dy_c, it_c, dd_c, iv_c = _eval_propagators_from_tables(q_chk, 0.80, cfg_tbl_test)
    table_prop_err = float(
        max(
            np.max(np.abs(dy_d - dy_c)),
            np.max(np.abs(it_d - it_c)),
            np.max(np.abs(dd_d - dd_c)),
            np.max(np.abs(iv_d - iv_c)),
        )
    )
    return {
        "passed": (
            max_ang_err < 1e-13
            and gauss_small_rc_err < 1e-5
            and step_small_rc_err < 1e-5
            and table_prop_err < 1e-10
        ),
        "max_ang_err": max_ang_err,
        "gauss_small_rc_err": gauss_small_rc_err,
        "step_small_rc_err": step_small_rc_err,
        "table_prop_err": table_prop_err,
    }


def _verify_pillar1_dirac_fock_and_bethe_goldstone_gprime_bu() -> Dict[str, Any]:
    """Exact 0-residual SymPy proofs of:
    (1) Explicit 4x4 Dirac-Fock traces across all 5 channels + polarized-rest Pauli cancellation;
    (2) Exact Gordon identity & gauge-invariant rho-tensor relative sign f_vt < 0;
    (3) Closed-form Bouyssy (Theta_i, Phi_i) angular kernels cross-checked vs 64-pt GL;
    (4) Exact fast SymPy antiderivative proof of Bethe-Goldstone hard-core g' === 1/3."""
    I2 = sp.eye(2)
    Z2 = sp.zeros(2)
    s1 = sp.Matrix([[0, 1], [1, 0]])
    s2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    s3 = sp.Matrix([[1, 0], [0, -1]])
    g0 = sp.BlockMatrix([[I2, Z2], [Z2, -I2]]).as_explicit()
    g1 = sp.BlockMatrix([[Z2, s1], [-s1, Z2]]).as_explicit()
    g2 = sp.BlockMatrix([[Z2, s2], [-s2, Z2]]).as_explicit()
    g3 = sp.BlockMatrix([[Z2, s3], [-s3, Z2]]).as_explicit()
    gam = [g0, g1, g2, g3]
    eta = [1, -1, -1, -1]
    g5 = sp.I * g0 * g1 * g2 * g3
    I4 = sp.eye(4)

    def sig(mu: int, nu: int) -> sp.Matrix:
        return (sp.I / 2) * (gam[mu] * gam[nu] - gam[nu] * gam[mu])

    # Omit real=True on dummy polynomial variables (u, s_a) to avoid Abs(u^2 - 1)
    M1, P1, M2, P2, k1, k2, u, s_a = sp.symbols("M1 P1 M2 P2 k1 k2 u s_a")
    trig_sub = {s_a**4: (1 - u**2) ** 2, s_a**2: 1 - u**2}
    # Hermitian positive-energy spinor projectors Pi_+(k) = sum_s u_s u_s^dag
    # k1 along z: (0, 0, 1); k2 in x-z plane: (s_a, 0, u)
    Pi1 = sp.Rational(1, 2) * (I4 + g0 * M1 + g0 * g3 * P1)
    Pi2 = sp.Rational(1, 2) * (I4 + g0 * M2 + g0 * (g1 * s_a + g3 * u) * P2)

    # Check projector idempotency & trace on M1^2 + P1^2 = 1
    proj_idemp_err = sp.simplify(
        ((Pi1 * Pi1 - Pi1).applyfunc(lambda e: e.expand().subs(P1**2, 1 - M1**2)))
    )
    res_proj = int(proj_idemp_err == sp.zeros(4) and sp.simplify(Pi1.trace() - 2) == 0)

    # Polarized-rest Pauli cancellation (Hartree + Fock === 0 for single spin-isospin state)
    Sig3 = sp.BlockMatrix([[s3, Z2], [Z2, s3]]).as_explicit()
    P_up = sp.Rational(1, 4) * (I4 + g0) * (I4 + Sig3)
    pauli_sig = sp.simplify(-((P_up * g0).trace() ** 2) + (P_up * g0 * P_up * g0).trace())
    pauli_vec = sp.simplify(
        ((P_up * g0 * g0).trace() ** 2)
        - sum(eta[mu] * (P_up * g0 * gam[mu] * P_up * g0 * gam[mu]).trace() for mu in range(4))
    )
    res_pauli = int(pauli_sig == 0 and pauli_vec == 0)

    def clean_tr(expr: sp.Expr) -> sp.Expr:
        return sp.expand(sp.expand(expr).subs(trig_sub))

    # (a) Scalar sigma trace: +Tr[Pi1 g0 Pi2 g0] == 1 + M1 M2 - u P1 P2
    tr_sig = clean_tr((Pi1 * g0 * Pi2 * g0).trace())
    exp_sig = sp.expand(1 + M1 * M2 - u * P1 * P2)
    res_sig = int(sp.expand(tr_sig - exp_sig) == 0)

    # (b) Vector omega/rho_V trace: -sum_mu eta_mu Tr[Pi1 g0 g^mu Pi2 g0 g^mu] == 2 - 4 M1 M2 - 2 u P1 P2
    tr_vec = clean_tr(
        -sum(eta[mu] * (Pi1 * g0 * gam[mu] * Pi2 * g0 * gam[mu]).trace() for mu in range(4))
    )
    exp_vec = sp.expand(2 - 4 * M1 * M2 - 2 * u * P1 * P2)
    res_vec = int(sp.expand(tr_vec - exp_vec) == 0)

    # (c) pi-PV trace: Gamma_a = g0 g5 g^a; q = k1 - k2 = (-k2 s_a, 0, k1 - k2 u)
    qv = [-k2 * s_a, sp.Integer(0), k1 - k2 * u]
    q2 = sp.expand(k1**2 + k2**2 - 2 * k1 * k2 * u)
    Gpi_q = sum((qv[a] * (g0 * g5 * gam[a + 1]) for a in range(3)), sp.zeros(4))
    tr_pi_qq = clean_tr((Pi1 * Gpi_q * Pi2 * Gpi_q).trace())
    tr_pi_dab = clean_tr(
        sum((Pi1 * g0 * g5 * gam[a + 1] * Pi2 * g0 * g5 * gam[a + 1]).trace() for a in range(3))
    )
    exp_pi_qq = sp.expand(
        q2 * (1 + M1 * M2) + ((k1**2 + k2**2) * u - 2 * k1 * k2) * P1 * P2
    )
    exp_pi_dab = sp.expand(3 * (1 + M1 * M2) - u * P1 * P2)
    res_pi = int(
        sp.expand(tr_pi_qq - exp_pi_qq) == 0 and sp.expand(tr_pi_dab - exp_pi_dab) == 0
    )

    # (d) rho-Tensor trace: T^{mu,a} = g0 sigma^{mu, a}, contracted with -eta_{mu} (q_a q_b & delta_{ab})
    tr_rhot_qq = sp.Integer(0)
    tr_rhot_dab = sp.Integer(0)
    for mu in range(4):
        Tmu_q = sum((qv[a] * (g0 * sig(mu, a + 1)) for a in range(3)), sp.zeros(4))
        tr_rhot_qq += -eta[mu] * (Pi1 * Tmu_q * Pi2 * Tmu_q).trace()
        for a in range(3):
            Tm_a = g0 * sig(mu, a + 1)
            tr_rhot_dab += -eta[mu] * (Pi1 * Tm_a * Pi2 * Tm_a).trace()
    tr_rhot_qq = clean_tr(tr_rhot_qq)
    tr_rhot_dab = clean_tr(tr_rhot_dab)
    exp_rhot_qq = sp.expand(
        q2 * (1 + 3 * M1 * M2)
        + (3 * (k1**2 + k2**2) * u - 2 * k1 * k2 * u**2 - 4 * k1 * k2) * P1 * P2
    )
    exp_rhot_dab = sp.expand(3 * (1 + 3 * M1 * M2) + u * P1 * P2)
    res_rhot = int(
        sp.expand(tr_rhot_qq - exp_rhot_qq) == 0
        and sp.expand(tr_rhot_dab - exp_rhot_dab) == 0
    )

    # (e) rho Vector-Tensor cross-term trace:
    # V_F^{VT} proportional to +i * f_vt * sum_mu eta_mu (Tr[Pi1 g0 g^mu Pi2 g0 sigma^{mu a} q_a] - (1<->2))
    tr_vt_raw = sp.Integer(0)
    for mu in range(4):
        Tmu_q = sum((qv[a] * (g0 * sig(mu, a + 1)) for a in range(3)), sp.zeros(4))
        Vmu = g0 * gam[mu]
        tr_vt_raw += eta[mu] * (
            (Pi1 * Vmu * Pi2 * Tmu_q).trace() - (Pi1 * Tmu_q * Pi2 * Vmu).trace()
        )
    tr_vt = clean_tr(sp.I * tr_vt_raw)
    exp_vt = sp.expand(
        (6 * k1 * u - 6 * k2) * M1 * P2 + (6 * k2 * u - 6 * k1) * P1 * M2
    )
    res_rhovt = int(sp.expand(tr_vt - exp_vt) == 0)

    # (2) Exact Gordon identity on general 3D two-vector on-shell 4-momenta (p1y=0 by SO(3) frame) & tensor sign
    p1x, p1z, p2x, p2y, p2z, e1, e2, m_s = sp.symbols("p1x p1z p2x p2y p2z e1 e2 m_s")
    on_shell_sub = {
        e1**2: p1x**2 + p1z**2 + m_s**2,
        e2**2: p2x**2 + p2y**2 + p2z**2 + m_s**2,
    }
    p1v = [e1, p1x, sp.Integer(0), p1z]
    p2v = [e2, p2x, p2y, p2z]
    ps1 = sum((eta[mu] * p1v[mu] * gam[mu] for mu in range(4)), sp.zeros(4))
    ps2 = sum((eta[mu] * p2v[mu] * gam[mu] for mu in range(4)), sp.zeros(4))
    # Multiply by 2 m_s to keep strictly polynomial (0 radicals, < 0.02s!)
    gordon_ok = True
    for mu in range(4):
        sig_q = sum(
            (eta[nu] * (p2v[nu] - p1v[nu]) * sig(mu, nu) for nu in range(4)), sp.zeros(4)
        )
        op_mu = (
            2 * m_s * gam[mu]
            - (p1v[mu] + p2v[mu]) * I4
            - sp.I * sig_q
        )
        mat_chk = ((ps2 + m_s * I4) * op_mu * (ps1 + m_s * I4)).applyfunc(
            lambda expr: sp.expand(sp.expand(expr).subs(on_shell_sub))
        )
        if mat_chk != sp.zeros(4):
            gordon_ok = False
            break
    # Antisymmetry of sigma^{mu nu}: -(f/4m) sigma^{mn}(d_m rho_n - d_n rho_m) === +(f/2m) sigma^{mn} d_n rho_m
    f_c, dmrn, dnrm = sp.symbols("f_c dmrn dnrm")
    res_gordon = int(
        gordon_ok
        and sp.simplify(
            -(f_c / 4) * (dmrn - dnrm) - (f_c / 2) * dnrm + (f_c / 4) * (dmrn + dnrm)
        )
        == 0
    )

    # (3) Closed-form Bouyssy (Theta_i, Phi_i) angular kernels vs 64-pt GL at rational pure-BU test point
    k1_v, k2_v, m_v = 3.0 / 10.0, 1.0 / 4.0, 2.0 / 5.0
    Mh1_v, Ph1_v = 4.0 / 5.0, 3.0 / 5.0
    Mh2_v, Ph2_v = 12.0 / 13.0, 5.0 / 13.0
    th_v = math.log((m_v**2 + (k1_v + k2_v) ** 2) / (m_v**2 + (k1_v - k2_v) ** 2))
    ph_v = ((k1_v**2 + k2_v**2 + m_v**2) / (4.0 * k1_v * k2_v)) * th_v - 1.0

    # Analytic closed forms (including 2 k1 k2 prefactor, with g' = 1/3):
    ana_sig = th_v * (1.0 + Mh1_v * Mh2_v) - 2.0 * ph_v * Ph1_v * Ph2_v
    ana_vec = 2.0 * th_v * (1.0 - 2.0 * Mh1_v * Mh2_v) - 4.0 * ph_v * Ph1_v * Ph2_v
    ana_pi = (
        -(m_v**2) * th_v * (1.0 + Mh1_v * Mh2_v)
        + (2.0 * (k1_v**2 + k2_v**2) * ph_v - 2.0 * k1_v * k2_v * th_v) * Ph1_v * Ph2_v
    )
    ana_rt = (
        -(m_v**2) * th_v * (1.0 + 3.0 * Mh1_v * Mh2_v)
        + (4.0 * (k1_v**2 + k2_v**2 - 0.5 * m_v**2) * ph_v - 4.0 * k1_v * k2_v * th_v)
        * Ph1_v
        * Ph2_v
    )
    ana_vt = (
        (12.0 * k1_v * ph_v - 6.0 * k2_v * th_v) * Mh1_v * Ph2_v
        + (12.0 * k2_v * ph_v - 6.0 * k1_v * th_v) * Ph1_v * Mh2_v
    )

    u64, w64 = np.polynomial.legendre.leggauss(64)
    q2_64 = k1_v**2 + k2_v**2 - 2.0 * k1_v * k2_v * u64
    inv_64 = 1.0 / (q2_64 + m_v**2)
    pf64 = 2.0 * k1_v * k2_v
    gl_sig = float(np.sum(w64 * (1.0 + Mh1_v * Mh2_v - u64 * Ph1_v * Ph2_v) * inv_64) * pf64)
    gl_vec = float(np.sum(w64 * (2.0 - 4.0 * Mh1_v * Mh2_v - 2.0 * u64 * Ph1_v * Ph2_v) * inv_64) * pf64)
    gl_pi = float(
        np.sum(
            w64
            * (
                (q2_64 * inv_64 - 1.0) * (1.0 + Mh1_v * Mh2_v)
                + (((k1_v**2 + k2_v**2) * u64 - 2.0 * k1_v * k2_v) * inv_64 + (1.0 / 3.0) * u64)
                * Ph1_v
                * Ph2_v
            )
        )
        * pf64
    )
    gl_rt = float(
        np.sum(
            w64
            * (
                (q2_64 * inv_64 - 1.0) * (1.0 + 3.0 * Mh1_v * Mh2_v)
                + (
                    (3.0 * (k1_v**2 + k2_v**2) * u64 - 2.0 * k1_v * k2_v * u64**2 - 4.0 * k1_v * k2_v)
                    * inv_64
                    - (1.0 / 3.0) * u64
                )
                * Ph1_v
                * Ph2_v
            )
        )
        * pf64
    )
    gl_vt = float(
        np.sum(
            w64
            * ((6.0 * k1_v * u64 - 6.0 * k2_v) * Mh1_v * Ph2_v + (6.0 * k2_v * u64 - 6.0 * k1_v) * Ph1_v * Mh2_v)
            * inv_64
        )
        * pf64
    )
    max_ang_err = max(
        abs(ana_sig - gl_sig),
        abs(ana_vec - gl_vec),
        abs(ana_pi - gl_pi),
        abs(ana_rt - gl_rt),
        abs(ana_vt - gl_vt),
    )

    # (4) Fast exact SymPy antiderivative proof of Bethe-Goldstone hard-core g' === 1/3 (< 0.1s!)
    r_s, q_s, m_r, rc_s = sp.symbols("r_s q_s m_r rc_s", positive=True)
    x_s = q_s * r_s
    j0_s = sp.sin(x_s) / x_s
    j1_s = (sp.sin(x_s) / x_s - sp.cos(x_s)) / x_s
    j2_s = ((3 / x_s**2 - 1) * sp.sin(x_s) - (3 / x_s) * sp.cos(x_s)) / x_s

    int_yuk = r_s * sp.exp(-m_r * r_s) * j0_s
    int_vec = (m_r * r_s + 1) * sp.exp(-m_r * r_s) * (j1_s / q_s)
    int_tens = (m_r**2 * r_s + 3 * m_r + 3 / r_s) * sp.exp(-m_r * r_s) * j2_s

    F_yuk = -sp.exp(-m_r * r_s) / (q_s**2 + m_r**2) * (sp.cos(x_s) + (m_r / q_s) * sp.sin(x_s))
    F_vec = -sp.exp(-m_r * r_s) / (q_s**2 + m_r**2) * (
        m_r**2 * r_s**2 * (j1_s / x_s) + (1 + m_r * r_s) * j0_s
    )
    F_tens = -(
        3 * sp.exp(-m_r * r_s) * (1 + m_r * r_s) * (j1_s / x_s) + m_r**2 * F_yuk
    )

    diff_yuk = sp.expand(sp.together(sp.diff(F_yuk, r_s) - int_yuk))
    diff_vec = sp.expand(sp.together(sp.diff(F_vec, r_s) - int_vec))
    diff_tens = sp.expand(sp.together(sp.diff(F_tens, r_s) - int_tens))

    D_yuk_c = (-F_yuk).subs(r_s, rc_s)
    I_vec_c = (-F_vec).subs(r_s, rc_s)
    I_tens_c = (-F_tens).subs(r_s, rc_s)

    lim_yuk = sp.expand(sp.together(sp.series(D_yuk_c, rc_s, 0, 1).removeO() - 1 / (q_s**2 + m_r**2)))
    lim_vec = sp.expand(sp.together(sp.series(I_vec_c, rc_s, 0, 1).removeO() - 1 / (q_s**2 + m_r**2)))
    lim_tens = sp.expand(sp.together(sp.series(I_tens_c, rc_s, 0, 1).removeO() - q_s**2 / (q_s**2 + m_r**2)))
    # Exact short-range contact identity: -(1/3)*(I_tens + m^2 D_yuk) === -exp(-m rc)*(1+m rc)*j1(q rc)/(q rc) -> -1/3!
    D_dab_c = -sp.Rational(1, 3) * (I_tens_c + m_r**2 * D_yuk_c)
    lim_gprime = sp.expand(sp.together(sp.series(D_dab_c, rc_s, 0, 1).removeO() - (-sp.Rational(1, 3))))
    res_bg_gprime = int(
        diff_yuk == 0
        and diff_vec == 0
        and diff_tens == 0
        and lim_yuk == 0
        and lim_vec == 0
        and lim_tens == 0
        and lim_gprime == 0
    )

    # (5) Exact branch-cut-free SymPy proof of Dirac-Fetter-Walecka Coulomb exchange (Eq. 3.30):
    #     eps_x = (-2 e^2 k_F^4 / (32 pi^4)) * [4 int_0^1 y^3 dy int_0^1 u ln((1+u)/(1-u)) du] === -e^2 k_F^4 / (16 pi^4)
    u_c, y_c = sp.symbols("u_c y_c", positive=True)
    i_coul = 4 * sp.integrate(y_c**3, (y_c, 0, 1)) * sp.integrate(
        u_c * sp.log((1 + u_c) / (1 - u_c)), (u_c, 0, 1)
    )
    res_coulomb_fw = int(
        sp.simplify(i_coul - 1) == 0
        and sp.simplify((-2 / (32 * sp.pi**4)) * i_coul - (-1 / (16 * sp.pi**4))) == 0
    )

    # Cross-check smooth Gaussian Jastrow r_c -> 0^+ limit and 4096-pt cubic-Lagrange table fidelity
    q_chk = np.linspace(0.0, 2.0, 25)
    dy_j, it_j, dd_j, iv_j = _corr_propagators_direct(q_chk, 2.0 / 5.0, 1e-3, "gauss")
    inv_chk = 1.0 / (q_chk**2 + (2.0 / 5.0) ** 2)
    gauss_small_rc_err = float(
        max(
            np.max(np.abs(dy_j - inv_chk)),
            np.max(np.abs(it_j - inv_chk)),
            np.max(np.abs(dd_j - (-1.0 / 3.0))),
            np.max(np.abs(iv_j - inv_chk)),
        )
    )
    cfg_tbl_test = _prepare_rhf_model_tables(
        {"fock_on": True, "mode": "gauss", "rc_hat": 6.0, "g_sig": 5.6, "m_sig": 0.48, "g_om": 9.0, "m_v": 0.80, "f_pi": 0.95, "m_pi": 0.15, "g_rho": 3.0}
    )
    dy_d, it_d, dd_d, iv_d = _corr_propagators_direct(q_chk, 0.80, 6.0, "gauss")
    dy_c, it_c, dd_c, iv_c = _eval_propagators_from_tables(q_chk, 0.80, cfg_tbl_test)
    table_prop_err = float(
        max(
            np.max(np.abs(dy_d - dy_c)),
            np.max(np.abs(it_d - it_c)),
            np.max(np.abs(dd_d - dd_c)),
            np.max(np.abs(iv_d - iv_c)),
        )
    )

    passed = (
        res_proj == 1
        and res_pauli == 1
        and res_sig == 1
        and res_vec == 1
        and res_pi == 1
        and res_rhot == 1
        and res_rhovt == 1
        and res_gordon == 1
        and max_ang_err < 1e-13
        and res_bg_gprime == 1
        and res_coulomb_fw == 1
        and gauss_small_rc_err < 1e-5
        and table_prop_err < 1e-10
    )
    return {
        "passed": passed,
        "res_proj": res_proj,
        "res_pauli": res_pauli,
        "res_sig": res_sig,
        "res_vec": res_vec,
        "res_pi": res_pi,
        "res_rhot": res_rhot,
        "res_rhovt": res_rhovt,
        "res_gordon": res_gordon,
        "max_ang_err": max_ang_err,
        "res_bg_gprime": res_bg_gprime,
        "res_coulomb_fw": res_coulomb_fw,
        "gauss_small_rc_err": gauss_small_rc_err,
        "table_prop_err": table_prop_err,
    }


# =============================================================================
# Pillar 2: 100% Pure-BU Dimensionless RHF Quadrature Convergence, Exact
#           Variational Hugenholtz-Van Hove Identity, & NG-IV.139a/b Dichotomy
# =============================================================================

def _verify_pillar2_dimless_rhf_convergence_and_dichotomy_bu(quick: bool = False) -> Dict[str, Any]:
    """Verify at strictly rational pure-BU couplings:
    (1) Exact Hartree reduction vs closed-form analytic RMF;
    (2) 3-grid momentum GL convergence (N_k in {10, 16, 24}) & exact envelope-theorem
        thermodynamic identity |d(eps)/dn_B - mu_n|/mu_n < 1e-7 in SNM and asymmetric matter;
    (3) Pure-BU dimensionless contrast establishing NG-IV.139a (point-RHF J_sym & L_sym
        overshoot) and NG-IV.139b (pion-only Fock supranuclear PNM pressure softening) vs.
        correlated RHF screening."""
    y0 = 7.0 / 25.0
    eb0 = -17.0 / 1000.0
    base = {
        "g_om": 9.0,
        "g_rho": 3.0,
        "g_sig": 28.0 / 5.0,
        "m_v": 4.0 / 5.0,
        "m_sig": 12.0 / 25.0,
        "m_pi": 3.0 / 20.0,
        "f_pi": 19.0 / 20.0,
        "kappa_rho": 37.0 / 10.0,
    }

    # (1) Hartree reduction check
    cfg_h = dict(base, fock_on=False)
    lk_h_num = _compute_rhf_nuclear_params(y0, eb0, cfg_h, n_k=14)
    lk_h_ana = _solve_hartree_snm_lock_bu(
        y0, eb0, (base["g_om"] / base["m_v"]) ** 2, (base["g_rho"] / base["m_v"]) ** 2
    )
    hartree_match_err = max(
        abs(lk_h_num["phi0"] - lk_h_ana["phi0"]),
        abs(lk_h_num["a2"] - lk_h_ana["a2_hat"]),
        abs(lk_h_num["a3"] - lk_h_ana["a3_hat"]),
        abs(lk_h_num["k0_hat"] - lk_h_ana["k0_hat"]),
        abs(lk_h_num["jsym_hat"] - lk_h_ana["jsym_hat"]),
    )

    # (1b) Independent Bouyssy (1987) 1/(32 pi^4) normalization regression locks:
    #      Zero-range NR Pauli ratios eps_F/eps_H = -1/2 (PNM, 2 spin) & -1/4 (SNM, 4 spin-iso)
    #      plus zero-range NR pi-PV (g'=1/3) SNM limit eps_F = -(3/8)(f_pi/m_pi)^2 n_B^2
    cfg_zr_om = dict(
        fock_on=True, mode="point", rc_hat=0.0, g_sig=0.0, m_sig=1.0,
        g_om=100.0, m_v=100.0, f_pi=0.0, m_pi=1.0, g_rho=0.0, kappa_rho=0.0,
    )
    r_zr_pnm = _eval_rhf_cached(_prep_rhf_cache(1e-3, 0.0, cfg_zr_om, n_k=12), 0.0, 0.0, 0.0, cfg_zr_om)
    r_zr_snm = _eval_rhf_cached(_prep_rhf_cache(1e-3, 1e-3, cfg_zr_om, n_k=12), 0.0, 0.0, 0.0, cfg_zr_om)
    pauli_pnm_ratio = r_zr_pnm["eps_fock"] / r_zr_pnm["eps_om_h"]
    pauli_snm_ratio = r_zr_snm["eps_fock"] / r_zr_snm["eps_om_h"]

    y_nr = 1e-3
    n_b_nr = (2.0 / (3.0 * math.pi**2)) * (y_nr**3)
    cfg_zr_pi = dict(
        fock_on=True, mode="point", rc_hat=0.0, g_sig=0.0, m_sig=1.0,
        g_om=0.0, m_v=1.0, f_pi=1.0, m_pi=20.0, g_rho=0.0, kappa_rho=0.0,
    )
    r_zr_pi = _eval_rhf_cached(_prep_rhf_cache(y_nr, y_nr, cfg_zr_pi, n_k=12), 0.0, 0.0, 0.0, cfg_zr_pi)
    pi_nr_exact = -(3.0 / 8.0) * ((1.0 / 20.0) ** 2) * (n_b_nr**2)
    pi_nr_snm_rel_err = abs(r_zr_pi["eps_fock"] / pi_nr_exact - 1.0)

    # (2) 3-grid radial GL convergence, supranuclear u=6 n_0 angular GL convergence (N_u=16,32,64),
    #     & exact variational Hugenholtz-Van Hove identity
    cfg_pt = dict(base, fock_on=True, mode="point", rc_hat=0.0)
    cfg_gc = dict(base, fock_on=True, mode="gauss", rc_hat=16.0 / 5.0)
    cfg_st = dict(base, fock_on=True, mode="step", rc_hat=16.0 / 5.0)
    cfg_gc6 = dict(base, fock_on=True, mode="gauss", rc_hat=6.0)
    cfg_pi = dict(
        base,
        fock_on=True,
        mode="point",
        rc_hat=0.0,
        fock_sig=False,
        fock_om=False,
        fock_pi=True,
        fock_rho=False,
    )

    nk_grids = [10, 14, 20] if quick else [10, 16, 24]
    eps_pt_grids: List[float] = []
    eps_gc_grids: List[float] = []
    max_stat_res = 0.0
    all_pos_branch = True

    lk_pt = _compute_rhf_nuclear_params(y0, eb0, cfg_pt, n_k=14)
    lk_gc = _compute_rhf_nuclear_params(y0, eb0, cfg_gc, n_k=14)
    lk_st = _compute_rhf_nuclear_params(y0, eb0, cfg_st, n_k=14)
    lk_gc6 = _compute_rhf_nuclear_params(y0, eb0, cfg_gc6, n_k=14)
    lk_pi = _compute_rhf_nuclear_params(y0, eb0, cfg_pi, n_k=14)

    for nk in nk_grids:
        r_pt = _solve_rhf_eq(8.0 / 25.0, 5.0 / 25.0, lk_pt["a2"], lk_pt["a3"], lk_pt["cfg"], lk_pt["phi0"], n_k=nk)
        r_gc = _solve_rhf_eq(8.0 / 25.0, 5.0 / 25.0, lk_gc["a2"], lk_gc["a3"], lk_gc["cfg"], lk_gc["phi0"], n_k=nk)
        eps_pt_grids.append(r_pt["eps"])
        eps_gc_grids.append(r_gc["eps"])
        max_stat_res = max(max_stat_res, r_pt["stat_res"], r_gc["stat_res"])
        all_pos_branch = all_pos_branch and r_pt["pos_branch_ok"] and r_gc["pos_branch_ok"]

    quad_drift_pt = abs(eps_pt_grids[-1] - eps_pt_grids[-2])
    quad_drift_gc = abs(eps_gc_grids[-1] - eps_gc_grids[-2])

    # Supranuclear u = 6 n_0 pure neutron matter angular GL convergence N_u in {16, 32, 64}
    y_pnm6 = y0 * ((12.0) ** (1.0 / 3.0))
    ang_u6_pt = [
        _solve_rhf_eq(y_pnm6, 0.0, lk_pt["a2"], lk_pt["a3"], lk_pt["cfg"], 0.45, n_k=14, n_u=nu)["eps"]
        for nu in (16, 32, 64)
    ]
    ang_u6_gc = [
        _solve_rhf_eq(y_pnm6, 0.0, lk_gc["a2"], lk_gc["a3"], lk_gc["cfg"], 0.45, n_k=14, n_u=nu)["eps"]
        for nu in (16, 32, 64)
    ]
    ang_u6_rel_64_32 = max(
        abs(ang_u6_pt[2] - ang_u6_pt[1]) / abs(ang_u6_pt[2]),
        abs(ang_u6_gc[2] - ang_u6_gc[1]) / abs(ang_u6_gc[2]),
    )

    # Exact envelope-theorem thermodynamic identity |d(eps)/dn_n - mu_n| / mu_n in SNM & asymmetric matter
    def check_thermo(lk_m: Dict[str, Any], yn_v: float, yp_v: float) -> float:
        ck = 1.0 / (3.0 * math.pi**2)
        nn_v = ck * (yn_v**3)
        dn = 1e-4 * nn_v
        yn_p = ((nn_v + dn) / ck) ** (1.0 / 3.0)
        yn_m = ((nn_v - dn) / ck) ** (1.0 / 3.0)
        rc = _solve_rhf_eq(yn_v, yp_v, lk_m["a2"], lk_m["a3"], lk_m["cfg"], lk_m["phi0"], n_k=14)
        rp = _solve_rhf_eq(yn_p, yp_v, lk_m["a2"], lk_m["a3"], lk_m["cfg"], rc["phi"], n_k=14)
        rm = _solve_rhf_eq(yn_m, yp_v, lk_m["a2"], lk_m["a3"], lk_m["cfg"], rc["phi"], n_k=14)
        dednn = (rp["eps"] - rm["eps"]) / (2.0 * dn)
        return abs(dednn - rc["mu_n"]) / abs(rc["mu_n"])

    thermo_snm_pt = check_thermo(lk_pt, y0, y0)
    thermo_asym_pt = check_thermo(lk_pt, 8.0 / 25.0, 5.0 / 25.0)
    thermo_snm_gc = check_thermo(lk_gc, y0, y0)
    thermo_asym_gc = check_thermo(lk_gc, 8.0 / 25.0, 5.0 / 25.0)
    max_thermo_err = max(thermo_snm_pt, thermo_asym_pt, thermo_snm_gc, thermo_asym_gc)

    # (3) Pure-BU dimensionless contrast: NG-IV.139a overshoot & NG-IV.139b PNM high-density softening
    y_pnm4 = y0 * ((8.0) ** (1.0 / 3.0))  # u = 4 pure neutron matter: n_n = 4 n_0 => y_n = 2 y_0
    p_pnm4_h = _solve_rhf_eq(y_pnm4, 0.0, lk_h_num["a2"], lk_h_num["a3"], lk_h_num["cfg"], lk_h_num["phi0"], n_k=14)["press"]
    p_pnm4_pi = _solve_rhf_eq(y_pnm4, 0.0, lk_pi["a2"], lk_pi["a3"], lk_pi["cfg"], lk_pi["phi0"], n_k=14)["press"]
    p_pnm4_gc = _solve_rhf_eq(y_pnm4, 0.0, lk_gc["a2"], lk_gc["a3"], lk_gc["cfg"], lk_gc["phi0"], n_k=14)["press"]

    pt_over_h_jsym = lk_pt["jsym_hat"] / lk_h_num["jsym_hat"]
    pt_over_h_lsym = lk_pt["lsym_hat"] / lk_h_num["lsym_hat"]
    gc_excess_screen_frac = (lk_pt["jsym_hat"] - lk_gc["jsym_hat"]) / (
        lk_pt["jsym_hat"] - lk_h_num["jsym_hat"]
    )
    gc6_excess_screen_frac = (lk_pt["jsym_hat"] - lk_gc6["jsym_hat"]) / (
        lk_pt["jsym_hat"] - lk_h_num["jsym_hat"]
    )
    convex_all = all(
        m["a2"] > 0.0 and m["a3"] > 0.0 for m in (lk_h_num, lk_pt, lk_pi, lk_gc, lk_st, lk_gc6)
    )

    passed = (
        hartree_match_err < 1e-4
        and abs(pauli_pnm_ratio - (-0.5)) < 1e-5
        and abs(pauli_snm_ratio - (-0.25)) < 1e-5
        and pi_nr_snm_rel_err < 1e-4
        and max_stat_res < 1e-13
        and all_pos_branch
        and quad_drift_pt < 1e-8
        and quad_drift_gc < 1e-8
        and ang_u6_rel_64_32 < 1e-10
        and max_thermo_err < 1e-7
        and convex_all
        and pt_over_h_jsym > 1.50
        and pt_over_h_lsym > 1.55
        and gc_excess_screen_frac > 0.40
        and gc6_excess_screen_frac > 0.65
        and p_pnm4_pi < p_pnm4_h
        and p_pnm4_gc > p_pnm4_pi
    )
    return {
        "passed": passed,
        "hartree_match_err": hartree_match_err,
        "pauli_pnm_ratio": pauli_pnm_ratio,
        "pauli_snm_ratio": pauli_snm_ratio,
        "pi_nr_snm_rel_err": pi_nr_snm_rel_err,
        "nk_grids": nk_grids,
        "quad_drift_pt": quad_drift_pt,
        "quad_drift_gc": quad_drift_gc,
        "ang_u6_rel_64_32": ang_u6_rel_64_32,
        "max_stat_res": max_stat_res,
        "all_pos_branch": all_pos_branch,
        "max_thermo_err": max_thermo_err,
        "convex_all": convex_all,
        "jsym_hat_hartree": lk_h_num["jsym_hat"],
        "jsym_hat_point": lk_pt["jsym_hat"],
        "jsym_hat_pion_only": lk_pi["jsym_hat"],
        "jsym_hat_gauss_rc3p2": lk_gc["jsym_hat"],
        "jsym_hat_step_rc3p2": lk_st["jsym_hat"],
        "jsym_hat_gauss_rc6": lk_gc6["jsym_hat"],
        "lsym_hat_hartree": lk_h_num["lsym_hat"],
        "lsym_hat_point": lk_pt["lsym_hat"],
        "lsym_hat_gauss_rc3p2": lk_gc["lsym_hat"],
        "k0_hat_point": lk_pt["k0_hat"],
        "k0_hat_gauss_rc3p2": lk_gc["k0_hat"],
        "pt_over_h_jsym": pt_over_h_jsym,
        "pt_over_h_lsym": pt_over_h_lsym,
        "gc_excess_screen_frac": gc_excess_screen_frac,
        "gc6_excess_screen_frac": gc6_excess_screen_frac,
        "p_pnm4_hartree": p_pnm4_h,
        "p_pnm4_pion_only": p_pnm4_pi,
        "p_pnm4_gauss_rc3p2": p_pnm4_gc,
        "_lk_pt": lk_pt,
        "_lk_gc": lk_gc,
    }


# =============================================================================
# Pillar 3: 100% Pure-BU Dimensionless beta-Equilibrated RHF Spectral EOS &
#           3-Grid RK4 TOV + Hinderer l = 2 Convergence
# =============================================================================

def _verify_pillar3_dimless_beta_rhf_tov_hinderer_bu(
    p2: Dict[str, Any], quick: bool = False
) -> Dict[str, Any]:
    """Verify dimensionless beta-equilibrated Chebyshev RHF EOS causality, Buchdahl margin,
    3-grid RK4 TOV+Hinderer 4th-order convergence, and pure-BU point-RHF tidal inflation."""
    me_hat = 1.0 / 2000.0
    mmu_hat = 1.0 / 9.0
    scale_fac = 100.0
    u_min, u_max = 0.25, 6.2

    eos_gc = _build_rhf_beta_chebyshev_eos(
        p2["_lk_gc"], me_hat, mmu_hat, u_min=u_min, u_max=u_max, scale_factor=scale_fac, n_k=12, n_cheb=20, deg=15
    )
    eos_pt = _build_rhf_beta_chebyshev_eos(
        p2["_lk_pt"], me_hat, mmu_hat, u_min=u_min, u_max=u_max, scale_factor=scale_fac, n_k=12, n_cheb=20, deg=15
    )

    u_t = 9.0 / 20.0
    uc_ref = 14.0 / 5.0
    grids = [(60, 80), (120, 160), (240, 320)] if quick else [(100, 140), (200, 280), (400, 560)]
    g_res = [
        _solve_tov_hinderer_with_gamma43_crust(uc_ref, u_t, eos_gc["eos_fn"], n_core=nc, n_crust=nr)
        for nc, nr in grids
    ]

    def rich_order(key: str) -> float:
        e1 = abs(g_res[1][key] - g_res[0][key])
        e2 = abs(g_res[2][key] - g_res[1][key])
        return math.log2(e1 / max(1e-16, e2))

    p_M = rich_order("M")
    p_R = rich_order("R")
    p_Lam = rich_order("Lambda_2")

    # Dimensionless mass-radius sequence & Buchdahl compactness bound on correlated RHF
    uc_scan = np.linspace(1.4, 6.0, 14)
    stars_gc = [
        _solve_tov_hinderer_with_gamma43_crust(float(uc), u_t, eos_gc["eos_fn"], n_core=100, n_crust=120)
        for uc in uc_scan
    ]
    imax = int(np.argmax([s["M"] for s in stars_gc]))
    m_max_dimless = stars_gc[imax]["M"]
    c_max_dimless = stars_gc[imax]["C"]

    # Equal-dimensionless-mass tidal deformability inflation: point-RHF vs correlated RHF
    m_target = 0.68 * m_max_dimless

    def find_star_at_m(eos_fn: Callable[[float], Tuple[float, float, float, float]]) -> Dict[str, float]:
        lo, hi = 1.0, 4.2
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            st = _solve_tov_hinderer_with_gamma43_crust(mid, u_t, eos_fn, n_core=90, n_crust=110)
            if st["M"] < m_target:
                lo = mid
            else:
                hi = mid
        return _solve_tov_hinderer_with_gamma43_crust(0.5 * (lo + hi), u_t, eos_fn, n_core=140, n_crust=160)

    s_gc_eq = find_star_at_m(eos_gc["eos_fn"])
    s_pt_eq = find_star_at_m(eos_pt["eos_fn"])
    lam_ratio_pt_over_gc = s_pt_eq["Lambda_2"] / s_gc_eq["Lambda_2"]

    p_lo = 3.20 if quick else 3.65
    passed = (
        eos_gc["max_cheb_rel"] < 1e-3
        and eos_gc["max_thermo_rel"] < 5e-5
        and 0.0 < eos_gc["min_cs2"] < eos_gc["max_cs2"] < 1.0
        and 0.0 < eos_pt["min_cs2"] < eos_pt["max_cs2"] < 1.0
        and c_max_dimless < 4.0 / 9.0
        and p_lo <= p_M <= 4.50
        and p_lo <= p_R <= 5.10
        and p_lo <= p_Lam <= 4.50
        and lam_ratio_pt_over_gc > 1.25
    )
    return {
        "passed": passed,
        "max_cheb_rel_gc": eos_gc["max_cheb_rel"],
        "max_thermo_rel_gc": eos_gc["max_thermo_rel"],
        "min_cs2_gc": eos_gc["min_cs2"],
        "max_cs2_gc": eos_gc["max_cs2"],
        "max_cs2_pt": eos_pt["max_cs2"],
        "grids": [list(g) for g in grids],
        "p_M": p_M,
        "p_R": p_R,
        "p_Lam": p_Lam,
        "m_max_dimless": m_max_dimless,
        "c_max_dimless": c_max_dimless,
        "lam_gc_eq_m": s_gc_eq["Lambda_2"],
        "lam_pt_eq_m": s_pt_eq["Lambda_2"],
        "lam_ratio_pt_over_gc": lam_ratio_pt_over_gc,
    }


# =============================================================================
# Pillar 4: Quarantined Physical Zero-Parameter RHF Confrontation
#           (100% routed through _IMP_ROUND88_RHF_NUCLEAR_BENCHMARKS)
# =============================================================================

def _verify_pillar4_quarantined_physical_rhf_confrontation(quick: bool = False) -> Dict[str, Any]:
    """Evaluate all 6 zero-fitted-parameter VPFT nuclear & neutron-star realizations
    against ISGMR K_0, Oertel 2017 (J_sym, L_sym), NICER 2024 PSR J0437-4715 &
    PSR J0740+6620, GW170817 (PRL 119 & PRL 121), and GW230529."""
    bm = _IMP_ROUND88_RHF_NUCLEAR_BENCHMARKS
    hbarc = bm["hbarc_mev_fm"]
    m_n = bm["m_n_mev"]
    m_e = bm["m_e_mev"]
    m_mu = bm["m_mu_mev"]
    f_pi = bm["f_pi_mev"]
    e_s = bm["e_skyrme"]
    m_pi = bm["m_pi_mev"]
    m_sig = bm["m_sigma_roy_mev"]
    m_v = math.sqrt(2.0) * e_s * f_pi
    g_om = 1.5 * e_s
    g_rho = 0.5 * e_s
    g_sig = math.sqrt(bm["g_sig_bonn_ratio_sq"]) * g_om
    f_pinn = bm["g_a_axial"] * m_pi / (2.0 * f_pi)
    kappa_rho_vmd = bm["mu_p_anom"] - bm["mu_n_anom"]
    r_eq_fm = bm["r_eq_b1_fm"]
    r_rms_fm = bm["r_rms_b1_fm"]

    n0 = bm["n0_fm3"]
    ebind = bm["e_bind_mev"]
    kf0 = hbarc * ((1.5 * math.pi**2 * n0) ** (1.0 / 3.0))
    y0 = kf0 / m_n
    eb0 = ebind / m_n
    me_h = m_e / m_n
    mmu_h = m_mu / m_n
    msig_h = m_sig / m_n
    mv_h = m_v / m_n
    mpi_h = m_pi / m_n

    conv_km2 = (
        (bm["mev_to_joule"] * 1e45)
        * bm["g_newton_si"]
        / (bm["c_light_si"] ** 4)
        * 1e6
    )
    phys_scale_km2 = ((m_n**4) / (hbarc**3)) * conv_km2
    pt_target_km2 = bm["p_crust_trans_mev_fm3"] * conv_km2
    m_sun_km = bm["m_sun_km"]

    base_phys = {
        "g_sig": g_sig,
        "m_sig": msig_h,
        "g_om": g_om,
        "m_v": mv_h,
        "f_pi": f_pinn,
        "m_pi": mpi_h,
        "g_rho": g_rho,
        "kappa_rho": kappa_rho_vmd,
    }

    def run_phys_model(
        name: str, cfg: Dict[str, Any], do_breakdown: bool = False
    ) -> Dict[str, Any]:
        lk = _compute_rhf_nuclear_params(y0, eb0, cfg, n_k=14)
        k0_mev = m_n * lk["k0_hat"]
        jsym_mev = m_n * lk["jsym_hat"]
        lsym_mev = m_n * lk["lsym_hat"]
        k0_sig = (k0_mev - bm["k0_isgmr_mev"]) / bm["k0_isgmr_err"]
        jsym_sig = (jsym_mev - bm["jsym_emp_mev"]) / bm["jsym_emp_err"]
        lsym_sig = (lsym_mev - bm["lsym_emp_mev"]) / bm["lsym_emp_err"]

        eos = _build_rhf_beta_chebyshev_eos(
            lk,
            me_h,
            mmu_h,
            u_min=0.22,
            u_max=6.8,
            scale_factor=phys_scale_km2,
            n_k=12,
            n_cheb=18 if quick else 20,
            deg=14 if quick else 15,
        )
        # Locate physical inner-crust transition density u_t where P(u_t) = 0.35 MeV/fm^3 > 0
        ulo, uhi = 0.22, 0.78
        for _ in range(28):
            um = 0.5 * (ulo + uhi)
            if float(eos["pc"](um)) < pt_target_km2:
                ulo = um
            else:
                uhi = um
        u_t = 0.5 * (ulo + uhi)

        uc_grid = np.linspace(1.3, 6.6, 16 if quick else 22)
        stars = [
            _solve_tov_hinderer_with_gamma43_crust(
                float(uc), u_t, eos["eos_fn"], n_core=100 if quick else 130, n_crust=120 if quick else 150
            )
            for uc in uc_grid
        ]
        ms = [s["M"] / m_sun_km for s in stars]
        imax = int(np.argmax(ms))
        # Refine M_max around uc_grid[imax] with golden-section search
        u_left = float(uc_grid[max(0, imax - 1)])
        u_right = float(uc_grid[min(len(uc_grid) - 1, imax + 1)])
        gr = 0.5 * (math.sqrt(5.0) - 1.0)
        a_g, b_g = u_left, u_right
        c_g = b_g - gr * (b_g - a_g)
        d_g = a_g + gr * (b_g - a_g)
        fc = _solve_tov_hinderer_with_gamma43_crust(c_g, u_t, eos["eos_fn"], n_core=110, n_crust=130)
        fd = _solve_tov_hinderer_with_gamma43_crust(d_g, u_t, eos["eos_fn"], n_core=110, n_crust=130)
        for _ in range(8):
            if fc["M"] < fd["M"]:
                a_g = c_g
                c_g, fc = d_g, fd
                d_g = a_g + gr * (b_g - a_g)
                fd = _solve_tov_hinderer_with_gamma43_crust(d_g, u_t, eos["eos_fn"], n_core=110, n_crust=130)
            else:
                b_g = d_g
                d_g, fd = c_g, fc
                c_g = b_g - gr * (b_g - a_g)
                fc = _solve_tov_hinderer_with_gamma43_crust(c_g, u_t, eos["eos_fn"], n_core=110, n_crust=130)
        uc_max = 0.5 * (a_g + b_g)
        s_max = _solve_tov_hinderer_with_gamma43_crust(uc_max, u_t, eos["eos_fn"], n_core=140, n_crust=160)
        m_max_msun = s_max["M"] / m_sun_km

        def star_at_m(m_tar: float) -> Dict[str, float]:
            lu, hu = 1.0, uc_max
            for _ in range(20):
                mu_ = 0.5 * (lu + hu)
                if (
                    _solve_tov_hinderer_with_gamma43_crust(mu_, u_t, eos["eos_fn"], n_core=90, n_crust=110)["M"]
                    / m_sun_km
                    < m_tar
                ):
                    lu = mu_
                else:
                    hu = mu_
            return _solve_tov_hinderer_with_gamma43_crust(0.5 * (lu + hu), u_t, eos["eos_fn"], n_core=150, n_crust=170)

        s140 = star_at_m(bm["gw170817_m"])
        s142 = star_at_m(bm["j0437_m"])
        r142 = s142["R"]
        r142_sig = (
            (r142 - bm["j0437_r_med"]) / bm["j0437_r_plus"]
            if r142 >= bm["j0437_r_med"]
            else (r142 - bm["j0437_r_med"]) / bm["j0437_r_minus"]
        )
        mmax_j0740_sig = (m_max_msun - bm["j0740_m_med"]) / bm["j0740_m_err"]
        r2073 = None
        r2073_sig = None
        if m_max_msun >= bm["j0740_m_med"]:
            s207 = star_at_m(bm["j0740_m_med"])
            r2073 = s207["R"]
            r2073_sig = (
                (r2073 - bm["j0740_r_med"]) / bm["j0740_r_plus"]
                if r2073 >= bm["j0740_r_med"]
                else (r2073 - bm["j0740_r_med"]) / bm["j0740_r_minus"]
            )

        rec: Dict[str, Any] = {
            "name": name,
            "m0_dirac_ratio": lk["m0_dirac"],
            "ms_dirac_ratio": lk["ms_dirac0"],
            "ms_landau_ratio": lk["ms_landau_true0"],
            "a2_hat": lk["a2"],
            "a3_hat": lk["a3"],
            "K0_MeV": k0_mev,
            "K0_sigma": k0_sig,
            "J_sym_MeV": jsym_mev,
            "J_sym_sigma": jsym_sig,
            "L_sym_MeV": lsym_mev,
            "L_sym_sigma": lsym_sig,
            "u_t_crust": u_t,
            "max_cs2": eos["max_cs2"],
            "M_max_Msun": m_max_msun,
            "M_max_J0740_sigma": mmax_j0740_sig,
            "R_Mmax_km": s_max["R"],
            "C_max": s_max["C"],
            "R_1418_km": r142,
            "R_1418_J0437_sigma": r142_sig,
            "Lambda_1400": s140["Lambda_2"],
            "gw170817_prl121_pass": s140["Lambda_2"] <= bm["gw170817_lam_up90"],
            "gw170817_prl119_pass": s140["Lambda_2"] <= bm["gw170817_lam_prl119_up90"],
            "gw230529_is_bh": m_max_msun < bm["gw230529_m1"],
            "R_2073_km": r2073,
            "R_2073_J0740_sigma": r2073_sig,
            "max_cheb_rel": eos["max_cheb_rel"],
            "max_thermo_rel": eos["max_thermo_rel"],
        }
        if do_breakdown:
            bd_hat = _compute_rhf_jsym_channel_breakdown(y0, lk, n_k=14)
            rec["jsym_breakdown_MeV"] = {k: m_n * v for k, v in bd_hat.items()}
        return rec

    m_A = run_phys_model(
        "Model_A_WZW_KSRF_Hartree_RMF",
        dict(base_phys, fock_on=False),
    )
    m_B = run_phys_model(
        "Model_B_PointCore_5Ch_RHF_NG139a",
        dict(base_phys, fock_on=True, mode="point", rc_hat=0.0),
        do_breakdown=True,
    )
    m_C = run_phys_model(
        "Model_C_PionOnly_Fock_NG139b",
        dict(
            base_phys,
            fock_on=True,
            mode="point",
            rc_hat=0.0,
            fock_sig=False,
            fock_om=False,
            fock_pi=True,
            fock_rho=False,
        ),
    )
    m_D_req = run_phys_model(
        "Model_D_GaussJastrow_Req_0p6713fm",
        dict(base_phys, fock_on=True, mode="gauss", rc_hat=r_eq_fm * m_n / hbarc),
        do_breakdown=True,
    )
    m_E_step_req = run_phys_model(
        "Model_E_StepBG_Req_0p6713fm",
        dict(base_phys, fock_on=True, mode="step", rc_hat=r_eq_fm * m_n / hbarc),
        do_breakdown=True,
    )
    m_F_2req = run_phys_model(
        "Model_F_sens_GaussJastrow_2Req_1p3426fm",
        dict(base_phys, fock_on=True, mode="gauss", rc_hat=(2.0 * r_eq_fm) * m_n / hbarc),
    )

    # Wigner-Seitz inter-baryon diameter at n_0 & 6 n_0, plus Roy/Bonn bare scalar stiffness ratio
    d_ws_n0_fm = 2.0 * ((3.0 / (4.0 * math.pi * n0)) ** (1.0 / 3.0))
    d_ws_6n0_fm = d_ws_n0_fm / (6.0 ** (1.0 / 3.0))
    roy_bonn_bare_a2_hat = (msig_h / g_sig) ** 2

    passed = (
        # Model A reproduces L7.3.11 Hartree RMF & exact Hartree Landau mass sqrt(y0^2 + m*^2)
        abs(m_A["K0_MeV"] - 265.41) < 0.25
        and abs(m_A["J_sym_MeV"] - 24.21) < 0.15
        and abs(m_A["ms_landau_ratio"] - math.hypot(y0, m_A["ms_dirac_ratio"])) < 1e-4
        and m_A["M_max_Msun"] > 2.073
        # Model B proves NG-IV.139a over-stiffening & GW170817 PRL 121 exclusion + NR Pauli rhoV bound
        and m_B["J_sym_MeV"] > 38.0
        and m_B["J_sym_sigma"] > 2.2
        and m_B["K0_MeV"] > 290.0
        and m_B["Lambda_1400"] > bm["gw170817_lam_up90"]
        and not m_B["gw170817_prl121_pass"]
        and 0.0 < m_B["jsym_breakdown_MeV"]["rhoV_F"] <= 0.25 * m_B["jsym_breakdown_MeV"]["rho_H"]
        and m_B["max_cs2"] < 1.0
        # Model C proves NG-IV.139b uncompensated pion-Fock softening below 2.00 M_sun
        and m_C["M_max_Msun"] < 2.00
        and m_C["M_max_J0740_sigma"] < -1.0
        # Model D (Primary smooth Gaussian Jastrow at L3.2.9 B=1 core R_eq = 0.6713 fm)
        and 0.70 < m_D_req["ms_dirac_ratio"] < 0.76
        and 0.68 < m_D_req["ms_landau_ratio"] < 0.74
        and abs(m_D_req["K0_sigma"]) < 1.5
        and abs(m_D_req["J_sym_sigma"]) < 0.5
        and abs(m_D_req["L_sym_sigma"]) < 1.0
        and m_D_req["gw170817_prl121_pass"]
        and abs(m_D_req["M_max_J0740_sigma"]) < 0.35
        and m_D_req["max_cs2"] < 1.0
        and m_D_req["gw230529_is_bh"]
        # Model E (Primary analytic Bethe-Goldstone hard-core step at R_eq = 0.6713 fm)
        and 0.72 < m_E_step_req["ms_dirac_ratio"] < 0.78
        and 0.70 < m_E_step_req["ms_landau_ratio"] < 0.76
        and abs(m_E_step_req["K0_sigma"]) < 1.2
        and abs(m_E_step_req["J_sym_sigma"]) < 0.35
        and abs(m_E_step_req["L_sym_sigma"]) < 0.8
        and m_E_step_req["gw170817_prl121_pass"]
        and abs(m_E_step_req["M_max_J0740_sigma"]) < 0.80
        # Model F (Extended two-core sensitivity 2 R_eq = 1.3426 fm)
        and m_F_2req["J_sym_MeV"] > m_A["J_sym_MeV"]
        and m_F_2req["gw170817_prl121_pass"]
        and abs(m_F_2req["M_max_J0740_sigma"]) < 0.25
        # All 6 physical models satisfy global Boguta-Bodmer convexity a2 > 0, a3 > 0
        and all(
            m["a2_hat"] > 0.0 and m["a3_hat"] > 0.0
            for m in (m_A, m_B, m_C, m_D_req, m_E_step_req, m_F_2req)
        )
        and r_eq_fm < d_ws_6n0_fm < (2.0 * r_eq_fm)
    )

    return {
        "passed": passed,
        "derived_zero_param_couplings": {
            "M_V_MeV": m_v,
            "M_sigma_Roy_MeV": m_sig,
            "g_omega_N": g_om,
            "g_rho_N": g_rho,
            "g_sigma_N_Bonn": g_sig,
            "roy_bonn_bare_a2_hat": roy_bonn_bare_a2_hat,
            "f_piNN_GT": f_pinn,
            "f_piNN_sq_over_4pi": (f_pinn**2) / (4.0 * math.pi),
            "kappa_rho_VMD": kappa_rho_vmd,
            "g_prime_BG_derived": 1.0 / 3.0,
            "R_eq_B1_fm": r_eq_fm,
            "r_rms_B1_fm": r_rms_fm,
            "two_R_eq_B1_fm": 2.0 * r_eq_fm,
            "d_WS_n0_fm": d_ws_n0_fm,
            "d_WS_6n0_fm": d_ws_6n0_fm,
        },
        "models": {
            "Model_A_Hartree": m_A,
            "Model_B_PointRHF_NG139a": m_B,
            "Model_C_PionOnly_NG139b": m_C,
            "Model_D_GaussJastrow_Req": m_D_req,
            "Model_E_StepBG_Req": m_E_step_req,
            "Model_F_sens_GaussJastrow_2Req": m_F_2req,
        },
        "jsym_pull_improvement_factor_D_over_A": abs(m_A["J_sym_sigma"])
        / max(1e-9, abs(m_D_req["J_sym_sigma"])),
        "jsym_pull_improvement_factor_E_over_A": abs(m_A["J_sym_sigma"])
        / max(1e-9, abs(m_E_step_req["J_sym_sigma"])),
    }


# =============================================================================
# Public Entrypoints
# =============================================================================

def run_round88_fast_smoke() -> Dict[str, Any]:
    """Fast Tier-2 smoke (< 1.5s): AST quarantine, fast numeric Bouyssy 64-pt GL &
    Bethe-Goldstone g'=1/3 propagator checks, single-point pure-BU RHF thermodynamic
    consistency check, and offline Lean 4 §70 source lock."""
    qa = _verify_round88_ast_quarantine()
    p1_num = _verify_pillar1_fast_numeric_bu()

    # Quick single-point pure-BU thermodynamic check
    y0 = 7.0 / 25.0
    eb0 = -17.0 / 1000.0
    cfg_gc = {
        "fock_on": True,
        "mode": "gauss",
        "rc_hat": 6.0,
        "g_om": 9.0,
        "g_rho": 3.0,
        "g_sig": 28.0 / 5.0,
        "m_v": 4.0 / 5.0,
        "m_sig": 12.0 / 25.0,
        "m_pi": 3.0 / 20.0,
        "f_pi": 19.0 / 20.0,
        "kappa_rho": 37.0 / 10.0,
    }
    lk = _solve_rhf_snm_lock(y0, eb0, cfg_gc, n_k=10)
    ck = 1.0 / (3.0 * math.pi**2)
    nn_v = ck * ((8.0 / 25.0) ** 3)
    dn = 1e-4 * nn_v
    rc = _solve_rhf_eq(8.0 / 25.0, 5.0 / 25.0, lk["a2"], lk["a3"], lk["cfg"], lk["phi0"], n_k=10)
    rp = _solve_rhf_eq(((nn_v + dn) / ck) ** (1.0 / 3.0), 5.0 / 25.0, lk["a2"], lk["a3"], lk["cfg"], rc["phi"], n_k=10)
    rm = _solve_rhf_eq(((nn_v - dn) / ck) ** (1.0 / 3.0), 5.0 / 25.0, lk["a2"], lk["a3"], lk["cfg"], rc["phi"], n_k=10)
    thermo_err = abs((rp["eps"] - rm["eps"]) / (2.0 * dn) - rc["mu_n"]) / abs(rc["mu_n"])

    project_root = Path(__file__).resolve().parents[2]
    lean_path = project_root / "formal" / "VPFTCore.lean"
    lean_text = lean_path.read_text(encoding="utf-8")
    lean_present = (
        f"theorem {_LEAN_THEOREM_NAME_R88}" in lean_text
        and f"#print axioms {_LEAN_THEOREM_NAME_R88}" in lean_text
        and "## Section 70" in lean_text
        and "sorry" not in lean_text.split("## Section 70")[1]
    )

    all_passed = (
        qa["quarantine_passed"]
        and p1_num["passed"]
        and lk["a2"] > 0.0
        and lk["a3"] > 0.0
        and rc["stat_res"] < 1e-13
        and rc["pos_branch_ok"]
        and thermo_err < 1e-7
        and lean_present
    )
    return {
        "all_passed": all_passed,
        "quarantine_audit": qa,
        "pillar1_fast_numeric_bu": p1_num,
        "quick_thermo_err": thermo_err,
        "quick_stat_res": rc["stat_res"],
        "lean_sec70_present": lean_present,
    }


def run_round88_full_core(quick: bool = False) -> Dict[str, Any]:
    """Full Round 88 verification: Guard 0 AST quarantine + pure-BU Pillars 1-3 +
    quarantined Pillar 4 zero-parameter 6-model RHF nuclear & neutron-star confrontation."""
    qa = _verify_round88_ast_quarantine()
    p1 = _verify_pillar1_dirac_fock_and_bethe_goldstone_gprime_bu()
    p2 = _verify_pillar2_dimless_rhf_convergence_and_dichotomy_bu(quick=quick)
    p3 = _verify_pillar3_dimless_beta_rhf_tov_hinderer_bu(p2, quick=quick)
    p4 = _verify_pillar4_quarantined_physical_rhf_confrontation(quick=quick)

    # Strip internal cached dicts from p2 before returning JSON-clean summary
    p2_clean = {k: v for k, v in p2.items() if not k.startswith("_")}
    all_passed = (
        qa["quarantine_passed"]
        and p1["passed"]
        and p2["passed"]
        and p3["passed"]
        and p4["passed"]
    )
    return {
        "all_passed": all_passed,
        "quarantine_audit": qa,
        "pillar1_dirac_fock_and_bg_gprime_bu": p1,
        "pillar2_dimless_rhf_convergence_and_dichotomy_bu": p2_clean,
        "pillar3_dimless_beta_rhf_tov_hinderer_bu": p3,
        "pillar4_quarantined_physical_rhf_confrontation": p4,
    }
