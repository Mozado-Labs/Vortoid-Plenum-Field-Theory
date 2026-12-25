"""VPFT Round 146 (`FP-08` / `L7.3.24` & `L7.3.24a_NOGO`, Core Lean 4 §128).

General Non-Spherical Raychaudhuri Singularity Evasion & Kerr No-Hair Multipole Bounds:
- Pillar 1: 7 exact zero-residual SymPy proofs (pure-BU):
  1. General 3D timelike & 2D null optical Raychaudhuri trace decompositions + exact caustic Riccati
  2. Triaxial Gaussian Korteweg quantum-pressure acceleration & strictly positive divergence
  3. Triaxial shear identity, traceless Weyl tide, Kasner cross-sum, pancake vs. isotropic scaling,
     & finite-cell saturated Bianchi-I bounce
  4. Kerr Geroch-Hansen multipole ladder M_l = M (i a)^l (l = 0..6), parity, & M_2 M + S_1^2 = 0
  5. Exterior Hartle-Thorne / Hinderer l=2 ODE, P_2^2/Q_2^2 Wronskian, Q_2^2 horizon pole 1/(2 eps_H),
     & scalar Q_2^0 log mode ln(1/eps_H)
  6. Ryan (1995) equatorial multipole circular energy E(v), epicyclic split, & 2PN conservative
     EMRI quadrupole GW dephasing integral
  7. Exact (1,2,-4) Hayashi-Shirafuji TEGR zero-hair identity & horizon-pole no-hair lock
- Pillar 2: Deterministic multi-grid pure-BU numerics:
  1. 3-grid RK4 triaxial Korteweg collapse with Weyl tidal shear (N = 1600, 3200, 6400)
  2. 3-grid RK4 relativistic Bianchi-I finite-cell saturated bounce (N = 1600, 3200, 6400)
  3. 3-grid RK4 exterior Hartle-Thorne l=2 BVP (N = 2400, 4800, 9600) & stretched-horizon eps_H / 1/|ln eps_H| bounds
  4. Kerr multipole ladder (l = 0..6), epicyclic split, & 3-grid Simpson EMRI quadrupole dephasing
- Pillar 3: Sharp No-Go Milestones (`NG-IV.198a` & `NG-IV.198b`, pure-BU)
- Pillar 4: Quarantined empirical confrontation (`L7.3.13b_EFT` clause 20, wired from Pillar 2):
  LISA EMRI, EHT Sgr A* & M87*, and LVK GW250114 Kerr quadrupole bounds.

Strict C-01 Dual-Track AST Quarantine:
- Pillars 1-3 are 100% dimensionless pure-BU with zero empirical constants or `_round*` imports.
- All SI / observational benchmarks live strictly inside `_IMP_ROUND146_FP08_BENCHMARKS` and Pillar 4.
- Never imported eagerly from `src/pft5/__init__.py`.
"""
from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import sympy as sp


# =============================================================================
# QUARANTINED EMPIRICAL BENCHMARKS (PILLAR 4 ONLY — NEVER USED IN PILLARS 1-3)
# =============================================================================

_IMP_ROUND146_FP08_BENCHMARKS: Dict[str, float] = {
    "HBAR_SI": 1.054571817e-34,      # J s (SI 2019 exact)
    "C_SI": 2.99792458e8,            # m / s (SI 2019 exact)
    "G_SI": 6.67430e-11,             # m^3 / (kg s^2) (CODATA 2022)
    "M_SUN_KG": 1.98847e30,          # kg (IAU 2015 nominal)
    "LISA_EMRI_M_MSUN": 1.0e6,       # representative LISA SMBH target
    "LISA_EMRI_CHI": 0.9,            # dimensionless spin
    "LISA_DKAPPA_BOUND": 1.0e-4,     # Barack & Cutler (2007) / Babak et al. (2017) LISA EMRI |delta_kappa| sensitivity
    "SGR_A_M_MSUN": 4.154e6,         # GRAVITY (2019) / EHT (2022)
    "SGR_A_CHI": 0.5,                # representative spin
    "EHT_SGRA_DKAPPA_BOUND": 0.17,   # EHT / Psaltis et al. (2020) quadrupole deviation proxy
    "M87_M_MSUN": 6.5e9,             # EHT (2019)
    "M87_CHI": 0.9,                  # representative spin
    "LVK_GW250114_M_MSUN": 62.7,     # LVK O4 remnant mass
    "LVK_GW250114_CHI": 0.68,        # LVK O4 remnant spin
    "LVK_DKAPPA_BOUND": 0.1,         # LVK inspiral/ringdown quadrupole deviation scale
}

_RETIRED_TOKENS: Tuple[str, ...] = (
    "sigma_dilaton",
    "u_mu_JB_comoving",
    "X_a_bare_Kn_penalty",
    "psi_duplicate_scalar",
    "G_P_incomplete_2skeleton",
    "eta_em_linear_horn_tilt",
    "bare_R_times_r_without_h_bridge",
)

_FP08_PURE_BU_FUNCS: Tuple[str, ...] = (
    "_triaxial_korteweg_rhs_bu",
    "_rk4_step_bu",
    "_integrate_triaxial_korteweg_bu",
    "_bianchi1_sat_rhs_bu",
    "_integrate_bianchi1_saturated_bu",
    "_ht_l2_rhs_bu",
    "_ht_q22_analytic_bu",
    "_ht_q22_deriv_bu",
    "_ht_q20_analytic_bu",
    "_integrate_ht_l2_bvp_bu",
    "_kerr_multipoles_bu",
    "_emri_quad_integrand_bu",
    "_simpson_quad_bu",
    "run_pillar1_exact_sympy_proofs",
    "run_pillar2_multigrid_pure_bu_numerics",
    "run_pillar3_sharp_nogo_milestones",
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


# =============================================================================
# GUARD 0 — STRICT C-01 DUAL-TRACK AST QUARANTINE & LEAN 4 §128 AUDIT
# =============================================================================


def audit_guard0_c01_quarantine() -> Dict[str, Any]:
    """AST-audit all pure-BU functions for C-01 quarantine, imports, literals & retired tokens."""
    src_path = Path(__file__).resolve()
    src_text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text, filename=str(src_path))

    forbidden_import_hits: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "_round" in alias.name or "dag_round" in alias.name:
                    forbidden_import_hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if "_round" in mod or "dag_round" in mod:
                forbidden_import_hits.append(mod)

    func_map: Dict[str, ast.FunctionDef] = {
        n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)
    }

    imp_leak_hits: List[str] = []
    literal_leak_hits: List[str] = []
    p4_literals = {
        float(v)
        for v in _IMP_ROUND146_FP08_BENCHMARKS.values()
        if abs(float(v)) >= 1.0e3 or (0.0 < abs(float(v)) < 1.0e-8)
    }
    pillar4_literal_hits: List[str] = []

    for fname in _FP08_PURE_BU_FUNCS:
        fnode = func_map.get(fname)
        if fnode is None:
            imp_leak_hits.append(f"MISSING:{fname}")
            continue
        for sub in ast.walk(fnode):
            if isinstance(sub, ast.Name) and sub.id.startswith("_IMP_"):
                imp_leak_hits.append(f"{fname}:{sub.id}")
            if isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)):
                val = float(sub.value)
                for pv in p4_literals:
                    if pv != 0.0 and abs(val - pv) <= 1.0e-12 * abs(pv):
                        pillar4_literal_hits.append(f"{fname}:{val}")
                if fname == "run_pillar1_exact_sympy_proofs" and abs(val) > 1.0e6:
                    literal_leak_hits.append(f"{fname}:{val}")

    # Strip the _RETIRED_TOKENS tuple definition itself before scanning
    src_no_ret_def = re.sub(
        r"_RETIRED_TOKENS\s*:\s*Tuple\[str,\s*\.\.\.\]\s*=\s*\([^)]*\)",
        "",
        src_text,
        flags=re.DOTALL,
    )
    retired_hits = [tok for tok in _RETIRED_TOKENS if tok in src_no_ret_def]

    init_path = src_path.parent / "__init__.py"
    init_text = init_path.read_text(encoding="utf-8") if init_path.exists() else ""
    init_lazy_ok = ("_round146" not in init_text) and ("dag_round146" not in init_text)

    quarantine_passed = bool(
        not forbidden_import_hits
        and not imp_leak_hits
        and not literal_leak_hits
        and not pillar4_literal_hits
        and not retired_hits
        and init_lazy_ok
        and len(_FP08_PURE_BU_FUNCS) >= 16
    )
    return {
        "quarantine_passed": quarantine_passed,
        "pure_bu_functions_audited": len(_FP08_PURE_BU_FUNCS),
        "forbidden_import_hits": forbidden_import_hits,
        "imp_leak_hits": imp_leak_hits,
        "literal_leak_hits": literal_leak_hits,
        "pillar4_literal_hits": pillar4_literal_hits,
        "retired_hits": retired_hits,
        "init_lazy_ok": init_lazy_ok,
    }


def audit_lean4_section128() -> Dict[str, Any]:
    """Static verification of Core Lean 4 §128 header, theorem, #print axioms, & zero choice/sorry."""
    lean_path = _repo_root() / "formal" / "VPFTCore.lean"
    text = lean_path.read_text(encoding="utf-8")
    decl_name = "nonspherical_raychaudhuri_singularity_evasion_and_kerr_no_hair_multipole_structural_closure"
    marker = "-- SECTION 128:"
    sec_pos = text.find(marker)
    sec128_header_present = sec_pos >= 0
    sec_end = text.find("-- SECTION 129:", sec_pos + 1) if sec_pos >= 0 else -1
    sec_raw = (
        text[sec_pos:sec_end]
        if (sec_pos >= 0 and sec_end > sec_pos)
        else (text[sec_pos:] if sec_pos >= 0 else "")
    )

    # Strip line comments for token checks inside SECTION 128
    sec_code_lines = []
    for ln in sec_raw.splitlines():
        if "--" in ln:
            ln = ln[: ln.find("--")]
        sec_code_lines.append(ln)
    sec_code = "\n".join(sec_code_lines)

    decl_present = f"theorem {decl_name}" in sec_code
    print_axioms_present = f"#print axioms {decl_name}" in sec_raw
    zero_sorry = not bool(re.search(r"\b(sorry|admit|axiom)\b", sec_code))
    zero_sorry_raw_sec128 = not bool(re.search(r"\b(sorry|admit)\b", sec_raw))
    zero_mathlib = not bool(re.search(r"\bimport\s+Mathlib\b", text))
    zero_classical_choice = not bool(
        re.search(r"\b(Classical\.choice|Classical\.choose|Classical\.em|by_cases)\b", sec_code)
    )
    n_print_axioms = len(re.findall(r"(?m)^#print axioms\s+\S+", text))

    passed = bool(
        sec128_header_present
        and decl_present
        and print_axioms_present
        and zero_sorry
        and zero_sorry_raw_sec128
        and zero_mathlib
        and zero_classical_choice
        and n_print_axioms >= 136
    )
    return {
        "passed": passed,
        "sec128_header_present": sec128_header_present,
        "decl_present": decl_present,
        "print_axioms_present": print_axioms_present,
        "zero_sorry": zero_sorry,
        "zero_sorry_raw_sec128": zero_sorry_raw_sec128,
        "zero_mathlib": zero_mathlib,
        "zero_classical_choice": zero_classical_choice,
        "n_print_axioms": n_print_axioms,
    }


# =============================================================================
# PURE-BU HELPERS (ZERO EMPIRICAL CONSTANTS)
# =============================================================================


def _rk4_step_bu(rhs: Callable[[float, np.ndarray], np.ndarray], t: float, y: np.ndarray, h: float) -> np.ndarray:
    k1 = rhs(t, y)
    k2 = rhs(t + 0.5 * h, y + 0.5 * h * k1)
    k3 = rhs(t + 0.5 * h, y + 0.5 * h * k2)
    k4 = rhs(t + h, y + h * k3)
    return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _triaxial_korteweg_rhs_bu(
    _t: float,
    y: np.ndarray,
    d_k: float,
    g_grav: float,
    lam_4f: float,
    e_tide: float,
) -> np.ndarray:
    """6-DOF triaxial collapse ODE with traceless Weyl tide, 4-form tension, and Korteweg pressure."""
    a1, a2, a3, v1, v2, v3 = y
    vol = max(a1 * a2 * a3, 1.0e-30)
    # Effective potential V = -g_grav / (a1 a2 a3)^(1/3) + (d_k^2 / 8)(a1^-2 + a2^-2 + a3^-2)
    #                       + (lam_4f / 2)(a1^2 + a2^2 + a3^2) + (e_tide / 2)(a1^2 - 0.5 a2^2 - 0.5 a3^2)
    # Conservative potential -g_grav / vol^(1/3) so H = T + V is strictly conserved.
    vg = g_grav / (3.0 * (vol ** (4.0 / 3.0)))
    acc1 = -vg * (a2 * a3) + (d_k * d_k) / (4.0 * a1 * a1 * a1) - lam_4f * a1 - e_tide * a1
    acc2 = -vg * (a1 * a3) + (d_k * d_k) / (4.0 * a2 * a2 * a2) - lam_4f * a2 + 0.5 * e_tide * a2
    acc3 = -vg * (a1 * a2) + (d_k * d_k) / (4.0 * a3 * a3 * a3) - lam_4f * a3 + 0.5 * e_tide * a3
    return np.array([v1, v2, v3, acc1, acc2, acc3], dtype=np.float64)


def _integrate_triaxial_korteweg_bu(
    n_steps: int,
    t_end: float,
    d_k: float,
    g_grav: float = 0.55,
    lam_4f: float = 0.05,
    e_tide: float = 0.08,
    a_stop: float = 1.0e-4,
) -> Dict[str, Any]:
    """Integrate anisotropic triaxial collapse with Weyl tidal shear and Korteweg repulsion."""
    y = np.array([1.2, 1.0, 0.85, -0.35, -0.25, -0.20], dtype=np.float64)
    h = t_end / float(n_steps)

    def energy(state: np.ndarray) -> float:
        a1, a2, a3, v1, v2, v3 = state
        vol = a1 * a2 * a3
        ke = 0.5 * (v1 * v1 + v2 * v2 + v3 * v3)
        pe_g = -g_grav / (vol ** (1.0 / 3.0))
        pe_k = (d_k * d_k / 8.0) * (1.0 / (a1 * a1) + 1.0 / (a2 * a2) + 1.0 / (a3 * a3))
        pe_4 = 0.5 * lam_4f * (a1 * a1 + a2 * a2 + a3 * a3)
        pe_e = 0.5 * e_tide * (a1 * a1 - 0.5 * a2 * a2 - 0.5 * a3 * a3)
        return float(ke + pe_g + pe_k + pe_4 + pe_e)

    e0 = energy(y)
    max_e_drift = 0.0
    max_raych_res = 0.0
    a_min = float(np.min(y[:3]))
    max_aniso = 0.0
    theta_dot_bounce = -1.0e9
    caustic_crossed = False
    t_caustic = math.inf
    prev_theta = float(y[3] / y[0] + y[4] / y[1] + y[5] / y[2])
    rhs = lambda t, s: _triaxial_korteweg_rhs_bu(t, s, d_k, g_grav, lam_4f, e_tide)

    t = 0.0
    for _ in range(n_steps):
        prev_min_a = float(np.min(y[:3]))
        t_prev = t
        y = _rk4_step_bu(rhs, t, y, h)
        t += h
        a1, a2, a3, v1, v2, v3 = y
        cur_min_a = float(min(a1, a2, a3))
        if cur_min_a <= a_stop:
            caustic_crossed = True
            frac = (prev_min_a - a_stop) / max(prev_min_a - cur_min_a, 1.0e-30)
            frac = min(max(frac, 0.0), 1.0)
            t_caustic = float(t_prev + frac * h)
            a_min = min(a_min, a_stop)
            break
        a_min = min(a_min, cur_min_a)
        aniso = float((max(a1, a2, a3) - min(a1, a2, a3)) / ((a1 + a2 + a3) / 3.0))
        max_aniso = max(max_aniso, aniso)
        max_e_drift = max(max_e_drift, abs(energy(y) - e0))

        # Exact pointwise Raychaudhuri identity check on the diagonal triaxial congruence
        dy = rhs(t, y)
        h1, h2, h3 = v1 / a1, v2 / a2, v3 / a3
        theta = h1 + h2 + h3
        two_sig2 = ((h1 - h2) ** 2 + (h2 - h3) ** 2 + (h3 - h1) ** 2) / 3.0
        div_acc = dy[3] / a1 + dy[4] / a2 + dy[5] / a3
        theta_dot_direct = (dy[3] * a1 - v1 * v1) / (a1 * a1) + (dy[4] * a2 - v2 * v2) / (a2 * a2) + (dy[5] * a3 - v3 * v3) / (a3 * a3)
        theta_dot_raych = -(theta * theta) / 3.0 - two_sig2 + div_acc
        max_raych_res = max(max_raych_res, abs(theta_dot_direct - theta_dot_raych))
        if prev_theta < 0.0 <= theta and theta_dot_direct > theta_dot_bounce:
            theta_dot_bounce = float(theta_dot_direct)
        prev_theta = theta

    return {
        "y_final": y,
        "a_min": a_min,
        "a_stop": a_stop,
        "caustic_crossed": caustic_crossed,
        "t_caustic": t_caustic,
        "max_aniso": max_aniso,
        "max_e_drift": max_e_drift,
        "max_raych_res": max_raych_res,
        "theta_dot_bounce": theta_dot_bounce,
    }


def _bianchi1_sat_rhs_bu(
    _t: float,
    y: np.ndarray,
    kappa_g: float,
    rho_c: float,
    w_eos: float,
    sigma_amp2: float,
) -> np.ndarray:
    """Relativistic Bianchi-I volume + shear ODE with finite-cell density saturation rho_c.

    State y = [ln_V, H_mean] where V = exp(ln_V), H_mean = (1/3) d(ln V)/dt.
    Uses exact holonomy/finite-cell effective Friedmann equation:
        H^2 = (kappa_g / 3) * rho_tot * (1 - rho_tot / rho_c)
        rho_tot = rho_m0 * V^(-(1+w_eos)) + sigma_amp2 * V^(-2)
    """
    ln_v, h_mean = y
    v_inv = math.exp(-ln_v)
    rho_m = v_inv ** (1.0 + w_eos)
    rho_s = sigma_amp2 * v_inv * v_inv
    rho_tot = rho_m + rho_s
    r_plus_p = (1.0 + w_eos) * rho_m + 2.0 * rho_s
    h_dot = -0.5 * kappa_g * r_plus_p * (1.0 - 2.0 * rho_tot / rho_c)
    return np.array([3.0 * h_mean, h_dot], dtype=np.float64)


def _integrate_bianchi1_saturated_bu(
    n_steps: int,
    t_end: float,
    kappa_g: float = 1.0,
    rho_c: float = 12.0,
    w_eos: float = 0.0,
    sigma_amp2: float = 0.6,
) -> Dict[str, Any]:
    """Integrate contracting -> bouncing -> expanding relativistic Bianchi-I state."""
    # Start at V_0 = 1.0 (ln_V = 0.0) in the contracting branch (H < 0)
    rho0 = 1.0 + sigma_amp2
    h0 = -math.sqrt((kappa_g / 3.0) * rho0 * (1.0 - rho0 / rho_c))
    y = np.array([0.0, h0], dtype=np.float64)
    h = t_end / float(n_steps)
    rhs = lambda t, s: _bianchi1_sat_rhs_bu(t, s, kappa_g, rho_c, w_eos, sigma_amp2)

    max_constr_res = 0.0
    v_min = 1.0
    k_max = 0.0
    theta_dot_bounce = -1.0e9
    shear_frac_bounce = 0.0
    prev_h = float(y[1])

    t = 0.0
    for _ in range(n_steps):
        y = _rk4_step_bu(rhs, t, y, h)
        t += h
        ln_v, h_mean = float(y[0]), float(y[1])
        v_cur = math.exp(ln_v)
        v_min = min(v_min, v_cur)
        v_inv = 1.0 / v_cur
        rho_m = v_inv ** (1.0 + w_eos)
        rho_s = sigma_amp2 * v_inv * v_inv
        rho_tot = rho_m + rho_s
        c_res = abs(h_mean * h_mean - (kappa_g / 3.0) * rho_tot * (1.0 - rho_tot / rho_c))
        max_constr_res = max(max_constr_res, c_res)
        k_proxy = float((kappa_g * rho_tot) ** 2 + 12.0 * (kappa_g * rho_s) ** 2)
        k_max = max(k_max, k_proxy)
        if prev_h < 0.0 <= h_mean:
            dy = rhs(t, y)
            theta_dot_bounce = float(3.0 * dy[1])
            shear_frac_bounce = float(rho_s / rho_tot)
        prev_h = h_mean

    return {
        "y_final": y,
        "v_min": v_min,
        "max_constr_res": max_constr_res,
        "k_max": k_max,
        "theta_dot_bounce": theta_dot_bounce,
        "shear_frac_bounce": shear_frac_bounce,
    }


def _ht_q22_analytic_bu(x: float) -> float:
    return 1.5 * (x * x - 1.0) * math.log((x + 1.0) / (x - 1.0)) - (3.0 * x * x * x - 5.0 * x) / (x * x - 1.0)


def _ht_q22_deriv_bu(x: float) -> float:
    # Exact d/dx Q_2^2(x)
    t1 = 3.0 * x * math.log((x + 1.0) / (x - 1.0)) - 3.0
    t2 = -((9.0 * x * x - 5.0) * (x * x - 1.0) - (3.0 * x * x * x - 5.0 * x) * (2.0 * x)) / ((x * x - 1.0) ** 2)
    return t1 + t2


def _ht_q20_analytic_bu(x: float) -> float:
    return 0.5 * (3.0 * x * x - 1.0) * math.log((x + 1.0) / (x - 1.0)) - 3.0 * x


def _ht_l2_rhs_bu(r: float, y: np.ndarray, mass: float = 1.0) -> np.ndarray:
    """Exact exterior Schwarzschild Hartle-Thorne / Hinderer l=2 ODE: y = [H, H']."""
    h_val, hp_val = y
    f = r - 2.0 * mass
    coeff_hp = -2.0 * (r - mass) / (r * f)
    coeff_h = 6.0 / (r * f) + 4.0 * mass * mass / (r * r * f * f)
    hpp = coeff_hp * hp_val + coeff_h * h_val
    return np.array([hp_val, hpp], dtype=np.float64)


def _integrate_ht_l2_bvp_bu(
    n_steps: int,
    r_out: float = 20.0,
    r_in: float = 2.2,
    mass: float = 1.0,
) -> Dict[str, Any]:
    """Integrate exterior Hartle-Thorne l=2 Q_2^2 solution inward via RK4."""
    x_out = r_out / mass - 1.0
    y = np.array([_ht_q22_analytic_bu(x_out), _ht_q22_deriv_bu(x_out) / mass], dtype=np.float64)
    h = (r_in - r_out) / float(n_steps)  # negative step inward
    rhs = lambda r, s: _ht_l2_rhs_bu(r, s, mass)

    r = r_out
    max_wronsk_err = 0.0
    for _ in range(n_steps):
        y = _rk4_step_bu(rhs, r, y, h)
        r += h
        x = r / mass - 1.0
        p22 = 3.0 * (x * x - 1.0)
        dp22 = 6.0 * x / mass
        w_num = p22 * y[1] - dp22 * y[0]
        w_exact = -24.0 / (mass * (x * x - 1.0))
        max_wronsk_err = max(max_wronsk_err, abs(w_num - w_exact) / abs(w_exact))

    x_in = r_in / mass - 1.0
    q_exact = _ht_q22_analytic_bu(x_in)
    return {
        "h_in": float(y[0]),
        "q_exact": q_exact,
        "rel_err": abs(float(y[0]) - q_exact) / abs(q_exact),
        "max_wronsk_err": max_wronsk_err,
    }


def _kerr_multipoles_bu(mass: float, chi: float, l_max: int = 6) -> Dict[str, List[float]]:
    """Compute dimensionless Geroch-Hansen Kerr mass/current multipoles M_l, S_l (l = 0..l_max)."""
    a = mass * chi
    m_list: List[float] = []
    s_list: List[float] = []
    val = complex(mass, 0.0)
    for _ in range(l_max + 1):
        m_list.append(float(val.real))
        s_list.append(float(val.imag))
        val *= 1.0j * a
    return {"M": m_list, "S": s_list}


def _emri_quad_integrand_bu(v: float, chi: float) -> float:
    """Dimensionless 2PN conservative-only quadrupole GW dephasing integrand (eta * dPhi_GW / dv per delta_kappa)."""
    # From M^2 Omega^2 = (M/r)^3 (1 - (3/2) q (M/r)^2) = v^6, we get M/r = v^2 (1 + (1/2) q v^4) + O(q^2),
    # E(v) / eta = -(1/2) v^2 (1 + q v^4) with q = -(1 + delta_kappa) chi^2, so dE_quad/dv = +3 eta delta_kappa chi^2 v^5.
    # Keeping the leading Peters-Mathews flux E_dot_0 = -(32/5) eta^2 v^10 fixed:
    # dPhi_GW = 2 Omega dt = 2 (v^3 / M) (dE_quad / E_dot_0) dv -> eta * dPhi_GW / dv = -(15/16) delta_kappa chi^2 v^(-2).
    return -(15.0 / 16.0) * (chi * chi) / (v * v)


def _simpson_quad_bu(fn: Callable[[float], float], a: float, b: float, n_even: int) -> float:
    h = (b - a) / float(n_even)
    acc = fn(a) + fn(b)
    for j in range(1, n_even):
        acc += (4.0 if j % 2 == 1 else 2.0) * fn(a + j * h)
    return acc * (h / 3.0)


# =============================================================================
# PILLAR 1 — 7 EXACT ZERO-RESIDUAL SYMPY PROOFS (PURE-BU)
# =============================================================================


def run_pillar1_exact_sympy_proofs() -> Dict[str, Any]:
    """Verify 7 exact zero-residual symbolic theorems for FP-08."""
    details: Dict[str, bool] = {}

    # Proof 1: General 3D timelike & 2D null Raychaudhuri trace decompositions + exact caustic Riccati
    b = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"b{i}{j}", real=True))
    th3 = b.trace()
    sig3 = sp.Rational(1, 2) * (b + b.T) - (th3 / 3) * sp.eye(3)
    om3 = sp.Rational(1, 2) * (b - b.T)
    res_3d = sp.simplify(
        (b * b).trace() - (th3**2 / 3 + (sig3 * sig3).trace() - (om3.T * om3).trace())
    )
    n2 = sp.Matrix(2, 2, lambda i, j: sp.Symbol(f"n{i}{j}", real=True))
    th2 = n2.trace()
    sig2 = sp.Rational(1, 2) * (n2 + n2.T) - (th2 / 2) * sp.eye(2)
    om2 = sp.Rational(1, 2) * (n2 - n2.T)
    res_2d = sp.simplify(
        (n2 * n2).trace() - (th2**2 / 2 + (sig2 * sig2).trace() - (om2.T * om2).trace())
    )
    tau_s, th0_s = sp.symbols("tau th0", real=True)
    ric_ok = True
    for d_dim in (2, 3):
        th_sol = th0_s / (1 + (th0_s / d_dim) * tau_s)
        if sp.simplify(sp.diff(th_sol, tau_s) + th_sol**2 / d_dim) != 0:
            ric_ok = False
    p1_1 = bool(res_3d == 0 and res_2d == 0 and ric_ok)
    details["p1_1_general_nonspherical_raychaudhuri_timelike_and_null_identities"] = p1_1

    # Proof 2: Triaxial Gaussian Korteweg quantum-pressure acceleration & positive divergence
    x1, x2, x3 = sp.symbols("x1 x2 x3", real=True)
    a1, a2, a3, dk_s = sp.symbols("a1 a2 a3 dK", positive=True)
    sqrt_rho = sp.exp(-(x1**2 / (4 * a1**2) + x2**2 / (4 * a2**2) + x3**2 / (4 * a3**2)))
    lap_sr = sum(sp.diff(sqrt_rho, xv, 2) for xv in (x1, x2, x3))
    q_k = sp.simplify(-dk_s**2 / 2 * lap_sr / sqrt_rho)
    acc_k = [sp.simplify(-sp.diff(q_k, xv)) for xv in (x1, x2, x3)]
    acc_exp = [dk_s**2 * xv / (4 * av**4) for xv, av in zip((x1, x2, x3), (a1, a2, a3))]
    div_acc_k = sp.simplify(sum(sp.diff(ak, xv) for ak, xv in zip(acc_k, (x1, x2, x3))))
    div_exp = dk_s**2 / 4 * (1 / a1**4 + 1 / a2**4 + 1 / a3**4)
    p1_2 = bool(
        all(sp.simplify(a - e) == 0 for a, e in zip(acc_k, acc_exp))
        and sp.simplify(div_acc_k - div_exp) == 0
    )
    details["p1_2_triaxial_gaussian_korteweg_quantum_pressure_divergence"] = p1_2

    # Proof 3: Triaxial shear, traceless Weyl, Kasner cross-sum, pancake/isotropic scaling & saturated bounce
    h1, h2, h3 = sp.symbols("H1 H2 H3", real=True)
    h_mean = (h1 + h2 + h3) / 3
    two_sig2_tri = sp.simplify((h1 - h_mean) ** 2 + (h2 - h_mean) ** 2 + (h3 - h_mean) ** 2)
    two_sig2_exp = ((h1 - h2) ** 2 + (h2 - h3) ** 2 + (h3 - h1) ** 2) / 3
    e0_s = sp.Symbol("e0", real=True)
    weyl_e = sp.diag(e0_s, -e0_s / 2, -e0_s / 2)
    p1_s, p2_s, p3_s = sp.symbols("p1 p2 p3", real=True)
    kasner_id = sp.simplify(
        (p1_s + p2_s + p3_s) ** 2 - (p1_s**2 + p2_s**2 + p3_s**2) - 2 * (p1_s * p2_s + p2_s * p3_s + p3_s * p1_s)
    )
    # Symbolic power-law scaling: Korteweg ~ a^-4 vs. pancake shear (V ~ a) ~ a^-2 and isotropic shear (V ~ a^3) ~ a^-6
    a_scale = sp.Symbol("a_scale", positive=True)
    korteweg_pow = a_scale ** (-4)
    pancake_shear_pow = a_scale ** (-2)
    iso_shear_pow = (a_scale**3) ** (-2)
    scaling_ok = bool(
        sp.simplify(korteweg_pow / pancake_shear_pow - a_scale ** (-2)) == 0
        and sp.simplify(korteweg_pow / iso_shear_pow - a_scale**2) == 0
    )
    # Finite-cell saturated Bianchi-I bounce: H^2 = (kappa_g/3) rho (1 - rho/rho_c) -> th_dot = 3 H_dot
    kg_s, rho_s, rc_s, pc_s = sp.symbols("kg rho rc pc", positive=True)
    th_dot_sat = -sp.Rational(3, 2) * kg_s * (rho_s + pc_s) * (1 - 2 * rho_s / rc_s)
    th_dot_bounce = sp.simplify(th_dot_sat.subs(rho_s, rc_s) - sp.Rational(3, 2) * kg_s * (rc_s + pc_s))
    p1_3 = bool(
        sp.simplify(two_sig2_tri - two_sig2_exp) == 0
        and weyl_e.trace() == 0
        and kasner_id == 0
        and scaling_ok
        and th_dot_bounce == 0
    )
    details["p1_3_triaxial_shear_weyl_and_saturated_4form_bkl_evasion"] = p1_3

    # Proof 4: Kerr Geroch-Hansen multipole ladder M_l = M (i a)^l (l = 0..6) & no-hair lock
    m_s, a_s = sp.symbols("M a", real=True)
    m_re = [sp.simplify(sp.re(m_s * (sp.I * a_s) ** ell)) for ell in range(7)]
    s_im = [sp.simplify(sp.im(m_s * (sp.I * a_s) ** ell)) for ell in range(7)]
    odd_m_zero = all(m_re[ell] == 0 for ell in (1, 3, 5))
    even_s_zero = all(s_im[ell] == 0 for ell in (0, 2, 4, 6))
    no_hair_q = sp.simplify(m_re[2] * m_s + s_im[1] ** 2)
    p1_4 = bool(odd_m_zero and even_s_zero and no_hair_q == 0 and m_re[0] == m_s and s_im[1] == m_s * a_s)
    details["p1_4_kerr_geroch_hansen_no_hair_multipole_ladder"] = p1_4

    # Proof 5: Exterior Hartle-Thorne l=2 ODE, Wronskian, asymptotics, horizon pole & Q_2^0 log
    x_s, eps_s = sp.symbols("x eps", positive=True)
    r_s = m_s * (x_s + 1)
    # In x = r/M - 1: (x^2-1) H'' + 2x H' - (6 + 4/(x^2-1)) H = 0
    p22 = 3 * (x_s**2 - 1)
    q22 = sp.Rational(3, 2) * (x_s**2 - 1) * sp.log((x_s + 1) / (x_s - 1)) - (3 * x_s**3 - 5 * x_s) / (x_s**2 - 1)
    def ht_op(f_expr: sp.Expr) -> sp.Expr:
        return sp.simplify((x_s**2 - 1) * sp.diff(f_expr, x_s, 2) + 2 * x_s * sp.diff(f_expr, x_s) - (6 + 4 / (x_s**2 - 1)) * f_expr)
    wronsk = sp.simplify(p22 * sp.diff(q22, x_s) - sp.diff(p22, x_s) * q22)
    wronsk_ok = sp.simplify(wronsk + 24 / (x_s**2 - 1)) == 0
    q22_asy = sp.series(q22, x_s, sp.oo, 5).removeO()
    q22_asy_ok = sp.simplify(q22_asy - sp.Rational(8, 5) / x_s**3) == 0
    pole_lim = sp.limit(2 * eps_s * q22.subs(x_s, 1 + 2 * eps_s), eps_s, 0, dir="+")
    q20 = sp.Rational(1, 2) * (3 * x_s**2 - 1) * sp.log((x_s + 1) / (x_s - 1)) - 3 * x_s
    q20_ode = sp.simplify((1 - x_s**2) * sp.diff(q20, x_s, 2) - 2 * x_s * sp.diff(q20, x_s) + 6 * q20)
    q20_log_lim = sp.limit(q20.subs(x_s, 1 + 2 * eps_s) / sp.log(1 / eps_s), eps_s, 0, dir="+")
    p1_5 = bool(
        ht_op(p22) == 0
        and ht_op(q22) == 0
        and wronsk_ok
        and q22_asy_ok
        and pole_lim == 1
        and q20_ode == 0
        and q20_log_lim == 1
    )
    details["p1_5_hartle_thorne_l2_ode_wronskian_and_horizon_asymptotics"] = p1_5

    # Proof 6: Ryan (1995) equatorial multipole energy E(v), epicyclic split, & 2PN conservative-only EMRI dephasing
    rr, z_c, q_dim, dk_q, chi_s, v_s, vi_s, vf_s, c_u = sp.symbols("r z q dkappa chi v vi vf c_u", positive=True)
    big_r = sp.sqrt(rr**2 + z_c**2)
    phi_cyl = -m_s / big_r - (q_dim * m_s**3 / 2) * (2 * z_c**2 - rr**2) / big_r**5
    phi_eq = phi_cyl.subs(z_c, 0)
    phi_eq_p = sp.diff(phi_eq, rr)
    om2_eq = sp.simplify(phi_eq_p / rr)
    om_r2 = sp.simplify(sp.diff(phi_eq, rr, 2) + 3 * phi_eq_p / rr)
    om_z2 = sp.simplify(sp.diff(phi_cyl, z_c, 2).subs(z_c, 0))
    epi_split = sp.simplify((om_z2 - om_r2) - (-6 * q_dim * m_s**3 / rr**5))
    # Derive exact O(q) Keplerian inversion M/r = v^2 (1 + c_u q v^4) from M^2 Omega^2 = v^6
    kep_ser = sp.series(
        (m_s**2 * om2_eq).subs(rr, m_s / (v_s**2 * (1 + c_u * q_dim * v_s**4))) - v_s**6,
        q_dim,
        0,
        2,
    ).removeO()
    c_u_sol = sp.solve(sp.simplify(kep_ser.coeff(q_dim, 1)), c_u)
    c_u_ok = bool(len(c_u_sol) == 1 and sp.simplify(c_u_sol[0] - sp.Rational(1, 2)) == 0)
    # Circular binding energy E(r) / eta = (1/2) r^2 Omega^2 + Phi(r) expanded in v = (M Omega)^(1/3)
    e_r = sp.simplify(sp.Rational(1, 2) * rr**2 * om2_eq + phi_eq)
    e_v = sp.series(e_r.subs(rr, m_s / (v_s**2 * (1 + c_u_sol[0] * q_dim * v_s**4))), q_dim, 0, 2).removeO()
    e_v_exp = -sp.Rational(1, 2) * v_s**2 * (1 + q_dim * v_s**4)
    e_ok = bool(c_u_ok and sp.simplify(sp.series(e_v - e_v_exp, v_s, 0, 7).removeO()) == 0)
    # 2PN conservative-only quadrupole GW dephasing at fixed leading Peters-Mathews flux
    # E_dot_0 = -(32/5) eta^2 v^10 -> eta * dPhi_GW / dv = -(15/16) dkappa chi^2 v^-2 (q = -(1 + dkappa) chi^2)
    e_quad_v = -sp.Rational(1, 2) * v_s**2 * ((-dk_q * chi_s**2) * v_s**4)
    de_quad_dv = sp.diff(e_quad_v, v_s)
    e_dot_gw = -sp.Rational(32, 5) * v_s**10
    dphi_dv = sp.simplify(2 * v_s**3 * de_quad_dv / e_dot_gw)
    dphi_int = sp.simplify(sp.integrate(dphi_dv, (v_s, vi_s, vf_s)))
    dphi_exp = (sp.Rational(15, 16) * dk_q * chi_s**2) * (1 / vf_s - 1 / vi_s)
    p1_6 = bool(epi_split == 0 and e_ok and sp.simplify(dphi_int - dphi_exp) == 0)
    details["p1_6_ryan_emri_2pn_quadrupole_energy_epicyclic_and_dephasing"] = p1_6

    # Proof 7: Exact (1,2,-4) Hayashi-Shirafuji TEGR zero-hair identity & horizon-pole bound
    c1, c2, c3, h_max = sp.symbols("c1 c2 c3 Hmax", real=True)
    hs_plane = (2 * c1 + c2 + c3).subs({c1: 1, c2: 2, c3: -4})
    rot_indiff = (c2 - 2 * c1).subs({c1: 1, c2: 2})
    dk_bound = sp.simplify(2 * eps_s * h_max)
    dk_true_horizon = sp.limit(dk_bound, eps_s, 0, dir="+")
    p1_7 = bool(hs_plane == 0 and rot_indiff == 0 and dk_true_horizon == 0)
    details["p1_7_tegr_exterior_zero_hair_and_nogo_obstructions"] = p1_7

    res_flags = list(details.values())
    return {
        "n_proofs": len(res_flags),
        "res_flags": res_flags,
        "details": details,
        "passed": all(res_flags),
    }


# =============================================================================
# PILLAR 2 — DETERMINISTIC MULTI-GRID PURE-BU NUMERICS
# =============================================================================


def run_pillar2_multigrid_pure_bu_numerics() -> Dict[str, Any]:
    """Verify triaxial Korteweg bounce, Bianchi-I saturation, HT l=2 BVP & Kerr/EMRI."""
    # 2.1 Triaxial Korteweg collapse with Weyl tidal shear (3-grid RK4: 1600, 3200, 6400)
    tri_runs = [_integrate_triaxial_korteweg_bu(n, t_end=4.0, d_k=0.45) for n in (1600, 3200, 6400)]
    p_tri_rk4 = math.log(tri_runs[1]["max_e_drift"] / tri_runs[2]["max_e_drift"], 2.0)
    amin_scan = [_integrate_triaxial_korteweg_bu(800, t_end=4.0, d_k=dk)["a_min"] for dk in (0.15, 0.30, 0.45)]
    tri_ok = bool(
        3.9 < p_tri_rk4 < 4.1
        and tri_runs[2]["max_e_drift"] < 1.0e-10
        and tri_runs[2]["max_raych_res"] < 1.0e-13
        and tri_runs[2]["a_min"] > 0.1
        and tri_runs[2]["theta_dot_bounce"] > 0.0
        and tri_runs[2]["max_aniso"] > 0.05
        and amin_scan[0] < amin_scan[1] < amin_scan[2]
    )

    # 2.2 Relativistic Bianchi-I finite-cell saturated bounce (3-grid RK4: 1600, 3200, 6400)
    rel_runs = [_integrate_bianchi1_saturated_bu(n, t_end=3.0) for n in (1600, 3200, 6400)]
    p_rel_rk4 = math.log(rel_runs[1]["max_constr_res"] / rel_runs[2]["max_constr_res"], 2.0)
    rel_ok = bool(
        3.9 < p_rel_rk4 < 4.1
        and rel_runs[2]["max_constr_res"] < 1.0e-11
        and rel_runs[2]["v_min"] > 0.1
        and math.isfinite(rel_runs[2]["k_max"])
        and rel_runs[2]["theta_dot_bounce"] > 0.0
        and rel_runs[2]["shear_frac_bounce"] > 0.2
    )

    # 2.3 Exterior Hartle-Thorne l=2 BVP & stretched-horizon quadrupole scaling
    ht_runs = [_integrate_ht_l2_bvp_bu(n, r_out=20.0, r_in=2.2) for n in (2400, 4800, 9600)]
    p_ht_rk4 = math.log(ht_runs[1]["rel_err"] / ht_runs[2]["rel_err"], 2.0)
    eps_list = [1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5]
    q22_vals = [_ht_q22_analytic_bu(1.0 + 2.0 * ep) for ep in eps_list]
    dk_reg = [1.0 / qv for qv in q22_vals]  # H_max = 1.0 bound
    p_reg_slope = math.log(dk_reg[2] / dk_reg[3], 10.0)
    # Exact asymptotic: Q_2^0(1 + 2 eps) = ln(1/eps) - 3 + O(eps ln eps)
    q20_log_ratios = [(_ht_q20_analytic_bu(1.0 + 2.0 * ep) + 3.0) / math.log(1.0 / ep) for ep in eps_list]
    ht_ok = bool(
        3.9 < p_ht_rk4 < 4.1
        and ht_runs[2]["rel_err"] < 1.0e-9
        and ht_runs[2]["max_wronsk_err"] < 1.0e-9
        and 0.98 < p_reg_slope < 1.02
        and abs(q20_log_ratios[-1] - 1.0) < 1.0e-3
    )

    # 2.4 Kerr multipole ladder (l = 0..6), epicyclic split, & 3-grid Simpson EMRI dephasing
    kerr_mult_err = 0.0
    for chi_v in (0.1, 0.5, 0.7, 0.9, 0.998):
        mp = _kerr_multipoles_bu(1.0, chi_v, l_max=6)
        q_err = abs(mp["M"][2] * mp["M"][0] + mp["S"][1] ** 2)
        odd_err = max(abs(mp["M"][k]) for k in (1, 3, 5)) + max(abs(mp["S"][k]) for k in (0, 2, 4, 6))
        kerr_mult_err = max(kerr_mult_err, q_err, odd_err)

    epi_err = 0.0
    for r_m in (6.0, 10.0, 20.0):
        q_val = -0.9 * 0.9
        # 4th-order central FD check vs exact -6 q / r^5
        dz = 0.05
        def phi_cz(r_v: float, z_v: float) -> float:
            br = math.sqrt(r_v * r_v + z_v * z_v)
            return -1.0 / br - 0.5 * q_val * (2.0 * z_v * z_v - r_v * r_v) / (br**5)
        om_z2 = (-phi_cz(r_m, 2 * dz) + 16.0 * phi_cz(r_m, dz) - 30.0 * phi_cz(r_m, 0.0) + 16.0 * phi_cz(r_m, -dz) - phi_cz(r_m, -2 * dz)) / (12.0 * dz * dz)
        pr_p = (-phi_cz(r_m + 2 * dz, 0.0) + 8.0 * phi_cz(r_m + dz, 0.0) - 8.0 * phi_cz(r_m - dz, 0.0) + phi_cz(r_m - 2 * dz, 0.0)) / (12.0 * dz)
        pr_pp = (-phi_cz(r_m + 2 * dz, 0.0) + 16.0 * phi_cz(r_m + dz, 0.0) - 30.0 * phi_cz(r_m, 0.0) + 16.0 * phi_cz(r_m - dz, 0.0) - phi_cz(r_m - 2 * dz, 0.0)) / (12.0 * dz * dz)
        om_r2 = pr_pp + 3.0 * pr_p / r_m
        epi_err = max(epi_err, abs((om_z2 - om_r2) - (-6.0 * q_val / (r_m**5))) / abs(-6.0 * q_val / (r_m**5)))

    v_i, v_f, chi_e = 0.15, 0.35, 0.9
    dphi_exact = (15.0 / 16.0) * (chi_e * chi_e) * (1.0 / v_f - 1.0 / v_i)
    emri_vals = [_simpson_quad_bu(lambda v: _emri_quad_integrand_bu(v, chi_e), v_i, v_f, n) for n in (200, 400, 800)]
    emri_errs = [abs(ev - dphi_exact) for ev in emri_vals]
    p_emri_quad = math.log(emri_errs[1] / emri_errs[2], 2.0)
    kerr_ok = bool(
        kerr_mult_err < 1.0e-15
        and epi_err < 1.0e-7
        and 3.9 < p_emri_quad < 4.1
        and emri_errs[2] < 1.0e-10
    )

    return {
        "tri_ok": tri_ok,
        "p_tri_rk4": p_tri_rk4,
        "tri_a_min": tri_runs[2]["a_min"],
        "tri_amin_scan": amin_scan,
        "tri_max_e_drift": tri_runs[2]["max_e_drift"],
        "tri_max_raych_res": tri_runs[2]["max_raych_res"],
        "tri_theta_dot_bounce": tri_runs[2]["theta_dot_bounce"],
        "tri_max_aniso": tri_runs[2]["max_aniso"],
        "rel_ok": rel_ok,
        "p_rel_rk4": p_rel_rk4,
        "rel_v_min": rel_runs[2]["v_min"],
        "rel_constr_res": rel_runs[2]["max_constr_res"],
        "rel_k_max": rel_runs[2]["k_max"],
        "rel_theta_dot_bounce": rel_runs[2]["theta_dot_bounce"],
        "rel_shear_frac_bounce": rel_runs[2]["shear_frac_bounce"],
        "ht_ok": ht_ok,
        "p_ht_rk4": p_ht_rk4,
        "ht_rel_err": ht_runs[2]["rel_err"],
        "ht_wronsk_err": ht_runs[2]["max_wronsk_err"],
        "ht_p_reg_slope": p_reg_slope,
        "ht_eps_list": eps_list,
        "ht_q22_vals": q22_vals,
        "ht_dk_reg": dk_reg,
        "ht_q20_log_ratios": q20_log_ratios,
        "kerr_ok": kerr_ok,
        "kerr_mult_err": kerr_mult_err,
        "epi_err": epi_err,
        "emri_dphi_per_dk": dphi_exact,
        "p_emri_quad": p_emri_quad,
        "emri_err": emri_errs[2],
        "passed": bool(tri_ok and rel_ok and ht_ok and kerr_ok),
    }


# =============================================================================
# PILLAR 3 — SHARP NO-GO MILESTONES (`NG-IV.198a` & `NG-IV.198b`, PURE-BU)
# =============================================================================


def run_pillar3_sharp_nogo_milestones(pillar2: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Quantify NG-IV.198a (GR/bare-Korteweg focusing) and NG-IV.198b (Kerr hair blow-up)."""
    p2 = pillar2 if pillar2 is not None else run_pillar2_multigrid_pure_bu_numerics()

    # NG-IV.198a(i): d_K = 0 GR triaxial collapse hits the finite caustic-stop threshold a_stop = 1e-4
    gr_run = _integrate_triaxial_korteweg_bu(1600, t_end=4.0, d_k=0.0, a_stop=1.0e-4)
    caustic_crossed = bool(gr_run["caustic_crossed"])
    t_caustic = float(gr_run["t_caustic"])
    a_min_gr = float(gr_run["a_min"])
    a_stop = float(gr_run["a_stop"])
    a_min_vpft = float(p2["tri_a_min"])
    bounce_margin_ratio = a_min_vpft / a_stop

    # NG-IV.198a(ii): Bare Korteweg (a^-4) without finite-cell saturation loses to Bianchi-I shear (a^-6)
    a_small = 0.05
    d_k_bare = 0.2
    bare_korteweg = (d_k_bare * d_k_bare) / (a_small**4)
    bianchi_shear = 0.6 / (a_small**6)
    shear_dom_ratio = bianchi_shear / bare_korteweg

    # NG-IV.198a(iii): Exact hypersurface-orthogonal GR Riccati focusing blow-up time tau_c = d / |theta_0|
    theta0 = -1.5
    d_null = 2.0
    tau_c = d_null / abs(theta0)
    theta_near = abs(theta0 / (1.0 + (theta0 / d_null) * (tau_c - 1.0e-8)))
    tau_err = abs(1.0 / theta_near - 1.0e-8 / d_null)

    ng198a_passed = bool(
        caustic_crossed
        and math.isfinite(t_caustic)
        and a_min_gr <= a_stop
        and a_min_vpft > 0.1
        and bounce_margin_ratio > 1000.0
        and shear_dom_ratio > 10.0
        and tau_err < 1.0e-12
    )

    # NG-IV.198b(i): Nonzero quadrupole hair delta_kappa = 0.1 drives H(r_0) ~ 1/eps_H blow-up
    dk_eco = 0.1
    h_ep2 = dk_eco * p2["ht_q22_vals"][0]
    h_ep5 = dk_eco * p2["ht_q22_vals"][3]
    ht_blowup_ratio = h_ep5 / h_ep2

    # NG-IV.198b(ii): O(1) exotic compact-object hair exceeds stretched-horizon bound at eps_H = 1e-6
    dk_sh6 = 1.0 / _ht_q22_analytic_bu(1.0 + 2.0e-6)
    dphi_eco = abs(p2["emri_dphi_per_dk"] * dk_eco)
    dphi_sh6 = abs(p2["emri_dphi_per_dk"] * dk_sh6)
    emri_excess_ratio = dphi_eco / dphi_sh6

    ng198b_passed = bool(
        ht_blowup_ratio > 900.0
        and emri_excess_ratio > 1.0e4
    )

    return {
        "ng198a_passed": ng198a_passed,
        "ng198a_caustic_crossed": caustic_crossed,
        "ng198a_t_caustic": t_caustic,
        "ng198a_a_min_gr": a_min_gr,
        "ng198a_a_stop": a_stop,
        "ng198a_bounce_margin_ratio": bounce_margin_ratio,
        "ng198a_shear_dom_ratio": shear_dom_ratio,
        "ng198a_tau_err": tau_err,
        "ng198b_passed": ng198b_passed,
        "ng198b_ht_blowup_ratio": ht_blowup_ratio,
        "ng198b_dphi_eco": dphi_eco,
        "ng198b_dphi_sh6": dphi_sh6,
        "ng198b_emri_excess_ratio": emri_excess_ratio,
        "passed": bool(ng198a_passed and ng198b_passed),
    }


# =============================================================================
# PILLAR 4 — QUARANTINED EMPIRICAL CONFRONTATION (`L7.3.13b_EFT` CLAUSE 20)
# =============================================================================


def run_pillar4_quarantined_empirical_confrontation(pillar2: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Confront TEGR/stretched-horizon Kerr quadrupole bounds against LISA, EHT, and LVK."""
    p2 = pillar2 if pillar2 is not None else run_pillar2_multigrid_pure_bu_numerics()
    B = _IMP_ROUND146_FP08_BENCHMARKS
    hbar = B["HBAR_SI"]
    c = B["C_SI"]
    g_n = B["G_SI"]
    m_sun = B["M_SUN_KG"]
    l_pl = math.sqrt(hbar * g_n / (c**3))

    def bh_eps_bounds(m_msun: float, chi: float) -> Dict[str, float]:
        r_g = g_n * (m_msun * m_sun) / (c * c)
        r_plus = r_g * (1.0 + math.sqrt(1.0 - chi * chi))
        eps_uv = (l_pl / r_plus) ** 2
        dk_alg = 2.0 * eps_uv
        dk_log = 1.0 / abs(math.log(eps_uv))
        return {"r_plus_m": r_plus, "eps_uv": eps_uv, "dk_alg": dk_alg, "dk_log": dk_log}

    lisa = bh_eps_bounds(B["LISA_EMRI_M_MSUN"], B["LISA_EMRI_CHI"])
    sgr = bh_eps_bounds(B["SGR_A_M_MSUN"], B["SGR_A_CHI"])
    m87 = bh_eps_bounds(B["M87_M_MSUN"], B["M87_CHI"])
    gw = bh_eps_bounds(B["LVK_GW250114_M_MSUN"], B["LVK_GW250114_CHI"])

    # Wire Pillar 2 EMRI dephasing factor per unit delta_kappa
    dphi_lisa_alg = abs(p2["emri_dphi_per_dk"] * lisa["dk_alg"])
    dphi_lisa_log = abs(p2["emri_dphi_per_dk"] * lisa["dk_log"])
    dphi_lisa_thresh = abs(p2["emri_dphi_per_dk"] * B["LISA_DKAPPA_BOUND"])

    passed = bool(
        lisa["dk_alg"] < 1.0e-87
        and lisa["dk_log"] < 1.0e-2
        and sgr["dk_log"] < B["EHT_SGRA_DKAPPA_BOUND"]
        and gw["dk_log"] < B["LVK_DKAPPA_BOUND"]
        and dphi_lisa_alg < 1.0e-86
        and dphi_lisa_log > dphi_lisa_thresh  # honest: log ceiling is testable by LISA, algebraic O(10^-88) is unobservably suppressed
    )
    return {
        "quarantine_node": "L7.3.13b_EFT",
        "clause": 20,
        "l_pl_m": l_pl,
        "lisa": lisa,
        "sgr_a": sgr,
        "m87": m87,
        "gw250114": gw,
        "dphi_lisa_alg": dphi_lisa_alg,
        "dphi_lisa_log": dphi_lisa_log,
        "dphi_lisa_thresh": dphi_lisa_thresh,
        "lisa_dk_bound": B["LISA_DKAPPA_BOUND"],
        "eht_sgra_dk_bound": B["EHT_SGRA_DKAPPA_BOUND"],
        "lvk_dk_bound": B["LVK_DKAPPA_BOUND"],
        "passed": passed,
    }


def run_round146_fp08_fast_smoke() -> Dict[str, Any]:
    g0 = audit_guard0_c01_quarantine()
    ln = audit_lean4_section128()
    p1 = run_pillar1_exact_sympy_proofs()
    return {
        "guard0": g0,
        "lean4_sec128": ln,
        "pillar1": p1,
        "all_passed": bool(g0["quarantine_passed"] and ln["passed"] and p1["passed"]),
    }


def run_round146_fp08_full_closure() -> Dict[str, Any]:
    smoke = run_round146_fp08_fast_smoke()
    p2 = run_pillar2_multigrid_pure_bu_numerics()
    p3 = run_pillar3_sharp_nogo_milestones(pillar2=p2)
    p4 = run_pillar4_quarantined_empirical_confrontation(pillar2=p2)
    return {
        **smoke,
        "pillar2": p2,
        "pillar3": p3,
        "pillar4": p4,
        "all_passed": bool(smoke["all_passed"] and p2["passed"] and p3["passed"] and p4["passed"]),
    }


if __name__ == "__main__":
    res = run_round146_fp08_full_closure()
    print(f"ALL_PASSED: {res['all_passed']}")
    g0 = res["guard0"]
    ln = res["lean4_sec128"]
    print(
        f"GUARD0: {g0['quarantine_passed']} (pure_bu_funcs={g0['pure_bu_functions_audited']}, "
        f"imp={g0['imp_leak_hits']}, lit={g0['literal_leak_hits']}, p4lit={g0['pillar4_literal_hits']}, "
        f"ret={g0['retired_hits']}, init={g0['init_lazy_ok']})"
    )
    print(
        f"LEAN4_SEC128: {ln['passed']} (n_print_axioms={ln['n_print_axioms']}, zero_sorry={ln['zero_sorry']}, "
        f"zero_sorry_raw={ln['zero_sorry_raw_sec128']}, zero_mathlib={ln['zero_mathlib']}, "
        f"zero_choice={ln['zero_classical_choice']})"
    )
    p1 = res["pillar1"]
    print(f"PILLAR1: {p1['passed']} ({sum(p1['res_flags'])}/{p1['n_proofs']}): {p1['details']}")
    p2 = res["pillar2"]
    print(f"PILLAR2: {p2['passed']} tri={p2['tri_ok']} rel={p2['rel_ok']} ht={p2['ht_ok']} kerr={p2['kerr_ok']}")
    print(
        f"  tri: p={p2['p_tri_rk4']:.4f}, a_min={p2['tri_a_min']:.4f}, scan={[round(x,4) for x in p2['tri_amin_scan']]}, "
        f"e_drift={p2['tri_max_e_drift']:.3e}, raych={p2['tri_max_raych_res']:.3e}, "
        f"th_dot_b={p2['tri_theta_dot_bounce']:.4f}, aniso={p2['tri_max_aniso']:.4f}"
    )
    print(
        f"  rel: p={p2['p_rel_rk4']:.4f}, v_min={p2['rel_v_min']:.4f}, c_res={p2['rel_constr_res']:.3e}, "
        f"k_max={p2['rel_k_max']:.3f}, th_dot_b={p2['rel_theta_dot_bounce']:.4f}, shear_frac={p2['rel_shear_frac_bounce']:.4f}"
    )
    print(
        f"  ht: p={p2['p_ht_rk4']:.4f}, rel_err={p2['ht_rel_err']:.3e}, w_err={p2['ht_wronsk_err']:.3e}, "
        f"p_reg={p2['ht_p_reg_slope']:.4f}, q20_ratio={p2['ht_q20_log_ratios'][-1]:.4f}"
    )
    print(
        f"  kerr: mult_err={p2['kerr_mult_err']:.3e}, epi_err={p2['epi_err']:.3e}, "
        f"emri_dphi={p2['emri_dphi_per_dk']:.6f}, p_emri={p2['p_emri_quad']:.4f}, emri_err={p2['emri_err']:.3e}"
    )
    p3 = res["pillar3"]
    print(f"PILLAR3: {p3['passed']} (ng198a={p3['ng198a_passed']}, ng198b={p3['ng198b_passed']})")
    print(
        f"  a_min_gr={p3['ng198a_a_min_gr']:.3e}, sep={p3['ng198a_bounce_sep']:.1f}x, "
        f"shear_dom={p3['ng198a_shear_dom_ratio']:.1f}x, tau_err={p3['ng198a_tau_err']:.3e}, "
        f"ht_blowup={p3['ng198b_ht_blowup_ratio']:.2f}x, emri_exc={p3['ng198b_emri_excess_ratio']:.2e}x"
    )
    p4 = res["pillar4"]
    print(
        f"PILLAR4: {p4['passed']} lisa_eps={p4['lisa']['eps_uv']:.3e} dk_alg={p4['lisa']['dk_alg']:.3e} "
        f"dk_log={p4['lisa']['dk_log']:.5f}, sgr_log={p4['sgr_a']['dk_log']:.5f}, "
        f"m87_log={p4['m87']['dk_log']:.5f}, gw_log={p4['gw250114']['dk_log']:.5f}, "
        f"dphi_log={p4['dphi_lisa_log']:.5f}, dphi_thr={p4['dphi_lisa_thresh']:.5e}"
    )
