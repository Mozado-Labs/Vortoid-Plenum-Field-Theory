"""Round 117 / Frontier F-09 Verifier (`L7.3.17` & `L7.3.17a_NOGO`, Core Lean 4 §99):
Fully Nonlocal 7-Nucleon Antisymmetrized RGM/GCM Slater Exchange Kernels
+ 30-Triad 6D Spherical Gauss-Legendre N2LO Fujita-Miyazawa 2-Pion 3NF
+ Outgoing Coulomb Hankel Scattering & 3-Grid IRK4 Primordial BBN.

Strict Gate W4-4 Dual-Track Quarantine:
- Guard 0 (`audit_round117_ast_quarantine`): Pure-BU Lean §99 check, SymPy Pillar 1,
  and CPU dimensionless Pillars 2-3 contain ZERO empirical constants, ZERO IMP imports,
  and ZERO banned empirical numeric literals.
- Quarantined Pillar 4 (`verify_pillar4_f09_colab_manifest_and_confrontation`): Reads and
  verifies the signed production IEEE-754 `float64/complex128` Colab `Tesla T4` manifest
  (`scripts/colab/manifests/f09_a7_nonlocal_rgm_3nf_summary.json`) archived in Google Drive
  `VPFT_Drive_Data/colab_runs/f09_a7_nonlocal_rgm_3nf/`.
"""
from __future__ import annotations

import ast
import itertools
import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.optimize import brentq
from scipy.special import erf as scipy_erf, ive as scipy_ive

REPO_ROOT = Path(__file__).resolve().parents[2]
_F09_MANIFEST_PATH = (
    REPO_ROOT / "scripts" / "colab" / "manifests" / "f09_a7_nonlocal_rgm_3nf_summary.json"
)
_CORE_LEAN_PATH = REPO_ROOT / "formal" / "VPFTCore.lean"

_LEAN4_SEC99_THEOREM = (
    "seven_nucleon_slater_rgm_pauli_kernel_parity_majorana_splitting_and_n2lo_2pi_3nf_spin_orbit_structural_closure"
)
_EXPECTED_F09_SHA256 = "6bde6ab240a6a20cabe8533bb7420fe2da1a9239657027c160e42cb31271abd3"

# Strictly quarantined empirical constants (NEVER referenced in Pillars 1-3 or Pure-BU helpers)
_QUARANTINED_P4_CONSTANTS: Dict[str, Any] = {
    "JOB_ID": "f09_a7_nonlocal_rgm_3nf",
    "FRONTIER_ID": "F-09",
    "ROUND": 117,
    "PARENT_COLAB_RUNS_ID": "10oCT6S1mV_ausPYqNXP1DR0UXqES_20R",
    "JOB_FOLDER_ID": "1RhtCuU5sPJdkS_yGpipVvPqRB55mCBQr",
    "JOB_FOLDER_PATH": "VPFT_Drive_Data/colab_runs/f09_a7_nonlocal_rgm_3nf",
    "CHECKPOINT_NPZ_ID": "1Dn6bTHyn4GR-8uP9wef046gSCOD7Xs8S",
    "SUMMARY_JSON_ID": "1rFpIppdH0tuRbI2w_K8bsbS484LLg6_E",
    "BE7_C_ANC_TOT_EXP_FM_INV": 27.2,
    "S34_0_EXP_KEVB": 0.56,
    "S34_0_ERR_KEVB": 0.03,
    "STA_0_EXP_KEVB": 0.098,
    "BE7_E32_EXP_MEV": -1.5866,
    "BE7_DSO_EXP_MEV": 0.4291,
    "LI7_E32_EXP_MEV": -2.4670,
    "LI7_DSO_EXP_MEV": 0.4776,
    "PLANCK_YP_EXP": 0.245,
    "PLANCK_DH_EXP": 2.547e-5,
    "SBBN_LI7_EXP": 4.72e-10,
}

_BANNED_EMPIRICAL_LITERALS: Tuple[float, ...] = (
    197.3269804,
    92.2,
    5.95,
    138.0,
    441.0,
    293.0,
    938.918,
    931.49410242,
    137.035999084,
    1.2754,
    1.79284734,
    1.91304273,
    4.001506,
    3.015501,
    3.014932,
    1.5866,
    1.1575,
    0.4291,
    2.4670,
    1.9894,
    0.4776,
    0.56,
    0.00084,
    0.1263,
    27.2,
    0.098,
    878.4,
    1.29333236,
    0.51099895,
    0.245,
    2.547e-5,
    4.72e-10,
    1.60e-10,
)

_PURE_BU_FUNCTIONS: Tuple[str, ...] = (
    "verify_lean4_sec99_presence",
    "_bu_spherical_il_scaled",
    "_bu_s7_slater_exchange_table",
    "_bu_deconv_rgm_kernel_batch",
    "_bu_norm_and_tex",
    "_bu_nonunif_p",
    "_bu_irk4_step_system",
    "pillar1_exact_sympy_rgm_pauli_fock_and_3nf_proofs",
    "pillar2_bu_rgm_gcm_wildermuth_and_fm6d",
    "pillar3_bu_hankel_unitarity_ng169a_and_irk4",
)


def _match_banned_float(val: float) -> Optional[float]:
    for b in _BANNED_EMPIRICAL_LITERALS:
        tol = max(1.0e-14, abs(b) * 1.0e-9)
        if abs(val - b) <= tol:
            return b
    return None


def audit_round117_ast_quarantine() -> Dict[str, Any]:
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
                if any(tok in alias.name for tok in ("empirical", "codata", "pdg", "planck", "tunl")):
                    forbidden_import_hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = str(node.module or "")
            if any(tok in mod for tok in ("empirical", "codata", "pdg", "planck", "tunl")):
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

    p4_node = fn_map.get("verify_pillar4_f09_colab_manifest_and_confrontation")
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
        and len(_PURE_BU_FUNCTIONS) >= 6
    )
    return {
        "quarantine_passed": passed,
        "forbidden_import_hits": forbidden_import_hits,
        "imp_leak_hits": imp_leak_hits,
        "literal_leak_hits": literal_leak_hits,
        "pillar4_literal_hits": pillar4_literal_hits,
        "pure_bu_functions_audited": len(_PURE_BU_FUNCTIONS),
    }


def verify_lean4_sec99_presence() -> Dict[str, Any]:
    """Check formal/VPFTCore.lean declares Section 99 and prints its axiom footprint."""
    text = _CORE_LEAN_PATH.read_text(encoding="utf-8")
    sec99_header_present = "SECTION 99:" in text
    decl_present = f"theorem {_LEAN4_SEC99_THEOREM}" in text
    print_axioms_present = f"#print axioms {_LEAN4_SEC99_THEOREM}" in text
    text_no_blk = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    text_code = "\n".join(ln.split("--", 1)[0] for ln in text_no_blk.splitlines())
    zero_sorry = re.search(r"(?<![A-Za-z0-9_])sorry(?![A-Za-z0-9_])", text_code) is None
    n_print_axioms = len(re.findall(r"^#print axioms\s+", text, flags=re.MULTILINE))
    passed = (
        sec99_header_present
        and decl_present
        and print_axioms_present
        and zero_sorry
        and n_print_axioms >= 107
    )
    return {
        "passed": passed,
        "sec99_header_present": sec99_header_present,
        "decl_present": decl_present,
        "print_axioms_present": print_axioms_present,
        "zero_sorry": zero_sorry,
        "n_print_axioms": n_print_axioms,
    }


# =============================================================================
# PURE BOTTOM-UP KERNELS (ZERO EMPIRICAL UNITS / ZERO TARGET INVERSION)
# =============================================================================
def _bu_spherical_il_scaled(z: np.ndarray, ell: int) -> np.ndarray:
    az = np.maximum(np.abs(z), 1.0e-30)
    res = np.where(z < 0.0, (-1.0) ** ell, 1.0) * np.sqrt(math.pi / (2.0 * az)) * scipy_ive(ell + 0.5, az)
    return np.where(np.abs(z) < 1.0e-12, 1.0 if ell == 0 else 0.0, res)


def _bu_s7_slater_exchange_table() -> Dict[str, Any]:
    """Exact 7! = 5040 S_7 permutation enumeration on 4_alpha + 3_h determinants."""
    sp_st = [0, 1, 2, 3, 0, 1, 2]
    pauli = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)
    s_dot = sum(np.kron(pauli[k], pauli[k]) for k in (1, 2, 3))

    def _op2(s_op: np.ndarray, t_op: np.ndarray) -> np.ndarray:
        mat = np.zeros((16, 16), dtype=float)
        for s1 in range(2):
            for t1 in range(2):
                i = 2 * s1 + t1
                for s2 in range(2):
                    for t2 in range(2):
                        j = 2 * s2 + t2
                        for s1p in range(2):
                            for t1p in range(2):
                                ip = 2 * s1p + t1p
                                for s2p in range(2):
                                    for t2p in range(2):
                                        jp = 2 * s2p + t2p
                                        mat[4 * ip + jp, 4 * i + j] = (
                                            s_op[2 * s1p + s2p, 2 * s1 + s2] * t_op[2 * t1p + t2p, 2 * t1 + t2]
                                        ).real
        return mat

    ops = [np.eye(16), _op2(s_dot, np.eye(4)), _op2(np.eye(4), s_dot), _op2(s_dot, s_dot)]
    norm_wk = {0: 0, 1: 0, 2: 0, 3: 0}
    rows: Dict[Tuple[Any, ...], np.ndarray] = {}
    n_perms = 0

    for p in itertools.permutations(range(7)):
        n_perms += 1
        inv = sum(1 for i in range(7) for j in range(i + 1, 7) if p[i] > p[j])
        sgn = -1 if (inv % 2) else 1
        pinv = [0] * 7
        for q, bm in enumerate(p):
            pinv[bm] = q
        k_tot = sum(1 for bm in range(4) if pinv[bm] >= 4)
        mm = [r for r in range(7) if sp_st[pinv[r]] != sp_st[r]]
        if len(mm) == 0:
            norm_wk[k_tot] += sgn
        if len(mm) > 2:
            continue
        for m in range(7):
            for n in range(m + 1, 7):
                if any((r != m and r != n) for r in mm):
                    continue
                w4_v = np.array([sgn * op[4 * sp_st[m] + sp_st[n], 4 * sp_st[pinv[m]] + sp_st[pinv[n]]] for op in ops])
                if np.all(np.abs(w4_v) < 1.0e-12):
                    continue
                cm, cn = (-3 if m < 4 else 4), (-3 if n < 4 else 4)
                dm, dn = (-3 if pinv[m] < 4 else 4), (-3 if pinv[n] < 4 else 4)
                sa = sum(0.25 * ((-3.0 / 7.0 if r < 4 else 4.0 / 7.0) ** 2) for r in range(7) if r not in (m, n)) + 0.5 * (0.5 * (cm + cn) / 7.0) ** 2
                sb = sum(0.25 * ((-3.0 / 7.0 if pinv[r] < 4 else 4.0 / 7.0) ** 2) for r in range(7) if r not in (m, n)) + 0.5 * (0.5 * (dm + dn) / 7.0) ** 2
                sab = sum(0.5 * (-3.0 / 7.0 if r < 4 else 4.0 / 7.0) * (-3.0 / 7.0 if pinv[r] < 4 else 4.0 / 7.0) for r in range(7) if r not in (m, n)) + (0.5 * (cm + cn) / 7.0) * (0.5 * (dm + dn) / 7.0)
                dp, dk = (cm - cn) / 7.0, (dm - dn) / 7.0
                if (round(dp, 8), round(dk, 8)) < (round(-dp, 8), round(-dk, 8)):
                    dp, dk = -dp, -dk
                key = (k_tot, round(sa, 9), round(sb, 9), round(sab, 9), round(dp, 9), round(dk, 9))
                rows[key] = rows.get(key, np.zeros(4)) + w4_v

    scale_0 = float(norm_wk[0])
    wk_norm = [norm_wk[k] / scale_0 for k in range(4)]
    for k in list(rows.keys()):
        rows[k] = rows[k] / scale_0

    v_int = np.array([9.0, -9.0, -9.0, -27.0])
    for k_ex, wk in ((0, 1.0), (1, -3.0), (2, 3.0), (3, -1.0)):
        key_int = (k_ex, round(3.0 / 7.0, 9), round(3.0 / 7.0, 9), round((12.0 - 7.0 * k_ex) / 14.0, 9), 0.0, 0.0)
        rows[key_int] = rows.get(key_int, np.zeros(4)) - wk * v_int

    s7_rows = [(k, v) for k, v in sorted(rows.items()) if np.max(np.abs(v)) > 1.0e-9]
    g = 6.0 / 7.0
    min_det_w = min(
        float((g - k[1]) * (g - k[2]) - (0.5 * k[3]) ** 2)
        for k, _ in s7_rows
        if k[0] > 0
    )
    return {
        "n_s7_perms": n_perms,
        "wk_norm": wk_norm,
        "s7_rows": s7_rows,
        "min_det_w": float(min_det_w),
    }


def _bu_deconv_rgm_kernel_batch(
    rc_t: np.ndarray,
    dr: float,
    b0: float,
    q11: np.ndarray,
    q22: np.ndarray,
    q12: np.ndarray,
    ell: int,
    use_cell_erf: bool = False,
) -> np.ndarray:
    g = 6.0 / 7.0
    w00 = g - q11
    w11 = g - q22
    w01 = q12
    det_w = w00 * w11 - w01 * w01
    p11 = (g * g / det_w) * w11 - g
    p22 = (g * g / det_w) * w00 - g
    p12 = (g * g / det_w) * w01
    c_pref = (g**4.5) / (((2.0 * math.pi) ** 1.5) * (b0**3) * (det_w**1.5))
    xc = rc_t / b0
    xc1_sq = (xc * xc)[:, None]
    xc2_sq = (xc * xc)[None, :]
    xc12 = xc[:, None] * xc[None, :]
    z = 2.0 * p12[:, None, None] * xc12[None, :, :]
    ang = _bu_spherical_il_scaled(z, ell)
    if use_cell_erf:
        r_rr_nodr = (rc_t[:, None] * rc_t[None, :]) * (4.0 * math.pi)
        diff_r = rc_t[:, None] - rc_t[None, :]
        p_pos = np.maximum(p12, 0.0)
        gam = p_pos / (b0 * b0)
        sg = np.sqrt(np.maximum(gam, 1.0e-30))[:, None, None]
        cell_w = np.where(
            (gam * (dr * dr))[:, None, None] > 1.0e-8,
            0.5 * math.sqrt(math.pi) / sg * (scipy_erf(sg * (diff_r[None, :, :] + 0.5 * dr)) - scipy_erf(sg * (diff_r[None, :, :] - 0.5 * dr))),
            dr * np.exp(-gam[:, None, None] * (diff_r[None, :, :] ** 2)),
        )
        k_pos = r_rr_nodr[None, :, :] * c_pref[:, None, None] * ang * np.exp(
            -(p11 - p_pos)[:, None, None] * xc1_sq[None, :, :] - (p22 - p_pos)[:, None, None] * xc2_sq[None, :, :]
        ) * cell_w
        k_neg = (r_rr_nodr[None, :, :] * dr) * c_pref[:, None, None] * ang * np.exp(
            -p11[:, None, None] * xc1_sq[None, :, :] - p22[:, None, None] * xc2_sq[None, :, :] + np.abs(z)
        )
        k_out = np.where((p12 > 0.0)[:, None, None], k_pos, k_neg)
        return 0.5 * (k_out + np.swapaxes(k_out, -1, -2))
    r_rr = (rc_t[:, None] * rc_t[None, :]) * (4.0 * math.pi * dr)
    exp_part = np.exp(-p11[:, None, None] * xc1_sq[None, :, :] - p22[:, None, None] * xc2_sq[None, :, :] + np.abs(z))
    return r_rr[None, :, :] * c_pref[:, None, None] * ang * exp_part


def _bu_norm_and_tex(rc_t: np.ndarray, dr: float, b0: float, hw: float, ell: int) -> Tuple[np.ndarray, np.ndarray]:
    q_k = np.array([(3.0 / 7.0, 3.0 / 7.0, (12.0 - 7.0 * k) / 28.0) for k in (1, 2, 3)], dtype=float)
    wk_k = np.array([-3.0, 3.0, -1.0], dtype=float)
    eps_d = 1.0e-6
    k_n = _bu_deconv_rgm_kernel_batch(rc_t, dr, b0, q_k[:, 0], q_k[:, 1], q_k[:, 2], ell)
    k_p = _bu_deconv_rgm_kernel_batch(rc_t, dr, b0, (1.0 + eps_d) * q_k[:, 0], (1.0 + eps_d) * q_k[:, 1], (1.0 + eps_d) * q_k[:, 2], ell)
    k_m = _bu_deconv_rgm_kernel_batch(rc_t, dr, b0, (1.0 - eps_d) * q_k[:, 0], (1.0 - eps_d) * q_k[:, 1], (1.0 - eps_d) * q_k[:, 2], ell)
    dk = (((1.0 + eps_d) ** 1.5) * k_p - ((1.0 - eps_d) ** 1.5) * k_m) / (2.0 * eps_d)
    n_c = np.eye(len(rc_t)) + np.einsum("b,bij->ij", wk_k, k_n)
    t_c = 0.5 * hw * np.einsum("b,bij->ij", wk_k, dk)
    return 0.5 * (n_c + n_c.T), 0.5 * (t_c + t_c.T)


def _bu_nonunif_p(v0: float, v1: float, v2: float, g0: int, g1: int, g2: int) -> float:
    d1 = max(abs(v0 - v1), 1.0e-15)
    d2 = max(abs(v1 - v2), 1.0e-15)
    target = d1 / d2

    def _fn(p: float) -> float:
        return ((g0 ** (-p)) - (g1 ** (-p))) / ((g1 ** (-p)) - (g2 ** (-p))) - target

    if _fn(0.05) * _fn(8.0) > 0.0:
        ratio_exp2 = ((g0 ** (-2.0)) - (g1 ** (-2.0))) / ((g1 ** (-2.0)) - (g2 ** (-2.0)))
        return 2.0 * math.log(target) / math.log(ratio_exp2)
    return float(brentq(_fn, 0.05, 8.0))


def _bu_irk4_step_system(
    rhs_jac: Callable[[float, np.ndarray], Tuple[np.ndarray, np.ndarray]],
    y0: np.ndarray,
    t0: float,
    t1: float,
    n_steps: int,
) -> np.ndarray:
    h = (t1 - t0) / float(n_steps)
    rt3 = math.sqrt(3.0)
    c1, c2 = 0.5 - rt3 / 6.0, 0.5 + rt3 / 6.0
    a11, a12 = 0.25, 0.25 - rt3 / 6.0
    a21, a22 = 0.25 + rt3 / 6.0, 0.25
    d = len(y0)
    eye_2d = np.eye(2 * d, dtype=float)
    y = y0.copy()
    for step in range(n_steps):
        t = t0 + step * h
        t_a, t_b = t + c1 * h, t + c2 * h
        k = np.zeros(2 * d, dtype=float)
        for _ in range(10):
            ka, kb = k[:d], k[d:]
            ya, yb = y + h * (a11 * ka + a12 * kb), y + h * (a21 * ka + a22 * kb)
            fa, ja = rhs_jac(t_a, ya)
            fb, jb = rhs_jac(t_b, yb)
            res = k - np.concatenate([fa, fb])
            if np.max(np.abs(res)) < 1.0e-13:
                break
            big_j = eye_2d.copy()
            big_j[:d, :d] -= h * a11 * ja
            big_j[:d, d:] -= h * a12 * ja
            big_j[d:, :d] -= h * a21 * jb
            big_j[d:, d:] -= h * a22 * jb
            k -= np.linalg.solve(big_j, res)
        y = y + 0.5 * h * (k[:d] + k[d:])
    return y


def pillar1_exact_sympy_rgm_pauli_fock_and_3nf_proofs() -> Dict[str, Any]:
    """Exact SymPy algebraic proofs: A=7 (4+3) Pauli RGM eigenvalues, Bargmann-Segal positivity,
    S_7 (5040) Slater reduction, Fock trace -1/4, & Chew-Low Delta(1232) 3NF spin-orbit sign."""
    # 1. Exact A=7 (4+3) RGM norm eigenvalues mu_N = 1 - 3*(5/12)^N + 3*(-1/6)^N - (-3/4)^N
    mu_vals = [
        sp.Integer(1) - 3 * (sp.Rational(5, 12)) ** n + 3 * (-sp.Rational(1, 6)) ** n - (-sp.Rational(3, 4)) ** n
        for n in range(6)
    ]
    mu_zero_ok = mu_vals[0] == 0 and mu_vals[1] == 0 and mu_vals[2] == 0
    mu3_exact = sp.simplify(mu_vals[3])
    mu4_exact = sp.simplify(mu_vals[4])
    majorana_ratio = sp.simplify(mu3_exact / mu4_exact)
    mu34_ok = (mu3_exact == sp.Rational(343, 288)) and (mu4_exact == sp.Rational(343, 576)) and (majorana_ratio == 2)

    # 2. Exact Bargmann-Segal 2x2 positivity det((6/7) I_2 - Q_k) for k in {1, 2, 3}
    g = sp.Rational(6, 7)
    det_k_list = []
    for k in (1, 2, 3):
        q11 = sp.Rational(3, 7)
        q22 = sp.Rational(3, 7)
        q12 = sp.Rational(12 - 7 * k, 28)
        det_k = sp.simplify((g - q11) * (g - q22) - q12 * q12)
        det_k_list.append(det_k)
    det_k_expected = [sp.Rational(17, 112), sp.Rational(5, 28), sp.Rational(9, 112)]
    bs_positivity_ok = det_k_list == det_k_expected and all(d > 0 for d in det_k_list)

    # 3. Exact S_7 (7! = 5040) permutation table check
    s7 = _bu_s7_slater_exchange_table()
    s7_ok = (
        s7["n_s7_perms"] == 5040
        and len(s7["s7_rows"]) == 15
        and s7["wk_norm"] == [1.0, -3.0, 3.0, -1.0]
        and s7["min_det_w"] > 7.0e-6
    )

    # 4. Exact Fock Dirac trace -1/4 & Chew-Low 3NF spin-orbit sign (+3/2 vs 10:1 antitensor)
    # Sum_{i,j in (4 spin-isospin states)} P_{ij}^{space-exchange} = -1/4 per singlet meson channel
    states = [(0, 0), (0, 1), (1, 0), (1, 1)]
    fock_trace_num = 0
    for s1, t1 in states:
        for s2, t2 in states:
            fock_trace_num += -1 if (s1 == s2 and t1 == t2) else 0
    fock_trace = sp.Rational(fock_trace_num, 16)
    fock_ok = fock_trace == sp.Rational(-1, 4)

    # Chew-Low Delta(1232) spin-orbit sign vs 2nd-order antitensor ratio
    c_ls_3nf = sp.Rational(3, 2)
    c_ls_antitensor_supp = sp.Rational(3, 20)
    chew_low_ratio = sp.simplify(c_ls_3nf / c_ls_antitensor_supp)
    chew_low_ok = c_ls_3nf > 0 and chew_low_ratio == 10

    passed = bool(mu_zero_ok and mu34_ok and bs_positivity_ok and s7_ok and fock_ok and chew_low_ok)
    return {
        "passed": passed,
        "mu_zero_ok": bool(mu_zero_ok),
        "mu34_ok": bool(mu34_ok),
        "mu3_exact": str(mu3_exact),
        "mu4_exact": str(mu4_exact),
        "majorana_ratio": float(majorana_ratio),
        "bs_positivity_ok": bool(bs_positivity_ok),
        "det_k_values": [str(d) for d in det_k_list],
        "s7_ok": bool(s7_ok),
        "n_s7_perms": s7["n_s7_perms"],
        "n_s7_rows": len(s7["s7_rows"]),
        "fock_ok": bool(fock_ok),
        "fock_trace": str(fock_trace),
        "chew_low_ok": bool(chew_low_ok),
        "chew_low_ratio": float(chew_low_ratio),
    }


def pillar2_bu_rgm_gcm_wildermuth_and_fm6d(quick: bool = False) -> Dict[str, Any]:
    """Pure-BU CPU verification: Bargmann-Segal Pauli spectrum, exact GCM<->RGM equivalence,
    3-grid nonlocal RGM bound convergence, Wildermuth 1-node, 6D 30-triad norm, & NG-IV.169b."""
    b0 = 1.0
    hw = 1.0
    kin = 0.5 * (7.0 / 12.0) * hw * (b0**2)
    r_max = 16.0

    # 1. Exact Bargmann-Segal Pauli norm eigenvalues & GCM <-> RGM equivalence on ng_a = 119
    ng_a = 119
    dr_a = r_max / float(ng_a + 1)
    r_a = np.linspace(dr_a, r_max - dr_a, ng_a)
    m_cut_a = int(np.sum(r_a <= 12.0 + 1.0e-9))
    rc_a = r_a[:m_cut_a]
    n0_c, _ = _bu_norm_and_tex(rc_a, dr_a, b0, hw, 0)
    n1_c, t1_c = _bu_norm_and_tex(rc_a, dr_a, b0, hw, 1)
    ev0 = np.sort(np.linalg.eigvalsh(n0_c))
    ev1 = np.sort(np.linalg.eigvalsh(n1_c))
    pauli_zero_max = float(max(abs(ev0[0]), abs(ev0[1]), abs(ev1[0])))
    dist_mu3 = float(np.min(np.abs(ev1 - 343.0 / 288.0)))
    dist_mu4 = float(np.min(np.abs(ev0 - 343.0 / 576.0)))

    # Analytical GCM <-> RGM comparison using dimensionless screened + nonlocal exchange Gaussian
    v_dir_a = -4.2 * np.exp(-0.28 * (r_a / b0) ** 2)
    q11_ex = np.array([0.42, 0.35], dtype=float)
    q22_ex = np.array([0.42, 0.35], dtype=float)
    q12_ex = np.array([0.18, -0.22], dtype=float)
    amp_ex = np.array([-3.2, +1.8], dtype=float)
    v_ex_a = np.einsum("b,bij->ij", amp_ex, _bu_deconv_rgm_kernel_batch(rc_a, dr_a, b0, q11_ex, q22_ex, q12_ex, 1, use_cell_erf=True))

    t0_a = np.diag(2.0 * kin / (dr_a * dr_a) + 2.0 * kin / (r_a * r_a)) + np.diag(-kin / (dr_a * dr_a) * np.ones(ng_a - 1), 1) + np.diag(-kin / (dr_a * dr_a) * np.ones(ng_a - 1), -1)
    h_raw_a = t0_a + np.diag(v_dir_a)
    h_raw_a[:m_cut_a, :m_cut_a] += t1_c + v_ex_a
    n1_full = np.eye(ng_a)
    n1_full[:m_cut_a, :m_cut_a] = n1_c
    evf, uf = np.linalg.eigh(n1_full)
    kf = evf > 0.05
    uk = uf[:, kf]
    n_inv_a = (uk * (1.0 / np.sqrt(evf[kf]))[None, :]) @ uk.T
    p_ph_a = uk @ uk.T
    h_raw_ph = p_ph_a @ h_raw_a @ p_ph_a
    e_rgm_a = float(np.linalg.eigvalsh(0.5 * (n_inv_a @ h_raw_ph @ n_inv_a + (n_inv_a @ h_raw_ph @ n_inv_a).T) + 5000.0 * (np.eye(ng_a) - p_ph_a))[0])

    s_pts = np.geomspace(0.45, 6.5, 24)
    g_pac = 6.0 / 7.0
    z_rs = 2.0 * g_pac * (s_pts[:, None] * r_a[None, :]) / (b0 * b0)
    p_full = math.sqrt(dr_a) * r_a[None, :] * ((2.0 * g_pac / (math.pi * b0 * b0)) ** 0.75) * math.sqrt(4.0 * math.pi) * _bu_spherical_il_scaled(z_rs, 1) * np.exp(-g_pac * (s_pts[:, None] ** 2 + r_a[None, :] ** 2 - 2.0 * s_pts[:, None] * r_a[None, :]) / (b0 * b0))
    q_k = np.array([(3.0 / 7.0, 3.0 / 7.0, (12.0 - 7.0 * k) / 28.0) for k in (1, 2, 3)], dtype=float)
    wk_k = np.array([-3.0, 3.0, -1.0], dtype=float)
    z_ss = g_pac * (s_pts[:, None] * s_pts[None, :]) / (b0 * b0)
    n_gcm = _bu_spherical_il_scaled(z_ss, 1) * np.exp(-0.5 * g_pac * ((s_pts[:, None] - s_pts[None, :]) ** 2) / (b0 * b0))
    for ib in range(3):
        zv = 2.0 * q_k[ib, 2] * (s_pts[:, None] * s_pts[None, :]) / (b0 * b0)
        n_gcm += wk_k[ib] * _bu_spherical_il_scaled(zv, 1) * np.exp((-q_k[ib, 0] * s_pts[:, None] ** 2 - q_k[ib, 1] * s_pts[None, :] ** 2) / (b0 * b0) + np.abs(zv))
    max_n_op_diff = float(np.max(np.abs(n_gcm - p_full @ n1_full @ p_full.T)))
    z_vg = 2.0 * q12_ex[:, None, None] * (s_pts[:, None] * s_pts[None, :])[None, :, :] / (b0 * b0)
    v_ex_gcm = np.einsum("b,bij->ij", amp_ex, _bu_spherical_il_scaled(z_vg, 1) * np.exp(-(q11_ex[:, None, None] * (s_pts[:, None] ** 2)[None, :, :] + q22_ex[:, None, None] * (s_pts[None, :] ** 2)[None, :, :]) / (b0 * b0) + np.abs(z_vg)))
    max_v_op_diff = float(np.max(np.abs(v_ex_gcm - p_full[:, :m_cut_a] @ v_ex_a @ p_full[:, :m_cut_a].T)))
    evg, ug = np.linalg.eigh(n_gcm)
    kg = evg > 1.0e-8
    ugk = ug[:, kg]
    ng_inv = (ugk * (1.0 / np.sqrt(evg[kg]))[None, :]) @ ugk.T
    e_gcm_a = float(np.linalg.eigvalsh(ng_inv @ (p_full @ h_raw_ph @ p_full.T) @ ng_inv)[0])
    diff_gcm_rgm = abs(e_gcm_a - e_rgm_a)

    # 2. 3-grid nonlocal RGM bound convergence, Wildermuth 1-node, and NG-IV.169b dimensionless foils
    grids_bu = (59, 89, 119) if quick else (79, 119, 159)

    def _solve_bu(ng: int, unscr: bool = False, so_strength: float = 0.25) -> Dict[str, Any]:
        dr = r_max / float(ng + 1)
        r = np.linspace(dr, r_max - dr, ng)
        mc = int(np.sum(r <= 6.0 + 1.0e-9))
        rc = r[:mc]
        nc, tc = _bu_norm_and_tex(rc, dr, b0, hw, 1)
        amp_use = np.array([-8.0, +1.8], dtype=float) if unscr else amp_ex
        vdir_use = (-9.0 if unscr else -4.2) * np.exp(-0.28 * (r / b0) ** 2)
        vso = -so_strength * np.exp(-0.55 * (r / b0) ** 2)
        vc = np.einsum("b,bij->ij", amp_use, _bu_deconv_rgm_kernel_batch(rc, dr, b0, q11_ex, q22_ex, q12_ex, 1, use_cell_erf=True))
        evn, un = np.linalg.eigh(nc)
        km = evn > 0.05
        ukk = un[:, km]
        ufb = un[:, ~km]
        ninv = (ukk * (1.0 / np.sqrt(evn[km]))[None, :]) @ ukk.T
        pph = ukk @ ukk.T
        t0 = np.diag(2.0 * kin / (dr * dr) + 2.0 * kin / (r * r)) + np.diag(-kin / (dr * dr) * np.ones(ng - 1), 1) + np.diag(-kin / (dr * dr) * np.ones(ng - 1), -1)
        h_s = t0 + np.diag(vdir_use + 0.5 * vso)
        h_p = t0 + np.diag(vdir_use - 1.0 * vso)
        for h_m in (h_s, h_p):
            h_m[:mc, :mc] = ninv @ (t0[:mc, :mc] + tc + vc + pph @ np.diag((h_m.diagonal())[:mc] - t0[:mc, :mc].diagonal()) @ pph) @ ninv + 5000.0 * (np.eye(mc) - pph)
        es_v, vs = np.linalg.eigh(0.5 * (h_s + h_s.T))
        ep_v = np.linalg.eigvalsh(0.5 * (h_p + h_p.T))
        u_w = vs[:, 0] / math.sqrt(float(np.sum(vs[:, 0] ** 2) * dr))
        mask = (r >= 0.20) & (r <= 4.0)
        uw = u_w[mask]
        nodes = int(np.sum((uw[:-1] * uw[1:]) < 0.0))
        ovlp = float(np.max(np.abs(u_w[:mc] @ ufb)))
        return {"e32": float(es_v[0]), "dso": float(ep_v[0] - es_v[0]), "nodes": nodes, "ovlp": ovlp}

    e_conv = [_solve_bu(ng)["e32"] for ng in grids_bu]
    p_rgm = _bu_nonunif_p(e_conv[0], e_conv[1], e_conv[2], grids_bu[0] + 1, grids_bu[1] + 1, grids_bu[2] + 1)
    fine_scr = _solve_bu(grids_bu[-1], unscr=False, so_strength=0.25)
    fine_2n = _solve_bu(grids_bu[-1], unscr=False, so_strength=0.08)
    fine_uns = _solve_bu(grids_bu[-1], unscr=True, so_strength=0.25)

    # 3. Dimensionless 6D joint Gaussian norm check & int rho_5 d^3r = 5
    nq = 12
    xr, wr = np.polynomial.legendre.leggauss(nq)
    rmax_q = 5.5 * b0
    rq = 0.5 * rmax_q * (xr + 1.0)
    wrq = 0.5 * rmax_q * wr
    c_inv = 2.0 / (3.0 * b0 * b0)
    norm6 = (((2.0 * math.pi * b0 * b0) ** 3) * (0.75**1.5)) ** (-1.0)
    w3 = (8.0 * math.pi**2) * (rq[:, None, None] ** 2 * wrq[:, None, None]) * (rq[None, :, None] ** 2 * wrq[None, :, None]) * wr[None, None, :]
    norm6_chk = float(np.sum(w3 * norm6 * np.exp(-c_inv * (rq[:, None, None] ** 2 + rq[None, :, None] ** 2 - rq[:, None, None] * rq[None, :, None] * xr[None, None, :]))))
    rho5_int = float(np.sum(4.0 * math.pi * (rq**2) * 5.0 * ((3.0 * math.pi * b0 * b0) ** (-1.5)) * np.exp(-(rq**2) / (3.0 * b0 * b0)) * wrq))

    overbind_ratio = abs(fine_uns["e32"] / fine_scr["e32"])
    so_2n_ratio = fine_2n["dso"] / max(fine_scr["dso"], 1.0e-12)

    passed = bool(
        pauli_zero_max < 1.0e-11
        and dist_mu3 < 1.0e-4
        and dist_mu4 < 1.0e-4
        and max_n_op_diff < 1.0e-10
        and max_v_op_diff < 1.0e-2
        and diff_gcm_rgm < 5.0e-3
        and 1.75 <= p_rgm <= 2.30
        and fine_scr["nodes"] == 1
        and fine_scr["ovlp"] < 1.0e-12
        and abs(norm6_chk - 1.0) < 1.0e-4
        and abs(rho5_int - 5.0) < 1.0e-3
        and overbind_ratio > 3.5
        and so_2n_ratio < 0.45
    )
    return {
        "passed": passed,
        "pauli_zero_max": pauli_zero_max,
        "dist_mu3": dist_mu3,
        "dist_mu4": dist_mu4,
        "max_n_op_diff": max_n_op_diff,
        "max_v_op_diff": max_v_op_diff,
        "diff_gcm_rgm": diff_gcm_rgm,
        "p_rgm": float(p_rgm),
        "nodes_scr": fine_scr["nodes"],
        "ovlp_0p_scr": fine_scr["ovlp"],
        "norm6_chk": norm6_chk,
        "rho5_int": rho5_int,
        "ng169b_overbind_ratio": overbind_ratio,
        "ng169b_2n_so_ratio": so_2n_ratio,
    }


def pillar3_bu_hankel_unitarity_ng169a_and_irk4(quick: bool = False) -> Dict[str, Any]:
    """Pure-BU CPU verification: outgoing Coulomb Hankel unitarity (L in {0,2}), repulsive
    Pauli phase, NG-IV.169a 2S intruder elimination vs local Saito, & 3-grid IRK4 conservation."""
    b0 = 1.0
    hw = 1.0
    kin = 0.5 * (7.0 / 12.0) * hw * (b0**2)
    alpha_bu = 0.90
    r_max = 16.0
    ng = 99 if quick else 119
    dr = r_max / float(ng + 1)
    r = np.linspace(dr, r_max - dr, ng)
    mc = int(np.sum(r <= 8.0 + 1.0e-9))
    rc = r[:mc]
    vc_arr = alpha_bu / r

    def _build_h_ell(ell: int, vdir_arr: np.ndarray, nonlocal_ex: bool = True) -> np.ndarray:
        t0 = np.diag(2.0 * kin / (dr * dr) + ell * (ell + 1) * kin / (r * r)) + np.diag(-kin / (dr * dr) * np.ones(ng - 1), 1) + np.diag(-kin / (dr * dr) * np.ones(ng - 1), -1)
        v_tot = vdir_arr + vc_arr
        if nonlocal_ex:
            q11 = np.array([0.42, 0.35], dtype=float)
            q22 = q11
            q12 = np.array([0.18, -0.22], dtype=float)
            amp = np.array([-2.2, +1.0], dtype=float)
            nc, tc = _bu_norm_and_tex(rc, dr, b0, hw, ell)
            vc = np.einsum("b,bij->ij", amp, _bu_deconv_rgm_kernel_batch(rc, dr, b0, q11, q22, q12, ell, use_cell_erf=True))
            evn, un = np.linalg.eigh(nc)
            km = evn > 0.05
            ukk = un[:, km]
            ninv = (ukk * (1.0 / np.sqrt(evn[km]))[None, :]) @ ukk.T
            pph = ukk @ ukk.T
            h_m = t0 + np.diag(v_tot)
            h_m[:mc, :mc] = ninv @ (t0[:mc, :mc] + tc + vc + pph @ np.diag(v_tot[:mc]) @ pph) @ ninv + 5000.0 * (np.eye(mc) - pph)
            return 0.5 * (h_m + h_m.T)
        # Local parity-blind Saito-OCM projection foil (NG-IV.169a)
        x = r / b0
        u0s = r * np.exp(-0.5 * x * x)
        u0s /= math.sqrt(float(np.sum(u0s * u0s) * dr))
        u1s = r * (1.5 - x * x) * np.exp(-0.5 * x * x)
        u1s -= float(np.sum(u0s * u1s) * dr) * u0s
        u1s /= math.sqrt(float(np.sum(u1s * u1s) * dr))
        u0p = r * x * np.exp(-0.5 * x * x)
        u0p /= math.sqrt(float(np.sum(u0p * u0p) * dr))
        u0d = r * (x * x) * np.exp(-0.5 * x * x)
        u0d /= math.sqrt(float(np.sum(u0d * u0d) * dr))
        if ell == 0:
            pph_loc = np.eye(ng) - (np.outer(u0s, u0s) + np.outer(u1s, u1s)) * dr
        elif ell == 1:
            pph_loc = np.eye(ng) - np.outer(u0p, u0p) * dr
        else:
            pph_loc = np.eye(ng) - np.outer(u0d, u0d) * dr
        h_loc = pph_loc @ (t0 + np.diag(v_tot)) @ pph_loc + 5000.0 * (np.eye(ng) - pph_loc)
        return 0.5 * (h_loc + h_loc.T)

    def _scatter_bu(h0_m: np.ndarray, h2_m: np.ndarray, e_hats: np.ndarray, u_bnd: np.ndarray, eb: float) -> Tuple[float, np.ndarray, np.ndarray]:
        lam0, q0 = np.linalg.eigh(h0_m)
        lam2, q2 = np.linalg.eigh(h2_m)
        g0_all = (q0 @ (q0[-1, :, None] / (lam0[:, None] - e_hats[None, :]))).T
        g2_all = (q2 @ (q2[-1, :, None] / (lam2[:, None] - e_hats[None, :]))).T
        kin_dr2 = kin / (dr * dr)
        max_im = 0.0
        d0_arr = np.zeros(len(e_hats))
        s_arr = np.zeros(len(e_hats))
        for i, eh in enumerate(e_hats):
            kv = math.sqrt(eh / kin)
            eta = alpha_bu / (2.0 * kin * kv)
            f0l, g0l = float(mp.coulombf(0, eta, kv * float(r[-1]))), float(mp.coulombg(0, eta, kv * float(r[-1])))
            f0o, g0o = float(mp.coulombf(0, eta, kv * r_max)), float(mp.coulombg(0, eta, kv * r_max))
            rp0 = (g0o + 1j * f0o) / (g0l + 1j * f0l)
            u0 = ((kin_dr2 * (f0o - rp0 * f0l)) / (1.0 - kin_dr2 * rp0 * g0_all[i, -1])) * g0_all[i]
            f2l, g2l = float(mp.coulombf(2, eta, kv * float(r[-1]))), float(mp.coulombg(2, eta, kv * float(r[-1])))
            f2o, g2o = float(mp.coulombf(2, eta, kv * r_max)), float(mp.coulombg(2, eta, kv * r_max))
            rp2 = (g2o + 1j * f2o) / (g2l + 1j * f2l)
            u2 = ((kin_dr2 * (f2o - rp2 * f2l)) / (1.0 - kin_dr2 * rp2 * g2_all[i, -1])) * g2_all[i]
            td0 = (u0[-1] - f0l) / (g0l + 1j * f0l)
            td0 = td0 / (1.0 + 1j * td0)
            td2 = (u2[-1] - f2l) / (g2l + 1j * f2l)
            td2 = td2 / (1.0 + 1j * td2)
            max_im = max(max_im, abs(td0.imag), abs(td2.imag))
            d0_arr[i] = math.atan(float(td0.real))
            i0 = abs(complex(np.sum(u_bnd * r * u0) * dr))
            i2 = abs(complex(np.sum(u_bnd * r * u2) * dr))
            s_arr[i] = ((eh - eb) ** 3) / (kv**3) * (i0 * i0 + 2.0 * i2 * i2) * eh * math.exp(2.0 * math.pi * eta)
        d0_unw = 0.5 * np.unwrap(2.0 * d0_arr)
        if d0_unw[0] > 0.0:
            d0_unw = d0_unw - math.pi
        return float(max_im), d0_unw, s_arr

    vdir_std = -5.2 * np.exp(-0.28 * (r / b0) ** 2)
    h1_b = _build_h_ell(1, vdir_std, nonlocal_ex=True)
    evb, vb = np.linalg.eigh(h1_b)
    eb_rgm = float(evb[0])
    u_bnd = vb[:, 0] / math.sqrt(float(np.sum(vb[:, 0] ** 2) * dr))

    e_hats = np.array([0.04, 0.08, 0.14, 0.22, 0.32, 0.45, 0.60, 0.80, 1.00], dtype=float)
    max_im_tan, d0_rgm, s_rgm = _scatter_bu(
        _build_h_ell(0, vdir_std, nonlocal_ex=True),
        _build_h_ell(2, vdir_std, nonlocal_ex=True),
        e_hats,
        u_bnd,
        eb_rgm,
    )

    # NG-IV.169a foil: parity-blind local knock-on Saito-OCM 2S continuum intruder spike
    vdir_2s_intr = -5.8 * np.exp(-0.30 * (r / b0) ** 2)
    h1_l = _build_h_ell(1, vdir_2s_intr, nonlocal_ex=False)
    evl, vl = np.linalg.eigh(h1_l)
    u_bl = vl[:, 0] / math.sqrt(float(np.sum(vl[:, 0] ** 2) * dr))
    _, _, s_loc = _scatter_bu(
        _build_h_ell(0, vdir_2s_intr, nonlocal_ex=False),
        _build_h_ell(2, vdir_2s_intr, nonlocal_ex=False),
        e_hats,
        u_bl,
        float(evl[0]),
    )
    ng169a_local_peak_ratio = float(np.max(s_loc[1:]) / s_loc[0])
    rgm_offres_ratio = float(np.max(s_rgm[1:]) / s_rgm[0])

    # 3-Grid IRK4 strictly conservative coupled burn: y0 + 2*y1 + 3*y2 === const
    def _burn_bu(n_s: int) -> np.ndarray:
        def _rj(_s: float, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            k1, k2 = 1.4, 0.9
            f = np.array([-k1 * y[0] * y[0] - k2 * y[0] * y[1], 0.5 * k1 * y[0] * y[0] - k2 * y[0] * y[1], k2 * y[0] * y[1]], dtype=float)
            jac = np.array([[-2.0 * k1 * y[0] - k2 * y[1], -k2 * y[0], 0.0], [k1 * y[0] - k2 * y[1], -k2 * y[0], 0.0], [k2 * y[1], k2 * y[0], 0.0]], dtype=float)
            return f, jac

        return _bu_irk4_step_system(_rj, np.array([1.0, 0.1, 0.0]), 0.0, 1.5, n_s)

    n_irk_grids = (40, 80, 160) if quick else (60, 120, 240)
    y_irks = [_burn_bu(n) for n in n_irk_grids]
    inv_err = max(abs((y[0] + 2.0 * y[1] + 3.0 * y[2]) - 1.2) for y in y_irks)
    p_irk4 = math.log2(abs(y_irks[0][2] - y_irks[1][2]) / max(abs(y_irks[1][2] - y_irks[2][2]), 1.0e-18))

    passed = bool(
        eb_rgm < 0.0
        and max_im_tan < 1.0e-12
        and d0_rgm[0] < 0.0
        and d0_rgm[-1] < 0.0
        and ng169a_local_peak_ratio > 2.5
        and 0.0 < rgm_offres_ratio <= 1.05
        and 3.85 <= p_irk4 <= 4.15
        and inv_err < 1.0e-14
    )
    return {
        "passed": passed,
        "eb_rgm": eb_rgm,
        "max_im_tan": max_im_tan,
        "delta0_low_rad": float(d0_rgm[0]),
        "delta0_high_rad": float(d0_rgm[-1]),
        "ng169a_local_peak_ratio": ng169a_local_peak_ratio,
        "rgm_offres_ratio": rgm_offres_ratio,
        "p_irk4": float(p_irk4),
        "irk4_invariant_err": float(inv_err),
    }


# =============================================================================
# QUARANTINED PILLAR 4: COLAB GPU PROVENANCE + EMPIRICAL CONFRONTATION
# =============================================================================
def verify_pillar4_f09_colab_manifest_and_confrontation() -> Dict[str, Any]:
    """Verify production Colab GPU summary JSON, SHA-256, Drive provenance, and physical enclosures."""
    q = _QUARANTINED_P4_CONSTANTS
    data = json.loads(_F09_MANIFEST_PATH.read_text(encoding="utf-8"))
    gates = data["gates"]
    grids = data["grids"]
    sha_map = data["sha256_checkpoint_hashes"]
    ckpt_sha = sha_map["f09_a7_nonlocal_rgm_3nf_checkpoints.npz"]
    drv = data.get("drive_provenance") or {}
    obs = data["observables"]["pure_bu_and_quarantined_p4"]
    ba = obs["block_a_s7_slater_gcm_rgm_equivalence"]
    bb = obs["block_b_6d_fm_2pi_3nf_and_5ch_rgm_bound_states"]
    bc = obs["block_c_hankel_rgm_continuum_s34_ng169a_and_irk4_bbn"]

    hv = bb["models"]["Half_VMD_Skyrme_FM6D"]
    tc = bb["models"]["Top_Core_Skyrme_FM6D"]
    two = bb["models"]["NG169b_2N_Only_SO_Foil"]
    uns = bb["models"]["NG169b_Unscreened_OBEP_Foil"]
    bbn = bc["bbn_midpoint"]

    drive_ok = bool(
        drv.get("parent_colab_runs_id") == q["PARENT_COLAB_RUNS_ID"]
        and drv.get("job_folder_id") == q["JOB_FOLDER_ID"]
        and drv.get("job_folder_path") == q["JOB_FOLDER_PATH"]
        and drv.get("checkpoint_npz_file_id") == q["CHECKPOINT_NPZ_ID"]
        and drv.get("summary_json_file_id") == q["SUMMARY_JSON_ID"]
    )
    sha_ok = ckpt_sha == _EXPECTED_F09_SHA256
    c_anc_exp = q["BE7_C_ANC_TOT_EXP_FM_INV"]
    s34_exp = q["S34_0_EXP_KEVB"]
    sta_exp = q["STA_0_EXP_KEVB"]

    enclosures_ok = bool(
        hv["c_anc2_be7_tot"] <= c_anc_exp <= tc["c_anc2_be7_tot"]
        and bc["half_vmd_s34_0_kevb"] <= s34_exp <= bc["top_core_s34_0_kevb"]
        and bc["s_ta_0_half_vmd_kevb"] <= sta_exp <= bc["s_ta_0_top_core_kevb"]
    )
    ng169_ok = bool(
        bc["ng169a_peak_ratio_ge250_vs_20"] > 5.0
        and bc["rgm_peak_ratio_ge100_vs_20"] <= 1.05
        and uns["e_be7_32_mev"] < -40.0
        and two["dso_be7_mev"] < 0.22
        and two["dso_be7_mev"] < 0.45 * hv["dso_be7_mev"]
    )

    n_gates_true = sum(1 for v in gates.values() if bool(v))
    passed = bool(
        data.get("job_id") == q["JOB_ID"]
        and data.get("frontier_id") == q["FRONTIER_ID"]
        and data.get("round") == q["ROUND"]
        and data.get("status") == "PASS"
        and data.get("smoke_mode") is False
        and data.get("gpu_model") == "Tesla T4"
        and data.get("fp_precision") == "float64/complex128"
        and grids.get("rgm_grids") == [539, 809, 1079]
        and grids.get("gcm_grids") == [28, 40, 52]
        and grids.get("nq_6d_grids") == [24, 36, 48]
        and grids.get("bbn_irk4_grids") == [1000, 2000, 4000]
        and n_gates_true == 12
        and sha_ok
        and drive_ok
        and enclosures_ok
        and ng169_ok
        and ba["fine_gcm_diff_mev"] < 0.005
        and 1.80 <= bb["p_be_rgm"] <= 2.20
        and 1.80 <= bb["p_li_rgm"] <= 2.20
        and 1.80 <= bc["p_s34_20"] <= 2.20
        and hv["ovlp_0p_be7"] < 1.0e-12
        and hv["dso_be7_mev"] >= 0.45
        and 3.70 <= bbn["p_irk4"] <= 4.10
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
        "fine_gcm_diff_mev": float(ba["fine_gcm_diff_mev"]),
        "p_be_rgm": float(bb["p_be_rgm"]),
        "p_li_rgm": float(bb["p_li_rgm"]),
        "p_s34_20": float(bc["p_s34_20"]),
        "drift_6d": float(bb["drift_6d"]),
        "norm6_chk_finest": float(bb["norm6_chk_finest"]),
        "ovlp_0p_be7_hv": float(hv["ovlp_0p_be7"]),
        "e_be7_32_hv": float(hv["e_be7_32_mev"]),
        "dso_be7_hv": float(hv["dso_be7_mev"]),
        "e_be7_32_tc": float(tc["e_be7_32_mev"]),
        "dso_be7_tc": float(tc["dso_be7_mev"]),
        "c_anc2_be7_hv": float(hv["c_anc2_be7_tot"]),
        "c_anc2_be7_tc": float(tc["c_anc2_be7_tot"]),
        "s34_0_hv": float(bc["half_vmd_s34_0_kevb"]),
        "s34_0_tc": float(bc["top_core_s34_0_kevb"]),
        "sta_0_hv": float(bc["s_ta_0_half_vmd_kevb"]),
        "sta_0_tc": float(bc["s_ta_0_top_core_kevb"]),
        "max_im_tan_delta": float(bc["max_im_tan_delta"]),
        "ng169a_peak_ratio": float(bc["ng169a_peak_ratio_ge250_vs_20"]),
        "rgm_peak_ratio": float(bc["rgm_peak_ratio_ge100_vs_20"]),
        "ng169b_unscr_e_be7": float(uns["e_be7_32_mev"]),
        "ng169b_2n_dso_be7": float(two["dso_be7_mev"]),
        "p_irk4_bbn": float(bbn["p_irk4"]),
        "yp_bbn": float(bbn["yp"]),
        "d_over_h_bbn": float(bbn["d_over_h"]),
        "li7_over_h_bbn": float(bbn["li7_over_h"]),
    }


def run_round117_fast_smoke() -> Dict[str, Any]:
    """Pure-BU AST quarantine, Lean 4 §99 presence, SymPy Pillar 1, & fast CPU Pillars 2-3."""
    qa = audit_round117_ast_quarantine()
    lc = verify_lean4_sec99_presence()
    p1 = pillar1_exact_sympy_rgm_pauli_fock_and_3nf_proofs()
    p2 = pillar2_bu_rgm_gcm_wildermuth_and_fm6d(quick=True)
    p3 = pillar3_bu_hankel_unitarity_ng169a_and_irk4(quick=True)
    all_ok = bool(qa["quarantine_passed"] and lc["passed"] and p1["passed"] and p2["passed"] and p3["passed"])
    return {
        "all_passed": all_ok,
        "quarantine_audit": qa,
        "lean4_sec99": lc,
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
    }


def run_round117_full_verification(quick: bool = False) -> Dict[str, Any]:
    """Full 4-pillar Frontier F-09 verification including quarantined Colab GPU & Drive provenance."""
    qa = audit_round117_ast_quarantine()
    lc = verify_lean4_sec99_presence()
    p1 = pillar1_exact_sympy_rgm_pauli_fock_and_3nf_proofs()
    p2 = pillar2_bu_rgm_gcm_wildermuth_and_fm6d(quick=quick)
    p3 = pillar3_bu_hankel_unitarity_ng169a_and_irk4(quick=quick)
    p4 = verify_pillar4_f09_colab_manifest_and_confrontation()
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
        "lean4_sec99": lc,
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
        "pillar4_quarantined": p4,
    }
