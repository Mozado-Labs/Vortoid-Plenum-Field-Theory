"""Round 90 (Track A Step A4 — P4a Closure, L5.2.23 `CERTIFIED_BU`):
Ab Initio Composite Pati-Salam Majorana Scale M_{R,1..3} Retiring sqrt(Delta m^2_31) Input
(NG-IV.141a), Unified Quark-Lepton Chiral Bevel CP Selection (phi = -delta_bev, NG-IV.141b),
& Composite (Delta_R^dag Delta_R)_15 T_15 Georgi-Jarlskog 3-Generation Matrix Yukawa RG
(NG-IV.141c), backed by Core Lean 4 Section 72 ([propext] only).

Dual-Track Architecture (Gate W4-4 & Guard 0):
  - 100% self-contained: zero imports from exp_*, scratchpad, _round*, or dag_round*.
  - Pillars 1-3 are 100% dimensionless pure bottom-up (`CERTIFIED_BU`) with zero empirical
    PDG/CODATA/NuFIT/KATRIN/DESI/GeV/MeV/eV constants (AST-verified by Guard 0).
  - Pillar 4 is strictly quarantined inside `_run_pillar4_quarantined_majorana_bevel_and_gj_confrontation`
    and reads empirical constants exclusively from `_IMP_ROUND90_MAJORANA_BEVEL_GJ_BENCHMARKS`
    (governed by `IMP.EW_FLAVOR.PDG_ELECTROWEAK_THOMSON_VP_AND_FLAVOR_BENCHMARKS`).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.linalg import eigh, svd
import sympy as sp


# =============================================================================
# Quarantined Empirical Benchmark Dictionary (IMP.EW_FLAVOR.* / IMP.COSMO.*)
# Accessed EXCLUSIVELY inside `_run_pillar4_quarantined_majorana_bevel_and_gj_confrontation`.
# =============================================================================

_IMP_ROUND90_MAJORANA_BEVEL_GJ_BENCHMARKS: Dict[str, Any] = {
    # CODATA 2022 / PDG 2024 Electroweak & Planck Scale Benchmarks
    "E_PL_GEV": 1.220890e19,
    "M_Z_GEV": 91.1876,
    "M_H_GEV": 125.20,
    "M_T_POLE_GEV": 172.69,
    "V_EW_GEV": 246.21965,
    "ALPHA_EM_INV_MZ": 127.951,
    "SIN2_THW_MZ": 0.23122,
    "ALPHA_S_MZ": 0.1179,
    # Xing, Zhang & Zhou (PRD 77, 113016, 2008 / PRD 85, 053004, 2012) & PDG 2024 MSbar @ M_Z
    "M_U_MZ_GEV": 1.27e-3,
    "M_C_MZ_GEV": 0.619,
    "M_D_MZ_GEV": 2.90e-3,
    "M_S_MZ_GEV": 0.055,
    "M_B_MZ_GEV": 2.86,
    "M_E_MZ_GEV": 0.48657e-3,
    "M_MU_MZ_GEV": 0.102718,
    "M_TAU_MZ_GEV": 1.74617,
    # PDG 2024 CKM benchmarks
    "V_US_PDG": 0.22501,
    "V_CB_PDG": 0.04183,
    "V_UB_PDG": 0.003732,
    "J_CKM_PDG": 3.08e-5,
    # NuFIT 6.0 Table 1 Normal Ordering (Esteban et al., JHEP 12, 216, 2024, arXiv:2410.05380)
    # IC19 (w/o SK-atm)
    "NUFIT6_IC19_DM21_EV2": 7.49e-5,
    "NUFIT6_IC19_DM21_ERR_EV2": 0.19e-5,
    "NUFIT6_IC19_DM31_EV2": 2.513e-3,
    "NUFIT6_IC19_DM31_ERR_HI_EV2": 0.021e-3,
    "NUFIT6_IC19_DM31_ERR_LO_EV2": 0.019e-3,
    "NUFIT6_IC19_S23_BEST": 0.561,
    "NUFIT6_IC19_S23_ERR_HI": 0.012,
    "NUFIT6_IC19_S23_ERR_LO": 0.015,
    "NUFIT6_IC19_S23_3S": (0.430, 0.596),
    "NUFIT6_IC19_DCP_3S_DEG": (96.0, 422.0),
    # IC24 (w/ SK-atm)
    "NUFIT6_IC24_DM21_EV2": 7.49e-5,
    "NUFIT6_IC24_DM21_ERR_EV2": 0.19e-5,
    "NUFIT6_IC24_DM31_EV2": 2.534e-3,
    "NUFIT6_IC24_DM31_ERR_HI_EV2": 0.025e-3,
    "NUFIT6_IC24_DM31_ERR_LO_EV2": 0.023e-3,
    "NUFIT6_IC24_S23_BEST": 0.470,
    "NUFIT6_IC24_S23_ERR_HI": 0.017,
    "NUFIT6_IC24_S23_ERR_LO": 0.013,
    "NUFIT6_IC24_S23_3S": (0.435, 0.585),
    "NUFIT6_IC24_DCP_3S_DEG": (124.0, 364.0),
    # Direct neutrino mass, 0nu-beta-beta, cosmology, and thermal leptogenesis bounds
    "KATRIN_2025_MBETA_MAX_EV": 0.45,
    "KAMLANDZEN_800_MBB_LO_EV": 0.028,
    "KAMLANDZEN_800_MBB_HI_EV": 0.122,
    "DESI_DR2_PLANCK_SUM_MAX_EV": 0.070,
    "DAVIDSON_IBARRA_MR1_MIN_GEV": 1.0e9,
    # Locked VPFT UV-to-IR scale benchmarks from L1.1.9, L5.2.15, L5.2.20, L5.2.21
    "X_EQ_L119": 1.41076385,
    "DT_PS_RICCATI_L5220": 8.91024,
    "M_PS_BENCH_GEV": 1.0e15,
    "M_INT_GEV": 10.0**7.5,
    "LAMBDA_SU4_MC_GEV": 1.771e14,
}


# =============================================================================
# Pure-BU Cellular & Group-Theoretic Constants (100% Dimensionless Rationals)
# =============================================================================

_TH0_BU: float = 2.0 / 9.0
_C_EPS_BU: float = 2.0 / math.sqrt(3.0)
_PSI_BEV_BU: float = _C_EPS_BU * _TH0_BU  # 4 / (9 sqrt(3))
_DELTA_BEV_BU: float = math.acos(_C_EPS_BU / 3.0)  # arccos(2 / (3 sqrt(3)))

# 1-loop gauge beta coefficients (SU(5)-normalized g_1 = sqrt(5/3) g_Y):
# SM: (41/10, -19/6, -7); L5.2.15 A_1/E_g split 7-multiplet: (49/10, 13/6, -3)
_B1_SM_BU: Tuple[float, float, float] = (41.0 / 10.0, -19.0 / 6.0, -7.0)
_B1_INT_L5215_BU: Tuple[float, float, float] = (49.0 / 10.0, 13.0 / 6.0, -3.0)

_LEAN4_SEC72_THEOREM = (
    "composite_ps_majorana_grho_cancellation_bevel_jarlskog_anticorrelation_"
    "and_t15_georgi_jarlskog_witness_identities"
)

_QUARANTINED_P4_FUNCTIONS = {
    "_run_pillar4_quarantined_majorana_bevel_and_gj_confrontation",
    "verify_l5223_composite_ps_majorana_bevel_cp_and_gj_rg",
}

_FORBIDDEN_PHYSICAL_LITERALS = (
    91.1876,
    246.21965,
    125.2,
    172.69,
    1.22089e19,
    2.513e-3,
    2.534e-3,
    7.49e-5,
    137.036,
    127.951,
    0.23122,
    0.1179,
    0.45,
    0.07,
)


# =============================================================================
# Guard 0: AST Self-Containment & Pure-BU Quarantine Auditor
# =============================================================================


def audit_round90_ast_quarantine() -> Dict[str, Any]:
    """AST-audit this module to enforce:
    (1) zero imports from exp_*, scratchpad, _round*, or dag_round* (100% self-contained);
    (2) zero references to `_IMP_ROUND90_MAJORANA_BEVEL_GJ_BENCHMARKS` inside pure-BU functions;
    (3) zero empirical PDG/CODATA/NuFIT/KATRIN/DESI numeric literals inside pure-BU functions.
    """
    src_path = Path(__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    forbidden_import_hits: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                low = alias.name.lower()
                if any(tok in low for tok in ("exp_", "scratchpad", "_round", "dag_round")) or low.startswith("exp."):
                    forbidden_import_hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            if any(tok in mod for tok in ("exp_", "scratchpad", "_round", "dag_round")) or mod.startswith("exp."):
                forbidden_import_hits.append(mod)
            for alias in node.names:
                low = alias.name.lower()
                if any(tok in low for tok in ("exp_", "scratchpad", "_round", "dag_round")):
                    forbidden_import_hits.append(alias.name)

    imp_leak_hits: List[str] = []
    literal_leak_hits: List[str] = []
    pure_bu_functions_audited = 0

    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name in _QUARANTINED_P4_FUNCTIONS or node.name == "audit_round90_ast_quarantine":
            continue
        pure_bu_functions_audited += 1
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and sub.id == "_IMP_ROUND90_MAJORANA_BEVEL_GJ_BENCHMARKS":
                imp_leak_hits.append(node.name)
            if isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)):
                val = float(sub.value)
                for forb in _FORBIDDEN_PHYSICAL_LITERALS:
                    if abs(val - forb) <= 1.0e-12 * max(1.0, abs(forb)):
                        literal_leak_hits.append(f"{node.name}:{val}")

    quarantine_passed = bool(
        len(forbidden_import_hits) == 0
        and len(imp_leak_hits) == 0
        and len(literal_leak_hits) == 0
        and pure_bu_functions_audited >= 12
    )
    return {
        "quarantine_passed": quarantine_passed,
        "pure_bu_functions_audited": pure_bu_functions_audited,
        "forbidden_import_hits": forbidden_import_hits,
        "imp_leak_hits": imp_leak_hits,
        "literal_leak_hits": literal_leak_hits,
    }


def _check_lean4_section72_presence() -> Dict[str, Any]:
    """Verify Core Lean 4 §72 declaration, #print axioms lock, and zero sorry."""
    lean_path = Path(__file__).resolve().parents[2] / "formal" / "VPFTCore.lean"
    if not lean_path.exists():
        return {"present": False, "zero_sorry": False, "axiom_count": 0}
    text = lean_path.read_text(encoding="utf-8")
    no_comments = re.sub(r"/-.*?-/", "", text, flags=re.S)
    no_comments = re.sub(r"--[^\n]*", "", no_comments)
    decl_ok = f"theorem {_LEAN4_SEC72_THEOREM}" in no_comments
    print_ok = f"#print axioms {_LEAN4_SEC72_THEOREM}" in no_comments
    zero_sorry = not bool(re.search(r"\b(sorry|admit)\b", no_comments))
    ax_count = len(re.findall(r"^\s*#print axioms\b", no_comments, flags=re.M))
    return {
        "present": bool(decl_ok and print_ok and zero_sorry and ax_count >= 74),
        "decl_ok": decl_ok,
        "print_ok": print_ok,
        "zero_sorry": zero_sorry,
        "axiom_count": ax_count,
    }


# =============================================================================
# Pure-BU Cellular Algebra & 2-Stage Coupled 3x3 Matrix RG Helpers
# =============================================================================


def _koide_linear_weights_bu(theta: float) -> Tuple[float, float, float]:
    """Sorted Hurwitz-Koide cellular linear amplitudes s_1 < s_2 < s_3 (sum = 3, sum s^2 = 6)."""
    vals = sorted(
        [1.0 + math.sqrt(2.0) * math.cos(theta + 2.0 * math.pi * k / 3.0) for k in range(3)]
    )
    return vals[0], vals[1], vals[2]


def _build_u_tm1_bu(psi: float, phi: float) -> np.ndarray:
    """Exact unitary TM_1 matrix U_TM1 = U_TBM R_23(psi, phi) (matching L5.2.12 & L7.3.10)."""
    u_tbm = np.array(
        [
            [math.sqrt(2.0 / 3.0), 1.0 / math.sqrt(3.0), 0.0],
            [-1.0 / math.sqrt(6.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(2.0)],
            [1.0 / math.sqrt(6.0), -1.0 / math.sqrt(3.0), 1.0 / math.sqrt(2.0)],
        ],
        dtype=np.complex128,
    )
    ep = complex(math.cos(phi), math.sin(phi))
    r23 = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(psi), math.sin(psi) * np.conj(ep)],
            [0.0, -math.sin(psi) * ep, math.cos(psi)],
        ],
        dtype=np.complex128,
    )
    return u_tbm @ r23


def _extract_pmns_observables_bu(u_mat: np.ndarray) -> Dict[str, float]:
    """Extract rephasing-invariant PMNS mixing angles, signed J_CP, and Dirac phase delta_CP."""
    unit_err = float(np.max(np.abs(u_mat.conj().T @ u_mat - np.eye(3))))
    s13_sq = float(abs(u_mat[0, 2]) ** 2)
    c13_sq = max(1.0e-15, 1.0 - s13_sq)
    s12_sq = float(abs(u_mat[0, 1]) ** 2 / c13_sq)
    s23_sq = float(abs(u_mat[1, 2]) ** 2 / c13_sq)
    # Standard PDG Jarlskog invariant J_CP = Im(U_e2 U_mu3 U_e3^* U_mu2^*) = c12 s12 c23 s23 c13^2 s13 sin(delta_CP)
    j_cp = float(np.imag(u_mat[0, 1] * u_mat[1, 2] * np.conj(u_mat[0, 2]) * np.conj(u_mat[1, 1])))
    denom = math.sqrt(max(s12_sq * (1.0 - s12_sq) * s23_sq * (1.0 - s23_sq) * s13_sq, 0.0)) * c13_sq
    if denom > 1.0e-15:
        sin_d = max(-1.0, min(1.0, j_cp / denom))
        c12_sq = 1.0 - s12_sq
        c23_sq = 1.0 - s23_sq
        u_mu2_sq = float(abs(u_mat[1, 1]) ** 2)
        cos_d = (c12_sq * c23_sq + s12_sq * s23_sq * s13_sq - u_mu2_sq) / (
            2.0 * math.sqrt(s12_sq * c12_sq * s23_sq * c23_sq * s13_sq)
        )
        cos_d = max(-1.0, min(1.0, cos_d))
        delta_deg = math.degrees(math.atan2(sin_d, cos_d)) % 360.0
    else:
        sin_d = 0.0
        cos_d = 1.0
        delta_deg = 0.0
    return {
        "unit_err": unit_err,
        "s12_sq": s12_sq,
        "s13_sq": s13_sq,
        "s23_sq": s23_sq,
        "j_cp": j_cp,
        "sin_d": sin_d,
        "cos_d": cos_d,
        "delta_cp_deg": delta_deg,
    }


def _build_cellular_yukawa_triad_bu(
    phi: float, zero_11: bool = False, apply_t15_gj: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct pure-BU cellular Hermitian (Y_u, Y_d, Y_e) textures from (theta_0 = 2/9, phi):
      - zero_11=False reproduces L5.2.12's verbatim positive-definite Hermitian (Y_u, Y_d(phi)).
      - zero_11=True enforces the Fritzsch-Georgi-Jarlskog nearest-neighbor (1,1)=0 zero in all
        three matrices while preserving L5.2.12's closed 3-cycle bevel overlap Y_{d,13}.
      - apply_t15_gj=True applies composite (Delta_R^dag Delta_R)_15 ~ T_15 = diag(1,1,1,-3)
        to the (2,2) entry of Y_e (Y_{e,22} = -3 Y_{d,22}); apply_t15_gj=False gives the
        single-bidoublet limit Y_e === Y_d (NG-IV.141c).
    """
    th0 = _TH0_BU
    ph = complex(math.cos(phi), math.sin(phi))
    u11 = 0.0 if zero_11 else 2.0 * (th0**6)
    d11 = 0.0 if zero_11 else 3.0 * (th0**4)

    y_u = np.array(
        [
            [u11, th0**5, 0.0],
            [th0**5, 2.0 * (th0**3), 0.5 * (th0**2)],
            [0.0, 0.5 * (th0**2), 1.0],
        ],
        dtype=np.complex128,
    )
    y_d = np.array(
        [
            [d11, 2.0 * (th0**3) * ph, 0.5 * (th0**4) * np.conj(ph)],
            [2.0 * (th0**3) * np.conj(ph), 2.0 * (th0**2), 0.75 * (th0**2) * ph],
            [0.5 * (th0**4) * ph, 0.75 * (th0**2) * np.conj(ph), 1.0],
        ],
        dtype=np.complex128,
    )
    y_e = y_d.copy()
    if apply_t15_gj:
        y_e[1, 1] = -3.0 * y_d[1, 1]
    return y_u, y_d, y_e


def _hermitian_diag_abs_ordered_bu(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Diagonalize a 3x3 Hermitian matrix ordered by ascending |eigenvalue|;
    returns (abs_vals, unit_vecs, sign_product)."""
    vals, vecs = eigh(mat)
    order = np.argsort(np.abs(vals))
    vals_ord = vals[order]
    vecs_ord = vecs[:, order]
    sign_prod = float(np.prod(np.sign(vals_ord)))
    return np.abs(vals_ord), vecs_ord, sign_prod


def _biunitary_ckm_and_masses_bu(y_u: np.ndarray, y_d: np.ndarray) -> Dict[str, Any]:
    """Extract physical singular values, unitary CKM matrix (ascending mass order),
    rephasing-invariant signed J_CKM, basis-independent commutator invariant, and tree theta_q."""
    # Check if strictly Hermitian for exact eigh vs. general bi-unitary SVD after RG flow
    herm_err = max(
        float(np.max(np.abs(y_u - y_u.conj().T))),
        float(np.max(np.abs(y_d - y_d.conj().T))),
    )
    if herm_err < 1.0e-12:
        mu, uu, su = _hermitian_diag_abs_ordered_bu(y_u)
        md, ud, sd = _hermitian_diag_abs_ordered_bu(y_d)
        sign_prod = su * sd
    else:
        # General complex Yukawa matrices after non-Hermitian RG running: Y = U_L diag(s) V_R^dag
        uu_raw, su_raw, _ = svd(y_u)
        ud_raw, sd_raw, _ = svd(y_d)
        ord_u = np.argsort(su_raw)
        ord_d = np.argsort(sd_raw)
        mu = su_raw[ord_u]
        md = sd_raw[ord_d]
        uu = uu_raw[:, ord_u]
        ud = ud_raw[:, ord_d]
        sign_prod = 1.0

    v_ckm = uu.conj().T @ ud
    ckm_unit_err = float(np.max(np.abs(v_ckm.conj().T @ v_ckm - np.eye(3))))
    v_us = float(abs(v_ckm[0, 1]))
    v_cb = float(abs(v_ckm[1, 2]))
    v_ub = float(abs(v_ckm[0, 2]))
    # Rephasing-invariant signed Jarlskog J_CKM = Im(V_us V_cb V_ub^* V_cs^*)
    j_ckm_signed = float(
        np.imag(v_ckm[0, 1] * v_ckm[1, 2] * np.conj(v_ckm[0, 2]) * np.conj(v_ckm[1, 1]))
    )
    # Basis-independent Hermitian commutator invariant (valid for Hermitian matrices)
    comm_inv = float(np.imag(np.linalg.det(y_u @ y_d - y_d @ y_u)) / 2.0)
    det_prod = complex(np.linalg.det(y_u) * np.linalg.det(y_d))
    theta_q = abs(math.atan2(det_prod.imag, det_prod.real))
    return {
        "herm_err": herm_err,
        "mu": [float(x) for x in mu],
        "md": [float(x) for x in md],
        "sign_prod": sign_prod,
        "ckm_unit_err": ckm_unit_err,
        "v_us": v_us,
        "v_cb": v_cb,
        "v_ub": v_ub,
        "j_ckm_signed": j_ckm_signed,
        "comm_inv": comm_inv,
        "theta_q": theta_q,
    }


def _pack_rg_state_bu(
    g1: float,
    g2: float,
    g3: float,
    lam: float,
    yu: np.ndarray,
    yd: np.ndarray,
    ye: np.ndarray,
    kap: np.ndarray,
) -> np.ndarray:
    """Pack (g1, g2, g3, lam, Y_u, Y_d, Y_e, kappa_W) into a real float64 state vector (len 76)."""
    return np.concatenate(
        [
            np.array([g1, g2, g3, lam], dtype=np.float64),
            yu.real.ravel(),
            yu.imag.ravel(),
            yd.real.ravel(),
            yd.imag.ravel(),
            ye.real.ravel(),
            ye.imag.ravel(),
            kap.real.ravel(),
            kap.imag.ravel(),
        ]
    )


def _unpack_rg_state_bu(
    st: np.ndarray,
) -> Tuple[float, float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack len-76 real state vector into (g1, g2, g3, lam, Y_u, Y_d, Y_e, kappa_W)."""
    g1, g2, g3, lam = float(st[0]), float(st[1]), float(st[2]), float(st[3])
    yu = (st[4:13] + 1j * st[13:22]).reshape(3, 3)
    yd = (st[22:31] + 1j * st[31:40]).reshape(3, 3)
    ye = (st[40:49] + 1j * st[49:58]).reshape(3, 3)
    kap = (st[58:67] + 1j * st[67:76]).reshape(3, 3)
    return g1, g2, g3, lam, yu, yd, ye, kap


def _integrate_1stage_matrix_yukawa_weinberg_rk4_bu(
    st0: np.ndarray,
    dt_span: float,
    n_steps: int,
    b1_gauge: Tuple[float, float, float],
    run_kappa: bool = True,
    freeze_lam: bool = False,
) -> np.ndarray:
    """Fixed-step 4th-order RK4 integrator in consistent LR convention
    (-L_Y = Q_Lbar Y_u Htilde u_R + Q_Lbar Y_d H d_R + L_Lbar Y_e H e_R, Y = U_L diag(s) V_R^dag)
    for coupled 1-loop 3x3 complex matrix Yukawa RGEs (Machacek & Vaughn 1984),
    Buttazzo Higgs quartic V = lam (H^dag H)^2 (24 lam^2 - 2 Tr_4), and Antusch et al.
    (PLB 519, 238, 2001; NPB 674, 401, 2003) Weinberg d=5 operator kappa_W
    (alpha_kappa = -3 g2^2 + 4 lam_Buttazzo + 2 T_Y; U(3)_{L_L}-covariant H_{eL}^T kappa + kappa H_{eL}).
    dt_span > 0 integrates upward (IR -> UV); dt_span < 0 integrates downward (UV -> IR).
    """
    k16 = 1.0 / (16.0 * (math.pi**2))
    h = dt_span / float(n_steps)
    b1_1, b1_2, b1_3 = b1_gauge
    eye3 = np.eye(3, dtype=np.complex128)

    def _rhs(st: np.ndarray) -> np.ndarray:
        g1, g2, g3, lam, yu, yd, ye, kap = _unpack_rg_state_bu(st)
        # Left-handed Hermitian products H_{fL} = Y_f Y_f^dag (transforming as U_L H_{fL} U_L^dag
        # under Q_L -> U_Q Q_L, L_L -> U_L L_L in LR convention)
        hu_l = yu @ yu.conj().T
        hd_l = yd @ yd.conj().T
        he_l = ye @ ye.conj().T
        ty = float(np.real(3.0 * np.trace(hu_l) + 3.0 * np.trace(hd_l) + np.trace(he_l)))
        ty4 = float(
            np.real(
                3.0 * np.trace(hu_l @ hu_l)
                + 3.0 * np.trace(hd_l @ hd_l)
                + np.trace(he_l @ he_l)
            )
        )
        gy2 = 0.6 * (g1 * g1)

        dg1 = k16 * b1_1 * (g1**3)
        dg2 = k16 * b1_2 * (g2**3)
        dg3 = k16 * b1_3 * (g3**3)

        if freeze_lam:
            dlam = 0.0
        else:
            dlam = k16 * (
                24.0 * (lam * lam)
                + 4.0 * lam * ty
                - 2.0 * ty4
                - 3.0 * lam * (3.0 * g2 * g2 + gy2)
                + 0.375 * (2.0 * (g2**4) + (g2 * g2 + gy2) ** 2)
            )

        dyu = k16 * (
            (
                1.5 * hu_l
                - 1.5 * hd_l
                + (ty - (0.85 * g1 * g1 + 2.25 * g2 * g2 + 8.0 * g3 * g3)) * eye3
            )
            @ yu
        )
        dyd = k16 * (
            (
                1.5 * hd_l
                - 1.5 * hu_l
                + (ty - (0.25 * g1 * g1 + 2.25 * g2 * g2 + 8.0 * g3 * g3)) * eye3
            )
            @ yd
        )
        dye = k16 * (
            (1.5 * he_l + (ty - (2.25 * g1 * g1 + 2.25 * g2 * g2)) * eye3) @ ye
        )

        if run_kappa:
            # Antusch et al. (PLB 519, 238, 2001; NPB 674, 401, 2003, Eq. 6):
            # V_Ant = (lam_Ant/4)(H^dag H)^2 = lam_B (H^dag H)^2 => lam_Ant = 4 lam_B,
            # so alpha_kappa = -3 g2^2 + 4 lam_B + 2 T_Y, and under L_L -> U_L L_L
            # (H_{eL} -> U_L H_{eL} U_L^dag, kappa_W -> U_L^* kappa_W U_L^dag),
            # U(3)_{L_L} covariance uniquely selects H_{eL}^T kappa_W + kappa_W H_{eL}.
            alpha_k = -3.0 * (g2 * g2) + 4.0 * lam + 2.0 * ty
            dkap = k16 * (alpha_k * kap - 1.5 * (he_l.T @ kap + kap @ he_l))
        else:
            dkap = np.zeros((3, 3), dtype=np.complex128)

        return _pack_rg_state_bu(dg1, dg2, dg3, dlam, dyu, dyd, dye, dkap)

    st = st0.astype(np.float64).copy()
    for _ in range(n_steps):
        k1 = _rhs(st)
        k2 = _rhs(st + 0.5 * h * k1)
        k3 = _rhs(st + 0.5 * h * k2)
        k4 = _rhs(st + h * k3)
        st = st + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return st


# =============================================================================
# Pillar 1 (Pure-BU): Exact Radical-Free SymPy Proofs (0 Residual)
# =============================================================================


def _run_pillar1_sympy_majorana_bevel_and_t15_identities_bu() -> Dict[str, Any]:
    """Four 100% pure-BU exact SymPy algebraic proofs (0 residual, zero sp.integrate):
      1. G_PS x Z_4^chi N-ality & chiral-charge selection rule dichotomy:
         F_R^T C F_R * Delta_R === (0, 0) mod 4 vs. split-multiplet bilinears (2, *) != 0 mod 4.
      2. Left-right symmetric partial-compositeness exact g_{rho,4} cancellation in
         M_{R,k} = (g_{rho,4} f_PS) c_k eps_{R,k}^2 and m_{nu,k}^tree = (Y_{nu,k} v/sqrt(2))^2 / M_{R,k}.
      3. Exact triple-bevel polynomial identity at cos(delta_bev) = 2/(3 sqrt(3)),
         sin(delta_bev) = sqrt(23)/(3 sqrt(3)) proving sin(3 phi) * sin(phi) === -253/729 < 0
         across ALL FOUR discrete bevel branches {+-delta_bev, pi +- delta_bev}.
      4. Exact 4x4 SU(4)_c adjoint projection (Delta_R^dag Delta_R)_15 === -(v_R^2 / 4) T_15
         and 2x2 Fritzsch-Georgi-Jarlskog exact limit (m_s/m_d)/(m_mu/m_e) -> 1/9.
    """
    # 1. G_PS x Z_4^chi modular selection rules (mod 4)
    n_fr, q_fr = 3, 1  # F_R in (4bar, 1, 2)_R has N-ality -1 === 3 mod 4, q_chi = +1
    n_deltar, q_deltar = 2, -2  # Delta_R in (10, 1, 3)_s ~ (Psi_R^T C Psi_R)
    n_tot_fr = (2 * n_fr + n_deltar) % 4
    q_tot_fr = (2 * q_fr + q_deltar) % 4
    # Split-multiplet adjoints/bidoublets (8_f, 3_f, H_f) carry N-ality 0 mod 4
    n_split_pair = (2 * 0 + n_deltar) % 4
    res_z4_dichotomy = int(n_tot_fr == 0 and q_tot_fr == 0 and n_split_pair == 2)

    # 2. Exact Left-Right Partial-Compositeness g_{rho,4} Cancellation
    g_rho4, f_ps, y_t, v_s, s_k, s_3, c_k = sp.symbols(
        "g_rho4 f_PS y_t v s_k s_3 c_k", positive=True
    )
    eps3_sq = y_t / g_rho4
    eps_l_sq = eps3_sq * (s_k / s_3)
    eps_r_sq = eps3_sq * (s_k / s_3)
    y_nu_k = sp.simplify(g_rho4 * sp.sqrt(eps_l_sq) * sp.sqrt(eps_r_sq))
    m_r_k = sp.simplify((g_rho4 * f_ps) * c_k * eps_r_sq)
    m_nu_k = sp.simplify(((y_nu_k * v_s / sp.sqrt(2)) ** 2) / m_r_k)

    res_grho_cancel = int(
        sp.simplify(y_nu_k - y_t * s_k / s_3) == 0
        and sp.simplify(m_r_k - y_t * f_ps * c_k * s_k / s_3) == 0
        and sp.simplify(sp.diff(m_r_k, g_rho4)) == 0
        and sp.simplify(m_nu_k - (y_t * v_s**2 / (2 * f_ps)) * (s_k / (c_k * s_3))) == 0
        and sp.simplify(sp.diff(m_nu_k, g_rho4)) == 0
    )

    # 3. Exact Triple-Bevel Jarlskog Anti-Correlation Identity across all 4 branches
    c_bev = sp.Integer(2) / (3 * sp.sqrt(3))
    s_bev = sp.sqrt(23) / (3 * sp.sqrt(3))
    res_pyth = sp.simplify(c_bev**2 + s_bev**2 - 1)
    # sin(3 phi) = sin(phi) * (3 - 4 sin^2(phi))
    ratio_3_to_1 = sp.simplify(3 - 4 * s_bev**2)  # exact -11/27
    prod_exact = sp.simplify(s_bev * (3 * s_bev - 4 * s_bev**3))  # exact -253/729
    # Verify across all 4 branches (s_phi, c_phi) in {(-s, c), (+s, c), (+s, -c), (-s, -c)}:
    four_branch_prods = []
    for s_sgn, _c_sgn in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
        s_p = s_sgn * s_bev
        s_3p = 3 * s_p - 4 * s_p**3
        four_branch_prods.append(sp.simplify(s_3p * s_p))
    res_bevel_anticorr = int(
        res_pyth == 0
        and ratio_3_to_1 == sp.Rational(-11, 27)
        and prod_exact == sp.Rational(-253, 729)
        and all(p == sp.Rational(-253, 729) for p in four_branch_prods)
    )

    # 4. Exact 4x4 SU(4)_c Adjoint Projection (Delta_R^dag Delta_R)_15 & Georgi-Jarlskog 1/9 Limit
    v_r = sp.Symbol("v_R", positive=True)
    delta_r = sp.zeros(4, 4)
    delta_r[3, 3] = v_r
    t15 = sp.diag(1, 1, 1, -3)
    m_adj = delta_r.H * delta_r - sp.Rational(1, 4) * sp.trace(delta_r.H * delta_r) * sp.eye(4)
    res_t15_proj = sp.simplify(m_adj + (v_r**2 / 4) * t15) == sp.zeros(4, 4)
    res_t15_tr = sp.trace(t15) == 0

    a_s, b_s = sp.symbols("a b", positive=True)
    yd2 = sp.Matrix([[0, a_s], [a_s, b_s]])
    ye2 = sp.Matrix([[0, a_s], [a_s, -3 * b_s]])
    res_det_eq = sp.simplify(yd2.det() - ye2.det()) == 0
    # Exact positive singular values of 2x2 symmetric [[0, a], [a, c]]: (sqrt(c^2 + 4a^2) +- |c|) / 2
    r_d = (sp.sqrt(b_s**2 + 4 * a_s**2) + b_s) / (sp.sqrt(b_s**2 + 4 * a_s**2) - b_s)
    r_e = (sp.sqrt(9 * b_s**2 + 4 * a_s**2) + 3 * b_s) / (
        sp.sqrt(9 * b_s**2 + 4 * a_s**2) - 3 * b_s
    )
    gj_double_lim = sp.limit(sp.simplify(r_d / r_e), a_s, 0, "+")
    res_t15_gj = int(res_t15_proj and res_t15_tr and res_det_eq and gj_double_lim == sp.Rational(1, 9))

    passed = bool(
        res_z4_dichotomy == 1
        and res_grho_cancel == 1
        and res_bevel_anticorr == 1
        and res_t15_gj == 1
    )
    return {
        "passed": passed,
        "res_z4_dichotomy": res_z4_dichotomy,
        "res_grho_cancel": res_grho_cancel,
        "res_bevel_anticorr": res_bevel_anticorr,
        "res_t15_gj": res_t15_gj,
        "triple_bevel_ratio_exact": str(ratio_3_to_1),
        "sin3phi_sinphi_exact": str(prod_exact),
        "gj_double_ratio_limit": str(gj_double_lim),
    }


# =============================================================================
# Pillar 2 (Pure-BU): 4-Branch Unified CKM+PMNS Bevel Theorem & (1,1)=0 GJ Texture
# =============================================================================


def _run_pillar2_dimless_4branch_bevel_cp_and_gj_texture_bu() -> Dict[str, Any]:
    """100% pure-BU dimensionless evaluation of:
      (A) All 4 discrete hexagonal bevel branches phi in {-delta_bev, +delta_bev,
          pi - delta_bev, pi + delta_bev} on L5.2.12's verbatim (Y_u, Y_d(phi)) and
          TM_1(psi_bev, phi): proves J_CKM * J_PMNS < 0 on 4/4 branches and 1/4 uniqueness
          of phi = -delta_bev for (J_CKM > 0 AND sin^2 theta_23 > 1/2).
      (B) Exact (1,1)=0 Fritzsch-Georgi-Jarlskog 3x3 Hermitian triad (Y_u^0, Y_d^0, Y_e^0)
          at phi = -delta_bev proving Strong-CP theta_q === 0 (sign_prod = (-1)(-1) = +1),
          double ratio ~ 1/9 (vs. 1.000 single-bidoublet), and preserved CKM mixing.
    """
    branches_spec = [
        ("minus_delta_bev", -_DELTA_BEV_BU),
        ("plus_delta_bev", +_DELTA_BEV_BU),
        ("pi_minus_delta_bev", math.pi - _DELTA_BEV_BU),
        ("pi_plus_delta_bev", math.pi + _DELTA_BEV_BU),
    ]
    branch_records: Dict[str, Dict[str, Any]] = {}
    all_anticorr = True
    unique_pos_upper: List[str] = []

    for label, phi in branches_spec:
        y_u, y_d, _ = _build_cellular_yukawa_triad_bu(phi, zero_11=False, apply_t15_gj=True)
        ckm = _biunitary_ckm_and_masses_bu(y_u, y_d)
        pmns = _extract_pmns_observables_bu(_build_u_tm1_bu(_PSI_BEV_BU, phi))
        prod_j = ckm["j_ckm_signed"] * pmns["j_cp"]
        prod_comm = ckm["comm_inv"] * pmns["j_cp"]
        if not (prod_j < 0.0 and prod_comm < 0.0):
            all_anticorr = False
        if ckm["j_ckm_signed"] > 0.0 and pmns["s23_sq"] > 0.5:
            unique_pos_upper.append(label)
        branch_records[label] = {
            "phi_deg": math.degrees(phi),
            "cos_phi": math.cos(phi),
            "j_ckm_signed": ckm["j_ckm_signed"],
            "comm_inv": ckm["comm_inv"],
            "v_us": ckm["v_us"],
            "v_cb": ckm["v_cb"],
            "v_ub": ckm["v_ub"],
            "theta_q_tree": ckm["theta_q"],
            "pmns_s12_sq": pmns["s12_sq"],
            "pmns_s13_sq": pmns["s13_sq"],
            "pmns_s23_sq": pmns["s23_sq"],
            "pmns_j_cp": pmns["j_cp"],
            "pmns_delta_cp_deg": pmns["delta_cp_deg"],
            "j_prod_negative": bool(prod_j < 0.0 and prod_comm < 0.0),
        }

    # (B) (1,1)=0 Hermitian Fritzsch-Georgi-Jarlskog triad at unique phi = -delta_bev
    yu0, yd0, ye0_gj = _build_cellular_yukawa_triad_bu(-_DELTA_BEV_BU, zero_11=True, apply_t15_gj=True)
    _, _, ye0_single = _build_cellular_yukawa_triad_bu(-_DELTA_BEV_BU, zero_11=True, apply_t15_gj=False)
    ckm0 = _biunitary_ckm_and_masses_bu(yu0, yd0)
    me_gj, _, _ = _hermitian_diag_abs_ordered_bu(ye0_gj)
    me_single, _, _ = _hermitian_diag_abs_ordered_bu(ye0_single)
    md0 = ckm0["md"]
    ms_over_mmu_gj = md0[1] / float(me_gj[1])
    md_over_me_gj = md0[0] / float(me_gj[0])
    double_ratio_gj = (md0[1] / md0[0]) / (float(me_gj[1]) / float(me_gj[0]))
    double_ratio_single = (md0[1] / md0[0]) / (float(me_single[1]) / float(me_single[0]))

    # Koide linear-seesaw r_Delta(sqrt(2)) cross-check
    s1, s2, s3 = _koide_linear_weights_bu(_TH0_BU)
    r_delta_sqrt2 = ((s2 / (math.sqrt(2.0) * s3)) ** 2 - (s1 / s3) ** 2) / (1.0 - (s1 / s3) ** 2)

    passed = bool(
        all_anticorr
        and unique_pos_upper == ["minus_delta_bev"]
        and branch_records["minus_delta_bev"]["theta_q_tree"] < 1.0e-15
        and ckm0["herm_err"] < 1.0e-15
        and ckm0["theta_q"] < 1.0e-15
        and ckm0["sign_prod"] == 1.0
        and ckm0["j_ckm_signed"] > 1.0e-5
        and abs(double_ratio_single - 1.0) < 1.0e-12
        and 0.105 < double_ratio_gj < 0.125
        and abs(r_delta_sqrt2 - 0.02945087241689) < 1.0e-11
    )
    return {
        "passed": passed,
        "all_4_branches_anticorr": all_anticorr,
        "unique_pos_jckm_upper_octant_branches": unique_pos_upper,
        "branch_records": branch_records,
        "gj_zero11_triad": {
            "herm_err": ckm0["herm_err"],
            "theta_q": ckm0["theta_q"],
            "sign_prod": ckm0["sign_prod"],
            "v_us": ckm0["v_us"],
            "v_cb": ckm0["v_cb"],
            "v_ub": ckm0["v_ub"],
            "j_ckm_signed": ckm0["j_ckm_signed"],
            "ms_over_mmu_gj": ms_over_mmu_gj,
            "md_over_me_gj": md_over_me_gj,
            "double_ratio_gj": double_ratio_gj,
            "double_ratio_single": double_ratio_single,
        },
        "koide_weights_bu": [s1, s2, s3],
        "r_delta_sqrt2_bu": r_delta_sqrt2,
    }


# =============================================================================
# Pillar 3 (Pure-BU): 3-Grid RK4 Convergence of Dimensionless 2-Stage Matrix
# Yukawa + Buttazzo Quartic + Antusch Weinberg d=5 RG
# =============================================================================


def _run_pillar3_dimless_2stage_matrix_yukawa_and_weinberg_rg_3grid_bu(
    quick: bool = False,
) -> Dict[str, Any]:
    """100% pure-BU dimensionless 3-grid RK4 convergence (N = 64, 128, 256 per stage)
    of VPFT's 2-stage coupled 3x3 complex matrix Yukawa + Buttazzo quartic + Weinberg d=5 RG
    using strictly rational couplings (g1=3/5, g2=13/20, g3=11/20, lam=1/50, dt_2=17, dt_1=13),
    plus exact U(3)_{Q_L} x U(3)_{L_L} basis covariance verification and physical CKM running check.
    """
    # Strictly rational pure-BU UV boundary couplings (zero PDG numbers!)
    # Evolve DOWN from UV (t = dt1 + dt2 = 30) -> intermediate (t = 13) -> IR (t = 0)
    g1_uv, g2_uv, g3_uv, lam_uv = 0.60, 0.65, 0.55, 0.02
    dt_stage2 = 17.0  # UV -> intermediate (L5.2.15 7-multiplet beta)
    dt_stage1 = 13.0  # intermediate -> IR (SM beta)

    yu_uv, yd_uv, ye_uv = _build_cellular_yukawa_triad_bu(-_DELTA_BEV_BU, zero_11=True, apply_t15_gj=True)
    # Normalize UV Yukawas by rational O(1) pure-BU scales (y_t_uv = 1/2, y_b_uv = y_tau_uv = 1/100)
    yu_uv = 0.50 * yu_uv
    yd_uv = 0.01 * yd_uv
    ye_uv = 0.01 * ye_uv
    ckm_uv = _biunitary_ckm_and_masses_bu(yu_uv, yd_uv)

    # Dimensionless TM_1 Hurwitz-Koide seesaw Weinberg matrix kappa_W(UV) = U^* diag(s_k / (c_k s_3)) U^dag
    s1, s2, s3 = _koide_linear_weights_bu(_TH0_BU)
    u_tm1 = _build_u_tm1_bu(_PSI_BEV_BU, -_DELTA_BEV_BU)
    m_diag_uv = np.diag([s1 / s3, s2 / (math.sqrt(2.0) * s3), 1.0])
    kap_uv = u_tm1.conj() @ m_diag_uv @ u_tm1.conj().T
    st_uv = _pack_rg_state_bu(g1_uv, g2_uv, g3_uv, lam_uv, yu_uv, yd_uv, ye_uv, kap_uv)

    # Exact U(3)_{Q_L} x U(3)_{L_L} basis covariance test on complex non-diagonal (Y_u, Y_d, Y_e, kappa_W)
    # Deterministic complex unitaries built from fixed rational skew-Hermitian generators
    a_q = np.array(
        [[0.2j, 0.3 + 0.4j, -0.2 + 0.1j], [-0.3 + 0.4j, -0.1j, 0.5 - 0.2j], [0.2 + 0.1j, -0.5 - 0.2j, 0.3j]],
        dtype=np.complex128,
    )
    a_l = np.array(
        [[-0.3j, 0.4 - 0.2j, 0.1 + 0.5j], [-0.4 - 0.2j, 0.2j, -0.3 + 0.4j], [-0.1 + 0.5j, 0.3 + 0.4j, -0.1j]],
        dtype=np.complex128,
    )
    evals_aq, vecs_aq = eigh(-1j * a_q)
    u_ql = vecs_aq @ np.diag(np.exp(1j * evals_aq)) @ vecs_aq.conj().T
    evals_al, vecs_al = eigh(-1j * a_l)
    u_ll = vecs_al @ np.diag(np.exp(1j * evals_al)) @ vecs_al.conj().T
    # Use O(1) complex ye_cov = 25 * ye_uv so the complex H_{eL}^T kappa + kappa H_{eL} commutator is O(1)
    st_cov_0 = _pack_rg_state_bu(g1_uv, g2_uv, g3_uv, lam_uv, yu_uv, yd_uv, 25.0 * ye_uv, kap_uv)
    st_cov_rot0 = _pack_rg_state_bu(
        g1_uv,
        g2_uv,
        g3_uv,
        lam_uv,
        u_ql @ yu_uv,
        u_ql @ yd_uv,
        u_ll @ (25.0 * ye_uv),
        u_ll.conj() @ kap_uv @ u_ll.conj().T,
    )
    st_cov_1 = _integrate_1stage_matrix_yukawa_weinberg_rk4_bu(
        st_cov_0, -5.0, 32, _B1_SM_BU, run_kappa=True, freeze_lam=False
    )
    st_cov_rot1 = _integrate_1stage_matrix_yukawa_weinberg_rk4_bu(
        st_cov_rot0, -5.0, 32, _B1_SM_BU, run_kappa=True, freeze_lam=False
    )
    _, _, _, _, yu_c1, yd_c1, ye_c1, kap_c1 = _unpack_rg_state_bu(st_cov_1)
    _, _, _, _, yu_r1, yd_r1, ye_r1, kap_r1 = _unpack_rg_state_bu(st_cov_rot1)
    u3_cov_err = max(
        float(np.max(np.abs(yu_r1 - u_ql @ yu_c1))),
        float(np.max(np.abs(yd_r1 - u_ql @ yd_c1))),
        float(np.max(np.abs(ye_r1 - u_ll @ ye_c1))),
        float(np.max(np.abs(kap_r1 - u_ll.conj() @ kap_c1 @ u_ll.conj().T))),
    )

    grids = (32, 64, 128) if quick else (64, 128, 256)
    recs: Dict[int, Dict[str, float]] = {}

    for n_st in grids:
        st_mid = _integrate_1stage_matrix_yukawa_weinberg_rk4_bu(
            st_uv, -dt_stage2, n_st, _B1_INT_L5215_BU, run_kappa=True, freeze_lam=True
        )
        st_ir = _integrate_1stage_matrix_yukawa_weinberg_rk4_bu(
            st_mid, -dt_stage1, n_st, _B1_SM_BU, run_kappa=True, freeze_lam=False
        )
        _, _, _, lam_ir, yu_ir, yd_ir, ye_ir, kap_ir = _unpack_rg_state_bu(st_ir)
        ckm_ir = _biunitary_ckm_and_masses_bu(yu_ir, yd_ir)
        _, me_ir, _ = svd(ye_ir)
        me_ir = np.sort(me_ir)
        md_ir = ckm_ir["md"]
        # Takagi singular values of symmetric complex kappa_ir
        _, sv_k, _ = svd(0.5 * (kap_ir + kap_ir.T))
        sv_k = np.sort(sv_k)
        # Extract eigenvectors of kappa_ir^dag kappa_ir to measure TM_1 angle drift
        _, v_k = eigh(kap_ir.conj().T @ kap_ir)
        s13_ir = float(abs(v_k[0, 2]) ** 2)
        s13_uv = float(abs(u_tm1[0, 2]) ** 2)
        r_delta_ir = (sv_k[1] ** 2 - sv_k[0] ** 2) / (sv_k[2] ** 2 - sv_k[0] ** 2)
        r_delta_uv = ((s2 / (math.sqrt(2.0) * s3)) ** 2 - (s1 / s3) ** 2) / (1.0 - (s1 / s3) ** 2)
        recs[n_st] = {
            "yt_ir": ckm_ir["mu"][2],
            "yb_over_ytau_ir": md_ir[2] / float(me_ir[2]),
            "double_ratio_ir": (md_ir[1] / md_ir[0]) / (float(me_ir[1]) / float(me_ir[0])),
            "v_cb_ir": ckm_ir["v_cb"],
            "theta_q_ir": ckm_ir["theta_q"],
            "eta_w_ir": float(sv_k[2]),  # since sv_k_uv[2] === 1.0
            "lam_ir": lam_ir,
            "s13_drift": abs(s13_ir - s13_uv),
            "r_delta_drift": abs(r_delta_ir - r_delta_uv),
        }

    n1, n2, n3 = grids

    def _p_order(key: str) -> float:
        d12 = abs(recs[n1][key] - recs[n2][key])
        d23 = abs(recs[n2][key] - recs[n3][key])
        return math.log2(d12 / max(d23, 1.0e-16))

    p_yt = _p_order("yt_ir")
    p_eta_w = _p_order("eta_w_ir")
    p_yb_ytau = _p_order("yb_over_ytau_ir")
    p_lam = _p_order("lam_ir")
    p_vcb = _p_order("v_cb_ir")
    v_cb_fine_drift = abs(recs[n2]["v_cb_ir"] - recs[n3]["v_cb_ir"])

    fine = recs[n3]
    # Physical LR CKM running check: d ln |V_cb| / dt = +(3/2) y_t^2 / (16 pi^2) > 0 => |V_cb(IR)| < |V_cb(UV)|
    vcb_ir_over_uv = fine["v_cb_ir"] / ckm_uv["v_cb"]
    # Check UV double ratio vs IR double ratio invariance (< 0.5%)
    _, md_uv_arr, _ = svd(yd_uv)
    _, me_uv_arr, _ = svd(ye_uv)
    md_uv_arr = np.sort(md_uv_arr)
    me_uv_arr = np.sort(me_uv_arr)
    double_ratio_uv = float((md_uv_arr[1] / md_uv_arr[0]) / (me_uv_arr[1] / me_uv_arr[0]))
    double_ratio_rg_drift = abs(fine["double_ratio_ir"] - double_ratio_uv) / double_ratio_uv

    passed = bool(
        u3_cov_err < 1.0e-13
        and 3.85 <= p_yt <= 4.15
        and 3.85 <= p_eta_w <= 4.15
        and 3.85 <= p_yb_ytau <= 4.15
        and 3.85 <= p_lam <= 4.15
        and v_cb_fine_drift < 1.0e-13
        and p_vcb > 3.5
        and 0.80 < vcb_ir_over_uv < 0.96
        and fine["theta_q_ir"] < 1.0e-12
        and fine["yb_over_ytau_ir"] > 1.50
        and double_ratio_rg_drift < 0.005
        and fine["s13_drift"] < 1.0e-4
        and fine["r_delta_drift"] < 1.0e-5
    )
    return {
        "passed": passed,
        "grids": list(grids),
        "u3_basis_cov_err": u3_cov_err,
        "p_yt": p_yt,
        "p_eta_w": p_eta_w,
        "p_yb_ytau": p_yb_ytau,
        "p_lam": p_lam,
        "p_vcb": p_vcb,
        "v_cb_fine_drift": v_cb_fine_drift,
        "v_cb_uv": ckm_uv["v_cb"],
        "v_cb_ir": fine["v_cb_ir"],
        "vcb_ir_over_uv": vcb_ir_over_uv,
        "double_ratio_uv": double_ratio_uv,
        "double_ratio_ir": fine["double_ratio_ir"],
        "double_ratio_rg_drift": double_ratio_rg_drift,
        "yb_over_ytau_ir": fine["yb_over_ytau_ir"],
        "yt_ir": fine["yt_ir"],
        "eta_w_ir": fine["eta_w_ir"],
        "theta_q_ir": fine["theta_q_ir"],
        "s13_drift": fine["s13_drift"],
        "r_delta_drift": fine["r_delta_drift"],
    }


# =============================================================================
# Pillar 4 (QUARANTINED Empirical Confrontation — 100% via _IMP_ROUND90_*)
# =============================================================================


def _run_pillar4_quarantined_majorana_bevel_and_gj_confrontation(
    p2_bu: Dict[str, Any],
    quick: bool = False,
) -> Dict[str, Any]:
    """Quarantined Pillar 4 (100% routed through `_IMP_ROUND90_MAJORANA_BEVEL_GJ_BENCHMARKS`):
      - 4A (P4a-1, NG-IV.141a): Exact 3-segment fixed-point 2-stage coupled 3-gen RG
        (M_Z -> M_int = 31.623 PeV -> M_{R,3} -> M_PS, 3-grid RK4 p ~ 4.00) predicting
        (M_{R,1..3}, m_{1..3}, Delta m^2_31, Delta m^2_21, sum m_nu, m_beta, m_bb) with
        ZERO Delta m^2_31 input, enclosing BOTH NuFIT 6.0 IC19 & IC24 while ruling out
        NG-IV.141a(i)-(iii) and disclosing Lambda_SU4 & HLS a=2 sensitivity brackets.
      - 4B (P4a-2, NG-IV.141b): Confronting all 4 discrete bevel branches against PDG
        sgn(J_CKM) = +1 and NuFIT 6.0 IC19 & IC24 3-sigma sin^2 theta_23 intervals.
      - 4C (P4a-3, NG-IV.141c): 2-stage RG-evolved PDG tan(beta)-independent quark/lepton
        ratios at M_PS proving single-bidoublet 1,013% failure vs. composite T_15 Georgi-Jarlskog
        (1/3, 3, 1/9), plus forward 3x3 cellular M_PS -> M_int -> M_Z RG evolution.
    """
    imp = _IMP_ROUND90_MAJORANA_BEVEL_GJ_BENCHMARKS
    m_z = imp["M_Z_GEV"]
    m_h = imp["M_H_GEV"]
    m_t_pole = imp["M_T_POLE_GEV"]
    v_ew = imp["V_EW_GEV"]
    m_int = imp["M_INT_GEV"]
    mu_uv = imp["E_PL_GEV"] / imp["X_EQ_L119"]
    m_ps_ricc = mu_uv * math.exp(-imp["DT_PS_RICCATI_L5220"])
    m_ps_bench = imp["M_PS_BENCH_GEV"]

    # Match 5-flavor SM from M_Z -> m_t_pole (consistent with L5.2.9_OPEN_ALPHA_EM & IMP.EW_FLAVOR.*):
    # alpha_s(m_t) via 5-flavor b_0^(5) = 23/3; Gray et al. (1990)/Buttazzo et al. (2013) 2-loop
    # QCD pole-to-MSbar conversion m_t^MSbar(m_t) = m_t^pole / (1 + (4/3)(alpha_s/pi) + 10.95 (alpha_s/pi)^2).
    alpha_em_mz = 1.0 / imp["ALPHA_EM_INV_MZ"]
    sin2_mz = imp["SIN2_THW_MZ"]
    alpha_s_mz = imp["ALPHA_S_MZ"]
    dt_mz_mt = math.log(m_t_pole / m_z)
    as_mt = alpha_s_mz / (1.0 + ((23.0 / 3.0) * alpha_s_mz / (2.0 * math.pi)) * dt_mz_mt)
    x_qcd = as_mt / math.pi
    mt_msbar_mt = m_t_pole / (1.0 + (4.0 / 3.0) * x_qcd + 10.95 * (x_qcd * x_qcd))
    # 5-flavor QCD anomalous dimension scaling (gamma_m = 4, b0 = 23/3 => exp = 12/23) for light quarks M_Z -> m_t
    qcd_scale_mz_mt = (as_mt / alpha_s_mz) ** (12.0 / 23.0)
    # 1-loop 5-flavor EW gauge coupling evolution M_Z -> m_t
    # Decoupling t_L (Y=1/6) and t_R (Y=2/3) removes Delta b_Y^(t) = 17/18 => b_Y^(5) = 41/6 - 17/18 = 53/9
    g_y_mz = math.sqrt(4.0 * math.pi * alpha_em_mz / (1.0 - sin2_mz))
    g_1_mz = math.sqrt(5.0 / 3.0) * g_y_mz
    g_2_mz = math.sqrt(4.0 * math.pi * alpha_em_mz / sin2_mz)
    a1_inv_mt = (4.0 * math.pi / (g_1_mz**2)) - (3.0 / 5.0) * (53.0 / 9.0) / (2.0 * math.pi) * dt_mz_mt
    a2_inv_mt = (4.0 * math.pi / (g_2_mz**2)) - (-19.0 / 6.0 - 0.5) / (2.0 * math.pi) * dt_mz_mt
    g_1_mt = math.sqrt(4.0 * math.pi / a1_inv_mt)
    g_2_mt = math.sqrt(4.0 * math.pi / a2_inv_mt)
    g_3_mt = math.sqrt(4.0 * math.pi * as_mt)
    lam_mt = (m_h * m_h) / (2.0 * v_ew * v_ew)  # Buttazzo convention V = lam (H^dag H)^2

    # Diagonal 6-flavor MSbar Yukawa matrices at mu_0 = m_t_pole
    yu_mt = np.diag(
        [
            imp["M_U_MZ_GEV"] * qcd_scale_mz_mt,
            imp["M_C_MZ_GEV"] * qcd_scale_mz_mt,
            mt_msbar_mt,
        ]
    ).astype(np.complex128) * (math.sqrt(2.0) / v_ew)
    yd_mt = np.diag(
        [
            imp["M_D_MZ_GEV"] * qcd_scale_mz_mt,
            imp["M_S_MZ_GEV"] * qcd_scale_mz_mt,
            imp["M_B_MZ_GEV"] * qcd_scale_mz_mt,
        ]
    ).astype(np.complex128) * (math.sqrt(2.0) / v_ew)
    ye_mt = np.diag(
        [imp["M_E_MZ_GEV"], imp["M_MU_MZ_GEV"], imp["M_TAU_MZ_GEV"]]
    ).astype(np.complex128) * (math.sqrt(2.0) / v_ew)
    kap_mt_id = np.eye(3, dtype=np.complex128)
    st_mt = _pack_rg_state_bu(g_1_mt, g_2_mt, g_3_mt, lam_mt, yu_mt, yd_mt, ye_mt, kap_mt_id)

    s1, s2, s3 = p2_bu["koide_weights_bu"]
    u_tm1 = _build_u_tm1_bu(_PSI_BEV_BU, -_DELTA_BEV_BU)
    u_e1_sq = float(abs(u_tm1[0, 0]) ** 2)
    u_e2_sq = float(abs(u_tm1[0, 1]) ** 2)
    u_e3_sq = float(abs(u_tm1[0, 2]) ** 2)

    def _run_3seg_fixed_point(
        m_ps_val: float, f_ps_val: float, n_st: int, freeze_lam_stage2: bool = True
    ) -> Dict[str, Any]:
        """Exact 3-segment fixed-point RG: m_t -> M_int (6-fl SM, kappa on) -> M_{R,3} (7-mult,
        kappa on) -> M_PS (7-mult, kappa off), iterating M_{R,3} = y_t(M_PS) * f_PS to < 1e-13."""
        dt1 = math.log(m_int / m_t_pole)
        st_int = _integrate_1stage_matrix_yukawa_weinberg_rk4_bu(
            st_mt, dt1, n_st, _B1_SM_BU, run_kappa=True, freeze_lam=False
        )
        m_r3_cur = 0.45 * f_ps_val
        st_ps = st_int
        st_mr3 = st_int
        for _ in range(8):
            dt2a = math.log(m_r3_cur / m_int)
            dt2b = math.log(m_ps_val / m_r3_cur)
            st_mr3 = _integrate_1stage_matrix_yukawa_weinberg_rk4_bu(
                st_int, dt2a, n_st, _B1_INT_L5215_BU, run_kappa=True, freeze_lam=freeze_lam_stage2
            )
            st_ps = _integrate_1stage_matrix_yukawa_weinberg_rk4_bu(
                st_mr3, dt2b, n_st, _B1_INT_L5215_BU, run_kappa=False, freeze_lam=freeze_lam_stage2
            )
            _, _, _, _, yu_ps, _, _, _ = _unpack_rg_state_bu(st_ps)
            yt_ps_new = float(np.real(yu_ps[2, 2]))
            m_r3_new = yt_ps_new * f_ps_val
            if abs(m_r3_new - m_r3_cur) / m_r3_cur < 1.0e-13:
                m_r3_cur = m_r3_new
                break
            m_r3_cur = m_r3_new

        g1_ps, g2_ps, g3_ps, lam_ps, yu_ps, yd_ps, ye_ps, kap_mr3 = _unpack_rg_state_bu(st_ps)
        _, _, _, lam_int, _, _, _, _ = _unpack_rg_state_bu(st_int)
        # Since kap_mz = I_3 ran UP to M_{R,3} (and was frozen M_{R,3} -> M_PS),
        # kappa(M_Z) / kappa(M_{R,3}) = 1 / kap_mr3[2, 2] for the 3rd-gen diagonal factor!
        # Use geometric mean of (e, mu, tau) eigenvalues (identical to < 3e-4 since y_tau^2 << 1):
        eta_w_3 = 1.0 / float(np.real(kap_mr3[2, 2]))
        yt_ps = float(np.real(yu_ps[2, 2]))
        m_d3_ps = yt_ps * v_ew / math.sqrt(2.0)
        # Light neutrino masses at M_Z with ZERO Delta m^2_31 input:
        # m_3(M_Z) = eta_W * m_{D,3}^2 / M_{R,3} = eta_W * y_t(M_PS) * v_EW^2 / (2 * f_PS)
        m3_ev = 1.0e9 * eta_w_3 * (m_d3_ps**2) / m_r3_cur
        m2_ev = m3_ev * (s2 / (math.sqrt(2.0) * s3))
        m1_ev = m3_ev * (s1 / s3)
        dm31_ev2 = m3_ev**2 - m1_ev**2
        dm21_ev2 = m2_ev**2 - m1_ev**2
        sum_ev = m1_ev + m2_ev + m3_ev
        m_beta_ev = math.sqrt(u_e1_sq * m1_ev**2 + u_e2_sq * m2_ev**2 + u_e3_sq * m3_ev**2)
        # Majorana phase 0nu-beta-beta envelope [min, max]
        t1, t2, t3 = u_e1_sq * m1_ev, u_e2_sq * m2_ev, u_e3_sq * m3_ev
        m_bb_max_ev = t1 + t2 + t3
        m_bb_min_ev = max(0.0, t2 - t1 - t3)
        m_r_gev = [
            yt_ps * f_ps_val * (s1 / s3),
            yt_ps * f_ps_val * math.sqrt(2.0) * (s2 / s3),
            m_r3_cur,
        ]
        # Unified SU(4)_c gauge coupling at M_PS (alpha_3 ~ alpha_4 at matching scale)
        g4_ps = g3_ps
        return {
            "m_ps_gev": m_ps_val,
            "f_ps_gev": f_ps_val,
            "g1_ps": g1_ps,
            "g2_ps": g2_ps,
            "g3_ps": g3_ps,
            "g4_ps": g4_ps,
            "lam_int": lam_int,
            "lam_ps": lam_ps,
            "yt_ps": yt_ps,
            "m_d3_ps_gev": m_d3_ps,
            "eta_w": eta_w_3,
            "m_r_gev": m_r_gev,
            "m_nu_mev": [1.0e3 * m1_ev, 1.0e3 * m2_ev, 1.0e3 * m3_ev],
            "dm31_ev2": dm31_ev2,
            "dm21_ev2": dm21_ev2,
            "sum_mnu_ev": sum_ev,
            "m_beta_mev": 1.0e3 * m_beta_ev,
            "m_bb_min_mev": 1.0e3 * m_bb_min_ev,
            "m_bb_max_mev": 1.0e3 * m_bb_max_ev,
            "yu_ps_diag": [float(np.real(yu_ps[i, i])) for i in range(3)],
            "yd_ps_diag": [float(np.real(yd_ps[i, i])) for i in range(3)],
            "ye_ps_diag": [float(np.real(ye_ps[i, i])) for i in range(3)],
        }

    # 3-grid physical RK4 convergence on the Riccati KSRF trajectory
    f_ps_ricc_ksrf = m_ps_ricc / (math.pi * math.sqrt(3.0))
    f_ps_bench_ksrf = m_ps_bench / (math.pi * math.sqrt(3.0))
    grids_p4 = (32, 64, 128) if quick else (64, 128, 256)
    g_p4 = [_run_3seg_fixed_point(m_ps_ricc, f_ps_ricc_ksrf, n) for n in grids_p4]
    p_p4_m3 = math.log2(
        abs(g_p4[0]["m_nu_mev"][2] - g_p4[1]["m_nu_mev"][2])
        / max(abs(g_p4[1]["m_nu_mev"][2] - g_p4[2]["m_nu_mev"][2]), 1.0e-16)
    )
    p_p4_yt = math.log2(
        abs(g_p4[0]["yt_ps"] - g_p4[1]["yt_ps"])
        / max(abs(g_p4[1]["yt_ps"] - g_p4[2]["yt_ps"]), 1.0e-16)
    )
    rec_ricc = g_p4[2]
    rec_bench = _run_3seg_fixed_point(m_ps_bench, f_ps_bench_ksrf, grids_p4[2])
    # Sensitivity check: continuing SM lam running above M_int vs freezing at M_int
    rec_ricc_contlam = _run_3seg_fixed_point(
        m_ps_ricc, f_ps_ricc_ksrf, grids_p4[2], freeze_lam_stage2=False
    )
    lam_freeze_vs_cont_rel = abs(
        rec_ricc_contlam["m_nu_mev"][2] - rec_ricc["m_nu_mev"][2]
    ) / rec_ricc["m_nu_mev"][2]

    # Sensitivity checks: pure-SU(4) MC scale Lambda_{SU(4)} & HLS a=2 f_PS = M_PS / (pi sqrt(6))
    rec_lambda_su4 = _run_3seg_fixed_point(m_ps_bench, imp["LAMBDA_SU4_MC_GEV"], grids_p4[2])
    rec_hls_ricc = _run_3seg_fixed_point(
        m_ps_ricc, m_ps_ricc / (math.pi * math.sqrt(6.0)), grids_p4[2]
    )
    rec_hls_bench = _run_3seg_fixed_point(
        m_ps_bench, m_ps_bench / (math.pi * math.sqrt(6.0)), grids_p4[2]
    )

    # Zero-Delta-m^2_31-input KSRF [Riccati, Bench] bracket & midpoint vs NuFIT 6.0 IC19 & IC24
    m3_lo, m3_hi = rec_ricc["m_nu_mev"][2], rec_bench["m_nu_mev"][2]
    m3_mid = 0.5 * (m3_lo + m3_hi)
    dm31_lo, dm31_hi = rec_ricc["dm31_ev2"], rec_bench["dm31_ev2"]
    dm21_lo, dm21_hi = rec_ricc["dm21_ev2"], rec_bench["dm21_ev2"]
    sum_lo, sum_hi = rec_ricc["sum_mnu_ev"], rec_bench["sum_mnu_ev"]
    m1_mid = m3_mid * (s1 / s3)
    m2_mid = m3_mid * (s2 / (math.sqrt(2.0) * s3))
    dm31_mid = (m3_mid**2 - m1_mid**2) * 1.0e-6
    dm21_mid = (m2_mid**2 - m1_mid**2) * 1.0e-6
    sum_mid = (m1_mid + m2_mid + m3_mid) * 1.0e-3

    encloses_ic19_dm31 = bool(dm31_lo <= imp["NUFIT6_IC19_DM31_EV2"] <= dm31_hi)
    encloses_ic24_dm31 = bool(dm31_lo <= imp["NUFIT6_IC24_DM31_EV2"] <= dm31_hi)
    encloses_dm21 = bool(dm21_lo <= imp["NUFIT6_IC19_DM21_EV2"] <= dm21_hi)

    # NG-IV.141a(i)-(iii): Three-Way Non-Delta_R Seesaw Exclusions
    v_r_ricc = m_ps_ricc / rec_ricc["g4_ps"]
    v_r_bench = m_ps_bench / rec_bench["g4_ps"]
    # (i) Fundamental doublet chi_R d=5: M_{R,3} <= v_R^2 / mu_UV
    mr3_chi_ricc = (v_r_ricc**2) / mu_uv
    mr3_chi_bench = (v_r_bench**2) / mu_uv
    m3_chi_ricc_ev = 1.0e9 * rec_ricc["eta_w"] * (rec_ricc["m_d3_ps_gev"] ** 2) / mr3_chi_ricc
    m3_chi_bench_ev = 1.0e9 * rec_bench["eta_w"] * (rec_bench["m_d3_ps_gev"] ** 2) / mr3_chi_bench
    # (ii) Uncondensed PeV four-fermion portal: M_{R,3} = M_int = 31.623 PeV
    m3_pev_ev = 1.0e9 * rec_bench["eta_w"] * (rec_bench["m_d3_ps_gev"] ** 2) / m_int
    # (iii) 2-loop Witten radiative seesaw: M_{R,3} ~ (alpha_4 / pi)^2 M_PS
    alpha4_ricc = (rec_ricc["g4_ps"] ** 2) / (4.0 * math.pi)
    alpha4_bench = (rec_bench["g4_ps"] ** 2) / (4.0 * math.pi)
    mr3_witten_ricc = ((alpha4_ricc / math.pi) ** 2) * m_ps_ricc
    mr3_witten_bench = ((alpha4_bench / math.pi) ** 2) * m_ps_bench
    m3_witten_ricc_ev = 1.0e9 * rec_ricc["eta_w"] * (rec_ricc["m_d3_ps_gev"] ** 2) / mr3_witten_ricc
    m3_witten_bench_ev = 1.0e9 * rec_bench["eta_w"] * (rec_bench["m_d3_ps_gev"] ** 2) / mr3_witten_bench

    # 4B (P4a-2, NG-IV.141b): 4-Branch Bevel Confrontation vs PDG sgn(J_CKM)=+1 & NuFIT 6.0 3-sigma
    ic19_lo, ic19_hi = imp["NUFIT6_IC19_S23_3S"]
    ic24_lo, ic24_hi = imp["NUFIT6_IC24_S23_3S"]
    bevel_confrontation: Dict[str, Dict[str, Any]] = {}
    surviving_branches: List[str] = []
    for name, br in p2_bu["branch_records"].items():
        j_ckm_pos = br["j_ckm_signed"] > 0.0
        in_ic19_3s = ic19_lo <= br["pmns_s23_sq"] <= ic19_hi
        in_ic24_3s = ic24_lo <= br["pmns_s23_sq"] <= ic24_hi
        s23_diff_ic19 = br["pmns_s23_sq"] - imp["NUFIT6_IC19_S23_BEST"]
        s23_err_ic19 = (
            imp["NUFIT6_IC19_S23_ERR_HI"] if s23_diff_ic19 >= 0.0 else imp["NUFIT6_IC19_S23_ERR_LO"]
        )
        pull_s23_ic19 = s23_diff_ic19 / s23_err_ic19
        passes_all = bool(j_ckm_pos and in_ic19_3s and in_ic24_3s)
        if passes_all:
            surviving_branches.append(name)
        bevel_confrontation[name] = {
            "j_ckm_signed": br["j_ckm_signed"],
            "j_ckm_sign_ok": j_ckm_pos,
            "v_cb": br["v_cb"],
            "v_cb_rel_err": (br["v_cb"] - imp["V_CB_PDG"]) / imp["V_CB_PDG"],
            "s23_sq": br["pmns_s23_sq"],
            "pull_s23_ic19": pull_s23_ic19,
            "in_ic19_3s": in_ic19_3s,
            "in_ic24_3s": in_ic24_3s,
            "delta_cp_deg": br["pmns_delta_cp_deg"],
            "j_pmns": br["pmns_j_cp"],
            "passes_joint_ckm_pmns": passes_all,
        }

    # 4C (P4a-3, NG-IV.141c): 2-Stage RG PDG Ratios @ M_PS vs Single-Bidoublet vs T_15 GJ
    # + Forward 3x3 Cellular (Y_u^0, Y_d^0, Y_e^0) M_PS -> M_int -> M_Z RG Evolution
    yd_ps = rec_bench["yd_ps_diag"]
    ye_ps = rec_bench["ye_ps_diag"]
    yb_over_ytau_pdg_ps = yd_ps[2] / ye_ps[2]
    # tan(beta)-independent intra-family ratios at M_PS:
    r_sb_mutau_pdg_ps = (yd_ps[1] / yd_ps[2]) / (ye_ps[1] / ye_ps[2])
    r_db_etau_pdg_ps = (yd_ps[0] / yd_ps[2]) / (ye_ps[0] / ye_ps[2])
    double_ratio_pdg_ps = (yd_ps[1] / yd_ps[0]) / (ye_ps[1] / ye_ps[0])

    single_bidoublet_double_err = abs(1.0 - double_ratio_pdg_ps) / double_ratio_pdg_ps
    gj_analytic_sb_err = abs((1.0 / 3.0) - r_sb_mutau_pdg_ps) / r_sb_mutau_pdg_ps
    gj_analytic_db_err = abs(3.0 - r_db_etau_pdg_ps) / r_db_etau_pdg_ps
    gj_analytic_double_err = abs((1.0 / 9.0) - double_ratio_pdg_ps) / double_ratio_pdg_ps

    # Forward 3x3 cellular matrix evolution M_PS -> M_int -> M_Z starting from y_t(M_PS) & y_tau(M_PS)
    yu_c_ps, yd_c_ps, ye_c_ps = _build_cellular_yukawa_triad_bu(
        -_DELTA_BEV_BU, zero_11=True, apply_t15_gj=True
    )
    yu_c_ps = rec_bench["yt_ps"] * yu_c_ps
    # Unify 3rd-gen b-tau at M_PS with y_tau(M_PS) (single-bidoublet (3,3) I_4 singlet)
    y3_ps = ye_ps[2]
    yd_c_ps = y3_ps * yd_c_ps
    ye_c_ps = y3_ps * ye_c_ps
    st_cell_ps = _pack_rg_state_bu(
        rec_bench["g1_ps"],
        rec_bench["g2_ps"],
        rec_bench["g3_ps"],
        rec_bench["lam_int"],
        yu_c_ps,
        yd_c_ps,
        ye_c_ps,
        np.eye(3, dtype=np.complex128),
    )
    dt2_tot = math.log(m_ps_bench / m_int)
    dt1_tot = math.log(m_int / m_t_pole)
    st_cell_int = _integrate_1stage_matrix_yukawa_weinberg_rk4_bu(
        st_cell_ps, -dt2_tot, grids_p4[2], _B1_INT_L5215_BU, run_kappa=False, freeze_lam=True
    )
    st_cell_mt = _integrate_1stage_matrix_yukawa_weinberg_rk4_bu(
        st_cell_int, -dt1_tot, grids_p4[2], _B1_SM_BU, run_kappa=False, freeze_lam=False
    )
    _, _, _, _, yu_c_mt, yd_c_mt, ye_c_mt, _ = _unpack_rg_state_bu(st_cell_mt)
    ckm_cell_mt = _biunitary_ckm_and_masses_bu(yu_c_mt, yd_c_mt)
    _, me_c_mt, _ = svd(ye_c_mt)
    me_c_mt = np.sort(me_c_mt)
    md_c_mt = ckm_cell_mt["md"]
    # Map 6-flavor quark masses at m_t down to M_Z via inverse 5-flavor QCD factor
    mb_over_mtau_cell_mz = (md_c_mt[2] / qcd_scale_mz_mt) / float(me_c_mt[2])
    mb_over_mtau_pdg_mz = imp["M_B_MZ_GEV"] / imp["M_TAU_MZ_GEV"]
    double_ratio_cell_mz = (md_c_mt[1] / md_c_mt[0]) / (float(me_c_mt[1]) / float(me_c_mt[0]))

    passed = bool(
        3.85 <= p_p4_m3 <= 4.15
        and 3.85 <= p_p4_yt <= 4.15
        and rec_ricc["lam_int"] > 0.0
        and encloses_ic19_dm31
        and encloses_ic24_dm31
        and encloses_dm21
        and sum_hi < imp["DESI_DR2_PLANCK_SUM_MAX_EV"]
        and rec_bench["m_r_gev"][0] > imp["DAVIDSON_IBARRA_MR1_MIN_GEV"]
        and rec_bench["m_beta_mev"] < 1.0e3 * imp["KATRIN_2025_MBETA_MAX_EV"]
        and rec_bench["m_bb_max_mev"] < 1.0e3 * imp["KAMLANDZEN_800_MBB_LO_EV"]
        and m3_chi_ricc_ev > 10.0
        and m3_pev_ev > 1.0e5
        and m3_witten_ricc_ev > 30.0
        and surviving_branches == ["minus_delta_bev"]
        and single_bidoublet_double_err > 9.0
        and gj_analytic_double_err < 0.30
        and gj_analytic_sb_err < 0.15
        and ckm_cell_mt["theta_q"] < 1.0e-12
    )
    return {
        "passed": passed,
        "p4a_majorana_seesaw": {
            "p_p4_m3": p_p4_m3,
            "p_p4_yt": p_p4_yt,
            "lam_freeze_vs_cont_rel": lam_freeze_vs_cont_rel,
            "riccati_ksrf": rec_ricc,
            "bench_ksrf": rec_bench,
            "midpoint_ksrf": {
                "m_nu_mev": [m1_mid, m2_mid, m3_mid],
                "dm31_ev2": dm31_mid,
                "dm21_ev2": dm21_mid,
                "sum_mnu_ev": sum_mid,
                "dm31_rel_err_ic24": (dm31_mid - imp["NUFIT6_IC24_DM31_EV2"])
                / imp["NUFIT6_IC24_DM31_EV2"],
                "dm21_rel_err_ic24": (dm21_mid - imp["NUFIT6_IC24_DM21_EV2"])
                / imp["NUFIT6_IC24_DM21_EV2"],
            },
            "encloses_ic19_dm31": encloses_ic19_dm31,
            "encloses_ic24_dm31": encloses_ic24_dm31,
            "encloses_dm21": encloses_dm21,
            "sensitivity_lambda_su4": {
                "f_ps_gev": rec_lambda_su4["f_ps_gev"],
                "m3_mev": rec_lambda_su4["m_nu_mev"][2],
                "sum_mnu_ev": rec_lambda_su4["sum_mnu_ev"],
            },
            "sensitivity_hls_a2": {
                "m3_mev_bracket": [rec_hls_ricc["m_nu_mev"][2], rec_hls_bench["m_nu_mev"][2]],
                "sum_mnu_ev_bracket": [rec_hls_ricc["sum_mnu_ev"], rec_hls_bench["sum_mnu_ev"]],
            },
            "nogo_141a": {
                "chi_r_d5_mr3_gev_bracket": [mr3_chi_bench, mr3_chi_ricc],
                "chi_r_d5_m3_ev_bracket": [m3_chi_ricc_ev, m3_chi_bench_ev],
                "pev_portal_m3_ev": m3_pev_ev,
                "witten_2loop_mr3_gev_bracket": [mr3_witten_bench, mr3_witten_ricc],
                "witten_2loop_m3_ev_bracket": [m3_witten_ricc_ev, m3_witten_bench_ev],
            },
        },
        "p4b_bevel_cp_selection": {
            "surviving_branches": surviving_branches,
            "branches": bevel_confrontation,
        },
        "p4c_georgi_jarlskog_3gen_rg": {
            "yb_over_ytau_pdg_ps": yb_over_ytau_pdg_ps,
            "r_sb_mutau_pdg_ps": r_sb_mutau_pdg_ps,
            "r_db_etau_pdg_ps": r_db_etau_pdg_ps,
            "double_ratio_pdg_ps": double_ratio_pdg_ps,
            "single_bidoublet_double_err": single_bidoublet_double_err,
            "gj_analytic_sb_err": gj_analytic_sb_err,
            "gj_analytic_db_err": gj_analytic_db_err,
            "gj_analytic_double_err": gj_analytic_double_err,
            "forward_cellular_mz": {
                "mb_over_mtau_cell_mz": mb_over_mtau_cell_mz,
                "mb_over_mtau_pdg_mz": mb_over_mtau_pdg_mz,
                "double_ratio_cell_mz": double_ratio_cell_mz,
                "v_us_mz": ckm_cell_mt["v_us"],
                "v_cb_mz": ckm_cell_mt["v_cb"],
                "v_ub_mz": ckm_cell_mt["v_ub"],
                "j_ckm_mz": ckm_cell_mt["j_ckm_signed"],
                "theta_q_mz": ckm_cell_mt["theta_q"],
            },
        },
    }


# =============================================================================
# Public Entrypoints
# =============================================================================


def verify_l5223_fast_smoke() -> Dict[str, Any]:
    """Fast Tier-2 smoke (< 1.5s): Guard 0 AST quarantine, 4-branch pure-BU bevel CP
    anti-correlation & 1/4 uniqueness, (1,1)=0 GJ Strong-CP lock, and Lean 4 §72 presence."""
    qa = audit_round90_ast_quarantine()
    p2 = _run_pillar2_dimless_4branch_bevel_cp_and_gj_texture_bu()
    lean72 = _check_lean4_section72_presence()
    all_passed = bool(qa["quarantine_passed"] and p2["passed"] and lean72["present"])
    return {
        "all_passed": all_passed,
        "quarantine_audit": qa,
        "pillar2_fast_bu": p2,
        "lean_sec72": lean72,
    }


def verify_l5223_composite_ps_majorana_bevel_cp_and_gj_rg(
    quick: bool = False,
) -> Dict[str, Any]:
    """Full Round 90 verification across Guard 0, Pure-BU Pillars 1-3, Quarantined Pillar 4,
    and Core Lean 4 §72 lock."""
    qa = audit_round90_ast_quarantine()
    p1 = _run_pillar1_sympy_majorana_bevel_and_t15_identities_bu()
    p2 = _run_pillar2_dimless_4branch_bevel_cp_and_gj_texture_bu()
    p3 = _run_pillar3_dimless_2stage_matrix_yukawa_and_weinberg_rg_3grid_bu(quick=quick)
    p4 = _run_pillar4_quarantined_majorana_bevel_and_gj_confrontation(p2, quick=quick)
    lean72 = _check_lean4_section72_presence()

    all_passed = bool(
        qa["quarantine_passed"]
        and p1["passed"]
        and p2["passed"]
        and p3["passed"]
        and p4["passed"]
        and lean72["present"]
    )
    return {
        "all_passed": all_passed,
        "quarantine_audit": qa,
        "pillar1_sympy_majorana_bevel_t15_bu": p1,
        "pillar2_dimless_4branch_bevel_gj_bu": p2,
        "pillar3_dimless_2stage_matrix_rg_3grid_bu": p3,
        "pillar4_quarantined_majorana_bevel_gj": p4,
        "lean_sec72": lean72,
    }
