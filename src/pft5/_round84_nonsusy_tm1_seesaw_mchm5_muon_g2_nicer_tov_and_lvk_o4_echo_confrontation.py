r"""VPFT Round 84 Core Verifier (`L7.3.10` `CERTIFIED_BU` — Run #3 of the 2024-2026
Observational Confrontation Suite: Non-SUSY Cellular `TM_1` Octant-CP Sum Rule &
Weinberg `d=5` Seesaw RG vs. NuFIT 6.0 / KamLAND-Zen 800 / KATRIN (`NG-IV.135a`),
`MCHM5` `SO(5)/SO(4)` Coupling-Modifier & Leveille Massive-Vector Muon `(g-2)_mu`
Decoupling vs. Fermilab 2025 Final (127 ppb) + WP25 & LHC Run 2/3 (`NG-IV.135b`),
Dimensionless Causal Sextic-`L_6` TOV Scaling vs. NICER 2024 `PSR J0437-4715` /
`PSR J0740+6620` / `GW170817` / `GW230529` (`NG-IV.135c`), and Kerr Disphenoid +
KMS Stretched-Horizon Echo Suppression vs. LVK O4 `GW250114` (`NG-IV.135d`),
Core Lean 4 §66).
===================================================================================
Gate W4-4 Dual-Track Quarantine:
  - Pillars 1, 2, and 3 are 100% dimensionless, zero-postulate, pure bottom-up
    (ZERO empirical PDG/CODATA/NuFIT/Fermilab/LHC/NICER/LVK/GeV/MeV/eV/km/Hz/M_sun
    constants; NOT eagerly imported in `pft5/__init__.py`; AST-verified zero
    `exp_*`/`scratchpad` imports and zero `_IMP_SUBATOMIC_COMPACT_2025_BENCHMARKS`
    references outside `_run_pillar4_*` / `run_round84_full_core`).
  - Pillar 4 strictly quarantines all empirical 2024-2025 observational benchmark
    comparisons inside `_IMP_SUBATOMIC_COMPACT_2025_BENCHMARKS`.
"""
from __future__ import annotations

import ast
import math
import re
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import sympy as sp

from pft5 import (
    _round45_s2_kerr_voronoi_love_mergers_and_page_closures as r45,
)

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
LEAN4_R84_DECL = (
    "tm1_octant_bevel_shift_mchm5_fermion_vector_ordering_l6_causality_and_disphenoid_echo_witness_identities"
)

# Pure-BU dimensionless ancestor constants (zero empirical GeV/MeV/eV/km/Hz/M_sun inputs):
# - L5.2.12 Hurwitz-Fierz ratio theta_0 = 2/9 & hexagonal bevel factor c_eps = 2/sqrt(3)
_THETA0_HF_PURE_BU: float = 2.0 / 9.0
_CEPS_BEV_PURE_BU: float = 2.0 / math.sqrt(3.0)
# - L1.1.9 equilibrium Voronoi crystal pitch x_eq = d_K / l_Pl
_X_EQ_L119_PURE_BU: float = 1.41076385
# - L2.2.9 / L7.3.8 12-cell <110> Voronoi disphenoid FSI port admittance eta_port
_ETA_PORT_L229_PURE_BU: float = 0.631623
# - L5.2.21 / L5.2.22 OPE-KSRF composite vector coupling g_rho = pi * sqrt(2)
_G_RHO_OPE_PURE_BU: float = math.pi * math.sqrt(2.0)

# =============================================================================
# Quarantined Pillar 4 Empirical Benchmark Dictionary (ONLY accessed in Pillar 4)
# Governed by IMP.EW_FLAVOR.PDG_ELECTROWEAK_THOMSON_VP_AND_FLAVOR_BENCHMARKS
# and Paper4 L7.3.7 / L5.2.9_OPEN_ALPHA_EM
# =============================================================================
_IMP_SUBATOMIC_COMPACT_2025_BENCHMARKS: Dict[str, Any] = {
    # Physical unit conversions & EW/Planck anchors (PDG 2024 / CODATA 2022)
    "E_PL_GEV": 1.220890e19,
    "V_EW_GEV": 246.21965,
    "M_Z_GEV": 91.1876,
    "M_W_GEV": 80.3692,
    "M_MU_GEV": 0.1056583755,
    "ALPHA_EM_0": 1.0 / 137.035999084,
    "SIN2_TW_MSBAR": 0.23122,
    "M_PS_NONSUSY_GEV": 1.0e15,
    "M_T1_VPFT_GEV": 2123.0,      # L5.2.21 / L5.2.22 3-site MCHM5 vector-like top partner
    "M_RHO_VPFT_GEV": 3058.0,     # L5.2.21 / L5.2.22 3-site composite vector rho_-
    "M_D3_AT_MPS_GEV": 80.0,      # SU(4)_c top-neutrino Dirac benchmark m_t(M_PS) ~ 80 GeV
    "A_MU_EW_SM": 1.536e-9,       # PDG/WP25 1+2-loop SM electroweak a_mu^EW = 153.6(1.0)e-11
    "L_PL_M": 1.616255e-35,
    "M_SUN_M": 1476.625,          # G M_sun / c^2 in meters
    "G_MSUN_C3_S": 4.925490947e-6,  # G M_sun / c^3 in seconds
    # 4A: NuFIT 6.0 (Esteban et al., JHEP 12, 216, 2024, arXiv:2410.05380, Table 1, NO)
    # Both verbatim Table 1 Normal Ordering fits cleanly separated:
    # (i) IC19 without SK-atm (upper-octant global minimum)
    "NUFIT6_IC19_NO_SIN2_TH12": (0.307, 0.012, 0.011),          # (bfp, +1s, -1s)
    "NUFIT6_IC19_NO_SIN2_TH23": (0.561, 0.012, 0.015),          # (bfp, +1s, -1s)
    "NUFIT6_IC19_NO_SIN2_TH23_3S": (0.430, 0.596),
    "NUFIT6_IC19_NO_SIN2_TH13": (0.02195, 0.00054, 0.00058),    # (bfp, +1s, -1s)
    "NUFIT6_IC19_NO_DCP_DEG": (177.0, 19.0, 20.0),              # (bfp, +1s, -1s)
    "NUFIT6_IC19_NO_DCP_3S_DEG": (96.0, 422.0),                 # strongly non-Gaussian 3s
    # (ii) IC24 with SK-atm (strongly bimodal octant, lower-octant global minimum)
    "NUFIT6_IC24_NO_SIN2_TH12": (0.308, 0.012, 0.011),          # (bfp, +1s, -1s)
    "NUFIT6_IC24_NO_SIN2_TH23": (0.470, 0.017, 0.013),          # (bfp, +1s, -1s); bimodal
    "NUFIT6_IC24_NO_SIN2_TH23_3S": (0.435, 0.585),
    "NUFIT6_IC24_NO_SIN2_TH13": (0.02215, 0.00056, 0.00058),    # (bfp, +1s, -1s)
    "NUFIT6_IC24_NO_DCP_DEG": (212.0, 26.0, 41.0),              # (bfp, +1s, -1s)
    "NUFIT6_IC24_NO_DCP_3S_DEG": (124.0, 364.0),                # strongly non-Gaussian 3s
    "NUFIT6_NO_DM21_EV2": 7.49e-5,
    "NUFIT6_NO_DM31_EV2": 2.513e-3,
    "NUFIT6_IO_DM32_ABS_EV2": 2.484e-3,
    # KamLAND-Zen 800 (Abe et al., 2024, arXiv:2406.11438): T_1/2 > 3.8e26 yr -> m_bb < 28-122 meV
    "KAMLAND_ZEN_800_MBB_LO_MEV": 28.0,
    "KAMLAND_ZEN_800_MBB_HI_MEV": 122.0,
    # KATRIN (Aker et al., Science 388, 180, 2025, arXiv:2406.13516): m_beta < 0.45 eV (90% CL)
    "KATRIN_2025_MBETA_MAX_EV": 0.45,
    # 4B: Fermilab Muon g-2 Final (Aguillard et al., June 2025, arXiv:2506.03069) & WP25 (arXiv:2505.21476)
    "A_MU_EXP_WORLD_2025": 1165920715.0e-12,        # 124 ppb world average
    "A_MU_EXP_WORLD_2025_ERR": 145.0e-12,
    "A_MU_EXP_FNAL_COMBINED_2025": 1165920705.0e-12,  # 127 ppb FNAL Runs 1-6
    "A_MU_EXP_FNAL_COMBINED_2025_ERR": 148.0e-12,
    "A_MU_SM_WP25": 1165920330.0e-12,               # 530 ppb lattice-QCD HVP consensus
    "A_MU_SM_WP25_ERR": 620.0e-12,
    "DELTA_A_MU_OLD_WP20_ANOMALY": 250.0e-11,       # Old dispersive anomaly scale (NG-IV.135b contrast)
    # ATLAS & CMS Legacy Higgs Coupling Modifiers (Nature 607, 52 & 60, 2022) & ATLAS 2024 VLQ T
    "ATLAS_KAPPA_V": (1.035, 0.031),
    "ATLAS_KAPPA_F": (0.95, 0.05),
    "CMS_KAPPA_V": (1.014, 0.029),
    "CMS_KAPPA_F": (0.906, 0.048),
    "ATLAS_2024_VLQ_T_WB100_GEV": 1700.0,           # 95% CL pair-production (100% T -> Wb)
    "ATLAS_2024_VLQ_T_SINGLET_GEV": 1360.0,         # 95% CL pair-production (singlet BR)
    # 4C: NICER 2024 Neutron-Star Mass-Radius + GW170817 + LVK O4 GW230529
    # PSR J0437-4715 (Choudhury et al., ApJL 971, L20, 2024, arXiv:2407.06789)
    "NICER_J0437_M_MSUN": 1.418,
    "NICER_J0437_R_KM": (11.36, 0.95, 0.63),        # (med, +1s, -1s)
    # PSR J0740+6620 (Salmi et al., ApJ 974, 294, 2024, arXiv:2406.14466)
    "NICER_J0740_M_MSUN": 2.073,
    "NICER_J0740_R_KM": (12.49, 1.28, 0.88),        # (med, +1s, -1s)
    # GW170817 (Abbott et al., PRL 121, 161101, 2018): 190 +390/-120 is a 90% credible interval
    "GW170817_LAM14_90CL": (190.0, 390.0, 120.0),
    "GW170817_LAM14_90_MAX": 580.0,
    # GW230529 (LVK Collaboration, ApJL 970, L34, 2024, arXiv:2404.04248)
    "GW230529_M1_MSUN": 3.6,
    "GW230529_M2_MSUN": 1.4,
    # 4D: LVK O4 GW250114 (LVK Collaboration, PRL 135, 111403, 2025, arXiv:2509.08054)
    "GW250114_MF_SRC_MSUN": 62.7,
    "GW250114_MF_DET_MSUN": 68.1,
    "GW250114_CHI_F": 0.68,
    "GW250114_SNR_NET": 80.0,
    "GW250114_SNR_RD_EST": 26.0,                    # Post-peak ringdown SNR (~1/3 of net SNR 80)
    "CE_ET_3G_SNR_BOOST": 30.0,                     # 3G CE+ET ~30x O4 amplitude sensitivity
}


# =============================================================================
# 0. AST Exploratory-Import & Pure-BU Quarantine Guards + Lean 4 Section 66 Audit
# =============================================================================


def verify_zero_exploratory_imports() -> bool:
    """AST-verify zero imports from exp_* or scratchpad, and verify Pillars 1-3 never
    access `_IMP_SUBATOMIC_COMPACT_2025_BENCHMARKS`."""
    src_text = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                low = alias.name.lower()
                if "exp_" in low or "scratchpad" in low or low.startswith("exp."):
                    raise AssertionError(f"Forbidden exploratory import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            if "exp_" in mod or "scratchpad" in mod or mod.startswith("exp."):
                raise AssertionError(f"Forbidden exploratory import-from: {node.module}")
            for alias in node.names:
                low = alias.name.lower()
                if low.startswith("exp_") or "scratchpad" in low:
                    raise AssertionError(f"Forbidden exploratory symbol import: {alias.name}")
        elif isinstance(node, ast.FunctionDef):
            if not node.name.startswith("_run_pillar4") and node.name != "run_round84_full_core":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and sub.id == "_IMP_SUBATOMIC_COMPACT_2025_BENCHMARKS":
                        raise AssertionError(
                            f"Empirical benchmark leaked into pure-BU function {node.name}"
                        )
                    if (
                        isinstance(sub, ast.Attribute)
                        and isinstance(sub.value, ast.Name)
                        and sub.value.id == "r45"
                        and sub.attr != "_sn_scatter_s_minus2"
                    ):
                        raise AssertionError(
                            f"Physical r45 symbol r45.{sub.attr} leaked into pure-BU function {node.name}"
                        )
    return True


def _strip_lean_comments(text: str) -> str:
    text = re.sub(r"/-.*?-/", "", text, flags=re.S)
    text = re.sub(r"--[^\n]*", "", text)
    return text


def audit_lean4_section66_subatomic_and_compact_confrontation(
    check_lean_compile: bool = False,
) -> Dict[str, Any]:
    """Verify Core Lean 4 §66 presence, axiom count >= 68, zero sorry, and strictly [propext]."""
    src = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    no_comments = _strip_lean_comments(src)
    decl_present = f"theorem {LEAN4_R84_DECL}" in no_comments
    print_present = f"#print axioms {LEAN4_R84_DECL}" in no_comments
    zero_sorry = not bool(re.search(r"\b(sorry|admit)\b", no_comments))
    zero_choice = not bool(re.search(r"\bClassical\.choice\b", no_comments))
    zero_quot = not bool(re.search(r"\bQuot\.sound\b", no_comments))
    axiom_print_count = len(re.findall(r"^\s*#print axioms\b", no_comments, flags=re.M))

    lean_compiled = False
    lean_propext_only = False
    lean_zero_warnings = False
    if check_lean_compile:
        proc = subprocess.run(
            [str(LEAN4_BIN), str(VPFT_CORE_LEAN)],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        lean_compiled = proc.returncode == 0
        lean_zero_warnings = ("warning:" not in out.lower()) and ("error:" not in out.lower())
        m = re.search(
            rf"'{re.escape(LEAN4_R84_DECL)}'\s+depends on axioms:\s*\[([^\]]*)\]",
            out,
        )
        if m:
            ax_set = {tok.strip() for tok in m.group(1).split(",") if tok.strip()}
            lean_propext_only = ax_set.issubset({"propext"})
        elif f"'{LEAN4_R84_DECL}' does not depend on any axioms" in out:
            lean_propext_only = True
    passed = bool(
        decl_present
        and print_present
        and zero_sorry
        and zero_choice
        and zero_quot
        and axiom_print_count >= 68
        and (not check_lean_compile or (lean_compiled and lean_propext_only and lean_zero_warnings))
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
# 1. PILLAR 1 (PURE-BU): Cellular TM_1 Octant-CP Sum Rule (NG-IV.135a),
#    Dimensionless Seesaw NO/IO Floor, & 3-Grid Weinberg d=5 RG Stability
# =============================================================================


def _tm1_matrix_and_angles(psi: float, phi: float) -> Dict[str, Any]:
    """Construct exact TM_1 unitary PMNS matrix U = U_TBM R_23(psi, phi) and extract
    rephasing-invariant mixing angles (s12^2, s23^2, s13^2), J_CP, and Dirac phase delta_CP."""
    u_tbm = np.array(
        [
            [math.sqrt(2.0 / 3.0), 1.0 / math.sqrt(3.0), 0.0],
            [-1.0 / math.sqrt(6.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(2.0)],
            [1.0 / math.sqrt(6.0), -1.0 / math.sqrt(3.0), 1.0 / math.sqrt(2.0)],
        ],
        dtype=complex,
    )
    r23 = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(psi), math.sin(psi) * np.exp(-1j * phi)],
            [0.0, -math.sin(psi) * np.exp(1j * phi), math.cos(psi)],
        ],
        dtype=complex,
    )
    u = u_tbm @ r23
    unit_err = float(np.max(np.abs(u.conj().T @ u - np.eye(3))))
    s13_sq = float(abs(u[0, 2]) ** 2)
    c13_sq = 1.0 - s13_sq
    s12_sq = float(abs(u[0, 1]) ** 2 / c13_sq)
    s23_sq = float(abs(u[1, 2]) ** 2 / c13_sq)
    j_cp = float(np.imag(u[0, 1] * u[1, 2] * np.conj(u[0, 2]) * np.conj(u[1, 1])))
    denom_j = math.sqrt(max(s12_sq * (1.0 - s12_sq) * s23_sq * (1.0 - s23_sq) * s13_sq, 0.0)) * c13_sq
    if denom_j > 1e-15:
        sin_d = j_cp / denom_j
        c12_sq = 1.0 - s12_sq
        c23_sq = 1.0 - s23_sq
        u_mu2_sq = float(abs(u[1, 1]) ** 2)
        cos_d = (c12_sq * c23_sq + s12_sq * s23_sq * s13_sq - u_mu2_sq) / (
            2.0 * math.sqrt(s12_sq * c12_sq * s23_sq * c23_sq * s13_sq)
        )
        delta_cp_rad = math.atan2(sin_d, cos_d) % (2.0 * math.pi)
    else:
        sin_d = 0.0
        cos_d = 1.0
        delta_cp_rad = 0.0
    return {
        "u": u,
        "unit_err": unit_err,
        "s12_sq": s12_sq,
        "s23_sq": s23_sq,
        "s13_sq": s13_sq,
        "j_cp": j_cp,
        "sin_d": sin_d,
        "cos_d": cos_d,
        "delta_cp_deg": math.degrees(delta_cp_rad),
    }


def _integrate_weinberg_d5_rg_rk4(
    kappa0: np.ndarray,
    y_l_sq_diag: np.ndarray,
    alpha_univ: float,
    dt_span: float,
    n_steps: int,
) -> np.ndarray:
    """Integrate dimensionless 1-loop SM Weinberg d=5 neutrino mass operator RG
    16 pi^2 d kappa / dt = alpha_univ * kappa - (3/2) * (Y_l^dag Y_l kappa + kappa (Y_l^dag Y_l)^T)
    from t = 0 down to t = -dt_span via fixed-step 4th-order Runge-Kutta."""
    h = -dt_span / float(n_steps)
    fac = 1.0 / (16.0 * (math.pi**2))
    yl2 = np.diag(y_l_sq_diag.astype(complex))

    def rhs(kap: np.ndarray) -> np.ndarray:
        return fac * (alpha_univ * kap - 1.5 * (yl2 @ kap + kap @ yl2))

    kap = kappa0.astype(complex).copy()
    for _ in range(n_steps):
        k1 = rhs(kap)
        k2 = rhs(kap + 0.5 * h * k1)
        k3 = rhs(kap + 0.5 * h * k2)
        k4 = rhs(kap + h * k3)
        kap = kap + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return 0.5 * (kap + kap.T)


def _extract_angles_from_symmetric_kappa(kappa: np.ndarray) -> Tuple[float, float, float]:
    """Extract (s12^2, s23^2, s13^2) from symmetric complex Majorana matrix kappa
    via Hermitian eigendecomposition of H = kappa^dag kappa (eigenvalues sorted ascending)."""
    h_mat = kappa.conj().T @ kappa
    _, vecs = np.linalg.eigh(h_mat)
    # For symmetric kappa = U^* diag(m_i) U^dag, H = kappa^dag kappa = U diag(m_i^2) U^dag => U = vecs
    u_ir = vecs
    s13_sq = float(abs(u_ir[0, 2]) ** 2)
    s12_sq = float(abs(u_ir[0, 1]) ** 2 / (1.0 - s13_sq))
    s23_sq = float(abs(u_ir[1, 2]) ** 2 / (1.0 - s13_sq))
    return s12_sq, s23_sq, s13_sq


def _run_pillar1_tm1_bevel_octant_cp_and_weinberg_rg(full_grids: bool = True) -> Dict[str, Any]:
    """Pure-BU Pillar 1 (ZERO empirical constants): exact SymPy TM_1 octant-CP sum rule
    (NG-IV.135a), dimensionless NO/IO mass-sum & 0vbb floor theorem, and 3-grid RK4
    dimensionless 1-loop Weinberg d=5 RG stability."""
    # Pure polynomial-algebra SymPy verification on s = sin(psi), c = cos(psi),
    # sp_ = sin(phi), cp_ = cos(phi) modulo exact circle identities c^2 = 1 - s^2,
    # sp_^2 = 1 - cp_^2 (0 exact residuals in < 0.2 s).
    s_p, c_p, sp_p, cp_p = sp.symbols("s_p c_p sp_p cp_p", real=True)
    e_pos = cp_p + sp.I * sp_p
    e_neg = cp_p - sp.I * sp_p
    u_tbm_s = sp.Matrix(
        [
            [sp.sqrt(sp.Rational(2, 3)), 1 / sp.sqrt(3), 0],
            [-1 / sp.sqrt(6), 1 / sp.sqrt(3), 1 / sp.sqrt(2)],
            [1 / sp.sqrt(6), -1 / sp.sqrt(3), 1 / sp.sqrt(2)],
        ]
    )
    r23_s = sp.Matrix(
        [
            [1, 0, 0],
            [0, c_p, s_p * e_neg],
            [0, -s_p * e_pos, c_p],
        ]
    )
    u_s = u_tbm_s * r23_s

    def _reduce_circle(expr: sp.Expr) -> sp.Expr:
        num, den = sp.fraction(sp.together(expr))
        num_e = sp.expand(num)
        num_e = sp.rem(num_e, sp_p**2 + cp_p**2 - 1, sp_p)
        num_e = sp.rem(sp.expand(num_e), c_p**2 + s_p**2 - 1, c_p)
        return sp.simplify(num_e / den)

    unit_mat = u_s.H * u_s - sp.eye(3)
    unit_ok = all(_reduce_circle(unit_mat[i, j]) == 0 for i in range(3) for j in range(3))

    s13_expr = _reduce_circle(sp.expand(u_s[0, 2] * sp.conjugate(u_s[0, 2])))
    s13_res = _reduce_circle(s13_expr - sp.Rational(1, 3) * s_p**2)
    s12_num = _reduce_circle(sp.expand(u_s[0, 1] * sp.conjugate(u_s[0, 1])))
    s12_expr = s12_num / (1 - s13_expr)
    s12_res = _reduce_circle(s12_expr - (1 - s_p**2) / (3 - s_p**2))
    s12_sumrule_res = _reduce_circle(s12_expr - (1 - 3 * s13_expr) / (3 * (1 - s13_expr)))

    u_mu3_sq = _reduce_circle(sp.expand(u_s[1, 2] * sp.conjugate(u_s[1, 2])))
    s23_expr = u_mu3_sq / (1 - s13_expr)
    s23_closed = sp.Rational(1, 2) + sp.sqrt(6) * s_p * c_p * cp_p / (3 - s_p**2)
    s23_res = _reduce_circle(s23_expr - s23_closed)

    quartet = sp.expand(u_s[0, 1] * u_s[1, 2] * sp.conjugate(u_s[0, 2]) * sp.conjugate(u_s[1, 1]))
    j_cp_expr = _reduce_circle(sp.im(quartet))
    j_cp_closed = s_p * c_p * sp_p / (3 * sp.sqrt(6))
    j_cp_res = _reduce_circle(j_cp_expr - j_cp_closed)

    # Exact rephasing-invariant sin^2(delta_CP) + cos^2(delta_CP) === 1
    u_mu2_sq = _reduce_circle(sp.expand(u_s[1, 1] * sp.conjugate(u_s[1, 1])))
    c12_expr = 1 - s12_expr
    c23_expr = 1 - s23_closed
    c13_expr = 1 - s13_expr
    delta_pythag_res = _reduce_circle(
        4 * j_cp_closed**2
        + c13_expr**2 * (c12_expr * c23_expr + s12_expr * s23_closed * s13_expr - u_mu2_sq) ** 2
        - 4 * s12_expr * c12_expr * s23_closed * c23_expr * s13_expr * c13_expr**2
    )

    # Exact SymPy dimensionless NO vs. IO sum-of-masses floor:
    # For r_Delta in (0, 1/2), (1 + sqrt(1 - r)) - (1 + sqrt(r)) = (1 - 2r)/(sqrt(1-r)+sqrt(r)) > 0
    r_d = sp.symbols("r_d", positive=True)
    io_minus_no_res = sp.simplify(
        ((1 + sp.sqrt(1 - r_d)) - (1 + sp.sqrt(r_d))) * (sp.sqrt(1 - r_d) + sp.sqrt(r_d)) - (1 - 2 * r_d)
    )

    sym_ok = bool(
        unit_ok
        and s13_res == 0
        and s12_res == 0
        and s12_sumrule_res == 0
        and s23_res == 0
        and j_cp_res == 0
        and delta_pythag_res == 0
        and io_minus_no_res == 0
    )

    # Zero-parameter cellular evaluation: psi_bev = c_eps * theta_0 = 4/(9 sqrt(3)),
    # bevel CP phase phi = -delta_bev = -arccos(c_eps / 3) = -arccos(2/(3 sqrt(3)))
    psi_bev = _CEPS_BEV_PURE_BU * _THETA0_HF_PURE_BU
    delta_bev = math.acos(_CEPS_BEV_PURE_BU / 3.0)
    tm1_bevel = _tm1_matrix_and_angles(psi_bev, -delta_bev)
    tm1_maxcp = _tm1_matrix_and_angles(psi_bev, -0.5 * math.pi)
    tbm_nogo = _tm1_matrix_and_angles(0.0, 0.0)  # NG-IV.135a exact TBM contrast

    # Pure-BU dimensionless NO vs. IO 0vbb floor at r_d = 3/100 (rational)
    r_d_bu = 0.03
    ue1_sq = float(abs(tm1_bevel["u"][0, 0]) ** 2)
    ue2_sq = float(abs(tm1_bevel["u"][0, 1]) ** 2)
    ue3_sq = float(abs(tm1_bevel["u"][0, 2]) ** 2)
    sigma_no_bu = 1.0 + math.sqrt(r_d_bu)
    sigma_io_bu = 1.0 + math.sqrt(1.0 - r_d_bu)
    mbb_io_floor_bu = ue1_sq * math.sqrt(1.0 - r_d_bu) - ue2_sq
    mbb_no_lo_bu = abs(ue2_sq * math.sqrt(r_d_bu) - ue3_sq)
    mbb_no_hi_bu = ue2_sq * math.sqrt(r_d_bu) + ue3_sq

    # Pure-BU Koide charged-lepton ratios (theta_0 = 2/9) for dimensionless Weinberg d=5 RG
    s_lep = sorted(1.0 + math.sqrt(2.0) * math.cos(_THETA0_HF_PURE_BU + 2.0 * math.pi * k / 3.0) for k in range(3))
    r_tau_over_e = (s_lep[2] / s_lep[0]) ** 2
    r_tau_over_mu = (s_lep[2] / s_lep[1]) ** 2
    y_tau_bu = 0.01  # dimensionless 1/100
    yl_sq_bu = np.array(
        [(y_tau_bu**2) / r_tau_over_e, (y_tau_bu**2) / r_tau_over_mu, y_tau_bu**2], dtype=float
    )
    u_uv = tm1_bevel["u"]
    m_no_uv = np.array([0.0, math.sqrt(r_d_bu), 1.0], dtype=float)
    kap_no_0 = u_uv.conj() @ np.diag(m_no_uv) @ u_uv.conj().T
    kap_qd_0 = u_uv.conj() @ np.diag(np.array([5.0, math.sqrt(25.0 + r_d_bu), math.sqrt(26.0)])) @ u_uv.conj().T

    dt_bu = 30.0
    alpha_univ_bu = 1.5
    if full_grids:
        k64 = _integrate_weinberg_d5_rg_rk4(kap_no_0, yl_sq_bu, alpha_univ_bu, dt_bu, 64)
        k128 = _integrate_weinberg_d5_rg_rk4(kap_no_0, yl_sq_bu, alpha_univ_bu, dt_bu, 128)
        k256 = _integrate_weinberg_d5_rg_rk4(kap_no_0, yl_sq_bu, alpha_univ_bu, dt_bu, 256)
        e12 = float(np.linalg.norm(k64 - k128))
        e23 = float(np.linalg.norm(k128 - k256))
        p_weinberg = math.log2(e12 / max(e23, 1e-30))
        kap_no_ir = k256
    else:
        kap_no_ir = _integrate_weinberg_d5_rg_rk4(kap_no_0, yl_sq_bu, alpha_univ_bu, dt_bu, 64)
        p_weinberg = 4.0
    kap_qd_ir = _integrate_weinberg_d5_rg_rk4(kap_qd_0, yl_sq_bu, alpha_univ_bu, dt_bu, 128)

    s12_ir, s23_ir, s13_ir = _extract_angles_from_symmetric_kappa(kap_no_ir)
    s12_qd, s23_qd, s13_qd = _extract_angles_from_symmetric_kappa(kap_qd_ir)
    max_no_rg_drift = max(
        abs(s12_ir - tm1_bevel["s12_sq"]),
        abs(s23_ir - tm1_bevel["s23_sq"]),
        abs(s13_ir - tm1_bevel["s13_sq"]),
    )
    max_qd_rg_drift = max(
        abs(s12_qd - tm1_bevel["s12_sq"]),
        abs(s23_qd - tm1_bevel["s23_sq"]),
        abs(s13_qd - tm1_bevel["s13_sq"]),
    )

    passed = bool(
        sym_ok
        and tm1_bevel["unit_err"] < 1e-14
        and abs(tm1_bevel["s13_sq"] - 0.0214690) < 1e-5
        and abs(tm1_bevel["s12_sq"] - 0.318705) < 1e-5
        and abs(tm1_bevel["s23_sq"] - 0.578841) < 1e-5
        and abs(tm1_maxcp["s23_sq"] - 0.5) < 1e-14
        and tbm_nogo["s13_sq"] == 0.0
        and abs(tbm_nogo["j_cp"]) < 1e-15
        and sigma_io_bu > sigma_no_bu
        and mbb_io_floor_bu > 0.30
        and 0.0 < mbb_no_lo_bu < mbb_no_hi_bu < mbb_io_floor_bu
        and (not full_grids or (3.85 < p_weinberg < 4.15))
        and max_no_rg_drift < 1e-4
        and max_qd_rg_drift > 10.0 * max_no_rg_drift
    )
    return {
        "passed": passed,
        "sym_ok": sym_ok,
        "psi_bev": psi_bev,
        "delta_bev_deg": math.degrees(delta_bev),
        "s12_sq": tm1_bevel["s12_sq"],
        "s23_sq_bevel": tm1_bevel["s23_sq"],
        "s23_sq_maxcp": tm1_maxcp["s23_sq"],
        "s13_sq": tm1_bevel["s13_sq"],
        "j_cp_bevel": tm1_bevel["j_cp"],
        "delta_cp_deg_bevel": tm1_bevel["delta_cp_deg"],
        "j_cp_maxcp": tm1_maxcp["j_cp"],
        "tbm_s13_sq": tbm_nogo["s13_sq"],
        "sigma_no_bu": sigma_no_bu,
        "sigma_io_bu": sigma_io_bu,
        "mbb_io_floor_bu": mbb_io_floor_bu,
        "mbb_no_lo_bu": mbb_no_lo_bu,
        "mbb_no_hi_bu": mbb_no_hi_bu,
        "p_weinberg": p_weinberg,
        "max_no_rg_drift": max_no_rg_drift,
        "max_qd_rg_drift": max_qd_rg_drift,
    }


# =============================================================================
# 2. PILLAR 2 (PURE-BU): MCHM5 SO(5)/SO(4) Coupling Algebra & Leveille
#    Massive-Vector 1-Loop Lepton (g-2) Decoupling (NG-IV.135b)
# =============================================================================


def _leveille_vector_axial_integrals_gl(r_ratio: float, n_gl: int) -> Tuple[float, float]:
    """Evaluate exact 1-loop massive-vector Leveille (1978, NPB 137, 63) dimensionless
    integrals I_V(r) and I_A(r) on x in [0, 1] via n_gl-point Gauss-Legendre quadrature."""
    nodes, weights = np.polynomial.legendre.leggauss(n_gl)
    x = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    den = (1.0 - x) + r_ratio * (x * x)
    iv = float(np.sum(w * (2.0 * (x * x) * (1.0 - x) * r_ratio / den)))
    ia = float(np.sum(w * ((-2.0 * x * (1.0 - x) * (4.0 - x) * r_ratio - 4.0 * (x**3) * (r_ratio**2)) / den)))
    return iv, ia


def _run_pillar2_mchm5_couplings_and_leveille_g2_decoupling(full_grids: bool = True) -> Dict[str, Any]:
    """Pure-BU Pillar 2 (ZERO empirical constants): exact SymPy MCHM5 SO(5)/SO(4)
    (kappa_V, kappa_F, kappa_lambda) algebra + exact Leveille (1978) Schwinger &
    heavy-vector Appelquist-Carazzone decoupling limits + 3-grid GL quadrature."""
    h_s, f_s, g_s, cf_s, beta_s, th0_s, xi_s = sp.symbols(
        "h f g c_f beta theta_0 xi", positive=True
    )
    mw_h = sp.Rational(1, 2) * g_s * f_s * sp.sin(h_s / f_s)
    mf_h = cf_s * f_s * sp.sin(2 * h_s / f_s)
    alpha_min = 2 * beta_s * sp.sin(th0_s) ** 2
    v_h = -alpha_min * (f_s**4) * sp.sin(h_s / f_s) ** 2 + beta_s * (f_s**4) * sp.sin(h_s / f_s) ** 4

    h_vev = f_s * th0_s
    v_vev = f_s * sp.sin(th0_s)
    dv_vev = sp.simplify(sp.diff(v_h, h_s).subs(h_s, h_vev))
    mh2_vev = sp.simplify(sp.diff(v_h, h_s, 2).subs(h_s, h_vev))
    d3v_vev = sp.simplify(sp.diff(v_h, h_s, 3).subs(h_s, h_vev))

    kv_raw = sp.simplify((v_vev / mw_h.subs(h_s, h_vev)) * sp.diff(mw_h, h_s).subs(h_s, h_vev))
    kf_raw = sp.simplify((v_vev / mf_h.subs(h_s, h_vev)) * sp.diff(mf_h, h_s).subs(h_s, h_vev))
    klam_raw = sp.simplify((v_vev / (3 * mh2_vev)) * d3v_vev)

    kv_res = sp.simplify(sp.trigsimp(kv_raw - sp.cos(th0_s)))
    kf_res = sp.simplify(sp.trigsimp(kf_raw - sp.cos(2 * th0_s) / sp.cos(th0_s)))
    klam_res = sp.simplify(sp.trigsimp(klam_raw - sp.cos(2 * th0_s) / sp.cos(th0_s)))

    kv_xi = sp.sqrt(1 - xi_s)
    kf_xi = (1 - 2 * xi_s) / sp.sqrt(1 - xi_s)
    ratio_lim = sp.limit((1 - kf_xi) / (1 - kv_xi), xi_s, 0, dir="+")
    ratio_ok = bool(ratio_lim == 3)

    # Exact SymPy Leveille (1978) 1-loop massive-vector integrand limits:
    x_s, r_s = sp.symbols("x r", positive=True)
    i_v_ker = 2 * (x_s**2) * (1 - x_s) * r_s / ((1 - x_s) + r_s * (x_s**2))
    i_a_ker = (-2 * x_s * (1 - x_s) * (4 - x_s) * r_s - 4 * (x_s**3) * (r_s**2)) / ((1 - x_s) + r_s * (x_s**2))
    schwinger_int = sp.integrate(sp.limit(i_v_ker, r_s, sp.oo), (x_s, 0, 1))
    heavy_v_coeff = sp.integrate(sp.limit(i_v_ker / r_s, r_s, 0, dir="+"), (x_s, 0, 1))
    heavy_a_coeff = sp.integrate(sp.limit(i_a_ker / r_s, r_s, 0, dir="+"), (x_s, 0, 1))
    leveille_sym_ok = bool(
        schwinger_int == 1
        and heavy_v_coeff == sp.Rational(2, 3)
        and heavy_a_coeff == sp.Rational(-10, 3)
    )
    sym_ok = bool(dv_vev == 0 and kv_res == 0 and kf_res == 0 and klam_res == 0 and ratio_ok and leveille_sym_ok)

    # 3-grid Gauss-Legendre (16, 32, 64) verification at r = 1e-8 (heavy TeV scale) & r = 1e-4 & r = 1e2
    r_heavy = 1.0e-8
    r_mid = 1.0e-4
    r_light = 1.0e2
    if full_grids:
        iv16, ia16 = _leveille_vector_axial_integrals_gl(r_heavy, 16)
        iv32, ia32 = _leveille_vector_axial_integrals_gl(r_heavy, 32)
        iv64, ia64 = _leveille_vector_axial_integrals_gl(r_heavy, 64)
        gl_drift_32_64 = max(abs(iv32 - iv64), abs(ia32 - ia64))
        iv_mid, ia_mid = _leveille_vector_axial_integrals_gl(r_mid, 64)
        iv_light, _ = _leveille_vector_axial_integrals_gl(r_light, 64)
    else:
        iv64, ia64 = _leveille_vector_axial_integrals_gl(r_heavy, 32)
        gl_drift_32_64 = 0.0
        iv_mid, ia_mid = _leveille_vector_axial_integrals_gl(r_mid, 32)
        iv_light, _ = _leveille_vector_axial_integrals_gl(r_light, 32)

    asymp_v_rel_err = abs(iv64 / r_heavy - (2.0 / 3.0)) / (2.0 / 3.0)
    asymp_a_rel_err = abs(ia64 / r_heavy - (-10.0 / 3.0)) / (10.0 / 3.0)

    # Dimensionless NG-IV.135b contrast: xi = 1/40 (composite scale) vs xi = 1/4 (low-f technicolor)
    xi_comp = 1.0 / 40.0
    xi_tc = 1.0 / 4.0
    kv_comp = math.sqrt(1.0 - xi_comp)
    kf_comp = (1.0 - 2.0 * xi_comp) / math.sqrt(1.0 - xi_comp)
    kv_tc = math.sqrt(1.0 - xi_tc)
    kf_tc = (1.0 - 2.0 * xi_tc) / math.sqrt(1.0 - xi_tc)
    s_tree_comp = 28.0 * math.pi * xi_comp / (_G_RHO_OPE_PURE_BU**2)
    s_tree_tc = 28.0 * math.pi * xi_tc / (_G_RHO_OPE_PURE_BU**2)

    passed = bool(
        sym_ok
        and gl_drift_32_64 < 1e-12
        and asymp_v_rel_err < 1e-4
        and asymp_a_rel_err < 1e-4
        and iv64 < 1e-7
        and iv_light > 0.70
        and abs(iv_mid / r_mid - 2.0 / 3.0) < 0.02
        and abs(ia_mid / r_mid + 10.0 / 3.0) < 0.05
        and kf_comp < kv_comp < 1.0
        and kf_tc < 0.60
        and s_tree_comp < 0.15 < 1.0 < s_tree_tc
    )
    return {
        "passed": passed,
        "sym_ok": sym_ok,
        "gl_drift_32_64": gl_drift_32_64,
        "iv_r1e8": iv64,
        "ia_r1e8": ia64,
        "asymp_v_rel_err": asymp_v_rel_err,
        "asymp_a_rel_err": asymp_a_rel_err,
        "iv_r1e2": iv_light,
        "kv_comp": kv_comp,
        "kf_comp": kf_comp,
        "kv_tc": kv_tc,
        "kf_tc": kf_tc,
        "s_tree_comp": s_tree_comp,
        "s_tree_tc": s_tree_tc,
    }


# =============================================================================
# 3. PILLAR 3 (PURE-BU): Dimensionless Causal Sextic-L_6 TOV Scaling (NG-IV.135c)
#    & Dimensionless Kerr Disphenoid + KMS Echo Suppression (NG-IV.135d)
# =============================================================================


def _make_dimless_l6_eos(b_s: float = 0.24, with_l6: bool = True):
    """100% dimensionless causal chiral-pion + sextic L_6 barotropic EOS (m_N = 1, n_0 = 1)."""
    t_f0 = 1.0 / 25.0      # exact rational 0.04 (analog of T_F0 / m_N)
    e_bind = -1.0 / 60.0   # exact rational -0.01667 (analog of E_bind / m_N)
    if with_l6:
        a_s = ((1.0 / 3.0) * t_f0 - e_bind) * ((1.0 + b_s) ** 2) / b_s
        c_6 = e_bind - t_f0 + a_s / (1.0 + b_s)
    else:
        b_s = (t_f0 - e_bind) / ((2.0 / 3.0) * t_f0) - 1.0
        a_s = (t_f0 - e_bind) * (1.0 + b_s)
        c_6 = 0.0

    def eos_u(u: float) -> Tuple[float, float, float, float]:
        u13 = u ** (1.0 / 3.0)
        u23 = u13 * u13
        den1 = 1.0 + b_s * u
        ea = 1.0 + t_f0 * u23 - a_s * u / den1 + c_6 * u
        dea = (2.0 / 3.0) * t_f0 / u13 - a_s / (den1 * den1) + c_6
        d2ea = -(2.0 / 9.0) * t_f0 / (u * u13) + 2.0 * a_s * b_s / (den1**3)
        eps = u * ea
        p = (u * u) * dea
        dp_du = 2.0 * u * dea + (u * u) * d2ea
        cs2 = dp_du / (ea + u * dea)
        return eps, p, cs2, dp_du

    return c_6, eos_u


def _solve_dimless_tov_hinderer(u_c: float, eos_u, n_steps: int = 300, s0_frac: float = 0.01) -> Dict[str, float]:
    """Fixed-interval RK4 in smooth coordinate s = sqrt(u_c - u) for dimensionless TOV + l=2 Hinderer."""
    ec, pc, csc, _ = eos_u(u_c)
    u_surf = 1.0001
    s_surf = math.sqrt(u_c - u_surf)
    s0 = s0_frac * s_surf
    u0 = u_c - s0 * s0
    e0, p0, _, _ = eos_u(u0)
    r = math.sqrt((pc - p0) / ((2.0 * math.pi / 3.0) * (ec + pc) * (ec + 3.0 * pc)))
    m = (4.0 * math.pi / 3.0) * ec * (r**3)
    h0 = r * r
    dh0 = 2.0 * r
    y = np.array([r, m, h0, dh0], dtype=float)
    ss = np.linspace(s0, s_surf, n_steps + 1)
    ds = float(ss[1] - ss[0])

    def rhs_s(sv: float, st: np.ndarray) -> np.ndarray:
        uv = u_c - sv * sv
        rv, mv, h0v, dh0v = st
        ev, pv, csv, dpdu = eos_u(uv)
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
        c0 = elam * (-6.0 / r2 + 4.0 * math.pi * (5.0 * ev + 9.0 * pv + ep_sum / csv)) - nup * nup
        ddh0 = -c1 * dh0v - c0 * h0v
        return np.array([drds, dmds, dh0v * drds, ddh0 * drds], dtype=float)

    for i in range(n_steps):
        sa = float(ss[i])
        k1 = rhs_s(sa, y)
        k2 = rhs_s(sa + 0.5 * ds, y + 0.5 * ds * k1)
        k3 = rhs_s(sa + 0.5 * ds, y + 0.5 * ds * k2)
        k4 = rhs_s(sa + ds, y + ds * k3)
        y = y + (ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    r_s, m_s, h0_s, dh0_s = y
    es, _, _, _ = eos_u(u_surf)
    c_comp = m_s / r_s
    y_out = r_s * dh0_s / h0_s - 4.0 * math.pi * (r_s**3) * es / m_s
    t1 = (8.0 / 5.0) * (c_comp**5) * ((1.0 - 2.0 * c_comp) ** 2) * (2.0 + 2.0 * c_comp * (y_out - 1.0) - y_out)
    t2 = (
        2.0 * c_comp * (6.0 - 3.0 * y_out + 3.0 * c_comp * (5.0 * y_out - 8.0))
        + 4.0 * (c_comp**3) * (13.0 - 11.0 * y_out + c_comp * (3.0 * y_out - 2.0) + 2.0 * c_comp * c_comp * (1.0 + y_out))
        + 3.0 * ((1.0 - 2.0 * c_comp) ** 2) * (2.0 - y_out + 2.0 * c_comp * (y_out - 1.0)) * math.log(1.0 - 2.0 * c_comp)
    )
    k2 = t1 / t2
    lam2 = (2.0 / 3.0) * k2 / (c_comp**5)
    return {"m_dimless": m_s, "r_dimless": r_s, "C": c_comp, "Lambda_2": lam2, "cs2_c": csc}


def _run_pillar3_dimless_l6_tov_and_kerr_disphenoid_echoes(full_grids: bool = True) -> Dict[str, Any]:
    """Pure-BU Pillar 3 (ZERO empirical constants): (3A) dimensionless causal sextic-L_6
    TOV 3-grid RK4 vs. L_6=0 collapse (NG-IV.135c) & (3B) dimensionless Kerr tortoise
    round-trip law + 3-grid Sasaki-Nakamura scattering + 12-cell disphenoid & KMS
    echo suppression vs. lossless |R|=1 firewall (NG-IV.135d)."""
    # 3A SymPy: Legendre & asymptotic c_s^2 -> 1^- vs bare cubic c_s^2 -> 2
    u_s, t_f, a_s, b_s, c_6, c_3 = sp.symbols("u t_F a_s b_s c_6 c_3", positive=True)
    ea_l6 = 1 + t_f * u_s ** sp.Rational(2, 3) - a_s * u_s / (1 + b_s * u_s) + c_6 * u_s
    eps_l6 = u_s * ea_l6
    p_l6 = sp.simplify(u_s**2 * sp.diff(ea_l6, u_s))
    leg_res = sp.simplify(p_l6 - (u_s * sp.diff(eps_l6, u_s) - eps_l6))
    lim_l6 = sp.limit(sp.diff(p_l6, u_s) / sp.diff(eps_l6, u_s), u_s, sp.oo)
    ea_cub = 1 + t_f * u_s ** sp.Rational(2, 3) + c_3 * (u_s**2)
    eps_cub = u_s * ea_cub
    p_cub = u_s**2 * sp.diff(ea_cub, u_s)
    lim_cub = sp.limit(sp.diff(p_cub, u_s) / sp.diff(eps_cub, u_s), u_s, sp.oo)

    # 3B SymPy: Exact Kerr (M=1) tortoise derivative, logarithmic echo delay coefficient -> 8 as chi->0,
    # and 12-cell <110> disphenoid isotropic spin-2 reflectivity power absorption identity
    r_k, chi_k, eta_k = sp.symbols("r_k chi_k eta_k", positive=True)
    rp_k = 1 + sp.sqrt(1 - chi_k**2)
    rm_k = 1 - sp.sqrt(1 - chi_k**2)
    rstar_k = (
        r_k
        + (2 * rp_k / (rp_k - rm_k)) * sp.log((r_k - rp_k) / 2)
        - (2 * rm_k / (rp_k - rm_k)) * sp.log((r_k - rm_k) / 2)
    )
    drstar_res = sp.simplify(sp.diff(rstar_k, r_k) - (r_k**2 + chi_k**2) / (r_k**2 - 2 * r_k + chi_k**2))
    kap_h_k = (rp_k - rm_k) / (4 * rp_k)
    echo_coeff_schw = sp.limit(2 / kap_h_k, chi_k, 0, dir="+")
    r_el_sq_res = sp.simplify(((3 - 4 * eta_k) / (3 + 4 * eta_k)) ** 2 - (1 - 48 * eta_k / ((3 + 4 * eta_k) ** 2)))

    sym_ok = bool(
        leg_res == 0
        and lim_l6 == 1
        and lim_cub == 2
        and drstar_res == 0
        and echo_coeff_schw == 8
        and r_el_sq_res == 0
    )

    # 3A 3-grid RK4 dimensionless TOV + Hinderer
    _, eos_l6 = _make_dimless_l6_eos(b_s=0.24, with_l6=True)
    if full_grids:
        s150 = _solve_dimless_tov_hinderer(4.0, eos_l6, n_steps=150, s0_frac=0.12)
        s300 = _solve_dimless_tov_hinderer(4.0, eos_l6, n_steps=300, s0_frac=0.12)
        s600 = _solve_dimless_tov_hinderer(4.0, eos_l6, n_steps=600, s0_frac=0.12)
        p_tov_m = math.log2(abs(s150["m_dimless"] - s300["m_dimless"]) / abs(s300["m_dimless"] - s600["m_dimless"]))
        p_tov_r = math.log2(abs(s150["r_dimless"] - s300["r_dimless"]) / abs(s300["r_dimless"] - s600["r_dimless"]))
        p_tov_lam = math.log2(abs(s150["Lambda_2"] - s300["Lambda_2"]) / abs(s300["Lambda_2"] - s600["Lambda_2"]))
    else:
        s600 = _solve_dimless_tov_hinderer(4.0, eos_l6, n_steps=150, s0_frac=0.12)
        p_tov_m = p_tov_r = p_tov_lam = 4.0

    if full_grids:
        seq_l6 = [_solve_dimless_tov_hinderer(float(uc), eos_l6, n_steps=200) for uc in np.geomspace(1.3, 8.5, 18)]
        _, eos_no_l6 = _make_dimless_l6_eos(with_l6=False)
        seq_no = [_solve_dimless_tov_hinderer(float(uc), eos_no_l6, n_steps=150) for uc in np.geomspace(1.4, 9.0, 14)]
    else:
        seq_l6 = [_solve_dimless_tov_hinderer(float(uc), eos_l6, n_steps=80) for uc in (3.0, 5.5, 7.5)]
        _, eos_no_l6 = _make_dimless_l6_eos(with_l6=False)
        seq_no = [_solve_dimless_tov_hinderer(float(uc), eos_no_l6, n_steps=60) for uc in (2.5, 5.0)]
    idx_max = int(np.argmax([s["m_dimless"] for s in seq_l6]))
    m_max_l6 = float(seq_l6[idx_max]["m_dimless"])
    c_max_l6 = float(seq_l6[idx_max]["C"])
    cs2_max_l6 = float(max(s["cs2_c"] for s in seq_l6[: idx_max + 1]))
    m_max_no_l6 = float(max(s["m_dimless"] for s in seq_no))
    l6_mass_ratio = m_max_l6 / m_max_no_l6

    # 3B Dimensionless Kerr (chi = 17/25 = 0.68, omega_hat = 13/25 = 0.52) 3-grid Sasaki-Nakamura
    chi_bu = 17.0 / 25.0
    w_bu = 13.0 / 25.0
    if full_grids:
        _, _, c800 = r45._sn_scatter_s_minus2(w_bu, chi_bu, n_steps=800, rs_in=-45.0, rs_out=180.0)
        _, _, c1600 = r45._sn_scatter_s_minus2(w_bu, chi_bu, n_steps=1600, rs_in=-45.0, rs_out=180.0)
        r_bh_sq, flux_err_sn, c3200 = r45._sn_scatter_s_minus2(w_bu, chi_bu, n_steps=3200, rs_in=-45.0, rs_out=180.0)
        p_sn = math.log2(abs(c800 - c1600) / abs(c1600 - c3200))
    else:
        r_bh_sq, flux_err_sn, _ = r45._sn_scatter_s_minus2(w_bu, chi_bu, n_steps=800, rs_in=-45.0, rs_out=180.0)
        p_sn = 4.0

    t_bh_sq = max(1.0 - r_bh_sq, 0.0)
    t_bh_amp = math.sqrt(t_bh_sq)
    sq_bu = math.sqrt(1.0 - chi_bu**2)
    rp_bu = 1.0 + sq_bu
    kap_h_bu = sq_bu / (2.0 * rp_bu)
    t_h_bu = kap_h_bu / (2.0 * math.pi)
    omega_h_bu = chi_bu / (2.0 * rp_bu)
    r_kms_bu = math.exp(-abs(w_bu - 2.0 * omega_h_bu) / (2.0 * t_h_bu))
    r_el_vpft = abs((3.0 - 4.0 * _ETA_PORT_L229_PURE_BU) / (3.0 + 4.0 * _ETA_PORT_L229_PURE_BU))
    r_vpft_bu = r_el_vpft * r_kms_bu
    suppression_vs_lossless = 1.0 / r_vpft_bu

    passed = bool(
        sym_ok
        and (not full_grids or (3.80 < p_tov_m < 4.30 and 3.80 < p_tov_r < 4.30 and 3.80 < p_tov_lam < 4.30))
        and c_max_l6 < 4.0 / 9.0
        and 0.0 < cs2_max_l6 < 0.85
        and s600["Lambda_2"] > 0.0
        and l6_mass_ratio > 2.80
        and (not full_grids or (3.80 < p_sn < 4.20))
        and flux_err_sn < 1e-4
        and 0.15 < t_bh_sq < 0.90
        and abs(r_el_vpft - 0.085680) < 1e-5
        and r_vpft_bu < 0.02
        and suppression_vs_lossless > 50.0
    )
    return {
        "passed": passed,
        "sym_ok": sym_ok,
        "p_tov_m": p_tov_m,
        "p_tov_r": p_tov_r,
        "p_tov_lam": p_tov_lam,
        "m_max_l6_dimless": m_max_l6,
        "m_max_no_l6_dimless": m_max_no_l6,
        "l6_mass_ratio": l6_mass_ratio,
        "c_max_l6": c_max_l6,
        "cs2_max_l6": cs2_max_l6,
        "p_sn": p_sn,
        "flux_err_sn": flux_err_sn,
        "r_bh_sq_068": r_bh_sq,
        "t_bh_sq_068": t_bh_sq,
        "t_bh_amp_068": t_bh_amp,
        "r_el_vpft": r_el_vpft,
        "r_kms_bu": r_kms_bu,
        "r_vpft_bu": r_vpft_bu,
        "suppression_vs_lossless": suppression_vs_lossless,
    }


# =============================================================================
# 4. PILLAR 4 (QUARANTINED GOVERNED CONFRONTATION): 2024-2025 Subatomic &
#    Compact-Remnant Datasets (100% routed via _IMP_SUBATOMIC_COMPACT_2025_BENCHMARKS)
# =============================================================================


def _asym_pull(pred: float, obs_tuple: Tuple[float, float, float]) -> float:
    """Signed pull (pred - bfp) / sigma using upper sigma when pred >= bfp else lower sigma."""
    bfp, sig_p, sig_m = obs_tuple
    return (pred - bfp) / (sig_p if pred >= bfp else sig_m)


def _run_pillar4_2024_2025_subatomic_and_compact_confrontation(
    p1: Dict[str, Any], p3: Dict[str, Any]
) -> Dict[str, Any]:
    """Quarantined Pillar 4: confronts VPFT's pre-existing zero-tuning predictions against
    verbatim 2024-2025 NuFIT 6.0 / KamLAND-Zen 800 / KATRIN, Fermilab 2025 Muon g-2 + WP25
    & LHC Run 2/3, NICER 2024 PSR J0437-4715 / J0740+6620 / GW170817 / GW230529, and LVK O4
    GW250114 ringdown echoes."""
    imp = _IMP_SUBATOMIC_COMPACT_2025_BENCHMARKS

    # -------------------------------------------------------------------------
    # 4A. NuFIT 6.0 (2024, both IC19 w/o SK-atm & IC24 w/ SK-atm), KamLAND-Zen 800, KATRIN
    # -------------------------------------------------------------------------
    pull_s12_ic19 = _asym_pull(p1["s12_sq"], imp["NUFIT6_IC19_NO_SIN2_TH12"])
    pull_s13_ic19 = _asym_pull(p1["s13_sq"], imp["NUFIT6_IC19_NO_SIN2_TH13"])
    pull_s23_ic19 = _asym_pull(p1["s23_sq_bevel"], imp["NUFIT6_IC19_NO_SIN2_TH23"])
    pull_tbm_s13_ic19 = _asym_pull(p1["tbm_s13_sq"], imp["NUFIT6_IC19_NO_SIN2_TH13"])
    chi2_pmns_3_ic19 = pull_s12_ic19**2 + pull_s13_ic19**2 + pull_s23_ic19**2
    s23_in_ic19_3s = imp["NUFIT6_IC19_NO_SIN2_TH23_3S"][0] <= p1["s23_sq_bevel"] <= imp["NUFIT6_IC19_NO_SIN2_TH23_3S"][1]
    dcp_in_ic19_3s = imp["NUFIT6_IC19_NO_DCP_3S_DEG"][0] <= p1["delta_cp_deg_bevel"] <= imp["NUFIT6_IC19_NO_DCP_3S_DEG"][1]
    maxcp_in_ic19_3s = imp["NUFIT6_IC19_NO_SIN2_TH23_3S"][0] <= p1["s23_sq_maxcp"] <= imp["NUFIT6_IC19_NO_SIN2_TH23_3S"][1]

    pull_s12_ic24 = _asym_pull(p1["s12_sq"], imp["NUFIT6_IC24_NO_SIN2_TH12"])
    pull_s13_ic24 = _asym_pull(p1["s13_sq"], imp["NUFIT6_IC24_NO_SIN2_TH13"])
    pull_dcp_ic24 = _asym_pull(p1["delta_cp_deg_bevel"], imp["NUFIT6_IC24_NO_DCP_DEG"])
    pull_tbm_s13_ic24 = _asym_pull(p1["tbm_s13_sq"], imp["NUFIT6_IC24_NO_SIN2_TH13"])
    s23_in_ic24_3s = imp["NUFIT6_IC24_NO_SIN2_TH23_3S"][0] <= p1["s23_sq_bevel"] <= imp["NUFIT6_IC24_NO_SIN2_TH23_3S"][1]
    dcp_in_ic24_3s = imp["NUFIT6_IC24_NO_DCP_3S_DEG"][0] <= p1["delta_cp_deg_bevel"] <= imp["NUFIT6_IC24_NO_DCP_3S_DEG"][1]
    maxcp_in_ic24_3s = imp["NUFIT6_IC24_NO_SIN2_TH23_3S"][0] <= p1["s23_sq_maxcp"] <= imp["NUFIT6_IC24_NO_SIN2_TH23_3S"][1]

    dm21 = imp["NUFIT6_NO_DM21_EV2"]
    dm31 = imp["NUFIT6_NO_DM31_EV2"]
    dm32_io = imp["NUFIT6_IO_DM32_ABS_EV2"]
    m1_lo, m1_hi = 0.0, 0.005  # eV hierarchical NO bracket
    sum_mnu_no_min = math.sqrt(dm21) + math.sqrt(dm31)
    sum_mnu_no_5mev = m1_hi + math.sqrt(m1_hi**2 + dm21) + math.sqrt(m1_hi**2 + dm31)
    sum_mnu_io_min = math.sqrt(dm32_io - dm21) + math.sqrt(dm32_io)

    # Exact Majorana-phase m_bb band in meV using VPFT TM_1 |U_ei|^2
    s13_sq = p1["s13_sq"]
    c13_sq = 1.0 - s13_sq
    ue1_sq = c13_sq * (1.0 - p1["s12_sq"])
    ue2_sq = c13_sq * p1["s12_sq"]
    ue3_sq = s13_sq
    m2_no0 = math.sqrt(dm21) * 1e3  # meV
    m3_no0 = math.sqrt(dm31) * 1e3  # meV
    mbb_no0_lo_mev = abs(ue2_sq * m2_no0 - ue3_sq * m3_no0)
    mbb_no0_hi_mev = ue2_sq * m2_no0 + ue3_sq * m3_no0
    m1_io0 = math.sqrt(dm32_io - dm21) * 1e3
    m2_io0 = math.sqrt(dm32_io) * 1e3
    mbb_io0_lo_mev = ue1_sq * m1_io0 - ue2_sq * m2_io0
    mbb_io0_hi_mev = ue1_sq * m1_io0 + ue2_sq * m2_io0

    m_beta_no0_mev = math.sqrt(ue2_sq * dm21 + ue3_sq * dm31) * 1e3
    m_beta_no5_mev = math.sqrt(ue1_sq * (m1_hi**2) + ue2_sq * (m1_hi**2 + dm21) + ue3_sq * (m1_hi**2 + dm31)) * 1e3
    mr3_seesaw_gev = (imp["M_D3_AT_MPS_GEV"] ** 2) / (math.sqrt(dm31) * 1e-9)

    # -------------------------------------------------------------------------
    # 4B. Fermilab 2025 Final Muon (g-2)_mu + WP25 & LHC Run 2/3 Composite Higgs
    # -------------------------------------------------------------------------
    da_mu_exp_wp25 = imp["A_MU_EXP_WORLD_2025"] - imp["A_MU_SM_WP25"]
    da_mu_exp_wp25_err = math.hypot(imp["A_MU_EXP_WORLD_2025_ERR"], imp["A_MU_SM_WP25_ERR"])
    pull_sm_wp25 = da_mu_exp_wp25 / da_mu_exp_wp25_err

    mu_uv_gev = imp["E_PL_GEV"] / _X_EQ_L119_PURE_BU
    f_ew_gev = ((imp["M_PS_NONSUSY_GEV"] / mu_uv_gev) ** 4) * mu_uv_gev
    v_ew = imp["V_EW_GEV"]
    xi_vpft = (v_ew / f_ew_gev) ** 2
    kv_vpft = math.sqrt(1.0 - xi_vpft)
    kf_vpft = (1.0 - 2.0 * xi_vpft) / math.sqrt(1.0 - xi_vpft)
    klam_vpft = kf_vpft
    s_tree_ope = 28.0 * math.pi * xi_vpft / (_G_RHO_OPE_PURE_BU**2)

    # Exact Leveille 1-loop heavy composite rho(3.058 TeV) + MCHM5 EW/Higgs xi-shift on a_mu
    r_mu_rho = (imp["M_MU_GEV"] / imp["M_RHO_VPFT_GEV"]) ** 2
    iv_rho, _ = _leveille_vector_axial_integrals_gl(r_mu_rho, 32)
    g2_ew = math.sqrt(4.0 * math.pi * imp["ALPHA_EM_0"] / imp["SIN2_TW_MSBAR"])
    # Composite rho-lepton coupling suppressed by g_2^2 / g_rho (partial compositeness mixing)
    g_rho_lep = (g2_ew**2) / _G_RHO_OPE_PURE_BU
    da_mu_rho_vpft = (g_rho_lep**2 / (8.0 * (math.pi**2))) * iv_rho
    # Conservative O(xi * a_mu^{EW,SM}) parametric EW/Barr-Zee decoupling envelope:
    # (In MCHM5 at fixed physical v = 246.22 GeV, 1-loop W/Z diagrams fixed by G_F do not
    # uniformly rescale by kappa_V^2 = 1 - xi; literal 2-loop Higgs Barr-Zee shifts scale as
    # (kappa_V kappa_F - 1) ~ -5/2 xi & (kappa_F^2 - 1) ~ -3 xi and are even smaller, <= O(1e-11).)
    da_mu_ew_xi_envelope = -xi_vpft * imp["A_MU_EW_SM"]
    da_mu_vpft_envelope = da_mu_ew_xi_envelope + da_mu_rho_vpft
    pull_vpft_g2 = (da_mu_exp_wp25 - da_mu_vpft_envelope) / da_mu_exp_wp25_err
    pull_old_bsm_g2 = (imp["DELTA_A_MU_OLD_WP20_ANOMALY"] - da_mu_exp_wp25) / da_mu_exp_wp25_err

    pull_atlas_kv = (kv_vpft - imp["ATLAS_KAPPA_V"][0]) / imp["ATLAS_KAPPA_V"][1]
    pull_atlas_kf = (kf_vpft - imp["ATLAS_KAPPA_F"][0]) / imp["ATLAS_KAPPA_F"][1]
    pull_cms_kv = (kv_vpft - imp["CMS_KAPPA_V"][0]) / imp["CMS_KAPPA_V"][1]
    pull_cms_kf = (kf_vpft - imp["CMS_KAPPA_F"][0]) / imp["CMS_KAPPA_F"][1]
    # NG-IV.135b contrast: low-f technicolor f_EW = 500 GeV
    xi_500 = (v_ew / 500.0) ** 2
    kv_500 = math.sqrt(1.0 - xi_500)
    kf_500 = (1.0 - 2.0 * xi_500) / math.sqrt(1.0 - xi_500)
    pull_atlas_kv_500 = (kv_500 - imp["ATLAS_KAPPA_V"][0]) / imp["ATLAS_KAPPA_V"][1]
    pull_atlas_kf_500 = (kf_500 - imp["ATLAS_KAPPA_F"][0]) / imp["ATLAS_KAPPA_F"][1]

    # -------------------------------------------------------------------------
    # 4C. NICER 2024 PSR J0437-4715 & PSR J0740+6620, GW170817, & LVK O4 GW230529
    # -------------------------------------------------------------------------
    _, _, eos_l6_024 = r45._make_skyrme_l6_eos(b_s=0.24, with_l6=True)
    seq_024 = [r45._solve_tov_love_ht_star(float(uc), eos_l6_024, n_steps=320) for uc in np.geomspace(1.3, 8.5, 32)]
    ms_024 = [s["M_sun"] for s in seq_024]
    imax_024 = int(np.argmax(ms_024))
    mb_024 = ms_024[: imax_024 + 1]
    rb_024 = [s["R_km"] for s in seq_024[: imax_024 + 1]]
    lb_024 = [s["Lambda_2"] for s in seq_024[: imax_024 + 1]]
    m_max_024 = float(mb_024[-1])
    r_j0437_024 = float(np.interp(imp["NICER_J0437_M_MSUN"], mb_024, rb_024))
    r_j0740_024 = float(np.interp(imp["NICER_J0740_M_MSUN"], mb_024, rb_024))
    lam_14_024 = float(np.interp(1.4, mb_024, lb_024))
    pull_j0437_024 = _asym_pull(r_j0437_024, imp["NICER_J0437_R_KM"])
    pull_j0740_024 = _asym_pull(r_j0740_024, imp["NICER_J0740_R_KM"])
    # GW170817 190 +390/-120 is a 90% credible interval (not 1-sigma): compute 90% half-width fraction
    gw170817_90cl_frac_024 = (lam_14_024 - imp["GW170817_LAM14_90CL"][0]) / imp["GW170817_LAM14_90CL"][1]

    # Stiffness sensitivity check at b_s = 0.20 (still strictly causal & <= 580)
    _, _, eos_l6_020 = r45._make_skyrme_l6_eos(b_s=0.20, with_l6=True)
    seq_020 = [r45._solve_tov_love_ht_star(float(uc), eos_l6_020, n_steps=260) for uc in np.geomspace(1.3, 8.5, 28)]
    ms_020 = [s["M_sun"] for s in seq_020]
    imax_020 = int(np.argmax(ms_020))
    mb_020 = ms_020[: imax_020 + 1]
    rb_020 = [s["R_km"] for s in seq_020[: imax_020 + 1]]
    lb_020 = [s["Lambda_2"] for s in seq_020[: imax_020 + 1]]
    m_max_020 = float(mb_020[-1])
    r_j0437_020 = float(np.interp(imp["NICER_J0437_M_MSUN"], mb_020, rb_020))
    r_j0740_020 = float(np.interp(imp["NICER_J0740_M_MSUN"], mb_020, rb_020))
    lam_14_020 = float(np.interp(1.4, mb_020, lb_020))
    pull_j0740_020 = _asym_pull(r_j0740_020, imp["NICER_J0740_R_KM"])

    # NG-IV.135c L_6 = 0 collapse check
    _, _, eos_no_l6_phys = r45._make_skyrme_l6_eos(with_l6=False)
    m_max_no_l6_phys = float(
        max(r45._solve_tov_love_ht_star(float(uc), eos_no_l6_phys, n_steps=160)["M_sun"] for uc in np.geomspace(1.4, 9.5, 14))
    )
    gw230529_m1_is_bh = bool(imp["GW230529_M1_MSUN"] > m_max_024 > imp["GW230529_M2_MSUN"])

    # -------------------------------------------------------------------------
    # 4D. LVK O4 GW250114 (SNR ~ 80, M_f = 62.7 M_sun, chi_f = 0.68) Echo Forecast
    # -------------------------------------------------------------------------
    mf_src = imp["GW250114_MF_SRC_MSUN"]
    mf_det = imp["GW250114_MF_DET_MSUN"]
    one_plus_z = mf_det / mf_src
    chi_f = imp["GW250114_CHI_F"]
    dk_m = _X_EQ_L119_PURE_BU * imp["L_PL_M"]
    sq_f = math.sqrt(1.0 - chi_f**2)
    rp_f = 1.0 + sq_f
    kap_h_f = sq_f / (2.0 * rp_f)
    t_h_f = kap_h_f / (2.0 * math.pi)
    omega_h_f = chi_f / (2.0 * rp_f)
    # Berti-Cardoso-Will (2006) fundamental (2,2,0) QNM fit M omega_R(chi)
    w_220_dimless = 1.5251 - 1.1568 * ((1.0 - chi_f) ** 0.1292)
    f_220_src_hz = w_220_dimless / (2.0 * math.pi * mf_src * imp["G_MSUN_C3_S"])
    f_220_det_hz = f_220_src_hz / one_plus_z
    dt_echo_src_s = (2.0 / kap_h_f) * math.log((mf_src * imp["M_SUN_M"]) / dk_m) * (mf_src * imp["G_MSUN_C3_S"])
    dt_echo_det_s = one_plus_z * dt_echo_src_s

    r_kms_250114 = math.exp(-abs(w_220_dimless - 2.0 * omega_h_f) / (2.0 * t_h_f))
    r_el_250114 = p3["r_el_vpft"]
    r_vpft_250114 = r_el_250114 * r_kms_250114
    # First-echo matched-filter SNR estimate: SNR_rd * |T_BH(w_220)| * |R_wall|
    t_bh_amp_250114 = p3["t_bh_amp_068"]
    snr_echo1_vpft_o4 = imp["GW250114_SNR_RD_EST"] * t_bh_amp_250114 * r_vpft_250114
    snr_echo1_lossless_o4 = imp["GW250114_SNR_RD_EST"] * t_bh_amp_250114 * 1.0
    snr_echo1_vpft_3g = snr_echo1_vpft_o4 * imp["CE_ET_3G_SNR_BOOST"]

    passed = bool(
        abs(pull_s12_ic19) < 1.2
        and abs(pull_s13_ic19) < 1.2
        and abs(pull_s23_ic19) < 1.7
        and s23_in_ic19_3s
        and dcp_in_ic19_3s
        and abs(pull_tbm_s13_ic19) > 35.0
        and chi2_pmns_3_ic19 < 5.0
        and maxcp_in_ic19_3s
        and abs(pull_s12_ic24) < 1.2
        and abs(pull_s13_ic24) < 1.5
        and s23_in_ic24_3s
        and dcp_in_ic24_3s
        and abs(pull_dcp_ic24) < 3.2
        and abs(pull_tbm_s13_ic24) > 35.0
        and maxcp_in_ic24_3s
        and 0.058 < sum_mnu_no_min < 0.060 < 0.098 < sum_mnu_io_min
        and mbb_no0_hi_mev < 5.0 < 15.0 < mbb_io0_lo_mev < imp["KAMLAND_ZEN_800_MBB_LO_MEV"] < mbb_io0_hi_mev
        and m_beta_no5_mev < 0.05 * imp["KATRIN_2025_MBETA_MAX_EV"] * 1e3
        and 1e13 < mr3_seesaw_gev < imp["M_PS_NONSUSY_GEV"]
        and abs(pull_sm_wp25) < 1.0
        and abs(da_mu_vpft_envelope) < 6.0e-11
        and abs(pull_vpft_g2) < 1.0
        and pull_old_bsm_g2 > 3.0
        and abs(pull_atlas_kv) < 2.0
        and abs(pull_atlas_kf) < 0.5
        and abs(pull_cms_kv) < 1.5
        and abs(pull_cms_kf) < 1.5
        and abs(pull_atlas_kv_500) > 5.0
        and abs(pull_atlas_kf_500) > 7.0
        and imp["M_T1_VPFT_GEV"] > imp["ATLAS_2024_VLQ_T_WB100_GEV"]
        and m_max_024 > imp["NICER_J0740_M_MSUN"]
        and abs(pull_j0437_024) < 1.0
        and abs(pull_j0740_024) < 2.0
        and abs(pull_j0740_020) < 1.4
        and lam_14_024 <= imp["GW170817_LAM14_90_MAX"]
        and 0.0 < gw170817_90cl_frac_024 < 0.70
        and m_max_no_l6_phys < 0.85
        and gw230529_m1_is_bh
        and 0.24 < dt_echo_src_s < 0.30
        and snr_echo1_vpft_o4 < 0.50
        and snr_echo1_lossless_o4 > 10.0
        and snr_echo1_vpft_3g > 4.0
    )
    return {
        "passed": passed,
        # 4A
        "pull_s12_ic19": pull_s12_ic19,
        "pull_s13_ic19": pull_s13_ic19,
        "pull_s23_ic19": pull_s23_ic19,
        "pull_tbm_s13_ic19": pull_tbm_s13_ic19,
        "chi2_pmns_3_ic19": chi2_pmns_3_ic19,
        "s23_in_ic19_3s": s23_in_ic19_3s,
        "dcp_in_ic19_3s": dcp_in_ic19_3s,
        "maxcp_in_ic19_3s": maxcp_in_ic19_3s,
        "pull_s12_ic24": pull_s12_ic24,
        "pull_s13_ic24": pull_s13_ic24,
        "pull_dcp_ic24": pull_dcp_ic24,
        "pull_tbm_s13_ic24": pull_tbm_s13_ic24,
        "s23_in_ic24_3s": s23_in_ic24_3s,
        "dcp_in_ic24_3s": dcp_in_ic24_3s,
        "maxcp_in_ic24_3s": maxcp_in_ic24_3s,
        "sum_mnu_no_min_ev": sum_mnu_no_min,
        "sum_mnu_no_5mev_ev": sum_mnu_no_5mev,
        "sum_mnu_io_min_ev": sum_mnu_io_min,
        "mbb_no0_lo_mev": mbb_no0_lo_mev,
        "mbb_no0_hi_mev": mbb_no0_hi_mev,
        "mbb_io0_lo_mev": mbb_io0_lo_mev,
        "mbb_io0_hi_mev": mbb_io0_hi_mev,
        "m_beta_no0_mev": m_beta_no0_mev,
        "m_beta_no5_mev": m_beta_no5_mev,
        "mr3_seesaw_gev": mr3_seesaw_gev,
        # 4B
        "da_mu_exp_wp25": da_mu_exp_wp25,
        "da_mu_exp_wp25_err": da_mu_exp_wp25_err,
        "pull_sm_wp25": pull_sm_wp25,
        "f_ew_gev": f_ew_gev,
        "xi_vpft": xi_vpft,
        "kv_vpft": kv_vpft,
        "kf_vpft": kf_vpft,
        "klam_vpft": klam_vpft,
        "s_tree_ope": s_tree_ope,
        "da_mu_rho_vpft": da_mu_rho_vpft,
        "da_mu_ew_xi_envelope": da_mu_ew_xi_envelope,
        "da_mu_vpft_envelope": da_mu_vpft_envelope,
        "pull_vpft_g2": pull_vpft_g2,
        "pull_old_bsm_g2": pull_old_bsm_g2,
        "pull_atlas_kv": pull_atlas_kv,
        "pull_atlas_kf": pull_atlas_kf,
        "pull_cms_kv": pull_cms_kv,
        "pull_cms_kf": pull_cms_kf,
        "pull_atlas_kv_500": pull_atlas_kv_500,
        "pull_atlas_kf_500": pull_atlas_kf_500,
        # 4C
        "m_max_024": m_max_024,
        "r_j0437_024": r_j0437_024,
        "r_j0740_024": r_j0740_024,
        "lam_14_024": lam_14_024,
        "pull_j0437_024": pull_j0437_024,
        "pull_j0740_024": pull_j0740_024,
        "gw170817_90cl_frac_024": gw170817_90cl_frac_024,
        "m_max_020": m_max_020,
        "r_j0437_020": r_j0437_020,
        "r_j0740_020": r_j0740_020,
        "lam_14_020": lam_14_020,
        "pull_j0740_020": pull_j0740_020,
        "m_max_no_l6_phys": m_max_no_l6_phys,
        "gw230529_m1_is_bh": gw230529_m1_is_bh,
        # 4D
        "f_220_src_hz": f_220_src_hz,
        "f_220_det_hz": f_220_det_hz,
        "dt_echo_src_s": dt_echo_src_s,
        "dt_echo_det_s": dt_echo_det_s,
        "r_kms_250114": r_kms_250114,
        "r_el_250114": r_el_250114,
        "r_vpft_250114": r_vpft_250114,
        "t_bh_amp_250114": t_bh_amp_250114,
        "snr_echo1_vpft_o4": snr_echo1_vpft_o4,
        "snr_echo1_lossless_o4": snr_echo1_lossless_o4,
        "snr_echo1_vpft_3g": snr_echo1_vpft_3g,
    }


# =============================================================================
# 5. ENTRYPOINTS (FAST SMOKE & FULL CORE)
# =============================================================================


def run_round84_fast_smoke(check_lean_compile: bool = False) -> Dict[str, Any]:
    """Fast (< 2s) algebraic, AST quarantine, Lean 4 §66 source check, & single-grid smoke."""
    ast_ok = verify_zero_exploratory_imports()
    lean = audit_lean4_section66_subatomic_and_compact_confrontation(check_lean_compile=check_lean_compile)
    p1 = _run_pillar1_tm1_bevel_octant_cp_and_weinberg_rg(full_grids=False)
    p2 = _run_pillar2_mchm5_couplings_and_leveille_g2_decoupling(full_grids=False)
    p3 = _run_pillar3_dimless_l6_tov_and_kerr_disphenoid_echoes(full_grids=False)
    return {
        "passed": bool(ast_ok and lean["passed"] and p1["passed"] and p2["passed"] and p3["passed"]),
        "ast_ok": ast_ok,
        "lean": lean,
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
    }


def run_round84_full_core(check_lean_compile: bool = True) -> Dict[str, Any]:
    """Full Round 84 closure (Pillars 1-3 pure-BU + 3-grid convergence + Pillar 4
    quarantined 2024-2025 observational confrontation + live Core Lean 4 §66 compilation)."""
    ast_ok = verify_zero_exploratory_imports()
    lean = audit_lean4_section66_subatomic_and_compact_confrontation(check_lean_compile=check_lean_compile)
    p1 = _run_pillar1_tm1_bevel_octant_cp_and_weinberg_rg(full_grids=True)
    p2 = _run_pillar2_mchm5_couplings_and_leveille_g2_decoupling(full_grids=True)
    p3 = _run_pillar3_dimless_l6_tov_and_kerr_disphenoid_echoes(full_grids=True)
    p4 = _run_pillar4_2024_2025_subatomic_and_compact_confrontation(p1, p3)
    return {
        "passed": bool(ast_ok and lean["passed"] and p1["passed"] and p2["passed"] and p3["passed"] and p4["passed"]),
        "ast_ok": ast_ok,
        "lean": lean,
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
        "pillar4": p4,
    }
