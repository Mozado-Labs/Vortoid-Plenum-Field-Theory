r"""VPFT Round 94 Core Verifier (`L8.1.17` `CERTIFIED_BU`, Track C Step C2:
Gravitational-Portal 4-Form Kinetic-Mixing Constant `c_4` via Dimension-6
Witten-Veneziano Composite Topological Portal [`NG-IV.145a`], Microscopic
Grain-Wall `Q_H* -> Q_H` Dynamical Relaxation Rate `Gamma(z)/H(z)` Across
`z_cross = 1.28` [`NG-IV.145b`], & First-Order 4-Field Yukawa-Filtered
Seam-Compliance Variational Derivation of Potential Screening `S(w) = 1/(1+w^p)`
[`NG-IV.145c`] + Cluster-Infalling Spiral Galaxy Quenching, Core Lean 4 §76).
=========================================================================================
Gate W4-4 Dual-Track Quarantine (100% Self-Contained):
  - Pillars 1, 2, and 3 are 100% dimensionless, zero-postulate, pure bottom-up (ZERO
    empirical GeV/meV/km/s/kpc/Mpc/M_sun/Planck/DESI/SPARC/KiDS-1000/X-COP/Virgo
    literals; ZERO imports from `_round*`, `dag_round*`, `exp_*`, or `scratchpad`;
    NOT eagerly imported in `pft5/__init__.py`; AST-audited by Guard 0 across every
    pure-BU function).
  - Pillar 4 strictly quarantines 100% of empirical physical-unit benchmarks through
    `_IMP_ROUND94_PORTAL_KINETICS_SCREENING_BENCHMARKS` with ZERO target inversion
    of `Lambda_{DE,obs}`, `Omega_c h^2`, SPARC, KiDS-1000, or X-COP.
"""
from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VPFT_CORE_LEAN = PROJECT_ROOT / "formal" / "VPFTCore.lean"
LEAN4_R94_DECL = (
    "four_form_witten_veneziano_portal_grain_wall_kinetic_window_"
    "and_seam_compliance_screening_witness_identities"
)

# =============================================================================
# QUARANTINED EMPIRICAL BENCHMARK DICTIONARY (STRICTLY PILLAR 4 ONLY)
# =============================================================================
_IMP_ROUND94_PORTAL_KINETICS_SCREENING_BENCHMARKS: Dict[str, Any] = {
    # Physical SI / Astronomical / Particle Units (CODATA / PDG / IMP.COSMO)
    "G_SI": 6.67430e-11,
    "C_SI": 299792458.0,
    "C_KMS": 299792.458,
    "M_SUN_KG": 1.98847e30,
    "KPC_M": 3.0856775814913673e19,
    "MPC_M": 3.0856775814913673e22,
    "G_KPC": 4.30091e-6,  # kpc (km/s)^2 / M_sun
    "E_PL_GEV": 1.220890e19,
    "X_EQ_PURE_BU": 1.41076385,  # L1.1.9 pure-BU nucleation ratio
    "M_PS_GEV": 1.0e15,  # L5.2.21 / L8.1.11 Pati-Salam scale
    "M_P_EV": 938.27208816e6,
    # L5.2.22 Composite Electroweak Resonance Bracket & Lattice SU(N_c) WV Benchmarks
    # (Witten 1979; Veneziano 1979; Ce et al. 2015 JHEP 08, 220; Bonanno et al. 2024)
    "L5222_M_T1_GEV": 2123.0,
    "L5222_M_RHO1_GEV": 3058.0,
    "QCD_CHI_TOP_WV_MEV": 180.0,  # Witten-Veneziano chi_top^(1/4) ~ 180 MeV
    "QCD_CHI_TOP_YM_MEV": 191.0,  # Pure SU(3) YM lattice chi_top^(1/4) ~ 191 MeV
    "QCD_F_PI_PESKIN_MEV": 130.2,  # f_pi = sqrt(2) F_pi (normalization sensitivity only)
    "QCD_F_PI_CHPT_MEV": 92.1,  # F_pi (consistent ChPT normalization matching MCHM5 f_EW)
    "NC_QCD_REF": 3.0,
    "NC_VPFT_COMP": 4.0,
    "SM_WEYL_NF_AXIAL": 48.0,  # 24 Dirac = 48 Weyl chiral fermions (1/(384 pi^2) per Weyl)
    # Observed Dark-Energy Scale (comparison reference only, NEVER inverted!)
    "LAMBDA_DE_OBS_MEV": 2.253,
    "LAMBDA_DE_EV": 2.253e-3,
    # Planck 2018 & DESI DR2 Cosmological Anchors + L7.1.6 / L8.1.9 / L8.1.11 Scales
    "H0_PLANCK_KMS_MPC": 67.4,
    "PLANCK18_OMEGA_M": 0.3153,
    "PLANCK18_OMEGA_L": 0.6847,
    "OMEGA_C_H2_L819": 0.1251,  # Forward L8.1.9 / L8.1.16 Q-Hopfion relic
    "OMEGA_C_H2_PLANCK_REF": 0.1200,
    "R_DMB_L819": 5.5938,
    "Z_STAR_PLANCK18": 1089.92,
    "Z_LYA_DESIDR2": 2.33,
    "Z_CROSS_L8111": 1.28,
    "DA_WALL_L8111": 0.03,
    "XI_DOM_T0_M": 0.60e-3,  # L7.1.6 polycrystalline domain size 0.60 mm today
    "V_PEC_LINEAR_Z128_KMS": 100.0,  # Pre-conversion linear-structure peculiar speed at z=1.28
    "VFLAT_MAX_SPARC_KMS": 300.0,  # NGC 2841 scale
    "K_LYA_1_INV_MPC": 1.0,
    "K_LYA_5_INV_MPC": 5.0,
    "GAL_RMIN_KPC": 0.5,
    "GAL_CORE_SOFT_KPC": 3.0,
    "SPARC_BENCH_MB_MSUN": 1.0e11,
    "SPARC_BENCH_REVAL_KPC": 20.0,
    "KIDS_REVAL_KPC": 300.0,
    # Mistele et al. (2024, ApJL 969, L3, arXiv:2406.09685) Verbatim Table 2 LTG(<1000)
    "MISTELE24_H0_KMS_MPC": 73.0,
    "MISTELE24_LOG_MB_SYS_DEX": 0.10,
    "MISTELE24_LTG_1000": (
        (10.08, 131.8, 10.4),
        (10.66, 169.4, 12.1),
        (10.95, 197.5, 10.1),
        (11.23, 238.9, 12.8),
    ),
    # Cosmic Supercluster Ambient Wells (Laniakea/Great Attractor & Shapley)
    "L_LSS_FILTER_MPC": 10.0,
    "L_LSS_TOO_SHORT_MPC": 0.3,
    "GREAT_ATTRACTOR_DIST_MPC": 65.0,
    "GREAT_ATTRACTOR_PHI_C2": 2.2e-5,
    "SHAPLEY_DIST_MPC": 200.0,
    "SHAPLEY_PHI_C2": 3.5e-5,
    # Host Galaxy Clusters: Virgo (Fouque et al. 2001 / Kashibadze et al. 2020) & X-COP A1795 (Ettori et al. 2019)
    "VIRGO_M200_MSUN": 1.40e14,
    "VIRGO_R200_MPC": 1.08,
    "VIRGO_C200": 4.0,
    "A1795_M200_MSUN": 6.53e14,
    "A1795_R500_MPC": 1.153,
    "A1795_R200_MPC": 1.755,
    "A1795_C200": 4.0,
    # Published SPARC Disk+Bulge Profiles (Lelli, McGaugh & Schombert 2016, AJ 152, 157)
    # (name, M_disk, R_d, z_0, M_bulge, a_b, R_max, Z_max, radii_kpc, v_obs_kms)
    "SPARC_INFALL_GALAXIES": (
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
    "E_LSS_FIELD": 0.03,
    "CLUSTER_RADII_R200": (0.3, 0.6, 1.0, 2.0, 4.0),
    # Honest Coma UDG Benchmark Disclosure (Freundlich et al. 2022, A&A 658, A20; van Dokkum et al. 2019 DF44)
    "COMA_DF44_SIGMA_OBS_KMS": 33.0,
    "COMA_DF44_SIGMA_NEWT_KMS": 10.0,
}

# =============================================================================
# 0. GUARD 0: AST DUAL-TRACK QUARANTINE & LEAN 4 SECTION 76 AUDIT
# =============================================================================

_FORBIDDEN_IMPORT_SUBSTRINGS = (
    "_round",
    "dag_round",
    "exp_",
    "scratchpad",
    "plenum_annealing",
    "dynamical_dark_energy",
    "void_cosmology",
    "desi_void",
)

_FORBIDDEN_EMPIRICAL_LITERALS = (
    2.253,
    2123.0,
    3058.0,
    1.220890e19,
    0.938272088,
    938.27208816e6,
    67.4,
    0.1200,
    0.02237,
    0.3153,
    0.6847,
    1089.92,
    2.33,
    1.28,
    935.43,
    1.40e14,
    6.53e14,
    1.41076385,
    180.0,
    191.0,
    130.2,
    92.1,
    5.5938,
)

_NON_PURE_BU_FUNCS = frozenset(
    {
        "audit_round94_dual_track_quarantine",
        "_run_pillar4_quarantined_4form_portal_kinetic_jeans_and_cluster_spiral_confrontation",
        "run_round94_fast_smoke",
        "run_round94_full_verification",
    }
)


def audit_round94_dual_track_quarantine() -> Dict[str, Any]:
    """AST-audit this module to verify:
    (1) zero imports from `_round*`, `dag_round*`, `exp_*`, `scratchpad`, or legacy cosmo;
    (2) zero `_IMP_ROUND94_*` symbol/attribute leakage inside all pure-BU functions;
    (3) zero leaked empirical float literals inside all pure-BU functions;
    (4) at least 14 distinct pure-BU functions audited.
    """
    src_text = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src_text)

    forbidden_import_hits: List[str] = []
    imp_leak_hits: List[str] = []
    literal_leak_hits: List[str] = []
    pure_bu_funcs: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                low = alias.name.lower()
                if any(tok in low for tok in _FORBIDDEN_IMPORT_SUBSTRINGS) or low.startswith("exp."):
                    forbidden_import_hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            if any(tok in mod for tok in _FORBIDDEN_IMPORT_SUBSTRINGS) or mod.startswith("exp."):
                forbidden_import_hits.append(node.module or "")
            for alias in node.names:
                low = alias.name.lower()
                if any(tok in low for tok in _FORBIDDEN_IMPORT_SUBSTRINGS):
                    forbidden_import_hits.append(alias.name)

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name not in _NON_PURE_BU_FUNCS:
            pure_bu_funcs.append(node.name)
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Name)
                    and sub.id == "_IMP_ROUND94_PORTAL_KINETICS_SCREENING_BENCHMARKS"
                ):
                    imp_leak_hits.append(f"{node.name}:{sub.id}")
                elif (
                    isinstance(sub, ast.Attribute)
                    and sub.attr == "_IMP_ROUND94_PORTAL_KINETICS_SCREENING_BENCHMARKS"
                ):
                    imp_leak_hits.append(f"{node.name}.{sub.attr}")
                elif isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                    val = float(sub.value)
                    for emp in _FORBIDDEN_EMPIRICAL_LITERALS:
                        if abs(val - emp) <= 1.0e-9 * max(abs(emp), 1.0):
                            literal_leak_hits.append(f"{node.name}:{val}")

    passed = bool(
        len(forbidden_import_hits) == 0
        and len(imp_leak_hits) == 0
        and len(literal_leak_hits) == 0
        and len(pure_bu_funcs) >= 14
    )
    return {
        "quarantine_passed": passed,
        "forbidden_import_hits": forbidden_import_hits,
        "imp_leak_hits": imp_leak_hits,
        "literal_leak_hits": literal_leak_hits,
        "pure_bu_function_count": len(pure_bu_funcs),
        "pure_bu_functions": pure_bu_funcs,
    }


def _audit_lean4_section76_presence() -> Dict[str, Any]:
    """Verify Core Lean 4 Section 76 declaration, #print axioms #78, and zero sorry in code."""
    text = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    has_sec76 = "## Section 76:" in text
    has_decl = f"theorem {LEAN4_R94_DECL}" in text
    has_print = f"#print axioms {LEAN4_R94_DECL}" in text
    n_print_axioms = len(re.findall(r"^#print axioms\s+", text, flags=re.MULTILINE))
    # Strip block comments /- ... -/ and line comments -- ... before scanning for sorry
    code_only = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    has_sorry = bool(re.search(r"\bsorry\b", code_only))
    present = bool(has_sec76 and has_decl and has_print and (not has_sorry) and n_print_axioms >= 78)
    return {
        "present": present,
        "has_sec76": has_sec76,
        "has_decl": has_decl,
        "has_print": has_print,
        "n_print_axioms": n_print_axioms,
        "has_sorry": has_sorry,
    }


# =============================================================================
# 1. PILLAR 1 (PURE-BU): 5/5 EXACT 0-RESIDUAL SYMPY THEOREMS
# =============================================================================

def _verify_sympy_1a_4d_tegr_torsion_decomp_and_flrw_nullity_bu() -> Dict[str, Any]:
    """Exact 4D SymPy proof across all 24 independent components of T_{lam,mu,nu} = -T_{lam,nu,mu}:
    (i) T_{lmn} = t_{lmn} + (1/3)(eta_{lm} v_n - eta_{ln} v_m) + eps_{lmns} a^s
        with t^l_{lm} === 0, t_{[lmn]} === 0, and
        T_TEGR === (1/2) t^{lmn} t_{lmn} - (2/3) v_m v^m + (3/2) a_m a^m (0 res);
    (ii) On flat FLRW coframe e^0 = dt, e^i = a(t) dx^i:
        Riemannian Pontryagin R * R_tilde === 0 (via exact 4D Christoffel/Riemann/Weyl)
        AND homogeneous teleparallel Nieh-Yan N_4 = T^A ^ T_A === 0 (a_mu === 0) (NG-IV.145a(i)).
    """
    eta = sp.diag(-1, 1, 1, 1)
    T = [[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for l in range(4):
        for m in range(4):
            for n in range(m + 1, 4):
                sym = sp.Symbol(f"T_{l}{m}{n}", real=True)
                T[l][m][n] = sym
                T[l][n][m] = -sym

    def _raise3(arr):
        return [
            [
                [eta[l, l] * eta[m, m] * eta[n, n] * arr[l][m][n] for n in range(4)]
                for m in range(4)
            ]
            for l in range(4)
        ]

    T_up = _raise3(T)
    I1 = sum(T_up[l][m][n] * T[l][m][n] for l in range(4) for m in range(4) for n in range(4))
    I2 = sum(
        eta[m, m] * eta[l, l] * T[l][m][n] * eta[n, n] * T[n][m][l]
        for l in range(4)
        for m in range(4)
        for n in range(4)
    )
    v = [sum(eta[l, l] * T[l][l][m] for l in range(4)) for m in range(4)]
    I3 = sum(eta[m, m] * v[m] * v[m] for m in range(4))
    T_tegr = sp.Rational(1, 4) * I1 + sp.Rational(1, 2) * I2 - I3

    a_cov = [sp.Integer(0) for _ in range(4)]
    for m in range(4):
        acc = sp.Integer(0)
        for n in range(4):
            for r in range(4):
                for s in range(4):
                    lc = sp.LeviCivita(m, n, r, s)
                    if lc != 0:
                        acc += lc * T_up[n][r][s]
        a_cov[m] = sp.Rational(1, 6) * acc
    a_sq = sum(eta[m, m] * a_cov[m] * a_cov[m] for m in range(4))

    t = [
        [
            [
                T[l][m][n]
                - sp.Rational(1, 3) * (eta[l, m] * v[n] - eta[l, n] * v[m])
                - sum(sp.LeviCivita(l, m, n, s) * eta[s, s] * a_cov[s] for s in range(4))
                for n in range(4)
            ]
            for m in range(4)
        ]
        for l in range(4)
    ]
    t_trace_zero = all(
        sp.expand(sum(eta[l, l] * t[l][l][m] for l in range(4))) == 0 for m in range(4)
    )
    t_anti_zero = all(
        sp.expand(t[l][m][n] + t[m][n][l] + t[n][l][m]) == 0
        for l in range(4)
        for m in range(l + 1, 4)
        for n in range(m + 1, 4)
    )
    t_up = _raise3(t)
    t_sq = sum(t_up[l][m][n] * t[l][m][n] for l in range(4) for m in range(4) for n in range(4))
    decomp_res = sp.expand(
        T_tegr - (sp.Rational(1, 2) * t_sq - sp.Rational(2, 3) * I3 + sp.Rational(3, 2) * a_sq)
    )

    # Exact 4D flat-FLRW Riemannian Pontryagin R*R_tilde === 0 & Nieh-Yan N_4 === 0
    ts = sp.Symbol("t", real=True)
    af = sp.Function("a")(ts)
    ad = sp.diff(af, ts)
    add = sp.diff(af, ts, 2)
    g_flrw = sp.diag(-1, af**2, af**2, af**2)
    ginv = sp.diag(-1, af ** (-2), af ** (-2), af ** (-2))
    coords = (ts, sp.Symbol("x"), sp.Symbol("y"), sp.Symbol("z"))

    # Christoffel symbols Gamma^lam_{mu nu}
    Gam = [[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for l in range(4):
        for m in range(4):
            for n in range(4):
                acc = sp.Integer(0)
                for r in range(4):
                    if ginv[l, r] != 0:
                        acc += sp.Rational(1, 2) * ginv[l, r] * (
                            sp.diff(g_flrw[r, m], coords[n])
                            + sp.diff(g_flrw[r, n], coords[m])
                            - sp.diff(g_flrw[m, n], coords[r])
                        )
                Gam[l][m][n] = sp.simplify(acc)

    # Riemann tensor R^rho_{sig mu nu}
    Riem = [[[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for r in range(4):
        for s in range(4):
            for m in range(4):
                for n in range(4):
                    val = (
                        sp.diff(Gam[r][s][n], coords[m])
                        - sp.diff(Gam[r][s][m], coords[n])
                        + sum(
                            Gam[r][k][m] * Gam[k][s][n] - Gam[r][k][n] * Gam[k][s][m]
                            for k in range(4)
                        )
                    )
                    Riem[r][s][m][n] = sp.simplify(val)

    # Exact covariant Pontryagin density P_4 = (1/2) eps^{mu nu alpha beta} R^rho_{sig mu nu} R^sig_{rho alpha beta}
    pont_flrw = sp.Integer(0)
    for m in range(4):
        for n in range(4):
            for al in range(4):
                for be in range(4):
                    lc = sp.LeviCivita(m, n, al, be)
                    if lc != 0:
                        for r in range(4):
                            for s in range(4):
                                if Riem[r][s][m][n] != 0 and Riem[s][r][al][be] != 0:
                                    pont_flrw += lc * Riem[r][s][m][n] * Riem[s][r][al][be]
    pont_flrw = sp.simplify(pont_flrw)

    # Flat FLRW Weitzenbock torsion T^0_{mu nu} = 0, T^i_{0 j} = (ad/a) delta^i_j
    T_flrw = [[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for i in (1, 2, 3):
        T_flrw[i][0][i] = ad / af
        T_flrw[i][i][0] = -ad / af
    # Axial torsion a_mu on FLRW & Nieh-Yan 4-form N_4 = eps^{mu nu rho sig} T^A_{mu nu} T_{A rho sig}
    ny_flrw = sp.Integer(0)
    for m in range(4):
        for n in range(4):
            for r in range(4):
                for s in range(4):
                    lc = sp.LeviCivita(m, n, r, s)
                    if lc != 0:
                        for a_idx in range(4):
                            if T_flrw[a_idx][m][n] != 0 and T_flrw[a_idx][r][s] != 0:
                                ny_flrw += lc * g_flrw[a_idx, a_idx] * T_flrw[a_idx][m][n] * T_flrw[a_idx][r][s]
    ny_flrw = sp.simplify(ny_flrw)
    # Non-trivial FLRW scalar curvature sanity check (confirms Riem != 0!)
    ricci_00 = sp.simplify(sum(Riem[k][0][k][0] for k in range(4)))
    ricci_00_ok = sp.simplify(ricci_00 + 3 * add / af) == 0

    passed = bool(
        t_trace_zero
        and t_anti_zero
        and decomp_res == 0
        and pont_flrw == 0
        and ny_flrw == 0
        and ricci_00_ok
    )
    return {
        "passed": passed,
        "t_trace_zero": t_trace_zero,
        "t_anti_zero": t_anti_zero,
        "tegr_decomp_res_zero": bool(decomp_res == 0),
        "flrw_pontryagin_zero": bool(pont_flrw == 0),
        "flrw_nieh_yan_zero": bool(ny_flrw == 0),
        "flrw_ricci_00_ok": ricci_00_ok,
    }


def _verify_sympy_1b_dim6_wv_4form_portal_and_loop_nogo_bu() -> Dict[str, Any]:
    """Exact SymPy proof of dim-6 Witten-Veneziano 4-form kinetic-mixing portal:
    L_portal = (c_hat / Lam_UV^2) F * Q_top^comp -> eps_mix * F * G^comp
    with Q_top^comp = sqrt(chi_top) G^comp, chi_top = kap_chi * M_comp^4,
    giving e_4^eff = |eps_mix| * sqrt(chi_top) === c_4 * M_comp^4 / M_Pl^2
    where c_4 === |c_hat| * kap_chi * (M_Pl / Lam_UV)^2, and exact 2-loop
    graviton/axial-triangle suppression factor 1/(16 pi^2) on Lambda_DE (NG-IV.145a(ii)).
    """
    c_hat, kap_chi, m_comp, m_pl, lam_uv = sp.symbols(
        "c_hat kap_chi M_comp M_Pl Lam_UV", positive=True
    )
    chi_top = kap_chi * (m_comp**4)
    eps_mix = c_hat * sp.sqrt(chi_top) / (lam_uv**2)
    e4_comp = sp.sqrt(chi_top)
    e4_eff = sp.simplify(eps_mix * e4_comp)
    c4_eff = sp.simplify(c_hat * kap_chi * (m_pl / lam_uv) ** 2)
    portal_res = sp.simplify(e4_eff - c4_eff * (m_comp**4) / (m_pl**2))

    # Lambda_DE(c_4) = (e_4^2 / 2)^(1/4) ~ c_4^(1/2) => 2-loop c_4 = 1/(16 pi^2)^2 suppresses Lambda_DE by 1/(16 pi^2)
    c4_loop = sp.Integer(1) / ((16 * sp.pi**2) ** 2)
    lam_ratio = sp.simplify(sp.sqrt(c4_loop) - sp.Integer(1) / (16 * sp.pi**2))
    # Geometric UV cutoff ratio (M_Pl_red / mu_UV)^2 = x_eq^2 / (8 pi)
    e_pl_s, x_eq_s = sp.symbols("E_Pl x_eq", positive=True)
    m_pl_red_s = e_pl_s / sp.sqrt(8 * sp.pi)
    mu_uv_s = e_pl_s / x_eq_s
    uv_ratio_res = sp.simplify((m_pl_red_s / mu_uv_s) ** 2 - (x_eq_s**2) / (8 * sp.pi))

    passed = bool(portal_res == 0 and lam_ratio == 0 and uv_ratio_res == 0)
    return {
        "passed": passed,
        "portal_res_zero": bool(portal_res == 0),
        "loop_suppression_res_zero": bool(lam_ratio == 0),
        "uv_cutoff_ratio_res_zero": bool(uv_ratio_res == 0),
    }


def _verify_sympy_1c_grain_wall_kinetic_moment_and_redshift_window_bu() -> Dict[str, Any]:
    """Exact SymPy proof of:
    (i) Reactant-depletion Q_H* -> Q_H second-moment ODE:
        df/dx = gam0*(1 - f) for x >= x_c => f(x) = 1 - exp(-gam0*(x - x_c)),
        W(x) = int_{x_c}^x exp(2*(u - x_c)) * f'(u) du = (gam0/(gam0 - 2))*(1 - exp(-(gam0 - 2)*(x - x_c)))
        obeying dW/dx === exp(2*(x - x_c)) * df/dx and lim_{gam0->oo} W(x) === 1 (exact L8.1.15 recovery!);
    (ii) Redshift-window galactic untrapping inequality:
        beta_trap0 = 3 * V_flat^2 / (sigma_kick^2 * a_dec^2) < 3 <=> (1 + z_dec) < V_crit / V_flat (NG-IV.145b).
    """
    x, xc, u = sp.symbols("x x_c u", real=True)
    gam0 = sp.Symbol("gam0", positive=True)
    dx = sp.Symbol("dx", positive=True)

    f_sol = 1 - sp.exp(-gam0 * (x - xc))
    df_dx = sp.simplify(sp.diff(f_sol, x))
    ode_f_res = sp.simplify(df_dx - gam0 * (1 - f_sol))

    # Closed-form W(x) = int_0^dx exp(2*s) * gam0 * exp(-gam0*s) ds for gam0 = 2 + dp > 2 (no Piecewise)
    s, dp_pos = sp.symbols("s dp", positive=True)
    gam_gt2 = 2 + dp_pos
    W_int = sp.simplify(sp.integrate(gam_gt2 * sp.exp(-dp_pos * s), (s, 0, dx)))
    W_closed = (gam0 / (gam0 - 2)) * (1 - sp.exp(-(gam0 - 2) * dx))
    W_diff_res = sp.simplify(W_int - W_closed.subs(gam0, gam_gt2))
    dW_ode_res = sp.simplify(sp.diff(W_closed, dx) - sp.exp(2 * dx) * gam0 * sp.exp(-gam0 * dx))
    W_sharp_lim = sp.limit(W_closed, gam0, sp.oo)
    sharp_ok = sp.simplify(W_sharp_lim - 1) == 0

    # Early-decay redshift window: sigma_kick = V_crit / sqrt(3), sigma_0 = sigma_kick / (1 + z_dec)
    v_flat, v_crit, zp1 = sp.symbols("V_flat V_crit zp1", positive=True)
    sig0 = (v_crit / sp.sqrt(3)) / zp1
    beta_trap0 = sp.simplify((v_flat**2) / (sig0**2))
    beta_res = sp.simplify(beta_trap0 - 3 * (v_flat * zp1 / v_crit) ** 2)

    passed = bool(
        ode_f_res == 0
        and W_diff_res == 0
        and dW_ode_res == 0
        and sharp_ok
        and beta_res == 0
    )
    return {
        "passed": passed,
        "ode_f_res_zero": bool(ode_f_res == 0),
        "W_integral_res_zero": bool(W_diff_res == 0),
        "dW_ode_res_zero": bool(dW_ode_res == 0),
        "W_sharp_limit_one": sharp_ok,
        "beta_trap_window_res_zero": bool(beta_res == 0),
    }


def _verify_sympy_1d_4field_yukawa_seam_compliance_action_bu() -> Dict[str, Any]:
    """Exact SymPy proof of VPFT's 1st-order (zero 2nd-derivative!) 4-field Yukawa-filtered
    polycrystalline seam-compliance action L_4F(Phi, Psi, Xi, Chi):
      L_4F = -(1/2)|grad Phi|^2 + (1/2)[2*Chi - (1 + (Psi/w_c)^p)*Chi^2]*DeltaF(|grad Phi|^2)
             - Xi*Psi - L_lss^2 * grad Xi . (grad Psi - grad Phi) - 4*pi*rho_b*Phi
    Verifies: (i) L_pol(grad Phi = 0) === 0 (zero empty-space vacuum shift);
    (ii) exact completion-of-square 2*Chi - m*Chi^2 === 1/m - (1 - m*Chi)^2/m => unique global
         coercive max Chi_* === 1/(1 + (Psi/w_c)^p) === S(Psi/w_c);
    (iii) exact envelope EL equivalence on eliminating Chi;
    (iv) ALL FOUR exact EL equations:
         EL_Chi = 0 <=> Chi = S(Psi/w_c),
         EL_Xi  = 0 <=> (1 - L_lss^2 d^2) Psi = -L_lss^2 d^2 Phi,
         EL_Psi = 0 <=> (1 - L_lss^2 d^2) Xi  = +(1/2) (dS/dPsi) DeltaF === -rho_var_raw,
         EL_Phi = 0 <=> d/dx(mu_eff dPhi/dx)  = 4 pi rho_b + L_lss^2 d^2 Xi === 4 pi rho_b + (Xi + rho_var_raw);
    (v) exact 3x3 gradient bilinear matrix M_grad in (grad Phi, grad Psi, grad Xi) basis has
        det(M_grad) === +mu_eff * L_lss^4 > 0 and tr(M_grad) === -mu_eff < 0 => indefinite
        Sylvester inertia (1, 2) (1 positive, 2 negative eigenvalues, logged transparently);
    (vi) exact 3D spherical Yukawa Green's function Psi_Y(r) = -exp(-r/L_lss)/r satisfies
         (nabla_r^2 - 1/L_lss^2) Psi_Y === 0 (0 res).
    """
    x, r = sp.symbols("x r", positive=True)
    wc, Lss, m_s, chi_s, y_s, p_s = sp.symbols("w_c L_lss m chi y p", positive=True)
    dF_y = y_s - (sp.sqrt(y_s * (1 + y_s)) - sp.asinh(sp.sqrt(y_s)))

    # (i) Zero empty-space vacuum energy shift at y = 0
    zero_vac_ok = sp.simplify(dF_y.subs(y_s, 0)) == 0
    # (ii) Exact polynomial completion of square & global maximum Chi_* = 1/(1 + w^p)
    comp_sq_res = sp.simplify(
        (2 * chi_s - m_s * chi_s**2) - (1 / m_s - ((1 - m_s * chi_s) ** 2) / m_s)
    )
    w_s = sp.Symbol("w", positive=True)
    L_pol_alg = sp.Rational(1, 2) * (2 * chi_s - (1 + w_s**p_s) * chi_s**2) * dF_y
    chi_star = sp.solve(sp.Eq(sp.diff(L_pol_alg, chi_s), 0), chi_s)[0]
    S_w = 1 / (1 + w_s**p_s)
    chi_star_ok = sp.simplify(chi_star - S_w) == 0
    elim_ok = sp.simplify(L_pol_alg.subs(chi_s, chi_star) - sp.Rational(1, 2) * S_w * dF_y) == 0
    env_ok = (
        sp.simplify(
            sp.diff(L_pol_alg, w_s).subs(chi_s, chi_star)
            - sp.diff(sp.Rational(1, 2) * S_w * dF_y, w_s)
        )
        == 0
    )
    hess_chi_ratio = sp.simplify(sp.diff(L_pol_alg, chi_s, 2) / (-(1 + w_s**p_s) * dF_y))
    hess_ok = hess_chi_ratio == 1

    # (iii)-(iv) Full 1D Euler-Lagrange check for ALL FOUR fields (Chi, Xi, Psi, Phi) at p = 4
    Phi = sp.Function("Phi")(x)
    Psi = sp.Function("Psi")(x)
    Xi = sp.Function("Xi")(x)
    Chi = sp.Function("Chi")(x)
    rho_b = sp.Function("rho_b")(x)
    ph_p = sp.diff(Phi, x)
    # Use abstract positive symbol u = ph_p for clean radical-free derivative check of EL_Phi
    y_fn = ph_p**2
    dF_fn = y_fn - (sp.sqrt(y_fn * (1 + y_fn)) - sp.asinh(sp.sqrt(y_fn)))
    L_1st = (
        -sp.Rational(1, 2) * y_fn
        + sp.Rational(1, 2) * (2 * Chi - (1 + (Psi / wc) ** 4) * Chi**2) * dF_fn
        - Xi * Psi
        - (Lss**2) * sp.diff(Xi, x) * (sp.diff(Psi, x) - ph_p)
        - 4 * sp.pi * rho_b * Phi
    )

    def _el1(expr, fn):
        return sp.diff(expr, fn) - sp.diff(sp.diff(expr, sp.diff(fn, x)), x)

    el_chi = sp.simplify(_el1(L_1st, Chi))
    el_xi = sp.simplify(_el1(L_1st, Xi))
    el_psi = sp.simplify(_el1(L_1st, Psi))

    S4_psi = 1 / (1 + (Psi / wc) ** 4)
    dS4_dPsi = sp.diff(S4_psi, Psi)
    el_chi_ok = sp.simplify(el_chi.subs(Chi, S4_psi)) == 0
    el_xi_ok = sp.simplify(el_xi - (-Psi + Lss**2 * (sp.diff(Psi, x, 2) - sp.diff(Phi, x, 2)))) == 0
    el_psi_ok = (
        sp.simplify(
            el_psi.subs(Chi, S4_psi)
            - (-(Xi - Lss**2 * sp.diff(Xi, x, 2)) + sp.Rational(1, 2) * dS4_dPsi * dF_fn)
        )
        == 0
    )

    # Exact EL_Phi check: dL/d(Phi') |_{Chi=S4} === -mu_eff(|Phi'|, S4)*Phi' + Lss^2 * Xi'
    # so dL/dPhi - d/dx(dL/dPhi') === -4 pi rho_b + d/dx(mu_eff Phi') - Lss^2 Xi'' = 0!
    q_pos = sp.Symbol("q_pos", positive=True)
    dL_dphip = sp.diff(L_1st, ph_p).subs(Chi, S4_psi)
    mu_eff_q = (1 - S4_psi) + S4_psi * (q_pos / sp.sqrt(1 + q_pos**2))
    flux_phi_res = sp.simplify(
        dL_dphip.subs(ph_p, q_pos) - (-mu_eff_q * q_pos + (Lss**2) * sp.diff(Xi, x))
    )
    dL_dphi_res = sp.simplify(sp.diff(L_1st, Phi) - (-4 * sp.pi * rho_b))
    el_phi_ok = bool(flux_phi_res == 0 and dL_dphi_res == 0)

    # (v) Exact 3x3 gradient bilinear matrix Sylvester inertia (1, 2)
    mu_s = sp.Symbol("mu_eff", positive=True)
    M_grad = sp.Matrix(
        [
            [-mu_s, 0, Lss**2],
            [0, 0, -(Lss**2)],
            [Lss**2, -(Lss**2), 0],
        ]
    )
    det_m_ok = sp.simplify(M_grad.det() - mu_s * (Lss**4)) == 0
    tr_m_ok = sp.simplify(M_grad.trace() + mu_s) == 0
    eigs_unit = np.linalg.eigvalsh(np.array([[-1.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, -1.0, 0.0]]))
    n_pos_eigs = int(np.sum(eigs_unit > 0.0))
    n_neg_eigs = int(np.sum(eigs_unit < 0.0))
    inertia_1_2_ok = bool(det_m_ok and tr_m_ok and n_pos_eigs == 1 and n_neg_eigs == 2)

    # (vi) Exact 3D spherical Yukawa Green's function (1/r^2) d/dr(r^2 dPsi_Y/dr) - Psi_Y/L_lss^2 === 0
    psi_y = -sp.exp(-r / Lss) / r
    yuk_res = sp.simplify((1 / r**2) * sp.diff((r**2) * sp.diff(psi_y, r), r) - psi_y / (Lss**2))

    passed = bool(
        zero_vac_ok
        and comp_sq_res == 0
        and chi_star_ok
        and elim_ok
        and env_ok
        and hess_ok
        and el_chi_ok
        and el_xi_ok
        and el_psi_ok
        and el_phi_ok
        and inertia_1_2_ok
        and yuk_res == 0
    )
    return {
        "passed": passed,
        "zero_vac_ok": zero_vac_ok,
        "comp_sq_res_zero": bool(comp_sq_res == 0),
        "chi_star_ok": chi_star_ok,
        "elim_ok": elim_ok,
        "env_ok": env_ok,
        "hess_coercive_ok": hess_ok,
        "el_chi_ok": el_chi_ok,
        "el_xi_ok": el_xi_ok,
        "el_psi_ok": el_psi_ok,
        "el_phi_ok": el_phi_ok,
        "sylvester_inertia": (n_pos_eigs, n_neg_eigs),
        "inertia_1_2_ok": inertia_1_2_ok,
        "yukawa_green_res_zero": bool(yuk_res == 0),
    }


def _verify_sympy_1e_screening_exponent_and_nonmonotone_gpol_nogo_bu() -> Dict[str, Any]:
    """Exact SymPy proof of NG-IV.145c(i):
    (i) Linear p = 1 screening S_1 = 1/(1 + |psi|/w_c) has a finite derivative jump
        Delta(dS_1/dpsi)|_{psi=0} = -2/w_c != 0 (singular self-screening charge sheet),
        whereas parity-even p = 2 & p = 4 are globally C^inf real-analytic at psi = 0
        (S_2'(0)=0, S_2''(0)=-2/w_c^2; S_4^{(1..3)}(0)=0, S_4^{(4)}(0)=-24/w_c^4);
    (ii) Raw polarization acceleration g_pol(x) = x - x^2/sqrt(1+x^2) is non-monotone:
        peaks at x_* = sqrt((sqrt(5) - 1)/2) (dg_pol/dx(x_*) === 0) and decays to 0 as x -> oo,
        proving additive w^p |g_pol|^2 Legendre duals become multivalued above x_* while
        multiplicative seam compliance Chi_seam remains globally single-valued & uniformly elliptic.
    """
    psi_r = sp.Symbol("psi_r", real=True)
    wc, eps_p, x_s = sp.symbols("w_c eps x", positive=True)
    S1 = 1 / (1 + sp.Abs(psi_r) / wc)
    S2 = 1 / (1 + (psi_r / wc) ** 2)
    S4 = 1 / (1 + (psi_r / wc) ** 4)

    dS1_right = sp.limit((S1.subs(psi_r, eps_p) - 1) / eps_p, eps_p, 0)
    dS1_left = sp.limit((S1.subs(psi_r, -eps_p) - 1) / (-eps_p), eps_p, 0)
    p1_jump_ok = sp.simplify((dS1_right - dS1_left) + 2 / wc) == 0

    p2_ok = (
        sp.simplify(sp.diff(S2, psi_r).subs(psi_r, 0)) == 0
        and sp.simplify(sp.diff(S2, psi_r, 2).subs(psi_r, 0) + 2 / (wc**2)) == 0
    )
    p4_derivs = [sp.simplify(sp.diff(S4, psi_r, k).subs(psi_r, 0)) for k in range(1, 5)]
    p4_ok = (
        p4_derivs[0] == 0
        and p4_derivs[1] == 0
        and p4_derivs[2] == 0
        and sp.simplify(p4_derivs[3] + 24 / (wc**4)) == 0
    )

    g_pol = x_s - (x_s**2) / sp.sqrt(1 + x_s**2)
    dg_dx = sp.simplify(sp.diff(g_pol, x_s))
    x_peak = sp.sqrt((sp.sqrt(5) - 1) / 2)
    peak_res = sp.simplify(dg_dx.subs(x_s, x_peak))
    g_pol_inf = sp.limit(g_pol, x_s, sp.oo)
    # Check strictly negative slope at x = 2 > x_peak
    dg_at_2_neg = bool(float(dg_dx.subs(x_s, 2).evalf()) < 0.0)

    passed = bool(
        p1_jump_ok
        and p2_ok
        and p4_ok
        and peak_res == 0
        and g_pol_inf == 0
        and dg_at_2_neg
    )
    return {
        "passed": passed,
        "p1_jump_ok": p1_jump_ok,
        "p2_analytic_ok": p2_ok,
        "p4_analytic_ok": p4_ok,
        "g_pol_peak_x": float(x_peak.evalf()),
        "g_pol_peak_val": float(g_pol.subs(x_s, x_peak).evalf()),
        "g_pol_peak_res_zero": bool(peak_res == 0),
        "g_pol_inf_zero": bool(g_pol_inf == 0),
        "g_pol_declining_high_x": dg_at_2_neg,
    }


def _run_pillar1_sympy_portal_kinetics_and_4field_seam_bu() -> Dict[str, Any]:
    """Run all 5 exact 0-residual pure-BU SymPy proofs for Pillar 1."""
    r1a = _verify_sympy_1a_4d_tegr_torsion_decomp_and_flrw_nullity_bu()
    r1b = _verify_sympy_1b_dim6_wv_4form_portal_and_loop_nogo_bu()
    r1c = _verify_sympy_1c_grain_wall_kinetic_moment_and_redshift_window_bu()
    r1d = _verify_sympy_1d_4field_yukawa_seam_compliance_action_bu()
    r1e = _verify_sympy_1e_screening_exponent_and_nonmonotone_gpol_nogo_bu()
    passed = bool(r1a["passed"] and r1b["passed"] and r1c["passed"] and r1d["passed"] and r1e["passed"])
    return {
        "passed": passed,
        "s1a_tegr_torsion_flrw": r1a,
        "s1b_wv_portal_loop_nogo": r1b,
        "s1c_kinetic_moment_window": r1c,
        "s1d_4field_yukawa_seam": r1d,
        "s1e_exponent_gpol_nogo": r1e,
    }


# =============================================================================
# 2. PILLAR 2 (PURE-BU): 3-GRID RK4 COUPLED GRAIN-WALL Q_H* -> Q_H KINETIC
#    CONVERSION + COMOVING JEANS GROWTH ODE (NG-IV.145b)
# =============================================================================

def _integrate_coupled_kinetic_jeans_rk4_bu(
    kap: float,
    mode: str,
    n_sub: int,
    om_m: float,
    om_l: float,
    a_init: float,
    a_star: float,
    a_mid: float,
    a_cross: float,
    cs_kick: float,
    gam0: float = 40.0,
    p_bar: int = 8,
    da_tanh: float = 3.0 / 100.0,
) -> Dict[str, float]:
    """Pure-BU 4th-order RK4 integrator for the 4-state coupled grain-wall conversion +
    comoving Jeans linear growth ODE wrt x = ln(a):
        df_act / dx = gamma_eff(a) * (1 - f_act)
        dW     / dx = (a / a_cross)^2 * df_act / dx
        ddelta / dx = dp
        ddp    / dx = -(2 + dlnH/dx) * dp + (3/2 * Omega_m/(a^3 E^2) - kappa^2 c_s^2 / (a^2 E^2)) * delta
    where c_s^2(a) = cs_kick^2 * (a_cross / a)^2 * W(a).
    Splits integration exactly across knots [a_init, a_star, a_mid, a_cross, 1.0].
    """
    knots = (a_init, a_star, a_mid, a_cross, 1.0)
    y = np.array([0.0, 0.0, a_init, a_init], dtype=float)
    snaps: Dict[int, np.ndarray] = {}

    def _rhs(xv: float, st: np.ndarray) -> np.ndarray:
        av = math.exp(xv)
        fa, wv, dv, dpv = float(st[0]), float(st[1]), float(st[2]), float(st[3])
        a3 = av * av * av
        e2 = om_m / a3 + om_l
        dlnh = -1.5 * om_m / (a3 * e2)

        if mode == "cold":
            gam_h = 0.0
        elif mode == "ungated_early":
            gam_h = 2.0
        elif mode == "slow_power_a1":
            gam_h = 3.0 * (av / a_cross)
        elif mode == "arrhenius_gated":
            arg = (a_cross / av) ** p_bar
            gate = math.exp(-arg) if arg < 700.0 else 0.0
            gam_h = gam0 * gate
        elif mode == "tanh_wall_gated":
            z_t = (av - a_cross) / da_tanh
            if z_t < -25.0:
                gate = 0.0
            elif z_t > 25.0:
                gate = 1.0
            else:
                gate = 0.5 * (1.0 + math.tanh(z_t))
            gam_h = gam0 * gate
        else:
            raise ValueError(f"Unknown kinetic mode: {mode}")

        dfa = gam_h * max(1.0 - fa, 0.0)
        dw = ((av / a_cross) ** 2) * dfa
        cs2 = (cs_kick * cs_kick) * ((a_cross / av) ** 2) * max(wv, 0.0)
        jeans = (kap * kap * cs2) / (av * av * e2)
        ddp = -(2.0 + dlnh) * dpv + (1.5 * om_m / (a3 * e2) - jeans) * dv
        return np.array([dfa, dw, dpv, ddp], dtype=float)

    for seg in range(len(knots) - 1):
        x0 = math.log(knots[seg])
        x1 = math.log(knots[seg + 1])
        h = (x1 - x0) / float(n_sub)
        xv = x0
        for _ in range(n_sub):
            k1 = _rhs(xv, y)
            k2 = _rhs(xv + 0.5 * h, y + 0.5 * h * k1)
            k3 = _rhs(xv + 0.5 * h, y + 0.5 * h * k2)
            k4 = _rhs(xv + h, y + h * k3)
            y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            xv += h
        snaps[seg + 1] = y.copy()

    return {
        "f_act_today": float(snaps[4][0]),
        "W_today": float(snaps[4][1]),
        "d_star": float(snaps[1][2]),
        "d_mid": float(snaps[2][2]),
        "d_cross": float(snaps[3][2]),
        "d_today": float(snaps[4][2]),
    }


def _run_pillar2_dimless_kinetic_jeans_3grid_bu(quick: bool = False) -> Dict[str, Any]:
    """Pure-BU 3-grid RK4 convergence and dimensionless NG-IV.145b verification."""
    om_m, om_l = 3.0 / 10.0, 7.0 / 10.0
    a_init = 1.0 / 10000.0
    a_star = 1.0 / 1000.0
    a_mid = 3.0 / 10.0
    a_cross = 11.0 / 25.0
    cs_kick = 1.0 / 550.0
    da_tanh_bu = 3.0 / 100.0

    grids = (100, 200, 400) if quick else (200, 400, 800)
    kap_conv = 500.0
    conv_vals = [
        _integrate_coupled_kinetic_jeans_rk4_bu(
            kap_conv, "arrhenius_gated", n_st, om_m, om_l, a_init, a_star, a_mid, a_cross, cs_kick, 40.0, 8, da_tanh_bu
        )["d_today"]
        for n_st in grids
    ]
    e12 = abs(conv_vals[1] - conv_vals[0])
    e23 = abs(conv_vals[2] - conv_vals[1])
    p_kin_rk4 = math.log2(e12 / max(e23, 1.0e-16))

    n_top = grids[-1]
    kap_hi = 5000.0
    ref_cold = _integrate_coupled_kinetic_jeans_rk4_bu(
        kap_hi, "cold", n_top, om_m, om_l, a_init, a_star, a_mid, a_cross, cs_kick
    )
    r_early = _integrate_coupled_kinetic_jeans_rk4_bu(
        kap_hi, "ungated_early", n_top, om_m, om_l, a_init, a_star, a_mid, a_cross, cs_kick
    )
    r_slow = _integrate_coupled_kinetic_jeans_rk4_bu(
        kap_hi, "slow_power_a1", n_top, om_m, om_l, a_init, a_star, a_mid, a_cross, cs_kick
    )
    r_arr_40 = _integrate_coupled_kinetic_jeans_rk4_bu(
        kap_hi, "arrhenius_gated", n_top, om_m, om_l, a_init, a_star, a_mid, a_cross, cs_kick, 40.0, 8
    )
    r_tanh = _integrate_coupled_kinetic_jeans_rk4_bu(
        kap_hi, "tanh_wall_gated", n_top, om_m, om_l, a_init, a_star, a_mid, a_cross, cs_kick, 100.0, 8, da_tanh_bu
    )

    # Co-scaled sharpness sweep (gam0, p_bar) in {(20,4), (40,8), (80,16)} verifying monotone W_today -> 1
    # (note: at fixed gam0=40, p_bar -> oo approaches the exact finite-rate plateau gam0/(gam0-2) = 40/38 = 1.05263)
    w_sweep = []
    for g0_s, pb_s in ((20.0, 4), (40.0, 8), (80.0, 16)):
        res_g = _integrate_coupled_kinetic_jeans_rk4_bu(
            kap_conv, "arrhenius_gated", grids[1], om_m, om_l, a_init, a_star, a_mid, a_cross, cs_kick, g0_s, pb_s
        )
        w_sweep.append(res_g["W_today"])

    early_mid_shift = abs(r_early["d_mid"] - ref_cold["d_mid"]) / abs(ref_cold["d_mid"])
    slow_mid_shift = abs(r_slow["d_mid"] - ref_cold["d_mid"]) / abs(ref_cold["d_mid"])
    arr_star_shift = abs(r_arr_40["d_star"] - ref_cold["d_star"]) / abs(ref_cold["d_star"])
    arr_mid_shift = abs(r_arr_40["d_mid"] - ref_cold["d_mid"]) / abs(ref_cold["d_mid"])
    arr_today_ratio = abs(r_arr_40["d_today"]) / abs(ref_cold["d_today"])
    tanh_star_shift = abs(r_tanh["d_star"] - ref_cold["d_star"]) / abs(ref_cold["d_star"])
    tanh_mid_shift = abs(r_tanh["d_mid"] - ref_cold["d_mid"]) / abs(ref_cold["d_mid"])
    tanh_today_ratio = abs(r_tanh["d_today"]) / abs(ref_cold["d_today"])

    passed = bool(
        3.85 <= p_kin_rk4 <= 4.15
        and r_early["W_today"] < 1.0e-5
        and early_mid_shift > 0.015
        and slow_mid_shift > 0.85
        and r_slow["W_today"] < 0.30
        and r_arr_40["f_act_today"] > 0.999999
        and arr_star_shift < 1.0e-14
        and arr_mid_shift < 1.0e-9
        and 0.85 < r_arr_40["W_today"] < 1.15
        and arr_today_ratio < 0.45
        and r_tanh["f_act_today"] > 0.999999
        and tanh_star_shift < 1.0e-11
        and tanh_mid_shift < 1.0e-3
        and 0.85 < r_tanh["W_today"] < 1.15
        and tanh_today_ratio < 0.45
        and (abs(w_sweep[2] - 1.0) < abs(w_sweep[1] - 1.0) < abs(w_sweep[0] - 1.0))
    )
    return {
        "passed": passed,
        "rk_grids": list(grids),
        "p_kin_rk4": float(p_kin_rk4),
        "early_W_today": float(r_early["W_today"]),
        "early_mid_shift": float(early_mid_shift),
        "slow_W_today": float(r_slow["W_today"]),
        "slow_mid_shift": float(slow_mid_shift),
        "arr_f_act_today": float(r_arr_40["f_act_today"]),
        "arr_W_today": float(r_arr_40["W_today"]),
        "arr_star_shift": float(arr_star_shift),
        "arr_mid_shift": float(arr_mid_shift),
        "arr_today_ratio": float(arr_today_ratio),
        "tanh_f_act_today": float(r_tanh["f_act_today"]),
        "tanh_W_today": float(r_tanh["W_today"]),
        "tanh_star_shift": float(tanh_star_shift),
        "tanh_mid_shift": float(tanh_mid_shift),
        "tanh_today_ratio": float(tanh_today_ratio),
        "w_sharpness_sweep": [float(v) for v in w_sweep],
    }


# =============================================================================
# 3. PILLAR 3 (PURE-BU): 3-GRID 1D SPHERICAL 4-FIELD YUKAWA-FILTERED
#    SEAM-COMPLIANCE BVP & SUPERCLUSTER-VS.-SUBHALO TRADEOFF (NG-IV.145c)
# =============================================================================

def _dF_bu(y: np.ndarray) -> np.ndarray:
    """Pure-BU positive dielectric polarization energy DeltaF(y) = y - (sqrt(y(1+y)) - asinh(sqrt(y)))."""
    y_pos = np.maximum(y, 0.0)
    x = np.sqrt(y_pos)
    return y_pos - (x * np.sqrt(1.0 + y_pos) - np.arcsinh(x))


def _S_bu(w: np.ndarray, p_exp: int) -> np.ndarray:
    """Pure-BU seam-compliance screening factor S(w) = 1 / (1 + w^p)."""
    return 1.0 / (1.0 + np.abs(w) ** p_exp)


def _Sp_bu(w: np.ndarray, p_exp: int) -> np.ndarray:
    """Pure-BU derivative dS/dw = -p * w^(p-1) / (1 + w^p)^2 (for w >= 0)."""
    wa = np.abs(w)
    den = 1.0 + wa**p_exp
    return -float(p_exp) * (wa ** (p_exp - 1)) / (den * den)


def _invert_x_mu_eff_bu(x_rhs: np.ndarray, S_arr: np.ndarray) -> np.ndarray:
    """Exact monotone Newton inversion of x * [(1 - S) + S * x / sqrt(1 + x^2)] = x_rhs >= 0."""
    rhs = np.maximum(x_rhs, 0.0)
    # Exact analytic initial guess interpolating Newtonian (S=0) and deep-MOND (S=1)
    x_deep = np.sqrt(0.5 * (rhs * rhs + rhs * np.sqrt(rhs * rhs + 4.0)))
    x = (1.0 - S_arr) * rhs + S_arr * x_deep
    x = np.maximum(x, 1.0e-15)
    for _ in range(18):
        sq = np.sqrt(1.0 + x * x)
        mu = (1.0 - S_arr) + S_arr * (x / sq)
        f = x * mu - rhs
        df = (1.0 - S_arr) + S_arr * (x * (2.0 + x * x) / (sq * sq * sq))
        step = f / np.maximum(df, 1.0e-15)
        x = np.maximum(x - step, 1.0e-15)
        if float(np.max(np.abs(step))) < 1.0e-14:
            break
    return np.where(rhs <= 1.0e-30, 0.0, x)


def _solve_tridiag_bu(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Pure-BU O(N) Thomas tridiagonal linear solver."""
    n = len(b)
    cp = np.empty(n, dtype=float)
    dp = np.empty(n, dtype=float)
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] - a[i] * cp[i - 1]
        cp[i] = (c[i] / denom) if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom
    x = np.empty(n, dtype=float)
    x[n - 1] = dp[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def _solve_spherical_helmholtz_1minusL2lap_bu(
    rhs: np.ndarray, r: np.ndarray, L_lss: float
) -> np.ndarray:
    """Solve (1 - L_lss^2 * nabla_r^2) u = rhs on uniform vertex grid r_i = i * h (i=0..N)
    with exact O(h^2) origin symmetry (nabla_r^2 u(0) = 6*(u_1 - u_0)/h^2) and exact
    Yukawa outflow Robin BC u'(R_max) + (1/R_max + 1/L_lss) u(R_max) = 0."""
    n_pts = len(r)
    h = float(r[1] - r[0])
    L2 = L_lss * L_lss
    inv_h2 = 1.0 / (h * h)

    a = np.zeros(n_pts, dtype=float)
    b = np.zeros(n_pts, dtype=float)
    c = np.zeros(n_pts, dtype=float)

    # i = 0: u_0 - L^2 * 6*(u_1 - u_0)/h^2 = rhs_0
    b[0] = 1.0 + 6.0 * L2 * inv_h2
    c[0] = -6.0 * L2 * inv_h2

    # 1 <= i <= N - 1: conservative spherical FV
    for i in range(1, n_pts - 1):
        ri = float(r[i])
        rm = ri - 0.5 * h
        rp = ri + 0.5 * h
        cm = (rm * rm) / (ri * ri) * L2 * inv_h2
        cp = (rp * rp) / (ri * ri) * L2 * inv_h2
        a[i] = -cm
        b[i] = 1.0 + cm + cp
        c[i] = -cp

    # i = N: ghost elimination from (u_{N+1} - u_{N-1})/(2h) + alpha * u_N = 0
    # with alpha = 1/R_max + 1/L_lss => u_{N+1} = u_{N-1} - 2*h*alpha*u_N
    rn = float(r[-1])
    rm = rn - 0.5 * h
    rp = rn + 0.5 * h
    cm = (rm * rm) / (rn * rn) * L2 * inv_h2
    cp = (rp * rp) / (rn * rn) * L2 * inv_h2
    alpha = 1.0 / rn + 1.0 / L_lss
    a[-1] = -(cm + cp)
    b[-1] = 1.0 + cm + cp + 2.0 * h * alpha * cp
    c[-1] = 0.0

    return _solve_tridiag_bu(a, b, c, rhs)


def _discrete_spherical_laplacian_bu(f: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Exact matching O(h^2) conservative spherical FV Laplacian nabla_r^2 f with 1/r outflow."""
    n_pts = len(r)
    h = float(r[1] - r[0])
    inv_h2 = 1.0 / (h * h)
    out = np.empty(n_pts, dtype=float)
    out[0] = 6.0 * (f[1] - f[0]) * inv_h2
    for i in range(1, n_pts - 1):
        ri = float(r[i])
        rm = ri - 0.5 * h
        rp = ri + 0.5 * h
        out[i] = (rp * rp * (f[i + 1] - f[i]) - rm * rm * (f[i] - f[i - 1])) / (ri * ri * h * h)
    rn = float(r[-1])
    rm = rn - 0.5 * h
    rp = rn + 0.5 * h
    # For Phi ~ -M/r + C_far, derivative decays as (Phi_N - Phi_{N-1})/h -> 1/r^2 flux conservation => lap = 0 at boundary
    f_ghost = f[-2] - 2.0 * h * (f[-1] / rn)
    out[-1] = (rp * rp * (f_ghost - f[-1]) - rm * rm * (f[-1] - f[-2])) / (rn * rn * h * h)
    return out


def _solve_1d_4field_yukawa_seam_bvp_bu(
    w_c: float,
    p_exp: int,
    L_lss: float,
    n_cells: int,
    r_max: float = 16.0,
    r_c_plum: float = 1.0,
    m_tot: float = 2.0,
    phi_ext_far: float = 0.0,
    r_ext_far: float = 80.0,
    yukawa_enabled: bool = True,
) -> Dict[str, Any]:
    """Pure-BU 1D spherical nonlinear 4-field Yukawa-filtered seam-compliance BVP on Plummer source:
      rho_hat(r) = (3 M / (4 pi r_c^3)) * (1 + r^2/r_c^2)^(-5/2)
      EL_1: Chi_* = S(|Psi_scr|/w_c) = 1 / (1 + (|Psi_scr|/w_c)^p)
      EL_2: (1 - L_lss^2 nabla^2) Psi_scr = -L_lss^2 nabla^2 Phi  (+ filtered far external well)
      EL_3: (1 - L_lss^2 nabla^2) Xi = -rho_var_raw = -(1/(2 w_c)) S'(|Psi_scr|/w_c) DeltaF(Phi'^2)
      EL_4: (1/r^2) d/dr [r^2 mu_eff(|Phi'|, S) Phi'] = 4 pi rho_hat + (Xi + rho_var_raw)
    Note: Xi + rho_var_raw === L_lss^2 nabla^2 Xi identically (zero numerical differentiation of Xi!).
    """
    r = np.linspace(0.0, r_max, n_cells + 1)
    h = float(r[1] - r[0])
    r_mid = 0.5 * (r[:-1] + r[1:])

    # Exact enclosed Plummer mass M_b(r) = M * r^3 / (r^2 + r_c^2)^(3/2)
    m_b_mid = m_tot * (r_mid**3) / ((r_mid * r_mid + r_c_plum * r_c_plum) ** 1.5)
    g_N_mid = m_b_mid / (r_mid * r_mid)

    # Initial Newtonian potential Phi_N(r) = -M / sqrt(r^2 + r_c^2)
    phi = -m_tot / np.sqrt(r * r + r_c_plum * r_c_plum)
    psi_ext_eff = (
        phi_ext_far * math.exp(-r_ext_far / L_lss)
        if yukawa_enabled
        else phi_ext_far
    )

    final_diff = 1.0
    relax = 0.55
    s_nodes = np.ones_like(r)
    rho_var_raw = np.zeros_like(r)
    rho_var_filt = np.zeros_like(r)
    g_mid = g_N_mid.copy()

    for _ in range(180):
        # Step 1: Compute Psi_scr via exact Helmholtz solve (or unfiltered Psi_scr = Phi when disabled)
        if yukawa_enabled:
            lap_phi = _discrete_spherical_laplacian_bu(phi, r)
            psi_scr = _solve_spherical_helmholtz_1minusL2lap_bu(-(L_lss * L_lss) * lap_phi, r, L_lss)
            psi_eff = psi_scr + psi_ext_eff
        else:
            psi_eff = phi + psi_ext_eff

        # Step 2: Seam compliance Chi_* = S(|Psi_eff|/w_c) and raw self-screening density
        w_nodes = np.abs(psi_eff) / w_c
        s_nodes = _S_bu(w_nodes, p_exp)
        sp_nodes = _Sp_bu(w_nodes, p_exp)
        s_mid = 0.5 * (s_nodes[:-1] + s_nodes[1:])

        # Gradient magnitude at vertices via 2nd-order central difference (0 at r=0)
        dphi_v = np.zeros_like(r)
        dphi_v[1:-1] = (phi[2:] - phi[:-2]) / (2.0 * h)
        dphi_v[-1] = (3.0 * phi[-1] - 4.0 * phi[-2] + phi[-3]) / (2.0 * h)
        # From L_4F = -(1/2)Phi'^2 + (1/2)S DeltaF - Xi*Psi - L^2 grad Xi.(grad Psi - grad Phi) - 4 pi rho_b Phi:
        # Since psi_eff < 0 => |psi_eff| = -psi_eff => d/dPsi [S(|Psi|/w_c)] = -(1/w_c) S'(|Psi|/w_c) > 0,
        # EL_Psi gives (1 - L^2 nabla^2) Xi = +(1/2)(dS/dPsi) DeltaF = -rho_var_raw >= 0, and
        # EL_Phi gives (1/r^2) d/dr(r^2 mu Phi') = 4 pi rho_b + L^2 nabla^2 Xi = 4 pi rho_b + (Xi + rho_var_raw).
        rho_var_raw = (0.5 / w_c) * sp_nodes * _dF_bu(dphi_v * dphi_v)  # <= 0!

        # Step 3: Adjoint Helmholtz solve (1 - L^2 nabla^2) Xi = -rho_var_raw => filtered source = Xi + rho_var_raw
        if yukawa_enabled:
            xi = _solve_spherical_helmholtz_1minusL2lap_bu(-rho_var_raw, r, L_lss)
            rho_var_filt = xi + rho_var_raw
        else:
            rho_var_filt = rho_var_raw.copy()

        # Step 4: Integrate total enclosed variational source M_var(r) = int_0^r u^2 rho_var_filt(u) du
        integrand = (r * r) * rho_var_filt
        m_var_nodes = np.zeros_like(r)
        m_var_nodes[1:] = np.cumsum(0.5 * h * (integrand[:-1] + integrand[1:]))
        m_var_mid = 0.5 * (m_var_nodes[:-1] + m_var_nodes[1:])
        m_tot_mid = np.maximum(m_b_mid + m_var_mid, 1.0e-15)
        x_rhs_mid = m_tot_mid / (r_mid * r_mid)

        g_mid_new = _invert_x_mu_eff_bu(x_rhs_mid, s_mid)

        # Integrate Phi inward from exact asymptotic boundary Phi(R_max) = -M_tot_end / R_max
        phi_new = np.empty_like(r)
        phi_new[-1] = -float(m_tot_mid[-1]) / r_max
        for i in range(n_cells - 1, -1, -1):
            phi_new[i] = phi_new[i + 1] - h * g_mid_new[i]

        diff = float(np.max(np.abs(phi_new - phi)))
        phi = (1.0 - relax) * phi + relax * phi_new
        g_mid = g_mid_new
        final_diff = diff
        if diff < 1.0e-12:
            break

    # Evaluate readout at r_eval = 2.0 (mid-halo) and center r = 0
    g_eval = float(np.interp(2.0, r_mid, g_mid))
    gN_eval = float(np.interp(2.0, r_mid, g_N_mid))
    phi_center = float(phi[0])
    s_center = float(s_nodes[0])
    return {
        "final_diff": float(final_diff),
        "phi_center": phi_center,
        "g_eval": g_eval,
        "gN_eval": gN_eval,
        "g_over_gN_eval": float(g_eval / gN_eval),
        "s_center": s_center,
        "min_rho_var_raw": float(np.min(rho_var_raw)),
        "max_rho_var_raw": float(np.max(rho_var_raw)),
    }


def _run_pillar3_dimless_4field_yukawa_bvp_3grid_bu(quick: bool = False) -> Dict[str, Any]:
    """Pure-BU 3-grid 1D spherical 4-field Yukawa-filtered seam-compliance BVP convergence,
    L_lss -> oo exact limit matching, and dimensionless NG-IV.145c(ii)-(iii) tradeoff."""
    # Divisible by 8 so r_eval = 2.0 on r_max = 16.0 aligns identically on all 3 grids
    grids = (80, 160, 320) if quick else (160, 320, 640)
    # 3-grid convergence at group/cluster crossover w_c = 1.0, p = 4, L_lss = 12.0
    runs = [
        _solve_1d_4field_yukawa_seam_bvp_bu(w_c=1.0, p_exp=4, L_lss=12.0, n_cells=nc)
        for nc in grids
    ]
    e12_ph = abs(runs[1]["phi_center"] - runs[0]["phi_center"])
    e23_ph = abs(runs[2]["phi_center"] - runs[1]["phi_center"])
    p_4field_ph = math.log2(e12_ph / max(e23_ph, 1.0e-16))

    e12_g = abs(runs[1]["g_eval"] - runs[0]["g_eval"])
    e23_g = abs(runs[2]["g_eval"] - runs[1]["g_eval"])
    p_4field_g = math.log2(e12_g / max(e23_g, 1.0e-16))

    n_mid = grids[1]
    # Exact L_lss -> oo reduction to L8.1.13 single-field self-screening BVP
    r_largeL = _solve_1d_4field_yukawa_seam_bvp_bu(w_c=1.0, p_exp=4, L_lss=200.0, n_cells=n_mid, yukawa_enabled=True)
    r_1field = _solve_1d_4field_yukawa_seam_bvp_bu(w_c=1.0, p_exp=4, L_lss=200.0, n_cells=n_mid, yukawa_enabled=False)
    largeL_rel_diff = abs(r_largeL["g_eval"] - r_1field["g_eval"]) / abs(r_1field["g_eval"])

    # NG-IV.145c(ii): Distant supercluster well Phi_ext_far = -3*w_c at R_ext = 80 on galaxy (w_c = 15)
    r_gal_iso = _solve_1d_4field_yukawa_seam_bvp_bu(w_c=15.0, p_exp=4, L_lss=12.0, n_cells=n_mid, yukawa_enabled=True)
    r_gal_unfilt = _solve_1d_4field_yukawa_seam_bvp_bu(
        w_c=15.0, p_exp=4, L_lss=12.0, n_cells=n_mid, phi_ext_far=-45.0, r_ext_far=80.0, yukawa_enabled=False
    )
    r_gal_yuk = _solve_1d_4field_yukawa_seam_bvp_bu(
        w_c=15.0, p_exp=4, L_lss=12.0, n_cells=n_mid, phi_ext_far=-45.0, r_ext_far=80.0, yukawa_enabled=True
    )

    # NG-IV.145c(iii): Too-short L_lss = 0.2 << R_cl destroys cluster screening (w_c = 0.4)
    r_cl_goodL = _solve_1d_4field_yukawa_seam_bvp_bu(w_c=0.4, p_exp=4, L_lss=12.0, n_cells=n_mid, yukawa_enabled=True)
    r_cl_shortL = _solve_1d_4field_yukawa_seam_bvp_bu(w_c=0.4, p_exp=4, L_lss=0.2, n_cells=n_mid, yukawa_enabled=True)

    passed = bool(
        1.85 <= p_4field_ph <= 2.25
        and 1.85 <= p_4field_g <= 2.25
        and runs[-1]["final_diff"] < 1.0e-11
        and runs[-1]["max_rho_var_raw"] <= 1.0e-15
        and largeL_rel_diff < 5.0e-3
        and r_gal_iso["s_center"] > 0.99
        and r_gal_unfilt["s_center"] < 0.02
        and r_gal_yuk["s_center"] > 0.99
        and r_cl_goodL["s_center"] < 0.02
        and r_cl_shortL["s_center"] > 0.80
    )
    return {
        "passed": passed,
        "bvp_grids": list(grids),
        "p_4field_ph": float(p_4field_ph),
        "p_4field_g": float(p_4field_g),
        "fine_diff": float(runs[-1]["final_diff"]),
        "largeL_rel_diff": float(largeL_rel_diff),
        "gal_iso_s": float(r_gal_iso["s_center"]),
        "gal_unfilt_supercl_s": float(r_gal_unfilt["s_center"]),
        "gal_yuk_supercl_s": float(r_gal_yuk["s_center"]),
        "cl_goodL_s": float(r_cl_goodL["s_center"]),
        "cl_shortL_s": float(r_cl_shortL["s_center"]),
    }


def _solve_2d_cylindrical_screened_efe_bvp_bu(
    M_disk: float,
    R_d: float,
    z_0: float,
    M_bulge: float,
    a_b: float,
    R_max: float,
    Z_max: float,
    N: int,
    eval_radii: Tuple[float, ...],
    G_unit: float,
    g_star_unit: float,
    e_ext: float,
    S_env: float,
) -> Dict[str, Any]:
    """Pure-BU 2nd-order 2D axisymmetric cylindrical FV BVP solver for a disk + smooth Plummer
    bulge galaxy embedded in ambient external acceleration e_ext = g_ext / g_* and environmental
    seam-compliance screening S_env in [0, 1] (mu_eff(x, S) = (1 - S) + S * x / sqrt(1 + x^2)).
    Uses exact spherical radial asymptotic boundary potential integrated from
    g(r) * mu_eff(sqrt((g/g_*)^2 + e_ext^2), S_env) = G M_b / r^2 on outer cell faces."""
    hR, hZ = R_max / float(N), Z_max / float(N)
    Ri = (np.arange(N, dtype=float) + 0.5) * hR
    Zj = (np.arange(N, dtype=float) + 0.5) * hZ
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
    M_tot = M_disk + M_bulge
    rhs = 4.0 * math.pi * G_unit * (rho_d + rho_b)
    r_M = math.sqrt(G_unit * M_tot / g_star_unit)

    # Exact 1D spherical asymptotic potential Phi_asymp(r) via exact root of
    # x * [(1 - S_env) + S_env * sqrt(x^2 + e_ext^2)/sqrt(1 + x^2 + e_ext^2)] = (r_M / r)^2
    e_sq = e_ext * e_ext
    r_outer_max = math.hypot(R_max, Z_max)
    r_min_asymp = max(0.25 * min(R_max, Z_max), 0.1)
    r_inf_cap = max(20.0 * r_outer_max, 2.0 * r_M / max(e_ext, 1.0e-2))
    r_tab = np.geomspace(r_min_asymp, r_inf_cap, 240)
    g_tab = np.empty_like(r_tab)
    for k, rv in enumerate(r_tab):
        xN = (r_M / float(rv)) ** 2
        if S_env <= 1.0e-12:
            x_sol = xN
        else:
            def _res_x(xv: float) -> float:
                xt = math.sqrt(xv * xv + e_sq)
                mu = (1.0 - S_env) + S_env * (xt / math.sqrt(1.0 + xt * xt))
                return xv * mu - xN
            x_hi = max(xN * 2.0, math.sqrt(xN) * 2.5, 1.0)
            while _res_x(x_hi) < 0.0:
                x_hi *= 2.0
            x_sol = brentq(_res_x, 0.0, x_hi, xtol=1.0e-14)
        g_tab[k] = x_sol * g_star_unit

    # Integrate Phi_asymp inward from exact outer 1/r tail at r_inf_cap
    mu_tail = (1.0 - S_env) + S_env * (max(e_ext, 1.0e-6) / math.sqrt(1.0 + max(e_ext, 1.0e-6) ** 2))
    phi_tab = np.empty_like(r_tab)
    phi_tab[-1] = -(G_unit * M_tot / max(mu_tail, 1.0e-6)) / float(r_tab[-1])
    for k in range(len(r_tab) - 2, -1, -1):
        phi_tab[k] = phi_tab[k + 1] - 0.5 * (g_tab[k] + g_tab[k + 1]) * (r_tab[k + 1] - r_tab[k])

    r_Rmax = np.sqrt(R_max * R_max + Zj * Zj)
    r_Zmax = np.sqrt(Ri * Ri + Z_max * Z_max)
    phi_Rmax = np.interp(r_Rmax, r_tab, phi_tab)
    phi_Zmax = np.interp(r_Zmax, r_tab, phi_tab)

    rp = ((np.arange(N, dtype=float) + 1.0) * hR)[:, None]
    rm = (np.arange(N, dtype=float) * hR)[:, None]
    ri = Ri[:, None]

    def _solve_lin(muR: np.ndarray, muZ: np.ndarray) -> np.ndarray:
        cRp = (rp * muR) / (ri * hR * hR)
        cRp[-1, :] *= 2.0
        cRm = np.zeros((N, N), dtype=float)
        cRm[1:, :] = (rm[1:, :] * muR[:-1, :]) / (ri[1:, :] * hR * hR)
        cZp = muZ / (hZ * hZ)
        cZp[:, -1] *= 2.0
        cZm = np.zeros((N, N), dtype=float)
        cZm[:, 1:] = muZ[:, :-1] / (hZ * hZ)
        b = rhs.copy()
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

    phi = np.interp(np.maximum(r_sph, r_min_asymp), r_tab, phi_tab)
    gR_n = np.zeros((N, N), dtype=float)
    gZ_n = np.zeros((N, N), dtype=float)
    gR_t = np.zeros((N, N), dtype=float)
    gZ_t = np.zeros((N, N), dtype=float)
    final_diff = 1.0
    e_phys_sq = (e_ext * g_star_unit) ** 2

    for _ in range(45):
        gR_n[:-1, :] = (phi[1:, :] - phi[:-1, :]) / hR
        gR_n[-1, :] = (phi_Rmax - phi[-1, :]) / (0.5 * hR)
        dZ_c = np.zeros((N, N), dtype=float)
        dZ_c[:, 1:-1] = (phi[:, 2:] - phi[:, :-2]) / (2.0 * hZ)
        dZ_c[:, 0] = (phi[:, 1] - phi[:, 0]) / (2.0 * hZ)
        dZ_c[:, -1] = (phi_Zmax - phi[:, -2]) / (1.5 * hZ)
        gR_t[:-1, :] = 0.5 * (dZ_c[:-1, :] + dZ_c[1:, :])
        gR_t[-1, :] = dZ_c[-1, :]
        xR = np.sqrt(gR_n * gR_n + gR_t * gR_t + e_phys_sq) / g_star_unit
        muR = np.maximum((1.0 - S_env) + S_env * (xR / np.sqrt(1.0 + xR * xR)), 1.0e-4)

        gZ_n[:, :-1] = (phi[:, 1:] - phi[:, :-1]) / hZ
        gZ_n[:, -1] = (phi_Zmax - phi[:, -1]) / (0.5 * hZ)
        dR_c = np.zeros((N, N), dtype=float)
        dR_c[1:-1, :] = (phi[2:, :] - phi[:-2, :]) / (2.0 * hR)
        dR_c[0, :] = (phi[1, :] - phi[0, :]) / (2.0 * hR)
        dR_c[-1, :] = (phi_Rmax - phi[-2, :]) / (1.5 * hR)
        gZ_t[:, :-1] = 0.5 * (dR_c[:, :-1] + dR_c[:, 1:])
        gZ_t[:, -1] = dR_c[:, -1]
        xZ = np.sqrt(gZ_n * gZ_n + gZ_t * gZ_t + e_phys_sq) / g_star_unit
        muZ = np.maximum((1.0 - S_env) + S_env * (xZ / np.sqrt(1.0 + xZ * xZ)), 1.0e-4)

        phi_new = _solve_lin(muR, muZ)
        diff = float(np.max(np.abs(phi_new - phi)) / max(float(np.max(np.abs(phi_new))), 1.0))
        phi = 0.30 * phi + 0.70 * phi_new
        final_diff = diff
        if diff < 1.0e-9:
            break

    # 2nd-order midplane (z=0) extrapolation from j=0,1 faces aligned to R_faces = (k+1)*hR
    R_faces = (np.arange(N, dtype=float) + 1.0) * hR
    g_z0_faces = (9.0 * gR_n[:, 0] - gR_n[:, 1]) / 8.0
    v_faces = np.sqrt(np.maximum(R_faces * g_z0_faces, 0.0))
    v_eval = [float(np.interp(rv, R_faces, v_faces)) for rv in eval_radii]
    return {
        "v_eval": v_eval,
        "final_diff": float(final_diff),
        "r_M": float(r_M),
    }


# =============================================================================
# 4. PILLAR 4 (QUARANTINED): PHYSICAL CONFRONTATION OF C2-1, C2-2, & C2-3
# =============================================================================

def _run_pillar4_quarantined_4form_portal_kinetic_jeans_and_cluster_spiral_confrontation(
    quick: bool = False,
) -> Dict[str, Any]:
    """Quarantined Pillar 4: 100% of empirical constants routed strictly through
    `_IMP_ROUND94_PORTAL_KINETICS_SCREENING_BENCHMARKS` (zero hardcoded empirical literals,
    zero target inversion of Lambda_{DE,obs}, Omega_c h^2, SPARC, KiDS-1000, or X-COP)."""
    cb = _IMP_ROUND94_PORTAL_KINETICS_SCREENING_BENCHMARKS

    # -------------------------------------------------------------------------
    # (4A) C2-1: First-Principles Dim-6 Witten-Veneziano 4-Form Portal Audit (NG-IV.145a)
    # -------------------------------------------------------------------------
    e_pl = float(cb["E_PL_GEV"])
    m_pl_red = e_pl / math.sqrt(8.0 * math.pi)
    x_eq = float(cb["X_EQ_PURE_BU"])
    mu_uv = e_pl / x_eq
    m_ps = float(cb["M_PS_GEV"])
    f_ew = ((m_ps / mu_uv) ** 4) * mu_uv
    m_a_ew = math.pi * math.sqrt(2.0) * f_ew
    m_t1 = float(cb["L5222_M_T1_GEV"])
    m_rho1 = float(cb["L5222_M_RHO1_GEV"])

    # Consistent ChPT F_pi = 92.1 MeV lattice SU(N_c) WV topological susceptibility scaling from MCHM5 f_EW:
    # (a) Direct N_c = 3 ChPT scaling [180, 191] / 92.1 * f_EW = [3015.4, 3199.7] GeV;
    # (b) Large-N_c SU(4)_c scaling (chi_top^(1/4) / F_ps propto 1/sqrt(N_c) => * sqrt(3/4)): [2611.4, 2771.0] GeV;
    # (c) Peskin f_pi = sqrt(2) F_pi = 130.2 MeV reported strictly as explicit normalization-convention sensitivity.
    f_pi_chpt = float(cb["QCD_F_PI_CHPT_MEV"])
    f_pi_peskin = float(cb["QCD_F_PI_PESKIN_MEV"])
    chi_wv_mev = float(cb["QCD_CHI_TOP_WV_MEV"])
    chi_ym_mev = float(cb["QCD_CHI_TOP_YM_MEV"])
    nc_scale_su4 = math.sqrt(float(cb["NC_QCD_REF"]) / float(cb["NC_VPFT_COMP"]))

    wv_chpt_nc3_lo = (chi_wv_mev / f_pi_chpt) * f_ew
    wv_chpt_nc3_hi = (chi_ym_mev / f_pi_chpt) * f_ew
    wv_chpt_su4_lo = wv_chpt_nc3_lo * nc_scale_su4
    wv_chpt_su4_hi = wv_chpt_nc3_hi * nc_scale_su4
    wv_peskin_sens_lo = (chi_wv_mev / f_pi_peskin) * f_ew
    wv_peskin_sens_hi = (chi_ym_mev / f_pi_peskin) * f_ew
    lam_obs_mev = float(cb["LAMBDA_DE_OBS_MEV"])

    c4_tree_red = 1.0
    c4_tree_mu_uv = (m_pl_red / mu_uv) ** 2  # exact x_eq^2 / (8 pi)
    c4_2loop_grav = 1.0 / ((16.0 * math.pi * math.pi) ** 2)
    # Delbourgo-Salam mixed axial-gravitational anomaly: 1/(384 pi^2) per Weyl fermion x 48 Weyl (= 24 Dirac)
    c4_loop_ds = float(cb["SM_WEYL_NF_AXIAL"]) / (384.0 * math.pi * math.pi * 16.0 * math.pi * math.pi)

    def _eval_portal(c4_val: float, m_gev: float) -> Dict[str, float]:
        e4 = c4_val * (m_gev**4) / (m_pl_red**2)
        lam_th0 = ((0.5 * e4 * e4) ** 0.25) * 1.0e12
        lam_thpi = ((0.125 * e4 * e4) ** 0.25) * 1.0e12
        return {"e4_gev2": float(e4), "lam_th0_mev": float(lam_th0), "lam_thpi_mev": float(lam_thpi)}

    portal_red_t1 = _eval_portal(c4_tree_red, m_t1)
    portal_red_rho1 = _eval_portal(c4_tree_red, m_rho1)
    portal_red_wv_nc3_lo = _eval_portal(c4_tree_red, wv_chpt_nc3_lo)
    portal_red_wv_nc3_hi = _eval_portal(c4_tree_red, wv_chpt_nc3_hi)
    portal_red_wv_su4_lo = _eval_portal(c4_tree_red, wv_chpt_su4_lo)
    portal_red_wv_su4_hi = _eval_portal(c4_tree_red, wv_chpt_su4_hi)
    portal_red_wv_peskin_lo = _eval_portal(c4_tree_red, wv_peskin_sens_lo)
    portal_red_wv_peskin_hi = _eval_portal(c4_tree_red, wv_peskin_sens_hi)
    portal_uv_rho1 = _eval_portal(c4_tree_mu_uv, m_rho1)
    portal_uv_maew = _eval_portal(c4_tree_mu_uv, m_a_ew)
    portal_loop_rho1 = _eval_portal(c4_2loop_grav, m_rho1)
    portal_loop_maew = _eval_portal(c4_2loop_grav, m_a_ew)
    portal_ds_rho1 = _eval_portal(c4_loop_ds, m_rho1)
    portal_ds_maew = _eval_portal(c4_loop_ds, m_a_ew)

    red_t1_rho1_geom_th0 = math.sqrt(portal_red_t1["lam_th0_mev"] * portal_red_rho1["lam_th0_mev"])
    red_wv_nc3_geom_thpi = math.sqrt(portal_red_wv_nc3_lo["lam_thpi_mev"] * portal_red_wv_nc3_hi["lam_thpi_mev"])
    uv_rho1_maew_geom_th0 = math.sqrt(portal_uv_rho1["lam_th0_mev"] * portal_uv_maew["lam_th0_mev"])

    p4a_ok = bool(
        m_t1 < wv_chpt_su4_lo < wv_chpt_su4_hi < m_rho1
        and abs(wv_chpt_nc3_lo - m_rho1) / m_rho1 < 0.02
        and portal_loop_maew["lam_th0_mev"] < 0.12
        and portal_ds_maew["lam_th0_mev"] < 0.16
        and portal_ds_rho1["lam_th0_mev"] < 0.035
        and portal_loop_rho1["lam_th0_mev"] < 0.03
        and portal_red_t1["lam_th0_mev"] < lam_obs_mev < portal_red_rho1["lam_th0_mev"]
        and portal_red_t1["lam_thpi_mev"] < lam_obs_mev < portal_red_rho1["lam_thpi_mev"]
        and portal_red_wv_nc3_lo["lam_thpi_mev"] < lam_obs_mev < portal_red_wv_nc3_hi["lam_thpi_mev"]
        and portal_red_wv_su4_hi["lam_thpi_mev"] < lam_obs_mev < portal_red_wv_su4_lo["lam_th0_mev"]
        and portal_uv_rho1["lam_th0_mev"] < lam_obs_mev < portal_uv_maew["lam_th0_mev"]
        and portal_uv_rho1["lam_thpi_mev"] < lam_obs_mev < portal_uv_maew["lam_thpi_mev"]
    )

    # -------------------------------------------------------------------------
    # (4B) C2-2: Physical Dynamical Grain-Wall Q_H* -> Q_H Relaxation (NG-IV.145b)
    # -------------------------------------------------------------------------
    G_SI = float(cb["G_SI"])
    C_SI = float(cb["C_SI"])
    C_KMS = float(cb["C_KMS"])
    M_SUN = float(cb["M_SUN_KG"])
    KPC_M = float(cb["KPC_M"])
    MPC_M = float(cb["MPC_M"])
    G_KPC = float(cb["G_KPC"])
    H0_KMS = float(cb["H0_PLANCK_KMS_MPC"])
    H0_SI = (H0_KMS * 1.0e3) / MPC_M
    G_STAR_SI = C_SI * H0_SI / 6.0
    G_STAR_KPC = G_STAR_SI * KPC_M / 1.0e6
    RHO_CRIT_SI = 3.0 * H0_SI * H0_SI / (8.0 * math.pi * G_SI)

    om_m = float(cb["PLANCK18_OMEGA_M"])
    om_l = float(cb["PLANCK18_OMEGA_L"])
    h_p = H0_KMS / 100.0
    om_c = float(cb["OMEGA_C_H2_L819"]) / (h_p * h_p)
    r_dmb = float(cb["R_DMB_L819"])

    phi_c_4F_c2 = 2.0 * math.pi * math.sqrt(float(cb["LAMBDA_DE_EV"]) / float(cb["M_P_EV"]))
    V_crit_4F_kms = C_KMS * math.sqrt(phi_c_4F_c2)
    z_cross = float(cb["Z_CROSS_L8111"])
    z_lya = float(cb["Z_LYA_DESIDR2"])
    z_star = float(cb["Z_STAR_PLANCK18"])
    da_wall = float(cb["DA_WALL_L8111"])
    vflat_max = float(cb["VFLAT_MAX_SPARC_KMS"])

    sig_kick_kms = V_crit_4F_kms / math.sqrt(3.0)
    sig_step0_kms = sig_kick_kms / (1.0 + z_cross)
    z_dec_max_untrapped = (V_crit_4F_kms / vflat_max) - 1.0

    # Microscopic seam-encounter rate at z_cross from L7.1.6 xi_dom(t_0) = 0.60 mm:
    # report both pre-conversion linear-structure peculiar speed (v_pec = 100 km/s) and post-kick speed
    H_cross_si = H0_SI * math.sqrt(om_m * ((1.0 + z_cross) ** 3) + om_l)
    xi_dom_t0 = float(cb["XI_DOM_T0_M"])
    v_pec_pre_kms = float(cb["V_PEC_LINEAR_Z128_KMS"])
    gamma_seam_hit_over_H_pre = (v_pec_pre_kms * 1.0e3) / (H_cross_si * xi_dom_t0)
    gamma_seam_hit_over_H_lower = (sig_kick_kms * 1.0e3) / (H_cross_si * xi_dom_t0)

    a_star_p = 1.0 / (1.0 + z_star)
    a_lya_p = 1.0 / (1.0 + z_lya)
    a_cross_p = 1.0 / (1.0 + z_cross)
    cs_kick_dimless = sig_kick_kms / C_KMS
    kap_1mpc = (float(cb["K_LYA_1_INV_MPC"]) / MPC_M) * (C_SI / H0_SI)
    kap_5mpc = (float(cb["K_LYA_5_INV_MPC"]) / MPC_M) * (C_SI / H0_SI)

    # 3-grid physical RK4 convergence check at k = 1 Mpc^-1
    phys_rk_grids = (150, 300, 600) if quick else (300, 600, 1200)
    p4b_conv = [
        _integrate_coupled_kinetic_jeans_rk4_bu(
            kap_1mpc, "arrhenius_gated", n_st, om_m, om_l, 1.0e-4, a_star_p, a_lya_p, a_cross_p, cs_kick_dimless, 40.0, 8, da_wall
        )["d_today"]
        for n_st in phys_rk_grids
    ]
    p_phys_rk4 = math.log2(abs(p4b_conv[1] - p4b_conv[0]) / max(abs(p4b_conv[2] - p4b_conv[1]), 1.0e-16))

    n_phys_top = phys_rk_grids[-1]
    c1 = _integrate_coupled_kinetic_jeans_rk4_bu(kap_1mpc, "cold", n_phys_top, om_m, om_l, 1.0e-4, a_star_p, a_lya_p, a_cross_p, cs_kick_dimless)
    c5 = _integrate_coupled_kinetic_jeans_rk4_bu(kap_5mpc, "cold", n_phys_top, om_m, om_l, 1.0e-4, a_star_p, a_lya_p, a_cross_p, cs_kick_dimless)

    kin_modes: Dict[str, Dict[str, float]] = {}
    rho_dm0_msun_kpc3 = om_c * (RHO_CRIT_SI / M_SUN) * (KPC_M**3)
    h_scale_mb = (float(cb["MISTELE24_H0_KMS_MPC"]) / H0_KMS) ** 2
    sys_v_frac = 0.25 * math.log(10.0) * float(cb["MISTELE24_LOG_MB_SYS_DEX"])
    e_lss_field = float(cb["E_LSS_FIELD"])

    gal_rmin_kpc = float(cb["GAL_RMIN_KPC"])
    gal_core_soft_kpc = float(cb["GAL_CORE_SOFT_KPC"])
    sparc_bench_mb = float(cb["SPARC_BENCH_MB_MSUN"])
    sparc_bench_reval = float(cb["SPARC_BENCH_REVAL_KPC"])
    kids_reval_kpc = float(cb["KIDS_REVAL_KPC"])

    def _eval_sparc_kids_for_sig(sig0_kms: float) -> Tuple[float, float, float]:
        def _dm_frac(mb_msun: float, r_eval: float) -> float:
            vflat = (G_KPC * mb_msun * G_STAR_KPC) ** 0.25
            rM_k = math.sqrt(G_KPC * mb_msun / G_STAR_KPC)
            R_efe_k = rM_k / e_lss_field
            rs_k = np.linspace(gal_rmin_kpc, r_eval, 600)
            phi_rel = np.where(
                rs_k < R_efe_k,
                -(vflat * vflat) * (1.0 + np.log(R_efe_k / np.maximum(rs_k, gal_core_soft_kpc))),
                -(vflat * vflat) * (R_efe_k / rs_k),
            )
            expon = np.minimum(-phi_rel / max(sig0_kms * sig0_kms, 1.0e-6), 40.0)
            delta_rho = rho_dm0_msun_kpc3 * (np.exp(expon) - 1.0)
            dM_raw = 4.0 * math.pi * float(np.trapezoid(delta_rho * rs_k * rs_k, rs_k))
            return min(dM_raw / mb_msun, r_dmb)

        sparc_20 = _dm_frac(sparc_bench_mb, sparc_bench_reval)
        chi2_s, chi2_t = 0.0, 0.0
        rows = cb["MISTELE24_LTG_1000"]
        for log_mb73, v_obs, err_stat in rows:
            mb = (10.0**log_mb73) * h_scale_mb
            f_dm = _dm_frac(mb, kids_reval_kpc)
            v_pred = (G_KPC * mb * (1.0 + f_dm) * G_STAR_KPC) ** 0.25
            chi2_s += ((v_pred - v_obs) / err_stat) ** 2
            err_tot = math.hypot(err_stat, sys_v_frac * v_pred)
            chi2_t += ((v_pred - v_obs) / err_tot) ** 2
        return float(sparc_20), float(chi2_s / len(rows)), float(chi2_t / len(rows))

    for label, md, g0_v in (
        ("ungated_early", "ungated_early", 2.0),
        ("slow_power_a1", "slow_power_a1", 3.0),
        ("arrhenius_gated", "arrhenius_gated", 40.0),
        ("tanh_wall_gated", "tanh_wall_gated", 100.0),
    ):
        r1 = _integrate_coupled_kinetic_jeans_rk4_bu(kap_1mpc, md, n_phys_top, om_m, om_l, 1.0e-4, a_star_p, a_lya_p, a_cross_p, cs_kick_dimless, g0_v, 8, da_wall)
        r5 = _integrate_coupled_kinetic_jeans_rk4_bu(kap_5mpc, md, n_phys_top, om_m, om_l, 1.0e-4, a_star_p, a_lya_p, a_cross_p, cs_kick_dimless, g0_v, 8, da_wall)
        sig0 = sig_step0_kms * math.sqrt(max(r1["W_today"], 0.0))
        beta_max0 = (vflat_max / max(sig0, 1.0e-6)) ** 2
        sparc20, kids_s, kids_t = _eval_sparc_kids_for_sig(sig0)
        kin_modes[label] = {
            "f_act_today": r1["f_act_today"],
            "W_today": r1["W_today"],
            "sig0_kms": float(sig0),
            "beta_trap0_300kms": float(beta_max0),
            "cmb_shift_k1": abs(r1["d_star"] - c1["d_star"]) / abs(c1["d_star"]),
            "lya_shift_k1": abs(r1["d_mid"] - c1["d_mid"]) / abs(c1["d_mid"]),
            "lya_shift_k5": abs(r5["d_mid"] - c5["d_mid"]) / abs(c5["d_mid"]),
            "today_ratio_k5": abs(r5["d_today"]) / abs(c5["d_today"]),
            "sparc_20kpc_dm_frac": sparc20,
            "kids_ltg_chi2_stat_4": kids_s,
            "kids_ltg_chi2_tot_4": kids_t,
        }

    p4b_ok = bool(
        3.85 <= p_phys_rk4 <= 4.15
        and z_cross < z_dec_max_untrapped < z_lya
        and gamma_seam_hit_over_H_lower > 1.0e23
        and kin_modes["ungated_early"]["beta_trap0_300kms"] > 1.0e4
        and kin_modes["ungated_early"]["kids_ltg_chi2_stat_4"] > 50.0
        and kin_modes["ungated_early"]["lya_shift_k5"] > 0.25
        and kin_modes["slow_power_a1"]["lya_shift_k5"] > 0.90
        and kin_modes["slow_power_a1"]["beta_trap0_300kms"] > 5.0
        and kin_modes["arrhenius_gated"]["f_act_today"] > 0.999999
        and kin_modes["arrhenius_gated"]["beta_trap0_300kms"] < 2.0
        and kin_modes["arrhenius_gated"]["cmb_shift_k1"] < 1.0e-12
        and kin_modes["arrhenius_gated"]["lya_shift_k5"] < 1.0e-9
        and kin_modes["arrhenius_gated"]["sparc_20kpc_dm_frac"] < 3.0e-4
        and kin_modes["arrhenius_gated"]["kids_ltg_chi2_stat_4"] < 0.35
        and kin_modes["tanh_wall_gated"]["f_act_today"] > 0.999999
        and kin_modes["tanh_wall_gated"]["beta_trap0_300kms"] < 2.0
        and kin_modes["tanh_wall_gated"]["cmb_shift_k1"] < 1.0e-12
        and kin_modes["tanh_wall_gated"]["lya_shift_k5"] < 5.0e-3
        and kin_modes["tanh_wall_gated"]["kids_ltg_chi2_stat_4"] < 0.35
    )

    # -------------------------------------------------------------------------
    # (4C) C2-3: Physical Yukawa-Filtered Supercluster Immunity & 2D Axisymmetric
    #      Cluster-Infalling Spiral Galaxy Quenching (NG-IV.145c)
    # -------------------------------------------------------------------------
    L_lss_mpc = float(cb["L_LSS_FILTER_MPC"])
    L_short_mpc = float(cb["L_LSS_TOO_SHORT_MPC"])

    # Supercluster Great Attractor & Shapley Yukawa filtering
    ga_raw = float(cb["GREAT_ATTRACTOR_PHI_C2"])
    ga_dist = float(cb["GREAT_ATTRACTOR_DIST_MPC"])
    ga_filt = ga_raw * math.exp(-ga_dist / L_lss_mpc)
    ga_s4_unfilt = 1.0 / (1.0 + (ga_raw / phi_c_4F_c2) ** 4)
    ga_s4_filt = 1.0 / (1.0 + (ga_filt / phi_c_4F_c2) ** 4)

    sh_raw = float(cb["SHAPLEY_PHI_C2"])
    sh_dist = float(cb["SHAPLEY_DIST_MPC"])
    sh_filt = sh_raw * math.exp(-sh_dist / L_lss_mpc)
    sh_s4_filt = 1.0 / (1.0 + (sh_filt / phi_c_4F_c2) ** 4)

    def _nfw_cluster_env(m200_msun: float, r200_mpc: float, c200: float, u_r200: float, L_f_mpc: float) -> Dict[str, float]:
        fc = math.log(1.0 + c200) - c200 / (1.0 + c200)
        m_kg = m200_msun * M_SUN
        r200_m = r200_mpc * MPC_M
        r_mpc = u_r200 * r200_mpc
        r_m = r_mpc * MPC_M
        cu = c200 * u_r200
        phi_raw_c2 = (G_SI * m_kg / (r200_m * C_SI * C_SI)) * (math.log(1.0 + cu) / (u_r200 * fc))
        phi_yuk_c2 = phi_raw_c2 * math.exp(-r_mpc / L_f_mpc)
        m_enc_frac = (math.log(1.0 + cu) - cu / (1.0 + cu)) / fc
        g_ext_ratio = (G_SI * m_kg * m_enc_frac / (r_m * r_m)) / G_STAR_SI
        w_yuk = phi_yuk_c2 / phi_c_4F_c2
        s4_yuk = 1.0 / (1.0 + w_yuk**4)
        s2_yuk = 1.0 / (1.0 + w_yuk**2)
        v200_kms = math.sqrt(G_SI * m_kg / r200_m) / 1.0e3
        sig1d_cl_kms = v200_kms / math.sqrt(2.0)
        return {
            "r_mpc": float(r_mpc),
            "phi_raw_c2": float(phi_raw_c2),
            "phi_yuk_c2": float(phi_yuk_c2),
            "w_yuk": float(w_yuk),
            "e_ext": float(g_ext_ratio),
            "S4_yuk": float(s4_yuk),
            "S2_yuk": float(s2_yuk),
            "sig1d_cl_kms": float(sig1d_cl_kms),
        }

    # Check A1795 R500 & R200 retention under L_lss = 10 Mpc vs. NG-IV.145c(iii) L_short = 0.3 Mpc
    # using BOTH point-mass Yukawa proxy AND exact extended 1D spherical Helmholtz PDE on NFW density!
    u_a1795_500 = float(cb["A1795_R500_MPC"]) / float(cb["A1795_R200_MPC"])
    a1795_r500_goodL = _nfw_cluster_env(float(cb["A1795_M200_MSUN"]), float(cb["A1795_R200_MPC"]), float(cb["A1795_C200"]), u_a1795_500, L_lss_mpc)
    a1795_r200_goodL = _nfw_cluster_env(float(cb["A1795_M200_MSUN"]), float(cb["A1795_R200_MPC"]), float(cb["A1795_C200"]), 1.0, L_lss_mpc)
    a1795_r200_shortL = _nfw_cluster_env(float(cb["A1795_M200_MSUN"]), float(cb["A1795_R200_MPC"]), float(cb["A1795_C200"]), 1.0, L_short_mpc)

    def _exact_nfw_helmholtz_psi_c2(m200_msun: float, r200_mpc: float, c200: float, L_f_mpc: float) -> Tuple[float, float]:
        """Exact 1D spherical Helmholtz solve (1 - L^2 nabla^2) Psi_scr = -L^2 * 4 pi G rho_NFW / c^2."""
        r_grid = np.linspace(0.0, 6.0 * r200_mpc, 601)
        fc = math.log(1.0 + c200) - c200 / (1.0 + c200)
        phi200 = G_SI * (m200_msun * M_SUN) / (r200_mpc * MPC_M * C_SI * C_SI)
        u_g = np.maximum(r_grid / r200_mpc, 0.01)
        # 4 pi G rho_NFW / c^2 in Mpc^-2 = (phi200 / (r200^2 * fc)) * c^2 / (u * (1 + c*u)^2)
        lap_phi_mpc2 = (phi200 / (r200_mpc * r200_mpc * fc)) * (c200 * c200) / (u_g * ((1.0 + c200 * u_g) ** 2))
        psi_arr = _solve_spherical_helmholtz_1minusL2lap_bu(-(L_f_mpc * L_f_mpc) * lap_phi_mpc2, r_grid, L_f_mpc)
        psi_r500 = abs(float(np.interp(float(cb["A1795_R500_MPC"]), r_grid, psi_arr)))
        psi_r200 = abs(float(np.interp(r200_mpc, r_grid, psi_arr)))
        return psi_r500, psi_r200

    a1795_helm_psi500_goodL, a1795_helm_psi200_goodL = _exact_nfw_helmholtz_psi_c2(
        float(cb["A1795_M200_MSUN"]), float(cb["A1795_R200_MPC"]), float(cb["A1795_C200"]), L_lss_mpc
    )
    _, a1795_helm_psi200_shortL = _exact_nfw_helmholtz_psi_c2(
        float(cb["A1795_M200_MSUN"]), float(cb["A1795_R200_MPC"]), float(cb["A1795_C200"]), L_short_mpc
    )
    a1795_helm_s4_500_goodL = 1.0 / (1.0 + (a1795_helm_psi500_goodL / phi_c_4F_c2) ** 4)
    a1795_helm_s4_200_goodL = 1.0 / (1.0 + (a1795_helm_psi200_goodL / phi_c_4F_c2) ** 4)
    a1795_helm_s4_200_shortL = 1.0 / (1.0 + (a1795_helm_psi200_shortL / phi_c_4F_c2) ** 4)

    # 2D axisymmetric SPARC infall quenching curves (NGC 3198 & DDO 154 inside Virgo & A1795)
    n_2d = 24 if quick else 40
    infall_results: Dict[str, Dict[str, Any]] = {}
    clusters_cfg = (
        ("Virgo", float(cb["VIRGO_M200_MSUN"]), float(cb["VIRGO_R200_MPC"]), float(cb["VIRGO_C200"])),
        ("A1795", float(cb["A1795_M200_MSUN"]), float(cb["A1795_R200_MPC"]), float(cb["A1795_C200"])),
    )

    # Precompute isolated field & pure Newtonian 2D outer velocities for each SPARC galaxy
    gal_baselines: Dict[str, Dict[str, float]] = {}
    for gal in cb["SPARC_INFALL_GALAXIES"]:
        gnm, md, rd, z0, mb, ab, rmax, zmax, radii, vobs = gal
        res_newt = _solve_2d_cylindrical_screened_efe_bvp_bu(
            md, rd, z0, mb, ab, rmax, zmax, n_2d, radii, G_KPC, G_STAR_KPC, e_lss_field, 0.0
        )
        res_field = _solve_2d_cylindrical_screened_efe_bvp_bu(
            md, rd, z0, mb, ab, rmax, zmax, n_2d, radii, G_KPC, G_STAR_KPC, e_lss_field, 1.0
        )
        gal_baselines[gnm] = {
            "v_out_newt": float(res_newt["v_eval"][-1]),
            "v_out_field": float(res_field["v_eval"][-1]),
            "v_out_obs": float(vobs[-1]),
        }

    for cnm, cm200, cr200, cc200 in clusters_cfg:
        infall_results[cnm] = {}
        for gal in cb["SPARC_INFALL_GALAXIES"]:
            gnm, md, rd, z0, mb, ab, rmax, zmax, radii, _vobs = gal
            v_newt = gal_baselines[gnm]["v_out_newt"]
            v_field = gal_baselines[gnm]["v_out_field"]
            rows_u: List[Dict[str, float]] = []
            for u_val in cb["CLUSTER_RADII_R200"]:
                env = _nfw_cluster_env(cm200, cr200, cc200, float(u_val), L_lss_mpc)
                r_efe = _solve_2d_cylindrical_screened_efe_bvp_bu(
                    md, rd, z0, mb, ab, rmax, zmax, n_2d, radii, G_KPC, G_STAR_KPC, env["e_ext"], 1.0
                )
                r_vpft = _solve_2d_cylindrical_screened_efe_bvp_bu(
                    md, rd, z0, mb, ab, rmax, zmax, n_2d, radii, G_KPC, G_STAR_KPC, env["e_ext"], env["S4_yuk"]
                )
                v_efe = float(r_efe["v_eval"][-1])
                v_vpft = float(r_vpft["v_eval"][-1])
                beta_sub = (v_field / env["sig1d_cl_kms"]) ** 2
                rows_u.append(
                    {
                        "u_r200": float(u_val),
                        "phi_yuk_c2": env["phi_yuk_c2"],
                        "e_ext": env["e_ext"],
                        "S4_yuk": env["S4_yuk"],
                        "v_efe_kms": v_efe,
                        "v_vpft_kms": v_vpft,
                        "v_efe_over_newt": float(v_efe / v_newt),
                        "v_vpft_over_newt": float(v_vpft / v_newt),
                        "v_vpft_over_field": float(v_vpft / v_field),
                        "beta_trap_subhalo": float(beta_sub),
                    }
                )
            infall_results[cnm][gnm] = rows_u

    # 3-grid 2D axisymmetric convergence on NGC 3198 at Virgo R = R_200
    ngc3198 = cb["SPARC_INFALL_GALAXIES"][0]
    _, md3, rd3, z03, mb3, ab3, rm3, zm3, rad3, _ = ngc3198
    env_virgo_1 = _nfw_cluster_env(
        float(cb["VIRGO_M200_MSUN"]), float(cb["VIRGO_R200_MPC"]), float(cb["VIRGO_C200"]), 1.0, L_lss_mpc
    )
    sparc_2d_grids = (16, 24, 36) if quick else (20, 40, 80)
    v2d_conv = [
        _solve_2d_cylindrical_screened_efe_bvp_bu(
            md3, rd3, z03, mb3, ab3, rm3, zm3, ng, rad3, G_KPC, G_STAR_KPC, env_virgo_1["e_ext"], env_virgo_1["S4_yuk"]
        )["v_eval"][-1]
        for ng in sparc_2d_grids
    ]
    ratio_g = float(sparc_2d_grids[1]) / float(sparc_2d_grids[0])
    p_2d_cl_sparc = math.log(
        abs(v2d_conv[1] - v2d_conv[0]) / max(abs(v2d_conv[2] - v2d_conv[1]), 1.0e-12)
    ) / math.log(ratio_g)

    virgo_ngc_rows = infall_results["Virgo"]["NGC3198_Int"]
    a1795_ngc_rows = infall_results["A1795"]["NGC3198_Int"]
    a1795_ddo_rows = infall_results["A1795"]["DDO154_LSB"]

    # Honest Coma UDG tension ratio (DF44 sigma_obs / sigma_Newt)
    coma_df44_boost_obs = float(cb["COMA_DF44_SIGMA_OBS_KMS"]) / float(cb["COMA_DF44_SIGMA_NEWT_KMS"])

    p4c_ok = bool(
        ga_s4_unfilt < 0.05
        and ga_s4_filt > 0.999999
        and sh_s4_filt > 0.999999
        and a1795_r500_goodL["S4_yuk"] < 0.01
        and a1795_r200_goodL["S4_yuk"] < 0.02
        and a1795_r200_shortL["S4_yuk"] > 0.99
        and a1795_helm_s4_500_goodL < 0.02
        and a1795_helm_s4_200_goodL < 0.05
        and a1795_helm_s4_200_shortL > 0.999
        and 1.75 <= p_2d_cl_sparc <= 2.35
        and a1795_ngc_rows[0]["v_vpft_over_newt"] < 1.02
        and a1795_ddo_rows[0]["v_vpft_over_newt"] < 1.02
        and virgo_ngc_rows[-1]["v_vpft_over_field"] > 0.95
        and virgo_ngc_rows[-2]["v_vpft_over_field"] > 0.85
        and max(r["beta_trap_subhalo"] for r in a1795_ngc_rows) < 0.10
    )

    passed = bool(p4a_ok and p4b_ok and p4c_ok)
    return {
        "passed": passed,
        "p4a_wv_portal": {
            "passed": p4a_ok,
            "mu_uv_gev": float(mu_uv),
            "f_ew_gev": float(f_ew),
            "m_a_ew_gev": float(m_a_ew),
            "wv_chpt_nc3_bracket_gev": (float(wv_chpt_nc3_lo), float(wv_chpt_nc3_hi)),
            "wv_chpt_su4_bracket_gev": (float(wv_chpt_su4_lo), float(wv_chpt_su4_hi)),
            "wv_peskin_sens_bracket_gev": (float(wv_peskin_sens_lo), float(wv_peskin_sens_hi)),
            "c4_tree_mu_uv": float(c4_tree_mu_uv),
            "c4_2loop_grav": float(c4_2loop_grav),
            "c4_loop_ds": float(c4_loop_ds),
            "red_M_T1": portal_red_t1,
            "red_M_rho1": portal_red_rho1,
            "red_t1_rho1_geom_th0_mev": float(red_t1_rho1_geom_th0),
            "red_wv_nc3_lo": portal_red_wv_nc3_lo,
            "red_wv_nc3_hi": portal_red_wv_nc3_hi,
            "red_wv_nc3_geom_thpi_mev": float(red_wv_nc3_geom_thpi),
            "red_wv_su4_lo": portal_red_wv_su4_lo,
            "red_wv_su4_hi": portal_red_wv_su4_hi,
            "red_wv_peskin_lo": portal_red_wv_peskin_lo,
            "red_wv_peskin_hi": portal_red_wv_peskin_hi,
            "uv_M_rho1": portal_uv_rho1,
            "uv_M_A_ew": portal_uv_maew,
            "uv_rho1_maew_geom_th0_mev": float(uv_rho1_maew_geom_th0),
            "loop_M_rho1": portal_loop_rho1,
            "loop_M_A_ew": portal_loop_maew,
            "loop_ds_M_rho1": portal_ds_rho1,
            "loop_ds_M_A_ew": portal_ds_maew,
        },
        "p4b_grain_wall_kinetics": {
            "passed": p4b_ok,
            "phi_c_4F_c2": float(phi_c_4F_c2),
            "V_crit_4F_kms": float(V_crit_4F_kms),
            "sig_kick_kms": float(sig_kick_kms),
            "sig_step0_kms": float(sig_step0_kms),
            "z_dec_max_untrapped": float(z_dec_max_untrapped),
            "gamma_seam_hit_over_H_pre": float(gamma_seam_hit_over_H_pre),
            "gamma_seam_hit_over_H_lower": float(gamma_seam_hit_over_H_lower),
            "phys_rk_grids": list(phys_rk_grids),
            "p_phys_rk4": float(p_phys_rk4),
            "kin_modes": kin_modes,
        },
        "p4c_yukawa_supercluster_and_cluster_spirals": {
            "passed": p4c_ok,
            "ga_filt_phi_c2": float(ga_filt),
            "ga_s4_unfilt": float(ga_s4_unfilt),
            "ga_s4_filt": float(ga_s4_filt),
            "sh_filt_phi_c2": float(sh_filt),
            "sh_s4_filt": float(sh_s4_filt),
            "a1795_r500_goodL": a1795_r500_goodL,
            "a1795_r200_goodL": a1795_r200_goodL,
            "a1795_r200_shortL": a1795_r200_shortL,
            "a1795_helm_s4_500_goodL": float(a1795_helm_s4_500_goodL),
            "a1795_helm_s4_200_goodL": float(a1795_helm_s4_200_goodL),
            "a1795_helm_s4_200_shortL": float(a1795_helm_s4_200_shortL),
            "sparc_2d_grids": list(sparc_2d_grids),
            "v2d_conv_kms": [float(v) for v in v2d_conv],
            "p_2d_cl_sparc": float(p_2d_cl_sparc),
            "gal_baselines": gal_baselines,
            "infall_results": infall_results,
            "coma_df44_boost_obs": float(coma_df44_boost_obs),
        },
    }


# =============================================================================
# 5. PUBLIC RUNNERS (FAST SMOKE & FULL 3-GRID VERIFICATION)
# =============================================================================

def run_round94_fast_smoke() -> Dict[str, Any]:
    """Fast Tier-2 smoke (< 2s): Guard 0 AST quarantine, Core Lean 4 §76 presence,
    pure-BU seam-compliance completion-of-square & p=1 jump witness, and fast pure-BU
    kinetic-Jeans check."""
    qa = audit_round94_dual_track_quarantine()
    lean_info = _audit_lean4_section76_presence()

    # Fast pure-BU algebraic witness checks (< 0.1s)
    m_vals = np.array([1.0, 2.0, 5.0, 17.0])
    chi_vals = np.array([0.2, 0.5, 0.2, 0.1])
    sq_err = float(np.max(np.abs(m_vals * (2.0 * chi_vals - m_vals * chi_vals * chi_vals) + (1.0 - m_vals * chi_vals) ** 2 - 1.0)))
    # Fast pure-BU kinetic-Jeans check
    r_cold = _integrate_coupled_kinetic_jeans_rk4_bu(5000.0, "cold", 60, 0.3, 0.7, 1e-4, 1e-3, 0.3, 0.44, 1.0 / 550.0)
    r_arr = _integrate_coupled_kinetic_jeans_rk4_bu(5000.0, "arrhenius_gated", 60, 0.3, 0.7, 1e-4, 1e-3, 0.3, 0.44, 1.0 / 550.0, 40.0, 8)
    arr_mid_shift = abs(r_arr["d_mid"] - r_cold["d_mid"]) / abs(r_cold["d_mid"])
    arr_today_ratio = abs(r_arr["d_today"]) / abs(r_cold["d_today"])
    # Fast pure-BU 4-field Yukawa BVP smoke (N=60)
    bvp_smoke = _solve_1d_4field_yukawa_seam_bvp_bu(w_c=1.0, p_exp=4, L_lss=12.0, n_cells=60)

    smoke_math_ok = bool(
        sq_err < 1.0e-14
        and r_arr["f_act_today"] > 0.999999
        and arr_mid_shift < 1.0e-9
        and arr_today_ratio < 0.45
        and bvp_smoke["final_diff"] < 1.0e-11
        and bvp_smoke["max_rho_var_raw"] <= 1.0e-15
    )
    all_passed = bool(qa["quarantine_passed"] and lean_info["present"] and smoke_math_ok)
    return {
        "all_passed": all_passed,
        "quarantine_audit": qa,
        "lean_sec76": lean_info,
        "sq_err": sq_err,
        "arr_mid_shift": float(arr_mid_shift),
        "arr_today_ratio": float(arr_today_ratio),
        "bvp_smoke": bvp_smoke,
        "smoke_math_ok": smoke_math_ok,
    }


def run_round94_full_verification(quick: bool = False) -> Dict[str, Any]:
    """Full Round 94 (`L8.1.17`) verification across Guard 0, Core Lean 4 §76,
    Pure-BU Pillars 1-3, and Quarantined Pillar 4."""
    qa = audit_round94_dual_track_quarantine()
    lean_info = _audit_lean4_section76_presence()
    p1 = _run_pillar1_sympy_portal_kinetics_and_4field_seam_bu()
    p2 = _run_pillar2_dimless_kinetic_jeans_3grid_bu(quick=quick)
    p3 = _run_pillar3_dimless_4field_yukawa_bvp_3grid_bu(quick=quick)
    p4 = _run_pillar4_quarantined_4form_portal_kinetic_jeans_and_cluster_spiral_confrontation(quick=quick)

    all_passed = bool(
        qa["quarantine_passed"]
        and lean_info["present"]
        and p1["passed"]
        and p2["passed"]
        and p3["passed"]
        and p4["passed"]
    )
    return {
        "all_passed": all_passed,
        "quarantine_audit": qa,
        "lean_sec76": lean_info,
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
        "pillar4": p4,
    }


if __name__ == "__main__":
    import json

    res = run_round94_full_verification(quick=False)
    print(json.dumps(res, indent=2))
    assert res["all_passed"], "Round 94 (L8.1.17) verification failed!"
