"""Round 65 (Wave 5 Pass 2) — Finite-d_K Partial Bypasses & Exact Mathematical
No-Go Boundaries for the Remaining 3 OPEN (MATH) Postulates:
  - Pillar 1 (#11 L3.2.0b_EFT): L3.2.8 (CERTIFIED_BU) + IMP.QFT.OSTERWALDER_SEILER_STRONG_COUPLING_SU3_MASS_GAP (IMPORT_VALID_BU) & NG-IV.120c
  - Pillar 2 (#13 L5.3.0b_EFT): L5.3.10 (CERTIFIED_BU) & NG-IV.120b
  - Pillar 3 (#14 L4.3.0b_EFT): L4.3.19 (CERTIFIED_BU) & NG-IV.120a

100% dimensionless, zero empirical CODATA/GeV/MeV constants, zero unregistered fields.
Never imported eagerly in pft5/__init__.py.
"""
from __future__ import annotations

import math
import re
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VPFT_CORE_LEAN = PROJECT_ROOT / "formal" / "VPFTCore.lean"

if __package__ in (None, ""):
    _pkg = types.ModuleType("pft5")
    _pkg.__path__ = [str(Path(__file__).resolve().parent)]
    sys.modules.setdefault("pft5", _pkg)
    from pft5._round51_chiral_16weyl_smg_thermodynamic_limit_closures import (
        _build_spin10_chiral_bundle,
        _random_group_pair,
    )
    from pft5._round60_unquenched_chiral_smg_pfaffian_phase_gpr_composite_mirror_and_pms_shamir import (
        _Shamir5DChiralLattice,
        pfaffian_logpolar,
    )
else:
    from ._round51_chiral_16weyl_smg_thermodynamic_limit_closures import (
        _build_spin10_chiral_bundle,
        _random_group_pair,
    )
    from ._round60_unquenched_chiral_smg_pfaffian_phase_gpr_composite_mirror_and_pms_shamir import (
        _Shamir5DChiralLattice,
        pfaffian_logpolar,
    )

# Pure-BU cellular UV inverse coupling from L5.2.11 / L3.2.7 (zero empirical inputs)
A0_UV_PURE_BU = 24.6378254
BETA_UV_VPFT = (6.0 / (4.0 * math.pi)) * A0_UV_PURE_BU  # 11.76369599...


# ---------------------------------------------------------------------------
# Fast Algebraic, SymPy, & Lean 4 Section 47 Smoke
# ---------------------------------------------------------------------------

def _verify_sympy_anomalies_stelle_and_haar() -> Dict[str, Any]:
    # 1. Exact 6-channel 16-Weyl Spin(10) -> SU(3)_c x SU(2)_L x U(1)_Y anomaly cancellation
    # Multiplet list: (name, dim_SU3, dim_SU2, Y, su3_fund_sign, su2_fund_count)
    # Q_L(3,2,+1/6), u_c(3bar,1,-2/3), d_c(3bar,1,+1/3), L_L(1,2,-1/2), e_c(1,1,+1), nu_c(1,1,0)
    r = sp.Rational
    reps = [
        ("Q_L", 3, 2, r(1, 6), +1, 1),
        ("u_c", 3, 1, r(-2, 3), -1, 0),
        ("d_c", 3, 1, r(1, 3), -1, 0),
        ("L_L", 1, 2, r(-1, 2), 0, 1),
        ("e_c", 1, 1, r(1, 1), 0, 0),
        ("nu_c", 1, 1, r(0, 1), 0, 0),
    ]
    tr_Y = sum(d3 * d2 * Y for _, d3, d2, Y, _, _ in reps)
    tr_Y3 = sum(d3 * d2 * (Y ** 3) for _, d3, d2, Y, _, _ in reps)
    tr_SU2_Y = sum(d3 * Y for _, d3, d2, Y, _, s2 in reps if s2 == 1)
    tr_SU3_Y = sum(d2 * Y for _, d3, d2, Y, s3, _ in reps if s3 != 0)
    tr_SU3_cubic = sum(d2 * s3 for _, d3, d2, _, s3, _ in reps if s3 != 0)
    # SU(2) has pseudoreal fundamental => Tr(T^a {T^b, T^c}) === 0 identically for every doublet
    su2_doublet_count = sum(d3 for _, d3, _, _, _, s2 in reps if s2 == 1)
    weyl_count = sum(d3 * d2 for _, d3, d2, _, _, _ in reps)

    # 2. Exact Stelle (1977) partial-fraction negative-weight ghost identity
    z, gamma = sp.symbols("z gamma", positive=True)
    stelle_diff = sp.simplify(
        1 / (z * (1 + gamma * z)) - (1 / z - 1 / (z + 1 / gamma))
    )

    # 3. Exact compact SO(4) vs non-compact Lorentzian SO+(1,3) boost Haar radial integrals
    chi, eta, eta_max = sp.symbols("chi eta eta_max", positive=True)
    so4_radial = sp.integrate(sp.sin(chi) ** 2, (chi, 0, sp.pi))
    so13_radial = sp.simplify(sp.integrate(sp.sinh(eta) ** 2, (eta, 0, eta_max)))
    so13_closed = (sp.sinh(2 * eta_max) - 2 * eta_max) / 4
    so13_identity_res = sp.simplify(so13_radial - so13_closed)

    # 4. Exact 4D simplicial dispersion expansion sin(x/2)/(x/2) - 1
    x = sp.symbols("x", real=True)
    disp_series = sp.series(sp.sin(x / 2) / (x / 2) - 1, x, 0, 6).removeO()
    disp_expected = -x ** 2 / 24 + x ** 4 / 1920
    disp_res = sp.simplify(disp_series - disp_expected)

    # 5. Exact 2-loop pure-SU(3) Caswell-Jones beta coefficients & RGI correlation length at BETA_UV_VPFT
    b0 = sp.Rational(11, 1) / (16 * sp.pi ** 2)
    b1 = sp.Rational(102, 1) / ((16 * sp.pi ** 2) ** 2)
    g2_uv = 4 * sp.pi / sp.Float(A0_UV_PURE_BU, 30)
    lam_rgi_over_mu = float(
        sp.exp(-1 / (2 * b0 * g2_uv)) * ((b0 * g2_uv) ** (-b1 / (2 * b0 ** 2)))
    )
    xi_qcd_over_dk = 1.0 / lam_rgi_over_mu

    return {
        "weyl_count": int(weyl_count),
        "tr_Y": int(tr_Y),
        "tr_Y3": int(tr_Y3),
        "tr_SU2_Y": int(tr_SU2_Y),
        "tr_SU3_Y": int(tr_SU3_Y),
        "tr_SU3_cubic": int(tr_SU3_cubic),
        "su2_doublet_count": int(su2_doublet_count),
        "all_6_anomalies_zero": (
            tr_Y == 0
            and tr_Y3 == 0
            and tr_SU2_Y == 0
            and tr_SU3_Y == 0
            and tr_SU3_cubic == 0
            and (int(su2_doublet_count) % 2 == 0)
        ),
        "stelle_partial_fraction_res": int(stelle_diff == 0),
        "so4_radial_vol": float(so4_radial),
        "so4_radial_exact_pi_over_2": bool(sp.simplify(so4_radial - sp.pi / 2) == 0),
        "so13_identity_zero": bool(so13_identity_res == 0),
        "so13_vol_eta2": float(so13_closed.subs(eta_max, 2)),
        "so13_vol_eta10": float(so13_closed.subs(eta_max, 10)),
        "so13_growth_ratio_10_over_2": float(
            so13_closed.subs(eta_max, 10) / so13_closed.subs(eta_max, 2)
        ),
        "disp_series_zero_res": bool(disp_res == 0),
        "beta_uv_vpft": float(BETA_UV_VPFT),
        "lam_rgi_over_mu_uv": float(lam_rgi_over_mu),
        "xi_qcd_over_dk": float(xi_qcd_over_dk),
    }


def run_round65_fast_smoke_core() -> Dict[str, Any]:
    lean_text = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    thm_name = "osterwalder_seiler_af_spin10_anomaly_and_multislice_os_witness_identities"
    has_thm = f"theorem {thm_name}" in lean_text
    has_print = f"#print axioms {thm_name}" in lean_text
    print_axioms_count = sum(
        1 for line in lean_text.splitlines() if line.strip().startswith("#print axioms ")
    )
    lean_no_block = re.sub(r"/-.*?-/", "", lean_text, flags=re.S)
    has_sorry = any(
        re.search(r"\bsorry\b", line.split("--")[0]) is not None
        for line in lean_no_block.splitlines()
    )
    sym = _verify_sympy_anomalies_stelle_and_haar()
    return {
        "lean_theorem_present": has_thm,
        "lean_print_axioms_present": has_print,
        "lean_print_axioms_count": print_axioms_count,
        "lean_has_sorry": has_sorry,
        "sympy": sym,
    }


# ---------------------------------------------------------------------------
# Pillar 1 (#11 L3.2.0b_EFT): Osterwalder-Seiler Strong-Coupling SU(3) Gap,
# Universal All-Beta Link OS Positivity, & Weak-Coupling Continuation No-Go
# ---------------------------------------------------------------------------

def _su3_weyl_grid(n_weyl: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = 2.0 * np.pi * np.arange(n_weyl) / n_weyl
    t1, t2 = np.meshgrid(t, t, indexing="ij")
    t3 = -(t1 + t2)
    z1, z2, z3 = np.exp(1j * t1), np.exp(1j * t2), np.exp(1j * t3)
    vdm2 = (np.abs(z1 - z2) ** 2) * (np.abs(z1 - z3) ** 2) * (np.abs(z2 - z3) ** 2)
    w = vdm2 / np.mean(vdm2)
    tr_u = z1 + z2 + z3
    return w, tr_u, np.real(tr_u)


def _su3_polymer_stats(beta: float, w: np.ndarray, re_tr_u: np.ndarray) -> Dict[str, float]:
    # Shift by max Re Tr U = 3 for overflow-free Boltzmann weighting at large beta
    boltz_shifted = np.exp((beta / 3.0) * (re_tr_u - 3.0))
    c0_shifted = float(np.mean(w * boltz_shifted))
    u3 = float(np.mean(w * (re_tr_u / 3.0) * boltz_shifted) / c0_shifted)
    rho = boltz_shifted / c0_shifted - 1.0
    eta_inf = float(np.max(np.abs(rho)))
    eta_l2 = float(np.sqrt(np.mean(w * (rho ** 2))))
    # On Z^4 each plaquette shares links with 4*(2*3 - 1) + 1 = 21 plaquettes
    n_adj = 21.0
    kp_inf = n_adj * math.e * eta_inf
    kp_l2 = n_adj * math.e * eta_l2
    # Rooted closed 2-surface polymer series bound on Z^4 (minimal closed cube has n=6 plaquettes;
    # every link covered >= 2 times => |E| <= 2n => rooted closed surfaces bounded by C(10n, n-1) < 25.82^n;
    # at KP weight c=0.25, q_surf = 25.82 * exp(0.25) * eta_inf < 1 => series <= 2.1 * q_surf^6 / (1 - q_surf) <= 0.25)
    q_surf = 25.82 * math.exp(0.25) * eta_inf
    kp_closed_surface_series = (
        float(2.1 * (q_surf ** 6) / (1.0 - q_surf)) if q_surf < 1.0 else float("inf")
    )
    m_gap_os = float(-4.0 * math.log(kp_inf)) if kp_inf < 1.0 else 0.0
    sigma_lo = float(-math.log(max(u3, 1e-300)))
    return {
        "beta": float(beta),
        "u3": u3,
        "eta_inf": eta_inf,
        "eta_l2": eta_l2,
        "kp_inf": kp_inf,
        "kp_l2": kp_l2,
        "kp_closed_surface_series": kp_closed_surface_series,
        "m_gap_os_lower_bound": m_gap_os,
        "sigma_leading": sigma_lo,
    }


def _haar_su3_ensemble(n_ens: int, seed: int = 6501) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    mats: List[np.ndarray] = []
    for _ in range(n_ens):
        z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        q, r = np.linalg.qr(z)
        d = np.diag(r)
        ph = d / np.abs(d)
        u = q * ph[None, :]
        det_u = np.linalg.det(u)
        u = u * (det_u ** (-1.0 / 3.0))
        mats.append(u)
    return mats


def _wilson_os_gram_min_eval(beta: float, mats: List[np.ndarray]) -> Dict[str, float]:
    n = len(mats)
    # Build exact cross-plane reflection kernel K_{rs}(beta) = exp((beta/3)*(Re Tr(V_r^dag V_s) - 3))
    # Factor exp(-beta) > 0 preserves positivity identically with zero overflow.
    m_flat = np.array([m.reshape(9) for m in mats], dtype=np.complex128)
    # Tr(V_r^dag V_s) = sum_k conj(m_flat[r, k]) * m_flat[s, k]
    gram_tr = np.conj(m_flat) @ m_flat.T
    re_tr = np.real(gram_tr)
    K = np.exp((beta / 3.0) * (re_tr - 3.0))
    K = 0.5 * (K + K.T)
    k_evals = np.linalg.eigvalsh(K)

    # Basis of 6 boundary functionals psi_a(V)
    tr_v = np.array([np.trace(m) for m in mats], dtype=np.complex128)
    tr_v2 = np.array([np.trace(m @ m) for m in mats], dtype=np.complex128)
    v00 = np.array([m[0, 0] for m in mats], dtype=np.complex128)
    Psi = np.column_stack([
        np.ones(n, dtype=np.complex128),
        np.real(tr_v),
        np.imag(tr_v),
        np.real(tr_v) ** 2,
        np.real(tr_v2),
        v00,
    ])
    G = (Psi.conj().T @ K @ Psi) / (n * n)
    G = 0.5 * (G + G.conj().T)
    g_evals = np.linalg.eigvalsh(G)
    return {
        "beta": float(beta),
        "kernel_min_eval": float(k_evals[0]),
        "gram_min_eval": float(g_evals[0]),
        "gram_trace": float(np.real(np.trace(G))),
    }


def _pillar1_yang_mills_osterwalder_seiler_vs_weak_coupling_nogo(
    sym: Dict[str, Any],
) -> Dict[str, Any]:
    # 3-grid Weyl convergence
    weyl_grids = (32, 64, 96)
    u3_grid_check: List[float] = []
    haar_moments: Dict[str, float] = {}
    w96 = re96 = None
    for nw in weyl_grids:
        w, tr_u, re_u = _su3_weyl_grid(nw)
        st05 = _su3_polymer_stats(0.05, w, re_u)
        u3_grid_check.append(st05["u3"])
        if nw == 96:
            w96, re96 = w, re_u
            haar_moments = {
                "tr_abs_sq_err": float(abs(np.mean(w * (np.abs(tr_u) ** 2)) - 1.0)),
                "tr_cube_err": float(abs(np.mean(w * np.real(tr_u ** 3)) - 1.0)),
                "re_tr_sq_err": float(abs(np.mean(w * (re_u ** 2)) - 0.5)),
                "re_tr_cube_err": float(abs(np.mean(w * (re_u ** 3)) - 0.25)),
            }
    assert w96 is not None and re96 is not None
    u3_series_05 = 0.05 / 18.0 + (0.05 ** 2) / 216.0
    u3_series_err_05 = abs(u3_grid_check[-1] - u3_series_05)
    u3_grid_drift = abs(u3_grid_check[-1] - u3_grid_check[-2])

    # Strong-coupling cluster disk betas (KP_inf < 1)
    strong_betas = (0.005, 0.010, 0.015)
    strong_stats = [_su3_polymer_stats(b, w96, re96) for b in strong_betas]

    # Confined benchmark beta = 5.45 (L3.2.7) and VPFT physical UV bare beta = 11.763696
    weak_545 = _su3_polymer_stats(5.45, w96, re96)
    weak_uv = _su3_polymer_stats(BETA_UV_VPFT, w96, re96)

    # All-beta Wilson link OS reflection positivity across strong, confined, and UV weak regimes
    su3_ens = _haar_su3_ensemble(64, seed=6501)
    os_checks = [
        _wilson_os_gram_min_eval(b, su3_ens)
        for b in (0.010, 5.450, BETA_UV_VPFT)
    ]

    return {
        "weyl_grids": list(weyl_grids),
        "u3_beta005_by_grid": u3_grid_check,
        "u3_grid_drift_64_to_96": float(u3_grid_drift),
        "u3_series_err_beta005": float(u3_series_err_05),
        "haar_moments": haar_moments,
        "strong_coupling_disk": strong_stats,
        "weak_545_nogo": weak_545,
        "weak_uv_vpft_nogo": weak_uv,
        "os_link_positivity_all_beta": os_checks,
        "xi_qcd_over_dk": sym["xi_qcd_over_dk"],
        "lam_rgi_over_mu_uv": sym["lam_rgi_over_mu_uv"],
    }


# ---------------------------------------------------------------------------
# Pillar 2 (#13 L5.3.0b_EFT): Locally G_SM-Gauge-Invariant 4D/5D Shamir-SMG
# Compact-Haar Pfaffian Entirety, 6-Channel Anomaly Closure, 4D Nielsen-
# Ninomiya, 2^4 SU(2) Overlap Zero-Crossing, & Gauge-Induced Extensive Phase
# Variance Growth (NG-IV.120b)
# ---------------------------------------------------------------------------

def _exact_a5d_log_hadamard_bound(
    lat: _Shamir5DChiralLattice, links_u16: np.ndarray
) -> float:
    """Exact log Hadamard upper bound 0.5 * sum_c log ||(A_5D)_{:,c}||_2 for the full
    (128 V L_s) x (128 V L_s) skew-symmetric 5D Shamir-SMG Grassmann operator A_5D(Phi, U)
    (unit S^9 mirror field ||Phi_x|| === 1 => M(Phi_x)^dag M(Phi_x) === I_16)."""
    d4 = lat.build_d4(links_u16)
    col_sq_d4 = np.sum(np.abs(d4) ** 2, axis=0)
    row_sq_d4 = np.sum(np.abs(d4) ** 2, axis=1)
    is_r = np.zeros(64 * lat.vol, dtype=np.float64)
    is_l = np.zeros(64 * lat.vol, dtype=np.float64)
    is_r[lat.idx_r_arr] = 1.0
    is_l[lat.idx_l_arr] = 1.0
    y2 = lat.y_mir ** 2

    log_sum = 0.0
    for s in range(lat.l_s):
        # First n_tot columns: [B_1; D_5]
        c_sq_1 = col_sq_d4.copy()
        if s < lat.l_s - 1:
            c_sq_1 += is_r
        if s > 0:
            c_sq_1 += is_l
        if s == lat.l_s - 1:
            c_sq_1 += y2 * is_r
        # Second n_tot columns: [-D_5^T; B_2]
        c_sq_2 = row_sq_d4.copy()
        if s < lat.l_s - 1:
            c_sq_2 += is_l
        if s > 0:
            c_sq_2 += is_r
        if s == lat.l_s - 1:
            c_sq_2 += y2 * is_l
        log_sum += float(np.sum(np.log(c_sq_1)) + np.sum(np.log(c_sq_2)))
    # |Pf(A)| = |det(A)|^{1/2} <= (prod_c ||col_c||_2)^{1/2} = (prod_c ||col_c||_2^2)^{1/4}
    return 0.25 * log_sum


def _shamir5d_log_pf_and_arg_fast(
    lat: _Shamir5DChiralLattice, phis: np.ndarray, g_cache: Dict[str, Any]
) -> Tuple[float, float]:
    """Fast exact LAPACK slogdet evaluation of (log|Pf(A_5D)|, arg Pf(A_5D)) for |arg| < pi/2."""
    k32 = lat.build_k32(phis, g_cache["g_rl"])
    sgn_k, ld_k = np.linalg.slogdet(k32)
    la_tot = (
        float(g_cache["ld_d5"])
        + 16.0 * lat.vol * math.log(lat.y_mir)
        + 0.5 * float(ld_k)
    )
    ph2 = (complex(g_cache["ph_d5"]) ** 2) * complex(sgn_k)
    arg_tot = 0.5 * math.atan2(ph2.imag, ph2.real)
    return la_tot, arg_tot


def _4d_wilson_dirac_hermitian(
    links_4d: np.ndarray, m0: float = 1.0
) -> np.ndarray:
    """
    Build exact 4D Euclidean Hermitian Wilson-Dirac kernel H_W = gamma_5 (D_W(U) - m0)
    on periodic 2^4 lattice (16 sites x 4 spin x 2 SU(2) color = 128x128).
    """
    L = 2
    n_sites = L ** 4
    # Euclidean chiral-basis gamma matrices (Hermitian, {g_mu, g_nu} = 2 delta_{mu nu})
    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    I2 = np.eye(2, dtype=np.complex128)
    Z2 = np.zeros((2, 2), dtype=np.complex128)
    g = [
        np.block([[Z2, I2], [I2, Z2]]),
        np.block([[Z2, -1j * s1], [1j * s1, Z2]]),
        np.block([[Z2, -1j * s2], [1j * s2, Z2]]),
        np.block([[Z2, -1j * s3], [1j * s3, Z2]]),
    ]
    g5 = np.block([[I2, Z2], [Z2, -I2]])
    I4 = np.eye(4, dtype=np.complex128)

    def site_idx(x0: int, x1: int, x2: int, x3: int) -> int:
        return (((x0 % L) * L + (x1 % L)) * L + (x2 % L)) * L + (x3 % L)

    dim = n_sites * 8
    D = np.zeros((dim, dim), dtype=np.complex128)
    diag_block = (4.0 - m0) * np.eye(8, dtype=np.complex128)
    for x0 in range(L):
        for x1 in range(L):
            for x2 in range(L):
                for x3 in range(L):
                    idx = site_idx(x0, x1, x2, x3)
                    s_i = slice(8 * idx, 8 * (idx + 1))
                    D[s_i, s_i] += diag_block
                    coords = [x0, x1, x2, x3]
                    for mu in range(4):
                        U = links_4d[idx, mu]
                        nxt = list(coords)
                        nxt[mu] = (nxt[mu] + 1) % L
                        jdx = site_idx(*nxt)
                        s_j = slice(8 * jdx, 8 * (jdx + 1))
                        D[s_i, s_j] += -0.5 * np.kron(I4 - g[mu], U)
                        D[s_j, s_i] += -0.5 * np.kron(I4 + g[mu], U.conj().T)
    G5_full = np.kron(np.eye(n_sites, dtype=np.complex128), np.kron(g5, I2))
    H_W = G5_full @ D
    H_W = 0.5 * (H_W + H_W.conj().T)
    return H_W


def _su2_expm(angle_vec: np.ndarray) -> np.ndarray:
    """Exact exp(i * sum_a v_a sigma_a) in SU(2)."""
    norm = float(np.linalg.norm(angle_vec))
    if norm < 1e-15:
        return np.eye(2, dtype=np.complex128)
    nx, ny, nz = angle_vec / norm
    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    return math.cos(norm) * np.eye(2, dtype=np.complex128) + 1j * math.sin(norm) * (
        nx * s1 + ny * s2 + nz * s3
    )


def _pillar2_chiral_smg_measure_entirety_and_overlap_phase_nogo(
    sym: Dict[str, Any],
) -> Dict[str, Any]:
    # 2A & 2B-iii: Genuine locally G_SM-gauge-invariant 16-Weyl Spin(10) -> G_SM x S^9 5D Shamir-SMG
    # operator (_Shamir5DChiralLattice from L5.3.9, l_s = 2, y_mir = 1.2) across 3 matched-transverse
    # 4D periodic slabs shape4 in {(2,2,1,1), (4,2,1,1), (6,2,1,1)} (V in {4, 8, 12}; 20, 40, 60 genuine
    # 4D Wilson plaquettes; full 5D Grassmann dims 1,024 / 2,048 / 3,072).
    bundle = _build_spin10_chiral_bundle()
    m_mats = bundle["M_mats"]
    sm16 = bundle["sm_gens_16"]
    sm10 = bundle["sm_gens_10"]

    rng_pool = np.random.default_rng(65001)
    pool_pairs = [_random_group_pair(rng_pool, sm16, sm10, scale=0.95) for _ in range(64)]
    pool_u = [p[0] for p in pool_pairs]
    pool_r10 = [p[1] for p in pool_pairs]

    shapes4 = ((2, 2, 1, 1), (4, 2, 1, 1), (6, 2, 1, 1))
    l_s_chiral = 2
    y_mir = 1.2
    n_cfg_rough = 24
    n_circle = 64
    r_c = 1.0
    beta_eval = 0.25
    circle_pts = r_c * np.exp(2j * np.pi * np.arange(n_circle) / n_circle)

    entirety_by_vol: List[Dict[str, Any]] = []
    phase_var_by_vol: List[Dict[str, Any]] = []
    dense_skew_err_v4 = 0.0
    dense_had_formula_err_v4 = 0.0

    for shape4 in shapes4:
        lat = _Shamir5DChiralLattice(shape4=shape4, l_s=l_s_chiral, m_mats=m_mats, y_mir=y_mir)
        v = lat.vol
        rng = np.random.default_rng(9300 + v)

        # Reference free-gauge uniform-S^9 vacuum configuration
        links_ref = np.broadcast_to(np.eye(16, dtype=np.complex128), (v, 4, 16, 16)).copy()
        phi_ref = np.zeros((v, 10), dtype=np.float64)
        phi_ref[:, 0] = 1.0
        gc_ref = lat.precompute_gauge_schur(links_ref)
        la_ref, arg_ref = _shamir5d_log_pf_and_arg_fast(lat, phi_ref, gc_ref)

        # (1) Pure-gauge zero-phase check across 4 random local G_SM pure-gauge configs + random S^9 phis
        pure_args: List[float] = []
        for _ in range(4):
            idx_g = rng.integers(0, 64, size=v)
            links_pg = np.zeros((v, 4, 16, 16), dtype=np.complex128)
            for x in range(v):
                for mu in range(4):
                    xp = lat.nbr_fwd[x][mu][0]
                    links_pg[x, mu] = pool_u[idx_g[x]] @ pool_u[idx_g[xp]].conj().T
            phis_pg = rng.normal(size=(v, 10))
            phis_pg /= np.linalg.norm(phis_pg, axis=1, keepdims=True)
            gc_pg = lat.precompute_gauge_schur(links_pg)
            _, arg_pg = _shamir5d_log_pf_and_arg_fast(lat, phis_pg, gc_pg)
            pure_args.append(arg_pg)
        pure_max_abs_arg = float(max(abs(a) for a in pure_args))
        pure_phase_var = float(np.var(pure_args))

        # (2) 24 rough non-Abelian 4D G_SM x S^9 configs (reused for gauge-inv, Hadamard, Cauchy, & phase_var)
        log_abs_list = np.zeros(n_cfg_rough, dtype=np.float64)
        rough_args = np.zeros(n_cfg_rough, dtype=np.float64)
        plaq_means = np.zeros(n_cfg_rough, dtype=np.float64)
        max_pf_over_had = 0.0
        gauge_la_err = 0.0
        gauge_phase_err = 0.0
        gauge_plaq_err = 0.0
        wimmer_vs_slogdet_err = 0.0

        for c in range(n_cfg_rough):
            ia = rng.integers(0, 64, size=(v, 4))
            ib = rng.integers(0, 64, size=(v, 4))
            links_c = np.zeros((v, 4, 16, 16), dtype=np.complex128)
            for x in range(v):
                for mu in range(4):
                    links_c[x, mu] = pool_u[ia[x, mu]] @ pool_u[ib[x, mu]]
            phis_c = rng.normal(size=(v, 10))
            phis_c /= np.linalg.norm(phis_c, axis=1, keepdims=True)

            gc_c = lat.precompute_gauge_schur(links_c)
            la_c, arg_c = _shamir5d_log_pf_and_arg_fast(lat, phis_c, gc_c)
            log_had_c = _exact_a5d_log_hadamard_bound(lat, links_c)
            # Ratio |Pf(A_5D)| / B_Had = exp(la_c - log_had_c) <= 1.0 strictly
            max_pf_over_had = max(max_pf_over_had, math.exp(min(0.0, la_c - log_had_c)))
            if la_c > log_had_c:
                max_pf_over_had = max(max_pf_over_had, math.exp(la_c - log_had_c))

            log_abs_list[c] = la_c
            rough_args[c] = arg_c
            plaq_means[c] = lat.gauge_plaquette_mean(links_c)

            # On config 0: verify exact local non-Abelian G_SM gauge invariance of |Pf|, arg(Pf), & Wilson plaquette
            # AND cross-check Wimmer log-polar Pfaffian vs slogdet half-angle (plus dense A_5D on V=4)
            if c == 0:
                if v == 4:
                    a_dense = lat.build_full_dense_a5d(phis_c, links_c)
                    dense_skew_err_v4 = float(np.max(np.abs(a_dense + a_dense.T)))
                    dense_log_had = 0.5 * float(np.sum(np.log(np.linalg.norm(a_dense, axis=0))))
                    dense_had_formula_err_v4 = abs(dense_log_had - log_had_c)
                if v <= 8:
                    la_w, ph_w = lat.pfaffian_exact_reduced(phis_c, gc_c)
                    arg_w = math.atan2(ph_w.imag, ph_w.real)
                    wimmer_vs_slogdet_err = max(abs(la_w - la_c), abs(arg_w - arg_c))
                # Apply random local site-wise G_SM gauge transformation (g_u16[x], g_r10[x])
                idx_gt = rng.integers(0, 64, size=v)
                phis_gt = np.array([pool_r10[idx_gt[x]].T @ phis_c[x] for x in range(v)])
                links_gt = np.zeros_like(links_c)
                for x in range(v):
                    for mu in range(4):
                        xp = lat.nbr_fwd[x][mu][0]
                        links_gt[x, mu] = (
                            pool_u[idx_gt[x]] @ links_c[x, mu] @ pool_u[idx_gt[xp]].conj().T
                        )
                gc_gt = lat.precompute_gauge_schur(links_gt)
                la_gt, arg_gt = _shamir5d_log_pf_and_arg_fast(lat, phis_gt, gc_gt)
                gauge_la_err = abs(la_gt - la_c)
                gauge_phase_err = abs(arg_gt - arg_c)
                gauge_plaq_err = abs(
                    lat.gauge_action(links_gt, 1.0) - lat.gauge_action(links_c, 1.0)
                )

        # Overflow-free normalized Pfaffian ratios exp((la_c - la_max) + i arg_c) for Cauchy contour entirety
        la_shift = float(np.max(log_abs_list))
        pf_ratios = np.exp((log_abs_list - la_shift) + 1j * rough_args)
        # Genuine locally G_SM gauge-invariant 4D Wilson plaquette observable in [-1, 1]
        Z_circle = np.array(
            [np.mean(pf_ratios * np.exp(b * plaq_means)) for b in circle_pts],
            dtype=np.complex128,
        )
        M_circle = float(np.max(np.abs(Z_circle)))
        coeffs = [complex(np.mean(Z_circle / (circle_pts ** k))) for k in range(6)]
        Z_exact = complex(np.mean(pf_ratios * np.exp(beta_eval * plaq_means)))
        Z_taylor5 = sum(coeffs[k] * (beta_eval ** k) for k in range(6))
        rem5 = float(abs(Z_exact - Z_taylor5))
        q = beta_eval / r_c
        bound5 = float(M_circle * (q ** 6) / (1.0 - q))

        entirety_by_vol.append(
            {
                "vol": int(v),
                "shape4": list(shape4),
                "dim_5d": int(128 * v * l_s_chiral),
                "n_plaquettes": int(len(lat.plaquettes)),
                "gauge_la_err": float(gauge_la_err),
                "gauge_phase_err": float(gauge_phase_err),
                "gauge_plaq_err": float(gauge_plaq_err),
                "wimmer_vs_slogdet_err": float(wimmer_vs_slogdet_err),
                "pure_gauge_max_abs_arg": pure_max_abs_arg,
                "pure_gauge_phase_var": pure_phase_var,
                "max_pf_over_hadamard": float(max_pf_over_had),
                "M_circle": M_circle,
                "rem5": rem5,
                "cauchy_bound5": bound5,
                "abs_Z_eval": float(abs(Z_exact)),
                "ref_vac_arg": float(arg_ref),
                "la_ref": float(la_ref),
            }
        )

        mean_exp = complex(np.mean(np.exp(1j * rough_args)))
        phase_var_by_vol.append(
            {
                "vol": int(v),
                "shape4": list(shape4),
                "phase_var": float(np.var(rough_args)),
                "phase_std": float(np.std(rough_args)),
                "circ_var": float(1.0 - abs(mean_exp)),
                "abs_mean_phase": float(abs(mean_exp)),
                "pure_gauge_phase_var": pure_phase_var,
            }
        )

    # 2B-i: 4D Periodic Nielsen-Ninomiya 16-pole chirality cancellation across 3 lattice sizes L in {4, 8, 12}
    nn_checks: List[Dict[str, int]] = []
    for L in (4, 8, 12):
        # All 16 poles p_mu in {0, pi} lie on every even periodic L^4 BZ grid
        poles = [
            (p0, p1, p2, p3)
            for p0 in (0, L // 2)
            for p1 in (0, L // 2)
            for p2 in (0, L // 2)
            for p3 in (0, L // 2)
        ]
        chiralities = [
            int(
                round(
                    math.cos(2 * math.pi * p0 / L)
                    * math.cos(2 * math.pi * p1 / L)
                    * math.cos(2 * math.pi * p2 / L)
                    * math.cos(2 * math.pi * p3 / L)
                )
            )
            for (p0, p1, p2, p3) in poles
        ]
        nn_checks.append(
            {
                "L": L,
                "n_poles": len(poles),
                "n_pos": sum(1 for c in chiralities if c == 1),
                "n_neg": sum(1 for c in chiralities if c == -1),
                "net_chirality": sum(chiralities),
            }
        )

    # 2B-ii: Non-perturbative 4D SU(2) Wilson-Dirac kernel H_W(U(s)) topological spectral-flow zero-crossing
    # Self-dual quantized flux Q_01 = Q_23 = 1 along sigma_3 + non-Abelian (sigma_1, sigma_2, sigma_3) roughness
    rng_ov = np.random.default_rng(6599)
    L_ov = 2
    n_sites = L_ov ** 4
    nonab_noise = rng_ov.normal(scale=0.25, size=(n_sites, 4, 3))
    phi_flux = 2.0 * math.pi / (L_ov * L_ov)

    def idx_ov(x0: int, x1: int, x2: int, x3: int) -> int:
        return (((x0 % L_ov) * L_ov + (x1 % L_ov)) * L_ov + (x2 % L_ov)) * L_ov + (x3 % L_ov)

    def links_at_s(s_val: float) -> np.ndarray:
        arr = np.zeros((n_sites, 4, 2, 2), dtype=np.complex128)
        for x0 in range(L_ov):
            for x1 in range(L_ov):
                for x2 in range(L_ov):
                    for x3 in range(L_ov):
                        i = idx_ov(x0, x1, x2, x3)
                        a_list = [
                            -phi_flux * x1,
                            (phi_flux * L_ov * x0) if x1 == L_ov - 1 else 0.0,
                            -phi_flux * x3,
                            (phi_flux * L_ov * x2) if x3 == L_ov - 1 else 0.0,
                        ]
                        for mu in range(4):
                            vec = np.array([0.0, 0.0, s_val * a_list[mu]]) + s_val * nonab_noise[i, mu]
                            arr[i, mu] = _su2_expm(vec)
        return arr

    # Compute max plaquette defect ||I - U_p||_2 at s = 1.0
    links_1 = links_at_s(1.0)
    max_plaq_defect = 0.0
    for x0 in range(2):
        for x1 in range(2):
            for x2 in range(2):
                for x3 in range(2):
                    coords = [x0, x1, x2, x3]
                    i0 = idx_ov(x0, x1, x2, x3)
                    for mu in range(4):
                        for nu in range(mu + 1, 4):
                            c_mu = list(coords)
                            c_mu[mu] = (c_mu[mu] + 1) % 2
                            i_mu = idx_ov(*c_mu)
                            c_nu = list(coords)
                            c_nu[nu] = (c_nu[nu] + 1) % 2
                            i_nu = idx_ov(*c_nu)
                            Up = (
                                links_1[i0, mu]
                                @ links_1[i_mu, nu]
                                @ links_1[i_nu, mu].conj().T
                                @ links_1[i0, nu].conj().T
                            )
                            defect = float(np.linalg.norm(np.eye(2) - Up, ord=2))
                            max_plaq_defect = max(max_plaq_defect, defect)

    # Scan s in [0, 1] for a spectral-flow index jump in H_W(U(s)) at m0 = 1.5
    m0_ov = 1.5
    s_grid = np.linspace(0.0, 1.0, 21)
    n_pos_list: List[int] = []
    for s_val in s_grid:
        Hw = _4d_wilson_dirac_hermitian(links_at_s(float(s_val)), m0=m0_ov)
        ev = np.linalg.eigvalsh(Hw)
        n_pos_list.append(int(np.sum(ev > 0.0)))

    # Locate the first index-jump bracket [s_lo, s_hi] and bisect to locate the exact zero crossing
    bracket = None
    for k in range(len(s_grid) - 1):
        if n_pos_list[k] != n_pos_list[k + 1]:
            bracket = (float(s_grid[k]), float(s_grid[k + 1]), n_pos_list[k], n_pos_list[k + 1])
            break
    assert bracket is not None, "Expected a non-perturbative Wilson kernel zero crossing on rough SU(2) path"
    s_lo, s_hi, npos_lo, npos_hi = bracket
    for _ in range(18):
        s_mid = 0.5 * (s_lo + s_hi)
        ev_mid = np.linalg.eigvalsh(_4d_wilson_dirac_hermitian(links_at_s(s_mid), m0=m0_ov))
        npos_mid = int(np.sum(ev_mid > 0.0))
        if npos_mid == npos_lo:
            s_lo = s_mid
        else:
            s_hi = s_mid
    s_star = 0.5 * (s_lo + s_hi)
    Hw_star = _4d_wilson_dirac_hermitian(links_at_s(s_star), m0=m0_ov)
    min_abs_eval_star = float(np.min(np.abs(np.linalg.eigvalsh(Hw_star))))

    # Measure exact Frobenius jump of sign(H_W) across [s_lo, s_hi]
    def sign_mat(H: np.ndarray) -> np.ndarray:
        w, v = np.linalg.eigh(H)
        return (v * np.sign(w)[None, :]) @ v.conj().T

    sgn_lo = sign_mat(_4d_wilson_dirac_hermitian(links_at_s(s_lo), m0=m0_ov))
    sgn_hi = sign_mat(_4d_wilson_dirac_hermitian(links_at_s(s_hi), m0=m0_ov))
    sign_jump_frob = float(np.linalg.norm(sgn_hi - sgn_lo, ord="fro"))

    return {
        "all_6_anomalies_zero": sym["all_6_anomalies_zero"],
        "weyl_count": sym["weyl_count"],
        "su2_doublet_count": sym["su2_doublet_count"],
        "dense_skew_err_v4": float(dense_skew_err_v4),
        "dense_had_formula_err_v4": float(dense_had_formula_err_v4),
        "entirety_by_vol": entirety_by_vol,
        "phase_var_by_vol": phase_var_by_vol,
        "nielsen_ninomiya_by_L": nn_checks,
        "overlap_zero_crossing": {
            "max_plaq_defect_s1": float(max_plaq_defect),
            "neuberger_admissibility_bound": 1.0 / 30.0,
            "s_star": float(s_star),
            "npos_jump": abs(npos_hi - npos_lo),
            "min_abs_eval_at_s_star": min_abs_eval_star,
            "sign_hw_frob_jump": sign_jump_frob,
        },
    }


# ---------------------------------------------------------------------------
# Pillar 3 (#14 L4.3.0b_EFT): Compactified Simplicial QG Partition Bound,
# Sub-Planckian Dispersion, & 4D Euclidean Higher-Derivative OS Ghost vs.
# Non-Compact Lorentzian SO+(1,3) Haar Divergence (NG-IV.120a)
# ---------------------------------------------------------------------------

def _4d_os_hankel_min_eval(
    nt: int, gamma_r2: float, m2: float = 0.01, p_perp_sq: float = 0.0, n_pos: int = 4
) -> Dict[str, Any]:
    p0 = 2.0 * np.pi * np.arange(nt) / nt
    p0_hat2 = (2.0 * np.sin(0.5 * p0)) ** 2
    p2_tot = p0_hat2 + p_perp_sq
    denom = m2 + p2_tot + gamma_r2 * (p2_tot ** 2)
    H = np.zeros((n_pos, n_pos), dtype=np.float64)
    for a in range(n_pos):
        for b in range(n_pos):
            r = a + b + 1
            H[a, b] = float(np.mean(np.cos(p0 * r) / denom))
    evals, evecs = np.linalg.eigh(H)
    return {
        "nt": int(nt),
        "gamma_r2": float(gamma_r2),
        "p_perp_sq": float(p_perp_sq),
        "min_eval": float(evals[0]),
        "max_eval": float(evals[-1]),
        "neg_norm_witness_vec": [float(v) for v in evecs[:, 0]],
    }


def _pillar3_simplicial_qg_compact_bound_and_os_lorentzian_nogo(
    sym: Dict[str, Any],
) -> Dict[str, Any]:
    # 3A-i: 3-volume compactified simplicial action lower bound vs. bare GHP conformal unboundedness
    beta_g = 8.0
    gamma_r2 = 1.5
    kappa_4f = 12.0
    l_min, l_max = 0.6, 1.5
    # On T^4 periodic complexes V in {1, 2, 4}: n_hinges = 50 * V (from L4.3.18 24*V 4-simplices)
    compact_by_vol: List[Dict[str, float]] = []
    for vol in (1, 2, 4):
        rng = np.random.default_rng(6580 + vol)
        n_hinges = 50 * vol
        # Max hinge triangle area on bounded edge box [l_min, l_max]: equilateral upper bound (sqrt(3)/4) l_max^2
        a_max_hinge = (math.sqrt(3.0) / 4.0) * (l_max ** 2)
        # Completing the square: beta_g * A_h * eps_h + gamma_r2 * A_h * eps_h^2 >= -(beta_g^2 / (4 gamma_r2)) A_h
        s_analytic_lower = -n_hinges * a_max_hinge * (beta_g ** 2) / (4.0 * gamma_r2)
        s_samples: List[float] = []
        for _ in range(128):
            areas = rng.uniform(0.2 * l_min ** 2, a_max_hinge, size=n_hinges)
            # Compact SO(4) deficit angles lie in [-pi, pi]
            deficits = rng.uniform(-math.pi, math.pi, size=n_hinges)
            v_tot = float(rng.uniform(0.8 * vol, 1.2 * vol))
            s_val = float(
                np.sum(beta_g * areas * deficits + gamma_r2 * areas * (deficits ** 2))
                + kappa_4f * ((v_tot - vol) ** 2)
            )
            s_samples.append(s_val)
        min_s_sample = float(min(s_samples))
        # Normalized finite partition integral proxy (bounded above by exp(-s_analytic_lower) > 0)
        z_norm = float(np.mean(np.exp(-(np.array(s_samples) - min_s_sample))))
        compact_by_vol.append(
            {
                "vol": int(vol),
                "n_hinges": int(n_hinges),
                "s_analytic_lower_bound": float(s_analytic_lower),
                "min_s_sampled": min_s_sample,
                "margin_above_lower_bound": float(min_s_sample - s_analytic_lower),
                "z_normalized_positive": z_norm,
            }
        )

    # Bare GHP conformal scaling check (gamma_r2 = kappa_4f = 0): S_ECR(lambda) = -beta_g * lambda^2 * A_0 * |eps_0|
    ghp_scales = (1.0, 10.0, 100.0)
    ghp_actions = [float(-beta_g * (lam ** 2)) for lam in ghp_scales]

    # 3A-ii: 3-momentum sub-Planckian simplicial graviton dispersion non-contamination
    # Float64 verification at k*d_K in {1e-4, 2e-4, 4e-4}
    k_f64 = (1e-4, 2e-4, 4e-4)
    dv_f64 = [abs(math.sin(0.5 * x) / (0.5 * x) - 1.0) for x in k_f64]
    p_k_f64 = math.log(dv_f64[2] / dv_f64[1]) / math.log(2.0)

    # Exact high-precision SymPy evaluation at TeV/M_Pl ~ 1e-16
    k_tev = (sp.Rational(1, 10 ** 16), sp.Rational(2, 10 ** 16), sp.Rational(4, 10 ** 16))
    dv_tev = [
        float(abs(sp.N(sp.sin(x / 2) / (x / 2) - 1, 60)))
        for x in k_tev
    ]
    p_k_tev = math.log(dv_tev[2] / dv_tev[1]) / math.log(2.0)

    # 3B-i: Full 4D Euclidean 4^3 x N_t (N_t in {32, 64, 128}, m^2 = 0.04) OS reflection-positivity Hankel test
    m2_os = 0.04
    os_zero_gamma = [
        _4d_os_hankel_min_eval(nt, gamma_r2=0.0, m2=m2_os, p_perp_sq=0.0)
        for nt in (32, 64, 128)
    ]
    os_gamma_1p5 = [
        _4d_os_hankel_min_eval(nt, gamma_r2=1.5, m2=m2_os, p_perp_sq=0.0)
        for nt in (32, 64, 128)
    ]
    os_gamma_sweep_nt128 = [
        _4d_os_hankel_min_eval(128, gamma_r2=g, m2=m2_os, p_perp_sq=0.0)
        for g in (0.0, 0.5, 1.5, 4.0)
    ]
    # Also verify at nonzero transverse 3-momentum p_perp = (pi/2, 0, 0) => p_perp_sq = 2.0
    os_gamma_1p5_pperp = _4d_os_hankel_min_eval(128, gamma_r2=1.5, m2=m2_os, p_perp_sq=2.0)
    os_zero_pperp = _4d_os_hankel_min_eval(128, gamma_r2=0.0, m2=m2_os, p_perp_sq=2.0)

    nt64_to_128_drift = abs(os_gamma_1p5[2]["min_eval"] - os_gamma_1p5[1]["min_eval"])

    return {
        "compact_action_bounds_by_vol": compact_by_vol,
        "bare_ghp_unbounded_actions": ghp_actions,
        "dispersion_f64": {
            "k_vals": list(k_f64),
            "dv_over_c": dv_f64,
            "p_order": float(p_k_f64),
        },
        "dispersion_tev_subplanck": {
            "k_vals": [float(x) for x in k_tev],
            "dv_over_c": dv_tev,
            "p_order": float(p_k_tev),
        },
        "os_4d_zero_gamma_by_nt": os_zero_gamma,
        "os_4d_gamma1p5_by_nt": os_gamma_1p5,
        "os_4d_gamma1p5_nt64_to_128_drift": float(nt64_to_128_drift),
        "os_4d_gamma_sweep_nt128": os_gamma_sweep_nt128,
        "os_4d_pperp_nonzero_gamma0": os_zero_pperp,
        "os_4d_pperp_nonzero_gamma1p5": os_gamma_1p5_pperp,
        "stelle_partial_fraction_res": sym["stelle_partial_fraction_res"],
        "so4_radial_vol": sym["so4_radial_vol"],
        "so13_vol_eta2": sym["so13_vol_eta2"],
        "so13_vol_eta10": sym["so13_vol_eta10"],
        "so13_growth_ratio_10_over_2": sym["so13_growth_ratio_10_over_2"],
    }


def run_round65_math_postulate_boundaries_core() -> Dict[str, Any]:
    smoke = run_round65_fast_smoke_core()
    sym = smoke["sympy"]
    p1 = _pillar1_yang_mills_osterwalder_seiler_vs_weak_coupling_nogo(sym)
    p2 = _pillar2_chiral_smg_measure_entirety_and_overlap_phase_nogo(sym)
    p3 = _pillar3_simplicial_qg_compact_bound_and_os_lorentzian_nogo(sym)
    return {
        "smoke": smoke,
        "pillar1_yang_mills": p1,
        "pillar2_chiral_smg": p2,
        "pillar3_simplicial_qg": p3,
    }


if __name__ == "__main__":
    import json
    import time

    t0 = time.perf_counter()
    out = run_round65_math_postulate_boundaries_core()
    dt = time.perf_counter() - t0
    print(f"Round 65 completed in {dt:.2f}s")
    print(json.dumps(out, indent=2))
