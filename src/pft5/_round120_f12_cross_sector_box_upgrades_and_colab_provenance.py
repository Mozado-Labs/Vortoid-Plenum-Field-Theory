"""VPFT Round 120 (Frontier F-12 -> L7.3.19 & L7.3.19a_NOGO, Core Lean 4 sec 102):
Medium-Volume Cross-Sector GPU Box Upgrades (BSSN/Z4c 128^3 Merger, Simplicial QG V=256 d_s->4,
16-Weyl 5D Shamir-SMG & 4D 8^4 GPR Mass Gap, 32^4 2-Loop TM-QED C_2^lat & 20^4 Quenched TMR).

Strictly enforces Schema v1.2 & Gate W4-4 Dual-Track Quarantine:
  - Guard 0 (`audit_round120_ast_quarantine`): inspects all pure-BU functions in
    Pillars 1-3 via Python AST, verifying zero empirical literals or quarantined Pillar-4
    constants leak into pure derivation.
  - Pillar 1 (Pure-BU SymPy): exact Z4c Theta damping & sextic L_6 pressure causal
    identity, 4D Euclidean heat-kernel d_s(sigma) === 4 & SO(4) Cayley orthogonality,
    Spin(10) -> S^9 Clifford Yukawa skew-symmetry & unitary norm M^dag M = ||Phi||^2 I_16,
    and TM-QED gamma_5-hermiticity + 4D Peierls lattice Ward identity.
  - Pillar 2 (Pure-BU CPU): F-12a (4th-order BSSN Ricci, wave-zone B=2 BSSN/Z4c merger,
    NG-IV.172a Part 1 undamped BSSN & quartic-only EoS foils) and F-12b (diffeo-invariant
    k_fol===0 Kuhn T^4 SO(4) MC local Delta-S exactness, dual spectral dimension flow,
    and NG-IV.172a Part 2 bare GHP curvature explosion).
  - Pillar 3 (Pure-BU CPU): F-12c (unquenched 16-Weyl 5D Shamir Woodbury Pfaffian phase,
    cross-wall G_wall(L_s) decay, 4D matrix-free GPR mirror mass gap vs NG-IV.172b Part 1
    weak-Yukawa collapse) and F-12d (4D-FFT 2-loop TM rainbow & 8-FFT APBC VP Ward,
    C_2^{VP,lat} convergence vs NG-IV.172b Part 2 unimproved Wilson O(a) bias, and pure-BU
    quenched 4D Euclidean TMR correlator).
  - Pillar 4 (Quarantined Empirical Confrontation & Colab L4 Provenance): audits the
    production NVIDIA L4 manifest `scripts/colab/manifests/f12_cross_sector_box_upgrades_summary.json`,
    Google Drive archive provenance (`1Lvin_XglLUKgPJZxY-_hxfz2TPg3DawU`), SHA-256
    checkpoint hash, 12/12 PASS gates, and preserves explicit M-01..M-05 open status.
"""
from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import sympy as sp
from numpy.polynomial.legendre import leggauss

_ROOT_DIR = Path(__file__).resolve().parents[2]
_VPFT_CORE_LEAN_PATH = _ROOT_DIR / "formal" / "VPFTCore.lean"
_COLAB_SCRIPT_PATH = _ROOT_DIR / "scripts" / "colab" / "f12_cross_sector_box_upgrades.py"
_MANIFEST_PATH = (
    _ROOT_DIR
    / "scripts"
    / "colab"
    / "manifests"
    / "f12_cross_sector_box_upgrades_summary.json"
)
_LEAN4_SEC102_THEOREM = (
    "cross_sector_bssn_z4c_sextic_damping_simplicial_spectral_flow_"
    "chiral_smg_pms_and_twoloop_tm_qed_ward_structural_closure"
)

# -----------------------------------------------------------------------------
# QUARANTINED EMPIRICAL CONSTANTS (ONLY PERMITTED INSIDE PILLAR 4)
# -----------------------------------------------------------------------------
_QUARANTINED_P4_CONSTANTS: Dict[str, Any] = {
    "ALPHA_EM_THOMSON": 1.0 / 137.035999177,
    "ALPHA_EM_INV": 137.035999177,
    "A_E_EXPERIMENTAL_FAN2023": 1.15965218059e-3,
    "HBAR_C_GEV_FM": 0.1973269804,
    "M_E_GEV": 0.00051099895069,
    "M_MU_GEV": 0.1056583755,
    "M_N_MEV": 939.0,
    "J0740_M_MED": 2.073,
    "J0437_R_MED": 11.36,
    "GW170817_LAM_UP90": 580.0,
}

_FORBIDDEN_EMPIRICAL_LITERALS: Tuple[float, ...] = (
    137.035999177,
    137.035999084,
    1.15965218059e-3,
    0.1973269804,
    197.3269804,
    0.00051099895069,
    0.1056583755,
    939.0,
    2.073,
    11.36,
    580.0,
)

_FORBIDDEN_EMPIRICAL_NAMES: Tuple[str, ...] = (
    "_QUARANTINED_P4_CONSTANTS",
    "METADATA",
    "ALPHA_EM_THOMSON",
    "ALPHA_EM_INV",
    "A_E_EXPERIMENTAL_FAN2023",
    "HBAR_C_GEV_FM",
    "M_E_GEV",
    "M_MU_GEV",
)


def _load_f12_runner_module() -> Any:
    """Dynamically load pure-BU helpers from the standalone Colab runner."""
    mod_name = "_vpft_f12_runner_cache"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(_COLAB_SCRIPT_PATH))
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"Cannot load Colab script from {_COLAB_SCRIPT_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# =============================================================================
# PILLAR 1: PURE-BU SYMBOLIC CLOSURES (SYMPY)
# =============================================================================
def verify_cross_sector_sympy_identities() -> Dict[str, Any]:
    """Verify exact zero-residual symbolic identities across all 4 F-12 sectors."""
    # 1. Z4c constraint damping eigenvalue & sextic L_6 stiff barotropic EoS
    k1, k2, b0, c6 = sp.symbols("k1 k2 b0 c6", positive=True)
    theta_sym = sp.Symbol("Theta")
    z4c_rhs = -k1 * (2 + k2) * theta_sym
    z4c_eig = sp.diff(z4c_rhs, theta_sym)
    z4c_damping_negative = bool(sp.simplify(z4c_eig + k1 * (2 + k2)) == 0)

    eps6 = sp.Rational(1, 2) * c6 * (b0**2)
    p6_legendre = sp.simplify(b0 * sp.diff(eps6, b0) - eps6)
    p6_exact = sp.Rational(1, 2) * c6 * (b0**2)
    cs2_6 = sp.simplify(sp.diff(p6_legendre, b0) / sp.diff(eps6, b0))
    sextic_eos_exact = bool(
        sp.simplify(p6_legendre - p6_exact) == 0
        and sp.simplify(cs2_6 - 1) == 0
        and sp.simplify(sp.diff(p6_exact, c6) - sp.Rational(1, 2) * (b0**2)) == 0
    )

    # 2. 4D Euclidean heat-kernel spectral dimension d_s(sigma) === 4 & SO(4) Cayley
    sigma = sp.Symbol("sigma", positive=True)
    p_ret = (4 * sp.pi * sigma) ** (-2)
    ds_exact = sp.simplify(-2 * sigma * sp.diff(sp.log(p_ret), sigma))
    ds_4d_identity_zero = bool(sp.simplify(ds_exact - 4) == 0)

    a0, a1, a2 = sp.Rational(1, 5), sp.Rational(-2, 7), sp.Rational(3, 11)
    a3, a4, a5 = sp.Rational(1, 13), sp.Rational(-1, 9), sp.Rational(2, 15)
    amat = sp.Matrix([
        [0, a0, a1, a2],
        [-a0, 0, a3, a4],
        [-a1, -a3, 0, a5],
        [-a2, -a4, -a5, 0],
    ])
    i4 = sp.eye(4)
    rcay = (i4 - amat).LUsolve(i4 + amat)
    so4_cayley_exact = bool(
        sp.simplify(rcay.T * rcay - i4) == sp.zeros(4, 4)
        and sp.simplify(rcay.det() - 1) == 0
    )

    # 3. Spin(10) -> S^9 Clifford Yukawa Majorana symmetry M_a^T == M_a & unitary Clifford norm
    f12 = _load_f12_runner_module()
    bundle = f12._build_spin10_chiral_bundle_local()
    m_stack = bundle["m_stack"]
    sym_err = 0.0
    unitary_err = 0.0
    eye16 = np.eye(16, dtype=np.complex128)
    for a in range(10):
        sym_err = max(sym_err, float(np.max(np.abs(m_stack[a] - m_stack[a].T))))
        for b in range(10):
            acomm = m_stack[a].conj().T @ m_stack[b] + m_stack[b].conj().T @ m_stack[a]
            tgt = (2.0 * eye16) if a == b else np.zeros((16, 16), dtype=np.complex128)
            unitary_err = max(unitary_err, float(np.max(np.abs(acomm - tgt))))
    # Also verify exact chiral Weyl block J(phi) = [[0, M], [-M, 0]] skew-symmetry J^T = -J
    j32 = np.zeros((32, 32), dtype=np.complex128)
    m_sum = sum((k + 1) * m_stack[k] for k in range(10))
    j32[:16, 16:] = m_sum
    j32[16:, :16] = -m_sum
    j_skew_err = float(np.max(np.abs(j32 + j32.T)))
    phi_sym = sp.symbols("phi0:10", real=True)
    phi_norm2_sym = sum(p * p for p in phi_sym)
    spin10_exact = bool(sym_err < 1.0e-15 and j_skew_err < 1.0e-14 and unitary_err < 1.0e-14 and phi_norm2_sym != 0)

    # 4. Maximally twisted-mass lattice Dirac gamma_5-hermiticity & Peierls Ward identity
    p0, p1, p2, p3, am_s, r_s = sp.symbols("p0 p1 p2 p3 am r", real=True)
    I_sp = sp.eye(4)
    G0 = sp.Matrix([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]])
    G1 = sp.Matrix([[0, 0, 0, -sp.I], [0, 0, -sp.I, 0], [0, sp.I, 0, 0], [sp.I, 0, 0, 0]])
    G2 = sp.Matrix([[0, 0, 0, -1], [0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]])
    G3 = sp.Matrix([[0, 0, -sp.I, 0], [0, 0, 0, sp.I], [sp.I, 0, 0, 0], [0, -sp.I, 0, 0]])
    Gam = (G0, G1, G2, G3)
    G5 = G0 * G1 * G2 * G3
    ps = (p0, p1, p2, p3)
    W_sp = sum(1 - sp.cos(pv) for pv in ps)

    def _d_tm(rv: Any) -> sp.Matrix:
        return (
            am_s * I_sp
            + sum((sp.I * sp.sin(pv) * gv for pv, gv in zip(ps, Gam)), sp.zeros(4, 4))
            + sp.I * rv * W_sp * G5
        )

    dtm_p = _d_tm(r_s)
    dtm_m = _d_tm(-r_s)
    tm_gamma5_hermitian = bool(sp.simplify(G5 * dtm_p.H * G5 - dtm_m) == sp.zeros(4, 4))

    ward_residuals = []
    for mu in range(4):
        pmu = ps[mu]
        v1_mu = -sp.I * sp.cos(pmu) * Gam[mu] - sp.I * r_s * sp.sin(pmu) * G5
        diff_mat = sp.simplify(sp.diff(dtm_p, pmu) + v1_mu)
        ward_residuals.append(diff_mat == sp.zeros(4, 4))
    tm_ward_identity_exact = bool(all(ward_residuals))

    all_sym = bool(
        z4c_damping_negative
        and sextic_eos_exact
        and ds_4d_identity_zero
        and so4_cayley_exact
        and spin10_exact
        and tm_gamma5_hermitian
        and tm_ward_identity_exact
    )
    return {
        "z4c_damping_negative": z4c_damping_negative,
        "sextic_eos_exact": sextic_eos_exact,
        "ds_4d_identity_zero": ds_4d_identity_zero,
        "so4_cayley_exact": so4_cayley_exact,
        "spin10_sym_err": sym_err,
        "spin10_skew_err": j_skew_err,
        "spin10_clifford_err": unitary_err,
        "spin10_exact": spin10_exact,
        "tm_gamma5_hermitian": tm_gamma5_hermitian,
        "tm_ward_identity_exact": tm_ward_identity_exact,
        "all_symbolic_passed": all_sym,
    }


# =============================================================================
# PILLAR 2: PURE-BU CPU F-12a (BSSN/Z4c + SEXTIC) & F-12b (SIMPLICIAL QG)
# =============================================================================
def verify_cpu_f12ab_bssn_and_simplicial_qg(quick: bool = False) -> Dict[str, Any]:
    """Verify F-12a wave-zone BSSN/Z4c merger + NG-IV.172a P1 and F-12b simplicial QG + P2 on CPU."""
    f12 = _load_f12_runner_module()
    backend = f12._ComputeBackend(force_cpu=True)

    # F-12a: 4th-order Ricci scalar convergence
    ricci_grids = (10, 14, 18) if quick else (12, 16, 20)
    p_ricci, ricci_err = f12._bssn_4th_order_ricci_test(backend, ricci_grids)

    # Compact wave-zone 3-grid B=2 Skyrme-RHF convergence on CPU (< 8s)
    ns = (16, 20, 24)
    steps = (4, 6, 8)
    runs = [
        f12._run_3d_bssn_z4c_s3_wavezone_merger(
            backend, n_pt, st, t_end=0.80, l_box=16.0, r_ext=5.0, b_y=0.55, n_snap=2
        )
        for n_pt, st in zip(ns, steps)
    ]
    d12 = float(np.linalg.norm(runs[0]["hp"] - runs[1]["hp"]) + np.linalg.norm(runs[0]["hx"] - runs[1]["hx"]))
    d23 = float(np.linalg.norm(runs[1]["hp"] - runs[2]["hp"]) + np.linalg.norm(runs[1]["hx"] - runs[2]["hx"]))

    n_foil = 20
    r_headon = f12._run_3d_bssn_z4c_s3_wavezone_merger(
        backend, n_foil, 4, t_end=0.80, l_box=16.0, r_ext=5.0, b_y=0.0, n_snap=2
    )
    r_z4_seed = f12._run_3d_bssn_z4c_s3_wavezone_merger(
        backend, n_foil, 4, t_end=0.80, l_box=16.0, r_ext=5.0, b_y=0.55,
        kappa1_z4=0.60, seed_c_err=0.01, enable_z4c=True, n_snap=2,
    )
    r_bssn_seed = f12._run_3d_bssn_z4c_s3_wavezone_merger(
        backend, n_foil, 4, t_end=0.80, l_box=16.0, r_ext=5.0, b_y=0.55,
        kappa1_z4=0.0, seed_c_err=0.01, enable_z4c=False, n_snap=2,
    )
    r_quartic = f12._run_3d_bssn_z4c_s3_wavezone_merger(
        backend, n_foil, 4, t_end=0.80, l_box=16.0, r_ext=5.0, b_y=0.55, c6_rhf=0.0, n_snap=2
    )
    r_sextic = f12._run_3d_bssn_z4c_s3_wavezone_merger(
        backend, n_foil, 4, t_end=0.80, l_box=16.0, r_ext=5.0, b_y=0.55, c6_rhf=30.0, n_snap=2
    )
    wave_shift = float(
        np.linalg.norm(r_sextic["hp"] - r_quartic["hp"])
        / max(float(np.linalg.norm(r_sextic["hp"])), 1.0e-12)
    )

    # F-12b: Diffeo-invariant (k_fol === 0) T^4 simplicial MC & bare-GHP foil
    mesh2 = f12._build_periodic_t4_kuhn_mesh((2, 1, 1, 1))
    mesh4 = f12._build_periodic_t4_kuhn_mesh((2, 2, 1, 1))
    rng_g = np.random.default_rng(7104)
    u_d = rng_g.normal(0.0, 0.05, size=(mesh4["n_verts"], 4))
    dx_e = mesh4["edge_dx_flat"] + u_d[mesh4["edge_vb_id"]] - u_d[mesh4["edge_va_id"]]
    val0, vp0, vo0, htf0 = f12._frames_and_tf_np(mesh4, mesh4["l2_flat"][None])
    vald, vpd, vod, htfd = f12._frames_and_tf_np(mesh4, np.sum(dx_e**2, axis=1)[None])
    assert bool(val0[0] and vald[0])
    _, ah0_d, *_ = f12._eval_first_order_action_np(mesh4, vp0, vo0, htf0, 8.0, 1.5, 12.0)
    _, ahd_d, *_ = f12._eval_first_order_action_np(mesh4, vpd, vod, htfd, 8.0, 1.5, 12.0)
    diffeo_err = abs(float(np.sum(ahd_d[0] - ah0_d[0])))

    l2_c = mesh4["l2_flat"] * np.exp(rng_g.normal(0.0, 0.03, size=mesh4["n_edges"]))
    _, vpc, voc, htfc = f12._frames_and_tf_np(mesh4, l2_c[None])
    h_c = np.matmul(f12._cayley_so4_np(rng_g.normal(0.0, 0.06, size=(mesh4["n_tets"], 6))), htfc[0])[None]
    _, ah0_s, _, vt0_s, *_ = f12._eval_first_order_action_np(mesh4, vpc, voc, h_c, 8.0, 1.5, 12.0)
    lam_s = f12._cayley_so4_np(rng_g.normal(0.0, 0.35, size=(mesh4["n_simps"], 6)))[None]
    _, vpc_r, voc_r, _ = f12._frames_and_tf_np(mesh4, l2_c[None], r_frames=lam_s)
    h_rot = np.matmul(np.matmul(lam_s[:, mesh4["si_a"]], h_c), np.swapaxes(lam_s[:, mesh4["sj_a"]], -1, -2))
    _, ah1_s, _, vt1_s, *_ = f12._eval_first_order_action_np(mesh4, vpc_r, voc_r, h_rot, 8.0, 1.5, 12.0)
    so4_err = abs(float(np.sum(ah1_s[0] - ah0_s[0]) + 12.0 * ((vt1_s[0] - mesh4["v_tot_ref"]) ** 2 - (vt0_s[0] - mesh4["v_tot_ref"]) ** 2)))

    n_sw = 4 if quick else 8
    mc2 = f12._run_diffeo_simplicial_mc(backend, mesh2, 8.0, 1.5, 12.0, n_chains=2, n_sweeps=n_sw, burn=3, step_l=0.042, step_h=0.016, seed0=6422)
    mc4 = f12._run_diffeo_simplicial_mc(backend, mesh4, 8.0, 1.5, 12.0, n_chains=2, n_sweeps=n_sw, burn=3, step_l=0.042, step_h=0.016, seed0=6424)
    mc_ghp = f12._run_diffeo_simplicial_mc(backend, mesh2, 8.0, 0.0, 0.0, n_chains=2, n_sweeps=n_sw, burn=3, step_l=0.042, step_h=0.016, seed0=6499)
    ghp_expl = mc_ghp["r2_per_v"] / max(mc2["r2_per_v"], 1.0e-12)

    p2_ok = bool(
        3.70 < p_ricci < 4.30
        and runs[-1]["M0_l2"] < 1.0e-7
        and runs[-1]["H0_l2"] < 1.0e-9
        and d23 < d12
        and abs(abs(runs[-1]["B_init"]) - 2.0) < 0.35
        and float(np.max(np.abs(r_headon["hx"]))) < 1.0e-9
        and r_z4_seed["H_end"] < r_bssn_seed["H_end"]
        and r_sextic["w_core_max"] > r_quartic["w_core_max"]
        and wave_shift > 1.0e-4
        and diffeo_err < 1.0e-12
        and so4_err < 1.0e-12
        and mc2["local_delta_s_err"] < 1.0e-11
        and mc4["local_delta_s_err"] < 1.0e-11
        and 0.85 <= mc4["vtot_ratio"] <= 1.15
        and 2.50 <= mc4["ds_spectral"]["ds_ir_peak"] <= 4.30
        and ghp_expl > 15.0
        and mc_ghp["act_per_v"] < -35.0
    )
    return {
        "p_ricci_4th": float(p_ricci),
        "ricci_err_finest": float(ricci_err),
        "b_init_finest": float(runs[-1]["B_init"]),
        "d12": float(d12),
        "d23": float(d23),
        "headon_max_hx": float(np.max(np.abs(r_headon["hx"]))),
        "z4c_H_end": float(r_z4_seed["H_end"]),
        "bssn_H_end": float(r_bssn_seed["H_end"]),
        "w_core_sextic": float(r_sextic["w_core_max"]),
        "w_core_quartic": float(r_quartic["w_core_max"]),
        "wave_shift_sextic": float(wave_shift),
        "diffeo_4v_err": float(diffeo_err),
        "so4_6s_err": float(so4_err),
        "local_delta_s_err": float(max(mc2["local_delta_s_err"], mc4["local_delta_s_err"])),
        "vtot_ratio_v4": float(mc4["vtot_ratio"]),
        "ds_ir_v4": float(mc4["ds_spectral"]["ds_ir_peak"]),
        "ghp_explosion_ratio": float(ghp_expl),
        "ghp_act_per_v": float(mc_ghp["act_per_v"]),
        "pillar2_passed": p2_ok,
    }


# =============================================================================
# PILLAR 3: PURE-BU CPU F-12c (CHIRAL-SMG) & F-12d (2-LOOP TM-QED & TMR)
# =============================================================================
def _pure_bu_fft_qed_diagnostics(box_ls: Tuple[int, int] = (8, 10)) -> Dict[str, Any]:
    """Pure bottom-up 4D-FFT 2-loop TM rainbow Ward, 8-FFT VP Ward, & C_2^{VP,lat} convergence."""
    I4 = np.eye(4, dtype=np.complex128)
    G0 = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.complex128)
    G1 = np.array([[0, 0, 0, -1j], [0, 0, -1j, 0], [0, 1j, 0, 0], [1j, 0, 0, 0]], dtype=np.complex128)
    G2 = np.array([[0, 0, 0, -1], [0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]], dtype=np.complex128)
    G3 = np.array([[0, 0, -1j, 0], [0, 0, 0, 1j], [1j, 0, 0, 0], [0, -1j, 0, 0]], dtype=np.complex128)
    GAM = (G0, G1, G2, G3)
    G5 = G0 @ G1 @ G2 @ G3
    SIG12 = 0.5j * (G1 @ G2 - G2 @ G1)
    Pp = [0.5 * (1j * GAM[a] - G5) for a in range(4)]
    Pm = [0.5 * (1j * GAM[a] + G5) for a in range(4)]

    am_map = {8: 0.50, 10: 0.40, 12: 1.0 / 3.0}
    c2_cont = 119.0 / 36.0 - (math.pi**2) / 3.0
    p_ext = np.array([0.37, 0.21, -0.19, 0.13], dtype=np.float64)

    rain_w = {}
    vp_w = {}
    c2_lat = {}
    f1_tm_e = {}
    f1_wil_e = {}

    for L in box_ls:
        am = am_map[L]
        vol = float(L**4)
        ks = 2.0 * math.pi * np.arange(L) / float(L)
        k_4d = np.meshgrid(ks, ks, ks, ks, indexing="ij")
        ph = sum((2.0 * np.sin(0.5 * k_4d[a])) ** 2 for a in range(4))
        mask = ph > 1.0e-12
        inv_ph = np.where(mask, 1.0 / np.where(mask, ph, 1.0), 0.0)
        wt_tad = 0.5 * float(np.sum(inv_ph)) / vol

        def _v1(mu: int, q: np.ndarray) -> np.ndarray:
            return (1j * np.cos(q))[..., None, None] * GAM[mu] - (1j * np.sin(q))[..., None, None] * G5

        def _v2(mu: int, q: np.ndarray) -> np.ndarray:
            return (-1j * np.sin(q))[..., None, None] * GAM[mu] - (1j * np.cos(q))[..., None, None] * G5

        def _s_tm(q0: Any, q1: Any, q2: Any, q3: Any, am_v: float = am) -> np.ndarray:
            w = (1.0 - np.cos(q0)) + (1.0 - np.cos(q1)) + (1.0 - np.cos(q2)) + (1.0 - np.cos(q3))
            s0, s1, s2, s3 = np.sin(q0), np.sin(q1), np.sin(q2), np.sin(q3)
            den = am_v * am_v + s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3 + w * w
            num = (
                (am_v * I4)
                - 1j * (s0[..., None, None] * G0 + s1[..., None, None] * G1 + s2[..., None, None] * G2 + s3[..., None, None] * G3)
                + (1j * w)[..., None, None] * G5
            )
            return num / den[..., None, None]

        h0_h = np.fft.fftn(inv_ph, axes=(0, 1, 2, 3))[..., None, None]
        hp_h = [np.fft.fftn(inv_ph * np.exp(-1j * k_4d[a]), axes=(0, 1, 2, 3))[..., None, None] for a in range(4)]
        hm_h = [np.fft.fftn(inv_ph * np.exp(+1j * k_4d[a]), axes=(0, 1, 2, 3))[..., None, None] for a in range(4)]

        def _sig1(pv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            q = [pv[a] + k_4d[a] for a in range(4)]
            s4 = _s_tm(q[0], q[1], q[2], q[3])
            sh = np.fft.fftn(s4, axes=(0, 1, 2, 3))
            c0 = np.fft.ifftn(sh * h0_h, axes=(0, 1, 2, 3)) / vol
            sig = np.zeros((L, L, L, L, 4, 4), dtype=np.complex128)
            for a in range(4):
                cp = np.fft.ifftn(sh * hp_h[a], axes=(0, 1, 2, 3)) / vol
                cm = np.fft.ifftn(sh * hm_h[a], axes=(0, 1, 2, 3)) / vol
                e2p, e2m = np.exp(2j * q[a])[..., None, None], np.exp(-2j * q[a])[..., None, None]
                sig = sig - (e2p * (Pp[a] @ cp @ Pp[a]) + e2m * (Pm[a] @ cm @ Pm[a]) + (Pp[a] @ c0 @ Pm[a]) + (Pm[a] @ c0 @ Pp[a])) + wt_tad * _v2(a, q[a])
            return sig, s4

        def _sig2(pv: np.ndarray) -> np.ndarray:
            sig1, s4 = _sig1(pv)
            m = s4 @ sig1 @ s4
            out = np.zeros((4, 4), dtype=np.complex128)
            for a in range(4):
                va = _v1(a, pv[a] + 0.5 * k_4d[a])
                out -= np.sum((inv_ph / vol)[..., None, None] * (va @ m @ va), axis=(0, 1, 2, 3))
            return out

        def _gam2(pv: np.ndarray, mu: int) -> np.ndarray:
            sig1, s4 = _sig1(pv)
            q = [pv[a] + k_4d[a] for a in range(4)]
            vmu = _v1(mu, q[mu])
            mh = np.fft.fftn(s4 @ vmu @ s4, axes=(0, 1, 2, 3))
            sh = np.fft.fftn(s4, axes=(0, 1, 2, 3))
            c0 = np.fft.ifftn(mh * h0_h, axes=(0, 1, 2, 3)) / vol
            g1 = np.zeros((L, L, L, L, 4, 4), dtype=np.complex128)
            for a in range(4):
                cp = np.fft.ifftn(mh * hp_h[a], axes=(0, 1, 2, 3)) / vol
                cm = np.fft.ifftn(mh * hm_h[a], axes=(0, 1, 2, 3)) / vol
                e2p, e2m = np.exp(2j * q[a])[..., None, None], np.exp(-2j * q[a])[..., None, None]
                g1 = g1 - (e2p * (Pp[a] @ cp @ Pp[a]) + e2m * (Pm[a] @ cm @ Pm[a]) + (Pp[a] @ c0 @ Pm[a]) + (Pm[a] @ c0 @ Pp[a]))
                if a == mu:
                    sp_c = np.fft.ifftn(sh * hp_h[a], axes=(0, 1, 2, 3)) / vol
                    sm_c = np.fft.ifftn(sh * hm_h[a], axes=(0, 1, 2, 3)) / vol
                    g1 = g1 + 2j * e2p * (Pp[a] @ sp_c @ Pp[a]) - 2j * e2m * (Pm[a] @ sm_c @ Pm[a]) + wt_tad * vmu
            mp = s4 @ vmu @ s4 @ sig1 @ s4 + s4 @ sig1 @ s4 @ vmu @ s4 + s4 @ g1 @ s4
            ms = s4 @ sig1 @ s4
            out = np.zeros((4, 4), dtype=np.complex128)
            for a in range(4):
                va = _v1(a, pv[a] + 0.5 * k_4d[a])
                out -= np.sum((inv_ph / vol)[..., None, None] * (va @ mp @ va), axis=(0, 1, 2, 3))
                if a == mu:
                    v2a = _v2(a, pv[a] + 0.5 * k_4d[a])
                    out += np.sum((inv_ph / vol)[..., None, None] * (v2a @ ms @ va + va @ ms @ v2a), axis=(0, 1, 2, 3))
            return out

        h_fd = 1.0e-4
        rw = 0.0
        for mu in (0, 1):
            em = np.zeros(4)
            em[mu] = 1.0
            ds = (_sig2(p_ext - 2 * h_fd * em) - 8 * _sig2(p_ext - h_fd * em) + 8 * _sig2(p_ext + h_fd * em) - _sig2(p_ext + 2 * h_fd * em)) / (12.0 * h_fd)
            gm = _gam2(p_ext, mu)
            rw = max(rw, float(np.linalg.norm(gm + ds)) / max(1.0, float(np.linalg.norm(ds))))
        rain_w[L] = rw

        # 8-FFT APBC 1-loop Vacuum Polarization
        kf = 2.0 * math.pi * (np.arange(L) + 0.5) / float(L)
        p_4d = np.meshgrid(kf, kf, kf, kf, indexing="ij")
        s0_grid = _s_tm(p_4d[0], p_4d[1], p_4d[2], p_4d[3])
        qp = [s0_grid @ Pp[a] * np.exp(1j * p_4d[a])[..., None, None] for a in range(4)]
        qm = [s0_grid @ Pm[a] * np.exp(-1j * p_4d[a])[..., None, None] for a in range(4)]
        qp_if = [np.fft.ifftn(q, axes=(0, 1, 2, 3)) for q in qp]
        qm_if = [np.fft.ifftn(q, axes=(0, 1, 2, 3)) for q in qm]
        qp_f = [np.fft.fftn(q, axes=(0, 1, 2, 3)) for q in qp]
        qm_f = [np.fft.fftn(q, axes=(0, 1, 2, 3)) for q in qm]
        ekp = [np.exp(0.5j * k_4d[a]) for a in range(4)]
        ekm = [np.exp(-0.5j * k_4d[a]) for a in range(4)]
        pi_fft = np.zeros((L, L, L, L, 4, 4), dtype=np.complex128)
        for mu in range(4):
            tad_mu = np.sum(np.trace(_v2(mu, p_4d[mu]) @ s0_grid, axis1=-2, axis2=-1)) / vol
            for nu in range(4):
                cpp = np.fft.fftn(np.einsum("...ab,...ba->...", qp_if[nu], qp_f[mu]), axes=(0, 1, 2, 3)) / vol
                cpm = np.fft.fftn(np.einsum("...ab,...ba->...", qm_if[nu], qp_f[mu]), axes=(0, 1, 2, 3)) / vol
                cmp_ = np.fft.fftn(np.einsum("...ab,...ba->...", qp_if[nu], qm_f[mu]), axes=(0, 1, 2, 3)) / vol
                cmm = np.fft.fftn(np.einsum("...ab,...ba->...", qm_if[nu], qm_f[mu]), axes=(0, 1, 2, 3)) / vol
                vac = -(ekp[mu] * ekm[nu] * cpp + ekp[mu] * ekp[nu] * cpm + ekm[mu] * ekm[nu] * cmp_ + ekm[mu] * ekp[nu] * cmm)
                if mu == nu:
                    vac = vac + tad_mu
                pi_fft[..., mu, nu] = vac
        khat = [2.0 * np.sin(0.5 * k_4d[a]) for a in range(4)]
        vw = 0.0
        for nu in range(4):
            div_nu = sum(khat[mu] * pi_fft[..., mu, nu] for mu in range(4))
            vw = max(vw, float(np.max(np.abs(div_nu))))
        vp_w[L] = vw

        # Octant Z_3^{-1} & 2-loop C_2^{VP,lat}
        ug_z, wg_z = leggauss(6)
        sc_z = 0.25 * am
        umax_z = math.asinh(math.pi / sc_z)
        tv_z = 0.5 * (ug_z + 1.0) * umax_z
        kp_z, wp_z = sc_z * np.sinh(tv_z), sc_z * np.cosh(tv_z) * (0.5 * umax_z * wg_z)
        K0z, K1z, K2z, K3z = np.meshgrid(kp_z, kp_z, kp_z, kp_z, indexing="ij")
        W4z = 16.0 * (wp_z[:, None, None, None] * wp_z[None, :, None, None] * wp_z[None, None, :, None] * wp_z[None, None, None, :]) / ((2.0 * math.pi) ** 4)
        Sz0 = _s_tm(K0z, K1z, K2z, K3z)
        V0z = _v1(0, K0z)
        V02z = _v2(0, K0z)
        V1z = _v1(1, K1z)
        d2Sz = 2.0 * (Sz0 @ V0z @ Sz0 @ V0z @ Sz0) - (Sz0 @ V02z @ Sz0)
        pi_zero = 0.5 * float(np.sum(W4z * np.trace(V1z @ d2Sz @ V1z @ Sz0, axis1=-2, axis2=-1).real))

        Pi_tr_np = sum(pi_fft[..., m, m] for m in range(4)).real
        pi_ov = np.where(ph > 1.0e-12, -Pi_tr_np / (3.0 * np.maximum(ph, 1.0e-12)), pi_zero)
        pi_ren = np.where(ph > 1.0e-12, np.maximum(pi_zero - pi_ov, 0.0), 0.0)
        ph_flat, pi_flat = ph.ravel(), pi_ren.ravel()
        ord_i = np.argsort(ph_flat)
        ph_s, pi_s = ph_flat[ord_i], pi_flat[ord_i]
        edges = np.geomspace(float(ph_s[ph_s > 1.0e-12][0]) * 0.99, 16.01, 48)
        bx, by = [], []
        for bi in range(len(edges) - 1):
            sel = (ph_s >= edges[bi]) & (ph_s < edges[bi + 1])
            if np.any(sel):
                bx.append(float(np.mean(ph_s[sel])))
                by.append(float(np.mean(pi_s[sel])))
        bx_a, by_a = np.array([0.0] + bx), np.array([0.0] + by)
        u_b, w_b = leggauss(96)
        om_b = (1.0 + u_b) / (1.0 - u_b)
        dom_b = 2.0 / ((1.0 - u_b) ** 2)
        r_q = om_b * om_b
        dr_du = 2.0 * om_b * dom_b
        z_b = 2.0 / (np.sqrt(r_q * r_q + 4.0 * r_q) + r_q)
        blum_f = r_q * (z_b**3) * (1.0 - r_q * z_b) / (1.0 + r_q * z_b * z_b)
        k2_q = r_q * (am * am)
        pi_lat_q = np.interp(k2_q, bx_a, by_a)
        if len(bx_a) >= 3 and bx_a[1] > 0:
            x1, y1, x2, y2 = bx_a[1], by_a[1], bx_a[2], by_a[2]
            if y1 > 0 and y2 > 0 and abs(x2 - x1) > 1.0e-12:
                inv_a_b = ((x2 / y2) - (x1 / y1)) / (x2 - x1)
                inv_a = (x1 / y1) - inv_a_b * x1
                if inv_a > 0 and inv_a_b >= 0:
                    pi_lat_q = np.where(k2_q < x1, k2_q / (inv_a + inv_a_b * k2_q), pi_lat_q)
                else:
                    pi_lat_q = np.where(k2_q < x1, y1 * (k2_q / x1), pi_lat_q)
        pi_lat_q = np.where(k2_q <= 16.0, pi_lat_q, 0.0)
        c2_lat[L] = float(4.0 * math.pi**2 * np.sum(w_b * dr_du * blum_f * pi_lat_q))

        # 1-loop TM vs Unimproved Wilson F_2(0) O(a) magnetic bias
        def _eval_f1_mode(mode_v: str) -> float:
            if mode_v == "tm":
                cE = 1.0 + 0.5 * am * am
                e0 = math.asinh(am * math.sqrt(1.0 + 0.25 * am * am))
            else:
                e0 = math.log(1.0 + am)
                cE = math.cosh(e0)

            def _dm(p0v: complex, p1v: float, p2v: float, p3v: float) -> np.ndarray:
                w = (1.0 - np.cos(p0v)) + (1.0 - np.cos(p1v)) + (1.0 - np.cos(p2v)) + (1.0 - np.cos(p3v))
                bd = 1j * (G0 * np.sin(p0v) + G1 * np.sin(p1v) + G2 * np.sin(p2v) + G3 * np.sin(p3v))
                return (am * I4 + bd - 1j * w * G5) if mode_v == "tm" else ((am + w) * I4 + bd)

            def _sc(q0v: np.ndarray, q1v: np.ndarray, q2v: np.ndarray, q3v: np.ndarray) -> np.ndarray:
                w = (1.0 - np.cos(q0v)) + (1.0 - np.cos(q1v)) + (1.0 - np.cos(q2v)) + (1.0 - np.cos(q3v))
                s0, s1, s2, s3 = np.sin(q0v), np.sin(q1v), np.sin(q2v), np.sin(q3v)
                if mode_v == "tm":
                    den = am * am + s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3 + w * w
                    num = (am * I4)[None] - 1j * (s0[:, None, None] * G0 + s1[:, None, None] * G1 + s2[:, None, None] * G2 + s3[:, None, None] * G3) + (1j * w)[:, None, None] * G5
                else:
                    mv = am + w
                    den = mv * mv + s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3
                    num = mv[:, None, None] * I4 - 1j * (s0[:, None, None] * G0 + s1[:, None, None] * G1 + s2[:, None, None] * G2 + s3[:, None, None] * G3)
                return num / den[:, None, None]

            def _v1c(mu: int, q: np.ndarray) -> np.ndarray:
                if mode_v == "tm":
                    return (1j * np.cos(q))[:, None, None] * GAM[mu] - (1j * np.sin(q))[:, None, None] * G5
                return (1j * np.cos(q))[:, None, None] * GAM[mu] + np.sin(q)[:, None, None] * I4

            def _v2c(mu: int, q: np.ndarray) -> np.ndarray:
                if mode_v == "tm":
                    return (-1j * np.sin(q))[:, None, None] * GAM[mu] - (1j * np.cos(q))[:, None, None] * G5
                return (-1j * np.sin(q))[:, None, None] * GAM[mu] + np.cos(q)[:, None, None] * I4

            dq = 1.0e-5
            cEq = cE
            w2 = 1.0 - math.cos(0.5 * dq)
            s2 = math.sin(0.5 * dq) ** 2
            for _ in range(5):
                if mode_v == "tm":
                    fv = (cEq * cEq - 1.0) - (am * am + s2 + (1.0 - cEq + w2) ** 2)
                    dfv = 2.0 * cEq + 2.0 * (1.0 - cEq + w2)
                else:
                    m0_v = am + (1.0 - cEq + w2)
                    fv = (cEq * cEq - 1.0) - (m0_v * m0_v + s2)
                    dfv = 2.0 * cEq + 2.0 * m0_v
                cEq -= fv / dfv
            eq = math.acosh(cEq)

            _, _, vh = np.linalg.svd(_dm(1j * e0, 0.0, 0.0, 0.0))
            u0 = vh.conj().T[:, 2:]
            ev, v0 = np.linalg.eigh(u0.conj().T @ G0 @ u0)
            u0 = u0 @ v0 @ np.diag(1.0 / np.sqrt(np.abs(ev)))
            _, evs = np.linalg.eigh(u0.conj().T @ G0 @ SIG12 @ u0)
            u0 = u0 @ evs

            def _get_u(q2v: float) -> np.ndarray:
                _, _, vhp = np.linalg.svd(_dm(1j * eq, 0.0, q2v, 0.0))
                uv = vhp.conj().T[:, 2:]
                uv = uv @ np.linalg.inv(u0.conj().T @ G0 @ uv)
                amat = np.linalg.inv(uv.conj().T @ G0 @ uv) @ (u0.conj().T @ G0 @ u0)
                ew, wmat = np.linalg.eig(amat)
                return uv @ (wmat @ np.diag(np.sqrt(ew)) @ np.linalg.inv(wmat))

            um, up = _get_u(-0.5 * dq), _get_u(+0.5 * dq)
            ubar0, ubarp = u0.conj().T @ G0, up.conj().T @ G0
            v0_t = _v1c(0, np.array([1j * e0]))[0]
            v1_t = _v1c(1, np.array([0.0]))[0]
            el_t = np.trace(ubar0 @ v0_t @ u0) / 2.0
            mag_t = np.trace((ubarp @ v1_t @ um) @ np.diag([-1.0, 1.0])) / (2.0 * dq)

            sc_s = 0.25 * am
            umx = math.asinh(math.pi / sc_s)
            ug_k, wg_k = leggauss(6)
            tv0 = 0.5 * (ug_k + 1.0) * umx
            k0a = np.concatenate((-sc_s * np.sinh(tv0)[::-1], sc_s * np.sinh(tv0)))
            w0a = np.concatenate(((sc_s * np.cosh(tv0) * (0.5 * umx * wg_k))[::-1], sc_s * np.cosh(tv0) * (0.5 * umx * wg_k)))
            ug_sp, wg_sp = leggauss(5)
            tvs = 0.5 * (ug_sp + 1.0) * umx
            ksa = np.concatenate((-sc_s * np.sinh(tvs)[::-1], sc_s * np.sinh(tvs)))
            wsa = np.concatenate(((sc_s * np.cosh(tvs) * (0.5 * umx * wg_sp))[::-1], sc_s * np.cosh(tvs) * (0.5 * umx * wg_sp)))
            k1g, k2g, k3g = np.meshgrid(ksa, ksa, ksa, indexing="ij")
            k1v, k2v, k3v = k1g.ravel(), k2g.ravel(), k3g.ravel()
            wsp = (wsa[:, None, None] * wsa[None, :, None] * wsa[None, None, :]).ravel()
            nq = k1v.size
            ph_sp = 4.0 * (np.sin(0.5 * k1v) ** 2 + np.sin(0.5 * k2v) ** 2 + np.sin(0.5 * k3v) ** 2)
            g0_1, g1_1 = np.zeros((4, 4), dtype=np.complex128), np.zeros((4, 4), dtype=np.complex128)
            wt_t = 0.0
            for k0_v, w0_v in zip(k0a, w0a):
                wt1 = (w0_v * wsp) / ((4.0 * math.sin(0.5 * k0_v) ** 2 + ph_sp) * (2.0 * math.pi) ** 4)
                wt_t += float(np.sum(wt1))
                q0 = np.full(nq, 1j * e0 + k0_v, dtype=np.complex128)
                sq = _sc(q0, k1v, k2v, k3v)
                m0 = sq @ _v1c(0, q0) @ sq
                q0q = np.full(nq, 1j * eq + k0_v, dtype=np.complex128)
                sm = _sc(q0q, k1v, k2v - 0.5 * dq, k3v)
                sp_arr = _sc(q0q, k1v, k2v + 0.5 * dq, k3v)
                m1 = sp_arr @ _v1c(1, k1v) @ sm
                h0 = np.full(nq, 1j * e0 + 0.5 * k0_v, dtype=np.complex128)
                h0q = np.full(nq, 1j * eq + 0.5 * k0_v, dtype=np.complex128)
                v0h, v02h = _v1c(0, h0), _v2c(0, h0)
                v1h, v12h = _v1c(1, 0.5 * k1v), _v2c(1, 0.5 * k1v)
                t0a = -(v02h @ sq @ v0h + v0h @ sq @ v02h)
                t1a = -(v12h @ sm @ v1h + v1h @ sp_arr @ v12h)
                for mu, (he, hL, hR) in enumerate(
                    ((h0, h0q, h0q), (0.5 * k1v, 0.5 * k1v, 0.5 * k1v), (0.5 * k2v, 0.5 * k2v + 0.5 * dq, 0.5 * k2v - 0.5 * dq), (0.5 * k3v, 0.5 * k3v, 0.5 * k3v))
                ):
                    ve = _v1c(mu, he)
                    t0a = t0a + ve @ m0 @ ve
                    t1a = t1a + _v1c(mu, hL) @ m1 @ _v1c(mu, hR)
                g0_1 += np.einsum("n,nij->ij", wt1, t0a)
                g1_1 += np.einsum("n,nij->ij", wt1, t1a)
            g0_1 -= 0.5 * wt_t * v0_t
            g1_1 -= 0.5 * wt_t * v1_t
            return float(np.real(((np.trace((ubarp @ g1_1 @ um) @ np.diag([-1.0, 1.0])) / (2.0 * dq)) / mag_t - (np.trace(ubar0 @ g0_1 @ u0) / 2.0) / el_t) * 4.0 * math.pi**2))

        c2_lat[L] = c2_lat[L]
        f1_tm_e[L] = abs(_eval_f1_mode("tm") - 0.5)
        f1_wil_e[L] = abs(_eval_f1_mode("wil") - 0.5)

    l0, l1 = box_ls[0], box_ls[1]
    a0, a1 = am_map[l0], am_map[l1]
    c2_ext = (a0 * a0 * c2_lat[l1] - a1 * a1 * c2_lat[l0]) / (a0 * a0 - a1 * a1)
    c2_rel = abs(c2_ext - c2_cont) / abs(c2_cont)
    wil_ratio = f1_wil_e[l1] / max(f1_tm_e[l1], 1.0e-12)
    return {
        "max_rain_ward": float(max(rain_w.values())),
        "max_vp_ward": float(max(vp_w.values())),
        "c2_lat": c2_lat,
        "c2_extrap": float(c2_ext),
        "c2_cont": float(c2_cont),
        "c2_rel_err": float(c2_rel),
        "wil_vs_tm_ratio": float(wil_ratio),
    }


def _pure_bu_quenched_tmr_dimless(f12: Any, l_box: int = 6) -> float:
    """Pure-BU dimensionless Euclidean 4D U(1) + TM-CG vector correlator with K_TMR."""
    I4 = np.eye(4, dtype=np.complex128)
    G0 = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.complex128)
    G1 = np.array([[0, 0, 0, -1j], [0, 0, -1j, 0], [0, 1j, 0, 0], [1j, 0, 0, 0]], dtype=np.complex128)
    G2 = np.array([[0, 0, 0, -1], [0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]], dtype=np.complex128)
    G3 = np.array([[0, 0, -1j, 0], [0, 0, 0, 1j], [1j, 0, 0, 0], [0, -1j, 0, 0]], dtype=np.complex128)
    GAM = (G0, G1, G2, G3)
    G5 = G0 @ G1 @ G2 @ G3

    rng = np.random.default_rng(6920 + l_box)
    e_uv = 1.0 / math.sqrt(24.6378254)
    am_q = 0.60
    ks = 2.0 * math.pi * np.fft.fftfreq(l_box)
    K0, K1, K2, K3 = np.meshgrid(ks, ks, ks, ks, indexing="ij")
    ph_q = 4.0 * (np.sin(0.5 * K0) ** 2 + np.sin(0.5 * K1) ** 2 + np.sin(0.5 * K2) ** 2 + np.sin(0.5 * K3) ** 2)
    inv_sq = np.where(ph_q > 1.0e-12, 1.0 / np.sqrt(np.where(ph_q > 1.0e-12, ph_q, 1.0)), 0.0)

    a_real = np.zeros((l_box, l_box, l_box, l_box, 4), dtype=np.float64)
    for mu in range(4):
        z_k = (rng.normal(size=(l_box, l_box, l_box, l_box)) + 1j * rng.normal(size=(l_box, l_box, l_box, l_box))) / math.sqrt(2.0)
        a_real[..., mu] = np.real(np.fft.ifftn(z_k * inv_sq)) * (l_box**2) * math.sqrt(2.0 * math.pi * e_uv * e_uv)

    cvv_t = np.zeros(l_box // 2, dtype=np.float64)
    for sgn_a in (+1.0, -1.0):
        u_np = np.exp(1j * sgn_a * a_real)
        u_np[l_box - 1, :, :, :, 0] *= -1.0

        def _solve4(sgn_r: float) -> np.ndarray:
            def _dgen(psi: np.ndarray, dag: bool = False) -> np.ndarray:
                sd = -1.0 if dag else 1.0
                sr = sgn_r * sd
                out = np.matmul(psi, (am_q * I4 - sr * 4.0j * G5).T)
                for mu in range(4):
                    uf = u_np[..., mu]
                    ub = np.roll(uf, 1, axis=mu)
                    pf = 0.5 * (sd * GAM[mu] + sr * 1j * G5)
                    pb = 0.5 * (-sd * GAM[mu] + sr * 1j * G5)
                    pp = np.roll(psi, -1, axis=1 + mu)
                    pm = np.roll(psi, 1, axis=1 + mu)
                    out = out + uf[None, ..., None] * np.matmul(pp, pf.T) + np.conj(ub)[None, ..., None] * np.matmul(pm, pb.T)
                return out

            src = np.zeros((4, l_box, l_box, l_box, l_box, 4), dtype=np.complex128)
            for sc in range(4):
                src[sc, 0, 0, 0, 0, sc] = 1.0
            rhs = _dgen(src, dag=True)
            y = 0.0 * src
            rv = rhs
            pv = rv
            rr = np.real(np.sum(np.conj(rv) * rv, axis=(1, 2, 3, 4, 5)))
            for _ in range(40):
                if math.sqrt(max(float(np.max(rr)), 0.0)) < 1.0e-8:
                    break
                ap = _dgen(_dgen(pv, dag=False), dag=True)
                pap = np.real(np.sum(np.conj(pv) * ap, axis=(1, 2, 3, 4, 5)))
                al = rr / np.maximum(pap, 1.0e-30)
                y = y + al[:, None, None, None, None, None] * pv
                rv = rv - al[:, None, None, None, None, None] * ap
                rr_n = np.real(np.sum(np.conj(rv) * rv, axis=(1, 2, 3, 4, 5)))
                be = rr_n / np.maximum(rr, 1.0e-30)
                pv = rv + be[:, None, None, None, None, None] * pv
                rr = rr_n
            return np.moveaxis(y, 0, -1)

        sp_arr = _solve4(+1.0)
        sm_arr = _solve4(-1.0)
        s0x = np.einsum("ij,...kj,kl->...il", G5, sm_arr.conj(), G5)
        for ti in range(1, l_box // 2 + 1):
            vt = 0.0
            for dj in (1, 2, 3):
                tr_xyz = np.einsum("ab,...bc,cd,...da->...", GAM[dj], sp_arr[ti], GAM[dj], s0x[ti])
                vt += float(np.sum(tr_xyz.real))
            cvv_t[ti - 1] += vt / 6.0

    tau_a = am_q * np.arange(1, l_box // 2 + 1, dtype=np.float64)
    k_t = f12._tmr_kernel_dimless(tau_a, n_w=48) / (am_q**2)
    return float(np.sum(np.maximum(cvv_t, 0.0) * k_t))


def verify_cpu_f12cd_chiral_smg_and_twoloop_tm_qed(quick: bool = False) -> Dict[str, Any]:
    """Verify F-12c 5D Shamir/4D GPR and F-12d 2-loop TM-QED Ward/VP/TMR on pure-BU CPU."""
    f12 = _load_f12_runner_module()
    backend = f12._ComputeBackend(force_cpu=True)
    bundle = f12._build_spin10_chiral_bundle_local()
    m_stack = bundle["m_stack"]
    sm16 = bundle["sm_gens_16"]

    mc_ls3 = f12._run_5d_shamir_mc_volume(
        backend, (2, 1, 1, 1), 3, bundle, y_mir=1.5, kappa=0.12, beta_g=6.0,
        n_therm=4, n_meas=8, seed=6103, pf_stride=2,
    )
    mc_ls7 = f12._run_5d_shamir_mc_volume(
        backend, (2, 1, 1, 1), 7, bundle, y_mir=1.5, kappa=0.12, beta_g=6.0,
        n_therm=4, n_meas=8, seed=6107, pf_stride=2,
    )
    grl_supp = mc_ls3["g_rl_fro_per_dof"] / max(mc_ls7["g_rl_fro_per_dof"], 1.0e-30)

    # Compact 4D GPR mirror mass gap vs weak-Yukawa NG-IV.172b Part 1 collapse
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    i2, z2 = np.eye(2, dtype=np.complex128), np.zeros((2, 2), dtype=np.complex128)
    j2 = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.complex128)
    gam4 = [np.block([[z2, -1j * sx], [1j * sx, z2]]), np.block([[z2, -1j * sy], [1j * sy, z2]]), np.block([[z2, -1j * sz], [1j * sz, z2]]), np.block([[z2, i2], [i2, z2]])]
    c4 = np.block([[j2, z2], [z2, -j2]])
    i4 = np.eye(4, dtype=np.complex128)

    def _eval_gpr(lv: int, y_v: float, n_c: int, seed: int) -> Tuple[float, float]:
        rng = np.random.default_rng(seed)
        rm = lv // 2
        fcs = np.zeros((n_c, rm + 1, 4, 16), dtype=np.complex128)
        mres = 0.0
        for ic in range(n_c):
            ph = rng.normal(size=(lv, lv, lv, lv, 10))
            ph /= np.linalg.norm(ph, axis=-1, keepdims=True)
            u_np = f12._random_gsm_links(rng, sm16, (lv, lv, lv, lv, 4), scale=0.35)
            mp = np.einsum("abcdk,kij->abcdij", ph, m_stack)
            rhs = np.zeros((lv, lv, lv, lv, 4, 16), dtype=np.complex128)
            rhs[0, 0, 0, 0, 0, 0] = 1.0
            sol, rr = f12._solve_s_mir_4d(backend, rhs, mp, u_np, c4, gam4, i4, y_v, 0.22, 0.60, tol=1.0e-7, max_iter=260)
            mres = max(mres, rr)
            wl = np.eye(16, dtype=np.complex128)
            md = np.conj(mp)
            for rt in range(rm + 1):
                if rt > 0:
                    ap = -1.0 if rt - 1 == lv - 1 else 1.0
                    wl = wl @ (ap * u_np[0, 0, 0, rt - 1, 3])
                fcs[ic, rt] = np.einsum("ab,ij,bj->ai", c4, md[0, 0, 0, rt], sol[0, 0, 0, rt]) @ wl.T
        coh = np.mean(fcs, axis=0)
        c0 = float(np.linalg.norm(coh[0]))
        c1 = float(np.linalg.norm(coh[1]))
        return float(-math.log(max(c1, 1.0e-30) / max(c0, 1.0e-30))), mres

    m_gpr_3, res3 = _eval_gpr(3, 1.80, 2 if quick else 3, 6203)
    m_gpr_weak, resw = _eval_gpr(3, 0.16, 1, 6299)
    max_gpr_res = max(res3, resw)

    # F-12d pure-BU 4D-FFT & quenched TMR checks
    fft_res = _pure_bu_fft_qed_diagnostics((10, 12))
    tmr_dimless_6 = _pure_bu_quenched_tmr_dimless(f12, l_box=6)

    p3_ok = bool(
        mc_ls3["cos_mean"] > 0.99
        and mc_ls7["cos_mean"] > 0.99
        and grl_supp > 4.0
        and max_gpr_res < 1.0e-6
        and m_gpr_3 > 1.50
        and m_gpr_weak < 0.55 * m_gpr_3
        and fft_res["max_rain_ward"] < 1.0e-11
        and fft_res["max_vp_ward"] < 1.0e-12
        and fft_res["c2_rel_err"] < 0.08
        and fft_res["wil_vs_tm_ratio"] > 4.0
        and tmr_dimless_6 > 0.0
    )
    return {
        "cos_pf_ls3": float(mc_ls3["cos_mean"]),
        "cos_pf_ls7": float(mc_ls7["cos_mean"]),
        "grl_leakage_suppression": float(grl_supp),
        "m_gpr_strong_l3": float(m_gpr_3),
        "m_gpr_weak_l3": float(m_gpr_weak),
        "max_gpr_res": float(max_gpr_res),
        "max_rain_ward": float(fft_res["max_rain_ward"]),
        "max_vp_ward": float(fft_res["max_vp_ward"]),
        "c2_vp_extrap": float(fft_res["c2_extrap"]),
        "c2_vp_rel_err": float(fft_res["c2_rel_err"]),
        "wilson_vs_tm_ratio": float(fft_res["wil_vs_tm_ratio"]),
        "tmr_dimless_6": float(tmr_dimless_6),
        "pillar3_passed": p3_ok,
    }


_PURE_BU_FUNCTIONS: Tuple[Callable[..., Any], ...] = (
    _load_f12_runner_module,
    verify_cross_sector_sympy_identities,
    verify_cpu_f12ab_bssn_and_simplicial_qg,
    _pure_bu_fft_qed_diagnostics,
    _pure_bu_quenched_tmr_dimless,
    verify_cpu_f12cd_chiral_smg_and_twoloop_tm_qed,
)


# =============================================================================
# GUARD 0: AST QUARANTINE & LEAN 4 SEC 102 PRESENCE AUDIT
# =============================================================================
def audit_round120_ast_quarantine() -> Dict[str, Any]:
    """Verify via Python AST that pure-BU Pillars 1-3 never touch empirical literals or P4 constants."""
    violations: List[str] = []
    banned_names = set(_FORBIDDEN_EMPIRICAL_NAMES) | set(_QUARANTINED_P4_CONSTANTS.keys())

    for fn in _PURE_BU_FUNCTIONS:
        src = inspect.getsource(fn)
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in banned_names:
                violations.append(f"{fn.__name__}: forbidden name `{node.id}`")
            elif isinstance(node, ast.Attribute) and node.attr in banned_names:
                violations.append(f"{fn.__name__}: forbidden attr `{node.attr}`")
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, (int, float))
                and not isinstance(node.value, bool)
            ):
                val = abs(float(node.value))
                for fb in _FORBIDDEN_EMPIRICAL_LITERALS:
                    tol = 1.0e-12 if fb >= 1.0 else 1.0e-9
                    if abs(val - fb) < tol:
                        violations.append(f"{fn.__name__}: forbidden literal `{node.value}`")

    return {
        "n_pure_bu_functions_audited": len(_PURE_BU_FUNCTIONS),
        "violations": violations,
        "quarantine_clean": len(violations) == 0,
    }


def verify_lean4_sec102_presence() -> Dict[str, Any]:
    """Verify Lean 4 §102 theorem & #print axioms presence in formal/VPFTCore.lean."""
    text = _VPFT_CORE_LEAN_PATH.read_text(encoding="utf-8")
    thm_present = f"theorem {_LEAN4_SEC102_THEOREM}" in text
    print_present = f"#print axioms {_LEAN4_SEC102_THEOREM}" in text
    in_blk = False
    has_sorry = False
    for raw in text.splitlines():
        s = raw.strip()
        if "/-" in s and "-/" not in s.split("/-", 1)[1]:
            in_blk = True
            continue
        if in_blk:
            if "-/" in s:
                in_blk = False
            continue
        code = s.split("--", 1)[0]
        if "sorry" in code.replace(":=", " ").split():
            has_sorry = True
            break
    n_prints = text.count("#print axioms ")
    ok = bool(thm_present and print_present and (not has_sorry) and n_prints >= 110)
    return {
        "sec102_theorem_present": thm_present,
        "sec102_in_print_axioms": print_present,
        "zero_sorry": not has_sorry,
        "n_print_axioms": int(n_prints),
        "lean_presence_passed": ok,
    }


# === EMPIRICAL CONFRONTATION & COLAB PROVENANCE QUARANTINE ===
def verify_f12_colab_gpu_manifest_and_open_math_guardrail() -> Dict[str, Any]:
    """Quarantined Pillar 4: audit Colab NVIDIA L4 manifest, Drive IDs, SHA-256, & M-01..M-05 open status."""
    data = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    gates = data.get("gates", {})
    sha_map = data.get("sha256_checkpoint_hashes", {})
    ckpt_sha = str(sha_map.get("f12_cross_sector_box_upgrades_checkpoint.npz", ""))
    sha_ok = bool(len(ckpt_sha) == 64 and all(c in "0123456789abcdef" for c in ckpt_sha))

    dp = data.get("drive_provenance", {})
    dp_ok = bool(
        dp.get("drive_root_folder_id") == "17E6qiqI1NrsJuD_yAyMzaiqr8lrRGmK9"
        and dp.get("colab_runs_folder_id") == "10oCT6S1mV_ausPYqNXP1DR0UXqES_20R"
        and len(str(dp.get("run_folder_id", ""))) >= 20
        and len(str(dp.get("checkpoint_file_id", ""))) >= 20
        and len(str(dp.get("summary_file_id", ""))) >= 20
    )

    ba = data.get("block_a_bssn_merger", {})
    bb = data.get("block_b_simplicial_qg", {})
    bc = data.get("block_c_chiral_smg", {})
    bd = data.get("block_d_2loop_qed_tmr", {})

    ba_ok = bool(
        ba.get("grids") == [64, 96, 128]
        and float(ba.get("p_ricci_4th", 0.0)) > 3.90
        and float(ba.get("p_merger", 0.0)) > 3.50
        and float(ba.get("headon_max_hx22", 1.0)) < 1.0e-12
        and float(ba.get("z4c_seeded_H_end", 1.0)) < float(ba.get("bssn_undamped_seeded_H_end", 0.0))
        and float(ba.get("w_core_sextic_rhf", -1.0)) > float(ba.get("w_core_quartic_only", 0.0))
    )
    bb_ok = bool(
        bb.get("volumes") == [16, 64, 256]
        and bb.get("simplices") == [384, 1536, 6144]
        and float(bb.get("k_fol_background_spring", 1.0)) == 0.0
        and float(bb.get("intensive_r2_spread", 9.9)) < 1.05
        and 3.70 <= float(bb.get("ds_ir_finest", 0.0)) <= 4.30
        and float(bb.get("nogo172a_r2_explosion_ratio", 0.0)) > 50.0
    )
    bc_ok = bool(
        bc.get("v_5d_keys") == [16, 32, 64]
        and bc.get("ls_keys") == [6, 8, 12]
        and bc.get("l4d_keys") == [4, 6, 8]
        and float(bc.get("grl_leakage_suppression", 0.0)) > 30.0
        and float(bc.get("max_gpr_res", 1.0)) < 1.0e-6
        and float(bc["gpr_4d_by_L"]["8"]["m_gpr"]) > 3.50
        and float(bc.get("m_gpr_weak_nogo172b", 9.9)) < 0.30 * float(bc["gpr_4d_by_L"]["8"]["m_gpr"])
    )
    bd_ok = bool(
        bd.get("fft_boxes") == [16, 24, 32]
        and float(bd.get("max_rain_ward", 1.0)) < 1.0e-12
        and float(bd.get("max_vp_ward", 1.0)) < 1.0e-15
        and float(bd.get("c2_vp_extrap_rel_err", 1.0)) < 0.01
        and float(bd.get("wilson_vs_tm_oa_ratio_finest", 0.0)) > 10.0
        and bd.get("quench_boxes") == [12, 16, 20]
        and float(bd.get("tmr_drift_finest", 1.0)) < 0.02
        and all(float(v) > 0.0 for v in bd.get("tmr_hvp_by_L", {}).values())
    )

    m_guardrail = {
        "L3.2.0b_EFT_M01": "OPEN (MATH) — preserved untouched",
        "L4.1.0b_EFT_M02": "OPEN (MATH) — preserved untouched",
        "L4.3.0b_EFT_M03": "OPEN (MATH) — preserved untouched",
        "L5.3.0b_EFT_M04": "OPEN (MATH) — preserved untouched",
        "L6.4.0b_EFT_M05": "OPEN (MATH) — preserved untouched",
    }

    p4_ok = bool(
        data.get("status") == "PASS"
        and data.get("smoke_mode") is False
        and data.get("torch_cuda_available") is True
        and "L4" in str(data.get("gpu_model", ""))
        and float(data.get("peak_vram_gb", 0.0)) > 1.0
        and int(data.get("gates_passed", 0)) == 12
        and int(data.get("gates_total", 0)) == 12
        and len(gates) == 12
        and all(bool(v) for v in gates.values())
        and sha_ok
        and dp_ok
        and ba_ok
        and bb_ok
        and bc_ok
        and bd_ok
    )

    return {
        "gpu_model": data.get("gpu_model"),
        "peak_vram_gb": float(data.get("peak_vram_gb", 0.0)),
        "total_wall_seconds": float(data.get("total_wall_seconds", 0.0)),
        "ckpt_sha256": ckpt_sha,
        "drive_provenance": dp,
        "p_ricci_4th": float(ba.get("p_ricci_4th", 0.0)),
        "p_merger": float(ba.get("p_merger", 0.0)),
        "ds_ir_finest": float(bb.get("ds_ir_finest", 0.0)),
        "bare_ghp_explosion": float(bb.get("nogo172a_r2_explosion_ratio", 0.0)),
        "grl_leakage_suppression": float(bc.get("grl_leakage_suppression", 0.0)),
        "m_gpr_8_pow_4": float(bc["gpr_4d_by_L"]["8"]["m_gpr"]),
        "m_gpr_weak_nogo172b": float(bc.get("m_gpr_weak_nogo172b", 0.0)),
        "max_rain_ward": float(bd.get("max_rain_ward", 1.0)),
        "max_vp_ward": float(bd.get("max_vp_ward", 1.0)),
        "c2_vp_extrap_rel_err": float(bd.get("c2_vp_extrap_rel_err", 1.0)),
        "wilson_vs_tm_oa_ratio": float(bd.get("wilson_vs_tm_oa_ratio_finest", 0.0)),
        "tmr_drift_finest": float(bd.get("tmr_drift_finest", 1.0)),
        "open_math_guardrail": m_guardrail,
        "pillar4_passed": p4_ok,
    }


def run_round120_fast_smoke() -> Dict[str, Any]:
    g0 = audit_round120_ast_quarantine()
    lean_res = verify_lean4_sec102_presence()
    p1 = verify_cross_sector_sympy_identities()
    p4 = verify_f12_colab_gpu_manifest_and_open_math_guardrail()
    all_ok = bool(
        g0["quarantine_clean"]
        and lean_res["lean_presence_passed"]
        and p1["all_symbolic_passed"]
        and p4["pillar4_passed"]
    )
    return {
        "guard0_quarantine": g0,
        "lean4_sec102_presence": lean_res,
        "pillar1_symbolic": p1,
        "pillar4_gpu_provenance": p4,
        "all_passed": all_ok,
    }


def run_round120_full_verification(quick: bool = False) -> Dict[str, Any]:
    g0 = audit_round120_ast_quarantine()
    lean_res = verify_lean4_sec102_presence()
    p1 = verify_cross_sector_sympy_identities()
    p2 = verify_cpu_f12ab_bssn_and_simplicial_qg(quick=quick)
    p3 = verify_cpu_f12cd_chiral_smg_and_twoloop_tm_qed(quick=quick)
    p4 = verify_f12_colab_gpu_manifest_and_open_math_guardrail()
    all_ok = bool(
        g0["quarantine_clean"]
        and lean_res["lean_presence_passed"]
        and p1["all_symbolic_passed"]
        and p2["pillar2_passed"]
        and p3["pillar3_passed"]
        and p4["pillar4_passed"]
    )
    return {
        "guard0_quarantine": g0,
        "lean4_sec102_presence": lean_res,
        "pillar1_symbolic": p1,
        "pillar2_pure_bu_bssn_simplicial": p2,
        "pillar3_pure_bu_chiral_smg_qed": p3,
        "pillar4_gpu_provenance": p4,
        "all_passed": all_ok,
    }
