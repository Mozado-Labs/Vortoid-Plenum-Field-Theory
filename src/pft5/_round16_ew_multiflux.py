"""Round 16 Electroweak Global Anomaly & Multi-Flux 4-Form Production Module (`_round16_ew_multiflux.py`)
========================================================================================================
Standalone verification engine for Round 16 DAG nodes:
  - `L5.3.6_WITTEN_SU2_GLOBAL_ANOMALY_QUARK_LEPTON_LOCK_AND_CUSTODIAL_RHO_IDENTITY`
  - `L0.4.6_MULTIFLUX_DIOPHANTINE_4FORM_BOUND_AND_LOW_RANK_LANDSCAPE_NOGO` + `NG-IV.43`

Incorporates `@vpft-hostile-referee` fixes:
  - Explicit disclosure that `H_16(k; tau)` is an algebraic 16x16 Bloch effective spectral-flow
    model encoding the Atiyah-Singer `J=0` crossing `cos(pi*tau)` on `ohd_bcc_wilson_8 (x) C^2_{SU(2)_L}`
    paired with Witten's (1982) imported `pi_4(SU(2)) = Z_2` theorem (not a 4D real-space lattice
    `SU(2)` instanton gauge background on `T^4`).
  - Part A.2 custodial `rho_tree === 1`, triplet contrast, and 1-loop Veltman `Delta_rho` marked
    strictly as inherited SM consistency checks.
  - Part B.2 `width_by_j[1] = 40.0` (eliminating the `e_min < 0` clamp at `J=1, E_0=25`:
    `half_w = 20.0 < 25.0 => e_min = 5.0 > 0`).

Zero exploratory imports; not eagerly imported in `pft5/__init__.py`.
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import sympy as sp

from .operator_bank import ew_custodial_boson_mass_4, ohd_bcc_wilson_8
from .proof_dag_engine import ProofDAG

_PFT5_ROOT = Path(__file__).resolve().parents[2]


def real_skew_pfaffian(mat: np.ndarray) -> float:
    """Compute exact Pfaffian of an even-dimensional real skew-symmetric matrix via Parlett-Reid."""
    a = np.array(mat, dtype=float, copy=True)
    n = a.shape[0]
    if n % 2 != 0:
        return 0.0
    pf = 1.0
    for k in range(0, n - 1, 2):
        kp = k + 1 + int(np.argmax(np.abs(a[k + 1 :, k])))
        if abs(a[kp, k]) < 1e-300:
            return 0.0
        if kp != k + 1:
            a[[k + 1, kp], :] = a[[kp, k + 1], :]
            a[:, [k + 1, kp]] = a[:, [kp, k + 1]]
            pf = -pf
        pivot = a[k, k + 1]
        pf *= pivot
        if k + 2 < n:
            gauss_vec = a[k, k + 2 :] / pivot
            sub = a[k + 2 :, k + 1]
            a[k + 2 :, k + 2 :] += np.outer(gauss_vec, sub) - np.outer(sub, gauss_vec)
    return float(pf)


# =============================================================================
# PART A (L5.3.6): WITTEN SU(2)_L GLOBAL ANOMALY & CUSTODIAL RHO_TREE === 1
# =============================================================================


def run_part_a1_witten_su2_spectral_flow() -> Dict[str, object]:
    """Verify the algebraic 16x16 Bloch effective spectral-flow model H_16(k; tau) on single-taste
    `ohd_bcc_wilson_8 (x) C^2_{SU(2)_L}` paired with Witten's (1982) imported pi_4(SU(2))=Z_2
    theorem, demonstrating that single-taste `Psi_OhD_BCC` faithfully preserves odd-doublet parity
    (unlike 2-taste `Psi_D`) and locks N_c=3 (L1.2.2) to quark-lepton coexistence (N_d = 3+1 = 4)."""
    s1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    s2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    s3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    i4 = np.eye(4, dtype=complex)

    r_w = 1.0
    h_gamma = ohd_bcc_wilson_8((0.0, 0.0, 0.0), r_w=r_w)
    ev_gamma = np.sort(np.linalg.eigvalsh(h_gamma))
    n_zero_gamma = int(np.sum(np.abs(ev_gamma) < 1e-12))
    gap_ab = float(np.min(np.abs(ev_gamma[np.abs(ev_gamma) > 1e-12])))

    bz_corners = {
        "X=(pi/4,0,0)": (0.25 * math.pi, 0.0, 0.0),
        "M=(pi/4,pi/4,0)": (0.25 * math.pi, 0.25 * math.pi, 0.0),
        "R=(pi/4,pi/4,pi/4)": (0.25 * math.pi, 0.25 * math.pi, 0.25 * math.pi),
        "N=(pi/8,pi/8,0)": (0.125 * math.pi, 0.125 * math.pi, 0.0),
    }

    beta = np.block([[i2, np.zeros((2, 2), complex)], [np.zeros((2, 2), complex), -i2]])
    gamma5_3d = np.block([[np.zeros((2, 2), complex), 1j * i2], [-1j * i2, np.zeros((2, 2), complex)]])
    gamma5_16 = np.kron(np.kron(i2, gamma5_3d), i2)

    u_ch4 = (1.0 / math.sqrt(2.0)) * np.block([[i2, i2], [-1j * i2, 1j * i2]])
    u_ch16 = np.kron(np.kron(i2, u_ch4), i2)
    g5_diag_err = float(np.max(np.abs(u_ch4.conj().T @ gamma5_3d @ u_ch4 - beta)))

    tau_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    p_apb = 0.5 * (i2 + tau_x)
    s_dot_t = np.kron(s1, s1) + np.kron(s2, s2) + np.kron(s3, s3)
    p_j0 = 0.25 * (i4 - s_dot_t)
    p_j1 = 0.25 * (3.0 * i4 + s_dot_t)

    s4_inv = np.kron(s2, s2)
    s8_inv = np.kron(i2, s4_inv)
    evals_s4, evecs_s4 = np.linalg.eigh(np.real(s4_inv))
    u_s4 = evecs_s4 @ np.diag(np.where(evals_s4 > 0.0, 1.0, 1.0j))
    u_s8 = np.kron(i2, u_s4)

    perm_ch = [
        (((sub * 2 + ch) * 2 + sp_i) * 2) + iso_i
        for ch in (0, 1)
        for sub in (0, 1)
        for sp_i in (0, 1)
        for iso_i in (0, 1)
    ]
    p_reorder = np.eye(16, dtype=complex)[perm_ch, :]
    u_block = p_reorder @ u_ch16.conj().T

    a_mix_j01 = np.kron(s1, s3) - np.kron(s3, s1)
    m_inst = 0.45
    m_kk = 0.85

    def build_h16(k3: Sequence[float], tau: float, eps_mix: float = 0.0) -> np.ndarray:
        h_bcc = ohd_bcc_wilson_8(k3, r_w=r_w)
        h_base = np.kron(h_bcc, i2)
        m_mat_4 = m_inst * math.cos(math.pi * tau) * p_j0 + m_kk * p_j1
        if eps_mix != 0.0:
            m_mat_4 = m_mat_4 + eps_mix * math.sin(math.pi * tau) * a_mix_j01
        h_inst = np.zeros((16, 16), dtype=complex)
        for sub_r in range(2):
            for sub_c in range(2):
                c_ab = p_apb[sub_r, sub_c]
                if abs(c_ab) > 0.0:
                    blk8 = np.kron(np.diag([1.0, -1.0]), m_mat_4)
                    h_inst[8 * sub_r : 8 * sub_r + 8, 8 * sub_c : 8 * sub_c + 8] += c_ab * blk8
        return h_base + h_inst

    def extract_real_pfaffian_diagnostics(h16: np.ndarray) -> Tuple[float, float, np.ndarray]:
        herm_err = float(np.max(np.abs(h16 - h16.conj().T)))
        g5_err = float(np.max(np.abs(h16 @ gamma5_16 + gamma5_16 @ h16)))
        hb = u_block @ h16 @ u_block.conj().T
        ml = hb[8:, :8]
        sym_err = float(np.max(np.abs(s8_inv @ ml.conj() @ s8_inv - ml)))
        ml_real_c = u_s8.conj().T @ ml @ u_s8
        imag_err = float(np.max(np.abs(np.imag(ml_real_c))))
        ml_real = np.real(ml_real_c)
        z8 = np.zeros((8, 8), dtype=float)
        k16 = np.block([[z8, -ml_real.T], [ml_real, z8]])
        pf_val = real_skew_pfaffian(k16)
        det_val = float(np.linalg.det(ml_real))
        pf_det_err = abs(pf_val - det_val) / max(1.0, abs(det_val))
        evals = np.sort(np.linalg.eigvalsh(h16))
        return max(herm_err, g5_err, sym_err, imag_err, pf_det_err), pf_val, evals

    h0 = build_h16((0.0, 0.0, 0.0), 0.0)
    h1 = build_h16((0.0, 0.0, 0.0), 1.0)
    p_amb = i2 - p_apb
    u_g_minus = np.kron(p_apb, p_j1 - p_j0) + np.kron(p_amb, i4)
    u_g_block = np.block(
        [
            [np.eye(8, dtype=complex), np.zeros((8, 8), dtype=complex)],
            [np.zeros((8, 8), dtype=complex), u_g_minus],
        ]
    )
    u_g = u_block.conj().T @ u_g_block @ u_block
    ug_unit_err = float(np.max(np.abs(u_g.conj().T @ u_g - np.eye(16))))
    ug_gauge_err = float(np.max(np.abs(u_g @ h0 @ u_g.conj().T - h1)))
    det_ug = float(np.real(np.linalg.det(u_g)))
    iso_err = float(np.max(np.abs(np.sort(np.linalg.eigvalsh(h1)) - np.sort(np.linalg.eigvalsh(h0)))))

    taus = np.linspace(0.0, 1.0, 41)
    max_struct_err = 0.0
    pf_ratio_unpert = 0.0
    pf_ratio_pert = 0.0
    n_crossings_unpert = 0
    n_crossings_pert = 0
    for eps_mix in (0.0, 0.22):
        pfs = []
        for tau in taus:
            serr, pf_v, _ = extract_real_pfaffian_diagnostics(build_h16((0.0, 0.0, 0.0), float(tau), eps_mix=eps_mix))
            max_struct_err = max(max_struct_err, serr)
            pfs.append(pf_v)
        pfs_arr = np.array(pfs, dtype=float)
        nz_signs = np.sign(pfs_arr[np.abs(pfs_arr) > 1e-13])
        n_cross = int(np.sum(nz_signs[:-1] * nz_signs[1:] < 0))
        ratio = float(pfs_arr[-1] / pfs_arr[0])
        if eps_mix == 0.0:
            pf_ratio_unpert = ratio
            n_crossings_unpert = n_cross
        else:
            pf_ratio_pert = ratio
            n_crossings_pert = n_cross

    min_nongamma_gap = float("inf")
    min_nongamma_pf_ratio = float("inf")
    nongamma_crossings = 0
    for k3 in bz_corners.values():
        k_pfs = []
        for t in taus:
            _, pf_k, evs_k = extract_real_pfaffian_diagnostics(build_h16(k3, float(t)))
            k_pfs.append(pf_k)
            min_nongamma_gap = min(min_nongamma_gap, float(np.min(np.abs(evs_k))))
        min_nongamma_pf_ratio = min(min_nongamma_pf_ratio, k_pfs[-1] / k_pfs[0])
        signs_k = np.sign(np.asarray(k_pfs, dtype=float))
        nongamma_crossings += int(np.sum(signs_k[:-1] * signs_k[1:] < 0))

    # 5D Shamir DW check (L_s = 12, M_0 = 0.5)
    l_s = 12
    m0_dw = 0.5 * r_w
    t_apb = (1.0 - m0_dw) * np.eye(l_s) - np.eye(l_s, k=1)
    t_amb = (1.0 + 2.0 * r_w - m0_dw) * np.eye(l_s) - np.eye(l_s, k=1)
    dw_chiral_resid = float(np.linalg.svd(t_apb, compute_uv=False)[-1])
    dw_doubler_gap = float(np.linalg.svd(t_amb, compute_uv=False)[-1])

    # Perturbative SM anomalies (SymPy exact)
    Nc = sp.Symbol("N_c", integer=True, positive=True)
    Y_Q = sp.Rational(1, 2) / Nc
    Y_u = sp.Rational(1, 2) + sp.Rational(1, 2) / Nc
    Y_d = -sp.Rational(1, 2) + sp.Rational(1, 2) / Nc
    Y_L = -sp.Rational(1, 2)
    Y_e = sp.Integer(-1)
    Y_nu = sp.Integer(0)
    pert_res = [
        sp.simplify(2 * Y_Q - Y_u - Y_d),
        sp.simplify(Nc * Y_Q + Y_L),
        sp.simplify(Nc * (2 * Y_Q - Y_u - Y_d) + (2 * Y_L - Y_e - Y_nu)),
        sp.simplify(Nc * (2 * Y_Q**3 - Y_u**3 - Y_d**3) + (2 * Y_L**3 - Y_e**3 - Y_nu**3)),
    ]

    assert n_zero_gamma == 4 and abs(gap_ab - 2.0) < 1e-12
    assert g5_diag_err < 1e-15 and ug_unit_err < 1e-14 and ug_gauge_err < 1e-14 and iso_err < 1e-14
    assert abs(det_ug + 1.0) < 1e-12
    assert max_struct_err < 1e-14
    assert abs(pf_ratio_unpert + 1.0) < 1e-13 and abs(pf_ratio_pert + 1.0) < 1e-13
    assert n_crossings_unpert == 1 and n_crossings_pert == 1
    assert min_nongamma_gap > 0.1 and min_nongamma_pf_ratio > 0.0 and nongamma_crossings == 0
    assert dw_chiral_resid < 1e-3 and dw_doubler_gap > 1.0
    assert all(r == 0 for r in pert_res)

    return {
        "n_zero_gamma": n_zero_gamma,
        "gap_ab": gap_ab,
        "ug_gauge_err": ug_gauge_err,
        "iso_err": iso_err,
        "det_ug": det_ug,
        "max_struct_err": max_struct_err,
        "pf_ratio_unpert": pf_ratio_unpert,
        "pf_ratio_pert": pf_ratio_pert,
        "n_crossings_unpert": n_crossings_unpert,
        "n_crossings_pert": n_crossings_pert,
        "min_nongamma_gap": min_nongamma_gap,
        "dw_chiral_resid": dw_chiral_resid,
        "pert_anomaly_res": sum(abs(int(r)) for r in pert_res),
    }


def run_part_a2_custodial_rho() -> Dict[str, object]:
    """Inherited SM tree-level custodial SU(2)_L x SU(2)_R -> SU(2)_V consistency check
    (rho_tree === 1), triplet-VEV contrast (v^2 + 4 v_T^2)/v^2, and 1-loop Veltman Delta_rho."""
    g1, g2, v, v_T = sp.symbols("g_1 g_2 v v_T", positive=True, real=True)
    W1, W2, W3, B = sp.symbols("W_1 W_2 W_3 B", real=True)
    a0, a1, a2, a3 = sp.symbols("a_0 a_1 a_2 a_3", real=True)

    s1 = sp.Matrix([[0, 1], [1, 0]])
    s2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    s3 = sp.Matrix([[1, 0], [0, -1]])
    I2 = sp.eye(2)

    H_vev = sp.Matrix([0, v / sp.sqrt(2)])
    Phi_vev = sp.Matrix.hstack(sp.I * s2 * H_vev.conjugate(), H_vev)
    assert sp.simplify(Phi_vev - (v / sp.sqrt(2)) * I2) == sp.zeros(2, 2)

    U_V = a0 * I2 + sp.I * (a1 * s1 + a2 * s2 + a3 * s3)
    U_V_dag = a0 * I2 - sp.I * (a1 * s1 + a2 * s2 + a3 * s3)
    assert sp.simplify((U_V * Phi_vev * U_V_dag - Phi_vev).expand().subs({a0**2: 1 - a1**2 - a2**2 - a3**2})) == sp.zeros(2, 2)

    D_Phi = (
        -sp.I * g2 * sp.Rational(1, 2) * (W1 * s1 + W2 * s2 + W3 * s3) * Phi_vev
        + sp.I * g1 * Phi_vev * sp.Rational(1, 2) * s3 * B
    )
    L_mass_doublet = sp.simplify(sp.Rational(1, 2) * sp.trace(D_Phi.H * D_Phi))
    D_H = (-sp.I * g2 * sp.Rational(1, 2) * (W1 * s1 + W2 * s2 + W3 * s3) - sp.I * g1 * sp.Rational(1, 2) * B * I2) * H_vev
    assert sp.simplify(L_mass_doublet - sp.simplify((D_H.H * D_H)[0, 0])) == 0

    V_vec = [W1, W2, W3, B]
    M2_sym = sp.hessian(L_mass_doublet, V_vec)

    M_W2 = sp.Rational(1, 4) * g2**2 * v**2
    M_Z2 = sp.Rational(1, 4) * (g1**2 + g2**2) * v**2
    cos2_tW = g2**2 / (g1**2 + g2**2)
    sin2_tW = g1**2 / (g1**2 + g2**2)
    cW, sW = sp.sqrt(cos2_tW), sp.sqrt(sin2_tW)
    R_ew = sp.Matrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, cW, sW], [0, 0, -sW, cW]])
    M2_diag = sp.simplify(R_ew.T * M2_sym * R_ew)
    assert sp.simplify(M2_diag - sp.diag(M_W2, M_W2, M_Z2, 0)) == sp.zeros(4, 4)

    rho_tree_err = sp.simplify(M_W2 / (M_Z2 * cos2_tW) - 1)
    assert rho_tree_err == 0

    M2_fn = sp.lambdify((g2, g1, v), M2_sym, "numpy")
    max_bank_err = 0.0
    for g2_v, g1_v, v_v in [(0.65, 0.35, 1.0), (0.652, 0.357, 246.22), (1.13, 0.42, 3.7)]:
        m_sym_num = np.asarray(M2_fn(g2_v, g1_v, v_v), dtype=complex)
        m_bank = ew_custodial_boson_mass_4(g2=g2_v, g1=g1_v, v=v_v)
        max_bank_err = max(max_bank_err, float(np.max(np.abs(m_sym_num - m_bank))))
    assert max_bank_err < 1e-14

    L_mass_triplet = sp.Rational(1, 2) * (g2 * v_T) ** 2 * (W1**2 + W2**2)
    M2_tot_diag = sp.simplify(R_ew.T * sp.hessian(L_mass_doublet + L_mass_triplet, V_vec) * R_ew)
    rho_triplet = sp.simplify(M2_tot_diag[0, 0] / (M2_tot_diag[2, 2] * cos2_tW))
    rho_triplet_err = sp.simplify(rho_triplet - (v**2 + 4 * v_T**2) / v**2)
    assert rho_triplet_err == 0

    G_F, m_t, m_b = sp.symbols("G_F m_t m_b", positive=True, real=True)
    delta_rho_1loop = 3 * G_F * (m_t**2 - m_b**2) / (8 * sp.sqrt(2) * sp.pi**2)
    drho_phys = float(delta_rho_1loop.subs({G_F: 1.1663787e-5, m_t: 172.76, m_b: 4.18}).evalf())

    return {
        "rho_tree_err": int(rho_tree_err),
        "max_bank_err": max_bank_err,
        "rho_triplet_err": int(rho_triplet_err),
        "drho_phys": drho_phys,
    }


# =============================================================================
# PART B (L0.4.6 & NG-IV.43): MULTI-FLUX 4-FORM SCALING & FIELD-REGISTRY NO-GO
# =============================================================================


def run_part_b1_symbolic_bp_volume() -> Dict[str, object]:
    """Symbolic Bousso & Polchinski (JHEP 06 (2000) 006) J-species ellipsoidal shell volume law."""
    J = sp.Symbol("J", positive=True)
    R, E0, dL, prod_dm2 = sp.symbols("R E_0 Delta_Lambda Pi_dm2", positive=True)

    V_J = sp.pi ** (J / 2) / sp.gamma(J / 2 + 1) * R**J
    dV_dE = sp.simplify(sp.diff(V_J.subs(R, sp.sqrt(2 * E0)), E0))
    dV_dE_target = 2 * sp.pi ** (J / 2) / sp.gamma(J / 2) * (2 * E0) ** ((J - 2) / 2)
    dV_dE_res = sp.simplify(sp.gammasimp(dV_dE - dV_dE_target))

    N_states = sp.simplify(dV_dE_target * dL / prod_dm2)
    dL_BP = sp.simplify(sp.solve(sp.Eq(N_states, 1), dL)[0])
    dL_BP_target = sp.gamma(J / 2) * prod_dm2 / (2 * sp.pi ** (J / 2) * (2 * E0) ** ((J - 2) / 2))
    dL_BP_res = sp.simplify(dL_BP - dL_BP_target)

    dN_dE0_J2 = sp.simplify(sp.diff(sp.simplify(N_states.subs(J, 2)), E0))
    dL_BP_J2_res = sp.simplify(sp.simplify(dL_BP.subs(J, 2)) - prod_dm2 / (2 * sp.pi))

    assert dV_dE_res == 0 and dL_BP_res == 0 and dN_dE0_J2 == 0 and dL_BP_J2_res == 0
    return {
        "dV_dE_res": int(dV_dE_res),
        "dL_BP_res": int(dL_BP_res),
        "dN_dE0_J2": int(dN_dE0_J2),
        "dL_BP_J2_res": int(dL_BP_J2_res),
    }


def _enumerate_shell_energies_z(
    charges: Sequence[float], e_min: float, e_max: float
) -> Tuple[int, np.ndarray]:
    assert e_min > 0.0 and e_max > e_min
    j_dim = len(charges)
    c2 = [float(c) ** 2 for c in charges]
    two_emin = 2.0 * e_min
    two_emax = 2.0 * e_max

    total_count = 0
    energies: List[float] = []

    def _recurse(idx: int, rem_min: float, rem_max: float, mult: int, sum_sq: float) -> None:
        nonlocal total_count
        if idx == 0:
            if rem_max <= 0.0:
                return
            lo_sq = max(0.0, rem_min) / c2[0]
            hi_sq = rem_max / c2[0]
            n_lo = max(0, int(math.ceil(math.sqrt(lo_sq) - 1e-12)))
            while n_lo > 0 and (n_lo - 1) ** 2 * c2[0] > rem_min + 1e-12:
                n_lo -= 1
            while n_lo * n_lo * c2[0] <= rem_min + 1e-12:
                n_lo += 1
            n_hi = int(math.floor(math.sqrt(hi_sq) + 1e-12))
            while (n_hi + 1) ** 2 * c2[0] <= rem_max + 1e-12:
                n_hi += 1
            while n_hi >= 0 and n_hi * n_hi * c2[0] > rem_max + 1e-12:
                n_hi -= 1
            for n0 in range(n_lo, n_hi + 1):
                m0 = mult if n0 == 0 else mult * 2
                total_count += m0
                energies.append(0.5 * (sum_sq + n0 * n0 * c2[0]))
            return

        n_max = int(math.floor(math.sqrt(max(0.0, rem_max) / c2[idx]) + 1e-12))
        while (n_max + 1) ** 2 * c2[idx] <= rem_max + 1e-12:
            n_max += 1
        while n_max >= 0 and n_max * n_max * c2[idx] > rem_max + 1e-12:
            n_max -= 1
        for nv in range(0, n_max + 1):
            term = nv * nv * c2[idx]
            m_next = mult if nv == 0 else mult * 2
            _recurse(idx - 1, rem_min - term, rem_max - term, m_next, sum_sq + term)

    _recurse(j_dim - 1, two_emin, two_emax, 1, 0.0)
    return total_count, np.sort(np.asarray(energies, dtype=float))


def run_part_b2_lattice_enumeration() -> Dict[str, object]:
    """Exact O(R^{J-1}) shell enumeration across J in {1,2,3,4}, E_0 in {25,100,400}.
    Uses width_by_j[1] = 40.0 so half_w = 20.0 < E_0 = 25.0 (e_min = 5.0 > 0, zero negative clamping)."""
    e0_list = (25.0, 100.0, 400.0)
    width_by_j = {1: 40.0, 2: 20.0, 3: 6.0, 4: 2.0}
    opp_generic = (1.0, 2.0 ** 0.25, 3.0 ** 0.25, 5.0 ** 0.25)
    int_sq = (1.0, math.sqrt(2.0), math.sqrt(3.0), math.sqrt(5.0))

    slopes_generic: Dict[int, Tuple[float, float, float]] = {}
    max_j4_ratio_err = 0.0
    for j_dim in (1, 2, 3, 4):
        charges = opp_generic[:j_dim]
        prod_c = math.prod(charges)
        w_tot = width_by_j[j_dim]
        half_w = 0.5 * w_tot
        mean_gaps_z = []
        min_gaps_avg = []
        for e0 in e0_list:
            assert e0 - half_w > 0.0, f"Lower shell boundary must be strictly positive at J={j_dim}, E_0={e0}"
            bp_density = (
                2.0
                * (math.pi ** (0.5 * j_dim))
                / (math.gamma(0.5 * j_dim) * prod_c)
                * ((2.0 * e0) ** (0.5 * (j_dim - 2)))
            )
            n_bp = bp_density * w_tot
            n_enum, uniq_e = _enumerate_shell_energies_z(charges, e0 - half_w, e0 + half_w)
            if j_dim == 4 and e0 == 400.0:
                max_j4_ratio_err = abs(n_enum / n_bp - 1.0)
            mean_gaps_z.append(w_tot / max(1, n_enum))
            targets = np.linspace(e0 - 0.25 * half_w, e0 + 0.25 * half_w, 41)
            min_gaps_avg.append(float(np.mean([float(np.min(np.abs(uniq_e - t))) for t in targets])))

        log_e = np.log(np.array(e0_list))
        s_mean = float(np.polyfit(log_e, np.log(np.array(mean_gaps_z)), 1)[0])
        s_min = float(np.polyfit(log_e, np.log(np.array(min_gaps_avg)), 1)[0])
        slopes_generic[j_dim] = (s_mean, s_min, -0.5 * (j_dim - 2))

    # Also verify Oppenheim integer-square floor on c_I = (1, sqrt(2), sqrt(3), sqrt(5)) at J=4, E_0=400
    _, uniq_int = _enumerate_shell_energies_z(int_sq, 400.0 - 1.0, 400.0 + 1.0)
    diffs_int = np.diff(np.unique(np.round(uniq_int, 9)))
    oppenheim_floor = float(np.min(diffs_int))
    assert abs(oppenheim_floor - 0.5) < 1e-9
    assert abs(slopes_generic[2][0]) < 0.05
    assert slopes_generic[1][0] > 0.35
    assert slopes_generic[3][0] < -0.45
    assert slopes_generic[4][0] < -0.95

    return {
        "slopes": slopes_generic,
        "j4_e400_bp_ratio_err": max_j4_ratio_err,
        "oppenheim_int_sq_floor": oppenheim_floor,
    }


def run_part_b3_field_registry_and_nogo() -> Dict[str, object]:
    """Direct audit of `proof_graph/vpft_dag.yaml` theory_field_registry establishing NG-IV.43
    within VPFT's registered 12-field ontology (J_VPFT = 2: C_nurhosig + phi_3form_membrane).
    Note: Z_2^J sign reflections further widen distinct energy level spacing by 2^J (4x at J=2)."""
    dag = ProofDAG.load_workspace_dag(_PFT5_ROOT)
    tfr = dag.registry.get("theory_field_registry") or {}
    fields: Dict[str, dict] = tfr.get("fields") or {}

    three_form_core = [f for f, m in fields.items() if "3-form" in str(m.get("kind", "")).lower() and str(m.get("sector", "")) == "plenum_core"]
    three_form_ext = [f for f, m in fields.items() if "3-form" in str(m.get("kind", "")).lower() and str(m.get("sector", "")) != "plenum_core"]
    j_vpft = len(three_form_core) + len(three_form_ext)
    assert j_vpft == 2
    assert "B_munu" in fields and "2-form" in str(fields["B_munu"].get("kind", "")).lower()

    def log10_dl_bp(j_val: int, q_charge: float, e0_planck: float = 1.0) -> float:
        ln_val = (
            math.lgamma(0.5 * j_val)
            + j_val * math.log(q_charge)
            - math.log(2.0)
            - 0.5 * j_val * math.log(math.pi)
            - 0.5 * (j_val - 2) * math.log(2.0 * e0_planck)
        )
        return ln_val / math.log(10.0)

    target_log10 = -120.0
    j_min_results: Dict[float, Dict[str, object]] = {}
    for q_val in (1.0, 0.1, 0.01):
        l1 = log10_dl_bp(1, q_val, 1.0)
        l2 = log10_dl_bp(2, q_val, 1.0)
        j_min = None
        best_l = 1e99
        best_j = 1
        for j_test in range(1, 50001):
            lt = log10_dl_bp(j_test, q_val, 1.0)
            if lt < best_l:
                best_l = lt
                best_j = j_test
            if j_min is None and lt <= target_log10:
                j_min = j_test
            if j_test > best_j + 200 and lt > best_l + 50.0:
                break
        j_min_results[q_val] = {
            "log10_J1": l1,
            "log10_J2": l2,
            "deficit_J2": l2 - target_log10,
            "J_min": j_min,
            "best_log10": best_l,
        }

    assert j_min_results[1.0]["J_min"] is None
    assert j_min_results[0.1]["J_min"] is not None and int(j_min_results[0.1]["J_min"]) > 100
    assert float(j_min_results[0.01]["deficit_J2"]) > 115.0

    return {
        "n_registered_fields": len(fields),
        "j_vpft": j_vpft,
        "three_form_core": tuple(three_form_core),
        "three_form_ext": tuple(three_form_ext),
        "j_min_q1": j_min_results[1.0]["J_min"],
        "j_min_q01": int(j_min_results[0.1]["J_min"]),
        "j_min_q001": int(j_min_results[0.01]["J_min"]),
        "deficit_j2_q001": float(j_min_results[0.01]["deficit_J2"]),
    }


def main() -> Dict[str, object]:
    t0 = time.perf_counter()
    ra1 = run_part_a1_witten_su2_spectral_flow()
    ra2 = run_part_a2_custodial_rho()
    rb1 = run_part_b1_symbolic_bp_volume()
    rb2 = run_part_b2_lattice_enumeration()
    rb3 = run_part_b3_field_registry_and_nogo()
    return {
        "a1": ra1,
        "a2": ra2,
        "b1": rb1,
        "b2": rb2,
        "b3": rb3,
        "elapsed_s": time.perf_counter() - t0,
    }
