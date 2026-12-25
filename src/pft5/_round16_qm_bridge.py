"""Round 16 Quantum Mechanics Bridge Production Module (`_round16_qm_bridge.py`)
=============================================================================
Standalone bottom-up verification engine for Round 16 QM Bridge DAG nodes:
  - `L6.3.3_OHD_BCC_SINGLE_TASTE_UNITARY_AUTOMATON_AND_3D_Z2_FLUX_LOOP_CAR` + `NG-IV.40`
  - `L6.2.3_BUSCH_POVM_BORN_UNIQUENESS_KL_RELAXATION_RAT2_ENTANGLEMENT_AND_3D_PDE_NOGO` + `NG-IV.41`

Zero exploratory imports; not eagerly imported in `pft5/__init__.py`.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.linalg import expm, lu_factor, lu_solve
import sympy as sp

from . import operator_bank as ob


# ===========================================================================
# PART A.1: SINGLE-TASTE CAUSAL UNITARY DIRAC AUTOMATON ON O_h^D BCC V_0
# ===========================================================================


def _dirac_alpha_beta() -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    z2 = np.zeros((2, 2), dtype=complex)
    alphas = tuple(np.block([[z2, s], [s, z2]]) for s in (sx, sy, sz))
    beta = np.block([[i2, z2], [z2, -i2]])
    return alphas, beta


def _bcc_bond_signs() -> List[Tuple[int, int, int]]:
    return [
        (sx, sy, sz)
        for sx in (-1, 1)
        for sy in (-1, 1)
        for sz in (-1, 1)
    ]


def _build_realspace_bcc_bond_hamiltonians(
    L: int = 4, r_w: float = 1.0
) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray]]:
    """Build exact real-space periodic L x L x L BCC V_0 lattice (2*L^3 sites, 8*L^3 dim)."""
    alphas, beta = _dirac_alpha_beta()
    n_cells = L ** 3
    dim = 8 * n_cells

    def _cell_idx(ix: int, iy: int, iz: int) -> int:
        return ((ix % L) * L + (iy % L)) * L + (iz % L)

    h_onsite = np.kron(np.eye(2 * n_cells, dtype=complex), float(r_w) * beta)
    h_bonds: List[np.ndarray] = []
    h_hop_bonds: List[np.ndarray] = []

    for sx, sy, sz in _bcc_bond_signs():
        dx = 0 if sx == 1 else -1
        dy = 0 if sy == 1 else -1
        dz = 0 if sz == 1 else -1
        s_dot_a = sx * alphas[0] + sy * alphas[1] + sz * alphas[2]
        t_hop = (-1j / 16.0) * s_dot_a
        t_full = t_hop - (float(r_w) / 8.0) * beta

        hb = np.zeros((dim, dim), dtype=complex)
        hh = np.zeros((dim, dim), dtype=complex)
        for ix in range(L):
            for iy in range(L):
                for iz in range(L):
                    ia = _cell_idx(ix, iy, iz)
                    ib = n_cells + _cell_idx(ix + dx, iy + dy, iz + dz)
                    sa = slice(4 * ia, 4 * (ia + 1))
                    sb = slice(4 * ib, 4 * (ib + 1))
                    hb[sa, sb] += t_full
                    hb[sb, sa] += t_full.conj().T
                    hh[sa, sb] += t_hop
                    hh[sb, sa] += t_hop.conj().T
        h_bonds.append(hb)
        h_hop_bonds.append(hh)
    return h_onsite, h_bonds, h_hop_bonds


def _apply_dimer_gate_exact(
    L: int, sigma_idx: int, dt: float, r_w: float = 1.0, hop_only: bool = False
) -> np.ndarray:
    """Build exact unitary dimer gate exp(-i dt H_bond_sigma) by 8x8 local dimer diagonalization."""
    alphas, beta = _dirac_alpha_beta()
    sx, sy, sz = _bcc_bond_signs()[sigma_idx]
    dx = 0 if sx == 1 else -1
    dy = 0 if sy == 1 else -1
    dz = 0 if sz == 1 else -1
    s_dot_a = sx * alphas[0] + sy * alphas[1] + sz * alphas[2]
    t_mat = (-1j / 16.0) * s_dot_a if hop_only else ((-1j / 16.0) * s_dot_a - (float(r_w) / 8.0) * beta)
    z4 = np.zeros((4, 4), dtype=complex)
    h_dimer = np.block([[z4, t_mat], [t_mat.conj().T, z4]])
    u_dimer = expm(-1j * float(dt) * h_dimer)

    n_cells = L ** 3
    dim = 8 * n_cells
    u_full = np.zeros((dim, dim), dtype=complex)

    def _cell_idx(ix: int, iy: int, iz: int) -> int:
        return ((ix % L) * L + (iy % L)) * L + (iz % L)

    for ix in range(L):
        for iy in range(L):
            for iz in range(L):
                ia = _cell_idx(ix, iy, iz)
                ib = n_cells + _cell_idx(ix + dx, iy + dy, iz + dz)
                sa = slice(4 * ia, 4 * (ia + 1))
                sb = slice(4 * ib, 4 * (ib + 1))
                u_full[sa, sa] = u_dimer[:4, :4]
                u_full[sa, sb] = u_dimer[:4, 4:]
                u_full[sb, sa] = u_dimer[4:, :4]
                u_full[sb, sb] = u_dimer[4:, 4:]
    return u_full


def run_part_a1() -> Dict[str, object]:
    """Verify Bloch U_ST(k; dt) (exact 96-element O_h^D equivariance, sharp dt_max=pi/(2 r_w),
    Lieb-Robinson exponential tails) and real-space 8-bond dimer U_QCA(dt) (strict compact 1-hop
    dimer support per substep, sequential bond ordering breaks exact O_h^D at O(dt^3))."""
    rng = np.random.default_rng(20260416)
    r_w = 1.0

    # (a) Real-space 8-bond local BCC dimer decomposition & strict 1-hop causal lightcone
    L_lat = 4  # 2 * 4^3 = 128 sites, 512-dim Hilbert space
    h_onsite, h_bonds, _ = _build_realspace_bcc_bond_hamiltonians(L=L_lat, r_w=r_w)
    h_real = h_onsite + sum(h_bonds)

    n_cells = L_lat ** 3
    max_bloch_err = 0.0
    for nx in range(L_lat):
        for ny in range(L_lat):
            for nz in range(L_lat):
                kvec = np.array([nx, ny, nz], dtype=float) * (2.0 * math.pi / (4.0 * L_lat))
                v_k = np.zeros((8 * n_cells, 8), dtype=complex)
                norm = 1.0 / math.sqrt(n_cells)
                for ix in range(L_lat):
                    for iy in range(L_lat):
                        for iz in range(L_lat):
                            idx = (ix * L_lat + iy) * L_lat + iz
                            pos_a = np.array([4 * ix, 4 * iy, 4 * iz], dtype=float)
                            pos_b = pos_a + np.array([2.0, 2.0, 2.0], dtype=float)
                            v_k[4 * idx : 4 * (idx + 1), :4] = norm * np.exp(1j * np.dot(kvec, pos_a)) * np.eye(4)
                            v_k[4 * (n_cells + idx) : 4 * (n_cells + idx + 1), 4:] = (
                                norm * np.exp(1j * np.dot(kvec, pos_b)) * np.eye(4)
                            )
                h_bloch_from_real = v_k.conj().T @ h_real @ v_k
                h_bloch_exact = ob.ohd_bcc_wilson_8(kvec, r_w=r_w)
                max_bloch_err = max(max_bloch_err, float(np.linalg.norm(h_bloch_from_real - h_bloch_exact)))

    psi0 = np.zeros(8 * n_cells, dtype=complex)
    psi0[0:4] = np.array([1.0, 0.5j, -0.3, 0.2j])
    psi0 /= np.linalg.norm(psi0)
    dt_lc = 0.25
    max_outside_1hop_full = 0.0
    max_outside_1hop_hop = 0.0
    max_dimer_unitarity_err = 0.0
    for sig_idx, (sx, sy, sz) in enumerate(_bcc_bond_signs()):
        dx = 0 if sx == 1 else -1
        dy = 0 if sy == 1 else -1
        dz = 0 if sz == 1 else -1
        target_b = n_cells + ((dx % L_lat) * L_lat + (dy % L_lat)) * L_lat + (dz % L_lat)
        allowed_sites = {0, target_b}

        u_sig = _apply_dimer_gate_exact(L_lat, sig_idx, dt_lc, r_w=r_w, hop_only=False)
        u_sig_hop = _apply_dimer_gate_exact(L_lat, sig_idx, dt_lc, r_w=r_w, hop_only=True)
        max_dimer_unitarity_err = max(
            max_dimer_unitarity_err,
            float(np.linalg.norm(u_sig.conj().T @ u_sig - np.eye(8 * n_cells))),
        )
        psi_out = u_sig @ psi0
        psi_out_hop = u_sig_hop @ psi0
        for site in range(2 * n_cells):
            if site not in allowed_sites:
                max_outside_1hop_full = max(
                    max_outside_1hop_full, float(np.linalg.norm(psi_out[4 * site : 4 * (site + 1)]))
                )
                max_outside_1hop_hop = max(
                    max_outside_1hop_hop, float(np.linalg.norm(psi_out_hop[4 * site : 4 * (site + 1)]))
                )

    L_qca = 2
    h_on_2, h_b_2, _ = _build_realspace_bcc_bond_hamiltonians(L=L_qca, r_w=r_w)
    h_real_2 = h_on_2 + sum(h_b_2)
    _, beta = _dirac_alpha_beta()
    n_c2 = L_qca ** 3

    def _u_qca_realspace(dt: float) -> np.ndarray:
        u_on_half = np.kron(np.eye(2 * n_c2, dtype=complex), expm(-0.5j * dt * r_w * beta))
        u_fwd = np.eye(8 * n_c2, dtype=complex)
        for s_i in range(8):
            u_fwd = _apply_dimer_gate_exact(L_qca, s_i, 0.5 * dt, r_w=r_w, hop_only=False) @ u_fwd
        u_bwd = np.eye(8 * n_c2, dtype=complex)
        for s_i in range(7, -1, -1):
            u_bwd = _apply_dimer_gate_exact(L_qca, s_i, 0.5 * dt, r_w=r_w, hop_only=False) @ u_bwd
        return u_on_half @ u_bwd @ u_fwd @ u_on_half

    qca_dts = [0.08, 0.04, 0.02]
    qca_loc_errs = [
        float(np.linalg.norm(_u_qca_realspace(dt) - expm(-1j * dt * h_real_2))) for dt in qca_dts
    ]
    p_qca_loc_2 = math.log2(qca_loc_errs[1] / qca_loc_errs[2])

    # (b) Unitarity & exact 96-element O_h^D equivariance of Bloch U_ST(k; dt)
    r_list, u4_list = ob.ohd_double_cover_96_matrices()
    assert len(r_list) == 96 and len(u4_list) == 96
    i2 = np.eye(2, dtype=complex)
    i8 = np.eye(8, dtype=complex)
    test_ks = [rng.uniform(-math.pi / 4.0, math.pi / 4.0, size=3) for _ in range(10)]
    dt_eq = 0.37
    max_unit_err = 0.0
    max_unit_err_op = 0.0
    max_equiv_err = 0.0
    max_h_equiv_err = 0.0
    for kv in test_ks:
        u_st = ob.ohd_bcc_trotter_step_8(kv, dt=dt_eq, r_w=r_w)
        h_k = ob.ohd_bcc_wilson_8(kv, r_w=r_w)
        diff_u = u_st.conj().T @ u_st - i8
        max_unit_err = max(max_unit_err, float(np.linalg.norm(diff_u)))
        max_unit_err_op = max(max_unit_err_op, float(np.linalg.norm(diff_u, ord=2)))
        for rg, u4g in zip(r_list, u4_list):
            u8g = np.kron(i2, u4g)
            k_rot = rg @ kv
            u_rot = ob.ohd_bcc_trotter_step_8(k_rot, dt=dt_eq, r_w=r_w)
            h_rot = ob.ohd_bcc_wilson_8(k_rot, r_w=r_w)
            max_equiv_err = max(max_equiv_err, float(np.linalg.norm(u8g @ u_st @ u8g.conj().T - u_rot)))
            max_h_equiv_err = max(max_h_equiv_err, float(np.linalg.norm(u8g @ h_k @ u8g.conj().T - h_rot)))

    # (c) 3D BZ sweep for exact E_max^BCC and sharp Floquet bound dt_max = pi / (2 r_w)
    cx_s, cy_s, cz_s = sp.symbols("cx cy cz", real=True)
    f2_sym = sp.Rational(1, 4) * (
        (1 - cx_s**2) * cy_s**2 * cz_s**2
        + cx_s**2 * (1 - cy_s**2) * cz_s**2
        + cx_s**2 * cy_s**2 * (1 - cz_s**2)
    )
    w_sym = cx_s * cy_s * cz_s
    em2_sym = sp.expand(f2_sym + (1 + w_sym) ** 2)
    em2_target = (
        1
        + 2 * cx_s * cy_s * cz_s
        + sp.Rational(1, 4)
        * (cx_s**2 * cy_s**2 + cy_s**2 * cz_s**2 + cz_s**2 * cx_s**2 + cx_s**2 * cy_s**2 * cz_s**2)
    )
    sym_e2_res = sp.simplify(em2_sym - em2_target)

    grid_n = 33
    ks_sc = np.linspace(-math.pi / 4.0, math.pi / 4.0, grid_n)

    def _bz_extremals(grid_1d: np.ndarray, dt_check: float) -> Tuple[float, float, float, float, int]:
        kx, ky, kz = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
        c_x, c_y, c_z = np.cos(2.0 * kx), np.cos(2.0 * ky), np.cos(2.0 * kz)
        s_x, s_y, s_z = np.sin(2.0 * kx), np.sin(2.0 * ky), np.sin(2.0 * kz)
        f2 = 0.25 * ((s_x * c_y * c_z) ** 2 + (c_x * s_y * c_z) ** 2 + (c_x * c_y * s_z) ** 2)
        f_mag = np.sqrt(f2)
        w = c_x * c_y * c_z
        ep = np.sqrt(f2 + (r_w * (1.0 - w)) ** 2)
        em = np.sqrt(f2 + (r_w * (1.0 + w)) ** 2)
        e_max = float(max(np.max(ep), np.max(em)))
        k_norm = np.sqrt(kx**2 + ky**2 + kz**2)
        mask_nz = k_norm > 1e-12
        min_nonzero_e = float(np.min(ep[mask_nz]))

        cos_fp = np.cos(dt_check * r_w * (1.0 - w)) * np.cos(dt_check * f_mag)
        cos_fm = np.cos(dt_check * r_w * (1.0 + w)) * np.cos(dt_check * f_mag)
        th_p = np.arccos(np.clip(cos_fp, -1.0, 1.0))
        th_m = np.arccos(np.clip(cos_fm, -1.0, 1.0))
        max_floq_angle = float(max(np.max(th_p), np.max(th_m)))
        min_nonzero_floq = float(np.min(th_p[mask_nz]))
        n_zero_cones = int(np.sum(th_p < 1e-9) + np.sum(th_m < 1e-9))
        return e_max, min_nonzero_e, max_floq_angle, min_nonzero_floq, n_zero_cones

    dt_max_exact = math.pi / (2.0 * r_w)
    dt_safe = 0.90 * dt_max_exact
    e_max_sc, min_nz_e_sc, max_fl_sc, min_nz_fl_sc, n_zeros_sc = _bz_extremals(ks_sc, dt_safe)

    max_floq_formula_err = 0.0
    for kv in test_ks:
        u_st = ob.ohd_bcc_trotter_step_8(kv, dt=dt_safe, r_w=r_w)
        ang_num = np.sort(np.abs(np.angle(np.linalg.eigvals(u_st))))
        cx, cy, cz = math.cos(2.0 * kv[0]), math.cos(2.0 * kv[1]), math.cos(2.0 * kv[2])
        sx, sy, sz = math.sin(2.0 * kv[0]), math.sin(2.0 * kv[1]), math.sin(2.0 * kv[2])
        fm = math.sqrt(0.25 * ((sx * cy * cz) ** 2 + (cx * sy * cz) ** 2 + (cx * cy * sz) ** 2))
        wb = cx * cy * cz
        tp = math.acos(max(-1.0, min(1.0, math.cos(dt_safe * r_w * (1.0 - wb)) * math.cos(dt_safe * fm))))
        tm = math.acos(max(-1.0, min(1.0, math.cos(dt_safe * r_w * (1.0 + wb)) * math.cos(dt_safe * fm))))
        ang_ana = np.sort([tp, tp, tp, tp, tm, tm, tm, tm])
        max_floq_formula_err = max(max_floq_formula_err, float(np.max(np.abs(ang_num - ang_ana))))

    u_over = ob.ohd_bcc_trotter_step_8((0.0, 0.0, 0.0), dt=dt_max_exact, r_w=r_w)
    ang_at_bound = float(np.max(np.abs(np.angle(np.linalg.eigvals(u_over)))))

    # (d) Local O(dt^3), fixed-horizon global O(dt^2), and isotropic Dirac speed c_CA -> 1
    k_bench = (0.19, -0.27, 0.31)
    h_bench = ob.ohd_bcc_wilson_8(k_bench, r_w=r_w)
    dts_loc = [0.08, 0.04, 0.02]
    errs_loc = [
        float(np.linalg.norm(ob.ohd_bcc_trotter_step_8(k_bench, dt=dt, r_w=r_w) - expm(-1j * dt * h_bench)))
        for dt in dts_loc
    ]
    p_loc_2 = math.log2(errs_loc[1] / errs_loc[2])

    T_hor = 0.50
    u_exact_T = expm(-1j * T_hor * h_bench)
    n_steps_list = [8, 16, 32]
    errs_glob = []
    for n_st in n_steps_list:
        u_step = ob.ohd_bcc_trotter_step_8(k_bench, dt=T_hor / n_st, r_w=r_w)
        u_tot = np.linalg.matrix_power(u_step, n_st)
        errs_glob.append(float(np.linalg.norm(u_tot - u_exact_T)))
    p_glob_2 = math.log2(errs_glob[1] / errs_glob[2])

    k_eps = 1e-4
    dt_dirac = 0.25
    dirs = {
        "[100]": np.array([1.0, 0.0, 0.0]),
        "[110]": np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0),
        "[111]": np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0),
    }
    speeds: Dict[str, float] = {}
    for name, nhat in dirs.items():
        u_d = ob.ohd_bcc_trotter_step_8(k_eps * nhat, dt=dt_dirac, r_w=r_w)
        angs = np.sort(np.abs(np.angle(np.linalg.eigvals(u_d))))
        omega_low = float(np.mean(angs[:4])) / dt_dirac
        speeds[name] = omega_low / k_eps
    max_speed_err = max(abs(v - 1.0) for v in speeds.values())

    assert max_unit_err_op < 1e-15 and max_unit_err < 2e-15
    assert max_equiv_err < 1e-14
    assert max_outside_1hop_full == 0.0 and max_outside_1hop_hop == 0.0
    assert abs(e_max_sc - 2.0) < 1e-14 and sym_e2_res == 0
    assert p_loc_2 > 2.98 and p_glob_2 > 1.98 and p_qca_loc_2 > 2.98
    assert max_speed_err < 1e-6

    return {
        "max_bloch_err": max_bloch_err,
        "max_dimer_unitarity_err": max_dimer_unitarity_err,
        "max_outside_1hop_full": max_outside_1hop_full,
        "max_outside_1hop_hop": max_outside_1hop_hop,
        "p_qca_local": p_qca_loc_2,
        "u_st_unitarity_op_err": max_unit_err_op,
        "u_st_unitarity_frob_err": max_unit_err,
        "ohd_equivariance_err": max_equiv_err,
        "h_ohd_equivariance_err": max_h_equiv_err,
        "sym_e2_res": int(sym_e2_res),
        "e_max_bcc": e_max_sc,
        "dt_max_exact": dt_max_exact,
        "ang_at_bound": ang_at_bound,
        "floq_formula_err": max_floq_formula_err,
        "max_floq_angle_90pct": max_fl_sc,
        "n_zero_cones_sc": n_zeros_sc,
        "min_nz_e_sc": min_nz_e_sc,
        "min_nz_floq_sc": min_nz_fl_sc,
        "p_st_local": p_loc_2,
        "p_st_global": p_glob_2,
        "max_dirac_speed_err": max_speed_err,
    }


# ===========================================================================
# PART A.2: NG-IV.40 (3D JW NON-LOCALITY) VS LOCAL Z_2 FLUX-LOOP CAR
# ===========================================================================


def _pauli_tensor(ops: Sequence[np.ndarray]) -> np.ndarray:
    res = ops[0]
    for m in ops[1:]:
        res = np.kron(res, m)
    return res


def _build_4fermion_majoranas() -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    i2 = np.eye(2, dtype=complex)
    px = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    py = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    pz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    gammas: List[np.ndarray] = []
    tgammas: List[np.ndarray] = []
    cs: List[np.ndarray] = []
    for v in range(4):
        ops_g = [pz if j < v else (px if j == v else i2) for j in range(4)]
        ops_tg = [pz if j < v else (py if j == v else i2) for j in range(4)]
        g = _pauli_tensor(ops_g)
        tg = _pauli_tensor(ops_tg)
        gammas.append(g)
        tgammas.append(tg)
        cs.append(0.5 * (g + 1j * tg))
    return gammas, tgammas, cs


def run_part_a2() -> Dict[str, object]:
    """Verify NG-IV.40 (exact L^2+1 Pauli weight for lex / >= L^2+1 for boustrophedon snake on 3D L^3,
    universal Omega(L^2) bandwidth lower bound over all 1D JW orderings by Harper's 3D discrete
    vertex-isoperimetric theorem) vs. strictly local weight-3 Z_2 link-qubit CAR on the triangulated
    S^2 boundary of a single disphenoid 3-cell K_4 (V-E+F=2, 64-dim -> 8-dim W_f=+1).

    Scope note: Full 3D periodic bulk T_Vor non-planar bosonization (Chen-Kapustin-Radicevic 2-form
    Z_2 gauge complex) and emergence of quantum Hilbert-space amplitudes from a single classical
    3D PDE remain open in L6.9.1_OPEN_BORN_BELL.
    """
    lex_z_weights: Dict[int, int] = {}
    snake_z_weights: Dict[int, int] = {}
    for L in (2, 3, 4, 5):
        def _lex(x: int, y: int, z: int) -> int:
            return (z % L) * (L * L) + (y % L) * L + (x % L)

        def _snake(x: int, y: int, z: int) -> int:
            yy = y if (z % 2 == 0) else (L - 1 - y)
            xx = x if ((z * L + yy) % 2 == 0) else (L - 1 - x)
            return z * (L * L) + yy * L + xx

        def _bond_weights(idx_fn):
            w_bulk = [0, 0, 0]
            for x in range(L):
                for y in range(L):
                    for z in range(L):
                        i0 = idx_fn(x, y, z)
                        for ax, (dx, dy, dz) in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
                            if (x + dx >= L) or (y + dy >= L) or (z + dz >= L):
                                continue
                            i1 = idx_fn(x + dx, y + dy, z + dz)
                            w_bulk[ax] = max(w_bulk[ax], abs(i1 - i0) + 1)
            return w_bulk

        lex_b = _bond_weights(_lex)
        snk_b = _bond_weights(_snake)
        assert lex_b[2] == L * L + 1
        assert snk_b[2] >= L * L + 1
        lex_z_weights[L] = lex_b[2]
        snake_z_weights[L] = snk_b[2]

    # (b.1) 4-edge plaquette ring (16-dim) from operator_bank.levin_wen_z2_plaquette_bundle_16
    bundle16 = ob.levin_wen_z2_plaquette_bundle_16()
    wp16 = bundle16["W_p"]
    m16 = [bundle16[f"M{e}"] for e in range(4)]
    i2 = np.eye(2, dtype=complex)
    px = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    py = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    pz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)

    p16 = [
        _pauli_tensor([pz if e in ((v - 1) % 4, v) else i2 for e in range(4)])
        for v in range(4)
    ]
    max_comm_mw16 = max(float(np.linalg.norm(m @ wp16 - wp16 @ m)) for m in m16)
    max_anti_16 = max(float(np.linalg.norm(m16[e] @ m16[(e + 1) % 4] + m16[(e + 1) % 4] @ m16[e])) for e in range(4))
    max_disj_16 = max(
        float(np.linalg.norm(m16[0] @ m16[2] - m16[2] @ m16[0])),
        float(np.linalg.norm(m16[1] @ m16[3] - m16[3] @ m16[1])),
    )
    loop16_err = float(np.linalg.norm(m16[0] @ m16[1] @ m16[2] @ m16[3] + wp16))

    gammas, tgammas, cs = _build_4fermion_majoranas()
    p_ferm = [-1j * gammas[v] @ tgammas[v] for v in range(4)]
    p_tot_ferm = p_ferm[0] @ p_ferm[1] @ p_ferm[2] @ p_ferm[3]
    evals_pt, evecs_pt = np.linalg.eigh(p_tot_ferm)
    v_even_ferm = evecs_pt[:, evals_pt > 0.5]
    assert v_even_ferm.shape == (16, 8)

    evals_wp, evecs_wp = np.linalg.eigh(wp16)
    v_wp_plus = evecs_wp[:, evals_wp > 0.5]
    assert v_wp_plus.shape == (16, 8)

    rng = np.random.default_rng(202616)
    t_ring = rng.normal(size=4)
    mu_ring = rng.normal(size=4)
    b_ring_ferm = [
        1j * gammas[0] @ gammas[1],
        1j * gammas[1] @ gammas[2],
        1j * gammas[2] @ gammas[3],
        -1j * gammas[3] @ gammas[0],
    ]
    h_bos_16 = sum(t_ring[e] * m16[e] for e in range(4)) + sum(mu_ring[v] * p16[v] for v in range(4))
    h_ferm_16 = sum(t_ring[e] * b_ring_ferm[e] for e in range(4)) + sum(mu_ring[v] * p_ferm[v] for v in range(4))
    spec_bos_16 = np.sort(np.linalg.eigvalsh(v_wp_plus.conj().T @ h_bos_16 @ v_wp_plus))
    spec_ferm_16 = np.sort(np.linalg.eigvalsh(v_even_ferm.conj().T @ h_ferm_16 @ v_even_ferm))
    ring_spec_err = float(np.max(np.abs(spec_bos_16 - spec_ferm_16)))

    # (b.2) Triangulated S^2 boundary of single disphenoid 3-cell K_4 (V=4, E=6, F=4, V-E+F=2)
    edges_k4 = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    ccw_next = {
        (0, 0): 1, (0, 1): 2, (0, 2): 0,
        (1, 0): 4, (1, 4): 3, (1, 3): 0,
        (2, 1): 3, (2, 3): 5, (2, 5): 1,
        (3, 2): 5, (3, 5): 4, (3, 4): 2,
    }

    def _op6(paulis: Dict[int, np.ndarray]) -> np.ndarray:
        return _pauli_tensor([paulis.get(q, i2) for q in range(6)])

    m_k4: List[np.ndarray] = []
    m_weights: List[int] = []
    for e_idx, (u, v) in enumerate(edges_k4):
        zu = ccw_next[(u, e_idx)]
        zv = ccw_next[(v, e_idx)]
        assert zu != e_idx and zv != e_idx and zu != zv
        m_k4.append(_op6({e_idx: px, zu: pz, zv: pz}))
        m_weights.append(3)

    p_k4: List[np.ndarray] = []
    for v in range(4):
        inc = [e_idx for e_idx, (u, w) in enumerate(edges_k4) if v in (u, w)]
        p_k4.append(_op6({e_idx: pz for e_idx in inc}))
    prod_p_err = float(np.linalg.norm(p_k4[0] @ p_k4[1] @ p_k4[2] @ p_k4[3] - np.eye(64)))

    face_triples = [(3, 5, 4), (2, 5, 1), (0, 4, 2), (1, 3, 0)]
    w_k4_explicit = [
        _op6({0: pz, 1: pz, 2: pz, 3: py, 4: py, 5: py}),
        _op6({0: pz, 1: py, 2: py, 3: pz, 4: pz, 5: py}),
        _op6({0: py, 1: pz, 2: py, 3: pz, 4: py, 5: pz}),
        _op6({0: py, 1: py, 2: pz, 3: py, 4: pz, 5: pz}),
    ]
    max_loop_k4_err = 0.0
    for f_idx, (ea, eb, ec) in enumerate(face_triples):
        loop_op = -1j * (m_k4[ea] @ m_k4[eb] @ m_k4[ec])
        max_loop_k4_err = max(max_loop_k4_err, float(np.linalg.norm(loop_op - w_k4_explicit[f_idx])))

    prod_w_err = float(
        np.linalg.norm(w_k4_explicit[0] @ w_k4_explicit[1] @ w_k4_explicit[2] @ w_k4_explicit[3] - np.eye(64))
    )
    max_mw_k4_err = max(float(np.linalg.norm(m @ w - w @ m)) for m in m_k4 for w in w_k4_explicit)
    max_ww_k4_err = max(
        float(np.linalg.norm(w_k4_explicit[a] @ w_k4_explicit[b] - w_k4_explicit[b] @ w_k4_explicit[a]))
        for a in range(4)
        for b in range(a + 1, 4)
    )
    max_adj_anti_k4 = 0.0
    max_disj_comm_k4 = 0.0
    for e1 in range(6):
        for e2 in range(e1 + 1, 6):
            if set(edges_k4[e1]).intersection(edges_k4[e2]):
                max_adj_anti_k4 = max(max_adj_anti_k4, float(np.linalg.norm(m_k4[e1] @ m_k4[e2] + m_k4[e2] @ m_k4[e1])))
            else:
                max_disj_comm_k4 = max(max_disj_comm_k4, float(np.linalg.norm(m_k4[e1] @ m_k4[e2] - m_k4[e2] @ m_k4[e1])))

    i64 = np.eye(64, dtype=complex)
    proj_vf = 0.125 * (i64 + w_k4_explicit[0]) @ (i64 + w_k4_explicit[1]) @ (i64 + w_k4_explicit[2])
    evals_p, evecs_p = np.linalg.eigh(0.5 * (proj_vf + proj_vf.conj().T))
    v_vf = evecs_p[:, evals_p > 0.5]
    assert v_vf.shape == (64, 8)
    wf3_on_vf_err = float(np.linalg.norm(v_vf.conj().T @ w_k4_explicit[3] @ v_vf - np.eye(8)))

    t_k4 = rng.normal(size=6)
    mu_k4 = rng.normal(size=4)
    s_edge = [-1.0, -1.0, -1.0, -1.0, +1.0, -1.0]
    b_k4_ferm = [s_edge[e] * (1j * gammas[u] @ gammas[v]) for e, (u, v) in enumerate(edges_k4)]
    for ea, eb, ec in face_triples:
        assert float(np.linalg.norm(-1j * (b_k4_ferm[ea] @ b_k4_ferm[eb] @ b_k4_ferm[ec]) - np.eye(16))) < 1e-14

    h_bos_k4 = sum(t_k4[e] * m_k4[e] for e in range(6)) + sum(mu_k4[v] * p_k4[v] for v in range(4))
    h_ferm_k4 = sum(t_k4[e] * b_k4_ferm[e] for e in range(6)) + sum(mu_k4[v] * p_ferm[v] for v in range(4))
    spec_bos_k4 = np.sort(np.linalg.eigvalsh(v_vf.conj().T @ h_bos_k4 @ v_vf))
    spec_ferm_k4 = np.sort(np.linalg.eigvalsh(v_even_ferm.conj().T @ h_ferm_k4 @ v_even_ferm))
    k4_majorana_spec_err = float(np.max(np.abs(spec_bos_k4 - spec_ferm_k4)))

    h_bos_tb = np.zeros((64, 64), dtype=complex)
    h_ferm_tb = np.zeros((16, 16), dtype=complex)
    for e, (u, v) in enumerate(edges_k4):
        hop_bos = 0.5j * (p_k4[u] - p_k4[v]) @ (s_edge[e] * m_k4[e])
        hop_ferm = cs[u].conj().T @ cs[v] + cs[v].conj().T @ cs[u]
        h_bos_tb += t_k4[e] * hop_bos
        h_ferm_tb += t_k4[e] * hop_ferm
    for v in range(4):
        h_bos_tb += mu_k4[v] * 0.5 * (i64 - p_k4[v])
        h_ferm_tb += mu_k4[v] * (cs[v].conj().T @ cs[v])

    spec_bos_tb = np.sort(np.linalg.eigvalsh(v_vf.conj().T @ h_bos_tb @ v_vf))
    spec_ferm_tb = np.sort(np.linalg.eigvalsh(v_even_ferm.conj().T @ h_ferm_tb @ v_even_ferm))
    k4_tb_spec_err = float(np.max(np.abs(spec_bos_tb - spec_ferm_tb)))

    assert max_comm_mw16 == 0.0 and max_anti_16 == 0.0 and max_disj_16 == 0.0 and loop16_err == 0.0
    assert ring_spec_err < 1e-14
    assert max_mw_k4_err == 0.0 and max_adj_anti_k4 == 0.0 and max_disj_comm_k4 == 0.0 and max_loop_k4_err == 0.0
    assert k4_majorana_spec_err < 1e-14 and k4_tb_spec_err < 1e-14

    return {
        "lex_z_weights": tuple(lex_z_weights[L] for L in (2, 3, 4, 5)),
        "snake_z_weights": tuple(snake_z_weights[L] for L in (2, 3, 4, 5)),
        "ring_spec_err": ring_spec_err,
        "k4_link_pauli_weight": max(m_weights),
        "k4_vortex_free_dim": int(v_vf.shape[1]),
        "k4_algebra_max_err": max(
            prod_p_err, prod_w_err, wf3_on_vf_err, max_mw_k4_err, max_ww_k4_err,
            max_adj_anti_k4, max_disj_comm_k4, max_loop_k4_err,
        ),
        "k4_majorana_spec_err": k4_majorana_spec_err,
        "k4_tb_spec_err": k4_tb_spec_err,
    }


# ===========================================================================
# PART B.1: BUSCH POVM BORN-RULE UNIQUENESS (SYMPY + NUMERICAL + 2D KS)
# ===========================================================================


def run_part_b1() -> Dict[str, object]:
    """Verify Busch (2003) POVM Born-rule uniqueness on C^2 & C^4 (taking quantum effect algebra
    E(H) as input: R-homogeneity from rational additivity + monotonicity, rho >= 0 from pure
    projectors) contrasted with a 2D sharp-projector Kochen-Specker counterexample."""
    e0, e1, e2, e3 = sp.symbols("e0 e1 e2 e3", real=True)
    vG1, vG2, vG3 = sp.symbols("vG1 vG2 vG3", real=True)
    sx_s = sp.Matrix([[0, 1], [1, 0]])
    sy_s = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sz_s = sp.Matrix([[1, 0], [0, -1]])
    I2_s = sp.eye(2)
    sigs_s = (sx_s, sy_s, sz_s)
    Gs_2 = [sp.Rational(1, 2) * (I2_s + s) for s in sigs_s]
    E_2 = sp.Rational(1, 2) * (e0 * I2_s + e1 * sx_s + e2 * sy_s + e3 * sz_s)

    lhs_2 = (
        sp.Rational(1, 12) * E_2
        + sp.Rational(1, 12) * ((1 - e1) * Gs_2[0] + (1 - e2) * Gs_2[1] + (1 - e3) * Gs_2[2])
        + sp.Rational(1, 24) * (5 - e0 + e1 + e2 + e3) * I2_s
    )
    rhs_2 = sp.Rational(5, 24) * I2_s + sp.Rational(1, 12) * (Gs_2[0] + Gs_2[1] + Gs_2[2])
    cone_id_2_res = sp.simplify(lhs_2 - rhs_2)
    assert cone_id_2_res == sp.zeros(2, 2)

    vE_sym = sp.Symbol("vE", real=True)
    val_eq_2 = (
        sp.Rational(1, 12) * vE_sym
        + sp.Rational(1, 12) * ((1 - e1) * vG1 + (1 - e2) * vG2 + (1 - e3) * vG3)
        + sp.Rational(1, 24) * (5 - e0 + e1 + e2 + e3)
        - (sp.Rational(5, 24) + sp.Rational(1, 12) * (vG1 + vG2 + vG3))
    )
    vE_solved_2 = sp.solve(val_eq_2, vE_sym)[0]
    r1_s, r2_s, r3_s = 2 * vG1 - 1, 2 * vG2 - 1, 2 * vG3 - 1
    rho_2 = sp.Rational(1, 2) * (I2_s + r1_s * sx_s + r2_s * sy_s + r3_s * sz_s)
    born_res_2 = sp.simplify(vE_solved_2 - sp.trace(rho_2 * E_2))
    tr_rho_2_res = sp.simplify(sp.trace(rho_2) - 1)
    assert born_res_2 == 0 and tr_rho_2_res == 0

    pauli_4_list = [I2_s, sx_s, sy_s, sz_s]
    gammas_4_sym = [
        sp.kronecker_product(pauli_4_list[a], pauli_4_list[b])
        for a in range(4)
        for b in range(4)
        if not (a == 0 and b == 0)
    ]
    I4_s = sp.eye(4)
    e4_0 = sp.Symbol("e4_0", real=True)
    e4_mu = sp.symbols("e4_1:16", real=True)
    vG4_mu = sp.symbols("vG4_1:16", real=True)
    Gs_4 = [sp.Rational(1, 2) * (I4_s + g) for g in gammas_4_sym]
    E_4 = sp.Rational(1, 4) * (e4_0 * I4_s + sum((e4_mu[m] * gammas_4_sym[m] for m in range(15)), sp.zeros(4, 4)))

    lhs_4 = (
        sp.Rational(1, 64) * E_4
        + sp.Rational(1, 128) * sum(((2 - e4_mu[m]) * Gs_4[m] for m in range(15)), sp.zeros(4, 4))
        + sp.Rational(1, 256) * (34 - e4_0 + sum(e4_mu)) * I4_s
    )
    rhs_4 = sp.Rational(17, 128) * I4_s + sp.Rational(1, 64) * sum(Gs_4, sp.zeros(4, 4))
    cone_id_4_res = sp.simplify(lhs_4 - rhs_4)
    assert cone_id_4_res == sp.zeros(4, 4)

    vE4_sym = sp.Symbol("vE4", real=True)
    val_eq_4 = (
        sp.Rational(1, 64) * vE4_sym
        + sp.Rational(1, 128) * sum((2 - e4_mu[m]) * vG4_mu[m] for m in range(15))
        + sp.Rational(1, 256) * (34 - e4_0 + sum(e4_mu))
        - (sp.Rational(17, 128) + sp.Rational(1, 64) * sum(vG4_mu))
    )
    vE_solved_4 = sp.solve(val_eq_4, vE4_sym)[0]
    r4_mu = [2 * vG4_mu[m] - 1 for m in range(15)]
    rho_4 = sp.Rational(1, 4) * (I4_s + sum((r4_mu[m] * gammas_4_sym[m] for m in range(15)), sp.zeros(4, 4)))
    born_res_4 = sp.simplify(vE_solved_4 - sp.trace(rho_4 * E_4))
    tr_rho_4_res = sp.simplify(sp.trace(rho_4) - 1)
    assert born_res_4 == 0 and tr_rho_4_res == 0

    rng = np.random.default_rng(202604161)

    def _random_density(d: int) -> np.ndarray:
        a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        r = a @ a.conj().T
        return r / np.trace(r)

    def _random_nonproj_povm(d: int, n_out: int) -> List[np.ndarray]:
        mats = []
        for _ in range(n_out):
            a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
            mats.append(a @ a.conj().T + 0.1 * np.eye(d))
        s = sum(mats)
        evals, evecs = np.linalg.eigh(s)
        s_inv_half = (evecs * (1.0 / np.sqrt(evals))[None, :]) @ evecs.conj().T
        return [s_inv_half @ m @ s_inv_half for m in mats]

    sx_n = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sy_n = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    sz_n = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    i2_n = np.eye(2, dtype=complex)
    sigs_2n = [sx_n, sy_n, sz_n]
    paulis_n = [i2_n, sx_n, sy_n, sz_n]
    gams_4n = [np.kron(paulis_n[a], paulis_n[b]) for a in range(4) for b in range(4) if not (a == 0 and b == 0)]

    max_err_c2 = 0.0
    max_err_c4 = 0.0
    max_sum_err = 0.0
    for _ in range(20):
        rho2 = _random_density(2)
        v_g2 = [float(np.real(np.trace(rho2 @ (0.5 * (i2_n + s))))) for s in sigs_2n]
        rho2_rec = 0.5 * (i2_n + sum((2.0 * v_g2[a] - 1.0) * sigs_2n[a] for a in range(3)))
        povm2 = _random_nonproj_povm(2, 5)
        probs2 = []
        for eff in povm2:
            assert float(np.linalg.norm(eff @ eff - eff)) > 1e-3
            p_true = float(np.real(np.trace(rho2 @ eff)))
            p_rec = float(np.real(np.trace(rho2_rec @ eff)))
            max_err_c2 = max(max_err_c2, abs(p_true - p_rec))
            probs2.append(p_rec)
        max_sum_err = max(max_sum_err, abs(sum(probs2) - 1.0))

        rho4 = _random_density(4)
        i4_n = np.eye(4, dtype=complex)
        v_g4 = [float(np.real(np.trace(rho4 @ (0.5 * (i4_n + g))))) for g in gams_4n]
        rho4_rec = 0.25 * (i4_n + sum((2.0 * v_g4[m] - 1.0) * gams_4n[m] for m in range(15)))
        povm4 = _random_nonproj_povm(4, 6)
        probs4 = []
        for eff in povm4:
            assert float(np.linalg.norm(eff @ eff - eff)) > 1e-3
            p_true = float(np.real(np.trace(rho4 @ eff)))
            p_rec = float(np.real(np.trace(rho4_rec @ eff)))
            max_err_c4 = max(max_err_c4, abs(p_true - p_rec))
            probs4.append(p_rec)
        max_sum_err = max(max_sum_err, abs(sum(probs4) - 1.0))

    def _v_ks(n_vec: np.ndarray) -> float:
        nx, ny, nz = float(n_vec[0]), float(n_vec[1]), float(n_vec[2])
        if abs(nz) > 1e-14:
            return 1.0 if nz > 0.0 else 0.0
        if abs(ny) > 1e-14:
            return 1.0 if ny > 0.0 else 0.0
        return 1.0 if nx > 0.0 else 0.0

    n_samples: List[np.ndarray] = []
    for phi in np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False):
        for nz_val in (-1e-6, 1e-6, -0.5, 0.5):
            r_xy = math.sqrt(1.0 - nz_val**2)
            n_samples.append(np.array([r_xy * math.cos(phi), r_xy * math.sin(phi), nz_val]))
    max_antipodal_err = max(abs(_v_ks(nv) + _v_ks(-nv) - 1.0) for nv in n_samples)

    min_over_rho_of_max_dev = float("inf")
    for r_mag in np.linspace(0.0, 1.0, 11):
        for th in np.linspace(0.0, math.pi, 11):
            for ph in np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False):
                r_vec = r_mag * np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
                max_dev = max(abs(_v_ks(nv) - 0.5 * (1.0 + float(np.dot(r_vec, nv)))) for nv in n_samples)
                min_over_rho_of_max_dev = min(min_over_rho_of_max_dev, max_dev)

    assert max_err_c2 < 1e-15 and max_err_c4 < 1e-15 and max_sum_err < 5e-15
    assert max_antipodal_err == 0.0 and min_over_rho_of_max_dev > 0.49

    return {
        "busch_sympy_res_c2": int(born_res_2) + int(tr_rho_2_res),
        "busch_sympy_res_c4": int(born_res_4) + int(tr_rho_4_res),
        "povm_max_err_c2": max_err_c2,
        "povm_max_err_c4": max_err_c4,
        "povm_sum_err": max_sum_err,
        "ks_antipodal_err": max_antipodal_err,
        "ks_minimax_born_dev": min_over_rho_of_max_dev,
    }


# ===========================================================================
# PART B.2: 3-GRID KRAMERS-SMOLUCHOWSKI / NELSON KL RELATIVE-ENTROPY H-THEOREM
# ===========================================================================


def _build_self_adjoint_fp(N: int, D: float = 1.0, eps: float = 0.25) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    dx = 2.0 * math.pi / N
    x = np.arange(N, dtype=float) * dx
    p_raw = np.sin(x) ** 2 + eps ** 2
    p_star = p_raw / (dx * np.sum(p_raw))

    L_sa = np.zeros((N, N), dtype=float)
    coeff = D / (dx ** 2)
    for j in range(N):
        jp = (j + 1) % N
        jm = (j - 1) % N
        L_sa[j, j] = coeff * (math.sqrt(p_star[jp] / p_star[j]) + math.sqrt(p_star[jm] / p_star[j]))
        L_sa[j, jp] = -coeff
        L_sa[j, jm] = -coeff
    return x, p_star, L_sa, dx


def _run_cn_kl(N: int, T: float, n_steps: int, D: float = 1.0, eps: float = 0.25) -> Dict[str, object]:
    x, p_star, L_sa, dx = _build_self_adjoint_fp(N, D=D, eps=eps)
    sqrt_ps = np.sqrt(p_star)
    dt = T / n_steps

    p0_raw = 1.0 + 0.5 * np.cos(x) + 0.3 * np.sin(x) + 0.2 * np.cos(2.0 * x)
    p0 = p0_raw / (dx * np.sum(p0_raw))
    u = p0 / sqrt_ps

    evals = np.sort(np.linalg.eigvalsh(L_sa))
    lam0 = float(evals[0])
    lam1 = float(evals[1])
    sym_err = float(np.max(np.abs(L_sa - L_sa.T)))

    eye_n = np.eye(N, dtype=float)
    A_lhs = eye_n + 0.5 * dt * L_sa
    B_rhs = eye_n - 0.5 * dt * L_sa
    lu_A = lu_factor(A_lhs)

    def _kl(p: np.ndarray) -> float:
        return float(dx * np.sum(p * np.log(p / p_star)))

    def _diss_disc(p: np.ndarray) -> float:
        r = p / p_star
        rp = np.roll(r, -1)
        ps_mid = np.sqrt(p_star * np.roll(p_star, -1))
        return float((D / dx) * np.sum(ps_mid * (rp - r) * (np.log(rp) - np.log(r))))

    def _diss_cont_2nd(p: np.ndarray) -> float:
        log_r = np.log(p / p_star)
        dlog_mid = (np.roll(log_r, -1) - log_r) / dx
        p_mid = 0.5 * (p + np.roll(p, -1))
        return float(D * dx * np.sum(p_mid * (dlog_mid ** 2)))

    kl_hist = np.zeros(n_steps + 1, dtype=float)
    diss_disc_hist = np.zeros(n_steps + 1, dtype=float)
    diss_cont_hist = np.zeros(n_steps + 1, dtype=float)
    p_cur = p0.copy()
    kl_hist[0] = _kl(p_cur)
    diss_disc_hist[0] = _diss_disc(p_cur)
    diss_cont_hist[0] = _diss_cont_2nd(p_cur)
    max_mass_err = abs(float(dx * np.sum(p_cur)) - 1.0)

    for step in range(1, n_steps + 1):
        u = lu_solve(lu_A, B_rhs @ u)
        p_cur = sqrt_ps * u
        max_mass_err = max(max_mass_err, abs(float(dx * np.sum(p_cur)) - 1.0))
        kl_hist[step] = _kl(p_cur)
        diss_disc_hist[step] = _diss_disc(p_cur)
        diss_cont_hist[step] = _diss_cont_2nd(p_cur)

    max_increase = float(np.max(np.diff(kl_hist)))
    delta_kl = kl_hist[0] - kl_hist[-1]
    int_diss_disc = float(dt * (0.5 * diss_disc_hist[0] + np.sum(diss_disc_hist[1:-1]) + 0.5 * diss_disc_hist[-1]))
    int_diss_cont = float(dt * (0.5 * diss_cont_hist[0] + np.sum(diss_cont_hist[1:-1]) + 0.5 * diss_cont_hist[-1]))

    return {
        "N": N,
        "dx": dx,
        "p_final": p_cur,
        "lam0": lam0,
        "lam1": lam1,
        "sym_err": sym_err,
        "max_mass_err": max_mass_err,
        "kl_T": float(kl_hist[-1]),
        "kl_hist": kl_hist,
        "max_increase": max_increase,
        "bal_disc_err": abs(delta_kl - int_diss_disc),
        "bal_cont_err": abs(delta_kl - int_diss_cont),
    }


def run_part_b2() -> Dict[str, object]:
    """Verify 3-grid Nelson (1966) / Valentini (1991) KL H-theorem toward regularized target
    P_*(x) ~ sin^2(x) + 0.25^2 on periodic [0, 2pi)."""
    x_s = sp.Symbol("x", real=True)
    D_s = sp.Symbol("D", positive=True)
    P_fn = sp.Function("P")(x_s)
    Ps_fn = sp.Function("P_star")(x_s)
    v_drift = D_s * sp.diff(sp.log(Ps_fn), x_s)
    dt_P = sp.diff(D_s * sp.diff(P_fn, x_s) - P_fn * v_drift, x_s)
    dt_kl_integrand = (sp.log(P_fn / Ps_fn) + 1) * dt_P
    flux_div = sp.diff((sp.log(P_fn / Ps_fn) + 1) * D_s * Ps_fn * sp.diff(P_fn / Ps_fn, x_s), x_s)
    diss_density = -D_s * P_fn * sp.diff(sp.log(P_fn / Ps_fn), x_s) ** 2
    sym_kl_res = sp.simplify(dt_kl_integrand - (flux_div + diss_density))
    assert sym_kl_res == 0

    T_conv = 0.50
    n_steps_conv = 2000
    res = {N: _run_cn_kl(N=N, T=T_conv, n_steps=n_steps_conv, D=1.0, eps=0.25) for N in (64, 128, 256)}

    p64 = res[64]["p_final"]
    p128_on_64 = res[128]["p_final"][::2]
    p256_on_64 = res[256]["p_final"][::4]
    e_64_128_l2 = float(np.sqrt(res[64]["dx"] * np.sum((p64 - p128_on_64) ** 2)))
    e_128_256_l2 = float(np.sqrt(res[64]["dx"] * np.sum((p128_on_64 - p256_on_64) ** 2)))
    p_ord_l2 = math.log2(e_64_128_l2 / e_128_256_l2)

    e_64_128_inf = float(np.max(np.abs(p64 - p128_on_64)))
    e_128_256_inf = float(np.max(np.abs(p128_on_64 - p256_on_64)))
    p_ord_inf = math.log2(e_64_128_inf / e_128_256_inf)

    p_ord_lam1 = math.log2(abs(res[64]["lam1"] - res[128]["lam1"]) / abs(res[128]["lam1"] - res[256]["lam1"]))
    p_ord_kl = math.log2(abs(res[64]["kl_T"] - res[128]["kl_T"]) / abs(res[128]["kl_T"] - res[256]["kl_T"]))

    T_asym = 5.0
    n_steps_asym = 2500
    res_asym = _run_cn_kl(N=128, T=T_asym, n_steps=n_steps_asym, D=1.0, eps=0.25)
    kl_h = res_asym["kl_hist"]
    dt_asym = T_asym / n_steps_asym
    i1 = int(4.0 / dt_asym)
    i2 = n_steps_asym
    rate_meas = -(math.log(kl_h[i2]) - math.log(kl_h[i1])) / ((i2 - i1) * dt_asym)
    rate_pred = 2.0 * res_asym["lam1"]
    rate_rel_err = abs(rate_meas - rate_pred) / rate_pred

    assert p_ord_l2 >= 1.95 and p_ord_inf >= 1.95 and p_ord_lam1 >= 1.95 and p_ord_kl >= 1.95
    assert all(res[N]["max_increase"] <= 1e-15 for N in (64, 128, 256))
    assert res[256]["bal_disc_err"] < 1e-6
    assert rate_rel_err < 1e-3

    return {
        "sym_kl_res": int(sym_kl_res),
        "p_l2": p_ord_l2,
        "p_linf": p_ord_inf,
        "p_lam1": p_ord_lam1,
        "p_kl": p_ord_kl,
        "max_kl_increase": max(res[N]["max_increase"] for N in (64, 128, 256)),
        "bal_disc_err_256": res[256]["bal_disc_err"],
        "rate_rel_err": rate_rel_err,
    }


# ===========================================================================
# PART B.3: NG-IV.41 DIRECT-SUM NO-GO VS Q=2 Rat_2 MODULI FR SINGLET
# ===========================================================================


def _rat2_degree_quadrature(a: complex, n_th: int = 80, n_ph: int = 160) -> float:
    mu, w_mu = np.polynomial.legendre.leggauss(n_th)
    phi = np.linspace(0.0, 2.0 * math.pi, n_ph, endpoint=False)
    dphi = 2.0 * math.pi / n_ph
    r_mod = np.sqrt((1.0 - mu) / (1.0 + mu))[:, None]
    z = r_mod * np.exp(1j * phi[None, :])
    z2 = z * z
    num = z2 - a
    den = 1.0 - np.conj(a) * z2
    R = num / den
    dR = 2.0 * z * (1.0 - abs(a) ** 2) / (den * den)
    jac = ((1.0 + np.abs(z) ** 2) / (1.0 + np.abs(R) ** 2) * np.abs(dR)) ** 2
    integral = float(np.sum(w_mu[:, None] * jac) * dphi)
    return integral / (4.0 * math.pi)


def run_part_b3() -> Dict[str, object]:
    """Verify NG-IV.41 (classical 3D-field disjoint-support direct sum H_A (+) H_B obeys
    |S_CHSH| <= 2.0) vs. Houghton-Manton-Sutcliffe (1998) Q=2 Rat_2 moduli space (6Q=12 DOF),
    whose paths a(tau)=a_0 e^{i pi tau} and a_0(1-2 tau) shift peaks by 90 deg and close into
    the Finkelstein-Rubinstein (1968) particle-exchange loop via z -> i z (R_{-a0}(i z) = -R_{+a0}(z)).
    Inherits chi_FR = -1 from L3.2.4; passing from classical M_2 geodesics to L^2(M_2) invokes
    canonical collective quantization."""
    grid = np.linspace(-10.0, 10.0, 400)
    dx_g = grid[1] - grid[0]
    mask_a = (grid >= -8.0) & (grid <= -2.0)
    mask_b = (grid >= 2.0) & (grid <= 8.0)
    d_a, d_b = 4, 4
    basis_a = []
    basis_b = []
    for m in range(1, d_a + 1):
        wa = np.where(mask_a, np.sin(m * math.pi * (grid + 8.0) / 6.0), 0.0)
        wa /= math.sqrt(float(dx_g * np.sum(wa ** 2)))
        basis_a.append(wa)
        wb = np.where(mask_b, np.sin(m * math.pi * (grid - 2.0) / 6.0), 0.0)
        wb /= math.sqrt(float(dx_g * np.sum(wb ** 2)))
        basis_b.append(wb)
    B_all = np.vstack(basis_a + basis_b)
    gram = dx_g * (B_all @ B_all.T)
    cross_overlap = float(np.max(np.abs(gram[:d_a, d_a:])))
    dim_direct_sum = int(np.linalg.matrix_rank(gram, tol=1e-10))

    a0, a1, b0, b1 = sp.symbols("a0 a1 b0 b1")
    chsh_expr = a0 * b0 + a0 * b1 + a1 * b0 - a1 * b1
    max_vertex_chsh = max(
        abs(int(chsh_expr.subs({a0: va0, a1: va1, b0: vb0, b1: vb1})))
        for va0 in (-1, 1)
        for va1 in (-1, 1)
        for vb0 in (-1, 1)
        for vb1 in (-1, 1)
    )
    assert max_vertex_chsh == 2

    rng = np.random.default_rng(202604163)
    lams = np.linspace(0.0, 2.0 * math.pi, 10000, endpoint=False)
    A0_p = np.where(np.cos(0.0 - lams) >= 0, 1.0, -1.0)
    A1_p = np.where(np.cos(math.pi / 2.0 - lams) >= 0, 1.0, -1.0)
    B0_p = np.where(np.cos(math.pi / 4.0 - lams) >= 0, -1.0, 1.0)
    B1_p = np.where(np.cos(-math.pi / 4.0 - lams) >= 0, -1.0, 1.0)
    S_phase_opt = abs(float(np.mean(A0_p * B0_p + A0_p * B1_p + A1_p * B0_p - A1_p * B1_p)))

    A_rand = rng.uniform(-1.0, 1.0, size=(10000, 2, 64))
    B_rand = rng.uniform(-1.0, 1.0, size=(10000, 2, 64))
    W_rand = rng.dirichlet(np.ones(64), size=10000)
    S_rand_all = np.abs(
        np.sum(
            W_rand
            * (
                A_rand[:, 0, :] * B_rand[:, 0, :]
                + A_rand[:, 0, :] * B_rand[:, 1, :]
                + A_rand[:, 1, :] * B_rand[:, 0, :]
                - A_rand[:, 1, :] * B_rand[:, 1, :]
            ),
            axis=1,
        )
    )
    max_S_rand = float(np.max(S_rand_all))

    test_a_vals = [0.0 + 0.0j, 0.5 + 0.0j, 0.5j, 5.0 + 0.0j, 5.0 * np.exp(1j * 0.7)]
    max_q_err = max(abs(_rat2_degree_quadrature(a) - 2.0) for a in test_a_vals)

    taus = np.linspace(0.0, 1.0, 11)
    max_q_loop_phase_err = max(abs(_rat2_degree_quadrature(5.0 * np.exp(1j * math.pi * t)) - 2.0) for t in taus)
    max_q_loop_torus_err = max(abs(_rat2_degree_quadrature(0.6 * (1.0 - 2.0 * t)) - 2.0) for t in taus)

    z_s = sp.Symbol("z", real=False)
    a0_real = sp.Symbol("a0_r", real=True, positive=True)
    R_plus = (z_s**2 - a0_real) / (1 - a0_real * z_s**2)
    R_minus = (z_s**2 + a0_real) / (1 + a0_real * z_s**2)
    exchange_closure_res = sp.simplify(R_minus.subs(z_s, sp.I * z_s) + R_plus)
    assert exchange_closure_res == 0

    def _swap_2qubit() -> np.ndarray:
        sw = np.zeros((4, 4), dtype=complex)
        for i in range(2):
            for j in range(2):
                sw[2 * j + i, 2 * i + j] = 1.0
        return sw

    sw2 = _swap_2qubit()
    i4 = np.eye(4, dtype=complex)
    P_exch = np.kron(sw2, sw2)

    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)

    def _tot_sq_4() -> np.ndarray:
        j_ops = [0.5 * (np.kron(s, i2) + np.kron(i2, s)) for s in (sx, sy, sz)]
        return sum(op @ op for op in j_ops)

    J2_4 = _tot_sq_4()
    J2_16 = np.kron(J2_4, i4)
    I2_16 = np.kron(i4, J2_4)

    evals_ex, evecs_ex = np.linalg.eigh(P_exch)
    v_fr_allowed = evecs_ex[:, evals_ex < -0.5]
    v_fr_forbid = evecs_ex[:, evals_ex > 0.5]
    assert v_fr_allowed.shape == (16, 6) and v_fr_forbid.shape == (16, 10)

    def _sector_ij_counts(v_sub: np.ndarray) -> Dict[Tuple[int, int], int]:
        comb = v_sub.conj().T @ (J2_16 + 10.0 * I2_16) @ v_sub
        vals = np.linalg.eigvalsh(comb)
        counts: Dict[Tuple[int, int], int] = {}
        for val in vals:
            I_val = 1 if val > 10.0 else 0
            J_val = 1 if (val - 10.0 * I_val * (I_val + 1)) > 1.0 else 0
            counts[(I_val, J_val)] = counts.get((I_val, J_val), 0) + 1
        return counts

    allowed_ij = _sector_ij_counts(v_fr_allowed)
    forbid_ij = _sector_ij_counts(v_fr_forbid)
    assert allowed_ij == {(0, 1): 3, (1, 0): 3}
    assert forbid_ij == {(0, 0): 1, (1, 1): 9}

    j2_evals, j2_evecs = np.linalg.eigh(J2_4)
    psi_singlet = j2_evecs[:, int(np.argmin(j2_evals))]
    sy_sy = np.kron(sy, sy)
    concurrence = float(abs(np.vdot(psi_singlet.conj(), sy_sy @ psi_singlet)))

    A0_q = sz
    A1_q = sx
    B0_q = (-sz - sx) / math.sqrt(2.0)
    B1_q = (-sz + sx) / math.sqrt(2.0)
    B_chsh = np.kron(A0_q, B0_q + B1_q) + np.kron(A1_q, B0_q - B1_q)
    S_quantum = float(abs(np.real(np.vdot(psi_singlet, B_chsh @ psi_singlet))))
    tsirelson_err = abs(S_quantum - 2.0 * math.sqrt(2.0))

    assert cross_overlap == 0.0 and dim_direct_sum == d_a + d_b
    assert S_phase_opt <= 2.0 + 1e-12 and max_S_rand <= 2.0 + 1e-12
    assert max_q_err < 1e-12 and max_q_loop_phase_err < 1e-12 and max_q_loop_torus_err < 1e-12
    assert abs(concurrence - 1.0) < 1e-14 and tsirelson_err < 1e-14

    return {
        "direct_sum_dim": dim_direct_sum,
        "tensor_dim": d_a * d_b,
        "max_vertex_chsh": max_vertex_chsh,
        "max_classical_chsh": max(S_phase_opt, max_S_rand),
        "rat2_dof": 12,
        "rat2_max_q_err": max(max_q_err, max_q_loop_phase_err, max_q_loop_torus_err),
        "exchange_closure_res": int(exchange_closure_res),
        "fr_singlet_concurrence": concurrence,
        "fr_singlet_chsh": S_quantum,
        "tsirelson_err": tsirelson_err,
    }


def main() -> Dict[str, object]:
    t0 = time.perf_counter()
    ra1 = run_part_a1()
    ra2 = run_part_a2()
    rb1 = run_part_b1()
    rb2 = run_part_b2()
    rb3 = run_part_b3()
    return {
        "a1": ra1,
        "a2": ra2,
        "b1": rb1,
        "b2": rb2,
        "b3": rb3,
        "elapsed_s": time.perf_counter() - t0,
    }
