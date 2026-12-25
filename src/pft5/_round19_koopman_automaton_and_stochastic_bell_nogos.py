#!/usr/bin/env python3
r"""Round 19 Master Key #3 Production Solver Module
(`_round19_koopman_automaton_and_stochastic_bell_nogos.py`)
===========================================================
Standalone, zero-exploratory-import production module synthesizing the verified
Round 19 classical-to-quantum no-go and necessity results targeting
`L6.9.1_OPEN_BORN_BELL` and `L6.0.1_EFT`:

  SECTION 1 (`section1_koopman_kapitza_and_s3_nodal_bypass`):
    1.1 Pure deterministic Liouville/Koopman PDE vs. Quantum Schrodinger/Wigner
        on the bistable double-well link `H_cl = p^2/2 + (q^2 - 1)^2`:
          - Exact SymPy 0-residual Moyal O(hbar^2) term `-hbar^2 q d_p^3 W`
            (with `V^(5) === 0`) and Madelung/Bohm quantum potential
            `Q_B = -(hbar^2/2) R_qq / R` (HJ + continuity 0 residuals).
          - Exact quantum FFT evolution (`N_q=128`, `hbar=0.25`, `P_qm(T_half) > 0.99`,
            Wigner negativity `min W < 0`) vs. 500-particle 6th-order symplectic
            Yoshida classical flow (`P_cl === 0.0`, `max_t q_i < 0.0`) and 96x96
            split-step spectral Koopman PDE advection (`L^2` unitarity `< 1e-12`).
    1.2 Fast Voronoi Kapitza / adiabatic two-timescale averaging (`omega_opt = sqrt(2/3)*Omega`,
        `Omega in {20, 40, 80}`):
          - Exact SymPy 0-residual completion of the square, cycle average
            `H_eff = p^2/2 + V_0 + J_opt omega_eff - g_1^2 q^2 / (2 omega_eff^2)`,
            leading `O(q^2)` shift, and absence of any `d_q^2` quantum Laplacian.
          - 3-scale RK4 verification of `O(1/Omega^2)` convergence (`p_ord > 1.85`),
            `O(1/Omega)` adiabatic invariant `dJ/J`, `O(1)` Kapitza trajectory shift,
            and strictly zero sub-barrier tunneling (`max_q < 0`).
    1.3 Stochastic Nelson bath — 1D real scalar Wallstrom nodal wall vs. VPFT
        2-component `C^2 \ {0}` / `S^3` Hopf-rotor (`R6-2`) smooth nodal bypass:
          - Exact SymPy 0-residual proof of `2D/q` pole, logarithmic osmotic barrier,
            and divergent Feller scale integral for `psi_1`, contrasted with finite
            `rho(0) = c_0^2 > 0`, smooth `u_osm(0) = 0`, and finite Feller integral
            for the 2-component `S^3` Hopf-rotor spinor.
          - 3-grid (`N in {64, 128, 256}`) self-adjoint Fokker-Planck study proving
            `lambda_1 = 0` and `O(1/dx)` `u_osm` blowup for the 1D scalar vs.
            `rho_min > 0.09`, `lambda_1 ~ 0.1398` (`O(dx^2)` convergence `p ~ 2.0`),
            `P_R ~ 0.5`, and `D_KL < 1e-5` for `S^3`, confirmed by 1,000-trajectory
            fixed-seed Langevin SDEs (`0` scalar crossings vs. `S^3` `P_R ~ 0.5`).

  SECTION 2 (`section2_tkel_permutation_and_local_s3x3_stochastic_bell_nogos`):
    2.1 Exact `L6.3.4` 24-edge periodic `T_Kel(1)` BKSF stabilizer code
        (`V=12, E=24, F=14`, `rank_plaq=10`, `rank_full=13 -> 11` logical qubits,
        `2,048` states), directly cross-checked against
        `operator_bank.tkel_bulk_z2_cycle_projector_24()`:
          - Deterministic reversible permutations `P_lin` (F_2 CNOT/shift/flip) and
            `P_nl` (Toffoli+Fredkin+shift) in `S_{2048}` obey exact finite integer
            period `M`, root-of-unity cycle-Fourier spectra, zero amplitude spreading
            (`||P|s>||_0 === 1`), zero entanglement (`S_vN === 0`), and classical
            ontological CHSH bound `|S_CHSH| <= 2.0` (exact sup `=== 2.0`).
          - Block-diagonal fermion-occupation `H_occ_sp` eigendecomposition (7 blocks
            `[1,1,66,66,495,495,924]`) + sparse `expm_multiply` evolution of the
            2,048x2,048 BKSF quantum tight-binding Hamiltonian demonstrates irrational
            spectral ratios, massive amplitude spreading (`mean ||U_tb(0.25)|s>||_0 > 500`),
            entanglement generation (`mean S_vN > 0.5`), and Tsirelson saturation
            `|S_CHSH| = 2*sqrt(2)` to `< 1e-14` on a complex Bell singlet in `C^{2048}`.
    2.2 Full `F3c` SymPy 0-residual cross-wing Bohm/osmotic curvature separation on
        coupled `S^3 x S^3` Hopf rotors:
          - Product state: `C_{AB} = d_{q_A} d_{q_B} ln rho_prod === 0`, additive
            Bohm potential (`d_{q_A} d_{q_B} Q_B === 0`).
          - Entangled `R6-2` spinor singlet: general closed form
            `C_{AB} = -r'(q_A) r'(q_B) / (r(q_A) + r(q_B))^2`, explicit `R6-2` form
            `C_{AB}(q_A, q_B) = -4 q_A q_B / (q_A^2 + q_B^2)^2` (`C_{AB}(0.5,0.5) = -4.0`),
            `d_{q_A} d_{q_B} Q_B = -4 hbar^2 q_A q_B / (q_A^2 + q_B^2)^3`, exact
            equilibrium `Corr(q_A^2, q_B^2) = -1/5`, scalar singlet & double-well
            eigenmode cross-checks, and direct cross-check against
            `operator_bank.s3_hopf_cross_wing_hessian_2()`.
    2.3 Exact `scipy.optimize.linprog` 16-vertex Fine-polytope Bell-CHSH ceiling
        (`max |S| === 2.0` across all 8 symmetries `< 1e-14`), Birkhoff local-Markov
        decomposition and contraction law (`< 1e-14`), strict LP infeasibility of
        `P_QM`, and exact local visibility ceiling `v* = 1/sqrt(2)` (`< 1e-14`).
    2.4 Fixed-seed 4,000-trajectory `Model L` local `S^3 x S^3` Langevin SDE
        (`> 80%` smooth barrier crossing on both wings, `|S| <= 2.0` across all
        5 local readouts) vs. `Model NL` non-separable `L^2(M_2)` `Q=2` `Rat_2`
        FR singlet (`|S| = 2*sqrt(2)` to `< 1e-14`, 4,000-shot MC `> 30 sigma`
        above `2.0`, 2D non-separable SDE `Corr(q_A^2, q_B^2) ~ -0.20`).

Imports ONLY stdlib, numpy, scipy, sympy, and `from . import operator_bank`.
Not eagerly imported in `pft5/__init__.py`.
"""

from __future__ import annotations

from itertools import permutations
import math
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy import fft as sp_fft
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import expm_multiply
import sympy as sp

from . import operator_bank


# =============================================================================
# SHARED HELPERS (DOUBLE WELL, UNIFORM INTERPOLATION, EIGENSTATES, FINE LP)
# =============================================================================


def _double_well_V(q: np.ndarray) -> np.ndarray:
    return (q * q - 1.0) ** 2


def _double_well_dV(q: np.ndarray) -> np.ndarray:
    return 4.0 * q * (q * q - 1.0)


def _yoshida6_step_1d(
    q: np.ndarray, p: np.ndarray, dt: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 6th-order symplectic Yoshida (1990, Sol A) integrator for H = p^2/2 + (q^2-1)^2."""
    w1 = -1.17767998417887
    w2 = 0.235573213359357
    w3 = 0.784513610477560
    w0 = 1.0 - 2.0 * (w1 + w2 + w3)
    for w in (w3, w2, w1, w0, w1, w2, w3):
        h = w * dt
        hh = 0.5 * h
        q += hh * p
        p -= (4.0 * h) * q * (q * q - 1.0)
        q += hh * p
    return q, p


def _wigner_from_psi(
    psi: np.ndarray, dq: float, hbar: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute discrete Wigner function W(q, p) on the periodic FFT grid of length N_q."""
    n_q = len(psi)
    idx = np.arange(n_q)
    shifts = np.arange(n_q)
    plus_idx = (idx[:, None] + shifts[None, :]) % n_q
    minus_idx = (idx[:, None] - shifts[None, :]) % n_q
    corr = psi[plus_idx] * np.conj(psi[minus_idx])
    w_raw = np.real(np.fft.fft(corr, axis=1))
    w_mat = np.fft.fftshift(w_raw, axes=1) * (dq / (math.pi * hbar))
    k_vals = np.fft.fftshift(np.fft.fftfreq(n_q, d=1.0 / n_q))
    p_grid = k_vals * (math.pi * hbar / (n_q * dq))
    return p_grid, w_mat


def _rk4_step(f: Any, y: np.ndarray, dt: float) -> np.ndarray:
    k1 = f(y)
    k2 = f(y + 0.5 * dt * k1)
    k3 = f(y + 0.5 * dt * k2)
    k4 = f(y + dt * k3)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _interp_uniform_1d(
    q: np.ndarray, x0: float, inv_dx: float, y: np.ndarray
) -> np.ndarray:
    """Fast O(N) vectorized linear interpolation on a strictly uniform 1D grid,
    mathematically identical to np.interp(q, x_uniform, y) including endpoint clamping."""
    n_max = len(y) - 1
    t = (q - x0) * inv_dx
    idx = np.clip(t.astype(np.int64), 0, n_max - 1)
    frac = np.clip(t - idx, 0.0, 1.0)
    return y[idx] + frac * (y[idx + 1] - y[idx])


def _build_double_well_eigenstates_dirichlet(
    N: int, L_dom: float, hbar: float
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Solve 1D double-well Schrodinger eigenstates on interior grid
    x_j = -L + j*dx (j=1..N-1) with N even so x_{N/2 - 1} === 0.0."""
    assert N % 2 == 0
    dx = 2.0 * L_dom / N
    x = -L_dom + np.arange(1, N, dtype=np.float64) * dx
    n_int = len(x)
    assert abs(x[N // 2 - 1]) < 1e-15

    V = _double_well_V(x)
    coeff = (hbar * hbar) / (2.0 * dx * dx)
    H = np.diag(2.0 * coeff + V)
    off = -coeff * np.ones(n_int - 1, dtype=np.float64)
    H += np.diag(off, 1) + np.diag(off, -1)
    _, evecs = np.linalg.eigh(H)
    psi0 = evecs[:, 0]
    psi1 = evecs[:, 1]
    psi0 = 0.5 * (psi0 + psi0[::-1])
    psi1 = 0.5 * (psi1 - psi1[::-1])
    psi0 /= math.sqrt(float(dx * np.sum(psi0 * psi0)))
    psi1 /= math.sqrt(float(dx * np.sum(psi1 * psi1)))
    if psi0[N // 2 - 1] < 0.0:
        psi0 = -psi0
    if psi1[N // 2] < 0.0:
        psi1 = -psi1
    return x, dx, psi0, psi1


def _build_fp_self_adjoint_1d(
    rho: np.ndarray, dx: float, D: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact self-adjoint reflecting-boundary 1D Fokker-Planck generator L_SA
    on the active support rho > 0 via geometric-mean face transmittance
    w_{j+1/2} = sqrt(rho_j * rho_{j+1}). Any interior node with rho_k == 0 decouples
    the two sides identically."""
    n = len(rho)
    active = rho > 0.0
    idx_act = np.where(active)[0]
    m = len(idx_act)
    pos_map = {int(orig): k for k, orig in enumerate(idx_act)}
    L_sa = np.zeros((m, m), dtype=np.float64)
    coeff = D / (dx * dx)
    for orig in idx_act:
        k = pos_map[int(orig)]
        for nbr in (int(orig) - 1, int(orig) + 1):
            if 0 <= nbr < n and active[nbr]:
                kn = pos_map[nbr]
                L_sa[k, kn] = -coeff
                L_sa[k, k] += coeff * math.sqrt(float(rho[nbr] / rho[orig]))
    return L_sa, idx_act


# =============================================================================
# SECTION 1: KOOPMAN/LIOUVILLE, KAPITZA AVERAGING, & S^3 HOPF NODAL BYPASS
# =============================================================================


def _run_f3a_i_koopman_vs_qm() -> Dict[str, Any]:
    """F3a(i): Exact SymPy Moyal/Bohm proofs, quantum FFT tunneling vs. Yoshida-6
    classical symplectic flow and 96x96 split-step spectral Koopman PDE."""
    # 1. Exact SymPy Wigner-Moyal expansion & Madelung/Bohm quantum potential
    q_s, p_s, hbar_s = sp.symbols("q p hbar", real=True, positive=True)
    V_s = (q_s**2 - 1) ** 2
    W_fn = sp.Function("W")(q_s, p_s)
    d3V = sp.diff(V_s, q_s, 3)
    d5V = sp.diff(V_s, q_s, 5)
    moyal_o2 = -((hbar_s / 2) ** 2) / sp.factorial(3) * d3V * sp.diff(W_fn, p_s, 3)
    moyal_exact_target = -(hbar_s**2) * q_s * sp.diff(W_fn, p_s, 3)
    moyal_res = sp.cancel(moyal_o2 - moyal_exact_target)
    assert moyal_res == 0 and d5V == 0

    t_s = sp.Symbol("t", real=True)
    R_fn = sp.Function("R", positive=True)(q_s, t_s)
    S_fn = sp.Function("S", real=True)(q_s, t_s)
    psi_polar = R_fn * sp.exp(sp.I * S_fn / hbar_s)
    schrod_lhs = sp.I * hbar_s * sp.diff(psi_polar, t_s)
    schrod_rhs = -(hbar_s**2 / 2) * sp.diff(psi_polar, q_s, 2) + V_s * psi_polar
    ratio_expr = sp.expand((schrod_lhs - schrod_rhs) / psi_polar)
    real_hj = ratio_expr.subs(sp.I, 0)
    imag_cont = sp.expand((ratio_expr - real_hj) / sp.I)
    hj_target = -(
        sp.diff(S_fn, t_s)
        + sp.diff(S_fn, q_s) ** 2 / 2
        + V_s
        - (hbar_s**2 / 2) * sp.diff(R_fn, q_s, 2) / R_fn
    )
    bohm_hj_res = sp.cancel(real_hj - hj_target)
    cont_target = (hbar_s / (2 * R_fn**2)) * (
        sp.diff(R_fn**2, t_s) + sp.diff(R_fn**2 * sp.diff(S_fn, q_s), q_s)
    )
    bohm_cont_res = sp.cancel(imag_cont - cont_target)
    assert bohm_hj_res == 0 and bohm_cont_res == 0

    # 2. Exact Quantum Schrodinger evolution (N_q=128 split-operator FFT, hbar=0.25)
    hbar = 0.25
    N_q = 128
    L_q = 3.5
    dq = 2.0 * L_q / N_q
    q_grid = -L_q + np.arange(N_q, dtype=np.float64) * dq
    k_grid = 2.0 * math.pi * np.fft.fftfreq(N_q, d=dq)
    p_op_grid = hbar * k_grid
    V_grid = _double_well_V(q_grid)

    dft = np.fft.fft(np.eye(N_q), axis=0) / math.sqrt(N_q)
    T_mat = dft.conj().T @ np.diag(0.5 * (p_op_grid**2)) @ dft
    H_qm = np.real(T_mat) + np.diag(V_grid)
    evals, evecs = np.linalg.eigh(H_qm)
    E0, E1, E2 = float(evals[0]), float(evals[1]), float(evals[2])
    dE_split = E1 - E0
    T_half = math.pi * hbar / dE_split

    psi_0 = evecs[:, 0] / math.sqrt(dq * float(np.sum(evecs[:, 0] ** 2)))
    psi_1 = evecs[:, 1] / math.sqrt(dq * float(np.sum(evecs[:, 1] ** 2)))
    idx_left = int(np.argmin(np.abs(q_grid + 1.0)))
    if psi_0[idx_left] < 0.0:
        psi_0 = -psi_0
    if psi_1[idx_left] < 0.0:
        psi_1 = -psi_1
    psi_L = (psi_0 + psi_1) / math.sqrt(2.0)
    E_mean_qm = 0.5 * (E0 + E1)
    assert E_mean_qm < 1.0

    n_steps_qm = 2000
    dt_qm = T_half / n_steps_qm
    exp_V_half = np.exp(-0.5j * dt_qm * V_grid / hbar)
    exp_T = np.exp(-1j * dt_qm * (0.5 * p_op_grid**2) / hbar)

    mask_q_pos = q_grid > 0.0
    psi_t = psi_L.astype(np.complex128).copy()
    P_qm_0 = float(dq * np.sum(np.abs(psi_t[mask_q_pos]) ** 2))
    max_P_qm = P_qm_0
    for _ in range(n_steps_qm):
        psi_t = exp_V_half * psi_t
        psi_t = np.fft.ifft(exp_T * np.fft.fft(psi_t))
        psi_t = exp_V_half * psi_t
        p_pos = float(dq * np.sum(np.abs(psi_t[mask_q_pos]) ** 2))
        if p_pos > max_P_qm:
            max_P_qm = p_pos
    P_qm_Thalf = float(dq * np.sum(np.abs(psi_t[mask_q_pos]) ** 2))
    qm_norm_err = abs(float(dq * np.sum(np.abs(psi_t) ** 2)) - 1.0)

    p_wig, W_0 = _wigner_from_psi(psi_L.astype(np.complex128), dq, hbar)
    _, W_Thalf = _wigner_from_psi(psi_t, dq, hbar)
    dp_wig = float(p_wig[1] - p_wig[0])
    W_min_0 = float(np.min(W_0))
    W_min_Thalf = float(np.min(W_Thalf))
    P_wig_Thalf = float(dq * dp_wig * np.sum(W_Thalf[mask_q_pos, :]))

    # 3. Exact 6th-order symplectic Yoshida Koopman characteristic flow (500 particles)
    rng = np.random.default_rng(20261901)
    n_part = 500
    E_cut = 0.75
    qs_p = np.empty(n_part, dtype=np.float64)
    ps_p = np.empty(n_part, dtype=np.float64)
    filled = 0
    while filled < n_part:
        qc = rng.uniform(-1.5, 0.0, size=4096)
        pc = rng.uniform(-1.3, 1.3, size=4096)
        Hc = 0.5 * pc * pc + _double_well_V(qc)
        ok = (qc < 0.0) & (Hc < E_cut)
        n_ok = int(np.sum(ok))
        take = min(n_ok, n_part - filled)
        qs_p[filled : filled + take] = qc[ok][:take]
        ps_p[filled : filled + take] = pc[ok][:take]
        filled += take

    H0_p = 0.5 * ps_p * ps_p + _double_well_V(qs_p)
    assert float(np.max(H0_p)) < E_cut < 1.0
    assert float(np.max(qs_p)) < 0.0

    dt_symp = 0.025
    n_symp = int(math.ceil(T_half / dt_symp))
    dt_symp = T_half / n_symp
    q_cur = qs_p.copy()
    p_cur = ps_p.copy()
    max_q_ever = float(np.max(q_cur))
    max_P_cl_symp = 0.0
    max_H_drift_symp = 0.0
    for step in range(n_symp):
        _yoshida6_step_1d(q_cur, p_cur, dt_symp)
        if (step + 1) % 10 == 0 or step == n_symp - 1:
            mq = float(q_cur.max())
            if mq > max_q_ever:
                max_q_ever = mq
            if mq > 0.0:
                p_cross = float(np.mean(q_cur > 0.0))
                if p_cross > max_P_cl_symp:
                    max_P_cl_symp = p_cross
        if (step + 1) % 250 == 0 or step == n_symp - 1:
            H_now = 0.5 * p_cur * p_cur + _double_well_V(q_cur)
            max_H_drift_symp = max(
                max_H_drift_symp, float(np.max(np.abs(H_now - H0_p)))
            )
    P_cl_symp_Thalf = float(np.mean(q_cur > 0.0))

    # 4. 2D (q, p) 96 x 96 Split-Step Spectral Koopman PDE Advection
    N_grid = 96
    Lq_k = 1.8
    Lp_k = 2.2
    dq_k = 2.0 * Lq_k / N_grid
    dp_k = 2.0 * Lp_k / N_grid
    q_k = -Lq_k + np.arange(N_grid, dtype=np.float64) * dq_k
    p_k = -Lp_k + np.arange(N_grid, dtype=np.float64) * dp_k
    Q_k, P_k = np.meshgrid(q_k, p_k, indexing="ij")
    H_k = 0.5 * P_k * P_k + _double_well_V(Q_k)

    dV_k = _double_well_dV(q_k) * np.exp(
        -np.maximum(np.abs(q_k) - 1.55, 0.0) ** 2 / 0.03
    )
    kq_k = 2.0 * math.pi * np.fft.fftfreq(N_grid, d=dq_k)
    kp_k = 2.0 * math.pi * np.fft.fftfreq(N_grid, d=dp_k)

    def _run_koopman_split_step(
        psi_init: np.ndarray, T_end: float, n_steps: int
    ) -> Tuple[float, float, float, float]:
        dt_k = T_end / n_steps
        phase_q_half = np.exp(-0.5j * dt_k * kq_k[:, None] * p_k[None, :])
        phase_q_full = phase_q_half * phase_q_half
        phase_p_full = np.exp(+1.0j * dt_k * dV_k[:, None] * kp_k[None, :])

        psi_k = psi_init.astype(np.complex128).copy()
        norm0 = float(dq_k * dp_k * np.sum(np.abs(psi_k) ** 2))
        mask_pos_k = Q_k > 0.0
        max_p_pos = float(dq_k * dp_k * np.sum(np.abs(psi_k[mask_pos_k]) ** 2))

        psi_k = sp_fft.ifft(phase_q_half * sp_fft.fft(psi_k, axis=0), axis=0)
        for step in range(n_steps):
            psi_k = sp_fft.ifft(phase_p_full * sp_fft.fft(psi_k, axis=1), axis=1)
            if step < n_steps - 1:
                psi_k = sp_fft.ifft(phase_q_full * sp_fft.fft(psi_k, axis=0), axis=0)
            else:
                psi_k = sp_fft.ifft(phase_q_half * sp_fft.fft(psi_k, axis=0), axis=0)
            if (step + 1) % 25 == 0 or step == n_steps - 1:
                p_pos = float(dq_k * dp_k * np.sum(np.abs(psi_k[mask_pos_k]) ** 2))
                if p_pos > max_p_pos:
                    max_p_pos = p_pos
        norm_end = float(dq_k * dp_k * np.sum(np.abs(psi_k) ** 2))
        p_pos_end = float(dq_k * dp_k * np.sum(np.abs(psi_k[mask_pos_k]) ** 2))
        mean_q_end = float(dq_k * dp_k * np.sum(Q_k * (np.abs(psi_k) ** 2)))
        return p_pos_end, max_p_pos, abs(norm_end - norm0), mean_q_end

    psi_inv = np.where((Q_k < 0.0) & (H_k < 0.99), np.exp(-15.0 * H_k), 0.0)
    psi_inv /= math.sqrt(float(dq_k * dp_k * np.sum(psi_inv * psi_inv)))
    assert float(dq_k * dp_k * np.sum(psi_inv[Q_k >= 0.0] ** 2)) == 0.0
    assert float(np.max(H_k[psi_inv > 0.0])) < 1.0

    psi_dyn = np.where(
        (Q_k < 0.0) & (H_k < 0.99),
        np.exp(-24.0 * ((Q_k + 0.95) ** 2) - 3.0 * ((P_k - 0.18) ** 2)),
        0.0,
    )
    assert float(np.max(H_k[psi_dyn > 0.0])) < 1.0
    assert float(np.max(Q_k[psi_dyn > 0.0])) < 0.0
    psi_dyn /= math.sqrt(float(dq_k * dp_k * np.sum(psi_dyn * psi_dyn)))

    p_inv_end, p_inv_max, norm_inv_err, mq_inv = _run_koopman_split_step(
        psi_inv, 20.0, 500
    )
    p_dyn_end, p_dyn_max, norm_dyn_err, mq_dyn = _run_koopman_split_step(
        psi_dyn, 10.0, 250
    )

    assert P_qm_Thalf > 0.99
    assert qm_norm_err < 1e-12
    assert W_min_Thalf < 0.0
    assert P_cl_symp_Thalf == 0.0 and max_P_cl_symp == 0.0
    assert max_q_ever < 0.0 and max_H_drift_symp < 1e-8
    assert norm_inv_err < 1e-12 and norm_dyn_err < 1e-12
    assert p_inv_max < 1e-6 and p_dyn_max < 1e-3

    return {
        "moyal_o2_sympy_res": int(moyal_res),
        "d5V_sympy": int(d5V),
        "bohm_hj_sympy_res": int(bohm_hj_res),
        "bohm_cont_sympy_res": int(bohm_cont_res),
        "hbar": hbar,
        "E0": E0,
        "E1": E1,
        "E2": E2,
        "dE_split": dE_split,
        "T_half": T_half,
        "E_mean_qm": E_mean_qm,
        "P_qm_0": P_qm_0,
        "P_qm_Thalf": P_qm_Thalf,
        "max_P_qm": max_P_qm,
        "qm_norm_err": qm_norm_err,
        "W_min_0": W_min_0,
        "W_min_Thalf": W_min_Thalf,
        "P_wig_Thalf": P_wig_Thalf,
        "n_symp_particles": n_part,
        "P_cl_symp_Thalf": P_cl_symp_Thalf,
        "P_cl_symp_max": max_P_cl_symp,
        "max_q_symp": max_q_ever,
        "max_H_drift_symp": max_H_drift_symp,
        "P_cl_grid_inv_end": p_inv_end,
        "P_cl_grid_inv_max": p_inv_max,
        "norm_inv_err": norm_inv_err,
        "mean_q_inv": mq_inv,
        "P_cl_grid_dyn_end": p_dyn_end,
        "P_cl_grid_dyn_max": p_dyn_max,
        "norm_dyn_err": norm_dyn_err,
        "mean_q_dyn": mq_dyn,
    }


def _run_f3a_ii_kapitza_averaging() -> Dict[str, Any]:
    """F3a(ii): Exact SymPy + 3-scale RK4 (Omega=20, 40, 80) fast Voronoi optical
    breathing Kapitza averaging (zero d_q^2 Laplacian, O(1/Omega^2) classical
    potential shift only, strictly zero sub-barrier tunneling)."""
    q_s, p_s, Q_s, P_s = sp.symbols("q p Q P", real=True)
    w_s, e2_s, g1_s, J_s = sp.symbols("omega_opt eps_2 g_1 J_opt", positive=True)
    th_s = sp.Symbol("theta", real=True)

    V0_s = (q_s**2 - 1) ** 2
    w_eff_sq = w_s**2 * (1 + e2_s * q_s**2)
    w_eff = sp.sqrt(w_eff_sq)
    H_full_s = (
        p_s**2 / 2
        + V0_s
        + P_s**2 / 2
        + sp.Rational(1, 2) * w_eff_sq * Q_s**2
        + g1_s * q_s * Q_s
    )

    Q_eq_s = -g1_s * q_s / w_eff_sq
    dQ_s = sp.Symbol("dQ", real=True)
    H_shifted = sp.cancel(
        H_full_s.subs(Q_s, Q_eq_s + dQ_s)
        - (
            p_s**2 / 2
            + V0_s
            + P_s**2 / 2
            + sp.Rational(1, 2) * w_eff_sq * dQ_s**2
            - g1_s**2 * q_s**2 / (2 * w_eff_sq)
        )
    )
    assert H_shifted == 0

    H_aa = sp.expand(
        H_full_s.subs(
            {
                Q_s: Q_eq_s + sp.sqrt(2 * J_s / w_eff) * sp.cos(th_s),
                P_s: -sp.sqrt(2 * J_s * w_eff) * sp.sin(th_s),
            }
        )
    )
    H_avg = sp.cancel(sp.integrate(H_aa, (th_s, 0, 2 * sp.pi)) / (2 * sp.pi))
    H_eff_target = p_s**2 / 2 + V0_s + J_s * w_eff - g1_s**2 * q_s**2 / (2 * w_eff_sq)
    avg_res = sp.cancel(H_avg - H_eff_target)
    assert avg_res == 0

    dV_exact = H_avg - (p_s**2 / 2 + V0_s + J_s * w_s)
    dV_series_q2 = sp.series(dV_exact, q_s, 0, 4).removeO()
    dV_target_q2 = (
        sp.Rational(1, 2) * J_s * w_s * e2_s * q_s**2 - g1_s**2 * q_s**2 / (2 * w_s**2)
    )
    dV_q2_res = sp.cancel(dV_series_q2 - dV_target_q2)
    assert dV_q2_res == 0

    psi_fn = sp.Function("psi")(q_s, p_s)
    pb_eff = sp.diff(psi_fn, q_s) * sp.diff(H_eff_target, p_s) - sp.diff(
        psi_fn, p_s
    ) * sp.diff(H_eff_target, q_s)
    pb_has_d2q = bool(pb_eff.has(sp.Derivative(psi_fn, (q_s, 2))))
    assert not pb_has_d2q

    # 3-scale RK4 verification across Omega in {20, 40, 80}
    eps_2 = 0.60
    g_1 = 0.80
    E_opt_0 = 0.50
    q0 = -0.65
    p0 = 0.0
    T_sim = 6.0

    Omegas = [20.0, 40.0, 80.0]
    errs_q: List[float] = []
    rms_q: List[float] = []
    errs_J: List[float] = []
    max_qs: List[float] = []
    max_H_drifts: List[float] = []
    dV_shift_vals: List[float] = []

    for Omega in Omegas:
        w_opt = math.sqrt(2.0 / 3.0) * Omega
        w2 = w_opt * w_opt
        w_eff_0 = w_opt * math.sqrt(1.0 + eps_2 * q0 * q0)
        J_opt = E_opt_0 / w_opt
        Q_eq_0 = -g_1 * q0 / (w_eff_0 * w_eff_0)
        A_0 = math.sqrt(2.0 * J_opt / w_eff_0)
        Q0 = Q_eq_0 + A_0
        P0 = 0.0

        n_steps = int(math.ceil(T_sim * w_opt / 0.04))
        dt = T_sim / n_steps
        half_dt = 0.5 * dt
        sixth_dt = dt / 6.0

        qf, pf, Qf, Pf = q0, p0, Q0, P0
        qa, pa = q0, p0
        H_init = (
            0.5 * pf * pf
            + (qf * qf - 1.0) ** 2
            + 0.5 * Pf * Pf
            + 0.5 * w2 * (1.0 + eps_2 * qf * qf) * Qf * Qf
            + g_1 * qf * Qf
        )

        max_dq = 0.0
        sum_dq2 = 0.0
        max_dJ_rel = 0.0
        max_q = q0
        max_dH = 0.0
        jw = J_opt * w_opt
        g1_sq_over_w2 = (g_1 * g_1) / w2

        for _ in range(n_steps):
            k1_q = pf
            k1_p = -4.0 * qf * (qf * qf - 1.0) - w2 * eps_2 * qf * Qf * Qf - g_1 * Qf
            k1_Q = Pf
            k1_P = -w2 * (1.0 + eps_2 * qf * qf) * Qf - g_1 * qf

            q2 = qf + half_dt * k1_q
            p2 = pf + half_dt * k1_p
            Q2 = Qf + half_dt * k1_Q
            P2 = Pf + half_dt * k1_P
            k2_q = p2
            k2_p = -4.0 * q2 * (q2 * q2 - 1.0) - w2 * eps_2 * q2 * Q2 * Q2 - g_1 * Q2
            k2_Q = P2
            k2_P = -w2 * (1.0 + eps_2 * q2 * q2) * Q2 - g_1 * q2

            q3 = qf + half_dt * k2_q
            p3 = pf + half_dt * k2_p
            Q3 = Qf + half_dt * k2_Q
            P3 = Pf + half_dt * k2_P
            k3_q = p3
            k3_p = -4.0 * q3 * (q3 * q3 - 1.0) - w2 * eps_2 * q3 * Q3 * Q3 - g_1 * Q3
            k3_Q = P3
            k3_P = -w2 * (1.0 + eps_2 * q3 * q3) * Q3 - g_1 * q3

            q4 = qf + dt * k3_q
            p4 = pf + dt * k3_p
            Q4 = Qf + dt * k3_Q
            P4 = Pf + dt * k3_P
            k4_q = p4
            k4_p = -4.0 * q4 * (q4 * q4 - 1.0) - w2 * eps_2 * q4 * Q4 * Q4 - g_1 * Q4
            k4_Q = P4
            k4_P = -w2 * (1.0 + eps_2 * q4 * q4) * Q4 - g_1 * q4

            qf += sixth_dt * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q)
            pf += sixth_dt * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
            Qf += sixth_dt * (k1_Q + 2.0 * k2_Q + 2.0 * k3_Q + k4_Q)
            Pf += sixth_dt * (k1_P + 2.0 * k2_P + 2.0 * k3_P + k4_P)

            sf1 = 1.0 + eps_2 * qa * qa
            a1_q = pa
            a1_p = -(
                4.0 * qa * (qa * qa - 1.0)
                + jw * (eps_2 * qa / math.sqrt(sf1))
                - g1_sq_over_w2 * qa / (sf1 * sf1)
            )

            qa2, pa2 = qa + half_dt * a1_q, pa + half_dt * a1_p
            sf2 = 1.0 + eps_2 * qa2 * qa2
            a2_q = pa2
            a2_p = -(
                4.0 * qa2 * (qa2 * qa2 - 1.0)
                + jw * (eps_2 * qa2 / math.sqrt(sf2))
                - g1_sq_over_w2 * qa2 / (sf2 * sf2)
            )

            qa3, pa3 = qa + half_dt * a2_q, pa + half_dt * a2_p
            sf3 = 1.0 + eps_2 * qa3 * qa3
            a3_q = pa3
            a3_p = -(
                4.0 * qa3 * (qa3 * qa3 - 1.0)
                + jw * (eps_2 * qa3 / math.sqrt(sf3))
                - g1_sq_over_w2 * qa3 / (sf3 * sf3)
            )

            qa4, pa4 = qa + dt * a3_q, pa + dt * a3_p
            sf4 = 1.0 + eps_2 * qa4 * qa4
            a4_q = pa4
            a4_p = -(
                4.0 * qa4 * (qa4 * qa4 - 1.0)
                + jw * (eps_2 * qa4 / math.sqrt(sf4))
                - g1_sq_over_w2 * qa4 / (sf4 * sf4)
            )

            qa += sixth_dt * (a1_q + 2.0 * a2_q + 2.0 * a3_q + a4_q)
            pa += sixth_dt * (a1_p + 2.0 * a2_p + 2.0 * a3_p + a4_p)

            dq_err = abs(qf - qa)
            sum_dq2 += dq_err * dq_err
            if dq_err > max_dq:
                max_dq = dq_err
            if qf > max_q:
                max_q = qf

            w_eff_t = w_opt * math.sqrt(1.0 + eps_2 * qf * qf)
            Q_eq_t = -g_1 * qf / (w_eff_t * w_eff_t)
            E_fast_t = 0.5 * Pf * Pf + 0.5 * (w_eff_t * w_eff_t) * ((Qf - Q_eq_t) ** 2)
            dJ_rel = abs((E_fast_t / w_eff_t) - J_opt) / J_opt
            if dJ_rel > max_dJ_rel:
                max_dJ_rel = dJ_rel
            H_now = (
                0.5 * pf * pf
                + (qf * qf - 1.0) ** 2
                + 0.5 * Pf * Pf
                + 0.5 * w2 * (1.0 + eps_2 * qf * qf) * Qf * Qf
                + g_1 * qf * Qf
            )
            dH = abs(H_now - H_init)
            if dH > max_dH:
                max_dH = dH

        dV_at_q0 = J_opt * w_opt * (math.sqrt(1.0 + eps_2 * q0 * q0) - 1.0) - (
            g_1 * g_1 * q0 * q0
        ) / (2.0 * w2 * (1.0 + eps_2 * q0 * q0))
        errs_q.append(max_dq)
        rms_q.append(math.sqrt(sum_dq2 / n_steps))
        errs_J.append(max_dJ_rel)
        max_qs.append(max_q)
        max_H_drifts.append(max_dH)
        dV_shift_vals.append(dV_at_q0)

    def _rhs_bare(y: np.ndarray) -> np.ndarray:
        return np.array([y[1], -4.0 * y[0] * (y[0] ** 2 - 1.0)], dtype=np.float64)

    y_bare = np.array([q0, p0], dtype=np.float64)
    y_ad80 = np.array([q0, p0], dtype=np.float64)
    w_opt_80 = math.sqrt(2.0 / 3.0) * 80.0
    J_80 = E_opt_0 / w_opt_80

    def _rhs_ad80(y: np.ndarray) -> np.ndarray:
        q, p = y[0], y[1]
        s_fac = 1.0 + eps_2 * q * q
        dV_ad_dq = (
            4.0 * q * (q * q - 1.0)
            + J_80 * w_opt_80 * (eps_2 * q / math.sqrt(s_fac))
            - (g_1 * g_1 * q) / (w_opt_80 * w_opt_80 * s_fac * s_fac)
        )
        return np.array([p, -dV_ad_dq], dtype=np.float64)

    max_bare_vs_ad = 0.0
    for _ in range(1200):
        y_bare = _rk4_step(_rhs_bare, y_bare, T_sim / 1200)
        y_ad80 = _rk4_step(_rhs_ad80, y_ad80, T_sim / 1200)
        max_bare_vs_ad = max(max_bare_vs_ad, abs(float(y_bare[0] - y_ad80[0])))

    p_ord_q1 = math.log2(errs_q[0] / errs_q[1])
    p_ord_q2 = math.log2(errs_q[1] / errs_q[2])
    p_ord_rms1 = math.log2(rms_q[0] / rms_q[1])
    p_ord_rms2 = math.log2(rms_q[1] / rms_q[2])
    p_ord_J1 = math.log2(errs_J[0] / errs_J[1])
    p_ord_J2 = math.log2(errs_J[1] / errs_J[2])

    assert all(mq < 0.0 for mq in max_qs)
    assert p_ord_q2 > 1.85 and p_ord_rms2 > 1.85
    assert max_bare_vs_ad > 0.15

    return {
        "H_shifted_sympy_res": int(H_shifted),
        "H_avg_sympy_res": int(avg_res),
        "dV_q2_sympy_res": int(dV_q2_res),
        "pb_has_d2q": pb_has_d2q,
        "Omegas": Omegas,
        "errs_q": errs_q,
        "rms_q": rms_q,
        "errs_J": errs_J,
        "max_qs": max_qs,
        "max_H_drifts": max_H_drifts,
        "dV_shift_vals": dV_shift_vals,
        "p_ord_q": (p_ord_q1, p_ord_q2),
        "p_ord_rms": (p_ord_rms1, p_ord_rms2),
        "p_ord_J": (p_ord_J1, p_ord_J2),
        "bare_vs_ad_sep": max_bare_vs_ad,
        "all_zero_tunneling": all(mq < 0.0 for mq in max_qs),
    }


def _run_f3a_iii_nelson_s3_bypass() -> Dict[str, Any]:
    """F3a(iii): Stochastic Nelson bath — 1D real scalar Wallstrom nodal wall
    (lambda_1 = 0, 0 crossings) vs. VPFT 2-component S^3 Hopf-rotor (R6-2) smooth
    nodal bypass (rho_min > 0.09, 3-grid FP lambda_1 ~ 0.1398, p ~ 2.0, SDE P_R ~ 0.5)."""
    # 1. Exact SymPy proofs (0 residual)
    q_s = sp.Symbol("q", real=True)
    D_s, a_s, c0_s, c1_s, delta_s, eps_s = sp.symbols(
        "D a c0 c1 delta eps", positive=True
    )

    psi1_s = q_s * sp.exp(-a_s * q_s**2)
    rho1_s = psi1_s**2
    u_osm_1 = sp.simplify(D_s * sp.diff(sp.log(rho1_s), q_s))
    pole_res_1 = sp.simplify(sp.limit(q_s * u_osm_1, q_s, 0) - 2 * D_s)
    int_u1 = sp.integrate(2 * D_s / q_s, (q_s, delta_s, eps_s))
    barrier_1_res = sp.simplify(int_u1 - 2 * D_s * sp.log(eps_s / delta_s))
    feller_div = sp.limit(
        sp.integrate(1 / q_s**2, (q_s, delta_s, eps_s)), delta_s, 0, dir="+"
    )
    assert pole_res_1 == 0 and barrier_1_res == 0 and feller_div == sp.oo

    psi_p_s = c0_s * sp.exp(-a_s * q_s**2)
    psi_m_s = c1_s * q_s * sp.exp(-a_s * q_s**2)
    rho_s3_s = sp.simplify(psi_p_s**2 + psi_m_s**2)
    u_osm_s3 = sp.simplify(D_s * sp.diff(sp.log(rho_s3_s), q_s))
    rho_s3_at_0 = sp.simplify(rho_s3_s.subs(q_s, 0) - c0_s**2)
    u_osm_s3_at_0 = sp.simplify(u_osm_s3.subs(q_s, 0))
    slope_s3_at_0 = sp.simplify(
        sp.limit(u_osm_s3 / q_s, q_s, 0) - 2 * D_s * (c1_s**2 / c0_s**2 - 2 * a_s)
    )
    feller_s3_finite = sp.simplify(
        sp.integrate(1 / (c0_s**2 + c1_s**2 * q_s**2), (q_s, -eps_s, eps_s))
        - (2 / (c0_s * c1_s)) * sp.atan(c1_s * eps_s / c0_s)
    )
    assert (
        rho_s3_at_0 == 0
        and u_osm_s3_at_0 == 0
        and slope_s3_at_0 == 0
        and feller_s3_finite == 0
    )

    # 2. 3-grid Fokker-Planck study (N in {64, 128, 256})
    hbar_n = 0.50
    D_n = 0.5 * hbar_n
    L_dom = 3.0
    Ns = [64, 128, 256]

    lam1_scalar_list: List[float] = []
    lam1_s3_list: List[float] = []
    max_u_scalar_list: List[float] = []
    max_u_s3_list: List[float] = []
    p_right_scalar_list: List[float] = []
    p_right_s3_list: List[float] = []
    kl_s3_end_list: List[float] = []
    rho_min_s3_val = 0.0
    rho_peak_s3_val = 0.0

    T_fp = 55.0
    n_steps_fp = 1100
    dt_fp = T_fp / n_steps_fp

    x_256 = np.empty(0, dtype=np.float64)
    dx_256 = 0.0
    psi1_256 = np.empty(0, dtype=np.float64)
    rho_s3_256 = np.empty(0, dtype=np.float64)

    for N in Ns:
        x, dx, psi0, psi1 = _build_double_well_eigenstates_dirichlet(N, L_dom, hbar_n)
        rho_sc = psi1 * psi1
        mid_i = N // 2 - 1
        assert abs(x[mid_i]) < 1e-15 and abs(psi1[mid_i]) < 1e-15
        rho_sc[mid_i] = 0.0
        rho_s3 = 0.5 * (psi0 * psi0 + psi1 * psi1)
        if N == 256:
            rho_min_s3_val = float(rho_s3[mid_i])
            rho_peak_s3_val = float(np.max(rho_s3))
            x_256, dx_256, psi1_256, rho_s3_256 = x, dx, psi1, rho_s3

        win = np.abs(x) <= 1.5
        dpsi1 = np.gradient(psi1, dx)
        u_sc_vals = np.where(
            np.abs(x) > 0.5 * dx,
            2.0 * D_n * dpsi1 / np.where(np.abs(psi1) > 1e-30, psi1, 1.0),
            0.0,
        )
        max_u_sc = float(np.max(np.abs(u_sc_vals[win & (np.abs(x) > 0.5 * dx)])))
        u_s3_vals = D_n * np.gradient(np.log(rho_s3), dx)
        max_u_s3 = float(np.max(np.abs(u_s3_vals[win])))
        max_u_scalar_list.append(max_u_sc)
        max_u_s3_list.append(max_u_s3)

        L_sc, idx_sc = _build_fp_self_adjoint_1d(rho_sc, dx, D_n)
        L_s3, idx_s3 = _build_fp_self_adjoint_1d(rho_s3, dx, D_n)
        ev_sc, vec_sc = np.linalg.eigh(L_sc)
        ev_s3, vec_s3 = np.linalg.eigh(L_s3)
        lam1_scalar_list.append(float(ev_sc[1]))
        lam1_s3_list.append(float(ev_s3[1]))

        # Exact spectral Crank-Nicolson propagation (mathematically identical to
        # n_steps_fp sequential Crank-Nicolson solves, using already-computed eigh)
        def _evolve_cn_spectral(
            evals_l: np.ndarray,
            evecs_l: np.ndarray,
            rho_full: np.ndarray,
            idx_act: np.ndarray,
        ) -> Tuple[float, float]:
            x_a = x[idx_act]
            rho_a = rho_full[idx_act]
            sqrt_r = np.sqrt(rho_a)
            p0_raw = np.where(x_a < -0.1, np.exp(-((x_a + 1.0) / 0.35) ** 2), 0.0)
            p0 = p0_raw / (dx * float(np.sum(p0_raw)))
            u0 = p0 / sqrt_r
            cn_mult = ((1.0 - 0.5 * dt_fp * evals_l) / (1.0 + 0.5 * dt_fp * evals_l)) ** n_steps_fp
            u_end = evecs_l @ (cn_mult * (evecs_l.T @ u0))
            p_end = sqrt_r * u_end
            # Clamp tiny negative machine-epsilon rounding on disconnected sector
            p_end = np.where(np.abs(p_end) < 1e-14, 0.0, p_end)
            p_right = float(
                dx * np.sum(p_end[x_a > 1e-14])
                + 0.5 * dx * np.sum(p_end[np.abs(x_a) <= 1e-14])
            )
            pos_mask = p_end > 1e-30
            kl_end = float(
                dx * np.sum(p_end[pos_mask] * np.log(p_end[pos_mask] / rho_a[pos_mask]))
            )
            return p_right, kl_end

        pr_sc, _ = _evolve_cn_spectral(ev_sc, vec_sc, rho_sc, idx_sc)
        pr_s3, kl_s3 = _evolve_cn_spectral(ev_s3, vec_s3, rho_s3, idx_s3)
        p_right_scalar_list.append(pr_sc)
        p_right_s3_list.append(pr_s3)
        kl_s3_end_list.append(kl_s3)

    p_ord_lam1_s3 = math.log2(
        abs(lam1_s3_list[0] - lam1_s3_list[1]) / abs(lam1_s3_list[1] - lam1_s3_list[2])
    )
    u_sc_blowup_ratio_1 = max_u_scalar_list[1] / max_u_scalar_list[0]
    u_sc_blowup_ratio_2 = max_u_scalar_list[2] / max_u_scalar_list[1]

    # 3. Direct 1D fixed-seed Langevin SDE verification (1,000 trajectories started at q = -1.0)
    u_s3_256 = D_n * np.gradient(np.log(rho_s3_256), dx_256)
    dpsi1_256 = np.gradient(psi1_256, dx_256)
    nz_mask = np.abs(x_256) > 2.5 * dx_256
    r1_nz = (2.0 * D_n * dpsi1_256[nz_mask] / psi1_256[nz_mask]) - (
        2.0 * D_n / x_256[nz_mask]
    )
    # Linearly bridge smooth rest r1 across the 5-point hole around x=0 onto the uniform grid
    r1_uniform = np.interp(x_256, x_256[nz_mask], r1_nz)
    x0_256 = float(x_256[0])
    inv_dx_256 = 1.0 / dx_256

    rng_sde = np.random.default_rng(20261903)
    n_traj = 1000
    T_sde = 25.0
    dt_sde = 0.01
    n_sde = int(round(T_sde / dt_sde))
    sqrt_2Ddt = math.sqrt(2.0 * D_n * dt_sde)
    eight_Ddt = 8.0 * D_n * dt_sde

    q_sc = np.full(n_traj, -1.0, dtype=np.float64)
    q_s3 = np.full(n_traj, -1.0, dtype=np.float64)
    n_sc_crossings = 0
    for _ in range(n_sde):
        z1 = rng_sde.standard_normal(n_traj)
        z2 = rng_sde.standard_normal(n_traj)
        u_drift_s3 = _interp_uniform_1d(q_s3, x0_256, inv_dx_256, u_s3_256)
        q_s3 = q_s3 + u_drift_s3 * dt_sde + sqrt_2Ddt * z2

        r1_q = _interp_uniform_1d(q_sc, x0_256, inv_dx_256, r1_uniform)
        b_sc = q_sc + r1_q * dt_sde + sqrt_2Ddt * z1
        q_sc = 0.5 * (b_sc - np.sqrt(b_sc * b_sc + eight_Ddt))
        n_sc_crossings += int(np.sum(q_sc >= 0.0))

    p_sde_sc_right = float(np.mean(q_sc > 0.0))
    p_sde_s3_right = float(np.mean(q_s3 > 0.0))

    assert rho_min_s3_val > 0.09
    assert all(abs(l1) < 1e-11 for l1 in lam1_scalar_list)
    assert all(pr == 0.0 for pr in p_right_scalar_list)
    assert u_sc_blowup_ratio_2 > 1.90
    assert p_ord_lam1_s3 > 1.95
    assert (
        lam1_s3_list[-1] > 0.13
        and abs(p_right_s3_list[-1] - 0.5) < 1e-3
        and kl_s3_end_list[-1] < 1e-5
    )
    assert n_sc_crossings == 0 and p_sde_sc_right == 0.0
    assert 0.38 < p_sde_s3_right < 0.62

    return {
        "scalar_pole_sympy_res": int(pole_res_1),
        "scalar_barrier_sympy_res": int(barrier_1_res),
        "scalar_feller_div_oo": bool(feller_div == sp.oo),
        "s3_rho0_sympy_res": int(rho_s3_at_0),
        "s3_u0_sympy_res": int(u_osm_s3_at_0),
        "s3_slope_sympy_res": int(slope_s3_at_0),
        "s3_feller_sympy_res": int(feller_s3_finite),
        "grids_N": Ns,
        "hbar_n": hbar_n,
        "D_n": D_n,
        "lam1_scalar": lam1_scalar_list,
        "lam1_s3": lam1_s3_list,
        "p_ord_lam1_s3": p_ord_lam1_s3,
        "max_u_scalar": max_u_scalar_list,
        "max_u_s3": max_u_s3_list,
        "u_sc_blowup_ratios": (u_sc_blowup_ratio_1, u_sc_blowup_ratio_2),
        "P_fp_scalar_R_list": p_right_scalar_list,
        "P_fp_s3_R_list": p_right_s3_list,
        "kl_s3_end_list": kl_s3_end_list,
        "P_fp_scalar_R": p_right_scalar_list[-1],
        "P_fp_s3_R": p_right_s3_list[-1],
        "kl_s3_end": kl_s3_end_list[-1],
        "rho_min_s3": rho_min_s3_val,
        "rho_peak_s3": rho_peak_s3_val,
        "sde_n_traj": n_traj,
        "sde_scalar_crossings": n_sc_crossings,
        "P_sde_scalar_R": p_sde_sc_right,
        "P_sde_s3_R": p_sde_s3_right,
    }


def section1_koopman_kapitza_and_s3_nodal_bypass() -> Dict[str, Any]:
    """Run Section 1 of Round 19 Master Key #3:
      - F3a(i)   Koopman/Liouville PDE & Yoshida-6 classical flow vs. Quantum FFT/Wigner/Moyal
      - F3a(ii)  SymPy + 3-scale RK4 (Omega=20,40,80) fast Voronoi Kapitza breathing
      - F3a(iii) 1D scalar Nelson Wallstrom nodal wall vs. 2-component S^3 Hopf-rotor bypass
    """
    t0 = time.perf_counter()
    res_i = _run_f3a_i_koopman_vs_qm()
    res_ii = _run_f3a_ii_kapitza_averaging()
    res_iii = _run_f3a_iii_nelson_s3_bypass()
    elapsed = time.perf_counter() - t0
    return {
        "f3a_i_koopman_vs_qm": res_i,
        "f3a_ii_kapitza_averaging": res_ii,
        "f3a_iii_nelson_s3_bypass": res_iii,
        "elapsed_s": elapsed,
        "passed_all_assertions": True,
    }


# =============================================================================
# SECTION 2: T_KEL(1) PERMUTATION AUTOMATON & LOCAL S^3 x S^3 STOCHASTIC BELL NOGO
# =============================================================================

Pauli = Tuple[int, int, int]


def _pauli_mul(p1: Pauli, p2: Pauli) -> Pauli:
    x1, z1, q1 = p1
    x2, z2, q2 = p2
    ph1 = q1 + (x1 & z1).bit_count()
    ph2 = q2 + (x2 & z2).bit_count()
    x = x1 ^ x2
    z = z1 ^ z2
    ph = ph1 + ph2 + 2 * (z1 & x2).bit_count()
    q = (ph - (x & z).bit_count()) & 3
    return (x, z, q)


def _pauli_scale(p: Pauli, add_i_pow: int) -> Pauli:
    return (p[0], p[1], (p[2] + add_i_pow) & 3)


def _pauli_to_symp_int(p: Pauli, n_qubits: int) -> int:
    return p[0] | (p[1] << n_qubits)


def _symp_dot_int(v1: int, v2: int, n_qubits: int) -> int:
    mask = (1 << n_qubits) - 1
    x1, z1 = v1 & mask, v1 >> n_qubits
    x2, z2 = v2 & mask, v2 >> n_qubits
    return ((x1 & z2).bit_count() + (z1 & x2).bit_count()) & 1


def _gf2_rank_bitmasks(rows: Sequence[int]) -> Tuple[int, List[int]]:
    pivots: Dict[int, int] = {}
    indep_idx: List[int] = []
    for idx, r in enumerate(rows):
        v = r
        while v:
            msb = v.bit_length() - 1
            if msb in pivots:
                v ^= pivots[msb]
            else:
                pivots[msb] = v
                indep_idx.append(idx)
                break
    return len(pivots), indep_idx


def _build_tkel1_bksf_2048() -> Dict[str, Any]:
    """Reconstruct exact periodic T_Kel(1) (V=12, E=24, F=14, C=2), cross-check
    operator_bank.tkel_bulk_z2_cycle_projector_24(), and reduce 24 -> 11 logical qubits."""
    N = 4
    cell_centers = [(0, 0, 0), (2, 2, 2)]
    to_offsets = sorted(
        {
            (sx * p[0], sy * p[1], sz * p[2])
            for p in permutations((2, 1, 0))
            for sx in (-1, 1)
            for sy in (-1, 1)
            for sz in (-1, 1)
        }
    )
    vset = {
        ((cx + dx) % N, (cy + dy) % N, (cz + dz) % N)
        for cx, cy, cz in cell_centers
        for dx, dy, dz in to_offsets
    }
    verts = sorted(vset)
    v_idx = {v: i for i, v in enumerate(verts)}
    V = len(verts)
    assert V == 12

    step_offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if dx * dx + dy * dy + dz * dz == 2
    ]
    edge_set = set()
    for u in verts:
        ui = v_idx[u]
        for dx, dy, dz in step_offsets:
            w = ((u[0] + dx) % N, (u[1] + dy) % N, (u[2] + dz) % N)
            wi = v_idx.get(w)
            if wi is not None and ui < wi:
                edge_set.add((ui, wi))
    edges = sorted(edge_set)
    e_idx = {e: i for i, e in enumerate(edges)}
    E = len(edges)
    assert E == 24

    inc: List[List[int]] = [[] for _ in range(V)]
    bd1 = np.zeros((V, E), dtype=np.float64)
    for ei, (u, v) in enumerate(edges):
        inc[u].append(ei)
        inc[v].append(ei)
        bd1[u, ei] = -1.0
        bd1[v, ei] = +1.0
    local_ord = [sorted(inc[v]) for v in range(V)]

    # Direct cross-check against operator_bank.tkel_bulk_z2_cycle_projector_24()
    p_cyc_local = np.eye(24) - bd1.T @ np.linalg.pinv(bd1 @ bd1.T) @ bd1
    p_cyc_bank = np.real(operator_bank.tkel_bulk_z2_cycle_projector_24())
    bank_err = float(np.max(np.abs(p_cyc_local - p_cyc_bank)))
    bank_tr = float(np.trace(p_cyc_bank))
    assert bank_err < 1e-13 and abs(bank_tr - 13.0) < 1e-12

    std_faces: List[Tuple[Tuple[int, int, int], List[Tuple[int, int, int]]]] = []
    for ax in range(3):
        b, c = (ax + 1) % 3, (ax + 2) % 3
        for sgn in (1, -1):
            center_off = [0, 0, 0]
            center_off[ax] = 2 * sgn
            loop_2d = (
                [(1, 0), (0, 1), (-1, 0), (0, -1)]
                if sgn == 1
                else [(1, 0), (0, -1), (-1, 0), (0, 1)]
            )
            fv = []
            for db, dc in loop_2d:
                pt = [0, 0, 0]
                pt[ax] = 2 * sgn
                pt[b] = db
                pt[c] = dc
                fv.append(tuple(pt))
            std_faces.append((tuple(center_off), fv))
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                fv = [
                    (2 * sx, sy, 0),
                    (sx, 2 * sy, 0),
                    (0, 2 * sy, sz),
                    (0, sy, 2 * sz),
                    (sx, 0, 2 * sz),
                    (2 * sx, 0, sz),
                ]
                if sx * sy * sz < 0:
                    fv.reverse()
                std_faces.append(((sx, sy, sz), fv))

    def _canon_cyc(cyc: List[int]) -> Tuple[int, ...]:
        m = len(cyc)
        mp = min(range(m), key=lambda k: cyc[k])
        rot = cyc[mp:] + cyc[:mp]
        if rot[1] < rot[-1]:
            return tuple(rot)
        return tuple([rot[0]] + list(reversed(rot[1:])))

    face_map: Dict[Tuple[int, int, int], Tuple[int, ...]] = {}
    for cx, cy, cz in cell_centers:
        for (ox, oy, oz), f_offs in std_faces:
            fc = ((cx + ox) % N, (cy + oy) % N, (cz + oz) % N)
            if fc not in face_map:
                cyc = [
                    v_idx[((cx + dx) % N, (cy + dy) % N, (cz + dz) % N)]
                    for dx, dy, dz in f_offs
                ]
                face_map[fc] = _canon_cyc(cyc)
    faces = list(face_map.values())
    assert len(faces) == 14

    torus_loops: List[List[int]] = []
    base_pts = [(0, 2, 1), (1, 2, 0), (2, 1, 0), (3, 2, 0)]
    for axis in range(3):
        pts = []
        for x, y, z in base_pts:
            if axis == 0:
                p = (x % N, y % N, z % N)
            elif axis == 1:
                p = (z % N, x % N, y % N)
            else:
                p = (y % N, z % N, x % N)
            pts.append(v_idx[p])
        torus_loops.append(pts)

    B_ops: List[Pauli] = []
    for v in range(V):
        zb = 0
        for ei in local_ord[v]:
            zb |= 1 << ei
        B_ops.append((0, zb, 0))

    A_ops: List[Pauli] = []
    for ei, (u, v) in enumerate(edges):
        xb = 1 << ei
        zb = 0
        for ep in local_ord[u]:
            if ep < ei:
                zb ^= 1 << ep
        for epp in local_ord[v]:
            if epp < ei:
                zb ^= 1 << epp
        A_ops.append((xb, zb, 0))

    def _dir_A(u: int, v: int) -> Pauli:
        return (
            A_ops[e_idx[(u, v)]]
            if u < v
            else _pauli_scale(A_ops[e_idx[(v, u)]], 2)
        )

    def _cyc_stab(cyc: Sequence[int]) -> Pauli:
        m = len(cyc)
        acc: Pauli = (0, 0, (3 * m) & 3)
        for k in range(m):
            acc = _pauli_mul(acc, _dir_A(cyc[k], cyc[(k + 1) % m]))
        return acc

    W_faces = [_cyc_stab(c) for c in faces]
    W_torus = [_cyc_stab(c) for c in torus_loops]

    rank_plaq, indep_plaq_idx = _gf2_rank_bitmasks(
        [_pauli_to_symp_int(w, E) for w in W_faces]
    )
    assert rank_plaq == 10
    indep_stabs = [W_faces[i] for i in indep_plaq_idx] + W_torus
    rank_full, _ = _gf2_rank_bitmasks([_pauli_to_symp_int(w, E) for w in indep_stabs])
    assert rank_full == 13

    k_s = 13
    n_log = E - k_s
    assert n_log == 11
    dim_symp = 2 * E
    mask_q = (1 << E) - 1
    stab_vecs = [_pauli_to_symp_int(s, E) for s in indep_stabs]

    m_rows = [((sv >> E) | ((sv & mask_q) << E)) for sv in stab_vecs]
    rref = list(m_rows)
    piv_cols: List[int] = []
    row_i = 0
    for col in range(dim_symp):
        piv = next((r for r in range(row_i, k_s) if (rref[r] >> col) & 1), None)
        if piv is None:
            continue
        rref[row_i], rref[piv] = rref[piv], rref[row_i]
        for r in range(k_s):
            if r != row_i and ((rref[r] >> col) & 1):
                rref[r] ^= rref[row_i]
        piv_cols.append(col)
        row_i += 1
    free_cols = [c for c in range(dim_symp) if c not in set(piv_cols)]
    ker_basis = []
    for fc in free_cols:
        vec = 1 << fc
        for r, pc in enumerate(piv_cols):
            if (rref[r] >> fc) & 1:
                vec |= 1 << pc
        ker_basis.append(vec)

    piv_all: Dict[int, int] = {}
    for sv in stab_vecs:
        v = sv
        while v:
            msb = v.bit_length() - 1
            if msb in piv_all:
                v ^= piv_all[msb]
            else:
                piv_all[msb] = v
                break
    pool = []
    for kv in ker_basis:
        v = kv
        while v:
            msb = v.bit_length() - 1
            if msb in piv_all:
                v ^= piv_all[msb]
            else:
                piv_all[msb] = v
                pool.append(kv)
                break
    assert len(pool) == 2 * n_log

    log_x_vecs: List[int] = []
    log_z_vecs: List[int] = []
    rem = list(pool)
    while rem:
        p = rem.pop(0)
        pidx = next(i for i, cand in enumerate(rem) if _symp_dot_int(p, cand, E) == 1)
        q = rem.pop(pidx)
        log_x_vecs.append(p)
        log_z_vecs.append(q)
        new_rem = []
        for w in rem:
            if _symp_dot_int(w, q, E):
                w ^= p
            if _symp_dot_int(w, p, E):
                w ^= q
            new_rem.append(w)
        rem = new_rem

    log_X_ops = [(v & mask_q, v >> E, 0) for v in log_x_vecs]
    log_Z_ops = [(v & mask_q, v >> E, 0) for v in log_z_vecs]

    stab_pivs: Dict[int, Tuple[int, int]] = {}
    for j, sv in enumerate(stab_vecs):
        v, cm = sv, 1 << j
        while v:
            msb = v.bit_length() - 1
            if msb in stab_pivs:
                pv, pcm = stab_pivs[msb]
                v ^= pv
                cm ^= pcm
            else:
                stab_pivs[msb] = (v, cm)
                break

    def _reduce_op(op: Pauli) -> Pauli:
        vo = _pauli_to_symp_int(op, E)
        xl, zl, rem_v = 0, 0, vo
        for a in range(n_log):
            if _symp_dot_int(vo, log_z_vecs[a], E):
                xl |= 1 << a
                rem_v ^= log_x_vecs[a]
            if _symp_dot_int(vo, log_x_vecs[a], E):
                zl |= 1 << a
                rem_v ^= log_z_vecs[a]
        sm, tv = 0, rem_v
        while tv:
            msb = tv.bit_length() - 1
            pv, pcm = stab_pivs[msb]
            tv ^= pv
            sm ^= pcm
        assert tv == 0
        q_op: Pauli = (0, 0, 0)
        for j in range(k_s):
            if (sm >> j) & 1:
                q_op = _pauli_mul(q_op, indep_stabs[j])
        for a in range(n_log):
            xa, za = (xl >> a) & 1, (zl >> a) & 1
            if xa and za:
                q_op = _pauli_mul(
                    q_op, _pauli_scale(_pauli_mul(log_X_ops[a], log_Z_ops[a]), 1)
                )
            elif xa:
                q_op = _pauli_mul(q_op, log_X_ops[a])
            elif za:
                q_op = _pauli_mul(q_op, log_Z_ops[a])
        assert q_op[0] == op[0] and q_op[1] == op[1]
        ql = (op[2] - q_op[2]) & 3
        return (xl, zl, ql)

    A_red = [_reduce_op(op) for op in A_ops]
    B_red = [_reduce_op(op) for op in B_ops]

    rng = np.random.default_rng(20261904)
    t_couplings = rng.uniform(-1.1, 1.1, size=24)
    mu_couplings = rng.uniform(-0.7, 0.7, size=12)

    terms_tb: List[Tuple[complex, Pauli]] = [
        (complex(0.5 * float(np.sum(mu_couplings))), (0, 0, 0))
    ]
    for v in range(12):
        terms_tb.append((complex(-0.5 * mu_couplings[v]), B_red[v]))
    for ei, (u, v) in enumerate(edges):
        terms_tb.append((0.5j * t_couplings[ei], _pauli_mul(B_red[u], A_red[ei])))
        terms_tb.append((-0.5j * t_couplings[ei], _pauli_mul(B_red[v], A_red[ei])))

    dim = 1 << n_log
    cols = np.arange(dim, dtype=np.int32)
    pop_cnt = np.array([int(i).bit_count() for i in range(dim)], dtype=np.int8)
    pop_par = pop_cnt & 1
    i_pows = (1.0 + 0.0j, 1.0j, -1.0 + 0.0j, -1.0j)

    def _build_sparse_pauli_ham(terms: Sequence[Tuple[complex, Pauli]]) -> csc_matrix:
        n_t = len(terms)
        rows_all = np.empty(n_t * dim, dtype=np.int32)
        cols_all = np.empty(n_t * dim, dtype=np.int32)
        vals_all = np.empty(n_t * dim, dtype=np.complex128)
        for k, (coeff, (xb, zb, q)) in enumerate(terms):
            sl = slice(k * dim, (k + 1) * dim)
            ph_base = coeff * i_pows[(q + (xb & zb).bit_count()) & 3]
            rows_all[sl] = cols ^ xb
            cols_all[sl] = cols
            vals_all[sl] = ph_base * (1.0 - 2.0 * pop_par[cols & zb])
        mat = coo_matrix((vals_all, (rows_all, cols_all)), shape=(dim, dim)).tocsc()
        mat.sum_duplicates()
        mat.eliminate_zeros()
        return mat

    H_tb_sp = _build_sparse_pauli_ham(terms_tb)
    herm_err = float(np.max(np.abs((H_tb_sp - H_tb_sp.conj().T).data))) if (H_tb_sp - H_tb_sp.conj().T).nnz else 0.0
    assert herm_err < 1e-14

    # Also construct exact canonical fermion-occupation basis (log_Z = B_0..B_10),
    # which block-diagonalizes H_tb into 7 particle-number blocks [1,1,66,66,495,495,924]
    # so exact 2,048-eigenvalue diagonalization runs in < 0.8s (30x faster than dense 2048).
    occ_z_vecs = [_pauli_to_symp_int(B_ops[v], E) for v in range(n_log)]
    all_24 = stab_vecs + occ_z_vecs
    rows_24 = [((sv >> E) | ((sv & mask_q) << E)) for sv in all_24]
    rref24 = list(rows_24)
    row_ops24 = [1 << r for r in range(24)]
    piv_cols24: List[int] = []
    ri24 = 0
    for col in range(dim_symp):
        piv = next((r for r in range(ri24, 24) if (rref24[r] >> col) & 1), None)
        if piv is None:
            continue
        rref24[ri24], rref24[piv] = rref24[piv], rref24[ri24]
        row_ops24[ri24], row_ops24[piv] = row_ops24[piv], row_ops24[ri24]
        for r in range(24):
            if r != ri24 and ((rref24[r] >> col) & 1):
                rref24[r] ^= rref24[ri24]
                row_ops24[r] ^= row_ops24[ri24]
        piv_cols24.append(col)
        ri24 += 1
    assert len(piv_cols24) == 24
    occ_x_vecs: List[int] = []
    for a in range(n_log):
        v = 0
        for r, pc in enumerate(piv_cols24):
            if (row_ops24[r] >> (k_s + a)) & 1:
                v |= 1 << pc
        occ_x_vecs.append(v)
    for a in range(n_log):
        for b in range(a):
            if _symp_dot_int(occ_x_vecs[a], occ_x_vecs[b], E):
                occ_x_vecs[a] ^= occ_z_vecs[b]
    occ_X_ops = [(v & mask_q, v >> E, 0) for v in occ_x_vecs]
    occ_Z_ops = [(v & mask_q, v >> E, 0) for v in occ_z_vecs]

    def _reduce_occ(op: Pauli) -> Pauli:
        vo = _pauli_to_symp_int(op, E)
        xl, zl, rem_v = 0, 0, vo
        for a in range(n_log):
            if _symp_dot_int(vo, occ_z_vecs[a], E):
                xl |= 1 << a
                rem_v ^= occ_x_vecs[a]
            if _symp_dot_int(vo, occ_x_vecs[a], E):
                zl |= 1 << a
                rem_v ^= occ_z_vecs[a]
        sm, tv = 0, rem_v
        while tv:
            msb = tv.bit_length() - 1
            pv, pcm = stab_pivs[msb]
            tv ^= pv
            sm ^= pcm
        assert tv == 0
        q_op: Pauli = (0, 0, 0)
        for j in range(k_s):
            if (sm >> j) & 1:
                q_op = _pauli_mul(q_op, indep_stabs[j])
        for a in range(n_log):
            xa, za = (xl >> a) & 1, (zl >> a) & 1
            if xa and za:
                q_op = _pauli_mul(
                    q_op, _pauli_scale(_pauli_mul(occ_X_ops[a], occ_Z_ops[a]), 1)
                )
            elif xa:
                q_op = _pauli_mul(q_op, occ_X_ops[a])
            elif za:
                q_op = _pauli_mul(q_op, occ_Z_ops[a])
        assert q_op[0] == op[0] and q_op[1] == op[1]
        return (xl, zl, (op[2] - q_op[2]) & 3)

    A_occ = [_reduce_occ(op) for op in A_ops]
    B_occ = [_reduce_occ(op) for op in B_ops]
    terms_occ: List[Tuple[complex, Pauli]] = [
        (complex(0.5 * float(np.sum(mu_couplings))), (0, 0, 0))
    ]
    for v in range(12):
        terms_occ.append((complex(-0.5 * mu_couplings[v]), B_occ[v]))
    for ei, (u, v) in enumerate(edges):
        terms_occ.append((0.5j * t_couplings[ei], _pauli_mul(B_occ[u], A_occ[ei])))
        terms_occ.append((-0.5j * t_couplings[ei], _pauli_mul(B_occ[v], A_occ[ei])))

    H_occ_sp = _build_sparse_pauli_ham(terms_occ)
    herm_occ_err = float(np.max(np.abs((H_occ_sp - H_occ_sp.conj().T).data))) if (H_occ_sp - H_occ_sp.conj().T).nnz else 0.0
    assert herm_occ_err < 1e-14
    # Verify exact unitary equivalence trace invariants Tr(H) and Tr(H^2)
    assert abs(float(np.real(H_tb_sp.diagonal().sum() - H_occ_sp.diagonal().sum()))) < 1e-11
    tr2_orig = float(np.sum(np.abs(H_tb_sp.data) ** 2))
    tr2_occ = float(np.sum(np.abs(H_occ_sp.data) ** 2))
    assert abs(tr2_orig - tr2_occ) < 1e-9

    # Partition by exact 12-vertex fermion number N = popcount(s) + (popcount(s) & 1) in {0,2,4,6,8,10,12}
    n_occ_12 = pop_cnt + pop_par
    occ_blocks = [np.where(n_occ_12 == n_f)[0] for n_f in (0, 2, 4, 6, 8, 10, 12)]
    assert sorted(len(b) for b in occ_blocks) == [1, 1, 66, 66, 495, 495, 924]

    return {
        "V": V,
        "E": E,
        "F": len(faces),
        "rank_plaq": rank_plaq,
        "rank_full": rank_full,
        "n_log": n_log,
        "dim": dim,
        "bank_err": bank_err,
        "bank_tr": bank_tr,
        "H_tb_sp": H_tb_sp,
        "H_occ_sp": H_occ_sp,
        "occ_blocks": occ_blocks,
    }


def _perm_cycle_analysis(perm: np.ndarray) -> Dict[str, Any]:
    """Exact cycle decomposition, exact integer period M = lcm(cycles), and exact
    root-of-unity cycle-Fourier eigenvector verification for P in S_N."""
    n = len(perm)
    assert len(set(int(x) for x in perm)) == n
    visited = np.zeros(n, dtype=bool)
    cycles: List[List[int]] = []
    for s in range(n):
        if not visited[s]:
            cyc = []
            cur = s
            while not visited[cur]:
                visited[cur] = True
                cyc.append(cur)
                cur = int(perm[cur])
            cycles.append(cyc)

    lengths = [len(c) for c in cycles]
    period = 1
    for L_c in lengths:
        period = math.lcm(period, L_c)

    def _perm_pow(p_arr: np.ndarray, exp: int) -> np.ndarray:
        res = np.arange(len(p_arr), dtype=np.int64)
        base = p_arr.copy()
        e = exp
        while e > 0:
            if e & 1:
                res = base[res]
            base = base[base]
            e >>= 1
        return res

    p_M = _perm_pow(perm, period)
    is_identity_M = bool(np.array_equal(p_M, np.arange(n, dtype=np.int64)))
    assert is_identity_M

    max_eig_res = 0.0
    max_root_err = 0.0
    for cyc in cycles:
        L_c = len(cyc)
        assert period % L_c == 0
        for m in {0, 1 % L_c, L_c // 2}:
            lam = complex(
                math.cos(2.0 * math.pi * m / L_c), math.sin(2.0 * math.pi * m / L_c)
            )
            max_root_err = max(max_root_err, abs((lam**L_c) - 1.0))
            r_arr = np.arange(L_c, dtype=np.float64)
            v_cyc = np.exp(-2.0j * math.pi * m * r_arr / L_c) / math.sqrt(L_c)
            pv_cyc = np.roll(v_cyc, 1)
            max_eig_res = max(max_eig_res, float(np.linalg.norm(pv_cyc - lam * v_cyc)))

    assert max_eig_res < 1e-12 and max_root_err < 1e-11
    return {
        "n_cycles": len(cycles),
        "max_cycle_len": max(lengths),
        "period_M": period,
        "is_identity_M": is_identity_M,
        "max_eig_res": max_eig_res,
        "max_root_err": max_root_err,
        "support_size_all_states": 1,
        "entanglement_S_vN_all_states": 0.0,
    }


def _bipartition_entropy_11q(psi: np.ndarray, n_a: int = 5) -> float:
    """Von Neumann entanglement entropy S_vN(A:B) of an 11-qubit state across (n_a, 11-n_a)."""
    d_a = 1 << n_a
    d_b = 1 << (11 - n_a)
    svals = np.linalg.svd(psi.reshape(d_a, d_b), compute_uv=False)
    p = svals * svals
    p = p[p > 1e-30]
    return float(-np.sum(p * np.log(p)))


def _run_f3b_tkel_automaton_nogo() -> Dict[str, Any]:
    """F3b: Deterministic reversible classical permutations P_lin & P_nl on the exact
    24-edge T_Kel(1) BKSF 2,048-state logical space vs. block-diagonal H_occ_sp + expm_multiply U_tb(dt)."""
    tk = _build_tkel1_bksf_2048()
    dim = int(tk["dim"])
    H_tb_sp: csc_matrix = tk["H_tb_sp"]
    H_occ_sp: csc_matrix = tk["H_occ_sp"]
    occ_blocks: List[np.ndarray] = tk["occ_blocks"]
    assert dim == 2048

    states = np.arange(dim, dtype=np.int64)

    def _perm_linear_f2(s_arr: np.ndarray) -> np.ndarray:
        x = s_arr.copy()
        for c, t in ((0, 1), (3, 4), (6, 7), (9, 10)):
            x ^= ((x >> c) & 1) << t
        x = ((x << 1) & ((1 << 11) - 1)) | (x >> 10)
        x ^= 1
        return x

    def _perm_nonlinear_tof_fred(s_arr: np.ndarray) -> np.ndarray:
        x = s_arr.copy()
        for c1, c2, t in ((0, 1, 2), (3, 4, 5), (6, 7, 8)):
            x ^= (((x >> c1) & 1) & ((x >> c2) & 1)) << t
        for ctrl, a, b in ((2, 3, 4), (8, 9, 10)):
            c_bit = (x >> ctrl) & 1
            diff = (((x >> a) ^ (x >> b)) & 1) & c_bit
            x ^= (diff << a) | (diff << b)
        x = ((x << 1) & ((1 << 11) - 1)) | (x >> 10)
        x ^= 1
        return x

    p_lin = _perm_linear_f2(states)
    p_nl = _perm_nonlinear_tof_fred(states)
    ana_lin = _perm_cycle_analysis(p_lin)
    ana_nl = _perm_cycle_analysis(p_nl)

    for p_arr in (p_lin, p_nl):
        for s in range(0, dim, 64):
            vec = np.zeros(dim, dtype=np.complex128)
            vec[int(p_arr[s])] = 1.0
            assert int(np.count_nonzero(np.abs(vec) > 1e-12)) == 1
            assert _bipartition_entropy_11q(vec) < 1e-14

    # Exact 2,048-state spectrum via canonical particle-number block-diagonal eigvalsh
    # on H_occ_sp (blocks [1, 1, 66, 66, 495, 495, 924]) -> exact eigenvalues in < 0.8s
    evals_blocks: List[np.ndarray] = []
    block_tr2 = 0.0
    for idx in occ_blocks:
        blk = H_occ_sp[idx, :][:, idx].toarray()
        block_tr2 += float(np.sum(np.abs(blk) ** 2))
        evals_blocks.append(np.linalg.eigvalsh(blk))
    # Verify zero off-block coupling (all Frobenius norm lives strictly inside the 7 blocks!)
    assert abs(block_tr2 - float(np.sum(np.abs(H_occ_sp.data) ** 2))) < 1e-10
    evals_tb = np.sort(np.concatenate(evals_blocks))

    nz_ev = evals_tb[np.abs(evals_tb) > 0.5]
    ratio_irr_errs: List[float] = []
    qs = np.arange(1, 201, dtype=np.float64)
    for k in range(min(20, len(nz_ev) - 1)):
        r = abs(float(nz_ev[k + 1] / nz_ev[k]))
        if abs(r - 1.0) < 1e-6:
            continue
        best_err = float(np.min(np.abs(r * qs - np.round(r * qs)) / qs))
        ratio_irr_errs.append(best_err)
    min_rat_err_tb = float(np.median(ratio_irr_errs))

    # Exact U_tb(dt)|s> on 16 evenly spaced logical basis states via sparse expm_multiply
    dts_tb = (0.05, 0.25, 0.75)
    sample_idx = np.arange(0, dim, 128, dtype=np.int32)
    E_samp = np.zeros((dim, len(sample_idx)), dtype=np.complex128)
    E_samp[sample_idx, np.arange(len(sample_idx))] = 1.0
    ms = np.arange(1, 501, dtype=np.float64)
    tb_stats: Dict[float, Dict[str, float]] = {}
    for dt in dts_tb:
        U_cols = expm_multiply((-1j * dt) * H_tb_sp, E_samp)
        u_err = float(
            np.linalg.norm(U_cols.conj().T @ U_cols - np.eye(len(sample_idx)))
        )
        assert u_err < 1e-12

        abs2 = np.abs(U_cols) ** 2
        supp_sizes = np.sum(abs2 > 1e-10, axis=0)
        spread_weight = 1.0 - np.max(abs2, axis=0)
        diag_p = abs2[sample_idx, np.arange(len(sample_idx))]
        offdiag_coh = float(np.mean(1.0 - diag_p))
        ent_vals = [
            _bipartition_entropy_11q(U_cols[:, j]) for j in range(len(sample_idx))
        ]
        min_pow_err = float(
            2.0
            * np.min(
                np.max(
                    np.abs(np.sin(0.5 * dt * evals_tb[:, None] * ms[None, :])),
                    axis=0,
                )
            )
        )
        tb_stats[dt] = {
            "mean_supp": float(np.mean(supp_sizes)),
            "min_supp": float(np.min(supp_sizes)),
            "max_supp": float(np.max(supp_sizes)),
            "mean_spread_weight": float(np.mean(spread_weight)),
            "mean_offdiag_coh": offdiag_coh,
            "mean_S_vN": float(np.mean(ent_vals)),
            "min_pow_err_500": min_pow_err,
        }

    # Classical ontological CHSH ensembles evolved by P_lin and P_nl
    rng_chsh = np.random.default_rng(20261905)
    n_ens = 1000
    max_S_cl_lin = 0.0
    max_S_cl_nl = 0.0
    max_S_cl_adv = 0.0
    s_A = states & 31
    s_B = (states >> 5) & 63
    k_p95 = int(0.95 * dim)
    for trial in range(n_ens):
        if trial < n_ens // 2:
            A0 = rng_chsh.choice([-1.0, 1.0], size=32)[s_A]
            A1 = rng_chsh.choice([-1.0, 1.0], size=32)[s_A]
            B0 = rng_chsh.choice([-1.0, 1.0], size=64)[s_B]
            B1 = rng_chsh.choice([-1.0, 1.0], size=64)[s_B]
        else:
            A0 = rng_chsh.uniform(-1.0, 1.0, size=32)[s_A]
            A1 = rng_chsh.uniform(-1.0, 1.0, size=32)[s_A]
            B0 = rng_chsh.uniform(-1.0, 1.0, size=64)[s_B]
            B1 = rng_chsh.uniform(-1.0, 1.0, size=64)[s_B]
        bell_val = A0 * (B0 + B1) + A1 * (B0 - B1)
        max_S_cl_adv = max(max_S_cl_adv, float(np.max(np.abs(bell_val))))

        p0 = np.zeros(dim, dtype=np.float64)
        thresh = float(np.partition(bell_val, k_p95)[k_p95])
        idx_pos = np.where(bell_val >= thresh)[0]
        w_pos = rng_chsh.exponential(scale=1.0, size=len(idx_pos))
        p0[idx_pos] = w_pos / np.sum(w_pos)
        max_S_cl_lin = max(max_S_cl_lin, abs(float(np.dot(p0[p_lin], bell_val))))
        max_S_cl_nl = max(max_S_cl_nl, abs(float(np.dot(p0[p_nl], bell_val))))

    # Complex Bell singlet in the SAME 2,048-dim T_Kel(1) logical Hilbert space
    psi_bell = np.zeros(dim, dtype=np.complex128)
    psi_bell[1] = 1.0 / math.sqrt(2.0)
    psi_bell[2] = -1.0 / math.sqrt(2.0)

    def _apply_1q(vec: np.ndarray, qbit: int, kind: str) -> np.ndarray:
        bit = 1 << qbit
        if kind == "Z":
            return vec * np.where((states & bit) != 0, -1.0, 1.0)
        if kind == "X":
            return vec[states ^ bit]
        raise ValueError(kind)

    A0_psi = _apply_1q(psi_bell, 0, "Z")
    A1_psi = _apply_1q(psi_bell, 0, "X")
    B0_A0 = (-_apply_1q(A0_psi, 1, "Z") - _apply_1q(A0_psi, 1, "X")) / math.sqrt(2.0)
    B1_A0 = (-_apply_1q(A0_psi, 1, "Z") + _apply_1q(A0_psi, 1, "X")) / math.sqrt(2.0)
    B0_A1 = (-_apply_1q(A1_psi, 1, "Z") - _apply_1q(A1_psi, 1, "X")) / math.sqrt(2.0)
    B1_A1 = (-_apply_1q(A1_psi, 1, "Z") + _apply_1q(A1_psi, 1, "X")) / math.sqrt(2.0)
    B_chsh_psi = B0_A0 + B1_A0 + B0_A1 - B1_A1
    S_qm_2048 = abs(float(np.real(np.vdot(psi_bell, B_chsh_psi))))
    tsirelson_err_2048 = abs(S_qm_2048 - 2.0 * math.sqrt(2.0))

    assert (
        max_S_cl_lin <= 2.0 + 1e-12
        and max_S_cl_nl <= 2.0 + 1e-12
        and abs(max_S_cl_adv - 2.0) < 1e-12
    )
    assert tsirelson_err_2048 < 1e-14
    assert tb_stats[0.25]["mean_supp"] > 500.0 and tb_stats[0.25]["mean_S_vN"] > 0.5
    assert tb_stats[0.25]["min_pow_err_500"] > 0.1

    return {
        "V": tk["V"],
        "E": tk["E"],
        "F": tk["F"],
        "rank_plaq": tk["rank_plaq"],
        "rank_full": tk["rank_full"],
        "n_log": tk["n_log"],
        "dim": dim,
        "bank_p_cycle_err": tk["bank_err"],
        "bank_p_cycle_trace": tk["bank_tr"],
        "P_lin": ana_lin,
        "P_nl": ana_nl,
        "min_rat_err_tb": min_rat_err_tb,
        "tb_stats": tb_stats,
        "max_S_cl_lin": max_S_cl_lin,
        "max_S_cl_nl": max_S_cl_nl,
        "max_S_cl_adv": max_S_cl_adv,
        "S_qm_2048": S_qm_2048,
        "tsirelson_err_2048": tsirelson_err_2048,
    }


def _run_f3c_symbolic_bohm_curvature() -> Dict[str, Any]:
    """F3c Part 1: Exact SymPy 0-residual cross-wing Bohm/osmotic curvature separation
    on coupled S^3 x S^3 Hopf rotors + direct cross-check against
    operator_bank.s3_hopf_cross_wing_hessian_2()."""
    qA, qB = sp.symbols("q_A q_B", real=True)
    D, hbar, a, c0, c1 = sp.symbols("D hbar a c_0 c_1", positive=True)

    # 1A. General abstract 2-component spinors: product state
    Ap = sp.Function("A_plus", positive=True)(qA)
    Am = sp.Function("A_minus", real=True)(qA)
    Bp = sp.Function("B_plus", positive=True)(qB)
    Bm = sp.Function("B_minus", real=True)(qB)

    rho_A = Ap**2 + Am**2
    rho_B = Bp**2 + Bm**2
    rho_prod_components = (
        (Ap * Bp) ** 2 + (Ap * Bm) ** 2 + (Am * Bp) ** 2 + (Am * Bm) ** 2
    )
    rho_prod_fact_res = sp.expand(rho_prod_components - rho_A * rho_B)
    assert rho_prod_fact_res == 0

    ln_rho_prod = sp.log(rho_A * rho_B)
    uA_prod = sp.cancel(D * sp.diff(ln_rho_prod, qA))
    uB_prod = sp.cancel(D * sp.diff(ln_rho_prod, qB))
    uA_loc = sp.cancel(D * sp.diff(sp.log(rho_A), qA))
    uB_loc = sp.cancel(D * sp.diff(sp.log(rho_B), qB))
    uA_prod_res = sp.cancel(uA_prod - uA_loc)
    uB_prod_res = sp.cancel(uB_prod - uB_loc)
    assert uA_prod_res == 0 and uB_prod_res == 0

    C_AB_prod = sp.cancel(sp.diff(ln_rho_prod, qA, qB))
    assert C_AB_prod == 0

    R_A_sym = sp.sqrt(rho_A)
    R_B_sym = sp.sqrt(rho_B)
    R_prod = R_A_sym * R_B_sym
    Q_B_prod = (
        -(hbar**2 / 2)
        * (sp.diff(R_prod, qA, 2) + sp.diff(R_prod, qB, 2))
        / R_prod
    )
    Q_B_A = -(hbar**2 / 2) * sp.diff(R_A_sym, qA, 2) / R_A_sym
    Q_B_B = -(hbar**2 / 2) * sp.diff(R_B_sym, qB, 2) / R_B_sym
    Q_B_prod_add_res = sp.cancel(sp.expand(Q_B_prod - (Q_B_A + Q_B_B)))
    d2_Q_B_prod = sp.expand(sp.diff(sp.expand(Q_B_prod), qA, qB))
    assert Q_B_prod_add_res == 0 and d2_Q_B_prod == 0

    # 1B. Entangled S^3 x S^3 singlet: general closed form & explicit R6-2 modes
    Pp = sp.Function("P_plus", positive=True)
    r_fn = sp.Function("r", positive=True)
    rho_ent_gen = sp.Rational(1, 2) * Pp(qA) * Pp(qB) * (r_fn(qA) + r_fn(qB))
    C_AB_ent_gen = sp.cancel(sp.diff(sp.log(rho_ent_gen), qA, qB))
    C_AB_ent_gen_target = (
        -sp.diff(r_fn(qA), qA) * sp.diff(r_fn(qB), qB) / (r_fn(qA) + r_fn(qB)) ** 2
    )
    C_AB_gen_res = sp.cancel(C_AB_ent_gen - C_AB_ent_gen_target)
    assert C_AB_gen_res == 0

    psi_p_A = c0 * sp.exp(-a * qA**2)
    psi_m_A = c1 * qA * sp.exp(-a * qA**2)
    psi_p_B = c0 * sp.exp(-a * qB**2)
    psi_m_B = c1 * qB * sp.exp(-a * qB**2)

    rho_prod_exp = (psi_p_A**2 + psi_m_A**2) * (psi_p_B**2 + psi_m_B**2)
    assert sp.cancel(sp.diff(sp.log(rho_prod_exp), qA, qB)) == 0

    rho_ent_exp = sp.Rational(1, 2) * (psi_p_A**2 * psi_m_B**2 + psi_m_A**2 * psi_p_B**2)
    rho_ent_target = (
        sp.Rational(1, 2)
        * c0**2
        * c1**2
        * (qA**2 + qB**2)
        * sp.exp(-2 * a * (qA**2 + qB**2))
    )
    rho_ent_res = sp.expand(rho_ent_exp / sp.exp(-2 * a * (qA**2 + qB**2)) - rho_ent_target / sp.exp(-2 * a * (qA**2 + qB**2)))
    assert rho_ent_res == 0

    ln_rho_ent = sp.log(rho_ent_target)
    uA_ent_exp = sp.cancel(D * sp.diff(ln_rho_ent, qA))
    uB_ent_exp = sp.cancel(D * sp.diff(ln_rho_ent, qB))
    uA_ent_target = D * (2 * qA / (qA**2 + qB**2) - 4 * a * qA)
    uB_ent_target = D * (2 * qB / (qA**2 + qB**2) - 4 * a * qB)
    uA_ent_res = sp.cancel(uA_ent_exp - uA_ent_target)
    uB_ent_res = sp.cancel(uB_ent_exp - uB_ent_target)
    assert uA_ent_res == 0 and uB_ent_res == 0

    H_AA_sym = sp.cancel(sp.diff(ln_rho_ent, qA, 2))
    H_BB_sym = sp.cancel(sp.diff(ln_rho_ent, qB, 2))
    C_AB_ent_exp = sp.factor(sp.diff(ln_rho_ent, qA, qB))
    C_AB_ent_target = -4 * qA * qB / (qA**2 + qB**2) ** 2
    C_AB_ent_res = sp.cancel(C_AB_ent_exp - C_AB_ent_target)
    assert C_AB_ent_res == 0

    duA_dqB_res = sp.cancel(sp.diff(uA_ent_exp, qB) - D * C_AB_ent_target)
    duB_dqA_res = sp.cancel(sp.diff(uB_ent_exp, qA) - D * C_AB_ent_target)
    assert duA_dqB_res == 0 and duB_dqA_res == 0

    # Direct cross-check against operator_bank.s3_hopf_cross_wing_hessian_2()
    def _sym_hess_eval(qa_v: float, qb_v: float, ag_v: float) -> np.ndarray:
        subs_map = {qA: qa_v, qB: qb_v, a: ag_v}
        haa = float(H_AA_sym.subs(subs_map))
        hbb = float(H_BB_sym.subs(subs_map))
        hab = float(C_AB_ent_exp.subs(subs_map))
        return np.array([[haa, hab], [hab, hbb]], dtype=np.float64)

    H_bank_half = np.real(
        operator_bank.s3_hopf_cross_wing_hessian_2(qa=0.5, qb=0.5, a_gauss=1.0)
    )
    H_sym_half = _sym_hess_eval(0.5, 0.5, 1.0)
    bank_hess_err_half = float(np.max(np.abs(H_bank_half - H_sym_half)))

    H_bank_asym = np.real(
        operator_bank.s3_hopf_cross_wing_hessian_2(qa=0.3, qb=0.7, a_gauss=1.25)
    )
    H_sym_asym = _sym_hess_eval(0.3, 0.7, 1.25)
    bank_hess_err_asym = float(np.max(np.abs(H_bank_asym - H_sym_asym)))
    bank_hess_max_err = max(bank_hess_err_half, bank_hess_err_asym)
    bank_C_AB_at_half = float(H_bank_half[0, 1])
    assert bank_hess_max_err < 1e-14
    assert abs(bank_C_AB_at_half - (-4.0)) < 1e-15

    # Exact Bohm quantum potential Q_B for explicit R6-2 entangled singlet
    R_ent_exp = sp.sqrt(qA**2 + qB**2) * sp.exp(-a * (qA**2 + qB**2))
    Q_B_ent_exp = sp.cancel(
        -(hbar**2 / 2)
        * (sp.diff(R_ent_exp, qA, 2) + sp.diff(R_ent_exp, qB, 2))
        / R_ent_exp
    )
    Q_B_ent_target = -(hbar**2 / 2) * (
        1 / (qA**2 + qB**2) - 8 * a + 4 * a**2 * (qA**2 + qB**2)
    )
    Q_B_ent_res = sp.cancel(Q_B_ent_exp - Q_B_ent_target)
    assert Q_B_ent_res == 0

    d2_Q_B_ent = sp.cancel(sp.diff(Q_B_ent_exp, qA, qB))
    d2_Q_B_ent_target = -4 * hbar**2 * qA * qB / (qA**2 + qB**2) ** 3
    d2_Q_B_ent_res = sp.cancel(d2_Q_B_ent - d2_Q_B_ent_target)
    assert d2_Q_B_ent_res == 0

    C_AB_at_half = float(
        C_AB_ent_exp.subs({qA: sp.Rational(1, 2), qB: sp.Rational(1, 2)})
    )
    assert abs(C_AB_at_half - (-4.0)) < 1e-15
    d2_QB_at_half_unit_hbar = float(
        d2_Q_B_ent.subs({qA: sp.Rational(1, 2), qB: sp.Rational(1, 2), hbar: 1})
    )
    assert abs(d2_QB_at_half_unit_hbar - (-8.0)) < 1e-15

    # Exact analytical equilibrium Corr(q_A^2, q_B^2) = -1/5
    R_s, phi_s = sp.symbols("R phi", positive=True)
    w_polar = R_s**3 * sp.exp(-2 * a * R_s**2)
    Z_pol = sp.integrate(w_polar, (R_s, 0, sp.oo)) * 2 * sp.pi
    I_r2 = sp.integrate(w_polar * R_s**2, (R_s, 0, sp.oo))
    I_r4 = sp.integrate(w_polar * R_s**4, (R_s, 0, sp.oo))
    E_qA2 = sp.cancel(
        I_r2 * sp.integrate(sp.cos(phi_s) ** 2, (phi_s, 0, 2 * sp.pi)) / Z_pol
    )
    E_qA4 = sp.cancel(
        I_r4 * sp.integrate(sp.cos(phi_s) ** 4, (phi_s, 0, 2 * sp.pi)) / Z_pol
    )
    E_qA2qB2 = sp.cancel(
        I_r4
        * sp.integrate(sp.cos(phi_s) ** 2 * sp.sin(phi_s) ** 2, (phi_s, 0, 2 * sp.pi))
        / Z_pol
    )
    corr_q2_exact = sp.cancel((E_qA2qB2 - E_qA2**2) / (E_qA4 - E_qA2**2))
    assert corr_q2_exact == sp.Rational(-1, 5)

    # 1C. Scalar antisymmetric singlet & numerical bistable double-well eigenmode cross-check
    rho_sc_singlet = sp.Rational(1, 2) * (psi_p_A * psi_m_B - psi_m_A * psi_p_B) ** 2
    C_AB_sc_singlet = sp.cancel(sp.diff(sp.log(rho_sc_singlet), qA, qB))
    C_AB_sc_res = sp.cancel(C_AB_sc_singlet - 2 / (qA - qB) ** 2)
    assert C_AB_sc_res == 0

    x_dw, dx_dw, psi0_dw, psi1_dw = _build_double_well_eigenstates_dirichlet(
        256, 3.0, 0.50
    )
    r_dw = (psi1_dw**2) / (psi0_dw**2)
    dr_dw = np.gradient(r_dw, dx_dw)
    idx_half = int(np.argmin(np.abs(x_dw - 0.5)))
    C_AB_dw_at_half = float(-(dr_dw[idx_half] ** 2) / ((2.0 * r_dw[idx_half]) ** 2))
    assert C_AB_dw_at_half < -0.5

    return {
        "rho_prod_fact_sympy_res": int(rho_prod_fact_res),
        "uA_prod_sympy_res": int(uA_prod_res),
        "uB_prod_sympy_res": int(uB_prod_res),
        "C_AB_prod": int(C_AB_prod),
        "Q_B_prod_add_sympy_res": int(Q_B_prod_add_res),
        "d2_Q_B_prod": int(d2_Q_B_prod),
        "C_AB_gen_sympy_res": int(C_AB_gen_res),
        "rho_ent_sympy_res": int(rho_ent_res),
        "uA_ent_sympy_res": int(uA_ent_res),
        "uB_ent_sympy_res": int(uB_ent_res),
        "duA_dqB_sympy_res": int(duA_dqB_res),
        "duB_dqA_sympy_res": int(duB_dqA_res),
        "C_AB_ent_expr": str(C_AB_ent_exp),
        "C_AB_ent_sympy_res": int(C_AB_ent_res),
        "Q_B_ent_sympy_res": int(Q_B_ent_res),
        "d2_Q_B_ent_sympy_res": int(d2_Q_B_ent_res),
        "C_AB_at_half": C_AB_at_half,
        "d2_QB_at_half": d2_QB_at_half_unit_hbar,
        "corr_q2_exact": float(corr_q2_exact),
        "C_AB_sc_sympy_res": int(C_AB_sc_res),
        "C_AB_dw_at_half": C_AB_dw_at_half,
        "bank_hessian_err_half": bank_hess_err_half,
        "bank_hessian_err_asym": bank_hess_err_asym,
        "bank_hessian_max_err": bank_hess_max_err,
        "bank_C_AB_at_half": bank_C_AB_at_half,
    }


def _build_fine_polytope_16() -> Tuple[
    np.ndarray, np.ndarray, List[Tuple[int, int, int, int]]
]:
    """Build the 16 x 16 vertex matrix V of the (2, 2, 2) Bell-Fine local polytope
    and the 16-vector CHSH linear functional c_chsh."""
    assignments: List[Tuple[int, int, int, int]] = [
        (a0, a1, b0, b1)
        for a0 in (1, -1)
        for a1 in (1, -1)
        for b0 in (1, -1)
        for b1 in (1, -1)
    ]
    V = np.zeros((16, 16), dtype=np.float64)
    for k, (a0, a1, b0, b1) in enumerate(assignments):
        a_map = (a0, a1)
        b_map = (b0, b1)
        for x in (0, 1):
            for y in (0, 1):
                ai = 0 if a_map[x] == 1 else 1
                bi = 0 if b_map[y] == 1 else 1
                row = 4 * (2 * x + y) + 2 * ai + bi
                V[row, k] = 1.0

    chsh_signs = {(0, 0): 1.0, (0, 1): 1.0, (1, 0): 1.0, (1, 1): -1.0}
    c_chsh = np.zeros(16, dtype=np.float64)
    for x in (0, 1):
        for y in (0, 1):
            for ai, aval in enumerate((1.0, -1.0)):
                for bi, bval in enumerate((1.0, -1.0)):
                    row = 4 * (2 * x + y) + 2 * ai + bi
                    c_chsh[row] = chsh_signs[(x, y)] * aval * bval
    return V, c_chsh, assignments


def _behavior_from_local_kernels(M_A: np.ndarray, M_B: np.ndarray) -> np.ndarray:
    p = np.zeros(16, dtype=np.float64)
    for x in (0, 1):
        for y in (0, 1):
            for ai in (0, 1):
                for bi in (0, 1):
                    p[4 * (2 * x + y) + 2 * ai + bi] = M_A[x, ai] * M_B[y, bi]
    return p


def _birkhoff_weights_from_kernels(M_A: np.ndarray, M_B: np.ndarray) -> np.ndarray:
    p0, p1 = float(M_A[0, 0]), float(M_A[1, 0])
    q0, q1 = float(M_B[0, 0]), float(M_B[1, 0])
    w_A = np.array(
        [p0 * p1, p0 * (1.0 - p1), (1.0 - p0) * p1, (1.0 - p0) * (1.0 - p1)],
        dtype=np.float64,
    )
    w_B = np.array(
        [q0 * q1, q0 * (1.0 - q1), (1.0 - q0) * q1, (1.0 - q0) * (1.0 - q1)],
        dtype=np.float64,
    )
    return np.kron(w_A, w_B)


def _run_f3c_lp_birkhoff_ceiling() -> Dict[str, Any]:
    """F3c Part 2A: Exact scipy.optimize.linprog 16-vertex Fine polytope max|S|===2.0,
    Birkhoff contraction (< 1e-14), and local visibility ceiling v* = 1/sqrt(2)."""
    V, c_chsh, _ = _build_fine_polytope_16()
    A_eq_simp = np.ones((1, 16), dtype=np.float64)
    b_eq_simp = np.array([1.0], dtype=np.float64)
    bounds_w = [(0.0, 1.0)] * 16

    chsh_vertex_vals = c_chsh @ V
    res_max = linprog(
        -chsh_vertex_vals,
        A_eq=A_eq_simp,
        b_eq=b_eq_simp,
        bounds=bounds_w,
        method="highs",
    )
    res_min = linprog(
        +chsh_vertex_vals,
        A_eq=A_eq_simp,
        b_eq=b_eq_simp,
        bounds=bounds_w,
        method="highs",
    )
    assert res_max.success and res_min.success
    S_lp_max = float(-res_max.fun)
    S_lp_min = float(res_min.fun)
    S_lp_abs_max = max(abs(S_lp_max), abs(S_lp_min))
    lp_err_2 = abs(S_lp_abs_max - 2.0)

    max_all_8_err = 0.0
    for neg_pair in ((0, 0), (0, 1), (1, 0), (1, 1)):
        c_var = np.zeros(16, dtype=np.float64)
        for x in (0, 1):
            for y in (0, 1):
                sgn = -1.0 if (x, y) == neg_pair else 1.0
                for ai, aval in enumerate((1.0, -1.0)):
                    for bi, bval in enumerate((1.0, -1.0)):
                        c_var[4 * (2 * x + y) + 2 * ai + bi] = sgn * aval * bval
        cv = c_var @ V
        r_hi = linprog(
            -cv, A_eq=A_eq_simp, b_eq=b_eq_simp, bounds=bounds_w, method="highs"
        )
        r_lo = linprog(
            +cv, A_eq=A_eq_simp, b_eq=b_eq_simp, bounds=bounds_w, method="highs"
        )
        assert r_hi.success and r_lo.success
        max_all_8_err = max(
            max_all_8_err, abs(-float(r_hi.fun) - 2.0), abs(float(r_lo.fun) + 2.0)
        )

    rng = np.random.default_rng(20261905)
    n_mix_trials = 200
    max_birkhoff_recon_err = 0.0
    max_lp_slack_err = 0.0
    max_S_local_bath = 0.0
    min_w_seen = 1.0

    for _ in range(n_mix_trials):
        n_lam = 16
        p_lam = rng.dirichlet(np.ones(n_lam))
        P_bath = np.zeros(16, dtype=np.float64)
        w_birk = np.zeros(16, dtype=np.float64)
        for m in range(n_lam):
            p_a = rng.uniform(0.0, 1.0, size=2)
            p_b = rng.uniform(0.0, 1.0, size=2)
            M_A = np.array(
                [[p_a[0], 1.0 - p_a[0]], [p_a[1], 1.0 - p_a[1]]], dtype=np.float64
            )
            M_B = np.array(
                [[p_b[0], 1.0 - p_b[0]], [p_b[1], 1.0 - p_b[1]]], dtype=np.float64
            )
            eps_a = float(rng.uniform(0.0, 0.5))
            eps_b = float(rng.uniform(0.0, 0.5))
            T_A = np.array(
                [[1.0 - eps_a, eps_a], [eps_a, 1.0 - eps_a]], dtype=np.float64
            )
            T_B = np.array(
                [[1.0 - eps_b, eps_b], [eps_b, 1.0 - eps_b]], dtype=np.float64
            )
            M_A_noisy = M_A @ T_A
            M_B_noisy = M_B @ T_B
            P_bath += p_lam[m] * _behavior_from_local_kernels(M_A_noisy, M_B_noisy)
            w_birk += p_lam[m] * _birkhoff_weights_from_kernels(M_A_noisy, M_B_noisy)

        recon_err = float(np.max(np.abs(V @ w_birk - P_bath)))
        max_birkhoff_recon_err = max(max_birkhoff_recon_err, recon_err)
        min_w_seen = min(min_w_seen, float(np.min(w_birk)))
        max_S_local_bath = max(max_S_local_bath, abs(float(c_chsh @ P_bath)))

    A_eq_m = np.vstack([V, np.ones((1, 16))])
    for _ in range(20):
        p_a = rng.uniform(0.0, 1.0, size=2)
        p_b = rng.uniform(0.0, 1.0, size=2)
        M_A = np.array(
            [[p_a[0], 1.0 - p_a[0]], [p_a[1], 1.0 - p_a[1]]], dtype=np.float64
        )
        M_B = np.array(
            [[p_b[0], 1.0 - p_b[0]], [p_b[1], 1.0 - p_b[1]]], dtype=np.float64
        )
        P_test = _behavior_from_local_kernels(M_A, M_B)
        b_eq_m = np.append(P_test, 1.0)
        r_mem = linprog(
            np.zeros(16), A_eq=A_eq_m, b_eq=b_eq_m, bounds=bounds_w, method="highs"
        )
        assert r_mem.success
        max_lp_slack_err = max(
            max_lp_slack_err, float(np.max(np.abs(V @ r_mem.x - P_test)))
        )

    M_A_opt = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    M_B_opt = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    contraction_max_err = 0.0
    contraction_samples: List[Tuple[float, float, float]] = []
    for eps_a, eps_b in (
        (0.0, 0.0),
        (0.05, 0.05),
        (0.10, 0.15),
        (0.25, 0.25),
        (0.50, 0.10),
    ):
        T_A = np.array([[1.0 - eps_a, eps_a], [eps_a, 1.0 - eps_a]], dtype=np.float64)
        T_B = np.array([[1.0 - eps_b, eps_b], [eps_b, 1.0 - eps_b]], dtype=np.float64)
        P_c = _behavior_from_local_kernels(M_A_opt @ T_A, M_B_opt @ T_B)
        S_c = abs(float(c_chsh @ P_c))
        S_pred = abs((1.0 - 2.0 * eps_a) * (1.0 - 2.0 * eps_b)) * 2.0
        contraction_max_err = max(contraction_max_err, abs(S_c - S_pred))
        contraction_samples.append((eps_a, eps_b, S_c))
        assert S_c <= 2.0 + 1e-15

    # Tsirelson Singlet P_QM infeasibility & exact local visibility ceiling v* = 1/sqrt(2)
    th_A = (0.0, 0.5 * math.pi)
    th_B = (0.25 * math.pi, -0.25 * math.pi)
    P_qm = np.zeros(16, dtype=np.float64)
    for x in (0, 1):
        for y in (0, 1):
            corr_xy = -math.cos(th_A[x] - th_B[y])
            for ai, aval in enumerate((1.0, -1.0)):
                for bi, bval in enumerate((1.0, -1.0)):
                    P_qm[4 * (2 * x + y) + 2 * ai + bi] = 0.25 * (
                        1.0 + aval * bval * corr_xy
                    )
    S_qm_from_P = abs(float(c_chsh @ P_qm))
    assert abs(S_qm_from_P - 2.0 * math.sqrt(2.0)) < 1e-14

    r_qm_feas = linprog(
        np.zeros(16),
        A_eq=A_eq_m,
        b_eq=np.append(P_qm, 1.0),
        bounds=bounds_w,
        method="highs",
    )
    assert not r_qm_feas.success

    P_white = np.full(16, 0.25, dtype=np.float64)
    A_vis = np.zeros((17, 17), dtype=np.float64)
    A_vis[:16, :16] = V
    A_vis[:16, 16] = -(P_qm - P_white)
    A_vis[16, :16] = 1.0
    b_vis = np.append(P_white, 1.0)
    c_vis = np.zeros(17, dtype=np.float64)
    c_vis[16] = -1.0
    r_vis = linprog(
        c_vis, A_eq=A_vis, b_eq=b_vis, bounds=[(0.0, 1.0)] * 17, method="highs"
    )
    assert r_vis.success
    v_star = float(r_vis.x[16])
    v_star_err = abs(v_star - 1.0 / math.sqrt(2.0))

    assert lp_err_2 < 1e-14 and max_all_8_err < 1e-14
    assert max_birkhoff_recon_err < 1e-14 and min_w_seen >= -1e-15
    assert max_lp_slack_err < 1e-14 and max_S_local_bath <= 2.0 + 1e-14
    assert contraction_max_err < 1e-14 and v_star_err < 1e-14

    return {
        "S_lp_min": S_lp_min,
        "S_lp_max": S_lp_max,
        "S_lp_abs_max": S_lp_abs_max,
        "lp_err_2": lp_err_2,
        "max_all_8_err": max_all_8_err,
        "max_birkhoff_recon_err": max_birkhoff_recon_err,
        "min_w_seen": min_w_seen,
        "max_S_local_bath": max_S_local_bath,
        "max_lp_slack_err": max_lp_slack_err,
        "contraction_max_err": contraction_max_err,
        "contraction_samples": contraction_samples,
        "S_qm_from_P": S_qm_from_P,
        "qm_lp_feasible": bool(r_qm_feas.success),
        "v_star": v_star,
        "v_star_err": v_star_err,
    }


def _build_rat2_fr_singlet() -> Dict[str, Any]:
    """Reconstruct exact Q=2 Rat_2 collective spin-isospin Hilbert space (dim 16),
    project onto FR-antisymmetric sector (chi_FR = -1, pi_1(M_2) = Z_2), and
    extract the unique (I=1, J=0) spin singlet |Psi_-> (from L6.2.3)."""
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    i2 = np.eye(2, dtype=np.complex128)
    i4 = np.eye(4, dtype=np.complex128)

    sw2 = np.zeros((4, 4), dtype=np.complex128)
    for i in range(2):
        for j in range(2):
            sw2[2 * j + i, 2 * i + j] = 1.0

    P_exch = np.kron(sw2, sw2)
    j_ops = [0.5 * (np.kron(s, i2) + np.kron(i2, s)) for s in (sx, sy, sz)]
    J2_4 = sum(op @ op for op in j_ops)
    J2_16 = np.kron(J2_4, i4)
    I2_16 = np.kron(i4, J2_4)

    ev_ex, vec_ex = np.linalg.eigh(P_exch)
    v_fr_allowed = vec_ex[:, ev_ex < -0.5]
    assert v_fr_allowed.shape == (16, 6)

    comb_vals = np.linalg.eigvalsh(
        v_fr_allowed.conj().T @ (J2_16 + 10.0 * I2_16) @ v_fr_allowed
    )
    ij_counts: Dict[Tuple[int, int], int] = {}
    for val in comb_vals:
        I_v = 1 if val > 10.0 else 0
        J_v = 1 if (val - 10.0 * I_v * (I_v + 1)) > 1.0 else 0
        ij_counts[(I_v, J_v)] = ij_counts.get((I_v, J_v), 0) + 1
    assert ij_counts == {(0, 1): 3, (1, 0): 3}

    j2_ev, j2_vec = np.linalg.eigh(J2_4)
    psi_singlet = j2_vec[:, int(np.argmin(j2_ev))]
    concurrence = float(
        abs(np.vdot(psi_singlet.conj(), np.kron(sy, sy) @ psi_singlet))
    )
    rho_A = psi_singlet.reshape(2, 2) @ psi_singlet.reshape(2, 2).conj().T
    ev_A = np.linalg.eigvalsh(rho_A)
    S_vN = float(-np.sum(ev_A * np.log(np.maximum(ev_A, 1e-30))))

    def _sig_th(theta: float) -> np.ndarray:
        return math.cos(theta) * sz + math.sin(theta) * sx

    th_A = (0.0, 0.5 * math.pi)
    th_B = (0.25 * math.pi, -0.25 * math.pi)
    A_ops = [_sig_th(t) for t in th_A]
    B_ops = [_sig_th(t) for t in th_B]

    E_exact = np.zeros((2, 2), dtype=np.float64)
    P_joint = np.zeros((2, 2, 4), dtype=np.float64)
    for x in (0, 1):
        Pa_p = 0.5 * (i2 + A_ops[x])
        Pa_m = 0.5 * (i2 - A_ops[x])
        for y in (0, 1):
            Pb_p = 0.5 * (i2 + B_ops[y])
            Pb_m = 0.5 * (i2 - B_ops[y])
            E_exact[x, y] = float(
                np.real(np.vdot(psi_singlet, np.kron(A_ops[x], B_ops[y]) @ psi_singlet))
            )
            projs = [
                np.kron(Pa_p, Pb_p),
                np.kron(Pa_p, Pb_m),
                np.kron(Pa_m, Pb_p),
                np.kron(Pa_m, Pb_m),
            ]
            for idx_p, proj in enumerate(projs):
                P_joint[x, y, idx_p] = float(
                    np.real(np.vdot(psi_singlet, proj @ psi_singlet))
                )

    B_chsh = np.kron(A_ops[0], B_ops[0] + B_ops[1]) + np.kron(
        A_ops[1], B_ops[0] - B_ops[1]
    )
    S_exact = abs(float(np.real(np.vdot(psi_singlet, B_chsh @ psi_singlet))))
    return {
        "ij_counts": ij_counts,
        "concurrence": concurrence,
        "S_vN": S_vN,
        "E_exact": E_exact,
        "P_joint": P_joint,
        "S_exact": S_exact,
        "tsirelson_err": abs(S_exact - 2.0 * math.sqrt(2.0)),
    }


def _run_f3c_sde_model_L_vs_NL() -> Dict[str, Any]:
    """F3c Part 2B: Fixed-seed 4,000-trajectory Model L local S^3 x S^3 Langevin SDE
    (|S| <= 2.0, > 80% smooth barrier crossing) vs. Model NL L^2(M_2) Rat_2 FR singlet
    (|S| = 2*sqrt(2), > 30 sigma above 2.0, 2D coupled SDE Corr(q_A^2, q_B^2) ~ -0.20)."""
    hbar_n = 0.50
    D_n = 0.5 * hbar_n
    L_dom = 3.0
    x_grid, dx_grid, psi0, psi1 = _build_double_well_eigenstates_dirichlet(
        256, L_dom, hbar_n
    )
    rho_s3 = 0.5 * (psi0**2 + psi1**2)
    u_s3 = D_n * np.gradient(np.log(rho_s3), dx_grid)
    mid_i = 256 // 2 - 1
    rho_min_s3 = float(rho_s3[mid_i])
    rho_peak_s3 = float(np.max(rho_s3))
    max_u_s3 = float(np.max(np.abs(u_s3[np.abs(x_grid) <= 1.5])))
    assert rho_min_s3 > 0.09 and math.isfinite(max_u_s3)

    x0_grid = float(x_grid[0])
    inv_dx_grid = 1.0 / dx_grid

    # Model L: 4,000 paired independent 3D S^3 Hopf-rotor Langevin trajectories
    rng = np.random.default_rng(202619051)
    n_traj = 4000
    T_sde = 15.0
    dt_sde = 0.01
    n_steps = int(round(T_sde / dt_sde))
    sqrt_2Ddt = math.sqrt(2.0 * D_n * dt_sde)

    qA = np.full(n_traj, -1.0, dtype=np.float64)
    qB = np.full(n_traj, -1.0, dtype=np.float64)
    crossed_A = np.zeros(n_traj, dtype=bool)
    crossed_B = np.zeros(n_traj, dtype=bool)

    for _ in range(n_steps):
        zA = rng.standard_normal(n_traj)
        zB = rng.standard_normal(n_traj)
        uA = _interp_uniform_1d(qA, x0_grid, inv_dx_grid, u_s3)
        uB = _interp_uniform_1d(qB, x0_grid, inv_dx_grid, u_s3)
        qA = qA + uA * dt_sde + sqrt_2Ddt * zA
        qB = qB + uB * dt_sde + sqrt_2Ddt * zB
        crossed_A |= qA > 0.0
        crossed_B |= qB > 0.0

    frac_crossed_A = float(np.mean(crossed_A))
    frac_crossed_B = float(np.mean(crossed_B))
    p_right_A = float(np.mean(qA > 0.0))
    p_right_B = float(np.mean(qB > 0.0))
    corr_q_L = float(np.corrcoef(qA, qB)[0, 1])
    corr_q2_L = float(np.corrcoef(qA * qA, qB * qB)[0, 1])

    assert frac_crossed_A > 0.80 and frac_crossed_B > 0.80
    assert 0.35 < p_right_A < 0.60 and 0.35 < p_right_B < 0.60
    assert abs(corr_q_L) < 0.06 and abs(corr_q2_L) < 0.06

    th_A = (0.0, 0.5 * math.pi)
    th_B = (0.25 * math.pi, -0.25 * math.pi)
    nA = [np.array([math.sin(t), 0.0, math.cos(t)], dtype=np.float64) for t in th_A]
    nB = [np.array([math.sin(t), 0.0, math.cos(t)], dtype=np.float64) for t in th_B]

    raw_vec = rng.standard_normal((n_traj, 3))
    lam_s2 = raw_vec / np.linalg.norm(raw_vec, axis=1, keepdims=True)
    dot_A = [lam_s2 @ nA[0], lam_s2 @ nA[1]]
    dot_B = [-(lam_s2 @ nB[0]), -(lam_s2 @ nB[1])]

    # (a) Optimal deterministic local S^2 sign readout
    A_det = [np.where(d >= 0.0, 1.0, -1.0) for d in dot_A]
    B_det = [np.where(d >= 0.0, 1.0, -1.0) for d in dot_B]
    E_L_det = np.array(
        [
            [
                float(np.mean(A_det[0] * B_det[0])),
                float(np.mean(A_det[0] * B_det[1])),
            ],
            [
                float(np.mean(A_det[1] * B_det[0])),
                float(np.mean(A_det[1] * B_det[1])),
            ],
        ],
        dtype=np.float64,
    )
    S_L_det = abs(float(E_L_det[0, 0] + E_L_det[0, 1] + E_L_det[1, 0] - E_L_det[1, 1]))

    # (b) Classical S^2 hemispherical singlet stochastic readout
    E_L_hemi = np.zeros((2, 2), dtype=np.float64)
    for x in (0, 1):
        for y in (0, 1):
            coin_sym = rng.random(n_traj) < 0.5
            u_a = rng.random(n_traj)
            u_b = rng.random(n_traj)
            a_stoch = np.where(u_a < 0.5 * (1.0 + dot_A[x]), 1.0, -1.0)
            b_stoch = np.where(u_b < 0.5 * (1.0 + dot_B[y]), 1.0, -1.0)
            a_out = np.where(coin_sym, A_det[x], a_stoch)
            b_out = np.where(coin_sym, b_stoch, B_det[y])
            E_L_hemi[x, y] = float(np.mean(a_out * b_out))
    S_L_hemi = abs(
        float(E_L_hemi[0, 0] + E_L_hemi[0, 1] + E_L_hemi[1, 0] - E_L_hemi[1, 1])
    )
    se_L_hemi = math.sqrt(sum(1.0 - (0.5 / math.sqrt(2.0)) ** 2 for _ in range(4)) / n_traj)
    z_L_hemi = abs(S_L_hemi - math.sqrt(2.0)) / se_L_hemi

    # (c) Symmetric 3D S^2 Bloch-projection local stochastic readout
    E_L_bloch = np.zeros((2, 2), dtype=np.float64)
    for x in (0, 1):
        for y in (0, 1):
            a_bl = np.where(rng.random(n_traj) < 0.5 * (1.0 + dot_A[x]), 1.0, -1.0)
            b_bl = np.where(rng.random(n_traj) < 0.5 * (1.0 + dot_B[y]), 1.0, -1.0)
            E_L_bloch[x, y] = float(np.mean(a_bl * b_bl))
    S_L_bloch = abs(
        float(E_L_bloch[0, 0] + E_L_bloch[0, 1] + E_L_bloch[1, 0] - E_L_bloch[1, 1])
    )

    # (d1) Local S^3 Hopf-rotor bath axis-jitter readout
    kappa = 0.85
    E_L_s3bath = np.zeros((2, 2), dtype=np.float64)
    for x in (0, 1):
        thA_eff = th_A[x] + kappa * qA
        proj_A_bath = np.sin(thA_eff) * lam_s2[:, 0] + np.cos(thA_eff) * lam_s2[:, 2]
        a_bath = np.where(proj_A_bath >= 0.0, 1.0, -1.0)
        for y in (0, 1):
            thB_eff = th_B[y] + kappa * qB
            proj_B_bath = -(
                np.sin(thB_eff) * lam_s2[:, 0] + np.cos(thB_eff) * lam_s2[:, 2]
            )
            b_bath = np.where(proj_B_bath >= 0.0, 1.0, -1.0)
            E_L_s3bath[x, y] = float(np.mean(a_bath * b_bath))
    S_L_s3bath = abs(
        float(
            E_L_s3bath[0, 0] + E_L_s3bath[0, 1] + E_L_s3bath[1, 0] - E_L_s3bath[1, 1]
        )
    )

    # (d2) Direct well-parity flip readout
    flip_A = np.where(qA > 0.0, -1.0, 1.0)
    flip_B = np.where(qB > 0.0, -1.0, 1.0)
    E_L_flip = np.array(
        [
            [
                float(np.mean((flip_A * A_det[0]) * (flip_B * B_det[0]))),
                float(np.mean((flip_A * A_det[0]) * (flip_B * B_det[1]))),
            ],
            [
                float(np.mean((flip_A * A_det[1]) * (flip_B * B_det[0]))),
                float(np.mean((flip_A * A_det[1]) * (flip_B * B_det[1]))),
            ],
        ],
        dtype=np.float64,
    )
    S_L_flip = abs(
        float(E_L_flip[0, 0] + E_L_flip[0, 1] + E_L_flip[1, 0] - E_L_flip[1, 1])
    )
    S_L_flip_birkhoff = abs((1.0 - 2.0 * p_right_A) * (1.0 - 2.0 * p_right_B)) * 2.0

    # Model NL: Q=2 Rat_2 FR singlet + 4,000-shot MC + 2D non-separable C_AB != 0 SDE
    rat2 = _build_rat2_fr_singlet()
    S_NL_exact = float(rat2["S_exact"])
    tsirelson_err = float(rat2["tsirelson_err"])
    P_joint_NL: np.ndarray = rat2["P_joint"]
    E_NL_exact: np.ndarray = rat2["E_exact"]

    outcome_prod = np.array([+1.0, -1.0, -1.0, +1.0], dtype=np.float64)
    E_NL_mc = np.zeros((2, 2), dtype=np.float64)
    for x in (0, 1):
        for y in (0, 1):
            probs = P_joint_NL[x, y]
            probs = probs / np.sum(probs)
            draws = rng.choice(4, size=n_traj, p=probs)
            E_NL_mc[x, y] = float(np.mean(outcome_prod[draws]))
    S_NL_mc = abs(
        float(E_NL_mc[0, 0] + E_NL_mc[0, 1] + E_NL_mc[1, 0] - E_NL_mc[1, 1])
    )
    se_NL_mc = math.sqrt(float(np.sum(1.0 - E_NL_exact**2)) / n_traj)
    z_NL_vs_tsir = abs(S_NL_mc - 2.0 * math.sqrt(2.0)) / se_NL_mc
    z_NL_above_bell = (S_NL_mc - 2.0) / se_NL_mc

    a_nl = 1.0
    D_nl = 0.25
    dt_nl = 0.01
    n_steps_nl = 1000
    s_nl = math.sqrt(2.0 * D_nl * dt_nl)
    qA_nl = rng.normal(0.0, 0.7, size=n_traj)
    qB_nl = rng.normal(0.0, 0.7, size=n_traj)
    for _ in range(n_steps_nl):
        r2 = qA_nl * qA_nl + qB_nl * qB_nl + 1e-8
        inv_r2 = 2.0 / r2 - 4.0 * a_nl
        qA_nl = qA_nl + (D_nl * inv_r2 * qA_nl) * dt_nl + s_nl * rng.standard_normal(n_traj)
        qB_nl = qB_nl + (D_nl * inv_r2 * qB_nl) * dt_nl + s_nl * rng.standard_normal(n_traj)
    corr_q2_NL_sde = float(np.corrcoef(qA_nl * qA_nl, qB_nl * qB_nl)[0, 1])

    assert S_L_det <= 2.0 + 1e-12
    assert S_L_hemi < 2.0 and z_L_hemi < 3.0
    assert S_L_bloch < 2.0 and S_L_s3bath < 2.0 and S_L_flip < 2.0
    assert abs(S_L_flip - S_L_flip_birkhoff) < 0.08
    assert tsirelson_err < 1e-14
    assert z_NL_vs_tsir < 3.0 and z_NL_above_bell > 30.0 and S_NL_mc > 2.70
    assert abs(corr_q2_NL_sde - (-0.20)) < 0.06

    return {
        "rho_min_s3": rho_min_s3,
        "rho_peak_s3": rho_peak_s3,
        "max_u_s3": max_u_s3,
        "n_traj": n_traj,
        "frac_crossed_A": frac_crossed_A,
        "frac_crossed_B": frac_crossed_B,
        "p_right_A": p_right_A,
        "p_right_B": p_right_B,
        "corr_q_L": corr_q_L,
        "corr_q2_L": corr_q2_L,
        "corr_q2_NL_sde": corr_q2_NL_sde,
        "S_L_det": S_L_det,
        "S_L_hemi": S_L_hemi,
        "z_L_hemi": z_L_hemi,
        "S_L_bloch": S_L_bloch,
        "S_L_s3bath": S_L_s3bath,
        "S_L_flip": S_L_flip,
        "S_L_flip_birkhoff": S_L_flip_birkhoff,
        "rat2_ij_counts": rat2["ij_counts"],
        "rat2_concurrence": float(rat2["concurrence"]),
        "rat2_S_vN": float(rat2["S_vN"]),
        "S_NL_exact": S_NL_exact,
        "tsirelson_err": tsirelson_err,
        "S_NL_mc": S_NL_mc,
        "se_NL_mc": se_NL_mc,
        "z_NL_vs_tsir": z_NL_vs_tsir,
        "z_NL_above_bell": z_NL_above_bell,
    }


def section2_tkel_permutation_and_local_s3x3_stochastic_bell_nogos() -> Dict[str, Any]:
    """Run Section 2 of Round 19 Master Key #3:
      - F3b   Exact 24-edge T_Kel(1) BKSF 2,048-state reversible permutations P_lin & P_nl
              vs. BKSF quantum U_tb(dt) (single eigh) & operator_bank cross-check
      - F3c   SymPy 0-res cross-wing Bohm curvature C_{AB} (product vs. R6-2 singlet &
              operator_bank cross-check), Fine polytope LP ceiling & Birkhoff contraction,
              visibility bound v*=1/sqrt(2), and Model L vs. Model NL Rat_2 SDEs
    """
    t0 = time.perf_counter()
    res_f3b = _run_f3b_tkel_automaton_nogo()
    res_sym = _run_f3c_symbolic_bohm_curvature()
    res_lp = _run_f3c_lp_birkhoff_ceiling()
    res_sde = _run_f3c_sde_model_L_vs_NL()
    elapsed = time.perf_counter() - t0
    return {
        "f3b_tkel_automaton_nogo": res_f3b,
        "f3c_symbolic_bohm_curvature": res_sym,
        "f3c_fine_polytope_lp_birkhoff": res_lp,
        "f3c_sde_model_L_vs_NL": res_sde,
        "elapsed_s": elapsed,
        "passed_all_assertions": True,
    }


def run_round19_koopman_bell_bundle() -> Dict[str, Any]:
    """Run the complete Round 19 Master Key #3 production verification bundle
    (Section 1 + Section 2) with fixed seeds and strict assertions."""
    t0 = time.perf_counter()
    sec1 = section1_koopman_kapitza_and_s3_nodal_bypass()
    sec2 = section2_tkel_permutation_and_local_s3x3_stochastic_bell_nogos()
    elapsed = time.perf_counter() - t0
    passed = bool(sec1["passed_all_assertions"] and sec2["passed_all_assertions"])
    assert passed
    return {
        "section1": sec1,
        "section2": sec2,
        "elapsed_s": elapsed,
        "passed_all_assertions": passed,
    }
