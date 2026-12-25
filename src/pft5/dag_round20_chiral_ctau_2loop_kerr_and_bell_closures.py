r"""VPFT Round 20 Closures: Kinetic Boltzmann-BGK IS & Non-Beltrami NEC, Zero-Proxy DeWitt &
108x Chiral c_tau=1 Unification + 5D Shamir OS + 1-Loop Overlap QED, Bohr-van Leeuwen &
Gisin-Bohm Signaling No-Gos + Joint M_2 / Wigner Negativity, Native 2-Loop Lattice QED Ward
& B_4 Speed Lock, and Relativistic Hartle-Thorne I-Love-Q + Kerr Boltzmann Quenching
(`dag_round20_chiral_ctau_2loop_kerr_and_bell_closures.py`)
=============================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifiers for all five Round 20 pure
`CERTIFIED_BU` DAG nodes vetted by `@vpft-hostile-referee` (zero exploratory imports;
not eagerly imported in `pft5/__init__.py`):

  1. `L0.4.8_KINETIC_BOLTZMANN_BGK_IS_AND_3GRID_NONBELTRAMI_NS_NEC`
     (`PASS_ANALYTIC_AND_NUMERIC` -> `CERTIFIED_BU`, `NATIVE_DERIVATION`):
     Relativistic mu=0 kinetic Boltzmann-BGK Israel-Stewart `(zeta_q, tau_Pi)` for the 44
     gapped optical Voronoi modes (exact SymPy `0`-res conformal `zeta/(w tau_R) ~ (5/432) z^4`
     and NR `c_IS^2 ~ (5/3) u` limits, 3-grid quadrature drift `2.32e-15`, globally subluminal
     `max c_IS^2 = 0.33306 < 1/3`, exact `operator_bank.plenum_israel_stewart_viscous_3` match)
     plus 3-grid (`12^3, 16^3, 24^3`) genuine non-Beltrami (`nb0 = 0.9527`, `Z_amp = 1.446`)
     periodic 3D viscous NS NEC DNS (`p >= 6.3`, `viscous_err = 0.0`, `energy_err = 5.07e-10`,
     `min_nec_pos > 0`).

  2. `L4.4.5_ZERO_PROXY_DEWITT_CHIRAL_CTAU_UNIFICATION_5D_SHAMIR_OS_AND_OVERLAP_QED`
     (`PASS_ANALYTIC_AND_NUMERIC` -> `CERTIFIED_BU`, `NATIVE_DERIVATION` + `NG-IV.56`):
     Zero-proxy gauge-fixed 4D `Z^4` spin-1+FP (`xi`-inv `3.33e-16`), 2-form KR+BV, and 4D
     Kuhn `B_4` spin-2 (exact algebraic DeWitt factorization `1.33e-14` at `xi_g = 1`, unique
     GHP mode `9999/9999`) under `L0.4.0 det(e)=1` shear; `NG-IV.56` `T_Vor x Z_T` prism
     non-stationarity at `c_tau = 1` (`|df| >= 0.679`); 108.2x Overlap chiral reduction and
     self-stabilizing 5D Shamir DW-PV (`L_s=8, m_f=0.05`) stabilizing free-field SM+Grav
     (`+8.79`/`+9.37`) and PS+Grav+KR (`+20.84`/`+21.45`); 4D Overlap OS audit (`Z^4` 100% OS
     for `M_0 <= 1.0`, `2 D_4^*` `0%` link OS extending `NG-IV.50`); 5D Shamir DW `0/1728`
     global 4D OS violations & 384-elem `B_4` equivariance (`8.13e-15`); exact Kikukawa-Yamada
     1-loop Overlap QED Ward (`< 6e-17`), chiral mass protection (`|Sigma(0)| < 2e-17`), and
     speed lock (`< 2e-15`); and 51.5-e-fold (`22.4`-decade) Planck-to-`m_e` 1-loop RG.

  3. `L6.2.5_BOHR_VAN_LEEUWEN_SIGNALLING_NOGOS_AND_JOINT_M2_WIGNER_NEGATIVITY_NECESSITY`
     (`PASS_ANALYTIC_AND_NUMERIC` -> `CERTIFIED_BU`, `ELIMINATION_NOGO` + `NG-IV.54..55`):
     3-grid causal 1+1D KR wave (`0.00e+00` spacelike leak, `|S| <= 2`); pure-gauge exterior KR
     zero classical force vs. `R^0` Gauss-Whitehead linking; `NG-IV.54` Bohr-van Leeuwen
     classical canonical equilibrium gauge obstruction (3-grid Hall-FP `C_AB^eq -> 0` &
     6,000-traj Lorentz-Langevin SDE `|S| = 0.314` vs. quantum gauge-covariant `max|C_AB|=0.905`);
     `NG-IV.55` `O(1/R^3)` elliptic dipolar decay (`2.09e-14`) & diagnostic Gisin-Bohm
     signaling (`45.5 sigma` Model S1, `116.0 sigma` Model S2); diagnostic joint `M_2` Madelung
     PDE (`|S|=2.8284`, all-time marginal no-signaling `2.50e-16`, Bohmian `50.9 sigma > 2`, vs.
     `Q_B->0` collapse `2.0000`); and `T_Kel(1)` quadratic Moyal === Liouville (`0` SymPy res,
     3-grid `p = 2.0000`) + Wigner-negativity necessity under positive-Wigner measurements.

  4. `L6.4.8_NATIVE_2LOOP_LATTICE_QED_WARD_AND_B4_SPEED_LOCK`
     (`PASS_ANALYTIC_AND_NUMERIC` -> `CERTIFIED_BU`, `NATIVE_DERIVATION`):
     Zero `L6.4.0_EFT` genuine 2-loop 6-block lattice Wilson-QED vacuum polarization on 4D
     `Z^4` (`L = 4, 6`, plus exact `L = 8` Polyakov shift & 1-loop Ward), cross-checked against
     explicit `1024x1024` position-space FD (`diff <= 3.75e-13`), exact 2-loop Ward (`<= 2.91e-17`),
     exact 2-loop `B_4` speed lock `|Z_E^(2) - Z_B^(2)| <= 4.77e-18` (vs. `c_tau = 1.2` control
     `>= 1.32e-3`), and exponential Polyakov finite-volume decay (`L=8/L=4 = 0.0185`).

  5. `L7.3.5_HARTLE_THORNE_ILOVEQ_AND_KERR_BOLTZMANN_SUPERRADIANT_STABILIZATION`
     (`PASS_ANALYTIC_AND_NUMERIC` -> `CERTIFIED_BU`, `NON_CONTAMINATION_CHECK` + `NG-IV.57`):
     Dimensionless GR Hartle-Thorne `O(Omega^2)` `I-Love-Q` (`N = 400, 800, 1600`, all 9 RK4
     orders in `[3.95, 4.02]`, BH limit `(I_bar, Q_bar, k_2) = (4, 1, 0)`, `< 0.7%` Yagi-Yunes
     spread across self-bound CSS/incompressible EOS families) and `NG-IV.57` `s = 0` scalar
     Kerr Teukolsky superradiant cavity instability of lossless reflective walls (`Im(omega) > 0`
     for all `a > 0`) completely quenched by the Oshita-Wang-Afshordi thermal Boltzmann
     reflectivity ansatz using `L8.1.3` `T_H` (`max |R_B R_BH| = 0.99982 < 1`, `Im(omega) < 0`)
     while preserving echoes (`|R_B| >= 0.298`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


# =============================================================================
# 1. L0.4.8: KINETIC BOLTZMANN-BGK IS & 3-GRID NON-BELTRAMI NS NEC
# =============================================================================


@dataclass(frozen=True)
class KineticBoltzmannISAndNonBeltramiNSResult:
    passed_all_assertions: bool
    g_opt: int
    m_opt_dK: float
    sym_all_zero_residuals: bool
    quad_max_drift_32_48: float
    quad_max_drift_48_64: float
    max_bessel_err: float
    max_landau_err: float
    min_zeta_ce: float
    min_zeta_14: float
    max_cis_ce_sq: float
    max_cis_14_sq: float
    max_hurwitz_re: float
    max_opbank_diff: float
    rel_err_conformal_001: float
    nb0: float
    nb_T: float
    z_amp: float
    viscous_err: float
    energy_err: float
    min_nec_pos: float
    nec_final: float
    p_ekin: float
    p_z: float
    p_l2: float


@lru_cache(maxsize=1)
def verify_kinetic_boltzmann_is_and_nonbeltrami_ns_nec() -> KineticBoltzmannISAndNonBeltramiNSResult:
    """Verify `L0.4.8_KINETIC_BOLTZMANN_BGK_IS_AND_3GRID_NONBELTRAMI_NS_NEC`."""
    from . import _round20_tier_m_kinetic_is_2loop_qed_and_kerr_iloveq as r20c

    s1 = r20c.section1_kinetic_boltzmann_is_and_nonbeltrami_ns_nec()
    l1a = s1["l1a_kinetic_boltzmann_is"]
    l1b = s1["l1b_nonbeltrami_ns_nec"]
    sym_ok = all(int(v) == 1 for v in l1a["sym_residuals"].values())
    return KineticBoltzmannISAndNonBeltramiNSResult(
        passed_all_assertions=bool(s1["passed"] and l1a["passed"] and l1b["passed"] and sym_ok),
        g_opt=int(l1a["g_opt"]),
        m_opt_dK=float(l1a["m_opt_dK"]),
        sym_all_zero_residuals=bool(sym_ok),
        quad_max_drift_32_48=float(l1a["max_drift_32_48"]),
        quad_max_drift_48_64=float(l1a["max_drift_48_64"]),
        max_bessel_err=float(l1a["max_bessel_err"]),
        max_landau_err=float(l1a["max_landau_err"]),
        min_zeta_ce=float(l1a["min_zeta_ce"]),
        min_zeta_14=float(l1a["min_zeta_14"]),
        max_cis_ce_sq=float(l1a["max_cis_ce_sq"]),
        max_cis_14_sq=float(l1a["max_cis_14_sq"]),
        max_hurwitz_re=float(l1a["max_hurwitz_re"]),
        max_opbank_diff=float(l1a["max_opbank_diff"]),
        rel_err_conformal_001=float(l1a["rel_err_conformal_001"]),
        nb0=float(l1b["nb0"]),
        nb_T=float(l1b["nb_T"]),
        z_amp=float(l1b["Z_amp"]),
        viscous_err=float(l1b["viscous_err"]),
        energy_err=float(l1b["energy_err"]),
        min_nec_pos=float(l1b["min_nec_pos"]),
        nec_final=float(l1b["nec_final"]),
        p_ekin=float(l1b["p_ekin"]),
        p_z=float(l1b["p_z"]),
        p_l2=float(l1b["p_l2"]),
    )


# =============================================================================
# 2. L4.4.5: ZERO-PROXY DEWITT, 108x CHIRAL c_tau=1, 5D SHAMIR OS, OVERLAP QED
# =============================================================================


@dataclass(frozen=True)
class ZeroProxyDeWittChiralCtauAndShamirOSResult:
    passed_all_assertions: bool
    max_dewitt_bank_err: float
    max_dewitt_factorization_err: float
    ghp_unique_count_L10: int
    ghp_total_nz_L10: int
    kuhn_spin2_d2f_xi1: float
    kuhn_spin2_d2f_xi05: float
    kuhn_spin2_d2f_xi20: float
    kuhn_spin2_abs_df_L10: float
    p_obs_grav_xi05_L6_8_10: float
    z4_spin1_xi_inv_err_L10: float
    z4_spin1_d2f_xi1: float
    z4_spin1_d2f_xi025: float
    z4_kr_2form_d2f: float
    p_obs_scal_L6_8_10: float
    tvor_prism_max_dec_bank_err: float
    tvor_prism_max_ecr_bank_err: float
    tvor_prism_min_abs_df_L4: float
    d2f_wilson_cov: float
    d2f_overlap_m0: float
    d2f_shamir_pv_cov_Ls8: float
    chiral_reduction_ratio: float
    sm_grav_wilson_cov: float
    sm_grav_overlap_m0: float
    sm_grav_shamir_pv: float
    ps_grav_kr_overlap: float
    ps_grav_kr_shamir_pv: float
    max_f4_bank_err: float
    max_shamir_bank_err: float
    gw_err_z4_M10: float
    gw_err_f4_M10: float
    doublers_z4_gapped: int
    doublers_f4_gapped: int
    o4_f4_aniso_sympy_zero: bool
    locality_z4_r2: float
    os_z4_M10_site_fails: int
    os_z4_M10_link_fails: int
    os_f4_M10_link_fails: int
    shamir_5d_n3_pts: int
    shamir_5d_Ls8_neg_t: int
    shamir_5d_Ls12_neg_t: int
    shamir_5d_alpha_gw: float
    shamir_5d_alpha_mres08: float
    shamir_5d_b4_384_max_err: float
    ov_qed_L6_ward_err: float
    ov_qed_L6_sig0_norm: float
    ov_qed_L6_dz_eb: float
    ov_qed_L6_dz_psi: float
    ctrl_wilson_additive_mass_L6: float
    rg_n_efolds_e: float
    rg_n_decades_e: float
    rg_p_rk4_qed: float
    rg_p_rk4_sm: float
    rg_decades_above_1e15_sm: float
    rg_eta_b4_me: float
    rg_dim6_1pev: float


@lru_cache(maxsize=1)
def verify_zero_proxy_dewitt_chiral_ctau_and_shamir_os() -> ZeroProxyDeWittChiralCtauAndShamirOSResult:
    """Verify `L4.4.5_ZERO_PROXY_DEWITT_CHIRAL_CTAU_UNIFICATION_5D_SHAMIR_OS_AND_OVERLAP_QED` & `NG-IV.56`."""
    from . import _round20_dewitt_chiral_ctau_shamir_os_and_overlap_qed as r20b

    bnd = r20b.run_round20_chiral_ctau_bundle()
    s1 = bnd["section1"]
    s2 = bnd["section2"]
    rg = s2["planck_to_ir_rg"]
    ov_l6 = s2["overlap_qed_1loop"]["L6_m0.0"]
    return ZeroProxyDeWittChiralCtauAndShamirOSResult(
        passed_all_assertions=bool(bnd["passed_all_assertions"]),
        max_dewitt_bank_err=float(s1["max_dewitt_bank_err"]),
        max_dewitt_factorization_err=float(s1["max_dewitt_factorization_err"]),
        ghp_unique_count_L10=int(s1["ghp_unique_count_L10"]),
        ghp_total_nz_L10=int(s1["ghp_total_nz_L10"]),
        kuhn_spin2_d2f_xi1=float(s1["kuhn_spin2_d2f_xi1"]),
        kuhn_spin2_d2f_xi05=float(s1["kuhn_spin2_d2f_xi05"]),
        kuhn_spin2_d2f_xi20=float(s1["kuhn_spin2_d2f_xi20"]),
        kuhn_spin2_abs_df_L10=float(s1["kuhn_spin2_abs_df_L10"]),
        p_obs_grav_xi05_L6_8_10=float(s1["p_obs_grav_xi05_L6_8_10"]),
        z4_spin1_xi_inv_err_L10=float(s1["z4_spin1_xi_inv_err_L10"]),
        z4_spin1_d2f_xi1=float(s1["z4_spin1_d2f_xi1"]),
        z4_spin1_d2f_xi025=float(s1["z4_spin1_d2f_xi025"]),
        z4_kr_2form_d2f=float(s1["z4_kr_2form_d2f"]),
        p_obs_scal_L6_8_10=float(s1["p_obs_scal_L6_8_10"]),
        tvor_prism_max_dec_bank_err=float(s1["tvor_prism_max_dec_bank_err"]),
        tvor_prism_max_ecr_bank_err=float(s1["tvor_prism_max_ecr_bank_err"]),
        tvor_prism_min_abs_df_L4=float(s1["tvor_prism_min_abs_df_L4"]),
        d2f_wilson_cov=float(s1["d2f_wilson_cov"]),
        d2f_overlap_m0=float(s1["d2f_overlap_m0"]),
        d2f_shamir_pv_cov_Ls8=float(s1["d2f_shamir_pv_cov_Ls8"]),
        chiral_reduction_ratio=float(s1["chiral_reduction_ratio"]),
        sm_grav_wilson_cov=float(s1["sm_grav_wilson_cov"]),
        sm_grav_overlap_m0=float(s1["sm_grav_overlap_m0"]),
        sm_grav_shamir_pv=float(s1["sm_grav_shamir_pv"]),
        ps_grav_kr_overlap=float(s1["ps_grav_kr_overlap"]),
        ps_grav_kr_shamir_pv=float(s1["ps_grav_kr_shamir_pv"]),
        max_f4_bank_err=float(s2["max_f4_bank_err"]),
        max_shamir_bank_err=float(s2["max_shamir_bank_err"]),
        gw_err_z4_M10=float(s2["gw_max_err"]["z4_M1.0"]),
        gw_err_f4_M10=float(s2["gw_max_err"]["f4_M1.0"]),
        doublers_z4_gapped=int(s2["doubler_audit"]["z4_M1.0"]["n_doub_gapped"]),
        doublers_f4_gapped=int(s2["doubler_audit"]["f4_M1.0"]["n_doub_gapped"]),
        o4_f4_aniso_sympy_zero=(str(s2["o4_f4_aniso_sympy_res"]) == "0"),
        locality_z4_r2=float(s2["locality_z4_L12"]["r2_exp_fit"]),
        os_z4_M10_site_fails=int(s2["os_overlap_audit"]["z4_M1.0"]["site"]["n_fail"]),
        os_z4_M10_link_fails=int(s2["os_overlap_audit"]["z4_M1.0"]["link"]["n_fail"]),
        os_f4_M10_link_fails=int(s2["os_overlap_audit"]["f4_M1.0"]["link"]["n_fail"]),
        shamir_5d_n3_pts=int(s2["shamir_5d_n3_pts"]),
        shamir_5d_Ls8_neg_t=int(s2["shamir_5d_per_ls"][8]["n_neg_t"]),
        shamir_5d_Ls12_neg_t=int(s2["shamir_5d_per_ls"][12]["n_neg_t"]),
        shamir_5d_alpha_gw=float(s2["shamir_5d_alpha_gw"]),
        shamir_5d_alpha_mres08=float(s2["shamir_5d_alpha_mres08"]),
        shamir_5d_b4_384_max_err=float(s2["shamir_5d_b4_384_max_err"]),
        ov_qed_L6_ward_err=float(ov_l6["ward_err"]),
        ov_qed_L6_sig0_norm=float(ov_l6["sig0_norm"]),
        ov_qed_L6_dz_eb=float(ov_l6["dz_eb"]),
        ov_qed_L6_dz_psi=float(ov_l6["dz_psi"]),
        ctrl_wilson_additive_mass_L6=float(s2["ctrl_wilson_additive_mass_L6"]),
        rg_n_efolds_e=float(rg["n_efolds_e"]),
        rg_n_decades_e=float(rg["n_decades_e"]),
        rg_p_rk4_qed=float(rg["p_rk4_qed"]),
        rg_p_rk4_sm=float(rg["p_rk4_sm"]),
        rg_decades_above_1e15_sm=float(rg["decades_above_1e15_sm"]),
        rg_eta_b4_me=float(rg["eta_b4_me"]),
        rg_dim6_1pev=float(rg["dim6_1pev"]),
    )


# =============================================================================
# 3. L6.2.5: BOHR-VAN LEEUWEN & SIGNALING NO-GOS + JOINT M_2 / WIGNER NECESSITY
# =============================================================================


@dataclass(frozen=True)
class BohrVanLeeuwenSignalingAndWignerNecessityResult:
    passed_all_assertions: bool
    kr_max_spacelike_leak: float
    kr_p_exact_cfl1_fine: float
    kr_s_chsh_retarded: float
    gw_all_sympy_zero: bool
    gw_max_err_scaled_linked: float
    gw_max_err_stretched_n256: float
    bvl_all_sympy_zero: bool
    bvl_fp_c_ab_finest: float
    bvl_fp_p_l2_fine: float
    bvl_qm_c_ab_max_finest: float
    bvl_qm_p_e0: float
    bvl_sde_s_chsh: float
    dipolar_decay_exp: float
    dipolar_quad_rel_err: float
    sig_s1_delta_p: float
    sig_s1_z_score: float
    sig_s2_delta_p: float
    sig_s2_z_score: float
    m2_pde_rho_l2_err_finest: float
    m2_pde_max_marginal_diff_finest: float
    m2_s_chsh_pde: float
    m2_s_chsh_bohm: float
    m2_bohm_z_above_2: float
    m2_s_chsh_qb0: float
    tkel_tr_p_cycle: float
    tkel_logical_modes: int
    hopf_c_ab: float
    werner_sw_tr_singlet_err: float
    werner_sw_tr_bell_thresh_err: float
    moyal_quad_hbar2_zero: bool
    symplectic_err: float
    wigner_liouville_max_diff_96: float
    wigner_liouville_p_fine: float
    cv_singlet_min_w: float
    cv_singlet_neg_vol_exact: float
    gaussian_max_chsh_all_r: float
    sw_singlet_min_w: float
    sw_bell_thresh_min_w: float


@lru_cache(maxsize=1)
def verify_bvl_signaling_nogos_and_m2_wigner_necessity() -> BohrVanLeeuwenSignalingAndWignerNecessityResult:
    """Verify `L6.2.5_BOHR_VAN_LEEUWEN_SIGNALLING_NOGOS_AND_JOINT_M2_WIGNER_NEGATIVITY_NECESSITY` & `NG-IV.54..55`."""
    from . import _round20_kr_holonomy_bvl_and_m2_wigner_nogos as r20a

    bnd = r20a.run_round20_qm_bell_bundle()
    s1 = bnd["section1"]
    s2 = bnd["section2"]
    l1a = s1["l1a_causal_kr_wave"]
    l1b = s1["l1b_topological_gw_linking"]
    l2a = s1["l2a_bohr_van_leeuwen_nogo"]
    l2b = s1["l2b_elliptic_decay_and_signaling_nogo"]
    l3a = s2["l3a_joint_m2_madelung_nosignaling_and_bohmian_chsh"]
    l3b = s2["l3b_tkel_quadratic_moyal_and_wigner_negativity"]
    ob = l3b["operator_bank_checks"]

    gw_sym_ok = all(int(v) == 0 for v in l1b["sympy_nonzero_residuals"].values())
    bvl_res = l2a["sympy_nonzero_residuals"]
    bvl_sym_ok = (
        int(bvl_res["jacobian_minus_1"]) == 0
        and int(bvl_res["d_rho_eq_dg"]) == 0
        and int(bvl_res["c_ab_eq"]) == 0
        and int(bvl_res["qm_madelung_kinetic_split"]) == 0
        and bool(bvl_res["byers_yang_dE_dPhi_nonzero"])
    )
    moyal_zero = int(l3b["sympy_nonzero_residuals"]["quadratic_moyal_hbar2"]) == 0

    return BohrVanLeeuwenSignalingAndWignerNecessityResult(
        passed_all_assertions=bool(bnd["passed_all_assertions"] and gw_sym_ok and bvl_sym_ok and moyal_zero),
        kr_max_spacelike_leak=float(l1a["max_spacelike_leak_all"]),
        kr_p_exact_cfl1_fine=float(l1a["p_exact_cfl1"][1]),
        kr_s_chsh_retarded=float(l1a["s_chsh_retarded"]),
        gw_all_sympy_zero=bool(gw_sym_ok),
        gw_max_err_scaled_linked=float(l1b["max_err_scaled_linked"]),
        gw_max_err_stretched_n256=float(l1b["max_err_stretched_linked_n256"]),
        bvl_all_sympy_zero=bool(bvl_sym_ok),
        bvl_fp_c_ab_finest=float(l2a["fp_c_ab_finest"]),
        bvl_fp_p_l2_fine=float(l2a["fp_p_l2"][1]),
        bvl_qm_c_ab_max_finest=float(l2a["qm_c_ab_max_finest"]),
        bvl_qm_p_e0=float(l2a["qm_p_e0"]),
        bvl_sde_s_chsh=float(l2a["sde_s_chsh"]),
        dipolar_decay_exp=float(l2b["dipolar_decay_exp"]),
        dipolar_quad_rel_err=float(l2b["quad_rel_err"]),
        sig_s1_delta_p=float(l2b["diagnostic_model_s1_adhoc_nonlocal_drift"]["delta_p_sig"]),
        sig_s1_z_score=float(l2b["diagnostic_model_s1_adhoc_nonlocal_drift"]["z_score"]),
        sig_s2_delta_p=float(l2b["diagnostic_model_s2_noneq_bohmian_guidance"]["delta_p_sig"]),
        sig_s2_z_score=float(l2b["diagnostic_model_s2_noneq_bohmian_guidance"]["z_score"]),
        m2_pde_rho_l2_err_finest=float(l3a["pde_rho_l2_err_finest"]),
        m2_pde_max_marginal_diff_finest=float(l3a["pde_max_marginal_diff_finest"]),
        m2_s_chsh_pde=float(l3a["s_chsh_pde"]),
        m2_s_chsh_bohm=float(l3a["s_chsh_bohm"]),
        m2_bohm_z_above_2=float(l3a["z_above_2"]),
        m2_s_chsh_qb0=float(l3a["s_chsh_classical_hj_qb0"]),
        tkel_tr_p_cycle=float(ob["tkel_tr_p_cycle"]),
        tkel_logical_modes=int(ob["tkel_logical_modes"]),
        hopf_c_ab=float(ob["hopf_c_ab"]),
        werner_sw_tr_singlet_err=float(ob["werner_sw_tr_singlet_err"]),
        werner_sw_tr_bell_thresh_err=float(ob["werner_sw_tr_bell_thresh_err"]),
        moyal_quad_hbar2_zero=bool(moyal_zero),
        symplectic_err=float(l3b["symplectic_err"]),
        wigner_liouville_max_diff_96=float(l3b["wigner_liouville_max_diffs"][96]),
        wigner_liouville_p_fine=float(l3b["wigner_liouville_p_orders"][1]),
        cv_singlet_min_w=float(l3b["cv_singlet_min_w"]),
        cv_singlet_neg_vol_exact=float(l3b["cv_singlet_neg_vol_exact"]),
        gaussian_max_chsh_all_r=float(l3b["gaussian_max_chsh_all_r"]),
        sw_singlet_min_w=float(l3b["sw_singlet_min_w"]),
        sw_bell_thresh_min_w=float(l3b["sw_bell_thresh_min_w"]),
    )


# =============================================================================
# 4. L6.4.8: NATIVE 2-LOOP LATTICE QED WARD & B_4 SPEED LOCK (ZERO L6.4.0_EFT)
# =============================================================================


@dataclass(frozen=True)
class Native2LoopLatticeQEDWardAndB4LockResult:
    passed_all_assertions: bool
    pos_inv_res: float
    fd_err_pi1_q0: float
    fd_err_pi2_q0: float
    fd_err_pi1_qt: float
    fd_err_pi2_qt: float
    fd_long_null_qt: float
    max_ward2: float
    max_long_null: float
    max_b4_lock_err: float
    min_aniso_split: float
    tot_deriv_match_L4: float
    per_err_L4: float
    cont_mass_L4: float
    polyakov_decay_4_to_8: float
    ze2_L4: float
    ze2_L6: float
    ward1_L8: float


@lru_cache(maxsize=1)
def verify_native_2loop_lattice_qed_ward_and_b4_lock() -> Native2LoopLatticeQEDWardAndB4LockResult:
    """Verify `L6.4.8_NATIVE_2LOOP_LATTICE_QED_WARD_AND_B4_SPEED_LOCK`."""
    from . import _round20_tier_m_kinetic_is_2loop_qed_and_kerr_iloveq as r20c

    s2 = r20c.section2_native_2loop_lattice_qed_ward_and_b4_lock()
    return Native2LoopLatticeQEDWardAndB4LockResult(
        passed_all_assertions=bool(s2["passed"]),
        pos_inv_res=float(s2["pos_inv_res"]),
        fd_err_pi1_q0=float(s2["fd_err_pi1_q0"]),
        fd_err_pi2_q0=float(s2["fd_err_pi2_q0"]),
        fd_err_pi1_qt=float(s2["fd_err_pi1_qt"]),
        fd_err_pi2_qt=float(s2["fd_err_pi2_qt"]),
        fd_long_null_qt=float(s2["fd_long_null_qt"]),
        max_ward2=float(s2["max_ward2"]),
        max_long_null=float(s2["max_long_null"]),
        max_b4_lock_err=float(s2["max_b4_lock_err"]),
        min_aniso_split=float(s2["min_aniso_split"]),
        tot_deriv_match_L4=float(s2["tot_deriv_match_L4"]),
        per_err_L4=float(s2["per_err_L4"]),
        cont_mass_L4=float(s2["cont_mass_L4"]),
        polyakov_decay_4_to_8=float(s2["polyakov_decay_4_to_8"]),
        ze2_L4=float(s2["results_iso"][4]["Z_E_2"]),
        ze2_L6=float(s2["results_iso"][6]["Z_E_2"]),
        ward1_L8=float(s2["results_iso"][8]["ward1_qt"]),
    )


# =============================================================================
# 5. L7.3.5: HARTLE-THORNE I-LOVE-Q & KERR BOLTZMANN SUPERRADIANT QUENCHING
# =============================================================================


@dataclass(frozen=True)
class HartleThorneILoveQAndKerrBoltzmannResult:
    passed_all_assertions: bool
    sym_ht_all_zero: bool
    op_tid_res: float
    min_rk4_order: float
    max_rk4_order: float
    max_I_spread: float
    max_Q_spread: float
    bh_edge_I_bar: float
    bh_edge_Q_bar: float
    lam_bh_lim: float
    kerr_schrod_res_zero: bool
    max_wronsk_err: float
    unitary_err_a0: float
    det_err_a0: float
    a0_passive: bool
    all_lossless_unstable: bool
    all_boltz_stable: bool
    echo_survives: bool
    max_boltz_loop_gain_all: float
    min_r_boltz_at_qnm: float


@lru_cache(maxsize=1)
def verify_hartle_thorne_iloveq_and_kerr_boltzmann_quenching() -> HartleThorneILoveQAndKerrBoltzmannResult:
    """Verify `L7.3.5_HARTLE_THORNE_ILOVEQ_AND_KERR_BOLTZMANN_SUPERRADIANT_STABILIZATION` & `NG-IV.57`."""
    from . import _round20_tier_m_kinetic_is_2loop_qed_and_kerr_iloveq as r20c

    s3 = r20c.section3_hartle_thorne_iloveq_and_kerr_boltzmann_quenching()
    l3a = s3["l3a_hartle_thorne_iloveq"]
    l3b = s3["l3b_kerr_boltzmann_quenching"]
    sym_ok = all(int(v) == 1 for v in l3a["sym_identities"].values())
    all_orders = [
        float(entry[k])
        for entry in l3a["conv_orders"].values()
        for k in ("p_I", "p_Q", "p_L")
    ]
    return HartleThorneILoveQAndKerrBoltzmannResult(
        passed_all_assertions=bool(s3["passed"] and l3a["passed"] and l3b["passed"] and sym_ok),
        sym_ht_all_zero=bool(sym_ok),
        op_tid_res=float(l3a["op_tid_res"]),
        min_rk4_order=min(all_orders),
        max_rk4_order=max(all_orders),
        max_I_spread=float(l3a["max_I_spread"]),
        max_Q_spread=float(l3a["max_Q_spread"]),
        bh_edge_I_bar=float(l3a["bh_edge"]["I_bar"]),
        bh_edge_Q_bar=float(l3a["bh_edge"]["Q_bar"]),
        lam_bh_lim=float(l3a["lam_bh_lim"]),
        kerr_schrod_res_zero=(int(l3b["schrod_res_zero"]) == 1),
        max_wronsk_err=float(l3b["max_wronsk_err"]),
        unitary_err_a0=float(l3b["unitary_err_a0"]),
        det_err_a0=float(l3b["det_err_a0"]),
        a0_passive=bool(l3b["a0_passive"]),
        all_lossless_unstable=bool(l3b["all_lossless_unstable"]),
        all_boltz_stable=bool(l3b["all_boltz_stable"]),
        echo_survives=bool(l3b["echo_survives"]),
        max_boltz_loop_gain_all=float(l3b["max_boltz_loop_gain_all"]),
        min_r_boltz_at_qnm=float(l3b["min_r_boltz_at_qnm"]),
    )
