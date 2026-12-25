r"""VPFT Round 19 Master Key Closures: Beltrami Port Homogenization, 4D 24-Cell Pareto &
Bosonic c_tau=1 Stabilization, and Koopman/Automaton/Local-Bath Quantum No-Gos
(`dag_round19_master_key_closures.py`)
======================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifiers for all three Round 19 pure
`CERTIFIED_BU` DAG nodes vetted by `@vpft-hostile-referee` (zero exploratory imports;
not eagerly imported in `pft5/__init__.py`):

  1. `L2.2.5_CONFINED_DISPHENOID_BELTRAMI_PORT_HOMOGENIZATION_AND_UNPINNED_NOGO`
     (`PASS_ANALYTIC_AND_NUMERIC` -> `CERTIFIED_BU`, `NATIVE_DERIVATION` + `NG-IV.49`):
     Unpinned `<110>` Beltrami triad & bipartite instability no-go (`NG-IV.49`:
     Arnold `<100>` eigenvalue `-1.022031`, `|n|^2 <= 5` Galerkin linearized Euler
     growth `+0.417820`, 2-grid `24^3`/`32^3` Euler + `24^3` `Re=200` NS amplification
     `1.70e4x–1.60e5x`, unpinned bipartite `57.26%` Lamb residual & `H_stag` collapse)
     paired with confined disphenoid `H_0(curl, Omega_disp)` `p=6..10` convergence
     (`lambda_1^curl d_K = 4.542088`, `p=9->10` drift `0.0658%`), exact Arnold
     coercivity, `D_{2d}` `B_1` chiral-shear cancellation (`M_odd = +-gamma_xy/12`),
     exact 12-cell bipartite Voigt=Reuss cubic isotropy (`||K_int^T M_24^{bip} S_24|| < 1e-13`,
     Bloch `c_sound^2 === 1/eta_K^iso`), and bijective Moffatt helicity lock
     (`H(-mu) = -H(+mu)`, `H_tot = 0`, `min dH_belt/dmu >= 16/3`, `min dH_poly/dmu > 5.3`).

  2. `L4.4.4_FOUR_DIM_REGULATOR_PARETO_24CELL_LEAPFROG_AND_BOSONIC_CTAU_LOCK`
     (`PASS_ANALYTIC_AND_NUMERIC` -> `CERTIFIED_BU`, `NATIVE_DERIVATION` + `NG-IV.50`):
     Exact stacked `L5.3.4` BCC leapfrog `<-> 2 D_4^*` 24-cell (`|W(F_4)| = 1152`,
     `0.00e+00` 4D spherical 4-design $O(k^4)$ anisotropy, `71/71` doublers gapped,
     `L=6,8` 1-loop QED speed lock `< 1.2e-14`), exact 3-regime 4D regulator Pareto
     no-go across the 4 tested local regulators (`NG-IV.50`: `Z^4 r_W=1` global OS +
     0 all-loops LIV vs. `24-nn W(F_4)` `t+-2` OS ghosts `-4.49e-2`, `16-nn B_4` UV OS
     breach `k_crit = 0.701`, and `L6.3.3` Strang-Trotter `NG-IV.34` LIV), and
     `L0.4.0 det(e)=1` bosonic UV `c_tau=1` stabilization budget (`164` 3D modes
     stabilizing 1g everywhere & 3g on `Z4_oslink`; `216..408` 4D modes stabilizing
     all 3 SM generations across all 4 regulators & `m_0 in {0.05..1.00}`, plus exact
     `B_4` Hooke `+16/3` and Kuhn `+80/3` shear curvature).

  3. `L6.2.4_KOOPMAN_AUTOMATON_LOCAL_BATH_NOGOS_AND_S3_MODULI_NECESSITY`
     (`PASS_ANALYTIC_AND_NUMERIC` -> `CERTIFIED_BU`, `ELIMINATION_NOGO` + `NG-IV.51..53`):
     Classical Koopman/Yoshida-6 (`500` particles, `P_cl === 0.0` vs `P_qm = 0.9988`),
     fast-Voronoi Kapitza (`Omega=20,40,80`, `O(1/Omega^2)` potential shift only, `0`
     tunneling), and 1D scalar Nelson Wallstrom nodal wall (`lambda_1 = 0`, `0` SDE
     crossings) vs. `S^3` Hopf-rotor smooth bypass (`rho_min = 0.0990`, 3-grid FP
     `lambda_1 = 0.1398`, `p = 2.034`) (`NG-IV.51`); deterministic reversible `T_Kel(1)`
     BKSF permutations `P_lin`/`P_nl` (`||P|s>||_0 === 1`, `S_vN === 0`, `|S_CHSH| <= 2`)
     vs. quantum BKSF `U_tb(dt)` (`dt=0.25, 0.75`, support `2,002–2,048`, `S_vN 0.521–1.678`,
     `|S_CHSH| = 2*sqrt(2)`) (`NG-IV.52`); and local factorized `S^3 x S^3` stochastic bath
     Bell no-go (`C_{AB} === 0` vs. `-4 q_A q_B/(q_A^2+q_B^2)^2`, Fine LP `max|S| === 2.0`,
     Birkhoff contraction `< 1e-15`, `v* = 1/sqrt(2)`, `4,000`-pair `Model L` SDE `|S| <= 2`
     vs. `Model NL` `Rat_2` `4,000`-shot MC `37.05 sigma` & separate 2D SDE `Corr ~ -0.20`)
     (`NG-IV.53`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


# =============================================================================
# 1. L2.2.5: CONFINED DISPHENOID BELTRAMI PORT HOMOGENIZATION & NG-IV.49
# =============================================================================


@dataclass(frozen=True)
class ConfinedDisphenoidBeltramiPortResult:
    passed_all_assertions: bool
    arnold_100_neg_eig: float
    lin_growth_rate_nmax2: float
    beltrami_24_euler_amp: float
    beltrami_24_euler_ret: float
    beltrami_24_ns_amp: float
    beltrami_24_ns_ret: float
    beltrami_32_euler_amp: float
    beltrami_32_euler_ret: float
    bipartite_24_lamb_res: float
    bipartite_24_euler_hstag_ret: float
    bipartite_24_ns_hstag_ret: float
    bipartite_32_euler_hstag_ret: float
    lam1_p8: float
    lam1_p9: float
    lam1_p10: float
    d1_9_to_10: float
    max_eta_drift_9_to_10: float
    max_coercivity_formula_err: float
    eta_iso_06: float
    eta_iso_08: float
    c2_iso_taylor: float
    c3_xy_taylor: float
    cell_even_block_err: float
    cell_odd_formula_err: float
    operator_bank_max_err: float
    mirror_conj_err: float
    max_kmac_err: float
    max_keff_bip_err: float
    max_kint_bip_err: float
    max_c2_rich_err: float
    max_c2_aniso: float
    uni_softening_06: float
    uni_softening_08: float
    h_net_bip_rel_max: float
    min_dh_dmu_belt: float
    min_dh_dmu_poly_iso: float
    odd_err_max: float


@lru_cache(maxsize=1)
def verify_confined_disphenoid_beltrami_port_homogenization() -> ConfinedDisphenoidBeltramiPortResult:
    """Verify `L2.2.5_CONFINED_DISPHENOID_BELTRAMI_PORT_HOMOGENIZATION_AND_UNPINNED_NOGO` & `NG-IV.49`."""
    from . import _round19_beltrami_kport_and_bipartite_homogenization as r19a

    bnd = r19a.run_round19_beltrami_kport_bundle()
    s1 = bnd["section1"]
    s2 = bnd["section2"]
    bd = s1["beltrami_dns"]
    bp = s1["bipartite_dns"]
    d2d = s2["d2d_symmetry"]
    h12 = s2["homogenization_12cell"]
    hl = s2["helicity_lock"]
    sw = s2["stiffness_sweep"]
    tay = s2["low_mu_taylor"]
    return ConfinedDisphenoidBeltramiPortResult(
        passed_all_assertions=bool(bnd["passed_all_assertions"]),
        arnold_100_neg_eig=float(s1["arnold_100_neg_eig"]),
        lin_growth_rate_nmax2=float(s1["lin_growth_rate_full"]),
        beltrami_24_euler_amp=float(bd["grid_24"]["euler_e100_growth"]),
        beltrami_24_euler_ret=float(bd["grid_24"]["euler_e110_retention"]),
        beltrami_24_ns_amp=float(bd["grid_24"]["ns200_e100_growth"]),
        beltrami_24_ns_ret=float(bd["grid_24"]["ns200_e110_retention"]),
        beltrami_32_euler_amp=float(bd["grid_32"]["euler_e100_growth"]),
        beltrami_32_euler_ret=float(bd["grid_32"]["euler_e110_retention"]),
        bipartite_24_lamb_res=float(bp["grid_24"]["lamb_residual_ratio"]),
        bipartite_24_euler_hstag_ret=float(bp["grid_24"]["euler_h_stag_retention"]),
        bipartite_24_ns_hstag_ret=float(bp["grid_24"]["ns100_h_stag_retention"]),
        bipartite_32_euler_hstag_ret=float(bp["grid_32"]["euler_h_stag_retention"]),
        lam1_p8=float(s2["lam1_p8"]),
        lam1_p9=float(s2["lam1_p9"]),
        lam1_p10=float(s2["lam1_p10"]),
        d1_9_to_10=float(s2["d1_9_to_10"]),
        max_eta_drift_9_to_10=float(s2["max_eta_drift_9_to_10"]),
        max_coercivity_formula_err=float(s2["max_coercivity_formula_err"]),
        eta_iso_06=float(sw["r_0.6"]["eta_iso"]),
        eta_iso_08=float(sw["r_0.8"]["eta_iso"]),
        c2_iso_taylor=float(tay["c2_iso"]),
        c3_xy_taylor=float(tay["c3_xy"]),
        cell_even_block_err=float(d2d["cell_even_block_err"]),
        cell_odd_formula_err=float(d2d["cell_odd_formula_err"]),
        operator_bank_max_err=float(d2d["operator_bank_max_err"]),
        mirror_conj_err=float(d2d["mirror_conj_err"]),
        max_kmac_err=float(h12["max_kmac_err"]),
        max_keff_bip_err=float(h12["max_keff_bip_err"]),
        max_kint_bip_err=float(h12["max_kint_bip_err"]),
        max_c2_rich_err=float(h12["max_c2_rich_err"]),
        max_c2_aniso=float(h12["max_c2_aniso"]),
        uni_softening_06=float(h12["uniform_softening_06"]),
        uni_softening_08=float(h12["uniform_softening_08"]),
        h_net_bip_rel_max=float(hl["h_net_bip_rel_max"]),
        min_dh_dmu_belt=float(hl["min_dh_dmu_belt"]),
        min_dh_dmu_poly_iso=float(hl["min_dh_dmu_poly_iso"]),
        odd_err_max=float(hl["odd_err_max"]),
    )


# =============================================================================
# 2. L4.4.4: 4D 24-CELL REGULATOR PARETO (NG-IV.50) & BOSONIC c_tau=1 LOCK
# =============================================================================


@dataclass(frozen=True)
class FourDimRegulatorParetoAndBosonicLockResult:
    passed_all_assertions: bool
    stacked_bcc_equals_2d4star: bool
    wf4_order: int
    b4_order: int
    t4_n24_max_err: float
    sympy_s0_f4_o3_res: int
    sympy_w_f4_o4_res: int
    reynolds_rank4_wf4: int
    reynolds_rank4_b4: int
    operator_bank_f4_err: float
    n_naive_f4_zeros: int
    n_doublers_gapped_f4: int
    qed_l8_z4_dz_eb: float
    qed_l8_f4_dz_eb: float
    qed_l8_b4_dz_eb: float
    qed_l8_f4_ward: float
    os_z4_violations: int
    os_z4_min_eig: float
    os_f4_gamma_site: float
    os_b4_uv_k_crit: float
    os_b4_ir_ball_r05: float
    st_l633_unitarity_err: float
    z4_aniso_1pev: float
    det1_max_abs_df_b: float
    det1_max_abs_df_f: float
    sympy_t_tegr_res: int
    sympy_d2_tegr_res: int
    kuhn4d_k0_shear_curv: float
    hooke_b4_d2f1: float
    kuhn_4simplex_d2f1: float
    sm_instability_z4_cov: float
    sm_instability_d4_vor: float
    sm_instability_z4_oslink: float
    vpft_164_1g_d4_vor: float
    vpft_164_3g_z4_oslink: float
    vpft_164_3g_d4_vor: float
    vpft_216_3g_d4_vor: float
    vpft_408_3g_z4_oslink: float


@lru_cache(maxsize=1)
def verify_four_dim_regulator_pareto_and_bosonic_ctau_lock() -> FourDimRegulatorParetoAndBosonicLockResult:
    """Verify `L4.4.4_FOUR_DIM_REGULATOR_PARETO_24CELL_LEAPFROG_AND_BOSONIC_CTAU_LOCK` & `NG-IV.50`."""
    from . import _round19_d4star_pareto_os_and_ctau_stabilization as r19b

    bnd = r19b.run_round19_d4star_pareto_bundle()
    s1 = bnd["section1"]
    s2 = bnd["section2"]
    geo = s1["geometry_24cell"]
    dbl = s1["doubler_gapping"]
    qed_iso = s1["qed_1loop_speed_lock"]["isotropic_L6_L8"]
    par = s1["pareto_4d_regulators"]
    os12 = par["os_audit_12_cubed"]
    st = par["bcc_strang_trotter_l633"]
    stat = s2["stationarity_det1"]
    sf = s2["shear_flatness_and_elasticity"]
    bud = s2["vpft_mode_budget_L8"]
    hl_sm = s2["headline_sm_instability_m020"]

    z4_os = os12["z4_r1"]
    z4_min_eig = min(float(z4_os["min_site"]), float(z4_os["min_link"]), float(z4_os["min_even"]))
    z4_viols = int(z4_os["n_cplx"]) + int(z4_os["n_neg"]) + int(z4_os["n_multi_pos"])

    return FourDimRegulatorParetoAndBosonicLockResult(
        passed_all_assertions=bool(bnd["passed_all_assertions"]),
        stacked_bcc_equals_2d4star=bool(geo["stacked_bcc_equals_2d4star"]),
        wf4_order=int(geo["group_orders"]["W_F4"]),
        b4_order=int(geo["group_orders"]["B_4"]),
        t4_n24_max_err=float(geo["t4_n24_max_err"]),
        sympy_s0_f4_o3_res=int(geo["sympy_s0_f4_o3_res"]),
        sympy_w_f4_o4_res=int(geo["sympy_w_f4_o4_res"]),
        reynolds_rank4_wf4=int(geo["reynolds_ranks"]["W_F4"][3]),
        reynolds_rank4_b4=int(geo["reynolds_ranks"]["B_4"][3]),
        operator_bank_f4_err=float(geo["operator_bank_f4_cross_check_err"]),
        n_naive_f4_zeros=int(dbl["n_naive_f4_zeros_exact"]),
        n_doublers_gapped_f4=int(dbl["n_doublers_gapped_f4"]),
        qed_l8_z4_dz_eb=float(qed_iso["z4"]["L8"]["dz_eb"]),
        qed_l8_f4_dz_eb=float(qed_iso["f4_24"]["L8"]["dz_eb"]),
        qed_l8_b4_dz_eb=float(qed_iso["b4_16"]["L8"]["dz_eb"]),
        qed_l8_f4_ward=float(qed_iso["f4_24"]["L8"]["ward_q_err"]),
        os_z4_violations=z4_viols,
        os_z4_min_eig=z4_min_eig,
        os_f4_gamma_site=float(os12["f4_24_r1"]["gamma_site"]),
        os_b4_uv_k_crit=float(par["b4_16_uv_cplx_k_crit_r10"]),
        os_b4_ir_ball_r05=float(par["b4_16_ir_link_os_ball_r05"]),
        st_l633_unitarity_err=float(st["max_unitarity_err"]),
        z4_aniso_1pev=float(par["z4_aniso_1pev"]),
        det1_max_abs_df_b=float(stat["max_abs_df_b"]),
        det1_max_abs_df_f=float(stat["max_abs_df_f"]),
        sympy_t_tegr_res=int(sf["sympy_t_tegr_res"]),
        sympy_d2_tegr_res=int(sf["sympy_d2_tegr_dc2_res"]),
        kuhn4d_k0_shear_curv=float(sf["kuhn4d_h16_b4_k0_shear_curv"]),
        hooke_b4_d2f1=float(sf["hooke_b4_d2f1_float"]),
        kuhn_4simplex_d2f1=float(sf["kuhn_4simplex_d2f1_float"]),
        sm_instability_z4_cov=float(hl_sm["Z4_cov"]),
        sm_instability_d4_vor=float(hl_sm["D4star_vor"]),
        sm_instability_z4_oslink=float(hl_sm["Z4_oslink"]),
        vpft_164_1g_d4_vor=float(bud["D4star_vor"][0.20]["vpft_164_1g_8D"]),
        vpft_164_3g_z4_oslink=float(bud["Z4_oslink"][0.20]["vpft_164_3g_24D"]),
        vpft_164_3g_d4_vor=float(bud["D4star_vor"][0.20]["vpft_164_3g_24D"]),
        vpft_216_3g_d4_vor=float(bud["D4star_vor"][0.20]["vpft_216_3g_24D"]),
        vpft_408_3g_z4_oslink=float(bud["Z4_oslink"][0.20]["vpft_408_3g_24D"]),
    )


# =============================================================================
# 3. L6.2.4: KOOPMAN, AUTOMATON, & LOCAL S^3 x S^3 BATH NO-GOS (NG-IV.51..53)
# =============================================================================


@dataclass(frozen=True)
class KoopmanAutomatonAndLocalBathNoGosResult:
    passed_all_assertions: bool
    moyal_o2_sympy_res: int
    p_qm_thalf: float
    p_cl_symp_max: float
    kapitza_h_avg_sympy_res: int
    kapitza_pb_has_d2q: bool
    kapitza_all_zero_tunneling: bool
    kapitza_p_ord_q_fine: float
    wallstrom_lam1_scalar: float
    s3_lam1_fp_fine: float
    s3_p_ord_lam1: float
    s3_rho_min: float
    sde_scalar_crossings: int
    p_sde_s3_r: float
    tkel_dim: int
    tkel_bank_p_cycle_err: float
    perm_lin_period: int
    perm_nl_period: int
    perm_lin_support: int
    perm_nl_svn: float
    max_s_cl_adv: float
    tb_dt025_mean_supp: float
    tb_dt025_mean_svn: float
    tb_dt075_mean_svn: float
    s_qm_2048_tsirelson_err: float
    c_ab_prod_sympy_res: int
    c_ab_ent_sympy_res: int
    c_ab_at_half: float
    d2_qb_at_half: float
    corr_q2_exact: float
    bank_hessian_max_err: float
    fine_lp_abs_max: float
    fine_lp_err_2: float
    birkhoff_contraction_err: float
    qm_lp_feasible: bool
    v_star_err: float
    model_l_frac_crossed_a: float
    model_l_frac_crossed_b: float
    model_l_s_s3bath: float
    model_nl_tsirelson_err: float
    model_nl_z_above_bell: float
    model_nl_2d_sde_corr_q2: float


@lru_cache(maxsize=1)
def verify_koopman_automaton_and_local_bath_nogos() -> KoopmanAutomatonAndLocalBathNoGosResult:
    """Verify `L6.2.4_KOOPMAN_AUTOMATON_LOCAL_BATH_NOGOS_AND_S3_MODULI_NECESSITY` & `NG-IV.51..53`."""
    from . import _round19_koopman_automaton_and_stochastic_bell_nogos as r19c

    bnd = r19c.run_round19_koopman_bell_bundle()
    s1 = bnd["section1"]
    s2 = bnd["section2"]
    f3a1 = s1["f3a_i_koopman_vs_qm"]
    f3a2 = s1["f3a_ii_kapitza_averaging"]
    f3a3 = s1["f3a_iii_nelson_s3_bypass"]
    f3b = s2["f3b_tkel_automaton_nogo"]
    f3c_sym = s2["f3c_symbolic_bohm_curvature"]
    f3c_lp = s2["f3c_fine_polytope_lp_birkhoff"]
    f3c_sde = s2["f3c_sde_model_L_vs_NL"]

    return KoopmanAutomatonAndLocalBathNoGosResult(
        passed_all_assertions=bool(bnd["passed_all_assertions"]),
        moyal_o2_sympy_res=int(f3a1["moyal_o2_sympy_res"]),
        p_qm_thalf=float(f3a1["P_qm_Thalf"]),
        p_cl_symp_max=float(f3a1["P_cl_symp_max"]),
        kapitza_h_avg_sympy_res=int(f3a2["H_avg_sympy_res"]),
        kapitza_pb_has_d2q=bool(f3a2["pb_has_d2q"]),
        kapitza_all_zero_tunneling=bool(f3a2["all_zero_tunneling"]),
        kapitza_p_ord_q_fine=float(f3a2["p_ord_q"][-1]),
        wallstrom_lam1_scalar=float(f3a3["lam1_scalar"][-1]),
        s3_lam1_fp_fine=float(f3a3["lam1_s3"][-1]),
        s3_p_ord_lam1=float(f3a3["p_ord_lam1_s3"]),
        s3_rho_min=float(f3a3["rho_min_s3"]),
        sde_scalar_crossings=int(f3a3["sde_scalar_crossings"]),
        p_sde_s3_r=float(f3a3["P_sde_s3_R"]),
        tkel_dim=int(f3b["dim"]),
        tkel_bank_p_cycle_err=float(f3b["bank_p_cycle_err"]),
        perm_lin_period=int(f3b["P_lin"]["period_M"]),
        perm_nl_period=int(f3b["P_nl"]["period_M"]),
        perm_lin_support=int(f3b["P_lin"]["support_size_all_states"]),
        perm_nl_svn=float(f3b["P_nl"]["entanglement_S_vN_all_states"]),
        max_s_cl_adv=float(f3b["max_S_cl_adv"]),
        tb_dt025_mean_supp=float(f3b["tb_stats"][0.25]["mean_supp"]),
        tb_dt025_mean_svn=float(f3b["tb_stats"][0.25]["mean_S_vN"]),
        tb_dt075_mean_svn=float(f3b["tb_stats"][0.75]["mean_S_vN"]),
        s_qm_2048_tsirelson_err=float(f3b["tsirelson_err_2048"]),
        c_ab_prod_sympy_res=int(f3c_sym["C_AB_prod"]),
        c_ab_ent_sympy_res=int(f3c_sym["C_AB_ent_sympy_res"]),
        c_ab_at_half=float(f3c_sym["C_AB_at_half"]),
        d2_qb_at_half=float(f3c_sym["d2_QB_at_half"]),
        corr_q2_exact=float(f3c_sym["corr_q2_exact"]),
        bank_hessian_max_err=float(f3c_sym["bank_hessian_max_err"]),
        fine_lp_abs_max=float(f3c_lp["S_lp_abs_max"]),
        fine_lp_err_2=float(f3c_lp["lp_err_2"]),
        birkhoff_contraction_err=float(f3c_lp["contraction_max_err"]),
        qm_lp_feasible=bool(f3c_lp["qm_lp_feasible"]),
        v_star_err=float(f3c_lp["v_star_err"]),
        model_l_frac_crossed_a=float(f3c_sde["frac_crossed_A"]),
        model_l_frac_crossed_b=float(f3c_sde["frac_crossed_B"]),
        model_l_s_s3bath=float(f3c_sde["S_L_s3bath"]),
        model_nl_tsirelson_err=float(f3c_sde["tsirelson_err"]),
        model_nl_z_above_bell=float(f3c_sde["z_NL_above_bell"]),
        model_nl_2d_sde_corr_q2=float(f3c_sde["corr_q2_NL_sde"]),
    )
