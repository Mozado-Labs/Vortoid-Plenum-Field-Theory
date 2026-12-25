r"""VPFT Round 21 Closures: Polycrystalline Bicrystal Cohomology & KR Seam Transparency,
3D Supercell Intra-Cell 12-Vortoid Shamir & Floquet Continuous-Time LIV No-Go (NG-IV.58),
and Spacetime Boundary Bell Dichotomy (NG-IV.59) + Background/Memory No-Gos (NG-IV.60) +
Horizon Gate 4 Decoherence Bound
(`dag_round21_3d_shamir_bicrystal_and_spacetime_bell_closures.py`)
=========================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifiers for all three Round 21 pure
`CERTIFIED_BU` DAG nodes vetted by `@vpft-hostile-referee` (zero exploratory imports;
not eagerly imported in `pft5/__init__.py`):

  1. `L1.2.3_POLYCRYSTALLINE_BICRYSTAL_COHOMOLOGY_AND_KR_SEAM_TRANSPARENCY`
     (`PASS_ANALYTIC_AND_NUMERIC` -> `CERTIFIED_BU`, `NATIVE_DERIVATION`):
     9/9 genuine 3D periodic rotated BCC Voronoi bicrystals (`N_c in {16, 32, 64}` x
     `theta in {0.35, 0.65, 1.05}`), 56.25%-100% irregular 10-to-21-face seam polyhedra,
     exact Euler `chi === 0`, volume conservation `<= 8.88e-16`, `||d_1 d_0||_inf = ||d_2 d_1||_inf = 0`,
     Betti `(1, 3, 3, 1)` over both `R` and `F_2`, `251/251` irregular seam cells 100% `Z_2`
     2-form Bianchi closed, exact `operator_bank.seam_pentagonal_prism_cycle_projector_15()`,
     discrete Hodge bystander orthogonality `<= 1.72e-16` (geometric) & `<= 2.36e-16`
     (`+/- 40%` seam-idler perturbation), plus continuum `R^3` 3-grid cross-seam Gauss-Whitehead
     KR linking `|Lk - 1| <= 4.93e-9` (`p = 4.0003..4.0040`) vs. exterior dipole `R^-3.0009`.

  2. `L4.4.6_3D_SUPERCELL_INTRACELL_12VORTOID_SHAMIR_AND_FLOQUET_LIV_NOGO`
     (`PASS_ANALYTIC_AND_NUMERIC` -> `CERTIFIED_BU`, `NATIVE_DERIVATION` + `NG-IV.58`):
     Zero extra spatial dimensions (`extra_spatial_dimensions = 0`) for both 4D `B_4` / `2 D_4^*`
     (consolidated Level 1 check) and the finite `L_s = 12` open-chain Shamir intra-cell mode
     ladder (`s=0..5` in `V_+`, `s=6..11` in `V_-`, 3D spatial inversion `J_12`, exact match to
     `gv_12vortoid_intracell_shamir_12` and `shamir_5d_dw_transfer_4(ls=12)`, `T_48 > 0`,
     `det(T_48) = 1`, `m_res = 3.93e-9`, `GW_defect = 3.29e-11`, Schur-polar reduction to 4x4 `D_ov`);
     ground-state Ehrenfest stationarity (`mu_q = 0`) vs. diagnostic `U(1)` superfluid Clebsch clock
     (`mu_q = Omega_0 > 0`, 3-grid RK4 `p = 4.043`); externally driven smooth 3D BCC Floquet protocol
     (`p = 3.9989`, 96-O_h^D `2.71e-14`, Strang limit `1.55e-15`); and `NG-IV.58` continuous-time
     `Z^3 x R` & unfiltered Poisson/Matsubara sideband 1-loop QED LIV No-Go (`(dc_f - dc_gamma)/(alpha/pi)`
     converging to `-5.5424`, `30.70%` from `m != 0` Umklapp sidebands at `N_k = 6`, vs. exact
     discrete-tick `Z^3 x Z_T === Z^4` speed lock `|Z_E - Z_B| = 4.34e-17`).

  3. `L6.2.6_SPACETIME_BELL_DICHOTOMY_BG_MEMORY_NOGOS_AND_HORIZON_GATE4`
     (`PASS_ANALYTIC_AND_NUMERIC` -> `CERTIFIED_BU`, `ELIMINATION_NOGO` + `NG-IV.59` + `NG-IV.60`):
     `NG-IV.59` unimodular 4D spacetime Markov boundary-value Bell dichotomy (unselective positive
     filter `|S| <= 2`; selective positive boundary pins trigger macroscopic signaling `mean 0.444,
     max 0.848` when unbalanced, and even when balanced obey the exact SymPy Local Factorized
     Cross-Ratio Obstruction forbidding Hall's universal floor `0.04627 bits` / `0.27614` with
     symmetric balanced optimum `0.08017 bits` / `0.4693`) + Level 3 `12D M_2` in 3D space (`Q=2`,
     `0` extra spatial dims); `NG-IV.60a/b` classical background-subtraction / 81-vertex Garg-Mermin
     ceiling `eta_max = 2*(sqrt(2)-1) = 0.828427` and 18D 3D causal walking-droplet hydrodynamic
     path-memory No-Go (`|S| <= 1.804 < 2.0`, 3-grid RK4 `p >= 4.045`); strictly labeled
     `DIAGNOSTIC_COMPARISON_MODEL` Schwinger-Keldysh CTP singlet (`operator_bank`) & `chi_FR = -1`
     vs. `+1` (`W_min = 0, Q_min = +1/6` separable triplet) + exact `S^2 x S^2` Stratonovich-Weyl
     duality `kappa_W * kappa_E^2 = 9` (`r=sqrt(3)` Husimi `E_min=0, W_min=-2.0`; `r=3` interior-
     positive `E_min=0.2113, W_min=-6.5`); and Gate 4 quantum-BVP non-contamination horizon decoherence
     bound (`nu_bulk === 0`, 3-grid `p = 2.0000`, localized trap `exp(-1.88e52)` at cosmic `R_H`,
     high-impedance Robin delocalized box `R_cav^-3` giving 1 m Rb-87 `gamma = 1.78e-87 s^-1`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


# =============================================================================
# 1. L1.2.3: POLYCRYSTALLINE BICRYSTAL COHOMOLOGY & KR SEAM TRANSPARENCY
# =============================================================================


@dataclass(frozen=True)
class PolycrystallineBicrystalKRSeamResult:
    passed_all_assertions: bool
    n_bicrystal_configs: int
    all_chi_zero: bool
    all_nilpotency_exact_zero: bool
    all_betti_1331_R_and_F2: bool
    all_irreg_frac_gt_half: bool
    min_irreg_frac: float
    max_irreg_frac: float
    total_irregular_cells_z2_closed: str
    worst_del_vol_rel_err: float
    worst_vor_vol_rel_err: float
    worst_p_cycle_idem_err: float
    seam_prism_trace: float
    seam_prism_idem_err: float
    seam_prism_bianchi_z2_max: int
    worst_hodge_orthogonality_geom: float
    worst_hodge_orthogonality_idler_pm40: float
    worst_cohomology_class_shift_err: float
    min_linking_order_p: float
    max_linking_order_p: float
    max_linking_err_N256: float
    dipole_ols_slope: float
    linking_scale_invariance_slope: float


@lru_cache(maxsize=1)
def verify_polycrystalline_bicrystal_cohomology_and_kr_seam() -> PolycrystallineBicrystalKRSeamResult:
    """Verify `L1.2.3_POLYCRYSTALLINE_BICRYSTAL_COHOMOLOGY_AND_KR_SEAM_TRANSPARENCY`."""
    from . import _round21_polycrystalline_bicrystal_cohomology_and_kr_seam as r21b

    res = r21b.run_round21_bicrystal_seam_bundle()
    s1 = res["section1"]
    s2 = res["section2"]
    sp = s1["seam_pentagonal_prism_operator_check"]
    hb = s2["hodge_bystander_orthogonality"]
    lk = s2["cross_seam_linking_and_dipole_decay"]
    return PolycrystallineBicrystalKRSeamResult(
        passed_all_assertions=bool(
            res["passed_all_assertions"] and s1["passed_all_assertions"] and s2["passed_all_assertions"]
        ),
        n_bicrystal_configs=int(s1["n_bicrystal_configs"]),
        all_chi_zero=bool(s1["all_chi_zero"]),
        all_nilpotency_exact_zero=bool(s1["all_nilpotency_exact_zero"]),
        all_betti_1331_R_and_F2=bool(s1["all_betti_1331_R_and_F2"]),
        all_irreg_frac_gt_half=bool(s1["all_irreg_frac_gt_half"]),
        min_irreg_frac=float(s1["irregular_cell_frac_range"][0]),
        max_irreg_frac=float(s1["irregular_cell_frac_range"][1]),
        total_irregular_cells_z2_closed=str(s1["total_irregular_cells_z2_closed"]),
        worst_del_vol_rel_err=float(s1["worst_del_vol_rel_err"]),
        worst_vor_vol_rel_err=float(s1["worst_vor_vol_rel_err"]),
        worst_p_cycle_idem_err=float(s1["worst_p_cycle_idem_err"]),
        seam_prism_trace=float(sp["trace"]),
        seam_prism_idem_err=float(sp["idem_err"]),
        seam_prism_bianchi_z2_max=int(sp["z2_3cell_bianchi_max"]),
        worst_hodge_orthogonality_geom=float(hb["worst_hodge_orthogonality_geom"]),
        worst_hodge_orthogonality_idler_pm40=float(hb["worst_hodge_orthogonality_idler_pm40"]),
        worst_cohomology_class_shift_err=float(hb["worst_cohomology_class_shift_err"]),
        min_linking_order_p=float(lk["min_measured_order_p"]),
        max_linking_order_p=float(lk["max_measured_order_p"]),
        max_linking_err_N256=float(lk["max_abs_err_at_N256"]),
        dipole_ols_slope=float(lk["dipole_decay"]["ols_log_log_slope"]),
        linking_scale_invariance_slope=float(lk["topological_linking_scale_invariance"]["log_log_slope_R0"]),
    )


# =============================================================================
# 2. L4.4.6: 3D SUPERCELL INTRA-CELL 12-VORTOID SHAMIR & FLOQUET LIV NO-GO
# =============================================================================


@dataclass(frozen=True)
class SupercellIntracellShamirAndFloquetLIVResult:
    passed_all_assertions: bool
    extra_spatial_dimensions: int
    d2d_mirror_err: float
    bipartite_odd_shear_cancel_err: float
    oh_48_port_isotropy_err: float
    f4_24cell_bank_max_err: float
    n_intracell_modes_ls: int
    ks_independence_err: float
    non_nn_realspace_residual: float
    b4_384_equivariance_err: float
    gv_12vortoid_a12_bank_max_err: float
    gv_12vortoid_a12_j12_inv_err: float
    shamir_transfer_48_bank_rel_err: float
    shamir_transfer_48_min_eig: float
    shamir_transfer_48_max_det_err: float
    m_res_m08_ls12: float
    gw_defect_m10_ls12: float
    schur_polar_err_ls12: float
    alpha_overlap_decay: float
    alpha_mres_decay: float
    quantum_n8_mu0_max_dO_dt: float
    clebsch_clock_max_phi_err: float
    clebsch_clock_3grid_p_rk4: float
    floquet_p_rk4_magnus: float
    floquet_unitarity_err_nt128: float
    floquet_ohd_96_equivariance_err: float
    floquet_acoustic_max_ceff_err: float
    floquet_strang_vs_trotter_bank_err: float
    floquet_2d4star_bank_err: float
    poisson_kummer_max_err: float
    quad_residue_max_err: float
    z3_x_r_ward_max_err: float
    z3_x_r_dc_nk6: float
    z3_x_r_dc_nk8: float
    z3_x_r_dc_nk12: float
    floquet_all_m_vs_z3r_dc_rel_err: float
    umklapp_m_nonzero_fraction_nk6: float
    z4_discrete_tick_abs_ze_minus_zb_L8: float
    z4_discrete_tick_dc_L8: float


@lru_cache(maxsize=1)
def verify_3d_supercell_intracell_shamir_and_floquet_liv() -> SupercellIntracellShamirAndFloquetLIVResult:
    """Verify `L4.4.6_3D_SUPERCELL_INTRACELL_12VORTOID_SHAMIR_AND_FLOQUET_LIV_NOGO`."""
    from . import _round21_3d_supercell_intracell_shamir_and_floquet_liv as r21a

    res = r21a.run_round21_3d_shamir_floquet_bundle()
    s1 = res["section1"]
    l1 = s1["level1_supercell_2d4star"]
    l2 = s1["level2_intracell_12vortoid_shamir"]
    s2 = res["section2"]
    p2a = s2["part2a_watanabe_oshikawa_vs_clebsch_clock"]
    p2b = s2["part2b_3d_bcc_smooth_floquet_protocol"]
    p2c = s2["part2c_ng_iv_58_continuous_vs_stroboscopic_qed_liv"]
    z3r = p2c["z3_x_r_3grid_results"]
    z4d = p2c["fundamental_zone_discrete_tick_z4"]
    ward_max = max(
        float(z3r[k]["ward_spatial_err"]) for k in ("6", "8", "12")
    )
    ward_max = max(
        ward_max,
        max(float(z3r[k]["ward_4d_err"]) for k in ("6", "8", "12")),
    )
    return SupercellIntracellShamirAndFloquetLIVResult(
        passed_all_assertions=bool(res["passed_all_assertions"]),
        extra_spatial_dimensions=int(s1["extra_spatial_dimensions"]),
        d2d_mirror_err=float(l1["d2d_mirror_err"]),
        bipartite_odd_shear_cancel_err=float(l1["bipartite_odd_shear_cancel_err"]),
        oh_48_port_isotropy_err=float(l1["oh_48_port_isotropy_err"]),
        f4_24cell_bank_max_err=float(l1["f4_24cell_bank_max_err"]),
        n_intracell_modes_ls=int(l2["n_intracell_modes_ls"]),
        ks_independence_err=float(l2["ks_independence_err"]),
        non_nn_realspace_residual=float(l2["non_nn_realspace_residual"]),
        b4_384_equivariance_err=float(l2["b4_384_equivariance_err"]),
        gv_12vortoid_a12_bank_max_err=float(l2["gv_12vortoid_a12_bank_max_err"]),
        gv_12vortoid_a12_j12_inv_err=float(l2["gv_12vortoid_a12_j12_inv_err"]),
        shamir_transfer_48_bank_rel_err=float(l2["shamir_transfer_48_bank_rel_err"]),
        shamir_transfer_48_min_eig=float(l2["shamir_transfer_48_min_eig"]),
        shamir_transfer_48_max_det_err=float(l2["shamir_transfer_48_max_det_err"]),
        m_res_m08_ls12=float(l2["m_res_m08_ls12"]),
        gw_defect_m10_ls12=float(l2["gw_defect_m10_ls12"]),
        schur_polar_err_ls12=float(l2["schur_polar_convergence"]["12"]["polar_identity_err"]),
        alpha_overlap_decay=float(l2["alpha_overlap_decay"]),
        alpha_mres_decay=float(l2["alpha_mres_decay"]),
        quantum_n8_mu0_max_dO_dt=float(p2a["quantum_n8_mu0_max_dO_dt"]),
        clebsch_clock_max_phi_err=float(p2a["clebsch_clock_max_phi_err"]),
        clebsch_clock_3grid_p_rk4=float(p2a["clebsch_clock_3grid_p_rk4"]),
        floquet_p_rk4_magnus=float(p2b["p_rk4_magnus"]),
        floquet_unitarity_err_nt128=float(p2b["unitarity_err_magnus_nt128"]),
        floquet_ohd_96_equivariance_err=float(p2b["ohd_96_equivariance_err"]),
        floquet_acoustic_max_ceff_err=float(p2b["acoustic_cone_max_abs_ceff_minus_1"]),
        floquet_strang_vs_trotter_bank_err=float(p2b["strang_piecewise_vs_ohd_trotter_bank_err"]),
        floquet_2d4star_bank_err=float(p2b["stroboscopic_2d4star_bank_err"]),
        poisson_kummer_max_err=float(p2c["numerical_poisson_kummer_max_err"]),
        quad_residue_max_err=float(p2c["quad_residue_max_err"]),
        z3_x_r_ward_max_err=float(ward_max),
        z3_x_r_dc_nk6=float(z3r["6"]["dc_f_minus_dc_gamma_over_a_pi"]),
        z3_x_r_dc_nk8=float(z3r["8"]["dc_f_minus_dc_gamma_over_a_pi"]),
        z3_x_r_dc_nk12=float(z3r["12"]["dc_f_minus_dc_gamma_over_a_pi"]),
        floquet_all_m_vs_z3r_dc_rel_err=float(p2c["floquet_all_m_vs_z3r_dc_rel_err"]),
        umklapp_m_nonzero_fraction_nk6=float(p2c["umklapp_m_nonzero_fraction_nk6"]),
        z4_discrete_tick_abs_ze_minus_zb_L8=float(z4d["8"]["abs_ze_minus_zb"]),
        z4_discrete_tick_dc_L8=float(z4d["8"]["dc_f_minus_dc_gamma_over_a_pi"]),
    )


# =============================================================================
# 3. L6.2.6: SPACETIME BELL DICHOTOMY, BG/MEMORY NO-GOS, & HORIZON GATE 4
# =============================================================================


@dataclass(frozen=True)
class SpacetimeBellDichotomyAndHorizonGate4Result:
    passed_all_assertions: bool
    c1a_i_highs_lp_max_chsh: float
    c1a_i_max_signaling: float
    c1a_ii_sympy_crossratio_zero: bool
    c1a_ii_hall_I_min_bits: float
    c1a_ii_hall_M_L1_min: float
    c1a_ii_balanced_I_bits: float
    c1a_ii_balanced_M_L1: float
    c1a_ii_unbalanced_mean_signaling: float
    c1a_ii_unbalanced_max_signaling: float
    c1b_classification: str
    c1b_ctp_bank_mat_err: float
    c1b_max_signaling_err: float
    c1b_max_isotropic_corr_err: float
    c1b_max_S_chsh_err: float
    level3_m2_extra_spatial_dims: int
    level3_m2_rat2_q_err: float
    level3_m2_gram_rank: int
    level3_m2_hopf_hessian_bank_err: float
    ng60a_16v_lp_max_S: float
    ng60a_fine_N_minus_lp_err: float
    ng60a_garg_mermin_eta_exact: float
    ng60a_garg_mermin_eta_lp81_err: float
    ng60a_S_post_max_eta083: float
    ng60b_min_rk4_order_p: float
    ng60b_max_signaling_all_tau: float
    ng60b_max_abs_S_all_tau: float
    fr_classification: str
    fr_singlet_abs_S: float
    fr_iso_triplet_W_min: float
    fr_iso_triplet_Q_husimi_min: float
    fr_iso_triplet_PT_min_eig: float
    fr_sw_duality_husimi_W_min: float
    fr_sw_duality_husimi_E_min: float
    fr_sw_duality_interior_W_min: float
    fr_sw_duality_interior_E_min: float
    fr_sw_duality_husimi_S_err: float
    fr_sw_duality_interior_S_err: float
    gate4_nu_bulk: float
    gate4_trap_slope_Rsq: float
    gate4_trap_direct_current_err: float
    gate4_box_slope_R: float
    gate4_box_min_p_order: float
    gate4_cosmic_localized_exp: float
    gate4_cosmic_rb87_gamma_s_inv: float
    gate4_cosmic_rb87_margin_decades: float


@lru_cache(maxsize=1)
def verify_spacetime_bell_dichotomy_bg_memory_and_horizon_gate4() -> SpacetimeBellDichotomyAndHorizonGate4Result:
    """Verify `L6.2.6_SPACETIME_BELL_DICHOTOMY_BG_MEMORY_NOGOS_AND_HORIZON_GATE4`."""
    from . import _round21_spacetime_bell_dichotomy_fr_singlet_and_horizon_gate4 as r21c

    res = r21c.run_round21_spacetime_bell_bundle()
    s1 = res["section1"]
    s2 = res["section2"]
    s3 = res["section3"]

    c1ai = s1["ng_iv_59_c1a_i_unselective_markov"]
    c1aii = s1["ng_iv_59_c1a_ii_selective_postselection"]
    c1b = s1["c1b_schwinger_keldysh_ctp_diagnostic"]
    m2 = s1["level3_12d_m2_in_3d_space"]

    n60a = s2["ng_iv_60a_classical_wave_and_garg_mermin"]
    n60b = s2["ng_iv_60b_hydrodynamic_path_memory"]
    fr = s2["fr_singlet_and_sw_duality_diagnostic"]
    fr_a = fr["part_a_fr_projector_sympy"]
    fr_q = {
        r["regime"]: r
        for r in fr["part_c_s2xs2_sw_duality_and_3grid_quadrature"]["quadrature_regimes"]
    }

    trap = s3["localized_trap_3grid_bvp"]
    box = s3["delocalized_box_3grid_bvp"]
    cosmo = s3["cosmic_de_sitter_gate4_bound"]
    box_min_p = min(float(v["p_order_3grid"]) for v in box["by_R_cav"].values())

    return SpacetimeBellDichotomyAndHorizonGate4Result(
        passed_all_assertions=bool(res["passed_all_assertions"]),
        c1a_i_highs_lp_max_chsh=float(c1ai["highs_lp_max_chsh"]),
        c1a_i_max_signaling=max(
            float(c1ai["birkhoff_8state_max_signaling_A"]),
            float(c1ai["birkhoff_8state_max_signaling_B"]),
        ),
        c1a_ii_sympy_crossratio_zero=bool(c1aii["sympy_hall_and_crossratio_residuals_all_zero"]),
        c1a_ii_hall_I_min_bits=float(c1aii["hall_analytic_bounds_at_tsirelson"]["I_min_bits_analytic"]),
        c1a_ii_hall_M_L1_min=float(c1aii["hall_analytic_bounds_at_tsirelson"]["M_L1_min_joint"]),
        c1a_ii_balanced_I_bits=float(c1aii["local_selective_pin_balanced_sym"]["I_lambda_AB_bits"]),
        c1a_ii_balanced_M_L1=float(c1aii["local_selective_pin_balanced_sym"]["hall_M_L1"]),
        c1a_ii_unbalanced_mean_signaling=float(c1aii["generic_unbalanced_selective_pins_50draws"]["mean_signaling_dP"]),
        c1a_ii_unbalanced_max_signaling=float(c1aii["generic_unbalanced_selective_pins_50draws"]["max_signaling_dP"]),
        c1b_classification=str(c1b["classification"]),
        c1b_ctp_bank_mat_err=float(c1b["operator_bank_ctp_max_mat_err"]),
        c1b_max_signaling_err=float(c1b["max_marginal_signaling_err"]),
        c1b_max_isotropic_corr_err=float(c1b["max_isotropic_corr_err"]),
        c1b_max_S_chsh_err=float(c1b["max_S_chsh_err_vs_2sqrt2"]),
        level3_m2_extra_spatial_dims=int(m2["extra_spatial_dimensions"]),
        level3_m2_rat2_q_err=float(m2["rat2_q_canonical_err_gl32"]),
        level3_m2_gram_rank=int(m2["gram_rank"]),
        level3_m2_hopf_hessian_bank_err=float(m2["hopf_hessian_opbank_err"]),
        ng60a_16v_lp_max_S=float(n60a["part_a_100pct_efficiency_ceiling"]["lp_16_vertex_max_abs_S"]),
        ng60a_fine_N_minus_lp_err=float(n60a["part_b_i_background_subtraction_negativity"]["max_16vertex_LP_N_minus_err"]),
        ng60a_garg_mermin_eta_exact=float(n60a["part_b_ii_garg_mermin_81vertex_ceiling"]["eta_crit_exact"]),
        ng60a_garg_mermin_eta_lp81_err=float(
            abs(
                float(n60a["part_b_ii_garg_mermin_81vertex_ceiling"]["eta_max_LP81_Spost"])
                - float(n60a["part_b_ii_garg_mermin_81vertex_ceiling"]["eta_crit_exact"])
            )
        ),
        ng60a_S_post_max_eta083=float(n60a["part_b_ii_garg_mermin_81vertex_ceiling"]["S_post_max_at_eta_0p83"]),
        ng60b_min_rk4_order_p=float(n60b["min_rk4_observed_order_p"]),
        ng60b_max_signaling_all_tau=float(n60b["max_marginal_signaling_all_tau"]),
        ng60b_max_abs_S_all_tau=float(n60b["max_abs_S_CHSH_all_tau"]),
        fr_classification=str(fr["classification"]),
        fr_singlet_abs_S=float(fr_a["chi_FR_minus1_abs_S_CHSH"]),
        fr_iso_triplet_W_min=float(fr_a["chi_FR_plus1_iso_triplet_W_selfdual_min"]),
        fr_iso_triplet_Q_husimi_min=float(fr_a["chi_FR_plus1_iso_triplet_Q_husimi_min"]),
        fr_iso_triplet_PT_min_eig=float(fr_a["chi_FR_plus1_iso_triplet_PT_min_eig"]),
        fr_sw_duality_husimi_W_min=float(fr_q["glauber_husimi_PQ_r_sqrt3"]["W_min_exact"]),
        fr_sw_duality_husimi_E_min=float(fr_q["glauber_husimi_PQ_r_sqrt3"]["E_min_exact"]),
        fr_sw_duality_interior_W_min=float(fr_q["interior_positive_POVM_r3"]["W_min_exact"]),
        fr_sw_duality_interior_E_min=float(fr_q["interior_positive_POVM_r3"]["E_min_exact"]),
        fr_sw_duality_husimi_S_err=float(fr_q["glauber_husimi_PQ_r_sqrt3"]["grids"][-1]["S_CHSH_err"]),
        fr_sw_duality_interior_S_err=float(fr_q["interior_positive_POVM_r3"]["grids"][-1]["S_CHSH_err"]),
        gate4_nu_bulk=float(s3["nu_bulk_exact"]),
        gate4_trap_slope_Rsq=float(trap["fitted_slope_lnImE_vs_Rsq"]),
        gate4_trap_direct_current_err=float(trap["direct_R4_max_interior_current_err"]),
        gate4_box_slope_R=float(box["fitted_loglog_slope_vs_R"]),
        gate4_box_min_p_order=float(box_min_p),
        gate4_cosmic_localized_exp=float(cosmo["localized_1m_exponent_RH2_over_sigma2"]),
        gate4_cosmic_rb87_gamma_s_inv=float(cosmo["gamma_deloc_1m_rb87_s_inv"]),
        gate4_cosmic_rb87_margin_decades=float(cosmo["margin_orders_of_magnitude_rb87"]),
    )
