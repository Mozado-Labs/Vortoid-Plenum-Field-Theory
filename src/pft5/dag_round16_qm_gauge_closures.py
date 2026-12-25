r"""VPFT Round 16 Quantum Mechanics Bridge & Non-Abelian / Electroweak Gauge Closures
(`dag_round16_qm_gauge_closures.py`)
=====================================================================================
Promoted standalone verifiers for all five Round 16 DAG nodes vetted by
`@vpft-hostile-referee` (incorporating 100% of scoping, claim_class, and geometry fixes):

  1. `L6.3.3_OHD_BCC_SINGLE_TASTE_UNITARY_AUTOMATON_AND_3D_Z2_FLUX_LOOP_CAR`
     (`CERTIFIED_BU`, `NATIVE_DERIVATION` + `NG-IV.40`):
     Single-taste (`N_taste^em = 1`) symmetric Strang-Trotter Bloch Dirac evolution
     `U_ST(k; dt)` (exact 96-element `O_h^D` equivariance, sharp `dt_max = pi/(2 r_w)`,
     `p_local ~ 3.00`, `p_global ~ 2.00`, isotropic `c_CA -> 1`, Lieb-Robinson tails)
     paired with real-space 8-bond dimer `U_QCA(dt)` (strict compact 1-hop support per
     substep, `p_local ~ 3.00`); `NG-IV.40` (`== L^2+1` lex, `>= L^2+1` snake, universal
     `Omega(L^2)` by Harper's 3D discrete vertex-isoperimetric bandwidth theorem) vs.
     strictly local weight-3 `Z_2` link-qubit CAR on the triangulated `S^2` boundary of
     a single disphenoid 3-cell `K_4` (`64 -> 8` vortex-free states).
  2. `L6.2.3_BUSCH_POVM_BORN_UNIQUENESS_KL_RELAXATION_RAT2_ENTANGLEMENT_AND_3D_PDE_NOGO`
     (`CERTIFIED_BU`, `NON_CONTAMINATION_CHECK` + `NG-IV.41`):
     Busch (2003) POVM Born-rule uniqueness on `C^2` & `C^4` (given `E(H)` as input) vs.
     2D sharp-projector Kochen-Specker counterexample; 3-grid (`N in {64, 128, 256}`)
     self-adjoint Crank-Nicolson Nelson/Valentini KL H-theorem (`p ~ 2.00`); and
     `NG-IV.41` (classical 3D-field disjoint-support direct sum `H_A (+) H_B` obeys
     `|S_CHSH| <= 2.0`) vs. Houghton-Manton-Sutcliffe `Q=2` `Rat_2` moduli (`6Q=12`)
     and inherited Finkelstein-Rubinstein (`L3.2.4`, `chi_FR = -1`) spin singlet (`C = 1`,
     `|<B>| = 2*sqrt(2)`).
  3. `L5.3.5_DUAL_KELVIN_SU3_STRONG_COUPLING_AREA_LAW_CASIMIR_AND_Y_JUNCTION`
     (`CERTIFIED_BU`, `NATIVE_DERIVATION` + `NG-IV.42`):
     Exact 2D Weyl maximal-torus `SU(3)` Haar integration (`32^2 -> 48^2`), Peter-Weyl
     orthogonality across `{1, 3, 3bar, 6, 8}`, symbolic `O(beta^6)` Weingarten series,
     spatial `T_Kel` (`(12,24,14,2)`, 0 square-square shared edges) single-square &
     multi-hexagon area law vs. `(3+1)D` `T_Kel x Z_T` rectangular strips, `NG-IV.42`
     (`lim_{beta->0+} sigma_sq/sigma_hex = 3*sqrt(3)/2`), regime-separated 1-plaquette
     `ln(u_8)/ln(u_3)` (`2.0` at strong coupling vs. `C_2(8)/C_2(3) = 9/4` at weak
     1-plaquette coupling), and continuum (`sqrt(3)/2`) + discrete `3x3x3` `T_Kel`
     (`9/12 = 0.75`) Steiner baryon Y-junction.
  4. `L5.3.6_WITTEN_SU2_GLOBAL_ANOMALY_QUARK_LEPTON_LOCK_AND_CUSTODIAL_RHO_IDENTITY`
     (`CERTIFIED_BU`, `NON_CONTAMINATION_CHECK`):
     Algebraic `16x16` Bloch effective spectral-flow model `H_16(k; tau)` on single-taste
     `ohd_bcc_wilson_8 (x) C^2_{SU(2)_L}` paired with Witten's (1982) imported
     `pi_4(SU(2)) = Z_2` theorem (`Pf(K(1))/Pf(K(0)) = -1`, topologically stable,
     single-taste `Psi_OhD_BCC` preserves odd-doublet parity unlike 2-taste `Psi_D` and
     locks `N_c = 3` (`L1.2.2`) to quark-lepton coexistence `N_d = 3+1 = 4`), plus
     inherited SM tree-level custodial `rho_tree === 1`, triplet contrast, & Veltman
     `Delta_rho`.
  5. `L0.4.6_MULTIFLUX_DIOPHANTINE_4FORM_BOUND_AND_LOW_RANK_LANDSCAPE_NOGO`
     (`CERTIFIED_BU`, `NATIVE_DERIVATION` + `NG-IV.43`, narrows `L0.4.9_OPEN`):
     Symbolic Bousso & Polchinski (2000) `J`-species shell volume (`dN/dE_0 = 0` at
     critical `J=2`), exact `O(R^{J-1})` shell enumeration across `J in {1..4}`,
     `E_0 in {25, 100, 400}` (`width_by_j[1] = 40.0`, `e_min = 5.0 > 0`), Oppenheim
     quadratic vs. integer-square contrast, and direct `vpft_dag.yaml` audit (`12` fields,
     `J_VPFT = 2`, missing `10^{-120} M_Pl^4` by `> 115` decades for `q >= 0.01`).

Not eagerly imported in `pft5/__init__.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Tuple


# =============================================================================
# 1. L6.3.3: O_h^D BCC SINGLE-TASTE UNITARY AUTOMATON & 3D Z_2 FLUX-LOOP CAR
# =============================================================================


@dataclass(frozen=True)
class OhdBccUnitaryAutomatonAndZ2CarResult:
    passed_all_assertions: bool
    u_st_unitarity_op_err: float
    ohd_equivariance_err: float
    realspace_bloch_err: float
    dimer_outside_1hop_leak: float
    e_max_bcc: float
    dt_max_exact: float
    p_st_local: float
    p_st_global: float
    p_qca_local: float
    max_dirac_speed_err: float
    jw_lex_z_weights: Tuple[int, int, int, int]
    jw_snake_z_weights: Tuple[int, int, int, int]
    k4_link_pauli_weight: int
    k4_vortex_free_dim: int
    k4_algebra_max_err: float
    k4_majorana_spec_err: float
    k4_tb_spec_err: float


@lru_cache(maxsize=1)
def verify_ohd_bcc_unitary_automaton_and_z2_flux_loop_car() -> OhdBccUnitaryAutomatonAndZ2CarResult:
    """Verify `L6.3.3_OHD_BCC_SINGLE_TASTE_UNITARY_AUTOMATON_AND_3D_Z2_FLUX_LOOP_CAR` & `NG-IV.40`."""
    from . import _round16_qm_bridge as qm

    ra1 = qm.run_part_a1()
    ra2 = qm.run_part_a2()
    return OhdBccUnitaryAutomatonAndZ2CarResult(
        passed_all_assertions=True,
        u_st_unitarity_op_err=float(ra1["u_st_unitarity_op_err"]),
        ohd_equivariance_err=float(ra1["ohd_equivariance_err"]),
        realspace_bloch_err=float(ra1["max_bloch_err"]),
        dimer_outside_1hop_leak=float(ra1["max_outside_1hop_full"]),
        e_max_bcc=float(ra1["e_max_bcc"]),
        dt_max_exact=float(ra1["dt_max_exact"]),
        p_st_local=float(ra1["p_st_local"]),
        p_st_global=float(ra1["p_st_global"]),
        p_qca_local=float(ra1["p_qca_local"]),
        max_dirac_speed_err=float(ra1["max_dirac_speed_err"]),
        jw_lex_z_weights=tuple(ra2["lex_z_weights"]),
        jw_snake_z_weights=tuple(ra2["snake_z_weights"]),
        k4_link_pauli_weight=int(ra2["k4_link_pauli_weight"]),
        k4_vortex_free_dim=int(ra2["k4_vortex_free_dim"]),
        k4_algebra_max_err=float(ra2["k4_algebra_max_err"]),
        k4_majorana_spec_err=float(ra2["k4_majorana_spec_err"]),
        k4_tb_spec_err=float(ra2["k4_tb_spec_err"]),
    )


# =============================================================================
# 2. L6.2.3: BUSCH POVM, KL RELAXATION, RAT_2 ENTANGLEMENT, & 3D PDE NO-GO
# =============================================================================


@dataclass(frozen=True)
class BuschPovmKlRelaxationRat2Result:
    passed_all_assertions: bool
    busch_sympy_res_c2: int
    busch_sympy_res_c4: int
    povm_max_err_c2: float
    povm_max_err_c4: float
    ks_minimax_born_dev: float
    kl_sympy_res: int
    kl_p_l2: float
    kl_p_kl: float
    kl_max_increase: float
    kl_rate_rel_err: float
    direct_sum_dim: int
    tensor_dim: int
    max_classical_chsh: float
    rat2_dof: int
    rat2_max_q_err: float
    exchange_closure_res: int
    fr_singlet_concurrence: float
    fr_singlet_chsh: float
    tsirelson_err: float


@lru_cache(maxsize=1)
def verify_busch_povm_kl_relaxation_rat2_and_3d_pde_nogo() -> BuschPovmKlRelaxationRat2Result:
    """Verify `L6.2.3_BUSCH_POVM_BORN_UNIQUENESS_KL_RELAXATION_RAT2_ENTANGLEMENT_AND_3D_PDE_NOGO` & `NG-IV.41`."""
    from . import _round16_qm_bridge as qm

    rb1 = qm.run_part_b1()
    rb2 = qm.run_part_b2()
    rb3 = qm.run_part_b3()
    return BuschPovmKlRelaxationRat2Result(
        passed_all_assertions=True,
        busch_sympy_res_c2=int(rb1["busch_sympy_res_c2"]),
        busch_sympy_res_c4=int(rb1["busch_sympy_res_c4"]),
        povm_max_err_c2=float(rb1["povm_max_err_c2"]),
        povm_max_err_c4=float(rb1["povm_max_err_c4"]),
        ks_minimax_born_dev=float(rb1["ks_minimax_born_dev"]),
        kl_sympy_res=int(rb2["sym_kl_res"]),
        kl_p_l2=float(rb2["p_l2"]),
        kl_p_kl=float(rb2["p_kl"]),
        kl_max_increase=float(rb2["max_kl_increase"]),
        kl_rate_rel_err=float(rb2["rate_rel_err"]),
        direct_sum_dim=int(rb3["direct_sum_dim"]),
        tensor_dim=int(rb3["tensor_dim"]),
        max_classical_chsh=float(rb3["max_classical_chsh"]),
        rat2_dof=int(rb3["rat2_dof"]),
        rat2_max_q_err=float(rb3["rat2_max_q_err"]),
        exchange_closure_res=int(rb3["exchange_closure_res"]),
        fr_singlet_concurrence=float(rb3["fr_singlet_concurrence"]),
        fr_singlet_chsh=float(rb3["fr_singlet_chsh"]),
        tsirelson_err=float(rb3["tsirelson_err"]),
    )


# =============================================================================
# 3. L5.3.5: DUAL-KELVIN SU(3)_c AREA LAW, CASIMIR 9/4, & BARYON Y-JUNCTION
# =============================================================================


@dataclass(frozen=True)
class DualKelvinSu3ConfinementResult:
    passed_all_assertions: bool
    haar_norm_err_48: float
    peter_weyl_err_48: float
    sym_pw_res: int
    weyl_grid_drift_trap: float
    su2_vs_su3_sym_res: int
    tkel_cell_counts: Tuple[int, int, int, int]
    sq_sq_shared_edges: int
    ng42_sym_res: int
    ng42_exact_lim: float
    ng42_ratio_1e4: float
    weak_gluon_aniso_z4: float
    max_area_law_err: float
    casimir_ratio: float
    diquark_c2_err: float
    strong_adj_fund_ratio_1e4: float
    weak_1plaq_adj_fund_ratio_40: float
    baryon_gauge_err: float
    ly_over_lv_continuum: float
    ly_hops_tkel: int
    lv_hops_tkel: int
    ly_over_lv_discrete: float


@lru_cache(maxsize=1)
def verify_dual_kelvin_su3_area_law_casimir_and_y_junction() -> DualKelvinSu3ConfinementResult:
    """Verify `L5.3.5_DUAL_KELVIN_SU3_STRONG_COUPLING_AREA_LAW_CASIMIR_AND_Y_JUNCTION` & `NG-IV.42`."""
    from . import _round16_su3_kelvin as su3k

    s1 = su3k.run_section_1()
    s2 = su3k.run_section_2()
    s3 = su3k.run_section_3()
    return DualKelvinSu3ConfinementResult(
        passed_all_assertions=True,
        haar_norm_err_48=float(s1["norm_err_48"]),
        peter_weyl_err_48=float(s1["pw_err_48"]),
        sym_pw_res=int(s1["sym_pw_res"]),
        weyl_grid_drift_trap=float(s1["max_drift_trap"]),
        su2_vs_su3_sym_res=int(s1["su2_sym_res"]) + int(s1["su3_weingarten_res"]),
        tkel_cell_counts=tuple(s2["tkel_cell_counts"]),
        sq_sq_shared_edges=int(s2["sq_sq_shared_edges"]),
        ng42_sym_res=int(s2["ng42_sym_res"]),
        ng42_exact_lim=float(s2["a_hex_over_a_sq"]),
        ng42_ratio_1e4=float(s2["ng42_ratio_1e4"]),
        weak_gluon_aniso_z4=float(s2["weak_gluon_aniso_z4"]),
        max_area_law_err=float(s2["max_area_law_err"]),
        casimir_ratio=float(s3["casimir_ratio"]),
        diquark_c2_err=float(s3["diquark_c2_err"]),
        strong_adj_fund_ratio_1e4=float(s3["ratio_b1e4"]),
        weak_1plaq_adj_fund_ratio_40=float(s3["ratio_b40"]),
        baryon_gauge_err=float(s3["wb_gauge_err"]),
        ly_over_lv_continuum=float(s3["ly_over_lv_cont"]),
        ly_hops_tkel=int(s3["ly_hops"]),
        lv_hops_tkel=int(s3["lv_hops"]),
        ly_over_lv_discrete=float(s3["disc_ratio"]),
    )


# =============================================================================
# 4. L5.3.6: WITTEN SU(2)_L GLOBAL ANOMALY LOCK & CUSTODIAL RHO_TREE === 1
# =============================================================================


@dataclass(frozen=True)
class WittenSu2GlobalAnomalyAndCustodialResult:
    passed_all_assertions: bool
    n_zero_gamma: int
    doubler_gap_ab: float
    ug_gauge_err: float
    det_ug: float
    pf_ratio_unpert: float
    pf_ratio_pert: float
    n_crossings_unpert: int
    n_crossings_pert: int
    min_nongamma_gap: float
    dw_chiral_resid: float
    pert_anomaly_res: int
    rho_tree_err: int
    custodial_bank_err: float
    rho_triplet_err: int
    drho_1loop_phys: float


@lru_cache(maxsize=1)
def verify_witten_su2_global_anomaly_and_custodial_rho() -> WittenSu2GlobalAnomalyAndCustodialResult:
    """Verify `L5.3.6_WITTEN_SU2_GLOBAL_ANOMALY_QUARK_LEPTON_LOCK_AND_CUSTODIAL_RHO_IDENTITY`."""
    from . import _round16_ew_multiflux as ew

    ra1 = ew.run_part_a1_witten_su2_spectral_flow()
    ra2 = ew.run_part_a2_custodial_rho()
    return WittenSu2GlobalAnomalyAndCustodialResult(
        passed_all_assertions=True,
        n_zero_gamma=int(ra1["n_zero_gamma"]),
        doubler_gap_ab=float(ra1["gap_ab"]),
        ug_gauge_err=float(ra1["ug_gauge_err"]),
        det_ug=float(ra1["det_ug"]),
        pf_ratio_unpert=float(ra1["pf_ratio_unpert"]),
        pf_ratio_pert=float(ra1["pf_ratio_pert"]),
        n_crossings_unpert=int(ra1["n_crossings_unpert"]),
        n_crossings_pert=int(ra1["n_crossings_pert"]),
        min_nongamma_gap=float(ra1["min_nongamma_gap"]),
        dw_chiral_resid=float(ra1["dw_chiral_resid"]),
        pert_anomaly_res=int(ra1["pert_anomaly_res"]),
        rho_tree_err=int(ra2["rho_tree_err"]),
        custodial_bank_err=float(ra2["max_bank_err"]),
        rho_triplet_err=int(ra2["rho_triplet_err"]),
        drho_1loop_phys=float(ra2["drho_phys"]),
    )


# =============================================================================
# 5. L0.4.6: MULTI-FLUX DIOPHANTINE 4-FORM BOUND & LOW-RANK LANDSCAPE NO-GO
# =============================================================================


@dataclass(frozen=True)
class MultifluxDiophantine4FormBoundResult:
    passed_all_assertions: bool
    bp_sympy_res: int
    dn_de0_j2_res: int
    slope_j1: float
    slope_j2: float
    slope_j3: float
    slope_j4: float
    j4_e400_bp_ratio_err: float
    oppenheim_int_sq_floor: float
    n_registered_fields: int
    j_vpft: int
    j_min_q1: object
    j_min_q01: int
    j_min_q001: int
    deficit_decades_j2_q001: float


@lru_cache(maxsize=1)
def verify_multiflux_diophantine_4form_bound_and_low_rank_nogo() -> MultifluxDiophantine4FormBoundResult:
    """Verify `L0.4.6_MULTIFLUX_DIOPHANTINE_4FORM_BOUND_AND_LOW_RANK_LANDSCAPE_NOGO` & `NG-IV.43`."""
    from . import _round16_ew_multiflux as ew

    rb1 = ew.run_part_b1_symbolic_bp_volume()
    rb2 = ew.run_part_b2_lattice_enumeration()
    rb3 = ew.run_part_b3_field_registry_and_nogo()
    slopes = rb2["slopes"]
    return MultifluxDiophantine4FormBoundResult(
        passed_all_assertions=True,
        bp_sympy_res=int(rb1["dV_dE_res"]) + int(rb1["dL_BP_res"]) + int(rb1["dL_BP_J2_res"]),
        dn_de0_j2_res=int(rb1["dN_dE0_J2"]),
        slope_j1=float(slopes[1][0]),
        slope_j2=float(slopes[2][0]),
        slope_j3=float(slopes[3][0]),
        slope_j4=float(slopes[4][0]),
        j4_e400_bp_ratio_err=float(rb2["j4_e400_bp_ratio_err"]),
        oppenheim_int_sq_floor=float(rb2["oppenheim_int_sq_floor"]),
        n_registered_fields=int(rb3["n_registered_fields"]),
        j_vpft=int(rb3["j_vpft"]),
        j_min_q1=rb3["j_min_q1"],
        j_min_q01=int(rb3["j_min_q01"]),
        j_min_q001=int(rb3["j_min_q001"]),
        deficit_decades_j2_q001=float(rb3["deficit_j2_q001"]),
    )
