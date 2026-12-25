"""Fast pre-manuscript parameter concordance, Tier-1 import coverage, & living-doc sync suite."""
from __future__ import annotations

import os
from pathlib import Path
import re

# Enforce deterministic single-thread BLAS/OpenMP before any numerical/pft5 imports
for _blas_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(_blas_var, "1")

from pft5._round106_frustrated_pi_four_form_kubo_cluster_decoherence_and_harvey_turner_cogenesis import (
    _run_pillar4_quarantined_cosmo_cluster_confrontation,
)
from pft5._round109_master_action_ontological_reduction_and_frozen_parameter_spine import (
    _run_pillar4_quarantined_unified_si_anchor_readout,
    verify_pillar3_frozen_zero_param_spine_and_drift_nogo_bu,
)
from pft5._round110_unified_three_scale_master_dielectric_operator_and_six_regime_closure import (
    _run_pillar1_sympy_3scale_bandpass_and_nogo_bu,
)
from pft5.proof_dag_engine import ProofDAG

REPO_ROOT = Path(__file__).resolve().parents[1]

_UPGRADED_KEYSTONES_SEC93 = {
    "L0.0.2_VPFT0_FINITE_UNITARY_GLUING_AXIOM": "formal/VPFTCore.lean::vpft0_five_primitive_independence_and_bloch_selfdual_cone_structural_closure",
    "L0.0.3_VPFT0_UNITARY_COMPLEX_RECONSTRUCTION_FROM_REVERSIBILITY_AND_LOCAL_TOMOGRAPHY": "formal/VPFTCore.lean::vpft0_five_primitive_independence_and_bloch_selfdual_cone_structural_closure",
    "L0.0.4_VPFT0_P3C_SELFDUAL_CONE_AND_SUBSPACE_EQUIVALENCE_DERIVATION_FROM_5_PRIMITIVES": "formal/VPFTCore.lean::vpft0_five_primitive_independence_and_bloch_selfdual_cone_structural_closure",
    "L3.2.10_CHIRAL_QUARK_WZW_DIMENSIONLESS_SKYRME_RATIOS_AND_DERRICK_DTERM_SCALE_INVARIANCE": "formal/VPFTCore.lean::skyrme_derrick_virial_convexity_and_buckingham_pi_rank1_kernel_structural_closure",
    "L4.4.16_KMS_MODULAR_ANISOTROPY_NOGO_AND_4D_REFLECTION_POSITIVE_P1_COBORDISM_UNIFICATION_CLOSURE": "formal/VPFTCore.lean::reflection_positive_arbitrary_n_gram_and_b4_kms_isotropy_structural_closure",
    "L5.2.24_UNIFIED_PATI_SALAM_PQ_PL_BASIS_ALIGNMENT_HYPERCHARGE_BOTTOM_TAU_AND_SEQUENTIAL_SEESAW_RG_CLOSURE": "formal/VPFTCore.lean::pati_salam_4x4_projector_algebra_georgi_jarlskog_and_sin2_weinberg_structural_closure",
    "L5.3.10_COMPACT_SMG_FINITE_VOLUME_MEASURE_ENTIRETY_ALL_ANOMALY_CLOSURE_AND_OVERLAP_TOPOLOGICAL_PHASE_NOGO": "formal/VPFTCore.lean::spin10_16weyl_all_anomaly_cancellation_and_os_strong_coupling_structural_closure",
    "L6.0.3_BUCKINGHAM_PI_ZERO_FREE_DIMENSIONLESS_CONSTANTS_AND_RANK1_SI_UNIT_GAUGE_THEOREM": "formal/VPFTCore.lean::skyrme_derrick_virial_convexity_and_buckingham_pi_rank1_kernel_structural_closure",
    "L8.1.19_COVARIANT_FLRW_WEYL_TORSION_RELATIVE_QUMOND_SPIN_DRESSING_AND_STRONG_COUPLING_CLOSURE": "formal/VPFTCore.lean::torsion_24component_irreducible_decomposition_and_weyl_invariance_structural_closure",
}


def test_canonical_frozen_spine_parameter_concordance() -> None:
    """Verify exact scaling bridges connecting Rounds 100/106/109/110 to frozen L6.0.4 & L8.1.24."""
    p3_109 = verify_pillar3_frozen_zero_param_spine_and_drift_nogo_bu(quick=True)
    p4_109 = _run_pillar4_quarantined_unified_si_anchor_readout(quick=True)
    p4_106 = _run_pillar4_quarantined_cosmo_cluster_confrontation()
    p1_110 = _run_pillar1_sympy_3scale_bandpass_and_nogo_bu()

    assert p3_109["passed"] is True
    assert p4_109["passed"] is True
    assert p4_106["passed"] is True
    assert p1_110["passed"] is True

    ratio_x = p3_109["x_eq_bare"] / p3_109["x_eq_star"]
    assert 0.026 < (ratio_x - 1.0) < 0.028

    f_ew_r100 = 1564.4278902283104
    ratio_f = p4_109["f_ew_star_gev"] / f_ew_r100
    assert abs(ratio_f - ratio_x) / ratio_x < 1.0e-6

    assert abs((ratio_x**2 - 1.0) - p3_109["drift_quad_bare_vs_star"]) < 1.0e-12
    ratio_lam = p4_109["lambda_de_star_mev"] / p4_106["lambda_de_mid_mev"]
    assert abs(ratio_lam - ratio_x**2) / (ratio_x**2) < 5.0e-5
    assert 2.25 < p4_106["lambda_de_mid_mev"] < 2.31
    assert 2.38 < p4_109["lambda_de_star_mev"] < 2.44

    assert p3_109["de_grav_invariance_exact"] is True
    assert abs(p3_109["c_wv_ratio"] - p3_109["y_de_star"] / p3_109["alpha_g_ew_star"]) < 1.0e-12

    assert p1_110["sum_w_zero"] is True
    assert p1_110["sum_w_invL2_zero"] is True
    assert p1_110["ng162a_gal_suppression"] < 1.0e-5


def test_pre_manuscript_dag_tier1_import_and_doc_sync_invariants() -> None:
    """Verify 466-node DAG health, 9/9 Tier-1 IMPORT_VALID_BU & keystone links, and doc sync."""
    dag = ProofDAG.load_workspace_dag(REPO_ROOT)
    assert len(dag.nodes) == 466
    assert dag.audit_all_gates() == []
    assert dag.audit_workspace_coupling(REPO_ROOT, require_full_test_coverage=True) == []

    eval_map = dag.evaluate_all()
    open_states = [
        nid
        for nid, r in eval_map.items()
        if r.effective_status in {"OPEN_READY", "OPEN_BLOCKED"}
    ]
    assert open_states == []

    imp_bu = [
        nid for nid, r in eval_map.items() if r.effective_status == "IMPORT_VALID_BU"
    ]
    assert len(imp_bu) == 9
    for nid in imp_bu:
        lref = str((dag.nodes[nid].get("verification") or {}).get("lean_ref") or "")
        assert lref.startswith("formal/VPFTCore.lean::")
        assert not lref.endswith("_witness_identities")

    for nid, expected_lref in _UPGRADED_KEYSTONES_SEC93.items():
        actual = str((dag.nodes[nid].get("verification") or {}).get("lean_ref") or "")
        assert actual == expected_lref
        assert not actual.endswith("_witness_identities")

    for rel_path in (
        "README.md",
        "docs/VPFT_PUBLICATION_ROADMAP.md",
        "docs/VPFT_UNSOLVED_FRONTIERS_AND_FUTURE_WORK.md",
        "docs/VPFT_REMOTE_COLAB_GDRIVE_HANDOFF.md",
        "docs/VPFT_DIMENSIONLESS_CONSTANTS_DERIVATION_QUEUE.md",
    ):
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert "466" in text
        text_no_hex = re.sub(r"\b[0-9a-f]{12,}\b", "", text)
        assert re.search(r"(?<![_,.\d/-])(?:464|462|460|458|456|454|452|450(?! meV)|448|446|444|442|440|438|436|434|432|430|428|426|424|422|420|418|416(?!`-node|` active|/416)|414|412|410|408|406|404|402|400(?!`-mode)|398|396|394|392|390|388|386|384|382|380|378|376(?!` (?:unique )?`NG-\*)|374|372|370|368(?!/6561)|366|364|362|360|349|198(?!, 1315))(?![.\d])", text_no_hex) is None
        assert "`91`" not in text
        assert "VPFT_UNEXPLORED_FUNDAMENTAL_PHYSICS_ADDENDUM" not in text
    assert not (REPO_ROOT / "docs/VPFT_UNEXPLORED_FUNDAMENTAL_PHYSICS_ADDENDUM.md").exists()

    obs_text = (REPO_ROOT / "docs/VPFT_OBSERVATIONAL_CONFRONTATION_LEDGER.md").read_text(
        encoding="utf-8"
    )
    assert "## 17. Canonical Frozen-Spine Parameter Concordance" in obs_text

    dag_yaml = (REPO_ROOT / "proof_graph/vpft_dag.yaml").read_text(encoding="utf-8")
    f06_dag = dag_yaml.split("- id: F-06", 1)[1].split("- id: F-07", 1)[0]
    assert "L8.1.24" in f06_dag
    assert "zero-L_LSS" in f06_dag
    assert "L_LSS = 10" not in f06_dag

    f07_dag = dag_yaml.split("- id: F-07", 1)[1].split("- id: F-08", 1)[0]
    assert "CLOSED_COLAB_L4_R115" in f07_dag
    assert "L5.2.27_" in f07_dag
    f08_dag = dag_yaml.split("- id: F-08", 1)[1].split("- id: F-09", 1)[0]
    assert "CLOSED_COLAB_T4_R116" in f08_dag
    assert "L8.1.26_" in f08_dag
    f09_dag = dag_yaml.split("- id: F-09", 1)[1].split("- id: F-10", 1)[0]
    assert "CLOSED_COLAB_T4_R117" in f09_dag
    assert "L7.3.17_" in f09_dag
    f10_dag = dag_yaml.split("- id: F-10", 1)[1].split("- id: F-11", 1)[0]
    assert "CLOSED_COLAB_T4_R118" in f10_dag
    assert "L7.3.18_" in f10_dag
    f11_dag = dag_yaml.split("- id: F-11", 1)[1].split("- id: F-12", 1)[0]
    assert "CLOSED_COLAB_T4_R119" in f11_dag
    assert "L8.1.27_" in f11_dag
    f12_dag = dag_yaml.split("- id: F-12", 1)[1].split("- id: F-13", 1)[0]
    assert "CLOSED_COLAB_L4_R120" in f12_dag
    assert "L7.3.19_" in f12_dag

    frontiers_text = (
        REPO_ROOT / "docs/VPFT_UNSOLVED_FRONTIERS_AND_FUTURE_WORK.md"
    ).read_text(encoding="utf-8")
    f06_sec = frontiers_text.split("### `F-06`", 1)[1].split("### `F-07`", 1)[0]
    assert "L8.1.24" in f06_sec
    assert "zero-$L_{\\mathrm{LSS}}$" in f06_sec
    assert "retiring $L_{\\mathrm{LSS}} = 10\\;\\mathrm{Mpc}$" in f06_sec

    f07_sec = frontiers_text.split("### `F-07`", 1)[1].split("### `F-08`", 1)[0]
    assert "CLOSED" in f07_sec
    assert "L5.2.27_" in f07_sec
    f08_sec = frontiers_text.split("### `F-08`", 1)[1].split("### `F-09`", 1)[0]
    assert "CLOSED" in f08_sec
    assert "L8.1.26_" in f08_sec
    f09_sec = frontiers_text.split("### `F-09`", 1)[1].split("### `F-10`", 1)[0]
    assert "CLOSED" in f09_sec
    assert "L7.3.17_" in f09_sec
    f10_sec = frontiers_text.split("### `F-10`", 1)[1].split("### `F-11`", 1)[0]
    assert "CLOSED" in f10_sec
    assert "L7.3.18_" in f10_sec
    f11_sec = frontiers_text.split("### `F-11`", 1)[1].split("### `F-12`", 1)[0]
    assert "CLOSED" in f11_sec
    assert "L8.1.27_" in f11_sec
    f12_sec = frontiers_text.split("### `F-12`", 1)[1].split("### `F-13`", 1)[0]
    assert "CLOSED" in f12_sec
    assert "L7.3.19_" in f12_sec
    assert "`U-01`" in frontiers_text
    assert "`U-15`" in frontiers_text
    assert "L5.2.28_" in frontiers_text
    assert "L5.2.29_" in frontiers_text
    assert "L6.4.13_" in frontiers_text
    assert "L6.2.24_" in frontiers_text
    assert "L6.3.5_" in frontiers_text
    assert "L6.4.14_" in frontiers_text
    assert "L7.3.20_" in frontiers_text
    assert "L7.3.21_" in frontiers_text
    assert "L5.2.30_" in frontiers_text
    assert "L6.4.15_" in frontiers_text
    assert "L8.1.28_" in frontiers_text
    assert "L7.3.22_" in frontiers_text
    assert "L3.2.11_" in frontiers_text
    assert "L8.1.29_" in frontiers_text


def test_treatise_batch0_scaffold_exporter_and_slice_concordance() -> None:
    """Verify Treatise_Master slice (416 active nodes, Ch. 1-14), exporter zero-drift, and modular LaTeX lint."""
    import subprocess
    import sys

    from pft5.manuscript_math_audit import audit_latex_self_containment_and_references

    dag = ProofDAG.load_workspace_dag(REPO_ROOT)
    assert "Treatise_Master" in dag.publication_slices
    tm = dag.publication_slices["Treatise_Master"]
    assert tm["strict_no_exploratory"] is True
    assert tm["standalone_closure"] is False
    assert tm["ancestor_closed"] is True
    assert len(tm["node_ids"]) == 416

    chap_part = tm["chapter_partition"]
    assert list(chap_part.keys()) == [f"Ch. {k}" for k in range(1, 15)]
    flat = [nid for k in range(1, 15) for nid in chap_part[f"Ch. {k}"]]
    assert len(flat) == 416 and len(set(flat)) == 416
    assert set(flat) == set(tm["node_ids"])

    slice_errs = dag.audit_publication_slice("Treatise_Master", project_root=REPO_ROOT)
    assert slice_errs == [], f"Treatise_Master slice audit errors: {slice_errs}"

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/export_treatise_artifacts.py"), "--check"],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, f"Treatise exporter drift:\n{proc.stdout}\n{proc.stderr}"

    audit_res = audit_latex_self_containment_and_references(
        REPO_ROOT / "theory/treatise/treatise_master.tex"
    )
    assert audit_res.missing_refs == ()
    assert audit_res.missing_citations == ()
    assert audit_res.missing_figures == ()
    assert audit_res.unused_bibitems == ()
    assert audit_res.forbidden_external_mentions == ()
    assert audit_res.has_inconsistent_16pi_kappaG is False

    # Verify standalone independence (zero Table O.3 / internal publication doc leaks)
    from pft5.manuscript_math_audit import _load_tex_with_inputs

    expanded_tex = _load_tex_with_inputs(REPO_ROOT / "theory/treatise/treatise_master.tex")
    forbidden_internal_tokens = (
        "publication_slices",
        "Active Layer-2 Publication Slices",
        "Paper1",
        "PaperI_EFT",
        "PaperII_EXP",
        "VPFT_REMOTE_COLAB_GDRIVE_HANDOFF",
        "VPFT_Drive_Data",
        "vpft-hostile-referee",
        "Batch 0",
        "Batch~0",
        "Treatise_Master",
        "scaffold stub",
        "treatise_preamble",
        "generated_canonical_values",
    )
    leaked = [tok for tok in forbidden_internal_tokens if tok in expanded_tex]
    assert leaked == [], f"Standalone Treatise leaked internal doc tokens: {leaked}"

    expected_treatise_figs = (
        "ch00_fig01_plenum_conceptual_overview.pdf",
        "ch00_fig02_deductive_architecture_61_decades.pdf",
        "ch00_fig03_plenum_periodic_particle_atlas.pdf",
        "ch01_fig01_fluid_vs_solid_windup.pdf",
        "ch01_fig02_kr_hopf_vorticity.pdf",
        "ch01_fig03_fourform_gibbs_duhem_spinodal.pdf",
        "ch01_fig04_exterior_grade_stratification.pdf",
        "ch01_fig05_ontological_19_to_5_reduction.pdf",
        "ch01_fig06_buckingham_frozen_spine.pdf",
        "ch02_fig01_vpft0_five_slot_architecture.pdf",
        "ch02_fig02_bloch_cone_selfduality_vs_foils.pdf",
        "ch02_fig03_bell_chsh_classical_impossibility.pdf",
        "ch02_fig04_kelvin_kahler_dipole_and_bwb_duality.pdf",
        "ch02_fig05_three_leg_kahler_triad_collapse.pdf",
        "ch02_fig06_gksl_44band_optical_suppression.pdf",
        "ch02_fig07_modular_gns_vs_monolithic_606_interferometry.pdf",
        "ch03_fig01_bevel_slip_vs_disphenoid_geometry.pdf",
        "ch03_fig02_alexander_mctague_triads_and_su3_commutant.pdf",
        "ch03_fig03_compressible_mach_and_hoppe_osmotic_equilibrium.pdf",
        "ch03_fig04_ab_initio_ns_madelung_bcc_dns.pdf",
        "ch03_fig05_sodalite_spin_ice_and_monopole_attraction.pdf",
        "ch03_fig06_laguerre_seam_shape_obstruction_and_bicrystal_cohomology.pdf",
        "ch03_fig07_idler_gap_adiabatic_transparency_and_micius.pdf",
        "ch03_fig08_3d_kelvin_disphenoid_and_bevel_pair.pdf",
        "ch03_fig09_3d_periodic_vortoid_plenum_perspectives.pdf",
        "ch04_fig01_horn_hill_branch_and_rt0_spectrum.pdf",
        "ch04_fig02_nonlinear_ns_saturation_and_beltrami_gap.pdf",
        "ch04_fig03_pore_percolation_t1_swap_and_optical_freezeout.pdf",
        "ch04_fig04_bjerknes_range_hierarchy_and_peierls_jlock.pdf",
        "ch04_fig05_seeley_dewitt_goldstone_pitch_and_beltrami_impedance.pdf",
        "ch04_fig06_cavendish_exponential_sensitivity_and_f04_boundary.pdf",
        "ch04_fig07_3d_vortoid_morphology_ring_horn_hill.pdf",
        "ch05_fig01_3d_s3_hopfion_vortex_fibers_and_skyrmion_shell.pdf",
        "ch05_fig02_o3_procrustes_cpt_and_multi_q_vorticity.pdf",
        "ch05_fig03_bps_skyrme_derrick_virial_and_universal_dterm.pdf",
        "ch05_fig04_osterwalder_seiler_mass_gap_and_su3_overrelaxation.pdf",
        "ch05_fig05_skyrme_hls_nuclear_clusters_a7_and_c12_hoyle.pdf",
        "ch05_fig06_u03a_quenched_su3_cornell_and_native_confinement.pdf",
        "ch05_fig07_u03a_breit_fermi_quarkonia_and_2loop_dglap.pdf",
        "ch06_fig01_3d_collar_clock_strain_and_kerr_frame_dragging.pdf",
        "ch06_fig02_kato_freeslip_collar_and_gp_reconnection.pdf",
        "ch06_fig03_gravity_nogo_wall_scalar_cosserat_stueckelberg.pdf",
        "ch06_fig04_disphenoid_poisson_and_3d_to_4d_tegr_uniqueness.pdf",
        "ch06_fig05_native_tegr_ghy_free_and_kerr_coframe.pdf",
        "ch06_fig06_gw_class_n2_peters_mathews_and_ppn_confrontation.pdf",
        "ch07_fig01_3d_24cell_2d4star_and_48simplex_prism.pdf",
        "ch07_fig02_fv_coframe_nogo_and_simplicial_ecr_convergence.pdf",
        "ch07_fig03_f12_diffeo_t4_simplicial_qg_mc_and_ds_flow.pdf",
        "ch07_fig04_symanzik_allgrade_isotropy_and_witten_optical_gap.pdf",
        "ch07_fig05_b4_aether_nullity_ward_cps_and_regulator_pareto.pdf",
        "ch07_fig06_2d4star_fourth_moment_and_sakharov_induced_tegr.pdf",
        "ch08_fig01_3d_kerr_zamo_pinchoff_and_stretched_horizon_cavity.pdf",
        "ch08_fig02_3d_bssn_z4c_b2_soliton_merger_and_waveforms.pdf",
        "ch08_fig03_redheffer_echo_cavity_and_lvk_3g_confrontation.pdf",
        "ch08_fig04_u06_hawking_unruh_kms_and_page_greybody.pdf",
        "ch08_fig05_3d_half_skyrmion_pasta_and_su3_deconfinement.pdf",
        "ch08_fig06_neutron_star_mr_lambda_and_qhc_cfl_confrontation.pdf",
        "ch09_fig01_tvor_tdel_dec_duality_and_gp_nogo.pdf",
        "ch09_fig02_kahler_dirac_52to8_and_landau_g2.pdf",
        "ch09_fig03_u09_cv_optics_hom_and_moving_collar_dce.pdf",
        "ch09_fig04_u04_core_regular_dirac_exotic_atoms_and_diving.pdf",
        "ch09_fig05_u12_strong_field_qed_schwinger_and_magnetar.pdf",
        "ch09_fig06_f12_2loop_tm_qed_ward_and_tmr_hvp.pdf",
        "ch09_fig07_cutoff_fence_finite_dk_qed_entirety_and_dyson.pdf",
        "ch10_fig01_3d_bipartite_gv_ohd_shamir_domain_wall.pdf",
        "ch10_fig02_witten_su2_instanton_flow_and_spin32_decoupling.pdf",
        "ch10_fig03_unquenched_smg_pfaffian_gpr_and_f12_scaling.pdf",
        "ch10_fig04_smg_finite_dk_boundary_and_overlap_obstruction.pdf",
        "ch10_fig05_open_chain_strong_cp_hall_rasin_and_cogenesis.pdf",
        "ch10_fig06_3d_u14_discrete_cpt_shamir_and_antimatter_wep.pdf",
        "ch11_fig01_riccati_rg_f07_su4_wilson_flow_and_mesons.pdf",
        "ch11_fig02_u01_u10_mchm5_fcnc_edm_ewpo_and_lowq2.pdf",
        "ch11_fig03_u05_daisy_ew_crossover_o3_bounce_and_lisa_gw.pdf",
        "ch11_fig04_pq_pl_flavor_ckm_up_quark_and_tm1_neutrinos.pdf",
        "ch11_fig05_u13_solar_msw_prem_day_night_dune_and_nsi.pdf",
        "ch11_fig06_3d_a7_f09_nonlocal_rgm_3nf_s34_and_bbn.pdf",
        "ch11_fig07_3d_u11_dd_rhb_magic_shells_drip_line_and_qrpa.pdf",
        "ch12_fig01_3d_curved_nec_bounce_and_ns_madelung_washout.pdf",
        "ch12_fig02_u07_weyl_waterfall_fnl_and_cmb_confrontation.pdf",
        "ch12_fig03_f08_3d_preheating_kination_and_kz_homogenization.pdf",
        "ch12_fig04_3d_isorotating_qhopfion_and_harvey_turner_cogenesis.pdf",
        "ch12_fig05_four_form_theta_pi_frustration_and_kubo_decoherence.pdf",
        "ch12_fig06_kr_kination_ns_shift_and_polycrystal_birefringence.pdf",
        "ch13_fig01_master_dielectric_bandpass_and_six_regime_ladder.pdf",
        "ch13_fig02_3d_f06_triaxial_qumond_nbody_and_boss_fsigma8.pdf",
        "ch13_fig03_3d_f06_hills_evaporation_kids1000_efe_and_df44.pdf",
        "ch13_fig04_f11_gaia_dr3_wide_binary_mcmc_and_dr4_forecast.pdf",
        "ch13_fig05_bao_wigner_seitz_s8_isw_and_curved_ellipticity.pdf",
        "ch13_fig06_u15_fundamental_constant_constancy_and_microscope_wep.pdf",
        "ch14_fig01_complete_dag_epistemic_architecture_and_lean_spine.pdf",
        "ch14_fig02_3d_sixty_one_decade_plenum_synthesis_atlas.pdf",
        "ch14_fig03_five_deferred_open_math_boundaries_m01_to_m05.pdf",
        "ch14_fig04_experimental_kill_switches_particle_and_neutrino_e01_to_e04.pdf",
        "ch14_fig05_experimental_kill_switches_astro_cosmo_and_gw_e05_to_e10.pdf",
    )
    for fname in expected_treatise_figs:
        fpath = REPO_ROOT / "figures/treatise" / fname
        assert fpath.is_file() and fpath.stat().st_size > 1000, f"Missing/empty figure: {fpath}"

