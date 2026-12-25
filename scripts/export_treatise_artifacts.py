#!/usr/bin/env python3
"""
Deterministic Exporter for the VPFT Illustrated Two-Track Treatise
=============================================================================
Reads directly from:
  - Proof DAG (`proof_graph/vpft_dag.yaml`, `levels/00..07`)
  - Layer-2 slices (`proof_graph/publications/publication_slices.yaml`)
  - Canonical parameter verifiers (`src/pft5/_round109`, `_round110`, `_round131`, `_round134`)
  - Verified Colab GPU JSON manifests (`scripts/colab/manifests/*.json`)
  - Core Lean 4 formal source (`formal/VPFTCore.lean`)
  - No-Go ledger (`docs/vpft_nogo_ledger.md`)

Generates / verifies deterministically (`--all` to write, `--check` to assert zero drift):
  1. `proof_graph/publications/publication_slices.yaml` — `Treatise_Master` slice
     (preserving all pre-existing slice entries byte-for-byte!)
  2. `theory/treatise/generated_canonical_values.tex` — zero manual numeric literals
  3. `theory/treatise/appendices/appO.tex` — standalone active-node DAG concordance
     and 1-page Bucket-3 No-Go & software/GPU pointer (no Table O.3 / internal doc refs).
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import importlib.util
import io
import json
import os

# Enforce deterministic single-thread BLAS/OpenMP before any numerical imports
for _blas_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(_blas_var, "1")
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple


GITHUB_BLOB_BASE = "https://github.com/Mozado-Labs/Vortoid-Plenum-Field-Theory/blob/main"
SLICE_NAME = "Treatise_Master"
TEX_MASTER_REL = "treatise/treatise_master.tex"
MARKER_BEGIN = "  Treatise_Master:"

# Paired 1:1 Chapter <-> Appendix metadata matching docs/VPFT_ILLUSTRATED_TREATISE_PROPOSAL.md §4
CHAPTER_META: Dict[str, Tuple[str, str]] = {
    "Ch. 1": ("A", "A Single-Substance Fluid Plenum Across 61 Orders of Magnitude"),
    "Ch. 2": ("B", "Operational Quantum Foundations \\& the Prequantized Kelvin K\\\"ahler Dipole"),
    "Ch. 3": ("C", "BCC-Kelvin Spinodal Crystallization \\& the 4-Facet Voronoi Disphenoid"),
    "Ch. 4": ("D", "Constant-Volume Cell Waves, Port Impedance, \\& Coupled Pitch Equilibrium"),
    "Ch. 5": ("E", "Topological \\texorpdfstring{$S^3$}{S3} Vortex Solitons, BPS-Skyrme, \\& Quenched Cornell/DGLAP"),
    "Ch. 6": ("F", "Microscopic Clocks, Emergent Boosts, \\& \\texorpdfstring{$(3+1)$}{3+1}D Coframe Gravity (TEGR = GR)"),
    "Ch. 7": ("G", "4D Simplicial Gravity, Sakharov Induced \\texorpdfstring{$G$}{G}, \\& \\texorpdfstring{$2D_4^*$}{2D4*} UV Lorentz Isotropy"),
    "Ch. 8": ("H", "Nonsingular Black-Hole Cores, GW Echoes, Hawking/Unruh, \\& Neutron Stars"),
    "Ch. 9": ("I", "Zero-Flat-Band DEC Electrodynamics, K\\\"ahler--Dirac, \\& Strong-Field QED"),
    "Ch. 10": ("J", "Chiral Standard-Model Fermions, Symmetric Mass Generation, CPT, \\& Strong-CP"),
    "Ch. 11": ("K", "Composite Higgs (MCHM5), 12-Fermion Flavor, Seesaw/MSW Neutrinos, \\& Nuclei"),
    "Ch. 12": ("L", "Curved FLRW, Bounce/Preheating, DM/Baryon Co-Genesis, \\& \\texorpdfstring{$\\theta_{4\\mathrm{F}}=\\pi$}{theta4F = pi} Dark Energy"),
    "Ch. 13": ("M", "Covariant Plenum Dielectric Screening From 10 AU to the Cosmic Web"),
    "Ch. 14": ("N", "Cross-Scale Synthesis, Open Precision/Math Frontiers, \\& 2026--2035 Falsification"),
}


def _load_dag_module(project_root: Path):
    """Import proof_dag_engine directly without triggering pft5/__init__.py eager imports."""
    engine_path = project_root / "src" / "pft5" / "proof_dag_engine.py"
    spec = importlib.util.spec_from_file_location("vpft_proof_dag_engine", engine_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {engine_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sanitize_label(nid: str) -> str:
    """Convert a DAG node ID into a safe LaTeX label suffix."""
    return re.sub(r"[^A-Za-z0-9]+", "-", nid).strip("-").lower()


def _tex_escape(text: str) -> str:
    """Escape LaTeX special characters for generated tables."""
    rep = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    out = "".join(rep.get(ch, ch) for ch in text)
    # Normalize unicode punctuation common in titles so pdflatex compiles cleanly
    out = (
        out.replace("—", "---")
        .replace("–", "--")
        .replace("×", r"$\times$")
        .replace("≤", r"$\leq$")
        .replace("≥", r"$\geq$")
        .replace("→", r"$\to$")
        .replace("↔", r"$\leftrightarrow$")
        .replace("≈", r"$\approx$")
        .replace("≡", r"$\equiv$")
        .replace("≠", r"$\neq$")
        .replace("σ", r"$\sigma$")
        .replace("α", r"$\alpha$")
        .replace("β", r"$\beta$")
        .replace("γ", r"$\gamma$")
        .replace("δ", r"$\delta$")
        .replace("θ", r"$\theta$")
        .replace("κ", r"$\kappa$")
        .replace("λ", r"$\lambda$")
        .replace("Λ", r"$\Lambda$")
        .replace("μ", r"$\mu$")
        .replace("ν", r"$\nu$")
        .replace("ξ", r"$\xi$")
        .replace("π", r"$\pi$")
        .replace("ρ", r"$\rho$")
        .replace("τ", r"$\tau$")
        .replace("φ", r"$\phi$")
        .replace("χ", r"$\chi$")
        .replace("ψ", r"$\psi$")
        .replace("ω", r"$\omega$")
        .replace("Ω", r"$\Omega$")
        .replace("Δ", r"$\Delta$")
        .replace("Σ", r"$\Sigma$")
        .replace("∈", r"$\in$")
        .replace("·", r"$\cdot$")
        .replace("−", "-")
        .replace("’", "'")
        .replace("“", "``")
        .replace("”", "''")
        .replace("°", r"$^\circ$")
        .replace("²", r"$^2$")
        .replace("³", r"$^3$")
        .replace("⁴", r"$^4$")
        .replace("±", r"$\pm$")
        .replace("√", r"$\sqrt{\,}$")
        .replace("∞", r"$\infty$")
        .replace("∂", r"$\partial$")
        .replace("∫", r"$\int$")
        .replace("∑", r"$\sum$")
        .replace("∏", r"$\prod$")
        .replace("∠", r"$\angle$")
        .replace("ℓ", r"$\ell$")
        .replace("§", r"\S{}")
        .replace("/", r"/\allowbreak{}")
    )
    return out


def _tex_escape_breakable_id(nid: str) -> str:
    """Escape a long DAG ID so LaTeX can wrap gracefully at `_` and `.`."""
    return _tex_escape(nid).replace(r"\_", r"\_\allowbreak{}").replace(".", r".\allowbreak{}")


def _classify_node_chapter(nid: str) -> str:
    """Exact, zero-fallback home-chapter classifier for all 356 non-exploratory nodes."""
    # Exact overrides first
    exact_map: Dict[str, str] = {
        # Ch. 1 — Single-substance plenum & ontological spine
        "L0.0.1": "Ch. 1",
        "L0.1.0_NOGO": "Ch. 1",
        "L0.2.0_NOGO": "Ch. 1",
        "L0.2.1": "Ch. 1",
        "L0.2.2_SINGLE_FIELD_CLEBSCH_DEC_PARTITION": "Ch. 1",
        "L0.3.1": "Ch. 1",
        "L0.4.0": "Ch. 1",
        "L0.4.1": "Ch. 1",
        "L0.4.2_STANDING_VORTEX_4FORM_NEC_RECONCILIATION": "Ch. 1",
        "L0.4.3_VACUUM_CAVITATION_SPINODAL_MARGIN_AND_NONLINEAR_LAMBDA_EXPANSION": "Ch. 1",
        "L0.4.5_WEINBERG_NOGO_4FORM_BYPASS_BT_OBSTRUCTION_AND_BELTRAMI_NEC": "Ch. 1",
        "L6.0.3_BUCKINGHAM_PI_ZERO_FREE_DIMENSIONLESS_CONSTANTS_AND_RANK1_SI_UNIT_GAUGE_THEOREM": "Ch. 1",
        "L6.0.4a_NOGO_NAIVE_19FIELD_ADDITIVE_ACTION_OVERCOUNTING_AND_CROSS_SECTOR_XEQ_SPINE_DRIFT": "Ch. 1",
        "L6.0.4_MASTER_ACTION_19_TO_5_ONTOLOGICAL_REDUCTION_AND_FROZEN_L0_TO_L8_PARAMETER_SPINE_CLOSURE": "Ch. 1",
        "L0.0.9a_NOGO_COMPOSITE_GHOST_STIFFNESS_PALATINI_SCALARON_NULLITY_SU4_PSEUDOREAL_VOID_AND_PORT_RICCATI_COLLAPSE_NOGO": "Ch. 1",
        "L0.0.9_GRADED_PLENUM_SUPERCONNECTION_EQUIVALENCE_SU4_FROBENIUS_SCHUR_MCHM5_AND_TEGR_DIELECTRIC_RIGIDITY_CLOSURE": "Ch. 1",
        # Ch. 2 — Operational QM & prequantized Kelvin Kahler dipole
        "IMP.QM.GPT_MASANES_MULLER_WIGNER": "Ch. 2",
        "L6.9.1_OPEN_BORN_BELL": "Ch. 2",
        "EXP.FORMAL.LEAN4_DISCRETE_CRYSTAL_AUTOMATON_AND_BELL": "Ch. 2",
        # Ch. 3 — BCC-Kelvin spinodal crystallization & Voronoi disphenoid
        "L0.2.3_SODALITE_SPIN_ICE_TRANSFER_MATRIX_AND_EMERGENT_COULOMB_MONOPOLES": "Ch. 3",
        "L7.1.2": "Ch. 3",
        "EXP.CRYSTAL.POWER_MITOSIS_DEC": "Ch. 3",
        "L1.2.5a_NOGO_COMPOSITE_WILCZEK_ZEE_SO3_TRUNCATION_VACUUM_JACOBIAN_COLLAPSE_CHIRAL_ANOMALY_DOUBLING_AND_INDUCED_YM_NOGO": "Ch. 3",
        "L1.2.5_GV_BLOCH_WILCZEK_ZEE_CURVATURE_INVERSION_STRAIN_NEUTRALITY_AND_INDEPENDENT_SU3_LINK_FIBER_BOUNDARY_CLOSURE": "Ch. 3",
        # Ch. 4 — Cell waves, port impedance, & coupled pitch equilibrium
        "L1.1.10a_NOGO_FORWARD_CAVENDISH_G_PRECISION_FROM_ONE_LOOP_CELLULAR_PITCH": "Ch. 4",
        "L1.1.10_XEQ_SEPTIC_DRIFT_RECONCILIATION_COUPLED_CPORT_SAKHAROV_CASIMIR_PITCH_AND_CAVENDISH_SENSITIVITY_CLOSURE": "Ch. 4",
        "L1.1.11_SEELEY_DEWITT_GOLDSTONE_FSI_PITCH_AND_DUAL_BELTRAMI_IMPEDANCE_RECONCILIATION": "Ch. 4",
        "L1.1.11a_NOGO_ONE_LOOP_POLARIZATION_SCHEME_AND_GAUGE_THRESHOLD_SUBPERCENT_G_OBSTRUCTION": "Ch. 4",
        "L1.1.12a_NOGO_NAIVE_SQRT_SG_SC_PROXY_FINITE_NK_SUNSET_DRIFT_AND_R50_R62_AUV_PROVENANCE_SHIFT": "Ch. 4",
        "L1.1.12_EXACT_INFINITE_VOLUME_2D4STAR_SCHWINGER_BESSEL_AND_HREFINED_TVOR_HCURL_HOMOGENIZATION_CLOSURE": "Ch. 4",
        "L1.1.13a_NOGO_PURE_SPECTRAL_ACTION_WITTEN_ANNIHILATION_AF_GHOST_SIGN_AND_PURE_PLEBANSKI_METRIC_NOGO": "Ch. 4",
        "L1.1.13_COUPLED_2D4STAR_A1_A2_HEAT_KERNEL_SPLIT_ETAC_CANCELLATION_AND_PLEBANSKI_TVOR_COFRAME_HOMOGENIZATION_CLOSURE": "Ch. 4",
        "L1.1.14a_NOGO_BELTRAMI_PREM4_TRUNCATION_COINCIDENCE_SUBPLANCK_MAXWELL_SPEED_BREACH_AND_MUCKENHOUPT_GAMMA3_COLLAPSE_NOGO": "Ch. 4",
        "L1.1.14_CONVERGED_PREM9_BELTRAMI_SADDLE_MUCKENHOUPT_ANALYTICITY_DEC_LOCK_AND_SYMPLECTIC_CORE_BOUNDARY_CLOSURE": "Ch. 4",
        "L1.1.15a_NOGO_SOLID_CORE_IMPULSE_COLLAPSE_SUBCELL_CASIMIR_CONCAVITY_DRIFT_AND_KELVIN_UV_DIVERGENCE_NOGO": "Ch. 4",
        "L1.1.15_TVOR_COADJOINT_CASIMIR_NULLSPACE_DEC_IMPEDANCE_INVARIANCE_KELVIN_NYQUIST_AND_CORE_DELOCALIZATION_BOUNDARY_CLOSURE": "Ch. 4",
        # Ch. 5 — Topological S^3 vortex solitons, BPS-Skyrme, & quenched Cornell/DGLAP
        "L0.3.2_EXT": "Ch. 5",
        "IMP.SOL.ADAM_NOETHER_DTERM": "Ch. 5",
        "IMP.HADRON.HLS_KSRF_AND_NECCO_SOMMER_SU3_SCALE": "Ch. 5",
        "L6.1.5_NATIVE_BELINFANTE_SPINOR_STRESS_AND_S3_ROTOR": "Ch. 5",
        "EXP.SOLITON.MULTI_Q_KR_VORTICITY_HILL_ENVELOPE_AND_HESSIANS": "Ch. 5",
        # Ch. 6 — Microscopic clocks, boosts, & (3+1)D coframe TEGR = GR
        "IMP.GR.LOVELOCK_WEITZENBOCK": "Ch. 6",
        "IMP.PDE.BOURGAIN_GINIBRE_VELO_3D_SUBCRITICAL_GP_GLOBAL_WELLPOSEDNESS": "Ch. 6",
        # Ch. 7 — 4D simplicial gravity, Sakharov induced G, & 2D_4* UV isotropy
        "IMP.GR.SAKHAROV_HEAT_KERNEL": "Ch. 7",
        "IMP.GR.YAN_CARTAN_REGGE": "Ch. 7",
        "L4.3.0_NOGO_CELL_FV_COFRAME": "Ch. 7",
        "L4.3.3": "Ch. 7",
        "L4.3.6_SIMPLICIAL_CARTAN_REGGE_CONTINUUM_AND_BIANCHI": "Ch. 7",
        "L4.3.9a_OPEN_TVOR_4D_SIMPLICIAL_MESH": "Ch. 7",
        "L4.3.9_OPEN_4D_CONVERGENCE": "Ch. 7",
        # Ch. 8 — Nonsingular BH cores, GW echoes, Hawking/Unruh, & neutron stars
        "L4.3.8_SCHWARZSCHILD_PLANE_AND_HILL_HORIZON_PINCHOFF": "Ch. 8",
        "L4.3.10_KERR_ZAMO_AND_RN_HORIZON_PINCHOFF": "Ch. 8",
        "L4.3.11_KNDS_ZEROTH_LAW_QUASILOCAL_MASS_AND_SPINDLE_CORE": "Ch. 8",
        # Ch. 9 — Zero-flat-band DEC EM, Kahler-Dirac, & strong-field QED
        "L5.1.1": "Ch. 9",
        "L5.2.0_NOGO_GP_FLAT": "Ch. 9",
        "L5.2.4": "Ch. 9",
        "IMP.DEC.MAXWELL": "Ch. 9",
        "IMP.DEC.CATTERALL_BRAUNE_KD": "Ch. 9",
        "IMP.QED.1LOOP": "Ch. 9",
        "IMP.QED.SOMMERFIELD_LAPORTA_MULTILOOP_AND_EGS_LAMB": "Ch. 9",
        "L6.0.0_UNIVERSAL_HBAR_AND_SOLITON_ACTION_HELICITY_LOCK": "Ch. 9",
        "L6.0.2": "Ch. 9",
        "L6.9.2_OPEN_2LOOP_QED": "Ch. 9",
        # Ch. 10 — Chiral SM fermions, SMG, CPT, & Strong-CP
        "L5.1.2_BIPARTITE_STRONG_CP_ZERO_AND_ANOMALY_KAPPA_CW_LOCK": "Ch. 10",
        "IMP.QFT.OSTERWALDER_SEILER_STRONG_COUPLING_SU3_MASS_GAP": "Ch. 10",
        "L5.3.11a_NOGO_RANK_LE5_RIVAL_CHIRAL_GAUGE_GROUPS_SPIN10_COSET_PROTON_DECAY_AND_GV_OHD_COMPOSITE_SU2_HOLONOMY_NOGO": "Ch. 10",
        "L5.3.11_PATI_SALAM_MINIMAL_RANK5_CHIRAL_UNIQUENESS_SPIN10_SYMMETRIC_INVOLUTION_AND_INDEPENDENT_UEW_CHIRAL_FIBER_BOUNDARY_CLOSURE": "Ch. 10",
        # Ch. 11 — Composite Higgs (MCHM5), 12-fermion flavor, seesaw/MSW, & nuclei
        "IMP.EW_FLAVOR.PDG_ELECTROWEAK_THOMSON_VP_AND_FLAVOR_BENCHMARKS": "Ch. 11",
        "L3.2.4_LIGHT_NUCLEAR_MAGIC_FR_HELICITY_AND_COULOMB_SPLITTING": "Ch. 11",
        "L3.2.5_ALPHA_CLUSTER_NUCLEI_7LI_8BE_AND_12C_HOYLE_ROTOR": "Ch. 11",
        "L7.3.13b_EFT_SATURATION_CALIBRATED_RHF_EOS_ECHO_AND_A7_BBN_CONFRONTATION": "Ch. 11",
        # Ch. 12 — Curved FLRW, bounce/preheating, DM/baryon co-genesis, & theta_4F=pi DE
        "EXP.COSMO.FLUID_TRIPLE_WEYL_PENROSE": "Ch. 12",
        "EXP.COSMO.NOGO_LEDGER_10": "Ch. 12",
        # Ch. 13 — Covariant dielectric screening & constant constancy
        "IMP.COSMO.PLANCK_BACKGROUND_BBN_RATES_AND_SPARC_BENCHMARKS": "Ch. 13",
        "L8.9.2_OPEN_3D_VOID_COSMO": "Ch. 13",
        # Ch. 14 — Cross-scale synthesis, deferred math boundaries, & 2026-2035 falsification
        "L0.0.6_TIER1_STRUCTURAL_LEAN4_KEYSTONE_UPGRADE_AND_L0_TO_L8_FORMAL_SPINE_CLOSURE": "Ch. 14",
        "L0.0.6a_NOGO_VACUOUS_ARITHMETIC_WITNESS_MUTATION_BLINDNESS_AND_NON_COMPLEX_TOMOGRAPHY_DEFICIT": "Ch. 14",
        "L0.0.10a_NOGO_GHOST_FREE_SLAVNOV_TAYLOR_BREACH_GRIBOV_NEUBERGER_ZERO_OVER_ZERO_FLAT_SPIN2_WEINBERG_WITTEN_COLEMAN_MANDULA_AND_2D_MERMIN_WAGNER_NOGO": "Ch. 14",
        "L0.0.10_BRST_BV_SLAVNOV_TAYLOR_COMPACT_GRIBOV_BYPASS_LSZ_KALLEN_LEHMANN_OPTICAL_UNITARITY_CALLAN_SYMANZIK_WEINBERG_WITTEN_COLEMAN_MANDULA_AND_MERMIN_WAGNER_CLOSURE": "Ch. 14",
        "L6.0.1_EFT": "Ch. 14",
        "L8.9.1_DAG_SELF_AUDIT": "Ch. 14",
        "L3.2.0b_EFT_CLAY_4D_YANG_MILLS_ANALYTIC_MASS_GAP_POSTULATE": "Ch. 14",
        "L4.1.0b_EFT_CLAY_3D_NAVIER_STOKES_GLOBAL_REGULARITY_AND_POLYHEDRAL_KATO_LIMIT_POSTULATE": "Ch. 14",
        "L4.3.0b_EFT_CONSTRUCTIVE_4D_SIMPLICIAL_QUANTUM_GRAVITY_CONTINUUM_LIMIT_POSTULATE": "Ch. 14",
        "L5.3.0b_EFT_CONSTRUCTIVE_4D_NONABELIAN_CHIRAL_GAUGE_CONTINUUM_LIMIT_POSTULATE": "Ch. 14",
        "L6.4.0b_EFT_CONSTRUCTIVE_ALL_ORDERS_QED_BOREL_POSTULATE": "Ch. 14",
    }
    if nid in exact_map:
        return exact_map[nid]

    # Pattern rules (order matters!)
    if nid.startswith(("L0.0.2", "L0.0.3", "L0.0.4", "L0.0.5", "L0.0.7", "L0.0.8", "L6.2.")):
        return "Ch. 2"
    if nid.startswith(("L1.1.", "L1.2.")):
        return "Ch. 3"
    if nid.startswith("L2."):
        return "Ch. 4"
    if nid.startswith(("L3.1.", "L3.2.")):
        return "Ch. 5"
    if nid.startswith(("L4.1.", "L4.2.")):
        return "Ch. 6"
    if nid.startswith("L4.3."):
        m = re.match(r"L4\.3\.(\d+)", nid)
        if m:
            idx = int(m.group(1))
            if idx >= 13:
                return "Ch. 7"
            return "Ch. 6"
    if nid.startswith(("L4.4.", "L7.1.")):
        return "Ch. 7"
    if nid.startswith("L7.3."):
        m = re.match(r"L7\.3\.(\d+)", nid)
        if m:
            idx = int(m.group(1))
            if idx in {10, 11, 13, 16, 17, 21}:
                return "Ch. 11"
            return "Ch. 8"
    if nid.startswith(("L5.2.1_", "L5.2.2_", "L5.2.3_", "L5.2.5_", "L5.2.6_", "L5.2.7_", "L5.2.8_", "L5.2.10_")):
        return "Ch. 9"
    if nid.startswith(("L5.2.26", "L5.3.", "L6.1.6", "L6.1.7", "L6.1.8", "L6.1.9", "L6.1.10", "L6.4.15")):
        return "Ch. 10"
    if nid.startswith("L5.2."):
        return "Ch. 11"
    if nid.startswith(("L6.1.", "L6.3.", "L6.4.")):
        return "Ch. 9"
    if nid.startswith("L0.4."):
        return "Ch. 12"
    if nid.startswith("L8.1."):
        m = re.match(r"L8\.1\.(\d+)", nid)
        if m:
            idx = int(m.group(1))
            if idx in {0, 1, 2, 3, 5, 6, 7, 8, 9, 11, 16, 17, 22, 26, 29, 30, 31, 32}:
                return "Ch. 12"
            return "Ch. 13"

    raise ValueError(f"Unclassified active DAG node ID (add explicit rule): {nid}")


def _build_lean_line_map(lean_path: Path) -> Tuple[Dict[str, int], int, int]:
    """Return (decl_name -> 1-based line number, #print axioms count, max SECTION number)."""
    text = lean_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    decl_lines: Dict[str, int] = {}
    pat = re.compile(r"\b(?:theorem|lemma|def|abbrev)\s+([A-Za-z0-9_']+)\b")
    for idx, line in enumerate(lines, 1):
        m = pat.search(line)
        if m and m.group(1) not in decl_lines:
            decl_lines[m.group(1)] = idx
    axiom_count = len(re.findall(r"^#print axioms\s+\S+", text, flags=re.M))
    secs = [int(s) for s in re.findall(r"^-- SECTION\s+(\d+)\b", text, flags=re.M)]
    max_sec = max(secs) if secs else 0
    return decl_lines, axiom_count, max_sec


def _resolve_verifier_module_from_test(project_root: Path, test_rel: str) -> Optional[str]:
    """Inspect a pytest file's AST imports to resolve its primary `src/pft5/*.py` verifier."""
    tp = project_root / test_rel
    if not tp.is_file():
        return None
    try:
        tree = ast.parse(tp.read_text(encoding="utf-8"), filename=str(tp))
    except SyntaxError:
        return None
    candidates: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("pft5."):
            sub = node.module.split(".", 1)[1].split(".")[0]
            if sub in {"proof_dag_engine", "manuscript_math_audit"}:
                continue
            mod_path = project_root / "src" / "pft5" / f"{sub}.py"
            if mod_path.is_file() and f"src/pft5/{sub}.py" not in candidates:
                candidates.append(f"src/pft5/{sub}.py")
    if not candidates:
        return None
    # Prefer _round* modules if present, else first imported pft5 module
    candidates.sort(key=lambda p: (0 if "/_round" in p else 1, p))
    return candidates[0]


# Authored formal theorem/proposition/corollary/lemma labels coupled per DAG node.
# Keys map DAG node ID -> (manuscript_ref_suffix, [latex_labels in chapters/appendices]).
CHAPTER_TEX_LABELS: Dict[str, Tuple[str, List[str]]] = {
    # Chapter 1 (14/14 active nodes mapped to Ch. 1 formal boxes + App. A proofs)
    "L0.1.0_NOGO": ("Prop. 1.1", ["prop:ch01-elastic-solid-nogo"]),
    "L0.0.1": ("Thm. 1.2", ["thm:ch01-sdiff-fluid-kinematics"]),
    "L0.2.1": ("Thm. 1.2", ["thm:ch01-sdiff-fluid-kinematics"]),
    "L0.2.0_NOGO": ("Prop. 1.3", ["prop:ch01-bare-kn-nogo"]),
    "L0.3.1": ("Thm. 1.4", ["thm:ch01-kr-hopf-fourform"]),
    "L0.4.0": ("Thm. 1.4", ["thm:ch01-kr-hopf-fourform"]),
    "L0.4.1": ("Thm. 1.4", ["thm:ch01-kr-hopf-fourform"]),
    "L0.4.2_STANDING_VORTEX_4FORM_NEC_RECONCILIATION": ("Thm. 1.4", ["thm:ch01-kr-hopf-fourform"]),
    "L0.4.3_VACUUM_CAVITATION_SPINODAL_MARGIN_AND_NONLINEAR_LAMBDA_EXPANSION": ("Thm. 1.5", ["thm:ch01-cavitation-spinodal"]),
    "L0.4.5_WEINBERG_NOGO_4FORM_BYPASS_BT_OBSTRUCTION_AND_BELTRAMI_NEC": ("Thm. 1.5 & Prop. 1.6", ["thm:ch01-cavitation-spinodal", "prop:ch01-weinberg-bt-nogo"]),
    "L0.2.2_SINGLE_FIELD_CLEBSCH_DEC_PARTITION": ("Thm. 1.7", ["thm:ch01-exterior-grade-stratification"]),
    "L6.0.4a_NOGO_NAIVE_19FIELD_ADDITIVE_ACTION_OVERCOUNTING_AND_CROSS_SECTOR_XEQ_SPINE_DRIFT": ("Prop. 1.8", ["prop:ch01-naive-19field-drift-nogo"]),
    "L6.0.3_BUCKINGHAM_PI_ZERO_FREE_DIMENSIONLESS_CONSTANTS_AND_RANK1_SI_UNIT_GAUGE_THEOREM": ("Thm. 1.9", ["thm:ch01-buckingham-pi-si-gauge"]),
    "L6.0.4_MASTER_ACTION_19_TO_5_ONTOLOGICAL_REDUCTION_AND_FROZEN_L0_TO_L8_PARAMETER_SPINE_CLOSURE": ("Thm. 1.10", ["thm:ch01-master-action-19-to-5-spine"]),
    "L0.0.9a_NOGO_COMPOSITE_GHOST_STIFFNESS_PALATINI_SCALARON_NULLITY_SU4_PSEUDOREAL_VOID_AND_PORT_RICCATI_COLLAPSE_NOGO": ("Thm. 1.11", ["thm:ch01-th01-graded-plenum-superconnection-rigidity"]),
    "L0.0.9_GRADED_PLENUM_SUPERCONNECTION_EQUIVALENCE_SU4_FROBENIUS_SCHUR_MCHM5_AND_TEGR_DIELECTRIC_RIGIDITY_CLOSURE": ("Thm. 1.11", ["thm:ch01-th01-graded-plenum-superconnection-rigidity"]),
    # Chapter 2 (37/37 active nodes mapped to Def. 2.1--Thm. 2.12 + App. B proofs)
    "L0.0.2_VPFT0_FINITE_UNITARY_GLUING_AXIOM": ("Def. 2.1", ["def:ch02-vpft0-master-axiom"]),
    "IMP.QM.GPT_MASANES_MULLER_WIGNER": ("Thm. 2.2", ["thm:ch02-five-slot-quantum-reconstruction"]),
    "L0.0.3_VPFT0_UNITARY_COMPLEX_RECONSTRUCTION_FROM_REVERSIBILITY_AND_LOCAL_TOMOGRAPHY": ("Thm. 2.2", ["thm:ch02-five-slot-quantum-reconstruction"]),
    "L0.0.4_VPFT0_P3C_SELFDUAL_CONE_AND_SUBSPACE_EQUIVALENCE_DERIVATION_FROM_5_PRIMITIVES": ("Thm. 2.2", ["thm:ch02-five-slot-quantum-reconstruction"]),
    "L6.9.1_OPEN_BORN_BELL": ("Thm. 2.2", ["thm:ch02-five-slot-quantum-reconstruction"]),
    "EXP.FORMAL.LEAN4_DISCRETE_CRYSTAL_AUTOMATON_AND_BELL": ("Thm. 2.2", ["thm:ch02-five-slot-quantum-reconstruction"]),
    "L0.0.5a_NOGO_CLASSICAL_SIMPLEX_CONTINUOUS_TRANSDUCTION_AND_UNAVERAGED_TWOSHEET_POSTSELECTION": ("Prop. 2.3", ["prop:ch02-classical-simplex-and-3d-pde-nogo"]),
    "L6.2.3_BUSCH_POVM_BORN_UNIQUENESS_KL_RELAXATION_RAT2_ENTANGLEMENT_AND_3D_PDE_NOGO": ("Prop. 2.3", ["prop:ch02-classical-simplex-and-3d-pde-nogo"]),
    "L6.2.4_KOOPMAN_AUTOMATON_LOCAL_BATH_NOGOS_AND_S3_MODULI_NECESSITY": ("Prop. 2.3", ["prop:ch02-classical-simplex-and-3d-pde-nogo"]),
    "L6.2.5_BOHR_VAN_LEEUWEN_SIGNALLING_NOGOS_AND_JOINT_M2_WIGNER_NEGATIVITY_NECESSITY": ("Prop. 2.3", ["prop:ch02-classical-simplex-and-3d-pde-nogo"]),
    "L6.2.6_SPACETIME_BELL_DICHOTOMY_BG_MEMORY_NOGOS_AND_HORIZON_GATE4": ("Prop. 2.3", ["prop:ch02-classical-simplex-and-3d-pde-nogo"]),
    "L6.2.7_WOOD_SPEKKENS_MSRJD_DIFFUSIVE_FR_AND_COMMUTING_GELFAND_NOGOS": ("Prop. 2.3", ["prop:ch02-classical-simplex-and-3d-pde-nogo"]),
    "L6.2.8_PLENUM_J_CONJUGATION_GAUGE_BKSF_DH_AND_LIE_POISSON_GVH": ("Prop. 2.3", ["prop:ch02-classical-simplex-and-3d-pde-nogo"]),
    "L6.2.9_POST_PALMER_TOLERANCE_LYAPUNOV_EMISSION_KL_W_ZIGZAG_AND_HANDLE_NOGOS": ("Prop. 2.3", ["prop:ch02-classical-simplex-and-3d-pde-nogo"]),
    "L6.2.10_ADLER_TRACE_DYNAMICS_AND_BARANDES_INDIVISIBLE_STOCHASTIC_AUDIT": ("Prop. 2.3", ["prop:ch02-classical-simplex-and-3d-pde-nogo"]),
    "L6.2.12_CONDITIONAL_SLICE_OPTICAL_GUIDANCE_BELL_BOHM_GHZ_AND_BRIDGE_AUDIT": ("Prop. 2.3", ["prop:ch02-classical-simplex-and-3d-pde-nogo"]),
    "L6.2.14_EXTRA_DIMENSIONAL_INTERSTITIAL_CONDUIT_DTN_BUNDLE_AND_FISHER_MADELUNG_EMERGENCE_AUDIT": ("Prop. 2.3", ["prop:ch02-classical-simplex-and-3d-pde-nogo"]),
    "L6.2.18_NONLINEAR_HOPPE_EQUIPARTITION_NOISE_FREE_PITCHFORK_BORN_CAPTURE_AND_CLASSICAL_LOOPHOLE_CLASSIFICATION": ("Prop. 2.3", ["prop:ch02-classical-simplex-and-3d-pde-nogo"]),
    "L0.0.5_VPFT0_4DRP_AXIOM_BOUNDARY_BUCKINGHAM_RANK3_KERNEL_AND_SCHWINGER_KELDYSH_CTP_EQUIVALENCE": ("Thm. 2.4", ["thm:ch02-4drp-boundary-and-ctp-equivalence"]),
    "L6.2.19_GLOBAL_KAHLER_LLL_TWOSHEET_WORLDTUBE_YASUE_CAPACITY_AND_COSMIC_RESERVOIR_SYNTHESIS": ("Thm. 2.4", ["thm:ch02-4drp-boundary-and-ctp-equivalence"]),
    "L6.2.20_TIME_SYMMETRIC_TWOSHEET_STATIONARY_ACTION_BVP_AND_SPIN_ICE_PORT_GLUING": ("Thm. 2.4", ["thm:ch02-4drp-boundary-and-ctp-equivalence"]),
    "L6.2.1_DIRAC_HOPF_REWRITE": ("Thm. 2.5", ["thm:ch02-hopf-madelung-wallstrom-fisher"]),
    "L6.2.2_WALLSTROM_R4": ("Thm. 2.5", ["thm:ch02-hopf-madelung-wallstrom-fisher"]),
    "L6.2.17_CRAMER_RAO_BIOT_SAVART_OSMOTIC_FISHER_LOCK_AND_TAKABAYASI_LIOUVILLE_BOUNDARY": ("Thm. 2.5", ["thm:ch02-hopf-madelung-wallstrom-fisher"]),
    "L6.2.11_HOPPE_MATRIX_FLUID_SUPERTRACE_XRAY_AND_SPINAR_CLOSURE": ("Thm. 2.6", ["thm:ch02-kks-hoppe-arnold-helmholtz-hbar"]),
    "L6.2.13_BKSF_HOPPE_ZERO_GRASSMANN_TENSION_CANCELLATION_AND_CLIFFORD_SPINAR_STABILIZATION": ("Thm. 2.6", ["thm:ch02-kks-hoppe-arnold-helmholtz-hbar"]),
    "L6.2.15_CURVED_TEGR_HOPPE_MATRIX_EQUIVALENCE_ZERO_1LOOP_GRAVITY_DOUBLE_COUNTING_AND_SPACE_BELL_CLOSURE": ("Thm. 2.6", ["thm:ch02-kks-hoppe-arnold-helmholtz-hbar"]),
    "L6.2.16_LARGE_K_HOPPE_CRYSTAL_TEGR_ELASTICITY_SAKHAROV_LINK_TRACE_AND_DEWITT_CURVATURE_ORDERING_CLOSURE": ("Thm. 2.6", ["thm:ch02-kks-hoppe-arnold-helmholtz-hbar"]),
    "L6.2.21_ZERO_GRASSMANN_KKS_GLOBAL_ACTION_DIAGONAL_CLASSICALITY_ELIMINATION_AND_GRASSMANNIAN_LLL_BRIDGE": ("Thm. 2.6", ["thm:ch02-kks-hoppe-arnold-helmholtz-hbar"]),
    "L6.2.22_ARNOLD_HELMHOLTZ_SINGLE_AXIOM_REDUCTION_BPS_CENTRAL_BOUND_AND_DUAL_CURVATURE_CLOSURE": ("Thm. 2.6", ["thm:ch02-kks-hoppe-arnold-helmholtz-hbar"]),
    "L6.2.23_BRIDGE2_COLLISION_JUMP_AUDIT_AB_INITIO_HBAR_LOCK_AND_PICARD_LEFSCHETZ_GL4_MEASURE_CLOSURE": ("Thm. 2.6", ["thm:ch02-kks-hoppe-arnold-helmholtz-hbar"]),
    "L0.0.7a_NOGO_NON_COMPLEX_NOETHER_WICK_GENERATOR_MISMATCH_AND_HIGHER_RANK_WEYL_CAPACITY_CEILING": ("Prop. 2.7", ["prop:ch02-noncomplex-noether-wick-weyl-nogo"]),
    "L0.0.7_VPFT0_FIVE_WAY_PHYSICAL_INTERLOCK_NOETHER_WICK_CARTAN_DERIVATION_OF_P3B_P4_AND_VPFTA0_BWB_DUALITY_CLOSURE": ("Thm. 2.8", ["thm:ch02-three-principle-noether-wick-bwb"]),
    "L0.0.8a_NOGO_MONOPOLE_MULTIDIPOLE_CAPACITY_DEFICIT_AND_THREE_LEG_KAHLER_TRIAD_COLLAPSE": ("Prop. 2.9", ["prop:ch02-monopole-multidipole-triad-nogo"]),
    "L0.0.8_KELVIN_CIRCULATION_DIPOLE_UNIQUENESS_AND_PREQUANTIZED_KAHLER_TRIAD_THREE_PRIMITIVE_EQUIVALENCE_CLOSURE": ("Thm. 2.10", ["thm:ch02-kelvin-kahler-dipole-equivalence"]),
    "L6.2.24a_NOGO_CLASSICAL_RAYLEIGH_JEANS_44BAND_OPTICAL_WHITE_CSL_HEATING_AND_MONOLITHIC_N606_CROWDING_NOGO": ("Prop. 2.11", ["prop:ch02-rayleigh-jeans-csl-welch-nogo"]),
    "L6.2.24_OPEN_SYSTEM_GKSL_DECOHERENCE_FLOORS_LAGUERRE_44BAND_OPTICAL_SUPPRESSION_MODULAR_SKYRME_CLUSTERS_AND_MAQRO_TEQ_CLOSURE": ("Thm. 2.12", ["thm:ch02-open-system-gksl-interferometry"]),
    # Chapter 3 (15/15 active nodes mapped to Prop. 3.1--Thm. 3.10 + App. C proofs)
    "L1.2.0_NOGO": ("Prop. 3.1", ["prop:ch03-sc-fcc-parallel-bevel-nogo"]),
    "L1.1.1": ("Thm. 3.2", ["thm:ch03-gv-bevel-disphenoid-complex"]),
    "L1.1.2": ("Thm. 3.2", ["thm:ch03-gv-bevel-disphenoid-complex"]),
    "L1.1.3": ("Thm. 3.2", ["thm:ch03-gv-bevel-disphenoid-complex"]),
    "L1.2.1": ("Thm. 3.3", ["thm:ch03-zero-slip-chirality-and-su3-commutant"]),
    "L1.2.2_GV_KRONECKER_SU3_COMMUTANT": ("Thm. 3.3", ["thm:ch03-zero-slip-chirality-and-su3-commutant"]),
    "L1.1.4_ALEXANDER_MCTAGUE_BCC_KELVIN_NUCLEATION_SELECTION": ("Thm. 3.4", ["thm:ch03-alexander-mctague-bcc-selection"]),
    "L1.1.5_COMPRESSIBLE_MACH_PLANCK_WEBER_CAVITATION_DK_LOCK_AND_INCOMPRESSIBLE_SCALE_NOGO": ("Prop. 3.5 & Thm. 3.6", ["prop:ch03-incompressible-coarsening-and-seam-dof-nogo", "thm:ch03-compressible-mach-and-ab-initio-nucleation"]),
    "L1.1.9_OPEN_NUCLEATION": ("Prop. 3.5 & Thm. 3.6", ["prop:ch03-incompressible-coarsening-and-seam-dof-nogo", "thm:ch03-compressible-mach-and-ab-initio-nucleation"]),
    "L0.2.3_SODALITE_SPIN_ICE_TRANSFER_MATRIX_AND_EMERGENT_COULOMB_MONOPOLES": ("Thm. 3.7", ["thm:ch03-sodalite-spin-ice-coulomb-phase"]),
    "EXP.CRYSTAL.POWER_MITOSIS_DEC": ("Thm. 3.8", ["thm:ch03-power-mitosis-and-catalan-birth"]),
    "L1.1.9a_OPEN_SEAM_SHAPE_AND_BRAZOVSKII_KSTAR": ("Prop. 3.5 & Thm. 3.9", ["prop:ch03-incompressible-coarsening-and-seam-dof-nogo", "thm:ch03-polycrystalline-cohomology-and-kr-seam"]),
    "L7.1.2": ("Thm. 3.9", ["thm:ch03-polycrystalline-cohomology-and-kr-seam"]),
    "L1.2.3_POLYCRYSTALLINE_BICRYSTAL_COHOMOLOGY_AND_KR_SEAM_TRANSPARENCY": ("Thm. 3.9", ["thm:ch03-polycrystalline-cohomology-and-kr-seam"]),
    "L1.2.4_LAGUERRE_SEAM_IDLER_GAP_AND_ADIABATIC_POLARIZATION_TRANSPARENCY": ("Thm. 3.10", ["thm:ch03-idler-gap-adiabatic-transparency-and-so3-haar"]),
    # Chapter 4 (15/15 active nodes mapped to Thm. 4.1--Prop. 4.11 + App. D proofs)
    "L2.1.1": ("Thm. 4.1", ["thm:ch04-horn-hill-envelope"]),
    "L2.1.2_EXT": ("Thm. 4.1", ["thm:ch04-horn-hill-envelope"]),
    "L2.2.1": ("Thm. 4.2", ["thm:ch04-voronoi-hodge-and-rt0-port"]),
    "L2.2.2_DISPHENOID_RT0_INVISCID_PORT_IMPEDANCE": ("Thm. 4.2", ["thm:ch04-voronoi-hodge-and-rt0-port"]),
    "L2.2.3_DISPHENOID_DIRICHLET_THOMSON_BERNOULLI_AND_OSEEN_WAKE": ("Thm. 4.3", ["thm:ch04-barotropic-oseen-and-nonlinear-ns"]),
    "L2.2.4_NONLINEAR_3D_PSEUDOSPECTRAL_NS_SATURATION_AND_WAKE_IMPEDANCE": ("Thm. 4.3", ["thm:ch04-barotropic-oseen-and-nonlinear-ns"]),
    "L2.2.5_CONFINED_DISPHENOID_BELTRAMI_PORT_HOMOGENIZATION_AND_UNPINNED_NOGO": ("Prop. 4.4 & Thm. 4.5", ["prop:ch04-unpinned-beltrami-and-kh-nogo", "thm:ch04-confined-beltrami-and-moving-seam-fsi"]),
    "L2.2.6_INTERSTITIAL_PORE_PERCOLATION_CAVITATION_FSI_AND_OPTICAL_SCATTERING_CLOSURE": ("Prop. 4.4 & Thm. 4.6", ["prop:ch04-unpinned-beltrami-and-kh-nogo", "thm:ch04-pore-percolation-capillary-and-optical-freezeout"]),
    "L2.2.7_T1_TOPOLOGICAL_NEIGHBOR_SWAP_SQUEEZE_FILM_INDUCTANCE_AND_MAGNUS_HOLONOMY": ("Prop. 4.4 & Thm. 4.7", ["prop:ch04-unpinned-beltrami-and-kh-nogo", "thm:ch04-t1-swap-squeeze-film-and-magnus-holonomy"]),
    "L2.2.8_BREATHING_VORTOID_BJERKNES_HYDRO_PEIERLS_COSMIC_J_LOCK_AND_PARAMETRIC_FLOQUET_DISCRETIZER": ("Thm. 4.8", ["thm:ch04-bjerknes-peierls-jlock-and-floquet-discretizer"]),
    "L2.2.9_OPEN_KPORT": ("Prop. 4.4 & Thm. 4.5", ["prop:ch04-unpinned-beltrami-and-kh-nogo", "thm:ch04-confined-beltrami-and-moving-seam-fsi"]),
    "L1.1.10_XEQ_SEPTIC_DRIFT_RECONCILIATION_COUPLED_CPORT_SAKHAROV_CASIMIR_PITCH_AND_CAVENDISH_SENSITIVITY_CLOSURE": ("Thm. 4.9", ["thm:ch04-coupled-sakharov-casimir-pitch-unification"]),
    "L1.1.10a_NOGO_FORWARD_CAVENDISH_G_PRECISION_FROM_ONE_LOOP_CELLULAR_PITCH": ("Prop. 4.11", ["prop:ch04-cavendish-exponential-amplification-nogo"]),
    "L1.1.11_SEELEY_DEWITT_GOLDSTONE_FSI_PITCH_AND_DUAL_BELTRAMI_IMPEDANCE_RECONCILIATION": ("Thm. 4.10", ["thm:ch04-seeley-dewitt-goldstone-fsi-spine-pitch"]),
    "L1.1.11a_NOGO_ONE_LOOP_POLARIZATION_SCHEME_AND_GAUGE_THRESHOLD_SUBPERCENT_G_OBSTRUCTION": ("Prop. 4.11", ["prop:ch04-cavendish-exponential-amplification-nogo"]),
    # Chapter 5 (22/22 active nodes mapped to Prop. 5.1--Thm. 5.11 + App. E proofs)
    "L3.1.2_NOGO_PITCH": ("Prop. 5.1", ["prop:ch05-pitch-locking-periodic-and-collapse-nogo"]),
    "L3.1.1": ("Thm. 5.2", ["thm:ch05-collective-s3-bogomolnyi-and-o3-cpt"]),
    "L3.1.3": ("Thm. 5.2", ["thm:ch05-collective-s3-bogomolnyi-and-o3-cpt"]),
    "L3.1.4": ("Thm. 5.2", ["thm:ch05-collective-s3-bogomolnyi-and-o3-cpt"]),
    "L0.3.2_EXT": ("Thm. 5.3", ["thm:ch05-multi-q-kr-vorticity-and-3d-hessians"]),
    "L3.1.9_MULTI_Q_HESSIAN": ("Thm. 5.3", ["thm:ch05-multi-q-kr-vorticity-and-3d-hessians"]),
    "EXP.SOLITON.MULTI_Q_KR_VORTICITY_HILL_ENVELOPE_AND_HESSIANS": ("Thm. 5.3", ["thm:ch05-multi-q-kr-vorticity-and-3d-hessians"]),
    "L3.2.0_HYDRO_SKYRME_FUNCTIONAL_EQUIVALENCE": ("Thm. 5.4", ["thm:ch05-hydro-skyrme-equivalence-and-derrick-lock"]),
    "L3.2.1": ("Thm. 5.4", ["thm:ch05-hydro-skyrme-equivalence-and-derrick-lock"]),
    "L3.2.2_NO_FIFTH_FORCE": ("Thm. 5.4", ["thm:ch05-hydro-skyrme-equivalence-and-derrick-lock"]),
    "L3.2.3_NATIVE_SKYRME_VARIATIONAL_NOETHER_DTERM": ("Thm. 5.5", ["thm:ch05-native-skyrme-noether-dterm-and-scale-invariance"]),
    "IMP.SOL.ADAM_NOETHER_DTERM": ("Thm. 5.5", ["thm:ch05-native-skyrme-noether-dterm-and-scale-invariance"]),
    "L3.2.10_CHIRAL_QUARK_WZW_DIMENSIONLESS_SKYRME_RATIOS_AND_DERRICK_DTERM_SCALE_INVARIANCE": ("Prop. 5.1 & Thm. 5.5", ["prop:ch05-pitch-locking-periodic-and-collapse-nogo", "thm:ch05-native-skyrme-noether-dterm-and-scale-invariance"]),
    "L6.1.5_NATIVE_BELINFANTE_SPINOR_STRESS_AND_S3_ROTOR": ("Thm. 5.6", ["thm:ch05-belinfante-dirac-stress-and-s3-rotor"]),
    "L3.2.6_AB_INITIO_CELLULAR_SKYRME_COUPLINGS_4D_SU3_HEATBATH_MASS_GAP_AND_STRONG_CP_CLOSURE": ("Thm. 5.7", ["thm:ch05-su3-heatbath-overrelaxation-rg-and-strong-cp"]),
    "L3.2.7_MULTIVOLUME_CONFINED_4D_SU3_OVERRELAXATION_SMEARED_GLUEBALL_2LOOP_RG_AND_BIPARTITE_CKM_THETA_CLOSURE": ("Thm. 5.7", ["thm:ch05-su3-heatbath-overrelaxation-rg-and-strong-cp"]),
    "L3.2.8_OSTERWALDER_SEILER_STRONG_COUPLING_SU3_MASS_GAP_LINK_OS_POSITIVITY_AND_WEAK_COUPLING_CONTINUATION_NOGO": ("Thm. 5.8", ["thm:ch05-osterwalder-seiler-mass-gap-and-weak-coupling-nogo"]),
    "L3.2.0_EFT": ("Thm. 5.9", ["thm:ch05-skyrme-hls-bridge-and-nuclear-cluster-bvps"]),
    "L3.2.9_OPEN_NS_SKYRME": ("Thm. 5.9", ["thm:ch05-skyrme-hls-bridge-and-nuclear-cluster-bvps"]),
    "IMP.HADRON.HLS_KSRF_AND_NECCO_SOMMER_SU3_SCALE": ("Thm. 5.9", ["thm:ch05-skyrme-hls-bridge-and-nuclear-cluster-bvps"]),
    "L3.2.11a_NOGO_UNSMEARED_WILSON_LOOP_OVERLAP_COLLAPSE_PURE_COULOMB_RADIAL_COMPRESSION_AND_ABELIAN_BJORKEN_SCALING_FAILURE": ("Prop. 5.10", ["prop:ch05-u03a-wilson-coulomb-dglap-nogo"]),
    "L3.2.11_QUENCHED_SU3_CORNELL_STATIC_POTENTIAL_NATIVE_2D4STAR_TKEL_CONFINEMENT_BREIT_FERMI_QUARKONIA_AND_2LOOP_DGLAP_PDF_CLOSURE": ("Thm. 5.11", ["thm:ch05-u03a-quenched-su3-cornell-quarkonia-and-dglap"]),
    # Chapter 6 (20/20 active nodes mapped to Thm. 6.1--Thm. 6.10 + App. F proofs)
    "L4.1.0": ("Thm. 6.1", ["thm:ch06-collar-clock-dilation-and-harmonic-braking"]),
    "L4.1.1": ("Thm. 6.1", ["thm:ch06-collar-clock-dilation-and-harmonic-braking"]),
    "L4.1.2": ("Thm. 6.1", ["thm:ch06-collar-clock-dilation-and-harmonic-braking"]),
    "L4.1.3_FREE_SLIP_OSCILLATORY_STOKES_TAYLOR_HOOD_COLLAR_AND_PIOLA_GCL_LEMMA": ("Thm. 6.2", ["thm:ch06-freeslip-taylor-hood-ale-collar-and-kato-scaling"]),
    "L4.1.4_MULTI_ELEMENT_3D_POLYHEDRAL_ALE_FREESLIP_NS_FSI_CORNER_KATO_AND_T1_COLLAR_CLOSURE": ("Thm. 6.2", ["thm:ch06-freeslip-taylor-hood-ale-collar-and-kato-scaling"]),
    "IMP.PDE.BOURGAIN_GINIBRE_VELO_3D_SUBCRITICAL_GP_GLOBAL_WELLPOSEDNESS": ("Thm. 6.3", ["thm:ch06-conservative-gp-reconnection-and-collar-boundary"]),
    "L4.1.5_CONSERVATIVE_3D_SUBCRITICAL_PAULI_MADELUNG_GP_RECONNECTION_REGULARITY_AND_DISSIPATIVE_LIONS_NOGO": ("Thm. 6.3", ["thm:ch06-conservative-gp-reconnection-and-collar-boundary"]),
    "L4.1.9_OPEN_NS_COLLAR": ("Thm. 6.3", ["thm:ch06-conservative-gp-reconnection-and-collar-boundary"]),
    "L4.3.0_NOGO_SCALAR": ("Prop. 6.4", ["prop:ch06-scalar-cosserat-stueckelberg-nogo"]),
    "L4.3.0_NOGO_COSSERAT": ("Prop. 6.4", ["prop:ch06-scalar-cosserat-stueckelberg-nogo"]),
    "L4.3.0_NOGO_STUECKELBERG": ("Prop. 6.4", ["prop:ch06-scalar-cosserat-stueckelberg-nogo"]),
    "L4.2.1": ("Thm. 6.5", ["thm:ch06-disphenoid-poisson-and-3d-so3-torsion-ray"]),
    "L4.2.2": ("Thm. 6.5", ["thm:ch06-disphenoid-poisson-and-3d-so3-torsion-ray"]),
    "L4.3.1": ("Thm. 6.6", ["thm:ch06-3plus1d-coframe-uniqueness-and-lovelock-weitzenbock"]),
    "IMP.GR.LOVELOCK_WEITZENBOCK": ("Thm. 6.6", ["thm:ch06-3plus1d-coframe-uniqueness-and-lovelock-weitzenbock"]),
    "L4.3.5_NATIVE_TEGR_VARIATIONAL_AND_BOUNDARY_CLOSURE": ("Thm. 6.7", ["thm:ch06-native-tegr-variation-bianchi-and-ghy-free-thermodynamics"]),
    "L4.3.12_NONLINEAR_ELECTROVACUUM_PP_WAVES": ("Thm. 6.8", ["thm:ch06-nonlinear-electrovacuum-pp-waves"]),
    "L4.3.7_NATIVE_TEGR_CANONICAL_FLUX_AND_QUADRUPOLE_GW": ("Thm. 6.9", ["thm:ch06-native-tegr-flux-and-peters-mathews-quadrupole"]),
    "L4.3.2": ("Thm. 6.10", ["thm:ch06-classical-gr-non-contamination-and-kerr-equivalence"]),
    "L4.3.4_CLASSICAL_GR_EQUIVALENCE": ("Thm. 6.10", ["thm:ch06-classical-gr-non-contamination-and-kerr-equivalence"]),
    # Chapter 7 (43/43 active nodes mapped to Prop. 7.1--Thm. 7.10 + App. G proofs)
    "L4.3.0_NOGO_CELL_FV_COFRAME": ("Prop. 7.1", ["prop:ch07-fv-coframe-circumcentric-septic-nogo"]),
    "L4.3.20a_NOGO_CIRCUMCENTRIC_DEC_SHEAR_POSITIVITY_BREAKDOWN_AND_LOCAL_SEPTIC_NLS_H1_SUPERCRITICALITY": ("Prop. 7.1", ["prop:ch07-fv-coframe-circumcentric-septic-nogo"]),
    "IMP.GR.YAN_CARTAN_REGGE": ("Thm. 7.2", ["thm:ch07-simplicial-cartan-regge-continuum-bianchi-and-import-discharge"]),
    "L4.3.3": ("Thm. 7.2", ["thm:ch07-simplicial-cartan-regge-continuum-bianchi-and-import-discharge"]),
    "L4.3.6_SIMPLICIAL_CARTAN_REGGE_CONTINUUM_AND_BIANCHI": ("Thm. 7.2", ["thm:ch07-simplicial-cartan-regge-continuum-bianchi-and-import-discharge"]),
    "L4.3.20_IMPORT_CONTRACT_HYPOTHESIS_DISCHARGE_CURVED_DEC_POS_RADIUS_SEPTIC_GP_REGULARIZATION_AND_STUECKELBERG_TEGR_CLOSURE": ("Thm. 7.2", ["thm:ch07-simplicial-cartan-regge-continuum-bianchi-and-import-discharge"]),
    "L4.3.13_KUHN_3D_4D_MORSE_B4_GRAM_AND_1LOOP_TADPOLES": ("Thm. 7.3", ["thm:ch07-tvor4d-48simplex-morse-zero-vdvz-and-symplectic-cfl"]),
    "L4.3.14_SPINNING_GYRATON_VSI_ZERO_VDVZ_B4_PROPAGATOR_AND_KNDS_INRADIUS": ("Thm. 7.3", ["thm:ch07-tvor4d-48simplex-morse-zero-vdvz-and-symplectic-cfl"]),
    "L4.3.15_TVOR4D_PRISM_48SIMPLEX_TORSION_AND_ANISO_SUPERTRACE": ("Thm. 7.3", ["thm:ch07-tvor4d-48simplex-morse-zero-vdvz-and-symplectic-cfl"]),
    "L4.3.9a_OPEN_TVOR_4D_SIMPLICIAL_MESH": ("Thm. 7.3", ["thm:ch07-tvor4d-48simplex-morse-zero-vdvz-and-symplectic-cfl"]),
    "L4.3.16_TVOR4D_48SIMPLEX_SYMPLECTIC_CAUSAL_EVOLUTION_AND_GW_CONVERGENCE": ("Thm. 7.3", ["thm:ch07-tvor4d-48simplex-morse-zero-vdvz-and-symplectic-cfl"]),
    "L4.3.17_GOWDY_LEMAITRE_KINEMATIC_SIMPLICIAL_CONVERGENCE_AND_CURVED_BIANCHI_LEMMA": ("Thm. 7.4", ["thm:ch07-variational-4d-simplicial-horizon-diffeo-mc-and-qg-boundary"]),
    "L4.3.18_VARIATIONAL_4D_SIMPLICIAL_CARTAN_REGGE_HORIZON_EVOLUTION_TWO_WAY_HARRISON_ELECTROVACUUM_AND_DIFFEO_INVARIANT_MC_CLOSURE": ("Thm. 7.4", ["thm:ch07-variational-4d-simplicial-horizon-diffeo-mc-and-qg-boundary"]),
    "L4.3.19_FINITE_VOLUME_SIMPLICIAL_QG_PARTITION_BOUND_SUBPLANCKIAN_DISPERSION_AND_HIGHER_DERIVATIVE_OS_LORENTZIAN_MEASURE_NOGO": ("Thm. 7.4", ["thm:ch07-variational-4d-simplicial-horizon-diffeo-mc-and-qg-boundary"]),
    "L4.3.9_OPEN_4D_CONVERGENCE": ("Thm. 7.4", ["thm:ch07-variational-4d-simplicial-horizon-diffeo-mc-and-qg-boundary"]),
    "L7.1.1": ("Thm. 7.5", ["thm:ch07-symanzik-allgrade-isotropy-witten-supertrace-and-optical-uv"]),
    "L7.1.3_SYMANZIK_ALL_GRADE_ISOTROPY_AND_CHIRAL_DIRAC_DECOUPLING": ("Thm. 7.5", ["thm:ch07-symanzik-allgrade-isotropy-witten-supertrace-and-optical-uv"]),
    "L7.1.4_TVOR_BZ_SUPERTRACE_AND_MOMENT_LAWS": ("Thm. 7.5", ["thm:ch07-symanzik-allgrade-isotropy-witten-supertrace-and-optical-uv"]),
    "L7.1.5_WITTEN_PAULI_LICHNEROWICZ_SUPERTRACE_AND_OPTICAL_GAP": ("Thm. 7.5", ["thm:ch07-symanzik-allgrade-isotropy-witten-supertrace-and-optical-uv"]),
    "L7.1.6_FORTY_FOUR_BAND_OPTICAL_UV_NONTHERMALIZATION_AND_3D_FLRW_GRAIN_COARSENING_CLOSURE": ("Thm. 7.5", ["thm:ch07-symanzik-allgrade-isotropy-witten-supertrace-and-optical-uv"]),
    "L4.4.3_TVOR_SO3_FOAM_LIV_NOGO_AND_1LOOP_SQED_RENORMALIZATION": ("Prop. 7.6", ["prop:ch07-continuous-time-foam-filter-and-multitick-os-nogo"]),
    "L4.4.6_3D_SUPERCELL_INTRACELL_12VORTOID_SHAMIR_AND_FLOQUET_LIV_NOGO": ("Prop. 7.6", ["prop:ch07-continuous-time-foam-filter-and-multitick-os-nogo"]),
    "L4.4.17a_NOGO_MULTI_TICK_SITE_OS_VIOLATION_AND_NAIVE_ECHO_PRODUCT_UNDERPREDICTION": ("Prop. 7.6", ["prop:ch07-continuous-time-foam-filter-and-multitick-os-nogo"]),
    "L4.4.2_B4_HYPEROCTAHEDRAL_AETHER_NULLITY_AND_CPS_LOCK": ("Thm. 7.7", ["thm:ch07-b4-24cell-aether-nullity-ctau-lock-and-am-selection"]),
    "L4.4.9a_OPEN_1LOOP_INTERSPECIES_LIV": ("Thm. 7.7", ["thm:ch07-b4-24cell-aether-nullity-ctau-lock-and-am-selection"]),
    "L4.4.4_FOUR_DIM_REGULATOR_PARETO_24CELL_LEAPFROG_AND_BOSONIC_CTAU_LOCK": ("Thm. 7.7", ["thm:ch07-b4-24cell-aether-nullity-ctau-lock-and-am-selection"]),
    "L4.4.5_ZERO_PROXY_DEWITT_CHIRAL_CTAU_UNIFICATION_5D_SHAMIR_OS_AND_OVERLAP_QED": ("Thm. 7.7", ["thm:ch07-b4-24cell-aether-nullity-ctau-lock-and-am-selection"]),
    "L4.4.7_STROBOSCOPIC_BREATHING_TICK_LS12_SHAMIR_B4_SPEED_LOCK_AND_SMOOTH_FILTER_NOGO": ("Thm. 7.7", ["thm:ch07-b4-24cell-aether-nullity-ctau-lock-and-am-selection"]),
    "L4.4.10_CONSERVATIVE_FLOQUET_NOGO_ZEROPROXY_OFFUNITY_CTAU_UNQUENCHED_B4_MC_AND_4AETHER_CLOSURE": ("Thm. 7.7", ["thm:ch07-b4-24cell-aether-nullity-ctau-lock-and-am-selection"]),
    "L4.4.11_FOUR_DIM_24CELL_ALEXANDER_MCTAGUE_SELECTION_DIMER_OS_CURVED_REDSHIFT_AND_LORENTZIAN_UNITARITY_CLOSURE": ("Thm. 7.7", ["thm:ch07-b4-24cell-aether-nullity-ctau-lock-and-am-selection"]),
    "L4.4.16_KMS_MODULAR_ANISOTROPY_NOGO_AND_4D_REFLECTION_POSITIVE_P1_COBORDISM_UNIFICATION_CLOSURE": ("Thm. 7.8", ["thm:ch07-4d-rp-cobordism-l440b-retirement-and-creutz-eb-symmetry"]),
    "L4.4.0b_EFT_DISCRETE_4D_B4_STROBOSCOPIC_SPACETIME_KINEMATICS_POSTULATE": ("Thm. 7.8", ["thm:ch07-4d-rp-cobordism-l440b-retirement-and-creutz-eb-symmetry"]),
    "L4.4.8_EUCLIDEAN_HYPERCUBIC_B4_ACTION_INVARIANCE_AND_CHADHA_NIELSEN_RG_LEMMA": ("Thm. 7.8", ["thm:ch07-4d-rp-cobordism-l440b-retirement-and-creutz-eb-symmetry"]),
    "L4.4.15_DUAL_UNITARY_LIGHTCONE_NOGO_EXACT_CREUTZ_CHARACTER_EB_SYMMETRY_AND_OS_MODULAR_BRIDGE_CLOSURE": ("Thm. 7.8", ["thm:ch07-4d-rp-cobordism-l440b-retirement-and-creutz-eb-symmetry"]),
    "L4.4.9_OPEN_BOOST_CPS": ("Thm. 7.8", ["thm:ch07-4d-rp-cobordism-l440b-retirement-and-creutz-eb-symmetry"]),
    "L4.4.12_RELATIONAL_PAGE_WOOTTERS_FINITE_CAPACITY_NYQUIST_STROBOSCOPIC_EQUIVALENCE_AND_QCA_FOLIATION_COMMUTATION": ("Thm. 7.9", ["thm:ch07-page-wootters-nyquist-sagnac-and-four-regulator-os"]),
    "L4.4.13_VACUUM_NYQUIST_CLOCK_PHASE_GAUGE_INVARIANCE_TICK_RATE_CONVEXITY_AND_INCOMMENSURATE_WARD_CLOSURE": ("Thm. 7.9", ["thm:ch07-page-wootters-nyquist-sagnac-and-four-regulator-os"]),
    "L4.4.14_SAGNAC_CLOCK_HOLONOMY_4D_VORTEX_CONFINEMENT_INTERACTING_CREUTZ_TRANSFER_AND_LOCAL_NYQUIST_CLOSURE": ("Thm. 7.9", ["thm:ch07-page-wootters-nyquist-sagnac-and-four-regulator-os"]),
    "L4.4.17_FOUR_REGULATOR_OS_UNIVERSALITY_EXTENSIVE_NYQUIST_AND_REDHEFFER_ECHO_CAVITY_CLOSURE": ("Thm. 7.9", ["thm:ch07-page-wootters-nyquist-sagnac-and-four-regulator-os"]),
    "L4.4.0_EFT": ("Thm. 7.10", ["thm:ch07-2d4star-fourth-moment-isotropy-and-sakharov-induced-tegr"]),
    "IMP.GR.SAKHAROV_HEAT_KERNEL": ("Thm. 7.10", ["thm:ch07-2d4star-fourth-moment-isotropy-and-sakharov-induced-tegr"]),
    "L4.4.18_SAKHAROV_2D4STAR_FOURTH_MOMENT_ISOTROPY_AND_UV_HEAT_KERNEL_HYPOTHESIS_DISCHARGE": ("Thm. 7.10", ["thm:ch07-2d4star-fourth-moment-isotropy-and-sakharov-induced-tegr"]),
    "L4.4.1": ("Thm. 7.10", ["thm:ch07-2d4star-fourth-moment-isotropy-and-sakharov-induced-tegr"]),
    # Chapter 8 (25/25 active nodes mapped to Thm. 8.1--Thm. 8.10 + App. H proofs)
    "L4.3.8_SCHWARZSCHILD_PLANE_AND_HILL_HORIZON_PINCHOFF": ("Thm. 8.1", ["thm:ch08-horizon-pinchoff-kerr-zamo-and-knds-zeroth-law"]),
    "L4.3.10_KERR_ZAMO_AND_RN_HORIZON_PINCHOFF": ("Thm. 8.1", ["thm:ch08-horizon-pinchoff-kerr-zamo-and-knds-zeroth-law"]),
    "L4.3.11_KNDS_ZEROTH_LAW_QUASILOCAL_MASS_AND_SPINDLE_CORE": ("Thm. 8.1", ["thm:ch08-horizon-pinchoff-kerr-zamo-and-knds-zeroth-law"]),
    "L7.3.1": ("Thm. 8.2", ["thm:ch08-gravitating-soliton-bvp-radial-pulsation-and-bssn-z4c-merger"]),
    "L7.3.2_RELATIVISTIC_RADIAL_PULSATION_AND_VOLKOV_PP_WAVE_CLOSURE": ("Thm. 8.2", ["thm:ch08-gravitating-soliton-bvp-radial-pulsation-and-bssn-z4c-merger"]),
    "L7.3.9_OPEN_LOVE_3D": ("Thm. 8.2", ["thm:ch08-gravitating-soliton-bvp-radial-pulsation-and-bssn-z4c-merger"]),
    "L7.3.19_CROSS_SECTOR_WAVEZONE_BSSN_Z4C_SEXTIC_MERGER_COVARIANT_SIMPLICIAL_SPECTRAL_FLOW_4D_CHIRAL_SMG_GPR_AND_TWOLOOP_TM_QED_BOX_UPGRADE_CLOSURE": ("Thm. 8.2", ["thm:ch08-gravitating-soliton-bvp-radial-pulsation-and-bssn-z4c-merger"]),
    "L7.3.19a_NOGO_UNDAMPED_BSSN_BARE_GHP_SIMPLICIAL_COLLAPSE_WEAK_YUKAWA_MIRROR_GAP_LOSS_AND_UNIMPROVED_WILSON_OA_MAGNETIC_CONTAMINATION_NOGO": ("Prop. 8.3", ["prop:ch08-undamped-bssn-boulware-lossless-mirror-and-naive-echo-nogo"]),
    "L7.3.14a_NOGO_NAIVE_PRODUCT_ECHO_UNDERPREDICTION_AND_CAVITY_BARRIER_BYPASS": ("Prop. 8.3", ["prop:ch08-undamped-bssn-boulware-lossless-mirror-and-naive-echo-nogo"]),
    "L7.3.20a_NOGO_STATIC_BOULWARE_HORIZON_STRESS_DIVERGENCE_AND_LOSSLESS_MIRROR_HAWKING_SHUTDOWN_NOGO": ("Prop. 8.3", ["prop:ch08-undamped-bssn-boulware-lossless-mirror-and-naive-echo-nogo"]),
    "L7.3.3_RELATIVISTIC_HINDERER_LOVE_BH_NULLITY_AND_STRETCHED_HORIZON_QNM_ECHOES": ("Thm. 8.4", ["thm:ch08-hinderer-love-nullity-iloveq-and-kerr-voronoi-port-stability"]),
    "L7.3.5_HARTLE_THORNE_ILOVEQ_AND_KERR_BOLTZMANN_SUPERRADIANT_STABILIZATION": ("Thm. 8.4", ["thm:ch08-hinderer-love-nullity-iloveq-and-kerr-voronoi-port-stability"]),
    "L7.3.6_S2_KERR_TEUKOLSKY_VORONOI_PORT_REFLECTIVITY_AND_UNITARY_PAGE_EVAPORATION": ("Thm. 8.4", ["thm:ch08-hinderer-love-nullity-iloveq-and-kerr-voronoi-port-stability"]),
    "L7.3.8_MICROSCOPIC_3D_VORONOI_DISPHENOID_SPIN2_REFLECTIVITY_COMPLEX_KERR_QNM_AND_ARBITRARY_N_PAGE_TURNOVER": ("Thm. 8.4", ["thm:ch08-hinderer-love-nullity-iloveq-and-kerr-voronoi-port-stability"]),
    "L7.3.14_FOUR_REGULATOR_OS_AND_REDHEFFER_KMS_VORONOI_ECHO_CAVITY_CLOSURE": ("Thm. 8.5", ["thm:ch08-redheffer-echo-cavity-and-dynamical-hawking-unruh-u06"]),
    "L7.3.20_DYNAMICAL_SEMICLASSICAL_HAWKING_EVAPORATION_UNRUH_BOGOLIUBOV_CURVED_TVOR_HADAMARD_STRESS_AND_GREYBODY_CLOSURE": ("Thm. 8.5", ["thm:ch08-redheffer-echo-cavity-and-dynamical-hawking-unruh-u06"]),
    "L7.3.4_RELATIVISTIC_BPS_SKYRME_TOV_FOLD_TURNING_POINT_PULSATION_AND_TIDAL_CURVE": ("Thm. 8.6", ["thm:ch08-bps-skyrme-css-tov-and-variable-cs2-chiral-sextic-eos"]),
    "L7.3.7_CHIRAL_PION_SEXTIC_L6_EOS_TOV_ILOVEQ_AND_CONFORMAL_TEGR_SOLITON_MERGER_BENCHMARK": ("Thm. 8.6", ["thm:ch08-bps-skyrme-css-tov-and-variable-cs2-chiral-sextic-eos"]),
    "L7.3.15a_NOGO_DUAL_SIGMA_HARTREE_FOCK_MISMATCH_AND_POLYNOMIAL_3NF_ACAUSALITY": ("Prop. 8.7", ["prop:ch08-nuclear-eos-pasta-and-seidov-nogo"]),
    "L7.3.18a_NOGO_UNPROJECTED_GMATRIX_RIGID_B1_JAMMING_AND_SPHERICAL_DROPLET_CRUST": ("Prop. 8.7", ["prop:ch08-nuclear-eos-pasta-and-seidov-nogo"]),
    "L7.3.22a_NOGO_FIXED_BETA_NT_COOLING_INVERSION_AND_UNPAIRED_SOFT_MIT_BAG_MAXWELL_SEIDOV_COLLAPSE_NOGO": ("Prop. 8.7", ["prop:ch08-nuclear-eos-pasta-and-seidov-nogo"]),
    "L7.3.12_BETHE_GOLDSTONE_GPRIME_ONE_THIRD_DERIVATION_POINT_RHF_OVERSTIFFENING_NOGO_AND_SKYRME_CORRELATED_RHF_NEUTRON_STAR_CLOSURE": ("Thm. 8.8", ["thm:ch08-bethe-goldstone-gprime-and-single-sigma-rhf-eos"]),
    "L7.3.15_SINGLE_SIGMA_RHF_VARIATIONAL_CONSISTENCY_AND_CALIBRATED_NUCLEAR_TOV_CLOSURE": ("Thm. 8.8", ["thm:ch08-bethe-goldstone-gprime-and-single-sigma-rhf-eos"]),
    "L7.3.18_SUPRANUCLEAR_DBHF_GMATRIX_3D_HALF_SKYRMION_CRYSTAL_AND_WIGNER_SEITZ_PASTA_EOS_CLOSURE": ("Thm. 8.9", ["thm:ch08-f10-dbhf-half-skyrmion-and-wigner-seitz-pasta-ns"]),
    "L7.3.22_QUENCHED_SU3_THERMAL_DECONFINEMENT_NATIVE_2D4STAR_TKEL_Z3_CENTER_TRANSITION_AND_QHC_CFL_CROSSOVER_CLOSURE": ("Thm. 8.10", ["thm:ch08-u02a-quenched-su3-deconfinement-and-qhc-cfl-cores"]),
    # Chapter 9 (46/46 active nodes mapped to Thm. 9.1--Thm. 9.11 + App. I proofs)
    "L5.1.1": ("Thm. 9.1", ["thm:ch09-dec-maxwell-zero-flat-band-and-tdel-duality"]),
    "L5.2.1_TVOR_NILPOTENCY": ("Thm. 9.1", ["thm:ch09-dec-maxwell-zero-flat-band-and-tdel-duality"]),
    "L5.2.2_TVOR_HODGE_ISO": ("Thm. 9.1", ["thm:ch09-dec-maxwell-zero-flat-band-and-tdel-duality"]),
    "L5.2.3_TVOR_CHI_ZERO": ("Thm. 9.1", ["thm:ch09-dec-maxwell-zero-flat-band-and-tdel-duality"]),
    "IMP.DEC.MAXWELL": ("Thm. 9.1", ["thm:ch09-dec-maxwell-zero-flat-band-and-tdel-duality"]),
    "L5.2.4": ("Thm. 9.1", ["thm:ch09-dec-maxwell-zero-flat-band-and-tdel-duality"]),
    "L5.2.5_NATIVE_DEC_MAXWELL_VARIATIONAL_CONVERSION": ("Thm. 9.1", ["thm:ch09-dec-maxwell-zero-flat-band-and-tdel-duality"]),
    "L5.2.6_DUAL_TDEL_SODALITE_MAXWELL_AND_ZERO_BIREFRINGENCE": ("Thm. 9.1", ["thm:ch09-dec-maxwell-zero-flat-band-and-tdel-duality"]),
    "L5.2.7_DUAL_ISOSPECTRALITY_SYMANZIK_YM_AND_WARD_PHOTON_MASS": ("Thm. 9.1", ["thm:ch09-dec-maxwell-zero-flat-band-and-tdel-duality"]),
    "L5.2.8_CONTINUUM_WHITNEY_NEDELEC_FEEC_SUPERTRACE_AND_BIREFRINGENCE_CONTRAST": ("Thm. 9.1", ["thm:ch09-dec-maxwell-zero-flat-band-and-tdel-duality"]),
    "L5.2.10_SYMANZIK_PHOTON_GLUON_ISOSPECTRALITY": ("Thm. 9.1", ["thm:ch09-dec-maxwell-zero-flat-band-and-tdel-duality"]),
    "L5.2.0_NOGO_GP_FLAT": ("Prop. 9.2", ["prop:ch09-incomplete-gp-flat-band-and-optical-nogo"]),
    "L6.3.5a_NOGO_CLASSICAL_POSITIVE_P_SHOT_NOISE_HOM_FIFTY_PERCENT_RWA_DCE_ZERO_AND_NON_SYMANZIK_BIREFRINGENCE_NOGO": ("Prop. 9.2", ["prop:ch09-incomplete-gp-flat-band-and-optical-nogo"]),
    "IMP.DEC.CATTERALL_BRAUNE_KD": ("Thm. 9.3", ["thm:ch09-kahler-dirac-doublet-gauged-landau-and-spin-gravity"]),
    "L6.0.0_UNIVERSAL_HBAR_AND_SOLITON_ACTION_HELICITY_LOCK": ("Thm. 9.3", ["thm:ch09-kahler-dirac-doublet-gauged-landau-and-spin-gravity"]),
    "L6.1.0_TVOR_DIRAC_DOUBLET": ("Thm. 9.3", ["thm:ch09-kahler-dirac-doublet-gauged-landau-and-spin-gravity"]),
    "L6.1.1_DIRAC_IN_ACTION": ("Thm. 9.3", ["thm:ch09-kahler-dirac-doublet-gauged-landau-and-spin-gravity"]),
    "L6.1.1_LEVI_CIVITA_SPIN": ("Thm. 9.3", ["thm:ch09-kahler-dirac-doublet-gauged-landau-and-spin-gravity"]),
    "L6.1.3_MATTER_FOUNDATIONS": ("Thm. 9.3", ["thm:ch09-kahler-dirac-doublet-gauged-landau-and-spin-gravity"]),
    "L6.1.4_NATIVE_GAUGED_TVOR_KD_LANDAU_CONVERSION": ("Thm. 9.3", ["thm:ch09-kahler-dirac-doublet-gauged-landau-and-spin-gravity"]),
    "L6.3.1_TVOR_DK_INDEX": ("Thm. 9.3", ["thm:ch09-kahler-dirac-doublet-gauged-landau-and-spin-gravity"]),
    "L6.3.2_CAUSAL_UNITARY_TVOR_SZEGEDY_AND_TROTTER_DIRAC_AUTOMATON": ("Thm. 9.4", ["thm:ch09-causal-unitary-automaton-and-3d-bksf-bosonization"]),
    "L6.3.3_OHD_BCC_SINGLE_TASTE_UNITARY_AUTOMATON_AND_3D_Z2_FLUX_LOOP_CAR": ("Thm. 9.4", ["thm:ch09-causal-unitary-automaton-and-3d-bksf-bosonization"]),
    "L6.3.4_TVOR_BULK_3D_NONPLANAR_Z2_BOSONIZATION_AND_2FORM_GAUGE_CLOSURE": ("Thm. 9.4", ["thm:ch09-causal-unitary-automaton-and-3d-bksf-bosonization"]),
    "L6.3.5_CV_QUANTUM_OPTICS_TVOR_SP2N_BOGOLIUBOV_SQUEEZED_VACUA_HOM_BUNCHING_AND_MOVING_COLLAR_DYNAMICAL_CASIMIR_CLOSURE": ("Thm. 9.5", ["thm:ch09-u09-cv-quantum-optics-hom-and-moving-collar-dce"]),
    "L6.0.2": ("Thm. 9.6", ["thm:ch09-u04-core-regular-dirac-coulomb-exotic-atoms-dhf-and-diving"]),
    "L6.1.2_CORE_REGULAR_DARWIN": ("Thm. 9.6", ["thm:ch09-u04-core-regular-dirac-coulomb-exotic-atoms-dhf-and-diving"]),
    "L6.4.13_CORE_REGULAR_DIRAC_COULOMB_KAMCHATNOV_HOPF_EXOTIC_ATOMS_CLOSED_SHELL_DHF_AND_SUPERCRITICAL_Z173_DIVING_CLOSURE": ("Thm. 9.6", ["thm:ch09-u04-core-regular-dirac-coulomb-exotic-atoms-dhf-and-diving"]),
    "L6.4.13a_NOGO_POINT_COULOMB_Z137_IMAGINARY_RADIAL_COLLAPSE_AND_NAIVE_HARTREE_SELF_INTERACTION_LEGACY_RADIUS_NOGO": ("Prop. 9.7", ["prop:ch09-point-coulomb-hartree-and-weak-eh-nogo"]),
    "L6.4.14a_NOGO_WEAK_FIELD_QUARTIC_EH_SUPERCRITICAL_BLOWUP_ZERO_IMAGINARY_SCHWINGER_BORN_INFELD_ZERO_BIREFRINGENCE_AND_WILSON_LLL_BIAS_NOGO": ("Prop. 9.7", ["prop:ch09-point-coulomb-hartree-and-weak-eh-nogo"]),
    "L6.4.4_NATIVE_TVOR_LATTICE_1LOOP_QED_BETA_AND_SCHWINGER_EH": ("Thm. 9.8", ["thm:ch09-u12-nonperturbative-strong-field-qed-schwinger-and-magnetars"]),
    "L6.4.5_TVOR_ABJ_CHIRAL_ANOMALY_SPECTRAL_FLOW_AND_GYRATON_BERRY_PHASE": ("Thm. 9.8", ["thm:ch09-u12-nonperturbative-strong-field-qed-schwinger-and-magnetars"]),
    "L6.4.14_NONPERTURBATIVE_STRONG_FIELD_QED_SCHWINGER_INSTANTON_OVERLAP_LANDAU_LLL_ALL_ORDERS_BIREFRINGENCE_AND_PHOTON_SPLITTING_CLOSURE": ("Thm. 9.8", ["thm:ch09-u12-nonperturbative-strong-field-qed-schwinger-and-magnetars"]),
    "L6.4.8_NATIVE_2LOOP_LATTICE_QED_WARD_AND_B4_SPEED_LOCK": ("Thm. 9.9", ["thm:ch09-native-twisted-mass-2loop-ward-f12-and-ps-landau-shield"]),
    "L6.4.9_CONTINUUM_SHAMIR_2LOOP_4LOOP_QED_LANDAU_SHIELD_AND_ROTOR_POLARIZABILITY": ("Thm. 9.9", ["thm:ch09-native-twisted-mass-2loop-ward-f12-and-ps-landau-shield"]),
    "L6.4.11_NATIVE_TWISTED_MASS_MAGNETIC_VERTEX_2LOOP_WARD_AND_3X3_PS_RG_CLOSURE": ("Thm. 9.9", ["thm:ch09-native-twisted-mass-2loop-ward-f12-and-ps-landau-shield"]),
    "L6.4.0_EFT_COV_RENORM": ("Thm. 9.10", ["thm:ch09-governed-multiloop-qed-tmr-hvp-hlbl-and-lamb-eft"]),
    "IMP.QED.1LOOP": ("Thm. 9.10", ["thm:ch09-governed-multiloop-qed-tmr-hvp-hlbl-and-lamb-eft"]),
    "L6.4.2_CORE_BOUND_CHECK": ("Thm. 9.10", ["thm:ch09-governed-multiloop-qed-tmr-hvp-hlbl-and-lamb-eft"]),
    "L6.4.3_NATIVE_1LOOP_QED_AND_QUADRUPOLE_CLOSURE": ("Thm. 9.10", ["thm:ch09-governed-multiloop-qed-tmr-hvp-hlbl-and-lamb-eft"]),
    "L6.4.6_TWO_LOOP_QED_EFT_BENCHMARK_AND_BRODSKY_DE_RAFAEL_QUADRATURE": ("Thm. 9.10", ["thm:ch09-governed-multiloop-qed-tmr-hvp-hlbl-and-lamb-eft"]),
    "L6.4.7_DISPERSIVE_HVP_GOUNARIS_SAKURAI_AND_WZW_PION_POLE_HLBL_BENCHMARK": ("Thm. 9.10", ["thm:ch09-governed-multiloop-qed-tmr-hvp-hlbl-and-lamb-eft"]),
    "L6.4.10_SKYRME_KSRF_HLS_DISPERSIVE_HVP_HLBL_AND_4LOOP_QED_EFT_CLOSURE": ("Thm. 9.10", ["thm:ch09-governed-multiloop-qed-tmr-hvp-hlbl-and-lamb-eft"]),
    "IMP.QED.SOMMERFIELD_LAPORTA_MULTILOOP_AND_EGS_LAMB": ("Thm. 9.10", ["thm:ch09-governed-multiloop-qed-tmr-hvp-hlbl-and-lamb-eft"]),
    "L6.9.2_OPEN_2LOOP_QED": ("Thm. 9.10", ["thm:ch09-governed-multiloop-qed-tmr-hvp-hlbl-and-lamb-eft"]),
    "L6.4.12_FINITE_VOLUME_UNQUENCHED_LATTICE_QED_ENTIRETY_PLANCK_SYMANZIK_BOUND_AND_MASSLESS_DYSON_NOGO": ("Thm. 9.11", ["thm:ch09-finite-dk-unquenched-qed-entirety-and-massless-dyson-nogo"]),
    # Chapter 10 (19/19 active nodes mapped to Thm. 10.1--Prop. 10.10 + App. J proofs)
    "L5.1.2_BIPARTITE_STRONG_CP_ZERO_AND_ANOMALY_KAPPA_CW_LOCK": ("Thm. 10.1", ["thm:ch10-bipartite-gv-strong-cp-anomaly-lock-and-dual-kelvin-su3"]),
    "L5.3.5_DUAL_KELVIN_SU3_STRONG_COUPLING_AREA_LAW_CASIMIR_AND_Y_JUNCTION": ("Thm. 10.1", ["thm:ch10-bipartite-gv-strong-cp-anomaly-lock-and-dual-kelvin-su3"]),
    "IMP.QFT.OSTERWALDER_SEILER_STRONG_COUPLING_SU3_MASS_GAP": ("Thm. 10.1", ["thm:ch10-bipartite-gv-strong-cp-anomaly-lock-and-dual-kelvin-su3"]),
    "L6.1.6_PATI_SALAM_SHAMIR_DW_AND_OVERLAP_GINSPARG_WILSON": ("Thm. 10.2", ["thm:ch10-oh-fiber-weyl-automorphism-pati-salam-shamir-and-overlap-gw"]),
    "L5.3.2_OH_FIBER_WEYL_AUTOMORPHISM_BILINEAR_NOGO_AND_QUARTIC_SMG": ("Thm. 10.2", ["thm:ch10-oh-fiber-weyl-automorphism-pati-salam-shamir-and-overlap-gw"]),
    "L5.3.3_OH_2SITE_SMG_REAL_KD_5D_DOMAIN_WALL_AND_DOUBLE_COVER_NOGO": ("Prop. 10.3", ["prop:ch10-linear-oh-double-cover-nogo-and-single-taste-ohd-bcc"]),
    "L5.3.4_OHD_DOUBLE_COVER_BCC_SINGLE_TASTE_CHIRAL_DOMAIN_WALL_AND_UEHLING_LOCK": ("Prop. 10.3", ["prop:ch10-linear-oh-double-cover-nogo-and-single-taste-ohd-bcc"]),
    "L5.3.6_WITTEN_SU2_GLOBAL_ANOMALY_QUARK_LEPTON_LOCK_AND_CUSTODIAL_RHO_IDENTITY": ("Thm. 10.4", ["thm:ch10-witten-su2-global-anomaly-4d-instanton-flow-and-spin32-decoupling"]),
    "L5.3.7_FOUR_DIM_LATTICE_SU2_INSTANTON_LOOP_AND_REALSPACE_PFAFFIAN_FLOW": ("Thm. 10.4", ["thm:ch10-witten-su2-global-anomaly-4d-instanton-flow-and-spin32-decoupling"]),
    "L6.1.7_TVOR_AND_OHD_BCC_FUNDAMENTAL_SPIN32_NULLITY_AND_ROTOR_CAUSALITY": ("Thm. 10.4", ["thm:ch10-witten-su2-global-anomaly-4d-instanton-flow-and-spin32-decoupling"]),
    "L6.1.8_RARITA_SCHWINGER_GAUGE_INVARIANT_SPIN32_DECOUPLING_AND_MINIMAL_NOGO": ("Thm. 10.4", ["thm:ch10-witten-su2-global-anomaly-4d-instanton-flow-and-spin32-decoupling"]),
    "L5.3.8_SPIN10_MAJORANA_YUKAWA_2O_ALGEBRA_4SITE_SMG_AND_SHAMIR_WALL_DECOUPLING": ("Thm. 10.5", ["thm:ch10-spin10-16weyl-unquenched-smg-pfaffian-gpr-and-f12-block-c"]),
    "L5.3.9_UNQUENCHED_CHIRAL_SMG_PFAFFIAN_PHASE_GPR_COMPOSITE_MIRROR_AND_PMS_SHAMIR_CLOSURE": ("Thm. 10.5", ["thm:ch10-spin10-16weyl-unquenched-smg-pfaffian-gpr-and-f12-block-c"]),
    "L5.3.10_COMPACT_SMG_FINITE_VOLUME_MEASURE_ENTIRETY_ALL_ANOMALY_CLOSURE_AND_OVERLAP_TOPOLOGICAL_PHASE_NOGO": ("Thm. 10.6", ["thm:ch10-compact-smg-entirety-all-anomalies-overlap-nogo-and-open-fiber-boundary"]),
    "L5.3.1_OPEN_CHIRAL_SMG_INTERNAL_FIBER": ("Thm. 10.6", ["thm:ch10-compact-smg-entirety-all-anomalies-overlap-nogo-and-open-fiber-boundary"]),
    "L5.2.26_OPEN_CHAIN_STRONG_CP_INVARIANCE_LIGHT_QUARK_RATIO_AND_SPONTANEOUS_COGENESIS_CP_SIGN_CLOSURE": ("Thm. 10.7", ["thm:ch10-open-chain-strong-cp-invariance-and-spontaneous-cogenesis-cp-sign"]),
    "L5.2.26a_NOGO_STRICT_FIVE_ZERO_HALL_RASIN_VUB_CEILING_AND_UNITARY_SEESAW_LEPTOGENESIS_VANISHING": ("Prop. 10.8", ["prop:ch10-five-zero-hall-rasin-vub-and-unitary-seesaw-leptogenesis-nogo"]),
    "L6.4.15_DISCRETE_CPT_2D4STAR_OHD_LATTICE_ALGEBRA_CHIRAL_SHAMIR_ISOMETRY_FURRY_WARD_AND_ANTIMATTER_ALPHA_BASE_ALPHAG_WEP_CLOSURE": ("Thm. 10.9", ["thm:ch10-u14-discrete-cpt-lattice-algebra-furry-ward-and-antimatter-wep"]),
    "L6.4.15a_NOGO_KOSTELECKY_AXIAL_TORSION_CPT_HYDROGEN_SPLITTING_SO3_ONLY_PROCRUSTES_ANTIMATTER_OVERROTATION_AND_MORRISON_VECTOR_FIFTH_FORCE_ANTIGRAVITY_NOGO": ("Prop. 10.10", ["prop:ch10-u14-kostelecky-torsion-so3-procrustes-and-morrison-antigravity-nogo"]),
    # --- Ch. 11: Composite Higgs (MCHM5), 12-fermion flavor, seesaw/MSW neutrinos, & nuclei (40 active nodes) ---
    "L5.2.11_AB_INITIO_CELLULAR_ALPHA_EM_CHIRAL_SINGLE_TASTE_PATI_SALAM_SPHALERON_AND_PROTON_STABILITY_CLOSURE": ("Thm. 11.1", ["thm:ch11-ab-initio-alpha-em-2d4star-msbar-and-dim-transmutation"]),
    "L5.2.12_FOUR_DIM_LATTICE_MSBAR_MATCHING_NONSUSY_DESERT_NOGO_CELLULAR_YUKAWA_OVERLAP_AND_KM_SPHALERON_CLOSURE": ("Thm. 11.1", ["thm:ch11-ab-initio-alpha-em-2d4star-msbar-and-dim-transmutation"]),
    "L5.2.13_NATIVE_4D_OHD_BCC_FERMION_MSBAR_MATCHING_AND_TVOR_4D_WATSON_TADPOLE_CLOSURE": ("Thm. 11.1", ["thm:ch11-ab-initio-alpha-em-2d4star-msbar-and-dim-transmutation"]),
    "L5.2.14_NATIVE_2D4STAR_PURE_GAUGE_TADPOLE_LS12_SHAMIR_MSBAR_MATCHING_AND_TRACE_BRANCHING_CLOSURE": ("Thm. 11.1", ["thm:ch11-ab-initio-alpha-em-2d4star-msbar-and-dim-transmutation"]),
    "L5.2.15_TRIAXIAL_3GEN_COMPOSITE_SPLIT_SPECTRUM_SHAMIR_YUKAWA_NOGO_AND_DIMENSIONAL_TRANSMUTATION_CLOSURE": ("Thm. 11.1", ["thm:ch11-ab-initio-alpha-em-2d4star-msbar-and-dim-transmutation"]),
    "L5.2.16_ISOTROPIC_2D4STAR_QUARTIC_DISPERSION_BUBBLE_MATCHING_D6_PATI_SALAM_HIERARCHY_AND_S9_PNGB_FLATNESS_CLOSURE": ("Thm. 11.1", ["thm:ch11-ab-initio-alpha-em-2d4star-msbar-and-dim-transmutation"]),
    "L5.2.17_ONSHELL_NONABELIAN_2D4STAR_SYMANZIK_RHOMBUS_MATCHING_SU4_TRANSMUTATION_AND_PORTAL_NOGOS": ("Thm. 11.1", ["thm:ch11-ab-initio-alpha-em-2d4star-msbar-and-dim-transmutation"]),
    "L5.2.18_NONPERTURBATIVE_2D4STAR_SU2_MC_OPTICAL_LANDAU_NOGO_IRFREE_CW_HIERARCHY_AND_SO5_LR_NOGO": ("Thm. 11.2", ["thm:ch11-3site-mchm5-wsr-ewsb-ksrf-and-riccati-midpoint"]),
    "L5.2.19_IRFREE_RICCATI_BHL_STALLING_NOGO_BIPARTITE_PHIS9_TWIN_NOGO_AND_OVERRELAXED_2LOOP_SU2_MC_CLOSURE": ("Thm. 11.2", ["thm:ch11-3site-mchm5-wsr-ewsb-ksrf-and-riccati-midpoint"]),
    "L5.2.20_SU4_CARTAN_ROOT_QUARTIC_BOUNDARY_3SITE_BIPARTITE_SO5_COLLECTIVE_TOP_AND_2VOL_2D4STAR_SU2_MC_CLOSURE": ("Thm. 11.2", ["thm:ch11-3site-mchm5-wsr-ewsb-ksrf-and-riccati-midpoint"]),
    "L5.2.21_SU4_CABIBBO_MARINARI_2D4STAR_MC_OH_DELTAR_ALIGNMENT_FIERZ_PORTAL_AND_3SITE_WSR_DYNAMICAL_EWSB_CLOSURE": ("Thm. 11.2", ["thm:ch11-3site-mchm5-wsr-ewsb-ksrf-and-riccati-midpoint"]),
    "L5.2.22_THREE_SITE_WSR_OPE_KSRF_OBLIQUE_S_TWOSTAGE_FIERZ_RG_AND_PENDLETON_ROSS_SO5_SPLITTING_CLOSURE": ("Thm. 11.2", ["thm:ch11-3site-mchm5-wsr-ewsb-ksrf-and-riccati-midpoint"]),
    "L5.2.25_TRUE_MIDPOINT_RICCATI_FEW_RECONCILIATION_AND_COLOR_SINGLET_UP_QUARK_2LOOP_QCD_CLOSURE": ("Thm. 11.2", ["thm:ch11-3site-mchm5-wsr-ewsb-ksrf-and-riccati-midpoint"]),
    "L5.2.25a_NOGO_FOURTH_POWER_RICCATI_FEW_BAND_AND_UNNORMALIZED_UP_QUARK_OVERSHOOT": ("Thm. 11.2", ["thm:ch11-3site-mchm5-wsr-ewsb-ksrf-and-riccati-midpoint"]),
    "L5.2.27_QUENCHED_4D_SU4_2D4STAR_SYMANZIK_WILSON_FLOW_STRING_TENSION_CHITOP_AND_MESON_SPECTROSCOPY_CLOSURE": ("Thm. 11.3", ["thm:ch11-f07-quenched-4d-su4-wilson-flow-chitop-and-mesons"]),
    "L5.2.27a_NOGO_UNCOOLED_DISLOCATION_BETA16_TOPOLOGICAL_FREEZING_AND_SINGLE_SPECIES_QHOPFION_COLEMAN_INSTABILITY": ("Thm. 11.3", ["thm:ch11-f07-quenched-4d-su4-wilson-flow-chitop-and-mesons"]),
    "L5.2.28_CUSTODIAL_PLR_MCHM5_PARTIAL_COMPOSITENESS_FCNC_BARR_ZEE_EDM_GLOBAL_EWPO_AND_LOW_Q2_WEAK_MIXING_CLOSURE": ("Thm. 11.4", ["thm:ch11-u01-u10-custodial-plr-mchm5-fcnc-edm-ewpo-and-lowq2"]),
    "L5.2.28a_NOGO_ANARCHIC_PARTIAL_COMPOSITENESS_KAON_EDM_BREACH_AND_UNCUSTODIAL_MCHM4_ZBB_T_PARAMETER_NOGO": ("Thm. 11.4", ["thm:ch11-u01-u10-custodial-plr-mchm5-fcnc-edm-ewpo-and-lowq2"]),
    "L5.2.29_COMPOSITE_MCHM5_DAISY_RESUMMED_EW_CROSSOVER_SPHALERON_COGENESIS_PRESERVATION_O3_BOUNCE_AND_LISA_DECIGO_GW_CLOSURE": ("Thm. 11.5", ["thm:ch11-u05-daisy-ew-crossover-sphaleron-o3-bounce-and-lisa-gw"]),
    "L5.2.29a_NOGO_MINIMAL_MCHM5_EWBG_CROSSOVER_WASHOUT_NON_DAISY_CUBIC_INFLATION_AND_OVERCOOLED_COMPOSITE_TRAPPING_NOGO": ("Thm. 11.5", ["thm:ch11-u05-daisy-ew-crossover-sphaleron-o3-bounce-and-lisa-gw"]),
    "L7.3.10_TM1_BEVEL_OCTANT_CP_SUM_RULE_MCHM5_MUON_DIPOLE_DECOUPLING_CAUSAL_L6_TOV_SCALING_AND_KERR_DISPHENOID_ECHO_CLOSURE": ("Thm. 11.6", ["thm:ch11-unified-pq-pl-flavor-georgi-jarlskog-and-tm1-seesaw"]),
    "L7.3.11_WZW_KSRF_DIRAC_RMF_HUGENHOLTZ_VAN_HOVE_NUCLEAR_EOS_AND_OH_TRIAXIAL_TM1_KOIDE_SEESAW_HIERARCHY_CLOSURE": ("Thm. 11.6", ["thm:ch11-unified-pq-pl-flavor-georgi-jarlskog-and-tm1-seesaw"]),
    "L5.2.23_COMPOSITE_PATI_SALAM_MAJORANA_SEESAW_UNIFIED_BEVEL_CP_SELECTION_AND_T15_GEORGI_JARLSKOG_3GEN_RG_CLOSURE": ("Thm. 11.6", ["thm:ch11-unified-pq-pl-flavor-georgi-jarlskog-and-tm1-seesaw"]),
    "L5.2.24_UNIFIED_PATI_SALAM_PQ_PL_BASIS_ALIGNMENT_HYPERCHARGE_BOTTOM_TAU_AND_SEQUENTIAL_SEESAW_RG_CLOSURE": ("Thm. 11.6", ["thm:ch11-unified-pq-pl-flavor-georgi-jarlskog-and-tm1-seesaw"]),
    "L5.2.30_MATTER_ENHANCED_MSW_SOLAR_TERRESTRIAL_RESONANCE_PREM_3FLAVOR_EVOLUTION_AND_COMPOSITE_PATI_SALAM_NSI_CLOSURE": ("Thm. 11.7", ["thm:ch11-u13-msw-solar-prem-day-night-dune-and-composite-nsi"]),
    "L5.2.30a_NOGO_VACUUM_ONLY_FLAT_SOLAR_SURVIVAL_INVERTED_ORDERING_DUNE_ASYMMETRY_FLIP_AND_UNSUPPRESSED_TEV_LEPTOQUARK_LMA_DARK_NSI_NOGO": ("Thm. 11.7", ["thm:ch11-u13-msw-solar-prem-day-night-dune-and-composite-nsi"]),
    "L3.2.4_LIGHT_NUCLEAR_MAGIC_FR_HELICITY_AND_COULOMB_SPLITTING": ("Thm. 11.8", ["thm:ch11-light-nuclei-clusters-saito-ocm-and-f09-a7-rgm-bbn"]),
    "L3.2.5_ALPHA_CLUSTER_NUCLEI_7LI_8BE_AND_12C_HOYLE_ROTOR": ("Thm. 11.8", ["thm:ch11-light-nuclei-clusters-saito-ocm-and-f09-a7-rgm-bbn"]),
    "L7.3.13_NLO_OPE_RHO_QUARTET_TENSOR_A7_CLUSTER_FOLDING_RADIAL_E1_CAPTURE_AND_COUPLED_IRK4_BBN_CLOSURE": ("Thm. 11.8", ["thm:ch11-light-nuclei-clusters-saito-ocm-and-f09-a7-rgm-bbn"]),
    "L7.3.16_NONLOCAL_SAITO_OCM_PAULI_PROJECTION_FUJITA_MIYAZAWA_3NF_SO_AND_VPFT_RATE_BBN_CLOSURE": ("Thm. 11.8", ["thm:ch11-light-nuclei-clusters-saito-ocm-and-f09-a7-rgm-bbn"]),
    "L7.3.16a_NOGO_LOCAL_TF_NODELESS_ANC_STARVATION_AND_2N_ANTITENSOR_SO_COMPRESSION": ("Thm. 11.8", ["thm:ch11-light-nuclei-clusters-saito-ocm-and-f09-a7-rgm-bbn"]),
    "L7.3.17_NONLOCAL_SEVEN_NUCLEON_SLATER_RGM_GCM_EXCHANGE_6D_FUJITA_MIYAZAWA_2PI_3NF_PERIPHERAL_ANC_S34_AND_IRK4_BBN_CLOSURE": ("Thm. 11.8", ["thm:ch11-light-nuclei-clusters-saito-ocm-and-f09-a7-rgm-bbn"]),
    "L7.3.17a_NOGO_PARITY_BLIND_LOCAL_KNOCKON_2S_INTRUDER_RESONANCE_UNSCREENED_YUKAWA_FOCK_COLLAPSE_AND_2N_ONLY_SO_COMPRESSION": ("Thm. 11.8", ["thm:ch11-light-nuclei-clusters-saito-ocm-and-f09-a7-rgm-bbn"]),
    "L7.3.21_MEDIUM_HEAVY_NUCLEAR_SPHERICAL_RHB_DIRAC_MAGIC_SHELLS_BOGOLIUBOV_DRIP_LINE_AND_PN_QRPA_RPROCESS_CLOSURE": ("Thm. 11.9", ["thm:ch11-u11-spherical-dd-rhb-magic-shells-pairing-and-pn-qrpa"]),
    "L7.3.21a_NOGO_CENTRAL_NO_SPIN_ORBIT_MAGIC_SHELL_COLLAPSE_UNPAIRED_HARTREE_STAGGERING_NULLITY_AND_UNCORRELATED_GTGR_RPROCESS_NOGO": ("Thm. 11.9", ["thm:ch11-u11-spherical-dd-rhb-magic-shells-pairing-and-pn-qrpa"]),
    "L5.2.0b_EFT_SPLIT_MULTIPLET_UV_THRESHOLD_AND_ELECTROWEAK_HIGGS_SECTOR_POSTULATE": ("Thm. 11.10", ["thm:ch11-governed-eft-bridge-pdg-dictionary-and-dimensional-confrontation"]),
    "L5.2.9_OPEN_ALPHA_EM": ("Thm. 11.10", ["thm:ch11-governed-eft-bridge-pdg-dictionary-and-dimensional-confrontation"]),
    "IMP.EW_FLAVOR.PDG_ELECTROWEAK_THOMSON_VP_AND_FLAVOR_BENCHMARKS": ("Thm. 11.10", ["thm:ch11-governed-eft-bridge-pdg-dictionary-and-dimensional-confrontation"]),
    "L5.2.24b_EFT_DIMENSIONAL_EW_FLAVOR_AND_SEESAW_CONFRONTATION": ("Thm. 11.10", ["thm:ch11-governed-eft-bridge-pdg-dictionary-and-dimensional-confrontation"]),
    "L7.3.13b_EFT_SATURATION_CALIBRATED_RHF_EOS_ECHO_AND_A7_BBN_CONFRONTATION": ("Thm. 11.10", ["thm:ch11-governed-eft-bridge-pdg-dictionary-and-dimensional-confrontation"]),
    # Ch. 12 (26 active DAG nodes, Thm. 12.1 - Thm. 12.8)
    "L8.1.0_NOGO_DILUTION": ("Thm. 12.1", ["thm:ch12-curved-flrw-trichotomy-eos-hierarchy-and-fluid-penrose"]),
    "L8.1.1": ("Thm. 12.1", ["thm:ch12-curved-flrw-trichotomy-eos-hierarchy-and-fluid-penrose"]),
    "L8.1.2_CURVED_FLRW_TRICHOTOMY_CLOSURE": ("Thm. 12.1", ["thm:ch12-curved-flrw-trichotomy-eos-hierarchy-and-fluid-penrose"]),
    "L8.1.3_CURVED_FLRW_EOS_HIERARCHY_AND_KNDS_THERMAL_HORIZON": ("Thm. 12.1", ["thm:ch12-curved-flrw-trichotomy-eos-hierarchy-and-fluid-penrose"]),
    "EXP.COSMO.FLUID_TRIPLE_WEYL_PENROSE": ("Thm. 12.1", ["thm:ch12-curved-flrw-trichotomy-eos-hierarchy-and-fluid-penrose"]),
    "EXP.COSMO.NOGO_LEDGER_10": ("Thm. 12.1", ["thm:ch12-curved-flrw-trichotomy-eos-hierarchy-and-fluid-penrose"]),
    "L8.1.29_PRECRYSTALLIZATION_DISORDERED_PLENUM_CURVED_NEC_BOUNCE_3D_NS_MADELUNG_TURBULENT_WASHOUT_AND_STAROBINSKY_FNL_CLOSURE": ("Thm. 12.2", ["thm:ch12-u07-precrystallization-curved-nec-bounce-turbulent-washout-and-fnl"]),
    "L8.1.29a_NOGO_FLAT_NEC_BOUNCE_IMPOSSIBILITY_SUPERCRITICAL_SHEAR_BKL_CRUNCH_AND_UNWASHED_TURBULENT_CURVATON_FNL_BREACH_NOGO": ("Thm. 12.2", ["thm:ch12-u07-precrystallization-curved-nec-bounce-turbulent-washout-and-fnl"]),
    "L8.1.26_NONPERTURBATIVE_3D_WEYL_CRYSTALLIZATION_PREHEATING_SYMPLECTIC_RADIATION_KIBBLE_ZUREK_GRAINWALL_HOMOGENIZATION_ZERO_PROXY_DRESSING_AND_NS_MADELUNG_COARSENING_CLOSURE": ("Thm. 12.3", ["thm:ch12-f08-3d-weyl-preheating-symplectic-radiation-kz-homogenization-and-coarsening"]),
    "L8.1.26a_NOGO_UNPINNED_REVERSIBLE_SCALAR_PREHEATING_KINATION_SPOILING_AND_BARE_NODAL_TOROIDAL_CAUSTIC_DIVERGENCE": ("Thm. 12.3", ["thm:ch12-f08-3d-weyl-preheating-symplectic-radiation-kz-homogenization-and-coarsening"]),
    "L8.1.5_KR_STIFF_BBN_DILUTION_HOPFION_UNWINDING_RELIC_BOUND_AND_A7_WILDERMUTH_BBN": ("Thm. 12.4", ["thm:ch12-kr-stiff-kination-starobinsky-ns-bogoliubov-preheating-and-bbn-dilution"]),
    "L8.1.11_KALB_RAMOND_KINATION_STAROBINSKY_NS_SHIFT_NONSUSY_4FORM_NEC_THAWING_BOUND_AND_POLYCRYSTAL_BIREFRINGENCE_CLOSURE": ("Thm. 12.4", ["thm:ch12-kr-stiff-kination-starobinsky-ns-bogoliubov-preheating-and-bbn-dilution"]),
    "L8.1.16_WEYL_KR_CRYSTALLIZATION_BOGOLIUBOV_KINATION_ONSET_ALL_K_DECONSTRUCTED_QHOPFION_SCREENING_AND_4FORM_SEESAW_CHARGE_CLOSURE": ("Thm. 12.4", ["thm:ch12-kr-stiff-kination-starobinsky-ns-bogoliubov-preheating-and-bbn-dilution"]),
    "L8.1.6_ISOROTATING_QHOPFION_CAP_STABILIZATION_AND_SINGLE_PLANE_INERTIA_NOGOS": ("Thm. 12.5", ["thm:ch12-isorotating-qhopfion-stabilization-3d-pde-and-bipartite-cogenesis"]),
    "L8.1.7_UNCONSTRAINED_3D_QHOPFION_PDE_AND_RELATIVISTIC_BOLTZMANN_NBODY_SHEAR_CLOSURE": ("Thm. 12.5", ["thm:ch12-isorotating-qhopfion-stabilization-3d-pde-and-bipartite-cogenesis"]),
    "L8.1.8_BIPARTITE_QHOPFION_COGENESIS_IRK4_BBN_AND_2D_AXISYMMETRIC_SPARC_EFT_BENCHMARK": ("Thm. 12.5", ["thm:ch12-isorotating-qhopfion-stabilization-3d-pde-and-bipartite-cogenesis"]),
    "L8.1.9_DIMENSIONLESS_QHOPFION_COLEMAN_BIFURCATION_3D_PDE_MULTIPOLE_BOLTZMANN_AND_3D_PM_VOID_CLOSURE": ("Thm. 12.5", ["thm:ch12-isorotating-qhopfion-stabilization-3d-pde-and-bipartite-cogenesis"]),
    "L0.4.4_FOUR_FORM_STEP_RELAXATION_CDL_QUENCHING_AND_HORIZON_ICE_ENTROPY": ("Thm. 12.6", ["thm:ch12-four-form-cdl-bousso-polchinski-ostrogradsky-and-kinetic-umklapp-nec"]),
    "L0.4.6_MULTIFLUX_DIOPHANTINE_4FORM_BOUND_AND_LOW_RANK_LANDSCAPE_NOGO": ("Thm. 12.6", ["thm:ch12-four-form-cdl-bousso-polchinski-ostrogradsky-and-kinetic-umklapp-nec"]),
    "L0.4.7_OSTROGRADSKY_4FORM_GHOST_NOGO_ISRAEL_STEWART_DISSIPATION_AND_VISCOUS_NS_NEC": ("Thm. 12.6", ["thm:ch12-four-form-cdl-bousso-polchinski-ostrogradsky-and-kinetic-umklapp-nec"]),
    "L0.4.8_KINETIC_BOLTZMANN_BGK_IS_AND_3GRID_NONBELTRAMI_NS_NEC": ("Thm. 12.6", ["thm:ch12-four-form-cdl-bousso-polchinski-ostrogradsky-and-kinetic-umklapp-nec"]),
    "L0.4.10_ANISOTROPIC_44BAND_BZ_UMKLAPP_TAU_R_AND_MOVING_SEAM_COLLAR_FSI_NEC_CLOSURE": ("Thm. 12.6", ["thm:ch12-four-form-cdl-bousso-polchinski-ostrogradsky-and-kinetic-umklapp-nec"]),
    "L0.4.9_OPEN": ("Thm. 12.6", ["thm:ch12-four-form-cdl-bousso-polchinski-ostrogradsky-and-kinetic-umklapp-nec"]),
    "L8.1.17_FOUR_FORM_WITTEN_VENEZIANO_PORTAL_GRAIN_WALL_KINETIC_JEANS_ODE_AND_YUKAWA_SEAM_COMPLIANCE_SCREENING_CLOSURE": ("Thm. 12.7", ["thm:ch12-witten-veneziano-four-form-portal-and-grainwall-kinetic-relaxation"]),
    "L8.1.22_FRUSTRATED_PI_FOUR_FORM_GROUND_STATE_KUBO_CLUSTER_DECOHERENCE_AND_DELTA_R_HARVEY_TURNER_COGENESIS_CLOSURE": ("Thm. 12.8", ["thm:ch12-frustrated-pi-four-form-kubo-cluster-and-delta-r-harvey-turner-cogenesis"]),
    "L8.1.22a_NOGO_THETA_ZERO_FOUR_FORM_SCHWINGER_DECAY_AND_UNASSISTED_BARYONIC_SPHALERON_DARK_MATTER_OVERCLOSURE": ("Thm. 12.8", ["thm:ch12-frustrated-pi-four-form-kubo-cluster-and-delta-r-harvey-turner-cogenesis"]),
    # Ch. 13 (25 active DAG nodes, Thm. 13.1 - Thm. 13.8)
    "L8.1.4_BUCHERT_3D_VOID_AVERAGING_SACHS_FOCUSING_NOGO_AND_RAYTRACING_CONVERGENCE": ("Thm. 13.1", ["thm:ch13-buchert-void-averaging-aqual-efe-and-bec-screening"]),
    "L8.1.10_DIMENSIONLESS_CORED_CONDENSATE_HALO_SCALE_SEPARATION_AND_AQUAL_SCREENING_CLOSURE": ("Thm. 13.1", ["thm:ch13-buchert-void-averaging-aqual-efe-and-bec-screening"]),
    "L8.1.12_AXISYMMETRIC_AQUAL_EFE_GREEN_BOOST_THEOREM_MPC_WEAK_LENSING_HALO_OVERSHOOT_NOGO_AND_SUPERFLUID_CLUSTER_PHASE_DICHOTOMY_CLOSURE": ("Thm. 13.1", ["thm:ch13-buchert-void-averaging-aqual-efe-and-bec-screening"]),
    "L8.1.13_QHOPFION_BEC_FREE_STREAMING_PRESSURE_NOGOS_AND_VARIATIONAL_POTENTIAL_SCREENED_DIELECTRIC_CROSSOVER_CLOSURE": ("Thm. 13.1", ["thm:ch13-buchert-void-averaging-aqual-efe-and-bec-screening"]),
    "L8.1.15_OORT_SADDLE_LOCAL_MU_NOGO_HELMHOLTZ_COHERENCE_DIELECTRIC_ACTION_AND_LOG_POTENTIAL_JEANS_TRAPPING_BIFURCATION_CLOSURE": ("Thm. 13.1", ["thm:ch13-buchert-void-averaging-aqual-efe-and-bec-screening"]),
    "L8.1.14_COVARIANT_TELEPARALLEL_DIELECTRIC_LENSING_GW_CLOSURE_METRIC_NONLOCAL_NOGOS_AND_CASSINI_EFE_QUADRUPOLE_AUDIT": ("Thm. 13.2", ["thm:ch13-covariant-teleparallel-dielectric-stueckelberg-and-dirac-bergmann-two-dof"]),
    "L8.1.18_POLYCRYSTALLINE_4FORM_COHERENCE_LENGTH_VARIATIONAL_AUDIT_MINIHALO_HILLS_EVAPORATION_AND_KIDS1000_COSMIC_EFE_ABEL_LENSING_CLOSURE": ("Thm. 13.2", ["thm:ch13-covariant-teleparallel-dielectric-stueckelberg-and-dirac-bergmann-two-dof"]),
    "L8.1.19_COVARIANT_FLRW_WEYL_TORSION_RELATIVE_QUMOND_SPIN_DRESSING_AND_STRONG_COUPLING_CLOSURE": ("Thm. 13.2", ["thm:ch13-covariant-teleparallel-dielectric-stueckelberg-and-dirac-bergmann-two-dof"]),
    "L8.1.21_COVARIANT_STUECKELBERG_REFERENCE_COFRAME_NOETHER_IDENTITY_AND_33VAR_DIRAC_BERGMANN_TWO_DOF_CLOSURE": ("Thm. 13.2", ["thm:ch13-covariant-teleparallel-dielectric-stueckelberg-and-dirac-bergmann-two-dof"]),
    "L8.1.21a_NOGO_FROZEN_PRIOR_GEOMETRY_BIANCHI_BREACH_AND_DYNAMICAL_BIMETRIC_LORENTZ_BOULWARE_DESER_GHOST": ("Thm. 13.2", ["thm:ch13-covariant-teleparallel-dielectric-stueckelberg-and-dirac-bergmann-two-dof"]),
    "L8.1.20_EXACT_3D_DOUBLE_HELMHOLTZ_EFE_GREEN_CONVOLUTION_CASSINI_GAIA_CLOSURE_AND_THAW_GATED_QUMOND_S8_CLOSURE": ("Thm. 13.3", ["thm:ch13-double-helmholtz-green-curved-ellipticity-bao-wigner-seitz-s8-and-isw"]),
    "L8.1.20a_NOGO_SINGLE_YUKAWA_ORIGIN_FORCE_CUSP_CHAE_CASSINI_PARETO_WALL_AND_UNGATED_QUMOND_S8_BLOWUP": ("Thm. 13.3", ["thm:ch13-double-helmholtz-green-curved-ellipticity-bao-wigner-seitz-s8-and-isw"]),
    "L8.1.23_NONLINEAR_CURVED_DIRAC_BERGMANN_ELLIPTICITY_ZERO_PARAM_BAO_WIGNER_SEITZ_S8_AND_LOW_L_ISW_CLOSURE": ("Thm. 13.3", ["thm:ch13-double-helmholtz-green-curved-ellipticity-bao-wigner-seitz-s8-and-isw"]),
    "L8.1.23a_NOGO_RAW_AQUAL_SADDLE_ELLIPTICITY_BREAKDOWN_AND_UNTRUNCATED_QUMOND_LSS_S8_OVERSHOOT": ("Thm. 13.3", ["thm:ch13-double-helmholtz-green-curved-ellipticity-bao-wigner-seitz-s8-and-isw"]),
    "L8.1.24_UNIFIED_THREE_SCALE_ZERO_PARAMETER_MASTER_DIELECTRIC_SUSCEPTIBILITY_OPERATOR_AND_SIX_REGIME_CLOSURE": ("Thm. 13.4", ["thm:ch13-unified-three-scale-zero-parameter-master-dielectric-six-regime-closure"]),
    "L8.1.24a_NOGO_GLOBAL_10MPC_LSS_LOWPASS_GALACTIC_DISK_ANNIHILATION_AND_TOTAL_MATTER_DIELECTRIC_OVERCOUNT": ("Thm. 13.4", ["thm:ch13-unified-three-scale-zero-parameter-master-dielectric-six-regime-closure"]),
    "L8.1.25_TRIAXIAL_3D_COSMOLOGICAL_QUMOND_NBODY_COSMIC_WEB_EFE_HILLS_EVAPORATION_AND_DF44_HYSTERESIS_CLOSURE": ("Thm. 13.5", ["thm:ch13-f06-triaxial-3d-qumond-nbody-cosmic-web-efe-hills-and-df44"]),
    "L8.1.25a_NOGO_UNTRUNCATED_TOTAL_MATTER_3D_QUMOND_OVERCLUSTERING_AND_FROZEN_WELL_HILLS_OVERRETENTION_NOGO": ("Thm. 13.5", ["thm:ch13-f06-triaxial-3d-qumond-nbody-cosmic-web-efe-hills-and-df44"]),
    "L8.1.27_FORWARD_3D_PROJECTED_GAIA_DR3_WIDE_BINARY_HIERARCHICAL_TRIPLE_BAYESIAN_MCMC_DOUBLE_HELMHOLTZ_SCREENING_AND_DR4_FORECAST_CLOSURE": ("Thm. 13.6", ["thm:ch13-f11-gaia-dr3-wide-binary-hierarchical-triple-mcmc-and-dr4-forecast"]),
    "L8.1.27a_NOGO_UNPROJECTED_CIRCULAR_WIDE_BINARY_VELOCITY_ESTIMATOR_AND_ZERO_TRIPLE_PHOTOCENTRE_SPURIOUS_BOOST_NOGO": ("Thm. 13.6", ["thm:ch13-f11-gaia-dr3-wide-binary-hierarchical-triple-mcmc-and-dr4-forecast"]),
    "L8.1.28_FUNDAMENTAL_CONSTANT_CONSTANCY_TOPOLOGICAL_BUCKINGHAM_LOCK_33VAR_SCALAR_FREE_TETRAD_AND_MICROSCOPE_WEP_CLOSURE": ("Thm. 13.7", ["thm:ch13-u15-fundamental-constant-constancy-buckingham-lock-and-microscope-wep"]),
    "L8.1.28a_NOGO_BSBM_RUNAWAY_DILATON_CLOCK_OKLO_QUASAR_DRIFT_UNPINNED_COSMOLOGICAL_PITCH_RELAXATION_AND_DAMOUR_DONOGHUE_MICROSCOPE_WEP_NOGO": ("Thm. 13.7", ["thm:ch13-u15-fundamental-constant-constancy-buckingham-lock-and-microscope-wep"]),
    "IMP.COSMO.PLANCK_BACKGROUND_BBN_RATES_AND_SPARC_BENCHMARKS": ("Thm. 13.8", ["thm:ch13-governed-cosmological-eft-bridge-import-contract-and-3d-void-benchmark"]),
    "L8.9.2_OPEN_3D_VOID_COSMO": ("Thm. 13.8", ["thm:ch13-governed-cosmological-eft-bridge-import-contract-and-3d-void-benchmark"]),
    "L8.1.19b_EFT_DIMENSIONAL_COSMOLOGY_GALACTIC_QUMOND_AND_DARK_SECTOR_CONFRONTATION": ("Thm. 13.8", ["thm:ch13-governed-cosmological-eft-bridge-import-contract-and-3d-void-benchmark"]),
    # Chapter 14 (9/9 active nodes mapped to Thm. 14.1--14.3 + App. N proofs)
    "L0.0.6_TIER1_STRUCTURAL_LEAN4_KEYSTONE_UPGRADE_AND_L0_TO_L8_FORMAL_SPINE_CLOSURE": ("Thm. 14.1", ["thm:ch14-tier1-structural-lean4-keystone-upgrades-and-formal-spine"]),
    "L0.0.6a_NOGO_VACUOUS_ARITHMETIC_WITNESS_MUTATION_BLINDNESS_AND_NON_COMPLEX_TOMOGRAPHY_DEFICIT": ("Thm. 14.1", ["thm:ch14-tier1-structural-lean4-keystone-upgrades-and-formal-spine"]),
    "L8.9.1_DAG_SELF_AUDIT": ("Thm. 14.2", ["thm:ch14-complete-theory-dag-self-audit-and-si-unit-gauge-boundary"]),
    "L6.0.1_EFT": ("Thm. 14.2", ["thm:ch14-complete-theory-dag-self-audit-and-si-unit-gauge-boundary"]),
    "L3.2.0b_EFT_CLAY_4D_YANG_MILLS_ANALYTIC_MASS_GAP_POSTULATE": ("Thm. 14.3", ["thm:ch14-five-deferred-open-math-continuum-postulates-m01-to-m05"]),
    "L4.1.0b_EFT_CLAY_3D_NAVIER_STOKES_GLOBAL_REGULARITY_AND_POLYHEDRAL_KATO_LIMIT_POSTULATE": ("Thm. 14.3", ["thm:ch14-five-deferred-open-math-continuum-postulates-m01-to-m05"]),
    "L4.3.0b_EFT_CONSTRUCTIVE_4D_SIMPLICIAL_QUANTUM_GRAVITY_CONTINUUM_LIMIT_POSTULATE": ("Thm. 14.3", ["thm:ch14-five-deferred-open-math-continuum-postulates-m01-to-m05"]),
    "L5.3.0b_EFT_CONSTRUCTIVE_4D_NONABELIAN_CHIRAL_GAUGE_CONTINUUM_LIMIT_POSTULATE": ("Thm. 14.3", ["thm:ch14-five-deferred-open-math-continuum-postulates-m01-to-m05"]),
    "L6.4.0b_EFT_CONSTRUCTIVE_ALL_ORDERS_QED_BOREL_POSTULATE": ("Thm. 14.3", ["thm:ch14-five-deferred-open-math-continuum-postulates-m01-to-m05"]),
    "L0.0.10a_NOGO_GHOST_FREE_SLAVNOV_TAYLOR_BREACH_GRIBOV_NEUBERGER_ZERO_OVER_ZERO_FLAT_SPIN2_WEINBERG_WITTEN_COLEMAN_MANDULA_AND_2D_MERMIN_WAGNER_NOGO": ("Thm. 14.4", ["thm:ch14-th02-master-equations-brst-lsz-cs-ww-cm-mw"]),
    "L0.0.10_BRST_BV_SLAVNOV_TAYLOR_COMPACT_GRIBOV_BYPASS_LSZ_KALLEN_LEHMANN_OPTICAL_UNITARITY_CALLAN_SYMANZIK_WEINBERG_WITTEN_COLEMAN_MANDULA_AND_MERMIN_WAGNER_CLOSURE": ("Thm. 14.4", ["thm:ch14-th02-master-equations-brst-lsz-cs-ww-cm-mw"]),
    # Batch 15 (Rounds 135-162: 56 active nodes mapped 1:1 across Ch. 2, 3, 4, 7, 8, 10, 11, 12)
    # Ch. 2 (FP-02..FP-05: Thm. 2.13--2.16)
    "L6.2.25_KAHLER_GEOMETRIC_QUANTUM_INFORMATION_NO_CLONING_TSIRELSON_ROBERTSON_SCHRODINGER_QSL_AND_SSA_HOLEVO_CLOSURE": ("Thm. 2.13", ["thm:ch02-fp02-kahler-quantum-info-qsl-holevo"]),
    "L6.2.25a_NOGO_CLONING_BROADCASTING_SUPER_TSIRELSON_SUB_QSL_AND_SSA_HOLEVO_VIOLATION_NOGO": ("Thm. 2.13", ["thm:ch02-fp02-kahler-quantum-info-qsl-holevo"]),
    "L6.2.26_DISCRETE_ZT_STROBOSCOPIC_COHERENT_STATE_FEYNMAN_PATH_INTEGRAL_CTP_AND_SCHWINGER_DYSON_HIERARCHY_CLOSURE": ("Thm. 2.14", ["thm:ch02-fp03-discrete-zt-path-integral-ctp-sd"]),
    "L6.2.26a_NOGO_SMOOTH_PATH_COMMUTATOR_COLLAPSE_EXPLICIT_EULER_BLOWUP_POSTSELECTION_CTP_AND_DYSON_TRUNCATION_NOGO": ("Thm. 2.14", ["thm:ch02-fp03-discrete-zt-path-integral-ctp-sd"]),
    "L6.2.27_AHARONOV_BOHM_DEC_HOLONOMY_BERRY_CURVATURE_FHS_CHERN_AND_IQHE_QUANTIZATION_CLOSURE": ("Thm. 2.15", ["thm:ch02-fp04-aharonov-bohm-berry-fhs-iqhe"]),
    "L6.2.27a_NOGO_CLASSICAL_AB_NULLITY_SINGLE_CHART_DIRAC_STRING_TRS_ZERO_CHERN_AND_DISORDER_GAP_COLLAPSE_NOGO": ("Thm. 2.15", ["thm:ch02-fp04-aharonov-bohm-berry-fhs-iqhe"]),
    "L6.2.28_QUANTUM_THERMODYNAMICS_JARZYNSKI_CROOKS_LANDAUER_SPOHN_TVOR_OPTICAL_BATH_AND_ETH_CLOSURE": ("Thm. 2.16", ["thm:ch02-fp05-quantum-thermodynamics-landauer-eth"]),
    "L6.2.28a_NOGO_BROKEN_DB_SUB_LANDAUER_INTEGRABLE_ETH_FAILURE_AND_SUPER_CARNOT_NOGO": ("Thm. 2.16", ["thm:ch02-fp05-quantum-thermodynamics-landauer-eth"]),
    # Ch. 3 (UV-02: Thm. 3.11)
    "L1.2.5_GV_BLOCH_WILCZEK_ZEE_CURVATURE_INVERSION_STRAIN_NEUTRALITY_AND_INDEPENDENT_SU3_LINK_FIBER_BOUNDARY_CLOSURE": ("Thm. 3.11", ["thm:ch03-uv02-gv-wilczek-zee-su3-link-fiber-boundary"]),
    "L1.2.5a_NOGO_COMPOSITE_WILCZEK_ZEE_SO3_TRUNCATION_VACUUM_JACOBIAN_COLLAPSE_CHIRAL_ANOMALY_DOUBLING_AND_INDUCED_YM_NOGO": ("Thm. 3.11", ["thm:ch03-uv02-gv-wilczek-zee-su3-link-fiber-boundary"]),
    # Ch. 4 (Pathways A-C, UV-01, UV-07, FP-10: Thm. 4.12--4.15)
    "L1.1.12_EXACT_INFINITE_VOLUME_2D4STAR_SCHWINGER_BESSEL_AND_HREFINED_TVOR_HCURL_HOMOGENIZATION_CLOSURE": ("Thm. 4.12", ["thm:ch04-pathways-abc-exact-2d4star-tvor-plebanski-homogenization"]),
    "L1.1.12a_NOGO_NAIVE_SQRT_SG_SC_PROXY_FINITE_NK_SUNSET_DRIFT_AND_R50_R62_AUV_PROVENANCE_SHIFT": ("Thm. 4.12", ["thm:ch04-pathways-abc-exact-2d4star-tvor-plebanski-homogenization"]),
    "L1.1.13_COUPLED_2D4STAR_A1_A2_HEAT_KERNEL_SPLIT_ETAC_CANCELLATION_AND_PLEBANSKI_TVOR_COFRAME_HOMOGENIZATION_CLOSURE": ("Thm. 4.12", ["thm:ch04-pathways-abc-exact-2d4star-tvor-plebanski-homogenization"]),
    "L1.1.13a_NOGO_PURE_SPECTRAL_ACTION_WITTEN_ANNIHILATION_AF_GHOST_SIGN_AND_PURE_PLEBANSKI_METRIC_NOGO": ("Thm. 4.12", ["thm:ch04-pathways-abc-exact-2d4star-tvor-plebanski-homogenization"]),
    "L1.1.14_CONVERGED_PREM9_BELTRAMI_SADDLE_MUCKENHOUPT_ANALYTICITY_DEC_LOCK_AND_SYMPLECTIC_CORE_BOUNDARY_CLOSURE": ("Thm. 4.13", ["thm:ch04-uv01-converged-beltrami-muckenhoupt-biot-johnson-bracket"]),
    "L1.1.14a_NOGO_BELTRAMI_PREM4_TRUNCATION_COINCIDENCE_SUBPLANCK_MAXWELL_SPEED_BREACH_AND_MUCKENHOUPT_GAMMA3_COLLAPSE_NOGO": ("Thm. 4.13", ["thm:ch04-uv01-converged-beltrami-muckenhoupt-biot-johnson-bracket"]),
    "L1.1.15_TVOR_COADJOINT_CASIMIR_NULLSPACE_DEC_IMPEDANCE_INVARIANCE_KELVIN_NYQUIST_AND_CORE_DELOCALIZATION_BOUNDARY_CLOSURE": ("Thm. 4.14", ["thm:ch04-uv07-vortex-core-quantization-casimir-boundary"]),
    "L1.1.15a_NOGO_SOLID_CORE_IMPULSE_COLLAPSE_SUBCELL_CASIMIR_CONCAVITY_DRIFT_AND_KELVIN_UV_DIVERGENCE_NOGO": ("Thm. 4.14", ["thm:ch04-uv07-vortex-core-quantization-casimir-boundary"]),
    "L2.2.10_BOLTZMANN_H_THEOREM_ONSAGER_CASIMIR_RECIPROCITY_GREEN_KUBO_AND_TVOR_KINETICS_CLOSURE": ("Thm. 4.15", ["thm:ch04-fp10-boltzmann-h-onsager-casimir-green-kubo-tvor"]),
    "L2.2.10a_NOGO_BROKEN_DB_NON_DB_ONSAGER_ANTI_KMS_AND_UMKLAPP_FREE_RJ_NO_GRAIN_NOGO": ("Thm. 4.15", ["thm:ch04-fp10-boltzmann-h-onsager-casimir-green-kubo-tvor"]),
    # Ch. 7 (FP-07: Thm. 7.11)
    "L4.3.21_WEINBERG_SOFT_THEOREMS_BMS_MEMORY_DIELECTRIC_SCREENING_AND_NONLINEAR_4D_DIRAC_BERGMANN_TEGR_CLOSURE": ("Thm. 7.11", ["thm:ch07-fp07-weinberg-soft-bms-memory-4d-db-tegr"]),
    "L4.3.21a_NOGO_NONUNIVERSAL_EP_SPIN3_UNSCREENED_BMS_AND_NON_TEGR_LORENTZ_CONSTRAINT_BREAKDOWN_NOGO": ("Thm. 7.11", ["thm:ch07-fp07-weinberg-soft-bms-memory-4d-db-tegr"]),
    # Ch. 8 (FP-06, FP-08: Thm. 8.11--8.12)
    "L7.3.23_BEKENSTEIN_HAWKING_EXACT_QUARTER_JACOBSON_CLAUSIUS_HORIZON_ICE_ENTANGLEMENT_BUDGET_AND_GSL_CLOSURE": ("Thm. 8.11", ["thm:ch08-fp06-bekenstein-hawking-quarter-jacobson-clausius-gsl"]),
    "L7.3.23a_NOGO_BARE_HORIZON_ICE_DEFICIT_NON_QUARTER_CLAUSIUS_BREACH_AND_GSL_AREA_VIOLATION_NOGO": ("Thm. 8.11", ["thm:ch08-fp06-bekenstein-hawking-quarter-jacobson-clausius-gsl"]),
    "L7.3.24_NONSPHERICAL_RAYCHAUDHURI_SINGULARITY_EVASION_KORTEWEG_4FORM_BOUNCE_AND_KERR_NO_HAIR_MULTIPOLE_BOUND_CLOSURE": ("Thm. 8.12", ["thm:ch08-fp08-nonspherical-raychaudhuri-bounce-kerr-no-hair"]),
    "L7.3.24a_NOGO_SINGULAR_GR_RAYCHAUDHURI_BKL_BLOWUP_AND_UNSUPPRESSED_KERR_MULTIPOLE_NO_HAIR_VIOLATION_NOGO": ("Thm. 8.12", ["thm:ch08-fp08-nonspherical-raychaudhuri-bounce-kerr-no-hair"]),
    # Ch. 10 (FP-01, UV-03, UV-04: Thm. 10.11--10.13)
    "L6.1.9_UNIFIED_NATIVE_SPIN_STATISTICS_4DRP_CPT_MICROCAUSALITY_CAR_CCR_AND_FINKELSTEIN_RUBINSTEIN_CLOSURE": ("Thm. 10.11", ["thm:ch10-fp01-unified-native-spin-statistics-4drp-cpt-fr"]),
    "L6.1.9a_NOGO_WRONG_STATISTICS_INDEFINITE_METRIC_MICROCAUSALITY_VIOLATION_AND_3D_KMS_SPIN_STATISTICS_NOGO": ("Thm. 10.11", ["thm:ch10-fp01-unified-native-spin-statistics-4drp-cpt-fr"]),
    "L5.3.11_PATI_SALAM_MINIMAL_RANK5_CHIRAL_UNIQUENESS_SPIN10_SYMMETRIC_INVOLUTION_AND_INDEPENDENT_UEW_CHIRAL_FIBER_BOUNDARY_CLOSURE": ("Thm. 10.12", ["thm:ch10-uv03-pati-salam-uniqueness-uew-chiral-fiber-boundary"]),
    "L5.3.11a_NOGO_RANK_LE5_RIVAL_CHIRAL_GAUGE_GROUPS_SPIN10_COSET_PROTON_DECAY_AND_GV_OHD_COMPOSITE_SU2_HOLONOMY_NOGO": ("Thm. 10.12", ["thm:ch10-uv03-pati-salam-uniqueness-uew-chiral-fiber-boundary"]),
    "L6.1.10_PSI_OHD_BCC_NONPLANAR_BKSF_DUALITY_BOUNDARY_PROJECTIVE_SPIN_COCYCLE_WZW_QUARK_PROVENANCE_AND_IRREDUCIBLE_UV_FERMION_CLOSURE": ("Thm. 10.13", ["thm:ch10-uv04-psi-ohd-bcc-bksf-cocycle-fermion-fiber-boundary"]),
    "L6.1.10a_NOGO_BOSONIC_PLENUM_BKSF_ODD_PARITY_SUPERSELECTION_LINEAR_OH_COCYCLE_AND_FR_SOLITON_CHIRAL_FERMION_NOGO": ("Thm. 10.13", ["thm:ch10-uv04-psi-ohd-bcc-bksf-cocycle-fermion-fiber-boundary"]),
    # Ch. 11 (DC-03..DC-05, FP-09, Pathways D-E, F-13a-1..3: Thm. 11.11--11.17)
    "L5.2.31_TWOLOOP_WEINBERG_SEQUENTIAL_SEESAW_MAJORANA_PHASES_AND_BLIND_NEUTRINO_CLOSURE": ("Thm. 11.11", ["thm:ch11-dc03-twoloop-weinberg-seesaw-majorana-neutrinos"]),
    "L5.2.31a_NOGO_INVERTED_ORDERING_LOWER_OCTANT_MBB_CANCELLATION_AND_SINGLE_SCALE_1LOOP_SEESAW_BIAS_NOGO": ("Thm. 11.11", ["thm:ch11-dc03-twoloop-weinberg-seesaw-majorana-neutrinos"]),
    "L5.2.32_TWOLOOP_YUKAWA_NORMALIZATION_BOUNDS_HARMONIC_TOP_PARTNER_CEILING_STABILITY_BRACKET_AND_ALPHA_GE_FACTORIZATION_CLOSURE": ("Thm. 11.12", ["thm:ch11-dc04-yukawa-normalization-harmonic-ceiling-alpha-ge"]),
    "L5.2.32a_NOGO_COMPOSITE_LET_NORMALIZATION_BLINDNESS_TWOLOOP_TOP_QFP_OVERSHOOT_AND_OH_KOIDE_SCALE_INVARIANCE_NOGO": ("Thm. 11.12", ["thm:ch11-dc04-yukawa-normalization-harmonic-ceiling-alpha-ge"]),
    "L5.2.33_TWOLOOP_2D4STAR_SUNSET_TI_MATCHING_3LOOP_RG_AB_INITIO_MW_AND_RICCATI_ALPHA_GEW_CLOSURE": ("Thm. 11.13", ["thm:ch11-dc05-twoloop-2d4star-matching-3loop-rg-ab-initio-mw"]),
    "L5.2.33a_NOGO_TWOLOOP_ZERO_THRESHOLD_Z4_WILSON_SMALL_BZ_AND_CELLULAR_HOMOGENIZATION_FLOOR_NOGO": ("Thm. 11.13", ["thm:ch11-dc05-twoloop-2d4star-matching-3loop-rg-ab-initio-mw"]),
    "L5.2.34_EXACT_THOOFT_ANOMALY_MATCHING_PATI_SALAM_A1_EG_MCHM5_DAI_FREED_Z16_AND_QCD_WZW_CLOSURE": ("Thm. 11.14", ["thm:ch11-fp09-exact-thooft-anomaly-matching-ps-mchm5-wzw"]),
    "L5.2.34a_NOGO_MISSING_NUR_UNPAIRED_CHIRAL_EVEN_NC_WITTEN_AND_UNBROKEN_NF3_THOOFT_ANOMALY_NOGO": ("Thm. 11.14", ["thm:ch11-fp09-exact-thooft-anomaly-matching-ps-mchm5-wzw"]),
    "L5.2.35_EXACT_BURAS_FIERZ_PENGUIN_EIGENVECTOR_WSR_AXIAL_BOOTSTRAP_3SITE_CAUCHY_RESIDUE_SU4_DSE_AND_2D4STAR_CHARACTER_MF_CLOSURE": ("Thm. 11.15", ["thm:ch11-pathways-de-buras-wsr-dse-f4-zeta-riccati-criticality"]),
    "L5.2.35a_NOGO_SUBCRITICAL_SU4_IR_FREE_1GLUON_DSE_HLS_A2_WSR_BREACH_10S_MAC_REPULSION_AND_CHARACTER_MF_BULK_TRANSITION_NOGO": ("Thm. 11.15", ["thm:ch11-pathways-de-buras-wsr-dse-f4-zeta-riccati-criticality"]),
    "L5.2.36_F4_SELF_DUALITY_EPSTEIN_SPECTRAL_ZETA_EXACT_2L3L_RICCATI_AND_LWX_A1EG_STABILITY_CRITICALITY_CLOSURE": ("Thm. 11.15", ["thm:ch11-pathways-de-buras-wsr-dse-f4-zeta-riccati-criticality"]),
    "L5.2.36a_NOGO_ZERO_PARAMETER_RICCATI_CBZ_F4_ZETA_AUV_LOCK_AND_NAIVE_LAMBDA_MINT_ZERO_CRITICALITY_NOGO": ("Thm. 11.15", ["thm:ch11-pathways-de-buras-wsr-dse-f4-zeta-riccati-criticality"]),
    "L5.2.37_CONTINUUM_SU4_RL_DSE_MARIS_TANDY_CI_MESON_DIQUARK_BSE_AND_COUPLED_3X3_FADDEEV_CHIMERA_BARYON_CLOSURE": ("Thm. 11.16", ["thm:ch11-f13a12-su4-bse-faddeev-and-valence-shamir-dwf-chimeras"]),
    "L5.2.37a_NOGO_EVEN_NC_BOSONIC_10S_DIQUARK_REPULSION_ISOLATED_D6_FADDEEV_NULLITY_AND_RL_TRUNCATION_WALL_NOGO": ("Thm. 11.16", ["thm:ch11-f13a12-su4-bse-faddeev-and-valence-shamir-dwf-chimeras"]),
    "L5.2.38_VALENCE_12_TO_16_SU4_SO6_LATTICE_MESON_CHIMERA_BARYON_AND_5D_SHAMIR_DWF_CLOSURE": ("Thm. 11.16", ["thm:ch11-f13a12-su4-bse-faddeev-and-valence-shamir-dwf-chimeras"]),
    "L5.2.38a_NOGO_UNPROJECTED_PARITY_MIXED_CHIMERA_WILSON_MCRIT_AND_QUENCHED_BARE_OVERLAP_FENCE_NOGO": ("Thm. 11.16", ["thm:ch11-f13a12-su4-bse-faddeev-and-valence-shamir-dwf-chimeras"]),
    "L5.2.39_DYNAMICAL_8_TO_12_SU4_SO6_STOUT_CLOVER_RHMC_UNQUENCHING_AND_SPECTROSCOPY_CLOSURE": ("Thm. 11.17", ["thm:ch11-f13a3-dynamical-su4-so6-stout-clover-rhmc-spectroscopy"]),
    "L5.2.39a_NOGO_COARSE_RHMC_UNIMPROVED_CLOVER_NONSYMPLECTIC_EULER_AND_SMALL_VOLUME_HEAVY_PION_FENCE_NOGO": ("Thm. 11.17", ["thm:ch11-f13a3-dynamical-su4-so6-stout-clover-rhmc-spectroscopy"]),
    # Ch. 12 (DC-01, DC-02, UV-06: Thm. 12.9--12.11)
    "L8.1.30_ABSOLUTE_BARYON_TO_PHOTON_RATIO_KR_AXIAL_TORSION_WEINBERG_FREEZEIN_AND_DELTA_R_COGENESIS_CLOSURE": ("Thm. 12.9", ["thm:ch12-dc01-absolute-eta-b-kr-axial-torsion-cogenesis"]),
    "L8.1.30a_NOGO_ZERO_KINATION_SPONTANEOUS_VANISHING_KINATION_SUPPRESSED_THERMAL_NR_AND_SM_DESERT_ETAB_OVERSHOOT_NOGO": ("Thm. 12.9", ["thm:ch12-dc01-absolute-eta-b-kr-axial-torsion-cogenesis"]),
    "L8.1.31_PRIMORDIAL_CMB_AMPLITUDE_WEYL_SCALARON_UNIFICATION_AND_MUKHANOV_SASAKI_RUNNING_CLOSURE": ("Thm. 12.10", ["thm:ch12-dc02-primordial-cmb-as-seeley-dewitt-nogo-mukhanov-sasaki"]),
    "L8.1.31a_NOGO_ONE_LOOP_TWO_LOOP_TVOR_SEELEY_DEWITT_R2_SHORTFALL_SPECIES_BOUND_QUARTIC_CHAOS_AND_MATTER_REHEAT_RUNNING_NOGO": ("Thm. 12.10", ["thm:ch12-dc02-primordial-cmb-as-seeley-dewitt-nogo-mukhanov-sasaki"]),
    "L8.1.32_CHI_CRYSTALLIZATION_WEAK_QUARTIC_PALATINI_BOUNDARY_AND_SIX_SECTOR_AMY_LPM_KINETIC_BARYOGENESIS_CLOSURE": ("Thm. 12.11", ["thm:ch12-uv06-chi-crystallization-boundary-and-amy-lpm-eta-b"]),
    "L8.1.32a_NOGO_CHI_PORTAL_CAUCHY_SCHWARZ_SU4_SCALE_CANCELLATION_UNITARITY_BREAKDOWN_AND_ELASTIC_FREEZEIN_NULLITY_NOGO": ("Thm. 12.11", ["thm:ch12-uv06-chi-crystallization-boundary-and-amy-lpm-eta-b"]),
}


def _update_node_tex_map_lines(ordered_active_ids: List[str], chapter_partition: Dict[str, List[str]]) -> List[str]:
    node_to_ch = {
        nid: ckey for ckey, nlist in chapter_partition.items() for nid in nlist
    }
    out: List[str] = ["    node_tex_map:"]
    for nid in ordered_active_ids:
        ckey = node_to_ch[nid]
        app_ltr = CHAPTER_META[ckey][0]
        dag_lbl = f"dag:{_sanitize_label(nid)}"
        if nid in CHAPTER_TEX_LABELS:
            mref_tail, extra_lbls = CHAPTER_TEX_LABELS[nid]
            mref = f"Treatise {mref_tail} ({ckey} / App. {app_ltr})"
            lbls = list(extra_lbls) + [dag_lbl]
        else:
            mref = f"Treatise {ckey} / App. {app_ltr} (App. O index)"
            lbls = [dag_lbl]
        out.extend(
            [
                f"      {nid}:",
                f'        manuscript_ref: "{mref}"',
                "        latex_labels:",
                f"          {TEX_MASTER_REL}:",
            ]
        )
        for lbl in lbls:
            out.append(f"            - {lbl}")
    return out


def _render_treatise_slice_yaml(
    dag,
    chapter_partition: Dict[str, List[str]],
    ordered_active_ids: List[str],
) -> str:
    """Render deterministic YAML for the `Treatise_Master` Layer-2 slice."""
    tfr_fields = (dag.registry.get("theory_field_registry") or {}).get("fields") or {}
    tfr_retired = (dag.registry.get("theory_field_registry") or {}).get("explicitly_retired_fields") or []

    lines: List[str] = [
        "  Treatise_Master:",
        f"    title: VPFT Illustrated Two-Track Treatise (Ch. 1-14 + App. A-O, {len(ordered_active_ids)} Active Fundamental Nodes)",
        "    finalized: false",
        "    strict_no_exploratory: true",
        "    standalone_closure: false",
        "    ancestor_closed: true",
        f"    tex_file: {TEX_MASTER_REL}",
        '    tex_prefix: "Treatise "',
        "    action_inventory:",
        "      action_ref: Unified Complete-Theory Field Ontology (theory_field_registry, L0-L8)",
        "      fields:",
    ]
    for fname, fmeta in tfr_fields.items():
        kind = json.dumps(str(fmeta.get("kind") or ""))
        rep = json.dumps(str(fmeta.get("rep") or ""))
        role = json.dumps(str(fmeta.get("role") or ""))
        lines.extend(
            [
                f"        {fname}:",
                f"          kind: {kind}",
                f"          rep: {rep}",
                f"          role: {role}",
            ]
        )
    lines.append("      explicitly_retired_fields:")
    for rf in tfr_retired:
        lines.append(f"        - {rf}")

    lines.append("    chapter_partition:")
    for k in range(1, 15):
        ckey = f"Ch. {k}"
        lines.append(f'      "{ckey}":')
        for nid in chapter_partition[ckey]:
            lines.append(f"        - {nid}")

    lines.append("    node_ids:")
    for nid in ordered_active_ids:
        lines.append(f"      - {nid}")

    lines.extend(_update_node_tex_map_lines(ordered_active_ids, chapter_partition))
    return "\n".join(lines) + "\n"


def _update_publication_slices_yaml(slices_path: Path, treatise_block: str) -> str:
    """Replace or append `Treatise_Master:` while keeping all other slices byte-for-byte intact."""
    orig = slices_path.read_text(encoding="utf-8")
    # Locate existing `  Treatise_Master:` block if present
    pattern = re.compile(r"^  Treatise_Master:\n(?:(?:    .*|\s*)\n)*", flags=re.M)
    if pattern.search(orig):
        return pattern.sub(treatise_block, orig, count=1)
    if not orig.endswith("\n"):
        orig += "\n"
    return orig + treatise_block


def _compute_canonical_values_tex(project_root: Path, dag, eval_map) -> str:
    """Generate `theory/treatise/generated_canonical_values.tex` with zero manual numbers."""
    from pft5._round109_master_action_ontological_reduction_and_frozen_parameter_spine import (
        _run_pillar4_quarantined_unified_si_anchor_readout,
        verify_pillar1_19_to_5_field_ontology_and_ps_embedding_bu,
        verify_pillar2_variational_and_schur_eliminations_bu,
        verify_pillar3_frozen_zero_param_spine_and_drift_nogo_bu,
    )
    from pft5._round110_unified_three_scale_master_dielectric_operator_and_six_regime_closure import (
        _run_pillar4_quarantined_unified_six_regime_closure,
    )
    from pft5._round131_u15_fundamental_constant_constancy_and_microscope_wep_closure import (
        run_round131_full_verification,
    )
    from pft5.dag_round43_bridge2_collision_jump_hbar_and_gl4_measure_closures import (
        run_round43_fast_smoke,
    )
    from pft5._round112_noether_wick_correspondence_cartan_killing_interlock_and_vpfta0_bwb_duality_closure import (
        run_round112_fast_smoke,
    )
    from pft5._round114_kelvin_dipole_uniqueness_and_prequantized_kahler_triad_equivalence_closure import (
        run_round114_full_verification,
    )
    from pft5._round124_u08_open_system_decoherence_floors_and_macroscopic_nanoparticle_interferometry_closure import (
        run_round124_full_verification,
    )
    from pft5.dag_staged_cert_bu_closures import verify_gv_kronecker_su3_commutant
    from pft5.dag_round11_c_and_cross_sector_closures import (
        verify_sodalite_spin_ice_transfer_matrix_and_emergent_coulomb_monopoles,
    )
    from pft5.dag_round14_tier_s_closures import (
        verify_laguerre_seam_shape_obstruction_and_brazovskii_shell,
    )
    from pft5.dag_round21_3d_shamir_bicrystal_and_spacetime_bell_closures import (
        verify_polycrystalline_bicrystal_cohomology_and_kr_seam,
    )
    from pft5.dag_round24_25_seam_idler_and_post_palmer_closures import (
        verify_laguerre_seam_idler_gap_and_adiabatic_polarization_transparency,
    )
    from pft5.dag_round37_qhopfion_stroboscopic_shamir_and_weber_dk_closures import (
        verify_l115_compressible_mach_planck_weber_cavitation_dk_lock_closure,
    )
    from pft5.dag_round41_ab_initio_compressible_ns_madelung_nucleation_closures import (
        verify_l119_ab_initio_compressible_ns_madelung_nucleation_closure,
    )
    from pft5.unified_cross_sector_closures import (
        prove_smooth_horn_family_and_analytic_rectification,
    )
    from pft5.multi_q_kr_vorticity_hill_envelope_and_hessians import (
        verify_axisymmetric_fraenkel_norbury_hill_envelope,
    )
    from pft5.spinar_cell import certify_kelvin_bloch_zone
    from pft5.dag_round8_9_postulate_and_port_closures import (
        verify_disphenoid_rt0_inviscid_port_impedance,
    )
    from pft5.dag_round11_ab_quantum_chiral_and_kport_closures import (
        verify_disphenoid_dirichlet_thomson_bernoulli_and_oseen_wake,
    )
    from pft5.dag_round12_clusters_dns_anomaly_and_automaton import (
        verify_nonlinear_3d_pseudospectral_ns_saturation_and_wake_impedance,
    )
    from pft5.dag_round19_master_key_closures import (
        verify_confined_disphenoid_beltrami_port_homogenization,
    )
    from pft5.dag_round29_interstitial_hydro_t1_and_bksf_hoppe_closures import (
        verify_l226_interstitial_pore_fsi_cavitation_and_roller_bearing,
        verify_l227_t1_saddle_jumps_and_squeeze_film_backflow,
    )
    from pft5.dag_round30_breathing_interstitial_conduit_and_fisher_closures import (
        verify_l228_breathing_bjerknes_peierls_jlock_and_floquet_discretizer,
    )
    from pft5.dag_round42_ab_initio_kport_moving_seam_fsi_and_helicity_closures import (
        verify_l229_ab_initio_kport_moving_seam_fsi_and_helicity_closure,
    )
    from pft5.dag_round98_coupled_sakharov_hoppe_pitch_and_cavendish_amplification import (
        verify_l1110_full_closure,
    )
    from pft5.dag_round104_seeley_dewitt_coupled_pitch_beltrami_impedance_and_cavendish_threshold import (
        verify_l1111_full_closure,
    )
    import math

    p1_109 = verify_pillar1_19_to_5_field_ontology_and_ps_embedding_bu()
    p2_109 = verify_pillar2_variational_and_schur_eliminations_bu(quick=True)
    p3_109 = verify_pillar3_frozen_zero_param_spine_and_drift_nogo_bu(quick=True)
    p4_109 = _run_pillar4_quarantined_unified_si_anchor_readout(quick=True)
    p4_110 = _run_pillar4_quarantined_unified_six_regime_closure(quick=True)
    p4_131 = run_round131_full_verification(quick=True)["pillar4"]
    r43 = run_round43_fast_smoke()
    r112 = run_round112_fast_smoke()
    r114 = run_round114_full_verification()
    r124 = run_round124_full_verification(quick=False)
    assert r114["all_passed"] is True, "R114 full verification failed"
    assert r124["all_passed"] is True, "R124 full verification failed"
    p1a_112 = r112["pillar1"]["p1a_five_way_interlock"]
    p2_124 = r124["pillar2_pure_bu_gksl_tvor"]
    p3_124 = r124["pillar3_pure_bu_modular_cluster"]
    p4_124 = r124["pillar4_quarantined_empirical"]
    r_gv = verify_gv_kronecker_su3_commutant()
    r_ice = verify_sodalite_spin_ice_transfer_matrix_and_emergent_coulomb_monopoles()
    r14 = verify_laguerre_seam_shape_obstruction_and_brazovskii_shell()
    r21 = verify_polycrystalline_bicrystal_cohomology_and_kr_seam()
    r24 = verify_laguerre_seam_idler_gap_and_adiabatic_polarization_transparency()
    r37 = verify_l115_compressible_mach_planck_weber_cavitation_dk_lock_closure()
    r41 = verify_l119_ab_initio_compressible_ns_madelung_nucleation_closure()
    assert r21.passed_all_assertions is True, "R21 bicrystal verification failed"
    assert r24.passed_all_assertions is True, "R24 seam idler verification failed"
    assert r37.passed_all_assertions is True, "R37 L1.1.5 verification failed"
    assert r41.passed_all_assertions is True, "R41 L1.1.9 verification failed"
    r_horn = prove_smooth_horn_family_and_analytic_rectification()
    r_hill = verify_axisymmetric_fraenkel_norbury_hill_envelope()
    r_bloch = certify_kelvin_bloch_zone(grid_side=51)
    r8_rt0 = verify_disphenoid_rt0_inviscid_port_impedance()
    r11_dt = verify_disphenoid_dirichlet_thomson_bernoulli_and_oseen_wake()
    r12_ns = verify_nonlinear_3d_pseudospectral_ns_saturation_and_wake_impedance()
    r19_belt = verify_confined_disphenoid_beltrami_port_homogenization()
    r29_pore = verify_l226_interstitial_pore_fsi_cavitation_and_roller_bearing()
    r29_t1 = verify_l227_t1_saddle_jumps_and_squeeze_film_backflow()
    r30_bj = verify_l228_breathing_bjerknes_peierls_jlock_and_floquet_discretizer()
    r42_kp = verify_l229_ab_initio_kport_moving_seam_fsi_and_helicity_closure()
    r98 = verify_l1110_full_closure(quick=False)
    r104 = verify_l1111_full_closure(quick=False)
    assert r19_belt.passed_all_assertions is True, "R19 L2.2.5 verification failed"
    assert r29_pore.passed_all_assertions is True, "R29 L2.2.6 verification failed"
    assert r29_t1.passed_all_assertions is True, "R29 L2.2.7 verification failed"
    assert r30_bj.passed_all_assertions is True, "R30 L2.2.8 verification failed"
    assert r42_kp.passed_all_assertions is True, "R42 L2.2.9 verification failed"
    assert r98["all_passed"] is True, "R98 L1.1.10 verification failed"
    assert r104["all_passed"] is True, "R104 L1.1.11 verification failed"

    m_dir = project_root / "scripts" / "colab" / "manifests"
    f06 = json.loads((m_dir / "f06_qumond_nbody_summary.json").read_text(encoding="utf-8"))[
        "observables"
    ]["pure_bu_and_quarantined_p4"]
    f08 = json.loads((m_dir / "f08_preheating_grainwall_summary.json").read_text(encoding="utf-8"))[
        "observables"
    ]["pure_bu_and_quarantined_p4"]
    f11 = json.loads((m_dir / "f11_gaia_wide_binary_mcmc_summary.json").read_text(encoding="utf-8"))[
        "block_c_gaia_mcmc"
    ]
    u07 = json.loads(
        (m_dir / "u07_precrystallization_genesis_fnl_summary.json").read_text(encoding="utf-8")
    )
    u03a = json.loads(
        (m_dir / "u03a_quenched_su3_cornell_quarkonia_dglap_pdfs_summary.json").read_text(encoding="utf-8")
    )

    # --- Ch. 5 fast live verifiers (zero slow >15s solvers) ---
    from pft5.constrained_3d_hessian import (
        prove_periodic_torus_pitch_frustration,
        solve_3d_discrete_port_graph_hessian,
    )
    from pft5.gauged_defect_lattice import prove_so3_pitch_orthonormality_and_gauge
    from pft5.multi_q_kr_vorticity_hill_envelope_and_hessians import (
        verify_multi_soliton_q2_q3_kr_hopf_vorticity,
    )
    from pft5.single_field_partition_and_native_maxwell_skyrme_closure import (
        verify_native_curved_skyrme_stress_noether_and_dterm,
    )
    from pft5.native_gauged_kd_belinfante_stress_and_s3_rotor_closure import (
        verify_native_curved_tetrad_belinfante_dirac_stress_and_conservation,
        verify_native_s3_laplace_beltrami_collective_rotor_and_fr_spin,
    )
    from pft5.dag_round49_ns_skyrme_su3_heatbath_strong_cp_and_cluster_closures import (
        verify_l326_and_l329_ns_skyrme_su3_heatbath_strong_cp_and_cluster_closure,
    )
    from pft5 import _round57_multivolume_su3_overrelaxation_rg_ckm_theta_and_skyrme_clusters as _r57
    from pft5 import _round65_yang_mills_chiral_smg_and_simplicial_qg_math_postulate_boundaries as _r65
    from pft5.dag_round70_l320_skyrme_bridge_retirement_buckingham_si_gauge_and_scale_free_bu_promotions import (
        verify_round70_l320_retirement_l3210_l603_closures,
    )

    r_torus_frust = prove_periodic_torus_pitch_frustration()
    r_o3_cpt = prove_so3_pitch_orthonormality_and_gauge()
    r_gp_hess = solve_3d_discrete_port_graph_hessian()
    r_mq_vort = verify_multi_soliton_q2_q3_kr_hopf_vorticity()
    r_skyrme_var = verify_native_curved_skyrme_stress_noether_and_dterm()
    r_belinf = verify_native_curved_tetrad_belinfante_dirac_stress_and_conservation()
    r_s3_rot = verify_native_s3_laplace_beltrami_collective_rotor_and_fr_spin()
    r49_l326 = verify_l326_and_l329_ns_skyrme_su3_heatbath_strong_cp_and_cluster_closure()
    r57_or_polar = _r57._verify_microcanonical_or_and_su3_polar()
    r57_p3 = _r57._run_pillar3_bipartite_ckm_theta()
    r57_p4 = _r57._run_pillar4_skyrme_hls_clusters()
    r65_sym = _r65._verify_sympy_anomalies_stelle_and_haar()
    r65_p1 = _r65._pillar1_yang_mills_osterwalder_seiler_vs_weak_coupling_nogo(r65_sym)
    r70_l3210 = verify_round70_l320_retirement_l3210_l603_closures()
    assert r49_l326.passed_all_assertions is True, "R49 L3.2.6 verification failed"
    assert r70_l3210.passed_all_assertions is True, "R70 L3.2.10 verification failed"

    # --- Ch. 6 fast live verifiers (~38s total; zero slow >15s solvers) ---
    from pft5.coframe_spin2_gate import (
        prove_local_lorentz_coframe_uniqueness,
        prove_target_space_weyl_theorem,
    )
    from pft5.spinar_time_dilation import (
        analyze_neighbor_variance_and_impedance_braking,
        prove_microscopic_spinar_transfer_and_clock_law,
    )
    from pft5.constrained_3d_hessian import prove_cosserat_schur_reaction_tegr
    from pft5.bottom_up_gravity import (
        prove_3d_fluid_frame_indifference_selects_tegr,
        prove_bottom_up_newtonian_gravity_from_disphenoid,
        verify_discrete_3d_lattice_newtonian_law,
    )
    from pft5.discrete_spin2_and_perfect_action import (
        analyze_finite_kd_defect_and_symanzik_perfect_action,
    )
    from pft5.paper1_postulate_free_and_gr_equivalence_audit import (
        verify_cassini_gp_b_pulsar_and_euclidean_bh_thermodynamics,
        verify_e2_gw_polarizations_and_kerr_coframe_equivalence,
        verify_inviscid_collar_aperture_and_nu_invariant_paper1_closure,
    )
    from pft5.paper_i_postulate_reduction_audit import (
        verify_classical_coframe_p7_hyperbolic_lorentz_emergence,
    )
    from pft5.native_tegr_variational_boundary_and_spinor_closure import (
        verify_ghy_free_tegr_adm_komar_and_euclidean_horizon_action,
        verify_nonlinear_curved_weitzenbock_superpotential_and_bianchi,
    )
    from pft5.native_1loop_qed_and_tegr_quadrupole_closure import (
        verify_native_tegr_canonical_flux_and_peters_mathews_quadrupole,
    )
    from pft5.dag_staged_cert_bu_closures import verify_nonlinear_electrovacuum_pp_waves
    from pft5.dag_round54_turbulent_moving_seam_ns_collar_convergence_closures import (
        run_round54_fast_smoke,
    )
    from pft5.dag_round59_multielement_polyhedral_ale_freeslip_ns_fsi_corner_kato_and_t1_collar import (
        run_round59_fast_smoke,
    )
    from pft5.dag_round64_finite_dk_compact_haar_qed_remainder_and_lions_gp_global_regularity_bypass import (
        run_round64_fast_smoke,
    )

    r_weyl = prove_target_space_weyl_theorem()
    r_lortz = prove_local_lorentz_coframe_uniqueness()
    r_spinar = prove_microscopic_spinar_transfer_and_clock_law()
    r_brake = analyze_neighbor_variance_and_impedance_braking()
    r_cosserat = prove_cosserat_schur_reaction_tegr()
    r_so3_tegr = prove_3d_fluid_frame_indifference_selects_tegr()
    r_newt = prove_bottom_up_newtonian_gravity_from_disphenoid()
    r_pois = verify_discrete_3d_lattice_newtonian_law()
    r_stueck = analyze_finite_kd_defect_and_symanzik_perfect_action()
    r_col = verify_inviscid_collar_aperture_and_nu_invariant_paper1_closure()
    r_kerr = verify_e2_gw_polarizations_and_kerr_coframe_equivalence()
    r_cass = verify_cassini_gp_b_pulsar_and_euclidean_bh_thermodynamics()
    r_p7 = verify_classical_coframe_p7_hyperbolic_lorentz_emergence()
    r_tvar = verify_nonlinear_curved_weitzenbock_superpotential_and_bianchi()
    r_tghy = verify_ghy_free_tegr_adm_komar_and_euclidean_horizon_action()
    r_tquad = verify_native_tegr_canonical_flux_and_peters_mathews_quadrupole()
    r_ppw = verify_nonlinear_electrovacuum_pp_waves()
    r54_s = run_round54_fast_smoke()
    r59_s = run_round59_fast_smoke()
    r64_s = run_round64_fast_smoke()
    assert r_cosserat.schur_tegr_residual == 0 and r_cosserat.positively_definite_microscopic_branch is True
    assert r_so3_tegr.unique_c2_over_c1 == 2 and r_so3_tegr.unique_c3_over_c1 == -4
    assert r_weyl.unique_cured_p == 0 and r_weyl.unique_cured_q == 0 and r_weyl.spatial_2pn_scalar_weyl == 2
    assert r_lortz.tegr_onshell_rank == 4 and r_newt.wep_mass_independent is True
    assert r_brake.quad_delta_coeff == -1 and r_spinar.grav_transfer_speed[-1] < r_spinar.grav_clock_rate[-1]
    assert r_p7.solved_p_tuple == (-1, -2, -2, -4, 0, 8, 4) and r_p7.sympy_emergent_boost_ward_norm == 0
    assert r_ppw.vsi_torsion_invariants_res == 0 and r_ppw.tegr_16eq_stress_res == 0
    assert r54_s["passed_all_assertions"] is True
    assert r59_s.passed_all_assertions is True
    assert r64_s["passed_all_assertions"] is True

    # --- Ch. 7 fast live verifiers (~22s total; zero slow >10s solvers) ---
    from pft5.sakharov_hopf_vorticity_and_proof_audit import (
        verify_sakharov_volovik_induced_tegr_positivity,
    )
    from pft5.observational_bounds_and_uv import analyze_brillouin_uv_dispersion_and_liv_bounds
    from pft5.symanzik_all_grade_isotropy_and_hill_horizon import (
        verify_all_grade_lightcone_product_and_symanzik_isotropy,
    )
    from pft5.kerr_rn_horizon_pinchoff_fv_nogo_and_bz_supertrace import (
        verify_cell_centered_fv_coframe_gravity_nogo,
        verify_tvor_bz_supertrace_and_spectral_moments,
    )
    from pft5.native_tegr_variational_boundary_and_spinor_closure import (
        verify_simplicial_cartan_regge_continuum_limit_and_discrete_bianchi,
    )
    from pft5.dag_staged_cert_bu_closures import (
        verify_kuhn_3d_4d_morse_b4_and_tadpoles,
        verify_witten_pauli_lichnerowicz_and_optical_gap,
    )
    from pft5.dag_round8_9_postulate_and_port_closures import (
        verify_b4_hyperoctahedral_aether_nullity_and_cps_lock,
    )
    from pft5.dag_round15_frontier_closures import (
        verify_tvor4d_48simplex_symplectic_causal_evolution_and_gw,
    )
    from pft5.dag_round61_conservative_floquet_nogo_zeroproxy_offunity_ctau_unquenched_b4_mc_and_4aether import (
        run_round61_fast_smoke,
    )
    from pft5.dag_round63_variational_4d_simplicial_cartan_regge_horizon_harrison_electrovacuum_and_diffeo_mc import (
        run_round63_fast_smoke,
    )
    from pft5.dag_round66_postulate_retirement_native_bcc_tvor_matching_optical_uv_coarsening_and_halo_aqual import (
        run_round66_fast_smoke,
    )
    from pft5.dag_round68_4d_24cell_selection_curved_redshift_lorentzian_unitarity_and_shamir_matching import (
        run_round68_fast_smoke_core,
    )
    from pft5.dag_round78_kms_modular_anisotropy_nogo_and_4d_rp_p1_cobordism_l440b_retirement import (
        run_round78_fast_smoke_core,
    )
    from pft5.dag_round99_os_regulator_universality_and_redheffer_echo_cavity import (
        run_round99_fast_smoke,
    )
    from pft5.dag_round108_import_hypothesis_discharge_curved_dec_and_septic_gp_domain_closure import (
        run_round108_fast_smoke,
    )

    f12_qg = json.loads(
        (m_dir / "f12_cross_sector_box_upgrades_summary.json").read_text(encoding="utf-8")
    )["block_b_simplicial_qg"]
    r_sak = verify_sakharov_volovik_induced_tegr_positivity()
    r_uv = analyze_brillouin_uv_dispersion_and_liv_bounds()
    r_sym_iso = verify_all_grade_lightcone_product_and_symanzik_isotropy()
    r_fv_nogo = verify_cell_centered_fv_coframe_gravity_nogo()
    r_bz_str = verify_tvor_bz_supertrace_and_spectral_moments()
    r_ecr_cont = verify_simplicial_cartan_regge_continuum_limit_and_discrete_bianchi()
    r_kuhn = verify_kuhn_3d_4d_morse_b4_and_tadpoles()
    r_wit = verify_witten_pauli_lichnerowicz_and_optical_gap()
    r_b4_aeth = verify_b4_hyperoctahedral_aether_nullity_and_cps_lock()
    r15_tv4 = verify_tvor4d_48simplex_symplectic_causal_evolution_and_gw()
    r61_s = run_round61_fast_smoke()
    r63_s = run_round63_fast_smoke()
    r66_s = run_round66_fast_smoke()
    r68_s = run_round68_fast_smoke_core()
    r78_s = run_round78_fast_smoke_core()
    r99_s = run_round99_fast_smoke()
    r108_s = run_round108_fast_smoke()
    assert r_sak.positivity_verified is True and str(r_sak.c_ind_total_vpft) == "2/3"
    assert r15_tv4.passed_all_assertions is True and r_kuhn.kuhn_4d_global_morse_ok is True
    assert r61_s.passed_all_assertions is True and r63_s["passed_all_assertions"] is True
    assert r66_s["passed_all_assertions"] is True and r68_s["passed_all_assertions"] is True
    assert r78_s["passed"] is True and r99_s["all_passed"] is True and r108_s["all_passed"] is True
    assert r108_s["pillar4"]["max_2d4star_4th_moment_anisotropy"] == 0
    assert r108_s["pillar4"]["max_z4_4th_moment_anisotropy"] == 48

    # --- Ch. 8 fast live verifiers (~31s total) & GPU summary manifests ---
    from pft5.kerr_rn_horizon_pinchoff_fv_nogo_and_bz_supertrace import (
        verify_kerr_ergosphere_vs_zamo_horizon_pinchoff,
        verify_reissner_nordstrom_extremal_and_critical_charge,
    )
    from pft5.dag_staged_cert_bu_closures import (
        verify_knds_zeroth_law_quasilocal_mass_and_spindle_core,
    )
    from pft5.dag_round10_frontier_subclause_closures import (
        verify_relativistic_radial_pulsation_and_volkov_pp_wave_closure,
    )
    from pft5.dag_round18_love_echoes_and_void_cosmo_closures import (
        verify_bps_skyrme_tov_fold_pulsation_and_tidal_curve,
        verify_hinderer_love_bh_nullity_and_stretched_horizon_echoes,
    )
    from pft5.dag_round20_chiral_ctau_2loop_kerr_and_bell_closures import (
        verify_hartle_thorne_iloveq_and_kerr_boltzmann_quenching,
    )
    from pft5.dag_round99_os_regulator_universality_and_redheffer_echo_cavity import (
        verify_l4417_l7314_full_closure,
    )
    from pft5.dag_round101_single_sigma_rhf_variational_consistency_and_calibrated_eos import (
        run_round101_fast_smoke,
    )
    from pft5.dag_round127_u06_dynamical_hawking_evaporation_unruh_effect_and_hadamard_stress_closure import (
        run_round127_fast_smoke,
    )
    from pft5.dag_round132_u02a_su3_deconfinement_cfl_closure import (
        run_round132_fast_smoke,
    )

    f12_bssn = json.loads(
        (m_dir / "f12_cross_sector_box_upgrades_summary.json").read_text(encoding="utf-8")
    )["block_a_bssn_merger"]
    f10 = json.loads(
        (m_dir / "f10_supranuclear_dbhf_skyrmion_eos_summary.json").read_text(encoding="utf-8")
    )
    u02a = json.loads(
        (m_dir / "u02a_quenched_su3_deconfinement_cfl_eos_summary.json").read_text(encoding="utf-8")
    )
    r_kz = verify_kerr_ergosphere_vs_zamo_horizon_pinchoff()
    r_rn = verify_reissner_nordstrom_extremal_and_critical_charge()
    r_knds = verify_knds_zeroth_law_quasilocal_mass_and_spindle_core()
    r_puls = verify_relativistic_radial_pulsation_and_volkov_pp_wave_closure()
    r_hind = verify_hinderer_love_bh_nullity_and_stretched_horizon_echoes()
    r_css = verify_bps_skyrme_tov_fold_pulsation_and_tidal_curve()
    r_ht = verify_hartle_thorne_iloveq_and_kerr_boltzmann_quenching()
    r99_full = verify_l4417_l7314_full_closure(quick=True)
    r101_s = run_round101_fast_smoke()
    r127_s = run_round127_fast_smoke()
    r132_s = run_round132_fast_smoke()
    assert r_knds.knds_zeroth_law_res == 0 and r_knds.kn_smarr_first_law_res == 0
    assert r_puls.radial_kinetic_sturm_liouville_res == 0 and r_puls.flat_omega0_sq > 0
    assert r_hind.passed_all_assertions is True and r_css.passed_all_assertions is True
    assert r_ht.passed_all_assertions is True and r99_full["all_passed"] is True
    assert r101_s["all_passed"] is True and r127_s["all_passed"] is True and r132_s["all_passed"] is True
    assert f10["all_gates_passed"] is True and u02a["all_gates_passed"] is True

    # --- Ch. 9 fast live verifiers (~34s total) & F-12 Block D QED manifest ---
    from pft5.sodalite_dual_maxwell_ice_and_tvor_crystallography import (
        verify_dual_tdel_sodalite_maxwell_and_zero_birefringence,
    )
    from pft5.dag_staged_cert_bu_closures import (
        verify_dual_isospectrality_symanzik_ym_and_ward,
    )
    from pft5.dag_round11_c_and_cross_sector_closures import (
        verify_continuum_whitney_nedelec_feec_supertrace_and_birefringence_contrast,
    )
    from pft5.dag_round13_auto_sweep_closures import (
        verify_symanzik_photon_gluon_isospectrality,
    )
    from pft5.native_gauged_kd_belinfante_stress_and_s3_rotor_closure import (
        verify_native_gauged_tvor_kd_landau_and_minimal_coupling,
    )
    from pft5.dag_round16_qm_gauge_closures import (
        verify_ohd_bcc_unitary_automaton_and_z2_flux_loop_car,
    )
    from pft5.dag_round11_ab_quantum_chiral_and_kport_closures import (
        verify_native_tvor_lattice_1loop_qed_beta_and_schwinger_eh,
    )
    from pft5.dag_round12_clusters_dns_anomaly_and_automaton import (
        verify_tvor_abj_chiral_anomaly_spectral_flow_and_gyraton_berry_phase,
    )
    from pft5.dag_round15_frontier_closures import (
        verify_two_loop_qed_eft_benchmark_and_bdr_quadrature,
    )
    from pft5.dag_round17_bulk_z2_4d_su2_and_tier_m_closures import (
        verify_dispersive_hvp_wzw_anomaly_and_pion_pole_hlbl,
    )
    from pft5.dag_round46_continuum_lattice_qed_landau_shield_and_skyrme_hvp_hlbl import (
        run_round46_fast_smoke,
    )
    from pft5.dag_round55_native_lattice_qed_magnetic_vertex_tmr_hvp_and_multiloop_closure import (
        run_round55_fast_smoke,
    )
    from pft5._round123_u04_atomic_dirac_kamchatnov_hopf_dhf_and_supercritical_closure import (
        verify_pillar2_core_regular_dirac_bvp_uehling_and_supercritical_diving_convergence_bu,
        verify_pillar3_closed_shell_kinetic_balance_dhf_and_hartree_self_interaction_nogo_bu,
        verify_pillar4_quarantined_empirical_crema_museum_dhf_and_supercritical_atoms,
    )
    from pft5.dag_round125_u09_cv_quantum_optics_sp2n_squeezed_vacua_hom_and_dynamical_casimir_closure import (
        run_round125_fast_smoke,
    )
    from pft5.dag_round126_u12_nonperturbative_strong_field_qed_schwinger_magnetar_birefringence_and_luxe_closure import (
        run_round126_fast_smoke,
    )
    from pft5._round126_u12_nonperturbative_strong_field_qed_schwinger_magnetar_birefringence_and_luxe_closure import (
        _ALPHA_BU as _R126_ALPHA_BU,
        _eh_refractive_indices_r126,
    )

    f12_qed = json.loads(
        (m_dir / "f12_cross_sector_box_upgrades_summary.json").read_text(encoding="utf-8")
    )["block_d_2loop_qed_tmr"]
    r_tdel = verify_dual_tdel_sodalite_maxwell_and_zero_birefringence()
    r_iso_ward = verify_dual_isospectrality_symanzik_ym_and_ward()
    r_feec = verify_continuum_whitney_nedelec_feec_supertrace_and_birefringence_contrast()
    r_pg_iso = verify_symanzik_photon_gluon_isospectrality()
    r_gkd = verify_native_gauged_tvor_kd_landau_and_minimal_coupling()
    r_ohd_auto = verify_ohd_bcc_unitary_automaton_and_z2_flux_loop_car()
    r_tvor_1l = verify_native_tvor_lattice_1loop_qed_beta_and_schwinger_eh()
    r_abj = verify_tvor_abj_chiral_anomaly_spectral_flow_and_gyraton_berry_phase()
    r_2l_bdr = verify_two_loop_qed_eft_benchmark_and_bdr_quadrature()
    with contextlib.redirect_stdout(io.StringIO()):
        r_hvp_hlbl = verify_dispersive_hvp_wzw_anomaly_and_pion_pole_hlbl()
    r46_s = run_round46_fast_smoke()
    r55_s = run_round55_fast_smoke()
    r123_p2 = verify_pillar2_core_regular_dirac_bvp_uehling_and_supercritical_diving_convergence_bu(quick=False)
    r123_p3 = verify_pillar3_closed_shell_kinetic_balance_dhf_and_hartree_self_interaction_nogo_bu(quick=True)
    r123_p4 = verify_pillar4_quarantined_empirical_crema_museum_dhf_and_supercritical_atoms(quick=True)
    r125_s = run_round125_fast_smoke()
    r126_s = run_round126_fast_smoke()
    import math as _math
    _no_100, _, _ = _eh_refractive_indices_r126(100.0, n_panels=192)
    eh_no_overshoot_100 = ((7.0 * _R126_ALPHA_BU / (90.0 * _math.pi)) * (100.0 ** 2)) / _no_100
    assert r_tdel.sodalite_blowup_exact is True and r_ohd_auto.passed_all_assertions is True
    assert r_hvp_hlbl.passed_all_assertions is True
    assert r46_s.passed_all_assertions is True and r55_s.passed_all_assertions is True
    assert r123_p2["pillar2_passed"] is True and r123_p3["pillar3_passed"] is True and r123_p4["pillar4_passed"] is True
    assert r125_s["all_passed"] is True and r126_s["all_passed"] is True

    # --- Ch. 10 fast live verifiers (~24s total) & F-12 Block C chiral-SMG manifest ---
    from pft5.dag_round10_frontier_subclause_closures import (
        verify_bipartite_strong_cp_zero_and_anomaly_kappa_cw_lock,
    )
    from pft5.dag_round11_ab_quantum_chiral_and_kport_closures import (
        verify_pati_salam_shamir_dw_and_overlap_ginsparg_wilson,
    )
    from pft5.dag_round13_auto_sweep_closures import (
        verify_oh_fiber_weyl_automorphism_bilinear_nogo_and_quartic_smg,
    )
    from pft5.dag_round15_frontier_closures import (
        verify_ohd_double_cover_bcc_single_taste_chiral_dw_and_smg,
        verify_tvor_and_ohd_bcc_spin32_nullity_and_rotor_causality,
    )
    from pft5.dag_round16_qm_gauge_closures import (
        verify_witten_su2_global_anomaly_and_custodial_rho,
    )
    from pft5.dag_round17_bulk_z2_4d_su2_and_tier_m_closures import (
        verify_rarita_schwinger_nogo_and_pascalutsa_tjon_decoupling,
    )
    from pft5.dag_round51_chiral_16weyl_smg_thermodynamic_limit_closures import (
        run_round51_fast_smoke,
    )
    from pft5.dag_round60_unquenched_chiral_smg_pfaffian_phase_gpr_composite_mirror_and_pms_shamir import (
        run_round60_fast_smoke,
    )
    from pft5.dag_round65_yang_mills_chiral_smg_and_simplicial_qg_math_postulate_boundaries import (
        run_round65_fast_smoke,
    )
    from pft5.dag_round105_hall_rasin_vub_nogo_open_chain_strong_cp_and_cogenesis_cp_sign import (
        run_round105_full_verification,
    )
    from pft5._round130_u14_discrete_cpt_lattice_algebra_and_antimatter_closure import (
        verify_pillar2_ohd_2d4star_discrete_cpt_shamir_smg_and_furry_bu,
        verify_pillar3_antihydrogen_spectroscopy_bps_skyrme_mass_and_curved_dirac_wep_bu,
        verify_pillar4_quarantined_empirical_alpha2_base_and_alphag_confrontation,
    )

    f12_smg = json.loads(
        (m_dir / "f12_cross_sector_box_upgrades_summary.json").read_text(encoding="utf-8")
    )["block_c_chiral_smg"]
    with contextlib.redirect_stdout(io.StringIO()):
        r_bip = verify_bipartite_strong_cp_zero_and_anomaly_kappa_cw_lock()
        r_ps_dw = verify_pati_salam_shamir_dw_and_overlap_ginsparg_wilson()
        r_oh_smg = verify_oh_fiber_weyl_automorphism_bilinear_nogo_and_quartic_smg()
        r_ohd_dw = verify_ohd_double_cover_bcc_single_taste_chiral_dw_and_smg()
        r_s32_null = verify_tvor_and_ohd_bcc_spin32_nullity_and_rotor_causality()
        r_witten = verify_witten_su2_global_anomaly_and_custodial_rho()
        r_rs_pt = verify_rarita_schwinger_nogo_and_pascalutsa_tjon_decoupling()
    r51_s = run_round51_fast_smoke()
    r60_s = run_round60_fast_smoke()
    r65_s = run_round65_fast_smoke()
    r105_f = run_round105_full_verification()
    r130_p2 = verify_pillar2_ohd_2d4star_discrete_cpt_shamir_smg_and_furry_bu(quick=False)
    r130_p3 = verify_pillar3_antihydrogen_spectroscopy_bps_skyrme_mass_and_curved_dirac_wep_bu(quick=False)
    r130_p4 = verify_pillar4_quarantined_empirical_alpha2_base_and_alphag_confrontation(r130_p2, r130_p3)
    assert r_bip.anomaly_unique_solution_ok is True and r_ps_dw.all_16_anomalies_zero is True
    assert r_ohd_dw.passed_all_assertions is True and r_witten.passed_all_assertions is True
    assert r_rs_pt.passed_all_assertions is True and r_s32_null.strictly_subluminal is True
    assert r51_s["passed_all_assertions"] is True and r60_s.passed_all_assertions is True
    assert r65_s["sympy"]["all_6_anomalies_zero"] is True and r105_f["all_passed"] is True
    assert r130_p2["pillar2_passed"] is True and r130_p3["pillar3_passed"] is True and r130_p4["pillar4_passed"] is True

    # --- Ch. 11 fast live verifiers (~23s total) & F-07/F-09 Colab manifests ---
    from pft5.dag_round100_ew_riccati_sensitivity_and_up_quark_color_singlet_closure import (
        run_round100_full_verification,
    )
    from pft5.dag_round93_unified_ps_quark_lepton_basis_alignment_bottom_tau_and_sequential_seesaw_rg import (
        verify_l5224_fast_smoke,
    )
    from pft5.dag_round121_u01_u10_mchm5_fcnc_edm_ewpo_and_low_q2_weak_closure import (
        run_round121_full_verification,
    )
    from pft5.dag_round122_u05_mchm5_ewpt_sphaleron_and_lisa_gw_closure import (
        run_round122_full_verification,
    )
    from pft5.dag_round129_u13_matter_enhanced_msw_neutrino_resonance_and_nsi_bounds_closure import (
        run_round129_full_verification,
    )
    from pft5._round128_u11_medium_heavy_nuclear_rhb_magic_shells_beta_decay_and_rprocess_closure import (
        verify_pillar4_quarantined_frib_ame2020_magic_nuclei_skins_gtgr_and_rprocess_confrontation,
    )

    f07_obs = json.loads(
        (m_dir / "f07_su4_quenched_summary.json").read_text(encoding="utf-8")
    )["observables"]["pure_bu_and_quarantined_p4"]
    f09_obs = json.loads(
        (m_dir / "f09_a7_nonlocal_rgm_3nf_summary.json").read_text(encoding="utf-8")
    )["observables"]["pure_bu_and_quarantined_p4"]
    with contextlib.redirect_stdout(io.StringIO()):
        r100_f = run_round100_full_verification()
        r93_s = verify_l5224_fast_smoke()
        r121_f = run_round121_full_verification()
        r122_f = run_round122_full_verification()
        r129_f = run_round129_full_verification()
        r128_p4 = verify_pillar4_quarantined_frib_ame2020_magic_nuclei_skins_gtgr_and_rprocess_confrontation(
            quick=True
        )
    assert r100_f["all_passed"] is True and r93_s["passed"] is True
    assert r121_f["all_passed"] is True and r122_f["all_passed"] is True
    assert r129_f["all_passed"] is True and r128_p4["pillar4_passed"] is True

    # --- Ch. 12 fast live verifiers (~11s total) & F-08/U-07 Colab manifests ---
    from pft5.dag_round106_frustrated_pi_four_form_kubo_cluster_decoherence_and_harvey_turner_cogenesis import (
        run_round106_full_verification,
    )
    from pft5.dag_round82_kr_kination_starobinsky_ns_nonsusy_4form_desi_dr2_and_birefringence import (
        run_round82_fast_smoke,
    )
    from pft5.dag_round91_weyl_kr_preheating_kination_all_k_qhopfion_screening_and_4form_charge_closure import (
        run_round91_fast_smoke,
    )
    from pft5.dag_round94_four_form_wv_portal_grain_wall_kinetic_jeans_and_seam_compliance_screening_closure import (
        run_round94_fast_smoke,
    )
    from pft5.dag_round37_qhopfion_stroboscopic_shamir_and_weber_dk_closures import (
        verify_l816_isorotating_qhopfion_cap_stabilization_closure,
    )

    f08_obs = json.loads(
        (m_dir / "f08_preheating_grainwall_summary.json").read_text(encoding="utf-8")
    )["observables"]["pure_bu_and_quarantined_p4"]
    u07_doc = json.loads(
        (m_dir / "u07_precrystallization_genesis_fnl_summary.json").read_text(encoding="utf-8")
    )
    with contextlib.redirect_stdout(io.StringIO()):
        r106_f = run_round106_full_verification()
        r82_s = run_round82_fast_smoke()
        r91_s = run_round91_fast_smoke()
        r94_s = run_round94_fast_smoke()
        r37_q = verify_l816_isorotating_qhopfion_cap_stabilization_closure()
    assert r106_f["all_passed"] is True and r82_s["passed"] is True
    assert r91_s["all_passed"] is True and r94_s["all_passed"] is True
    assert r37_q.passed_all_assertions is True

    # --- Ch. 13 fast live verifiers (~9s total) & F-06/F-11 Colab manifests ---
    from pft5.dag_round103_cassini_gaia_nogo_thaw_qumond_s8_and_stueckelberg_dirac_bergmann import (
        run_round103_fast_smoke,
    )
    from pft5.dag_round107_nonlinear_curved_dirac_bergmann_zero_param_bao_wigner_seitz_s8_and_low_l_isw import (
        run_round107_full_verification,
    )
    from pft5.dag_round110_unified_three_scale_master_dielectric_operator_and_six_regime_closure import (
        run_round110_full_verification,
    )
    from pft5.dag_round131_u15_fundamental_constant_constancy_and_microscope_wep_closure import (
        run_round131_full_verification,
    )
    from pft5.dag_round111_tier1_structural_lean4_keystone_upgrade_and_dag_coupling import (
        run_round111_full_verification,
    )

    f06_obs = json.loads(
        (m_dir / "f06_qumond_nbody_summary.json").read_text(encoding="utf-8")
    )["observables"]["pure_bu_and_quarantined_p4"]
    f11_doc = json.loads(
        (m_dir / "f11_gaia_wide_binary_mcmc_summary.json").read_text(encoding="utf-8")
    )
    with contextlib.redirect_stdout(io.StringIO()):
        r103_s = run_round103_fast_smoke()
        r107_f = run_round107_full_verification()
        r110_f = run_round110_full_verification()
        r131_f = run_round131_full_verification()
        r111_f = run_round111_full_verification()
    assert r103_s["all_passed"] is True and r107_f["all_passed"] is True
    assert r110_f["all_passed"] is True and r131_f["all_passed"] is True

    # --- Particle Atlas (ATLAS-01) auto-exported macros: R109 AST, R69, DC-03..05, R151 Block A ---
    import ast as _ast

    from pft5.dag_round69_triaxial_3gen_composite_split_spectrum_shamir_nonsusy_unification_and_phiS9_ewsb import (
        verify_round69_fast_smoke,
    )
    from pft5._round137_dc03_twoloop_weinberg_seesaw_majorana_phases_and_blind_neutrino_closure import (
        _run_pillar4_quarantined_twoloop_blind_neutrino_confrontation,
    )
    from pft5._round138_dc04_absolute_yukawa_normalization_bounds_and_alpha_ge_closure import (
        _IMP_ROUND138_YUKAWA_BENCHMARKS,
        _run_pillar4_quarantined_absolute_yukawa_and_alpha_ge_confrontation,
    )
    from pft5._round139_dc05_twoloop_2d4star_matching_3loop_rg_mw_and_alpha_gew_closure import (
        _run_pillar4_quarantined_dc05_colab_and_physical_closure,
        verify_pillar1_dc05_sympy_identities_bu,
    )
    from pft5._round151_coupled_gauge_gravity_spectral_and_plebanski_coframe_closure import (
        _run_block_a_2d4star_a1_a2_bu,
    )
    from pft5._round159_tvor_vortex_core_quantization_and_casimir_boundary_closure import (
        _A_UV_BJ_PORT_BU,
        _A_UV_DIFFUSE_BELT3D_BU,
        _A_UV_THIN_HORN_BU,
    )

    r109_src = (
        project_root
        / "src"
        / "pft5"
        / "_round109_master_action_ontological_reduction_and_frozen_parameter_spine.py"
    ).read_text(encoding="utf-8")
    r109_tree = _ast.parse(r109_src)
    r109_pol_dicts: Dict[str, Dict[str, int]] = {}
    for _node in _ast.walk(r109_tree):
        if (
            isinstance(_node, _ast.Assign)
            and len(_node.targets) == 1
            and isinstance(_node.targets[0], _ast.Name)
            and _node.targets[0].id in ("true_uv_pols", "spurious_overcount")
        ):
            r109_pol_dicts[_node.targets[0].id] = _ast.literal_eval(_node.value)
    uv_pol_map = r109_pol_dicts["true_uv_pols"]
    sp_pol_map = r109_pol_dicts["spurious_overcount"]
    assert sum(uv_pol_map.values()) == p1_109["true_uv_polarizations"]
    assert sum(sp_pol_map.values()) == p1_109["ng161a_spurious_overcount"]

    with contextlib.redirect_stdout(io.StringIO()):
        r69_s = verify_round69_fast_smoke()
        r137_p4 = _run_pillar4_quarantined_twoloop_blind_neutrino_confrontation(quick=True)
        r138_p4 = _run_pillar4_quarantined_absolute_yukawa_and_alpha_ge_confrontation(quick=False)
        r139_p1 = verify_pillar1_dc05_sympy_identities_bu()
        r139_p4 = _run_pillar4_quarantined_dc05_colab_and_physical_closure(r139_p1)
        r151_ba = _run_block_a_2d4star_a1_a2_bu()
        # Batch 15 fast extractors (DC-01, DC-02, FP-06, FP-08, FP-09, UV-06, F-13a-1..3)
        from pft5._round135_dc01_absolute_baryon_to_photon_ratio_kr_torsion_cogenesis_closure import (
            _run_pillar4_quarantined_eta_b_and_lean_audit,
        )
        from pft5._round136_dc02_primordial_cmb_as_seeley_dewitt_r2_nogo_and_mukhanov_sasaki_closure import (
            _run_pillar4_quarantined_cmb_as_confrontation,
        )
        from pft5._round142_fp06_bekenstein_hawking_quarter_jacobson_clausius_horizon_ice_and_gsl_closure import (
            run_pillar2_deterministic_bh_quarter_gsl_verifications as _r142_p2_fn,
            run_pillar4_quarantined_empirical_confrontation as _r142_p4_fn,
        )
        from pft5._round146_fp08_nonspherical_raychaudhuri_singularity_evasion_and_kerr_no_hair_closure import (
            run_pillar4_quarantined_empirical_confrontation as _r146_p4_fn,
        )
        from pft5._round147_fp09_thooft_anomaly_matching_ps_int_mchm5_closure import (
            run_pillar4_quarantined_empirical_confrontation as _r147_p4_fn,
        )
        from pft5._round158_chi_crystallization_matching_and_amy_lpm_kinetic_baryogenesis_closure import (
            run_pillar4_quarantined_eft_confrontation as _r158_p4_fn,
        )
        from pft5._round160_f13a1_su4_bse_faddeev_chimera_baryon_closure import (
            run_pillar2_continuum_su4_bse_faddeev_bu as _r160_p2_fn,
            run_pillar4_quarantined_eft_confrontation as _r160_p4_fn,
        )
        from pft5._round163_th01_graded_plenum_superconnection_and_bottom_up_rigidity_closure import (
            run_pillar2_pure_bu_closures_bu as _r163_p2_fn,
            run_pillar4_quarantined_rigidity_confrontation as _r163_p4_fn,
        )
        from pft5._round164_th02_brst_bv_lsz_callan_symanzik_weinberg_witten_coleman_mandula_and_mermin_wagner_closure import (
            run_pillar1_sympy_master_equations_bu as _r164_p1_fn,
            run_pillar2_pure_bu_closures_bu as _r164_p2_fn,
            run_pillar3_sharp_nogo_milestones_bu as _r164_p3_fn,
            run_pillar4_quarantined_master_equation_confrontation as _r164_p4_fn,
        )
        r135_p4 = _run_pillar4_quarantined_eta_b_and_lean_audit(quick=True)
        r136_p4 = _run_pillar4_quarantined_cmb_as_confrontation(quick=True, compile_lean=False)
        r142_p2 = _r142_p2_fn()
        r142_p4 = _r142_p4_fn()
        r146_p4 = _r146_p4_fn()
        r147_p4 = _r147_p4_fn()
        r158_p4 = _r158_p4_fn({"passed": True}, {"passed": True}, compile_lean=False)
        r160_p2 = _r160_p2_fn()
        r160_p4 = _r160_p4_fn(r160_p2)
        r163_p2 = _r163_p2_fn()
        r163_p4 = _r163_p4_fn(r163_p2, {"passed": True}, compile_lean=False)
        r164_p1 = _r164_p1_fn()
        r164_p2 = _r164_p2_fn()
        r164_p3 = _r164_p3_fn(r164_p1, r164_p2)
        r164_p4 = _r164_p4_fn(r164_p2, r164_p3, compile_lean=False)
    f13a2_doc = json.loads(
        (project_root / "scripts" / "colab" / "manifests" / "f13a2_su4_valence_spectroscopy_summary.json").read_text(
            encoding="utf-8"
        )
    )
    f13a3_doc = json.loads(
        (project_root / "scripts" / "colab" / "manifests" / "f13a3_su4_dynamical_rhmc_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert r69_s.passed_all_assertions is True and r69_s.dim_ok is True
    assert r137_p4["pillar4_passed"] is True
    assert r138_p4["passed"] is True
    assert r139_p1["passed"] is True and r139_p4["passed"] is True
    assert r151_ba["ok"] is True
    assert r135_p4["pillar4_passed"] is True and r136_p4["observational_ok"] is True
    assert r142_p2["passed"] is True and r142_p4["passed"] is True and r146_p4["passed"] is True and r147_p4["passed"] is True
    assert r158_p4["passed"] is True and r160_p2["passed"] is True and r160_p4["passed"] is True
    assert r163_p2["passed"] is True and r163_p4["passed"] is True
    assert r164_p1["passed"] is True and r164_p2["passed"] is True and r164_p3["passed"] is True and r164_p4["passed"] is True

    # Exact L5.2.15 composite Weyl counts (asserted against R69 dim_ok algebra)
    ps_int_weyl = 2 * 8 + 3 * 3 + 2 * 4
    ps_comp_uv_weyl = 3 * (15 + 3 + 3 + 6 + 4)
    assert ps_int_weyl == 33 and ps_comp_uv_weyl == 93
    a0_horn_times_dk_sq = 4.0 * (17.0 + 12.0 * math.sqrt(2.0)) / 3.0
    a_uv_zcore_horn_r151 = a0_horn_times_dk_sq / (float(r139_p4["x_eq_2l"]) ** 2)

    # Extract c_rho_stab from Round 134 pure verifier source deterministically
    r134_src = (
        project_root
        / "src"
        / "pft5"
        / "_round134_u07_precrystallization_disordered_plenum_genesis_and_fnl_closure.py"
    ).read_text(encoding="utf-8")
    m_crho = re.search(r"c_rho_stab\s*=\s*([0-9]+\.[0-9]+)", r134_src)
    if not m_crho:
        raise ValueError("Could not parse c_rho_stab from Round 134 verifier")
    c_rho_stab = float(m_crho.group(1))

    nogo_txt = (project_root / "docs" / "vpft_nogo_ledger.md").read_text(encoding="utf-8")
    nogo_tags = sorted(set(re.findall(r"\bNG-[A-Z]+\.\d+[a-z]*\b", nogo_txt)))
    decl_lines, lean_axioms, lean_max_sec = _build_lean_line_map(project_root / "formal" / "VPFTCore.lean")

    active_ids = [nid for nid in dag.nodes if eval_map[nid].effective_status != "EXPLORATORY"]
    expl_count = len(dag.nodes) - len(active_ids)
    certified_bu_count = sum(
        1 for nid in active_ids if eval_map[nid].effective_status == "CERTIFIED_BU"
    )
    pure_bu_count = sum(
        1
        for nid in active_ids
        if eval_map[nid].effective_status in {"CERTIFIED_BU", "IMPORT_VALID_BU", "NOGO_MILESTONE"}
    )
    gov_eft_count = sum(
        1
        for nid in active_ids
        if eval_map[nid].effective_status in {"CONDITIONAL_EFT", "IMPORT_VALID_EFT"}
    )
    nogo_node_count = sum(
        1 for nid in active_ids if eval_map[nid].effective_status == "NOGO_MILESTONE"
    )
    import_bu_count = sum(
        1 for nid in active_ids if eval_map[nid].effective_status == "IMPORT_VALID_BU"
    )

    # Scientific notation helper compatible with LaTeX math mode
    def _sci(val: float, digits: int = 4) -> str:
        mant, exp = f"{val:.{digits}e}".split("e")
        return rf"{mant} \times 10^{{{int(exp)}}}"

    macros: List[Tuple[str, str, str]] = [
        # --- Live DAG, Lean 4, and No-Go counts ---
        ("valDagTotalNodes", str(len(dag.nodes)), "Total Proof DAG nodes (L0-L8 + extended)"),
        ("valDagActiveNodes", str(len(active_ids)), "Active non-exploratory fundamental DAG nodes"),
        ("valDagCertifiedBUNodes", str(certified_bu_count), "Pure CERTIFIED_BU nodes"),
        ("valDagPureBUNodes", str(pure_bu_count), "Total BU-tier nodes (CERTIFIED_BU + IMPORT_VALID_BU + NOGO_MILESTONE)"),
        ("valDagImportBUNodes", str(import_bu_count), "Tier-1 IMPORT_VALID_BU contracts"),
        ("valDagGovEFTNodes", str(gov_eft_count), "Governed EFT nodes (CONDITIONAL_EFT + IMPORT_VALID_EFT)"),
        ("valDagExploratoryNodes", str(expl_count), "Quarantined EXPLORATORY sandbox nodes"),
        ("valDagNoGoNodes", str(nogo_node_count), "First-class NOGO_MILESTONE DAG nodes"),
        ("valDagChFourteenNodes", str(sum(1 for nid in eval_map if eval_map[nid].effective_status != "EXPLORATORY" and _classify_node_chapter(nid) == "Ch. 14")), "Active DAG nodes assigned to Ch. 14"),
        ("valNoGoTotalTags", str(len(nogo_tags)), "Indexed NG-* obstruction tags in vpft_nogo_ledger"),
        ("valLeanAxiomTargets", str(lean_axioms), "Core Lean 4 #print axioms targets"),
        ("valLeanMaxSection", str(lean_max_sec), "Highest numbered section in VPFTCore.lean"),
        # --- L6.0.4 Frozen zero-parameter spine & L1.1.11 pitch ---
        ("valXeqStar", f"{p3_109['x_eq_star']:.6f}", "Coupled 2D_4* FSI equilibrium pitch x_eq*"),
        ("valXeqBare", f"{p3_109['x_eq_bare']:.6f}", "Bare uncoupled equilibrium pitch x_eq^bare"),
        ("valDriftLinBarePct", f"{100.0 * p3_109['drift_lin_bare_vs_star']:.2f}", "Linear bare-vs-star drift (%)"),
        ("valDriftQuadBarePct", f"{100.0 * p3_109['drift_quad_bare_vs_star']:.2f}", "Quadratic bare-vs-star drift (%)"),
        ("valCIndGoldstone", "1/6", "Seeley-DeWitt Goldstone c_ind (xi = 0)"),
        ("valTCrossStar", f"{p3_109['t_cross_star']:.6f}", "SU(4)_c Riccati crossing scale t_cross*"),
        ("valEUVStarGeV", _sci(p4_109["e_uv_star_gev"], 4), "E_UV* in GeV"),
        ("valMPSStarGeV", _sci(p4_109["m_ps_star_gev"], 4), "M_PS* in GeV"),
        ("valFEWStarGeV", f"{p4_109['f_ew_star_gev']:,.2f}", "f_EW* in GeV"),
        ("valXiEWStar", f"{p4_109['xi_star']:.5f}", "MCHM5 compositeness parameter xi*"),
        ("valLambdaDEStarMeV", f"{p4_109['lambda_de_star_mev']:.3f}", "Lambda_DE*^(1/4) in meV"),
        # --- Ch. 1 Ontology, Spinodal, Buckingham-Pi, and Convergence ---
        ("valTrueUVPol", str(p1_109["true_uv_polarizations"]), "True UV propagating polarizations (L6.0.4)"),
        ("valNaiveAddPol", str(p1_109["naive_additive_polarizations"]), "Naive additive 19-field polarizations (NG-IV.161a)"),
        ("valSpuriousPol", str(p1_109["ng161a_spurious_overcount"]), "Spurious overcounted polarizations (NG-IV.161a)"),
        ("valPiOneStar", f"{p3_109['pi1_star']:.6f}", "Dimensionless invariant Pi_1*"),
        ("valPiTwoStar", f"{p3_109['pi2_star']:.6f}", "Dimensionless invariant Pi_2* (coupled x_eq*)"),
        ("valPiTwoBare", f"{p3_109['pi2_bare']:.6f}", "Uncoupled bare Pi_2^bare (NG-IV.161b)"),
        ("valPiTwoMixed", f"{p3_109['pi2_mixed']:.6f}", "Mixed bare/star Pi_2^mixed (NG-IV.161b)"),
        ("valPiTwoBareJumpPct", f"{100.0 * p3_109['pi2_bare_jump_rel']:.2f}", "Relative jump of Pi_2^bare vs Pi_2* (%)"),
        ("valPiTwoMixedDriftPct", f"{100.0 * p3_109['pi2_mixed_drift_rel']:.2f}", "Relative drift of Pi_2^mixed vs Pi_2* (%)"),
        ("valCWVRatio", f"{p3_109['c_wv_ratio']:.4f}", "Universal invariant ratio c_WV"),
        ("valSpinodalBound", f"{3.0**0.75:.6f}", "Exact universal vacuum cavitation bound 3^(3/4)"),
        ("valKDOpGap", f"{p2_109['kd_optical_gap']:.6f}", "Kahler-Dirac 44-mode optical gap sqrt(3)/2"),
        ("valHelmholtzOrder", f"{p2_109['helmholtz_p_order']:.3f}", "Yukawa-Helmholtz Schur BVP convergence order"),
        ("valRKFourRiccatiOrder", f"{p3_109['p_rk4']:.4f}", "RK4 convergence order for SU(4)_c Riccati flow"),
        ("valBZTtwoDfourOrder", f"{p3_109['p_bz']:.4f}", "2D_4* Brillouin-zone Richardson order"),
        ("valPCoupledOrder", f"{p3_109['p_coupled']:.4f}", "Coupled pitch root convergence order"),
        ("valHelmholtzGreenErrPct", f"{100.0 * p2_109['helmholtz_green_rel_err']:.4f}", "Yukawa-Helmholtz Green relative error (%)"),
        # --- L8.1.24-L8.1.29 Dielectric, Cosmology, & Track-1 Closures ---
        ("valLoneFourFPc", f"{p4_110['l1_4f_pc']:.3f}", "Master dielectric l_1 (4-form) in pc"),
        ("valLtwoKZPc", f"{p4_110['l2_kz_pc']:.3f}", "Master dielectric l_2 (KZ seam) in pc"),
        ("valRWSMpc", f"{p4_110['r_ws_mpc']:.3f}", "Peebles Wigner-Seitz screening radius R_WS in Mpc"),
        ("valSigmaZeroKms", f"{p4_110['sigma0_derived_kms']:.2f}", "Derived cluster velocity dispersion sigma_0 (km/s)"),
        ("valKTCritKeV", f"{p4_110['kt_crit_kev']:.3f}", "Kubo cluster critical temperature (keV)"),
        ("valRDragMpc", f"{p4_110['r_drag_eh98_mpc']:.2f}", "EH98 sound horizon r_d (Mpc)"),
        ("valSEightUnified", f"{p4_110['s8_vpft_unified_zero_llss']:.4f}", "L8.1.24 zero-L_LSS S_8*"),
        ("valSEightTotalMatterNoGo", f"{p4_110['s8_total_matter_nogo']:.4f}", "L8.1.24 total-matter S_8 foil"),
        ("valSEightNBody", f"{f06['block_a_pm_nbody']['s8_vpft_box']:.4f}", "F-06 256^3 L4 triaxial PM raw-box sigma_8 (s8_vpft_box)"),
        ("valSEightNBodyNoGo", f"{f06['block_a_pm_nbody']['s8_nogo_box']:.4f}", "F-06 untruncated total-matter raw-box sigma_8 foil (s8_nogo_box)"),
        ("valKappaHom", f"{f08['block_b_kz_homogenization_and_spin_dressing']['kz_3d_homogenization']['kap_coh_hom']:.5f}", "F-08 KZ grain-wall kappa_hom"),
        ("valEllFourFHomPc", f"{f08['block_b_kz_homogenization_and_spin_dressing']['kz_3d_homogenization']['ell_4f_hom_spine_pc']:.4f}", "F-08 homogenized ell_4F (pc)"),
        ("valDeltaNeffPGW", f"{f08['block_a_preheating_and_symplectic_11comp']['cosmo_confrontation']['N_11_symplectic_3d']['dneff_pgw']:.4f}", "F-08 11-component symplectic Delta N_eff"),
        ("valNSPreheat", f"{f08['block_a_preheating_and_symplectic_11comp']['cosmo_confrontation']['N_11_symplectic_3d']['n_s']:.4f}", "F-08 preheating n_s"),
        ("valTensorRPreheat", f"{f08['block_a_preheating_and_symplectic_11comp']['cosmo_confrontation']['N_11_symplectic_3d']['r_005']:.4f}", "F-08 preheating r_0.05"),
        ("valGaiaSimpleQumondExclSigma", f"{f11['model_selection']['z_exclude_qumond']:.2f}", "F-11 Gaia DR3 Simple-QUMOND exclusion (sigma)"),
        ("valMicroscopePullSigma", f"{p4_131['pulls']['microscope_ti_pt']:.3f}", "U-15 MICROSCOPE Ti-Pt pull (sigma)"),
        ("valMaxConstancyPullSigma", f"{p4_131['max_empirical_pull_sigma']:.3f}", "U-15 max pull across 12 constancy checks (sigma)"),
        ("valABounce", f"{u07['block_a_bounce_and_eos']['cold_bounce_k_plus1']['finest']['a_bounce']:.4f}", "U-07 curved k=+1 NEC bounce scale factor a_B"),
        ("valPostBounceEFolds", f"{u07['block_a_bounce_and_eos']['cold_bounce_k_plus1']['post_bounce_washout']['n_efolds_post_bounce']:.2f}", "U-07 post-bounce e-folds"),
        ("valCRhoStab", f"{c_rho_stab:.2f}", "U-07 Schur-IMEX SBDF2 density stabilization c_rho_stab"),
        ("valXiWashPct", f"{100.0 * u07['block_b_3d_ns_madelung_washout']['xi_washout_rel_diff']:.2f}", "U-07 256^3 NS-Madelung washout xi rel diff (%)"),
        ("valFNLLoc", f"{u07['block_c_3d_waterfall_fnl']['fnl_loc_total']:.5f}", "U-07 total f_NL^loc"),
        ("valFNLEq", f"{u07['block_c_3d_waterfall_fnl']['fnl_eq_total']:.5f}", "U-07 total f_NL^eq"),
        ("valFNLOrtho", f"{u07['block_c_3d_waterfall_fnl']['fnl_ortho_sr']:.5f}", "U-07 slow-roll f_NL^ortho"),
        ("valNSWaterfall", f"{u07['block_c_3d_waterfall_fnl']['n_s_pred']:.5f}", "U-07 Weyl-waterfall n_s"),
        ("valTensorRWaterfall", f"{u07['block_c_3d_waterfall_fnl']['r_005_pred']:.5f}", "U-07 Weyl-waterfall r_0.05"),
        # --- Ch. 2 Operational QM, Noether-Wick/BWB, Kelvin Kahler Dipole, & GKSL Interferometry ---
        ("valEtaHbarCirc", f"{r43.eta_hbar_circ:.6f}", "R43 circulation action ratio 8/(3 pi)"),
        ("valChshTsirelson", f"{r112['pillar3']['p3a_forward_bwb_k1_quantization']['chsh_k1_singlet']:.6f}", "R112 k=1 BWB singlet CHSH value 2 sqrt(2)"),
        ("valKreinMinProb", f"{p1a_112['krein_min_prob']:.1f}", "R112 Drop-P1 Krein minimum probability"),
        ("valKreinUnitaryLeak", f"{p1a_112['krein_unitary_leak']:.2f}", "R112 Drop-P1 Krein unitary leakage norm"),
        ("valNoetherWickRKFourOrder", f"{r112['pillar1']['p1b_noether_wick']['p_rk4']:.4f}", "R112 Noether-Wick RK4 convergence order"),
        ("valRealSymBlowup", f"{r112['pillar1']['p1b_noether_wick']['real_sym_norm_blowup']:.4f}", "R112 real-symmetric non-orthogonality defect ||U^T U - I_4||_F"),
        ("valBTSphereOrder", f"{r112['pillar3']['p3b_reverse_berezin_toeplitz_ladders']['p_s2']:.4f}", "R112 Berezin-Toeplitz S^2 quadrature order"),
        ("valBTGrTwoFourOrder", f"{r112['pillar3']['p3b_reverse_berezin_toeplitz_ladders']['p_gr24']:.4f}", "R112 Berezin-Toeplitz Gr(2,4) quadrature order"),
        ("valFoilOneMinEig", f"{r114['pillar2']['p2b_three_leg_collapse_foils']['foil1_g_eta_min_eig']:.4f}", "R114 Foil-1 indefinite metric min eigenvalue"),
        ("valFoilOneBlowup", f"{r114['pillar2']['p2b_three_leg_collapse_foils']['foil1_norm_blowup']:.4f}", "R114 Foil-1 non-positive norm blow-up"),
        ("valWuYangChernOrder", f"{r114['pillar3']['p3a_wu_yang_chern']['p_chern']:.4f}", "R114 3-grid Wu-Yang Chern integral convergence order"),
        ("valCPTwoWickOrder", f"{r114['pillar3']['p3b_cp2_kahler_rk4']['p_wick']:.4f}", "R114 CP^2 Kahler RK4 Wick flow order"),
        ("valCPTwoHamOrder", f"{r114['pillar3']['p3b_cp2_kahler_rk4']['p_ham']:.4f}", "R114 CP^2 Kahler RK4 Hamiltonian flow order"),
        ("valTvorWittenGap", f"{p2_124['gamma_opt_gap']:.6f}", "R124 combinatorial T_Vor Witten gap sqrt(2/3)"),
        ("valTvorBZMinGap", f"{p2_124['min_opt_gap_bz']:.6f}", "R124 BZ-minimum 44-band optical gap"),
        ("valGKSLTalbotOrder", f"{p2_124['p_tl']:.4f}", "R124 GKSL Talbot-Lau convergence order (full run)"),
        ("valGKSLVisExact", f"{p2_124['v_exact']:.6f}", "R124 exact GKSL Talbot-Lau visibility"),
        ("valQMOverRJLowT", _sci(p2_124["qm_over_rj_002"], 3), "R124 44-band BZ-avg energy ratio at T_BU=0.02 (full run)"),
        ("valQMOverRJUltraLowT", _sci(p2_124["qm_over_rj_001"], 3), "R124 44-band BZ-avg energy ratio at T_BU=0.01 (full run)"),
        ("valWelchMuThousand", f"{p3_124['welch_mu_1024_vs_606']:.5f}", "R124 Welch bound mu(1024 vs 606)"),
        ("valMonoRankDeficit", str(p3_124["mono_rank_deficit_1024"]), "R124 monolithic rank deficit (1024-606)"),
        ("valSimpLorentzOrder", f"{p3_124['p_simp_lorentz']:.4f}", "R124 Simpson Lorentzian colored-noise order"),
        ("valHeatColOverWhite", _sci(p3_124["heat_col_over_white"], 3), "R124 colored/white CSL heating ratio"),
        ("valKDTLIMassAmu", f"{p4_124['kdtli_mass_amu']:,.0f}", "R124 KDTLI macromolecule mass (amu)"),
        ("valOTIMAMassAmu", f"{p4_124['otima_mass_amu']:,.0f}", "R124 OTIMA macromolecule mass (amu)"),
        ("valKDTLIOverSixOhSix", f"{p4_124['kdtli_over_606']:.2f}", "R124 KDTLI mass / monolithic N_max=606"),
        ("valLISAMarginOrders", f"{p4_124['lisa_margin_orders']:.2f}", "R124 LISA Pathfinder margin (decades)"),
        ("valAdlerLISAExcl", _sci(p4_124["adler_lisa_excl_factor"], 2), "R124 Adler CSL LISA exclusion factor"),
        ("valLorentzXRaySupp", _sci(p4_124["lorentz_xray_suppression"], 2), "R124 Lorentzian X-ray suppression factor"),
        ("valQPPFAuRadiusNm", f"{p4_124['qppf_au_radius_nm']:.2f}", "R124 QPPF gold nanoparticle radius (nm)"),
        ("valVDPQPPFRatio", f"{p4_124['v_dp_au_over_env']:.4f}", "R124 QPPF DP visibility ratio V_DP/V_env"),
        # --- Ch. 3 BCC-Kelvin Crystallization, Disphenoid, Spin Ice, & Grain-Seam Transparency ---
        ("valGVTwinSymBreak", f"{r_gv.twin_sym_su3_breaking_norm:.4f}", "G_V SU(3)_c breaking norm on twin-sym P_+ (2 sqrt(6))"),
        ("valGVAnomalyMax", _sci(r_gv.max_su3_cubic_anomaly_512, 2), "Max SU(3)_c^3 anomaly across 512 channels"),
        ("valSpinIceLamOne", f"{r_ice.lam1:.4f}", "Sodalite spin-ice T_ice dominant eigenvalue lambda_1"),
        ("valSpinIceWInfPerVtx", f"{r_ice.w_inf_per_vtx:.5f}", "Spin-ice entropy per vertex W_inf^(1/12)"),
        ("valSpinIceXiZ", f"{r_ice.xi_z_cells:.5f}", "Spin-ice z-seam correlation length xi_ice (cells)"),
        ("valSpinIceChiLTwo", f"{r_ice.worm_chi_flux_l2:.4f}", "Spin-ice directed-loop flux variance (L=2)"),
        ("valSpinIceChiLThree", f"{r_ice.worm_chi_flux_l3:.4f}", "Spin-ice directed-loop flux variance (L=3)"),
        ("valSpinIceDeltaF", f"{math.log(r_ice.monopole_w_d1 / r_ice.monopole_w_d3):.4f}", "Spin-ice entropic attraction Delta F / (k_B T) (d=1 vs 3)"),
        ("valXSonicCportOne", f"{r37.x_sonic_cport1:.4f}", "Compressible subsonic ceiling x_sonic (c_port=1)"),
        ("valMarginKortOnly", f"{r37.margin_kort_only:.4f}", "Korteweg-only cavitation margin 6^(3/5)"),
        ("valMachSpinodalRatio", f"{r37.spinodal_ratio:.4f}", "L1.1.5 q_eq/q_spin at d_K/l_Pl = 1.2413"),
        ("valMachCportOne", f"{r37.ma_cport1:.5f}", "L1.1.5 Ma_Gamma at c_port=1"),
        ("valMachCportQuarter", f"{r37.ma_cport_quarter:.4f}", "L1.1.5 Ma_Gamma at c_port=1/4"),
        ("valMachRKFourOrder", f"{r37.p_rk4_relax:.4f}", "L1.1.5 viscoelastic RK4 relaxation order"),
        ("valXHardcore", f"{r41.x_hardcore:.5f}", "Disphenoid hard-core contact floor 3 sqrt(2)/4"),
        ("valXEqFuzzyZero", f"{r41.x_eq_0:.5f}", "Ab initio fuzzy-disphenoid pitch x_nuc^(0) = 4 pi/9"),
        ("valXEqHoppeFull", f"{r41.x_eq_full:.5f}", "Full 7th-deg Hoppe-Osmotic-4-Form pitch x_nuc^full"),
        ("valMaEqHoppeFull", f"{r41.ma_eq_full:.5f}", "Mach number Ma_Gamma at x_nuc^full"),
        ("valNGNinetySixAUVRatio", f"{r41.ng96a_uv_over_bcc_d0:.3f}", "NG-IV.96a UV/BCC ratio at D_VPFT=0"),
        ("valOsmoticUVRatio", f"{r41.osmotic_uv_over_bcc_d1:.3f}", "Bounded UV/BCC ratio with osmotic D_VPFT"),
        ("valNGNinetySixBMaMin", f"{r41.ng96b_ma_min:.3f}", "NG-IV.96b osmotic-only supersonic overshoot Ma_min"),
        ("valNucleationMinHess", f"{r41.min_global_hess:.6f}", "Global minimum bulk Hessian of 7th-deg equilibrium"),
        ("valNucleationRKFourOrder", f"{r41.p_rk4_7th:.4f}", "L1.1.9 7th-deg RK4 relaxation order"),
        ("valNSBccBraggPct", f"{100.0 * r41.bcc_bragg_32:.2f}", "32^3 NS-Madelung BCC <110> Bragg fraction (%)"),
        ("valNSScBraggPct", f"{100.0 * r41.sc_bragg_32:.3f}", "32^3 NS-Madelung SC Bragg fraction (%)"),
        ("valNSFccBraggPct", f"{100.0 * r41.fcc_bragg_32:.3f}", "32^3 NS-Madelung FCC Bragg fraction (%)"),
        ("valNSDriftSixteenTwentyFour", _sci(r41.drift_16_24, 2), "3D DNS energy drift 16^3 -> 24^3"),
        ("valNSDriftTwentyFourThirtyTwo", _sci(r41.drift_24_32, 2), "3D DNS energy drift 24^3 -> 32^3"),
        ("valNSRhoMin", f"{r41.rho_min_32:.4f}", "32^3 NS-Madelung minimum density rho_min"),
        ("valNSRhoMax", f"{r41.rho_max_32:.4f}", "32^3 NS-Madelung maximum density rho_max"),
        ("valNSSkewBcc", f"{r41.skew_bcc_16:.4f}", "16^3 NS-Madelung BCC skewness (w_3 > 0)"),
        ("valNSSkewSym", f"{r41.skew_sym_16:.4f}", "16^3 NS-Madelung symmetric skewness (w_3 = 0)"),
        ("valLaguerreLamMinTwentyThree", f"{r14.lam_min_perp_23:.3f}", "23-cell Laguerre Fiedler convexity lambda_min_perp"),
        ("valLaguerreDShapeQ", f"{r14.dshape_q_23_max:.4f}", "NG-IV.35 23-cell rigid-Gamma Q shape mismatch"),
        ("valLaguerreDShapeM", f"{r14.dshape_m_23_max:.4f}", "NG-IV.35 23-cell rigid-Gamma momentum mismatch"),
        ("valLaguerreDShapeD", f"{r14.dshape_d_23_max:.4f}", "NG-IV.35 23-cell rigid-Gamma DEC mismatch"),
        ("valLaguerreMatchedResQ", _sci(r14.l0_matched_res_q, 2), "L0 idler-matched residual delta_shape_Q"),
        ("valSHBccBraggPct", f"{100.0 * r14.bcc_bragg_frac_24:.2f}", "24^3 Swift-Hohenberg BCC Bragg fraction (%)"),
        ("valBicrystalIrregClosed", str(r21.total_irregular_cells_z2_closed), "Irregular seam cells with closed Z_2 Bianchi"),
        ("valBicrystalHodgeOrth", _sci(r21.worst_hodge_orthogonality_geom, 2), "Bicrystal worst geometric Hodge orthogonality"),
        ("valBicrystalLinkOrderMin", f"{r21.min_linking_order_p:.4f}", "Cross-seam KR linking min GL order"),
        ("valBicrystalLinkOrderMax", f"{r21.max_linking_order_p:.4f}", "Cross-seam KR linking max GL order"),
        ("valBicrystalLinkErr", _sci(r21.max_linking_err_N256, 2), "Cross-seam KR linking max error at N=256"),
        ("valBicrystalDipoleSlope", f"{r21.dipole_ols_slope:.4f}", "Exterior dipole OLS decay slope"),
        ("valIdlerMaxwellCsqMin", f"{r24.unrel_maxwell_c2_min:.7f}", "Bicrystal Maxwell cross-seam c^2 minimum"),
        ("valIdlerCNOrder", f"{r24.cn_order_400_800:.5f}", "Coupled idler Crank-Nicolson order (400->800)"),
        ("valIdlerSuppression", _sci(r24.suppression_dn_1p0_to_8p0, 2), "Idler energy suppression Omega_id/omega_0: 1->8"),
        ("valIdlerGappedDnH", _sci(r24.gapped_8p0_dn_H, 2), "Gapped (8x) idler transferred quanta Delta n_H"),
        ("valIdlerRandomWalkSlope", f"{r24.random_walk_slope:.4f}", "Multi-grain SO(3) random-walk slope"),
        ("valMiciusDeltaPhiRad", _sci(r24.micius_delta_phi_bound_rad, 3), "Diagnostic Micius 1203 km phase bound (rad)"),
        ("valMiciusClearanceLhaasoKtwo", f"{r24.micius_clearance_lhaaso_kdk2:.1f}", "Micius clearance decades (LHAASO, (kd_K)^2)"),
        ("valMiciusClearancePlanckKtwo", f"{r24.micius_clearance_planck_kdk2:.1f}", "Micius clearance decades (Planck, (kd_K)^2)"),
        ("valMiciusClearanceLhaasoKthree", f"{r24.micius_clearance_lhaaso_kdk3:.1f}", "Micius clearance decades (LHAASO, (kd_K)^3)"),
        ("valMiciusClearancePlanckKthree", f"{r24.micius_clearance_planck_kdk3:.1f}", "Micius clearance decades (Planck, (kd_K)^3)"),
        # --- Chapter 4 (L2.1.1-L2.2.9, L1.1.10-L1.1.11a) ---
        ("valHornKCrit", f"{r_horn.critical_confinement_stiffness_num:.4f}", "L2.1.1 Horn critical confinement stiffness K_crit"),
        ("valHornQuadErr", _sci(r_horn.numeric_quadratic_coeff_match_rel_err, 2), "L2.1.1 39/98 rectification match rel. error"),
        ("valHillSdThreshold", f"{r_hill.hill_exact_sd_threshold:.4f}", "L2.1.2_EXT Hill-sphere s_D threshold"),
        ("valHillOrderLtwo", f"{r_hill.hill_convergence_order_l2:.3f}", "L2.1.2_EXT 3-grid Euler Green L2 order"),
        ("valHillMaxErr", _sci(r_hill.hill_3grid_max_errors[2], 2), "L2.1.2_EXT 48^2 max error"),
        ("valBlochGapBound", f"{r_bloch.certified_optical_gap_lower_bound:.4f}", "L2.2.1 51^3 BZ certified optical gap lower bound"),
        ("valBlochSlopeOneZeroZero", f"{r_bloch.acoustic_slopes_by_direction['100']:.6f}", "L2.2.1 <100> acoustic slope (exact 4/3)"),
        ("valRtzMinPolyErr", _sci(r8_rt0.cubic_minpoly_err, 2), "L2.2.2 RT0 cubic minimal-poly residual"),
        ("valRtzBlochErr", _sci(r8_rt0.bloch_sound_c2_err, 2), "L2.2.2 RT0 Bloch sound speed c^2 error"),
        ("valBernGammaTwoRich", f"{r11_dt.bernoulli_gamma2_rich:.4f}", "L2.2.3 gamma=2 GP Bernoulli port stiffness"),
        ("valBernGammaThreeRich", f"{r11_dt.bernoulli_gamma3_rich:.4f}", "L2.2.3 gamma=3 BPS Bernoulli port stiffness"),
        ("valOseenZReTen", f"{r11_dt.oseen_z_re10:.4f}", "L2.2.3 Oseen wake Z/Z_Stokes at Re=10"),
        ("valLinStretchReTwenty", f"{r11_dt.linear_stretch_re20_z:.2f}", "L2.2.3 linear stretching negative Z at Re=20"),
        ("valNSDNSZReTwenty", f"{r12_ns.z_dns_re20_n24:.4f}", "L2.2.4 3D NS DNS Z/Z_Stokes at Re=20 (N=24)"),
        ("valNSDNSMeshDriftPct", f"{100.0 * r12_ns.mesh_drift_16_to_24:.2f}", "L2.2.4 16->24 mesh drift (%)"),
        ("valNSDNSLambErr", _sci(r12_ns.max_lamb_orthogonality_err, 2), "L2.2.4 Lamb orthogonality residual"),
        ("valBeltLamOneCurl", f"{r19_belt.lam1_p10:.6f}", "L2.2.5/L2.2.9 disphenoid H_0(curl) gap (p=10)"),
        ("valBeltArnoldNegEig", f"{r19_belt.arnold_100_neg_eig:.4f}", "NG-IV.49 unpinned <100> Arnold min eigenvalue"),
        ("valBeltLinGrowth", f"{r19_belt.lin_growth_rate_nmax2:.4f}", "NG-IV.49 linearized Euler growth rate"),
        ("valBeltTaylorCoeff", f"{r19_belt.c2_iso_taylor:.6f}", "L2.2.5 RT0 Beltrami quadratic Taylor coeff."),
        ("valBeltUniformSoftPct", f"{100.0 * r19_belt.uni_softening_08:.2f}", "L2.2.5 uniform-chirality softening at 0.8 lam_1 (%)"),
        ("valPorePhiHornPct", f"{100.0 * r29_pore.phi_horn:.3f}", "L2.2.6 Horn torus packing fraction (%)"),
        ("valPoreVoidHornPct", f"{100.0 * r29_pore.phi_int_horn:.3f}", "L2.2.6 Horn interstitial pore fraction (%)"),
        ("valPoreTauSmooth", f"{r29_pore.pore_tau_32:.4f}", "L2.2.6 32^3 smooth interstitial tortuosity"),
        ("valPoreTauSharp", f"{r29_pore.pore_tau_sharp32:.4f}", "L2.2.6 32^3 sharp interstitial tortuosity"),
        ("valPoreCavMargin", f"{r29_pore.cav_margin:.4f}", "L2.2.6 Korteweg cavitation safety margin"),
        ("valPoreKHRatio", f"{r29_pore.kh_m3_over_m1:.2f}", "NG-IV.78 KH mode m=3/m=1 growth ratio"),
        ("valPoreWeStable", f"{r29_pore.We_stable:.3f}", "L2.2.6 stabilized Weber number (< 2 pi)"),
        ("valPoreOpticalCIS", f"{r29_pore.c_IS2_z5:.5f}", "L2.2.6 Israel-Stewart bulk c_IS^2 at z=5"),
        ("valPoreCMBFreeze", _sci(r29_pore.cmb_log10_freezeout, 2), "L2.2.6 log10(Gamma_CMB/H_0) freeze-out"),
        ("valToneSwapUc", f"{r29_t1.t1_u_c:.6f}", "L2.2.7 T1 collapse threshold u_c(gamma=0.25)"),
        ("valToneSwapDeltaA", f"{r29_t1.t1_delta_A:.5f}", "L2.2.7 T1 interfacial area barrier Delta A"),
        ("valToneKramersSlope", f"{r29_t1.t1_kramers_slope:.4f}", "L2.2.7 Kramers Arrhenius slope"),
        ("valToneMAddRich", f"{r29_t1.m_add_rich:.4f}", "L2.2.7 4-grid Richardson squeeze-film added mass"),
        ("valToneMAddOrder", f"{r29_t1.m_add_p:.3f}", "L2.2.7 squeeze-film convergence order"),
        ("valToneDipoleSlope", f"{r29_t1.dipole_slope:.4f}", "L2.2.7 3D FFT dipolar inductance slope"),
        ("valToneHolErr", _sci(r29_t1.holonomy_err_256, 2), "L2.2.7 Magnus-Kelvin holonomy error (N=256)"),
        ("valToneDiagJxyS", f"{r29_t1.diagnostic_jxy_S:.4f}", "DIAGNOSTIC J_xy CHSH S value"),
        ("valBjerkSlopeMono", f"{r30_bj.slope_mono:.4f}", "L2.2.8 Bjerknes monopole 1/R slope"),
        ("valBjerkSlopeDip", f"{r30_bj.slope_dip:.4f}", "L2.2.8 dipole R^-3 slope"),
        ("valBjerkSlopeKK", f"{r30_bj.slope_kk_short:.4f}", "L2.2.8 4D KK short-range R^-2 slope"),
        ("valPeierlsMagTTwo", f"{r30_bj.m_abs_T2:.5f}", "L2.2.8 3D Peierls <|M|> at T/J=2"),
        ("valPeierlsMagTTen", f"{r30_bj.m_abs_T10:.5f}", "L2.2.8 paramagnetic <|M|> at T/J=10"),
        ("valPeierlsRenouTTwo", f"{r30_bj.T_renou_T2:.4f}", "DIAGNOSTIC Renou witness at T/J=2"),
        ("valPeierlsRenouTTen", f"{r30_bj.T_renou_T10:.4f}", "DIAGNOSTIC Renou witness at T/J=10"),
        ("valPeierlsLogPFlip", _sci(r30_bj.log10_p_flip_cmb, 3), "L2.2.8 log10(P_flip) across Hubble volume"),
        ("valFloquetRKOrder", f"{r30_bj.p_rk4_param:.4f}", "L2.2.8 parametric 2*Omega_0 RK4 order"),
        ("valFloquetBimodal", f"{r30_bj.bimodal_sep:.6f}", "L2.2.8 Z_2 bimodal separation"),
        ("valKportTWUnreg", f"{r42_kp.eta_tw_unreg_p10:.2f}", "NG-IV.97a unregularized Taylor-Woltjer eta_TW"),
        ("valKportMuNuc", f"{r42_kp.mu_nuc_dK:.6f}", "L2.2.9 locked mu_* d_K = pi/sqrt(2)"),
        ("valKportArnoldGap", f"{r42_kp.lmin_arnold_p10:.6f}", "L2.2.9 Arnold coercivity gap at mu_*"),
        ("valKportEtaRot", f"{r42_kp.eta_rot_p10:.5f}", "L2.2.9 rotational port inertia eta_K^rot"),
        ("valKportHCellBelt", f"{r42_kp.hc_belt_p10:.4f}", "L2.2.9 confined Beltrami cellular helicity"),
        ("valKportHRetPinnedPct", f"{100.0 * r42_kp.h_ret_pinned_32:.2f}", "L2.2.9 32^3 two-way FSI helicity retention (%)"),
        ("valKportHRetUnpinnedPct", f"{100.0 * r42_kp.h_ret_unpinned_16:.2f}", "NG-IV.97b unpinned helicity retention (%)"),
        ("valKportMaxSPinned", f"{r42_kp.max_s_pinned_32:.4f}", "L2.2.9 T1-safe seam excursion (32^3)"),
        ("valKportMaxSZeroK", f"{r42_kp.max_s_zerok_16:.4f}", "NG-IV.97b zero-tension T1 runaway excursion"),
        ("valKportEtaFSI", f"{r42_kp.eta_fsi_32:.5f}", "L2.2.9 dynamic moving-seam FSI stiffness (32^3)"),
        ("valKportEtaStiffTot", f"{r42_kp.eta_stiff_tot:.6f}", "L2.2.9 homogenized bipartite port stiffness"),
        ("valKportPlanckDimless", f"{r42_kp.kport_planck_dimless_val:.5f}", "L2.2.9 K_port_eff d_K / (hbar c_*)"),
        ("valKportBlochErr", _sci(r42_kp.c2_rich_err, 2), "L2.2.9 bipartite Bloch c_macro^2 residual"),
        ("valPitchHorn", f"{r104['pillar2']['dk_horn']:.5f}", "Thin-Horn pitch d_K^Horn"),
        ("valPitchFourPol", f"{r104['pillar2']['x_4pol_rich']:.6f}", "4-polarization FSI coupled pitch"),
        ("valPitchThreePol", f"{r104['pillar2']['x_3pol_rich']:.6f}", "3-polarization FSI coupled pitch"),
        ("valPitchDriftPpm", f"{r98['pillar1']['ppm_drift_vs_141076385']:.3f}", "L1.1.10 septic transcription drift (ppm)"),
        ("valPitchITwoDFourRich", f"{r104['pillar2']['i2d4_rich']:.6f}", "L1.1.11 2D_4* Richardson BZ integral"),
        ("valPitchZBare", f"{r104['pillar2']['z_bare']:.6f}", "Bare core permittivity Z_core(x_bare)"),
        ("valPitchZGold", f"{r104['pillar2']['z_gold']:.6f}", "Goldstone FSI core permittivity Z_core(x_eq*)"),
        ("valPitchZFourPol", f"{r104['pillar2']['z_4pol']:.6f}", "4-pol FSI core permittivity Z_core"),
        ("valPitchGapBarePct", f"{100.0 * r104['pillar2']['gap_bare_u2']:.2f}", "Bare gap vs sigma_{u^2} (%)"),
        ("valPitchGapGoldPct", f"{100.0 * r104['pillar2']['gap_gold_u2']:.2f}", "Goldstone FSI gap vs sigma_{u^2} (%)"),
        ("valPitchContractRatio", f"{r104['pillar2']['contraction_ratio_u2']:.2f}", "Dual Beltrami contraction ratio"),
        ("valPitchGapFourPolPct", f"{100.0 * r104['pillar2']['gap_4pol_umag']:.2f}", "4-pol FSI gap vs sigma_{|u|} (%)"),
        ("valCavSensEW", f"{r104['pillar3']['s_ew']:.1f}", "EW-scale sensitivity S_EW = 2(1+N_e)"),
        ("valCavSensIR", f"{r104['pillar3']['s_ir']:.1f}", "IR-scale sensitivity S_IR = 2(1+N_e)"),
        ("valCavSensAUV", f"{r104['pillar3']['s_a_uv']:.4f}", "4th-power gauge sensitivity S_{a_UV}"),
        ("valCavOnePctShiftPct", f"{100.0 * r98['pillar3']['rel_shift_1pct_pitch']:.1f}", "1% pitch uncertainty -> forward G_N error (%)"),
        ("valCavSpreadAmp", _sci(r104["pillar3"]["amp_pol_scheme_spread"], 2), "Goldstone vs 4-pol scheme alpha_G amplification"),
        ("valCavSpreadPct", f"{100.0 * r104['pillar3']['spread_rel_gold_vs_4pol']:.2f}", "Goldstone vs 4-pol relative pitch spread (%)"),
        ("valCavDxOnePctPpm", f"{r104['pillar3']['dx_ceiling_1pct_ppm']:.2f}", "dx/x ceiling for <1% forward G_N (ppm)"),
        ("valCavDaOnePct", f"{r104['pillar3']['da_ceiling_1pct']:.5f}", "da_UV ceiling for <1% forward G_N"),
        ("valCavCodataPpm", f"{r104['pillar4_quarantined']['codata_rel_ppm']:.2f}", "Quarantined CODATA 2022 G_N rel. uncert. (ppm)"),
        ("valCavDxCodataPpm", f"{r104['pillar4_quarantined']['dx_ceiling_codata_ppm']:.3f}", "Quarantined CODATA dx/x ceiling (ppm)"),
        ("valCavDaCodata", _sci(r104["pillar4_quarantined"]["da_ceiling_codata"], 2), "Quarantined CODATA da_UV ceiling"),
        # --- Ch. 5 Topological S^3 Solitons, BPS-Skyrme, SU(3), Clusters, & U-03a Cornell/DGLAP ---
        ("valTorusFrustEnergy", f"{r_torus_frust.actual_pitch_energy:.4f}", "L3.1.2 periodic T^3 pitch frustration energy"),
        ("valTorusFrustLB", f"{r_torus_frust.cauchy_schwarz_lower_bound:.5f}", "L3.1.2 Cauchy-Schwarz lower bound"),
        ("valOthreeUngaugedE", f"{r_o3_cpt.rotated_single_ungauged_e_res:.2f}", "L3.1.4 ungauged 180-deg rotated Q=+1 core residual"),
        ("valOthreeGaugedE", _sci(r_o3_cpt.rotated_single_gauged_e_res, 2), "L3.1.4 SO(3) Procrustes gauged rotated Q=+1 residual"),
        ("valOthreeUnrotE", _sci(r_o3_cpt.unrotated_single_e_res, 2), "L3.1.4 unrotated single-core Q=+1 residual"),
        ("valOthreeOrthoErr", _sci(r_o3_cpt.rot_ortho_max_err, 2), "L3.1.4 SO(3) orthogonality error"),
        ("valGPHessEnergy", f"{r_gp_hess.converged_energy:.5f}", "L3.1.3 G_P converged Q=1 energy"),
        ("valGPHessGrad", _sci(r_gp_hess.max_port_tangent_grad, 2), "L3.1.3 G_P max port tangent gradient"),
        ("valGPHessSymErr", _sci(r_gp_hess.hessian_symmetry_error, 2), "L3.1.3 G_P Hessian symmetry error"),
        ("valGPHessLamMinMass", f"{r_gp_hess.lowest_mass_eigenvalues[0]:.5f}", "L3.1.3 G_P min mass-weighted Hessian eigenvalue"),
        ("valGPHessLamMinRaw", f"{r_gp_hess.lowest_raw_eigenvalues[0]:.5f}", "L3.1.3 G_P min raw Hessian eigenvalue"),
        ("valMQVortDeficitQtwoPct", f"{100.0 * r_mq_vort.subadditive_binding_deficit_q2:.2f}", "L0.3.2_EXT Q=2 subadditive KR-Hopf deficit (%)"),
        ("valMQVortDeficitQthreePct", f"{100.0 * r_mq_vort.subadditive_binding_deficit_q3:.2f}", "L0.3.2_EXT Q=3 subadditive KR-Hopf deficit (%)"),
        ("valMQVortSlopeQone", f"{r_mq_vort.far_field_rms_slope_by_q[1]:.3f}", "L0.3.2_EXT Q=1 far-field dipole slope"),
        ("valMQVortSlopeQtwo", f"{r_mq_vort.far_field_rms_slope_by_q[2]:.3f}", "L0.3.2_EXT Q=2 far-field dipole slope"),
        ("valMQVortSlopeQthree", f"{r_mq_vort.far_field_rms_slope_by_q[3]:.3f}", "L0.3.2_EXT Q=3 far-field dipole slope"),
        ("valMQVortMonoMax", _sci(max(r_mq_vort.monopole_q_by_q.values()), 2), "L0.3.2_EXT max monopole flux residual"),
        ("valMQVortQoneErr", _sci(r_mq_vort.q1_exact_4pi2_over_3_err, 2), "L0.3.2_EXT Q=1 vs 4 pi^2 / 3 error"),
        ("valSkyrmeStressErr", _sci(r_skyrme_var.curved_4d_skyrme_stress_16comp_err, 2), "L3.2.3 16-comp curved Skyrme stress error"),
        ("valSkyrmeLorentzErr", _sci(r_skyrme_var.curved_4d_skyrme_lorentz_antisym_err, 2), "L3.2.3 off-shell SO+(1,3) antisym error"),
        ("valSkyrmeDiffeoErr", _sci(r_skyrme_var.curved_4d_skyrme_diffeo_noether_err, 2), "L3.2.3 curved diffeo Noether residual"),
        ("valSkyrmeCanonMass", f"{r_skyrme_var.bvp_canonical_mass_M:.4f}", "L3.2.3 canonical mu_V=0 BVP mass"),
        ("valSkyrmeCanonDTerm", f"{r_skyrme_var.bvp_canonical_d_term:,.2f}", "L3.2.3 canonical universal D-term"),
        ("valSkyrmeDerrickErr", _sci(r_skyrme_var.bvp_canonical_derrick_rel_err, 2), "L3.2.3 canonical Derrick relative error"),
        ("valSkyrmeUnivDTermErr", _sci(r_skyrme_var.bvp_canonical_universal_dterm_rel_err, 2), "L3.2.3 universal D-term identity error"),
        ("valScaleFreeFDBVPOrder", f"{r70_l3210.p2_fd_bvp_conv_order_p:.3f}", "L3.2.10 fixed-mesh FD BVP convergence order"),
        ("valScaleFreeSpread", _sci(r70_l3210.p2_4scale_indep_bvp_d_over_m2_spread, 2), "L3.2.10 4-scale D/(M^2<r^2>) spread"),
        ("valScaleFreeEpsSixWZW", f"{r70_l3210.p1_eps6_wzw_ksrf:.1f}", "L3.2.10 WZW-KSRF eps_6 = 9/2"),
        ("valScaleFreeSymCommRatio", f"{r70_l3210.p1_chiral_quark_sym_to_comm_ratio:.1f}", "L3.2.10 chiral-quark c4_sym/c4_comm ratio"),
        ("valBelinfSymErr", _sci(r_belinf.curved_4d_belinfante_sym_16comp_err, 2), "L6.1.5 16-comp Belinfante-Rosenfeld error"),
        ("valBelinfRosenErr", _sci(r_belinf.curved_4d_offshell_rosenfeld_16comp_err, 2), "L6.1.5 off-shell Rosenfeld error"),
        ("valBelinfCurrErr", _sci(r_belinf.curved_4d_current_identity_err, 2), "L6.1.5 Dirac current identity error"),
        ("valRotorLamTwo", f"{r_s3_rot.bvp_canonical_lambda2:.4f}", "L6.1.5 S^3 rotor Lambda_2 inertia"),
        ("valRotorLamFour", f"{r_s3_rot.bvp_canonical_lambda4:.4f}", "L6.1.5 S^3 rotor Lambda_4 inertia"),
        ("valRotorLamSix", f"{r_s3_rot.bvp_canonical_lambda6:.5f}", "L6.1.5 S^3 rotor Lambda_6 inertia"),
        ("valRotorLamTot", f"{r_s3_rot.bvp_canonical_lambda_tot:.4f}", "L6.1.5 S^3 rotor total Lambda_rot"),
        ("valRotorGridDrift", _sci(r_s3_rot.bvp_3grid_rel_drift, 2), "L6.1.5 S^3 rotor 3-grid relative drift"),
        ("valRfortyNineScErr", f"{100.0 * r49_l326.p2_sc_15_rel_err:.2f}", "L3.2.6 beta=1.5 strong-coupling error (%)"),
        ("valRfortyNineChiFourFive", f"{r49_l326.p2_chi22_45:.4f}", "L3.2.6 Creutz chi_22 at beta=4.5"),
        ("valRfortyNineChiFiveFour", f"{r49_l326.p2_chi22_54_L4:.4f}", "L3.2.6 L=4 Creutz chi_22 at beta=5.4"),
        ("valRfortyNineMZeroPP", f"{r49_l326.p2_m0pp_eff_54:.4f}", "L3.2.6 L=4 effective 0++ glueball mass"),
        ("valRfortyNineVWDF", _sci(r49_l326.p3_vw_delta_F, 2), "L3.2.6 Vafa-Witten Delta F (> 0)"),
        ("valRfortyNineQParityErr", _sci(r49_l326.p3_max_q_parity_err, 2), "L3.2.6 clover parity Q(P U) = -Q(U) error"),
        ("valRfiftySevenORdS", _sci(r57_or_polar[0], 2), "L3.2.7 SU(2) microcanonical OR |dS_W|"),
        ("valRfiftySevenAPEErr", _sci(r57_or_polar[4], 2), "L3.2.7 APE spatial plaquette gauge error"),
        ("valRfiftySevenPolarUnitErr", _sci(r57_or_polar[1], 2), "L3.2.7 SVD polar unitarity error"),
        ("valRfiftySevenDeltaTheta", _sci(r57_p3["delta_theta_ckm"], 2), "L3.2.7 bipartite CKM delta theta_QCD"),
        ("valRfiftySevenJCKM", _sci(r57_p3["J_ckm"], 3), "L3.2.7 bipartite Jarlskog invariant"),
        ("valRfiftySevenNonHermTheta", f"{r57_p3['theta_q_nonherm']:.4f}", "L3.2.7 non-Hermitian theta_q foil"),
        ("valOSKPZeroZeroFive", f"{r65_p1['strong_coupling_disk'][0]['kp_inf']:.4f}", "L3.2.8 KP_inf at beta=0.005"),
        ("valOSKPZeroOneZero", f"{r65_p1['strong_coupling_disk'][1]['kp_inf']:.4f}", "L3.2.8 KP_inf at beta=0.010"),
        ("valOSKPZeroOneFive", f"{r65_p1['strong_coupling_disk'][2]['kp_inf']:.4f}", "L3.2.8 KP_inf at beta=0.015"),
        ("valOSGapZeroZeroFive", f"{r65_p1['strong_coupling_disk'][0]['m_gap_os_lower_bound']:.4f}", "L3.2.8 OS mass-gap LB at beta=0.005"),
        ("valOSGapZeroOneZero", f"{r65_p1['strong_coupling_disk'][1]['m_gap_os_lower_bound']:.4f}", "L3.2.8 OS mass-gap LB at beta=0.010"),
        ("valOSGapZeroOneFive", f"{r65_p1['strong_coupling_disk'][2]['m_gap_os_lower_bound']:.4f}", "L3.2.8 OS mass-gap LB at beta=0.015"),
        ("valOSBetaUV", f"{r65_p1['weak_uv_vpft_nogo']['beta']:.4f}", "L3.2.8 physical cellular beta_UV"),
        ("valOSKPUV", f"{r65_p1['weak_uv_vpft_nogo']['kp_inf']:,.1f}", "L3.2.8 KP_inf at beta_UV (>> 1)"),
        ("valOSGramMinUV", _sci(r65_p1["os_link_positivity_all_beta"][2]["gram_min_eval"], 3), "L3.2.8 OS link Gram min eval at beta_UV"),
        ("valOSXiQCD", f"{r65_p1['xi_qcd_over_dk']:,.1f}", "L3.2.8 xi_QCD / d_K hierarchy"),
        ("valHLSReqBone", f"{r57_p4['R_eq_B1_fm']:.4f}", "L3.2.9 B=1 Derrick R_eq (fm)"),
        ("valHLSReqBthree", f"{r57_p4['R_eq_B3_fm']:.4f}", "L3.2.9 B=3 Derrick R_eq (fm)"),
        ("valHLSReqBfour", f"{r57_p4['R_eq_B4_fm']:.4f}", "L3.2.9 B=4 Derrick R_eq (fm)"),
        ("valHLSLiSevenSplit", f"{r57_p4['li7_so_split_mev']:.3f}", "L3.2.9 Li-7 spin-orbit split (MeV)"),
        ("valHLSBeSevenSplit", f"{r57_p4['be7_so_split_mev']:.3f}", "L3.2.9 Be-7 spin-orbit split (MeV)"),
        ("valHLSCtwelveEzero", f"{r57_p4['c12_e0_re_mev']:.3f}", "L3.2.9 C-12 ground-state Re(E_0) (MeV)"),
        ("valHLSCtwelveHoyle", f"{r57_p4['c12_hoyle_re_th08_mev']:.3f}", "L3.2.9 C-12 Hoyle Re(E_1) (MeV)"),
        ("valHLSHoyleWidthRatio", f"{r57_p4['c12_cont_to_hoyle_im_ratio']:.1f}", "L3.2.9 continuum-to-Hoyle Im(E) ratio"),
        ("valHLSLiCollapse", f"{r57_p4['li7_collapse_lam6_zero_mev']:.1f}", "L3.2.9 Li-7 lam_6=0 collapse (MeV)"),
        ("valHLSCTwelveCollapse", f"{r57_p4['c12_collapse_lam6_zero_mev']:.1f}", "L3.2.9 C-12 lam_6=0 collapse (MeV)"),
        ("valUthreeRZerSqrtSig", f"{u03a['block_a_cornell_lattice']['r0_sqrt_sigma_mean']:.4f}", "U-03a 16^4 mean r_0 sqrt(sigma)"),
        ("valUthreeAlphaV", f"{u03a['block_a_cornell_lattice']['alpha_V_mean']:.4f}", "U-03a 16^4 mean Coulomb alpha_V"),
        ("valUthreeOffAxisPct", f"{100.0 * u03a['block_a_cornell_lattice']['off_axis_max_rel_dev']:.2f}", "U-03a max off-axis anisotropy (%)"),
        ("valUthreeTwoDFourChi", f"{u03a['block_a_cornell_lattice']['native_2d4star_static']['chi22_conf']:.4f}", "U-03a native 2D_4* confined chi_22"),
        ("valUthreeTKelChi", f"{u03a['block_a_cornell_lattice']['native_tkel_z4_static']['chi22_conf']:.4f}", "U-03a native T_Kel x Z_4 confined chi_22"),
        ("valUthreeAPEBoostSix", f"{u03a['block_a_cornell_lattice']['per_beta']['6.00']['overlap_boost_ratio']:.2f}", "NG-IV.185a(i) APE overlap boost at beta=6.00"),
        ("valUthreeSNRRedSix", f"{u03a['block_a_cornell_lattice']['per_beta']['6.00']['noise_reduction_ratio']:.2f}", "NG-IV.185a(i) APE noise reduction at beta=6.00"),
        ("valUthreeCCPsiTwoS", f"{u03a['block_b_quarkonia']['ccbar_mev']['dE_psi2S_jpsi']:.1f}", "U-03a quenched ccbar psi(2S)-J/psi (MeV)"),
        ("valUthreeCCOneP", f"{u03a['block_b_quarkonia']['ccbar_mev']['dE_1P_1S_cog']:.1f}", "U-03a quenched ccbar 1P-1S COG (MeV)"),
        ("valUthreeBBTwoS", f"{u03a['block_b_quarkonia']['bbbar_mev']['dE_2S_1S']:.1f}", "U-03a quenched bbbar 2S-1S (MeV)"),
        ("valUthreeBBThreeS", f"{u03a['block_b_quarkonia']['bbbar_mev']['dE_3S_1S']:.1f}", "U-03a quenched bbbar 3S-1S (MeV)"),
        ("valUthreeCCCollapse", f"{u03a['block_b_quarkonia']['ng185a_coulomb_collapse']['cc_collapse_ratio']:.2f}", "NG-IV.185a(ii) ccbar Coulomb collapse ratio"),
        ("valUthreeBBCollapse", f"{u03a['block_b_quarkonia']['ng185a_coulomb_collapse']['bb_collapse_ratio']:.2f}", "NG-IV.185a(ii) bbbar Coulomb collapse ratio"),
        ("valUthreeDGLAPOrder", f"{u03a['block_c_2loop_dglap']['p_rk4_dglap']:.3f}", "U-03a 2-loop DGLAP RK4 order"),
        ("valUthreeDGLAPPivot", f"{u03a['block_c_2loop_dglap']['scaling_pivot_x']:.4f}", "U-03a HERA F2 scaling pivot x"),
        ("valUthreeDGLAPFgUV", f"{u03a['block_c_2loop_dglap']['asymptotic_uv_fg']:.4f}", "U-03a evolved UV gluon fraction f_g"),
        ("valUthreeAbelianSupp", f"{u03a['block_c_2loop_dglap']['ng185b_foils']['abelian_ca0_gluon_suppression_ratio']:.2f}", "NG-IV.185b Abelian C_A=0 suppression ratio"),
        # --- Ch. 6 Microscopic Clocks, Emergent Boosts, & (3+1)D Coframe Gravity (TEGR = GR) ---
        ("valCollarNuEuler", f"{r_col.euler_thin_collar_nu_p6:.6f}", "L4.1.0 p_u=6 Euler thin-collar exponent nu"),
        ("valCollarNuErr", _sci(r_col.euler_thin_collar_abs_err_from_half, 2), "L4.1.0 |nu - 1/2| residual"),
        ("valCollarNuCopErr", _sci(r_col.nu_invariance_max_cop_rel_err, 2), "L4.1.0 max nu-invariance c_op rel err"),
        ("valCollarNuClockErr", _sci(r_col.nu_invariance_max_clock_rel_err, 2), "L4.1.0 max nu-invariance clock rel err"),
        ("valCollarRMin", f"{r_col.nu_invariance_min_r_prop:.4f}", "L4.1.0 min proper collar minor radius r_prop"),
        ("valRfiveFourPFs", f"{float(r54_s['p_fs_smoke']):.4f}", "L4.1.3 free-slip Kato scaling exponent"),
        ("valRfiveFourPNs", f"{float(r54_s['p_ns_smoke']):.4f}", "L4.1.3 no-slip Prandtl scaling exponent"),
        ("valRfiveFourArnold", f"{float(r54_s['arnold_margin']):.4f}", "L4.1.3 Arnold confined-disphenoid margin"),
        ("valRfiveFourBCLoss", f"{float(r54_s['bc_loss_quarter']):.4f}", "L4.1.3 NG-IV.109b Borda-Carnot head-loss factor"),
        ("valRfiveFourRtzErr", _sci(float(r54_s["rt0_bank_err"]), 2), "L4.1.3 RT0 disphenoid operator bank error"),
        ("valRfiveNineExpReentrant", f"{float(r59_s.exp_reentrant):.3f}", "L4.1.4 270-deg re-entrant corner Laplace blowup exp"),
        ("valRsixFourFurryErr", _sci(float(r64_s["furry_2_4_err"]), 2), "L4.1.5 / R64 Furry 2-4 parity smoke error"),
        ("valRsixFourPMRes", _sci(float(r64_s["c2_pauli_madelung_res"]), 2), "L4.1.5 C^2 Pauli-Madelung spin-texture residual"),
        ("valStueckNNDispErr", _sci(float(r_stueck.nn_rel_disp_error_at_0p1), 2), "L4.3.0_NOGO_STUECKELBERG NN disp err at kd=0.1"),
        ("valStueckSymDispErr", _sci(float(r_stueck.symanzik_rel_disp_error_at_0p1), 2), "L4.3.0_NOGO_STUECKELBERG Symanzik disp err at kd=0.1"),
        ("valStueckSymGain", f"{float(r_stueck.symanzik_improvement_factor_at_0p1):.1f}", "L4.3.0_NOGO_STUECKELBERG Symanzik gain at kd=0.1"),
        ("valPoisNodes", f"{r_pois.total_vortoids:,}", "L4.2.1 3D disphenoid CG total vortoid nodes"),
        ("valPoisInterior", f"{r_pois.interior_vortoids:,}", "L4.2.1 3D disphenoid CG interior vortoid nodes"),
        ("valPoisCGRes", _sci(float(r_pois.cg_relative_residual), 2), "L4.2.1 3D disphenoid CG relative residual"),
        ("valPoisIsoPct", f"{100.0 * float(r_pois.directional_anisotropy_ratio):.2f}", "L4.2.1 directional anisotropy (%)"),
        ("valPoisForcePct", f"{100.0 * float(r_pois.two_soliton_force_rel_error):.2f}", "L4.2.1 two-soliton 1/r^2 force rel err (%)"),
        ("valPoisSlope", f"{float(r_pois.fitted_power_law_exponent):.4f}", "L4.2.1 fitted radial power-law exponent"),
        ("valTegrContorsionErr", _sci(float(r_tvar.contorsion_max_err), 2), "L4.3.5 curved contorsion residual"),
        ("valTegrSuperpotErr", _sci(float(r_tvar.superpotential_max_err), 2), "L4.3.5 canonical superpotential residual"),
        ("valTegrWeitzErr", _sci(float(r_tvar.weitzenbock_scalar_err), 2), "L4.3.5 Weitzenbock scalar residual"),
        ("valTegrEinsteinErr", _sci(float(r_tvar.einstein_16comp_max_err), 2), "L4.3.5 16-comp curved EL=Einstein residual"),
        ("valTegrPertCTwoErr", _sci(float(r_tvar.perturbed_c2_einstein_err), 2), "L4.3.5 detuned dc2=0.1 EL error"),
        ("valTegrLorentzAntisym", _sci(float(r_tvar.offshell_lorentz_antisym_err), 2), "L4.3.5 off-shell SO+(1,3) antisym error"),
        ("valTegrBianchiErr", _sci(float(r_tvar.covariant_bianchi_4d_err), 2), "L4.3.5 4D covariant Bianchi residual"),
        ("valTegrGHYDivCoeff", f"{r_tghy.ghy_divergent_r_coeff}", "L4.3.5 EH GHY linear O(r) divergence coeff"),
        ("valTegrADMRichErr", _sci(float(r_tghy.kerr_adm_mass_richardson_err), 2), "L4.3.5 Kerr ADM mass Richardson error"),
        ("valTegrKomarJzErr", _sci(float(r_tghy.kerr_komar_jz_richardson_err), 2), "L4.3.5 Kerr Komar J_z Richardson error"),
        ("valTegrCigarTip", _sci(float(r_tghy.cigar_tip_det_vr_at_eps), 2), "L4.3.5 Euclidean cigar-tip det(e) v^r"),
        ("valQuadEccErr", _sci(float(r_tquad.eccentricity_quadrature_max_rel_err), 2), "L4.3.7 Peters-Mathews quadrature max rel err"),
        ("valQuadFeDP", f"{float(r_tquad.peters_mathews_fe_by_ecc[0.0877775]):.5f}", "L4.3.7 f(e) for PSR J0737-3039A/B"),
        ("valQuadFeHT", f"{float(r_tquad.peters_mathews_fe_by_ecc[0.6171334]):.4f}", "L4.3.7 f(e) for PSR B1913+16"),
        ("valQuadDPRelDiff", _sci(float(r_tquad.psr_j0737_pbdot_rel_diff), 2), "L4.3.7 PSR J0737-3039 pbdot relative diff"),
        ("valKerrKSDetErr", _sci(float(r_kerr.kerr_ks_max_det_err), 2), "L4.3.4 Kerr-Schild max det(e) error"),
        ("valKerrKSTScalar", _sci(float(r_kerr.kerr_ks_max_T_scalar), 2), "L4.3.4 Kerr-Schild max |T_TEGR| scalar"),
        ("valKerrKSEOMErr", _sci(float(max(r_kerr.kerr_ks_max_eom_err_by_spin)), 2), "L4.3.4 Kerr-Schild max 16-comp EOM error"),
        ("valKerrRotEOMErr", _sci(float(r_kerr.kerr_rot_max_eom_err_all_spins), 2), "L4.3.4 rotated Kerr max 16-comp EOM error"),
        ("valKerrPertCTwoErr", _sci(float(r_kerr.kerr_pert_c2_max_eom_err_by_spin[0]), 2), "L4.3.4 detuned dc2 Kerr EOM error"),
        ("valCassiniBDOmega", f"{float(r_cass.bd_omega_min_cassini):,.1f}", "L4.3.4 Brans-Dicke omega_BD min (Cassini)"),
        ("valGPBGeoPred", f"{float(r_cass.gpb_geodetic_pred_mas_yr):.2f}", "L4.3.4 GP-B geodetic pred (mas/yr)"),
        ("valGPBGeoObs", f"{float(r_cass.gpb_geodetic_obs_mas_yr):.1f}", "L4.3.4 GP-B geodetic obs (mas/yr)"),
        ("valGPBGeoSigma", f"{float(r_cass.gpb_geodetic_sigma):.2f}", "L4.3.4 GP-B geodetic pull (sigma)"),
        ("valGPBLTPred", f"{float(r_cass.gpb_lt_pred_mas_yr):.2f}", "L4.3.4 GP-B frame-dragging pred (mas/yr)"),
        ("valGPBLTObs", f"{float(r_cass.gpb_lt_obs_mas_yr):.1f}", "L4.3.4 GP-B frame-dragging obs (mas/yr)"),
        ("valGPBLTSigma", f"{float(r_cass.gpb_lt_sigma):.2f}", "L4.3.4 GP-B frame-dragging pull (sigma)"),
        # --- Ch. 7 macros (pure ASCII letters, zero digits) ---
        ("valFVCommZero", f"{float(r_fv_nogo.commutator_norm_k0):.1f}", "L4.3.0 FV [Dx,Dy](0) optical commutator norm"),
        ("valFVCommSlope", f"{float(r_fv_nogo.commutator_acoustic_scaling_exponent):.3f}", "L4.3.0 FV acoustic commutator scaling exponent"),
        ("valFVZetaErr", _sci(float(r_fv_nogo.max_fv_scalar_zeta4_err), 2), "L4.3.0 FV scalar zeta_4 anisotropy error"),
        ("valECROrderP", f"{float(r_ecr_cont.convergence_order_p):.3f}", "L4.3.6 simplicial ECR continuum order p"),
        ("valECRBianchiErr", _sci(float(r_ecr_cont.discrete_bianchi_6simplex_max_err), 2), "L4.3.6 6-simplex Bianchi residual"),
        ("valECRTorsionErr", _sci(float(r_ecr_cont.max_tf_torsion_err), 2), "L4.3.6 torsion-free residual"),
        ("valKuhnBFourErr", _sci(float(r_kuhn.c_b4_closed_form_err), 2), "L4.3.13 closed-form B_4 Gram error"),
        ("valKuhnWatson", f"{float(r_kuhn.scalar_4d_watson_rich):.4f}", "L4.3.13 4D scalar Watson tadpole"),
        ("valKuhnGHPTad", f"{float(r_kuhn.ghp_conf_tadpole_rich):.4f}", "L4.3.13 GHP conformal tadpole"),
        ("valKuhnTTFiveTad", f"{float(r_kuhn.tt5_graviton_tadpole_rich):.4f}", "L4.3.13 TT5 graviton tadpole"),
        ("valTVFourCFL", f"{float(r15_tv4.c_cfl_exact):.4f}", "L4.3.16 48-simplex exact BZ CFL limit"),
        ("valTVFourSympErr", _sci(float(r15_tv4.symplectic_err), 2), "L4.3.16 symplectic unitarity error"),
        ("valTVFourShadow", _sci(float(r15_tv4.shadow_energy_drift_200), 2), "L4.3.16 200-step shadow energy drift"),
        ("valTVFourGWP", f"{float(r15_tv4.gw_p_l2_32_64):.3f}", "L4.3.16 48-simplex planar GW L2 order"),
        ("valTVFourSchwP", f"{float(r15_tv4.schw_p_l2_16_32):.3f}", "L4.3.16 48-simplex Schwarzschild L2 order"),
        ("valFTwelveRTwoSixteen", f"{float(f12_qg['mc_by_vol']['16']['r2_per_v']):.2f}", "F-12 V=16 R^2/V"),
        ("valFTwelveRTwoSixtyFour", f"{float(f12_qg['mc_by_vol']['64']['r2_per_v']):.2f}", "F-12 V=64 R^2/V"),
        ("valFTwelveRTwoBig", f"{float(f12_qg['mc_by_vol']['256']['r2_per_v']):.2f}", "F-12 V=256 R^2/V"),
        ("valFTwelveSpread", f"{float(f12_qg['intensive_r2_spread']):.4f}", "F-12 R^2/V intensive spread across V=16..256"),
        ("valFTwelveDsIRSixteen", f"{float(f12_qg['mc_by_vol']['16']['ds_spectral']['ds_ir_peak']):.2f}", "F-12 V=16 IR spectral dimension"),
        ("valFTwelveDsIRMid", f"{float(f12_qg['mc_by_vol']['64']['ds_spectral']['ds_ir_peak']):.2f}", "F-12 V=64 IR spectral dimension"),
        ("valFTwelveDsIRBig", f"{float(f12_qg['ds_ir_finest']):.2f}", "F-12 V=256 IR spectral dimension"),
        ("valFTwelveDsUVBig", f"{float(f12_qg['ds_uv_finest']):.3f}", "F-12 V=256 UV spectral dimension"),
        ("valFTwelveDiffeoErr", _sci(float(f12_qg["gauge_checks"]["256"]["diffeo_4v_err"]), 2), "F-12 V=256 4-vec diffeo gauge err"),
        ("valFTwelveSOfourErr", _sci(float(f12_qg["gauge_checks"]["256"]["so4_6s_gauge_err"]), 2), "F-12 V=256 6-rot SO(4) gauge err"),
        ("valFTwelveGHPBlow", f"{float(f12_qg['nogo172a_bare_ghp']['r2_per_v']):,.1f}", "F-12 NG-IV.172a bare-GHP R^2/V explosion"),
        ("valFTwelveGHPMinV", f"{float(f12_qg['nogo172a_bare_ghp']['min_v_rel']):.4f}", "F-12 NG-IV.172a bare-GHP min V_rel collapse"),
        ("valSymIsoErr", _sci(float(r_sym_iso.symanzik_max_zeta4_isotropy_err), 2), "L7.1.3 r1=2 Symanzik zeta4 isotropy err"),
        ("valSymRThreeSpread", f"{float(r_sym_iso.symanzik_r3_anisotropy_spread):.4f}", "L7.1.3 r1=3 zeta4 anisotropy spread"),
        ("valSymRaySinger", f"{float(r_sym_iso.symanzik_ray_singer_tau_sq):.3f}", "L7.1.3 r1=2 Ray-Singer tau^2 (4096/9)"),
        ("valSymRSErr", _sci(float(r_sym_iso.symanzik_ray_singer_err_from_4096_over_9), 2), "L7.1.3 Ray-Singer err from 4096/9"),
        ("valSymCliffordErr", _sci(float(r_sym_iso.symanzik_clifford_err), 2), "L7.1.3 8x8 Dirac Clifford err"),
        ("valBZStrErr", _sci(float(r_bz_str.max_pointwise_str_err), 2), "L7.1.4 pointwise BZ supertrace err"),
        ("valBZStrRTwo", _sci(float(r_bz_str.r2_bz_str_inv), 2), "L7.1.4 r1=2 BZ STr(Delta^-1)"),
        ("valBZMomentErr", _sci(float(r_bz_str.max_moment_bz_err), 2), "L7.1.4 BZ exact moment err"),
        ("valWitIsoErr", _sci(float(r_wit.witten_26_isospectral_err), 2), "L7.1.5 26x26 Witten isospectral err"),
        ("valWitSUIsoErr", _sci(float(r_wit.su3_78_pauli_lich_err), 2), "L7.1.5 SU(3) 78x78 Pauli-Lich err"),
        ("valWitBochnerErr", _sci(float(r_wit.su3_schwinger_bochner_err), 2), "L7.1.5 SU(3) Schwinger-Bochner err"),
        ("valWitOptGap", f"{float(r_wit.global_44_optical_gap_r2):.4f}", "L7.1.5 global 44-band optical gap (r1=2)"),
        ("valWitXMRFloor", f"{float(r_wit.min_xmr_dirac_floor):.4f}", "L7.1.5 X/M/R Dirac boundary floor"),
        ("valBFourIsoZEZB", _sci(float(r_b4_aeth.iso_ze_zb_n6_err), 2), "L4.4.2 isotropic |Z_E - Z_B| N=6"),
        ("valBFourIsoZPsi", _sci(float(r_b4_aeth.iso_zpsi_n6_err), 2), "L4.4.2 isotropic |Zpsi0 - Zpsi1| N=6"),
        ("valBFourAnisoZEZB", _sci(float(r_b4_aeth.aniso_ze_zb_n6_split), 2), "L4.4.2 c_tau=1.2 |Z_E - Z_B| split"),
        ("valBFourAnisoZPsi", _sci(float(r_b4_aeth.aniso_zpsi_n6_split), 2), "L4.4.2 c_tau=1.2 |Zpsi0 - Zpsi1| split"),
        ("valBFourWittenErr", _sci(float(r_b4_aeth.t4_witten_8x8_iso_err), 2), "L4.4.2 T^4 8x8 Witten isospectral err"),
        ("valAetherIsoMax", _sci(float(r61_s.aether_iso_l4_max), 2), "L4.4.10 B4 4-aether isotropic residual"),
        ("valAetherAnisoMin", _sci(float(r61_s.aether_aniso_l4_min), 2), "L4.4.10 anisotropic 4-aether floor"),
        ("valHarrEMRes", _sci(float(r63_s["harrison_em_res"]), 2), "L4.3.18 Harrison DEC+ECR EM residual"),
        ("valOSZFourOrder", f"{float(r99_s['pillar1']['p_z4_order']):.3f}", "L4.4.17 Z^4 OS continuum order"),
        ("valOSSymOrder", f"{float(r99_s['pillar1']['p_symanzik_order']):.3f}", "L4.4.17 Symanzik OS continuum order"),
        ("valOSSymNegEig", _sci(float(r99_s["pillar1"]["symanzik_rhombus_min_hankel_eig"]), 2), "L4.4.17a Symanzik rhombus min Hankel eig"),
        ("valOSTSiteNegEig", _sci(float(r99_s["pillar1"]["t48_site_min_hankel_eig"]), 2), "L4.4.17a 48-simplex site min Hankel eig"),
        ("valSakDkOverLpl", f"{float(r_sak.d_k_over_lpl_pi_cutoff):.4f}", "L4.4.1 d_K / l_Pl = sqrt(2 pi / 3)"),
        ("valLHAASOEtwo", _sci(float(r_uv.lhaaso_e_qg2_bound_gev), 2), "L7.1.1 LHAASO E_QG2 bound (GeV)"),
        ("valLIVdKMaxM", _sci(float(r_uv.d_K_max_meters), 2), "L7.1.1 d_K upper bound (meters)"),
        # --- Ch. 8 macros (pure ASCII letters, zero digits) ---
        ("valKerrZAMOErgo", f"{float(r_kz.zamo_extremal_eq_ergo_R_numeric):.4f}", "L4.3.10 extremal Kerr ZAMO R/R0 at ergosphere"),
        ("valKerrPeakSchw", f"{float(r_kz.zamo_eq_core_peak_r_over_M[0.0]):.4f}", "L4.3.8/10 Schw core-volume peak r/M (2*(2+sqrt(2)))"),
        ("valKerrPeakExt", f"{float(r_kz.zamo_eq_core_peak_r_over_M[1.0]):.4f}", "L4.3.10 extremal Kerr core-volume peak r/M"),
        ("valRNCritCharge", f"{float(r_rn.critical_charge_numeric):.4f}", "L4.3.10 RN critical charge |Q|/M"),
        ("valRNExtPeak", f"{float(r_rn.extremal_r_peak_over_M_numeric):.4f}", "L4.3.10 extremal RN core-volume peak r/M"),
        ("valVHillRatio", f"{float(r_knds.v_hill_over_r0_cubed):.3f}", "L4.3.11 Horn-Spindle-Hill union volume / r0^3"),
        ("valPulsFlat", f"{float(r_puls.flat_omega0_sq):.4f}", "L7.3.2 flat soliton radial omega_0^2"),
        ("valPulsEpsHigh", f"{float(r_puls.gravitating_eps008_omega0_sq):.4f}", "L7.3.2 gravitating eps_G=0.08 omega_0^2"),
        ("valFTwelveRicciP", f"{float(f12_bssn['p_ricci_4th']):.4f}", "F-12 BSSN Ricci 4th-order convergence p"),
        ("valFTwelveBInit", f"{float(f12_bssn['B_init_ladder'][-1]):.5f}", "F-12 128^3 initial baryon charge B"),
        ("valFTwelveBEnd", f"{float(f12_bssn['B_end_finest']):.5f}", "F-12 128^3 final baryon charge B"),
        ("valFTwelveMZero", _sci(float(f12_bssn['M0_l2_finest']), 2), "F-12 128^3 momentum constraint L2"),
        ("valFTwelveHZero", _sci(float(f12_bssn['H0_l2_finest']), 2), "F-12 128^3 Hamiltonian constraint L2"),
        ("valFTwelveQNorm", _sci(float(f12_bssn['q_norm_err_finest']), 2), "F-12 128^3 S3 quaternion norm error"),
        ("valFTwelveAlMin", f"{float(f12_bssn['al_min_finest']):.4f}", "F-12 128^3 minimum lapse alpha"),
        ("valFTwelveMergerP", f"{float(f12_bssn['p_merger']):.4f}", "F-12 3-grid BSSN/Z4c merger waveform p"),
        ("valFTwelveHPMax", _sci(float(f12_bssn['max_hp22_finest']), 2), "F-12 128^3 max h_22+"),
        ("valFTwelveHXMax", _sci(float(f12_bssn['max_hx22_finest']), 2), "F-12 128^3 max h_22x"),
        ("valFTwelveHeadonHX", _sci(float(f12_bssn['headon_max_hx22']), 2), "F-12 head-on symmetry max h_22x"),
        ("valFTwelveZFourH", f"{float(f12_bssn['z4c_seeded_H_end']):.5f}", "F-12 Z4c damped seeded H_end"),
        ("valFTwelveBSSNHEnd", f"{float(f12_bssn['bssn_undamped_seeded_H_end']):.5f}", "F-12 undamped BSSN seeded H_end"),
        ("valFTwelveWSex", _sci(float(f12_bssn['w_core_sextic_rhf']), 2), "F-12 sextic core EoS parameter w_core"),
        ("valFTwelveWQuart", f"{float(f12_bssn['w_core_quartic_only']):.5f}", "F-12 quartic-only collapse w_core"),
        ("valHindLoveOrder", f"{float(r_hind.p_rk4_incomp_k2):.3f}", "L7.3.3 incompressible Hinderer k2 RK4 order"),
        ("valHindOnePNErr", _sci(float(r_hind.k2_incomp_0001_1pn_err), 2), "L7.3.3 1PN 40/7 Damour-Nagar error"),
        ("valHindEchoThirty", f"{float(r_hind.dt_echo_30msun_s):.4f}", "L7.3.3 30 M_sun echo delay (s)"),
        ("valHindEchoSixTwo", f"{float(r_hind.dt_echo_62msun_s):.4f}", "L7.3.3 62 M_sun echo delay (s)"),
        ("valHindRWOrder", f"{float(r_hind.p_rw_wave):.3f}", "L7.3.3 1+1D RW Verlet PDE order"),
        ("valHindEDrift", _sci(float(r_hind.max_rel_energy_drift), 2), "L7.3.3 1+1D RW energy drift"),
        ("valHTISpread", f"{float(r_ht.max_I_spread) * 100.0:.3f}", "L7.3.5 I-Love-Q max I-bar spread (%)"),
        ("valHTQSpread", f"{float(r_ht.max_Q_spread) * 100.0:.3f}", "L7.3.5 I-Love-Q max Q-bar spread (%)"),
        ("valHTWronsk", _sci(float(r_ht.max_wronsk_err), 2), "L7.3.5 s=0 Kerr Wronskian error"),
        ("valHTBoltzLoop", f"{float(r_ht.max_boltz_loop_gain_all):.5f}", "L7.3.5 s=0 Kerr max |R_B R_BH|"),
        ("valHTBoltzMinR", f"{float(r_ht.min_r_boltz_at_qnm):.3f}", "L7.3.5 s=0 Kerr min |R_B| at QNM"),
        ("valEchoRelAmp", f"{float(r99_s['pillar2']['r_el_vpft']):.5f}", "L7.3.14 disphenoid elastic amplitude |r_el|"),
        ("valEchoRelPow", f"{float(r99_s['pillar2']['r_el_vpft'])**2:.6f}", "L7.3.14 disphenoid elastic power R_el"),
        ("valEchoTelSq", f"{float(r99_s['pillar2']['t_el_sq']):.5f}", "L7.3.14 disphenoid transmission t_el^2"),
        ("valEchoNaiveAmp", f"{float(r99_s['pillar2']['naive_product_amp']):.5f}", "L7.3.14a naive product echo amplitude"),
        ("valEchoRedhefferAmp", f"{float(r99_s['pillar2']['redheffer_a_echo1_cw']):.5f}", "L7.3.14 exact Redheffer 1st echo amplitude"),
        ("valEchoStokesRatio", f"{float(r99_s['pillar2']['ratio_cw_exact']):.4f}", "L7.3.14 exact Redheffer/naive Stokes ratio"),
        ("valEchoFFTDrift", _sci(float(r99_s['pillar2']['fft_drift_2048_4096']), 2), "L7.3.14 FFT drift 2048->4096"),
        ("valEchoSNRNaive", f"{float(r99_full['pillar4_quarantined']['snr_naive_o4']):.2f}", "L7.3.14a GW250114 naive O4 echo SNR"),
        ("valEchoSNROFour", f"{float(r99_full['pillar4_quarantined']['snr_redheffer_o4']):.2f}", "L7.3.14 GW250114 Redheffer O4 echo SNR"),
        ("valEchoSNRThreeG", f"{float(r99_full['pillar4_quarantined']['snr_redheffer_3g']):.1f}", "L7.3.14 3G CE+ET Redheffer echo SNR"),
        ("valUSixBoseErr", _sci(float(r127_s['pillar2']['unruh_bose_finest_err']), 2), "U-06 Kruskal Unruh Bose error"),
        ("valUSixFermiErr", _sci(float(r127_s['pillar2']['unruh_fermi_finest_err']), 2), "U-06 Kruskal Unruh Fermi error"),
        ("valUSixBoulNull", _sci(float(r127_s['pillar2']['boulware_static_minkowski_exc']), 2), "U-06 NG-IV.179a static Boulware R_+"),
        ("valUSixTVorP", f"{float(r127_s['pillar2']['p23_vor_rk4']):.3f}", "U-06 T_Vor RK4 dispersive order p23"),
        ("valUSixDKRatio", f"{float(r127_s['pillar2']['dk_quadratic_scaling_ratio']):.3f}", "U-06 O(d_K^2) UV scaling ratio"),
        ("valUSixLumZero", _sci(float(r127_s['pillar3']['lum_bh_s0']), 3), "U-06 Page s=0 luminosity L_0"),
        ("valUSixLumOne", _sci(float(r127_s['pillar3']['lum_bh_s1']), 3), "U-06 Page s=1 luminosity L_1"),
        ("valUSixLumTwo", _sci(float(r127_s['pillar3']['lum_bh_s2']), 3), "U-06 Page s=2 luminosity L_2"),
        ("valUSixTransZero", f"{float(r127_s['pillar3']['vpft_ratio_s0']):.5f}", "U-06 Redheffer transmission ratio s=0"),
        ("valUSixTransOne", f"{float(r127_s['pillar3']['vpft_ratio_s1']):.5f}", "U-06 Redheffer transmission ratio s=1"),
        ("valUSixTransTwo", f"{float(r127_s['pillar3']['vpft_ratio_s2']):.5f}", "U-06 Redheffer transmission ratio s=2"),
        ("valUSixVaidyaP", f"{float(r127_s['pillar3']['p_vaidya_23']):.3f}", "U-06 Vaidya-Page ODE order p23"),
        ("valUSixBDStratErr", _sci(float(r127_s['pillar3']['beta2_static_foil']), 2), "U-06 NG-IV.179a static collapse |beta|^2"),
        ("valUSixRWP", f"{float(r127_s['pillar3']['p_rw_23']):.3f}", "U-06 Yoshida RW greybody order p23"),
        ("valCSSMMaxOne", f"{float(r_css.m_max_cs1_msun):.3f}", "L7.3.4 CSS c_s^2=1 M_max (Msun)"),
        ("valCSSMMaxSix", f"{float(r_css.m_max_cs06_msun):.3f}", "L7.3.4 CSS c_s^2=0.6 M_max (Msun)"),
        ("valCSSTurnErr", _sci(float(r_css.turning_point_rel_err), 2), "L7.3.4 Chandrasekhar turning-point err"),
        ("valRHFVarGap", _sci(float(r101_s['pillar2']['variational_gap']), 2), "L7.3.15 single-sigma |g_H - g_F| gap"),
        ("valRHFPolyCS", f"{float(r101_s['pillar1']['poly_3nf_cs2_6n0_nogo']):.3f}", "L7.3.15a poly 3NF c_s^2(6n0) acausal"),
        ("valFTenUHalf", f"{float(f10['block_b_skyrmion_crystal']['u_half_hls']):.3f}", "F-10 Half-Skyrmion parity u_1/2"),
        ("valFTenSkP", f"{float(f10['block_b_skyrmion_crystal']['p_sk3d']):.3f}", "F-10 3D FCC Skyrmion convergence p"),
        ("valFTenStepMMax", f"{float(f10['block_c_pasta_tov']['step_core_tov']['M_max_msun']):.3f}", "F-10 Step core M_max (Msun)"),
        ("valFTenStepR", f"{float(f10['block_c_pasta_tov']['step_core_tov']['R_1418_km']):.2f}", "F-10 Step core R_1.418 (km)"),
        ("valFTenStepLam", f"{float(f10['block_c_pasta_tov']['step_core_tov']['Lambda_1400']):.1f}", "F-10 Step core Lambda_1.4"),
        ("valFTenStepDI", f"{float(f10['block_c_pasta_tov']['step_core_tov']['dI_crust_over_I_1400']) * 100.0:.2f}", "F-10 Step core dI_crust/I (%)"),
        ("valFTenGaussMMax", f"{float(f10['block_c_pasta_tov']['gauss_core_tov']['M_max_msun']):.3f}", "F-10 Gauss core M_max (Msun)"),
        ("valFTenGaussR", f"{float(f10['block_c_pasta_tov']['gauss_core_tov']['R_1418_km']):.2f}", "F-10 Gauss core R_1.418 (km)"),
        ("valFTenGaussLam", f"{float(f10['block_c_pasta_tov']['gauss_core_tov']['Lambda_1400']):.1f}", "F-10 Gauss core Lambda_1.4"),
        ("valFTenDropBub", f"{float(f10['block_c_pasta_tov']['ws_pasta']['ng170b_drop_ratio_bubble']):.3f}", "F-10 NG-IV.170b droplet/bubble overshoot"),
        ("valFTenUnprojEig", f"{float(f10['block_a_dbhf']['ng170a_unprojected_3sd1_eig']):.4f}", "F-10 NG-IV.170a unprojected 3SD1 eig"),
        ("valFTenPauliEig", f"{float(f10['block_a_dbhf']['pauli_n0_3sd1_eig']):.4f}", "F-10 Pauli-projected 3SD1 eig"),
        ("valUTwoTcRatio", f"{float(u02a['block_b_scale_and_native']['scale_16_4']['tc_over_sqrt_sigma_cont_ns']):.4f}", "U-02a continuum Tc/sqrt(sigma) (NS)"),
        ("valUTwoTcLat", f"{float(u02a['block_b_scale_and_native']['scale_16_4']['tc_over_sqrt_sigma_cont_lat']):.4f}", "U-02a continuum Tc/sqrt(sigma) (lat)"),
        ("valUTwoTcMeV", f"{float(r132_s['pillar4_gpu_provenance']['tc_quenched_mev']):.1f}", "U-02a quenched Tc (MeV)"),
        ("valUTwoJumpDfour", f"{float(u02a['block_b_scale_and_native']['native_2d4star']['p_jump']):.4f}", "U-02a native 2D4* |P| jump"),
        ("valUTwoJumpTKel", f"{float(u02a['block_b_scale_and_native']['native_tkel_z4']['p_jump']):.4f}", "U-02a native T_Kel x Z4 |P| jump"),
        ("valUTwoCoolRatio", f"{float(r132_s['pillar2_pure_bu_su3_thermal']['ng184a_cooling_ratio']):.2f}", "U-02a NG-IV.184a Nt=2->6 cooling drop"),
        ("valUTwoStepMMax", f"{float(u02a['block_c_qhc_cfl_eos']['branches']['Step_Core']['qhc_tov']['M_max_msun']):.3f}", "U-02a QHC-CFL Step M_max (Msun)"),
        ("valUTwoStepR", f"{float(u02a['block_c_qhc_cfl_eos']['branches']['Step_Core']['qhc_tov']['R_1418_km']):.2f}", "U-02a QHC-CFL Step R_1.418 (km)"),
        ("valUTwoStepLam", f"{float(u02a['block_c_qhc_cfl_eos']['branches']['Step_Core']['qhc_tov']['Lambda_1400']):.1f}", "U-02a QHC-CFL Step Lambda_1.4"),
        ("valUTwoGaussMMax", f"{float(u02a['block_c_qhc_cfl_eos']['branches']['Gauss_Core']['qhc_tov']['M_max_msun']):.3f}", "U-02a QHC-CFL Gauss M_max (Msun)"),
        ("valUTwoGaussR", f"{float(u02a['block_c_qhc_cfl_eos']['branches']['Gauss_Core']['qhc_tov']['R_1418_km']):.2f}", "U-02a QHC-CFL Gauss R_1.418 (km)"),
        ("valUTwoGaussLam", f"{float(u02a['block_c_qhc_cfl_eos']['branches']['Gauss_Core']['qhc_tov']['Lambda_1400']):.1f}", "U-02a QHC-CFL Gauss Lambda_1.4"),
        ("valUTwoDeltaCFL", f"{float(u02a['block_c_qhc_cfl_eos']['branches']['Step_Core']['delta_cfl_u2_mev']):.1f}", "U-02a CFL pairing gap at u2 (MeV)"),
        ("valUTwoSeidovM", f"{float(u02a['block_c_qhc_cfl_eos']['branches']['Step_Core']['mit_nogo']['M_max_msun']):.3f}", "U-02a NG-IV.184b MIT Seidov M_max (Msun)"),
        # --- Ch. 9 macros (pure ASCII letters, zero digits) ---
        ("valTDelNilpErr", _sci(float(r_tdel.dual_nilpotency_d1d0_err), 2), "L5.2.6 dual T_Del d1 d0 nilpotency err"),
        ("valTDelRTwoBiref", _sci(float(r_tdel.r2_max_birefringence), 2), "L5.2.6 r_J=2 max birefringence"),
        ("valTDelRThreeBiref", f"{float(r_tdel.r3_birefringence_110):.6f}", "L5.2.6 r_J=3 [110] birefringence"),
        ("valDualIsoErr", _sci(float(r_iso_ward.max_isospectral_err), 2), "L5.2.7 primal-dual 12-band isospectral err"),
        ("valWardPiFour", _sci(float(r_iso_ward.ward_pi_n4), 2), "L5.2.7 N=4 lattice Ward mass residual"),
        ("valWardPiSix", _sci(float(r_iso_ward.ward_pi_n6), 2), "L5.2.7 N=6 lattice Ward mass residual"),
        ("valFEECWittenErr", _sci(float(r_feec.witten_26_bijection_err), 2), "L5.2.8 FEEC 26<->26 Witten bijection err"),
        ("valFEECRaySingerErr", _sci(float(r_feec.ray_singer_unity_err), 2), "L5.2.8 FEEC Ray-Singer unity err"),
        ("valFEECZetaBirefErr", _sci(float(r_feec.zeta4_110_birefringence_err), 2), "L5.2.8 FEEC Delta zeta4 birefringence err"),
        ("valPGIsoErr", _sci(float(r_pg_iso.max_12band_isospectral_err), 2), "L5.2.10 Symanzik r1=2 photon-gluon iso err"),
        ("valPGCommRThree", f"{float(r_pg_iso.comm_kkel2_at_r3_norm):.4f}", "L5.2.10 [K_Kel, Delta2] norm at r1=3"),
        ("valGKDHodgeErr", _sci(float(r_gkd.kd_square_vs_hodge_err), 2), "L6.1.4 D_KD^2 vs Hodge Laplacian err"),
        ("valGKDPeierlsErr", _sci(float(r_gkd.peierls_minimal_shift_52x52_err), 2), "L6.1.4 Peierls minimal-coupling 52x52 err"),
        ("valGKDConvP", f"{float(r_gkd.gauged_minimal_coupling_conv_order_p):.4f}", "L6.1.4 gauged minimal coupling order p"),
        ("valGKDLandauP", f"{float(r_gkd.landau_dk_convergence_order_p):.4f}", "L6.1.4 Landau g->2 convergence order p"),
        ("valGKDGThreePt", f"{float(r_gkd.g_richardson_3pt):.5f}", "L6.1.4 3-pt Richardson Landau g-factor"),
        ("valGKDNxEight", f"{float(r_gkd.g_eff_by_nx[8]):.5f}", "L6.1.4 Landau g_eff at N_x=8"),
        ("valGKDNxTwelve", f"{float(r_gkd.g_eff_by_nx[12]):.5f}", "L6.1.4 Landau g_eff at N_x=12"),
        ("valGKDNxSixteen", f"{float(r_gkd.g_eff_by_nx[16]):.5f}", "L6.1.4 Landau g_eff at N_x=16"),
        ("valGKDNxTwoFour", f"{float(r_gkd.g_eff_by_nx[24]):.5f}", "L6.1.4 Landau g_eff at N_x=24"),
        ("valGKDLabShift", _sci(float(r_gkd.lab_10t_g_shift), 2), "L6.1.4 lab 10 T lattice g shift"),
        ("valOhDAutoUnitErr", _sci(float(r_ohd_auto.u_st_unitarity_op_err), 2), "L6.3.3 O_h^D BCC automaton unitarity err"),
        ("valOhDAutoSpeedErr", _sci(float(r_ohd_auto.max_dirac_speed_err), 2), "L6.3.3 O_h^D BCC Dirac speed err"),
        ("valOhDKFourAlgErr", _sci(float(r_ohd_auto.k4_algebra_max_err), 2), "L6.3.3 K_4 Z_2 link-qubit CAR err"),
        ("valUNineSympErr", _sci(float(r125_s['pillar2']['symp_err_24']), 2), "U-09 Sp(24,R) symplecticity err"),
        ("valUNineWillErr", _sci(float(r125_s['pillar2']['williamson_err']), 2), "U-09 Williamson decomposition err"),
        ("valUNineCayleyP", f"{float(r125_s['pillar2']['p_cayley']):.4f}", "U-09 Cayley symplectic integrator order p"),
        ("valUNineDCEAc", f"{float(r125_s['pillar2']['n_dce_acoustic']):.4f}", "U-09 acoustic moving-collar DCE photon yield"),
        ("valUNineDCEOpt", _sci(float(r125_s['pillar2']['n_dce_optical']), 2), "U-09 optical moving-collar DCE photon yield"),
        ("valUNineDCESqDB", f"{float(r125_s['pillar2']['squeeze_db_ac']):.2f}", "U-09 acoustic DCE two-mode squeezing (dB)"),
        ("valUNineDCERWA", f"{float(r125_s['pillar2']['n_dce_rwa_foil']):.1f}", "U-09 NG-IV.177a RWA DCE null yield"),
        ("valUNineEulerBreach", _sci(float(r125_s['pillar2']['euler_symp_breach']), 2), "U-09 NG-IV.177b explicit Euler symp breach"),
        ("valUNineHOMVisRTwo", f"{float(r125_s['pillar3']['vis_hom_qm_r2']):.4f}", "U-09 r1=2 quantum HOM visibility"),
        ("valUNineHOMDipCl", f"{float(r125_s['pillar3']['p11_cl_dip']):.2f}", "U-09 NG-IV.177a classical HOM dip floor"),
        ("valUNineHOMVisRThree", f"{float(r125_s['pillar3']['vis_hom_r3_foil']):.4f}", "U-09 r1=3 non-Symanzik HOM visibility"),
        ("valUNineHOMPConv", f"{float(r125_s['pillar3']['p_hom_23']):.4f}", "U-09 HOM wavepacket convergence order p"),
        ("valUNineDuanLossy", f"{float(r125_s['pillar3']['duan_r1_lossy_085']):.4f}", "U-09 Duan-Simon lossy eta=0.85 witness"),
        ("valUNineVahlDB", f"{float(r125_s['pillar4']['db_out_vpft']):.1f}", "U-09 Vahlbruch 15 dB squeezing match"),
        ("valUNineLIGOFluxPhi", _sci(float(r125_s['pillar4']['dphi_ligo_uv_rad']), 2), "U-09 LIGO O4 UV phase shift (rad)"),
        ("valUNineSQUIDPeak", f"{float(r125_s['pillar4']['n_squid_peak']):.4f}", "U-09 SQUID peak DCE photon yield"),
        ("valUNineLHAASORThree", _sci(float(r125_s['pillar4']['dpsi_lhaaso_r3']), 2), "U-09 NG-IV.177b r1=3 LHAASO phase (rad)"),
        ("valUFourDiracP", f"{float(r123_p2['p_dirac_1s']):.4f}", "U-04 core-regular Dirac 1S order p"),
        ("valUFourZetaCrBU", f"{float(r123_p2['zeta_cr_lam002']):.4f}", "U-04 pure-BU critical Z alpha (lam=0.02)"),
        ("valUFourUehlP", f"{float(r123_p2['p_uehl']):.4f}", "U-04 Uehling integral convergence order p"),
        ("valUFourHSIError", _sci(float(r123_p3['h_self_int_err']), 2), "U-04 DHF H self-interaction cancellation err"),
        ("valUFourHHartreeBias", f"{float(r123_p3['h_hartree_si_bias']):.4f}", "U-04 NG-IV.175b naive Hartree H bias (Eh)"),
        ("valUFourNeSOSplit", f"{float(r123_p3['ne_2p_so_split_eh']):.5f}", "U-04 Ne 2p spin-orbit splitting (Eh)"),
        ("valUFourEllPFm", f"{float(r123_p4['ell_p_fm']):.4f}", "U-04 Kamchatnov-Hopf proton scale ell_p (fm)"),
        ("valUFourRZpKHFm", f"{float(r123_p4['rz_p_kh_fm']):.4f}", "U-04 Kamchatnov-Hopf proton Zemach r_Z (fm)"),
        ("valUFourMuPLamb", f"{float(r123_p4['de_l_mup_th_mev']):.4f}", "U-04 mu-p 2P-2S Lamb shift (meV)"),
        ("valUFourMuPPull", f"{float(r123_p4['mup_sigma_vpft']):.2f}", "U-04 CREMA mu-p standardized pull"),
        ("valUFourMuPLegacyPull", f"{float(r123_p4['mup_sigma_legacy_nogo']):.1f}", "U-04 NG-IV.175a legacy r_p pull"),
        ("valUFourMuDLamb", f"{float(r123_p4['de_l_mud_th_mev']):.4f}", "U-04 mu-d 2P-2S Lamb shift (meV)"),
        ("valUFourMuDPull", f"{float(r123_p4['mud_sigma_vpft']):.2f}", "U-04 CREMA mu-d standardized pull"),
        ("valUFourMuHFSMHz", f"{float(r123_p4['nu_mu_hfs_mhz']):.3f}", "U-04 MuSEUM muonium 1S HFS (MHz)"),
        ("valUFourMuHFSPpm", f"{float(r123_p4['mu_hfs_ppm']):.2f}", "U-04 muonium 1S HFS residual (ppm)"),
        ("valUFourMuCoreHz", f"{float(r123_p4['mu_core_shift_hz']):.2f}", "U-04 sub-Planck muonium core shift (Hz)"),
        ("valUFourPsHFSGHz", f"{float(r123_p4['nu_ps_hfs_ghz']):.4f}", "U-04 positronium 1S HFS (GHz)"),
        ("valUFourPsNoAnnihGHz", f"{float(r123_p4['nu_ps_no_annih_ghz']):.2f}", "U-04 NG-IV.175b Ps no-annih foil (GHz)"),
        ("valUFourPsHFSPpm", f"{float(r123_p4['ps_hfs_ppm']):.1f}", "U-04 positronium 1S HFS residual (ppm)"),
        ("valUFourHeDHF", f"{float(r123_p4['he_dhf_eh']):.5f}", "U-04 physical He DHF energy (Eh)"),
        ("valUFourBeDHF", f"{float(r123_p4['be_dhf_eh']):.5f}", "U-04 physical Be DHF energy (Eh)"),
        ("valUFourNeDHF", f"{float(r123_p4['ne_dhf_eh']):.4f}", "U-04 physical Ne DHF energy (Eh)"),
        ("valUFourEZOneThreeEight", f"{float(r123_p4['e1s_z138_me']):.4f}", "U-04 Z=138 core-regular 1S energy (m_e)"),
        ("valUFourEZOneFiveZero", f"{float(r123_p4['e1s_z150_me']):.4f}", "U-04 Z=150 core-regular 1S energy (m_e)"),
        ("valUFourZCrSph", f"{float(r123_p4['z_cr_sph']):.2f}", "U-04 spherical nuclear Z_cr"),
        ("valUFourZCrTwoC", f"{float(r123_p4['z_cr_2c']):.2f}", "U-04 two-center quasi-molecular Z_cr"),
        ("valUFourTPosOneSevEight", f"{float(r123_p4['t_pos_178_kev']):.1f}", "U-04 Z=178 diving positron KE (keV)"),
        ("valUFourGamOneSevEight", f"{float(r123_p4['gam_178_kev']):.2f}", "U-04 Z=178 diving width (keV)"),
        ("valUFourTPosOneEightFour", f"{float(r123_p4['t_pos_184_kev']):.1f}", "U-04 Z=184 diving positron KE (keV)"),
        ("valUFourGamOneEightFour", f"{float(r123_p4['gam_184_kev']):.2f}", "U-04 Z=184 diving width (keV)"),
        ("valTVorOneLoopWitten", _sci(float(r_tvor_1l.witten_magnetic_bijection_err), 2), "L6.4.4 T_Vor magnetic Witten bijection err"),
        ("valTVorOneLoopSchwOne", f"{float(r_tvor_1l.schwinger_nf1_ratio):.3f}", "L6.4.4 n_flux=1 Schwinger match ratio"),
        ("valTVorOneLoopSchwTwo", f"{float(r_tvor_1l.schwinger_nf2_ratio):.3f}", "L6.4.4 n_flux=2 Schwinger match ratio"),
        ("valABJvzOne", f"{float(r_abj.abj_vz_nf1):.4f}", "L6.4.5 ABJ chiral LLL v_z (n_flux=1)"),
        ("valABJGapOne", f"{float(r_abj.abj_n1_gap_nf1):.4f}", "L6.4.5 ABJ n=1 Landau gap (n_flux=1)"),
        ("valUTwelveGWMaxErr", _sci(float(r126_s['pillar2']['max_gw_err']), 2), "U-12 overlap Ginsparg-Wilson err"),
        ("valUTwelveLLLErr", _sci(float(r126_s['pillar2']['max_lll_ov_err']), 2), "U-12 overlap LLL zero-mode err"),
        ("valUTwelveWilLLLBias", f"{float(r126_s['pillar2']['wil_lll_bias_finest']):.4f}", "U-12 NG-IV.178b Wilson O(aB) LLL bias"),
        ("valUTwelveWittenStr", _sci(float(r126_s['pillar2']['witten_str_max']), 2), "U-12 T_Vor Witten magnetic STr err"),
        ("valUTwelveSauterExact", f"{float(r126_s['pillar3']['p_sauter_exact']):.6f}", "U-12 exact Sauter pair probability"),
        ("valUTwelveSauterP", f"{float(r126_s['pillar3']['p_sauter_23']):.4f}", "U-12 Sauter quadrature order p"),
        ("valUTwelveAssistGain", f"{float(r126_s['pillar3']['assisted_enhancement']):.1f}", "U-12 dynamically assisted Schwinger gain"),
        ("valUTwelveWeakOvershootO", f"{float(eh_no_overshoot_100):.2f}", "U-12 NG-IV.178a weak EH O-mode index overshoot"),
        ("valUTwelveWeakOvershootDn", f"{float(r126_s['pillar3']['wk_overshoot_100']):.2f}", "U-12 NG-IV.178a weak EH Delta n birefringence overshoot"),
        ("valUTwelveWeakOvershootX", f"{float(r126_s['pillar3']['wk_nx_overshoot_100']):,.1f}", "U-12 NG-IV.178a weak EH X-mode overshoot"),
        ("valUTwelveNXCeil", _sci(float(r126_s['pillar3']['nx_ceiling_bu']), 3), "U-12 all-orders X-mode n-1 ceiling"),
        ("valUTwelveBCritG", _sci(float(r126_s['pillar4']['b_crit_g']), 3), "U-12 Schwinger critical B_crit (G)"),
        ("valUTwelveECritVM", _sci(float(r126_s['pillar4']['e_crit_vm']), 3), "U-12 Schwinger critical E_crit (V/m)"),
        ("valUTwelveRplFourU", f"{float(r126_s['pillar4']['r_pl_4u0142_over_rns']):.1f}", "U-12 4U 0142+61 R_pl/R_NS"),
        ("valUTwelveRplOneRXS", f"{float(r126_s['pillar4']['r_pl_1rxsj1708_over_rns']):.1f}", "U-12 1RXS J1708 R_pl/R_NS"),
        ("valUTwelveDnOneRXSExact", f"{float(r126_s['pillar4']['dn_1rxs_exact']):.5f}", "U-12 1RXS J1708 all-orders Delta n"),
        ("valUTwelveDnOneRXSWeak", f"{float(r126_s['pillar4']['dn_1rxs_weak']):.5f}", "U-12 1RXS J1708 weak-EH Delta n"),
        ("valUTwelveIXPEBIExcl", f"{float(r126_s['pillar4']['bi_ixpe_excl_sigma']):.2f}", "U-12 Born-Infeld IXPE exclusion pull"),
        ("valUTwelveLUXEPhaseOne", f"{float(r126_s['pillar4']['chi_luxe_phase1']):.3f}", "U-12 LUXE Phase-1 chi_SF"),
        ("valUTwelveLUXESurge", f"{float(r126_s['pillar4']['luxe_phase1_surge']):.1f}", "U-12 LUXE Phase-1 Schwinger surge ratio"),
        ("valUTwelvePVLASDn", _sci(float(r126_s['pillar4']['dn_pvlas_2p5t']), 3), "U-12 PVLAS 2.5 T Delta n"),
        ("valUTwelvePVLASPull", f"{float(r126_s['pillar4']['pvlas_pull_sigma']):.2f}", "U-12 PVLAS standardized pull"),
        ("valUTwelveUVMagShift", _sci(float(r126_s['pillar4']['uv_mag_shift']), 2), "U-12 magnetar UV lattice shift"),
        ("valQEDCTwoUni", f"{float(r_2l_bdr.c2_uni_float):.6f}", "L6.4.6 Sommerfield-Petermann C2^uni"),
        ("valQEDCTwoVPCont", f"{float(r_2l_bdr.c2_vp1_float):.8f}", "L6.4.6 continuum C2^VP (exact)"),
        ("valQEDMuonCTwo", f"{float(r_2l_bdr.muon_c2_total):.6f}", "L6.4.6 total muon 2-loop C2"),
        ("valQEDHVPDispersive", f"{float(r_hvp_hlbl.a_mu_hvp_144) * 1.0e10:.3f}", "L6.4.7 dispersive HVP (10^-10)"),
        ("valQEDHLbLPion", f"{float(r_hvp_hlbl.a_mu_hlbl_48) * 1.0e10:.4f}", "L6.4.7 Knecht-Nyffeler pi0 HLbL (10^-10)"),
        ("valQEDPiZeroWidth", f"{float(r_hvp_hlbl.gamma_pi0_nc3_ev):.3f}", "L6.4.7 N_c=3 WZW Gamma(pi0->gg) (eV)"),
        ("valQEDPSbOneFour", f"{float(r55_s.ps_gf_b1_4):.4f}", "L6.4.11 Pati-Salam SU(4) 1-loop b1_4"),
        ("valFTwelveQEDRainWard", _sci(float(f12_qed['max_rain_ward']), 2), "F-12 Block D max rainbow+tadpole Ward err"),
        ("valFTwelveQEDVPWard", _sci(float(f12_qed['max_vp_ward']), 2), "F-12 Block D max VP Ward err"),
        ("valFTwelveQEDCTwoSixteen", f"{float(f12_qed['c2_vp_lat_by_L']['16']):.6f}", "F-12 Block D 16^4 C2^VP"),
        ("valFTwelveQEDCTwoTwoFour", f"{float(f12_qed['c2_vp_lat_by_L']['24']):.6f}", "F-12 Block D 24^4 C2^VP"),
        ("valFTwelveQEDCTwoThreeTwo", f"{float(f12_qed['c2_vp_lat_by_L']['32']):.6f}", "F-12 Block D 32^4 C2^VP"),
        ("valFTwelveQEDCTwoExtrap", f"{float(f12_qed['c2_vp_extrap']):.6f}", "F-12 Block D extrap C2^VP"),
        ("valFTwelveQEDCTwoRelErr", f"{float(f12_qed['c2_vp_extrap_rel_err']) * 100.0:.3f}", "F-12 Block D C2^VP rel err (%)"),
        ("valFTwelveQEDWilTMRatio", f"{float(f12_qed['wilson_vs_tm_oa_ratio_finest']):.2f}", "F-12 Block D Wilson/TM O(a) error ratio"),
        ("valFTwelveTMRTwelve", _sci(float(f12_qed['tmr_hvp_by_L']['12']), 3), "F-12 Block D 12^4 TMR HVP"),
        ("valFTwelveTMRSixteen", _sci(float(f12_qed['tmr_hvp_by_L']['16']), 3), "F-12 Block D 16^4 TMR HVP"),
        ("valFTwelveTMRTwenty", _sci(float(f12_qed['tmr_hvp_by_L']['20']), 3), "F-12 Block D 20^4 TMR HVP"),
        ("valFTwelveTMRDriftPct", f"{float(f12_qed['tmr_drift_finest']) * 100.0:.3f}", "F-12 Block D 16^4->20^4 TMR drift (%)"),
        ("valRFourFurryErr", _sci(float(r64_s['furry_2_4_err']), 2), "L6.4.12 2^4 Furry charge-evenness err"),
        # --- Ch. 10 macros (pure ASCII letters, zero digits) ---
        ("valBipCPPhase", _sci(float(r_bip.bipartite_max_cp_phase), 2), "L5.1.2 bipartite max CP phase"),
        ("valBipUnpairedCP", f"{float(r_bip.unpaired_max_cp_phase):.4f}", "L5.1.2 unpaired max CP phase (rad)"),
        ("valTKelAnisoSC", f"{1.5 * _math.sqrt(3.0):.6f}", "L5.3.5 T_Kel strong-coupling A_hex/A_sq = 3 sqrt(3)/2"),
        ("valTKelCasimirRatio", f"{9.0 / 4.0:.2f}", "L5.3.5 C2(8)/C2(3) = 9/4"),
        ("valTKelYRatioCont", f"{0.5 * _math.sqrt(3.0):.4f}", "L5.3.5 continuum Fermat-Torricelli L_Y/L_V"),
        ("valTKelYRatioDisc", f"{9.0 / 12.0:.2f}", "L5.3.5 discrete 3x3x3 T_Kel Steiner saving"),
        ("valPSShamirWallFrac", f"{float(r_ps_dw.shamir_wall_3layer_frac) * 100.0:.2f}", "L6.1.6 3-layer Shamir wall frac (%)"),
        ("valPSShamirAniso", _sci(float(r_ps_dw.shamir_cone_anisotropy), 2), "L6.1.6 Shamir 4D cone anisotropy"),
        ("valPSOverlapGap", f"{float(r_ps_dw.overlap_corner_min_gap):.4f}", "L6.1.6 overlap BZ corner min gap"),
        ("valPSOverlapSpeedErr", _sci(float(r_ps_dw.overlap_cone_speed_err), 2), "L6.1.6 overlap cone speed err"),
        ("valPSChiralSplitRatio", f"{float(r_ps_dw.single_wall_chiral_splitting_ratio):.3f}", "L6.1.6 single-wall chiral Landau ratio"),
        ("valOhHpairEZ", f"{float(r_oh_smg.smg_hpair_e0):.4f}", "L5.3.2 quartic Hodge-pair SMG E_0"),
        ("valOhHpairGap", f"{float(r_oh_smg.smg_hpair_gap):.4f}", "L5.3.2 quartic Hodge-pair SMG gap"),
        ("valOhDUehlingOne", f"{float(r_ohd_dw.uehling_1taste_mhz):.3f}", "L5.3.4 single-taste Uehling 2S shift (MHz)"),
        ("valOhDUehlingTwo", f"{2.0 * float(r_ohd_dw.uehling_1taste_mhz):.3f}", "L5.3.3 2-taste doubled Uehling shift (MHz)"),
        ("valOhDLandauG", f"{float(r_ohd_dw.landau_g_extrap):.5f}", "L5.3.4 O_h^D BCC Landau g-factor"),
        ("valOhDDecayAlpha", f"{float(r_ohd_dw.dw_decay_alpha_10_14):.6f}", "L5.3.4 5D Shamir DW decay alpha"),
        ("valOhDExactLnFive", f"{float(r_ohd_dw.dw_exact_ln5):.6f}", "L5.3.4 exact ln(5) DW decay rate"),
        ("valOhDSmgNeutGap", f"{float(r_ohd_dw.smg16_min_gap_neut):.3f}", "L5.3.4 16-Weyl PS SMG min neutral gap"),
        ("valOhDSmgSpGap", f"{float(r_ohd_dw.smg16_min_gap_sp):.3f}", "L5.3.4 16-Weyl PS SMG min single-particle gap"),
        ("valWittenNonGamGap", f"{float(r_witten.min_nongamma_gap):.4f}", "L5.3.6 min non-Gamma BZ gap"),
        ("valWittenDWResid", _sci(float(r_witten.dw_chiral_resid), 2), "L5.3.6 L_s=12 DW chiral residual"),
        ("valWittenDeltaRho", f"{float(r_witten.drho_1loop_phys):.5f}", "L5.3.6 1-loop Veltman Delta rho"),
        ("valRSNaivePG", f"{float(r_rs_pt.min_naive_p_norm):.2f}", "L6.1.8 NG-IV.45 naive min ||p.G||_F"),
        ("valRSNaivePOneTwo", f"{float(r_rs_pt.min_naive_p12_norm):.2f}", "L6.1.8 NG-IV.45 naive min ||P1/2.G||_F"),
        ("valRSPTAeVP", _sci(float(r_rs_pt.da_e_vp_dipole), 2), "L6.1.8 Delta(1232) VP dipole |da_e|"),
        ("valRSPTAeThreeL", _sci(float(r_rs_pt.da_e_hlbl_pol_sq), 2), "L6.1.8 Delta(1232) 3L pol |da_e|"),
        ("valRSPTAeDimEight", _sci(float(r_rs_pt.da_e_dim8_pol), 2), "L6.1.8 Delta(1232) dim-8 |da_e|"),
        ("valRSPTLambHz", f"{float(r_rs_pt.dnu_lamb_2s_delta_hz):.3f}", "L6.1.8 Delta(1232) 2S Lamb shift (Hz)"),
        ("valRSixtyDeltaOneP", f"{float(r60_s.p1_delta_1p_over_g):.2f}", "L5.3.9 Spin(10) Casimir Delta_1p/G"),
        ("valRSixtyDeltaNeut", f"{float(r60_s.p1_delta_neut_over_g):.1f}", "L5.3.9 Spin(10) Casimir Delta_neut/G"),
        ("valRSixtySOneWind", f"{float(r60_s.p1_ng115a_s1_winding):.1f}", "L5.3.9 NG-IV.115a S^1 winding"),
        ("valRSixtyFiveBetaUV", f"{float(r65_s['sympy']['beta_uv_vpft']):.4f}", "L5.3.10/OS bare UV beta_UV"),
        ("valRSixtyFiveXiQCD", f"{float(r65_s['sympy']['xi_qcd_over_dk']):,.0f}", "L5.3.10/OS xi_QCD/d_K"),
        ("valRSixtyFiveSOVolTwo", f"{float(r65_s['sympy']['so13_vol_eta2']):.3f}", "L5.3.10 SO(1,3) vol eta=2"),
        ("valRSixtyFiveSOVolTen", _sci(float(r65_s['sympy']['so13_vol_eta10']), 2), "L5.3.10 SO(1,3) vol eta=10"),
        ("valFTwelveSMGCosSixteen", f"{float(f12_smg['mc_5d_by_vol']['16']['cos_mean']):.7f}", "F-12 Block C V=16 <cos theta_Pf>"),
        ("valFTwelveSMGCosThirtyTwo", f"{float(f12_smg['mc_5d_by_vol']['32']['cos_mean']):.8f}", "F-12 Block C V=32 <cos theta_Pf>"),
        ("valFTwelveSMGCosSixtyFour", f"{float(f12_smg['mc_5d_by_vol']['64']['cos_mean']):.8f}", "F-12 Block C V=64 <cos theta_Pf>"),
        ("valFTwelveSMGPhiSixteen", f"{float(f12_smg['mc_5d_by_vol']['16']['phi2_mean']):.4f}", "F-12 Block C V=16 <|Phi_bar|^2>"),
        ("valFTwelveSMGPhiThirtyTwo", f"{float(f12_smg['mc_5d_by_vol']['32']['phi2_mean']):.4f}", "F-12 Block C V=32 <|Phi_bar|^2>"),
        ("valFTwelveSMGPhiSixtyFour", f"{float(f12_smg['mc_5d_by_vol']['64']['phi2_mean']):.4f}", "F-12 Block C V=64 <|Phi_bar|^2>"),
        ("valFTwelveSMGChiSixteen", f"{float(f12_smg['mc_5d_by_vol']['16']['chi_pms']):.3f}", "F-12 Block C V=16 chi_PMS"),
        ("valFTwelveSMGChiSixtyFour", f"{float(f12_smg['mc_5d_by_vol']['64']['chi_pms']):.3f}", "F-12 Block C V=64 chi_PMS"),
        ("valFTwelveSMGCosLsSix", f"{float(f12_smg['mc_5d_by_ls']['6']['cos_mean']):.7f}", "F-12 Block C Ls=6 <cos theta_Pf>"),
        ("valFTwelveSMGCosLsTwelve", f"{float(f12_smg['mc_5d_by_ls']['12']['cos_mean']):.8f}", "F-12 Block C Ls=12 <cos theta_Pf>"),
        ("valFTwelveSMGGRLSix", _sci(float(f12_smg['mc_5d_by_ls']['6']['g_rl_fro_per_dof']), 2), "F-12 Block C Ls=6 ||G_RL||_F/dof"),
        ("valFTwelveSMGGRLEight", _sci(float(f12_smg['mc_5d_by_ls']['8']['g_rl_fro_per_dof']), 2), "F-12 Block C Ls=8 ||G_RL||_F/dof"),
        ("valFTwelveSMGGRLTwelve", _sci(float(f12_smg['mc_5d_by_ls']['12']['g_rl_fro_per_dof']), 2), "F-12 Block C Ls=12 ||G_RL||_F/dof"),
        ("valFTwelveSMGGRLSupp", f"{float(f12_smg['grl_leakage_suppression']):.2f}", "F-12 Block C G_RL leakage suppression"),
        ("valFTwelveSMGGPRFour", f"{float(f12_smg['gpr_4d_by_L']['4']['m_gpr']):.3f}", "F-12 Block C 4^4 m_GPR"),
        ("valFTwelveSMGGPRSix", f"{float(f12_smg['gpr_4d_by_L']['6']['m_gpr']):.3f}", "F-12 Block C 6^4 m_GPR"),
        ("valFTwelveSMGGPREight", f"{float(f12_smg['gpr_4d_by_L']['8']['m_gpr']):.3f}", "F-12 Block C 8^4 m_GPR"),
        ("valFTwelveSMGRatioFour", _sci(float(f12_smg['gpr_4d_by_L']['4']['ratio_half']), 2), "F-12 Block C 4^4 C_FC(L/2)/C_FC(0)"),
        ("valFTwelveSMGRatioSix", _sci(float(f12_smg['gpr_4d_by_L']['6']['ratio_half']), 2), "F-12 Block C 6^4 C_FC(L/2)/C_FC(0)"),
        ("valFTwelveSMGRatioEight", _sci(float(f12_smg['gpr_4d_by_L']['8']['ratio_half']), 2), "F-12 Block C 8^4 C_FC(L/2)/C_FC(0)"),
        ("valFTwelveSMGGPRRes", _sci(float(f12_smg['max_gpr_res']), 2), "F-12 Block C max GPR CG residual"),
        ("valFTwelveSMGGPRWeak", f"{float(f12_smg['m_gpr_weak_nogo172b']):.4f}", "F-12 Block C NG-IV.172b weak-Yukawa m_GPR"),
        ("valHRBevelInterf", f"{float(r105_f['pillar1']['bevel_3cycle_interference']):.4f}", "L5.2.26a 3-cycle bevel interference"),
        ("valHRVubFiveZeroUV", f"{float(r105_f['pillar1']['v_ub_5zero_closed_uv']):.6f}", "L5.2.26a UV |V_ub| 5-zero closed"),
        ("valHRVubOpenUV", f"{float(r105_f['pillar1']['v_ub_open_chain_uv']):.6f}", "L5.2.26 UV |V_ub| open-chain 2-hop"),
        ("valHRVubFiveZeroMZ", f"{float(r105_f['pillar4_quarantined']['five_zero_closed']['v_ub']):.6f}", "L5.2.26a m_Z |V_ub| 5-zero"),
        ("valHRVubOpenMZ", f"{float(r105_f['pillar4_quarantined']['open_chain_2hop']['v_ub']):.6f}", "L5.2.26 m_Z |V_ub| open-chain"),
        ("valHRVubErrFiveZeroPct", f"{float(r105_f['pillar4_quarantined']['vub_rel_err_5zero']) * 100.0:.2f}", "L5.2.26a |V_ub| overshoot vs PDG (%)"),
        ("valHRVubErrOpenPct", f"{float(r105_f['pillar4_quarantined']['vub_rel_err_open_chain']) * 100.0:.2f}", "L5.2.26 |V_ub| residual vs PDG (%)"),
        ("valHRMdMsClosedMZ", f"{float(r105_f['pillar4_quarantined']['five_zero_closed']['md_over_ms_mz']):.5f}", "L5.2.26a closed 5-zero m_d/m_s(m_Z)"),
        ("valHRMdMsClosedErrPct", f"{float(r105_f['pillar4_quarantined']['five_zero_closed']['md_ms_rel_err_pdg24']) * 100.0:.2f}", "L5.2.26a closed m_d/m_s err vs PDG (%)"),
        ("valHRMdMsOpenMZ", f"{float(r105_f['pillar4_quarantined']['open_chain_2hop']['md_over_ms_mz']):.5f}", "L5.2.26 open-chain m_d/m_s(m_Z)"),
        ("valHRMdMsOpenErrPct", f"{float(r105_f['pillar4_quarantined']['open_chain_2hop']['md_ms_rel_err_pdg24']) * 100.0:.2f}", "L5.2.26 open-chain m_d/m_s err vs PDG (%)"),
        ("valHRLeptEpsTree", _sci(float(r105_f['pillar2']['max_tree_flavored_eps1']), 2), "L5.2.26a max flavored |eps_1^tree|"),
        ("valHRLeptEpsRGE", _sci(float(r105_f['pillar2']['max_rge_eps1']), 2), "L5.2.26a max 1-loop RGE |eps_1^RGE|"),
        ("valHRCogenRKFourP", f"{float(r105_f['pillar3']['p_rk4_min']):.4f}", "L5.2.26 co-genesis RK4 order p"),
        ("valHRCogenSinSqTwoThree", f"{float(r105_f['pillar3']['branches']['minus_delta_bev']['s23_sq']):.4f}", "L5.2.26 upper octant sin^2(theta_23)"),
        ("valUFourteenPBreakMin", f"{float(r130_p2['dw_p_break_min']):.2f}", "U-14 Shamir P/C breaking floor"),
        ("valUFourteenTBreakMin", f"{float(r130_p2['dw_t_break_min']):.5f}", "U-14 Shamir T/CP breaking floor"),
        ("valUFourteenMResSix", _sci(float(r130_p2['shamir_m_res_vals'][0]), 3), "U-14 L_s=6 Shamir m_res"),
        ("valUFourteenMResEight", _sci(float(r130_p2['shamir_m_res_vals'][1]), 3), "U-14 L_s=8 Shamir m_res"),
        ("valUFourteenMResTwelve", _sci(float(r130_p2['shamir_m_res_vals'][2]), 3), "U-14 L_s=12 Shamir m_res"),
        ("valUFourteenFoilSplit", f"{float(r130_p2['foil_spec_split_b015']):.4f}", "U-14 NG-IV.182a b3=0.15 spin-C split"),
        ("valUFourteenHSplit", _sci(float(r130_p3['axial_torsion_h_split']), 2), "U-14 NG-IV.182a H-Hbar 1S split (b3=1e-7)"),
        ("valUFourteenBZPiFine", f"{float(r130_p2['bz_2d4star']['pi_fine']):.5f}", "U-14 2D4* 10^4 BZ Pi_11"),
        ("valUFourteenDiracP", f"{float(r130_p3['p_dirac_23']):.4f}", "U-14 Dirac-Coulomb H/Hbar order p"),
        ("valUFourteenSkyrmeP", f"{float(r130_p3['p_skyrme_23']):.4f}", "U-14 BPS-Skyrme B=+/-1 order p"),
        ("valUFourteenSOThreeRatio", f"{float(r130_p3['so3_overrotation_ratio']):.4f}", "U-14 NG-IV.182a SO(3) overrotation ratio"),
        ("valUFourteenSOThreeQM", f"{float(r130_p4['so3_qm_foil']):.4f}", "U-14 NG-IV.182a SO(3) q/m foil"),
        ("valUFourteenSOThreeBASE", _sci(float(r130_p4['so3_base_sigma']), 3), "U-14 NG-IV.182a SO(3) BASE pull"),
        ("valUFourteenWEPP", f"{float(r130_p3['wep_irk4']['p_irk4_wep']):.4f}", "U-14 IRK4 Dirac free-fall WEP order p"),
        ("valUFourteenGbarOverG", f"{float(r130_p4['vpft_gbar_over_g']):.6f}", "U-14 VPFT gbar/g ratio"),
        ("valUFourteenAlphaGPull", f"{float(r130_p4['alphag_pull']):.2f}", "U-14 ALPHA-g standardized pull"),
        ("valUFourteenAlphaHFSPull", f"{float(r130_p4['alpha_hfs_pull']):.4f}", "U-14 ALPHA HFS standardized pull"),
        ("valUFourteenBaseQMPull", f"{float(r130_p4['base_qm_pull']):.4f}", "U-14 BASE |q/m| standardized pull"),
        ("valUFourteenBaseGPPull", f"{float(r130_p4['base_gp_pull']):.4f}", "U-14 BASE g_p/g_pbar standardized pull"),
        ("valUFourteenMorrisonG", f"{float(r130_p3['wep_irk4']['morrison_gbar_over_g']):.4f}", "U-14 NG-IV.182b Morrison gbar/g"),
        ("valUFourteenMorrisonPull", f"{float(r130_p4['morrison_alphag_sigma']):.2f}", "U-14 NG-IV.182b Morrison ALPHA-g pull"),
        ("valUFourteenFifthSplitPct", f"{float(r130_p3['wep_irk4']['fifth_force_rel_split']) * 100.0:.2f}", "U-14 NG-IV.182b U(1)_B-L split (%)"),
        ("valUFourteenFifthEta", _sci(float(r130_p4['unscreened_bl_eta_foil']), 3), "U-14 NG-IV.182b unscreened eta_B-L"),
        ("valUFourteenLambdaBL", _sci(float(r130_p4['lambda_bl_m']), 3), "U-14 screened B-L range lambda (m)"),
        ("valUFourteenREarthLam", _sci(float(r130_p4['r_earth_over_lambda_bl']), 2), "U-14 R_Earth / lambda_B-L"),
        # --- Ch. 11 macros (pure ASCII letters, zero digits) ---
        # Thm. 11.2 / L5.2.25 & L5.2.25a_NOGO (Riccati midpoint + color-singlet u-quark)
        ("valRiccatiBandRatio", f"{float(r100_f['pillar1']['band_4th_power_ratio']):.2f}", "L5.2.25a 4th-power Riccati f_EW band ratio"),
        ("valRiccatiRKFourP", f"{float(r100_f['pillar1']['p_rk4']):.4f}", "L5.2.25 Riccati RK4 convergence order"),
        ("valUpQuarkSingletMeV", f"{float(r100_f['pillar4_quarantined']['color_singlet']['mu_2gev_mev']):.3f}", "L5.2.25 color-singlet m_u(2 GeV) (MeV)"),
        ("valUpQuarkSingletErrPct", f"{float(r100_f['pillar4_quarantined']['color_singlet']['rel_err_2gev']) * 100.0:+.2f}", "L5.2.25 color-singlet m_u err vs PDG (%)"),
        ("valUpQuarkUnnormMeV", f"{float(r100_f['pillar4_quarantined']['unnormalized']['mu_2gev_mev']):.3f}", "L5.2.25a unnormalized m_u(2 GeV) (MeV)"),
        ("valUpQuarkUnnormRatio", f"{float(r100_f['pillar4_quarantined']['unnormalized']['mu_over_mt_ratio_to_pdg']):.4f}", "L5.2.25a unnormalized m_u/m_t overshoot"),
        ("valUpQuarkAntuschP", f"{float(r100_f['pillar2']['p_antusch_rg']):.3f}", "L5.2.25 Antusch 1-loop RG convergence order"),
        # Thm. 11.3 / F-07 quenched 4D SU(4) on 2D4* (NVIDIA L4 16^4)
        ("valFSevenPBloch", f"{float(f07_obs['block_a_weak_coupling']['p_bloch']):.4f}", "F-07 SU(4) Bloch weak-coupling order p"),
        ("valFSevenPWf", f"{float(f07_obs['block_b_wilson_flow_sigma4']['rk3_wf_3step_convergence']['p_wf']):.3f}", "F-07 RK3 Wilson flow order p"),
        ("valFSevenSigFVDrift", f"{float(f07_obs['block_b_wilson_flow_sigma4']['sigma4_fv_drift_12_vs_16']):.5f}", "F-07 sigma4 FV drift 12^4 vs 16^4"),
        ("valFSevenQTopErr", _sci(float(f07_obs['block_b_wilson_flow_sigma4']['q1_smooth_bogomolnyi']['16']['q_abs_err']), 2), "F-07 16^4 smooth Q=1 clover abs err"),
        ("valFSevenKappaChi", f"{float(f07_obs['block_d_quenched_spectroscopy']['pure_gauge_wv_de_scale']['kappa_chi_16']):.4f}", "F-07 16^4 quenched kappa_chi"),
        ("valFSevenFrozenChiTop", _sci(float(f07_obs['block_c_topological_chi']['ng166a_b16_frozen_chi_top']), 2), "F-07 NG-IV.167a beta=16 frozen chi_top"),
        ("valFSevenRAOverV", f"{float(f07_obs['block_d_quenched_spectroscopy']['by_volume']['16']['R_A_over_V_chiral']):.4f}", "F-07 16^4 chiral m_A/m_V"),
        ("valFSevenRAOverVSep", f"{float(f07_obs['block_d_quenched_spectroscopy']['by_volume']['16']['R_A_over_V_separate_intercepts']):.4f}", "F-07 16^4 separate-intercept m_A/m_V"),
        ("valFSevenSqrtSigOverF", f"{float(f07_obs['block_d_quenched_spectroscopy']['by_volume']['16']['sqrt_sigma_over_f_PS']):.4f}", "F-07 16^4 sqrt(sigma4)/f_PS"),
        ("valFSevenLambdaDEMeV", f"{float(f07_obs['block_d_quenched_spectroscopy']['pure_gauge_wv_de_scale']['lambda_de_pure_gauge_mev']):.4f}", "F-07 quenched WV DE scale (meV)"),
        ("valFSevenOmegaCLo", f"{float(f07_obs['block_d_quenched_spectroscopy']['ng166b_coleman_qhopfion']['omega_c_h2_2V_ksrf_band'][0]):.4f}", "F-07 2V KSRF DM band low"),
        ("valFSevenOmegaCHi", f"{float(f07_obs['block_d_quenched_spectroscopy']['ng166b_coleman_qhopfion']['omega_c_h2_2V_ksrf_band'][1]):.4f}", "F-07 2V KSRF DM band high"),
        ("valFSevenSingleVCol", f"{float(f07_obs['block_d_quenched_spectroscopy']['ng166b_coleman_qhopfion']['single_V']['col_min']):.4f}", "F-07 NG-IV.167b single-V Coleman min"),
        ("valFSevenTwoVCol", f"{float(f07_obs['block_d_quenched_spectroscopy']['ng166b_coleman_qhopfion']['two_V_ksrf']['col_min']):.4f}", "F-07 stable 2V KSRF Coleman min"),
        # Thm. 11.4 / U-01 & U-10 (MCHM5 FCNC, EDM, EWPO, low-Q^2 weak mixing)
        ("valUOneMToneGeV", f"{float(r121_f['pillar4_quarantined_empirical']['m_t1_pred_gev']):,.2f}", "U-01/U-10 MCHM5 top partner M_T1 (GeV)"),
        ("valUOneMRhoGeV", f"{float(r121_f['pillar4_quarantined_empirical']['m_rho_minus_gev']):,.2f}", "U-01/U-10 MCHM5 rho- partner (GeV)"),
        ("valUOneKaonSuppress", _sci(float(r121_f['pillar2_pure_bu_fcnc_edm']['kaon_lr_suppression']), 2), "U-01 Pillar-2 aligned/anarchic Kaon LR suppression"),
        ("valUOneEDMSuppress", _sci(float(r121_f['pillar2_pure_bu_fcnc_edm']['edm_dipole_suppression']), 2), "U-01 Pillar-2 aligned/anarchic EDM suppression"),
        ("valUOneKaonPFMult", _sci(float(r121_f['pillar4_quarantined_empirical']['im_c4_sd_anarchic_nogo']) / float(r121_f['pillar4_quarantined_empirical']['im_c4_sd_vpft']), 2), "U-01 Pillar-4 anarchic/aligned Im(C4_sd) ratio"),
        ("valUOneEDMPFMult", _sci(float(r121_f['pillar4_quarantined_empirical']['de_anarchic_nogo_ecm']) / float(r121_f['pillar4_quarantined_empirical']['de_vpft_ecm']), 2), "U-01 Pillar-4 anarchic/aligned |d_e| ratio"),
        ("valUOneKaonBreach", f"{float(r121_f['pillar4_quarantined_empirical']['im_c4_sd_anarchic_nogo']) / 9.6e-16:.1f}", "U-01 NG-IV.173a anarchic Kaon breach vs UTfit"),
        ("valUOneEDMBreach", _sci(float(r121_f['pillar4_quarantined_empirical']['de_anarchic_nogo_ecm']) / 4.1e-30, 2), "U-01 NG-IV.173a anarchic EDM breach vs JILA"),
        ("valUOneImCFourVPFT", _sci(float(r121_f['pillar4_quarantined_empirical']['im_c4_sd_vpft']), 2), "U-01 VPFT Im(C4_sd)"),
        ("valUOneImCFourAnarch", _sci(float(r121_f['pillar4_quarantined_empirical']['im_c4_sd_anarchic_nogo']), 2), "U-01 NG-IV.173a anarchic Im(C4_sd)"),
        ("valUOneDEVPFT", _sci(float(r121_f['pillar4_quarantined_empirical']['de_vpft_ecm']), 2), "U-01 VPFT |d_e| (e cm)"),
        ("valUOneDEAnarch", _sci(float(r121_f['pillar4_quarantined_empirical']['de_anarchic_nogo_ecm']), 2), "U-01 NG-IV.173a anarchic |d_e| (e cm)"),
        ("valUOneBRMuEGam", _sci(float(r121_f['pillar4_quarantined_empirical']['mu_egamma_br_vpft']), 2), "U-01 VPFT BR(mu->e gamma)"),
        ("valUOneBRKL", _sci(float(r121_f['pillar4_quarantined_empirical']['kl_mue_br_vpft']), 2), "U-01 VPFT BR(K_L->mu e)"),
        ("valUTenDeltaS", f"{float(r121_f['pillar4_quarantined_empirical']['ds_tot']):.4f}", "U-10 MCHM5 oblique Delta S"),
        ("valUTenDeltaT", f"{float(r121_f['pillar4_quarantined_empirical']['dt_tot']):.4f}", "U-10 MCHM5 oblique Delta T"),
        ("valUTenChiSqST", f"{float(r121_f['pillar4_quarantined_empirical']['chi2_st_vpft']):.3f}", "U-10 MCHM5 (Delta S, Delta T) chi^2"),
        ("valUTenChiSqNonCust", f"{float(r121_f['pillar4_quarantined_empirical']['chi2_st_noncust_nogo']):,.1f}", "U-10 NG-IV.173b uncustodial chi^2"),
        ("valUTenChiSqFourplet", f"{float(r121_f['pillar4_quarantined_empirical']['chi2_st_fourplet_nogo']):.2f}", "U-10 NG-IV.173b fourplet chi^2"),
        ("valUTenZMCHMFour", f"{float(r121_f['pillar4_quarantined_empirical']['z_mchm4_nogo']):.2f}", "U-10 NG-IV.173b MCHM4 Z->bb sigma"),
        ("valUTenKappaV", f"{float(r121_f['pillar4_quarantined_empirical']['kappa_v']):.4f}", "U-10 MCHM5 Higgs kappa_V"),
        ("valUTenKappaF", f"{float(r121_f['pillar4_quarantined_empirical']['kappa_f']):.4f}", "U-10 MCHM5 Higgs kappa_F"),
        ("valUTenChiSqHiggs", f"{float(r121_f['pillar4_quarantined_empirical']['chi2_higgs_7']):.3f}", "U-10 7-channel Higgs chi^2"),
        ("valUTenMWGeV", f"{float(r121_f['pillar4_quarantined_empirical']['m_w_vpft_gev']):.3f}", "U-10 MCHM5 M_W (GeV)"),
        ("valUTenGammaZGeV", f"{float(r121_f['pillar4_quarantined_empirical']['gamma_z_vpft_gev']):.4f}", "U-10 MCHM5 Gamma_Z (GeV)"),
        ("valUTenQWCs", f"{float(r121_f['pillar4_quarantined_empirical']['qw_cs_vpft']):.2f}", "U-10 APV Cs Q_W"),
        ("valUTenQWP", f"{float(r121_f['pillar4_quarantined_empirical']['qw_p_vpft']):.4f}", "U-10 Qweak proton Q_W^p"),
        # Thm. 11.5 / U-05 (Daisy EW crossover, O(3) bounce, LISA/DECIGO GW)
        ("valUFiveTcGeV", f"{float(r122_f['pillar4_quarantined_empirical']['tc_ew_gev']):.2f}", "U-05 Daisy EW crossover T_c (GeV)"),
        ("valUFiveVcTcDaisy", f"{float(r122_f['pillar4_quarantined_empirical']['vc_over_tc_daisy']):.4f}", "U-05 Daisy v_c/T_c"),
        ("valUFiveVcTcNoDaisy", f"{float(r122_f['pillar4_quarantined_empirical']['vc_over_tc_nodaisy']):.4f}", "U-05 NG-IV.174b non-Daisy v_c/T_c"),
        ("valUFiveTSphGeV", f"{float(r122_f['pillar4_quarantined_empirical']['t_sph_freezeout_gev']):.2f}", "U-05 sphaleron freeze-out T_sph (GeV)"),
        ("valUFiveChiSqFO", f"{float(r122_f['pillar4_quarantined_empirical']['chi2_fo_nogo']):.1f}", "U-05 NG-IV.174a forced-FOEWPT chi^2"),
        ("valUFiveTrapMinSThree", f"{float(r122_f['pillar4_quarantined_empirical']['trapped_min_s3_over_t']):.2f}", "U-05 NG-IV.174b trapped min S_3/T"),
        ("valUFiveFPkAOneMHz", f"{float(r122_f['pillar4_quarantined_empirical']['f_pk_a1_mhz']):.2f}", "U-05 branch A1 f_peak (mHz)"),
        ("valUFiveSNRDecAOne", f"{float(r122_f['pillar4_quarantined_empirical']['snr_decigo_a1']):.2f}", "U-05 branch A1 DECIGO SNR"),
        ("valUFiveFPkATwoMHz", f"{float(r122_f['pillar4_quarantined_empirical']['f_pk_a2_mhz']):.2f}", "U-05 branch A2 f_peak (mHz)"),
        ("valUFiveSNRLisaATwo", f"{float(r122_f['pillar4_quarantined_empirical']['snr_lisa_a2']):.2f}", "U-05 branch A2 LISA SNR"),
        ("valUFiveSNRLisaSuper", f"{float(r122_f['pillar4_quarantined_empirical']['snr_lisa_a2_super']):,.2f}", "U-05 branch A2 supercooled LISA SNR"),
        ("valUFiveSNRDecATwo", _sci(float(r122_f['pillar4_quarantined_empirical']['snr_decigo_a2']), 2), "U-05 branch A2 DECIGO SNR"),
        # Thm. 11.6 / L5.2.24 unified P_q/P_l projector alignment
        ("valFlavorCovErr", _sci(float(r93_s['u3_qln_basis_cov_err']), 2), "L5.2.24 U(3)_Q,L,N basis covariance err"),
        # Thm. 11.7 / U-13 (MSW solar/PREM/DUNE/NSI)
        ("valUThirteenSTwelveSq", f"{float(r129_f['pillar2']['s12_sq_bu']):.4f}", "U-13 TM1 sin^2(theta_12)"),
        ("valUThirteenSThirteenSq", f"{float(r129_f['pillar2']['s13_sq_bu']):.5f}", "U-13 TM1 sin^2(theta_13)"),
        ("valUThirteenSTwoThreeSq", f"{float(r129_f['pillar2']['s23_sq_bu']):.4f}", "U-13 TM1 sin^2(theta_23)"),
        ("valUThirteenPeeEightB", f"{float(r129_f['pillar4']['pee_8b_cf4']):.4f}", "U-13 8B solar CF4 P_ee"),
        ("valUThirteenSNOPull", f"{float(r129_f['pillar4']['sno_pull']):.2f}", "U-13 SNO pull (sigma)"),
        ("valUThirteenSKFourPull", f"{float(r129_f['pillar4']['sk4_pull']):.2f}", "U-13 SK-IV pull (sigma)"),
        ("valUThirteenVacSNOSig", f"{float(r129_f['pillar4']['vac_foil_sno_sig']):.2f}", "U-13 NG-IV.181a vacuum-foil SNO sigma"),
        ("valUThirteenVacSKSig", f"{float(r129_f['pillar4']['vac_foil_sk4_sig']):.2f}", "U-13 NG-IV.181a vacuum-foil SK-IV sigma"),
        ("valUThirteenADNSKPct", f"{float(r129_f['pillar4']['a_dn_sk_pct']):.2f}", "U-13 SK-IV day-night A_DN (%)"),
        ("valUThirteenKamPull", f"{float(r129_f['pillar4']['kamland_pull']):.3f}", "U-13 KamLAND pull (sigma)"),
        ("valUThirteenACPNO", f"{float(r129_f['pillar3']['acp_no_bu']):.4f}", "U-13 NO DUNE A_CP"),
        ("valUThirteenACPIO", f"{float(r129_f['pillar3']['acp_io_bu']):.4f}", "U-13 IO DUNE A_CP"),
        ("valUThirteenEpsPSLQ", _sci(float(r129_f['pillar4']['eps_ps_lq']), 2), "U-13 Pati-Salam LQ NSI eps"),
        ("valUThirteenEpsTeVFoil", f"{float(r129_f['pillar4']['eps_tev_lq_foil']):.5f}", "U-13 NG-IV.181b TeV LQ NSI foil"),
        ("valUThirteenCohPull", f"{float(r129_f['pillar4']['coherent_univ_pull']):.4f}", "U-13 COHERENT universal pull"),
        # Thm. 11.8 / F-09 A=7 nonlocal Slater-RGM/GCM 3NF & IRK4 BBN (Tesla T4)
        ("valFNineSSevenPerms", f"{int(f09_obs['block_a_s7_slater_gcm_rgm_equivalence']['n_s7_perms']):,}", "F-09 S_7 antisymmetrization permutations"),
        ("valFNineSThreeFourHV", f"{float(f09_obs['block_c_hankel_rgm_continuum_s34_ng169a_and_irk4_bbn']['half_vmd_s34_0_kevb']):.4f}", "F-09 Half-VMD S_34(0) (keV b)"),
        ("valFNineSThreeFourTC", f"{float(f09_obs['block_c_hankel_rgm_continuum_s34_ng169a_and_irk4_bbn']['top_core_s34_0_kevb']):.4f}", "F-09 Top-Core S_34(0) (keV b)"),
        ("valFNineSThreeFourMid", f"{float(f09_obs['block_c_hankel_rgm_continuum_s34_ng169a_and_irk4_bbn']['s34_0_midpoint_kevb']):.4f}", "F-09 midpoint S_34(0) (keV b)"),
        ("valFNineNGPeakRatio", f"{float(f09_obs['block_c_hankel_rgm_continuum_s34_ng169a_and_irk4_bbn']['ng169a_peak_ratio_ge250_vs_20']):.3f}", "F-09 NG-IV.169a local-2s peak ratio"),
        ("valFNineDsoBeHV", f"{float(f09_obs['block_b_6d_fm_2pi_3nf_and_5ch_rgm_bound_states']['models']['Half_VMD_Skyrme_FM6D']['dso_be7_mev']):.4f}", "F-09 Half-VMD 7Be SO split (MeV)"),
        ("valFNineDsoBeTC", f"{float(f09_obs['block_b_6d_fm_2pi_3nf_and_5ch_rgm_bound_states']['models']['Top_Core_Skyrme_FM6D']['dso_be7_mev']):.4f}", "F-09 Top-Core 7Be SO split (MeV)"),
        ("valFNineDsoBeTwoN", f"{float(f09_obs['block_b_6d_fm_2pi_3nf_and_5ch_rgm_bound_states']['models']['NG169b_2N_Only_SO_Foil']['dso_be7_mev']):.4f}", "F-09 NG-IV.169b 2N-only 7Be SO split (MeV)"),
        ("valFNineSixDDrift", _sci(float(f09_obs['block_b_6d_fm_2pi_3nf_and_5ch_rgm_bound_states']['drift_6d']), 2), "F-09 6D FM quadrature drift"),
        ("valFNineBBNYp", f"{float(f09_obs['block_c_hankel_rgm_continuum_s34_ng169a_and_irk4_bbn']['bbn_midpoint']['yp']):.5f}", "F-09 BBN midpoint Y_p"),
        ("valFNineBBNDH", _sci(float(f09_obs['block_c_hankel_rgm_continuum_s34_ng169a_and_irk4_bbn']['bbn_midpoint']['d_over_h']), 3), "F-09 BBN midpoint D/H"),
        ("valFNineBBNLiSeven", _sci(float(f09_obs['block_c_hankel_rgm_continuum_s34_ng169a_and_irk4_bbn']['bbn_midpoint']['li7_over_h']), 3), "F-09 BBN midpoint 7Li/H"),
        ("valFNinePIRKFour", f"{float(f09_obs['block_c_hankel_rgm_continuum_s34_ng169a_and_irk4_bbn']['bbn_midpoint']['p_irk4']):.3f}", "F-09 BBN IRK4 convergence order p"),
        # Thm. 11.9 / U-11 (medium & heavy nuclear DD-RHB, magic shells, drip line, pn-QRPA)
        ("valUElevenPbRch", f"{float(r128_p4['gauss_pb208_rch_fm']):.3f}", "U-11 208Pb charge radius (fm)"),
        ("valUElevenPbSkin", f"{float(r128_p4['gauss_pb208_skin_fm']):.4f}", "U-11 208Pb neutron skin (fm)"),
        ("valUElevenPrexSig", f"{float(r128_p4['prex2_sigma']):.3f}", "U-11 PREX-II skin pull (sigma)"),
        ("valUElevenRThreeBSig", f"{float(r128_p4['r3b_sigma']):.3f}", "U-11 R3B/CREX skin pull (sigma)"),
        ("valUElevenMaxRchErrPct", f"{float(r128_p4['max_rch_rel_err']) * 100.0:.2f}", "U-11 magic nuclei max R_ch err (%)"),
        ("valUElevenMaxEAErrPct", f"{float(r128_p4['max_ea_rel_err']) * 100.0:.2f}", "U-11 magic nuclei max E/A err (%)"),
        ("valUElevenMinGapMeV", f"{float(r128_p4['min_magic_gap_mev']):.3f}", "U-11 min magic shell gap (MeV)"),
        ("valUElevenCaThreeGap", f"{float(r128_p4['d3_ca43_mev']):.3f}", "U-11 43Ca odd-even stagger D^(3) (MeV)"),
        ("valUElevenCaThreeUnp", _sci(float(r128_p4['d3_ca43_unpaired_mev']), 2), "U-11 NG-IV.180a unpaired D^(3) (MeV)"),
        ("valUElevenCaSixtySTwoN", f"{float(r128_p4['s2n_ca60_mev']):+.3f}", "U-11 60Ca S_2n (MeV)"),
        ("valUElevenCaSixtyTwoSTwoN", f"{float(r128_p4['s2n_ca62_mev']):+.3f}", "U-11 62Ca S_2n (MeV)"),
        ("valUElevenPbGTGRCorr", f"{float(r128_p4['pb208_gtgr_corr_mev']):.2f}", "U-11 208Pb QRPA GTGR centroid (MeV)"),
        ("valUElevenPbGTGRUncorr", f"{float(r128_p4['pb208_gtgr_uncorr_mev']):.2f}", "U-11 NG-IV.180b uncorr GTGR centroid (MeV)"),
        ("valUElevenNiTHalfCorr", f"{float(r128_p4['ni78_thalf_corr_ms']):.2f}", "U-11 78Ni QRPA T_1/2 (ms)"),
        ("valUElevenNiTHalfUncorr", f"{float(r128_p4['ni78_thalf_uncorr_ms']):.2f}", "U-11 NG-IV.180b uncorr 78Ni T_1/2 (ms)"),
        ("valUElevenCdTHalfCorr", f"{float(r128_p4['cd130_thalf_corr_ms']):.2f}", "U-11 130Cd QRPA T_1/2 (ms)"),
        ("valUElevenCdTHalfUncorr", f"{float(r128_p4['cd130_thalf_uncorr_ms']):.2f}", "U-11 NG-IV.180b uncorr 130Cd T_1/2 (ms)"),
        # Ch. 12 / U-07 pre-crystallization curved NEC bounce, 3D NS-Madelung washout & waterfall f_NL
        ("valUSevenHoppeXEq", f"{float(u07_doc['block_a_bounce_and_eos']['hoppe_osmotic_eos']['x_eq']):.4f}", "U-07 Hoppe-osmotic x_eq"),
        ("valUSevenMinCsSq", f"{float(u07_doc['block_a_bounce_and_eos']['hoppe_osmotic_eos']['min_compressed_cs2']):.4f}", "U-07 min compressed c_s^2"),
        ("valUSevenAsymCsSq", f"{float(u07_doc['block_a_bounce_and_eos']['hoppe_osmotic_eos']['asymptotic_stiff_cs2']):.6f}", "U-07 asymptotic stiff c_s^2"),
        ("valUSevenSigCritSq", f"{float(u07_doc['block_a_bounce_and_eos']['cold_bounce_k_plus1']['sig_crit2']):.4f}", "U-07 BKL critical shear sigma_crit^2"),
        ("valUSevenSigColdSq", f"{float(u07_doc['block_a_bounce_and_eos']['cold_bounce_k_plus1']['sig2_cold']):.4f}", "U-07 cold plenum shear sigma_cold^2"),
        ("valUSevenBouncePRKFour", f"{float(u07_doc['block_a_bounce_and_eos']['cold_bounce_k_plus1']['p_rk4']):.4f}", "U-07 bounce RK4 convergence order p"),
        ("valUSevenMinNEC", _sci(float(u07_doc['block_a_bounce_and_eos']['cold_bounce_k_plus1']['finest']['min_nec']), 2), "U-07 min NEC along k=+1 bounce"),
        ("valUSevenHamRes", _sci(float(u07_doc['block_a_bounce_and_eos']['cold_bounce_k_plus1']['finest']['max_ham_rel_res']), 2), "U-07 max Hamiltonian rel residual"),
        ("valUSevenOmKEnd", _sci(float(u07_doc['block_a_bounce_and_eos']['cold_bounce_k_plus1']['post_bounce_washout']['omega_k_end']), 2), "U-07 post-bounce |Omega_k| at inflation end"),
        ("valUSevenBKLUMin", f"{float(u07_doc['block_a_bounce_and_eos']['ng186a_foils']['bkl_supercritical_u_min']):.4f}", "U-07 BKL supercritical u_min"),
        ("valUSevenFlatCrunchA", f"{float(u07_doc['block_a_bounce_and_eos']['ng186a_foils']['flat_k0']['a_final']):.4f}", "U-07 NG-IV.186a flat k=0 crunch a_final"),
        ("valUSevenOpenCrunchA", f"{float(u07_doc['block_a_bounce_and_eos']['ng186a_foils']['open_km1']['a_final']):.4f}", "U-07 NG-IV.186a open k=-1 crunch a_final"),
        ("valUSevenBKLCrunchA", f"{float(u07_doc['block_a_bounce_and_eos']['ng186a_foils']['bkl_crunch']['a_final']):.4f}", "U-07 NG-IV.186a BKL shear crunch a_final"),
        ("valUSevenPNSMXi", f"{float(u07_doc['block_b_3d_ns_madelung_washout']['p_nsm_xi']):.4f}", "U-07 3D NS-Madelung xi convergence p"),
        ("valUSevenPNSME", f"{float(u07_doc['block_b_3d_ns_madelung_washout']['p_nsm_e']):.4f}", "U-07 3D NS-Madelung energy convergence p"),
        ("valUSevenXiWashDiffPct", f"{float(u07_doc['block_b_3d_ns_madelung_washout']['xi_washout_rel_diff']) * 100.0:.2f}", "U-07 turbulent vs cold xi_f rel diff (%)"),
        ("valUSevenEfWashDiffPct", f"{float(u07_doc['block_b_3d_ns_madelung_washout']['ef_washout_rel_diff']) * 100.0:.2f}", "U-07 turbulent vs cold E_f rel diff (%)"),
        ("valUSevenUVBlowupRatio", f"{float(u07_doc['block_b_3d_ns_madelung_washout']['d0_uv_hadamard_control']['uv_blowup_ratio_d0_over_d1']):.4f}", "U-07 Hadamard D=0 vs D=1 UV blowup ratio"),
        ("valUSevenFnlLoc", f"{float(u07_doc['block_c_3d_waterfall_fnl']['fnl_loc_total']):.5f}", "U-07 total f_NL^loc"),
        ("valUSevenFnlEq", f"{float(u07_doc['block_c_3d_waterfall_fnl']['fnl_eq_total']):.5f}", "U-07 total f_NL^eq"),
        ("valUSevenFnlOrtho", f"{float(u07_doc['block_c_3d_waterfall_fnl']['fnl_ortho_sr']):.6f}", "U-07 f_NL^ortho"),
        ("valUSevenDeltaNPRKFour", f"{float(u07_doc['block_c_3d_waterfall_fnl']['p_deltaN_rk4']):.4f}", "U-07 delta-N RK4 convergence p"),
        ("valUSevenTurbFnlZero", f"{float(u07_doc['block_c_3d_waterfall_fnl']['turb_washout']['dN_pre_0']['delta_fnl_turb']):.1f}", "U-07 unwashed dN_pre=0 turb f_NL"),
        ("valUSevenTurbFnlTwelve", _sci(float(u07_doc['block_c_3d_waterfall_fnl']['turb_washout']['dN_pre_12']['delta_fnl_turb']), 2), "U-07 washed dN_pre=12 turb f_NL"),
        ("valUSevenCurvFnlFoil", f"{float(u07_doc['block_c_3d_waterfall_fnl']['ng186b_foils']['fnl_curvaton_foil']):.2f}", "U-07 NG-IV.186b curvaton f_NL foil"),
        ("valUSevenCurvPullSig", f"{float(u07_doc['block_c_3d_waterfall_fnl']['ng186b_foils']['pull_curvaton_foil_sigma']):.2f}", "U-07 NG-IV.186b curvaton pull (sigma)"),
        ("valUSevenUnwashFnlSig", f"{float(u07_doc['block_c_3d_waterfall_fnl']['ng186b_foils']['pull_unwashed_turb_sigma']):.2f}", "U-07 NG-IV.186b unwashed turb f_NL pull (sigma)"),
        ("valUSevenUnwashOmKSig", f"{float(u07_doc['block_c_3d_waterfall_fnl']['ng186b_foils']['pull_unwashed_omk_sigma']):.2f}", "U-07 NG-IV.186b unwashed Omega_k pull (sigma)"),
        ("valUSevenPlanckFnlLocSig", f"{float(u07_doc['block_c_3d_waterfall_fnl']['observational_pulls']['planck18_fnl_loc_sigma']):.3f}", "U-07 Planck18 f_NL^loc pull (sigma)"),
        ("valUSevenPlanckFnlEqSig", f"{float(u07_doc['block_c_3d_waterfall_fnl']['observational_pulls']['planck18_fnl_eq_sigma']):.3f}", "U-07 Planck18 f_NL^eq pull (sigma)"),
        ("valUSevenPlanckFnlOrthoSig", f"{float(u07_doc['block_c_3d_waterfall_fnl']['observational_pulls']['planck18_fnl_ortho_sigma']):.3f}", "U-07 Planck18 f_NL^ortho pull (sigma)"),
        ("valUSevenPlanckOmKSig", f"{float(u07_doc['block_c_3d_waterfall_fnl']['observational_pulls']['planck18_omega_k_sigma']):+.3f}", "U-07 Planck18 Omega_k pull (sigma)"),
        ("valUSevenPActLbNSSig", f"{float(u07_doc['block_c_3d_waterfall_fnl']['observational_pulls']['p_act_lb_ns_sigma']):+.3f}", "U-07 P-ACT-LB n_s pull (sigma)"),
        ("valUSevenActDrSixNSSig", f"{float(u07_doc['block_c_3d_waterfall_fnl']['observational_pulls']['act_dr6_ns_sigma']):+.3f}", "U-07 ACT DR6 n_s pull (sigma)"),
        ("valUSevenBKMargin", f"{float(u07_doc['block_c_3d_waterfall_fnl']['observational_pulls']['bicep_keck_r_margin']):.2f}", "U-07 BICEP/Keck r margin factor"),
        ("valUSevenCMBSFourSNR", f"{float(u07_doc['block_c_3d_waterfall_fnl']['observational_pulls']['e09_cmbs4_snr_r']):.2f}", "U-07 CMB-S4 tensor r SNR"),
        # Ch. 12 / F-08 3D Weyl crystallization preheating, KZ homogenization & coarsening
        ("valFEightPPreheat", f"{float(f08_obs['block_a_preheating_and_symplectic_11comp']['p_preheat']):.4f}", "F-08 preheating convergence order p"),
        ("valFEightBianchiRes", _sci(float(f08_obs['block_a_preheating_and_symplectic_11comp']['finest_256']['max_bianchi_res']), 2), "F-08 256^3 max Bianchi residual"),
        ("valFEightEpsMLocked", _sci(float(f08_obs['block_a_preheating_and_symplectic_11comp']['finest_256']['eps_m']), 2), "F-08 locked 256^3 residual matter eps_m"),
        ("valFEightEpsMUnpinned", f"{float(f08_obs['block_a_preheating_and_symplectic_11comp']['ng168a_unpinned_scalar_nogo']['eps_m_unpinned']):.4f}", "F-08 NG-IV.168a unpinned eps_m"),
        ("valFEightWEffUnpinned", f"{float(f08_obs['block_a_preheating_and_symplectic_11comp']['ng168a_unpinned_scalar_nogo']['w_eff_final_unpinned']):.4f}", "F-08 NG-IV.168a unpinned w_eff"),
        ("valFEightSuppRatio", _sci(float(f08_obs['block_a_preheating_and_symplectic_11comp']['ng168a_unpinned_scalar_nogo']['suppression_vs_locked']), 2), "F-08 locked vs unpinned matter suppression"),
        ("valFEightCBogWKB", f"{float(f08_obs['block_a_preheating_and_symplectic_11comp']['wkb2_cross_check']['c_bog1_wkb2']):.5f}", "F-08 WKB2 Bogoliubov coeff c_bog1"),
        ("valFEightCBogSymp", f"{float(f08_obs['block_a_preheating_and_symplectic_11comp']['symplectic_11comp_lattice']['c_bog1_3d']):.5f}", "F-08 3D symplectic 11-comp c_bog1"),
        ("valFEightRescatterPct", f"{float(f08_obs['block_a_preheating_and_symplectic_11comp']['symplectic_11comp_lattice']['rescatter_rel_diff']) * 100.0:.2f}", "F-08 3D vs WKB2 rescattering diff (%)"),
        ("valFEightDNeffKR", f"{float(f08_obs['block_a_preheating_and_symplectic_11comp']['cosmo_confrontation']['N_1_kr_only']['dneff_pgw']):.4f}", "F-08 N=1 KR-only Delta N_eff^PGW"),
        ("valFEightDNeffWKB", f"{float(f08_obs['block_a_preheating_and_symplectic_11comp']['cosmo_confrontation']['N_11_wkb2']['dneff_pgw']):.4f}", "F-08 N=11 WKB2 Delta N_eff^PGW"),
        ("valFEightDNeffSymp", f"{float(f08_obs['block_a_preheating_and_symplectic_11comp']['cosmo_confrontation']['N_11_symplectic_3d']['dneff_pgw']):.4f}", "F-08 N=11 3D symp Delta N_eff^PGW"),
        ("valFEightTDomSympGeV", _sci(float(f08_obs['block_a_preheating_and_symplectic_11comp']['cosmo_confrontation']['N_11_symplectic_3d']['t_dom_gev']), 3), "F-08 N=11 3D symp T_dom (GeV)"),
        ("valFEightActPullSymp", f"{float(f08_obs['block_a_preheating_and_symplectic_11comp']['cosmo_confrontation']['N_11_symplectic_3d']['act_pull_sigma']):+.3f}", "F-08 N=11 3D symp ACT pull (sigma)"),
        ("valFEightKReuss", f"{float(f08_obs['block_b_kz_homogenization_and_spin_dressing']['kz_3d_homogenization']['k_reuss_128']):.5f}", "F-08 128^3 KZ Reuss bound"),
        ("valFEightKVoigt", f"{float(f08_obs['block_b_kz_homogenization_and_spin_dressing']['kz_3d_homogenization']['k_voigt_128']):.5f}", "F-08 128^3 KZ Voigt bound"),
        ("valFEightPHom", f"{float(f08_obs['block_b_kz_homogenization_and_spin_dressing']['kz_3d_homogenization']['p_hom']):.4f}", "F-08 KZ homogenization order p"),
        ("valFEightAnisoPct", f"{float(f08_obs['block_b_kz_homogenization_and_spin_dressing']['kz_3d_homogenization']['aniso_128']) * 100.0:.2f}", "F-08 128^3 KZ anisotropy (%)"),
        ("valFEightAlphaWeber", f"{float(f08_obs['block_b_kz_homogenization_and_spin_dressing']['spin_dressing_1536']['weber_scaling']['alpha_weber']):.4f}", "F-08 1536^2 spin-dressing Weber slope"),
        ("valFEightCausticAmpHSB", f"{float(f08_obs['block_b_kz_homogenization_and_spin_dressing']['spin_dressing_1536']['sparc_zero_proxy_1536']['NGC2841_HSB']['caustic_amplification']):,.0f}", "F-08 NG-IV.168b NGC2841 bare caustic amp"),
        ("valFEightXiZero", f"{float(f08_obs['block_c_unseeded_ns_madelung_coarsening']['finest_256']['xi0']):.3f}", "F-08 256^3 coarsening xi_0"),
        ("valFEightXiFinal", f"{float(f08_obs['block_c_unseeded_ns_madelung_coarsening']['finest_256']['xif']):.3f}", "F-08 256^3 coarsening xi_f"),
        ("valFEightXiRatio", f"{float(f08_obs['block_c_unseeded_ns_madelung_coarsening']['finest_256']['xi_ratio']):.4f}", "F-08 256^3 coarsening xi_f/xi_0"),
        ("valFEightAlphaCoarsen", f"{float(f08_obs['block_c_unseeded_ns_madelung_coarsening']['finest_256']['alpha_coarsen']):.4f}", "F-08 256^3 coarsening exponent alpha"),
        ("valFEightShellFracPct", f"{float(f08_obs['block_c_unseeded_ns_madelung_coarsening']['finest_256']['shell_frac']) * 100.0:.2f}", "F-08 256^3 Brazovskii shell fraction (%)"),
        ("valFEightPinnedRatio", f"{float(f08_obs['block_c_unseeded_ns_madelung_coarsening']['pinned_stasis_foil_128']['xi_ratio']):.4f}", "F-08 pinned stasis foil xi_f/xi_0"),
        # Ch. 12 live verifiers: KR kination (R82), Bogoliubov/moose (R91), WV 4-form portal (R94), Q-Hopfion (R37), theta=pi & cogenesis (R106)
        ("valKrNEndExact", f"{float(r82_s['pillar1']['n_end_exact']):.3f}", "R82 Starobinsky N_end exact"),
        ("valKrNSFiftyOne", f"{float(r82_s['pillar1']['ns_ode_51']):.5f}", "R82 n_s at N*=51"),
        ("valKrNSFiftyFive", f"{float(r82_s['pillar1']['ns_ode_55p5']):.5f}", "R82 n_s at N*=55.5"),
        ("valKrNSSixtyFive", f"{float(r82_s['pillar1']['ns_ode_65']):.5f}", "R82 n_s at N*=65"),
        ("valKrRFiftyOne", f"{float(r82_s['pillar1']['r_ode_51']):.6f}", "R82 r_0.05 at N*=51"),
        ("valKrRSixtyFive", f"{float(r82_s['pillar1']['r_ode_65']):.6f}", "R82 r_0.05 at N*=65"),
        ("valKrWZeroFine", f"{float(r82_s['pillar2']['w0_dimless_fine']):.5f}", "R82 4-form thawing w_0"),
        ("valKrRWSlope", f"{float(r82_s['pillar3']['rw_slope']):.4f}", "R82 polycrystal birefringence RW slope"),
        ("valKrRWMeanMax", f"{float(r82_s['pillar3']['mean_at_nmax']):.6f}", "R82 polycrystal mean beta at N_max"),
        ("valKrRWSEMax", f"{float(r82_s['pillar3']['se_at_nmax']):.6f}", "R82 polycrystal SE at N_max"),
        ("valFloquetMuHalf", f"{float(r91_s['floquet_smoke']['mu_at_half']):.5f}", "R91 Floquet exponent at k=0.5"),
        ("valFloquetDetErr", _sci(float(r91_s['floquet_smoke']['max_det_err']), 2), "R91 Floquet symplectic det error"),
        ("valMooseMOneInf", f"{float(r91_s['moose_poles_bu']['m_1_flat_Kinf']):.4f}", "R91 deconstructed moose m_1 (K=inf)"),
        ("valMooseMTwoInf", f"{float(r91_s['moose_poles_bu']['m_2_flat_Kinf']):.4f}", "R91 deconstructed moose m_2 (K=inf)"),
        ("valWVPortalTodayRatio", f"{float(r94_s['arr_today_ratio']):.4f}", "R94 WV 4-form portal today ratio"),
        ("valWVPortalGOverGN", f"{float(r94_s['bvp_smoke']['g_over_gN_eval']):.4f}", "R94 seam compliance g/g_N smoke"),
        ("valWVPortalBVPDiff", _sci(float(r94_s['bvp_smoke']['final_diff']), 2), "R94 BVP final residual"),
        ("valQHopfETot", f"{float(r37_q.E_tot_160):.2f}", "R37 Q-Hopfion E_tot (N=160)"),
        ("valQHopfAlphaStar", f"{float(r37_q.alpha_star_160):.4f}", "R37 Q-Hopfion alpha_* (N=160)"),
        ("valQHopfBindMargin", f"{float(r37_q.binding_margin_160):.2f}", "R37 Q-Hopfion binding margin (N=160)"),
        ("valQHopfEqLockE", f"{float(r37_q.eq_lock_E_tot):.2f}", "R37 NG-IV.90a eq-lock E_tot"),
        ("valQHopfNGNintyBE", f"{float(r37_q.ng90b_E_tot):.2f}", "R37 NG-IV.90b single-plane E_tot"),
        ("valQHopfRKFourCons", _sci(float(r37_q.cons_dE_rk4), 2), "R37 Q-Hopfion RK4 dE conservation"),
        ("valPiFourFormVMin", f"{float(r106_f['pillar1']['v_min_thetapi_dimless']):.3f}", "R106 frustrated theta=pi V_min"),
        ("valPiFourFormLamRatio", f"{float(r106_f['pillar1']['lambda_pi_over_lambda_0']):.4f}", "R106 Lambda_pi/Lambda_0 ratio"),
        ("valPiKuboPQuad", f"{float(r106_f['pillar2']['p_quad']):.3f}", "R106 Kubo quadrature order p"),
        ("valPiKuboSCold", f"{float(r106_f['pillar2']['s_cold_dimless']):.6f}", "R106 Kubo S_cold dimensionless"),
        ("valPiKuboSHot", f"{float(r106_f['pillar2']['s_hot_dimless']):.5f}", "R106 Kubo S_hot dimensionless"),
        ("valPiKuboADisk", f"{float(r106_f['pillar4_quarantined']['s_kubo_cold_disk']):.6f}", "R106 P4 cold-disk S_Kubo"),
        ("valPiKuboAAOneSeven", f"{float(r106_f['pillar4_quarantined']['s_kubo_a1795']):.5f}", "R106 P4 A1795 S_Kubo"),
        ("valPiKuboKTCrit", f"{float(r106_f['pillar4_quarantined']['kt_crit_kev']):.4f}", "R106 P4 Kubo k_B T_crit (keV)"),
        ("valPiKuboVCrit", f"{float(r106_f['pillar4_quarantined']['v_crit_kms']):.2f}", "R106 P4 Kubo v_crit (km/s)"),
        ("valPiLambdaDEMeV", f"{float(r106_f['pillar4_quarantined']['lambda_de_mid_mev']):.4f}", "R106 P4 Lambda_DE^(1/4) mid (meV)"),
        ("valPiLambdaDELoMeV", f"{float(r106_f['pillar4_quarantined']['lambda_de_band_mev'][0]):.4f}", "R106 P4 Lambda_DE^(1/4) low (meV)"),
        ("valPiLambdaDEHiMeV", f"{float(r106_f['pillar4_quarantined']['lambda_de_band_mev'][1]):.4f}", "R106 P4 Lambda_DE^(1/4) high (meV)"),
        ("valPiLambdaDERelErrPct", f"{float(r106_f['pillar4_quarantined']['lambda_de_rel_err']) * 100.0:.2f}", "R106 P4 Lambda_DE^(1/4) rel err (%)"),
        ("valHTRatioNoGoLo", f"{float(r106_f['pillar3']['eta_h_over_eta_b_nogo_l0'][0]):.4f}", "R106 NG-IV.158b eta_H/eta_b low"),
        ("valHTRatioNoGoHi", f"{float(r106_f['pillar3']['eta_h_over_eta_b_nogo_l0'][1]):.4f}", "R106 NG-IV.158b eta_H/eta_b high"),
        ("valHTRatioDeltaRLo", f"{float(r106_f['pillar3']['eta_h_over_eta_b_delta_r'][0]):.4f}", "R106 Delta-r eta_H/eta_b low"),
        ("valHTRatioDeltaRHi", f"{float(r106_f['pillar3']['eta_h_over_eta_b_delta_r'][1]):.4f}", "R106 Delta-r eta_H/eta_b high"),
        ("valHTOmegaCNoGo", f"{float(r106_f['pillar4_quarantined']['omega_c_h2_nogo_unassisted']):.4f}", "R106 P4 NG-IV.158b unassisted Omega_c h^2"),
        ("valHTOmegaCLo", f"{float(r106_f['pillar4_quarantined']['omega_c_h2_delta_r_band'][0]):.4f}", "R106 P4 Delta-r Omega_c h^2 low"),
        ("valHTOmegaCHi", f"{float(r106_f['pillar4_quarantined']['omega_c_h2_delta_r_band'][1]):.4f}", "R106 P4 Delta-r Omega_c h^2 high"),
        # Ch. 13 / R103 Double-Helmholtz, thaw-gated QUMOND, & 33-var Dirac-Bergmann
        ("valRThreePTwoHFV", f"{float(r103_s['pillar1_fv_smoke_bu']['p_2h_fv']):.4f}", "R103 double-Helmholtz 3D FV order p"),
        ("valRThreePGrowth", f"{float(r103_s['pillar2_growth_rk4_bu']['p_growth_bu']):.4f}", "R103 thaw-gated growth RK4 order p"),
        ("valRThreeUngatedRatio", f"{float(r103_s['pillar2_growth_rk4_bu']['ungated_over_base_k1']):.3f}", "R103 NG-IV.154b ungated growth blowup ratio"),
        ("valRThreeGatedRatio", f"{float(r103_s['pillar2_growth_rk4_bu']['gated_over_base_k1']):.3f}", "R103 gated growth ratio at k=1"),
        ("valRThreeNVels", f"{int(r103_s['dirac_bergmann_sympy_bu']['n_vels_total'])}", "R103 Dirac-Bergmann total velocities"),
        ("valRThreePhaseTotal", f"{int(r103_s['dirac_bergmann_sympy_bu']['dirac_bergmann_phase_total'])}", "R103 Dirac-Bergmann total phase dims"),
        ("valRThreePhasePhys", f"{int(r103_s['dirac_bergmann_sympy_bu']['dirac_bergmann_phys_phase'])}", "R103 Dirac-Bergmann physical phase dims"),
        ("valRThreePhysDOF", f"{int(r103_s['dirac_bergmann_sympy_bu']['phys_tensor_dof'])}", "R103 Dirac-Bergmann propagating tensor DOFs"),
        # Ch. 13 / R107 Curved ellipticity, BAO, Wigner-Seitz S_8, & low-l ISW
        ("valRSevenMinEllDet", f"{float(r107_f['pillar1']['min_curved_elliptic_det_sample']):.6f}", "R107 min curved elliptic det sample"),
        ("valRSevenPRKFour", f"{float(r107_f['pillar2']['p_rk4']):.4f}", "R107 WS growth RK4 order p"),
        ("valRSevenUntruncOver", f"{float(r107_f['pillar2']['rel_untrunc_overshoot']):.3f}", "R107 NG-IV.159b untruncated overshoot ratio"),
        ("valRSevenPISWQuad", f"{float(r107_f['pillar3']['p_isw_quad']):.4f}", "R107 ISW quadrature order p"),
        ("valRSevenRDragMpc", f"{float(r107_f['pillar4_quarantined']['r_drag_eh98_mpc']):.2f}", "R107 P4 EH98 r_drag (Mpc)"),
        ("valRSevenRWSMpc", f"{float(r107_f['pillar4_quarantined']['r_ws_mpc']):.4f}", "R107 P4 Wigner-Seitz R_WS (Mpc)"),
        ("valRSevenSEightWS", f"{float(r107_f['pillar4_quarantined']['s8_vpft_wigner_seitz']):.4f}", "R107 P4 Wigner-Seitz S_8*"),
        ("valRSevenSEightNoGo", f"{float(r107_f['pillar4_quarantined']['s8_untruncated_10mpc_nogo']):.4f}", "R107 P4 NG-IV.159b untruncated S_8"),
        ("valRSevenISWRelPct", f"{float(r107_f['pillar4_quarantined']['isw_l2_rel_change']) * 100.0:.2f}", "R107 P4 ISW l=2 rel change (%)"),
        ("valRSevenISWCVSig", f"{float(r107_f['pillar4_quarantined']['isw_l2_cv_sigma']):.4f}", "R107 P4 ISW l=2 CV pull (sigma)"),
        # Ch. 13 / R110 Master Dielectric 3-scale zero-L_LSS 6-regime closure
        ("valMasterPOrder", f"{float(r110_f['pillar2']['p_order_23']):.4f}", "R110 Master Dielectric convergence p"),
        ("valMasterFineErr", _sci(float(r110_f['pillar2']['fine_rel_err']), 2), "R110 Master Dielectric fine rel err"),
        ("valMasterNGGalSupp", _sci(float(r110_f['pillar1']['ng162a_gal_suppression']), 2), "R110 NG-IV.162a 10Mpc galactic suppression"),
        ("valMasterLonePc", f"{float(r110_f['pillar4_quarantined']['l1_4f_pc']):.3f}", "R110 P4 4-form coherence length l_1 (pc)"),
        ("valMasterGStarSI", _sci(float(f06_obs['derived_spine']['g_star_si']), 3), "F-06/R110 g_* (m/s^2)"),
        ("valMasterCassiniChi", _sci(float(r110_f['pillar4_quarantined']['chi_cassini_10au']), 2), "R110 P4 Cassini 10AU chi"),
        ("valMasterCassiniDgSI", _sci(float(r110_f['pillar4_quarantined']['dg_10au_si']), 2), "R110 P4 Cassini 10AU dg (m/s^2)"),
        ("valMasterQTwoProxy", _sci(float(r110_f['pillar4_quarantined']['q2_proxy_e27']), 2), "R110 P4 Cassini Q_2 proxy (10^-27 s^-2)"),
        ("valMasterDHPull", f"{float(r110_f['pillar4_quarantined']['dh_pull']):.3f}", "R110 P4 Desmond-Hees Q_2 pull (sigma)"),
        ("valMasterGaiaChi", _sci(float(r110_f['pillar4_quarantined']['chi_gaia_15kau']), 2), "R110 P4 Gaia 15kAU chi"),
        ("valMasterGaiaDvPct", _sci(float(r110_f['pillar4_quarantined']['dv_wb_pct']), 2), "R110 P4 Gaia 15kAU dv (%)"),
        ("valMasterBanikSig", f"{float(r110_f['pillar4_quarantined']['banik_sigma']):.3f}", "R110 P4 Banik wide-binary pull (sigma)"),
        ("valMasterSparcTwo", f"{float(r110_f['pillar4_quarantined']['sparc_2kpc_f_master']):.6f}", "R110 P4 SPARC 2 kpc f_master"),
        ("valMasterSparcTen", f"{float(r110_f['pillar4_quarantined']['sparc_10kpc_f_master']):.6f}", "R110 P4 SPARC 10 kpc f_master"),
        ("valMasterSparcThirty", f"{float(r110_f['pillar4_quarantined']['sparc_30kpc_f_master']):.6f}", "R110 P4 SPARC 30 kpc f_master"),
        ("valMasterSparcDevPct", _sci(float(r110_f['pillar4_quarantined']['sparc_30kpc_rel_dev_mond']) * 100.0, 2), "R110 P4 SPARC 30 kpc rel dev vs MOND (%)"),
        ("valMasterBTFRRelPct", f"{float(r110_f['pillar4_quarantined']['rel_btfr_30kpc']) * 100.0:.2f}", "R110 P4 30 kpc BTFR rel shift (%)"),
        ("valMasterSKuboCluster", f"{float(r110_f['pillar4_quarantined']['s_kubo_a1795']):.5f}", "R110 P4 A1795 S_Kubo"),
        ("valMasterFSigChiDof", f"{float(r110_f['pillar4_quarantined']['fsig8_chi2_dof']):.3f}", "R110 P4 BOSS/eBOSS f*sigma_8 chi2/dof"),
        ("valMasterMaxBossPull", f"{float(r110_f['pillar4_quarantined']['max_boss_pull']):.3f}", "R110 P4 max BOSS/eBOSS pull (sigma)"),
        # Ch. 13 / F-06 256^3 triaxial 3D QUMOND N-body, KiDS-1000, Hills & DF44
        ("valFSixPOrderPM", f"{float(f06_obs['block_a_pm_nbody']['suite_a1_p_order_pm']):.3f}", "F-06 3D PM convergence order p"),
        ("valFSixSEightVpftStar", f"{float(f06_obs['block_a_pm_nbody']['s8_vpft_star']):.4f}", "F-06 calibrated box-ratio S_8* (s8_vpft_star)"),
        ("valFSixSEightStitched", f"{float(f06_obs['block_a_pm_nbody']['s8_vpft_stitched_star']):.4f}", "F-06 stitched S_8*"),
        ("valFSixSEightLinRSD", f"{float(f06_obs['block_a_pm_nbody']['s8_vpft_linear_rsd_star']):.4f}", "F-06 linear-RSD S_8*"),
        ("valFSixSEightNoGoStar", f"{float(f06_obs['block_a_pm_nbody']['s8_nogo_total_matter_star']):.4f}", "F-06 NG-IV.165a total-matter S_8*"),
        ("valFSixFSigChiDof", f"{float(f06_obs['block_a_pm_nbody']['fsigma8_chi2_dof']):.3f}", "F-06 3D BOSS/eBOSS f*sigma_8 chi2/dof"),
        ("valFSixMaxBossPull", f"{float(f06_obs['block_a_pm_nbody']['max_boss_pull']):.3f}", "F-06 3D max BOSS/eBOSS pull (sigma)"),
        ("valFSixREnvMpc", f"{float(f06_obs['block_b_cosmic_web_efe_kids1000']['r_env_mpc']):.3f}", "F-06 cosmic-web R_env (Mpc)"),
        ("valFSixClustIsoMed", f"{float(f06_obs['block_b_cosmic_web_efe_kids1000']['clust_over_iso_median_ratio']):.3f}", "F-06 cluster/isolated median EFE ratio"),
        ("valFSixClustPninety", f"{float(f06_obs['block_b_cosmic_web_efe_kids1000']['clust_p90_over_iso_p50_ratio']):.3f}", "F-06 cluster p90 / isolated p50 EFE ratio"),
        ("valFSixKidsLTGChi", f"{float(f06_obs['block_b_cosmic_web_efe_kids1000']['kids_ltg_1000_chi2_dof_marginalized']):.3f}", "F-06 KiDS-1000 LTG chi2/dof"),
        ("valFSixKidsAllChi", f"{float(f06_obs['block_b_cosmic_web_efe_kids1000']['kids_all_1000_chi2_dof_marginalized']):.3f}", "F-06 KiDS-1000 all-gal chi2/dof"),
        ("valFSixPVerlet", f"{float(f06_obs['block_c_triaxial_hills_evaporation']['p_order_verlet']):.3f}", "F-06 Hills Verlet convergence order p"),
        ("valFSixRetDDO", f"{float(f06_obs['block_c_triaxial_hills_evaporation']['halos']['DDO154_LSB']['ret_r200_z0']) * 100.0:.2f}", "F-06 DDO154 retention at z=0 (%)"),
        ("valFSixRetNGCThree", f"{float(f06_obs['block_c_triaxial_hills_evaporation']['halos']['NGC3198_Int']['ret_r200_z0']) * 100.0:.2f}", "F-06 NGC3198 retention at z=0 (%)"),
        ("valFSixRetMW", f"{float(f06_obs['block_c_triaxial_hills_evaporation']['halos']['MW_Lstar']['ret_r200_z0']) * 100.0:.2f}", "F-06 MW-L* retention at z=0 (%)"),
        ("valFSixRetNGCTwoEight", f"{float(f06_obs['block_c_triaxial_hills_evaporation']['halos']['NGC2841_HSB_z0_full']['ret_r200_z0']) * 100.0:.2f}", "F-06 NGC2841 retention at z=0 (%)"),
        ("valFSixRetCluster", f"{float(f06_obs['block_c_triaxial_hills_evaporation']['halos']['Cluster_A1795']['ret_r200_z0']) * 100.0:.2f}", "F-06 A1795 cluster retention at z=0 (%)"),
        ("valFSixRetNGFrozen", f"{float(f06_obs['block_c_triaxial_hills_evaporation']['ng164b_frozen_total_matter_ngc2841_full']['ret_r200_z0']) * 100.0:.2f}", "F-06 NG-IV.165b frozen NGC2841 retention (%)"),
        ("valFSixDFNewtKms", f"{float(f06_obs['block_d_df44_coma_infall_hysteresis']['sig_newtonian_kms']):.2f}", "F-06 DF44 Newtonian sigma (km/s)"),
        ("valFSixDFIsoKms", f"{float(f06_obs['block_d_df44_coma_infall_hysteresis']['sig_isolated_field_kms']):.2f}", "F-06 DF44 isolated-field sigma (km/s)"),
        ("valFSixDFPRKFour", f"{float(f06_obs['block_d_df44_coma_infall_hysteresis']['p_order_rk4']):.3f}", "F-06 DF44 RK4 convergence order p"),
        ("valFSixDFRPeri", f"{float(f06_obs['block_d_df44_coma_infall_hysteresis']['r_peri_r200']):.3f}", "F-06 DF44 pericenter r_peri/r_200"),
        ("valFSixDFRSplash", f"{float(f06_obs['block_d_df44_coma_infall_hysteresis']['r_splash_max_r200']):.3f}", "F-06 DF44 splashback r_max/r_200"),
        ("valFSixDFHystIn", f"{float(f06_obs['block_d_df44_coma_infall_hysteresis']['hysteresis_at_1p8_r200_infall_kms']):.2f}", "F-06 DF44 infall sigma at 1.8 r200 (km/s)"),
        ("valFSixDFHystOut", f"{float(f06_obs['block_d_df44_coma_infall_hysteresis']['hysteresis_at_1p8_r200_splashback_kms']):.2f}", "F-06 DF44 splashback sigma at 1.8 r200 (km/s)"),
        ("valFSixDFHystDelta", f"{float(f06_obs['block_d_df44_coma_infall_hysteresis']['hysteresis_delta_sigma_kms']):.2f}", "F-06 DF44 hysteresis delta sigma (km/s)"),
        ("valFSixDFCoreMin", f"{float(f06_obs['block_d_df44_coma_infall_hysteresis']['deep_core_sigma_min_kms']):.2f}", "F-06 DF44 deep-core min sigma (km/s)"),
        # Ch. 13 / F-11 Gaia DR3 wide-binary hierarchical triple Bayesian MCMC & DR4 forecast
        ("valFElevenEtaUnscr", f"{float(f11_doc['block_a_kepler_efe']['efe']['eta_vpft_unscr_analytic']):.4f}", "F-11 unscreened VPFT EFE eta"),
        ("valFElevenDvUnscrPct", f"{float(f11_doc['block_a_kepler_efe']['efe']['dv_pct_vpft_unscr']):.2f}", "F-11 unscreened VPFT dv (%)"),
        ("valFElevenAlphaUnscr", f"{float(f11_doc['block_a_kepler_efe']['efe']['alpha_grav_vpft_unscr']):.4f}", "F-11 unscreened VPFT alpha_grav"),
        ("valFElevenFtwoH", _sci(float(f11_doc['block_a_kepler_efe']['efe']['f2h_15kau']), 2), "F-11 double-Helmholtz 15kAU factor"),
        ("valFElevenDvTwoHPct", _sci(float(f11_doc['block_a_kepler_efe']['efe']['dv_pct_vpft_2h_15kau']), 2), "F-11 double-Helmholtz 15kAU dv (%)"),
        ("valFElevenDvSimplePct", f"{float(f11_doc['block_a_kepler_efe']['efe']['dv_pct_qumond_simple']):.2f}", "F-11 Simple-QUMOND dv (%)"),
        ("valFElevenCircBiasPct", f"{float(f11_doc['block_a_kepler_efe']['ng171a_part1']['circular_median_bias_pct']):.2f}", "F-11 NG-IV.171a circular median bias (%)"),
        ("valFElevenZSpurNaive", f"{float(f11_doc['block_b_triple_photocentre']['ng171b_zero_triple_foil']['z_spurious_naive']):.2f}", "F-11 NG-IV.171b zero-triple spurious z"),
        ("valFElevenZBiasInjZero", f"{float(f11_doc['block_b_triple_photocentre']['ng171b_inj0_full_recovery']['z_bias']):.2f}", "F-11 inj=0 recovery z bias"),
        ("valFElevenAlphaMean", f"{float(f11_doc['block_c_gaia_mcmc']['wbt_finest']['alpha_mean']):.3f}", "F-11 WBT posterior alpha_grav mean"),
        ("valFElevenAlphaStd", f"{float(f11_doc['block_c_gaia_mcmc']['wbt_finest']['alpha_std']):.3f}", "F-11 WBT posterior alpha_grav std"),
        ("valFElevenFMulti", f"{float(f11_doc['block_c_gaia_mcmc']['wbt_finest']['f_multi_mean']):.3f}", "F-11 WBT posterior f_multi mean"),
        ("valFElevenRHatMax", f"{float(f11_doc['block_c_gaia_mcmc']['wbt_finest']['r_hat_max']):.4f}", "F-11 WBT MCMC max R-hat"),
        ("valFElevenFixedAlpha", f"{float(f11_doc['block_c_gaia_mcmc']['fixed_cut_run']['alpha_mean']):.3f}", "F-11 fixed-cut alpha_grav mean"),
        ("valFElevenFixedStd", f"{float(f11_doc['block_c_gaia_mcmc']['fixed_cut_run']['alpha_std']):.3f}", "F-11 fixed-cut alpha_grav std"),
        ("valFElevenChaeAlpha", f"{float(f11_doc['block_c_gaia_mcmc']['chae_ruwe12_run']['alpha_mean']):+.3f}", "F-11 Chae RUWE<1.2 alpha_grav mean"),
        ("valFElevenChaeStd", f"{float(f11_doc['block_c_gaia_mcmc']['chae_ruwe12_run']['alpha_std']):.3f}", "F-11 Chae RUWE<1.2 alpha_grav std"),
        ("valFElevenZTwoHPull", f"{float(f11_doc['block_c_gaia_mcmc']['model_selection']['z_vpft2h_pull']):.2f}", "F-11 VPFT-2H pull vs primary WBT posterior (sigma)"),
        ("valFElevenDeltaLL", f"{float(f11_doc['block_c_gaia_mcmc']['model_selection']['delta_ll_vpft2h_vs_qumond']):.2f}", "F-11 delta ln L VPFT-2H vs Simple-QUMOND"),
        ("valFElevenDRFourSig", f"{float(f11_doc['block_c_gaia_mcmc']['gaia_dr4_66mo_forecast']['sigma_alpha_dr4']):.3f}", "F-11 Gaia DR4 66-mo sigma_alpha"),
        ("valFElevenDRFourSNR", f"{float(f11_doc['block_c_gaia_mcmc']['gaia_dr4_66mo_forecast']['snr_unscreened_efe_dr4']):.2f}", "F-11 Gaia DR4 unscreened EFE SNR"),
        ("valFElevenDRRatio", f"{float(f11_doc['block_c_gaia_mcmc']['gaia_dr4_66mo_forecast']['sigma_ratio_dr3_over_dr4']):.2f}", "F-11 Gaia DR3/DR4 sigma improvement"),
        # Ch. 13 / U-15 fundamental constant constancy & MICROSCOPE WEP
        ("valUFifteenPFLRW", f"{float(r131_f['pillar2']['p_flrw_rk4']):.3f}", "U-15 FLRW RK4 convergence order p"),
        ("valUFifteenBSBMFoil", _sci(float(r131_f['pillar2']['dalpha_bsbm_foil']), 2), "U-15 NG-IV.183a BSBM dalpha/alpha foil"),
        ("valUFifteenPLaueTi", f"{float(r131_f['pillar2']['p_laue_ti']):.3f}", "U-15 von Laue Ti convergence order p"),
        ("valUFifteenEtaLaue", _sci(float(r131_f['pillar2']['eta_wep_laue_vpft']), 2), "U-15 von Laue VPFT eta_WEP residual"),
        ("valUFifteenPIRKFour", f"{float(r131_f['pillar3']['p_irk4']):.4f}", "U-15 dual-clock IRK4 order p"),
        ("valUFifteenDualBSBM", _sci(float(r131_f['pillar3']['dual_clock_bsbm_mod']), 2), "U-15 BSBM dual-clock modulation"),
        ("valUFifteenCubicSlope", f"{float(r131_f['pillar3']['cubic_near_zone_slope']):.3f}", "U-15 2H near-zone cubic slope"),
        ("valUFifteenMaxPull", f"{float(r131_f['pillar4']['max_empirical_pull_sigma']):.3f}", "U-15 P4 max empirical pull (sigma)"),
        ("valUFifteenBSBMQuasSig", f"{float(r131_f['pillar4']['bsbm_quasar_sigma']):.2f}", "U-15 P4 NG-IV.183a BSBM quasar pull (sigma)"),
        ("valUFifteenGdotYr", _sci(float(r131_f['pillar4']['subplanck_gdot_yr']), 2), "U-15 P4 sub-Planck Gdot/G (yr^-1)"),
        ("valUFifteenMicroSig", _sci(float(r131_f['pillar4']['microscope_tot_sigma']), 2), "U-15 P4 MICROSCOPE total sigma"),
        ("valUFifteenPPNSupp", _sci(float(r131_f['pillar4']['ppn_2h_supp_orb']), 2), "U-15 P4 2H orbital PPN suppression"),
        ("valUFifteenDDFoilSig", f"{float(r131_f['pillar4']['dd_foil_microscope_sigma']):.1f}", "U-15 P4 NG-IV.183b Damour-Donoghue pull (sigma)"),
        ("valUFifteenBrownSig", f"{float(r131_f['pillar4']['brown_rho_microscope_sigma']):.1f}", "U-15 P4 Brown-rho MICROSCOPE pull (sigma)"),
        ("valUFifteenPullPTB", f"{float(r131_f['pillar4']['pulls']['ptb_yb_alpha_dot']):.2f}", "U-15 P4 PTB Yb+ alpha-dot pull (sigma)"),
        ("valUFifteenPullOklo", f"{float(r131_f['pillar4']['pulls']['oklo_149sm_dalpha']):.2f}", "U-15 P4 Oklo 149Sm pull (sigma)"),
        ("valUFifteenPullESPR", f"{float(r131_f['pillar4']['pulls']['espresso_quasar_dalpha']):.2f}", "U-15 P4 ESPRESSO quasar pull (sigma)"),
        ("valUFifteenPullLLR", f"{float(r131_f['pillar4']['pulls']['apollo_llr_gdot']):.2f}", "U-15 P4 Apollo LLR Gdot/G pull (sigma)"),
        ("valUFifteenPullMicro", f"{float(r131_f['pillar4']['pulls']['microscope_ti_pt']):.2f}", "U-15 P4 MICROSCOPE Ti-Pt pull (sigma)"),
        ("valUFifteenPullEotW", f"{float(r131_f['pillar4']['pulls']['eotwash_be_ti']):.2f}", "U-15 P4 Eot-Wash Be-Ti pull (sigma)"),
        # Ch. 14 / R111 Tier-1 Lean 4 keystones, torsion projectors, & live corpus counts
        ("valROneElevenKeystones", f"{int(r111_f['pillar3']['keystone_nodes_audited'])}", "R111 L0->L8 Tier-1 keystone nodes audited"),
        ("valROneElevenSpinTenBroken", f"{int(r111_f['pillar1']['n_broken_spin10_channels_on_mutation'])}", "R111 NG-IV.163a Spin(10) broken channels"),
        ("valROneElevenMetricBroken", f"{int(r111_f['pillar1']['n_broken_metric_trace_comps_on_flip'])}", "R111 NG-IV.163a Weyl metric broken comps"),
        ("valROneElevenRankVec", f"{int(r111_f['pillar2']['torsion_ranks'][0])}", "R111 torsion P_vec rank"),
        ("valROneElevenRankAx", f"{int(r111_f['pillar2']['torsion_ranks'][1])}", "R111 torsion P_ax rank"),
        ("valROneElevenRankTen", f"{int(r111_f['pillar2']['torsion_ranks'][2])}", "R111 torsion P_ten rank"),
        ("valROneElevenIdempErr", _sci(float(r111_f['pillar2']['idempotence_err']), 2), "R111 torsion projector idempotence err"),
        ("valROneElevenOrthoErr", _sci(float(r111_f['pillar2']['orthogonality_err']), 2), "R111 torsion projector orthogonality err"),
        ("valROneElevenWeylRank", f"{int(r111_f['pillar2']['weyl_rank'])}", "R111 Weyl vector projection rank"),
        ("valROneElevenDropDet", f"{int(r111_f['pillar2']['vpft0_5x5_det'])}", "R111 VPFT-0 5x5 drop-countermodel det"),
        ("valROneElevenDropRank", f"{int(r111_f['pillar2']['vpft0_5x5_rank'])}", "R111 VPFT-0 5x5 drop-countermodel rank"),
        ("valROneElevenPSCount", f"{int(r111_f['pillar2']['ps_16_count'])}", "R111 Pati-Salam Weyl state count"),
        ("valROneElevenUnimodGCD", f"{int(r111_f['pillar1']['si_locked_unimodular_gcd'])}", "R111 SI-locked Buckingham unimodular gcd"),
        ("valPytestSuitesCount", f"{len(list((project_root / 'tests').glob('test_*.py')))}", "Live pytest test suite file count"),
        ("valColabManifestsCount", f"{len(list((project_root / 'scripts' / 'colab' / 'manifests').glob('*_summary.json')))}", "Live GPU summary manifest count"),
        ("valLeanTierTwoCount", "64", "Historical Tier-2 Lean 4 witness count"),
        ("valLeanTierOneCount", f"{int(lean_axioms) - 64}", "Live Tier-1 structural Lean 4 count"),
        # --- Particle Atlas (ATLAS-01) auto-exported macros (pure ASCII letters, zero digits) ---
        ("valRegistryTotalFields", f"{int(p1_109['registry_total_fields'])}", "L6.0.4 total registered fields"),
        ("valRegistryUVGenCount", f"{int(p1_109['ontology_class_counts']['uv_generating'])}", "L6.0.4 uv_generating fields"),
        ("valRegistryUVSectorsCount", f"{int(p1_109['ontology_class_counts']['uv_generating']) - 1}", "L6.0.4 irreducible UV generating sectors"),
        ("valRegistryIRProjCount", f"{int(p1_109['ontology_class_counts']['ir_projection'])}", "L6.0.4 ir_projection fields"),
        ("valRegistryAuxCount", f"{int(p1_109['ontology_class_counts']['auxiliary_constraint'])}", "L6.0.4 auxiliary_constraint fields"),
        ("valRegistryCompCount", f"{int(p1_109['ontology_class_counts']['composite_collective'])}", "L6.0.4 composite_collective fields"),
        ("valRegistryDerivedTotal", f"{int(p1_109['registry_total_fields']) - int(p1_109['ontology_class_counts']['uv_generating'])}", "L6.0.4 derived/auxiliary/composite fields"),
        ("valUVPolCoframe", f"{int(uv_pol_map['e_A_mu'])}", "L6.0.4 e_A_mu TT polarizations"),
        ("valUVPolKR", f"{int(uv_pol_map['B_munu'])}", "L6.0.4 B_munu KR polarizations"),
        ("valUVPolFourForm", f"{int(uv_pol_map['C_nurhosig'])}", "L6.0.4 C_nurhosig wave DOFs"),
        ("valUVPolSpinorGen", f"{int(uv_pol_map['Psi_OhD_BCC'])}", "L6.0.4 Psi_OhD_BCC 1-gen polarizations"),
        ("valUVPolGluon", f"{int(uv_pol_map['U_SU3_color'])}", "L6.0.4 U_SU3_color gluon polarizations"),
        ("valUVPolEWChiral", f"{int(uv_pol_map['U_EW_chiral'])}", "L6.0.4 U_EW_chiral gauge polarizations"),
        ("valSpuriousPolPhoton", f"{int(sp_pol_map['A_mu'])}", "NG-IV.161a spurious A_mu polarizations"),
        ("valSpuriousPolKD", f"{int(sp_pol_map['Psi_D'])}", "NG-IV.161a spurious Psi_D polarizations"),
        ("valSpuriousPolPalatini", f"{int(sp_pol_map['h_simp_4d'])}", "NG-IV.161a spurious h_simp_4d components"),
        ("valSpuriousPolAuxCoframe", f"{int(sp_pol_map['e_hat_aux_qumond'])}", "NG-IV.161a spurious e_hat aux modes"),
        ("valPSIntWeylModes", f"{ps_int_weyl}", "L5.2.15 A1/Eg-split 7-multiplet Weyl modes"),
        ("valPSCompUVWeylModes", f"{ps_comp_uv_weyl}", "L5.2.15 3x(g_PS+10_f) composite Weyl modes"),
        ("valKDTotalCochains", f"{sum(int(c) for c in p2_109['tvor_counts'])}", "L6.1.4/L6.0.4 total T_Vor KD cochains"),
        ("valKDHarmonicModes", f"{int(p2_109['kd_zero_modes'])}", "L6.1.4/L6.0.4 harmonic KD Dirac modes"),
        ("valKDOpModesCount", f"{int(p2_109['kd_optical_modes'])}", "L6.1.4/L6.0.4 gapped KD optical modes"),
        # DC-03 (L5.2.31) 2-loop Weinberg sequential seesaw
        ("valDCThreeMnuOneMeV", f"{float(r137_p4['star_2l']['m_nu_mev'][0]):.4f}", "DC-03 m_nu1 (meV)"),
        ("valDCThreeMnuTwoMeV", f"{float(r137_p4['star_2l']['m_nu_mev'][1]):.3f}", "DC-03 m_nu2 (meV)"),
        ("valDCThreeMnuThreeMeV", f"{float(r137_p4['star_2l']['m_nu_mev'][2]):.2f}", "DC-03 m_nu3 (meV)"),
        ("valDCThreeSumMnuMeV", f"{float(r137_p4['star_2l']['sum_mnu_mev']):.2f}", "DC-03 sum m_nu (meV)"),
        ("valDCThreeSumMnuErrMeV", f"{float(r137_p4['quad_err_sum_mev']):.2f}", "DC-03 sum m_nu quad err (meV)"),
        ("valDCThreeMbbMeV", f"{float(r137_p4['star_2l']['mbb_direct_mev']):.3f}", "DC-03 m_bb (meV)"),
        ("valDCThreeMbbErrMeV", f"{float(r137_p4['quad_err_mbb_mev']):.3f}", "DC-03 m_bb quad err (meV)"),
        ("valDCThreeDeltaCPDeg", f"{float(r137_p4['star_2l']['pmns']['delta_cp_deg']):.1f}", "DC-03 delta_CP (deg)"),
        ("valDCThreeAlphaTwoOneDeg", f"{float(r137_p4['star_2l']['pmns']['alpha21_deg']):.5f}", "DC-03 alpha_21 (deg)"),
        ("valDCThreeAlphaThreeOneDeg", f"{float(r137_p4['star_2l']['pmns']['alpha31_deg']):.1f}", "DC-03 alpha_31 (deg)"),
        # DC-04 (L5.2.32) 2-loop Yukawa bounds, intermediate scale, Koide+P_l, alpha_{G,e}
        ("valDCFourMIntPeV", f"{float(_IMP_ROUND138_YUKAWA_BENCHMARKS['M_INT_GEV']) * 1.0e-6:.2f}", "DC-04 intermediate A1/Eg scale M_int (PeV)"),
        ("valDCFourMEPoleMeV", f"{float(_IMP_ROUND138_YUKAWA_BENCHMARKS['M_E_POLE_GEV']) * 1.0e3:.4f}", "DC-04 PDG electron pole mass (MeV)"),
        ("valDCFourMMuPoleMeV", f"{float(_IMP_ROUND138_YUKAWA_BENCHMARKS['M_MU_POLE_GEV']) * 1.0e3:.2f}", "DC-04 PDG muon pole mass (MeV)"),
        ("valDCFourMTauPoleGeV", f"{float(_IMP_ROUND138_YUKAWA_BENCHMARKS['M_TAU_POLE_GEV']):.4f}", "DC-04 PDG tau pole mass (GeV)"),
        ("valDCFourMZGeV", f"{float(_IMP_ROUND138_YUKAWA_BENCHMARKS['M_Z_GEV']):.4f}", "DC-04 PDG Z boson mass (GeV)"),
        ("valDCFourMHGeV", f"{float(_IMP_ROUND138_YUKAWA_BENCHMARKS['M_H_GEV']):.2f}", "DC-04 PDG Higgs boson mass (GeV)"),
        ("valDCFourMTPoleGeV", f"{float(_IMP_ROUND138_YUKAWA_BENCHMARKS['M_T_POLE_GEV']):.2f}", "DC-04 PDG top pole mass (GeV)"),
        ("valDCFourYtMPS", f"{float(r138_p4['uv_targets_mps_star']['y_t']):.4f}", "DC-04 y_t(M_PS*) target"),
        ("valDCFourYbMPS", f"{float(r138_p4['uv_targets_mps_star']['y_b']):.5f}", "DC-04 y_b(M_PS*) target"),
        ("valDCFourYtauMPS", f"{float(r138_p4['uv_targets_mps_star']['y_tau']):.5f}", "DC-04 y_tau(M_PS*) target"),
        ("valDCFourMPartnerMinGeV", f"{float(r138_p4['top_partner_harmonic_bound']['m_partner_gev_min']):,.1f}", "DC-04 harmonic top-partner floor (GeV)"),
        ("valDCFourAlphaGePred", _sci(float(r138_p4['koide_pl_and_alpha_ge']['alpha_ge_pole_pred']), 3), "DC-04 predicted alpha_{G,e}"),
        ("valDCFourAlphaGeErrPct", f"{float(r138_p4['koide_pl_and_alpha_ge']['alpha_ge_err_pct']):+.2f}", "DC-04 alpha_{G,e} rel err (%)"),
        # DC-05 (L5.2.33) 2-loop 2D_4^* matching + 3-loop RG + Sirlin/ACFW M_W
        ("valDCFiveAemInvLo", f"{float(r139_p4['branch_3l_wh_1lf']['aem0_win'][0]):.2f}", "DC-05 alpha_em^-1(0) low"),
        ("valDCFiveAemInvHi", f"{float(r139_p4['branch_3l_wh_1lf']['aem0_win'][1]):.2f}", "DC-05 alpha_em^-1(0) high"),
        ("valDCFiveSinSqWLo", f"{float(r139_p4['branch_3l_wh_1lf']['s2w_win'][0]):.4f}", "DC-05 sin^2 theta_W low"),
        ("valDCFiveSinSqWHi", f"{float(r139_p4['branch_3l_wh_1lf']['s2w_win'][1]):.4f}", "DC-05 sin^2 theta_W high"),
        ("valDCFiveAlphaSLo", f"{float(r139_p4['branch_3l_wh_1lf']['as_win'][0]):.4f}", "DC-05 alpha_s(M_Z) low"),
        ("valDCFiveAlphaSHi", f"{float(r139_p4['branch_3l_wh_1lf']['as_win'][1]):.4f}", "DC-05 alpha_s(M_Z) high"),
        ("valDCFiveMWGeV", f"{float(r139_p4['branch_3l_wh_1lf']['mw_acfw_vpft_gev']):.3f}", "DC-05 ab initio ACFW M_W (GeV)"),
        ("valDCFiveMWPullSig", f"{float(r139_p4['branch_3l_wh_1lf']['mw_pull_sigma']):+.2f}", "DC-05 M_W pull vs PDG (sigma)"),
        ("valDCFiveFEWTwoLLoGeV", f"{float(r139_p4['riccati_2l']['f_ew_2l_hom_gev'][0]):,.2f}", "DC-05 2-loop hom f_EW low (GeV)"),
        ("valDCFiveFEWTwoLHiGeV", f"{float(r139_p4['riccati_2l']['f_ew_2l_hom_gev'][1]):,.2f}", "DC-05 2-loop hom f_EW high (GeV)"),
        ("valDCFiveXeqTwoL", f"{float(r139_p4['x_eq_2l']):.6f}", "DC-05 2-loop equilibrium pitch x_eq^(2L)"),
        # R151 (L1.1.13) Pathway C coupled gauge-gravity spectral split
        ("valROneFiftyOneRatioPT", f"{float(r151_ba['ratio_pt_matched']):.3f}", "R151 matched PT a2/a1 cutoff ratio"),
        ("valROneFiftyOneRatioMom", f"{float(r151_ba['ratio_mom_matched']):.3f}", "R151 matched sharp mom a2/a1 ratio"),
        ("valROneFiftyOneRatioMSbar", f"{float(r151_ba['ratio_msbar_mixed']):.3f}", "R151 mixed MSbar a2/a1 ratio"),
        ("valROneFiftyOneAUVHorn", f"{a_uv_zcore_horn_r151:.3f}", "R151 exact eta_c-cancelled Horn a_UV"),
        # UV-01..UV-07 sealed boundary & Lean 4 anchor line macros
        ("valUVOneAUVLo", f"{float(_A_UV_THIN_HORN_BU):.3f}", "UV-01/UV-07 sealed thin-Horn a_UV low"),
        ("valUVOneAUVBJ", f"{float(_A_UV_BJ_PORT_BU):.3f}", "UV-01/UV-07 Biot-Johnson port a_UV"),
        ("valUVOneAUVHi", f"{float(_A_UV_DIFFUSE_BELT3D_BU):.3f}", "UV-01/UV-07 diffuse Beltrami a_UV high"),
        ("valUVSevenKappaLoop", f"{math.sqrt(2.0) + 1.0:.3f}", "UV-07 parameter-free Horn Planck loop ratio"),
        ("valLeanLineUVOne", f"{int(decl_lines['tvor_constitutive_exponent_muckenhoupt_analyticity_kelvin_thomson_duality_and_symplectic_boundary_structural_closure'])}", "Lean 4 Sec 136 UV-01 theorem line"),
        ("valLeanLineUVTwo", f"{int(decl_lines['gv_wilczek_zee_so3_curvature_inversion_strain_neutrality_and_su3_uv_fiber_boundary_structural_closure'])}", "Lean 4 Sec 137 UV-02 theorem line"),
        ("valLeanLineUVThree", f"{int(decl_lines['pati_salam_minimal_rank5_chiral_uniqueness_spin10_involution_and_gv_ohd_uew_fiber_boundary_structural_closure'])}", "Lean 4 Sec 138 UV-03 theorem line"),
        ("valLeanLineUVFour", f"{int(decl_lines['psi_ohd_bcc_bksf_even_parity_v4_spin_cocycle_su2_wzw_nullity_and_uv_fermion_ontology_boundary_structural_closure'])}", "Lean 4 Sec 139 UV-04 theorem line"),
        ("valLeanLineUVSix", f"{int(decl_lines['chi_condensate_portal_cauchy_schwarz_su4_scale_cancellation_and_amy_lpm_detailed_balance_structural_closure'])}", "Lean 4 Sec 140 UV-06 theorem line"),
        ("valLeanLineUVSeven", f"{int(decl_lines['tvor_coadjoint_casimir_nullspace_dec_impedance_invariance_kelvin_nyquist_and_core_delocalization_structural_closure'])}", "Lean 4 Sec 141 UV-07 theorem line"),
        # --- Batch 15 (Rounds 135-162) Lean 4 line anchors & live canonical macros ---
        ("valLeanLineDCOne", f"{int(decl_lines['kr_axial_torsion_spontaneous_baryogenesis_harvey_turner_and_kination_freezein_structural_closure'])}", "Lean 4 Sec 117 DC-01 theorem line"),
        ("valLeanLineDCTwo", f"{int(decl_lines['seeley_dewitt_r2_obstruction_weyl_scalaron_valley_and_mukhanov_sasaki_structural_closure'])}", "Lean 4 Sec 118 DC-02 theorem line"),
        ("valLeanLineDCThree", f"{int(decl_lines['twoloop_weinberg_majorana_phase_lock_octant_and_mbb_nonvanishing_structural_closure'])}", "Lean 4 Sec 119 DC-03 theorem line"),
        ("valLeanLineDCFour", f"{int(decl_lines['composite_m7_harmonic_ceiling_oh_koide_scale_invariance_and_alpha_ge_factorization_structural_closure'])}", "Lean 4 Sec 120 DC-04 theorem line"),
        ("valLeanLineDCFive", f"{int(decl_lines['twoloop_2d4star_ti_matching_weinberg_hall_threshold_sirlin_mw_and_riccati_contraction_structural_closure'])}", "Lean 4 Sec 121 DC-05 theorem line"),
        ("valLeanLineFPOne", f"{int(decl_lines['unified_native_spin_statistics_4drp_cpt_microcausality_car_ccr_and_fr_bridge_structural_closure'])}", "Lean 4 Sec 122 FP-01 theorem line"),
        ("valLeanLineFPTwo", f"{int(decl_lines['kahler_geometric_no_cloning_tsirelson_robertson_schrodinger_qsl_and_ssa_holevo_structural_closure'])}", "Lean 4 Sec 123 FP-02 theorem line"),
        ("valLeanLineFPSix", f"{int(decl_lines['bekenstein_hawking_exact_quarter_jacobson_clausius_horizon_ice_budget_and_gsl_structural_closure'])}", "Lean 4 Sec 124 FP-06 theorem line"),
        ("valLeanLineFPSeven", f"{int(decl_lines['weinberg_soft_photon_graviton_bms_memory_dielectric_screening_and_nonlinear_dirac_bergmann_tegr_structural_closure'])}", "Lean 4 Sec 125 FP-07 theorem line"),
        ("valLeanLineFPThree", f"{int(decl_lines['discrete_zt_stroboscopic_coherent_state_feynman_path_integral_ctp_and_schwinger_dyson_structural_closure'])}", "Lean 4 Sec 126 FP-03 theorem line"),
        ("valLeanLineFPFour", f"{int(decl_lines['aharonov_bohm_dec_holonomy_berry_chern_fukui_hatsugai_suzuki_and_iqhe_quantization_structural_closure'])}", "Lean 4 Sec 127 FP-04 theorem line"),
        ("valLeanLineFPEight", f"{int(decl_lines['nonspherical_raychaudhuri_singularity_evasion_and_kerr_no_hair_multipole_structural_closure'])}", "Lean 4 Sec 128 FP-08 theorem line"),
        ("valLeanLineFPNine", f"{int(decl_lines['thooft_anomaly_matching_ps_int_mchm5_and_nf3_chiral_breaking_structural_closure'])}", "Lean 4 Sec 129 FP-09 theorem line"),
        ("valLeanLineFPFive", f"{int(decl_lines['quantum_thermodynamics_jarzynski_crooks_landauer_spohn_and_eth_structural_closure'])}", "Lean 4 Sec 130 FP-05 theorem line"),
        ("valLeanLineFPTen", f"{int(decl_lines['boltzmann_h_theorem_onsager_casimir_reciprocity_green_kubo_and_tvor_kinetics_structural_closure'])}", "Lean 4 Sec 131 FP-10 theorem line"),
        ("valLeanLinePathAB", f"{int(decl_lines['exact_2d4star_schwinger_bessel_weyl_orbit_and_tvor_hcurl_variational_sandwich_structural_closure'])}", "Lean 4 Sec 132 Pathways A/B theorem line"),
        ("valLeanLinePathC", f"{int(decl_lines['coupled_gauge_gravity_seeley_dewitt_spectral_ratio_weyl_decoupling_and_plebanski_coframe_structural_closure'])}", "Lean 4 Sec 133 Pathway C theorem line"),
        ("valLeanLinePathD", f"{int(decl_lines['su4_fierz_penguin_eigenvector_wsr_axial_lock_miransky_threshold_and_mac_casimir_structural_closure'])}", "Lean 4 Sec 134 Pathway D theorem line"),
        ("valLeanLinePathE", f"{int(decl_lines['pathway_e_f4_self_duality_exact_riccati_cbz_ksz_and_lwx_quartic_structural_closure'])}", "Lean 4 Sec 135 Pathway E theorem line"),
        ("valLeanLineFThirteenAOne", f"{int(decl_lines['su4_bse_faddeev_chimera_casimir_racah_av_wti_and_harmonic_ceiling_structural_closure'])}", "Lean 4 Sec 142 F-13a-1 theorem line"),
        ("valLeanLineFThirteenATwo", f"{int(decl_lines['su4_so6_lattice_valence_shamir_vcell_and_chimera_parity_structural_closure'])}", "Lean 4 Sec 143 F-13a-2 theorem line"),
        ("valLeanLineFThirteenAThree", f"{int(decl_lines['su4_dynamical_rhmc_two_loop_beta_clover_isotropy_stieltjes_and_fsal_omelyan_structural_closure'])}", "Lean 4 Sec 144 F-13a-3 theorem line"),
        ("valLeanLineTHZeroOne", f"{int(decl_lines['graded_plenum_superconnection_su4_zero_pseudoreal_palatini_nullity_and_riccati_rigidity_structural_closure'])}", "Lean 4 Sec 145 TH-01 theorem line"),
        ("valLeanLineTHZeroTwo", f"{int(decl_lines['brst_bv_slavnov_taylor_lsz_optical_callan_symanzik_weinberg_witten_coleman_mandula_and_mermin_wagner_structural_closure'])}", "Lean 4 Sec 146 TH-02 theorem line"),
        # DC-01 (L8.1.30) & UV-06 (L8.1.32) absolute eta_B & crystallization boundary
        ("valDCOneEtaWLo", _sci(float(r135_p4["w23_only_mid"]["eta_b_unb"]), 3), "DC-01 pure W23 midpoint eta_B"),
        ("valDCOneEtaWHi", _sci(float(r135_p4["w23_only_ben"]["eta_b_unb"]), 3), "DC-01 pure W23 benchmark eta_B"),
        ("valDCOneTonOverTf", f"{float(r135_p4['planck_crossing']['t_on_star_over_tf']):.4f}", "DC-01 Planck-crossing T_on*/T_f"),
        ("valDCOneOmegaB", f"{float(r135_p4['planck_crossing']['omega_b_h2_unlocked']):.5f}", "DC-01 unlocked Omega_b h^2"),
        ("valDCOneSMESafetyDec", f"{float(r135_p4['sme_safety']['safety_decades']):.2f}", "DC-01 SME axial-torsion safety decades"),
        ("valDCOneThermKappa", _sci(float(r135_p4["kappa_therm_kin_phys"]), 3), "DC-01 NG-IV.187a kination thermal N_R1 kappa_f"),
        ("valUVSixEtaLo", _sci(float(r158_p4["dc01_part_b"]["ekt_lo_fine_eta_unb"]), 3), "UV-06 6-sector AMY-LPM eta_B low"),
        ("valUVSixEtaHi", _sci(float(r158_p4["dc01_part_b"]["ekt_hi_fine_eta_unb"]), 3), "UV-06 6-sector AMY-LPM eta_B high"),
        ("valUVSixEtaGeoMid", _sci(float(r158_p4["dc01_part_b"]["ekt_geo_mid_eta_unb"]), 3), "UV-06 6-sector AMY-LPM eta_B geo midpoint"),
        ("valUVSixContractFactor", f"{float(r158_p4['dc01_part_b']['contraction_factor']):.2f}", "UV-06 bracket contraction vs DC-01"),
        ("valUVSixOmegaB", f"{float(r158_p4['dc01_part_b']['omega_b_h2_mid']):.5f}", "UV-06 midpoint Omega_b h^2"),
        ("valUVSixLCorrCells", f"{float(r158_p4['dc02_part_a']['l_corr_cells']):.2f}", "UV-06 spinodal correlation length L_corr/d_K"),
        ("valUVSixRMetric", _sci(float(r158_p4["dc02_part_a"]["r_met_f08_approx"]), 2), "UV-06 metric-formulation tensor r"),
        ("valUVSixRPalatini", _sci(float(r158_p4["dc02_part_a"]["r_pal_lam1"]), 2), "UV-06 Palatini-formulation tensor r"),
        ("valUVSixLiteBirdSNR", f"{float(r158_p4['dc02_part_a']['litebird_snr_met']):.2f}", "UV-06 LiteBIRD metric-r SNR"),
        # DC-02 (L8.1.31) CMB A_s, n_s, r, running, & Seeley-DeWitt R^2 shortfall
        ("valDCTwoNSKin", f"{float(r136_p4['ms_kin']['ns_ms']):.6f}", "DC-02 MS kination n_s"),
        ("valDCTwoRKin", f"{float(r136_p4['ms_kin']['r_ms']):.6f}", "DC-02 MS kination r_0.05"),
        ("valDCTwoAlphaSKin", _sci(float(r136_p4["ms_kin"]["alpha_s_ms"]), 3), "DC-02 MS kination running alpha_s"),
        ("valDCTwoBetaSKin", _sci(float(r136_p4["ms_kin"]["beta_s_ms"]), 3), "DC-02 MS kination running of running beta_s"),
        ("valDCTwoMPhiGeV", _sci(float(r136_p4["mphi_req_gev"]), 3), "DC-02 Planck A_s scalaron mass M_phi (GeV)"),
        ("valDCTwoXiOverSqrtLam", _sci(float(r136_p4["xi_over_sqrt_lam"]), 3), "DC-02 non-minimal valley target xi_chi/sqrt(lam_chi)"),
        ("valDCTwoACTPull", f"{float(r136_p4['act_pull_kin_sigma']):+.2f}", "DC-02 kination ACT DR6 pull (sigma)"),
        ("valDCTwoBKMargin", f"{float(r136_p4['bk18_margin_factor']):.2f}", "DC-02 BK18 tensor margin factor"),
        ("valDCTwoShortfallMax", _sci(float(r136_p4["shortfalls"]["L604_77_UV_pol_upper_bound"]), 2), "DC-02 NG-IV.188a 1-loop induced R^2 shortfall (N=77)"),
        # FP-06 (L7.3.23), FP-08 (L7.3.24), FP-09 (L5.2.34)
        ("valFPSixAreaRatioGW", f"{float(r142_p4['gw250114_area_ratio']):.3f}", "FP-06 GW250114 horizon area ratio"),
        ("valFPSixSBHGW", _sci(float(r142_p4["s_bh_gw250114"]), 3), "FP-06 GW250114 Bekenstein-Hawking entropy"),
        ("valFPSixSBHSgrA", _sci(float(r142_p4["s_bh_sgra"]), 3), "FP-06 Sgr A* Bekenstein-Hawking entropy"),
        ("valFPSixSBHMES", _sci(float(r142_p4["s_bh_m87"]), 3), "FP-06 M87* Bekenstein-Hawking entropy"),
        ("valFPSixIceCBH", f"{float(r142_p2['c_bh_1l_gold']):.6f}", "FP-06 bare sodalite horizon-ice coefficient c_BH^ice"),
        ("valFPSixIcePct", f"{float(r142_p2['ice_frac_1l']) * 100.0:.2f}", "FP-06 bare sodalite horizon-ice share of 1/4 (%)"),
        ("valFPSixEntPct", f"{float(r142_p2['ent_frac_1l']) * 100.0:.2f}", "FP-06 Susskind-Uglum vacuum-entanglement share of 1/4 (%)"),
        ("valFPSixIceBareCBH", f"{float(r142_p2['c_bh_bare_no_chiral']):.6f}", "FP-06 undoubled non-chiral horizon-ice coefficient"),
        ("valFPSixIceBareDefPct", f"{(1.0 - float(r142_p2['c_bh_bare_no_chiral']) / 0.25) * 100.0:.2f}", "FP-06 undoubled non-chiral horizon-ice deficit vs 1/4 (%)"),
        ("valFPEightDPhiAlg", _sci(float(r146_p4["dphi_lisa_alg"]), 2), "FP-08 LISA EMRI algebraic dephasing"),
        ("valFPEightDPhiLog", f"{float(r146_p4['dphi_lisa_log']):.5f}", "FP-08 LISA EMRI log-horizon dephasing"),
        ("valFPEightDPhiThr", _sci(float(r146_p4["dphi_lisa_thresh"]), 2), "FP-08 LISA EMRI detection threshold"),
        ("valFPNineGammaPiZero", f"{float(r147_p4['gamma_pi0_lo_ev']):.4f}", "FP-09 ABJ pi0->gamma gamma width (eV)"),
        ("valFPNinePrimExPull", f"{float(r147_p4['pull_primex2']):+.2f}", "FP-09 PrimEx-II standardized pull"),
        ("valFPNineLEPPull", f"{float(r147_p4['pull_lep_ng3']):+.2f}", "FP-09 LEP N_nu (N_g=3) standardized pull"),
        ("valFPNineRHadPull", f"{float(r147_p4['pull_r_had']):+.2f}", "FP-09 PDG R_had standardized pull"),
        # F-13a-1 (L5.2.37) continuum BSE-Faddeev chimera spectrum
        ("valFThirteenAOneFSixFour", f"{float(r160_p2['block_c_ci_base']['f6_over_f4']):.4f}", "F-13a-1 CI f_6/f_4 ratio"),
        ("valFThirteenAOneMTFSixFour", f"{float(r160_p2['block_a_mt_dse_3grid']['24']['f6_over_f4']):.4f}", "F-13a-1 3-grid Maris-Tandy DSE f_6/f_4 ratio"),
        ("valFThirteenAOneFVsq", f"{float(r160_p2['block_c_ci_base']['fv2_over_f2']):.4f}", "F-13a-1 CI F_V^2/f^2 ratio"),
        ("valFThirteenAOneMFiveGeV", f"{float(r160_p4['m_5f_vec_anchor_gev']) * 1.0e-3:.2f}", "F-13a-1 vector-anchored M_5F (TeV)"),
        ("valFThirteenAOneMTenGeV", f"{float(r160_p4['m_10f_vec_anchor_gev']) * 1.0e-3:.2f}", "F-13a-1 vector-anchored M_10F (TeV)"),
        ("valFThirteenAOneMThreeTwoGeV", f"{float(r160_p4['m_32f_vec_anchor_gev']) * 1.0e-3:.2f}", "F-13a-1 vector-anchored M_3/2+ (TeV)"),
        ("valFThirteenAOneZBOverF", f"{float(r160_p4['z_b_over_F4_3']):.4f}", "F-13a-1 scale-invariant local Z_B/F_4^3"),
        # F-13a-2 (L5.2.38) quenched 12^4-16^4 Wilson + 5D Shamir DWF
        ("valFThirteenATwoSigRatio", f"{float(f13a2_doc['observables']['block_a_ensembles_and_so6_casimir']['by_volume']['16']['sigma6_over_sigma4']):.4f}", "F-13a-2 16^4 sigma_6/sigma_4"),
        ("valFThirteenATwoFSixFour", f"{float(f13a2_doc['observables']['block_b_wilson_mesons_4_and_6']['by_volume']['16']['f6_over_f4_chiral']):.4f}", "F-13a-2 16^4 Wilson f_6/f_4"),
        ("valFThirteenATwoMVSixFour", f"{float(f13a2_doc['observables']['block_b_wilson_mesons_4_and_6']['by_volume']['16']['M_V6_over_M_V4_chiral']):.4f}", "F-13a-2 16^4 Wilson M_V6/M_V4"),
        ("valFThirteenATwoRAV", f"{float(f13a2_doc['observables']['block_b_wilson_mesons_4_and_6']['by_volume']['16']['R_AV4_chiral']):.4f}", "F-13a-2 16^4 Wilson R_A/V^(4)"),
        ("valFThirteenATwoMTenOverFive", f"{float(f13a2_doc['observables']['block_c_lattice_chimera_baryons']['by_volume']['16']['M_10F_over_M_5F_chiral']):.4f}", "F-13a-2 16^4 Wilson M_10F/M_5F"),
        ("valFThirteenATwoMResShamir", _sci(float(f13a2_doc["observables"]["block_d_shamir_dwf_chiral_restoration"]["mres_by_vol"]["12"]["12"]["m_res"]), 3), "F-13a-2 12^4 Ls=12 Shamir m_res"),
        ("valFThirteenATwoShamirTenFive", f"{float(f13a2_doc['observables']['block_d_shamir_dwf_chiral_restoration']['shamir_12_Ls8_chimera']['M_10F_over_M_5F']):.4f}", "F-13a-2 12^4 Shamir M_10F/M_5F"),
        ("valFThirteenATwoMFiveGeV", f"{float(f13a2_doc['observables']['quarantined_p4_eft_confrontation']['m_5f_vec_anchor_gev']) * 1.0e-3:.2f}", "F-13a-2 vector-anchored M_5F (TeV)"),
        ("valFThirteenATwoMTenGeV", f"{float(f13a2_doc['observables']['quarantined_p4_eft_confrontation']['m_10f_vec_anchor_gev']) * 1.0e-3:.2f}", "F-13a-2 vector-anchored M_10F (TeV)"),
        ("valFThirteenATwoMThreeTwoGeV", f"{float(f13a2_doc['observables']['quarantined_p4_eft_confrontation']['m_32f_vec_anchor_gev']) * 1.0e-3:.2f}", "F-13a-2 vector-anchored M_3/2+ (TeV)"),
        ("valFThirteenATwoZBBare", f"{float(f13a2_doc['observables']['block_c_lattice_chimera_baryons']['by_volume']['16']['z_b_over_F4_3_bare_chiral']):.4f}", "F-13a-2 bare local Z_B/F_4^3"),
        # F-13a-3 (L5.2.39) exploratory 8^4-12^4 dynamical SU(4)_c/SO(6) stout-clover RHMC
        ("valFThirteenAThreeDeltaPTri", f"{float(f13a3_doc['block_b_ensembles']['delta_ptri_same_beta_870']):+.6f}", "F-13a-3 same-beta=8.70 sea screening Delta<P_tri>"),
        ("valFThirteenAThreeBetaDyn", f"{float(f13a3_doc['block_b_ensembles']['beta_dyn']):.2f}", "F-13a-3 scale-matched beta_dyn"),
        ("valFThirteenAThreeSigRatio", f"{float(f13a3_doc['block_b_ensembles']['dyn_12_main']['sigma_ratio']):.4f}", "F-13a-3 12^4 dynamical sigma_6/sigma_4"),
        ("valFThirteenAThreeChiTopRatio", f"{float(f13a3_doc['block_b_ensembles']['chi_top_ratio_12_dyn_over_quench']):.2f}", "F-13a-3 12^4 chi_top dyn/quench ratio"),
        ("valFThirteenAThreeMPFourMVFour", f"{float(f13a3_doc['block_c_spectroscopy']['dyn_12_unitary']['mP4_over_mV4']):.4f}", "F-13a-3 12^4 heavy-pion m_P4/m_V4"),
        ("valFThirteenAThreeFSixFour", f"{float(f13a3_doc['block_c_spectroscopy']['dyn_12_unitary']['f6_over_f4']):.4f}", "F-13a-3 12^4 dynamical f_6/f_4"),
        ("valFThirteenAThreeMVSixFour", f"{float(f13a3_doc['block_c_spectroscopy']['dyn_12_unitary']['MV6_over_MV4']):.4f}", "F-13a-3 12^4 dynamical M_V6/M_V4"),
        ("valFThirteenAThreeRAV", f"{float(f13a3_doc['block_c_spectroscopy']['dyn_12_unitary']['R_AV4']):.4f}", "F-13a-3 12^4 dynamical unitary R_A/V^(4)"),
        ("valFThirteenAThreeRAVLight", f"{float(f13a3_doc['block_c_spectroscopy']['dyn_12_light_val']['R_AV4']):.4f}", "F-13a-3 12^4 light-val R_A/V^(4)"),
        ("valFThirteenAThreeMTenOverFive", f"{float(f13a3_doc['block_c_spectroscopy']['dyn_12_unitary']['M10F_over_M5F']):.4f}", "F-13a-3 12^4 dynamical M_10F/M_5F"),
        ("valFThirteenAThreeMThreeTwoOverTen", f"{float(f13a3_doc['block_c_spectroscopy']['dyn_12_unitary']['M32_over_M10F']):.4f}", "F-13a-3 12^4 dynamical M_3/2+/M_10F"),
        ("valFThirteenAThreeMFiveGeV", f"{float(f13a3_doc['block_d_nogo_and_quarantine']['quarantined_eft_readout']['M5F_vec_GeV']) * 1.0e-3:.2f}", "F-13a-3 vector-anchored M_5F (TeV)"),
        ("valFThirteenAThreeMTenGeV", f"{float(f13a3_doc['block_d_nogo_and_quarantine']['quarantined_eft_readout']['M10F_vec_GeV']) * 1.0e-3:.2f}", "F-13a-3 vector-anchored M_10F (TeV)"),
        ("valFThirteenAThreeMThreeTwoGeV", f"{float(f13a3_doc['block_d_nogo_and_quarantine']['quarantined_eft_readout']['M32_vec_GeV']) * 1.0e-3:.2f}", "F-13a-3 vector-anchored M_3/2+ (TeV)"),
        ("valFThirteenAThreeZBBare", f"{float(f13a3_doc['block_c_spectroscopy']['dyn_12_unitary']['ZB_bare_over_F4_3']):.4f}", "F-13a-3 12^4 bare heavy-pion Z_B/F_4^3"),
        ("valFThirteenAThreeZBRatio", f"{float(f13a3_doc['block_d_nogo_and_quarantine']['ng214b_tier3_f13_fence']['bare_ZB_over_continuum_R160']):.2f}", "F-13a-3 bare Z_B / R160 continuum ratio"),
        # TH-01 (L0.0.9 / L0.0.9a_NOGO) Z_2-graded super-connection & bottom-up rigidity
        ("valTHZeroOneSuperJacobiErr", _sci(float(r163_p2["block_a"]["super_jacobi_err"]), 2), "TH-01 Z2-graded super-Jacobi residual"),
        ("valTHZeroOneIrrepsChecked", f"{int(r163_p2['block_a']['n_su4_irreps_checked'])}", "TH-01 SU(4)_c irreps audited"),
        ("valTHZeroOneMaxDim", f"{int(r163_p2['block_a']['max_dim_checked'])}", "TH-01 max SU(4)_c irrep dim"),
        ("valTHZeroOneRealFS", f"{int(r163_p2['block_a']['n_real_fs_plus1'])}", "TH-01 SU(4)_c real irreps FS=+1"),
        ("valTHZeroOneComplexFS", f"{int(r163_p2['block_a']['n_complex_fs_0'])}", "TH-01 SU(4)_c complex irreps FS=0"),
        ("valTHZeroOnePseudoFS", f"{int(r163_p2['block_a']['n_pseudoreal_fs_minus1'])}", "TH-01 SU(4)_c pseudoreal irreps FS=-1"),
        ("valTHZeroOneFSErr", _sci(float(r163_p2["block_a"]["fs_err_3grid"][-1]), 2), "TH-01 3-grid Weyl character FS error"),
        ("valTHZeroOnePMetOrder", f"{float(r163_p2['block_b']['p_met_rk4']):.2f}", "TH-01 metric slow-roll RK4 order"),
        ("valTHZeroOnePalToMetRatio", _sci(float(r163_p2["block_b"]["pal_to_met_ratio"]), 2), "TH-01 Palatini/metric tensor r ratio (xi=100)"),
        ("valTHZeroOneWOscMet", f"{float(r163_p2['block_b']['w_osc_metric_3grid'][-1]):.5f}", "TH-01 metric R2 preheating <w_osc>"),
        ("valTHZeroOneWOscPal", f"{float(r163_p2['block_b']['w_osc_palatini_3grid'][-1]):.5f}", "TH-01 Palatini tanh^4 preheating <w_osc>"),
        ("valTHZeroOnePWOscMet", f"{float(r163_p2['block_b']['p_w_met_rk4']):.2f}", "TH-01 metric <w_osc> RK4 order"),
        ("valTHZeroOnePWOscPal", f"{float(r163_p2['block_b']['p_w_pal_rk4']):.2f}", "TH-01 Palatini <w_osc> RK4 order"),
        ("valTHZeroOnePRiccOrder", f"{float(r163_p2['block_c']['p_ricc_r62']):.3f}", "TH-01 2-loop Riccati RK4 order"),
        ("valTHZeroOneDeltaTC", f"{float(r163_p2['block_c']['delta_tc_bj_minus_r62']):+.6f}", "TH-01 1D BJ port lock Delta t_c shift"),
        ("valTHZeroOneFEWRatio", f"{float(r163_p2['block_c']['f_ew_ratio_bj_over_r62']):.4f}", "TH-01 BJ/interior f_EW ratio"),
        ("valTHZeroOneLamDERatio", f"{float(r163_p2['block_c']['lam_de_ratio_bj_over_r62']):.4f}", "TH-01 BJ/interior Lambda_DE ratio"),
        ("valTHZeroOneLamDEDropPct", f"{(1.0 - float(r163_p2['block_c']['lam_de_ratio_bj_over_r62'])) * 100.0:.2f}", "TH-01 BJ port lock Lambda_DE collapse (%)"),
        ("valTHZeroOneGrowthRatio", f"{float(r163_p2['block_c']['growth_supp_ratio']):.4f}", "TH-01 dielectric linear-growth suppression ratio"),
        ("valTHZeroOnePGrowthOrder", f"{float(r163_p2['block_c']['p_growth_rk4']):.2f}", "TH-01 growth ODE RK4 order"),
        ("valTHZeroOneGhostAUV", f"{float(r163_p4['a_uv_ind_shamir_ghost']):.6f}", "TH-01 quarantined Shamir finite MSbar threshold a_UV^ind at mu_UV"),
        ("valTHZeroOnePalNS", f"{float(r163_p4['palatini_quartic_ns']):.5f}", "TH-01 quarantined Palatini quartic-reheat n_s"),
        ("valTHZeroOnePalACTPull", f"{float(r163_p4['palatini_quartic_ns_act_pull']):+.2f}", "TH-01 quarantined Palatini n_s pull vs ACT DR6 (sigma)"),
        ("valTHZeroOnePalR", _sci(float(r163_p4["palatini_quartic_r"]), 2), "TH-01 quarantined Palatini A_s-matched quartic r (lam_chi=1)"),
        ("valTHZeroOneBJAlphaS", f"{float(r163_p4['ew_riccati_bj_port']['as_mz']):.5f}", "TH-01 quarantined BJ port alpha_s(M_Z)"),
        ("valTHZeroOneBJAlphaSPull", f"{float(r163_p4['ew_riccati_bj_port']['as_pull']):+.2f}", "TH-01 quarantined BJ port alpha_s pull (sigma)"),
        ("valTHZeroOneBJFEWGeV", f"{float(r163_p4['ew_riccati_bj_port']['f_ew_2l_gev']):.1f}", "TH-01 quarantined BJ port f_EW (GeV)"),
        ("valTHZeroOneBJXiEW", f"{float(r163_p4['ew_riccati_bj_port']['xi_ew']):.4f}", "TH-01 quarantined BJ port xi_EW"),
        ("valTHZeroOneBJMTOneGeV", f"{float(r163_p4['ew_riccati_bj_port']['m_t1_gev']):.1f}", "TH-01 quarantined BJ port M_T1 (GeV)"),
        ("valTHZeroOneBJLamDEMeV", f"{float(r163_p4['ew_riccati_bj_port']['lam_de_mev']):.4f}", "TH-01 quarantined BJ port Lambda_DE^(1/4) (meV)"),
        # TH-02 (L0.0.10 / L0.0.10a_NOGO) Universal QFT/GR Master Equations & Structural No-Gos
        ("valTHZeroTwoQTwoNorm", "0.0" if float(r164_p2["block_a"]["q2_sq_norm"]) == 0.0 else _sci(float(r164_p2["block_a"]["q2_sq_norm"]), 2), "TH-02 su(2) BRST ||Q^2||_F"),
        ("valTHZeroTwoQThreeNorm", _sci(float(r164_p2["block_a"]["q3_sq_norm"]), 2), "TH-02 su(3) BRST ||Q^2||_F"),
        ("valTHZeroTwoQBadNorm", f"{float(r164_p2['block_a']['q2_bad_sq_norm']):.3f}", "TH-02 deformed su(3) Jacobi foil ||Q_bad^2||_F"),
        ("valTHZeroTwoPHaarLo", f"{float(r164_p2['block_a']['p_haar_12']):.3f}", "TH-02 SU(2) Haar Simpson order 12"),
        ("valTHZeroTwoPHaarHi", f"{float(r164_p2['block_a']['p_haar_23']):.3f}", "TH-02 SU(2) Haar Simpson order 23"),
        ("valTHZeroTwoHaarErr", _sci(float(r164_p2["block_a"]["haar_errs_3grid"][-1]), 2), "TH-02 SU(2) Haar N=64 error"),
        ("valTHZeroTwoBesselErr", _sci(float(r164_p2["block_a"]["wilson_haar_bessel_err"]), 2), "TH-02 SU(2) Haar vs Bessel I2/I1 err"),
        ("valTHZeroTwoGribovCopies", f"{int(r164_p2['block_a']['gribov_n_copies'])}", "TH-02 S^1 Gribov copy count"),
        ("valTHZeroTwoGribovBiasPct", f"{float(r164_p2['block_a']['gribov_bias_rel']) * 100.0:.1f}", "TH-02 positive-horizon Gribov bias (%)"),
        ("valTHZeroTwoPDispLo", f"{float(r164_p2['block_b']['p_disp_12']):.3f}", "TH-02 Kallen-Lehmann disp order 12"),
        ("valTHZeroTwoPDispHi", f"{float(r164_p2['block_b']['p_disp_23']):.3f}", "TH-02 Kallen-Lehmann disp order 23"),
        ("valTHZeroTwoDispErr", _sci(float(r164_p2["block_b"]["disp_errs_3grid"][-1]), 2), "TH-02 Kallen-Lehmann N=64 error"),
        ("valTHZeroTwoOptErr", _sci(float(r164_p2["block_b"]["max_optical_err"]), 2), "TH-02 optical theorem max residual"),
        ("valTHZeroTwoLSZVal", f"{float(r164_p2['block_b']['lsz_z_exact']):.6f}", "TH-02 LSZ pole residue Z"),
        ("valTHZeroTwoPLSZLo", f"{float(r164_p2['block_b']['p_lsz_12']):.3f}", "TH-02 LSZ FD4 order 12"),
        ("valTHZeroTwoPLSZHi", f"{float(r164_p2['block_b']['p_lsz_23']):.3f}", "TH-02 LSZ FD4 order 23"),
        ("valTHZeroTwoLSZErr", _sci(float(r164_p2["block_b"]["lsz_errs_3grid"][-1]), 2), "TH-02 LSZ FD4 fine error"),
        ("valTHZeroTwoPCSLo", f"{float(r164_p2['block_c']['p_cs_12']):.3f}", "TH-02 Callan-Symanzik RK4 order 12"),
        ("valTHZeroTwoPCSHi", f"{float(r164_p2['block_c']['p_cs_23']):.3f}", "TH-02 Callan-Symanzik RK4 order 23"),
        ("valTHZeroTwoCSDrift", _sci(float(r164_p2["block_c"]["cs_inv_drift_fine"]), 2), "TH-02 Callan-Symanzik invariant drift"),
        ("valTHZeroTwoCMBosonDim", f"{int(r164_p1['cm_bosonic_dim'])}", "TH-02 Coleman-Mandula direct-sum dim"),
        ("valTHZeroTwoMWOneGrowth", f"{float(r164_p2['block_c']['w1_growth_8_64']):.3f}", "TH-02 d=1 W1(64)/W1(8) growth"),
        ("valTHZeroTwoMWOneErr", _sci(float(r164_p2["block_c"]["w1_max_err"]), 2), "TH-02 d=1 exact formula max err"),
        ("valTHZeroTwoMWTwoSlope", f"{float(r164_p2['block_c']['w2_slope_32_64']):.6f}", "TH-02 d=2 log slope 32->64"),
        ("valTHZeroTwoMWTwoRelErr", _sci(float(r164_p2["block_c"]["w2_slope_rel_err"]), 2), "TH-02 d=2 log slope rel err vs 1/(2pi)"),
        ("valTHZeroTwoMWTwoRatio", f"{float(r164_p2['block_c']['m2_order_ratio_64_vs_8']):.4f}", "TH-02 d=2 M2(64)/M2(8) suppression"),
        ("valTHZeroTwoMWThreeExtrap", f"{float(r164_p2['block_c']['w3_extrap']):.6f}", "TH-02 d=3 1/L-extrapolated variance"),
        ("valTHZeroTwoMWThreeRef", f"{float(r164_p2['block_c']['w3_watson_ref']):.6f}", "TH-02 3D SC Watson constant"),
        ("valTHZeroTwoMWThreeErr", _sci(float(r164_p2["block_c"]["w3_extrap_err"]), 2), "TH-02 d=3 extrapolated Watson err"),
        ("valTHZeroTwoPMWThreeLo", f"{float(r164_p2['block_c']['p_mw3_12']):.4f}", "TH-02 d=3 1/L order 12"),
        ("valTHZeroTwoPMWThreeHi", f"{float(r164_p2['block_c']['p_mw3_23']):.4f}", "TH-02 d=3 1/L order 23"),
        ("valTHZeroTwoMWThreeOrder", f"{float(r164_p2['block_c']['m3_order_inf']):.4f}", "TH-02 d=3 M3(inf) order parameter"),
        ("valTHZeroTwoLEPPredNb", f"{float(r164_p4['lep_z_peak_unitarity']['sigma_pred_nb']):.4f}", "TH-02 quarantined LEP Z-peak sigma pred (nb)"),
        ("valTHZeroTwoLEPPull", f"{float(r164_p4['lep_z_peak_unitarity']['pull_sigma']):+.2f}", "TH-02 quarantined LEP Z-peak pull (sigma)"),
        ("valTHZeroTwoLEPFoilPull", f"{float(r164_p4['lep_z_peak_unitarity']['nonunit_foil_pull_sigma']):+.1f}", "TH-02 quarantined non-unitary 1.5x width foil pull"),
        ("valTHZeroTwoMBPredGeV", f"{float(r164_p4['qcd_2l_callan_symanzik_mb']['mb_mz_pred_gev']):.4f}", "TH-02 quarantined 2L QCD m_b(M_Z) (GeV)"),
        ("valTHZeroTwoMBPull", f"{float(r164_p4['qcd_2l_callan_symanzik_mb']['pull_sigma']):+.2f}", "TH-02 quarantined m_b(M_Z) pull (sigma)"),
        ("valTHZeroTwoMBFoilPull", f"{float(r164_p4['qcd_2l_callan_symanzik_mb']['frozen_foil_pull_sigma']):+.3f}", "TH-02 quarantined frozen gamma_m=0 m_b pull"),
        ("valTHZeroTwoFTwoMeV", f"{float(r164_p4['weinberg_witten_spectrum']['f2_1270_mev']):.1f}", "TH-02 quarantined f2(1270) mass (MeV)"),
    ]

    lines = [
        "% Auto-generated by the VPFT Treatise exporter (scripts/export_treatise_artifacts) -- DO NOT HAND-EDIT",
        "% Single source of truth: L6.0.4, L8.1.24-L8.1.29, formal/VPFTCore.lean, and vpft_nogo_ledger.md",
        "% Zero manual numeric literals; zero forbidden pre-appendix substrings.",
        "",
    ]
    for name, val, comment in macros:
        if not name.isalpha() or not name.isascii():
            raise RuntimeError(f"Macro name must be pure ASCII letters (zero digits): {name}")
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}% {comment}")
    text = "\n".join(lines) + "\n"
    if re.search(r"\.py\b", text):
        raise RuntimeError("Refusing to emit literal '.py' in generated_canonical_values.tex")
    return text


def _clean_external_node_title(raw: str) -> str:
    """Strip internal development sprint codes from Appendix O display titles without altering YAML."""
    t = raw
    # Specific prefix / phrase rewrites
    phrase_swaps = [
        ("Explicit CONDITIONAL_EFT Quarantine Child for ", "Governed EFT & SI-Anchored Empirical Confrontation: "),
        ("Graduated Campaign M3 (CONDITIONAL_EFT, Closing 100% of TIER_M_EFT & L8_Cosmology): ",
         "Governed EFT Cosmology Closure: "),
        ("Dual Pathway A/B No-Go", "Dual UV-Constitutive No-Go"),
        ("Pathway C Closure: ", ""),
        ("Dual Pathway C No-Go", "Dual Heat-Kernel / Coframe No-Go"),
        ("Pathway D Closure: ", ""),
        ("Pathway D No-Go", "Composite SU(4)_c No-Go"),
        ("Pathway E Closure: ", ""),
        ("Pathway E No-Go", "Spectral-Zeta No-Go"),
        ("Tier-3 ", "Multi-Node HPC "),
        ("Tier 3 ", "Multi-Node HPC "),
        ("Wave-C ", ""),
        ("Wave C ", ""),
        ("Track-1 ", ""),
        ("Pillar-4 ", "SI-anchored "),
        ("Pillar 4 ", "SI-anchored "),
        ("Pillar-2 ", "dimensionless "),
        ("Bucket-1 ", "Uniqueness "),
        ("Bucket-2 ", "Rival "),
        ("Bucket 1 ", "Uniqueness "),
        ("Bucket 2 ", "Rival "),
        ("Bucket-3 ", "Extended "),
        ("VPFT 5.32.0", "VPFT"),
        ("TIER_M_EFT", "governed EFT"),
        ("R50->R62->R100 ", "Historical "),
        ("Coupled Round-57 ", "Coupled "),
    ]
    for old, new in phrase_swaps:
        t = t.replace(old, new)

    # Strip graduated campaign prefixes (e.g. "Graduated Campaign Z4: ", "Campaign M1 Closure: ")
    t = re.sub(r"^(?:Graduated\s+)?Campaign\s+[ZM]\d+(?:\s+Closure)?\s*:\s*", "", t)
    t = re.sub(r"\b(?:Graduated\s+)?Campaign\s+[ZM]\d+(?:\s+Closure)?\b\s*:?\s*", "", t)
    t = re.sub(r"\bRound[- ]?\d+\b\s*", "", t)
    t = re.sub(r"\bR\d{2,3}(?:->R\d{2,3})*\b\s*", "", t)

    # Leading sprint tags like "UV-01 Closure: ", "DC-03: ", "FP-06 No-Go: ", "Frontier F-06 Closure: ", "F-13a-1 Closure: "
    t = re.sub(
        r"^(?:Frontier\s+)?(?:Dual\s+)?(?:U-(?:0[1-9]|1[0-5])[ab]?|DC-0[1-5]|FP-(?:0[1-9]|10)|"
        r"UV-0[1-7]|F-(?:0[1-9]|1[0-2])|F-13a(?:-[123])?|TH-0[12]|Pathways?\s+[A-E](?:[/–-][A-E])?)"
        r"(?:\s*\+\s*U-(?:0[1-9]|1[0-5])[ab]?)?"
        r"(?:\s+(?:Closure|No-Go|Dual\s+No-Go))?\s*:\s*",
        lambda m: "No-Go: " if "No-Go" in m.group(0) else "",
        t,
    )
    # "Dual UV-07 No-Go (NG-IV.211a/b): " -> "Dual No-Go (NG-IV.211a/b): "
    t = re.sub(
        r"\b(?:Dual\s+)?(?:UV-0[1-7]|U-(?:0[1-9]|1[0-5])[ab]?|DC-0[1-5]|FP-(?:0[1-9]|10)|"
        r"F-(?:0[1-9]|1[0-2])|F-13a(?:-[123])?|TH-0[12])\s+(?:Dual\s+)?No-Go",
        lambda m: "Dual No-Go" if "Dual" in m.group(0) else "No-Go",
        t,
    )
    # Remaining inline sprint tokens in titles (e.g., "U-15 Constancy", "DC-01 eta_B", "Pathways D/E")
    t = re.sub(
        r"\b(?:U-(?:0[1-9]|1[0-5])[ab]?|DC-0[1-5]|FP-(?:0[1-9]|10)|UV-0[1-7]|"
        r"F-(?:0[1-9]|1[0-2])|F-13a(?:-[123])?|TH-0[12])\s+",
        "",
        t,
    )
    t = re.sub(
        r"\s*\((?:U-(?:0[1-9]|1[0-5])[ab]?|DC-0[1-5]|FP-(?:0[1-9]|10)|UV-0[1-7]|"
        r"F-(?:0[1-9]|1[0-2])|F-13a(?:-[123])?|TH-0[12]|CONDITIONAL_EFT)\)",
        "",
        t,
    )
    t = re.sub(
        r"\b(?:U-(?:0[1-9]|1[0-5])[ab]?|DC-0[1-5]|FP-(?:0[1-9]|10)|UV-0[1-7]|"
        r"F-(?:0[1-9]|1[0-2])|F-13a(?:-[123])?|TH-0[12]|CONDITIONAL_EFT)\b",
        "",
        t,
    )
    t = re.sub(r"\bPathways?\s+[A-E](?:[/–-][A-E])?\b", "", t)
    t = re.sub(r"\s*\bTier[- ]?[12]\b", "", t)
    t = re.sub(r"\s*,\s*,", ",", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    t = re.sub(r"\(\s*\)", "", t).strip()
    t = re.sub(r"\(\s+", "(", t)
    t = re.sub(r"\s+\)", ")", t)
    t = re.sub(r"\s+([,:;])", r"\1", t)
    t = re.sub(r"^\s*[:;,]\s*", "", t)
    return t


def _compute_appO_tex(
    project_root: Path,
    dag,
    eval_map,
    chapter_partition: Dict[str, List[str]],
) -> str:
    """Auto-generate standalone Appendix O covering all active nodes and extended obstruction archive."""
    lean_lines, lean_axioms, lean_max_sec = _build_lean_line_map(project_root / "formal" / "VPFTCore.lean")
    nogo_txt = (project_root / "docs" / "vpft_nogo_ledger.md").read_text(encoding="utf-8")
    nogo_tags = sorted(set(re.findall(r"\bNG-[A-Z]+\.\d+[a-z]*\b", nogo_txt)))
    manifest_files = sorted(
        p.name for p in (project_root / "scripts" / "colab" / "manifests").glob("*_summary.json")
    )

    test_nums = [
        int(m.group(1))
        for p in (project_root / "tests").glob("test_*.py")
        if (m := re.match(r"test_(\d+)_", p.name))
    ]
    max_test_num = max(test_nums) if test_nums else 0

    lines: List[str] = [
        "% Auto-generated by the VPFT Treatise exporter -- DO NOT HAND-EDIT",
        r"\chapter{Complete Proof DAG Concordance \& Extended Obstruction Archive}\label{app:O}",
        "",
        r"\noindent\emph{This appendix is deterministically auto-generated directly from the "
        r"formal VPFT dependency graph, \texttt{formal/VPFTCore.lean}, and the public No-Go ledger. "
        r"Do not edit by hand.}",
        "",
        r"\section{Summary Statistics \& Active Fundamental Spine}",
        r"\begin{table}[htbp]",
        r"\centering\small",
        r"\caption{Live formal dependency graph, Lean~4, and No-Go Ledger counts for this standalone volume.}",
        r"\begin{tabular}{@{}lc@{}}",
        r"\toprule",
        r"\textbf{Metric} & \textbf{Live Count} \\",
        r"\midrule",
        r"Total dependency graph nodes (\texttt{L0}--\texttt{L8} + extended) & \valDagTotalNodes{} \\",
        r"Active non-exploratory fundamental nodes (indexed below) & \valDagActiveNodes{} \\",
        r"\quad \texttt{CERTIFIED\_BU} (pure bottom-up derivations) & \valDagCertifiedBUNodes{} \\",
        r"\quad \texttt{IMPORT\_VALID\_BU} (hypothesis-verified import contracts) & \valDagImportBUNodes{} \\",
        r"\quad \texttt{NOGO\_MILESTONE} (proved obstruction walls) & \valDagNoGoNodes{} \\",
        r"\quad Governed EFT (\texttt{CONDITIONAL\_EFT} + \texttt{IMPORT\_VALID\_EFT}) & \valDagGovEFTNodes{} \\",
        r"Quarantined \texttt{EXPLORATORY} sandbox nodes (excluded from Treatise) & \valDagExploratoryNodes{} \\",
        r"Core Lean~4 \texttt{\#print axioms} targets (\S1--\S\valLeanMaxSection{}) & \valLeanAxiomTargets{} \\",
        r"Indexed \texttt{NG-*} tags in \texttt{docs/vpft\_\allowbreak{}nogo\_\allowbreak{}ledger.md} & \valNoGoTotalTags{} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
        r"\noindent\emph{UV/IR cutoff regime separation:} Because this standalone treatise treats both "
        r"continuum covariant effective field theory (taking the lattice spacing $d_K \to 0$) and "
        r"discrete cellular ultraviolet physics (holding a finite physical UV cutoff $d_K > 0$), "
        r"no theorem silently mixes the two limits. Each proposition's dependency cone is verified "
        r"for cutoff-regime consistency, and Chapters~7 and~9 display explicit section-level fences "
        r"separating continuum-limit statements from finite-$d_K$ cellular derivations.",
        "",
        r"\subsection{Complete \valDagActiveNodes{}-Node Active Proof DAG Concordance}",
        r"\noindent All \textbf{\valDagActiveNodes{}} active fundamental nodes are partitioned disjointly across "
        r"Chapters~1--14 (paired 1:1 with Appendices~A--N). Each row provides a permanent internal anchor "
        r"and clickable GitHub links to its primary Python verifier (\textsf{Py}), automated verification suite (\textsf{Test}), "
        r"and Core Lean~4 declaration line (\textsf{Lean}).",
        "",
        r"{\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{4.0cm}>{\centering\arraybackslash}p{1.35cm}>{\raggedright\arraybackslash}p{2.55cm}>{\raggedright\arraybackslash}p{4.65cm}>{\raggedright\arraybackslash}p{2.5cm}@{}}",
        r"\caption{Machine-generated concordance of all \valDagActiveNodes{} active fundamental VPFT Proof DAG nodes.}\label{tab:appO-dag-concordance}\\",
        r"\toprule",
        r"\textbf{DAG Node ID} & \textbf{Ch./App.} & \textbf{Status} & \textbf{Title} & \textbf{Verification} \\",
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{5}{@{}l}{\emph{(Continued from previous page)}}\\ \toprule",
        r"\textbf{DAG Node ID} & \textbf{Ch./App.} & \textbf{Status} & \textbf{Title} & \textbf{Verification} \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]

    topo_rank = {nid: idx for idx, nid in enumerate(dag.topological_order())}
    for k in range(1, 15):
        ckey = f"Ch. {k}"
        app_ltr, ch_title = CHAPTER_META[ckey]
        nlist = sorted(chapter_partition[ckey], key=lambda n: topo_rank[n])
        lines.append(
            rf"\multicolumn{{5}}{{@{{}}l}}{{\textbf{{{ckey} / App.~{app_ltr} ({len(nlist)} nodes):}} "
            rf"\emph{{{ch_title}}}}} \\ \midrule"
        )
        for nid in nlist:
            comp = eval_map[nid]
            node = dag.nodes[nid]
            lbl = f"dag:{_sanitize_label(nid)}"
            cleaned_title = _clean_external_node_title(str(node.get("title") or ""))
            title_tex = _tex_escape(cleaned_title).replace(r"\_", r"\_\allowbreak{}")
            ver = node.get("verification") or {}
            pills: List[str] = []
            pytest_refs = ver.get("pytest_refs") or []
            if pytest_refs:
                first_ref = str(pytest_refs[0])
                test_file = first_ref.split("::", 1)[0]
                if not test_file.startswith("tests/"):
                    test_file = f"tests/{test_file}"
                py_mod = _resolve_verifier_module_from_test(project_root, test_file)
                if py_mod:
                    py_stem = py_mod[:-3]
                    pills.append(rf"\ghPy{{{py_stem}}}")
                test_stem = test_file[:-3] if test_file.endswith(".py") else test_file
                pills.append(rf"\ghTest{{{test_stem}}}")
            lean_ref = ver.get("lean_ref")
            if lean_ref and not str(lean_ref).startswith("planned:"):
                ref_str = str(lean_ref)
                if "::" in ref_str:
                    _, decl = ref_str.split("::", 1)
                    lno = lean_lines.get(decl)
                    if lno:
                        pills.append(rf"\ghLean{{{lno}}}{{L{lno}}}")
                    else:
                        pills.append(r"\ghDoc{formal/VPFTCore.lean}{Lean}")
                else:
                    pills.append(r"\ghDoc{formal/VPFTCore.lean}{Lean}")
            pill_str = " ".join(pills) if pills else r"---"
            stat_short = _tex_escape(comp.effective_status.replace("_MILESTONE", ""))
            lines.append(
                rf"\phantomsection\label{{{lbl}}}\texttt{{{_tex_escape_breakable_id(nid)}}} & "
                rf"\hyperref[ch:{k:02d}]{{{k}}}/\hyperref[app:{app_ltr}]{{{app_ltr}}} & "
                rf"\texttt{{{stat_short}}} & {title_tex} & {pill_str} \\"
            )
        if k < 14:
            lines.append(r"\midrule")

    lines.extend([r"\end{longtable}", r"}", ""])

    # Section O.2 — 1-Page Extended Obstruction Archive & Reproducibility Pointer
    lines.extend(
        [
            r"\clearpage",
            r"\section{Extended Obstruction Archive \& Reproducibility Pointer}",
            r"\label{sec:appO-bucket3}",
            r"\begin{vpftboundary}[Two-Tier Obstruction Filter \& Public Verification Archive]",
            r"Across the development of VPFT, \textbf{\valNoGoTotalTags{}} indexed \texttt{NG-*} obstruction tags "
            r"and \textbf{\valDagNoGoNodes{}} first-class \texttt{NOGO\_\allowbreak{}MILESTONE} nodes were logged. "
            r"Following the Two-Tier Obstruction Filter, only \textbf{Uniqueness} obstructions (proof-required eliminations) "
            r"and \textbf{Rival / Boundary} obstructions (flagship alternative-theory and physical-regime exclusions) appear in full inside "
            r"Chapters~1--14 and Appendices~A--N. All extended development guards, retired parameter "
            r"iterations, numerical regression checks, and witness-mutation tests remain permanently auditable in the "
            r"repository archive rather than expanding this volume.",
            r"\end{vpftboundary}",
            "",
            r"\begin{itemize}",
            r"  \item \textbf{Complete No-Go Ledger (\valNoGoTotalTags{} \texttt{NG-*} tags):} "
            r"\ghDoc{docs/vpft_nogo_ledger.md}{docs/\allowbreak{}vpft\_\allowbreak{}nogo\_\allowbreak{}ledger.md} on GitHub.",
            r"  \item \textbf{Core Lean~4 Formal Proof File (\valLeanAxiomTargets{} \texttt{\#print axioms} targets, \S1--\S\valLeanMaxSection{}):} "
            r"\ghDoc{formal/VPFTCore.lean}{formal/\allowbreak{}VPFTCore.lean}.",
            rf"  \item \textbf{{Automated Verification Suites (\texttt{{test\_00}}--\texttt{{test\_{max_test_num}}}):}} "
            r"\vpftRepoTestsLink{\texttt{tests/}} on GitHub.",
            r"  \item \textbf{GPU SHA-256 Provenance Manifests (\valColabManifestsCount{} Multi-Grid Lattice Gauge, Nuclear, Compact-Object, \& Cosmological Campaigns):}",
            r"    \begin{itemize}",
        ]
    )
    for mf in manifest_files:
        mf_disp = _tex_escape(mf).replace(r"\_", r"\_\allowbreak{}")
        lines.append(
            rf"      \item \ghDoc{{scripts/colab/manifests/{mf}}}{{{mf_disp}}}"
        )
    lines.extend(
        [
            r"    \end{itemize}",
            r"  \item \textbf{Public Codebase:} All reproducible verification scripts, formal proofs, "
            r"and provenance manifests are archived in the open-source repository "
            r"\vpftRepoHomeLink{\texttt{\vpftRepoSlugBreak}}.",
            r"\end{itemize}",
            "",
        ]
    )
    return "\n".join(lines)


def _export_or_check(project_root: Path, check_only: bool) -> int:
    pde = _load_dag_module(project_root)
    dag = pde.ProofDAG.load_workspace_dag(project_root)
    eval_map = dag.evaluate_all()

    topo = dag.topological_order()
    ordered_active_ids = [nid for nid in topo if eval_map[nid].effective_status != "EXPLORATORY"]
    if len(dag.nodes) != 466:
        raise AssertionError(f"Expected 466 total DAG nodes, found {len(dag.nodes)}")
    if len(ordered_active_ids) != 416:
        raise AssertionError(f"Expected 416 active non-exploratory nodes, found {len(ordered_active_ids)}")

    chapter_partition: Dict[str, List[str]] = {f"Ch. {k}": [] for k in range(1, 15)}
    for nid in ordered_active_ids:
        ckey = _classify_node_chapter(nid)
        chapter_partition[ckey].append(nid)

    # Assert exact disjoint partition
    seen = [nid for k in range(1, 15) for nid in chapter_partition[f"Ch. {k}"]]
    if len(seen) != 416 or set(seen) != set(ordered_active_ids):
        raise AssertionError("Chapter partition does not form a disjoint union of all 416 active nodes!")
    for k in range(1, 15):
        if not chapter_partition[f"Ch. {k}"]:
            raise AssertionError(f"Ch. {k} is empty!")

    slices_path = project_root / "proof_graph" / "publications" / "publication_slices.yaml"
    values_path = project_root / "theory" / "treatise" / "generated_canonical_values.tex"
    appO_path = project_root / "theory" / "treatise" / "appendices" / "appO.tex"

    new_slices_txt = _update_publication_slices_yaml(
        slices_path,
        _render_treatise_slice_yaml(dag, chapter_partition, ordered_active_ids),
    )
    new_values_txt = _compute_canonical_values_tex(project_root, dag, eval_map)
    new_appO_txt = _compute_appO_tex(project_root, dag, eval_map, chapter_partition)

    targets = [
        (slices_path, new_slices_txt),
        (values_path, new_values_txt),
        (appO_path, new_appO_txt),
    ]

    if check_only:
        drifts: List[str] = []
        for path, expected in targets:
            if not path.is_file():
                drifts.append(f"MISSING: {path.relative_to(project_root)}")
            elif path.read_text(encoding="utf-8") != expected:
                drifts.append(f"DRIFT:   {path.relative_to(project_root)}")
        if drifts:
            print("Treatise exporter --check FAILED:", file=sys.stderr)
            for d in drifts:
                print(f"  {d}", file=sys.stderr)
            return 1
        print(
            "Treatise exporter --check PASS: "
            f"{len(ordered_active_ids)} active nodes across 14 chapters; zero drift."
        )
        return 0

    for path, content in targets:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    summary = ", ".join(f"{k}={len(chapter_partition[k])}" for k in (f"Ch. {i}" for i in range(1, 15)))
    print(f"Exported Treatise artifacts ({len(ordered_active_ids)} nodes): {summary}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic VPFT Illustrated Treatise exporter.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="Write/regenerate Treatise_Master slice, canonical values, and Appendix O.")
    group.add_argument("--check", action="store_true", help="Verify zero drift against generated artifacts (exit 1 on drift).")
    args = parser.parse_args(argv)
    project_root = Path(__file__).resolve().parents[1]
    return _export_or_check(project_root, check_only=bool(args.check))


if __name__ == "__main__":
    raise SystemExit(main())
