"""Tests for Pillar 44: VPFT Proof Dependency DAG Engine (Schema v1.1 + v1.2 Decoupled Complete-Theory DAG), YAML 1.2 Parser, Governance Gates, Exporters & Workspace Coupling."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

from pft5.proof_dag_engine import (
    CERTIFIED_BU_STATUSES,
    STARTER_REGISTRY,
    STANDALONE_CLOSURE_PAPERS,
    ProofDAG,
    _stdlib_dump_yaml,
    _stdlib_load_yaml,
    main as dag_cli_main,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_starter_dag() -> ProofDAG:
    return ProofDAG(copy.deepcopy(STARTER_REGISTRY))


# --- 1. Pure-Stdlib YAML 1.2 Round-Trip & Syntax Tests -----------------------

def test_stdlib_yaml_roundtrip_and_multiline_syntax() -> None:
    """Pure-stdlib YAML 1.2 loader/dumper must round-trip STARTER_REGISTRY losslessly."""
    dumped = _stdlib_dump_yaml(STARTER_REGISTRY)
    loaded = _stdlib_load_yaml(dumped)
    assert loaded == STARTER_REGISTRY

    sample_yaml = """
# Top-level comment
schema_version: "1.1"
flag: true
nothing: null
ratio: -0.125
inline_list: [A, B, "C: D"] # trailing comment
inline_map: {a: 1, b: false, c: [x, y]}
nodes:
  - id: N.1
    statement: >
      First line of prose
      folded with second line.
    literal_note: |-
      Line one
      Line two
    depends_on: []
"""
    parsed = _stdlib_load_yaml(sample_yaml)
    assert parsed["schema_version"] == "1.1"
    assert parsed["flag"] is True
    assert parsed["nothing"] is None
    assert abs(parsed["ratio"] - (-0.125)) < 1e-15
    assert parsed["inline_list"] == ["A", "B", "C: D"]
    assert parsed["inline_map"] == {"a": 1, "b": False, "c": ["x", "y"]}
    assert parsed["nodes"][0]["statement"] == "First line of prose folded with second line.\n"
    assert parsed["nodes"][0]["literal_note"] == "Line one\nLine two"


# --- 2. Starter Registry Positive Certification Tests ------------------------

def test_starter_registry_passes_all_v1_0_and_v1_1_gates() -> None:
    """The repaired VPFT starter registry must pass every gate across all paper scopes."""
    dag = _make_starter_dag()
    assert dag.audit_all_gates() == []
    for scope in ("Paper1", "Paper3", "PaperI_EFT", "Paper4"):
        assert (
            dag.audit_all_gates(
                paper_scope=scope,
                check_scope_closure=(scope in STANDALONE_CLOSURE_PAPERS),
            )
            == []
        ), f"Failed scope {scope}"


def test_transitive_status_propagation_fixes_historical_mislabellings() -> None:
    """Verify exact automatic classification of BU, Import-BU, EFT, Import-EFT, and Open nodes."""
    dag = _make_starter_dag()
    res = dag.evaluate_all()

    assert res["L0.2.1"].effective_status == "CERTIFIED_BU"
    assert res["L1.2.1"].effective_status == "CERTIFIED_BU"
    assert res["L2.2.1"].effective_status == "CERTIFIED_BU"
    assert res["L4.2.1"].effective_status == "CERTIFIED_BU"
    assert res["L4.2.2"].effective_status == "CERTIFIED_BU"

    assert res["IMP.DEC.MAXWELL"].effective_status == "IMPORT_VALID_BU"
    assert res["IMP.GR.LOVELOCK_WEITZENBOCK"].effective_status == "IMPORT_VALID_EFT"
    assert res["IMP.QED.1LOOP"].effective_status == "IMPORT_VALID_EFT"

    # L7.3.1 MUST automatically propagate as CONDITIONAL_EFT
    assert res["L7.3.1"].effective_status == "CONDITIONAL_EFT"
    assert "L3.2.0_EFT" in res["L7.3.1"].eft_ancestors
    assert "L4.3.1_EFT" in res["L7.3.1"].eft_ancestors

    assert res["L6.2.1_DIRAC_HOPF_REWRITE"].is_rewriting is True
    assert res["L6.2.1_DIRAC_HOPF_REWRITE"].effective_status == "CONDITIONAL_EFT"

    assert res["L4.4.9_OPEN_BOOST_CPS"].effective_status == "OPEN_READY"
    assert res["L3.2.9_OPEN_NS_SKYRME"].effective_status == "OPEN_BLOCKED"


def test_critical_path_leverage_identifies_top_bottleneck() -> None:
    """L4.4.9_OPEN_BOOST_CPS retires 4D boost/cutoff EFT postulates and leads leverage."""
    dag = _make_starter_dag()
    ranked = dag.critical_path_leverage()
    assert len(ranked) > 0
    top_id, top_count, impacted = ranked[0]
    assert top_id == "L4.4.9_OPEN_BOOST_CPS"
    assert top_count >= 8
    assert "L4.3.2" in impacted
    assert "IMP.QED.1LOOP" in impacted

    trans_ranked = dict((nid, cnt) for nid, cnt, _ in dag.critical_path_leverage(include_transitive_retirements=True))
    direct_ranked = dict((nid, cnt) for nid, cnt, _ in ranked)
    assert trans_ranked["L2.2.9_OPEN_KPORT"] > direct_ranked["L2.2.9_OPEN_KPORT"]


def test_exporters_slice_narrative_and_deterministic_freeze_hash() -> None:
    """Verify Mermaid, DOT, BU slicer, split scorecard, narrative zero-forward-refs, LaTeX, and SHA-256."""
    dag = _make_starter_dag()
    res = dag.evaluate_all()

    mmd = dag.export_mermaid(paper_scope="Paper1")
    assert "flowchart TD" in mmd
    assert "IMP_DEC_MAXWELL" in mmd

    dot = dag.export_dot(paper_scope="Paper1")
    assert "digraph VPFT_Proof_DAG" in dot and '"IMP.DEC.MAXWELL"' in dot

    bu_slice = dag.slice_certified_bu_subgraph(paper_scope="Paper1")
    assert "IMP.DEC.MAXWELL" in bu_slice["node_ids"]
    assert "L4.1.1" not in bu_slice["node_ids"]
    for nid in bu_slice["node_ids"]:
        assert res[nid].effective_status in (CERTIFIED_BU_STATUSES | {"NOGO_MILESTONE"})

    scorecard = dag.export_split_scorecard_markdown(paper_scope="PaperI_EFT")
    assert "Table A — Native VPFT Derivations & Predictions" in scorecard
    assert "Table B — EFT Non-Contamination Checks" in scorecard
    assert "Table C — Inherited Continuum Baselines" in scorecard
    assert "IMP.QED.1LOOP" in scorecard.split("Table C")[1]
    assert "L6.4.2_CORE_BOUND_CHECK" in scorecard.split("Table B")[1].split("Table C")[0]

    planks = dag.export_narrative_planks(paper_scope="PaperI_EFT")
    ids_in_order = [p["id"] for p in planks]
    assert ids_in_order.index("L5.2.0_NOGO_GP_FLAT") < ids_in_order.index("L5.2.3_TVOR_CHI_ZERO")
    assert ids_in_order.index("L1.2.0_NOGO") < ids_in_order.index("L1.2.1")
    qed_plank = next(p for p in planks if p["id"] == "IMP.QED.1LOOP")
    assert "Schwinger" in qed_plank["permission_prose"]

    md_nar = dag.export_narrative_markdown(paper_scope="PaperI_EFT")
    assert "PASS (0 forward references)" in md_nar

    tex = dag.export_latex_paper3_table(paper_scope="Paper1")
    assert r"\begin{longtable}" in tex and r"IMP.DEC.MAXWELL" in tex

    m1 = dag.export_freeze_manifest("Paper1")
    m2 = dag.export_freeze_manifest("Paper1")
    assert m1["gates_passed"] is True
    assert m1["sha256"] == m2["sha256"] and len(m1["sha256"]) == 64

    # Targeted pytest selection & CLI --tests-for / --audit-json flags
    targets = dag.impacted_pytest_targets(["L0.4.1"])
    assert "tests/test_40_static_plenum_weyl_and_reformation.py" in targets
    assert "tests/test_07_coframe_spin2_gate.py" in targets
    assert "tests/test_44_proof_dag_audit.py" in targets
    assert "tests/test_02_spinar_kelvin_foam.py" not in targets
    assert "tests/test_14_lattice_selection.py" not in targets

    retired_targets = dag.impacted_pytest_targets(["L0.4.9_OPEN"])
    assert "tests/test_35_unified_cross_sector_closures.py" in retired_targets
    assert "tests/test_40_static_plenum_weyl_and_reformation.py" in retired_targets

    assert dag_cli_main(["--starter", "--audit-json"]) == 0
    assert dag_cli_main(["--starter", "--tests-for", "L0.4.1"]) == 0


# --- 3. Adversarial Negative Gate Tests --------------------------------------

def test_gate0a_catches_logical_cycle_l0_2_to_l4_1() -> None:
    reg = copy.deepcopy(STARTER_REGISTRY)
    next(n for n in reg["nodes"] if n["id"] == "L0.2.1")["depends_on"].append("L4.1.1")
    next(n for n in reg["nodes"] if n["id"] == "L1.1.1")["depends_on"].append("L0.2.1")
    errs = ProofDAG(reg).audit_all_gates()
    assert any("[GATE0A]" in e and "Logical cycle" in e for e in errs)


def test_gate0d_and_gate1_catch_stale_retirement_and_semantic_misclassification() -> None:
    reg = copy.deepcopy(STARTER_REGISTRY)
    eft_node = next(n for n in reg["nodes"] if n["id"] == "L0.4.0_EFT")
    eft_node["retired_by"] = ["L0.2.1"]  # closed node, not INCOMPLETE
    eft_node["claim_class"] = "NATIVE_DERIVATION"
    hybrid = next(n for n in reg["nodes"] if n["id"] == "L0.2.1")
    hybrid["local_status"] = "PASS_ANALYTIC_AND_NUMERIC"
    errs = ProofDAG(reg).audit_all_gates()
    assert any("[GATE0D]" in e and "expected INCOMPLETE" in e for e in errs)
    assert any("[GATE1]" in e and "NATIVE_DERIVATION" in e for e in errs)
    assert any("[GATE7]" in e and "PASS_ANALYTIC_AND_NUMERIC" in e for e in errs)


def test_gate2_and_gate4_catch_unlicensed_uehling_import_without_psi_d() -> None:
    reg = copy.deepcopy(STARTER_REGISTRY)
    del reg["master_action_inventory"]["PaperI_EFT"]["fields"]["Psi_D"]
    dag = ProofDAG(reg)
    res = dag.evaluate_all()
    assert res["IMP.QED.1LOOP"].effective_status == "IMPORT_BREACHED"
    errs = dag.audit_all_gates(paper_scope="PaperI_EFT")
    assert any("[GATE4]" in e and "Psi_D" in e for e in errs)
    assert any("[GATE0B]" in e and "IMPORT_BREACHED" in e for e in errs)


def test_gate2_catches_gp_flat_band_hypothesis_breach() -> None:
    reg = copy.deepcopy(STARTER_REGISTRY)
    h3 = next(n for n in reg["nodes"] if n["id"] == "L5.2.3_TVOR_CHI_ZERO")
    h3["local_status"] = "INCOMPLETE"
    h3["acceptance_criteria"] = "Eliminate 12 spurious flat bands on G_P."
    dag = ProofDAG(reg)
    assert dag.evaluate_all()["IMP.DEC.MAXWELL"].effective_status == "IMPORT_BREACHED"
    errs = dag.audit_all_gates(paper_scope="Paper1")
    assert any("[GATE2]" in e and "IMPORT_BREACHED" in e for e in errs)


def test_gate3_catches_credit_laundering_and_disguised_rewriting() -> None:
    reg = copy.deepcopy(STARTER_REGISTRY)
    lamb = next(n for n in reg["nodes"] if n["id"] == "L6.4.2_CORE_BOUND_CHECK")
    lamb["claim_class"] = "NATIVE_DERIVATION"
    lamb.pop("novelty_delta", None)
    rew = next(n for n in reg["nodes"] if n["id"] == "L6.2.1_DIRAC_HOPF_REWRITE")
    rew["claim_class"] = "NATIVE_DERIVATION"
    errs = ProofDAG(reg).audit_all_gates(paper_scope="PaperI_EFT")
    assert any("[GATE3]" in e and "L6.4.2_CORE_BOUND_CHECK" in e for e in errs)
    assert any("[GATE3]" in e and "REWRITING_EQUIVALENCE" in e for e in errs)


def test_gate4_and_gate5_catch_retired_dilaton_and_symbol_alias_drift() -> None:
    reg = copy.deepcopy(STARTER_REGISTRY)
    sol = next(n for n in reg["nodes"] if n["id"] == "L3.2.2_NO_FIFTH_FORCE")
    sol["action_fields_used"].append("sigma_dilaton")
    qnode = next(n for n in reg["nodes"] if n["id"] == "L5.1.1")
    qnode["statement"] += " Computed via eta_em_linear_horn_tilt."
    errs = ProofDAG(reg).audit_all_gates(paper_scope="PaperI_EFT")
    assert any("[GATE4]" in e and "sigma_dilaton" in e for e in errs)
    assert any("[GATE5]" in e and "eta_em_linear_horn_tilt" in e for e in errs)


def test_gate6_catches_cutoff_double_counting_and_dimensional_mismatch() -> None:
    reg = copy.deepcopy(STARTER_REGISTRY)
    reg["nodes"].extend(
        [
            {
                "id": "L9.9.9_BAD_DOUBLE_CUTOFF",
                "wbs_path": ["L9_Test", "Bad_Cutoff"],
                "title": "Illegal mix of d_K -> 0 covariant EFT and finite d_K UV cutoff",
                "statement": "Attempts to use covariant QED loops alongside finite Planck cutoff.",
                "local_status": "PASS_ANALYTIC",
                "claim_class": "NON_CONTAMINATION_CHECK",
                "depends_on": ["L6.4.0_EFT_COV_RENORM", "L4.4.0_EFT"],
                "target_papers": ["Paper4"],
                "manuscript_ref": "Synthetic Test",
                "verification": {"pytest_refs": ["synthetic"], "lean_ref": None},
            },
            {
                "id": "L6.9.1_3D_FB_FORM_FACTOR",
                "wbs_path": ["L6_Quantum_QED", "Test_3D_FormFactor"],
                "title": "Static 3D spatial soliton form factor F_B(|q|)",
                "statement": "3D Fourier transform of static baryon density B_0(r).",
                "local_status": "PASS_ANALYTIC",
                "claim_class": "NATIVE_DERIVATION",
                "depends_on": ["L3.2.0_EFT"],
                "validity_regime": {"spacetime_dim": "3D_spatial", "cutoff_mode": "dK_to_0_covariant_EFT"},
                "target_papers": ["PaperI_EFT"],
                "manuscript_ref": "Eq. (11.6)",
                "verification": {"pytest_refs": ["synthetic"], "lean_ref": None},
            },
            {
                "id": "L6.9.2_BAD_CPS_SHIELD",
                "wbs_path": ["L6_Quantum_QED", "Test_Bad_CPS"],
                "title": "Invalid 1-loop CPS shield using 3D spatial F_B as 4D regulator",
                "statement": "Attempts to regulate 4D Euclidean QED loop using 3D spatial F_B.",
                "local_status": "PASS_ANALYTIC",
                "claim_class": "NON_CONTAMINATION_CHECK",
                "depends_on": ["L6.9.1_3D_FB_FORM_FACTOR"],
                "validity_regime": {
                    "spacetime_dim": "4D_Euclidean",
                    "cutoff_mode": "dK_to_0_covariant_EFT",
                    "slot_requirements": [{"node": "L6.9.1_3D_FB_FORM_FACTOR", "slot": "4D_loop_regulator"}],
                },
                "target_papers": ["PaperI_EFT"],
                "manuscript_ref": "Old Thm. 11.2(2)",
                "verification": {"pytest_refs": ["synthetic"], "lean_ref": None},
            },
        ]
    )
    dag = ProofDAG(reg)
    assert any("[GATE6]" in e and "CUTOFF DOUBLE-COUNTING" in e for e in dag.audit_all_gates(paper_scope="Paper4"))
    assert any("[GATE6]" in e and "DIMENSIONAL MISMATCH" in e for e in dag.audit_all_gates(paper_scope="PaperI_EFT"))

    reg_scope = copy.deepcopy(STARTER_REGISTRY)
    next(n for n in reg_scope["nodes"] if n["id"] == "L4.4.0_EFT")["target_papers"].append("PaperI_EFT")
    scope_errs = ProofDAG(reg_scope).audit_all_gates(paper_scope="PaperI_EFT", check_scope_closure=False)
    assert any("[GATE6]" in e and "Scope 'PaperI_EFT': CUTOFF DOUBLE-COUNTING" in e for e in scope_errs)


def test_gate0f_and_gate0g_catch_broken_pytest_and_latex_refs(tmp_path: Path) -> None:
    sorry_lean = tmp_path / "bad_sorry.lean"
    sorry_lean.write_text(
        "theorem bad_thm : True := by sorry\n",
        encoding="utf-8",
    )

    reg = copy.deepcopy(STARTER_REGISTRY)
    reg["nodes"][0]["verification"]["pytest_refs"] = ["tests/test_01_base_action.py::nonexistent_test"]
    reg["nodes"][0]["latex_labels"] = {"main.tex": ["thm:does-not-exist"]}
    reg["nodes"][1]["verification"]["lean_ref"] = "formal/nonexistent.lean::missing_thm"
    reg["nodes"][2]["verification"]["lean_ref"] = "formal/VPFTCore.lean::nonexistent_lean_thm"
    reg["nodes"][3]["verification"]["lean_ref"] = f"{sorry_lean}::bad_thm"
    dag = ProofDAG(reg)
    errs = dag.audit_workspace_coupling(
        project_root=PROJECT_ROOT,
        require_full_test_coverage=True,
        require_full_tex_theorem_coverage=True,
    )
    assert any("[GATE0F]" in e and "nonexistent_test" in e for e in errs)
    assert any("[GATE0F]" in e and "Orphaned test suite" in e for e in errs)
    assert any("[GATE0G]" in e and "thm:does-not-exist" in e for e in errs)
    assert any("[GATE0G]" in e and "Unmapped formal theorem/proposition labels" in e for e in errs)
    assert any("[GATE0H]" in e and "missing file" in e for e in errs)
    assert any("[GATE0H]" in e and "nonexistent_lean_thm" in e for e in errs)
    assert any("[GATE0H]" in e and "forbidden sorry/admit/axiom" in e for e in errs)


# --- 4. Live Full-Corpus Workspace Audit (PFT_5.0/proof_graph/vpft_dag.yaml) -

def test_live_workspace_dag_passes_all_gates_and_100pct_coupling() -> None:
    """
    Validate the decoupled Schema v1.2 Complete-Theory Proof DAG in PFT_5.0/proof_graph/vpft_dag.yaml:
      - Zero cycles, zero invalidated/breached nodes, all pure-theory v1.2 gates pass
      - Zero paper-silo keys (target_papers/manuscript_ref/latex_labels) on Layer-1 nodes
      - 100% of pytest files (test_00..test_170), AST ::func targets, Lean 4 refs, and Discovery Ledger lock pass
      - All 4 Tier S campaigns (S1-S4) evaluate to OPEN_READY and rank first in the tiered dashboard/roadmap
      - Unrestricted addition of a node using new theory_field_registry fields (U_SU3_color, U_EW_chiral, h_simp_4d)
        passes with zero .tex edits while retired sigma_dilaton still fails [GATE4]
      - On-demand Layer-2 publication slices (Paper1, PaperI_EFT, PaperII_EXP, Paper2, Paper3, Paper4) pass 100%
        including LaTeX formal theorem coverage & counter sync
    """
    dag = ProofDAG.load_workspace_dag(PROJECT_ROOT)
    assert dag.registry.get("schema_version") == "1.2"
    assert len(dag.nodes) >= 183

    for nid, node in dag.nodes.items():
        for forbidden_layer1_key in ("target_papers", "manuscript_ref", "latex_labels"):
            assert forbidden_layer1_key not in node, (
                f"Layer-1 Complete-Theory node '{nid}' must not contain publication key '{forbidden_layer1_key}'."
            )
        wbs = node.get("wbs_path") or []
        assert not wbs or wbs[0] != "PaperII_Exploratory", (
            f"Node '{nid}' must live in a physical L0-L8 WBS sector, not 'PaperII_Exploratory'."
        )

    assert dag.audit_all_gates() == []
    ws_errs = dag.audit_workspace_coupling(
        project_root=PROJECT_ROOT,
        require_full_test_coverage=True,
    )
    assert ws_errs == [], f"Pure-theory workspace coupling errors: {ws_errs}"

    for scope in ("Paper1", "Paper2", "Paper3", "PaperI_EFT", "PaperII_EXP", "Paper4"):
        slice_errs = dag.audit_publication_slice(scope, project_root=PROJECT_ROOT)
        assert slice_errs == [], f"Layer-2 publication slice '{scope}' failures: {slice_errs}"

    # Verify unrestricted theory growth (new fields, zero .tex entry) vs. retired-field rejection
    reg_plus = copy.deepcopy(dag.registry)
    reg_plus["nodes"].append(
        {
            "id": "L5.9.9_SYNTHETIC_UNRESTRICTED_THEORY_TEST",
            "wbs_path": ["L5_Strong_Electroweak", "Synthetic_Test"],
            "title": "Synthetic unrestricted Complete-Theory node using new fields",
            "statement": "Verifies new theory_field_registry fields pass without any publication slice or .tex entry.",
            "local_status": "PASS_ANALYTIC",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L1.2.2_GV_KRONECKER_SU3_COMMUTANT"],
            "action_fields_used": ["U_SU3_color", "U_EW_chiral", "h_simp_4d"],
            "verification": {"pytest_refs": ["tests/test_44_proof_dag_audit.py"], "lean_ref": None},
        }
    )
    assert ProofDAG(reg_plus).audit_all_gates() == []
    reg_plus["nodes"][-1]["action_fields_used"].append("sigma_dilaton")
    assert any("[GATE4]" in e and "sigma_dilaton" in e for e in ProofDAG(reg_plus).audit_all_gates())

    res = dag.evaluate_all()
    closed_tier_s_ids = (
        "L4.3.9a_OPEN_TVOR_4D_SIMPLICIAL_MESH",
        "L4.4.9a_OPEN_1LOOP_INTERSPECIES_LIV",
        "L1.1.9a_OPEN_SEAM_SHAPE_AND_BRAZOVSKII_KSTAR",
    )
    for sid in closed_tier_s_ids:
        assert sid in res
        assert res[sid].effective_status == "CERTIFIED_BU"
        assert dag.nodes[sid].get("roadmap_tier") == "TIER_S_READY"
    # Wave 5 Passes 1-2 (Rounds 64-65): L6.4.12, IMP.PDE.BOURGAIN_..., L4.1.5, IMP.QFT.OSTERWALDER_SEILER_..., L3.2.8, L5.3.10, & L4.3.19 certified pure-BU sharply narrowing all 5 OPEN (MATH) deferred postulates -> 0 OPEN_READY, 0 OPEN_BLOCKED, 0 OPEN physics postulates + 5 OPEN (MATH) deferred postulates
    expected_open_ready: set[str] = set()
    expected_open_blocked: set[str] = set()
    actual_open_ready = {nid for nid, c in res.items() if c.effective_status == "OPEN_READY"}
    actual_open_blocked = {nid for nid, c in res.items() if c.effective_status == "OPEN_BLOCKED"}
    assert actual_open_ready == expected_open_ready
    assert actual_open_blocked == expected_open_blocked
    assert all(
        c.effective_status not in {"OPEN_READY", "OPEN_BLOCKED", "INCOMPLETE", "CONDITIONAL_BLOCKED", "IMPORT_BREACHED"}
        for c in res.values()
    )
    assert dag.nodes["L5.3.1_OPEN_CHIRAL_SMG_INTERNAL_FIBER"].get("roadmap_tier") == "TIER_Z_HORIZON"
    assert dag.nodes["L5.3.1_OPEN_CHIRAL_SMG_INTERNAL_FIBER"].get("campaign_id") == "Z8"
    assert res["IMP.QM.GPT_MASANES_MULLER_WIGNER"].effective_status == "IMPORT_VALID_BU"
    assert res["IMP.PDE.BOURGAIN_GINIBRE_VELO_3D_SUBCRITICAL_GP_GLOBAL_WELLPOSEDNESS"].effective_status == "IMPORT_VALID_BU"
    assert res["IMP.QFT.OSTERWALDER_SEILER_STRONG_COUPLING_SU3_MASS_GAP"].effective_status == "IMPORT_VALID_BU"
    assert res["IMP.QED.SOMMERFIELD_LAPORTA_MULTILOOP_AND_EGS_LAMB"].effective_status == "IMPORT_VALID_EFT"
    assert res["IMP.HADRON.HLS_KSRF_AND_NECCO_SOMMER_SU3_SCALE"].effective_status == "IMPORT_VALID_EFT"
    assert res["L3.2.7_MULTIVOLUME_CONFINED_4D_SU3_OVERRELAXATION_SMEARED_GLUEBALL_2LOOP_RG_AND_BIPARTITE_CKM_THETA_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L3.2.8_OSTERWALDER_SEILER_STRONG_COUPLING_SU3_MASS_GAP_LINK_OS_POSITIVITY_AND_WEAK_COUPLING_CONTINUATION_NOGO"].effective_status == "CERTIFIED_BU"
    assert res["L3.2.9_OPEN_NS_SKYRME"].effective_status == "CONDITIONAL_EFT"
    assert all(
        res[nid].effective_status not in {"OPEN_READY", "OPEN_BLOCKED", "INCOMPLETE"}
        for nid, n in dag.nodes.items()
        if (n.get("wbs_path") or [None])[0] == "L3_Solitons"
    )
    assert res["L0.0.3_VPFT0_UNITARY_COMPLEX_RECONSTRUCTION_FROM_REVERSIBILITY_AND_LOCAL_TOMOGRAPHY"].effective_status == "CERTIFIED_BU"
    assert res["L0.0.4_VPFT0_P3C_SELFDUAL_CONE_AND_SUBSPACE_EQUIVALENCE_DERIVATION_FROM_5_PRIMITIVES"].effective_status == "CERTIFIED_BU"
    assert res["L5.3.3_OH_2SITE_SMG_REAL_KD_5D_DOMAIN_WALL_AND_DOUBLE_COVER_NOGO"].effective_status == "CERTIFIED_BU"
    assert res["L5.3.4_OHD_DOUBLE_COVER_BCC_SINGLE_TASTE_CHIRAL_DOMAIN_WALL_AND_UEHLING_LOCK"].effective_status == "CERTIFIED_BU"
    assert res["L5.3.8_SPIN10_MAJORANA_YUKAWA_2O_ALGEBRA_4SITE_SMG_AND_SHAMIR_WALL_DECOUPLING"].effective_status == "CERTIFIED_BU"
    assert res["L5.3.9_UNQUENCHED_CHIRAL_SMG_PFAFFIAN_PHASE_GPR_COMPOSITE_MIRROR_AND_PMS_SHAMIR_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L5.3.10_COMPACT_SMG_FINITE_VOLUME_MEASURE_ENTIRETY_ALL_ANOMALY_CLOSURE_AND_OVERLAP_TOPOLOGICAL_PHASE_NOGO"].effective_status == "CERTIFIED_BU"
    assert res["L5.3.1_OPEN_CHIRAL_SMG_INTERNAL_FIBER"].effective_status == "CONDITIONAL_EFT"
    assert all(
        res[nid].effective_status not in {"OPEN_READY", "OPEN_BLOCKED", "INCOMPLETE"}
        for nid, n in dag.nodes.items()
        if (n.get("wbs_path") or [None])[0] == "L5_Strong_Electroweak"
    )
    assert res["L0.4.5_WEINBERG_NOGO_4FORM_BYPASS_BT_OBSTRUCTION_AND_BELTRAMI_NEC"].effective_status == "CERTIFIED_BU"
    assert res["L4.1.3_FREE_SLIP_OSCILLATORY_STOKES_TAYLOR_HOOD_COLLAR_AND_PIOLA_GCL_LEMMA"].effective_status == "CERTIFIED_BU"
    assert res["L4.1.4_MULTI_ELEMENT_3D_POLYHEDRAL_ALE_FREESLIP_NS_FSI_CORNER_KATO_AND_T1_COLLAR_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L4.1.5_CONSERVATIVE_3D_SUBCRITICAL_PAULI_MADELUNG_GP_RECONNECTION_REGULARITY_AND_DISSIPATIVE_LIONS_NOGO"].effective_status == "CERTIFIED_BU"
    assert res["L4.1.0b_EFT_CLAY_3D_NAVIER_STOKES_GLOBAL_REGULARITY_AND_POLYHEDRAL_KATO_LIMIT_POSTULATE"].effective_status == "CONDITIONAL_EFT"
    assert res["L4.1.9_OPEN_NS_COLLAR"].effective_status == "CONDITIONAL_EFT"
    assert all(
        res[nid].effective_status not in {"OPEN_READY", "OPEN_BLOCKED", "INCOMPLETE"}
        for nid, n in dag.nodes.items()
        if (n.get("wbs_path") or [None, None])[1] == "4.1_Kinematic_Clocks"
    )
    assert res["L4.3.16_TVOR4D_48SIMPLEX_SYMPLECTIC_CAUSAL_EVOLUTION_AND_GW_CONVERGENCE"].effective_status == "CERTIFIED_BU"
    assert res["L4.3.17_GOWDY_LEMAITRE_KINEMATIC_SIMPLICIAL_CONVERGENCE_AND_CURVED_BIANCHI_LEMMA"].effective_status == "CERTIFIED_BU"
    assert res["L4.3.18_VARIATIONAL_4D_SIMPLICIAL_CARTAN_REGGE_HORIZON_EVOLUTION_TWO_WAY_HARRISON_ELECTROVACUUM_AND_DIFFEO_INVARIANT_MC_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L4.3.19_FINITE_VOLUME_SIMPLICIAL_QG_PARTITION_BOUND_SUBPLANCKIAN_DISPERSION_AND_HIGHER_DERIVATIVE_OS_LORENTZIAN_MEASURE_NOGO"].effective_status == "CERTIFIED_BU"
    assert res["L4.3.0b_EFT_CONSTRUCTIVE_4D_SIMPLICIAL_QUANTUM_GRAVITY_CONTINUUM_LIMIT_POSTULATE"].effective_status == "CONDITIONAL_EFT"
    assert res["L4.3.9_OPEN_4D_CONVERGENCE"].effective_status == "CONDITIONAL_EFT"
    assert all(
        res[nid].effective_status not in {"OPEN_READY", "OPEN_BLOCKED", "INCOMPLETE"}
        for nid, n in dag.nodes.items()
        if (n.get("wbs_path") or [None])[0] == "L4_Gravity"
    )
    assert res["L4.4.3_TVOR_SO3_FOAM_LIV_NOGO_AND_1LOOP_SQED_RENORMALIZATION"].effective_status == "CERTIFIED_BU"
    assert res["L4.4.8_EUCLIDEAN_HYPERCUBIC_B4_ACTION_INVARIANCE_AND_CHADHA_NIELSEN_RG_LEMMA"].effective_status == "CERTIFIED_BU"
    assert res["L4.4.10_CONSERVATIVE_FLOQUET_NOGO_ZEROPROXY_OFFUNITY_CTAU_UNQUENCHED_B4_MC_AND_4AETHER_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L4.4.11_FOUR_DIM_24CELL_ALEXANDER_MCTAGUE_SELECTION_DIMER_OS_CURVED_REDSHIFT_AND_LORENTZIAN_UNITARITY_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L4.4.0b_EFT_DISCRETE_4D_B4_STROBOSCOPIC_SPACETIME_KINEMATICS_POSTULATE"].effective_status == "CERTIFIED_BU"
    assert res["L4.4.13_VACUUM_NYQUIST_CLOCK_PHASE_GAUGE_INVARIANCE_TICK_RATE_CONVEXITY_AND_INCOMMENSURATE_WARD_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L4.4.14_SAGNAC_CLOCK_HOLONOMY_4D_VORTEX_CONFINEMENT_INTERACTING_CREUTZ_TRANSFER_AND_LOCAL_NYQUIST_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L4.4.15_DUAL_UNITARY_LIGHTCONE_NOGO_EXACT_CREUTZ_CHARACTER_EB_SYMMETRY_AND_OS_MODULAR_BRIDGE_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L4.4.16_KMS_MODULAR_ANISOTROPY_NOGO_AND_4D_REFLECTION_POSITIVE_P1_COBORDISM_UNIFICATION_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L4.4.1"].effective_status == "CERTIFIED_BU"
    assert res["IMP.GR.SAKHAROV_HEAT_KERNEL"].effective_status == "IMPORT_VALID_BU"
    assert res["L4.4.9_OPEN_BOOST_CPS"].effective_status == "CONDITIONAL_EFT"
    assert all(
        res[nid].effective_status not in {"OPEN_READY", "OPEN_BLOCKED", "INCOMPLETE"}
        for nid, n in dag.nodes.items()
        if (n.get("wbs_path") or [None, None])[1] in {"4.4_Induced_Gravity", "Radiative_Boost"}
    )
    assert res["L6.1.7_TVOR_AND_OHD_BCC_FUNDAMENTAL_SPIN32_NULLITY_AND_ROTOR_CAUSALITY"].effective_status == "CERTIFIED_BU"
    assert res["L6.4.11_NATIVE_TWISTED_MASS_MAGNETIC_VERTEX_2LOOP_WARD_AND_3X3_PS_RG_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L6.4.12_FINITE_VOLUME_UNQUENCHED_LATTICE_QED_ENTIRETY_PLANCK_SYMANZIK_BOUND_AND_MASSLESS_DYSON_NOGO"].effective_status == "CERTIFIED_BU"
    assert res["L6.4.0b_EFT_CONSTRUCTIVE_ALL_ORDERS_QED_BOREL_POSTULATE"].effective_status == "CONDITIONAL_EFT"
    assert res["L6.4.6_TWO_LOOP_QED_EFT_BENCHMARK_AND_BRODSKY_DE_RAFAEL_QUADRATURE"].effective_status == "CONDITIONAL_EFT"
    assert res["L6.4.10_SKYRME_KSRF_HLS_DISPERSIVE_HVP_HLBL_AND_4LOOP_QED_EFT_CLOSURE"].effective_status == "CONDITIONAL_EFT"
    assert res["L6.9.2_OPEN_2LOOP_QED"].effective_status == "CONDITIONAL_EFT"
    assert res["L7.3.7_CHIRAL_PION_SEXTIC_L6_EOS_TOV_ILOVEQ_AND_CONFORMAL_TEGR_SOLITON_MERGER_BENCHMARK"].effective_status == "CONDITIONAL_EFT"
    assert res["L7.3.8_MICROSCOPIC_3D_VORONOI_DISPHENOID_SPIN2_REFLECTIVITY_COMPLEX_KERR_QNM_AND_ARBITRARY_N_PAGE_TURNOVER"].effective_status == "CERTIFIED_BU"
    assert res["L7.3.9_OPEN_LOVE_3D"].effective_status == "CONDITIONAL_EFT"
    assert all(
        res[nid].effective_status not in {"OPEN_READY", "OPEN_BLOCKED", "INCOMPLETE"}
        for nid in dag._scope_nodes("Paper3")
    )
    assert res["L8.1.8_BIPARTITE_QHOPFION_COGENESIS_IRK4_BBN_AND_2D_AXISYMMETRIC_SPARC_EFT_BENCHMARK"].effective_status == "CONDITIONAL_EFT"
    assert res["L8.1.9_DIMENSIONLESS_QHOPFION_COLEMAN_BIFURCATION_3D_PDE_MULTIPOLE_BOLTZMANN_AND_3D_PM_VOID_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["IMP.COSMO.PLANCK_BACKGROUND_BBN_RATES_AND_SPARC_BENCHMARKS"].effective_status == "IMPORT_VALID_EFT"
    assert res["L8.9.2_OPEN_3D_VOID_COSMO"].effective_status == "CONDITIONAL_EFT"
    assert all(
        res[nid].effective_status not in {"OPEN_READY", "OPEN_BLOCKED", "INCOMPLETE"}
        for nid, n in dag.nodes.items()
        if n.get("roadmap_tier") == "TIER_M_EFT"
    )
    assert all(
        res[nid].effective_status not in {"OPEN_READY", "OPEN_BLOCKED", "INCOMPLETE"}
        for nid, n in dag.nodes.items()
        if (n.get("wbs_path") or [None])[0] == "L8_Cosmology"
    )
    assert res["EXP.FLAVOR_EW.PATI_SALAM_SUSY_LR_2LOOP_SPHALERON_AND_FCNC_BENCHMARK"].effective_status == "EXPLORATORY"

    # Sole EXTERNAL_CALIBRATION provenance check (only L6.0.1_EFT) + SUPERSEDED_ARCHIVE + DEFERRED_UNSOLVED_MATH checks
    ext_cal_nodes = {
        nid for nid, n in dag.nodes.items() if "EXTERNAL_CALIBRATION" in (n.get("retired_by") or [])
    }
    assert ext_cal_nodes == {"L6.0.1_EFT"}
    archived_nodes = {
        nid for nid, n in dag.nodes.items() if "SUPERSEDED_ARCHIVE" in (n.get("retired_by") or [])
    }
    assert archived_nodes == {"EXP.COSMO.VOID_P2_P3", "EXP.REMNANT.ECHO_LOVE25"}
    deferred_math_nodes = {
        nid for nid, n in dag.nodes.items() if "DEFERRED_UNSOLVED_MATH" in (n.get("retired_by") or [])
    }
    assert deferred_math_nodes == {
        "L6.4.0b_EFT_CONSTRUCTIVE_ALL_ORDERS_QED_BOREL_POSTULATE",
        "L3.2.0b_EFT_CLAY_4D_YANG_MILLS_ANALYTIC_MASS_GAP_POSTULATE",
        "L4.1.0b_EFT_CLAY_3D_NAVIER_STOKES_GLOBAL_REGULARITY_AND_POLYHEDRAL_KATO_LIMIT_POSTULATE",
        "L5.3.0b_EFT_CONSTRUCTIVE_4D_NONABELIAN_CHIRAL_GAUGE_CONTINUUM_LIMIT_POSTULATE",
        "L4.3.0b_EFT_CONSTRUCTIVE_4D_SIMPLICIAL_QUANTUM_GRAVITY_CONTINUUM_LIMIT_POSTULATE",
    }

    roadmap_md = dag.export_theory_roadmap_markdown()
    assert "L5.3.1_OPEN_CHIRAL_SMG_INTERNAL_FIBER" in roadmap_md
    assert "L4.4.9_OPEN_BOOST_CPS" in roadmap_md
    assert "L5.2.9_OPEN_ALPHA_EM" in roadmap_md
    assert "L4.3.9_OPEN_4D_CONVERGENCE" in roadmap_md
    assert "| **Open Frontier (`OPEN_READY` / `OPEN_BLOCKED`)** | `0` ready / `0` blocked |" in roadmap_md
    assert "| **Deferred Unsolved-Math Postulates (`OPEN (MATH)`)** | `5` (`[DEFERRED_UNSOLVED_MATH]`) |" in roadmap_md
    assert "`OPEN (MATH)`" in roadmap_md
    assert "`ACTIVE_EFT (EFT-Scoped / Campaign Graduated)`" not in roadmap_md
    assert "`EXTERNAL_CALIBRATION (SI Unit Ruler)`" in roadmap_md
    assert len(dag.registry.get("hardware_frontiers") or []) == 10
    assert "F-06" in roadmap_md
    assert "F-13" in roadmap_md
    nogo_md = dag.export_nogo_ledger_markdown()
    assert "L0.1.0_NOGO" in nogo_md
    assert "L8.1.23a_NOGO_RAW_AQUAL_SADDLE_ELLIPTICITY_BREAKDOWN_AND_UNTRUNCATED_QUMOND_LSS_S8_OVERSHOOT" in nogo_md
    dash_md = dag.export_wbs_dashboard()
    leverage = dag.critical_path_leverage()
    assert len(leverage) == 0
    assert "No open frontier nodes remain" in dash_md or "Critical-Path" in dash_md
    assert res["L8.1.7_UNCONSTRAINED_3D_QHOPFION_PDE_AND_RELATIVISTIC_BOLTZMANN_NBODY_SHEAR_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L3.2.6_AB_INITIO_CELLULAR_SKYRME_COUPLINGS_4D_SU3_HEATBATH_MASS_GAP_AND_STRONG_CP_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L5.2.11_AB_INITIO_CELLULAR_ALPHA_EM_CHIRAL_SINGLE_TASTE_PATI_SALAM_SPHALERON_AND_PROTON_STABILITY_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L5.2.12_FOUR_DIM_LATTICE_MSBAR_MATCHING_NONSUSY_DESERT_NOGO_CELLULAR_YUKAWA_OVERLAP_AND_KM_SPHALERON_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L5.2.13_NATIVE_4D_OHD_BCC_FERMION_MSBAR_MATCHING_AND_TVOR_4D_WATSON_TADPOLE_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L5.2.14_NATIVE_2D4STAR_PURE_GAUGE_TADPOLE_LS12_SHAMIR_MSBAR_MATCHING_AND_TRACE_BRANCHING_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L5.2.15_TRIAXIAL_3GEN_COMPOSITE_SPLIT_SPECTRUM_SHAMIR_YUKAWA_NOGO_AND_DIMENSIONAL_TRANSMUTATION_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L5.2.16_ISOTROPIC_2D4STAR_QUARTIC_DISPERSION_BUBBLE_MATCHING_D6_PATI_SALAM_HIERARCHY_AND_S9_PNGB_FLATNESS_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L5.2.17_ONSHELL_NONABELIAN_2D4STAR_SYMANZIK_RHOMBUS_MATCHING_SU4_TRANSMUTATION_AND_PORTAL_NOGOS"].effective_status == "CERTIFIED_BU"
    assert res["L5.2.18_NONPERTURBATIVE_2D4STAR_SU2_MC_OPTICAL_LANDAU_NOGO_IRFREE_CW_HIERARCHY_AND_SO5_LR_NOGO"].effective_status == "CERTIFIED_BU"
    assert res["L5.2.19_IRFREE_RICCATI_BHL_STALLING_NOGO_BIPARTITE_PHIS9_TWIN_NOGO_AND_OVERRELAXED_2LOOP_SU2_MC_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L5.2.20_SU4_CARTAN_ROOT_QUARTIC_BOUNDARY_3SITE_BIPARTITE_SO5_COLLECTIVE_TOP_AND_2VOL_2D4STAR_SU2_MC_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L5.2.21_SU4_CABIBBO_MARINARI_2D4STAR_MC_OH_DELTAR_ALIGNMENT_FIERZ_PORTAL_AND_3SITE_WSR_DYNAMICAL_EWSB_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L4.4.12_RELATIONAL_PAGE_WOOTTERS_FINITE_CAPACITY_NYQUIST_STROBOSCOPIC_EQUIVALENCE_AND_QCA_FOLIATION_COMMUTATION"].effective_status == "CERTIFIED_BU"
    assert res["L7.1.6_FORTY_FOUR_BAND_OPTICAL_UV_NONTHERMALIZATION_AND_3D_FLRW_GRAIN_COARSENING_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L8.1.10_DIMENSIONLESS_CORED_CONDENSATE_HALO_SCALE_SEPARATION_AND_AQUAL_SCREENING_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L4.4.0_EFT"].effective_status == "CERTIFIED_BU"
    assert res["L6.4.0_EFT_COV_RENORM"].effective_status == "CONDITIONAL_EFT"
    assert sum(1 for n in dag.nodes.values() if n["local_status"] == "POSTULATE_EFT") == 6
    assert res["L3.2.0_EFT"].effective_status == "CONDITIONAL_EFT"
    assert res["L3.2.10_CHIRAL_QUARK_WZW_DIMENSIONLESS_SKYRME_RATIOS_AND_DERRICK_DTERM_SCALE_INVARIANCE"].effective_status == "CERTIFIED_BU"
    assert res["L6.0.3_BUCKINGHAM_PI_ZERO_FREE_DIMENSIONLESS_CONSTANTS_AND_RANK1_SI_UNIT_GAUGE_THEOREM"].effective_status == "CERTIFIED_BU"
    assert res["IMP.SOL.ADAM_NOETHER_DTERM"].effective_status == "IMPORT_VALID_BU"
    assert res["L6.1.1_DIRAC_IN_ACTION"].effective_status == "CERTIFIED_BU"
    assert res["L5.2.0b_EFT_SPLIT_MULTIPLET_UV_THRESHOLD_AND_ELECTROWEAK_HIGGS_SECTOR_POSTULATE"].effective_status == "CONDITIONAL_EFT"
    assert res["IMP.EW_FLAVOR.PDG_ELECTROWEAK_THOMSON_VP_AND_FLAVOR_BENCHMARKS"].effective_status == "IMPORT_VALID_EFT"
    assert res["L5.2.9_OPEN_ALPHA_EM"].effective_status == "CONDITIONAL_EFT"
    assert res["L5.2.24b_EFT_DIMENSIONAL_EW_FLAVOR_AND_SEESAW_CONFRONTATION"].effective_status == "CONDITIONAL_EFT"
    assert res["L7.3.13b_EFT_SATURATION_CALIBRATED_RHF_EOS_ECHO_AND_A7_BBN_CONFRONTATION"].effective_status == "CONDITIONAL_EFT"
    assert res["L8.1.19b_EFT_DIMENSIONAL_COSMOLOGY_GALACTIC_QUMOND_AND_DARK_SECTOR_CONFRONTATION"].effective_status == "CONDITIONAL_EFT"
    assert res["L0.0.5_VPFT0_4DRP_AXIOM_BOUNDARY_BUCKINGHAM_RANK3_KERNEL_AND_SCHWINGER_KELDYSH_CTP_EQUIVALENCE"].effective_status == "CERTIFIED_BU"
    assert res["L0.0.5a_NOGO_CLASSICAL_SIMPLEX_CONTINUOUS_TRANSDUCTION_AND_UNAVERAGED_TWOSHEET_POSTSELECTION"].effective_status == "NOGO_MILESTONE"
    assert res["L1.1.10_XEQ_SEPTIC_DRIFT_RECONCILIATION_COUPLED_CPORT_SAKHAROV_CASIMIR_PITCH_AND_CAVENDISH_SENSITIVITY_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L1.1.10a_NOGO_FORWARD_CAVENDISH_G_PRECISION_FROM_ONE_LOOP_CELLULAR_PITCH"].effective_status == "NOGO_MILESTONE"
    assert res["L4.4.17_FOUR_REGULATOR_OS_UNIVERSALITY_EXTENSIVE_NYQUIST_AND_REDHEFFER_ECHO_CAVITY_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L4.4.17a_NOGO_MULTI_TICK_SITE_OS_VIOLATION_AND_NAIVE_ECHO_PRODUCT_UNDERPREDICTION"].effective_status == "NOGO_MILESTONE"
    assert res["L7.3.14_FOUR_REGULATOR_OS_AND_REDHEFFER_KMS_VORONOI_ECHO_CAVITY_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L7.3.14a_NOGO_NAIVE_PRODUCT_ECHO_UNDERPREDICTION_AND_CAVITY_BARRIER_BYPASS"].effective_status == "NOGO_MILESTONE"
    assert res["L7.3.9_OPEN_LOVE_3D"].effective_status == "CONDITIONAL_EFT"
    assert res["L5.2.25_TRUE_MIDPOINT_RICCATI_FEW_RECONCILIATION_AND_COLOR_SINGLET_UP_QUARK_2LOOP_QCD_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L5.2.25a_NOGO_FOURTH_POWER_RICCATI_FEW_BAND_AND_UNNORMALIZED_UP_QUARK_OVERSHOOT"].effective_status == "NOGO_MILESTONE"
    assert res["L7.3.15_SINGLE_SIGMA_RHF_VARIATIONAL_CONSISTENCY_AND_CALIBRATED_NUCLEAR_TOV_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L7.3.15a_NOGO_DUAL_SIGMA_HARTREE_FOCK_MISMATCH_AND_POLYNOMIAL_3NF_ACAUSALITY"].effective_status == "NOGO_MILESTONE"
    assert res["L7.3.16_NONLOCAL_SAITO_OCM_PAULI_PROJECTION_FUJITA_MIYAZAWA_3NF_SO_AND_VPFT_RATE_BBN_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L7.3.16a_NOGO_LOCAL_TF_NODELESS_ANC_STARVATION_AND_2N_ANTITENSOR_SO_COMPRESSION"].effective_status == "NOGO_MILESTONE"
    assert res["L8.1.20a_NOGO_SINGLE_YUKAWA_ORIGIN_FORCE_CUSP_CHAE_CASSINI_PARETO_WALL_AND_UNGATED_QUMOND_S8_BLOWUP"].effective_status == "NOGO_MILESTONE"
    assert res["L8.1.20_EXACT_3D_DOUBLE_HELMHOLTZ_EFE_GREEN_CONVOLUTION_CASSINI_GAIA_CLOSURE_AND_THAW_GATED_QUMOND_S8_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L8.1.21a_NOGO_FROZEN_PRIOR_GEOMETRY_BIANCHI_BREACH_AND_DYNAMICAL_BIMETRIC_LORENTZ_BOULWARE_DESER_GHOST"].effective_status == "NOGO_MILESTONE"
    assert res["L8.1.21_COVARIANT_STUECKELBERG_REFERENCE_COFRAME_NOETHER_IDENTITY_AND_33VAR_DIRAC_BERGMANN_TWO_DOF_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L4.3.20a_NOGO_CIRCUMCENTRIC_DEC_SHEAR_POSITIVITY_BREAKDOWN_AND_LOCAL_SEPTIC_NLS_H1_SUPERCRITICALITY"].effective_status == "NOGO_MILESTONE"
    assert res["L4.3.20_IMPORT_CONTRACT_HYPOTHESIS_DISCHARGE_CURVED_DEC_POS_RADIUS_SEPTIC_GP_REGULARIZATION_AND_STUECKELBERG_TEGR_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L4.4.18_SAKHAROV_2D4STAR_FOURTH_MOMENT_ISOTROPY_AND_UV_HEAT_KERNEL_HYPOTHESIS_DISCHARGE"].effective_status == "CERTIFIED_BU"
    assert res["L6.0.4a_NOGO_NAIVE_19FIELD_ADDITIVE_ACTION_OVERCOUNTING_AND_CROSS_SECTOR_XEQ_SPINE_DRIFT"].effective_status == "NOGO_MILESTONE"
    assert res["L6.0.4_MASTER_ACTION_19_TO_5_ONTOLOGICAL_REDUCTION_AND_FROZEN_L0_TO_L8_PARAMETER_SPINE_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L8.1.24a_NOGO_GLOBAL_10MPC_LSS_LOWPASS_GALACTIC_DISK_ANNIHILATION_AND_TOTAL_MATTER_DIELECTRIC_OVERCOUNT"].effective_status == "NOGO_MILESTONE"
    assert res["L8.1.24_UNIFIED_THREE_SCALE_ZERO_PARAMETER_MASTER_DIELECTRIC_SUSCEPTIBILITY_OPERATOR_AND_SIX_REGIME_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L0.0.6a_NOGO_VACUOUS_ARITHMETIC_WITNESS_MUTATION_BLINDNESS_AND_NON_COMPLEX_TOMOGRAPHY_DEFICIT"].effective_status == "NOGO_MILESTONE"
    assert res["L0.0.6_TIER1_STRUCTURAL_LEAN4_KEYSTONE_UPGRADE_AND_L0_TO_L8_FORMAL_SPINE_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L0.0.7a_NOGO_NON_COMPLEX_NOETHER_WICK_GENERATOR_MISMATCH_AND_HIGHER_RANK_WEYL_CAPACITY_CEILING"].effective_status == "NOGO_MILESTONE"
    assert res["L0.0.7_VPFT0_FIVE_WAY_PHYSICAL_INTERLOCK_NOETHER_WICK_CARTAN_DERIVATION_OF_P3B_P4_AND_VPFTA0_BWB_DUALITY_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L8.1.25a_NOGO_UNTRUNCATED_TOTAL_MATTER_3D_QUMOND_OVERCLUSTERING_AND_FROZEN_WELL_HILLS_OVERRETENTION_NOGO"].effective_status == "NOGO_MILESTONE"
    assert res["L8.1.25_TRIAXIAL_3D_COSMOLOGICAL_QUMOND_NBODY_COSMIC_WEB_EFE_HILLS_EVAPORATION_AND_DF44_HYSTERESIS_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L0.0.8a_NOGO_MONOPOLE_MULTIDIPOLE_CAPACITY_DEFICIT_AND_THREE_LEG_KAHLER_TRIAD_COLLAPSE"].effective_status == "NOGO_MILESTONE"
    assert res["L0.0.8_KELVIN_CIRCULATION_DIPOLE_UNIQUENESS_AND_PREQUANTIZED_KAHLER_TRIAD_THREE_PRIMITIVE_EQUIVALENCE_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L5.2.27a_NOGO_UNCOOLED_DISLOCATION_BETA16_TOPOLOGICAL_FREEZING_AND_SINGLE_SPECIES_QHOPFION_COLEMAN_INSTABILITY"].effective_status == "NOGO_MILESTONE"
    assert res["L5.2.27_QUENCHED_4D_SU4_2D4STAR_SYMANZIK_WILSON_FLOW_STRING_TENSION_CHITOP_AND_MESON_SPECTROSCOPY_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert res["L8.1.26a_NOGO_UNPINNED_REVERSIBLE_SCALAR_PREHEATING_KINATION_SPOILING_AND_BARE_NODAL_TOROIDAL_CAUSTIC_DIVERGENCE"].effective_status == "NOGO_MILESTONE"
    assert res["L8.1.26_NONPERTURBATIVE_3D_WEYL_CRYSTALLIZATION_PREHEATING_SYMPLECTIC_RADIATION_KIBBLE_ZUREK_GRAINWALL_HOMOGENIZATION_ZERO_PROXY_DRESSING_AND_NS_MADELUNG_COARSENING_CLOSURE"].effective_status == "CERTIFIED_BU"
    assert all(
        res[nid].effective_status not in {"OPEN_READY", "OPEN_BLOCKED", "INCOMPLETE"}
        for nid, n in dag.nodes.items()
        if (n.get("wbs_path") or [None])[0] == "L5_Maxwell"
    )

    assert res["L4.1.0"].effective_status == "CERTIFIED_BU"
    assert res["L4.1.1"].effective_status == "CERTIFIED_BU"
    assert res["L4.1.2"].effective_status == "CERTIFIED_BU"
    assert dag.slice_certified_bu_subgraph("Paper1")["node_count"] == len(dag._scope_nodes("Paper1")) >= 17
    assert res["L7.3.1"].effective_status == "CONDITIONAL_EFT"
    assert res["IMP.DEC.MAXWELL"].effective_status == "IMPORT_VALID_BU"
    assert res["IMP.GR.LOVELOCK_WEITZENBOCK"].effective_status == "IMPORT_VALID_BU"
    assert res["IMP.GR.YAN_CARTAN_REGGE"].effective_status == "IMPORT_VALID_BU"
    assert res["IMP.QED.1LOOP"].effective_status == "IMPORT_VALID_EFT"
    for nid in (
        "L0.2.2_SINGLE_FIELD_CLEBSCH_DEC_PARTITION",
        "L0.3.2_EXT",
        "L0.4.0",
        "L0.4.1",
        "L2.1.2_EXT",
        "L3.1.9_MULTI_Q_HESSIAN",
        "L4.3.1",
        "L4.3.3",
        "L4.3.4_CLASSICAL_GR_EQUIVALENCE",
        "L4.3.5_NATIVE_TEGR_VARIATIONAL_AND_BOUNDARY_CLOSURE",
        "L4.3.6_SIMPLICIAL_CARTAN_REGGE_CONTINUUM_AND_BIANCHI",
        "L4.3.7_NATIVE_TEGR_CANONICAL_FLUX_AND_QUADRUPOLE_GW",
        "L4.3.8_SCHWARZSCHILD_PLANE_AND_HILL_HORIZON_PINCHOFF",
        "L4.3.10_KERR_ZAMO_AND_RN_HORIZON_PINCHOFF",
        "L5.2.5_NATIVE_DEC_MAXWELL_VARIATIONAL_CONVERSION",
        "L6.1.0_TVOR_DIRAC_DOUBLET",
        "L6.1.4_NATIVE_GAUGED_TVOR_KD_LANDAU_CONVERSION",
        "L7.1.3_SYMANZIK_ALL_GRADE_ISOTROPY_AND_CHIRAL_DIRAC_DECOUPLING",
        "L7.1.4_TVOR_BZ_SUPERTRACE_AND_MOMENT_LAWS",
        "L8.1.1",
    ):
        assert res[nid].effective_status == "CERTIFIED_BU"
    assert res["L4.3.0_NOGO_CELL_FV_COFRAME"].effective_status == "NOGO_MILESTONE"
    assert res["L3.2.3_NATIVE_SKYRME_VARIATIONAL_NOETHER_DTERM"].effective_status == "CERTIFIED_BU"
    assert res["L6.1.5_NATIVE_BELINFANTE_SPINOR_STRESS_AND_S3_ROTOR"].effective_status == "CERTIFIED_BU"
    assert res["L6.3.1_TVOR_DK_INDEX"].effective_status == "CERTIFIED_BU"
    assert res["L7.1.2"].effective_status == "CERTIFIED_BU"
    assert res["L6.4.3_NATIVE_1LOOP_QED_AND_QUADRUPOLE_CLOSURE"].effective_status == "CONDITIONAL_EFT"
    assert res["EXP.FORMAL.LEAN4_DISCRETE_CRYSTAL_AUTOMATON_AND_BELL"].effective_status == "CERTIFIED_BU"
    assert res["EXP.COSMO.GALACTIC_A0_INFLATION_AS_AND_DARK_MATTER_RELIC"].effective_status == "EXPLORATORY"

    # Zero exploratory leakage and zero EFT postulates in standalone Paper1; zero exploratory leakage in PaperI_EFT
    for scope in ("Paper1", "PaperI_EFT"):
        for nid in dag._scope_nodes(paper_scope=scope):
            assert res[nid].effective_status != "EXPLORATORY"
            if scope == "Paper1":
                assert res[nid].effective_status != "CONDITIONAL_EFT"

    # Verify Paper III L7.3 row reflects CONDITIONAL_EFT rather than CLOSED (BU)
    tracker_tex = (PROJECT_ROOT / "theory" / "bottom_up_proof_tracker.tex").read_text(encoding="utf-8")
    l73_line = next(line for line in tracker_tex.splitlines() if line.startswith("L7.3 &"))
    assert r"\textbf{CLOSED (EFT)}" in l73_line
    assert r"\textbf{CLOSED (BU)}" not in l73_line

    # Verify --tests-for on live workspace DAG isolates causal cone cleanly
    live_targets = dag.impacted_pytest_targets(["L0.4.1"])
    assert "tests/test_44_proof_dag_audit.py" in live_targets
    assert any(t.startswith("tests/test_40_static_plenum_weyl_and_reformation.py") for t in live_targets)
    assert any(t.startswith("tests/test_07_coframe_spin2_gate.py") for t in live_targets)
    assert not any(t.startswith("tests/test_02_spinar_kelvin_foam.py") for t in live_targets)
    assert not any(t.startswith("tests/test_14_lattice_selection.py") for t in live_targets)

    # Verify Antigravity PreToolUse & Stop hook scripts against schema payloads
    policy_hook = PROJECT_ROOT / "scripts" / "hooks" / "check_pytest_policy.py"
    stop_hook = PROJECT_ROOT / "scripts" / "hooks" / "run_fast_dag_gate.py"
    assert policy_hook.exists() and stop_hook.exists()

    hook_cases = [
        ("pytest -q", "deny"),
        ("pytest --testmon -n auto -q", "deny"),
        ("pytest tests/test_44_proof_dag_audit.py -q", "allow"),
        ("$env:VPFT_FULL_SUITE='1'; pytest -n auto -q", "allow"),
        ("git status", "allow"),
    ]
    clean_hook_env = {k: v for k, v in os.environ.items() if k != "VPFT_FULL_SUITE"}
    for cmd_str, expected_decision in hook_cases:
        proc = subprocess.run(
            [sys.executable, str(policy_hook)],
            input=json.dumps({"toolCall": {"name": "run_command", "args": {"CommandLine": cmd_str}}}),
            capture_output=True,
            text=True,
            timeout=10,
            env=clean_hook_env,
        )
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout)["decision"] == expected_decision

    for stop_payload in (
        {"terminationReason": "NO_TOOL_CALL", "continuationActive": False},
        {"terminationReason": "NO_TOOL_CALL", "continuationActive": True},
    ):
        proc = subprocess.run(
            [sys.executable, str(stop_hook)],
            input=json.dumps(stop_payload),
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout)["decision"] == "allow"


def test_staged_radar_roadmap_and_audit_paper_cli_features(capsys) -> None:
    """Verify --staged, --radar, --roadmap, and --audit-paper CLI endpoints on the live Schema v1.2 registry."""
    dag = ProofDAG.load_workspace_dag(PROJECT_ROOT)
    staged = dag.list_staged_nodes()
    assert isinstance(staged, list) and len(staged) >= 1
    assert all("id" in row and "effective_status" in row for row in staged)

    radar = dag.recommend_radar_pairs(limit=8)
    assert radar["certified_bu_count"] >= 40
    assert len(radar["frontier_bu_nodes"]) >= 1
    assert len(radar["top_pairs"]) == 8
    for pair in radar["top_pairs"]:
        assert pair["sector_a"] != pair["sector_b"]
        assert pair["score"] >= 0

    assert dag_cli_main(["--staged"]) == 0
    out_staged = json.loads(capsys.readouterr().out)
    assert out_staged["staged_count"] == len(staged)

    assert dag_cli_main(["--radar", "6"]) == 0
    out_radar = json.loads(capsys.readouterr().out)
    assert len(out_radar["top_pairs"]) == 6

    assert dag_cli_main(["--roadmap"]) == 0
    out_roadmap = capsys.readouterr().out
    assert "VPFT Complete-Theory Roadmap" in out_roadmap
    assert "L5.3.1_OPEN_CHIRAL_SMG_INTERNAL_FIBER" in out_roadmap

    assert dag_cli_main(["--audit-paper", "ALL"]) == 0
    out_paper = json.loads(capsys.readouterr().out)
    assert out_paper["gates_passed"] is True
    assert out_paper["error_count"] == 0
    assert set(("Paper1", "PaperI_EFT", "PaperII_EXP")).issubset(set(out_paper["audited_slices"]))


def test_gate4_catches_invalid_ontology_class_and_missing_reduced_from() -> None:
    """Verify [GATE4] enforces the 19-field ontological partition and acyclic uv_generating reduced_from closure."""
    dag = ProofDAG.load_workspace_dag(PROJECT_ROOT)

    reg_bad_class = copy.deepcopy(dag.registry)
    reg_bad_class["theory_field_registry"]["fields"]["A_mu"]["ontology_class"] = "bogus_sector"
    errs_class = ProofDAG(reg_bad_class).audit_all_gates()
    assert any("[GATE4]" in e and "ontology_class" in e for e in errs_class)

    reg_empty_rfrom = copy.deepcopy(dag.registry)
    reg_empty_rfrom["theory_field_registry"]["fields"]["A_mu"]["reduced_from"] = []
    errs_empty = ProofDAG(reg_empty_rfrom).audit_all_gates()
    assert any("[GATE4]" in e and "reduced_from" in e for e in errs_empty)

    reg_non_uv_parent = copy.deepcopy(dag.registry)
    reg_non_uv_parent["theory_field_registry"]["fields"]["Psi_D"]["reduced_from"] = ["Phi_S9_mirror"]
    errs_non_uv = ProofDAG(reg_non_uv_parent).audit_all_gates()
    assert any("[GATE4]" in e and "uv_generating" in e for e in errs_non_uv)

    reg_uv_nonempty = copy.deepcopy(dag.registry)
    reg_uv_nonempty["theory_field_registry"]["fields"]["e_A_mu"]["reduced_from"] = ["B_munu"]
    errs_uv = ProofDAG(reg_uv_nonempty).audit_all_gates()
    assert any("[GATE4]" in e and "empty reduced_from" in e for e in errs_uv)

