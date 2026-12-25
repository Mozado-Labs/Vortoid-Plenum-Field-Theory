r"""VPFT Dynamic Multi-Agent Autonomous Discovery Workflow (`run_workflow` script)
==============================================================================
Orchestrates the 4-stage VPFT equation-sweep -> parallel deep-drill -> hostile
referee -> coordinator summary pipeline using Antigravity's `run_workflow`
primitives (`phase`, `agent`, `parallel`, `log`).

Inputs via `Args` dict:
  - `dossier_path` (str): Path to the JSON dossier emitted by `run_auto_sweep.py`.
  - `max_branches` (int, default 3): Number of top Tier-S/Promote leads to fan out.

Note: Requires `python3` (>= 3.8) on PATH to execute via `run_workflow`; on Windows
hosts where `python3` maps to the Microsoft Store stub, follow `/vpft-auto-explore`
Stage 2 using native parallel `invoke_subagent` fan-out instead.
"""

import json
from pathlib import Path

dossier_rel = args.get("dossier_path", "PFT_5.0/scripts/scratchpad/round13_auto_sweep_dossier.json")
max_branches = int(args.get("max_branches", 3))

phase("Load Auto-Sweep Dossier")
dossier_file = Path(WORKSPACES[0]) / dossier_rel
report = json.loads(dossier_file.read_text(encoding="utf-8"))
candidates = [
    h
    for h in report.get("hits", [])
    if h.get("triage_class") in {"TIER_S_CANDIDATE", "NOGO_OBSTRUCTION", "PROMOTE_READY_CANDIDATE"}
][:max_branches]
log(f"Loaded {len(candidates)} high-leverage candidate(s) from {dossier_rel}")

phase("Parallel Deep-Drill Subagents")
drill_schema = {
    "type": "object",
    "properties": {
        "hit_id": {"type": "string"},
        "verdict": {"type": "string", "enum": ["THEOREM_PROVED", "SHARP_NOGO", "PARKED_IDENTITY"]},
        "exact_statement": {"type": "string"},
        "precision_or_residual": {"type": "string"},
        "tier_s_impact": {"type": "string"},
    },
    "required": ["hit_id", "verdict", "exact_statement", "precision_or_residual", "tier_s_impact"],
}

drills = await parallel(
    candidates,
    lambda h: agent(
        (
            f"Deep-drill VPFT autonomous sweep hit {h['hit_id']}: {h['title']}.\n"
            f"Operators: {h['operators']}; Summary: {h['relation_summary']}.\n"
            f"Deformation drill: {h['deformation_status']} ({h['deformation_detail']}).\n"
            f"Target open campaigns: {h['matched_open_campaigns']}.\n"
            "Push this mathematical lead 2-3 levels deeper using pft5_venv python "
            "(exact SymPy/rational proof, curved/gauged deformation check, or sharp no-go boundary) "
            "and return a concise structured result."
        ),
        schema=drill_schema,
        role=f"Deep-Drill {h['hit_id']}",
        type_name="vpft-solver-engineer",
    ),
)

phase("Parallel Adversarial Hostile-Referee Audit")
referee_schema = {
    "type": "object",
    "properties": {
        "hit_id": {"type": "string"},
        "approved": {"type": "boolean"},
        "claim_class": {"type": "string"},
        "blocking_issues": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["hit_id", "approved", "claim_class", "blocking_issues"],
}

audits = await parallel(
    drills,
    lambda d: agent(
        (
            f"Adversarially audit candidate finding {d['hit_id']} ({d['verdict']}) against "
            "the 7-point VPFT PRD/CQG checklist ([GATE1]-[GATE7], credit laundering, rewriting disguise, "
            "retired fields, cutoff double counting, and anti-numerology):\n"
            f"Statement: {d['exact_statement']}\n"
            f"Evidence: {d['precision_or_residual']}\n"
            f"Tier-S impact: {d['tier_s_impact']}"
        ),
        schema=referee_schema,
        role=f"Referee {d['hit_id']}",
        type_name="vpft-hostile-referee",
    ),
)

phase("Aggregate Results")
summary = {"drills": drills, "referee_audits": audits}
log(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
