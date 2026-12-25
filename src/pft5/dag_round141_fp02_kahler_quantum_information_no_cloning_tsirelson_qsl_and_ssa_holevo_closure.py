"""Thin DAG bridge for VPFT Round 141 (`FP-02` / `L6.2.25` & `L6.2.25a_NOGO`, Core Lean 4 §123).

STANDALONE BRIDGE: Never import in `src/pft5/__init__.py`."""
from __future__ import annotations

from typing import Any, Dict


def audit_round141_c01_quarantine_and_lean4() -> Dict[str, Any]:
    from pft5._round141_fp02_kahler_quantum_information_no_cloning_tsirelson_qsl_and_ssa_holevo_closure import audit_round141_c01_quarantine_and_lean4 as _impl
    return _impl()


def run_pillar1_exact_sympy_kahler_qi_proofs() -> Dict[str, Any]:
    from pft5._round141_fp02_kahler_quantum_information_no_cloning_tsirelson_qsl_and_ssa_holevo_closure import run_pillar1_exact_sympy_kahler_qi_proofs as _impl
    return _impl()


def run_pillar2_deterministic_kahler_qi_numerical_verifications() -> Dict[str, Any]:
    from pft5._round141_fp02_kahler_quantum_information_no_cloning_tsirelson_qsl_and_ssa_holevo_closure import run_pillar2_deterministic_kahler_qi_numerical_verifications as _impl
    return _impl()


def run_pillar3_sharp_nogo_milestones() -> Dict[str, Any]:
    from pft5._round141_fp02_kahler_quantum_information_no_cloning_tsirelson_qsl_and_ssa_holevo_closure import run_pillar3_sharp_nogo_milestones as _impl
    return _impl()


def run_pillar4_quarantined_empirical_confrontation() -> Dict[str, Any]:
    from pft5._round141_fp02_kahler_quantum_information_no_cloning_tsirelson_qsl_and_ssa_holevo_closure import run_pillar4_quarantined_empirical_confrontation as _impl
    return _impl()


def run_round141_fast_smoke() -> Dict[str, Any]:
    from pft5._round141_fp02_kahler_quantum_information_no_cloning_tsirelson_qsl_and_ssa_holevo_closure import run_round141_fast_smoke as _impl
    return _impl()


def run_round141_fp02_full_closure() -> Dict[str, Any]:
    from pft5._round141_fp02_kahler_quantum_information_no_cloning_tsirelson_qsl_and_ssa_holevo_closure import run_round141_fp02_full_closure as _impl
    return _impl()


def verify_fp02_fast_smoke() -> Dict[str, Any]:
    from pft5._round141_fp02_kahler_quantum_information_no_cloning_tsirelson_qsl_and_ssa_holevo_closure import run_round141_fast_smoke
    return run_round141_fast_smoke()


def verify_fp02_full() -> Dict[str, Any]:
    from pft5._round141_fp02_kahler_quantum_information_no_cloning_tsirelson_qsl_and_ssa_holevo_closure import run_round141_fp02_full_closure
    return run_round141_fp02_full_closure()


__all__ = [
    "audit_round141_c01_quarantine_and_lean4",
    "run_pillar1_exact_sympy_kahler_qi_proofs",
    "run_pillar2_deterministic_kahler_qi_numerical_verifications",
    "run_pillar3_sharp_nogo_milestones",
    "run_pillar4_quarantined_empirical_confrontation",
    "run_round141_fast_smoke",
    "run_round141_fp02_full_closure",
    "verify_fp02_fast_smoke",
    "verify_fp02_full",
]
