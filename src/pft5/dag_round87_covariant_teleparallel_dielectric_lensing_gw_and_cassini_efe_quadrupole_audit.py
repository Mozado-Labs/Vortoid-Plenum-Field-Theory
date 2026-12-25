"""DAG verification wrapper for Round 87 (Track A Step A1, L8.1.14 CERTIFIED_BU):
4D Covariant Teleparallel Dielectric Lensing & Luminal GW Closure, Two-Way Metric /
Non-Local No-Go (NG-IV.138a), & 3D Solar-System Galactic-EFE Quadrupole Audit (NG-IV.138b).
"""

from __future__ import annotations

from typing import Any, Dict

from pft5._round87_covariant_teleparallel_dielectric_lensing_gw_and_cassini_efe_quadrupole_audit import (
    run_round87_covariant_teleparallel_and_cassini_efe_quadrupole_audit,
)


def verify_l8114_covariant_teleparallel_dielectric_lensing_gw_and_cassini_efe_quadrupole(
    quick: bool = False,
) -> Dict[str, Any]:
    """Verify L8.1.14 pure-BU Pillars 1-3, AST quarantine, and quarantined Pillar 4."""
    return run_round87_covariant_teleparallel_and_cassini_efe_quadrupole_audit(quick=quick)
