"""DAG verification wrapper for Round 88 (Track A Step A2 — P3a, L7.3.12 CERTIFIED_BU):
Zero-Parameter 5-Channel Relativistic Hartree-Fock (RHF) Nuclear & Neutron-Star
Closure with Microscopic Bethe-Goldstone / Skyrme Hard-Core g' === 1/3 Derivation,
Point-Core RHF Over-Stiffening No-Go (NG-IV.139a), Uncompensated Pion-Fock Softening
No-Go (NG-IV.139b), and Touching-Skyrmion Correlated 5-Channel RHF Confrontation.
"""

from __future__ import annotations

from typing import Any, Dict

from pft5._round88_bethe_goldstone_gprime_dirac_rhf_nuclear_eos_and_skyrme_correlated_tov_closure import (
    run_round88_fast_smoke,
    run_round88_full_core,
)


def verify_l7312_fast_smoke() -> Dict[str, Any]:
    """Tier-2 fast smoke (< 1.5s) for L7.3.12."""
    return run_round88_fast_smoke()


def verify_l7312_bethe_goldstone_gprime_dirac_rhf_and_skyrme_correlated_tov(
    quick: bool = False,
) -> Dict[str, Any]:
    """Verify L7.3.12 pure-BU Pillars 1-3, AST quarantine, and quarantined Pillar 4."""
    return run_round88_full_core(quick=quick)
