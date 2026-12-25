"""Thin DAG verification wrapper for Round 90 (Track A Step A4 — P4a Closure, L5.2.23).
NOT imported in `pft5/__init__.py` to preserve fast startup.
"""

from __future__ import annotations

from pft5._round90_composite_ps_majorana_seesaw_bevel_cp_selection_and_georgi_jarlskog_rg_closure import (
    verify_l5223_composite_ps_majorana_bevel_cp_and_gj_rg,
    verify_l5223_fast_smoke,
)

__all__ = [
    "verify_l5223_fast_smoke",
    "verify_l5223_composite_ps_majorana_bevel_cp_and_gj_rg",
]
