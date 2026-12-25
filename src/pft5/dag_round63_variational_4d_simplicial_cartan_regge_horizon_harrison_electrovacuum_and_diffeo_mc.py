"""Cached DAG entrypoints for Round 63 Campaign Z5 (`L4.3.18` & `L4.3.9_OPEN_4D_CONVERGENCE`).

Not eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict

from ._round63_variational_4d_simplicial_cartan_regge_horizon_harrison_electrovacuum_and_diffeo_mc import (
    run_round63_fast_smoke_core,
    verify_round63_variational_4d_simplicial_cartan_regge_closures,
)


@lru_cache(maxsize=1)
def run_round63_fast_smoke() -> Dict[str, Any]:
    """Cached fast unmarked algebraic, Harrison FD, causal, & Lean 4 §45 smoke check (< 0.4s)."""
    return run_round63_fast_smoke_core()


@lru_cache(maxsize=1)
def run_round63_variational_4d_simplicial_cartan_regge_closures() -> Dict[str, Any]:
    """Cached full 4-pillar pure-BU verification backing `L4.3.18` & `L4.3.9_OPEN_4D_CONVERGENCE`."""
    return verify_round63_variational_4d_simplicial_cartan_regge_closures()
