"""Backward-compatible re-export of DoWhy-GCM interface hosted in `ewm_engine.causal.gcm_engine`."""

from __future__ import annotations

from ewm_engine.causal.gcm_engine import (
    CausalDAGValidationError,
    CausalMechanismError,
    EngineCausalInterface,
    load_ocel_historical_dataframe,
    validate_strict_dag,
)

__all__ = [
    "CausalDAGValidationError",
    "CausalMechanismError",
    "EngineCausalInterface",
    "load_ocel_historical_dataframe",
    "validate_strict_dag",
]
