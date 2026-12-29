"""AIOps World Model vertical for zero-downtime resilience engineering.

Uses PEP 562 lazy attribute loading (`__getattr__`) so importing telemetry,
RCA, remediation, or chaos submodules never pulls optional `torch` dependencies.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ewm_engine.aiops.chaos import ChaosMeshHarness
    from ewm_engine.aiops.data import (
        STANDARD_SRE_METRICS,
        JaegerCollector,
        LogParser,
        PrometheusCollector,
    )
    from ewm_engine.aiops.evaluation import (
        STANDARD_MICROSERVICES,
        AIOpsEvaluationMetrics,
        AIOpsWorldModelEvaluator,
        FullAIOpsWorldModelBaseline,
        IncidentEpisode,
        IncidentPrediction,
        PearsonRCABaseline,
        ThresholdAlertBaseline,
        build_microservice_incident_episode,
        compute_cascade_f1,
    )
    from ewm_engine.aiops.models import (
        AIOpsWorldModel,
        CascadeFailurePredictor,
        CascadePredictionOutput,
        STGCNEncoder,
    )
    from ewm_engine.aiops.rca import CausalRCA, CausalRCAResult
    from ewm_engine.aiops.remediation import (
        OPAPolicyEvaluation,
        OPAPolicyValidator,
        RemediationGenerator,
    )

_LAZY_SUBMODULES: dict[str, tuple[str, ...]] = {
    "ewm_engine.aiops.chaos": ("ChaosMeshHarness",),
    "ewm_engine.aiops.data": (
        "STANDARD_SRE_METRICS",
        "JaegerCollector",
        "LogParser",
        "PrometheusCollector",
    ),
    "ewm_engine.aiops.evaluation": (
        "STANDARD_MICROSERVICES",
        "AIOpsEvaluationMetrics",
        "AIOpsWorldModelEvaluator",
        "FullAIOpsWorldModelBaseline",
        "IncidentEpisode",
        "IncidentPrediction",
        "PearsonRCABaseline",
        "ThresholdAlertBaseline",
        "build_microservice_incident_episode",
        "compute_cascade_f1",
    ),
    "ewm_engine.aiops.models": (
        "AIOpsWorldModel",
        "CascadeFailurePredictor",
        "CascadePredictionOutput",
        "STGCNEncoder",
    ),
    "ewm_engine.aiops.rca": ("CausalRCA", "CausalRCAResult"),
    "ewm_engine.aiops.remediation": (
        "OPAPolicyEvaluation",
        "OPAPolicyValidator",
        "RemediationGenerator",
    ),
}

_SYMBOL_TO_MODULE: dict[str, str] = {
    sym: mod for mod, syms in _LAZY_SUBMODULES.items() for sym in syms
}


def __getattr__(name: str) -> Any:
    mod_name = _SYMBOL_TO_MODULE.get(name)
    if mod_name is not None:
        mod = importlib.import_module(mod_name)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "STANDARD_MICROSERVICES",
    "STANDARD_SRE_METRICS",
    "AIOpsEvaluationMetrics",
    "AIOpsWorldModel",
    "AIOpsWorldModelEvaluator",
    "CascadeFailurePredictor",
    "CascadePredictionOutput",
    "CausalRCA",
    "CausalRCAResult",
    "ChaosMeshHarness",
    "FullAIOpsWorldModelBaseline",
    "IncidentEpisode",
    "IncidentPrediction",
    "JaegerCollector",
    "LogParser",
    "OPAPolicyEvaluation",
    "OPAPolicyValidator",
    "PearsonRCABaseline",
    "PrometheusCollector",
    "RemediationGenerator",
    "STGCNEncoder",
    "ThresholdAlertBaseline",
    "build_microservice_incident_episode",
    "compute_cascade_f1",
]
