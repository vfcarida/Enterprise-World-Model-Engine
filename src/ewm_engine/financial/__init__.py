"""Financial World Model (FWM) vertical package.

Uses PEP 562 lazy attribute loading (`__getattr__`) so importing lightweight
data or exact-Decimal ledger submodules never pulls optional `torch` dependencies.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ewm_engine.domains.finance import (
        AccountCategory,
        DoubleEntryConstraint,
        DoubleEntryLedgerDynamics,
        FinancialState,
        JournalEntry,
        JournalLine,
        LedgerAccount,
        LiquidityStressTestReport,
        benchmark_decimal_vs_float_rollout,
        build_corporate_treasury_engine,
        build_journal_action,
        create_default_treasury_state,
        run_liquidity_drain_stress_test,
    )
    from ewm_engine.financial.data import (
        FUNDAMENTAL_METRICS,
        REQUIRED_MARKET_COLUMNS,
        BitemporalSynchronizer,
        EDGARLoader,
        Market1TLoader,
    )
    from ewm_engine.financial.evaluation import (
        ARIMABaseline,
        BaselinePrediction,
        EvaluationMetrics,
        FinancialBacktester,
        FullFWMBaseline,
        GARCHBaseline,
        PredictOnlyJEPABaseline,
        RegimeEpisode,
        XGBoostBaseline,
        XGBoostEngineeredBaseline,
        build_historical_regime_episode,
        compute_coverage_calibration,
        compute_mae,
        compute_rank_ic,
    )
    from ewm_engine.financial.models import (
        CausalInterventionEmbedder,
        FinancialJEPAEncoder,
        FinancialJEPAPair,
        FinancialMetricsDecoder,
        FinancialPredictionOutput,
        FinancialTransitionPredictor,
        FinancialWorldModel,
        VICRegLoss,
        VICRegLossComponents,
        augment_cross_stock_mask,
        augment_time_warp,
        compute_rankme,
        sigreg_loss,
    )

_LAZY_SUBMODULES: dict[str, tuple[str, ...]] = {
    "ewm_engine.domains.finance": (
        "AccountCategory",
        "DoubleEntryConstraint",
        "DoubleEntryLedgerDynamics",
        "FinancialState",
        "JournalEntry",
        "JournalLine",
        "LedgerAccount",
        "LiquidityStressTestReport",
        "benchmark_decimal_vs_float_rollout",
        "build_corporate_treasury_engine",
        "build_journal_action",
        "create_default_treasury_state",
        "run_liquidity_drain_stress_test",
    ),
    "ewm_engine.financial.data": (
        "FUNDAMENTAL_METRICS",
        "REQUIRED_MARKET_COLUMNS",
        "BitemporalSynchronizer",
        "EDGARLoader",
        "Market1TLoader",
    ),
    "ewm_engine.financial.evaluation": (
        "ARIMABaseline",
        "BaselinePrediction",
        "EvaluationMetrics",
        "FinancialBacktester",
        "FullFWMBaseline",
        "GARCHBaseline",
        "PredictOnlyJEPABaseline",
        "RegimeEpisode",
        "XGBoostBaseline",
        "XGBoostEngineeredBaseline",
        "build_historical_regime_episode",
        "compute_coverage_calibration",
        "compute_mae",
        "compute_rank_ic",
    ),
    "ewm_engine.financial.models": (
        "CausalInterventionEmbedder",
        "FinancialJEPAEncoder",
        "FinancialJEPAPair",
        "FinancialMetricsDecoder",
        "FinancialPredictionOutput",
        "FinancialTransitionPredictor",
        "FinancialWorldModel",
        "VICRegLoss",
        "VICRegLossComponents",
        "augment_cross_stock_mask",
        "augment_time_warp",
        "compute_rankme",
        "sigreg_loss",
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
    "FUNDAMENTAL_METRICS",
    "REQUIRED_MARKET_COLUMNS",
    "ARIMABaseline",
    "AccountCategory",
    "BaselinePrediction",
    "BitemporalSynchronizer",
    "CausalInterventionEmbedder",
    "DoubleEntryConstraint",
    "DoubleEntryLedgerDynamics",
    "EDGARLoader",
    "EvaluationMetrics",
    "FinancialBacktester",
    "FinancialJEPAEncoder",
    "FinancialJEPAPair",
    "FinancialMetricsDecoder",
    "FinancialPredictionOutput",
    "FinancialState",
    "FinancialTransitionPredictor",
    "FinancialWorldModel",
    "FullFWMBaseline",
    "GARCHBaseline",
    "JournalEntry",
    "JournalLine",
    "LedgerAccount",
    "LiquidityStressTestReport",
    "Market1TLoader",
    "PredictOnlyJEPABaseline",
    "RegimeEpisode",
    "VICRegLoss",
    "VICRegLossComponents",
    "XGBoostBaseline",
    "XGBoostEngineeredBaseline",
    "augment_cross_stock_mask",
    "augment_time_warp",
    "benchmark_decimal_vs_float_rollout",
    "build_corporate_treasury_engine",
    "build_historical_regime_episode",
    "build_journal_action",
    "compute_coverage_calibration",
    "compute_mae",
    "compute_rank_ic",
    "compute_rankme",
    "create_default_treasury_state",
    "run_liquidity_drain_stress_test",
    "sigreg_loss",
]
