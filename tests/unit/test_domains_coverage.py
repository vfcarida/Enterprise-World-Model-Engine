"""Unit tests covering Finance ImmutableLedger and SWE DynamicRCASimulator branches."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pytest
from pydantic import ValidationError

from ewm_engine.core.ocel import StateEncoder
from ewm_engine.domains.finance.state import (
    ZERO_DECIMAL,
    AccountCategory,
    BalanceError,
    Entry,
    EntryDirection,
    FinancialState,
    ImmutableLedger,
    ImmutableTransaction,
    LedgerAccount,
    LedgerImmutabilityError,
    compute_probabilistic_financial_reward,
    to_exact_decimal,
)
from ewm_engine.domains.swe.dynamic_rca import (
    MAX_EIRWR_ITERATIONS,
    DynamicRCAError,
    DynamicRCASimulator,
)


@pytest.mark.unit
def test_finance_immutable_ledger_full_lifecycle_and_guards(tmp_path: Path) -> None:
    """Exercise ImmutableLedger creation, commit, OCEL encoding, reversal, and error guards."""
    with pytest.raises(TypeError, match="float"):
        to_exact_decimal(1.25)
    assert to_exact_decimal(10) == Decimal("10")
    assert to_exact_decimal("42.50") == Decimal("42.50")

    with pytest.raises(BalanceError, match="Assets == Liabilities"):
        ImmutableLedger(
            accounts={
                "cash": LedgerAccount(
                    account_id="cash",
                    name="Cash",
                    category=AccountCategory.ASSET,
                    balance=Decimal("100.00"),
                )
            }
        )

    db_path = tmp_path / "ledger_ocel.sqlite"
    with StateEncoder(db_path) as encoder:
        ledger = ImmutableLedger(ocel_encoder=encoder)
        ledger.register_account(
            LedgerAccount(
                account_id="cash",
                name="Cash",
                category=AccountCategory.ASSET,
                balance=ZERO_DECIMAL,
            )
        )
        with pytest.raises(LedgerImmutabilityError, match="already exists"):
            ledger.register_account(
                LedgerAccount(
                    account_id="cash",
                    name="Cash",
                    category=AccountCategory.ASSET,
                    balance=ZERO_DECIMAL,
                )
            )
        with pytest.raises(BalanceError, match="0 balance"):
            ledger.register_account(
                LedgerAccount(
                    account_id="bad_non_zero",
                    name="Bad",
                    category=AccountCategory.ASSET,
                    balance=Decimal("5.00"),
                )
            )

        with pytest.raises(KeyError, match="Unknown ledger account"):
            ledger.get_balance("missing")

        with pytest.raises(BalanceError, match="at least 2 entries"):
            ImmutableTransaction(
                transaction_id="tx_one_leg",
                entries=(
                    Entry(
                        account="cash",
                        magnitude=Decimal("10.00"),
                        direction=EntryDirection.DEBIT,
                        category=AccountCategory.ASSET,
                    ),
                ),
            )

        with pytest.raises(BalanceError, match="double-entry balance check"):
            ImmutableTransaction(
                transaction_id="tx_unbalanced",
                entries=(
                    Entry(
                        account="cash",
                        magnitude=Decimal("10.00"),
                        direction=EntryDirection.DEBIT,
                        category=AccountCategory.ASSET,
                    ),
                    Entry(
                        account="equity",
                        magnitude=Decimal("9.99"),
                        direction=EntryDirection.CREDIT,
                        category=AccountCategory.EQUITY,
                    ),
                ),
            )

        with pytest.deprecated_call(), pytest.raises((TypeError, ValidationError)):
            ImmutableTransaction(
                transaction_id="tx_float_ts",
                timestamp=1.5,  # type: ignore[arg-type]
                entries=(
                    Entry(
                        account="cash",
                        magnitude=Decimal("10.00"),
                        direction=EntryDirection.DEBIT,
                        category=AccountCategory.ASSET,
                    ),
                    Entry(
                        account="equity",
                        magnitude=Decimal("10.00"),
                        direction=EntryDirection.CREDIT,
                        category=AccountCategory.EQUITY,
                    ),
                ),
            )

        tx_fund = ImmutableTransaction(
            transaction_id="tx_fund_001",
            timestamp=Decimal("1700000000"),
            description="Initial equity funding",
            entries=(
                Entry(
                    account="cash",
                    magnitude=Decimal("500.00"),
                    direction=EntryDirection.DEBIT,
                    category=AccountCategory.ASSET,
                ),
                Entry(
                    account="common_equity",
                    magnitude=Decimal("500.00"),
                    direction=EntryDirection.CREDIT,
                    category=AccountCategory.EQUITY,
                ),
            ),
        )
        ocel_rec = ledger.commit(tx_fund)
        assert ocel_rec.event_id == "tx_fund_001"
        assert ledger.get_balance("cash") == Decimal("500.00")
        assert ledger.total_assets == Decimal("500.00")
        assert ledger.total_equity == Decimal("500.00")
        assert ledger.total_liabilities == ZERO_DECIMAL
        assert ledger.ownership_claims == Decimal("500.00")
        assert len(ledger.transactions) == 1
        assert "cash" in ledger.accounts

        with pytest.raises(TypeError, match="ImmutableTransaction"):
            ledger.commit("not_a_tx")  # type: ignore[arg-type]

        with pytest.raises(LedgerImmutabilityError, match="already committed"):
            ledger.commit(tx_fund)

        with pytest.raises(BalanceError, match="not registered"):
            ledger.commit(
                ImmutableTransaction(
                    transaction_id="tx_unreg",
                    entries=(
                        Entry(
                            account="cash",
                            magnitude=Decimal("10.00"),
                            direction=EntryDirection.DEBIT,
                        ),
                        Entry(
                            account="unknown_acc",
                            magnitude=Decimal("10.00"),
                            direction=EntryDirection.CREDIT,
                        ),
                    ),
                )
            )

        # Compensating reversal restores balances to exact zero
        rev = ledger.reverse_transaction("tx_fund_001", "tx_rev_001")
        assert rev.compensates_transaction_id == "tx_fund_001"
        assert ledger.get_balance("cash") == ZERO_DECIMAL
        assert ledger.total_assets == ZERO_DECIMAL

        with pytest.raises(KeyError, match="unknown transaction"):
            ledger.reverse_transaction("nonexistent_tx", "tx_rev_002")

        # Mutation/deletion safeguards
        with pytest.raises(LedgerImmutabilityError):
            ledger.update_transaction("tx_fund_001")
        with pytest.raises(LedgerImmutabilityError):
            ledger.delete_transaction("tx_fund_001")
        with pytest.raises(LedgerImmutabilityError):
            ledger["tx_fund_001"] = tx_fund
        with pytest.raises(LedgerImmutabilityError):
            del ledger["tx_fund_001"]

    with pytest.deprecated_call():
        assert compute_probabilistic_financial_reward() == ZERO_DECIMAL

    # FinancialState roundtrip with WorldState
    fin_state = FinancialState(
        accounts={
            "cash": LedgerAccount(
                account_id="cash",
                name="Cash",
                category=AccountCategory.ASSET,
                balance=Decimal("100.00"),
            ),
            "equity": LedgerAccount(
                account_id="equity",
                name="Equity",
                category=AccountCategory.EQUITY,
                balance=Decimal("100.00"),
            ),
        }
    )
    assert fin_state.is_balanced is True
    assert fin_state.accounting_discrepancy == ZERO_DECIMAL
    ws = fin_state.to_world_state()
    rebuilt = FinancialState.from_world_state(ws)
    assert rebuilt.get_balance("cash") == Decimal("100.00")


@pytest.mark.unit
def test_swe_dynamic_rca_validation_and_propagation() -> None:
    """Exercise DynamicRCASimulator hyperparameters, coercion errors, PageRank, and eIRWR loop."""
    dag = nx.DiGraph([("gateway", "auth"), ("auth", "db"), ("gateway", "orders")])

    # Parameter validation guards
    with pytest.raises(DynamicRCAError, match="r_base"):
        DynamicRCASimulator(dag, r_base=0.0)
    with pytest.raises(DynamicRCAError, match="beta"):
        DynamicRCASimulator(dag, beta=-1.0)
    with pytest.raises(DynamicRCAError, match="rho"):
        DynamicRCASimulator(dag, rho=1.5)
    with pytest.raises(DynamicRCAError, match="forward_weight"):
        DynamicRCASimulator(dag, forward_weight=-0.1)
    with pytest.raises(DynamicRCAError, match="restart_alpha"):
        DynamicRCASimulator(dag, restart_alpha=1.0)
    with pytest.raises(DynamicRCAError, match="max_iterations"):
        DynamicRCASimulator(dag, max_iterations=MAX_EIRWR_ITERATIONS + 1)

    bad_graph: Any = 12345
    with pytest.raises(DynamicRCAError, match=r"networkx\.DiGraph"):
        DynamicRCASimulator(bad_graph)

    # Adjacency mapping constructor
    sim = DynamicRCASimulator(
        {"gateway": ["auth", "orders"], "auth": ["db"], "db": [], "orders": []},
        r_base=0.85,
        beta=2.5,
        rho=0.8,
        max_iterations=40,
    )

    # Stress vector coercion & validation guards
    with pytest.raises(DynamicRCAError, match="numeric"):
        sim.compute_resilience({"db": "bad"})  # type: ignore[dict-item]
    with pytest.raises(DynamicRCAError, match="finite"):
        sim.compute_resilience({"db": -0.5})
    with pytest.raises(DynamicRCAError, match="length"):
        sim.compute_resilience([1.0, 2.0])
    with pytest.raises(DynamicRCAError, match="finite"):
        sim.compute_resilience([float("nan"), 0.0, 0.0, 0.0])

    zero_res = sim.compute_resilience([0.0, 0.0, 0.0, 0.0])
    assert np.allclose(zero_res, 0.85)

    p_mat = sim.build_transition_matrix({"db": 0.9, "auth": 0.4})
    row_sums = np.asarray(p_mat.sum(axis=1)).reshape(-1)
    assert np.allclose(row_sums, 1.0, atol=1e-9)

    # Simulate with mapping & with array, plus invalid inputs
    res_map = sim.simulate({"db": 0.95, "auth": 0.25, "gateway": 0.05})
    assert res_map.identified_origin == "db"
    assert res_map.iterations_run <= 40
    assert sum(res_map.final_scores.values()) == pytest.approx(1.0, abs=1e-6)
    assert res_map.static_pagerank_top1 in res_map.nodes

    # Array input path
    arr_anomaly = np.array([0.2, 0.9, 0.1, 0.05])
    res_arr = sim.simulate(arr_anomaly, steps=15)
    assert len(res_arr.timeline_scores) >= 2

    with pytest.raises(DynamicRCAError, match="steps"):
        sim.simulate({"db": 1.0}, steps=MAX_EIRWR_ITERATIONS + 1)
    with pytest.raises(DynamicRCAError, match="positive"):
        sim.simulate({"db": 0.0})
    with pytest.raises(DynamicRCAError, match="finite"):
        sim.simulate({"db": float("inf")})
    with pytest.raises(DynamicRCAError, match="length"):
        sim.simulate([1.0])
    with pytest.raises(DynamicRCAError, match="finite"):
        sim.simulate([-1.0, 0.0, 0.0, 0.0])
