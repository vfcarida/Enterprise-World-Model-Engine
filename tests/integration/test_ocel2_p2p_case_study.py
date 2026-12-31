"""End-to-end integration test for the OCEL 2.0 Procure-to-Pay case study & replication kit."""

from __future__ import annotations

import json
from pathlib import Path

from examples.ocel2_p2p_case_study import run_p2p_case_study


def test_ocel2_p2p_case_study_end_to_end_reproducibility(tmp_path: Path) -> None:
    """Verify 24-constraint OCEL 2.0 validity, causal penalty reduction, and deterministic SHA-256."""
    res1 = run_p2p_case_study(
        tmp_path / "run1",
        n_orders=80,
        target_approval_delay_hours=4.0,
        n_intervention_samples=250,
        seed=42,
    )
    res2 = run_p2p_case_study(
        tmp_path / "run2",
        n_orders=80,
        target_approval_delay_hours=4.0,
        n_intervention_samples=250,
        seed=42,
    )

    assert res1.ocel2_constraints_valid is True
    assert res1.n_orders == 80
    assert Path(res1.sqlite_path).exists()
    assert Path(res1.jsonocel_path).exists()

    # JSONOCEL 2.0 output contains expected object types and events
    ocel_json = json.loads(Path(res1.jsonocel_path).read_text(encoding="utf-8"))
    obj_types = {ot["name"] for ot in ocel_json["objectTypes"]}
    assert {"PurchaseRequisition", "PurchaseOrder", "GoodsReceipt", "Invoice", "Payment"}.issubset(
        obj_types
    )

    # Intervening do(approval_delay_hours=4.0) enforces zero variance and reduces late-payment penalty
    assert res1.intervened_approval_delay_variance == 0.0
    assert res1.interventional_mean_penalty_usd < res1.observational_mean_penalty_usd
    assert res1.estimated_penalty_reduction_usd > 40.0

    # Bit-exact replication digest across independent runs with identical seed
    assert res1.replication_sha256 == res2.replication_sha256
