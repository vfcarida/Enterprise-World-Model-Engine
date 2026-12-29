"""Reproducible OCEL 2.0 Procure-to-Pay (P2P) Case Study & External Replication Kit.

Demonstrates an end-to-end Apache-2.0 workflow without in-process AGPL dependencies:
1. Encodes an OCEL 2.0 Procure-to-Pay event log (`PurchaseRequisition`, `PurchaseOrder`,
   `GoodsReceipt`, `Invoice`, `Payment`) into SQLite via `StateEncoder` (`ADR-055`).
2. Verifies all 24 OCEL 2.0 relational constraints (`validate_ocel2_sqlite`) and exports
   canonical JSONOCEL 2.0 (`export_to_ocel_json`).
3. Loads historical process telemetry from SQLite (`load_ocel_historical_dataframe`) into
   `EngineCausalInterface` (DoWhy-GCM) on the structural DAG:
       approval_delay_hours -> invoice_cycle_hours -> late_payment_penalty_usd
4. Evaluates the policy intervention `do(approval_delay_hours = target_hours)` and emits
   a deterministic SHA-256 replication digest for third-party verification.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import networkx as nx
import numpy as np

from ewm_engine.causal.gcm_engine import EngineCausalInterface, load_ocel_historical_dataframe
from ewm_engine.core._canonical import canonical_sha256
from ewm_engine.core.ocel import (
    OcelEventRecord,
    OcelObjectRelation,
    OcelObjectTarget,
    StateEncoder,
    validate_ocel2_sqlite,
)


@dataclass(frozen=True)
class P2PCaseStudyResult:
    """Deterministic summary artifact for the OCEL 2.0 Procure-to-Pay case study."""

    n_orders: int
    seed: int
    ocel2_constraints_valid: bool
    sqlite_path: str
    jsonocel_path: str
    observational_mean_penalty_usd: float
    interventional_mean_penalty_usd: float
    estimated_penalty_reduction_usd: float
    intervened_approval_delay_variance: float
    replication_sha256: str


def build_p2p_ocel2_sqlite(
    sqlite_path: Path,
    *,
    n_orders: int = 120,
    seed: int = 42,
) -> Path:
    """Generate a deterministic OCEL 2.0 Procure-to-Pay SQLite store following PADS schema conventions."""
    rng = np.random.default_rng(seed)
    base_ts = 1_704_067_200.0  # 2024-01-01T00:00:00Z

    if sqlite_path.exists():
        sqlite_path.unlink()

    with StateEncoder(sqlite_path) as encoder:
        for idx in range(n_orders):
            req_id = f"PR-{idx:04d}"
            po_id = f"PO-{idx:04d}"
            gr_id = f"GR-{idx:04d}"
            inv_id = f"INV-{idx:04d}"
            pay_id = f"PAY-{idx:04d}"

            approval_delay = float(np.clip(rng.normal(loc=24.0, scale=6.0), 2.0, 72.0))
            invoice_cycle = float(12.0 + 1.5 * approval_delay + rng.normal(loc=0.0, scale=0.5))
            late_penalty = float(max(0.0, 2.5 * invoice_cycle - 40.0))

            t0 = base_ts + idx * 3600.0
            encoder.encode_event(
                OcelEventRecord(
                    event_id=f"ev_create_pr_{idx:04d}",
                    event_type="Create Purchase Requisition",
                    timestamp=t0,
                    attributes={"approval_delay_hours": approval_delay},
                    objects=(
                        OcelObjectTarget(
                            object_id=req_id,
                            object_type="PurchaseRequisition",
                            qualifier="creates",
                        ),
                    ),
                )
            )
            encoder.encode_event(
                OcelEventRecord(
                    event_id=f"ev_create_po_{idx:04d}",
                    event_type="Create Purchase Order",
                    timestamp=t0 + approval_delay * 3600.0,
                    attributes={"approval_delay_hours": approval_delay},
                    objects=(
                        OcelObjectTarget(
                            object_id=req_id,
                            object_type="PurchaseRequisition",
                            qualifier="references",
                        ),
                        OcelObjectTarget(
                            object_id=po_id,
                            object_type="PurchaseOrder",
                            qualifier="creates",
                        ),
                    ),
                    object_relations=(
                        OcelObjectRelation(
                            source_id=req_id,
                            target_id=po_id,
                            qualifier="generates",
                        ),
                    ),
                )
            )
            encoder.encode_event(
                OcelEventRecord(
                    event_id=f"ev_receive_goods_{idx:04d}",
                    event_type="Record Goods Receipt",
                    timestamp=t0 + (approval_delay + 6.0) * 3600.0,
                    attributes={},
                    objects=(
                        OcelObjectTarget(
                            object_id=po_id,
                            object_type="PurchaseOrder",
                            qualifier="fulfills",
                        ),
                        OcelObjectTarget(
                            object_id=gr_id,
                            object_type="GoodsReceipt",
                            qualifier="creates",
                        ),
                    ),
                    object_relations=(
                        OcelObjectRelation(
                            source_id=po_id,
                            target_id=gr_id,
                            qualifier="fulfilled_by",
                        ),
                    ),
                )
            )
            encoder.encode_event(
                OcelEventRecord(
                    event_id=f"ev_settle_invoice_{idx:04d}",
                    event_type="Clear Invoice Payment",
                    timestamp=t0 + invoice_cycle * 3600.0,
                    attributes={
                        "approval_delay_hours": approval_delay,
                        "invoice_cycle_hours": invoice_cycle,
                        "late_payment_penalty_usd": late_penalty,
                    },
                    objects=(
                        OcelObjectTarget(
                            object_id=po_id,
                            object_type="PurchaseOrder",
                            qualifier="settles",
                        ),
                        OcelObjectTarget(
                            object_id=inv_id,
                            object_type="Invoice",
                            qualifier="clears",
                        ),
                        OcelObjectTarget(
                            object_id=pay_id,
                            object_type="Payment",
                            qualifier="executes",
                        ),
                    ),
                    object_relations=(
                        OcelObjectRelation(
                            source_id=po_id,
                            target_id=inv_id,
                            qualifier="billed_by",
                        ),
                        OcelObjectRelation(
                            source_id=inv_id,
                            target_id=pay_id,
                            qualifier="paid_by",
                        ),
                    ),
                )
            )

    return sqlite_path


def run_p2p_case_study(
    output_dir: Path,
    *,
    n_orders: int = 120,
    target_approval_delay_hours: float = 4.0,
    n_intervention_samples: int = 400,
    seed: int = 42,
    input_sqlite: Path | None = None,
    assignment_mode: Literal["auto", "linear"] = "linear",
) -> P2PCaseStudyResult:
    """Execute the full OCEL 2.0 validation + DoWhy-GCM causal intervention study."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sqlite_path = (
        input_sqlite
        if input_sqlite is not None
        else build_p2p_ocel2_sqlite(
            output_dir / "ocel2_p2p.sqlite",
            n_orders=n_orders,
            seed=seed,
        )
    )

    satisfied, unsatisfied = validate_ocel2_sqlite(sqlite_path)
    ocel2_valid = len(unsatisfied) == 0 and len(satisfied) == 24
    jsonocel_path = output_dir / "ocel2_p2p.jsonocel"
    with StateEncoder(sqlite_path) as encoder:
        encoder.export_to_ocel_json(jsonocel_path)

    columns = ["approval_delay_hours", "invoice_cycle_hours", "late_payment_penalty_usd"]
    hist_df = load_ocel_historical_dataframe(sqlite_path, columns=columns).dropna()

    dag = nx.DiGraph(
        [
            ("approval_delay_hours", "invoice_cycle_hours"),
            ("invoice_cycle_hours", "late_payment_penalty_usd"),
        ]
    )
    causal_engine = EngineCausalInterface(dag=dag, seed=seed)
    causal_engine.assign_mechanisms(hist_df, assignment_mode=assignment_mode)

    interventional_df = causal_engine.simulate_intervention(
        target_node="approval_delay_hours",
        value=target_approval_delay_hours,
        n_samples=n_intervention_samples,
    )

    obs_mean = float(hist_df["late_payment_penalty_usd"].mean())
    int_mean = float(interventional_df["late_payment_penalty_usd"].mean())
    reduction = obs_mean - int_mean
    delay_var = float(interventional_df["approval_delay_hours"].var(ddof=0))

    digest_payload: dict[str, Any] = {
        "n_orders": len(hist_df),
        "seed": seed,
        "ocel2_valid": ocel2_valid,
        "observational_mean_penalty_usd": round(obs_mean, 4),
        "interventional_mean_penalty_usd": round(int_mean, 4),
        "intervened_approval_delay_variance": round(delay_var, 8),
    }
    digest = canonical_sha256(digest_payload)

    return P2PCaseStudyResult(
        n_orders=len(hist_df),
        seed=seed,
        ocel2_constraints_valid=ocel2_valid,
        sqlite_path=str(sqlite_path),
        jsonocel_path=str(jsonocel_path),
        observational_mean_penalty_usd=obs_mean,
        interventional_mean_penalty_usd=int_mean,
        estimated_penalty_reduction_usd=reduction,
        intervened_approval_delay_variance=delay_var,
        replication_sha256=digest,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the reproducible OCEL 2.0 Procure-to-Pay causal case study."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/ocel2_p2p_case_study"),
        help="Directory for OCEL 2.0 SQLite, JSONOCEL, and summary JSON outputs.",
    )
    parser.add_argument("--n-orders", type=int, default=120, help="Number of P2P orders.")
    parser.add_argument("--seed", type=int, default=42, help="Master deterministic seed.")
    parser.add_argument(
        "--input-sqlite",
        type=Path,
        default=None,
        help="Optional external OCEL 2.0 SQLite log (e.g., PADS/4TU P2P dataset).",
    )
    args = parser.parse_args()
    result = run_p2p_case_study(
        args.output_dir,
        n_orders=args.n_orders,
        seed=args.seed,
        input_sqlite=args.input_sqlite,
    )
    print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
