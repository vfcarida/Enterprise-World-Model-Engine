"""CascadeBench-aligned multi-topology SWE Dynamic RCA graduation benchmark (ADR-057).

Evaluates `DynamicRCASimulator` (eIRWR + DynaCausal anomaly-conditioned resilience
and backward retry-storm edges) across three canonical enterprise microservice
topologies against static reverse-PageRank and degree-centrality baselines, plus
a counterfactual circuit-breaker mitigation intervention reducing upstream blast radius.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from typing import Any

import networkx as nx
import numpy as np

from ewm_engine.core._canonical import canonical_sha256
from ewm_engine.domains.swe.dynamic_rca import DynamicRCASimulator


@dataclass(frozen=True)
class CascadeRCABenchmarkReport:
    """Deterministic graduation benchmark report for the SWE Dynamic RCA vertical."""

    n_trials: int
    seed: int
    topologies_evaluated: tuple[str, ...]
    dynamic_rca_top1_accuracy: float
    dynamic_rca_top3_recall: float
    dynamic_rca_mrr: float
    static_pagerank_top1_accuracy: float
    degree_baseline_top1_accuracy: float
    circuit_breaker_blast_reduction_pct: float
    benchmark_sha256: str


def _build_reference_topologies() -> dict[str, nx.DiGraph]:
    """Build three multi-tier microservice call graphs (caller -> callee)."""
    checkout_mesh = nx.DiGraph(
        [
            ("EdgeGateway", "AuthService"),
            ("EdgeGateway", "CheckoutAPI"),
            ("CheckoutAPI", "CartService"),
            ("CheckoutAPI", "PaymentService"),
            ("CheckoutAPI", "InventoryService"),
            ("PaymentService", "LedgerDB"),
            ("InventoryService", "CatalogDB"),
            ("AuthService", "SessionRedis"),
        ]
    )
    clearing_pipeline = nx.DiGraph(
        [
            ("IngressLB", "RiskEngine"),
            ("IngressLB", "OrderRouter"),
            ("OrderRouter", "ClearingCore"),
            ("RiskEngine", "FeatureStore"),
            ("ClearingCore", "SettlementLedger"),
            ("ClearingCore", "ComplianceAudit"),
            ("SettlementLedger", "PrimaryDB"),
        ]
    )
    regional_gateway = nx.DiGraph(
        [
            ("CDN", "APIGateway"),
            ("APIGateway", "SearchService"),
            ("APIGateway", "ProfileService"),
            ("APIGateway", "BillingService"),
            ("SearchService", "IndexShard"),
            ("BillingService", "TaxEngine"),
            ("TaxEngine", "ERPConnector"),
            ("ProfileService", "UserDB"),
        ]
    )
    return {
        "checkout_mesh": checkout_mesh,
        "clearing_pipeline": clearing_pipeline,
        "regional_gateway": regional_gateway,
    }


def _synthesize_cascade_anomalies(
    dag: nx.DiGraph,
    root_cause: str,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Synthesize realistic upstream retry-storm symptoms originating from `root_cause`."""
    rev = dag.reverse(copy=False)
    distances = nx.single_source_shortest_path_length(rev, root_cause)
    scores: dict[str, float] = {}
    for node in dag.nodes():
        if node == root_cause:
            scores[node] = float(1.0 + rng.uniform(0.05, 0.25))
        elif node in distances:
            hop = distances[node]
            # Secondary upstream retry-storm symptoms decay with hop distance
            scores[node] = float(max(0.02, 0.55 * (0.55 ** (hop - 1)) + rng.uniform(0.0, 0.08)))
        else:
            scores[node] = float(rng.uniform(0.0, 0.03))
    return scores


def run_swe_cascade_rca_benchmark(
    *,
    n_trials: int = 12,
    seed: int = 42,
) -> CascadeRCABenchmarkReport:
    """Execute deterministic multi-topology Dynamic RCA graduation benchmark."""
    rng = np.random.default_rng(seed)
    topologies = _build_reference_topologies()

    total_cases = 0
    rca_top1_hits = 0
    rca_top3_hits = 0
    rca_rr_sum = 0.0
    pagerank_top1_hits = 0
    degree_top1_hits = 0

    for topo_name in sorted(topologies):
        dag = topologies[topo_name]
        sim = DynamicRCASimulator(
            dag,
            r_base=0.85,
            beta=2.5,
            rho=0.75,
            forward_weight=0.15,
            restart_alpha=0.30,
            max_iterations=50,
        )
        # Candidate fault roots: downstream leaf or intermediate services with callers
        candidates = sorted(n for n in dag.nodes() if dag.in_degree(n) > 0)
        degree_top1 = max(sorted(dag.nodes()), key=lambda n: (dag.degree(n), n))

        for trial_idx in range(n_trials):
            root = candidates[trial_idx % len(candidates)]
            anomalies = _synthesize_cascade_anomalies(dag, root, rng)
            res = sim.simulate(anomalies)
            total_cases += 1

            ranked_nodes = [node for node, _score in res.ranked_root_causes]
            if res.identified_origin == root:
                rca_top1_hits += 1
            if root in ranked_nodes[:3]:
                rca_top3_hits += 1
            rank_pos = ranked_nodes.index(root) + 1
            rca_rr_sum += 1.0 / float(rank_pos)

            if res.static_pagerank_top1 == root:
                pagerank_top1_hits += 1
            if degree_top1 == root:
                degree_top1_hits += 1

    # Counterfactual circuit-breaker evaluation on checkout_mesh (fault at LedgerDB):
    # Shedding retry amplification (rho: 0.75 -> 0.05) reduces upstream EdgeGateway stress
    mesh = topologies["checkout_mesh"]
    fault_vec = {n: (10.0 if n == "LedgerDB" else 0.0) for n in mesh.nodes()}
    baseline_res = DynamicRCASimulator(mesh, r_base=0.85, beta=2.5, rho=0.75).simulate(fault_vec)
    mitigated_res = DynamicRCASimulator(mesh, r_base=0.85, beta=2.5, rho=0.05).simulate(fault_vec)
    upstream_base = float(
        baseline_res.final_scores["EdgeGateway"] + baseline_res.final_scores["CheckoutAPI"]
    )
    upstream_mit = float(
        mitigated_res.final_scores["EdgeGateway"] + mitigated_res.final_scores["CheckoutAPI"]
    )
    blast_reduction = (
        100.0 * (upstream_base - upstream_mit) / upstream_base if upstream_base > 0.0 else 0.0
    )

    top1_acc = rca_top1_hits / float(total_cases)
    top3_rec = rca_top3_hits / float(total_cases)
    mrr = rca_rr_sum / float(total_cases)
    pr_acc = pagerank_top1_hits / float(total_cases)
    deg_acc = degree_top1_hits / float(total_cases)

    digest_payload: dict[str, Any] = {
        "n_trials": n_trials,
        "seed": seed,
        "topologies": sorted(topologies),
        "dynamic_rca_top1_accuracy": round(top1_acc, 6),
        "dynamic_rca_top3_recall": round(top3_rec, 6),
        "dynamic_rca_mrr": round(mrr, 6),
        "static_pagerank_top1_accuracy": round(pr_acc, 6),
        "degree_baseline_top1_accuracy": round(deg_acc, 6),
        "circuit_breaker_blast_reduction_pct": round(blast_reduction, 4),
    }

    return CascadeRCABenchmarkReport(
        n_trials=n_trials,
        seed=seed,
        topologies_evaluated=tuple(sorted(topologies)),
        dynamic_rca_top1_accuracy=top1_acc,
        dynamic_rca_top3_recall=top3_rec,
        dynamic_rca_mrr=mrr,
        static_pagerank_top1_accuracy=pr_acc,
        degree_baseline_top1_accuracy=deg_acc,
        circuit_breaker_blast_reduction_pct=blast_reduction,
        benchmark_sha256=canonical_sha256(digest_payload),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the CascadeBench-aligned SWE Dynamic RCA graduation benchmark."
    )
    parser.add_argument("--n-trials", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = run_swe_cascade_rca_benchmark(n_trials=args.n_trials, seed=args.seed)
    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
