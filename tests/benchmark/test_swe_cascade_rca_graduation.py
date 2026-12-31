"""Graduation verification tests for the SWE Dynamic RCA vertical (ADR-057)."""

from __future__ import annotations

from benchmarks.swe_cascade_rca import run_swe_cascade_rca_benchmark


def test_swe_cascade_rca_graduation_benchmark_beats_baselines_and_is_deterministic() -> None:
    """Verify DynamicRCASimulator exceeds static baselines, mitigates blast radius, and is bit-exact."""
    rep1 = run_swe_cascade_rca_benchmark(n_trials=12, seed=42)
    rep2 = run_swe_cascade_rca_benchmark(n_trials=12, seed=42)

    assert len(rep1.topologies_evaluated) == 3
    assert rep1.dynamic_rca_top1_accuracy >= 0.90
    assert rep1.dynamic_rca_top3_recall >= 0.95
    assert rep1.dynamic_rca_mrr >= 0.95
    assert rep1.dynamic_rca_top1_accuracy > rep1.static_pagerank_top1_accuracy
    assert rep1.dynamic_rca_top1_accuracy > rep1.degree_baseline_top1_accuracy
    assert rep1.circuit_breaker_blast_reduction_pct > 50.0
    assert rep1.benchmark_sha256 == rep2.benchmark_sha256
