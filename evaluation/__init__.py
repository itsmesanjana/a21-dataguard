"""Downstream retrieval benchmark and evaluation package."""

from evaluation.benchmark_dataset import load_benchmark_queries
from evaluation.comparison import compare_benchmark_results
from evaluation.metrics import hit_rate_at_k, mean_metric, precision_at_k, recall_at_k, reciprocal_rank
from evaluation.retrieval_benchmark import run_raw_vs_curated_benchmark

__all__ = [
    "load_benchmark_queries",
    "compare_benchmark_results",
    "hit_rate_at_k",
    "mean_metric",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "run_raw_vs_curated_benchmark",
]
