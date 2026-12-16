"""Tests for IR evaluation metrics and Raw vs. Curated retrieval benchmark."""

import pandas as pd

from evaluation.comparison import compare_benchmark_results
from evaluation.metrics import hit_rate_at_k, precision_at_k, recall_at_k, reciprocal_rank
from evaluation.retrieval_benchmark import run_raw_vs_curated_benchmark


def test_ir_metrics_calculations():
    retrieved = ["D2", "D1", "D3", "D4", "D5"]
    relevant = {"D1", "D4", "D9"}

    assert precision_at_k(retrieved, relevant, k=4) == 0.5
    assert abs(recall_at_k(retrieved, relevant, k=4) - (2 / 3)) < 1e-6
    assert reciprocal_rank(retrieved, relevant, k=5) == 0.5  # First relevant is at rank 2
    assert hit_rate_at_k(retrieved, relevant, k=1) == 0.0
    assert hit_rate_at_k(retrieved, relevant, k=2) == 1.0


def test_raw_vs_curated_benchmark_execution():
    raw_df = pd.DataFrame(
        {
            "record_id": ["R1", "R2", "R3", "R4"],
            "original_text": [
                "LoRA freezes pretrained weights and trains low-rank matrices to save GPU memory.",
                "LoRA freezes pretrained weights and trains low-rank matrices to save GPU memory.",
                "   ",
                "B-Tree indexes speed up SQL range queries.",
            ],
        }
    )
    curated_df = pd.DataFrame(
        {
            "record_id": ["R1", "R4"],
            "cleaned_text": [
                "LoRA freezes pretrained weights and trains low-rank matrices to save GPU memory.",
                "B-Tree indexes speed up SQL range queries.",
            ],
        }
    )
    queries = [
        {"query_id": "Q1", "query": "How does LoRA save GPU memory?", "relevant_record_ids": ["R1"]},
        {"query_id": "Q2", "query": "How do B-Tree indexes speed up SQL?", "relevant_record_ids": ["R4"]},
    ]
    bench = run_raw_vs_curated_benchmark(raw_df, curated_df, queries, top_k=2, offline_mode=True)
    comp = compare_benchmark_results(bench)
    assert comp["raw_corpus_size"] == 4
    assert comp["curated_corpus_size"] == 2
    assert len(comp["summary_table"]) == 4
    assert comp["summary_table"][0]["curated_value"] >= comp["summary_table"][0]["raw_value"]
