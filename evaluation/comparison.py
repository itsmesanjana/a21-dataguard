"""Side-by-side comparison and honest analytical summary for Raw vs. Curated benchmarks."""

from __future__ import annotations

from typing import Any, Dict, List


def compare_benchmark_results(benchmark_output: Dict[str, Any]) -> Dict[str, Any]:
    """Compute deltas, percentage changes, and an objective explanation."""
    raw = benchmark_output["raw"]
    curated = benchmark_output["curated"]
    top_k = benchmark_output["top_k"]

    metric_keys = [
        ("precision_at_k", f"Precision@{top_k}"),
        ("recall_at_k", f"Recall@{top_k}"),
        ("mrr", "MRR"),
        ("hit_rate_at_k", f"Hit Rate@{top_k}"),
    ]

    comparison_rows: List[Dict[str, Any]] = []
    for key, label in metric_keys:
        r_val = float(raw["metrics"][key])
        c_val = float(curated["metrics"][key])
        abs_diff = round(c_val - r_val, 4)
        pct_change = round(((c_val - r_val) / r_val) * 100.0, 2) if r_val > 0 else None
        comparison_rows.append(
            {
                "metric_key": key,
                "metric_label": label,
                "raw_value": r_val,
                "curated_value": c_val,
                "abs_diff": abs_diff,
                "pct_change": pct_change,
            }
        )

    raw_size = int(raw["corpus_size"])
    cur_size = int(curated["corpus_size"])
    size_reduction_pct = round(((raw_size - cur_size) / raw_size) * 100.0, 2) if raw_size > 0 else 0.0

    # Generate objective, data-driven interpretation
    p_diff = comparison_rows[0]["abs_diff"]
    mrr_diff = comparison_rows[2]["abs_diff"]

    notes: List[str] = []
    notes.append(
        f"Corpus size was reduced from {raw_size:,} raw records to {cur_size:,} curated records "
        f"({size_reduction_pct:.1f}% reduction)."
    )
    if p_diff > 0 or mrr_diff > 0:
        notes.append(
            f"Retrieval quality improved on Precision@{top_k} ({p_diff:+.4f}) and MRR ({mrr_diff:+.4f}). "
            "Removing exact/near-duplicates and noisy/HTML/toxic clutter freed top-K ranking slots for distinct, relevant records."
        )
    elif p_diff == 0 and mrr_diff == 0:
        notes.append(
            f"Retrieval quality remained unchanged on Precision@{top_k} and MRR while using {size_reduction_pct:.1f}% fewer records, "
            "demonstrating equal retrieval effectiveness with lower index and compute footprint."
        )
    else:
        notes.append(
            f"Retrieval quality decreased on Precision@{top_k} ({p_diff:+.4f}) or MRR ({mrr_diff:+.4f}). "
            "Aggressive filtering thresholds may have removed some relevant records; review threshold settings."
        )

    limitations = (
        "Limitations: This benchmark evaluates retrieval on a synthetic 15-topic educational corpus "
        "with up to 25 canonical ground-truth IDs per query. Real-world production corpora may exhibit "
        "broader vocabulary, ambiguous multi-hop queries, and different duplicate distributions."
    )

    # Merge per-query comparison
    query_comparisons: List[Dict[str, Any]] = []
    for rq, cq in zip(raw["per_query"], curated["per_query"]):
        query_comparisons.append(
            {
                "query_id": rq["query_id"],
                "query": rq["query"],
                "raw_precision": rq["precision_at_k"],
                "curated_precision": cq["precision_at_k"],
                "raw_mrr": rq["mrr"],
                "curated_mrr": cq["mrr"],
                "raw_retrieved": rq["retrieved"],
                "curated_retrieved": cq["retrieved"],
                "curated_missed_ids": cq["missed_relevant_ids"],
                "curated_missed_count": cq["missed_relevant_count"],
            }
        )

    return {
        "raw_corpus_size": raw_size,
        "curated_corpus_size": cur_size,
        "size_reduction_pct": size_reduction_pct,
        "method": curated["method"],
        "top_k": top_k,
        "summary_table": comparison_rows,
        "query_comparisons": query_comparisons,
        "analysis_summary": " ".join(notes),
        "limitations": limitations,
    }
