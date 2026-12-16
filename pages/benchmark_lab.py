"""Benchmark Lab: Raw vs. Curated Downstream Retrieval Benchmark."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import get_settings
from evaluation.benchmark_dataset import load_benchmark_queries
from evaluation.comparison import compare_benchmark_results
from evaluation.retrieval_benchmark import run_raw_vs_curated_benchmark
from ui.charts import chart_benchmark_comparison
from ui.components import empty_state, metric_card, page_header, section_header
from ui.theme import render_html, safe_text

raw_df = st.session_state.get("raw_df")
result = st.session_state.get("curation_result")

page_header(
    "Benchmark Lab",
    "Controlled Raw vs. Curated retrieval evaluation using identical embeddings, queries, labels, and Top-K cutoffs.",
    badge="Evaluation",
    badge_tone="info",
)

if raw_df is None or result is None:
    empty_state(
        "Curation required before benchmarking",
        "Load a dataset and run the Curation Pipeline first so Benchmark Lab can compare your Raw and Curated corpora.",
        icon="🔬",
    )
    if st.button("Go to Curation Pipeline", type="primary"):
        st.switch_page("pages/curation_pipeline.py")
    st.stop()

settings = get_settings()
bench_path = settings.sample_dir / "benchmark_queries.json"
queries = load_benchmark_queries(bench_path)

# Check overlap between dataset record_ids and benchmark ground-truth IDs
processed_ids = set(result.processed_df["record_id"].astype(str).tolist())
all_gt_ids = {str(rid) for q in queries for rid in q.get("relevant_record_ids", [])}
overlap_count = len(processed_ids & all_gt_ids)

render_html(
    f'<div class="a21-card">'
    f'<strong>Benchmark Methodology:</strong> Both the Raw and Curated corpora are indexed using the exact same '
    f'encoder (<code>{safe_text(settings.embedding_model_name)}</code> or TF-IDF fallback), cosine similarity Top-K retrieval, '
    f'and <strong>{len(queries)}</strong> evaluation queries (fixed seed 42). '
    f'Matched ground-truth IDs in current dataset slice: <strong>{overlap_count}</strong>.'
    f'</div>'
)

if overlap_count == 0:
    st.warning(
        "The active dataset does not share record IDs with the built-in synthetic benchmark ground-truth (`SYN-*`). "
        "Load the built-in 5,200-record synthetic sample dataset to run the labelled retrieval benchmark."
    )

c1, c2 = st.columns([1, 2])
with c1:
    top_k = st.slider("Top-K Cutoff", min_value=1, max_value=20, value=5)
with c2:
    offline_bench = st.checkbox(
        "Use TF-IDF Lexical Fallback (faster / offline)",
        value=bool(st.session_state.get("offline_mode", False)),
    )

if st.button("Run Raw vs. Curated Retrieval Benchmark", type="primary", disabled=overlap_count == 0):
    with st.spinner("Indexing Raw and Curated corpora and evaluating retrieval queries..."):
        raw_subset = raw_df[raw_df["record_id"].astype(str).isin(processed_ids)].copy()
        bench_out = run_raw_vs_curated_benchmark(
            raw_df=raw_subset,
            curated_df=result.curated_df,
            benchmark_queries=queries,
            top_k=top_k,
            offline_mode=offline_bench,
        )
        comp = compare_benchmark_results(bench_out)
        st.session_state["benchmark_comparison"] = comp

comp = st.session_state.get("benchmark_comparison")
if comp is not None:
    section_header("Benchmark Overview", "Measured retrieval effectiveness across both corpora.")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        metric_card("Raw Corpus Size", f"{comp['raw_corpus_size']:,}", explanation="Before curation", icon="📦")
    with m2:
        metric_card(
            "Curated Corpus Size",
            f"{comp['curated_corpus_size']:,}",
            explanation="After curation",
            icon="✨",
            delta_text=f"-{comp['size_reduction_pct']:.1f}%",
            delta_positive=True,
        )
    with m3:
        metric_card("Retrieval Method", str(comp["method"]), explanation="Identical for both", icon="🧠")
    with m4:
        metric_card("Evaluation Queries", f"{len(comp['query_comparisons'])}", explanation=f"Cutoff K = {comp['top_k']}", icon="❓")

    summary_df = pd.DataFrame(comp["summary_table"])[
        ["metric_label", "raw_value", "curated_value", "abs_diff", "pct_change"]
    ]
    summary_df.columns = ["Metric", "Raw Dataset", "Curated Dataset", "Absolute Diff", "% Change"]

    col_chart, col_table = st.columns([1.2, 1])
    with col_chart:
        st.plotly_chart(chart_benchmark_comparison(comp), use_container_width=True)
    with col_table:
        section_header("Side-by-Side Metrics")
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
        st.info(comp["analysis_summary"])
        st.caption(comp["limitations"])

    st.divider()
    section_header("Query-Level Results & Retrieved Examples")
    q_rows = comp["query_comparisons"]
    q_table = pd.DataFrame(
        [
            {
                "Query ID": q["query_id"],
                "Query": q["query"],
                "Raw P@K": q["raw_precision"],
                "Curated P@K": q["curated_precision"],
                "Raw MRR": q["raw_mrr"],
                "Curated MRR": q["curated_mrr"],
                "Missed Relevant (Curated)": q["curated_missed_count"],
            }
            for q in q_rows
        ]
    )
    st.dataframe(q_table, use_container_width=True, hide_index=True)

    sel_qid = st.selectbox("Inspect Query Results", options=[q["query_id"] for q in q_rows])
    sel_q = next(q for q in q_rows if q["query_id"] == sel_qid)
    left, right = st.columns(2)
    with left:
        st.markdown("**Raw Corpus Top-K Retrieved**")
        st.dataframe(pd.DataFrame(sel_q["raw_retrieved"]), use_container_width=True, hide_index=True)
    with right:
        st.markdown("**Curated Corpus Top-K Retrieved**")
        st.dataframe(pd.DataFrame(sel_q["curated_retrieved"]), use_container_width=True, hide_index=True)
    if sel_q["curated_missed_ids"]:
        st.caption(f"Sample missed relevant IDs (Curated): {', '.join(sel_q['curated_missed_ids'])}")
