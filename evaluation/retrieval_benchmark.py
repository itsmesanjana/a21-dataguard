"""Downstream retrieval benchmark comparing Raw vs. Curated datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.near_duplicates import compute_embeddings
from evaluation.metrics import hit_rate_at_k, mean_metric, precision_at_k, recall_at_k, reciprocal_rank


@dataclass
class CorpusIndex:
    """In-memory retrieval index for a single dataset (raw or curated)."""

    name: str
    record_ids: List[str]
    texts: List[str]
    embeddings: Optional[np.ndarray]
    tfidf_vectorizer: Optional[TfidfVectorizer]
    tfidf_matrix: Any
    method: str


def _build_index(
    name: str,
    df: pd.DataFrame,
    text_col: str,
    id_col: str = "record_id",
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
    offline_mode: bool = False,
) -> CorpusIndex:
    record_ids = df[id_col].astype(str).tolist()
    texts = [str(t) if t is not None else "" for t in df[text_col].tolist()]

    if not texts:
        return CorpusIndex(
            name=name,
            record_ids=[],
            texts=[],
            embeddings=np.zeros((0, 384), dtype=np.float32),
            tfidf_vectorizer=None,
            tfidf_matrix=None,
            method="empty",
        )

    emb, method, _ = compute_embeddings(
        texts,
        model_name=model_name,
        batch_size=batch_size,
        offline_mode=offline_mode,
    )
    if emb is not None:
        return CorpusIndex(
            name=name,
            record_ids=record_ids,
            texts=texts,
            embeddings=emb,
            tfidf_vectorizer=None,
            tfidf_matrix=None,
            method=method,
        )

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True)
    mat = vec.fit_transform(texts)
    return CorpusIndex(
        name=name,
        record_ids=record_ids,
        texts=texts,
        embeddings=None,
        tfidf_vectorizer=vec,
        tfidf_matrix=mat,
        method="lexical_tfidf_fallback",
    )


def _query_index(
    index: CorpusIndex,
    queries: List[str],
    top_k: int,
    model_name: str = "all-MiniLM-L6-v2",
    offline_mode: bool = False,
) -> Tuple[List[List[Tuple[str, float, str]]], str]:
    if not index.record_ids:
        return [[] for _ in queries], index.method

    if index.embeddings is not None:
        q_emb, method, _ = compute_embeddings(queries, model_name=model_name, offline_mode=offline_mode)
        if q_emb is not None:
            sims = q_emb @ index.embeddings.T  # Cosine similarity (both L2-normalized)
            results: List[List[Tuple[str, float, str]]] = []
            k_eff = min(top_k, len(index.record_ids))
            for row_sim in sims:
                top_idx = np.argsort(-row_sim)[:k_eff]
                results.append(
                    [(index.record_ids[i], round(float(row_sim[i]), 4), index.texts[i][:200]) for i in top_idx]
                )
            return results, method

    # TF-IDF fallback (must use index's fitted vectorizer)
    assert index.tfidf_vectorizer is not None and index.tfidf_matrix is not None
    q_mat = index.tfidf_vectorizer.transform(queries)
    sims = cosine_similarity(q_mat, index.tfidf_matrix)
    results = []
    k_eff = min(top_k, len(index.record_ids))
    for row_sim in sims:
        top_idx = np.argsort(-row_sim)[:k_eff]
        results.append(
            [(index.record_ids[i], round(float(row_sim[i]), 4), index.texts[i][:200]) for i in top_idx]
        )
    return results, "lexical_tfidf_fallback"


def evaluate_retrieval_on_corpus(
    index: CorpusIndex,
    benchmark_queries: List[Dict[str, Any]],
    top_k: int = 5,
    model_name: str = "all-MiniLM-L6-v2",
    offline_mode: bool = False,
) -> Dict[str, Any]:
    """Run all benchmark queries against a CorpusIndex and compute IR metrics."""
    query_texts = [str(q["query"]) for q in benchmark_queries]
    retrieved_per_q, method_used = _query_index(
        index,
        query_texts,
        top_k=top_k,
        model_name=model_name,
        offline_mode=offline_mode,
    )

    p_scores: List[float] = []
    r_scores: List[float] = []
    mrr_scores: List[float] = []
    hr_scores: List[float] = []
    per_query: List[Dict[str, Any]] = []

    for q_obj, retrieved in zip(benchmark_queries, retrieved_per_q):
        rel_set = {str(rid) for rid in q_obj.get("relevant_record_ids", [])}
        ret_ids = [item[0] for item in retrieved]

        p_k = precision_at_k(ret_ids, rel_set, top_k)
        r_k = recall_at_k(ret_ids, rel_set, top_k)
        rr = reciprocal_rank(ret_ids, rel_set, top_k)
        hr = hit_rate_at_k(ret_ids, rel_set, top_k)

        p_scores.append(p_k)
        r_scores.append(r_k)
        mrr_scores.append(rr)
        hr_scores.append(hr)

        missed = sorted(list(rel_set - set(ret_ids)))
        per_query.append(
            {
                "query_id": q_obj.get("query_id", ""),
                "query": q_obj.get("query", ""),
                "precision_at_k": round(p_k, 4),
                "recall_at_k": round(r_k, 4),
                "mrr": round(rr, 4),
                "hit_rate": round(hr, 4),
                "retrieved": [
                    {
                        "rank": rank,
                        "record_id": rid,
                        "score": score,
                        "is_relevant": rid in rel_set,
                        "snippet": snippet,
                    }
                    for rank, (rid, score, snippet) in enumerate(retrieved, start=1)
                ],
                "missed_relevant_ids": missed[:10],
                "missed_relevant_count": len(missed),
            }
        )

    return {
        "corpus_name": index.name,
        "corpus_size": len(index.record_ids),
        "method": method_used,
        "top_k": top_k,
        "metrics": {
            "precision_at_k": round(mean_metric(p_scores), 4),
            "recall_at_k": round(mean_metric(r_scores), 4),
            "mrr": round(mean_metric(mrr_scores), 4),
            "hit_rate_at_k": round(mean_metric(hr_scores), 4),
        },
        "per_query": per_query,
    }


def run_raw_vs_curated_benchmark(
    raw_df: pd.DataFrame,
    curated_df: pd.DataFrame,
    benchmark_queries: List[Dict[str, Any]],
    top_k: int = 5,
    model_name: str = "all-MiniLM-L6-v2",
    offline_mode: bool = False,
) -> Dict[str, Any]:
    """Build identical indexes for Raw and Curated corpora and evaluate both."""
    raw_text_col = "original_text" if "original_text" in raw_df.columns else "text"
    cur_text_col = "cleaned_text" if "cleaned_text" in curated_df.columns else raw_text_col

    raw_index = _build_index(
        "Raw Dataset",
        raw_df,
        text_col=raw_text_col,
        model_name=model_name,
        offline_mode=offline_mode,
    )
    curated_index = _build_index(
        "Curated Dataset",
        curated_df,
        text_col=cur_text_col,
        model_name=model_name,
        offline_mode=offline_mode,
    )

    raw_eval = evaluate_retrieval_on_corpus(
        raw_index, benchmark_queries, top_k=top_k, model_name=model_name, offline_mode=offline_mode
    )
    curated_eval = evaluate_retrieval_on_corpus(
        curated_index, benchmark_queries, top_k=top_k, model_name=model_name, offline_mode=offline_mode
    )

    return {
        "raw": raw_eval,
        "curated": curated_eval,
        "top_k": top_k,
        "query_count": len(benchmark_queries),
        "seed": 42,
    }
