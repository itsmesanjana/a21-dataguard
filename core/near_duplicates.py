"""Semantic near-duplicate detection using Sentence Transformers + NearestNeighbors.

Distinguishes:
- Exact duplicates (already flagged by exact_duplicates)
- Near-duplicates (cosine similarity >= near_dup_threshold)
- Semantically similar but independently useful records (useful_low <= sim < near_dup_threshold)

Provides an explicitly labelled TF-IDF lexical fallback if the embedding model
cannot be loaded.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from utils.logging_config import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def compute_embeddings(
    texts: List[str],
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
    offline_mode: bool = False,
) -> Tuple[Optional[np.ndarray], str, Optional[str]]:
    """Compute L2-normalized embeddings for a list of texts.

    Returns (embeddings_or_None, method_label, warning_message_or_None).
    """
    if not texts:
        return np.zeros((0, 384), dtype=np.float32), "semantic_sentence_transformer", None

    if offline_mode:
        return None, "lexical_tfidf_fallback", "Offline mode enabled: using TF-IDF lexical fallback instead of semantic embeddings."

    try:
        model = _load_sentence_transformer(model_name)
        emb = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(emb, dtype=np.float32), "semantic_sentence_transformer", None
    except Exception as exc:
        warning = (
            f"Could not load SentenceTransformer '{model_name}' ({type(exc).__name__}). "
            "Using explicitly labelled TF-IDF lexical similarity fallback."
        )
        logger.warning(warning)
        return None, "lexical_tfidf_fallback", warning


def _compute_tfidf_matrix(texts: List[str]):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True)
    return vectorizer.fit_transform(texts)


def detect_near_duplicates(
    df: pd.DataFrame,
    text_col: str = "cleaned_text",
    id_col: str = "record_id",
    near_dup_threshold: float = 0.88,
    useful_similar_low_threshold: float = 0.72,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
    offline_mode: bool = False,
    precomputed_embeddings: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any], Optional[np.ndarray]]:
    """Detect near-duplicates using batched embeddings and NearestNeighbors radius search."""
    out = df.copy()
    n_rows = len(out)

    # Initialize output columns
    out["is_near_duplicate"] = False
    out["is_semantically_similar_useful"] = False
    out["near_dup_group_id"] = ""
    out["near_dup_representative_id"] = ""
    out["near_dup_similarity"] = 0.0
    out["similarity_method"] = "none"

    if n_rows == 0:
        return out, {
            "method": "none",
            "warning": None,
            "near_duplicate_groups": 0,
            "near_duplicate_records": 0,
            "semantically_similar_useful_records": 0,
        }, None

    is_empty = out["is_empty"].tolist() if "is_empty" in out.columns else [not bool(str(t).strip()) for t in out[text_col]]
    is_exact = out["is_exact_duplicate"].tolist() if "is_exact_duplicate" in out.columns else [False] * n_rows

    # Eligible indices: non-empty and not already flagged as exact duplicate
    eligible_idx = [i for i in range(n_rows) if not is_empty[i] and not is_exact[i]]

    if len(eligible_idx) < 2:
        return out, {
            "method": "semantic_sentence_transformer",
            "warning": None,
            "near_duplicate_groups": 0,
            "near_duplicate_records": 0,
            "semantically_similar_useful_records": 0,
        }, precomputed_embeddings

    eligible_texts = [str(out.iloc[i][text_col]) for i in eligible_idx]
    eligible_ids = [str(out.iloc[i][id_col]) for i in eligible_idx]

    warning_msg: Optional[str] = None
    embeddings_full: Optional[np.ndarray] = precomputed_embeddings

    if embeddings_full is not None and len(embeddings_full) == n_rows:
        feature_matrix = embeddings_full[eligible_idx]
        method_label = "semantic_sentence_transformer"
    else:
        emb, method_label, warning_msg = compute_embeddings(
            eligible_texts,
            model_name=model_name,
            batch_size=batch_size,
            offline_mode=offline_mode,
        )
        if emb is not None:
            feature_matrix = emb
            # Store back into full-sized array aligned with df rows (zeros for ineligible)
            embeddings_full = np.zeros((n_rows, emb.shape[1]), dtype=np.float32)
            for pos, orig_i in enumerate(eligible_idx):
                embeddings_full[orig_i] = emb[pos]
        else:
            feature_matrix = _compute_tfidf_matrix(eligible_texts)
            embeddings_full = None

    # Efficient NearestNeighbors radius search (cosine distance = 1 - cosine_similarity)
    # Use useful_similar_low_threshold as the outer radius so we capture both near-dups and useful-similar
    outer_radius = max(0.01, min(1.0, 1.0 - useful_similar_low_threshold))
    nn = NearestNeighbors(radius=outer_radius, metric="cosine", algorithm="brute")
    nn.fit(feature_matrix)

    # Query in batches to keep memory bounded
    m = len(eligible_idx)
    near_adj: List[List[Tuple[int, float]]] = [[] for _ in range(m)]
    max_sim_to_other = np.zeros(m, dtype=np.float32)

    query_batch = 256
    for start in range(0, m, query_batch):
        end = min(start + query_batch, m)
        dists_list, idxs_list = nn.radius_neighbors(feature_matrix[start:end], return_distance=True)
        for offset, (dists, nbrs) in enumerate(zip(dists_list, idxs_list)):
            u = start + offset
            for dist, v in zip(dists, nbrs):
                v_int = int(v)
                if v_int == u:
                    continue
                sim = float(1.0 - dist)
                if sim > max_sim_to_other[u]:
                    max_sim_to_other[u] = sim
                if sim >= near_dup_threshold:
                    near_adj[u].append((v_int, sim))

    # Connected components over near_adj to form near-duplicate groups
    visited = [False] * m
    group_counter = 0
    near_dup_records = 0
    useful_similar_records = 0

    for u in range(m):
        orig_u = eligible_idx[u]
        out.iat[orig_u, out.columns.get_loc("similarity_method")] = method_label
        out.iat[orig_u, out.columns.get_loc("near_dup_similarity")] = round(float(max_sim_to_other[u]), 4)

        if visited[u]:
            continue
        if not near_adj[u]:
            # Check if semantically similar but independently useful
            if useful_similar_low_threshold <= max_sim_to_other[u] < near_dup_threshold:
                out.iat[orig_u, out.columns.get_loc("is_semantically_similar_useful")] = True
                useful_similar_records += 1
            continue

        # BFS to collect connected component
        component: List[int] = []
        queue = [u]
        visited[u] = True
        while queue:
            curr = queue.pop(0)
            component.append(curr)
            for nxt, _ in near_adj[curr]:
                if not visited[nxt]:
                    visited[nxt] = True
                    queue.append(nxt)

        if len(component) <= 1:
            continue

        group_counter += 1
        group_id = f"NEAR-{group_counter:04d}"

        # Choose the best representative: longest cleaned text (tie-break by earliest index)
        rep_u = max(component, key=lambda idx_pos: (len(eligible_texts[idx_pos]), -idx_pos))
        rep_id = eligible_ids[rep_u]

        for idx_pos in component:
            orig_idx = eligible_idx[idx_pos]
            out.iat[orig_idx, out.columns.get_loc("near_dup_group_id")] = group_id
            out.iat[orig_idx, out.columns.get_loc("near_dup_representative_id")] = rep_id
            if idx_pos != rep_u:
                out.iat[orig_idx, out.columns.get_loc("is_near_duplicate")] = True
                near_dup_records += 1

    stats = {
        "method": method_label,
        "warning": warning_msg,
        "near_duplicate_groups": int(group_counter),
        "near_duplicate_records": int(near_dup_records),
        "semantically_similar_useful_records": int(useful_similar_records),
    }
    return out, stats, embeddings_full
