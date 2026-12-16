"""Bonus B: Semantic domain relevance scoring."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config.settings import DOMAIN_DESCRIPTIONS
from core.near_duplicates import compute_embeddings


def score_domain_relevance(
    df: pd.DataFrame,
    target_domain: str = "Education",
    custom_description: str = "",
    text_col: str = "cleaned_text",
    model_name: str = "all-MiniLM-L6-v2",
    offline_mode: bool = False,
    precomputed_embeddings: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Score semantic relevance (0.0 to 1.0) of each record against a target domain."""
    out = df.copy()
    n = len(out)
    out["domain_relevance_score"] = 0.0
    out["domain_relevance_method"] = "none"

    if n == 0:
        return out, {"method": "none", "avg_relevance": 0.0}

    anchor = custom_description.strip() if custom_description.strip() else DOMAIN_DESCRIPTIONS.get(target_domain, target_domain)
    is_empty = out["is_empty"].tolist() if "is_empty" in out.columns else [not bool(str(t).strip()) for t in out[text_col]]
    non_empty_idx = [i for i, e in enumerate(is_empty) if not e]

    if not non_empty_idx:
        return out, {"method": "none", "avg_relevance": 0.0}

    texts = [str(out.iloc[i][text_col]) for i in non_empty_idx]
    anchor_emb, method_label, _ = compute_embeddings([anchor], model_name=model_name, offline_mode=offline_mode)

    if anchor_emb is not None:
        if precomputed_embeddings is not None and len(precomputed_embeddings) == n:
            rec_embs = precomputed_embeddings[non_empty_idx]
        else:
            rec_embs, method_label, _ = compute_embeddings(texts, model_name=model_name, offline_mode=offline_mode)

        if rec_embs is not None:
            sims = np.clip(rec_embs @ anchor_emb[0], 0.0, 1.0)
            for pos, orig_i in enumerate(non_empty_idx):
                out.iat[orig_i, out.columns.get_loc("domain_relevance_score")] = round(float(sims[pos]), 4)
                out.iat[orig_i, out.columns.get_loc("domain_relevance_method")] = method_label
            return out, {
                "method": method_label,
                "target_domain": target_domain,
                "avg_relevance": float(out["domain_relevance_score"].mean()),
            }

    # Explicit TF-IDF fallback
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=10000)
    mat = vec.fit_transform([anchor] + texts)
    sims = cosine_similarity(mat[1:], mat[0:1]).ravel()
    for pos, orig_i in enumerate(non_empty_idx):
        out.iat[orig_i, out.columns.get_loc("domain_relevance_score")] = round(float(np.clip(sims[pos], 0.0, 1.0)), 4)
        out.iat[orig_i, out.columns.get_loc("domain_relevance_method")] = "lexical_tfidf_fallback"

    return out, {
        "method": "lexical_tfidf_fallback",
        "target_domain": target_domain,
        "avg_relevance": float(out["domain_relevance_score"].mean()),
    }
