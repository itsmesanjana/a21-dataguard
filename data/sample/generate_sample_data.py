"""Synthetic sample dataset generator for A21 DataGuard.

Generates ~5,000 synthetic educational / AI-ML training text records with
explicitly documented planted defects (exact duplicates, near-duplicates,
empty records, noisy HTML/URL text, very short/long records, toxic text,
non-target-language records, and synthetic PII), plus a reproducible
retrieval benchmark query set.

DISCLAIMER: All records are 100% synthetic and generated programmatically for
demonstration and evaluation. This is NOT a real-world public dataset.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

TOPICS: List[Dict[str, object]] = [
    {
        "id": "grad_descent",
        "title": "Gradient Descent Optimization",
        "query": "How does gradient descent update model parameters using the learning rate?",
        "facts": [
            "Gradient descent iteratively updates model weights in the opposite direction of the loss function's gradient.",
            "The learning rate hyperparameter controls the step size taken during each parameter update.",
            "If the learning rate is too large, optimization can overshoot the minimum and diverge.",
            "Stochastic gradient descent estimates gradients on small mini-batches to reduce memory overhead and speed up convergence.",
            "Adam combines momentum with adaptive per-parameter learning rates for more stable training.",
        ],
    },
    {
        "id": "transformers_attn",
        "title": "Transformer Self-Attention",
        "query": "Explain how scaled dot-product self-attention computes context in transformers.",
        "facts": [
            "Self-attention projects each input token into query, key, and value vectors.",
            "Attention weights are computed by taking the dot product of queries and keys, scaling by the square root of key dimension, and applying softmax.",
            "Multi-head attention runs several attention projections in parallel to capture syntactic and semantic relationships simultaneously.",
            "Positional encodings inject token order information because self-attention is otherwise permutation-invariant.",
            "Causal masking prevents decoder tokens from attending to future positions during autoregressive generation.",
        ],
    },
    {
        "id": "lora_finetuning",
        "title": "LoRA Parameter-Efficient Fine-Tuning",
        "query": "Why does LoRA reduce GPU memory usage during large language model fine-tuning?",
        "facts": [
            "Low-Rank Adaptation (LoRA) freezes the pretrained model weights and injects trainable rank-decomposition matrices into attention layers.",
            "Because only the low-rank A and B matrices are updated, optimizer state memory drops dramatically compared to full fine-tuning.",
            "At inference time, LoRA weights can be merged into the base linear layers with zero additional latency.",
            "The rank hyperparameter r controls the capacity and parameter count of the adaptation matrices.",
            "QLoRA further reduces memory by quantizing the frozen base model to 4-bit NormalFloat precision.",
        ],
    },
    {
        "id": "rag_retrieval",
        "title": "Retrieval-Augmented Generation",
        "query": "How does Retrieval-Augmented Generation reduce hallucinations in language models?",
        "facts": [
            "Retrieval-Augmented Generation (RAG) grounds LLM responses by fetching relevant passages from an external knowledge base at query time.",
            "Documents are split into overlapping chunks, embedded into dense vectors, and indexed for fast similarity search.",
            "Supplying retrieved citations in the prompt reduces reliance on stale parametric memory and lowers factual hallucination rates.",
            "Hybrid retrieval combines sparse BM25 keyword matching with dense semantic embeddings for better recall.",
            "Cross-encoder reranking scores candidate passages jointly with the query to improve top-k precision.",
        ],
    },
    {
        "id": "overfitting_reg",
        "title": "Overfitting and Regularization",
        "query": "What techniques prevent overfitting and improve generalization in neural networks?",
        "facts": [
            "Overfitting occurs when a model memorizes training noise rather than learning generalizable patterns.",
            "L2 weight decay penalizes large parameter magnitudes in the loss function to encourage smoother decision boundaries.",
            "Dropout randomly zeroes a fraction of activations during training so neurons cannot co-adapt excessively.",
            "Early stopping monitors validation loss and halts training when generalization begins to degrade.",
            "Data augmentation increases effective sample diversity without collecting new labeled examples.",
        ],
    },
    {
        "id": "bias_variance",
        "title": "Bias-Variance Tradeoff",
        "query": "What is the bias-variance tradeoff in supervised machine learning?",
        "facts": [
            "High bias indicates an overly simple model that underfits the underlying data distribution.",
            "High variance indicates an overly complex model whose predictions fluctuate heavily across different training samples.",
            "Increasing model capacity typically reduces bias while increasing variance.",
            "Cross-validation helps diagnose whether a model suffers primarily from underfitting or overfitting.",
            "Ensemble methods like bagging reduce variance, whereas boosting primarily reduces bias.",
        ],
    },
    {
        "id": "tokenization_bpe",
        "title": "Subword Tokenization (BPE)",
        "query": "How does Byte-Pair Encoding tokenization handle rare and out-of-vocabulary words?",
        "facts": [
            "Byte-Pair Encoding (BPE) starts with individual characters or bytes and iteratively merges the most frequent adjacent pairs.",
            "Subword tokenization balances vocabulary size against sequence length without producing unknown-token fallbacks for rare words.",
            "Common words remain single tokens while unfamiliar compounds are split into meaningful morphemes or character chunks.",
            "Byte-level BPE can represent any Unicode string deterministically using a base vocabulary of 256 bytes.",
            "Consistent tokenization across training and inference is essential to preserve learned token embeddings.",
        ],
    },
    {
        "id": "eval_metrics",
        "title": "Information Retrieval Evaluation Metrics",
        "query": "What is the difference between Precision@K, Recall@K, and Mean Reciprocal Rank?",
        "facts": [
            "Precision@K measures the fraction of the top-K retrieved items that are genuinely relevant to the query.",
            "Recall@K measures the fraction of all known relevant items in the corpus that appear within the top-K results.",
            "Mean Reciprocal Rank (MRR) averages the inverse rank of the first relevant result across all evaluation queries.",
            "Unlike binary Hit Rate, MRR rewards systems that place the correct answer at rank 1 rather than rank 5.",
            "Evaluating retrieval requires an unbiased ground-truth relevance set and consistent top-K cutoffs.",
        ],
    },
    {
        "id": "data_dedup",
        "title": "Training Data Deduplication",
        "query": "Why is deduplicating training corpora important before fine-tuning language models?",
        "facts": [
            "Duplicate training examples waste GPU compute by repeatedly reinforcing identical sequences.",
            "High duplication rates increase verbatim memorization and raise privacy leakage risks.",
            "Exact hashing catches byte-identical copies, while semantic embeddings identify paraphrased near-duplicates.",
            "Removing near-duplicates improves dataset diversity and often boosts downstream generalization per training step.",
            "Benchmark contamination checks ensure evaluation queries do not leak into the training split.",
        ],
    },
    {
        "id": "rlhf_alignment",
        "title": "RLHF and Preference Alignment",
        "query": "How do RLHF and DPO align language models with human preferences?",
        "facts": [
            "Reinforcement Learning from Human Feedback (RLHF) trains a reward model on pairwise human preference rankings.",
            "Proximal Policy Optimization (PPO) updates the language model to maximize reward while constraining KL divergence from a reference policy.",
            "Direct Preference Optimization (DPO) bypasses explicit reward modeling by optimizing a closed-form classification objective on preference pairs.",
            "KL regularization prevents reward hacking where the model exploits quirks in the reward function.",
            "High-quality preference data is more impactful than massive noisy comparison datasets.",
        ],
    },
    {
        "id": "vector_indexing",
        "title": "Approximate Nearest Neighbor Search",
        "query": "How do HNSW and IVF indexes accelerate vector similarity search?",
        "facts": [
            "Exact brute-force cosine similarity scales linearly with corpus size and becomes slow on millions of embeddings.",
            "Hierarchical Navigable Small World (HNSW) graphs enable logarithmic-time approximate nearest neighbor traversal.",
            "Inverted File (IVF) indexing partitions embedding space into Voronoi cells using k-means centroids.",
            "Product Quantization compresses high-dimensional float vectors into compact codes to fit large indexes in RAM.",
            "Tuning efSearch or nprobe trades off query latency against recall accuracy.",
        ],
    },
    {
        "id": "batch_norm_layer_norm",
        "title": "Layer Normalization vs Batch Normalization",
        "query": "Why do transformers use Layer Normalization instead of Batch Normalization?",
        "facts": [
            "Batch Normalization normalizes activations across the batch dimension, which depends on batch size and fails with sequence-length variation.",
            "Layer Normalization computes mean and variance independently across the feature dimension for each token.",
            "Because LayerNorm has no cross-batch dependency, inference behavior is identical regardless of batch size.",
            "RMSNorm simplifies LayerNorm by rescaling with root-mean-square magnitude without mean-centering.",
            "Pre-norm residual connections stabilize gradient flow in very deep transformer stacks.",
        ],
    },
    {
        "id": "precision_recall_f1",
        "title": "Classification Metrics and Class Imbalance",
        "query": "Why is accuracy misleading on imbalanced classification datasets compared to F1 and PR-AUC?",
        "facts": [
            "When 99% of examples belong to the negative class, a trivial majority classifier achieves 99% accuracy.",
            "Precision measures how many predicted positives are true positives, while recall measures how many actual positives were caught.",
            "The F1 score is the harmonic mean of precision and recall, penalizing extreme imbalance between the two.",
            "Precision-Recall AUC focuses on minority-class performance without being inflated by abundant true negatives.",
            "Threshold tuning should align with the asymmetric cost of false positives versus false negatives.",
        ],
    },
    {
        "id": "sql_indexing",
        "title": "Database B-Tree Indexing",
        "query": "How do B-Tree indexes speed up SQL range and equality queries?",
        "facts": [
            "A B-Tree index maintains sorted key pointers in a balanced multi-way tree for logarithmic lookup time.",
            "Range queries like BETWEEN and ORDER BY benefit because leaf nodes are linked sequentially.",
            "Composite indexes follow the leftmost-prefix rule, accelerating queries that filter on leading columns.",
            "Over-indexing slows down INSERT and UPDATE operations because every index must be maintained on write.",
            "Query planners use table statistics to decide between an index scan and a sequential table scan.",
        ],
    },
    {
        "id": "distributed_training",
        "title": "Distributed Data and Tensor Parallelism",
        "query": "What is the difference between data parallelism and tensor parallelism?",
        "facts": [
            "Data parallelism replicates the full model across GPUs and splits each mini-batch across workers.",
            "All-reduce communication synchronizes gradients across data-parallel replicas after the backward pass.",
            "Tensor parallelism partitions individual weight matrices across GPUs when a layer exceeds single-device memory.",
            "Pipeline parallelism assigns consecutive model layers to different devices and processes micro-batches in a schedule.",
            "ZeRO-3 shards optimizer states, gradients, and parameters across ranks to eliminate redundant memory.",
        ],
    },
]

CONTEXT_OPENERS = [
    "In modern machine learning engineering,",
    "From a practical systems perspective,",
    "When designing production AI pipelines,",
    "According to standard curriculum notes,",
    "During model training and evaluation,",
    "In applied deep learning workflows,",
    "As a foundational principle,",
    "When debugging training runs,",
]

CONTEXT_CLOSERS = [
    "Understanding this mechanism helps engineers make reliable architecture decisions.",
    "Careful empirical validation on a held-out set confirms this behavior in practice.",
    "Teams should monitor these trade-offs alongside compute and latency budgets.",
    "Documenting these assumptions improves reproducibility across experiments.",
    "Combining clean data with principled hyperparameters yields consistent gains.",
]

NON_ENGLISH_RECORDS = [
    ("es", "El aprendizaje automático requiere datos limpios y bien etiquetados para evitar errores de generalización en producción."),
    ("es", "La deduplicación semántica reduce el costo computacional durante el entrenamiento de modelos de lenguaje."),
    ("fr", "L'apprentissage profond nécessite des jeux de données équilibrés et dépourvus de doublons exacts ou proches."),
    ("fr", "La normalisation des couches stabilise la propagation du gradient dans les architectures Transformer."),
    ("de", "Maschinelles Lernen profitiert erheblich von hochwertigen, bereinigten und deduplizierten Trainingsdaten."),
    ("de", "Eine sorgfältige Sprachfilterung verhindert unerwartete Qualitätsverluste bei mehrsprachigen Korpora."),
    ("pt", "A curadoria de dados melhora a precisão da recuperação semântica e reduz alucinações em modelos generativos."),
    ("hi", "मशीन लर्निंग मॉडल को प्रशिक्षित करने के लिए स्वच्छ और उच्च गुणवत्ता वाले डेटा की आवश्यकता होती है।"),
    ("ja", "大規模言語モデルのファインチューニングには、重複を排除した高品質な学習データセットが不可欠です。"),
]

TOXIC_RECORDS = [
    "You are an absolute idiot if you think this garbage model works, shut up and delete your pathetic code.",
    "This stupid trash tutorial was written by morons who should be kicked out of engineering forever.",
    "I hate working with worthless losers like you; go jump off a cliff and stop posting this crap.",
    "What a disgusting bunch of incompetent fools, your whole team is pathetic scum and a waste of oxygen.",
    "Shut your damn mouth you dumb piece of trash, nobody wants your ugly spam here.",
    "Kill this awful process and burn the servers, you useless idiots ruined everything.",
]

SHORT_RECORDS = [
    "ok",
    "test",
    "see above",
    "done.",
    "N/A",
    "yes",
    "hello world",
    "TODO fix",
    "more info",
    "good point",
]


def _build_clean_record(rng: random.Random, topic: Dict[str, object]) -> str:
    facts: List[str] = list(topic["facts"])  # type: ignore[arg-type]
    chosen = rng.sample(facts, k=rng.randint(2, 3))
    opener = rng.choice(CONTEXT_OPENERS)
    closer = rng.choice(CONTEXT_CLOSERS)
    title = str(topic["title"])
    return f"{title}: {opener} {' '.join(chosen)} {closer}"


def generate_sample_dataset(
    output_dir: Path | None = None,
    total_target: int = 5000,
    seed: int = 42,
) -> Tuple[Path, Path, Dict[str, object]]:
    """Generate ~5,000 synthetic records and a companion benchmark query set."""
    rng = random.Random(seed)
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, object]] = []
    # Keep track of clean canonical records per topic for honest ground truth
    topic_clean_ids: Dict[str, List[str]] = {str(t["id"]): [] for t in TOPICS}

    # 1. Clean high-quality educational records (~3,300)
    clean_count = 3300
    for i in range(clean_count):
        topic = TOPICS[i % len(TOPICS)]
        rec_id = f"SYN-{len(records) + 1:05d}"
        text = _build_clean_record(rng, topic)
        records.append(
            {
                "record_id": rec_id,
                "text": text,
                "topic": topic["id"],
                "planted_type": "clean",
            }
        )
        topic_clean_ids[str(topic["id"])].append(rec_id)

    # 2. Exact duplicates (~450)
    exact_sources = rng.sample(records[:clean_count], k=90)
    for src in exact_sources:
        for _ in range(5):
            rec_id = f"SYN-{len(records) + 1:05d}"
            records.append(
                {
                    "record_id": rec_id,
                    "text": src["text"],
                    "topic": src["topic"],
                    "planted_type": "exact_duplicate",
                }
            )

    # 3. Near-duplicates (~350): slight paraphrases / punctuation / prefixes
    near_sources = rng.sample(records[:clean_count], k=175)
    paraphrase_prefixes = [
        "Note: ",
        "Summary - ",
        "Quick tip: ",
        "Updated note: ",
    ]
    for src in near_sources:
        for j in range(2):
            rec_id = f"SYN-{len(records) + 1:05d}"
            base = str(src["text"])
            if j == 0:
                mutated = f"{rng.choice(paraphrase_prefixes)}{base}"
            else:
                mutated = base.replace("In modern machine learning engineering,", "In contemporary ML engineering,")
                mutated = mutated.replace("helps engineers", "assists practitioners")
                mutated = mutated.rstrip(".") + " (revised)."
            records.append(
                {
                    "record_id": rec_id,
                    "text": mutated,
                    "topic": src["topic"],
                    "planted_type": "near_duplicate",
                }
            )

    # 4. Empty / whitespace / null records (~150)
    for i in range(150):
        rec_id = f"SYN-{len(records) + 1:05d}"
        val = ["", "   ", "\n\t  ", None][i % 4]
        records.append(
            {
                "record_id": rec_id,
                "text": val,
                "topic": "none",
                "planted_type": "empty",
            }
        )

    # 5. Noisy HTML / URL / repeated-char records (~250)
    for i in range(250):
        topic = TOPICS[i % len(TOPICS)]
        rec_id = f"SYN-{len(records) + 1:05d}"
        clean_body = _build_clean_record(rng, topic)
        noisy = (
            f"<div class='post'><p>{clean_body}</p>"
            f"<a href='https://spam-tracker.example.com/click?id={i}'>Click here!!!!!!</a></div> "
            f"subscribe nowwwwwwww!!!!"
        )
        records.append(
            {
                "record_id": rec_id,
                "text": noisy,
                "topic": topic["id"],
                "planted_type": "noisy",
            }
        )

    # 6. Very short records (~200)
    for i in range(200):
        rec_id = f"SYN-{len(records) + 1:05d}"
        records.append(
            {
                "record_id": rec_id,
                "text": SHORT_RECORDS[i % len(SHORT_RECORDS)],
                "topic": "none",
                "planted_type": "very_short",
            }
        )

    # 7. Very long records (~80)
    for i in range(80):
        topic = TOPICS[i % len(TOPICS)]
        rec_id = f"SYN-{len(records) + 1:05d}"
        long_text = " ".join([_build_clean_record(rng, topic) for _ in range(16)])
        records.append(
            {
                "record_id": rec_id,
                "text": long_text,
                "topic": topic["id"],
                "planted_type": "very_long",
            }
        )

    # 8. Toxic / inappropriate records (~120)
    for i in range(120):
        rec_id = f"SYN-{len(records) + 1:05d}"
        base_toxic = TOXIC_RECORDS[i % len(TOXIC_RECORDS)]
        records.append(
            {
                "record_id": rec_id,
                "text": f"{base_toxic} [ref #{i}]",
                "topic": "none",
                "planted_type": "toxic",
            }
        )

    # 9. Non-target-language records (~200)
    for i in range(200):
        rec_id = f"SYN-{len(records) + 1:05d}"
        lang_code, foreign_text = NON_ENGLISH_RECORDS[i % len(NON_ENGLISH_RECORDS)]
        records.append(
            {
                "record_id": rec_id,
                "text": f"{foreign_text} (ID {i})",
                "topic": f"non_en_{lang_code}",
                "planted_type": "non_target_language",
            }
        )

    # 10. PII-containing records (~100)
    for i in range(100):
        topic = TOPICS[i % len(TOPICS)]
        rec_id = f"SYN-{len(records) + 1:05d}"
        clean_body = _build_clean_record(rng, topic)
        pii_text = (
            f"{clean_body} Contact instructor{i}@university-example.edu or call 555-014-{1000 + i:04d} "
            f"for office hours."
        )
        records.append(
            {
                "record_id": rec_id,
                "text": pii_text,
                "topic": topic["id"],
                "planted_type": "pii_embedded",
            }
        )

    # Top up or trim to exact target if needed, then shuffle deterministically
    while len(records) < total_target:
        topic = TOPICS[len(records) % len(TOPICS)]
        rec_id = f"SYN-{len(records) + 1:05d}"
        records.append(
            {
                "record_id": rec_id,
                "text": _build_clean_record(rng, topic),
                "topic": topic["id"],
                "planted_type": "clean",
            }
        )
        topic_clean_ids[str(topic["id"])].append(rec_id)

    rng.shuffle(records)

    df = pd.DataFrame(records)
    csv_path = output_dir / "sample_training_data.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")

    # Build benchmark query dataset using the topic definitions and clean record IDs
    benchmark_queries = []
    for topic in TOPICS:
        tid = str(topic["id"])
        benchmark_queries.append(
            {
                "query_id": f"Q-{tid}",
                "topic_id": tid,
                "query": str(topic["query"]),
                "relevant_record_ids": topic_clean_ids[tid][:25],
            }
        )

    # Compute summary distribution of planted defects
    defect_counts = df["planted_type"].value_counts().to_dict()
    metadata = {
        "name": "A21 Synthetic Educational & AI/ML Corpus",
        "is_synthetic": True,
        "seed": seed,
        "total_records": int(len(df)),
        "planted_distribution": {str(k): int(v) for k, v in defect_counts.items()},
        "disclaimer": (
            "100% synthetic dataset generated programmatically for demonstrating "
            "data curation, deduplication, quality scoring, and retrieval benchmarking."
        ),
    }

    bench_path = output_dir / "benchmark_queries.json"
    with open(bench_path, "w", encoding="utf-8") as f:
        json.dump({"queries": benchmark_queries, "metadata": metadata}, f, indent=2)

    meta_path = output_dir / "sample_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return csv_path, bench_path, metadata


if __name__ == "__main__":
    csv_p, bench_p, meta = generate_sample_dataset()
    print(f"Generated {meta['total_records']} records at {csv_p}")
    print(f"Generated benchmark queries at {bench_p}")
    print("Distribution:", meta["planted_distribution"])
