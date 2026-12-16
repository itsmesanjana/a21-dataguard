# A21 DataGuard — Training-Data Curation and Quality Scorer

**A21 DataGuard** is a production-grade AI/ML data-quality engineering platform built with Python, Streamlit, Sentence Transformers, Detoxify, Scikit-learn, Plotly, and SQLite. It ingests raw text datasets, detects exact and semantic near-duplicates, evaluates language, length, toxicity, PII, and domain relevance, assigns an explainable 0–100 quality score to every record, and proves curation impact through a controlled Raw-vs.-Curated downstream retrieval benchmark.

---

## 1. Project Overview & Problem Statement

Teams fine-tuning or indexing LLMs waste substantial compute and degrade model behavior on duplicated, noisy, toxic, empty, or off-language training records. **A21 DataGuard** provides an auditable, deterministic, and explainable curation pipeline that filters low-value data while preserving original text and quantifying downstream retrieval gains.

---

## 2. Solution Architecture

```mermaid
flowchart TD
    A["Upload (CSV/JSON/TXT) or 5,200-Record Sample"] --> B["Ingestion & Validation"]
    B --> C["Traceable Preprocessing"]
    C --> D["Exact Duplicates (SHA-256)"]
    D --> E["Near-Duplicates (all-MiniLM-L6-v2 + NearestNeighbors)"]
    E --> F["Language Detection (langdetect)"]
    F --> G["Length & Token Filtering"]
    G --> H["Toxicity Classifier (Detoxify)"]
    H --> I["PII Detection & Redaction"]
    I --> J["Optional Domain Relevance"]
    J --> K["Explainable Quality Scoring (0-100)"]
    K --> L["Keep / Review / Reject Decisions"]
    L --> M["SQLite Persistence & Overrides"]
    L --> N["Quality Report Card (CSV/JSON/PDF)"]
    L --> O["Retrieval Benchmark (Raw vs. Curated)"]
```

See [docs/architecture.md](docs/architecture.md) for module responsibilities.

---

## 3. Application Screenshots

### Overview Dashboard
![A21 DataGuard Overview](docs/screenshots/overview.png)

### Curation Pipeline (9-Stage Execution)
![A21 DataGuard Curation Pipeline](docs/screenshots/curation_pipeline.png)

---

## 4. Features

- **Premium SaaS UI & Design System**: Centralized component library ([ui/components.py](ui/components.py), [ui/theme.py](ui/theme.py), [ui/charts.py](ui/charts.py)) with clean light/dark themes, responsive metric cards, pipeline stage indicators, and zero raw-HTML leakage.
- **Multi-Format Ingestion**: CSV, JSON, JSONL, and TXT with automatic text-column detection, file size/extension validation, and missing-value handling.
- **Traceable Preprocessing**: Unicode NFC normalization, control-character removal, HTML stripping, URL normalization (`[URL]`), repeated-character collapsing, and whitespace normalization while preserving `original_text`.
- **Exact Duplicate Detection**: SHA-256 hashing over normalized text with duplicate group IDs and representative retention.
- **Semantic Near-Duplicate Detection**: Batched `all-MiniLM-L6-v2` embeddings + `NearestNeighbors` cosine radius search, distinguishing exact duplicates, near-duplicates, and semantically similar but independently useful records (with an explicitly labelled TF-IDF fallback).
- **Language & Length Filtering**: Deterministic `langdetect` with confidence/uncertainty flags and configurable multi-language support; character, word, and approximate token checks.
- **Toxicity Detection**: Pretrained `Detoxify` 6-category classifier (`toxicity`, `severe_toxicity`, `obscene`, `threat`, `insult`, `identity_attack`) with human-review band and explicitly labelled heuristic fallback.
- **Explainable Quality Scoring Engine (0–100)**: Normalized configurable weights across 6 core dimensions (+ optional domain relevance), separating hard exclusion rules from quality-ranking signals and producing `Keep` / `Review` / `Reject` decisions with human-readable explanations.
- **Record Inspector & Human Overrides**: Filterable record-level audit view with separate SQLite persistence for human review overrides.
- **Quality Report Card & Versioned Exports**: Interactive Plotly charts and downloadable CSV, JSON, and PDF report cards.
- **Downstream Retrieval Benchmark**: Controlled side-by-side comparison of Raw vs. Curated corpora using `Precision@K`, `Recall@K`, `MRR`, and `Hit Rate@K`.
- **Bonus Features**: Regex-based PII detection & configurable redaction (`[EMAIL]`, `[PHONE]`, `[SSN]`, `[CARD]`, `[IP]`), semantic domain relevance scoring, and versioned export history.

---

## 4. Technology Stack

- **Frontend**: Streamlit, Plotly
- **Data & ML**: Python 3.11+, Pandas, NumPy, Scikit-learn, Sentence Transformers (`all-MiniLM-L6-v2`), Hugging Face Transformers, PyTorch, `langdetect`, `detoxify`
- **Persistence & Export**: SQLite (`sqlite3`), ReportLab (PDF), CSV/JSON
- **Testing**: Pytest

---

## 5. Installation & Local Execution

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Regenerate the 5,200-record synthetic sample dataset
python data/sample/generate_sample_data.py

# 3. Run the automated test suite
python -m pytest -v

# 4. Launch the Streamlit application
streamlit run app.py
```

### Environment Variables (`.env.example`)
Copy `.env.example` to `.env` to customize paths, upload limits, or enable `A21_OFFLINE_MODE=true`. No paid API keys are required.

---

## 6. Synthetic Sample Dataset & Disclosure

The included `data/sample/sample_training_data.csv` (5,200 records) is **100% synthetically generated** via `data/sample/generate_sample_data.py` (fixed seed `42`). **It is not a real-world public dataset.**

Planted defects in the 5,200-record corpus:
- `clean`: 3,300
- `exact_duplicate`: 450
- `near_duplicate`: 350
- `noisy` (HTML tags, tracking URLs, repeated chars): 250
- `very_short`: 200
- `non_target_language` (ES, FR, DE, PT, HI, JA): 200
- `empty` / whitespace / null: 150
- `toxic`: 120
- `pii_embedded`: 100
- `very_long`: 80

---

## 7. Methodologies

### Quality Scoring Methodology
Each record is scored from 0 to 100 using normalized weights (default: Language 15, Length 10, Completeness 20, Readability 15, Toxicity Safety 20, Uniqueness 20). Hard exclusion rules (empty text, exact/near-duplicates, confirmed toxicity, language mismatch) map directly to `Reject`; borderline signals trigger `Review`.

### Duplicate Detection Methodology
1. **Exact**: Normalized lowercase/whitespace-collapsed SHA-256 hash; first occurrence is kept as representative.
2. **Near-Duplicate**: L2-normalized `all-MiniLM-L6-v2` embeddings searched via `NearestNeighbors(metric="cosine")` in batches; connected components above `near_dup_threshold` (default `0.88`) keep the longest representative and flag others.

### Benchmark Methodology
Both the **Raw** and **Curated** corpora are indexed using the exact same encoder, cosine similarity search, Top-K cutoff (`K=5`), and ground-truth query set (`data/sample/benchmark_queries.json`, 15 topic queries, up to 25 canonical relevant IDs per query).

---

## 8. Observed Benchmark Results

On a 600-record slice of the synthetic corpus evaluated with the TF-IDF fallback (`offline_mode=True`, `K=5`), curation reduced corpus size from **600** to **419** records (`30.2%` reduction) and improved retrieval metrics:

| Metric | Raw Dataset | Curated Dataset | Absolute Diff | % Change |
|---|---:|---:|---:|---:|
| Precision@5 | 0.0933 | 0.1200 | +0.0267 | +28.62% |
| Recall@5 | 0.0187 | 0.0240 | +0.0053 | +28.34% |
| MRR | 0.2133 | 0.2500 | +0.0367 | +17.21% |
| Hit Rate@5 | 0.4000 | 0.5333 | +0.1333 | +33.32% |

---

## 9. Assumptions, Limitations & Trade-Offs

- **Synthetic Evaluation**: Benchmark queries evaluate a 15-topic synthetic corpus; production corpora have broader domain ambiguity.
- **CPU Inference**: Running `Detoxify` and `all-MiniLM-L6-v2` on CPU is suitable for hundreds to a few thousand records per run; larger corpora (50k+) benefit from GPU acceleration or batching.
- **Model Requirements**: First-time online execution downloads ~90 MB (`all-MiniLM-L6-v2`) and ~418 MB (`Detoxify` checkpoint) into the local Hugging Face / PyTorch cache. Minimum recommended RAM: 4 GB (8 GB recommended).
- **Free Hosting**: Free-tier cloud hosts with 1 GB RAM may hit memory limits with both PyTorch models loaded simultaneously; use `A21_OFFLINE_MODE=true` for lightweight TF-IDF + heuristic execution.
- **PII Redaction**: Regex-based PII detection catches common email/phone/SSN/card/IP patterns and does not guarantee 100% PII coverage.

---

## 10. Future Improvements & Commercialization

- **Future Improvements**: FAISS/HNSW persistence for 100k+ record corpora, MinHash-LSH pre-filtering, custom fine-tuned domain classifiers, and async background worker queues.
- **Suggested Pricing Idea**: Open-source core (MIT) for local teams; SaaS tiers based on monthly curated record volume (e.g., Starter \$29/mo for 100k records, Pro \$149/mo for 2M records + audit logs & team review workflows).

---

## 11. AI Tools Disclosure

This application was architected and implemented with assistance from an AI coding assistant, with all ML pipelines, evaluation metrics, and automated tests verified by direct execution.
