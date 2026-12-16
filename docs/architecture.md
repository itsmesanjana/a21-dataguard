# A21 DataGuard — System Architecture

## High-Level Pipeline Flow

```mermaid
flowchart TD
    A["Dataset Upload (CSV / JSON / TXT) or Synthetic Sample"] --> B["Ingestion & Schema Validation"]
    B --> C["Traceable Preprocessing (Unicode, HTML, URLs, Whitespace)"]
    C --> D["Exact Duplicate Detection (SHA-256)"]
    D --> E["Near-Duplicate Detection (all-MiniLM-L6-v2 + NearestNeighbors)"]
    E --> F["Language Detection (langdetect)"]
    F --> G["Length & Token Filtering"]
    G --> H["Toxicity Detection (Detoxify ML / Explicit Fallback)"]
    H --> I["PII Detection & Optional Redaction"]
    I --> J["Optional Domain Relevance Scoring"]
    J --> K["Explainable Quality Scoring Engine (0-100)"]
    K --> L["Decisions: Keep / Review / Reject"]
    L --> M["SQLite Persistence & Human Overrides"]
    L --> N["Quality Report Card (CSV / JSON / PDF)"]
    L --> O["Downstream Retrieval Benchmark (Raw vs. Curated)"]
```

## Module Responsibilities

- `config/settings.py`: Centralized environment settings, `PipelineConfig`, and normalized `QualityWeights`.
- `core/`: Stateless, testable ML & data processing modules orchestrated by `curation_pipeline.py`.
- `evaluation/`: Reproducible Top-K retrieval benchmark (`Precision@K`, `Recall@K`, `MRR`, `Hit Rate@K`).
- `database/`: SQLite persistence for datasets, runs, record decisions, human overrides, config presets, and versioned exports.
- `utils/`: Input validation, safe export path resolution, PII-safe logging, and CSV/JSON/PDF exporters.
- `pages/` & `ui/`: 8-page Streamlit SaaS interface with Plotly charts and light/dark theme support.
