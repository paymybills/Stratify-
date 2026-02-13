<p align="center">
  <h1 align="center">⚡ stratify</h1>
  <p align="center"><em>End-to-End Document Intelligence & Neural Semantic Retrieval System</em></p>
</p>

---

A **production-grade, bifurcated QA pipeline** that handles both scanned and digital PDFs through layout-aware semantic chunking, dense vector retrieval with cross-encoder reranking, and extractive answer synthesis — with closed-loop feedback mechanisms for continuous improvement.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        stratify Pipeline                            │
│                                                                         │
│  ┌──────────┐    ┌─────────────────────────────────────────────────┐    │
│  │          │    │            Document Ingestion                    │    │
│  │   PDF    │───▶│  ┌──────────────┐    ┌────────────────────┐    │    │
│  │  Input   │    │  │  Router      │───▶│  Digital Parser     │    │    │
│  │          │    │  │ (bifurcate)  │    │  (PyPDF)            │    │    │
│  └──────────┘    │  │              │───▶│  OCR Engine         │    │    │
│                  │  └──────────────┘    │  (Tesseract)        │    │    │
│                  │                      └────────┬───────────┘    │    │
│                  │                               │                │    │
│                  │                      ┌────────▼───────────┐    │    │
│                  │                      │  Layout Analyzer    │    │    │
│                  │                      │  (DocLayNet-style)  │    │    │
│                  │                      └────────┬───────────┘    │    │
│                  └───────────────────────────────┼───────────────┘    │
│                                                  │                     │
│                  ┌───────────────────────────────▼───────────────┐    │
│                  │         Semantic Chunking                      │    │
│                  │  Layout-aware · Overlap · Section boundaries   │    │
│                  └───────────────────────────────┬───────────────┘    │
│                                                  │                     │
│                  ┌───────────────────────────────▼───────────────┐    │
│                  │         Multi-Stage Retrieval Stack            │    │
│                  │                                                │    │
│                  │  ┌─────────┐  ┌────────┐  ┌──────────────┐   │    │
│                  │  │ Embed   │─▶│ FAISS  │─▶│ Dense Top-K  │   │    │
│                  │  │(MiniLM) │  │ Index  │  │  Retrieval   │   │    │
│                  │  └─────────┘  └────────┘  └──────┬───────┘   │    │
│                  │                                   │           │    │
│                  │                          ┌────────▼────────┐  │    │
│                  │                          │  Cross-Encoder  │  │    │
│                  │                          │    Reranker     │  │    │
│                  │                          └────────┬────────┘  │    │
│                  └───────────────────────────────────┼───────────┘    │
│                                                      │                 │
│                  ┌───────────────────────────────────▼───────────┐    │
│                  │       Extractive QA (RoBERTa-SQuAD2)          │    │
│                  └───────────────────────────────────┬───────────┘    │
│                                                      │                 │
│                  ┌───────────────────────────────────▼───────────┐    │
│                  │       Feedback & Evaluation                    │    │
│                  │  Confidence Gating · Failure Taxonomy · Logs   │    │
│                  └───────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────┘
```

## Key Features

| Feature | Description |
|---|---|
| **Bifurcated Ingestion** | Per-page routing — digital pages use fast native extraction, scanned pages go through OCR |
| **Layout-Aware Chunking** | Respects document structure (titles, paragraphs, tables, lists) for semantically coherent chunks |
| **Two-Stage Retrieval** | Dense bi-encoder retrieval (FAISS) → cross-encoder reranking for precision |
| **Extractive QA** | RoBERTa-based span extraction with multi-candidate aggregation |
| **Confidence Calibration** | Threshold-gated answers with graceful "I don't know" degradation |
| **Feedback Loops** | JSONL logging with failure taxonomy for offline analysis and continuous improvement |
| **Typed Configuration** | Pydantic-validated YAML config for every pipeline parameter |

## Installation

```bash
pip install -r requirements.txt
```

> **Note:** For scanned PDF support, install [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) and [Poppler](https://poppler.freedesktop.org/) separately.

## Quick Start

```bash
# Single question
python main.py --pdf document.pdf --question "What is the annual revenue?"

# Interactive mode
python main.py --pdf document.pdf --interactive

# With custom config
python main.py --pdf document.pdf -q "..." --config my_config.yaml

# Save index for reuse
python main.py --pdf document.pdf -q "..." --save-index
```

## Project Structure

```
stratify NLP/
├── config.yaml                    # Pipeline configuration
├── requirements.txt               # Dependencies
├── main.py                        # CLI entry point
├── stratify/
│   ├── config.py                  # Pydantic config loader
│   ├── pipeline.py                # Orchestrator
│   ├── ingestion/
│   │   ├── router.py              # PDF type detection & routing
│   │   ├── digital_parser.py      # Native text extraction
│   │   ├── ocr_engine.py          # Tesseract OCR
│   │   └── layout_analyzer.py     # DocLayNet-style segmentation
│   ├── chunking/
│   │   └── semantic_chunker.py    # Layout-aware chunking
│   ├── retrieval/
│   │   ├── embedder.py            # Sentence-Transformer encoder
│   │   ├── vector_store.py        # FAISS index management
│   │   ├── dense_retriever.py     # Dense top-k retrieval
│   │   └── reranker.py            # Cross-encoder reranking
│   ├── answer/
│   │   └── extractor.py           # Extractive QA
│   ├── feedback/
│   │   └── evaluator.py           # Confidence + failure analysis
│   └── utils/
│       └── logger.py              # Rich structured logging
└── tests/
    └── test_pipeline.py           # Unit + integration tests
```

## Configuration

All parameters are controlled via `config.yaml`:

| Section | Key Parameters |
|---|---|
| `ingestion` | `scanned_char_threshold`, `ocr_language` |
| `chunking` | `max_chunk_tokens`, `overlap_tokens`, `strategy` |
| `embedding` | `model_name`, `device` (auto/cpu/cuda) |
| `retrieval` | `top_k_dense`, `top_n_rerank`, `reranker_model` |
| `answer` | `model_name`, `max_answer_length` |
| `feedback` | `confidence_threshold`, `feedback_log_path` |

## Technology Stack

- **PyTorch** — tensor computation backbone
- **Hugging Face Transformers** — QA models (RoBERTa-SQuAD2)
- **Sentence-Transformers** — bi-encoder embeddings + cross-encoder reranking
- **FAISS** — approximate nearest neighbor search
- **LangChain** — document processing utilities
- **DocLayNet** — layout analysis inspiration
- **Tesseract** — OCR for scanned documents
- **Pydantic** — typed configuration validation
- **Rich** — terminal UI and structured logging
