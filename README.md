# RAG System

A modular Retrieval-Augmented Generation (RAG) pipeline with hybrid search, grounded citation extraction, Docker support, and a retrieval + answer evaluation harness, built with Python 3.12 and FastAPI.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (offline)"]
        U[Upload] --> P["Process<br/>load · clean · chunk"] --> I["Index<br/>embed · Qdrant"]
    end
    subgraph Query["Question answering (online)"]
        Q[Question] --> R["Retriever<br/>dense · bm25 · hybrid · hybrid_rerank"]
        R --> PB["Prompt builder<br/>numbered passages"]
        PB --> L["LLM (OpenAI-compatible)"]
        L --> A["Answer + citations"]
    end
    I -.-> R
```

See [docs/architecture.md](docs/architecture.md) for the request flow and design decisions.

---

## Project Structure

```text
rag-system/
├── colab_embedding_server.ipynb       # Colab GPU server for remote embeddings & cross-encoder reranking
├── docker-compose.yml                 # Local Qdrant + FastAPI multi-container setup
├── Dockerfile                         # Container image for the FastAPI service
├── Makefile                           # Common dev, test, and Docker Compose shortcuts
├── pyproject.toml                     # Dependencies, Ruff, and Mypy configuration
├── .env.example                       # Environment variable template
├── data/                              # Local runtime data (contents ignored by git)
│   ├── raw/                           # Uploaded source files partitioned by project_id
│   ├── processed/                     # Cleaned & chunked documents (JSONL)
│   └── indexes/qdrant/                # Local persistent Qdrant storage (when VECTOR_DB_URL is unset)
├── docs/
│   ├── architecture.md                # Request flow and design decisions
│   └── decisions/                     # Architecture Decision Records (ADRs)
├── eval/
│   ├── golden_set.jsonl               # Annotated answerable benchmark questions (85)
│   ├── unanswerable.jsonl             # Out-of-scope questions for refusal testing (15)
│   ├── reports/                       # Retrieval benchmark JSON reports
│   └── answer_reports/                # Answer-generation + LLM-judge JSON reports
├── scripts/
│   ├── build_golden_set.py            # Interactive golden question builder from chunks
│   ├── annotate_answers.py            # Interactive sentence-level ground truth annotator
│   ├── rebuild.py                     # Re-process and re-index a project from raw files
│   ├── run_eval.py                    # Retrieval benchmark runner (Hit@k, MRR)
│   ├── run_answer_eval.py             # Answer + LLM-judge benchmark runner
│   ├── compare_reports.py             # Markdown summary table of retrieval reports
│   ├── compare_answer_reports.py      # Markdown summary table & flip diff of answer reports
│   ├── diff_reports.py                # Paired bootstrap significance test between retrieval reports
│   └── show_rows.py                   # Inspect individual answer-evaluation rows
├── src/
│   ├── main.py                        # FastAPI app, startup settings validation, 503 handler
│   ├── config.py                      # Pydantic Settings schema and .env validation
│   ├── api/
│   │   ├── dependencies.py            # Cached embedder, vector store, reranker, and LLM providers
│   │   ├── routes/                    # /api/health, /api/info, /api/data, /api/search, /api/ask
│   │   └── schemas/                   # Request/response Pydantic models
│   ├── core/
│   │   ├── chunking/                  # Fixed-size character chunker with overlap
│   │   ├── evaluation/                # Golden loader, shingle matching, retrieval & answer eval
│   │   ├── generation/                # Prompt builder, AnswerGenerator, [n] citation extractor
│   │   ├── indexing/                  # Batch embedding & Qdrant indexing
│   │   ├── ingestion/                 # Upload storage, text & PDF cleaning, incremental processing
│   │   │   └── loaders/               # File loaders for PDF, DOCX, HTML/HTM, TXT, MD, CSV
│   │   ├── llm/                       # LLMClient protocol, OpenAICompatibleLLM, settings factory
│   │   └── retrieval/                 # Dense, BM25, Hybrid (RRF), RerankingRetriever, factory
│   ├── models/                        # Domain schemas (Document, Chunk, Answer), enums, retry helper
│   └── stores/
│       ├── embedding/                 # RemoteEmbedder HTTP client
│       ├── reranking/                 # RemoteReranker HTTP client
│       └── vectordb/                  # QdrantStore (local disk or server URL)
└── tests/
    ├── conftest.py                    # FastAPI TestClient fixture with fake embedder & temp store
    └── unit/                          # Unit tests across ingestion, retrieval, LLM, API, and Docker
```

---

## Key Features

- **Multi-Format Ingestion & Cleaning**: Parses `.pdf` (page-aware via PyMuPDF, stripping page numbers, dotted table-of-contents pages, and repeated running headers), `.docx`, `.html`/`.htm`, `.txt`, `.md`, and `.csv`. Enforces allowed file types and maximum upload size (`FILE_MAX_SIZE` MB).
- **Incremental Processing & Chunking**: `FixedSizeChunker` splits cleaned documents by character window (`FILE_DEFAULT_CHUNK_SIZE`, `FILE_DEFAULT_OVERLAP_SIZE`) while tracking source name, page number, and character offsets. Unchanged raw files are skipped unless `?force=true` is passed.
- **Remote Embedding & Cross-Encoder Reranking**: `RemoteEmbedder` and `RemoteReranker` talk to an HTTP server with retry/backoff, paired with `colab_embedding_server.ipynb` running `BAAI/bge-base-en-v1.5` (768-dim) and `BAAI/bge-reranker-base` on a free Colab GPU via ngrok.
- **Flexible Qdrant Storage**: `QdrantStore` runs either in local persistent disk mode (`VECTOR_DB_PATH`) or against a Qdrant server (`VECTOR_DB_URL`), isolated per project collection (`project_{id}`) with `cosine` or `dot` distance.
- **Four Retrieval Modes**:
  - `dense`: vector similarity via Qdrant.
  - `bm25`: in-memory BM25 over processed chunks.
  - `hybrid`: Reciprocal Rank Fusion (RRF) combining dense and BM25 rankings.
  - `hybrid_rerank`: reranks the top 30 hybrid candidates using `RemoteReranker`.
- **Grounded Answer Generation**: `OpenAICompatibleLLM` calls any `/chat/completions` API (defaulting to Groq with `openai/gpt-oss-20b`), retries transient `429`/`5xx` errors, strips `<think>` blocks, supports optional `reasoning_effort`, maps `[n]` markers back to cited chunks, and returns a fixed refusal (`"I don't know based on the provided documents."`) when context is empty or insufficient.
- **Evaluation Harness (Retrieval & Answers)**:
  - Interactive golden-set creation (`build_golden_set.py`) and ground-truth sentence annotation (`annotate_answers.py`).
  - Retrieval evaluation (`run_eval.py`, `compare_reports.py`, `diff_reports.py`) with Hit@1/3/5/10, MRR, page Hit@5/MRR, latency, and paired bootstrap significance testing.
  - Answer evaluation with an LLM-as-a-judge (`run_answer_eval.py`, `compare_answer_reports.py`, `show_rows.py`) reporting `answer_rate`, `correct_rate`, `faithfulness`, `fully_supported_rate`, `context_hit_rate`, `citation_hit_rate`, `uncited_rate`, and `refusal_rate_unanswerable`, with partial progress resume and `--redo-errors`.

---

## Tech Stack

| Component | Technology | Description |
|---|---|---|
| **API Framework** | [FastAPI](https://fastapi.tiangolo.com/) + [Uvicorn](https://www.uvicorn.org/) | REST endpoints, OpenAPI docs, lifespan validation |
| **Config & Validation** | [Pydantic v2](https://docs.pydantic.dev/) + [Pydantic-Settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/) | Strict `.env` parsing, schema and settings validation |
| **Vector Database** | [Qdrant](https://qdrant.tech/) (`qdrant-client`) | Local disk persistence or Qdrant server via Docker |
| **Embeddings & Reranking** | Remote HTTP (`urllib.request`) + `colab_embedding_server.ipynb` | Serves `BAAI/bge-base-en-v1.5` & `BAAI/bge-reranker-base` |
| **LLM Generation & Judge** | OpenAI-compatible HTTP client (Groq default) | Configurable base URL, key, model, temperature, reasoning effort |
| **Document Loaders** | PyMuPDF (`fitz`), `python-docx`, `beautifulsoup4` | Text extraction and cleanup across 7 file extensions |
| **Containers** | Docker + Docker Compose + `Makefile` | Containerized API + Qdrant service orchestration |
| **Tooling & QA** | `uv`, Pytest, Pytest-Cov, Ruff, Mypy | Locked dependency management, linting, strict typing, unit tests |

---

## Getting Started

### Prerequisites

- **Python**: `3.12` (pinned in `.python-version`, requires `>=3.12`)
- **[uv](https://docs.astral.sh/uv/)**: Package and virtualenv manager
- **Docker & Docker Compose** *(optional)*: For running Qdrant or the full stack in containers

### Installation

```bash
git clone https://github.com/abuhussein1504/rag-system.git
cd rag-system
uv sync
```

### Configuration

Create `.env` from `.env.example`:

```bash
cp .env.example .env
```

Key settings in [src/config.py](src/config.py) and [.env.example](.env.example):

| Variable | Default | Notes |
|---|---|---|
| `DATA_DIR` | `"data"` | Root directory for `raw/` and `processed/` files |
| `FILE_ALLOWED_TYPES` | `["pdf","txt","md","csv","docx","html","htm"]` | JSON list of accepted extensions |
| `FILE_MAX_SIZE` | `10` | Max upload size in MB (`> 0`) |
| `FILE_DEFAULT_CHUNK_SIZE` | `1000` | Chunk size in characters (`> 0`) |
| `FILE_DEFAULT_OVERLAP_SIZE` | `200` | Overlap in characters (`< chunk size`) |
| `EMBEDDING_BACKEND` | `"remote"` | Currently `"remote"` |
| `EMBEDDING_MODEL_ID` | `"BAAI/bge-base-en-v1.5"` | Metadata label matching the remote embedder |
| `EMBEDDING_MODEL_SIZE` | `768` | Vector dimension matching Qdrant and the remote model |
| `REMOTE_EMBEDDER_URL` | *(required at boot)* | HTTP/HTTPS URL of the embedder & reranker server (e.g. Colab ngrok URL) |
| `VECTOR_DB_PATH` | `"data/indexes/qdrant"` | Local Qdrant path (used only when `VECTOR_DB_URL` is unset) |
| `VECTOR_DB_URL` | `None` | Qdrant server URL; overrides `VECTOR_DB_PATH` when set |
| `VECTOR_DB_DISTANCE_METHOD` | `"cosine"` | `"cosine"` or `"dot"` |
| `DEFAULT_RETRIEVER` | `"hybrid"` | `"dense"`, `"bm25"`, `"hybrid"`, or `"hybrid_rerank"` |
| `GENERATION_BACKEND` | `"openai_compatible"` | OpenAI-compatible chat completions client |
| `GENERATION_BASE_URL` | `"https://api.groq.com/openai/v1"` | Provider base URL |
| `GENERATION_API_KEY` | `None` | API key (required when calling `/api/ask` or `run_answer_eval.py`) |
| `GENERATION_MODEL_ID` | `"openai/gpt-oss-20b"` | Model used for answer generation |
| `GENERATION_TEMPERATURE` | `0.0` | Sampling temperature (`0.0`–`2.0`) |
| `GENERATION_REASONING_EFFORT` | `None` | Optional provider parameter (e.g. `"low"`, `"medium"`, `"high"`) |
| `JUDGE_MODEL_ID` | `None` *(set to `"openai/gpt-oss-120b"` in `.env.example`)* | Judge model for `run_answer_eval.py`; unset `JUDGE_*` fields inherit from `GENERATION_*` (temperature always `0.0`) |

### Run the API

Start the remote embedder server in `colab_embedding_server.ipynb`, put its URL into `REMOTE_EMBEDDER_URL` (and your key into `GENERATION_API_KEY`) in `.env`, then choose one of the run modes:

- **Local Python + local Qdrant on disk** (leave `VECTOR_DB_URL` commented out in `.env`):
  ```bash
  uv run uvicorn src.main:app --reload
  ```
- **Local Python + Docker Qdrant** (uncomment `VECTOR_DB_URL="http://localhost:6333"` in `.env`):
  ```bash
  make qdrant
  uv run uvicorn src.main:app --reload
  ```
- **Full Docker Compose stack** (`docker-compose.yml` sets `VECTOR_DB_URL=http://qdrant:6333` automatically):
  ```bash
  make up       # build & start qdrant + api
  make logs     # follow api logs
  make down     # stop containers
  ```

OpenAPI documentation:
- **Swagger UI**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **ReDoc**: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

---

## API Workflow & Endpoints

All document, search, and QA endpoints isolate storage and Qdrant collections by `project_id` (`^[A-Za-z0-9_-]{1,64}$`).

### 1. Health & App Info

```bash
curl "http://127.0.0.1:8000/api/health"
curl "http://127.0.0.1:8000/api/info/"
```

### 2. Upload Documents

Supported formats: `.pdf`, `.txt`, `.md`, `.csv`, `.docx`, `.html`, `.htm`.

```bash
curl -X POST "http://127.0.0.1:8000/api/data/upload/project_1" \
     -F "file=@/path/to/document.pdf"
```

### 3. Process & Chunk Documents

```bash
curl -X POST "http://127.0.0.1:8000/api/data/process/project_1?force=false"
```

### 4. Index Chunks into Qdrant

```bash
curl -X POST "http://127.0.0.1:8000/api/data/index/project_1"
```

### 5. Dense Search

```bash
curl -X POST "http://127.0.0.1:8000/api/search/project_1" \
     -H "Content-Type: application/json" \
     -d '{"query": "What is the primary conclusion?", "top_k": 5}'
```

### 6. Ask a Question (Grounded Answer + Citations)

`retriever` (optional) overrides `DEFAULT_RETRIEVER` per request (`dense`, `bm25`, `hybrid`, or `hybrid_rerank`).

```bash
curl -X POST "http://127.0.0.1:8000/api/ask/project_1" \
     -H "Content-Type: application/json" \
     -d '{"question": "How many vacation days do new employees get?", "top_k": 5}'
```

Example response (illustrative):

```json
{
  "answer": "New employees get 15 vacation days per year, accrued monthly [1]. Unused days can be carried over for up to 3 months [2].",
  "refused": false,
  "citations": [
    {
      "number": 1,
      "chunk_id": "3f9c1a7e5b20d4c8",
      "doc_id": "handbook",
      "source": "handbook.pdf",
      "page": 7,
      "snippet": "Section 4.2 Vacation. Full-time employees receive 15 days of paid vacation per year..."
    },
    {
      "number": 2,
      "chunk_id": "b81d6e02a9f4c735",
      "doc_id": "handbook",
      "source": "handbook.pdf",
      "page": 7,
      "snippet": "Unused vacation days may be carried over into the first three months of the next year..."
    }
  ]
}
```

Error handling:
- `404`: project has no indexed documents.
- `502`: language model failure (`LLMError`, e.g. unreachable endpoint, invalid key, or daily quota).
- `503`: vector database is unreachable (`ResponseHandlingException`).

### 7. Reset / Delete Data

```bash
# Scopes: raw | processed | vectors | all
curl -X DELETE "http://127.0.0.1:8000/api/data/project_1?scope=all"

# Delete all projects (requires confirm=true)
curl -X DELETE "http://127.0.0.1:8000/api/data?confirm=true"
```

---

## Evaluation Harness

### Build & Rebuild Data

```bash
# Re-process and re-index a project from raw files
uv run python -m scripts.rebuild --project 1

# Build golden question set from processed chunks
uv run python -m scripts.build_golden_set --project 1 --out eval/golden_set.jsonl

# Annotate sentence-level reference answers
uv run python -m scripts.annotate_answers --project 1 --src eval/golden_set.jsonl --out eval/golden_set_v2.jsonl
```

### Retrieval Evaluation

```bash
uv run python -m scripts.run_eval --project 1 --name 04_hybrid_rrf --retriever hybrid --k 10
uv run python -m scripts.compare_reports
uv run python -m scripts.diff_reports 02_clean_data 04_hybrid_rrf
```

### Answer & Judge Evaluation

```bash
uv run python -m scripts.run_answer_eval --project 1 --name 07_answers_prompt_v2 --retriever hybrid --top-k 5
uv run python -m scripts.compare_answer_reports 06_answers_hybrid 07_answers_prompt_v2
uv run python -m scripts.show_rows 07_answers_prompt_v2 q001 q075
```

---

## Results

Evaluated on a 69-page thesis (109 chunks) using 85 answerable questions (`eval/golden_set.jsonl`) and 15 unanswerable questions (`eval/unanswerable.jsonl`).

### Retrieval (`eval/reports/`)

| experiment | hit@1 | hit@5 | hit@10 | mrr | page_hit@5 | page_mrr | avg_latency_ms |
|---|---|---|---|---|---|---|---|
| `01_dense_baseline` | 0.482 | 0.682 | 0.847 | 0.574 | 0.788 | 0.643 | 2514.4 |
| `02_clean_data` | 0.447 | 0.718 | 0.835 | 0.555 | 0.824 | 0.628 | 3228.4 |
| `03_bm25_only` | 0.529 | 0.788 | 0.882 | 0.636 | 0.871 | 0.722 | 0.1 |
| `04_hybrid_rrf` | 0.471 | 0.812 | 0.906 | 0.610 | 0.871 | 0.708 | 1976.7 |
| `05_hybrid_rerank` | 0.518 | 0.718 | 0.871 | 0.612 | 0.812 | 0.725 | 2099.0 |

- **Data cleaning** (`02_clean_data`): no significant MRR change over baseline.
- **BM25 vs dense**: BM25 outperformed dense on this keyword-heavy question set.
- **Hybrid RRF vs clean dense (`02_clean_data`)**: statistically significant MRR gain (+0.007 to +0.105 via paired bootstrap) and highest recall (`hit@10 = 0.906`).
- **Cross-encoder reranker**: no significant MRR gain over hybrid (-0.079 to +0.081).

### Grounded Answers (`eval/answer_reports/`)

Run with `retriever=hybrid`, `top_k=5`, generator `openai/gpt-oss-20b`, and judge `openai/gpt-oss-120b`:

| report | correct_rate | faithfulness | fully_supported_rate | answer_rate | citation_hit_rate | uncited_rate | refusal_rate_unanswerable | judge_errors |
|---|---|---|---|---|---|---|---|---|
| `06_answers_hybrid` | 0.8706 | 0.9714 | 0.9012 | 0.9529 | 0.8025 | 0.0247 | 1.0 | 0 |
| `07_answers_prompt_v2` | 0.8706 | 0.9715 | 0.8902 | 0.9647 | 0.8171 | 0.0 | 1.0 | 0 |

Prompt v2 eliminated uncited answers (`0.0247` → `0.0`), raised `citation_hit_rate` (`0.8025` → `0.8171`) and `answer_rate` (`0.9529` → `0.9647`), and kept `1.0` refusal rate on all 15 unanswerable questions.

## Limitations

- Evaluated on a single 69-page thesis (109 chunks), so differences between methods are compressed.
- Questions are keyword-heavy (favoring BM25) and paraphrase robustness is not tested.
- Each question has one annotated answer passage, so equally valid passages elsewhere count as misses.
- Remote embeddings and reranking depend on an external server (`colab_embedding_server.ipynb` + ngrok).
- Scanned PDFs (image-only pages without embedded text) are not supported.

---

## Testing & Quality

Run lint, type checking, and the unit test suite (`tests/unit/`):

```bash
make check
```

Or run individually:

```bash
uv run ruff check .
uv run mypy src
uv run pytest -q
uv run pytest --cov=src
```

---

## License

This project is licensed under the [Apache License 2.0](LICENSE).
