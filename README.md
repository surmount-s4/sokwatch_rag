# SokWatch RAG

> **Agentic Retrieval-Augmented Generation** for cybersecurity log analysis.
> Answers natural-language questions by combining vector search, structured database querying, cross-source correlation, knowledge graph traversal, and LLM synthesis — all in one unified pipeline.

---

## Table of Contents

1. [What Is This?](#what-is-this)
2. [Architecture](#architecture)
3. [Complete Query Flow](#complete-query-flow)
4. [Ingestion Flow](#ingestion-flow)
5. [Project Structure](#project-structure)
6. [Prerequisites](#prerequisites)
7. [Setup — Ubuntu](#setup--ubuntu)
8. [Setup — Windows](#setup--windows)
9. [Configuration Reference](#configuration-reference)
10. [API Reference](#api-reference)
11. [Usage Examples](#usage-examples)
12. [Advanced Features](#advanced-features)
13. [Troubleshooting](#troubleshooting)

---

## What Is This?

SokWatch RAG is an **agentic retrieval system** built for security operations. It ingests firewall logs, EVTX files, PDFs, PCAP summaries, and other security documents into a vector store, then answers analyst questions using the best retrieval strategy automatically:

| Capability | What It Does |
|---|---|
| **Vector Search** | Semantic similarity search across ingested documents and logs |
| **Text-to-SQL** | Translates questions into SQL and runs them against PostgreSQL, ClickHouse, QuestDB |
| **Cross-Source Correlation** | Extracts entities (IPs, hashes, CVEs) and fans out to ALL data sources |
| **Knowledge Graph (GraphRAG)** | Traces multi-hop entity relationships via Neo4j |
| **Hybrid Search** | Combines BM25 lexical search with vector search using Reciprocal Rank Fusion |
| **Cross-Encoder Reranking** | Re-scores results with a BAAI/bge-reranker-base model for precision |
| **Multi-Step Retrieval** | Auto-reformulates queries when initial results are poor |
| **Feedback Logging** | Captures every query lifecycle to JSONL for analysis and tuning |

### Example Questions It Can Answer

```
"What IP addresses were involved in brute force attempts?"     → Hybrid Search + Correlation
"How many critical firewall alerts in the last 24 hours?"      → Text-to-SQL (PostgreSQL)
"Summarize the incident response playbook"                     → Full Document Summary
"What other hosts did 172.16.0.51 communicate with?"           → Knowledge Graph + Correlation
"Show events between 2pm and 4pm yesterday"                    → Temporal Range Search
"Compare alert patterns between two subnets"                   → Correlation + Graph Enrichment
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         FastAPI Server (:8100)                              │
│                                                                             │
│  POST /api/rag/query ─────► Query Analyzer (LLM)                           │
│                                  │                                          │
│                                  ▼                                          │
│                            RetrievalPlan                                    │
│                     (intent, strategy, filters)                             │
│                                  │                                          │
│                    ┌─────────────┼─────────────────┐                        │
│                    ▼             ▼                  ▼                        │
│              ┌──────────┐ ┌──────────┐      ┌─────────────┐                │
│              │  Vector   │ │ Text-to  │      │ Correlation │                │
│              │  Search   │ │   SQL    │      │   Engine    │                │
│              └────┬──────┘ └──────────┘      └──────┬──────┘                │
│                   │                                  │                       │
│              Multi-Step                        Knowledge                    │
│              Retriever                          Graph                       │
│              (reformulate                      (Neo4j)                      │
│               if needed)                                                    │
│                   │                                                         │
│              Cross-Encoder                                                  │
│              Reranker                                                       │
│                   │                                                         │
│              ┌────▼────┐                                                    │
│              │   LLM   │──────────► Answer                                  │
│              └─────────┘                                                    │
│                                                                             │
│  POST /api/rag/ingest ────► Ingestion Pipeline                              │
│                              MinIO ► Extract ► Classify ► Chunk ►           │
│                              Embed ► Qdrant + Knowledge Graph               │
│                                                                             │
│  Feedback Logger ──────────► data/feedback/*.jsonl                           │
└─────────────────────────────────────────────────────────────────────────────┘

External Services:
  • Ollama         — LLM inference + embeddings (mistral-nemo + nomic-embed-text)
  • Qdrant         — Vector database for semantic search
  • Neo4j          — Knowledge graph for entity relationships
  • MinIO          — Object storage (document source)
  • PostgreSQL     — Firewall analysis data
  • ClickHouse     — EVTX / PCAP analytics
  • QuestDB        — Time-series parsed logs
```

---

## Complete Query Flow

Here's what happens end-to-end when a user asks a question:

### Phase 1: Query Analysis

```
User: "Which IPs triggered the most firewall alerts?"
                    │
                    ▼
           ┌───────────────┐
           │ Query Analyzer │ ← LLM classifies intent + picks strategy
           │   (LLM call)   │
           └───────┬───────┘
                   │
                   ▼
           RetrievalPlan {
             intent: "structured",
             strategy: "db_query",
             rewritten_query: "Top IPs by alert count",
             target_db: "postgresql",
             confidence: 0.92,
             reasoning: "Aggregation query over firewall alerts"
           }
```

The **Query Analyzer** (`pipelines/query_analyzer.py`) uses the LLM to produce a structured `RetrievalPlan` with:

| Field | Purpose |
|---|---|
| `intent` | High-level category: `unstructured`, `structured`, `correlation`, `temporal` |
| `strategy` | Exact retrieval method: `vector_search`, `db_query`, `hybrid_search`, `temporal_range`, `full_doc_summary`, `correlation` |
| `rewritten_query` | Optimized version of the user's question |
| `target_db` | For SQL queries: `postgresql`, `clickhouse`, or `questdb` |
| `time_filter` | For temporal queries: start/end timestamps |
| `metadata_keys` | Metadata fields to filter on |
| `confidence` | 0–1 confidence score |

Falls back to keyword-based classification if the LLM call fails.

### Phase 2: Strategy Dispatch

Based on `strategy`, the **Query Router** (`router/query_router.py`) dispatches to the right pipeline:

| Strategy | Pipeline | What Happens |
|---|---|---|
| `vector_search` | Multi-Step → Unstructured RAG | Embed query → Qdrant search → Rerank → LLM answer |
| `hybrid_search` | Multi-Step → Hybrid (BM25 + Vector) | BM25 + Vector → RRF fusion → Rerank → LLM answer |
| `db_query` | Text-to-SQL | LLM generates SQL → Validate → Execute → Format |
| `temporal_range` | Unstructured RAG (temporal) | Time-filtered Qdrant search → Rerank → LLM answer |
| `full_doc_summary` | Unstructured RAG (summary) | Map-reduce summarization over all chunks |
| `correlation` | Correlation Engine + Knowledge Graph | Entity extraction → Fan-out to all DBs → Graph enrichment → LLM synthesis |

### Phase 3: Multi-Step Retrieval (if enabled)

For `vector_search` and `hybrid_search` strategies, the **Multi-Step Retriever** (`pipelines/multi_step.py`) wraps the pipeline:

```
Step 1: Normal retrieval
         │
         ▼
    Score check: top score < 0.5 OR chunks < 2?
         │
    NO ──┘──── YES
    │              │
    ▼              ▼
  Return     LLM reformulates query
  results    "login failures" → "authentication denied events"
                   │
                   ▼
             Step 2: Retry with new query
                   │
                   ▼
             Deduplicate + merge best results
```

### Phase 4: Cross-Encoder Reranking (if enabled)

After retrieval, results pass through the **Cross-Encoder Reranker** (`pipelines/reranker.py`):

```
Initial results (from Qdrant):    Reranked results:
  [0] score=0.82 (partially relevant)    [0] score=0.94 (highly relevant) ← was #3
  [1] score=0.79 (not great)             [1] score=0.87 (relevant) ← was #0
  [2] score=0.77 (decent)                [2] score=0.65 (okay) ← was #2
  [3] score=0.75 (actually the best)     [3] score=0.31 (not relevant) ← was #1
```

Uses `BAAI/bge-reranker-base` — a cross-encoder that reads (query, document) pairs jointly for much more accurate relevance scoring than embedding cosine similarity alone.

### Phase 5: LLM Synthesis

The final context (chunks + metadata + graph context) is sent to the LLM, which produces a cited, structured answer.

### Phase 6: Feedback Logging

Every query lifecycle is logged to `data/feedback/rag_feedback_YYYY-MM-DD.jsonl`:

```json
{
  "timestamp": "2026-02-18T14:30:00Z",
  "query": "Which IPs triggered the most alerts?",
  "strategy": "db_query",
  "intent": "structured",
  "confidence": 0.92,
  "latency_ms": 1240.5,
  "chunk_count": 0,
  "top_chunk_score": null,
  "reranked": false,
  "answer_length": 450
}
```

---

## Ingestion Flow

When you call `POST /api/rag/ingest`, here's the full pipeline:

```
MinIO Bucket
    │
    ▼
┌───────────────────┐
│  MinIO Loader      │  Scan bucket → list objects → download to temp
│  minio_loader.py   │
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  Content Classifier│  Sample first 20 lines → is this a log file or document?
│  content_classifier│  → "log" (structured timestamps) or "document" (prose)
└────────┬──────────┘
         │
    ┌────┴────┐
    ▼         ▼
┌────────┐ ┌──────────┐
│  Log   │ │ Document │
│Chunker │ │ Chunker  │
└───┬────┘ └────┬─────┘
    │           │
    │   ┌───────┘
    ▼   ▼
┌───────────────────┐
│  Embedding Service │  Batch embed all chunks (Ollama / local / OpenAI)
│  embedding_service │
└────────┬──────────┘
         │
    ┌────┴────┐
    ▼         ▼
┌────────┐ ┌──────────────┐
│ Qdrant │ │ Knowledge    │
│ Store  │ │ Graph (Neo4j)│
└────────┘ └──────────────┘
```

### Log Chunking (for security logs)

The **Log Chunker** (`ingestion/log_chunker.py`) is purpose-built for firewall, IDS, and system logs:

1. **Parse**: Auto-detects log format (syslog, JSON, CSV, CEF, EVTX) via `log_parsers.py`
2. **Group by time**: Groups log entries within configurable time windows (default: 60 seconds)
3. **Fuzzy template grouping**: Lines with Jaccard similarity ≥ 0.3 merge into the same chunk (reduces redundancy)
4. **Enrich metadata**: Extracts IPs, ports, HTTP methods, status codes into chunk metadata
5. **Summary chunk**: Creates one document-level summary chunk with file stats (date range, line count, content types)

### Document Chunking (for PDFs, DOCX, TXT, etc.)

The **Document Chunker** (`ingestion/chunker.py`) supports multiple strategies:

| Strategy | How It Works |
|---|---|
| `semantic` | Splits on topic boundaries using embedding similarity |
| `recursive` | Splits by paragraphs → sentences → words, respecting size limits |
| `fixed` | Fixed-size token windows with configurable overlap |

### Entity Extraction (during ingestion)

The **Entity Extractor** (`pipelines/entity_extractor.py`) uses regex to identify security entities in every chunk:

| Entity Type | Pattern Examples |
|---|---|
| IP | `192.168.1.1`, `10.0.0.0/24` |
| Domain | `evil.example.com` |
| Hash | MD5, SHA1, SHA256 |
| CVE | `CVE-2024-12345` |
| Hostname | `WIN-SERVER01` |
| Port | `:443`, `:8080` |

Extracted entities are stored in **chunk metadata** (for filtered search) and in the **Knowledge Graph** (for relationship traversal).

---

## Project Structure

```
sokwatch-rag/
│
├── .env                              # Environment configuration
├── config.py                         # All settings (Pydantic BaseSettings)
├── pyproject.toml                    # Python project metadata & dependencies
├── requirements.txt                  # Pip dependencies
├── docker-compose.qdrant.yml         # Docker Compose for Qdrant
│
├── api/
│   └── main.py                       # FastAPI app — all REST endpoints
│
├── frontend/
│   ├── index.html                    # Web UI (served by FastAPI)
│   ├── styles.css                    # UI styling
│   └── app.js                        # Chat interface + ingestion controls
│
├── router/
│   └── query_router.py               # Agentic query routing + strategy dispatch
│
├── pipelines/
│   ├── query_analyzer.py             # LLM-powered intent classification → RetrievalPlan
│   ├── unstructured_rag.py           # Vector RAG: ingest + query + temporal + hybrid
│   ├── text_to_sql.py                # LLM → SQL generation → validation → execution
│   ├── sql_validator.py              # SQL safety: whitelist, injection checks
│   ├── correlation.py                # Cross-source entity correlation engine
│   ├── entity_extractor.py           # Regex-based security entity extraction
│   ├── bm25_search.py                # BM25 lexical index + RRF fusion
│   ├── reranker.py                   # Cross-encoder reranking (BAAI/bge-reranker-base)
│   ├── multi_step.py                 # Query reformulation + retry logic
│   ├── knowledge_graph.py            # Neo4j graph: entities, relationships, traversal
│   └── feedback_logger.py            # Async JSONL query lifecycle logging
│
├── ingestion/
│   ├── minio_loader.py               # MinIO bucket scanner + downloader
│   ├── extractors.py                 # Text extraction (PDF, DOCX, TXT, HTML, etc.)
│   ├── content_classifier.py         # Auto-detect log vs document
│   ├── chunker.py                    # Document chunking (semantic/recursive/fixed)
│   ├── log_chunker.py                # Log-specific chunker (temporal + template grouping)
│   └── log_parsers.py                # Log format parsers (syslog, JSON, CSV, CEF)
│
├── embeddings/
│   └── embedding_service.py          # Embedding providers (Ollama / local / OpenAI)
│
├── schema/
│   └── catalog.py                    # Database schema catalog for Text-to-SQL
│
└── vectordb/
    └── qdrant_store.py               # Qdrant CRUD + multi-tenant filtered search
```

---

## Prerequisites

| Dependency | Version | Purpose | Required? |
|---|---|---|---|
| **Python** | 3.12+ | Runtime | ✅ Yes |
| **Ollama** | latest | LLM + Embeddings | ✅ Yes |
| **Qdrant** | latest | Vector database | ✅ Yes |
| **MinIO** | latest | Document source | ✅ Yes |
| **Docker** | 24+ | For Neo4j container | ⚡ For Knowledge Graph |
| **Neo4j** | 5 Community | Knowledge graph | ⚡ Optional |
| **PostgreSQL** | 14+ | Firewall analysis | ⚡ For Text-to-SQL |
| **ClickHouse** | 23+ | EVTX/PCAP analytics | ⚡ For Text-to-SQL |
| **QuestDB** | 7+ | Time-series logs | ⚡ For Text-to-SQL |

> The system works with **just Ollama + Qdrant + MinIO** for vector search. Databases, Neo4j, and reranking are optional enhancements.

---

## Setup — Ubuntu

### 1. System Dependencies

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3.12 python3.12-venv python3-pip git curl
sudo apt install -y docker.io docker-compose-v2
sudo usermod -aG docker $USER
# Log out and back in
```

### 2. Install Ollama + Models

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull mistral-nemo:12b-instruct-2407-fp16    # LLM
ollama pull nomic-embed-text:v1.5                   # Embeddings (768d)
```

### 3. Start Qdrant

```bash
cd /path/to/sokwatch-rag
docker compose -f docker-compose.qdrant.yml up -d
curl http://localhost:6333/healthz   # Verify
```

### 4. Start Neo4j (optional, for Knowledge Graph)

```bash
docker run -d --name sokwatch-neo4j \
  -p 7474:7474 -p 7687:7687 \
  -v neo4j_data:/data \
  -e NEO4J_AUTH=neo4j/sokwatch123 \
  -e 'NEO4J_PLUGINS=["apoc"]' \
  --restart unless-stopped \
  neo4j:5-community
```

### 5. Install Python Dependencies

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
# Or: pip install -r requirements.txt
```

### 6. Configure & Run

```bash
cp .env.example .env
nano .env   # Set your endpoints
python -m api.main
# → http://localhost:8100
```

---

## Setup — Windows

### 1. Install Python 3.12+ (via pyenv-win)

```powershell
Invoke-WebRequest -UseBasicParsing -Uri "https://raw.githubusercontent.com/pyenv-win/pyenv-win/master/pyenv-win/install-pyenv-win.ps1" -OutFile "./install-pyenv-win.ps1"; &"./install-pyenv-win.ps1"
# Reopen terminal
pyenv install 3.12.8
pyenv global 3.12.8
```

### 2. Install Qdrant (Binary — no Docker needed)

Download from [Qdrant releases](https://github.com/qdrant/qdrant/releases) (`qdrant-x86_64-pc-windows-msvc.zip`), extract, and run:

```powershell
.\qdrant.exe   # Starts on localhost:6333
```

### 3. Install Docker Desktop + Neo4j (optional)

Install [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/), then:

```powershell
docker run -d --name sokwatch-neo4j -p 7474:7474 -p 7687:7687 -v neo4j_data:/data -e NEO4J_AUTH=neo4j/sokwatch123 -e "NEO4J_PLUGINS=[""apoc""]" --restart unless-stopped neo4j:5-community
```

### 4. Install Dependencies

```powershell
cd C:\path\to\sokwatch-rag
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install neo4j sentence-transformers   # For Knowledge Graph + Reranking
```

### 5. Configure & Run

```powershell
copy .env.example .env
notepad .env   # Set your endpoints
python -m api.main
# → http://localhost:8100
```

### 6. Use the Frontend

1. Open `http://localhost:8100` in your browser
2. Enter your **Organization ID** and **Project ID** in the sidebar
3. Click **⚡ Index Data** — watch real-time progress via SSE
4. Start querying in the chat

---

## Configuration Reference

All settings use `RAG_` prefix and are loaded with [Pydantic Settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/).

### Core Settings

| Group | Prefix | Key Variables |
|---|---|---|
| **LLM** | `RAG_LLM_` | `PROVIDER`, `MODEL`, `API_KEY`, `BASE_URL`, `TEMPERATURE`, `MAX_TOKENS` |
| **Embedding** | `RAG_EMBEDDING_` | `PROVIDER`, `MODEL`, `DIMENSIONS`, `DEVICE`, `BASE_URL` |
| **Qdrant** | `RAG_QDRANT_` | `HOST`, `PORT`, `GRPC_PORT`, `COLLECTION_PREFIX` |
| **Chunking** | `RAG_CHUNK_` | `SIZE`, `OVERLAP`, `STRATEGY` (semantic/recursive/fixed) |
| **Log Chunking** | `RAG_LOG_CHUNK_` | `STRATEGY`, `WINDOW_SECONDS`, `MAX_LINES_PER_CHUNK`, `SIMILARITY_THRESHOLD` |
| **Retrieval** | `RAG_` | `TOP_K`, `SIMILARITY_THRESHOLD`, `MAX_CONTEXT_CHUNKS` |
| **SQL Safety** | `RAG_SQL_` | `MAX_ROWS`, `TIMEOUT`, `READONLY`, `ENABLE_VALIDATION` |

### Data Source Connections

| Group | Prefix | Key Variables |
|---|---|---|
| **MinIO** | `RAG_MINIO_` | `ENDPOINT`, `ACCESS_KEY`, `SECRET_KEY`, `BUCKET` |
| **PostgreSQL** | `RAG_POSTGRES_` | `HOST`, `PORT`, `DATABASE`, `USER`, `PASSWORD` |
| **ClickHouse** | `RAG_CLICKHOUSE_` | `HOST`, `PORT`, `DATABASE`, `USER`, `PASSWORD` |
| **QuestDB** | `RAG_QUESTDB_` | `HOST`, `PORT` |

### Advanced Feature Settings

| Group | Prefix | Key Variables | Default |
|---|---|---|---|
| **Knowledge Graph** | `RAG_GRAPH_` | `ENABLED`, `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `MAX_HOPS` | Disabled |
| **Reranking** | `RAG_RERANK_` | `ENABLED`, `MODEL`, `TOP_K` | Disabled |
| **Multi-Step** | `RAG_MULTISTEP_` | `ENABLED`, `SCORE_THRESHOLD`, `MIN_CHUNKS`, `MAX_STEPS` | Disabled |

### Supported LLM Providers

| Provider | `RAG_LLM_PROVIDER` | API Key? |
|---|---|---|
| Ollama (local) | `ollama` | No |
| OpenAI | `openai` | Yes |
| Anthropic | `anthropic` | Yes |
| Azure OpenAI | `azure_openai` | Yes |

### Supported Embedding Providers

| Provider | `RAG_EMBEDDING_PROVIDER` | Notes |
|---|---|---|
| Ollama | `ollama` | Same server as LLM |
| Local | `local` | Downloads model via sentence-transformers |
| OpenAI | `openai` | Uses `text-embedding-3-small` etc. |

---

## API Reference

### `GET /api/rag/health`

Health check — returns service configuration.

```json
{
  "status": "healthy",
  "version": "0.1.0",
  "services": {
    "llm": "ollama/mistral-nemo:12b-instruct-2407-fp16",
    "embedding": "ollama/nomic-embed-text:v1.5",
    "qdrant": "http://localhost:6333"
  }
}
```

---

### `POST /api/rag/ingest`

Ingest documents from MinIO into the vector store. Streams real-time SSE progress events.

**Request:**
```json
{
  "org_id": "org-1",
  "project_id": "proj-1",
  "bucket": "kv_log",
  "prefix": ""
}
```

**SSE Events:** `scanning` → `processing` (per file) → `complete`

---

### `POST /api/rag/query`

Ask a question. Auto-routes to the best pipeline.

**Request:**
```json
{
  "question": "What IPs had the most denied connections?",
  "org_id": "org-1",
  "project_id": "proj-1",
  "intent": null,
  "top_k": 5,
  "sources": null
}
```

| Field | Type | Description |
|---|---|---|
| `question` | string | Natural language question (min 3 chars) |
| `org_id` | string | Organization ID for multi-tenant isolation |
| `project_id` | string | Project ID for multi-tenant isolation |
| `intent` | string \| null | Force: `"unstructured"`, `"structured"`, `"hybrid"`, `"correlation"`. Auto if null. |
| `top_k` | int | Number of vector results (1–50, default 5) |
| `sources` | list \| null | For correlation: `["qdrant", "postgresql", "questdb", "clickhouse"]` |

**Response:**
```json
{
  "query": "What IPs had the most denied connections?",
  "intent": "hybrid",
  "answer": "Based on the firewall logs, the top denied IPs are...",
  "sources": [
    {
      "type": "document",
      "source": "firewall_2026-02-17.log",
      "score": 0.91,
      "snippet": "172.16.0.51 → DENY ..."
    }
  ],
  "metadata": {
    "has_unstructured": true,
    "has_structured": false,
    "retrieval_plan": { ... }
  }
}
```

---

### `POST /api/rag/correlate`

Entity-based cross-source correlation.

**Request:**
```json
{
  "question": "What do we know about 172.16.0.51?",
  "org_id": "org-1",
  "project_id": "proj-1",
  "sources": ["qdrant", "postgresql"]
}
```

Extracts entities from the question, fans out to selected data sources, runs the Knowledge Graph for N-hop neighbors, and synthesizes a unified answer.

---

### `GET /api/rag/status`

Returns Qdrant collection statistics and system configuration.

---

## Usage Examples

### Full Workflow: Ingest → Query

```bash
# 1. Upload documents to MinIO
mc cp firewall.log myminio/kv_log/org-1/proj-1/
mc cp incident_report.pdf myminio/kv_log/org-1/proj-1/

# 2. Ingest into RAG
curl -X POST http://localhost:8100/api/rag/ingest \
  -H "Content-Type: application/json" \
  -d '{"org_id": "org-1", "project_id": "proj-1"}'

# 3. Ask questions
curl -X POST http://localhost:8100/api/rag/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the incident response procedure?",
    "org_id": "org-1",
    "project_id": "proj-1"
  }'

# 4. Cross-source correlation
curl -X POST http://localhost:8100/api/rag/correlate \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What do we know about 172.16.0.51?",
    "org_id": "org-1",
    "project_id": "proj-1"
  }'

# 5. Force a specific strategy
curl -X POST http://localhost:8100/api/rag/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Show brute force patterns",
    "org_id": "org-1",
    "project_id": "proj-1",
    "intent": "hybrid"
  }'
```

---

## Advanced Features

### Knowledge Graph (Neo4j)

When enabled, the system builds an entity relationship graph during ingestion:

```
(IP:172.16.0.51)──CONNECTS_TO──►(IP:10.0.0.5)
       │                              │
   TRIGGERS                      TRIGGERS
       │                              │
       ▼                              ▼
(Alert:brute_force)            (Alert:port_scan)
       │                              │
   MATCHES                       MATCHES
       │                              │
       ▼                              ▼
(Rule:ET-2024-001)            (Rule:ET-2024-042)
```

At query time, the graph provides **multi-hop context** — if you ask about `172.16.0.51`, the system also retrieves its connected IPs, triggered alerts, and matching rules.

**Access Neo4j Browser:** http://localhost:7474 (neo4j / sokwatch123)

### Cross-Encoder Reranking

The `BAAI/bge-reranker-base` model (110M parameters) scores (query, document) pairs jointly using cross-attention, providing much more accurate relevance scores than cosine similarity. The model is lazy-loaded on first use.

### Feedback Analysis

Query logs in `data/feedback/` can be analyzed to identify:
- Low-confidence queries that need better coverage
- Slow queries that need optimization
- Strategy distribution (which pipelines get used most)
- Reranking impact on result quality

---

## Troubleshooting

### Ollama connection refused

```bash
ollama serve                    # Start the server
ollama list                     # Verify models are pulled
```

### Qdrant not reachable

```bash
# Docker:
docker ps | grep qdrant
docker compose -f docker-compose.qdrant.yml up -d

# Windows binary:
.\qdrant.exe
```

### Neo4j connection failed

```bash
docker ps | grep neo4j          # Check container
docker logs sokwatch-neo4j      # View logs
# Verify: http://localhost:7474 should load the browser UI
```

### `unstructured` import errors

```bash
sudo apt install -y libmagic1 poppler-utils tesseract-ocr
pip install "unstructured[all-docs]"
```

### No documents found during ingestion

```bash
# Verify MinIO connectivity
mc alias set myminio http://your-minio:9010 sokwatch sokwatchpass
mc ls myminio/kv_log/
```

### Python version too old

```bash
# Ubuntu:
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt install -y python3.12 python3.12-venv

# Windows:
pyenv install 3.12.8
pyenv global 3.12.8
```

---

## Quick-Start Checklist

- [ ] Python 3.12+ installed
- [ ] Virtual environment created and dependencies installed
- [ ] Ollama running with models pulled (`mistral-nemo`, `nomic-embed-text`)
- [ ] Qdrant running on port 6333
- [ ] `.env` configured with correct endpoints
- [ ] MinIO accessible with documents in target bucket
- [ ] (Optional) Neo4j running on port 7687 for Knowledge Graph
- [ ] (Optional) `sentence-transformers` installed for reranking
- [ ] `python -m api.main` starts without errors
- [ ] `GET /api/rag/health` returns `"healthy"`
- [ ] Documents ingested via `POST /api/rag/ingest`
- [ ] Queries working via `POST /api/rag/query`
