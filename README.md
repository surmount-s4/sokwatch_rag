# SokWatch RAG — Setup & Usage Guide

> Hybrid **Retrieval-Augmented Generation** system that answers natural-language questions by combining **unstructured document search** (vector RAG) and **structured database querying** (Text-to-SQL).

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Prerequisites](#prerequisites)
3. [Setup on Ubuntu](#setup-on-ubuntu)
4. [Setup on Windows (No Docker)](#setup-on-windows-no-docker)
5. [Configuration](#configuration)
6. [Running the Server](#running-the-server)
7. [API Reference](#api-reference)
8. [Usage Examples](#usage-examples)
9. [Project Structure](#project-structure)
10. [Troubleshooting](#troubleshooting)

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────┐
│                    FastAPI Server (:8100)                 │
│                                                          │
│  POST /api/rag/query ──► Query Router                    │
│                           ├─ Unstructured (Vector RAG)   │
│                           │   Embed ► Qdrant ► LLM       │
│                           ├─ Structured (Text-to-SQL)    │
│                           │   LLM ► Validate ► Execute   │
│                           └─ Hybrid (both pipelines)     │
│                                                          │
│  POST /api/rag/ingest ──► Ingestion Pipeline             │
│                           MinIO ► Extract ► Chunk ►      │
│                           Embed ► Qdrant                 │
└──────────────────────────────────────────────────────────┘

External Services:
  • Ollama (LLM + Embeddings)    — inference server
  • Qdrant (Vector DB)           — semantic search
  • MinIO (Object Storage)       — document source
  • PostgreSQL / ClickHouse / QuestDB — structured data
```

### How the Query Router Works

| User Question Contains | Routed To | Example |
|---|---|---|
| "document", "file", "policy", "report" … | **Unstructured** (Vector RAG) | *"What does the incident response playbook say?"* |
| "how many", "alerts", "firewall", "count" … | **Structured** (Text-to-SQL) | *"How many critical alerts in the last 24 hours?"* |
| Keywords from **both** categories | **Hybrid** (both pipelines merged) | *"Compare the policy document with actual firewall alert counts"* |

---

## Prerequisites

| Dependency | Minimum Version | Purpose |
|---|---|---|
| **Ubuntu** | 22.04+ | Host OS |
| **Python** | 3.12+ | Runtime |
| **Docker & Docker Compose** | 24+ / v2+ | Qdrant container |
| **Ollama** | latest | LLM inference + embeddings |
| **MinIO** | latest | Document storage (already part of your SokWatch stack) |
| **PostgreSQL** | 14+ | Firewall analysis DB *(optional for Text-to-SQL)* |
| **ClickHouse** | 23+ | EVTX/PCAP analytics DB *(optional for Text-to-SQL)* |
| **QuestDB** | 7+ | Time-series logs DB *(optional for Text-to-SQL)* |

> **Note:** The databases (PostgreSQL, ClickHouse, QuestDB) are only required if you plan to use the **Structured (Text-to-SQL)** pipeline.  The **Unstructured (Vector RAG)** pipeline only needs Ollama + Qdrant + MinIO.

---

## Setup on Ubuntu

### 1. Install System Dependencies

```bash
# Update packages
sudo apt update && sudo apt upgrade -y

# Install Python 3.12+ (Ubuntu 24.04 ships 3.12 by default)
sudo apt install -y python3.12 python3.12-venv python3-pip git curl

# Install Docker (for Qdrant)
sudo apt install -y docker.io docker-compose-v2
sudo usermod -aG docker $USER
# Log out and log back in for the group change to take effect
```

### 2. Install Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh

# Pull the required models
ollama pull mistral-nemo:12b-instruct-2407-fp16    # LLM (generation)
ollama pull nomic-embed-text:v1.5                   # Embeddings (768d)
```

> **Tip:** If your Ubuntu machine doesn't have a GPU, use a smaller model:
>
> ```bash
> ollama pull mistral:7b       # lighter alternative
> ollama pull nomic-embed-text  # same embeddings, works on CPU
> ```
>
> Then update `RAG_LLM_MODEL` and `RAG_EMBEDDING_DEVICE=cpu` in your `.env`.

### 3. Start Qdrant (Vector Database)

```bash
cd /path/to/sokwatch-rag

# Start Qdrant via docker compose
docker compose -f docker-compose.qdrant.yml up -d

# Verify it's running
curl http://localhost:6333/healthz
# Expected: {"title":"qdrant - vectorass engine","version":"..."}
```

### 4. Clone / Copy the Project

```bash
# If you have it as a folder, just scp or rsync it
scp -r sokwatch-rag/ user@ubuntu-machine:/home/user/sokwatch-rag

# --- OR if you have it in git ---
git clone <your-repo-url>
cd sokwatch-rag
```

### 5. Create Virtual Environment & Install Dependencies

```bash
cd /path/to/sokwatch-rag

# Create venv
python3.12 -m venv .venv
source .venv/bin/activate

# Install the project and all dependencies
pip install -e ".[dev]"
```

> **Note on `unstructured[all-docs]`:** This may require additional system packages:
>
> ```bash
> sudo apt install -y libmagic1 poppler-utils tesseract-ocr libreoffice
> ```

### 6. Configure Environment Variables

```bash
# Copy the example env file
cp .env.example .env

# Edit with your actual values
nano .env
```

Key values to change:

```ini
# Point to YOUR Ollama instance
RAG_LLM_BASE_URL=http://localhost:11434
RAG_EMBEDDING_BASE_URL=http://localhost:11434

# If no GPU, set:
RAG_EMBEDDING_DEVICE=cpu

# MinIO credentials (match your existing SokWatch setup)
RAG_MINIO_ENDPOINT=localhost:9010
RAG_MINIO_ACCESS_KEY=sokwatch
RAG_MINIO_SECRET_KEY=sokwatchpass
RAG_MINIO_BUCKET=miscellaneous

# Database connections (if using Text-to-SQL)
RAG_POSTGRES_HOST=localhost
RAG_POSTGRES_PASSWORD=your_password

RAG_CLICKHOUSE_HOST=localhost
RAG_QUESTDB_HOST=localhost
```

See the full [Configuration Reference](#configuration) below.

---

## Setup on Windows (No Docker)

> Your remote services (MinIO, PostgreSQL, ClickHouse, QuestDB, Ollama) are already accessible. Only **Qdrant** needs to run locally on Windows.

### 1. Install Python 3.12+ (via pyenv-win)

`pyenv-win` lets you install Python versions side-by-side without touching your system Python.

```powershell
# Install pyenv-win (official installer)
Invoke-WebRequest -UseBasicParsing -Uri "https://raw.githubusercontent.com/pyenv-win/pyenv-win/master/pyenv-win/install-pyenv-win.ps1" -OutFile "./install-pyenv-win.ps1"; &"./install-pyenv-win.ps1"

# ⚠️ Close and reopen your terminal after install, then:
pyenv install 3.12.8
pyenv global 3.12.8

# Verify
python --version   # Should show 3.12.8
```

### 2. Install Qdrant (Binary)

```powershell
# Download the latest Windows release from GitHub
# https://github.com/qdrant/qdrant/releases
# Look for qdrant-x86_64-pc-windows-msvc.zip

# Extract and run:
.\qdrant.exe
```

Qdrant will start on `http://localhost:6333`. Verify:

```powershell
curl http://localhost:6333/healthz
```

> **Tip:** Create a `storage/` folder next to `qdrant.exe` — it stores your vector data there by default.

### 3. Install Ollama (if not using remote)

```powershell
winget install Ollama.Ollama

# Pull models
ollama pull mistral-nemo:12b-instruct-2407-fp16
ollama pull nomic-embed-text:v1.5
```

> Skip this if you're pointing to a remote Ollama server via `RAG_LLM_BASE_URL`.

### 4. Clone / Copy the Project

```powershell
# Copy the project folder to your machine
# Or git clone:
git clone <your-repo-url>
cd sokwatch-rag
```

### 5. Create Virtual Environment & Install

```powershell
cd C:\path\to\sokwatch-rag

# pyenv already set 3.12.8, so this uses it automatically
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 6. Configure `.env`

```powershell
copy .env.example .env
notepad .env
```

Key values for Windows (pointing to your remote servers):

```ini
# Qdrant runs locally
RAG_QDRANT_HOST=localhost
RAG_QDRANT_PORT=6333

# Remote Ollama
RAG_LLM_BASE_URL=http://172.16.0.144:11434
RAG_EMBEDDING_BASE_URL=http://172.16.0.144:11434

# Remote MinIO
RAG_MINIO_ENDPOINT=172.16.0.134:9010
RAG_MINIO_ACCESS_KEY=sokwatch
RAG_MINIO_SECRET_KEY=sokwatchpass
RAG_MINIO_BUCKET=miscellaneous

# Remote databases (optional, for Text-to-SQL)
RAG_POSTGRES_HOST=172.16.0.134
RAG_CLICKHOUSE_HOST=172.16.0.134
RAG_QUESTDB_HOST=172.16.0.134
```

### 7. Run the Server

```powershell
python -m api.main
# Server starts at http://0.0.0.0:8100
# Frontend at  http://localhost:8100
```

### 8. Use the Frontend

1. Open `http://localhost:8100` in your browser
2. Enter your **Organization ID** and **Project ID** in the sidebar
3. Click **⚡ Index Data** — the progress bar shows file-by-file ingestion
4. Once indexing completes, start querying in the chat

---

## Configuration

All settings use environment variables with the `RAG_` prefix and are loaded via [Pydantic Settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/).

### Settings Groups

| Group | Prefix | Key Variables |
|---|---|---|
| **LLM** | `RAG_LLM_` | `PROVIDER`, `MODEL`, `API_KEY`, `BASE_URL`, `TEMPERATURE` |
| **Embedding** | `RAG_EMBEDDING_` | `PROVIDER`, `MODEL`, `DIMENSIONS`, `DEVICE`, `BASE_URL` |
| **Qdrant** | `RAG_QDRANT_` | `HOST`, `PORT`, `GRPC_PORT`, `COLLECTION_PREFIX` |
| **Chunking** | `RAG_CHUNK_` | `SIZE` (tokens), `OVERLAP`, `STRATEGY` |
| **Retrieval** | `RAG_` | `TOP_K`, `SIMILARITY_THRESHOLD`, `MAX_CONTEXT_CHUNKS` |
| **SQL Safety** | `RAG_SQL_` | `MAX_ROWS`, `TIMEOUT`, `READONLY`, `VALIDATE` |
| **MinIO** | `RAG_MINIO_` | `ENDPOINT`, `ACCESS_KEY`, `SECRET_KEY`, `BUCKET` |
| **PostgreSQL** | `RAG_POSTGRES_` | `HOST`, `PORT`, `DATABASE`, `USER`, `PASSWORD` |
| **ClickHouse** | `RAG_CLICKHOUSE_` | `HOST`, `PORT`, `DATABASE`, `USER`, `PASSWORD` |
| **QuestDB** | `RAG_QUESTDB_` | `HOST`, `PORT` |
| **Server** | `RAG_SERVER_` | `HOST`, `PORT`, `LOG_LEVEL` |

### Supported LLM Providers

| Provider | `RAG_LLM_PROVIDER` | Requires API Key? |
|---|---|---|
| Ollama (local) | `ollama` | No |
| OpenAI | `openai` | Yes (`RAG_LLM_API_KEY`) |
| Anthropic | `anthropic` | Yes (`RAG_LLM_API_KEY`) |
| Azure OpenAI | `azure_openai` | Yes (`RAG_LLM_API_KEY`) |

### Supported Embedding Providers

| Provider | `RAG_EMBEDDING_PROVIDER` | Notes |
|---|---|---|
| Ollama | `ollama` | Recommended — same server as LLM |
| Local (sentence-transformers) | `local` | Downloads model, runs on device |
| OpenAI | `openai` | Uses `text-embedding-3-small` etc. |

---

## Running the Server

```bash
# Make sure venv is activated
source .venv/bin/activate

# Start the RAG API server
python -m api.main

# Server starts at http://0.0.0.0:8100
# Swagger UI at  http://localhost:8100/docs
```

Or, using `uvicorn` directly:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8100 --reload
```

### Verify It's Running

```bash
curl http://localhost:8100/api/rag/health
```

Expected response:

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

## API Reference

### `GET /api/rag/health`

Health check — returns service configuration and status.

---

### `POST /api/rag/ingest`

Ingest documents from MinIO into the vector store.

**Request body:**

```json
{
  "org_id": "org-1",
  "project_id": "proj-1",
  "bucket": "miscellaneous",
  "prefix": ""
}
```

**Response:**

```json
{
  "total_documents": 5,
  "successful": 4,
  "failed": 1,
  "total_chunks": 127,
  "details": [
    {
      "object_key": "reports/incident_report.pdf",
      "success": true,
      "chunks_created": 42,
      "text_length": 18230,
      "error": null
    }
  ]
}
```

**What happens during ingestion:**

1. Scans the MinIO bucket for supported files (`.pdf`, `.docx`, `.txt`, `.md`, `.csv`, `.json`, `.yaml`, `.log`, `.html`, etc.)
2. Downloads each file to a temp directory
3. Extracts text (PyMuPDF for PDFs, python-docx for Word, plain read for text)
4. Chunks the text using the configured strategy (`semantic` / `recursive` / `fixed`)
5. Generates embeddings via the configured provider (Ollama/local/OpenAI)
6. Upserts vector documents into the Qdrant collection with `org_id` + `project_id` scoping

---

### `POST /api/rag/query`

Ask a natural-language question. The router auto-classifies and routes.

**Request body:**

```json
{
  "question": "What is the incident response procedure?",
  "org_id": "org-1",
  "project_id": "proj-1",
  "intent": null,
  "top_k": 5
}
```

| Field | Type | Description |
|---|---|---|
| `question` | string | Your natural-language question (min 3 chars) |
| `org_id` | string | Organization ID for multi-tenant isolation |
| `project_id` | string | Project ID for multi-tenant isolation |
| `intent` | string \| null | Force routing: `"unstructured"`, `"structured"`, or `"hybrid"`. Auto-detected if null. |
| `top_k` | int | Number of vector search results (1–50, default 5) |

**Response:**

```json
{
  "query": "What is the incident response procedure?",
  "intent": "unstructured",
  "answer": "According to the Incident Response Playbook (Source 1), the procedure involves...",
  "sources": [
    {
      "type": "document",
      "source": "incident_response_playbook.pdf",
      "score": 0.89,
      "snippet": "Step 1: Identify the scope..."
    }
  ],
  "metadata": {
    "has_unstructured": true,
    "has_structured": false,
    "structured_sql": null,
    "structured_row_count": null
  }
}
```

---

### `GET /api/rag/status`

Returns Qdrant collection stats and current configuration.

---

## Usage Examples

### Step-by-Step: Ingest Documents, Then Query

```bash
# 1. Upload files to your MinIO bucket first (via MinIO Console or mc CLI)
mc cp incident_report.pdf      myminio/miscellaneous/
mc cp network_security_policy.docx myminio/miscellaneous/

# 2. Trigger ingestion
curl -X POST http://localhost:8100/api/rag/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "org_id": "myorg",
    "project_id": "myproject"
  }'

# 3. Query — Unstructured (document search)
curl -X POST http://localhost:8100/api/rag/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the password policy for admin accounts?",
    "org_id": "myorg",
    "project_id": "myproject"
  }'

# 4. Query — Structured (Text-to-SQL, if databases are connected)
curl -X POST http://localhost:8100/api/rag/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How many critical firewall alerts were detected in the last 24 hours?",
    "org_id": "myorg",
    "project_id": "myproject"
  }'

# 5. Force a specific intent
curl -X POST http://localhost:8100/api/rag/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Show me everything about brute force attacks",
    "org_id": "myorg",
    "project_id": "myproject",
    "intent": "hybrid"
  }'
```

---

## Project Structure

```
sokwatch-rag/
├── .env.example                   # Environment variable template
├── pyproject.toml                 # Python project metadata & dependencies
├── docker-compose.qdrant.yml     # Docker Compose for Qdrant
├── config.py                      # All settings (Pydantic BaseSettings)
│
├── api/
│   └── main.py                    # FastAPI app, endpoints, entry point
│
├── router/
│   └── query_router.py            # Intent classification & hybrid merger
│
├── pipelines/
│   ├── unstructured_rag.py        # Vector RAG: ingest + query pipelines
│   ├── text_to_sql.py             # Text-to-SQL: LLM → SQL → execute
│   └── sql_validator.py           # SQL safety guardrails
│
├── ingestion/
│   ├── minio_loader.py            # MinIO document scanner & downloader
│   ├── extractors.py              # Text extraction (PDF, DOCX, TXT, etc.)
│   └── chunker.py                 # Text chunking (recursive / fixed)
│
├── embeddings/
│   └── embedding_service.py       # Embedding providers (Ollama/local/OpenAI)
│
├── schema/
│   └── catalog.py                 # Database schema catalog for Text-to-SQL
│
└── vectordb/
    └── qdrant_store.py            # Qdrant CRUD + multi-tenant search
```

---

## Troubleshooting

### Ollama connection refused

```
Error: Connection refused at http://localhost:11434
```

**Fix:** Make sure Ollama is running:

```bash
ollama serve                    # Start the server
ollama list                     # Verify models are pulled
```

### Qdrant not reachable

```
Error: Connection refused at localhost:6333
```

**Fix:** Check the Qdrant container:

```bash
docker ps | grep qdrant         # Should show sokwatch-qdrant running
docker compose -f docker-compose.qdrant.yml up -d   # Restart if needed
```

### `unstructured` import errors

```
ModuleNotFoundError: No module named 'unstructured'
```

**Fix:** Install with system deps:

```bash
sudo apt install -y libmagic1 poppler-utils tesseract-ocr
pip install "unstructured[all-docs]"
```

### No documents found during ingestion

**Fix:** Verify MinIO connectivity and bucket contents:

```bash
# Install MinIO client
wget https://dl.min.io/client/mc/release/linux-amd64/mc
chmod +x mc && sudo mv mc /usr/local/bin/

# Configure
mc alias set myminio http://localhost:9010 sokwatch sokwatchpass

# List bucket
mc ls myminio/miscellaneous/
```

### Python version too old

```
requires-python = ">=3.12"
```

**Fix:** Install Python 3.12:

```bash
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt update
sudo apt install -y python3.12 python3.12-venv python3.12-dev
```

---

## Quick-Start Checklist

- [ ] Python 3.12+ installed
- [ ] Virtual environment created and dependencies installed
- [ ] Ollama running with models pulled
- [ ] Qdrant container running on port 6333
- [ ] `.env` file configured with correct endpoints
- [ ] MinIO accessible with documents in the target bucket
- [ ] `python -m api.main` starts without errors
- [ ] `GET /api/rag/health` returns `"healthy"`
- [ ] Documents ingested via `POST /api/rag/ingest`
- [ ] Queries working via `POST /api/rag/query`
