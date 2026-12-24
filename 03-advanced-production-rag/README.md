# Level 3 - Advanced: Production-style RAG assistant

Grounded question answering over **PDF, TXT and Markdown** with a multi-step **LangGraph** workflow,
**FAISS** vector search, hybrid reranking, query rewriting, groundedness checks with automatic regeneration,
streamed answers, a typed **FastAPI** backend, a **Streamlit** client and a **Docker Compose** setup.

## Requirement checklist

| Required | Where |
|---|---|
| Multi-format ingestion (PDF, TXT, MD) | `backend/app/ingestion/parsers.py` |
| Parsing and preprocessing | same file: page-aware PDF text, hyphen/line-wrap repair, Markdown heading paths, fenced-code aware |
| Chunking strategy | `ingestion/chunking.py` |
| Embedding generation | `retrieval/embeddings.py` |
| Vector indexing and search | `retrieval/vector_store.py` (FAISS) |
| Document-scoped retrieval | one FAISS index per document; `document_ids` in the request |
| Grounded answer generation | `generation/prompts.py`, `workflow/graph.py` (`generate`) |
| Context display / citations | `[n]` markers -> `citations`, `retrieved_chunks` with scores, shown in the UI |
| Query rewriting | `workflow/graph.py` (`rewrite`) |
| Reranking / retrieval improvement | `retrieval/rerank.py` (BM25 + dense fusion), plus relevance filter and de-duplication |
| Validation with typed schemas | `app/schemas.py` (Pydantic v2), `app/config.py` (pydantic-settings) |
| Streaming answer delivery | `POST /query/stream` (server-sent events) |
| Clean API / app structure | `api/` -> `services/` -> `workflow/` -> `ingestion/`, `retrieval/`, `generation/` |
| Containerised setup | `docker-compose.yml`, `backend/Dockerfile`, `frontend/Dockerfile` |

## Run it

**One command, no Docker** (macOS / Linux, from the repository root): `./run.sh 3`, then open http://localhost:8503.

**Docker** (needs [Docker Desktop](https://www.docker.com/products/docker-desktop/) or Docker Engine with Compose)
```bash
cd 03-advanced-production-rag
cp .env.example .env          # optional: add LLM_API_KEY for real answers (a .env in the repository root works too)
docker compose up --build
```
Frontend http://localhost:8501 - API docs http://localhost:8000/docs.
The first build downloads PyTorch (CPU) and the embedding model; put `PRELOAD_EMBEDDINGS=0` in `.env` to skip baking the model in.
Documents and indexes persist in the `rag_data` volume.

**Without Docker, step by step**
```bash
# terminal 1 - backend
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload

# terminal 2 - frontend (start in 03-advanced-production-rag; same virtual environment is fine)
source backend/.venv/bin/activate                      # Windows: backend\.venv\Scripts\activate
cd frontend
pip install -r requirements.txt
streamlit run streamlit_app.py
```
Settings are read from `.env` in `backend/`, this folder or the repository root (the first one found wins, value by value).
The frontend looks for the backend at `http://localhost:8000`; set `BACKEND_URL` if yours runs elsewhere.
Set `EMBEDDING_BACKEND=hashing` to skip the PyTorch download (word matching instead of semantic search).

## Architecture

```mermaid
flowchart LR
  UI[Streamlit client] -- HTTP / SSE --> API[FastAPI routes<br/>Pydantic schemas]
  API --> SVC[RAGService]
  SVC --> ING[Ingestion<br/>parse - clean - chunk]
  ING --> STORE[(FAISS index per document<br/>+ chunks on disk)]
  SVC --> G[LangGraph workflow]
  G --> STORE
  G --> LLM[LLM client<br/>OpenAI-compatible / Anthropic / mock]
```

The query workflow (`workflow/graph.py`):

```mermaid
flowchart TD
  S([start]) --> RW[rewrite<br/>follow-up -> standalone query]
  RW --> RT[retrieve<br/>FAISS top-20, scoped to chosen documents]
  RT --> RR[rerank<br/>dense + BM25 fusion]
  RR --> FC[filter_context<br/>relevance gate, de-dup, size budget]
  FC -- nothing relevant --> RF[refuse<br/>no model call]
  FC -- context found --> GN[generate<br/>streamed, cited]
  GN --> V[verify<br/>groundedness check]
  V -- unsupported and retries left --> GN
  V -- ok --> FN[finalize<br/>citations, confidence, timings]
  RF --> FN
  FN --> E([end])
```

### Why each component

| Component | Why it is used |
|---|---|
| **FastAPI** | typed request/response models, automatic validation and OpenAPI docs, easy SSE streaming |
| **Pydantic v2** | one contract between client and server; malformed input is rejected with HTTP 422 before any logic runs; settings are validated too |
| **LangGraph** | the pipeline is a real state machine: conditional branches (refuse vs answer) and a loop (regenerate when ungrounded) are explicit edges, each node is small and testable, per-step timing comes for free |
| **FAISS (one flat index per document)** | exact inner-product search, millisecond latency at this scale; per-document indexes make "search only these documents" exact and deletion trivial; indexes persist to disk and re-embed automatically if the embedding model changes |
| **sentence-transformers MiniLM** | local, free, 384-d semantic embeddings; the hashing fallback keeps CI, tests and demos running offline |
| **Streamlit** | fast to build a chat UI with streaming, citations and a retrieval trace |
| **Docker Compose** | one command reproduces the whole system; backend and frontend are separate images; data lives in a volume |

Separation of responsibilities: **ingestion** never imports retrieval; **retrieval** never calls the model; **generation** never touches the index; the **service** and **graph** only orchestrate. The frontend talks to the backend over HTTP only.

## How retrieval quality is handled

1. **Structure-aware chunks** - 900 characters, 150 overlap, split on paragraph/sentence boundaries, never across a page or heading; the heading path (e.g. `Setup > Docker`) is embedded with the text.
2. **Wide recall, then precision** - FAISS returns 20 candidates; **hybrid reranking** fuses dense cosine (meaning) with BM25 over the text and its heading path (exact terms, names, numbers): `final = 0.8*dense + 0.2*bm25_normalised`.
3. **Query rewriting** - follow-ups like "and the second stage?" are rewritten into standalone queries using chat history (falls back to the original question if the rewrite fails).
4. **Context filtering** - chunks below the relevance threshold are dropped, near-duplicates (Jaccard >= 0.85) removed, and the context is capped by count and size.
5. **Document scoping** - restrict a question to chosen documents to remove cross-document noise.
6. **Observability** - the response includes every retrieved chunk with dense / keyword / final scores and whether it reached the prompt.

## How the settings were tuned

`backend/experiments/tune_retrieval.py` runs the real ingestion, embedding, reranking and relevance-gate code for 100 combinations of chunk size, dense weight and relevance threshold. It uses 60 answerable questions (30 direct, 30 reworded so that they share few words with the text) and 30 off-topic ones. The best settings are picked on one half of the questions and checked on the other half.

```bash
cd backend && python experiments/tune_retrieval.py       # about 10 seconds
```

| setting | questions | answer ranked first | answer in the prompt | off-topic refused |
|---|---|---:|---:|---:|
| before: weight 0.6, threshold 0.25 | check half | 87% | 87% | 100% |
| **now: weight 0.8, threshold 0.20** | check half | **90%** | **97%** | 100% |
| before | all | 88% | 87% | 97% |
| **now** | all | **92%** | **98%** | 97% |

- The **threshold** mattered most: 0.25 dropped the right passage for about one question in eight, mostly reworded ones.
- **Dense weight 0.8** did as well as or better than 0.6 at every chunk size: with MiniLM, meaning is the stronger signal and BM25 works best as a tie-breaker.
- **Chunk size** 800 and 900 were equally good, so 900 stayed.
- The corpus is two short documents, so one question is worth 1.7 points. Re-run the script with your own documents and questions before relying on these values.
- The embedding model itself was not fine-tuned: two short documents are far too little data, and the model would only memorise them.

## How hallucinations are reduced

| Layer | What it does |
|---|---|
| Relevance gate | Nothing relevant retrieved -> the model is **not called**; a fixed "could not find" answer is returned |
| Prompt control | "Use only the numbered sources", mandatory `[n]` citations, a fixed refusal sentence, retrieved text treated as untrusted data (prompt-injection guard) |
| Groundedness verification | Every answer sentence is checked against the source(s) it cites (share of its content words found there, and every figure must appear there too, so "90%" is caught if the source says 70%); wrong or non-existent citations and uncited statements are flagged. A line that only introduces a list ("The two stages are:") is not counted as a claim. Optional LLM "judge" (`LLM_GROUNDEDNESS_CHECK=true`) |
| Regeneration loop | If the score is below the threshold the graph loops back once with a **stricter prompt**; streaming clients receive a `reset` event and discard the draft |
| Honest failure | If it is still unsupported, the answer is returned **with a warning and low confidence**, never silently |
| Confidence indicator | `0.4 * retrieval strength + 0.6 * groundedness` -> high / medium / low (a heuristic, not a calibrated probability) |

## API

| Method and path | Purpose |
|---|---|
| `GET /health` | status, embedder, model, document count |
| `POST /documents` | multipart upload of one or more files; returns indexed documents and skipped files with reasons. Re-uploading identical content is idempotent |
| `GET /documents` / `DELETE /documents/{id}` | list / remove |
| `POST /query` | `QueryRequest` -> `QueryResponse` (answer, citations, retrieved chunks, confidence, groundedness, warnings, timings) |
| `POST /query/stream` | same request, server-sent events: `step`, `context`, `token`, `reset`, `final`, `error` |

Errors always use `{"error": "<code>", "detail": "<message>"}`: 422 invalid request or unreadable file, 404 unknown document, 409 no documents uploaded, 502 LLM unavailable. Request-level problems on the stream endpoint are returned as normal HTTP errors before streaming starts.

```bash
curl -F "files=@notes.pdf" localhost:8000/documents
curl -X POST localhost:8000/query -H 'content-type: application/json' \
     -d '{"question":"What is overfitting?","top_k":5}'
```

## Configuration

Everything is an environment variable (see `.env.example`): `LLM_PROVIDER` / `LLM_API_KEY` / `LLM_MODEL` / `LLM_BASE_URL`, `EMBEDDING_BACKEND`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `RETRIEVE_K`, `DENSE_WEIGHT`, `MIN_RELEVANCE`, `GROUNDEDNESS_THRESHOLD`, `MAX_REGENERATIONS`, `LLM_GROUNDEDNESS_CHECK`, `MAX_UPLOAD_MB`.

## Tests

```bash
cd backend && pytest -q
```
Covers parsing of every format and file problem, chunking, FAISS persistence / re-embedding / scoped search / deletion, reranking, groundedness scoring, the full graph (grounded answer, refusal without a model call, scoping, query rewriting and its failure fallback, the regeneration loop, persistent hallucination being flagged, LLM-judge veto), streaming event order including `reset`, the HTTP API end to end, and the LLM client against a fake HTTP layer (both providers, streaming, retries, every error code).

## Limitations (stated honestly)

- Single backend process: the vector store lives in that process (persisted to disk), so scale by adding RAM, not workers.
- Flat indexes are exact but linear; for millions of chunks switch to an IVF/HNSW index.
- No OCR for scanned PDFs; no authentication or per-user isolation.
- The lexical groundedness check catches invented facts and bad citations but cannot judge subtle reasoning errors; enable the LLM judge for stricter checking.
- Confidence is a heuristic indicator.
