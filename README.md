# ShadowFox - AI Engineer Internship: Task Submission

Three projects, one per level, each in its own folder with its own README, dependencies, tests and run instructions.

| Level | Folder | What it is | Key tech |
|---|---|---|---|
| Beginner | [`01-beginner-student-utility`](01-beginner-student-utility) | **StudyMate** - summarise notes, generate quizzes, improve answers, explain concepts | Streamlit, LLM API (OpenAI-compatible or Anthropic), structured prompts, input validation, API error handling |
| Intermediate | [`02-intermediate-document-qa`](02-intermediate-document-qa) | **DocQA** - ask questions about uploaded PDF/TXT files, answers grounded in retrieved text with sources shown | pypdf, chunking, sentence-transformers embeddings, cosine-similarity retrieval |
| Advanced | [`03-advanced-production-rag`](03-advanced-production-rag) | **Production-style RAG assistant** - multi-step agentic workflow over PDF/TXT/Markdown | FastAPI, Streamlit, Pydantic, LangGraph, FAISS, Docker |

Each level builds on the previous one: prompt-based features (1) -> retrieval pipeline (2) -> modular, validated, containerised system with reranking, groundedness checks and streaming (3).

## Quick start

Needs Python 3.11 or newer. On macOS / Linux one script creates the virtual environments, installs everything and starts the app:

```bash
./run.sh 1       # StudyMate      http://localhost:8501
./run.sh 2       # DocQA          http://localhost:8502
./run.sh 3       # RAG assistant  http://localhost:8503  (API docs: http://localhost:8000/docs)
./run.sh test    # all automated tests
./run.sh key     # replace the API key
```

Each project uses its own port, so all three can run at once in separate terminals. Press Ctrl+C to stop one.
Level 3 also runs with Docker: `cd 03-advanced-production-rag && docker compose up --build`. For Windows or a manual setup, follow the README in each folder.

**No API key needed to try everything.** Without `LLM_API_KEY` each project runs in a clearly labelled offline demo mode, so the full flow can be explored for free.
For real AI output copy `.env.example` to `.env` **in this folder** and set `LLM_API_KEY` and `LLM_MODEL` (plus `LLM_BASE_URL` for Groq, Gemini, OpenRouter or Ollama; Anthropic keys are recognised automatically). All three projects read that one file; a `.env` inside a project folder takes priority over it. Never commit `.env` (it is in `.gitignore`), and never put a real key in `.env.example`, which is committed.
To change the key later, run `./run.sh key`: it hides the key while you paste it, tests it, and saves it only if it works.

## Tests

`./run.sh test` runs all 196 tests (50 + 58 + 88), or run `pytest -q` in a project folder (`backend/` for Level 3). All tests run offline: the LLM HTTP layer is replaced by a fake, and an offline embedder and demo model stand in for the real ones.

## Tuning results

The retrieval settings were chosen by measurement on 60 answerable questions (half of them reworded so that they share few words with the text) and 30 off-topic ones, using the MiniLM embeddings the apps run with.

| Level 3, all questions | before tuning | after tuning |
|---|---:|---:|
| Answer is in the passages given to the model | 87% | **98%** |
| Best-ranked passage contains the answer | 88% | **92%** |
| Off-topic questions refused without a model call | 97% | 97% |

What changed: `DENSE_WEIGHT` 0.6 -> 0.8 and the relevance threshold 0.25 -> 0.20 (the old value refused some questions that the documents do answer). Settings were picked on half of the questions and checked on the other half. The test corpus is two short documents, so this shows a direction, not a guarantee. Details: [Level 2](02-intermediate-document-qa/README.md#how-the-chunk-size-was-chosen), [Level 3](03-advanced-production-rag/README.md#how-the-settings-were-tuned).

## What each task asks you to explain

| The task asks you to explain | Where it is covered |
|---|---|
| How the app works, prompt structure, error handling (Beginner) | `01-.../README.md` sections "How the app works", "Prompt structure", "Validation and error handling" |
| Retrieval flow, embedding / vector search approach, grounding, hallucination control, chunk-size choice (Intermediate) | `02-.../README.md` sections "The pipeline", "How the answer stays tied to the document", "How the chunk size was chosen" |
| Full architecture, why each component, retrieval quality, hallucination reduction (Advanced) | `03-.../README.md` sections "Architecture", "Why each component", "How retrieval quality is handled", "How hallucinations are reduced" |
