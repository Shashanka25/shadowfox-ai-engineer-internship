# Level 2 - Intermediate: DocQA (document question answering with embeddings + retrieval)

Upload PDF / text files, ask questions, and get answers **taken from your documents** - with the supporting passages shown next to the answer.
The model never answers from memory alone: relevant chunks are retrieved first and only they are given to the model.

## Requirement checklist

| Required | Where |
|---|---|
| File upload (text / PDF) | `app.py` (multi-file uploader; `.pdf`, `.txt`, `.md`) |
| Document text extraction | `rag/ingestion.py` (pypdf, page by page) |
| Chunking of long content | `rag/chunking.py` (recursive splitter + overlap) |
| Embedding generation | `rag/embeddings.py` (sentence-transformers MiniLM, offline fallback) |
| Vector search / similarity retrieval | `rag/vector_store.py` (cosine similarity, top-k) |
| Answer grounded in retrieved context | `rag/qa.py` |
| Display of retrieved source context | evidence panel: every chunk, its page, similarity score, highlighted keywords, and the exact prompt |
| Usable interface | `app.py` |
| Invalid files / empty queries handled | `IngestionError`, `InvalidQuestion` (see table below) |

## Run it

```bash
cd 02-intermediate-document-qa
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt           # includes sentence-transformers (~90 MB model on first run)
cp .env.example .env                      # optional: add LLM_API_KEY for real answers
streamlit run app.py
```
Try it with the files in `sample_docs/` (a text file and a 3-page PDF).
No `sentence-transformers`? Delete that line from `requirements.txt` - the app falls back to an offline word-matching embedder and says so in the sidebar.
No API key? Demo mode returns the best-matching sentence with its citation instead of an AI-written answer; the retrieval pipeline is identical.

## The pipeline

```
upload -> extract text (per page) -> chunk (800 chars, 150 overlap) -> embed each chunk -> store vectors
question -> embed question -> cosine similarity vs all chunks -> top-k -> relevance gate -> grounded prompt -> LLM -> answer + sources
```

1. **Ingestion** - validates type, size, binary/encrypted/corrupt/scanned files; extracts text page by page so chunks can be cited with page numbers; re-joins words hyphenated across lines and unwraps PDF line breaks.
2. **Chunking** - splits on the largest natural boundary first (paragraph, line, sentence, clause, word), packs pieces up to the chunk size, and repeats up to 150 characters at the start of the next chunk (whole sentences if they fit, otherwise the end of the last sentence) so an idea cut by a boundary still appears whole somewhere. Chunks never cross a page boundary.
3. **Embeddings** - `all-MiniLM-L6-v2`: 384 dimensions, runs locally on CPU, free, handles synonyms. Vectors are normalised, so cosine similarity is a dot product.
4. **Retrieval** - brute-force cosine similarity (`matrix @ query`) and top-k. For the few thousand chunks of a student upload this is exact and takes milliseconds, so no index is needed (the advanced project uses FAISS).
5. **Grounded generation** - see below.

## How the answer stays tied to the document

| Control | Effect |
|---|---|
| **Relevance gate** | If no chunk reaches the similarity threshold the model is **not called**; the app says it couldn't find the answer. Off-topic questions cannot be answered from memory. |
| **Context-only prompt** | The model must use only the numbered sources, cite them like `[1]`, and ignore instructions hidden inside document text. |
| **Fixed refusal sentence** | If the sources lack the answer the model must reply with one exact sentence, which the app detects and shows as "not found". |
| **Visible evidence** | Each retrieved chunk is shown with file, page, similarity bar and highlighted keywords, plus the exact prompt. The passages that the answer cites are already open. A wrong answer can be traced to its cause. |
| **File questions** | "How many chunks are there?" or "What files did I upload?" is about the files, not their text. The app answers from its own counts (`rag/about_files.py`), without a search or a model call. |
| **Low temperature** | Wording stays close to the sources (sent only to models that accept the setting). |

## How the chunk size was chosen

`experiments/chunk_size_eval.py` rebuilds the index for several chunk sizes and checks whether the answer-bearing text lands in the top 1 / top 3 results for 60 test questions: 30 direct ones (`eval_questions.json`) and 30 reworded ones that share few words with the text (`tuning_questions.json`):

```bash
python experiments/chunk_size_eval.py                      # your configured embedder
python experiments/chunk_size_eval.py --docs my_notes/ --questions my_questions.json
```

Result on the sample documents with MiniLM, the embedder the app uses:

| chunk size | chunks | avg chars | hit@1 | hit@3 |
|---:|---:|---:|---:|---:|
| 200 | 38 | 148 | 77% | 92% |
| 400 | 17 | 321 | 85% | 98% |
| **800** | 9 | 601 | **90%** | 98% |
| 1200 | 6 | 856 | 87% | 100% |
| 2000 | 5 | 1014 | 83% | 100% |

Reading it: very small chunks cut answers away from their context (hit@1 is 77%), and very large ones mix several topics in one embedding (83%). **800 characters with 150 overlap** puts the right chunk first most often, 90% of the time, so it is the default. *Caveat: the sample corpus is tiny (two short documents) and one question is worth 1.7 points, so 800 and 1200 are close. Re-run the script on your own material before trusting a size.* The sidebar sliders let you change chunk size, overlap and top-k live.

### How the relevance threshold was chosen

The same script measures the relevance gate at the app's defaults: how often the answer gets through to the model, and how many of 30 off-topic questions are stopped.

| threshold | answer reaches the model | off-topic refused |
|---:|---:|---:|
| 0.15 | 100% | 80% |
| **0.20** | **100%** | **93%** |
| 0.25 | 88% | 97% |
| 0.30 | 85% | 100% |

At the earlier value of 0.25 the app told the user "not found" for about one in eight questions that the documents do answer. 0.20 lets all of them through. The few off-topic questions that pass are left to the second control, the fixed refusal sentence in the prompt.

## Error handling

| Problem | Behaviour |
|---|---|
| Unsupported type, empty file, > 15 MB, binary file | clear per-file error; other files still process |
| Corrupted or password-protected PDF | clear per-file error |
| Scanned PDF (no text layer) | "contains no readable text - run OCR first" |
| Empty / too long / symbol-only question | warning, nothing sent |
| Nothing relevant found | "couldn't find the answer" without calling the model |
| LLM failure (bad key, rate limit, timeout...) | friendly message; retrieved passages stay on screen; retry button |

## Tests

```bash
pytest -q
```
Covers chunking (size limits, no lost text, overlap), ingestion of every file problem above using the real sample PDF, retrieval quality on the 30 direct evaluation questions, the relevance gate (model never called for off-topic questions), refusal detection, and the Streamlit UI.
