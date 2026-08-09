# Gen AI intern take-home -- Q&A API

A small HTTP API that answers questions **only** from a set of documents, using Python, LangGraph, and Pinecone. See `docs/langgraph.md` for the full node-by-node writeup.

## LangGraph Audit Graph

```
              START
                |
                v
        +---------------+
        |   retrieve    |  query Pinecone top-k for current search_query (with Fast-Path bypass)
        +---------------+
                |
                v
        +---------------+
        |    grade      |  LLM judges: are excerpts sufficient? (+1 step_count)
        +---------------+
                |
        (conditional edge: route_after_grade)
                |
   +------------+------------+-------------------+
   | sufficient | insufficient, retries left      | insufficient / low-confidence / step_count >= MAX_RETRY_STEPS
   v            v                                 v
+----------+  +-----------+                  +----------------+
| generate |  |  rewrite  |--> back to retrieve|  cannot_answer |
+----------+  +-----------+                  +----------------+
   |                                               |
   v                                               v
  END                                             END
```

| Node | Responsibility |
|---|---|
| `retrieve` | Queries Pinecone vector index for top `TOP_K` chunks. Checks `SCORE_THRESHOLD = 0.25` for fast-path bypass. |
| `grade` | Asks LLM if retrieved excerpts are sufficient. Skips LLM calls on fast-path low-confidence matches. |
| `rewrite` | Rephrases user query with synonyms to broaden recall when retrying. |
| `generate` | Generates answer strictly from retrieved chunk text with verified, grounded chunk citations. |
| `cannot_answer` | Reached when `MAX_RETRY_STEPS` or fast-path is triggered. Returns *"I cannot find this in the provided documents."*. |

## 1. Install

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Requires Python 3.10+.

## 2. Set env vars

```bash
cp .env.example .env
```

Fill in `.env` with your own keys:

| Var | What it's for |
|---|---|
| `OPENAI_API_KEY` | embeddings + chat model |
| `PINECONE_API_KEY` | vector index |
| `PINECONE_INDEX_NAME` | index name (created automatically if missing) |
| `PINECONE_CLOUD` / `PINECONE_REGION` | serverless spec for index creation, e.g. `aws` / `us-east-1` |
| `EMBEDDING_MODEL` / `EMBEDDING_DIM` | must match -- `text-embedding-3-small` is 1536-dim |
| `CHAT_MODEL` | used for grading, query rewriting, and answer generation |
| `TOP_K` | chunks retrieved per search |
| `MAX_RETRY_STEPS` | max retrieve/grade loops before giving up (see `docs/langgraph.md`) |
| `CORPUS_DIR` | where `ingest.py` reads files from |

Never commit `.env` -- only `.env.example` (dummy values) is checked in.

## 3. Get the sample corpus

Download the sample corpus zip from the assignment page and unzip it into `gen_ai_takehome_sample_corpus/` at the repo root (or point `CORPUS_DIR` at wherever you put it). Ingest currently reads `.txt` and `.md` files (see `SUPPORTED_EXTENSIONS` in `ingest.py`) -- add extraction (e.g. `pypdf`) there if your corpus includes other formats.

## 4. Ingest

Pinecone index creation is automatic -- `ingest.py` calls `ensure_index()` before upserting, so there's no separate "create the index" step.

```bash
python ingest.py
# or: python ingest.py path/to/other/corpus
```

This chunks each file, embeds the chunks, and upserts them to Pinecone with metadata (`source` file path, `chunk_index`, and the chunk text itself, so answers can cite it later).

### Pinecone checklist

- **Creating the index**: `ensure_index()` in `app/pinecone_store.py` checks `pc.list_indexes()` and calls `pc.create_index(...)` only if `PINECONE_INDEX_NAME` doesn't already exist. Dimension/metric/cloud/region all come from env vars.
- **Running ingest twice**: safe. Each chunk's id is `sha256(f"{relative_source_path}::{chunk_index}")` (see `make_chunk_id`) -- deterministic, not random -- so re-ingesting the same files **overwrites the same vector ids** instead of creating duplicates. If you rename or delete a source file, its old vectors will still be in the index (stale); delete the index or namespace first if you need a clean slate.

## 5. Start the API

```bash
uvicorn app.main:app --reload
```

## 6. Ask questions

Only `POST /ask` is needed to ask questions -- no CLI required.

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What court heard the Doe v. Example case?"}'
```

Response:

```json
{
  "answer": "...",
  "citations": [{"id": "…", "source": "some_file.txt"}],
  "trace": ["retrieve(step=0): 5 chunks", "grade(step=1): sufficient", "generate: 2 grounded citation(s)"]
}
```

`trace` is optional context showing which nodes ran -- useful for reviewing the LangGraph flow without reading logs.

Ask something the corpus doesn't cover and you should get:

```json
{"answer": "I cannot find this in the provided documents.", "citations": [], "trace": [...]}
```

Ingestion is also available over HTTP if you'd rather not use the CLI: `POST /ingest` with an optional `{"corpus_dir": "..."}` body.

## 7. Self-test

See `eval/README.md`. Short version:

```bash
python eval/run_self_test.py --base-url http://localhost:8000
```

Fill in `eval/self_test.json` with 10-15 real questions (from the assignment's sample test cases and/or your own) before running.

## Project layout

```
app/
  config.py          env vars
  chunking.py         paragraph/sentence-aware text splitter
  pinecone_store.py    index creation, embedding, upsert, query
  graph.py             LangGraph StateGraph for the ask flow
  main.py              FastAPI app: POST /ask, POST /ingest, GET /health
ingest.py              CLI entrypoint for ingestion
docs/langgraph.md       graph diagram + node-by-node writeup
eval/self_test.json     self-test questions
eval/run_self_test.py   runs self_test.json against a live API
```

## Notes / what's not done

- Chunking is a lightweight paragraph+sentence splitter (no extra dependency); swap in `langchain-text-splitters` if you want something more sophisticated.
- Only `.txt`/`.md` ingestion is wired up -- add a PDF/docx extractor if the corpus needs it.
- Single embedding/LLM provider (OpenAI) for simplicity; swap the calls in `app/pinecone_store.py` (`embed_texts`) and `app/graph.py` (`_chat_json`) for a different provider.
- No reranker/hybrid search -- listed as an optional extra in the brief, not required.

## Demo video

`<link to a 5-10 min video: install -> ingest -> start API -> a few /ask calls with citations -> one out-of-corpus question -> a walkthrough of docs/langgraph.md>`
