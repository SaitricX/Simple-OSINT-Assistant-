# Simple OSINT Assistant

A fully local, offline RAG research assistant for OSINT. Ask a question, it retrieves
relevant passages from a curated knowledge base and a 218-tool OSINT directory, then
answers with a small local model — every claim cited back to the exact source and page.
No API keys, no network calls at query time.

Built to run on Apple silicon through **MLX** with a **1.5B** parameter model, so it
fits comfortably in unified memory and answers in seconds.

---

## What it does

| | |
|---|---|
| **Retrieval** | ChromaDB vector store, cosine similarity, top-5 with a hard distance cutoff (`0.35`) |
| **Embeddings** | `BAAI/bge-small-en-v1.5` (384-dim, normalized, CPU) |
| **Generation** | `Josiefied-Qwen2.5-1.5B` via `mlx-lm`, 400 token cap, `<think>` blocks stripped |
| **Knowledge base** | 527 indexed records — document chunks (PDF/TXT/MD) + 218 OSINT tools |
| **Citations** | Answer must cite `[S1]…[S5]`; any missing or out-of-range ID rejects the answer instead of shipping a hallucination |
| **Memory** | 3-turn conversation history + topic tracking for pronoun follow-ups ("what does *it* cost?") |
| **Guardrails** | Retrieval gate — if nothing is within the distance cutoff, it says so rather than inventing an answer |

Everything runs on-device. Document text, queries, and answers never leave the machine.

---

## How it works

```
                        ┌──────────────────────────────┐
   question ──────────► │  normalize + typo repair     │
                        │  pronoun → last_topic expand │
                        └───────────────┬──────────────┘
                                        │
                                        ▼
                        ┌──────────────────────────────┐
                        │  bge-small-en-v1.5 embedding │
                        └───────────────┬──────────────┘
                                        │  cosine search
                                        ▼
                        ┌──────────────────────────────┐
                        │  ChromaDB  ·  527 records    │
                        │  distance ≤ 0.35  →  top 5   │
                        └───────────────┬──────────────┘
                                        │  no match → refuse
                                        ▼
                        ┌──────────────────────────────┐
                        │  context builder [S1]…[S5]   │
                        │  + 3 turns of history        │
                        └───────────────┬──────────────┘
                                        │
                                        ▼
                        ┌──────────────────────────────┐
                        │  Josiefied-Qwen2.5-1.5B      │
                        │  via mlx-lm · 400 tokens     │
                        └───────────────┬──────────────┘
                                        │
                              ┌─────────┴─────────┐
                      no citation            citations valid
                              │                   │
                              ▼                   ▼
                        reject + retry       answer + sources
```

**Two ingestion paths feed one collection:**

- `scripts/ingest_documents.py` — walks `documents/`, extracts text per PDF page,
  chunks at 1200 chars with 200-char overlap, embeds, upserts. Re-running a file
  replaces its chunks by `document_id` hash, so it is idempotent.
- `scripts/ingest_tools.py` → `scripts/build_chroma.py` — normalizes the 218-tool
  JSON directory into `jsonl`, then embeds it into the same `osint_knowledge`
  collection with tool metadata (`name`, `category`, `url`, `price`).

The chat app does not care which path a record came from: metadata lookup falls back
across `source`/`name` and `page`/`category`, so document chunks and tool cards render
in the same citation format.

---

## Quick start

```bash
git clone https://github.com/SaitricX/Simple-OSINT-Assistant-.git
cd Simple-OSINT-Assistant-
git lfs pull                # 869 MB model weights live in LFS

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the assistant:

```bash
python app/rag_chat.py
```

Expected first run — model loading takes a few seconds:

```
Loading embedding model...
Embedding model ready!
Connecting ChromaDB...
Knowledge records: 527
Loading Josiefied Qwen2.5 1.5B...
Model ready!

=============================================
       OSINT RAG ASSISTANT
       Josiefied Qwen2.5 1.5B
=============================================

Commands: exit | clear | history
```

Then ask something:

```
You: tools for finding accounts from an email

Corrected query: tools for finding accounts from an email

Assistant:
Two tools in the directory cover email-based account discovery.

- IntelBase — freemium, finds accounts and data linked to an email address [S1]
- EmailRep — reputation lookup for an email address [S2]

Both are passive: they query third-party aggregations rather than
probing the target directly [S1][S2].

Retrieved sources:

[S1] onionbag2/osint-tools
Page: N/A
Distance: 0.1842
URL: https://intelbase.is/
```

---

## Commands

| Command | Effect |
|---|---|
| `exit` / `quit` | Leave |
| `clear` | Wipe conversation history and topic memory |
| `history` | Print the stored turns |

Ask the same follow-up twice and watch topic expansion work:

```
You: tell me about Maltego
You: how much does it cost?     # "it" resolves to Maltego before searching
```

---

## Rebuilding the knowledge base

Add PDFs/TXT/MD to `documents/` and re-index — no need to wipe the DB:

```bash
python scripts/ingest_documents.py
```

Rebuild the tool index from source JSON:

```bash
python scripts/ingest_tools.py     # JSON → jsonl
python scripts/build_chroma.py     # jsonl → ChromaDB
```

Inspect what is retrievable without the LLM in the loop:

```bash
python scripts/search_rag.py
```

---

## Tuning

All knobs are constants at the top of `app/rag_chat.py`:

| Constant | Default | Effect |
|---|---|---|
| `TOP_K` | `5` | Chunks pulled per query |
| `MAX_DISTANCE` | `0.35` | Cosine distance cutoff — lower is stricter, more refusals |
| `MAX_TOKENS` | `400` | Answer length cap |
| `MAX_HISTORY_TURNS` | `3` | Turns of memory fed back into the prompt |
| `EMBEDDING_MODEL` | `bge-small-en-v1.5` | Must match the model used at ingest time |
| `CORRECTIONS` | 6 entries | Domain typo map (`setelight` → `satellite`, …) |

The citation validator is deliberately strict: an answer with no `[S#]` tags, or with
an ID higher than the number of retrieved sources, is discarded. Silence beats a
plausible fabrication.

---

## Project layout

```
app/rag_chat.py            interactive RAG chat (retrieval → prompt → citations)
scripts/ingest_documents.py PDF/TXT/MD → chunked, embedded, upserted to ChromaDB
scripts/ingest_tools.py     raw tool JSON → normalized jsonl
scripts/build_chroma.py     tool jsonl → ChromaDB
scripts/search_rag.py       retrieval-only inspector
scripts/embed.py            optional FAISS + flat index path
scripts/retrieve.py         FAISS nearest-neighbour CLI
data/raw/tools/tools.json   218-tool source directory
data/processed/             normalized jsonl
data/chroma_db/             persistent vector store (chroma.sqlite3)
documents/                  source PDFs, page-aware chunking
models/Josiefied-Qwen2.5-1.5B/  local model snapshot (Git LFS)
```

---

## Requirements

Python 3.11+, macOS on Apple silicon for the MLX generation path
(`mlx-lm` is Apple-only; replace the loader with `transformers` on other platforms).
See `requirements.txt` for pinned versions.

---

## Scope and intent

This is a research and learning tool for lawful, privacy-respecting OSINT: attribution,
verification, and source-backed reporting. It answers from your corpus only — it does
not scan, probe, scrape, or contact targets, and it will refuse when the corpus does not
support a claim.

## Credits

- Model: `Josiefied-Qwen2.5-1.5B` (Qwen2.5-1.5B Instruct fine-tune)
- Embeddings: `BAAI/bge-small-en-v1.5`
- Retrieval: ChromaDB · Generation: MLX
- Tool directory data: `onionbag2/osint-tools`
