# Simple OSINT Assistant

A fully local OSINT research assistant. Ask a question, it searches your own knowledge
base and answers with citations from a small local model.

No API keys. No cloud. Nothing leaves your machine.

![local](https://img.shields.io/badge/runs-100%25%20local-brightgreen)
![model](https://img.shields.io/badge/model-Qwen2.5--1.5B-blue)
![python](https://img.shields.io/badge/python-3.11+-blue)

---

## What it is

A question goes in. It is turned into a vector, matched against a ChromaDB collection
of document chunks and OSINT tool cards, and the best 5 matches are handed to
`Josiefied-Qwen2.5-1.5B`. The model answers using only those passages and labels each
claim `[S1]`, `[S2]`… pointing at the source and page.

If nothing relevant is found, it says so instead of guessing.

**Stack:** ChromaDB · `bge-small-en-v1.5` embeddings · `mlx-lm` · Qwen2.5-1.5B · 527 indexed records

---

## Features

- **Cited answers** — every claim tagged `[S#]` with source and page. Invalid or missing
  citations reject the answer.
- **Refuses when unsure** — a distance cutoff means weak matches never reach the model.
- **Conversation memory** — 3 turns of history, plus pronoun resolution so
  "how much does *it* cost?" still refers to the last tool.
- **Typo repair** — a small map fixes common domain typos before searching.
- **Two data sources** — PDFs/TXT/MD documents and a 218-tool OSINT directory in one index.
- **Retrieval inspector** — search the knowledge base without the model in the loop.

---

## How it works

```
question → embed → ChromaDB (top 5, distance ≤ 0.35)
                 → context [S1]…[S5] + history
                 → Qwen2.5-1.5B via MLX
                 → answer with citations, or "not in the database"
```

---

## Quick start

```bash
git clone https://github.com/SaitricX/Simple-OSINT-Assistant-.git
cd Simple-OSINT-Assistant-
git lfs pull            # 869 MB model weights are stored in LFS

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python app/rag_chat.py
```

Then ask away:

```
You: tools for finding accounts from an email

Assistant:
Two tools cover email-based account discovery.

- IntelBase — freemium, finds accounts linked to an email [S1]
- EmailRep — reputation lookup for an email address [S2]
```

---

## Commands

| Command | Does |
|---|---|
| `exit` / `quit` | quit |
| `clear` | forget the conversation |
| `history` | print stored turns |

---

## Rebuilding the knowledge base

Add files to `documents/`, then:

```bash
python scripts/ingest_documents.py    # PDFs / TXT / MD → ChromaDB
python scripts/ingest_tools.py        # tool JSON → jsonl
python scripts/build_chroma.py        # jsonl → ChromaDB
python scripts/search_rag.py          # search without the model
```

Re-indexing is safe to repeat — chunks are replaced per document.

---

## Settings

All in the top of `app/rag_chat.py`:

| Constant | Default | Meaning |
|---|---|---|
| `TOP_K` | `5` | passages per question |
| `MAX_DISTANCE` | `0.35` | lower = stricter |
| `MAX_TOKENS` | `400` | answer length |
| `MAX_HISTORY_TURNS` | `3` | memory depth |

---

## Project layout

```
app/rag_chat.py              the assistant
scripts/ingest_documents.py  documents → ChromaDB
scripts/ingest_tools.py      tool JSON → jsonl
scripts/build_chroma.py      jsonl → ChromaDB
scripts/search_rag.py        retrieval-only search
documents/                   source PDFs
data/raw/tools/tools.json    218-tool directory
data/chroma_db/              vector store
models/                      local model (Git LFS)
```

---

## Notes

- Needs Python 3.11+ and macOS on Apple silicon (`mlx-lm` is Apple-only).
- For other platforms, swap the `mlx_lm` loader in `app/rag_chat.py` for `transformers`.
- The tool is for lawful, source-backed research. It reads only your local corpus —
  it does not scan, probe, or contact anything.

## Credits

- Model: `Josiefied-Qwen2.5-1.5B` · Embeddings: `BAAI/bge-small-en-v1.5`
- Retrieval: ChromaDB · Generation: MLX · Tool data: `onionbag2/osint-tools`
- AI tools were used throughout development to support implementation, debugging, and research.
