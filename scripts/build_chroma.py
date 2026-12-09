
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
from pathlib import Path

import torch
import chromadb
from sentence_transformers import SentenceTransformer

torch.set_num_threads(1)

INPUT = Path("data/processed/tools.jsonl")
DB_PATH = "data/chroma_db"
MODEL = "BAAI/bge-small-en-v1.5"

records = [
    json.loads(line)
    for line in INPUT.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

model = SentenceTransformer(MODEL, device="cpu")
client = chromadb.PersistentClient(path=DB_PATH)

collection = client.get_or_create_collection(
    name="osint_knowledge",
    metadata={"hnsw:space": "cosine"}
)

for start in range(0, len(records), 8):
    batch = records[start:start + 8]
    texts = [r["text"] for r in batch]

    vectors = model.encode(
        texts,
        batch_size=1,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    ).tolist()

    collection.upsert(
        ids=[f"tool_{i}" for i in range(start, start + len(batch))],
        documents=texts,
        metadatas=[r["metadata"] for r in batch],
        embeddings=vectors
    )

    print(f"Indexed {min(start + 8, len(records))}/{len(records)}")

print("Complete:", collection.count(), "records")

