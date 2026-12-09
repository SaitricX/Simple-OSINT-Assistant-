
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

INPUT = Path("data/processed/tools.jsonl")
OUTPUT = Path("data/embeddings")

OUTPUT.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "BAAI/bge-small-en-v1.5"

# Load records
records = []
with INPUT.open(encoding="utf-8") as f:
    for line in f:
        if line.strip():
            records.append(json.loads(line))

if not records:
    raise ValueError("No tool records found.")

texts = [r["text"] for r in records]

# Load embedding model
print(f"Loading {MODEL_NAME}...")
model = SentenceTransformer(MODEL_NAME, device="cpu")

# Generate embeddings
print(f"Embedding {len(texts)} tools...")
embeddings = model.encode(
    texts,
    batch_size=16,
    normalize_embeddings=True,
    convert_to_numpy=True,
    show_progress_bar=True
)

embeddings = np.asarray(embeddings, dtype="float32")

# Create FAISS index using cosine similarity
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)

# Save index and matching records
faiss.write_index(index, str(OUTPUT / "tools.faiss"))

with (OUTPUT / "tools_records.jsonl").open("w", encoding="utf-8") as f:
    for record in records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Success: {index.ntotal} vectors indexed.")
print(f"Dimension: {embeddings.shape[1]}")
