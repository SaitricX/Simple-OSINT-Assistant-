
import json
import faiss
from sentence_transformers import SentenceTransformer

MODEL = "BAAI/bge-small-en-v1.5"

model = SentenceTransformer(MODEL, device="cpu")
index = faiss.read_index("data/embeddings/tools.faiss")

with open("data/embeddings/tools_records.jsonl", encoding="utf-8") as f:
    records = [json.loads(line) for line in f]

query = input("OSINT tool search: ")

query_vector = model.encode(
    ["Represent this sentence for searching relevant passages: " + query],
    normalize_embeddings=True
)

scores, indices = index.search(query_vector, 5)

for score, idx in zip(scores[0], indices[0]):
    if idx < 0:
        continue

    record = records[idx]
    print(f"\n{record['metadata']['name']} | Score: {score:.3f}")
    print(record["text"])
