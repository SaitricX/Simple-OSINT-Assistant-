import chromadb
from sentence_transformers import SentenceTransformer

DB_PATH = "data/chroma_db"
MODEL = "BAAI/bge-small-en-v1.5"
TOP_K = 5

print("Loading embedding model...")
model = SentenceTransformer(MODEL, device="cpu")

client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_collection("osint_knowledge")

print(f"Knowledge records: {collection.count()}")

while True:
    query = input("\nSearch knowledge (q to quit): ").strip()

    if query.lower() == "q":
        break
    if not query:
        continue

    vector = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True
    ).tolist()

    results = collection.query(
        query_embeddings=vector,
        n_results=min(TOP_K, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    for i, document in enumerate(results["documents"][0]):
        metadata = results["metadatas"][0][i] or {}
        distance = results["distances"][0][i]

        print(f"\n--- Result {i+1} ---")
        print(f"Source: {metadata.get('source', metadata.get('name', 'Unknown'))}")
        print(f"Page: {metadata.get('page', 'N/A')}")
        print(f"Category: {metadata.get('category', 'N/A')}")
        print(f"Distance: {distance:.4f}")
        print(document)

