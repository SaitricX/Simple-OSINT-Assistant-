import hashlib
import re
from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "documents"
DB = ROOT / "data/chroma_db"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

CHUNK_SIZE = 1200
OVERLAP = 200

def extract(path):
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return [
            (i + 1, page.extract_text() or "")
            for i, page in enumerate(reader.pages)
        ]
    return [(1, path.read_text(encoding="utf-8", errors="ignore"))]

def chunk_text(text):
    paragraphs = [
        re.sub(r"\s+", " ", p).strip()
        for p in re.split(r"\n\s*\n", text)
        if p.strip()
    ]

    chunks, current = [], ""

    for paragraph in paragraphs:
        while len(paragraph) > CHUNK_SIZE:
            if current:
                chunks.append(current)
                current = ""

            chunks.append(paragraph[:CHUNK_SIZE].strip())
            paragraph = paragraph[CHUNK_SIZE - OVERLAP:]

        candidate = f"{current}\n\n{paragraph}".strip()

        if len(candidate) <= CHUNK_SIZE:
            current = candidate
        else:
            if current:
                chunks.append(current)

            overlap = current[-OVERLAP:] if current else ""
            current = f"{overlap}\n\n{paragraph}".strip()

    if current:
        chunks.append(current)

    return chunks

def main():
    files = [
        p for p in INPUT.rglob("*")
        if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md"}
    ]

    if not files:
        print("No documents found:", INPUT)
        return

    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    client = chromadb.PersistentClient(path=str(DB))
    collection = client.get_or_create_collection(
        name="osint_knowledge",
        metadata={"hnsw:space": "cosine"}
    )

    for path in files:
        relative = path.relative_to(INPUT).as_posix()
        doc_id = hashlib.sha256(relative.encode()).hexdigest()[:24]

        chunks = []
        for page, text in extract(path):
            chunks.extend((page, chunk) for chunk in chunk_text(text))

        if not chunks:
            print("Skipped empty:", relative)
            continue

        texts = [chunk for _, chunk in chunks]
        ids = [
            f"doc_{doc_id}_{i}" for i in range(len(texts))
        ]
        metadata = [
            {
                "source": relative,
                "document_id": doc_id,
                "file_type": path.suffix.lower(),
                "page": page,
                "chunk": i
            }
            for i, (page, _) in enumerate(chunks)
        ]

        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        ).tolist()

        collection.delete(where={"document_id": doc_id})
        collection.upsert(
            ids=ids,
            documents=texts,
            metadatas=metadata,
            embeddings=vectors
        )

        print(f"Indexed {relative}: {len(texts)} chunks")

    print("Total records:", collection.count())

if __name__ == "__main__":
    main()
