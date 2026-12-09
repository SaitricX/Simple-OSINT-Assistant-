
import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from mlx_lm import load, generate

# =====================================
# CONFIGURATION
# =====================================

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "chroma_db"
MODEL_PATH = ROOT / "models" / "Josiefied-Qwen2.5-1.5B"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

TOP_K = 5
MAX_DISTANCE = 0.35
MAX_TOKENS = 400
MAX_HISTORY_TURNS = 3

conversation_history = []
last_topic = None

CORRECTIONS = {
    "setelight": "satellite",
    "satelight": "satellite",
    "satelite": "satellite",
    "imajig": "imagery",
    "tols": "tools",
    "gimme": "give me",
}

SYSTEM = """
You are a local OSINT research assistant.

Rules:
- Use supplied knowledge sources for factual claims.
- Cite claims using [S1], [S2], etc.
- Cite the exact source page when available.
- Never invent tools, features, prices, URLs or sources.
- Distinguish verified facts from inference.
- State uncertainty when evidence is incomplete.
- If context is insufficient, say so.
- Focus on lawful, privacy-respecting research.
- Use conversation history for follow-up questions.
- Citation IDs refer only to current retrieved sources.
"""

# =====================================
# QUERY NORMALIZATION
# =====================================

def normalize_query(question):
    question = re.sub(r"^\s*\d+[.)]\s*", "", question)
    words = question.lower().split()

    return " ".join(
        CORRECTIONS.get(word.strip(".,!?;:"), word.strip(".,!?;:"))
        for word in words
    )


# =====================================
# LOAD EMBEDDINGS
# =====================================

print("Loading embedding model...")

embedder = SentenceTransformer(
    EMBEDDING_MODEL,
    device="cpu"
)

print("Embedding model ready!")


# =====================================
# CONNECT CHROMADB
# =====================================

print("Connecting ChromaDB...")

client = chromadb.PersistentClient(path=str(DB_PATH))

collection = client.get_collection(
    name="osint_knowledge"
)

print("Knowledge records:", collection.count())


# =====================================
# LOAD LOCAL MODEL
# =====================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model snapshot not found: {MODEL_PATH}"
    )

print("Loading Josiefied Qwen2.5 1.5B...")

model, tokenizer = load(str(MODEL_PATH))

print("Model ready!")


# =====================================
# RETRIEVAL
# =====================================

def retrieve(question):
    corrected = normalize_query(question)
    expanded = corrected

    if last_topic and re.search(
        r"\b(it|its|they|them|that|this|there)\b",
        corrected
    ):
        expanded = f"{last_topic} {corrected}"

    vector = embedder.encode(
        [expanded],
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=vector,
        n_results=min(TOP_K, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    matches = []

    if not results["documents"] or not results["documents"][0]:
        return corrected, matches

    for i, document in enumerate(results["documents"][0]):
        distance = results["distances"][0][i]

        if distance > MAX_DISTANCE:
            continue

        metadata = results["metadatas"][0][i] or {}

        matches.append({
            "document": document or "",
            "metadata": metadata,
            "distance": distance
        })

    return corrected, matches


# =====================================
# TOPIC TRACKING
# =====================================

def update_topic(question, matches):
    global last_topic

    normalized = normalize_query(question)

    for item in matches:
        name = item["metadata"].get("name", "")

        if name and name.lower() in normalized:
            last_topic = name
            return

    if len(matches) == 1:
        last_topic = matches[0]["metadata"].get(
            "name",
            matches[0]["metadata"].get("source")
        )


# =====================================
# BUILD SOURCE CONTEXT
# =====================================

def build_context(matches):
    sources = []

    for i, item in enumerate(matches, 1):
        metadata = item["metadata"]

        source = metadata.get(
            "source",
            metadata.get("name", "Unknown")
        )

        page = metadata.get("page", "N/A")
        url = metadata.get("url", "N/A")
        category = metadata.get("category", "N/A")

        sources.append(
            f"[S{i}]\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Category: {category}\n"
            f"URL: {url}\n"
            f"Content:\n{item['document']}"
        )

    return "\n\n".join(sources)


# =====================================
# GENERATE ANSWER
# =====================================

def ask_model(question, matches):
    global conversation_history

    context = build_context(matches)

    messages = [
        {"role": "system", "content": SYSTEM}
    ]

    messages.extend(
        conversation_history[-(MAX_HISTORY_TURNS * 2):]
    )

    messages.append({
        "role": "user",
        "content": (
            f"Knowledge context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer using only the supplied sources. "
            "Cite factual claims using exact labels such as [S1]. "
            "Include the source page when available. "
            "If evidence is insufficient, say so."
        )
    })

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    answer = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=MAX_TOKENS,
        verbose=False
    )

    answer = re.sub(
        r"<think>.*?</think>",
        "",
        answer,
        flags=re.DOTALL
    ).strip()

    valid_ids = {
        str(i) for i in range(1, len(matches) + 1)
    }

    citations = re.findall(r"\[S(\d+)\]", answer)

    if not citations:
        return "No valid citations generated. Please retry."

    if any(c not in valid_ids for c in citations):
        return "Invalid source citation. Please retry."

    conversation_history.extend([
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer}
    ])

    return answer


# =====================================
# DISPLAY SOURCES
# =====================================

def show_sources(matches):
    print("\nRetrieved sources:")

    for i, item in enumerate(matches, 1):
        metadata = item["metadata"]

        source = metadata.get(
            "source",
            metadata.get("name", "Unknown")
        )

        print(f"\n[S{i}] {source}")
        print(f"Page: {metadata.get('page', 'N/A')}")
        print(f"Distance: {item['distance']:.4f}")

        if metadata.get("url"):
            print("URL:", metadata["url"])


# =====================================
# CHAT LOOP
# =====================================

print("\n" + "=" * 45)
print("       OSINT RAG ASSISTANT")
print("       Josiefied Qwen2.5 1.5B")
print("=" * 45)

print("\nCommands: exit | clear | history")

while True:
    question = input("\nYou: ").strip()

    if not question:
        continue

    command = question.lower()

    if command in ("exit", "quit"):
        print("Goodbye!")
        break

    if command == "clear":
        conversation_history.clear()
        last_topic = None
        print("Conversation memory cleared.")
        continue

    if command == "history":
        for message in conversation_history:
            print(message["role"].upper() + ":", message["content"])
        continue

    corrected, matches = retrieve(question)

    print("\nCorrected query:", corrected)

    if not matches:
        print(
            "\nAssistant: No sufficiently relevant "
            "information found in the database."
        )
        continue

    update_topic(corrected, matches)

    answer = ask_model(corrected, matches)

    print("\nAssistant:")
    print(answer)

    show_sources(matches)
