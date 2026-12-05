import chromadb
from chromadb.utils import embedding_functions

from src.policies_text import POLICIES

CHROMA_PATH = "data/chroma"
COLLECTION = "audit_policies"
MODEL_NAME = "all-MiniLM-L6-v2"


def chunk(text):
    """Split a policy into paragraphs. Each paragraph becomes one searchable chunk."""
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def main():
    embedder = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=MODEL_NAME)
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(
        name=COLLECTION,
        embedding_function=embedder,
        metadata={"hnsw:space": "cosine"},
    )

    ids, documents, metadatas = [], [], []
    for policy in POLICIES:
        for i, piece in enumerate(chunk(policy["text"])):
            ids.append(f"{policy['id']}-{i}")
            documents.append(f"{policy['title']}. {piece}")
            metadatas.append({"policy_id": policy["id"], "title": policy["title"]})

    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    print(f"Stored {collection.count()} chunks from {len(POLICIES)} policies")

    queries = [
        "three payments just under the approval limit on the same day",
        "supplier name appears twice with slightly different spelling",
        "invoice posted on a Sunday",
        "vendor amounts do not follow the expected first digit distribution",
    ]
    for q in queries:
        result = collection.query(query_texts=[q], n_results=2)
        print(f"\nQUESTION: {q}")
        for pid, meta, dist in zip(result["ids"][0], result["metadatas"][0], result["distances"][0]):
            print(f"  {pid:9s} {meta['title']:45s} distance={dist:.3f}")


if __name__ == "__main__":
    main()