"""
Thin wrapper around a local, persistent ChromaDB instance.
Embeddings are generated externally (via Azure OpenAI) and passed in,
so Chroma is only used for storage + similarity search - keeping this
process lightweight and avoiding any local embedding models.
"""
import os
import chromadb

CHROMA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "chroma_db"
)
os.makedirs(CHROMA_DIR, exist_ok=True)

_client = None


def get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=CHROMA_DIR)
    return _client


def get_or_create_collection(name: str):
    client = get_client()
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


def delete_collection(name: str):
    client = get_client()
    try:
        client.delete_collection(name=name)
    except Exception:
        pass


def add_chunks(collection_name: str, ids: list[str], texts: list[str],
                embeddings: list[list[float]], metadatas: list[dict]):
    collection = get_or_create_collection(collection_name)
    collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)


def delete_by_document(collection_name: str, document_id: int):
    collection = get_or_create_collection(collection_name)
    collection.delete(where={"document_id": document_id})


def query(collection_name: str, query_embedding: list[float], top_k: int = 4):
    collection = get_or_create_collection(collection_name)
    count = collection.count()
    if count == 0:
        return {"documents": [[]], "metadatas": [[]], "distances": [[]]}
    return collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, count),
    )
def get_all_chunks(collection_name: str, limit: int = 200, offset: int = 0):
    """Returns indexed chunks (id, text, metadata) for browsing in the UI."""
    collection = get_or_create_collection(collection_name)
    return collection.get(limit=limit, offset=offset, include=["documents", "metadatas"])


def count_chunks(collection_name: str) -> int:
    collection = get_or_create_collection(collection_name)
    return collection.count()