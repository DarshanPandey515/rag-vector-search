import chromadb

from rag.config import get_settings


def get_collection(settings=None):
    settings = settings or get_settings()
    client = chromadb.PersistentClient(path=settings.chroma_path)
    collection = client.get_or_create_collection(
        settings.collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def store_documents(collection, chunks, embeddings, settings=None):
    collection.add(
        documents=[c.page_content for c in chunks],
        embeddings=embeddings.tolist(),
        metadatas=[c.metadata for c in chunks],
        ids=[str(c.metadata["chunk_id"]) for c in chunks],
    )


def query_embeddings(collection, query_embedding, n_results, metadata_filter=None):
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=n_results,
        where=metadata_filter,
        include=["documents", "metadatas", "distances"],
    )
    return results


def get_documents_by_ids(collection, ids):
    data = collection.get(ids=[str(i) for i in ids], include=["documents", "metadatas"])
    by_id = {str(i): {"text": t, "metadata": m} for i, t, m in zip(data["ids"], data["documents"], data["metadatas"])}
    return by_id