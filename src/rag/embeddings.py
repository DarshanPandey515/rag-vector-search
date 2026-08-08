import numpy as np

from rag.cache import DiskCache
from rag.config import Settings, get_settings

model = None
cache = DiskCache()


def get_model(settings: Settings | None = None):
    global model
    if model is None:
        from sentence_transformers import SentenceTransformer
        settings = settings or get_settings()
        model = SentenceTransformer(settings.embedding_model)
    return model


def embed_documents(texts: list[str], settings=None) -> list[np.ndarray]:
    return get_model(settings).encode(list(texts), normalize_embeddings=True)


def embed_query(query: str, settings=None) -> np.ndarray:
    key = f"query_embedding:{query}"
    hit = cache.get(key)
    if hit is not None:
        return hit
    vector = get_model(settings).encode([query], normalize_embeddings=True)[0]
    cache.set(key, vector)
    return vector