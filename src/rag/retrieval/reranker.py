from sentence_transformers import CrossEncoder

from rag.config import get_settings

model = None


def get_model(settings=None):
    global model
    if model is None:
        settings = settings or get_settings()
        model = CrossEncoder(settings.reranker_model)
    return model


def rerank(query, candidates, top_k, settings=None):
    if not candidates:
        return []
    encoder = get_model(settings)
    pairs = [(query, c["text"]) for c in candidates]
    scores = encoder.predict(pairs)
    for candidate, score in zip(candidates, scores):
        candidate["score"] = float(score)
    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates[:top_k]