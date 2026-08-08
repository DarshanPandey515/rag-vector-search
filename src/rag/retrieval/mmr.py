import numpy as np

from rag import embeddings


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return float(np.dot(a, b))


def mmr_diversify(query_text, candidates, lambda_=0.7, pool_k=12, top_k=6):
    if not candidates:
        return []

    pool = candidates[:pool_k]
    query_vec = embeddings.embed_query(query_text)
    doc_vecs = embeddings.embed_documents([c["text"] for c in pool])

    chosen: list[dict] = []
    remaining = list(range(len(pool)))
    for _ in range(min(top_k, len(pool))):
        best_idx = -1
        best_score = -float("inf")
        for i in remaining:
            relevance = similarity(query_vec, doc_vecs[i])
            if chosen:
                redundancy = max(similarity(doc_vecs[i], doc_vecs[j]) for j in chosen)
            else:
                redundancy = 0.0
            score = lambda_ * relevance - (1 - lambda_) * redundancy
            if score > best_score:
                best_score = score
                best_idx = i
        chosen.append(best_idx)
        remaining.remove(best_idx)

    return [pool[i] for i in chosen]