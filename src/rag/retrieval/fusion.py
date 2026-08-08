def rrf_fuse(ranked_lists, k=60):
    from collections import defaultdict

    scores = defaultdict(float)
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked):
            doc_key = item["id"] if isinstance(item, dict) else item
            scores[doc_key] += 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)