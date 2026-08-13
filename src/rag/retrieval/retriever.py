from concurrent.futures import ThreadPoolExecutor

from rag import embeddings
from rag.cache import CacheWithTTL, dict_key
from rag.config import get_settings
from rag.retrieval import fusion, mmr, reranker
from rag.stores import bm25, vector_store


class Retriever:
    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self.cache = CacheWithTTL()
        self.bm25_index = bm25.BM25Index.load(self.settings.bm25_path) if self.settings.use_bm25 else None
        self.collection = vector_store.get_collection(self.settings)

    def retrieve(self, question, metadata_filter=None, top_k=None):
        settings = self.settings
        top_k = top_k or settings.rrf_top_k
        metadata_filter = metadata_filter if metadata_filter is not None else settings.metadata_filter

        cache_key = dict_key("retrieval", {
            "q": question, 
            "f": metadata_filter,
            "k": top_k,
        })
        cached = self.cache.get_with_ttl(cache_key, settings.retrieval_cache_ttl_seconds)
        if cached is not None:
            return cached

        from rag.query import generate_variants

        variants = generate_variants(question, settings)

        with ThreadPoolExecutor(max_workers=min(8, len(variants) or 1)) as pool:
            variant_results = list(pool.map(
                lambda v: self.retrieve_variant(v, metadata_filter),
                variants,
            ))

        fused = fusion.rrf_fuse(variant_results, k=settings.rrf_k)
        candidate_ids = [chunk_id for chunk_id, _ in fused[: settings.mmr_pushdown_k]]

        by_id = vector_store.get_documents_by_ids(self.collection, candidate_ids)
        candidates = [
            {
                "id": chunk_id,
                "text": by_id[chunk_id]["text"],
                "metadata": by_id[chunk_id]["metadata"],
                "score": score,
            }
            for chunk_id, score in fused
            if chunk_id in by_id
        ][: settings.mmr_pushdown_k]

        if settings.mmr_enabled and len(candidates) > top_k:
            candidates = mmr.mmr_diversify(
                question, candidates,
                lambda_=settings.mmr_lambda,
                pool_k=len(candidates),
                top_k=top_k * 2,
            )

        if settings.use_reranker and candidates:
            results = reranker.rerank(question, candidates, top_k)
        else:
            results = candidates[:top_k]

        self.cache.put_with_ttl(cache_key, results)
        return results

    def retrieve_variant(self, question, metadata_filter):
        settings = self.settings
        vector_ids: list[str] = []
        if settings.use_bm25 and self.bm25_index:
            bm25_hits = self.bm25_index.search(
                question,
                n_results=settings.bm25_top_k,
                metadata_filter=metadata_filter,
            )
            vector_ids = [h["id"] for h in bm25_hits]

        chroma_ids = self.vector_search(question, metadata_filter)
        fused = fusion.rrf_fuse([vector_ids, chroma_ids], k=settings.rrf_k)
        return [chunk_id for chunk_id, _ in fused]

    def vector_search(self, question, metadata_filter):
        query_vec = embeddings.embed_query(question)
        results = vector_store.query_embeddings(
            self.collection,
            query_vec,
            n_results=self.settings.vector_top_k,
            metadata_filter=metadata_filter,
        )
        if results and results.get("ids"):
            return [str(i) for i in results["ids"][0]]
        return []