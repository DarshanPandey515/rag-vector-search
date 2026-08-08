# rag-vector-search

A production-grade hybrid Retrieval-Augmented Generation (RAG) pipeline that answers questions from documents using **vector + BM25 retrieval**, **RRF fusion**, **MMR diversity**, **cross-encoder reranking**, and a Groq-hosted LLM.

Built as a learning project to understand AI/RAG concepts end to end.

## Pipeline

```
                        INDEX (batch)                       QUERY (serving)
  connectors (pdf|sql|confluence)                 validate query
        |                                                    |
        v                                                    v
  cleaner -> merge pages -> chunk (recursive|semantic)     rewrite/expand (parallel)
        |                                                    |
        v                 +----------------------------------+
  embed (bge)             |
        |                 v
  ChromaDB (metadata)  hybrid retrieve: vector + BM25 (parallel)
  BM25 -> persisted        |
                           v
                      RRF fusion
                           |
                           v
                      MMR diversity
                           |
                           v
                      cross-encoder rerank
                           |
                           v
                      prompt -> LLM (Groq) -> answer
```

## Project layout

```
pyproject.toml              Packaging + dev/test tooling
src/rag/
  main.py / __main__.py     CLI: index | query | run
  pipeline.py               Index and query orchestration
  config.py                 Settings dataclass (env-overridable)
  loader.py                 Dispatches to configured connectors
  connectors/               PDF, SQL, Confluence source adapters
  chunking.py               Merge pages -> chunk (recursive/semantic + overlap)
  cleaner.py                Text normalisation
  embeddings.py             bge embeddings for docs + queries (cached)
  stores/
    vector_store.py         ChromaDB persistence + search + metadata filter
    bm25.py                 BM25 lexical index (persisted)
  retrieval/
    retriever.py            Orchestrates hybrid retrieval + fusion + MMR + rerank
    fusion.py               Reciprocal Rank Fusion (RRF)
    mmr.py                  Maximum Marginal Relevance (redundancy control)
    reranker.py             Cross-encoder reranking
  generation/
    llm.py                  Groq LLM call (cached)
    prompts.py              RAG prompt engineering
  cache.py                  Disk cache (+ TTL for frequent queries)
  observability.py          Stage timings -> console + JSONL
  validation.py             Query validation
tests/                      Unit tests (pytest)
data/                       PDFs, vector DB, BM25, cache, logs (gitignored)
```

## Setup

```
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt        # or: pip install -e ".[dev]"
cp .env.example .env                   # add GROQ_API_KEY
python -m rag.main index               # build vector store + BM25 once
python -m rag.main query "your question"
```

## AI concepts covered

| Concept | Where |
| --- | --- |
| Embeddings | `src/rag/embeddings.py` |
| Vector similarity search | `src/rag/stores/vector_store.py` |
| Lexical/sparse search (BM25) | `src/rag/stores/bm25.py` |
| Hybrid retrieval | `src/rag/retrieval/retriever.py` |
| Result fusion (RRF) | `src/rag/retrieval/fusion.py` |
| Diversity (MMR) | `src/rag/retrieval/mmr.py` |
| Two-stage retrieval + reranking | `src/rag/retrieval/reranker.py` |
| Metadata filtering | `stores/vector_store.py`, `stores/bm25.py` |
| Semantic chunking + page merging | `src/rag/chunking.py` |
| Query rewriting / expansion | `src/rag/query.py` |
| Prompt engineering | `src/rag/generation/prompts.py` |
| Multi-source connectors | `src/rag/connectors/` |
| Caching (LLM, embeddings, retrieval) | `src/rag/cache.py` |
| Observability / tracing | `src/rag/observability.py` |
| Query validation | `src/rag/validation.py` |

## Common fixes implemented

- **Chunking artifacts** — pages are merged into one continuous text before
  chunking, so chunks keep context across page boundaries; recursive chunks
  overlap, semantic chunks get a context carry-over tail.
- **Duplicate information** — MMR drops chunks that repeat facts already
  covered by selected chunks.
- **Incomplete answers** — the prompt instructs the model to cover *all*
  distinct facts and cite sources, and to mention where things come from
  and what to do if something is missing.
- **Slow retrieval** — BM25 is pre-built at index time (never rebuilt per
  query), Chroma chunks are batch-fetched, query variants run in parallel,
  and frequent questions are cached for a TTL.

## Performance notes

First query in a fresh process pays model cold-start (~10-20s: loading the
sentence-transformer and cross-encoder weights). After that, per-process
queries are fast, and repeated questions hit the disk cache in ~0ms. For
production throughput you would keep the models warm in a long-running
server (e.g. FastAPI) rather than a one-shot CLI process.

## Config (src/rag/config.py)

- `sources` — connectors: `{"type": "pdf"|"sql"|"confluence", ...}`
- `chunking_strategy` — `"recursive"` | `"semantic"`; `merge_pages`, `chunk_size`, `chunk_overlap`
- `vector_top_k` / `bm25_top_k` / `rrf_top_k` / `rrf_k`
- `mmr_enabled`, `mmr_lambda` (1 = pure relevance, 0 = pure diversity)
- `use_reranker`, `reranker_model`
- `enable_query_rewrite`, `enable_query_expansion`, `number_query_variants`
- `metadata_filter` — e.g. `{"source": "python.pdf"}` or `{"source": {"$in": [...]}}`
- `cache_enabled`, `retrieval_cache_ttl_seconds`, `log_file`

## Notes

- `langchain-experimental` is used only for `SemanticChunker`. It is being
  sunset upstream, so it may eventually need to be swapped for the version
  that moves into `langchain-text-splitters`.
- The reranker downloads its cross-encoder weights on first use.
