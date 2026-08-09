# rag-retrieval-pipeline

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
git clone git@github.com:DarshanPandey515/rag-vector-search.git
cd rag-vector-search

python -m venv venv && source venv/bin/activate
pip install -r requirements.txt        # or: pip install -e ".[dev]"
cp .env.example .env                   # add GROQ_API_KEY
```

## Usage

Three CLI commands (also runnable as `rag` after `pip install -e .`):

| Command | What it does |
| --- | --- |
| `python -m rag.main index` | Build/refresh the Chroma vector store + persisted BM25 index from your configured `sources` (batch step, slow first run) |
| `python -m rag.main query "..."` | Answer a question against the existing index (serving step, fast) |
| `python -m rag.main run "..."` | Convenience: index, then query, in one process |

```
$ python -m rag.main index                        # first run only
$ python -m rag.main query "how do I install python?"
```

> The rest of the pipeline is: load → clean → chunk → embed → store (index), and
> validate → rewrite/expand → hybrid retrieve → RRF fuse → MMR → rerank → LLM
> (query). Both stages log timings to the console and write JSONL traces to
> `data/logs/rag.log`. Repeating the same question hits the retrieval cache
> and answers in milliseconds.

### Example run: `index`

```
$ python -m rag.main index
2026-08-09 01:21:38,561 [INFO] loaded 143 docs from 1 source(s)
2026-08-09 01:21:38,561 [INFO] [load] 1232.8ms
2026-08-09 01:21:38,572 [INFO] chunking=recursive -> 327 chunks
2026-08-09 01:21:38,572 [INFO] [chunk] 10.2ms
2026-08-09 01:22:45,672 [INFO] stored 327 chunks in ChromaDB
2026-08-09 01:22:45,676 [INFO] [embed+store] 67102.5ms
2026-08-09 01:22:45,696 [INFO] built BM25 over 327 chunks -> data/bm25/index.pkl
2026-08-09 01:22:45,696 [INFO] [bm25_build] 19.6ms
2026-08-09 01:22:45,696 [INFO] Total pipeline: 68365.1ms
```

### Example run: `query` (cold process)

```
$ python -m rag.main query "how do I install python on my machine"
2026-08-09 01:23:14,265 [INFO]   [1] (source=python.pdf, score=5.728) are valid, what operating-system functionality you can access...
2026-08-09 01:23:14,265 [INFO]   [2] (source=python.pdf, score=5.690) them on your computer, run the packages and update them...
2026-08-09 01:23:14,266 [INFO]   [3] (source=python.pdf, score=5.678) https://www.python.org Then install the additional Python Packages...
2026-08-09 01:23:14,266 [INFO]   [4] (source=python.pdf, score=5.486) with your OS (Operating System). The python program that you have...
2026-08-09 01:23:14,266 [INFO]   [5] (source=python.pdf, score=2.513) Note that Python support is available only on Visual Studio...
2026-08-09 01:23:14,266 [INFO]   [6] (source=python.pdf, score=2.083) ally select which components you want to install...
2026-08-09 01:23:14,266 [INFO] [retrieve] 15934.2ms
2026-08-09 01:23:16,178 [INFO] [answer] 1912.0ms
2026-08-09 01:23:16,178 [INFO] Total pipeline: 17846.2ms

===============

To install Python on your machine, you have multiple options [Source 1]. You can
install a Python distribution, such as CPython from python.org, Anaconda,
Enthought Canopy, or WinPython, among others.

If you choose to install the core Python, you can download it from
https://www.python.org [Source 1, Source 3]. After installing the core Python,
you can install additional Python packages using PIP (Python Package Index)
[Source 1, Source 3]. ... Make sure to download and run the latest Visual Studio
2017 installer for Windows [Source 6].

In summary, the steps to install Python on your machine are:
1. Choose a Python distribution (e.g. CPython, Anaconda) or install the core Python from python.org.
2. If you installed the core Python, install additional packages using PIP.
3. Access PIP from the Command Prompt (Windows) or Terminal window (macOS).
4. Alternatively, use Anaconda Prompt, or Visual Studio/Visual Studio Code with integrated Python support.

Please refer to the relevant sources for more detailed instructions.

================
```

Re-running the same question hits the disk cache:

```
2026-08-09 01:23:35,940 [INFO] [retrieve] 0.3ms
2026-08-09 01:23:35,941 [INFO] [answer] 0.3ms
2026-08-09 01:23:35,941 [INFO] Total pipeline: 0.6ms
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
