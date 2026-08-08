from rag import chunking, embeddings, loader
from rag.config import get_settings
from rag.observability import Tracer
from rag.retrieval.retriever import Retriever
from rag.stores import bm25, vector_store


def index(settings=None, tracer=None):
    settings = settings or get_settings()
    tracer = tracer or Tracer()
    logger = tracer.logger

    with tracer.span("load"):
        docs = loader.load_all_sources(settings)
        logger.info(f"loaded {len(docs)} docs from {len(settings.sources)} source(s)")

    with tracer.span("chunk"):
        chunks = chunking.chunk_documents(docs, settings)
        logger.info(f"chunking={settings.chunking_strategy} -> {len(chunks)} chunks")

    with tracer.span("embed+store"):
        collection = vector_store.get_collection(settings)
        if collection.count() > 0:
            existing = collection.get(include=[])["ids"]
            for start in range(0, len(existing), 500):
                collection.delete(ids=existing[start:start + 500])
        vecs = embeddings.embed_documents([c.page_content for c in chunks], settings)
        vector_store.store_documents(collection, chunks, vecs, settings)
        logger.info(f"stored {len(chunks)} chunks in ChromaDB")

    with tracer.span("bm25_build"):
        idx = bm25.BM25Index(chunks)
        idx.save(settings.bm25_path)
        logger.info(f"built BM25 over {idx.count()} chunks -> {settings.bm25_path}")

    tracer.summary()
    return len(chunks)


def query(question, settings=None, tracer=None):
    settings = settings or get_settings()
    tracer = tracer or Tracer()
    logger = tracer.logger

    from rag.validation import validate_query

    question = validate_query(question)

    retriever = Retriever(settings)

    with tracer.span("retrieve"):
        hits = retriever.retrieve(question)
        for rank, hit in enumerate(hits, start=1):
            src = (hit.get("metadata") or {}).get("source", "?")
            score = hit.get("score", 0.0)
            preview = hit["text"][:80].replace("\n", " ")
            logger.info(f"  [{rank}] (source={src}, score={score:.3f}) {preview}...")

    with tracer.span("answer"):
        from rag.generation import llm, prompts

        system, user = prompts.build_rag_messages(question, hits)
        answer = llm.complete(user, system, settings)

    tracer.summary()
    return answer, hits


def run(question, settings=None, tracer=None):
    settings = settings or get_settings()
    tracer = tracer or Tracer()
    index(settings, tracer)
    return query(question, settings, tracer)