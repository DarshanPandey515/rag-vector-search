import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    sources: list[dict] = field(default_factory=lambda: [
        {
            "type": "pdf", 
            "source": "python.pdf", 
            "path": str(DATA_DIR / "python.pdf")},
    ])

    chunking_strategy: str = "recursive"
    chunk_size: int = 500
    chunk_overlap: int = 100
    merge_pages: bool = True
    semantic_breakpoint_threshold_type: str = "percentile"
    semantic_breakpoint_threshold_amount: float = 95.0

    embedding_model: str = "BAAI/bge-base-en-v1.5"

    chroma_path: str = str(DATA_DIR / "db")
    collection_name: str = "documents"

    metadata_filter: dict | None = None

    vector_top_k: int = 5
    bm25_top_k: int = 10
    rrf_top_k: int = 6
    rrf_k: int = 60
    use_bm25: bool = True

    mmr_enabled: bool = True
    mmr_pushdown_k: int = 12
    mmr_lambda: float = 0.7

    use_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    enable_query_rewrite: bool = True
    enable_query_expansion: bool = True
    number_query_variants: int = 2

    llm_model: str = "llama-3.3-70b-versatile"

    cache_enabled: bool = True
    cache_path: str = str(DATA_DIR / "cache")
    retrieval_cache_ttl_seconds: int = 3600
    log_file: str = str(DATA_DIR / "logs" / "rag.log")

    bm25_path: str = str(DATA_DIR / "bm25" / "index.pkl")


def get_settings() -> Settings:
    if not hasattr(get_settings, "settings"):
        get_settings.settings = Settings(
            cache_enabled=env_bool("RAG_CACHE_ENABLED", True),
            use_reranker=env_bool("RAG_USE_RERANKER", True),
        )
    return get_settings.settings