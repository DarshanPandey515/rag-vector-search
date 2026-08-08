def test_tokenize():
    from rag.stores.bm25 import BM25Index
    assert BM25Index.tokenize("Hello, World!") == ["hello", "world"]
    assert BM25Index.tokenize("it's a test") == ["it's", "a", "test"]
    assert BM25Index.tokenize("   ") == []


def test_search_ranks_exact_match_on_top():
    from langchain_core.documents import Document
    from rag.stores.bm25 import BM25Index

    chunks = [
        Document(page_content="python is a programming language", metadata={"chunk_id": 0, "source": "a"}),
        Document(page_content="cars and trucks on the highway", metadata={"chunk_id": 1, "source": "a"}),
        Document(page_content="the python package index", metadata={"chunk_id": 2, "source": "a"}),
    ]
    index = BM25Index(chunks)
    hits = index.search("python package", n_results=3)
    assert hits[0]["id"] == "2"
    assert {h["id"] for h in hits} == {"0", "1", "2"}


def test_bm25_metadata_filter():
    from langchain_core.documents import Document
    from rag.stores.bm25 import BM25Index

    chunks = [
        Document(page_content="python is a programming language", metadata={"chunk_id": 0, "source": "a.pdf"}),
        Document(page_content="python is a snake", metadata={"chunk_id": 1, "source": "b.pdf"}),
    ]
    index = BM25Index(chunks)
    hits = index.search("python", n_results=5, metadata_filter={"source": "b.pdf"})
    assert [h["id"] for h in hits] == ["1"]