def test_merge_pages_preserves_source_and_pages():
    from langchain_core.documents import Document
    from rag.chunking import merge_pages_by_source

    docs = [
        Document(page_content="aaa bbb ccc", metadata={"source": "x.pdf", "page": 0}),
        Document(page_content="ddd eee fff", metadata={"source": "x.pdf", "page": 1}),
    ]
    blobs = merge_pages_by_source(docs)
    assert len(blobs) == 1
    assert blobs[0].source == "x.pdf"
    # both pages live in one merged stream (chunks can now cross the boundary)
    assert "ccc" in blobs[0].text and "ddd" in blobs[0].text
    assert blobs[0].text.index("ddd") > blobs[0].text.index("ccc")
    # offsets map back to their origin page
    text = blobs[0].text
    idx = text.index("ddd")
    assert blobs[0].offset_to_page[idx] == 1


def test_merge_groups_by_source():
    from langchain_core.documents import Document
    from rag.chunking import merge_pages_by_source

    docs = [
        Document(page_content="aaa", metadata={"source": "a.pdf", "page": 0}),
        Document(page_content="bbb", metadata={"source": "b.pdf", "page": 0}),
    ]
    blobs = merge_pages_by_source(docs)
    assert {b.source for b in blobs} == {"a.pdf", "b.pdf"}


def test_recursive_chunks_use_overlap():
    from langchain_core.documents import Document
    from rag.chunking import chunk_documents
    from rag.config import Settings

    text = ("the quick brown fox jumps over the lazy dog. " * 40)
    settings = Settings(
        chunk_size=120,
        chunk_overlap=30,
        chunking_strategy="recursive",
        merge_pages=False,
    )
    chunks = chunk_documents([Document(page_content=text, metadata={"source": "t", "page": 0})], settings)
    assert len(chunks) > 1
    # overlap means some content appears in two neighbours
    found_shared = False
    for i in range(1, len(chunks)):
        prev_tail = chunks[i - 1].page_content[-30:].strip()
        if prev_tail in chunks[i].page_content:
            found_shared = True
            break
    assert found_shared