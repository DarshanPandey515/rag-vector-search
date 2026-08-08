from dataclasses import dataclass
from langchain_core.documents import Document

from rag.config import get_settings


@dataclass
class MergedSource:
    source: str
    text: str
    offset_to_page: list


def chunk_documents(docs, settings=None):
    settings = settings or get_settings()

    merged = merge_pages_by_source(docs) if settings.merge_pages else no_merge(docs)

    chunks = []
    for blob in merged:
        raw_chunks = split_text(blob.text, settings)
        offsets = locate_offsets(blob.text, raw_chunks, settings)
        for text, (start, end) in zip(raw_chunks, offsets):
            pages = sorted({blob.offset_to_page[i] for i in range(start, min(end, len(blob.offset_to_page)))})
            chunks.append(Document(
                page_content=text,
                metadata={"source": blob.source, "chunk_id": None, "pages": pages},
            ))

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    return chunks


def merge_pages_by_source(docs):
    grouped: dict[str, list[Document]] = {}
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        grouped.setdefault(source, []).append(doc)

    blobs = []
    for source, group in grouped.items():
        pieces: list[str] = []
        offset_to_page: list[int] = []
        for doc in group:
            page = doc.metadata.get("page", doc.metadata.get("page_label", -1))
            pieces.append(doc.page_content)
            for _ in range(len(doc.page_content)):
                offset_to_page.append(page)
            if len(pieces) < len(group):
                pieces.append("\n")
                offset_to_page.append(page)

        blobs.append(MergedSource(source=source, text="".join(pieces), offset_to_page=offset_to_page))
    return blobs


def no_merge(docs):
    return [MergedSource(
        source=doc.metadata.get("source", "unknown"),
        text=doc.page_content,
        offset_to_page=[doc.metadata.get("page", doc.metadata.get("page_label", -1))] * len(doc.page_content),
    ) for doc in docs]


def split_text(text: str, settings):
    if settings.chunking_strategy == "semantic":
        chunks = semantic_split(text, settings)
    else:
        chunks = recursive_split(text, settings)
    return chunks


def recursive_split(text: str, settings):
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    return splitter.split_text(text)


def semantic_split(text: str, settings):
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_experimental.text_splitter import SemanticChunker

    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    splitter = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type=settings.semantic_breakpoint_threshold_type,
        breakpoint_threshold_amount=settings.semantic_breakpoint_threshold_amount,
    )
    chunks = splitter.split_text(text)
    if settings.chunk_overlap > 0:
        chunks = apply_overlap(chunks, settings.chunk_overlap)
    return chunks


def apply_overlap(chunks: list[str], overlap: int) -> list[str]:
    out: list[str] = []
    for i, chunk in enumerate(chunks):
        if i > 0 and overlap > 0:
            tail = chunks[i - 1][-overlap:]
            chunk = tail + "\n" + chunk
        out.append(chunk)
    return out


def locate_offsets(full_text: str, chunks: list[str], settings) -> list[tuple[int, int]]:
    cursor = 0
    offsets = []
    for chunk in chunks:
        start = full_text.find(chunk, cursor)
        if start == -1:
            start = cursor
        offsets.append((start, start + len(chunk)))
        step = len(chunk) - settings.chunk_overlap
        cursor = max(start + step, start + 1)
    return offsets