import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


class BM25Index:
    def __init__(self, chunks=None):
        self.chunks = chunks or []
        self.chunk_ids = []
        self.metadatas = []
        self.corpus = []
        self.tokenized = []
        self.index = None
        if chunks:
            self.build(chunks)

    def build(self, chunks):
        self.corpus = [c.page_content for c in chunks]
        self.chunk_ids = [str(c.metadata["chunk_id"]) for c in chunks]
        self.metadatas = [c.metadata for c in chunks]
        self.tokenized = [self.tokenize(t) for t in self.corpus]
        self.index = BM25Okapi(self.tokenized)

    @staticmethod
    def tokenize(text: str) -> list[str]:
        text = re.sub(r"[^\w\s']", " ", text.lower())
        return re.split(r"\s+", text.strip()) if text.strip() else []

    def search(self, query, n_results, metadata_filter=None):
        if not self.index or not self.corpus:
            return []
        scores = self.index.get_scores(self.tokenize(query))
        ranked = [
            i for i, _ in sorted(
                enumerate(scores),
                key=lambda pair: pair[1],
                reverse=True,
            )
        ]
        hits = []
        for i in ranked:
            if metadata_filter and not matches_filter(self.metadatas[i], metadata_filter):
                continue
            hits.append({
                "id": self.chunk_ids[i],
                "text": self.corpus[i],
                "metadata": self.metadatas[i],
                "score": float(scores[i]),
            })
            if len(hits) >= n_results:
                break
        return hits

    def count(self) -> int:
        return len(self.corpus)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "BM25Index | None":
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except (FileNotFoundError, EOFError, pickle.UnpicklingError):
            return None


def matches_filter(metadata, metadata_filter):
    for key, expected in metadata_filter.items():
        actual = metadata.get(key)
        if isinstance(expected, dict) and "$eq" in expected:
            expected = expected["$eq"]
        if actual != expected:
            return False
    return True