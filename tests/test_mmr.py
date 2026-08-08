"""MMR picks diverse results (Issue 2). Uses tiny handcrafted vectors via monkeypatching."""
import numpy as np
from unittest.mock import patch

import rag.embeddings as embeddings_module
from rag.retrieval import mmr


def _candidates():
    return [
        {"id": "dup", "text": "dup", "score": 5.0},
        {"id": "dup2", "text": "dup2", "score": 4.0},
        {"id": "diff", "text": "diff", "score": 3.0},
    ]


class FakeEmbeddings:
    def __init__(self):
        self.vectors = {
            "dup": np.array([1.0, 0.0, 0.0]),
            "dup2": np.array([0.95, 0.05, 0.0]),
            "diff": np.array([0.1, 0.0, 1.0]),
        }
        # similarity between dup and dup2 is ~0.95 -> near duplicates

    def embed_query(self, _q):
        return np.array([1.0, 0.0, 0.0])

    def embed_documents(self, texts):
        return np.array([self.vectors[t] for t in texts])


def test_mmr_drops_near_duplicates():
    fake = FakeEmbeddings()
    with patch.object(mmr.embeddings, "embed_query", fake.embed_query), \
         patch.object(mmr.embeddings, "embed_documents", fake.embed_documents):
        # lambda=0.4 weights diversity heavily enough that dup2 (~dup) loses to diff
        out = mmr.mmr_diversify("q", _candidates(), lambda_=0.4, top_k=2)
    picked = [c["id"] for c in out]
    assert "diff" in picked
    assert picked[0] == "dup"