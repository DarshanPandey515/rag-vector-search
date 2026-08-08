def test_rrf_fuses_rank_positions():
    from rag.retrieval.fusion import rrf_fuse

    # list1: A,B,C   list2: B,A,C
    out = rrf_fuse([["a", "b", "c"], ["b", "a", "c"]], k=60)
    ids = [item_id for item_id, _ in out]
    assert ids[0] == "a" or ids[0] == "b"
    assert set(ids) == {"a", "b", "c"}


def test_rrf_prefers_document_ranked_first_in_both():
    from rag.retrieval.fusion import rrf_fuse

    out = dict(rrf_fuse([["x", "y", "z"], ["x", "w", "z"]], k=60))
    assert out["x"] > out["z"]


def test_rrf_dict_items():
    from rag.retrieval.fusion import rrf_fuse

    items_a = [{"id": "1", "score": 5.0}, {"id": "2", "score": 3.0}]
    items_b = [{"id": "2", "score": 9.0}, {"id": "1", "score": 1.0}]
    out = dict(rrf_fuse([items_a, items_b], k=60))
    assert set(out) == {"1", "2"}