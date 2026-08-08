def test_validate_rejects_empty_and_short():
    from rag.validation import QueryValidationError, validate_query

    for bad in ["", "   ", "..", "::"]:
        try:
            validate_query(bad)
            assert False, f"should reject {bad!r}"
        except QueryValidationError:
            pass


def test_validate_normalizes_and_accepts():
    from rag.validation import validate_query
    assert validate_query("  what is python?  ") == "what is python?"


def test_requiring_alphanumeric():
    from rag.validation import QueryValidationError, validate_query
    try:
        validate_query("?!?!")
        assert False
    except QueryValidationError:
        pass