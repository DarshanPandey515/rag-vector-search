class QueryValidationError(ValueError):
    pass


def validate_query(query: str, min_length: int = 3, max_length: int = 1000) -> str:
    query = (query or "").strip()
    if not query:
        raise QueryValidationError("Query must not be empty")
    if len(query) < min_length:
        raise QueryValidationError(f"Query too short (min {min_length} chars)")
    if len(query) > max_length:
        raise QueryValidationError(f"Query too long (max {max_length} chars)")
    if not any(char.isalnum() for char in query):
        raise QueryValidationError("Query must contain letters or numbers")
    return query