from services import embeddings, vector_store


def retrieve_context(query):
    query_embedding = embeddings.generate_query_embedding(query)
    collection = vector_store.get_collection()
    results = vector_store.query_embeddings(collection, query_embedding)

    context = "\n\n".join(results["documents"][0])
    return context
