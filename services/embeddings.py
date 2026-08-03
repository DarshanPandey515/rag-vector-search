import config
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(config.EMBEDDING_MODEL)


def generate_document_embeddings(chunks):
    embeddings = model.encode(
        [c.page_content for c in chunks],
        normalize_embeddings=True
    )
    return embeddings


def generate_query_embedding(query):
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )
    return query_embedding
