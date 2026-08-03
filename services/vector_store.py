import chromadb
import config


def get_collection():
    client = chromadb.PersistentClient(path=config.CHROMA_PATH)
    collection = client.get_or_create_collection(config.COLLECTION_NAME)
    return collection


def store_documents(collection, chunks, embeddings):
    collection.add(
        documents=[c.page_content for c in chunks],
        embeddings=embeddings.tolist(),
        metadatas=[c.metadata for c in chunks],
        ids=[str(i) for i in range(len(chunks))]
    )


def query_embeddings(collection, query_embeddings):
    results = collection.query(
        query_embeddings=[query_embeddings.tolist()],
        n_results=5
    )
    return results
