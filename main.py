from services import chunker, embeddings, llm, loader, retriever, vector_store

docs = loader.load_pdf()

chunks = chunker.chunk_documents(docs)

document_embeddings = embeddings.generate_document_embeddings(chunks)

collection = vector_store.get_collection()
vector_store.store_documents(collection, chunks, document_embeddings)

query = "what is python?"

context = retriever.retrieve_context(query)

prompt = f"""
Answer only using the context

context: {context}

question: {query}
"""

answer = llm.generate_answer(prompt)

print(f"\n\n===============\n\n{answer}\n\n================\n\n")
