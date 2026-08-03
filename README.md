# rag-vector-search

A local Retrieval-Augmented Generation (RAG) pipeline that answers questions from a PDF document using vector search and a Groq-hosted large language model.

## What it does

1. Loads a PDF from `data/python.pdf`.
2. Splits the text into overlapping chunks.
3. Generates embeddings for each chunk.
4. Stores the embeddings in a ChromaDB vector store.
5. Given a user query, finds the most relevant chunks.
6. Passes those chunks as context to an LLM, which answers using only that context.

## Architecture

```
data/python.pdf
      |
      v
loader (PyPDFLoader)
      |
      v
chunker (RecursiveCharacterTextSplitter)
      |
      v
embeddings (SentenceTransformer: BAAI/bge-base-en-v1.5)
      |
      v
vector_store (ChromaDB)
      |
      +--- query feed-forward ---+
      v                         v
retriever              embeddings(query)
      |                         |
      +-----------+-------------+
                  v
                 prompt (context + question)
                  |
                  v
              llm.generate_answer (Groq, llama-3.3-70b-versatile)
                  |
                  v
               printed answer
```

The pipeline is split into small, single-purpose services under `services/`, each working against a shared `config.py`.

## Project layout

```
config.py                    Global paths and model names
main.py                      Runs the end-to-end pipeline and prints the answer
services/
  loader.py        Reads the PDF file
  chunker.py       Splits text into overlapping chunks
  embeddings.py    Generates vector embeddings for documents and the query
  vector_store.py  Stores and persists embeddings in ChromaDB
  retriever.py     Finds context chunks relevant to a query
  llm.py           Calls the Groq API to generate the answer
data/              Contains the PDF and the vector database
```

## Setup

1. Create a virtual environment and install dependencies.

   ```
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Create a `.env` file from `.env.example` and add your Groq API key.

   ```
   cp .env.example .env
   ```

   Set `GROQ_API_KEY` in `.env`.

3. Place your PDF at `data/python.pdf` (or change `PDF_PATH` in `config.py`).

4. Run the pipeline.

   ```
   python main.py
   ```

The query is hardcoded in `main.py` for now. Retrieval, reranking, an API layer, and making the query configurable are planned next.

## Configuration

Adjust behaviour in `config.py`:

- `PDF_PATH` - source PDF file
- `CHUNK_SIZE` / `CHUNK_OVERLAP` - document chunking
- `EMBEDDING_MODEL` - SentenceTransformer model name
- `LLM_MODEL` - Groq model identifier