# Appshala Local RAG Backend

This project provides a fully local FAQ assistant for Appshala. It uses:

- `sentence-transformers` for embeddings
- FAISS for vector search
- FastAPI for the HTTP API
- A local or remote Ollama-compatible LLM endpoint for answer generation

## What It Does

The backend answers questions by:

1. Loading FAQ data from [appshala/data.json](appshala/data.json)
2. Building a FAISS index from the FAQ text
3. Retrieving the most relevant matches for a user query
4. Sending the retrieved context to the LLM endpoint
5. Returning the answer along with source citations

## Project Layout

- [appshala/main.py](appshala/main.py) - FastAPI app with `/chat` and `/ingest`
- [appshala/ingest.py](appshala/ingest.py) - Builds the FAISS index from `data.json`
- [appshala/retriever.py](appshala/retriever.py) - Loads the index and searches it
- [appshala/llm.py](appshala/llm.py) - Calls the Ollama-style LLM endpoint
- [test_chat.py](test_chat.py) - Interactive terminal client for testing

## Install

```powershell
cd C:\Users\taran\Desktop\edgeAI\Data
python -m pip install -r appshala\requirements.txt
```

## Build the Index

Run this whenever [appshala/data.json](appshala/data.json) changes:

```powershell
python -m appshala.ingest
```

This generates the FAISS index and document mapping under `appshala/artifacts/`.

## Run the API

```powershell
python -m uvicorn appshala.main:app --host 127.0.0.1 --port 8000
```

## Test It

Interactive terminal test:

```powershell
python test_chat.py
```

You can type a question and receive an answer immediately. The script also shows the top retrieved source documents.

## Rebuilding After Data Changes

If you update [appshala/data.json](appshala/data.json), rerun:

```powershell
python -m appshala.ingest
```

If the API is already running, you can also rebuild through the endpoint:

```powershell
curl -X POST http://127.0.0.1:8000/ingest
```

## Configuration

You can override these environment variables:

- `APPSHALA_EMBED_MODEL` - embedding model name
- `APPSHALA_OLLAMA_MODEL` - LLM model name
- `APPSHALA_OLLAMA_URL` - LLM endpoint URL
- `APPSHALA_TOP_K_DEFAULT` - default number of retrieved results

## Notes

- The generated FAISS files are not meant to be committed.
- User questions are not automatically saved into the knowledge base.
- Add approved new Q&A entries directly to [appshala/data.json](appshala/data.json), then rebuild the index.
