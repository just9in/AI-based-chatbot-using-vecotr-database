# Appshala Local RAG Chatbot Architecture

## Objective
Build a fully local Retrieval-Augmented Generation (RAG) backend for the Appshala education platform. The system will answer user questions based on a provided FAQ dataset, running entirely locally without any external API dependencies.

## Technology Stack
The chosen stack emphasizes privacy, zero recurring costs, and offline capability:
- **Language**: Python 3
- **API Framework**: FastAPI
- **Embedding Model**: Local via `sentence-transformers` (e.g., `all-MiniLM-L6-v2`)
- **Vector Database**: FAISS (Facebook AI Similarity Search)
- **LLM**: Local LLM via Ollama (e.g., `llama3` or `mistral`)
- **Data Source**: Local JSON file (`data.json`)

## Architecture Breakdown

### 1. Knowledge Layer
- **Source**: `data.json` containing FAQs, app workflows, and technical troubleshooting for Appshala.
- **Schema Example**:
  ```json
  {
      "id": "faq_001_v1",
      "text": "Appshala is a learning platform made for Anganwadi centres...",
      "metadata": {
          "question": "What is Appshala?",
          "category": "general",
          "tags": ["appshala", "overview"],
          "priority": 1
      }
  }
  ```

### 2. Retrieval Layer (Ingestion & Search)
- **Ingestion Script**: A Python script to load `data.json`, extract the `"text"` and `"metadata.question"` fields, generate embeddings using the local sentence transformer, and store them in a FAISS index. Metadata should be mapped to the FAISS IDs for retrieval.
- **Semantic Search**: When a user queries the system, embed the query using the same local model, search the FAISS index for the top-k most similar chunks, and retrieve the corresponding text and metadata.

### 3. LLM Layer (Generation)
- **Inference Engine**: Ollama running a lightweight model locally.
- **Prompting**: A strict system prompt must be defined to ensure the LLM *only* uses the retrieved context to answer the question, formatting the response appropriately for the Appshala context (Sevikas/Anganwadi teachers).
- **Integration**: The Python backend will communicate with the local Ollama API (`http://localhost:11434/api/generate` or via the `ollama` python package).

### 4. Application Layer (API)
- **Framework**: FastAPI.
- **Endpoints**:
  - `POST /chat`: Receives a user query, performs retrieval, passes context to the LLM, and returns the generated answer along with source citations (metadata).
  - `POST /ingest` (Optional): Triggers a rebuild of the FAISS index from the latest `data.json`.
- **CORS**: Configured to allow requests from the React Native application.

## Implementation Steps for the AI Developer

1.  **Setup & Dependencies**: Define a `requirements.txt` containing `fastapi`, `uvicorn`, `sentence-transformers`, `faiss-cpu`, `requests` (or `ollama` client).
2.  **Data Ingestion (`ingest.py` or similar module)**:
    - Load `data.json`.
    - Concatenate `metadata.question` and `text` for richer embeddings, or embed just `text`.
    - Initialize `sentence-transformers`.
    - Build the FAISS index (`IndexFlatL2` or similar) and save it to disk (`faiss_index.bin`).
    - Save the mapping of FAISS indices to the original document data (e.g., in a pickle or JSON file).
3.  **Retrieval Engine (`retriever.py`)**:
    - Load the FAISS index and the document mapping.
    - Implement a `search(query, top_k=3)` function.
4.  **LLM Integration (`llm.py`)**:
    - Implement a function to call the local Ollama instance.
    - Define the RAG prompt template.
5.  **API server (`main.py`)**:
    - Set up the FastAPI app.
    - Implement the `/chat` endpoint combining retrieval and LLM generation.
6.  **Instructions for the User**: Provide clear instructions on how to install Ollama, pull a model (e.g., `ollama pull llama3`), run the ingestion script, and start the FastAPI server.
