from __future__ import annotations

import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data.json"
ARTIFACT_DIR = BASE_DIR / "artifacts"
INDEX_PATH = ARTIFACT_DIR / "faiss_index.bin"
DOCUMENTS_PATH = ARTIFACT_DIR / "documents.json"
CONFIG_PATH = ARTIFACT_DIR / "index_config.json"

EMBEDDING_MODEL = os.getenv("APPSHALA_EMBED_MODEL", "all-MiniLM-L6-v2")
OLLAMA_MODEL = os.getenv("APPSHALA_OLLAMA_MODEL", "llama3:latest")
OLLAMA_URL = os.getenv("APPSHALA_OLLAMA_URL", "https://ollama.ubuntudevt65535.dpdns.org/api/generate")
TOP_K_DEFAULT = int(os.getenv("APPSHALA_TOP_K_DEFAULT", "3"))
