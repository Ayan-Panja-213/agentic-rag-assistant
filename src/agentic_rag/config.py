import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "openai")
    llm_model: str = os.getenv("LLM_MODEL", "")
    embeddings_provider: str = os.getenv("EMBEDDINGS_PROVIDER", "openai")
    vector_backend: str = os.getenv("VECTOR_BACKEND", "faiss")
    index_dir: str = os.getenv("INDEX_DIR", ".index")
    pinecone_index: str = os.getenv("PINECONE_INDEX", "agentic-rag")
    top_k: int = int(os.getenv("TOP_K", "4"))
    max_retries: int = int(os.getenv("MAX_RETRIES", "2"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))


settings = Settings()
