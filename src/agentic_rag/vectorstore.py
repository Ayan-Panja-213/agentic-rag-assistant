"""Vector store backends: FAISS (local) and Pinecone (managed)."""
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from .config import settings


def build_store(docs: list[Document], embeddings: Embeddings,
                backend: str | None = None) -> VectorStore:
    backend = (backend or settings.vector_backend).lower()
    if backend == "faiss":
        from langchain_community.vectorstores import FAISS
        store = FAISS.from_documents(docs, embeddings)
        Path(settings.index_dir).mkdir(parents=True, exist_ok=True)
        store.save_local(settings.index_dir)
        return store
    if backend == "pinecone":
        from langchain_pinecone import PineconeVectorStore
        return PineconeVectorStore.from_documents(
            docs, embeddings, index_name=settings.pinecone_index
        )
    raise ValueError(f"Unsupported vector backend: {backend}")


def load_store(embeddings: Embeddings, backend: str | None = None) -> VectorStore:
    backend = (backend or settings.vector_backend).lower()
    if backend == "faiss":
        from langchain_community.vectorstores import FAISS
        return FAISS.load_local(
            settings.index_dir, embeddings, allow_dangerous_deserialization=True
        )
    if backend == "pinecone":
        from langchain_pinecone import PineconeVectorStore
        return PineconeVectorStore(index_name=settings.pinecone_index, embedding=embeddings)
    raise ValueError(f"Unsupported vector backend: {backend}")
