from .config import settings
from .graph import build_graph
from .llm import get_embeddings, get_llm
from .vectorstore import load_store


def build_app(provider: str | None = None):
    store = load_store(get_embeddings())
    retriever = store.as_retriever(search_kwargs={"k": settings.top_k})
    return build_graph(get_llm(provider), retriever, max_retries=settings.max_retries)
