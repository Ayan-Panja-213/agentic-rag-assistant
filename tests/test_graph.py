from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from agentic_rag.graph import FALLBACK_TEXT, ask, build_graph

DOCS = [
    Document(page_content="FAISS is a library for fast vector similarity search.",
             metadata={"source": "faiss.md"}),
    Document(page_content="LangGraph orchestrates multi-step agent workflows.",
             metadata={"source": "langgraph.md"}),
]


def _retriever():
    store = FAISS.from_documents(DOCS, DeterministicFakeEmbedding(size=64))
    return store.as_retriever(search_kwargs={"k": 2})


def test_happy_path_generates_answer():
    llm = FakeListChatModel(responses=["yes", "FAISS does similarity search. [faiss.md]"])
    app = build_graph(llm, _retriever())
    answer, sources = ask(app, "What is FAISS?")
    assert "similarity" in answer
    assert sources


def test_irrelevant_context_triggers_fallback_after_retries():
    llm = FakeListChatModel(responses=["no", "rewritten query"])
    app = build_graph(llm, _retriever(), max_retries=2)
    answer, _ = ask(app, "Who won the 1998 World Cup?")
    assert answer == FALLBACK_TEXT


def test_memory_persists_per_thread():
    llm = FakeListChatModel(responses=["yes", "answer one"])
    app = build_graph(llm, _retriever())
    cfg = {"configurable": {"thread_id": "t1"}}
    ask(app, "first question", "t1")
    ask(app, "second question", "t1")
    assert len(app.get_state(cfg).values["messages"]) == 4
    ask(app, "other thread", "t2")
    assert len(app.get_state({"configurable": {"thread_id": "t2"}}).values["messages"]) == 2
