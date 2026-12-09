"""LangGraph workflow: retrieve -> grade -> (generate | rewrite -> retrieve | fallback).

Conversation memory is handled by a LangGraph checkpointer keyed on `thread_id`.
"""
from typing import Annotated, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

FALLBACK_TEXT = "I don't have enough information in the knowledge base to answer that."

GRADE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", ("You grade retrieval quality. Reply with only 'yes' if the context contains "
               "information useful for answering the question, otherwise reply 'no'.")),
    ("human", "Question: {question}\n\nContext:\n{context}"),
])

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", ("Rewrite the question as a better standalone search query. "
               "Return only the rewritten query.")),
    ("human", "{question}"),
])

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", ("Answer using ONLY the context below. Be concise and cite sources "
               "as [source].\n\nContext:\n{context}")),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])


class State(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    question: str
    query: str
    documents: list[Document]
    relevant: bool
    retries: int
    answer: str


def _text(msg) -> str:
    return msg.content if isinstance(msg.content, str) else str(msg.content)


def _format_docs(docs: list[Document]) -> str:
    return "\n\n".join(f"[{d.metadata.get('source', 'unknown')}] {d.page_content}" for d in docs)


def build_graph(llm, retriever, max_retries: int = 2, checkpointer=None):
    def start(state: State):
        q = state["question"]
        return {"messages": [HumanMessage(content=q)], "query": q,
                "retries": 0, "documents": [], "answer": ""}

    def retrieve(state: State):
        return {"documents": retriever.invoke(state["query"])}

    def grade(state: State):
        out = (GRADE_PROMPT | llm).invoke(
            {"question": state["question"], "context": _format_docs(state["documents"])}
        )
        return {"relevant": _text(out).strip().lower().startswith("yes")}

    def rewrite(state: State):
        out = (REWRITE_PROMPT | llm).invoke({"question": state["question"]})
        return {"query": _text(out).strip(), "retries": state["retries"] + 1}

    def generate(state: State):
        history = state["messages"][:-1][-6:]
        out = (ANSWER_PROMPT | llm).invoke({
            "context": _format_docs(state["documents"]),
            "history": history,
            "question": state["question"],
        })
        text = _text(out)
        return {"answer": text, "messages": [AIMessage(content=text)]}

    def fallback(state: State):
        return {"answer": FALLBACK_TEXT, "messages": [AIMessage(content=FALLBACK_TEXT)]}

    def route(state: State) -> str:
        if state["relevant"]:
            return "generate"
        return "rewrite" if state["retries"] < max_retries else "fallback"

    g = StateGraph(State)
    for name, fn in [("start", start), ("retrieve", retrieve), ("grade", grade),
                     ("rewrite", rewrite), ("generate", generate), ("fallback", fallback)]:
        g.add_node(name, fn)
    g.add_edge(START, "start")
    g.add_edge("start", "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", route, ["generate", "rewrite", "fallback"])
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", END)
    g.add_edge("fallback", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())


def ask(app, question: str, thread_id: str = "default") -> tuple[str, list[str]]:
    """Run one turn. Returns (answer, sorted unique source names)."""
    result = app.invoke({"question": question},
                        config={"configurable": {"thread_id": thread_id}})
    sources = sorted({d.metadata.get("source", "unknown") for d in result.get("documents", [])})
    return result["answer"], sources
