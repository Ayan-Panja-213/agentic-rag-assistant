"""FastAPI wrapper for demoing the agent to customers: uvicorn agentic_rag.api:api"""
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel

from .graph import ask
from .service import build_app

api = FastAPI(title="Agentic RAG Assistant")


class AskRequest(BaseModel):
    question: str
    thread_id: str = "default"


@lru_cache(maxsize=1)
def _app():
    return build_app()


@api.get("/health")
def health():
    return {"status": "ok"}


@api.post("/ask")
def ask_endpoint(req: AskRequest):
    answer, sources = ask(_app(), req.question, req.thread_id)
    return {"answer": answer, "sources": sources, "thread_id": req.thread_id}
