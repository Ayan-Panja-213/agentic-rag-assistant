# Agentic RAG Assistant

[![CI](https://github.com/<Ayan-Panja-213>/agentic-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-username>/agentic-rag-assistant/actions)

A production-style **agentic Retrieval-Augmented Generation** assistant. Instead of a single
retrieve-and-answer pass, a **LangGraph** workflow grades its own retrieval, rewrites the query
when results are weak, and falls back gracefully instead of hallucinating.

```
START -> retrieve -> grade --relevant--> generate -> END
                       |
                       +--not relevant--> rewrite -> retrieve (up to MAX_RETRIES)
                       +--retries exhausted--> fallback -> END
```

## Features
- **Agentic workflow** with LangChain + LangGraph (self-correcting retrieval loop)
- **Conversation memory** per `thread_id` via LangGraph checkpointer
- **Vector stores:** FAISS (local) and Pinecone (managed), switched by one env var
- **Multi-LLM:** OpenAI, Anthropic, Google Gemini, Azure OpenAI behind a single factory
- **Observability:** LangSmith tracing (set `LANGSMITH_TRACING=true`)
- **DevOps:** GitHub Actions CI (ruff + pytest + Docker build), Dockerfile, `.env`-based config
- **Tested offline:** fake LLM/embeddings so tests run in CI with no API keys
- **Customer demo ready:** FastAPI endpoint (`/ask`) and interactive CLI

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # add your API keys
export PYTHONPATH=src

python -m agentic_rag.cli ingest --path data/docs
python -m agentic_rag.cli chat --provider anthropic     # or openai | gemini | azure

uvicorn agentic_rag.api:api --reload                    # REST demo
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
     -d '{"question": "What is Azure OpenAI?", "thread_id": "demo"}'
```

## Tests
```bash
pytest -q
```

## Project layout
```
src/agentic_rag/
  graph.py        LangGraph workflow + memory
  llm.py          LLM / embeddings factory (OpenAI, Anthropic, Gemini, Azure)
  vectorstore.py  FAISS and Pinecone backends
  ingest.py       loading and chunking
  api.py, cli.py  FastAPI and CLI entry points
tests/            offline unit tests
.github/workflows CI pipeline
```

## Extending
Add Weaviate by adding a branch in `vectorstore.py`; add tools (SQL, web) as extra LangGraph nodes.
