import argparse
import uuid

from .config import settings
from .graph import ask
from .ingest import load_documents, split_documents
from .llm import get_embeddings
from .service import build_app
from .vectorstore import build_store


def main() -> None:
    p = argparse.ArgumentParser(prog="agentic-rag")
    sub = p.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest", help="Index documents into the vector store")
    ing.add_argument("--path", default="data/docs")
    chat = sub.add_parser("chat", help="Interactive chat with memory")
    chat.add_argument("--provider", default=None, help="openai | anthropic | gemini | azure")
    args = p.parse_args()

    if args.cmd == "ingest":
        chunks = split_documents(load_documents(args.path))
        build_store(chunks, get_embeddings())
        print(f"Indexed {len(chunks)} chunks into '{settings.vector_backend}'.")
    else:
        app, thread = build_app(args.provider), str(uuid.uuid4())
        print("Type 'exit' to quit.")
        while (q := input("\nYou: ").strip()).lower() not in {"exit", "quit"}:
            answer, sources = ask(app, q, thread)
            print(f"\nAssistant: {answer}\nSources: {', '.join(sources) or '-'}")


if __name__ == "__main__":
    main()
