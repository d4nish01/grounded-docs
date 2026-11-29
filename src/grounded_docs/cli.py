"""Command line interface: ingest, ask, list, serve."""
from __future__ import annotations

import argparse
import sys

from .answer import answer_extractive, answer_llm, sources_block, validate_citations
from .chunking import chunk_text
from .embeddings import TfidfEmbedder
from .ingest import iter_documents
from .retrieve import retrieve
from .store import DocumentStore


def _rebuild_index(store: DocumentStore) -> TfidfEmbedder:
    emb = TfidfEmbedder()
    chunks = store.all_chunks()
    if not chunks:
        return emb
    emb.fit(c.text for c in chunks)
    # re-embed and persist so vectors stay consistent with the vocabulary
    for c in chunks:
        vec = emb.embed(c.text)
        store.conn.execute("UPDATE chunks SET vector = ? WHERE id = ?",
                           (__import__("json").dumps(vec), c.chunk_id))
    store.conn.commit()
    return emb


def cmd_ingest(args: argparse.Namespace) -> int:
    store = DocumentStore(args.db)
    docs = iter_documents(args.path)
    if not docs:
        print(f"no supported documents found at {args.path}", file=sys.stderr)
        return 1
    for source, title, text in docs:
        chunks = chunk_text(text, max_words=args.max_words, overlap_words=args.overlap)
        # vectors are (re)built for the whole corpus after ingest
        store.add_document(source, title, [(c.index, c.text, []) for c in chunks])
        print(f"ingested {title}: {len(chunks)} chunks")
    _rebuild_index(store)
    store.close()
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    store = DocumentStore(args.db)
    emb = _rebuild_index(store)
    hits = retrieve(args.question, store, emb, k=args.k)
    if args.mode == "llm":
        answer = answer_llm(args.question, hits, model=args.model)
    else:
        answer = answer_extractive(args.question, hits)
    problems = validate_citations(answer, len(hits))
    print(answer)
    print("\n--- Sources ---")
    for s in sources_block(hits):
        print(f"[{s['n']}] {s['title']} (chunk {s['chunk_index']}, score {s['score']})  {s['source']}")
    for p in problems:
        print(f"warning: {p}", file=sys.stderr)
    store.close()
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    store = DocumentStore(args.db)
    for d in store.list_documents():
        print(f"{d['id']:>4}  {d['title']:<40} {d['chunks']:>4} chunks  {d['source']}")
    store.close()
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print("serve needs fastapi + uvicorn: pip install fastapi 'uvicorn[standard]'", file=sys.stderr)
        return 1
    from .api import create_app

    uvicorn.run(create_app(db_path=args.db), host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gdocs", description=__doc__)
    parser.add_argument("--db", default="grounded_docs.db", help="SQLite database path")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="ingest a file or directory")
    p.add_argument("path")
    p.add_argument("--max-words", type=int, default=220)
    p.add_argument("--overlap", type=int, default=40)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="ask a question over ingested documents")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--mode", choices=["extractive", "llm"], default="extractive")
    p.add_argument("--model", default="gpt-4o-mini")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("list", help="list ingested documents")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("serve", help="run the HTTP API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
