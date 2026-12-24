"""Experiment: which chunk size and relevance threshold work best?

Usage (from the project folder):
    python experiments/chunk_size_eval.py                 # uses sample_docs/ and the question files in experiments/
    python experiments/chunk_size_eval.py --docs my_notes/ --questions my_questions.json

For every chunk size we rebuild the index and ask each test question. A question is a "hit" if the
text of the top-1 (or top-3) retrieved chunks contains the expected phrase.
    hit@1 - the best chunk already contains the answer      hit@3 - it is somewhere in the top 3
The default questions are 30 direct ones (eval_questions.json) and 30 reworded ones that share few words with
the text (tuning_questions.json). Results depend on the embedder, which is printed at the top.

The second table is about the relevance gate (embedder.min_score): too high and real answers are refused before
the model sees them, too low and off-topic questions reach the model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunking import chunk_documents  # noqa: E402
from rag.embeddings import get_embedder  # noqa: E402
from rag.ingestion import SUPPORTED_TYPES, parse_file  # noqa: E402
from rag.vector_store import VectorStore  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def has_answer(hit, item: dict) -> bool:
    return any(e.lower() in hit.chunk.text.lower() for e in item["expect"])


def compare_sizes(docs, questions: list[dict], sizes: list[int], overlap_ratio: float, embedder) -> list[dict]:
    rows = []
    for size in sizes:
        chunks = chunk_documents(docs, size, int(size * overlap_ratio))
        store = VectorStore(embedder)
        store.build(chunks)
        hit1 = hit3 = 0
        for item in questions:
            hits = store.search(item["question"], k=3)
            found = [has_answer(h, item) for h in hits]
            hit1 += found[0]
            hit3 += any(found)
        rows.append({"size": size, "chunks": len(chunks), "avg_chars": sum(len(c.text) for c in chunks) // len(chunks),
                     "hit1": hit1 / len(questions), "hit3": hit3 / len(questions)})
    return rows


def compare_gates(docs, questions: list[dict], off_topic: list[str], gates: list[float], embedder) -> list[dict]:
    """With the app's defaults (800 characters, 150 overlap, top 4): what does each threshold let through?"""
    store = VectorStore(embedder)
    store.build(chunk_documents(docs))
    found = [(item, store.search(item["question"], k=4)) for item in questions]
    best = [store.search(q, k=1)[0].score for q in off_topic]
    return [{"gate": g, "in_prompt": sum(any(h.score >= g and has_answer(h, item) for h in hits) for item, hits in found) / len(found),
             "refused": sum(score < g for score in best) / len(best)} for g in gates]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=Path, default=ROOT / "sample_docs")
    ap.add_argument("--questions", type=Path, default=None, help="JSON list like experiments/eval_questions.json")
    ap.add_argument("--sizes", type=int, nargs="+", default=[200, 400, 800, 1200, 2000])
    ap.add_argument("--overlap", type=float, default=150 / 800, help="overlap as a fraction of chunk size")
    ap.add_argument("--embedder", default=None, help="auto | sentence-transformers | hashing")
    args = ap.parse_args()

    embedder = get_embedder(args.embedder)
    tuning = load(HERE / "tuning_questions.json")
    questions = load(args.questions) if args.questions else load(HERE / "eval_questions.json") + tuning["paraphrased"]
    docs = [parse_file(p.name, p.read_bytes()) for p in sorted(args.docs.iterdir()) if p.suffix.lower() in SUPPORTED_TYPES]
    print(f"Embedder: {embedder.name} | overlap: {args.overlap:.0%} | questions: {len(questions)}\n")
    print("| chunk size | chunks | avg chars | hit@1 | hit@3 |\n|---:|---:|---:|---:|---:|")
    for r in compare_sizes(docs, questions, args.sizes, args.overlap, embedder):
        print(f"| {r['size']} | {r['chunks']} | {r['avg_chars']} | {r['hit1']:.0%} | {r['hit3']:.0%} |")

    base = embedder.min_score
    print(f"\n| relevance threshold | answer reaches the model | off-topic refused ({len(tuning['off_topic'])} questions) |\n|---:|---:|---:|")
    for r in compare_gates(docs, questions, tuning["off_topic"], [round(base + d * base / 4, 3) for d in range(-2, 4)], embedder):
        print(f"| {r['gate']:.2f}{' (default)' if r['gate'] == base else ''} | {r['in_prompt']:.0%} | {r['refused']:.0%} |")
