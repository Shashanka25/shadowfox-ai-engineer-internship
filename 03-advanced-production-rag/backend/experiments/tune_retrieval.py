"""Tune the retrieval settings with evidence instead of guesses.

Usage (from backend/):   python experiments/tune_retrieval.py                # semantic embedder (what the app uses)
                         python experiments/tune_retrieval.py --embedder hashing

Runs the real ingestion, embedding, reranking and relevance-gate code over the two sample documents for every
combination of CHUNK_SIZE, DENSE_WEIGHT and MIN_RELEVANCE, and measures three things:

    answer first  - the top-ranked chunk contains the answer
    in prompt     - a chunk with the answer passes the relevance gate and is among the TOP_K sent to the model
    refused       - off-topic questions stopped by the gate, so the model is never called

The best setting is picked on one half of the questions and then checked on the other half, which played no part
in the choice. The corpus is small (two short documents), so trust broad trends, not single percentage points.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from app.config import Settings  # noqa: E402
from app.ingestion.pipeline import ingest  # noqa: E402
from app.retrieval.embeddings import build_embedder  # noqa: E402
from app.retrieval.rerank import ScoredChunk, hybrid_rerank  # noqa: E402

TOP_K = 5                                   # QueryRequest.top_k default
SIZES = [400, 600, 800, 900, 1200]
WEIGHTS = [0.4, 0.6, 0.8, 1.0]
GATES = {"st": [0.10, 0.15, 0.20, 0.25, 0.30], "hashing": [0.04, 0.06, 0.08, 0.10, 0.12]}
PREVIOUS = {"st": (900, 0.6, 0.25), "hashing": (900, 0.6, 0.08)}       # the untuned defaults


def outcomes(size: int, weight: float, gates: list[float], embedder, docs, questions, off_topic, vectors) -> dict:
    """{gate: (answer_first[], in_prompt[], refused[])} with one True/False per question."""
    chunks = [c for name, data in docs for c in ingest(name, data, size, min(150, size // 4), 10**8).chunks]
    matrix = embedder.embed_documents([c.embed_text for c in chunks])

    def ranked(question: str) -> list[ScoredChunk]:
        dense = matrix @ vectors[question]
        return hybrid_rerank(question, [ScoredChunk(c, float(s)) for c, s in zip(chunks, dense)], weight)

    out = {gate: ([], [], []) for gate in gates}
    for item in questions:
        hits = [(sc.dense, any(e.lower() in sc.chunk.text.lower() for e in item["expect"])) for sc in ranked(item["question"])]
        for gate, (first, in_prompt, _) in out.items():
            first.append(hits[0][1])
            in_prompt.append(any(has for _, has in [h for h in hits if h[0] >= gate][:TOP_K]))
    for question in off_topic:
        best = max(sc.dense for sc in ranked(question))
        for gate, (_, _, refused) in out.items():
            refused.append(best < gate)
    return out


def rates(result, half: int | None) -> tuple[float, float, float]:
    pick = slice(None) if half is None else slice(half, None, 2)         # 0 = tuning half, 1 = check half
    return tuple(float(np.mean(values[pick])) for values in result)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", choices=["sentence-transformers", "hashing"], default="sentence-transformers")
    args = ap.parse_args()

    embedder = build_embedder(Settings(embedding_backend=args.embedder, _env_file=None))
    kind = embedder.id.split(":")[0]
    data = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))
    questions, off_topic = data["direct"] + data["paraphrased"], data["off_topic"]
    docs = [(p.name, p.read_bytes()) for p in sorted((BACKEND / "tests" / "data").iterdir()) if p.suffix in (".pdf", ".txt")]
    texts = [q["question"] for q in questions] + off_topic
    vectors = dict(zip(texts, embedder.embed_documents(texts)))

    results = {}
    for size, weight in product(SIZES, WEIGHTS):
        for gate, r in outcomes(size, weight, GATES[kind], embedder, docs, questions, off_topic, vectors).items():
            results[size, weight, gate] = r

    print(f"{embedder.id}: {len(questions)} answerable + {len(off_topic)} off-topic questions, {len(results)} settings\n")
    print("| chunk size | dense weight | gate | answer first | in prompt | refused | mean (tuning half) |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    order = sorted(results, key=lambda k: -np.mean(rates(results[k], 0)))
    for key in order[:10]:
        a, p, r = rates(results[key], 0)
        print(f"| {key[0]} | {key[1]} | {key[2]:.2f} | {a:.0%} | {p:.0%} | {r:.0%} | {np.mean((a, p, r)):.1%} |")

    app = Settings(_env_file=None)
    current = (app.chunk_size, app.dense_weight, app.min_relevance or embedder.min_relevance)
    print("\n| setting (chunk size, dense weight, gate) | questions | answer first | in prompt | refused |\n|---|---|---:|---:|---:|")
    for label, key in {"untuned": PREVIOUS[kind], "app default": current, "best on tuning half": order[0]}.items():
        for name, half in (("tuning half", 0), ("check half", 1), ("all", None)):
            if key in results:
                print(f"| {label} {key} | {name} | " + " | ".join(f"{v:.0%}" for v in rates(results[key], half)) + " |")

    print("\nEffect of one setting at a time (mean of the three rates over all questions, averaged over the other settings):")
    for i, name in enumerate(("chunk size", "dense weight", "gate")):
        values = sorted({k[i] for k in results})
        print(f"  {name:12s} " + "  ".join(
            f"{v}: {np.mean([np.mean(rates(r, None)) for k, r in results.items() if k[i] == v]):.1%}" for v in values))


if __name__ == "__main__":
    main()
