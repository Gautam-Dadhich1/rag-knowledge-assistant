"""Measure retrieval accuracy, answer correctness and latency.

    uv run python -m rag.evaluate eval/questions.jsonl

An answer counts as correct when it contains one of the expected keywords.
That is a rough proxy, not a judgement of answer quality.
"""

import argparse
import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path

from langchain_community.vectorstores import FAISS

from rag.answer import answer, ollama_generate
from rag.index import INDEX_DIR, default_embeddings, load_index


def first_hit_rank(retrieved: list[str], expected: list[str]) -> int | None:
    return next((rank for rank, s in enumerate(retrieved, 1) if s in expected), None)


def evaluate(
    cases: list[dict], store: FAISS, generate: Callable[[str], str] | None, k: int = 4
) -> dict:
    ranks, search_times, correct, answer_times, rows = [], [], [], [], []
    for case in cases:
        start = time.perf_counter()
        docs = store.similarity_search(case["question"], k=k)
        search_times.append(time.perf_counter() - start)
        ranks.append(first_hit_rank([d.metadata["source"] for d in docs], case["sources"]))
        row = {"question": case["question"], "rank": ranks[-1]}
        if generate:
            start = time.perf_counter()
            text, _ = answer(case["question"], store, generate, k=k)
            answer_times.append(time.perf_counter() - start)
            correct.append(any(word.lower() in text.lower() for word in case["keywords"]))
            row |= {"correct": correct[-1], "answer": text}
        rows.append(row)

    n = len(cases)
    summary = {
        "questions": n,
        "k": k,
        "hit_at_1": sum(r == 1 for r in ranks) / n,
        f"hit_at_{k}": sum(r is not None for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
        "median_search_ms": 1000 * statistics.median(search_times),
    }
    if generate:
        summary["keyword_correct"] = sum(correct) / n
        summary["median_answer_s"] = statistics.median(answer_times)
    return {"summary": summary, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", type=Path)
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("eval/results.json"))
    args = parser.parse_args()

    cases = [json.loads(line) for line in args.questions.read_text().splitlines() if line]
    store = load_index(INDEX_DIR, default_embeddings())
    report = evaluate(cases, store, None if args.retrieval_only else ollama_generate, args.k)
    report["summary"]["chunks"] = store.index.ntotal
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
