"""Answer a question from the indexed documents with a local Ollama model.

    uv run python -m rag.answer "your question"
"""

import argparse
import json
import urllib.error
import urllib.request
from collections.abc import Callable

from langchain_community.vectorstores import FAISS

from rag.index import INDEX_DIR, default_embeddings, limit_faiss_threads, load_index

MODEL = "qwen2.5:3b"
OLLAMA_URL = "http://localhost:11434/api/generate"
PROMPT = """Use only the context to answer the question. Each passage starts with its file name in square brackets.
Answer in one or two sentences.
Only if no passage is about the question, reply exactly: I don't know.

Context:
{context}

Question: {question}
Answer:"""


def ollama_generate(prompt: str) -> str:
    body = json.dumps(
        {"model": MODEL, "prompt": prompt, "stream": False, "options": {"temperature": 0}}
    ).encode()
    request = urllib.request.Request(OLLAMA_URL, body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.load(response)["response"].strip()
    except urllib.error.URLError as error:
        raise RuntimeError(f"Ollama request failed ({error}). Is it running with {MODEL}?") from error


def answer(
    question: str, store: FAISS, generate: Callable[[str], str] = ollama_generate, k: int = 4
) -> tuple[str, list[str]]:
    """Return the model's answer and the sources it was shown."""
    limit_faiss_threads()  # OpenMP's setting is per thread, and the API uses worker threads
    docs = store.similarity_search(question, k=k)
    context = "\n\n".join(f"[{d.metadata['source']}]\n{d.page_content}" for d in docs)
    sources = list(dict.fromkeys(d.metadata["source"] for d in docs))
    return generate(PROMPT.format(context=context, question=question)), sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=4)
    args = parser.parse_args()
    text, sources = answer(args.question, load_index(INDEX_DIR, default_embeddings()), k=args.k)
    print(f"{text}\n\nRetrieved: {', '.join(sources)}")


if __name__ == "__main__":
    main()
