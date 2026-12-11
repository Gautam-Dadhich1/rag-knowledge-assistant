"""Embed document chunks into a FAISS index and search it.

    uv run python -m rag.index build <folder>
    uv run python -m rag.index search "your question"
"""

import argparse
import sys
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.embeddings import Embeddings

from rag.chunker import Chunk, load_chunks

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PROMPT = "Represent this sentence for searching relevant passages: "
INDEX_DIR = Path("data/index")


def default_embeddings() -> Embeddings:
    # Imported here so tests do not need to load PyTorch.
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=MODEL,
        encode_kwargs={"normalize_embeddings": True},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": QUERY_PROMPT},
    )


def limit_faiss_threads() -> None:
    """Avoid a macOS crash when PyTorch and FAISS (each with its own OpenMP) are both loaded.

    FAISS must be imported after the embedding model and kept single-threaded.
    """
    if "torch" in sys.modules:
        import faiss

        faiss.omp_set_num_threads(1)


def build_index(chunks: list[Chunk], embeddings: Embeddings) -> FAISS:
    if not chunks:
        raise ValueError("no .txt or .md content to index")
    store = FAISS.from_texts(
        [c.text for c in chunks],
        embeddings,
        metadatas=[{"source": c.source, "chunk": c.index} for c in chunks],
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )
    limit_faiss_threads()
    return store


def load_index(path: Path, embeddings: Embeddings) -> FAISS:
    # The docstore is a pickle: only load indexes this project built itself.
    store = FAISS.load_local(
        str(path),
        embeddings,
        allow_dangerous_deserialization=True,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )
    limit_faiss_threads()
    return store


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build").add_argument("folder", type=Path)
    search = commands.add_parser("search")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=4)
    args = parser.parse_args()

    if args.command == "build":
        chunks = load_chunks(args.folder)
        build_index(chunks, default_embeddings()).save_local(str(INDEX_DIR))
        print(f"Indexed {len(chunks)} chunks into {INDEX_DIR}")
    else:
        store = load_index(INDEX_DIR, default_embeddings())
        for doc, score in store.similarity_search_with_score(args.query, k=args.k):
            print(f"{score:.3f}  {doc.metadata['source']}#{doc.metadata['chunk']}")
            print(f"       {doc.page_content[:200]!r}")


if __name__ == "__main__":
    main()
