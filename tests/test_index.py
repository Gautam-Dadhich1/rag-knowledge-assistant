import tempfile
import unittest
from pathlib import Path

from langchain_core.embeddings import Embeddings

from rag.chunker import Chunk
from rag.index import build_index, load_index


class KeywordEmbeddings(Embeddings):
    """Tiny deterministic stand-in so tests need no model download."""

    def embed_query(self, text: str) -> list[float]:
        return [float("cat" in text), float("car" in text)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]


class IndexTest(unittest.TestCase):
    def test_saved_index_returns_matching_chunk(self):
        chunks = [Chunk("pets.md", 0, "the cat sleeps"), Chunk("auto.md", 0, "the car starts")]
        embeddings = KeywordEmbeddings()
        with tempfile.TemporaryDirectory() as tmp:
            build_index(chunks, embeddings).save_local(tmp)
            hit = load_index(Path(tmp), embeddings).similarity_search("a car", k=1)[0]
        self.assertEqual(hit.metadata["source"], "auto.md")

    def test_empty_input_rejected(self):
        with self.assertRaises(ValueError):
            build_index([], KeywordEmbeddings())


if __name__ == "__main__":
    unittest.main()
