import unittest

from rag.chunker import Chunk
from rag.evaluate import evaluate, first_hit_rank
from rag.index import build_index
from tests.test_index import KeywordEmbeddings


class EvaluateTest(unittest.TestCase):
    def test_first_hit_rank(self):
        self.assertEqual(first_hit_rank(["a", "b"], ["b"]), 2)
        self.assertIsNone(first_hit_rank(["a"], ["z"]))

    def test_summary_metrics(self):
        chunks = [Chunk("pets.md", 0, "the cat sleeps"), Chunk("auto.md", 0, "the car starts")]
        store = build_index(chunks, KeywordEmbeddings())
        cases = [{"question": "car?", "sources": ["auto.md"], "keywords": ["Engine"]}]
        summary = evaluate(cases, store, lambda prompt: "the engine", k=1)["summary"]
        self.assertEqual((summary["hit_at_1"], summary["mrr"]), (1.0, 1.0))
        self.assertEqual(summary["keyword_correct"], 1.0)


if __name__ == "__main__":
    unittest.main()
