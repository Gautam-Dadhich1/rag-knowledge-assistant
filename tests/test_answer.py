import unittest

from rag.answer import answer
from rag.chunker import Chunk
from rag.index import build_index
from tests.test_index import KeywordEmbeddings


class AnswerTest(unittest.TestCase):
    def test_prompt_contains_retrieved_text_and_question(self):
        chunks = [Chunk("pets.md", 0, "the cat sleeps"), Chunk("auto.md", 0, "the car starts")]
        store = build_index(chunks, KeywordEmbeddings())
        prompts = []

        def fake_generate(prompt: str) -> str:
            prompts.append(prompt)
            return "ok"

        text, sources = answer("does the car start?", store, fake_generate, k=1)
        self.assertEqual((text, sources), ("ok", ["auto.md"]))
        self.assertIn("[auto.md]\nthe car starts", prompts[0])
        self.assertIn("does the car start?", prompts[0])
        self.assertNotIn("the cat sleeps", prompts[0])


if __name__ == "__main__":
    unittest.main()
