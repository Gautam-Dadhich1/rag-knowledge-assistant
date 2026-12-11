import unittest

from fastapi.testclient import TestClient

from rag.api import create_app
from rag.chunker import Chunk
from rag.index import build_index
from tests.test_index import KeywordEmbeddings


def store():
    return build_index([Chunk("auto.md", 0, "the car starts")], KeywordEmbeddings())


class ApiTest(unittest.TestCase):
    def test_ask_returns_answer_and_sources(self):
        with TestClient(create_app(store, lambda prompt: "ok")) as client:
            response = client.post("/ask", json={"question": "car?"})
        self.assertEqual(response.json(), {"answer": "ok", "sources": ["auto.md"]})

    def test_empty_question_rejected(self):
        with TestClient(create_app(store, lambda prompt: "ok")) as client:
            self.assertEqual(client.post("/ask", json={"question": ""}).status_code, 422)

    def test_model_failure_gives_503(self):
        def down(prompt: str) -> str:
            raise RuntimeError("Ollama is down")

        with TestClient(create_app(store, down)) as client:
            self.assertEqual(client.post("/ask", json={"question": "car?"}).status_code, 503)


if __name__ == "__main__":
    unittest.main()
