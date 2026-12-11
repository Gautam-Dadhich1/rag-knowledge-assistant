import tempfile
import unittest
from pathlib import Path

from rag.chunker import load_chunks, split_text


class ChunkerTest(unittest.TestCase):
    def test_chunks_respect_size_and_keep_all_words(self):
        words = [f"w{i}" for i in range(500)]
        pieces = split_text(" ".join(words), size=100, overlap=20)
        self.assertTrue(all(len(p) <= 100 for p in pieces))
        self.assertTrue(set(words) <= set(" ".join(pieces).split()))

    def test_text_without_spaces_still_terminates(self):
        self.assertEqual(len(split_text("a" * 250, size=100, overlap=10)), 3)

    def test_invalid_overlap_rejected(self):
        with self.assertRaises(ValueError):
            split_text("abc", size=10, overlap=10)

    def test_loads_only_supported_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.md").write_text("hello world")
            Path(tmp, "b.bin").write_text("skip")
            self.assertEqual([c.source for c in load_chunks(Path(tmp))], ["a.md"])


if __name__ == "__main__":
    unittest.main()
