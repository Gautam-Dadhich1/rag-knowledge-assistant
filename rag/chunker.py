"""Load text documents and split them into overlapping chunks."""

from dataclasses import dataclass
from pathlib import Path

SUFFIXES = {".txt", ".md"}


@dataclass(frozen=True)
class Chunk:
    source: str
    index: int
    text: str


def split_text(text: str, size: int = 800, overlap: int = 100) -> list[str]:
    """Split text into chunks of at most `size` characters, breaking on spaces."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    text = text.strip()
    pieces = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + overlap + 1, end)
            if space != -1:
                end = space
        pieces.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
    return pieces


def load_chunks(folder: Path, size: int = 800, overlap: int = 100) -> list[Chunk]:
    """Chunk every supported file under `folder`."""
    chunks = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="ignore")
            name = path.relative_to(folder).as_posix()
            chunks += [Chunk(name, i, t) for i, t in enumerate(split_text(text, size, overlap))]
    return chunks
