"""HTTP API that loads the index and embedding model once.

    uv run uvicorn rag.api:app
"""

from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from langchain_community.vectorstores import FAISS
from pydantic import BaseModel, Field

from rag.answer import answer, ollama_generate
from rag.index import INDEX_DIR, default_embeddings, load_index


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=4, ge=1, le=20)


class Reply(BaseModel):
    answer: str
    sources: list[str]


def load_default_store() -> FAISS:
    if not (INDEX_DIR / "index.faiss").exists():
        raise RuntimeError("no index found: run `python -m rag.index build <folder>` first")
    return load_index(INDEX_DIR, default_embeddings())


def create_app(
    load_store: Callable[[], FAISS] = load_default_store,
    generate: Callable[[str], str] = ollama_generate,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.store = load_store()
        yield

    app = FastAPI(title="RAG Knowledge Assistant", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    # A plain `def` so FastAPI runs the blocking model call in a worker thread.
    @app.post("/ask")
    def ask(body: Question) -> Reply:
        try:
            text, sources = answer(body.question, app.state.store, generate, k=body.k)
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        return Reply(answer=text, sources=sources)

    return app


app = create_app()
