# RAG Knowledge Assistant

Question answering over local documents, using only free and open-source tools.

**Stack:** Python, LangChain, FAISS, bge-small embeddings, Ollama (qwen2.5:3b), FastAPI

## Status
- [x] Load and chunk documents
- [x] Embed and index with FAISS
- [x] Answer questions with a local LLM
- [x] FastAPI service
- [ ] Evaluation: relevance and latency

## Use
    uv run python -m rag.index build <folder-of-txt-or-md>
    uv run python -m rag.index search "your question"
    uv run python -m rag.answer "your question"   # needs: ollama pull qwen2.5:3b

## API
    uv run uvicorn rag.api:app
    curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{"question": "your question"}'

## Test
    uv run python -m unittest
