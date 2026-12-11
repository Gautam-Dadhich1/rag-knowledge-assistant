# RAG Knowledge Assistant

Question answering over local documents, using only free and open-source tools.

**Stack:** Python, LangChain, FAISS, bge-small embeddings, Ollama (qwen2.5:3b), FastAPI

## Status
- [x] Load and chunk documents
- [x] Embed and index with FAISS
- [ ] Answer questions with a local LLM
- [ ] FastAPI service
- [ ] Evaluation: relevance and latency

## Use
    uv run python -m rag.index build <folder-of-txt-or-md>
    uv run python -m rag.index search "your question"

## Test
    uv run python -m unittest
