# RAG Knowledge Assistant

Question answering over local documents, using only free and open-source tools.

**Stack:** Python, LangChain, FAISS, bge-small embeddings, Ollama (qwen2.5:3b), FastAPI

## Status
- [x] Load and chunk documents
- [x] Embed and index with FAISS
- [x] Answer questions with a local LLM
- [x] FastAPI service
- [x] Evaluation: retrieval, answers and latency

## Use
    uv run python -m rag.index build <folder-of-txt-or-md>
    uv run python -m rag.index search "your question"
    uv run python -m rag.answer "your question"   # needs: ollama pull qwen2.5:3b

## API
    uv run uvicorn rag.api:app
    curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{"question": "your question"}'

## Evaluation
Corpus: the `library`, `tutorial` and `reference` folders of the [Python 3.15 text docs](https://docs.python.org/3/download.html)
(11,055 chunks). 30 hand-written questions, measured on an 8 GB M1 MacBook Air.

| Metric | Result |
|---|---|
| Right file ranked first | 80% |
| Right file in top 4 | 97% |
| Mean reciprocal rank | 0.87 |
| Answer contains the expected keyword | 77% |
| Median answer time (one at a time) | about 8-10 s |

The keyword check is a rough proxy for answer correctness, and timings vary with free memory.

    uv run python -m rag.index build <folder-with-library-tutorial-reference>
    uv run python -m rag.evaluate eval/questions.jsonl

## Test
    uv run python -m unittest
