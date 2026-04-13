# RAG Chatbot

A local RAG (Retrieval-Augmented Generation) chatbot built with Streamlit. Upload PDF or HTML files and ask questions about their content.

## Features

- Upload PDF and HTML documents as knowledge sources
- Fast similarity search using sentence-transformers and FAISS
- Streaming chat interface with source citations
- Supports two LLM backends — switch in the sidebar without code changes:
  - **Ollama** (fully local, no API key needed)
  - **Anthropic Claude** (API-based, requires key)

## Prerequisites

- [uv](https://docs.astral.sh/uv/getting-started/installation/) for dependency management
- [Ollama](https://ollama.com) (if using local inference)

## Quickstart

```bash
# Install dependencies
uv sync

# Pull a local model (if using Ollama)
ollama pull mistral

# Run the app
uv run streamlit run app.py
```

The app opens at `http://localhost:8501`. Upload a file in the sidebar and start asking questions.

## Switching LLM providers

Use the **LLM Provider** dropdown in the sidebar:

- **ollama** — runs against a local Ollama instance. Set the model name to any model you've pulled (e.g. `mistral`, `llama3`, `phi3`).
- **anthropic** — uses the Claude API. Paste your API key in the sidebar field.

## Project structure

```
app.py              # Streamlit UI and chat logic
document_parser.py  # PDF and HTML text extraction + chunking
vector_store.py     # Embedding and FAISS vector search
llm_provider.py     # LLM abstraction (Ollama / Anthropic)
pyproject.toml      # Project config and dependencies
```
