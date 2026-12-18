# Interview Coding Assistant

An AI-powered interview prep assistant built on a RAG pipeline.

## Features
- Sign up / log in (JWT authentication, hashed passwords)
- Answers grounded in a vector knowledge base, with source citations
- Semantic search (Gemini embeddings + Qdrant) with metadata filtering
- Cohere reranking of retrieved results
- Per-user chat history stored in PostgreSQL

## Tech stack
FastAPI, PostgreSQL (SQLModel), Qdrant, Gemini API, Cohere Rerank, React (Vite)

## Run locally
1. Create and activate a venv: `python -m venv venv`
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and fill in your keys
4. `python ingest.py` (one-time: loads the knowledge base into Qdrant)
5. `fastapi dev main.py`

The frontend is in the interview-assistant-frontend repo.