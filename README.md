# RAG Chatbot

Internal team tool for querying technical documentation using Retrieval-Augmented Generation (RAG) with Claude.

## Features

- Chat interface with streaming responses
- Upload and index documents (PDF, Markdown, DOCX, HTML, TXT)
- Automatic source citations from retrieved documents
- Falls back to Claude's general knowledge when no relevant docs found
- Directory watcher for auto-ingesting documents
- Dark/light mode
- Conversation history

## Quick Start

1. Copy environment variables:
   ```bash
   cp .env.example .env
   ```

2. Add your API keys to `.env`:
   - `ANTHROPIC_API_KEY` — from https://console.anthropic.com
   - `VOYAGE_API_KEY` — from https://dash.voyageai.com

3. Start all services:
   ```bash
   docker compose up --build
   ```

4. Run database migration:
   ```bash
   cd backend && alembic upgrade head
   ```

5. Open http://localhost:3000

## Architecture

- **Backend:** Python / FastAPI
- **Frontend:** Next.js / TypeScript / Tailwind CSS
- **Database:** PostgreSQL + pgvector
- **LLM:** Claude (via Anthropic API)
- **Embeddings:** Voyage AI
- **RAG Framework:** LangChain

## Document Ingestion

Two ways to add documents:

1. **Web UI:** Go to /documents, drag & drop files
2. **Directory watcher:** Place files in the watched directory (configured via `WATCH_DIRECTORY` env var)

Supported formats: PDF, Markdown, DOCX, HTML, TXT

## Development

Backend: `cd backend && uvicorn app.main:app --reload`

Frontend: `cd frontend && npm run dev`

Database: `docker compose up db`
