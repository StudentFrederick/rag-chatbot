# RAG Chatbot — Design Spec

Internal team tool for querying technical documentation and wikis using Retrieval-Augmented Generation.

## Goals

- Let team members ask questions about internal technical documentation in natural language
- Support multiple document formats: Markdown, PDF, DOCX, HTML, plain text
- Use a hybrid approach: retrieve from internal docs when relevant, fall back to Claude's built-in knowledge for general questions
- Provide source citations when answering from documents
- Pilot phase: no authentication, internal network only

## Tech Stack

| Component        | Technology                          |
|------------------|-------------------------------------|
| Backend          | Python + FastAPI                    |
| Frontend         | Next.js (React)                     |
| LLM              | Anthropic Claude (via Anthropic SDK)|
| RAG Framework    | LangChain                           |
| Database         | PostgreSQL + pgvector               |
| Embeddings       | Voyage (via Anthropic) or OpenAI text-embedding-3-small |

## Architecture

Three layers:

1. **Ingestion Pipeline** — processes documents, chunks them, generates embeddings, stores in pgvector
2. **API Layer** — FastAPI backend handling chat, retrieval, and document management
3. **Web UI** — Next.js chat interface

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Next.js UI    │────▶│  FastAPI Backend  │────▶│   PostgreSQL    │
│  (Chat + Docs)  │◀────│  (API + RAG)      │◀────│   + pgvector    │
└─────────────────┘     └──────┬───────────┘     └─────────────────┘
                               │
                        ┌──────┴───────┐
                        │  Claude API  │
                        └──────────────┘
```

## Ingestion Pipeline

### Document Parsing

One parser per format, each implementing a common interface:

- **PDF** — `pymupdf` for text extraction
- **Markdown** — native parsing, preserve heading structure
- **DOCX** — `python-docx`
- **HTML** — `beautifulsoup4`
- **Plain text** — direct read

Each parser extracts:
- Clean text content
- Metadata: filename, format, page numbers (if applicable), headings, file size, last modified date

The parser interface is designed as a plugin system so future connectors (Confluence, Notion, URL crawling) can be added by implementing the same interface.

### Chunking

- Recursive text splitting via LangChain's `RecursiveCharacterTextSplitter`
- Target chunk size: ~500-1000 tokens with overlap (~100 tokens)
- Preserve document structure: avoid splitting mid-sentence, keep heading context attached to chunks
- Each chunk stores: text, source document ID, position/index, metadata

### Embeddings

- Use Voyage embeddings (Anthropic's recommended embedding model) as primary
- Generate embeddings for each chunk
- Store in pgvector for cosine similarity search

### Deduplication

- Track file content hashes (SHA-256) in the documents table
- On re-upload or directory change: compare hash, skip if unchanged
- On file update: remove old chunks, re-ingest with new content

### Ingestion Methods

- **Web UI upload** — files sent to the API, queued for async processing
- **Directory watcher** — background task monitors a configured folder, auto-ingests new/changed files on a polling interval

## API Layer

### Chat Endpoints

| Method | Endpoint           | Description                        |
|--------|--------------------|------------------------------------|
| POST   | `/chat`            | Send message, get response (streaming supported) |
| GET    | `/chat/history`    | List past conversations            |

### RAG Flow

1. User sends a question via `POST /chat`
2. Generate an embedding for the query
3. Search pgvector for top-k most relevant chunks (cosine similarity, k=5 default)
4. Apply relevance threshold — if best similarity score is below threshold, skip RAG
5. If relevant chunks found: pass them as context to Claude with instructions to cite sources
6. If no relevant chunks: let Claude answer from its own knowledge
7. Stream response back to the user

System prompt instructs Claude to:
- Answer the question using the provided context when available
- Cite sources by document name and section when using retrieved content
- Clearly indicate when answering from general knowledge vs. internal docs
- Say "I don't know" rather than hallucinate

### Document Management Endpoints

| Method | Endpoint                  | Description                    |
|--------|---------------------------|--------------------------------|
| POST   | `/documents/upload`       | Upload files for ingestion     |
| GET    | `/documents`              | List all indexed documents     |
| DELETE | `/documents/{id}`         | Remove document and its chunks |
| GET    | `/documents/{id}/status`  | Check ingestion progress       |

### Directory Watcher

- Configurable watched folder path via environment variable
- Background task runs on FastAPI startup
- Polls for new/modified files at configurable interval (default: 30s)
- Processes changes through the same ingestion pipeline as uploads

## Database Schema

### Tables

**documents**
- `id` — UUID, primary key
- `filename` — original filename
- `format` — file format (pdf, md, docx, html, txt)
- `file_hash` — SHA-256 hash for deduplication
- `status` — enum: processing, indexed, failed
- `error_message` — error details if status is failed
- `metadata` — JSONB for flexible metadata storage
- `created_at` — timestamp
- `updated_at` — timestamp

**chunks**
- `id` — UUID, primary key
- `document_id` — foreign key to documents
- `content` — chunk text
- `embedding` — vector(1024) for pgvector (Voyage embedding dimensions)
- `chunk_index` — position within document
- `metadata` — JSONB (heading, page number, etc.)
- `created_at` — timestamp

**conversations**
- `id` — UUID, primary key
- `title` — auto-generated or user-set
- `created_at` — timestamp
- `updated_at` — timestamp

**messages**
- `id` — UUID, primary key
- `conversation_id` — foreign key to conversations
- `role` — enum: user, assistant
- `content` — message text
- `sources` — JSONB array of cited chunk IDs
- `created_at` — timestamp

## Web UI

### Chat Page (main view)

- Conversation list sidebar (left)
- Chat area with message bubbles (center)
- Input field with send button at the bottom
- Streaming responses — tokens appear as they arrive
- Source citations: expandable references below assistant messages showing document name, section, and relevance score
- New conversation button

### Documents Page

- Drag & drop upload area
- Table of indexed documents: name, format, status, date indexed, chunk count
- Delete button per document
- Status indicators: processing spinner, indexed checkmark, failed error icon

### General UI

- Clean, minimal design
- Dark/light mode toggle
- Responsive layout (desktop-first, usable on mobile)
- No authentication screens for the pilot

## Configuration

Environment variables:

```
# Database
DATABASE_URL=postgresql://user:pass@localhost:5432/rag_chatbot

# Anthropic
ANTHROPIC_API_KEY=sk-...

# Embeddings
VOYAGE_API_KEY=...

# Directory watcher
WATCH_DIRECTORY=/path/to/docs
WATCH_INTERVAL=30

# RAG
RAG_CHUNK_SIZE=800
RAG_CHUNK_OVERLAP=100
RAG_TOP_K=5
RAG_SIMILARITY_THRESHOLD=0.7
```

## Project Structure

```
rag-chatbot/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app entry point
│   │   ├── config.py            # Settings and env vars
│   │   ├── database.py          # DB connection and session
│   │   ├── models/              # SQLAlchemy models
│   │   ├── api/
│   │   │   ├── chat.py          # Chat endpoints
│   │   │   └── documents.py     # Document management endpoints
│   │   ├── ingestion/
│   │   │   ├── pipeline.py      # Main ingestion orchestrator
│   │   │   ├── chunker.py       # Text chunking logic
│   │   │   ├── embeddings.py    # Embedding generation
│   │   │   ├── watcher.py       # Directory watcher
│   │   │   └── parsers/
│   │   │       ├── base.py      # Parser interface
│   │   │       ├── pdf.py
│   │   │       ├── markdown.py
│   │   │       ├── docx.py
│   │   │       ├── html.py
│   │   │       └── text.py
│   │   ├── rag/
│   │   │   ├── retriever.py     # Vector search and retrieval
│   │   │   └── chain.py         # LangChain RAG chain with Claude
│   │   └── services/
│   │       └── chat.py          # Chat business logic
│   ├── alembic/                 # DB migrations
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── app/                 # Next.js app router pages
│   │   ├── components/          # React components
│   │   └── lib/                 # API client, utilities
│   ├── package.json
│   └── Dockerfile
├── docker-compose.yml           # PostgreSQL + backend + frontend
├── docs/
│   └── superpowers/
│       └── specs/
└── README.md
```

## Out of Scope (Pilot)

- Authentication / authorization
- Confluence, Notion, URL crawling connectors (designed for, not built)
- User-level document permissions
- Advanced analytics / usage tracking
- Multi-tenant support
- Fine-tuning or custom model training
