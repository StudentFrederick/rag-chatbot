# RAG Chatbot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an internal RAG chatbot that lets a team query technical documentation via a web UI, powered by Claude, LangChain, pgvector, FastAPI, and Next.js.

**Architecture:** Three-layer system — a Python/FastAPI backend handles document ingestion (parsing, chunking, embedding) and RAG-powered chat via LangChain + Claude. PostgreSQL with pgvector stores documents, chunks, and embeddings. A Next.js frontend provides chat and document management UIs.

**Tech Stack:** Python 3.12, FastAPI, LangChain, Anthropic SDK, Voyage embeddings, PostgreSQL + pgvector, SQLAlchemy + Alembic, Next.js 14 (App Router), TypeScript, Tailwind CSS, Docker Compose.

---

## File Structure

### Backend

| File | Responsibility |
|------|---------------|
| `backend/app/main.py` | FastAPI app, CORS, lifespan (startup/shutdown), router mounting |
| `backend/app/config.py` | Pydantic Settings class, all env vars |
| `backend/app/database.py` | SQLAlchemy async engine, session factory, Base |
| `backend/app/models/document.py` | Document and Chunk SQLAlchemy models |
| `backend/app/models/conversation.py` | Conversation and Message SQLAlchemy models |
| `backend/app/ingestion/parsers/base.py` | Abstract parser interface (ParseResult dataclass) |
| `backend/app/ingestion/parsers/text.py` | Plain text parser |
| `backend/app/ingestion/parsers/markdown.py` | Markdown parser (heading extraction) |
| `backend/app/ingestion/parsers/pdf.py` | PDF parser using pymupdf |
| `backend/app/ingestion/parsers/docx.py` | DOCX parser using python-docx |
| `backend/app/ingestion/parsers/html.py` | HTML parser using beautifulsoup4 |
| `backend/app/ingestion/parsers/registry.py` | Maps file extensions to parser classes |
| `backend/app/ingestion/chunker.py` | Text chunking with LangChain RecursiveCharacterTextSplitter |
| `backend/app/ingestion/embeddings.py` | Voyage embedding generation |
| `backend/app/ingestion/pipeline.py` | Orchestrates parse → chunk → embed → store |
| `backend/app/ingestion/watcher.py` | Directory watcher background task |
| `backend/app/rag/retriever.py` | pgvector similarity search |
| `backend/app/rag/chain.py` | LangChain RAG chain with Claude |
| `backend/app/api/documents.py` | Document CRUD + upload endpoints |
| `backend/app/api/chat.py` | Chat + streaming endpoints |
| `backend/app/services/chat.py` | Chat business logic (orchestrates retriever + chain) |
| `backend/requirements.txt` | Python dependencies |
| `backend/Dockerfile` | Backend container |
| `backend/alembic.ini` | Alembic config |
| `backend/alembic/env.py` | Alembic migration environment |
| `backend/alembic/versions/001_initial.py` | Initial migration (all 4 tables + pgvector extension) |

### Frontend

| File | Responsibility |
|------|---------------|
| `frontend/src/app/layout.tsx` | Root layout, fonts, theme provider |
| `frontend/src/app/page.tsx` | Chat page (main view) |
| `frontend/src/app/documents/page.tsx` | Document management page |
| `frontend/src/components/chat/ChatSidebar.tsx` | Conversation list sidebar |
| `frontend/src/components/chat/ChatArea.tsx` | Message display area |
| `frontend/src/components/chat/ChatInput.tsx` | Message input with send button |
| `frontend/src/components/chat/MessageBubble.tsx` | Single message with source citations |
| `frontend/src/components/chat/SourceCitation.tsx` | Expandable source reference |
| `frontend/src/components/documents/UploadArea.tsx` | Drag & drop file upload |
| `frontend/src/components/documents/DocumentTable.tsx` | Table of indexed documents |
| `frontend/src/components/ThemeToggle.tsx` | Dark/light mode toggle |
| `frontend/src/lib/api.ts` | API client functions |
| `frontend/src/lib/types.ts` | TypeScript type definitions |
| `frontend/package.json` | Node dependencies |
| `frontend/Dockerfile` | Frontend container |
| `frontend/tailwind.config.ts` | Tailwind configuration |

### Root

| File | Responsibility |
|------|---------------|
| `docker-compose.yml` | PostgreSQL + backend + frontend services |
| `.env.example` | Example environment variables |

---

## Task 1: Project Scaffolding and Docker Compose

**Files:**
- Create: `docker-compose.yml`
- Create: `.env.example`
- Create: `backend/requirements.txt`
- Create: `backend/Dockerfile`
- Create: `backend/app/__init__.py`
- Create: `backend/app/main.py`
- Create: `backend/app/config.py`

- [ ] **Step 1: Create `.env.example`**

```env
# Database
DATABASE_URL=postgresql+asyncpg://raguser:ragpass@localhost:5432/rag_chatbot

# Anthropic
ANTHROPIC_API_KEY=sk-ant-...

# Embeddings (Voyage)
VOYAGE_API_KEY=pa-...

# Directory watcher
WATCH_DIRECTORY=./watched_docs
WATCH_INTERVAL=30

# RAG
RAG_CHUNK_SIZE=800
RAG_CHUNK_OVERLAP=100
RAG_TOP_K=5
RAG_SIMILARITY_THRESHOLD=0.7
```

- [ ] **Step 2: Create `backend/requirements.txt`**

```
fastapi==0.115.6
uvicorn[standard]==0.34.0
sqlalchemy[asyncio]==2.0.36
asyncpg==0.30.0
alembic==1.14.1
pgvector==0.3.6
python-multipart==0.0.20
pydantic-settings==2.7.1
langchain==0.3.14
langchain-anthropic==0.3.4
langchain-voyageai==0.3.1
langchain-text-splitters==0.3.4
anthropic==0.44.0
voyageai==0.3.2
pymupdf==1.25.3
python-docx==1.1.2
beautifulsoup4==4.12.3
lxml==5.3.0
```

- [ ] **Step 3: Create `backend/app/config.py`**

```python
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "postgresql+asyncpg://raguser:ragpass@localhost:5432/rag_chatbot"
    anthropic_api_key: str = ""
    voyage_api_key: str = ""
    watch_directory: str = "./watched_docs"
    watch_interval: int = 30
    rag_chunk_size: int = 800
    rag_chunk_overlap: int = 100
    rag_top_k: int = 5
    rag_similarity_threshold: float = 0.7

    class Config:
        env_file = ".env"


settings = Settings()
```

- [ ] **Step 4: Create `backend/app/main.py`**

```python
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(title="RAG Chatbot API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok"}
```

- [ ] **Step 5: Create `backend/app/__init__.py`**

Empty file.

- [ ] **Step 6: Create `backend/Dockerfile`**

```dockerfile
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
```

- [ ] **Step 7: Create `docker-compose.yml`**

```yaml
services:
  db:
    image: pgvector/pgvector:pg16
    environment:
      POSTGRES_USER: raguser
      POSTGRES_PASSWORD: ragpass
      POSTGRES_DB: rag_chatbot
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data

  backend:
    build: ./backend
    ports:
      - "8000:8000"
    env_file:
      - .env
    depends_on:
      - db
    volumes:
      - ./backend:/app
      - ./watched_docs:/app/watched_docs

volumes:
  pgdata:
```

- [ ] **Step 8: Verify Docker Compose starts**

Run: `cp .env.example .env && docker compose up --build -d db`

Wait for the database to be ready, then:

Run: `docker compose up --build backend`

Expected: Backend starts, `GET http://localhost:8000/health` returns `{"status": "ok"}`

- [ ] **Step 9: Commit**

```bash
git add .env.example docker-compose.yml backend/
git commit -m "feat: project scaffolding with FastAPI, Docker Compose, and PostgreSQL

Set up the foundational project structure:
- FastAPI backend with health endpoint
- Docker Compose with pgvector/pgvector:pg16 database
- Pydantic Settings for configuration via env vars
- CORS configured for Next.js frontend on localhost:3000"
```

---

## Task 2: Database Models and Migrations

**Files:**
- Create: `backend/app/database.py`
- Create: `backend/app/models/__init__.py`
- Create: `backend/app/models/document.py`
- Create: `backend/app/models/conversation.py`
- Create: `backend/alembic.ini`
- Create: `backend/alembic/env.py`
- Create: `backend/alembic/versions/001_initial.py`

- [ ] **Step 1: Create `backend/app/database.py`**

```python
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.config import settings

engine = create_async_engine(settings.database_url, echo=False)
async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


async def get_db() -> AsyncSession:
    async with async_session() as session:
        yield session
```

- [ ] **Step 2: Create `backend/app/models/document.py`**

```python
import enum
import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, Enum, ForeignKey, Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

from app.database import Base


class DocumentStatus(str, enum.Enum):
    processing = "processing"
    indexed = "indexed"
    failed = "failed"


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    filename: Mapped[str] = mapped_column(String(500), nullable=False)
    format: Mapped[str] = mapped_column(String(20), nullable=False)
    file_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    status: Mapped[DocumentStatus] = mapped_column(Enum(DocumentStatus), default=DocumentStatus.processing)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_: Mapped[dict | None] = mapped_column("metadata", JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    chunks: Mapped[list["Chunk"]] = relationship("Chunk", back_populates="document", cascade="all, delete-orphan")


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding = mapped_column(Vector(1024), nullable=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    metadata_: Mapped[dict | None] = mapped_column("metadata", JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    document: Mapped["Document"] = relationship("Document", back_populates="chunks")

    __table_args__ = (
        Index("ix_chunks_embedding", "embedding", postgresql_using="ivfflat", postgresql_ops={"embedding": "vector_cosine_ops"}),
    )
```

- [ ] **Step 3: Create `backend/app/models/conversation.py`**

```python
import enum
import uuid
from datetime import datetime

from sqlalchemy import DateTime, Enum, ForeignKey, String, Text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

from app.database import Base


class MessageRole(str, enum.Enum):
    user = "user"
    assistant = "assistant"


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    messages: Mapped[list["Message"]] = relationship("Message", back_populates="conversation", cascade="all, delete-orphan", order_by="Message.created_at")


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False)
    role: Mapped[MessageRole] = mapped_column(Enum(MessageRole), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    sources: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    conversation: Mapped["Conversation"] = relationship("Conversation", back_populates="messages")
```

- [ ] **Step 4: Create `backend/app/models/__init__.py`**

```python
from app.models.conversation import Conversation, Message, MessageRole
from app.models.document import Chunk, Document, DocumentStatus

__all__ = ["Document", "Chunk", "DocumentStatus", "Conversation", "Message", "MessageRole"]
```

- [ ] **Step 5: Create `backend/alembic.ini`**

```ini
[alembic]
script_location = alembic
sqlalchemy.url = postgresql+asyncpg://raguser:ragpass@localhost:5432/rag_chatbot

[loggers]
keys = root,sqlalchemy,alembic

[handlers]
keys = console

[formatters]
keys = generic

[logger_root]
level = WARN
handlers = console

[logger_sqlalchemy]
level = WARN
handlers =
qualname = sqlalchemy.engine

[logger_alembic]
level = INFO
handlers =
qualname = alembic

[handler_console]
class = StreamHandler
args = (sys.stderr,)
level = NOTSET
formatter = generic

[formatter_generic]
format = %(levelname)-5.5s [%(name)s] %(message)s
datefmt = %H:%M:%S
```

- [ ] **Step 6: Create `backend/alembic/env.py`**

```python
import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.ext.asyncio import async_engine_from_config

from app.config import settings
from app.database import Base
from app.models import Chunk, Conversation, Document, Message  # noqa: F401

config = context.config
config.set_main_option("sqlalchemy.url", settings.database_url)

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
    context.configure(url=url, target_metadata=target_metadata, literal_binds=True, dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    connectable = async_engine_from_config(config.get_section(config.config_ini_section, {}), prefix="sqlalchemy.", poolclass=pool.NullPool)
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
```

- [ ] **Step 7: Create `backend/alembic/versions/001_initial.py`**

```python
"""Initial schema with pgvector

Revision ID: 001
Revises:
Create Date: 2026-04-14
"""
from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector

revision = "001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "documents",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column("filename", sa.String(500), nullable=False),
        sa.Column("format", sa.String(20), nullable=False),
        sa.Column("file_hash", sa.String(64), nullable=False, unique=True),
        sa.Column("status", sa.Enum("processing", "indexed", "failed", name="documentstatus"), server_default="processing"),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("metadata", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )

    op.create_table(
        "chunks",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column("document_id", sa.UUID(), sa.ForeignKey("documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(1024), nullable=True),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("metadata", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )

    op.create_table(
        "conversations",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column("title", sa.String(500), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )

    op.create_table(
        "messages",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column("conversation_id", sa.UUID(), sa.ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("role", sa.Enum("user", "assistant", name="messagerole"), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("sources", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )


def downgrade() -> None:
    op.drop_table("messages")
    op.drop_table("conversations")
    op.drop_table("chunks")
    op.drop_table("documents")
    op.execute("DROP TYPE IF EXISTS messagerole")
    op.execute("DROP TYPE IF EXISTS documentstatus")
```

- [ ] **Step 8: Create `backend/alembic/script.py.mako`**

```mako
"""${message}

Revision ID: ${up_revision}
Revises: ${down_revision | comma,n}
Create Date: ${create_date}
"""
from alembic import op
import sqlalchemy as sa
${imports if imports else ""}

revision = ${repr(up_revision)}
down_revision = ${repr(down_revision)}
branch_labels = ${repr(branch_labels)}
depends_on = ${repr(depends_on)}


def upgrade() -> None:
    ${upgrades if upgrades else "pass"}


def downgrade() -> None:
    ${downgrades if downgrades else "pass"}
```

- [ ] **Step 9: Run the migration**

Run: `docker compose up -d db && cd backend && alembic upgrade head`

Expected: Migration applies successfully, all 4 tables created.

- [ ] **Step 10: Commit**

```bash
git add backend/app/database.py backend/app/models/ backend/alembic.ini backend/alembic/
git commit -m "feat: database models and initial migration

Define SQLAlchemy models for the 4 core tables:
- documents: tracks uploaded files with status and hash for deduplication
- chunks: stores document chunks with pgvector embeddings (1024-dim Voyage)
- conversations: groups chat messages into sessions
- messages: individual chat messages with source citations

Includes Alembic setup with async PostgreSQL support and initial migration
that creates the pgvector extension and all tables."
```

---

## Task 3: Document Parsers

**Files:**
- Create: `backend/app/ingestion/__init__.py`
- Create: `backend/app/ingestion/parsers/__init__.py`
- Create: `backend/app/ingestion/parsers/base.py`
- Create: `backend/app/ingestion/parsers/text.py`
- Create: `backend/app/ingestion/parsers/markdown.py`
- Create: `backend/app/ingestion/parsers/pdf.py`
- Create: `backend/app/ingestion/parsers/docx.py`
- Create: `backend/app/ingestion/parsers/html.py`
- Create: `backend/app/ingestion/parsers/registry.py`
- Create: `backend/tests/__init__.py`
- Create: `backend/tests/test_parsers.py`

- [ ] **Step 1: Create `backend/app/ingestion/__init__.py` and `backend/app/ingestion/parsers/__init__.py`**

Both empty files.

- [ ] **Step 2: Create `backend/app/ingestion/parsers/base.py`**

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ParseResult:
    content: str
    metadata: dict = field(default_factory=dict)


class BaseParser(ABC):
    @abstractmethod
    def parse(self, file_path: Path) -> ParseResult:
        """Parse a file and return its text content and metadata."""
        ...

    @abstractmethod
    def parse_bytes(self, data: bytes, filename: str) -> ParseResult:
        """Parse file content from bytes (for uploads)."""
        ...
```

- [ ] **Step 3: Write failing tests for text parser**

Create `backend/tests/__init__.py` (empty) and `backend/tests/test_parsers.py`:

```python
import tempfile
from pathlib import Path

from app.ingestion.parsers.text import TextParser


class TestTextParser:
    def test_parse_file(self):
        parser = TextParser()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Hello, this is test content.\nSecond line.")
            f.flush()
            result = parser.parse(Path(f.name))

        assert result.content == "Hello, this is test content.\nSecond line."
        assert result.metadata["format"] == "txt"

    def test_parse_bytes(self):
        parser = TextParser()
        data = b"Byte content here."
        result = parser.parse_bytes(data, "test.txt")

        assert result.content == "Byte content here."
        assert result.metadata["filename"] == "test.txt"
```

- [ ] **Step 4: Run tests to verify they fail**

Run: `cd backend && python -m pytest tests/test_parsers.py::TestTextParser -v`

Expected: FAIL — `ModuleNotFoundError` or `ImportError`

- [ ] **Step 5: Implement text parser**

Create `backend/app/ingestion/parsers/text.py`:

```python
from pathlib import Path

from app.ingestion.parsers.base import BaseParser, ParseResult


class TextParser(BaseParser):
    def parse(self, file_path: Path) -> ParseResult:
        content = file_path.read_text(encoding="utf-8")
        return ParseResult(
            content=content,
            metadata={
                "filename": file_path.name,
                "format": "txt",
                "file_size": file_path.stat().st_size,
            },
        )

    def parse_bytes(self, data: bytes, filename: str) -> ParseResult:
        content = data.decode("utf-8")
        return ParseResult(
            content=content,
            metadata={
                "filename": filename,
                "format": "txt",
                "file_size": len(data),
            },
        )
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `cd backend && python -m pytest tests/test_parsers.py::TestTextParser -v`

Expected: PASS

- [ ] **Step 7: Add failing tests for markdown parser**

Append to `backend/tests/test_parsers.py`:

```python
from app.ingestion.parsers.markdown import MarkdownParser


class TestMarkdownParser:
    def test_parse_extracts_headings(self):
        parser = MarkdownParser()
        content = b"# Title\n\nSome text.\n\n## Section 1\n\nMore text."
        result = parser.parse_bytes(content, "readme.md")

        assert "Title" in result.content
        assert "Some text." in result.content
        assert result.metadata["format"] == "md"
        assert "Title" in result.metadata["headings"]
        assert "Section 1" in result.metadata["headings"]
```

- [ ] **Step 8: Run test to verify it fails**

Run: `cd backend && python -m pytest tests/test_parsers.py::TestMarkdownParser -v`

Expected: FAIL

- [ ] **Step 9: Implement markdown parser**

Create `backend/app/ingestion/parsers/markdown.py`:

```python
import re
from pathlib import Path

from app.ingestion.parsers.base import BaseParser, ParseResult


class MarkdownParser(BaseParser):
    def _extract_headings(self, content: str) -> list[str]:
        return [match.group(1).strip() for match in re.finditer(r"^#{1,6}\s+(.+)$", content, re.MULTILINE)]

    def _parse_content(self, content: str, filename: str, file_size: int) -> ParseResult:
        headings = self._extract_headings(content)
        return ParseResult(
            content=content,
            metadata={
                "filename": filename,
                "format": "md",
                "file_size": file_size,
                "headings": headings,
            },
        )

    def parse(self, file_path: Path) -> ParseResult:
        content = file_path.read_text(encoding="utf-8")
        return self._parse_content(content, file_path.name, file_path.stat().st_size)

    def parse_bytes(self, data: bytes, filename: str) -> ParseResult:
        content = data.decode("utf-8")
        return self._parse_content(content, filename, len(data))
```

- [ ] **Step 10: Run test to verify it passes**

Run: `cd backend && python -m pytest tests/test_parsers.py::TestMarkdownParser -v`

Expected: PASS

- [ ] **Step 11: Add failing tests for PDF parser**

Append to `backend/tests/test_parsers.py`:

```python
from app.ingestion.parsers.pdf import PdfParser


class TestPdfParser:
    def test_parse_bytes(self):
        # Create a minimal PDF with pymupdf for testing
        import pymupdf

        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Test PDF content on page 1.")
        pdf_bytes = doc.tobytes()
        doc.close()

        parser = PdfParser()
        result = parser.parse_bytes(pdf_bytes, "test.pdf")

        assert "Test PDF content on page 1." in result.content
        assert result.metadata["format"] == "pdf"
        assert result.metadata["page_count"] == 1
```

- [ ] **Step 12: Implement PDF parser**

Create `backend/app/ingestion/parsers/pdf.py`:

```python
from pathlib import Path

import pymupdf

from app.ingestion.parsers.base import BaseParser, ParseResult


class PdfParser(BaseParser):
    def _parse_doc(self, doc: pymupdf.Document, filename: str, file_size: int) -> ParseResult:
        pages = []
        for page in doc:
            text = page.get_text().strip()
            if text:
                pages.append(text)

        return ParseResult(
            content="\n\n".join(pages),
            metadata={
                "filename": filename,
                "format": "pdf",
                "file_size": file_size,
                "page_count": len(doc),
            },
        )

    def parse(self, file_path: Path) -> ParseResult:
        doc = pymupdf.open(str(file_path))
        result = self._parse_doc(doc, file_path.name, file_path.stat().st_size)
        doc.close()
        return result

    def parse_bytes(self, data: bytes, filename: str) -> ParseResult:
        doc = pymupdf.open(stream=data, filetype="pdf")
        result = self._parse_doc(doc, filename, len(data))
        doc.close()
        return result
```

- [ ] **Step 13: Run PDF test**

Run: `cd backend && python -m pytest tests/test_parsers.py::TestPdfParser -v`

Expected: PASS

- [ ] **Step 14: Add failing tests for DOCX parser**

Append to `backend/tests/test_parsers.py`:

```python
import io
from docx import Document as DocxDocument
from app.ingestion.parsers.docx import DocxParser


class TestDocxParser:
    def test_parse_bytes(self):
        doc = DocxDocument()
        doc.add_heading("Test Heading", level=1)
        doc.add_paragraph("This is test paragraph content.")
        buf = io.BytesIO()
        doc.save(buf)
        docx_bytes = buf.getvalue()

        parser = DocxParser()
        result = parser.parse_bytes(docx_bytes, "test.docx")

        assert "Test Heading" in result.content
        assert "This is test paragraph content." in result.content
        assert result.metadata["format"] == "docx"
```

- [ ] **Step 15: Implement DOCX parser**

Create `backend/app/ingestion/parsers/docx.py`:

```python
import io
from pathlib import Path

from docx import Document as DocxDocument

from app.ingestion.parsers.base import BaseParser, ParseResult


class DocxParser(BaseParser):
    def _parse_doc(self, doc: DocxDocument, filename: str, file_size: int) -> ParseResult:
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        headings = [p.text for p in doc.paragraphs if p.style.name.startswith("Heading")]

        return ParseResult(
            content="\n\n".join(paragraphs),
            metadata={
                "filename": filename,
                "format": "docx",
                "file_size": file_size,
                "headings": headings,
            },
        )

    def parse(self, file_path: Path) -> ParseResult:
        doc = DocxDocument(str(file_path))
        return self._parse_doc(doc, file_path.name, file_path.stat().st_size)

    def parse_bytes(self, data: bytes, filename: str) -> ParseResult:
        doc = DocxDocument(io.BytesIO(data))
        return self._parse_doc(doc, filename, len(data))
```

- [ ] **Step 16: Run DOCX test**

Run: `cd backend && python -m pytest tests/test_parsers.py::TestDocxParser -v`

Expected: PASS

- [ ] **Step 17: Add failing tests for HTML parser**

Append to `backend/tests/test_parsers.py`:

```python
from app.ingestion.parsers.html import HtmlParser


class TestHtmlParser:
    def test_parse_bytes(self):
        html = b"<html><body><h1>Title</h1><p>Paragraph text.</p><script>ignore();</script></body></html>"
        parser = HtmlParser()
        result = parser.parse_bytes(html, "page.html")

        assert "Title" in result.content
        assert "Paragraph text." in result.content
        assert "ignore();" not in result.content
        assert result.metadata["format"] == "html"
```

- [ ] **Step 18: Implement HTML parser**

Create `backend/app/ingestion/parsers/html.py`:

```python
from pathlib import Path

from bs4 import BeautifulSoup

from app.ingestion.parsers.base import BaseParser, ParseResult


class HtmlParser(BaseParser):
    REMOVE_TAGS = ["script", "style", "nav", "footer", "header"]

    def _parse_html(self, html: str, filename: str, file_size: int) -> ParseResult:
        soup = BeautifulSoup(html, "lxml")

        for tag in self.REMOVE_TAGS:
            for element in soup.find_all(tag):
                element.decompose()

        headings = [h.get_text(strip=True) for h in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"])]
        text = soup.get_text(separator="\n", strip=True)

        return ParseResult(
            content=text,
            metadata={
                "filename": filename,
                "format": "html",
                "file_size": file_size,
                "headings": headings,
            },
        )

    def parse(self, file_path: Path) -> ParseResult:
        content = file_path.read_text(encoding="utf-8")
        return self._parse_html(content, file_path.name, file_path.stat().st_size)

    def parse_bytes(self, data: bytes, filename: str) -> ParseResult:
        content = data.decode("utf-8")
        return self._parse_html(content, filename, len(data))
```

- [ ] **Step 19: Run HTML test**

Run: `cd backend && python -m pytest tests/test_parsers.py::TestHtmlParser -v`

Expected: PASS

- [ ] **Step 20: Create parser registry**

Create `backend/app/ingestion/parsers/registry.py`:

```python
from app.ingestion.parsers.base import BaseParser
from app.ingestion.parsers.docx import DocxParser
from app.ingestion.parsers.html import HtmlParser
from app.ingestion.parsers.markdown import MarkdownParser
from app.ingestion.parsers.pdf import PdfParser
from app.ingestion.parsers.text import TextParser

PARSER_MAP: dict[str, BaseParser] = {
    ".txt": TextParser(),
    ".md": MarkdownParser(),
    ".pdf": PdfParser(),
    ".docx": DocxParser(),
    ".html": HtmlParser(),
    ".htm": HtmlParser(),
}


def get_parser(extension: str) -> BaseParser | None:
    return PARSER_MAP.get(extension.lower())
```

- [ ] **Step 21: Add registry test**

Append to `backend/tests/test_parsers.py`:

```python
from app.ingestion.parsers.registry import get_parser


class TestParserRegistry:
    def test_known_extensions(self):
        assert get_parser(".txt") is not None
        assert get_parser(".md") is not None
        assert get_parser(".pdf") is not None
        assert get_parser(".docx") is not None
        assert get_parser(".html") is not None
        assert get_parser(".htm") is not None

    def test_unknown_extension(self):
        assert get_parser(".xyz") is None

    def test_case_insensitive(self):
        assert get_parser(".TXT") is not None
        assert get_parser(".PDF") is not None
```

- [ ] **Step 22: Run all parser tests**

Run: `cd backend && python -m pytest tests/test_parsers.py -v`

Expected: All tests PASS

- [ ] **Step 23: Commit**

```bash
git add backend/app/ingestion/ backend/tests/
git commit -m "feat: document parsers for txt, md, pdf, docx, html

Implement a plugin-based parser system with a common BaseParser interface.
Each parser extracts clean text content and metadata (headings, page counts, etc.).
Parser registry maps file extensions to parser instances for easy lookup.
Includes tests for all 5 parsers and the registry."
```

---

## Task 4: Chunking and Embeddings

**Files:**
- Create: `backend/app/ingestion/chunker.py`
- Create: `backend/app/ingestion/embeddings.py`
- Create: `backend/tests/test_chunker.py`
- Create: `backend/tests/test_embeddings.py`

- [ ] **Step 1: Write failing test for chunker**

Create `backend/tests/test_chunker.py`:

```python
from app.ingestion.chunker import chunk_text


class TestChunker:
    def test_short_text_single_chunk(self):
        chunks = chunk_text("Short text.", chunk_size=800, chunk_overlap=100)
        assert len(chunks) == 1
        assert chunks[0]["content"] == "Short text."
        assert chunks[0]["chunk_index"] == 0

    def test_long_text_multiple_chunks(self):
        long_text = "This is a sentence. " * 200  # ~4000 chars
        chunks = chunk_text(long_text, chunk_size=500, chunk_overlap=50)
        assert len(chunks) > 1
        for i, chunk in enumerate(chunks):
            assert chunk["chunk_index"] == i
            assert len(chunk["content"]) > 0

    def test_preserves_heading_metadata(self):
        text = "# Heading\n\nContent under heading."
        metadata = {"headings": ["Heading"]}
        chunks = chunk_text(text, chunk_size=800, chunk_overlap=100, metadata=metadata)
        assert chunks[0]["metadata"] == metadata
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd backend && python -m pytest tests/test_chunker.py -v`

Expected: FAIL

- [ ] **Step 3: Implement chunker**

Create `backend/app/ingestion/chunker.py`:

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    metadata: dict | None = None,
) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    splits = splitter.split_text(text)

    return [
        {
            "content": split,
            "chunk_index": i,
            "metadata": metadata or {},
        }
        for i, split in enumerate(splits)
    ]
```

- [ ] **Step 4: Run chunker tests**

Run: `cd backend && python -m pytest tests/test_chunker.py -v`

Expected: PASS

- [ ] **Step 5: Write embeddings module**

Create `backend/app/ingestion/embeddings.py`:

```python
from voyageai import Client as VoyageClient

from app.config import settings

_client: VoyageClient | None = None


def _get_client() -> VoyageClient:
    global _client
    if _client is None:
        _client = VoyageClient(api_key=settings.voyage_api_key)
    return _client


def generate_embeddings(texts: list[str], model: str = "voyage-3") -> list[list[float]]:
    client = _get_client()
    result = client.embed(texts, model=model, input_type="document")
    return result.embeddings


def generate_query_embedding(text: str, model: str = "voyage-3") -> list[float]:
    client = _get_client()
    result = client.embed([text], model=model, input_type="query")
    return result.embeddings[0]
```

- [ ] **Step 6: Write embeddings test (mocked — no API call)**

Create `backend/tests/test_embeddings.py`:

```python
from unittest.mock import MagicMock, patch


class TestEmbeddings:
    @patch("app.ingestion.embeddings._get_client")
    def test_generate_embeddings(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.embed.return_value = MagicMock(embeddings=[[0.1] * 1024, [0.2] * 1024])
        mock_get_client.return_value = mock_client

        from app.ingestion.embeddings import generate_embeddings

        result = generate_embeddings(["text one", "text two"])

        assert len(result) == 2
        assert len(result[0]) == 1024
        mock_client.embed.assert_called_once_with(["text one", "text two"], model="voyage-3", input_type="document")

    @patch("app.ingestion.embeddings._get_client")
    def test_generate_query_embedding(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.embed.return_value = MagicMock(embeddings=[[0.5] * 1024])
        mock_get_client.return_value = mock_client

        from app.ingestion.embeddings import generate_query_embedding

        result = generate_query_embedding("search query")

        assert len(result) == 1024
        mock_client.embed.assert_called_once_with(["search query"], model="voyage-3", input_type="query")
```

- [ ] **Step 7: Run embeddings tests**

Run: `cd backend && python -m pytest tests/test_embeddings.py -v`

Expected: PASS

- [ ] **Step 8: Commit**

```bash
git add backend/app/ingestion/chunker.py backend/app/ingestion/embeddings.py backend/tests/test_chunker.py backend/tests/test_embeddings.py
git commit -m "feat: text chunking and Voyage embedding generation

Chunker uses LangChain RecursiveCharacterTextSplitter with configurable
chunk size and overlap. Preserves metadata through the chunking process.

Embeddings module wraps Voyage API client with separate functions for
document embedding (batch) and query embedding (single).
Both use voyage-3 model producing 1024-dim vectors."
```

---

## Task 5: Ingestion Pipeline

**Files:**
- Create: `backend/app/ingestion/pipeline.py`
- Create: `backend/tests/test_pipeline.py`

- [ ] **Step 1: Write failing test for pipeline**

Create `backend/tests/test_pipeline.py`:

```python
import hashlib
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.ingestion.pipeline import ingest_document_bytes


@pytest.mark.asyncio
class TestIngestionPipeline:
    @patch("app.ingestion.pipeline.generate_embeddings")
    async def test_ingest_document_bytes(self, mock_embeddings):
        mock_embeddings.return_value = [[0.1] * 1024]

        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(return_value=MagicMock(scalar_one_or_none=MagicMock(return_value=None)))

        result = await ingest_document_bytes(
            session=mock_session,
            data=b"Test content for ingestion.",
            filename="test.txt",
        )

        assert result is not None
        assert result["filename"] == "test.txt"
        assert result["status"] == "indexed"
        assert result["chunk_count"] >= 1
        mock_embeddings.assert_called_once()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd backend && pip install pytest-asyncio && python -m pytest tests/test_pipeline.py -v`

Expected: FAIL

- [ ] **Step 3: Implement ingestion pipeline**

Create `backend/app/ingestion/pipeline.py`:

```python
import hashlib
import uuid
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.ingestion.chunker import chunk_text
from app.ingestion.embeddings import generate_embeddings
from app.ingestion.parsers.registry import get_parser
from app.models.document import Chunk, Document, DocumentStatus


def _file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _detect_format(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    format_map = {".txt": "txt", ".md": "md", ".pdf": "pdf", ".docx": "docx", ".html": "html", ".htm": "html"}
    return format_map.get(ext, "txt")


async def _check_duplicate(session: AsyncSession, file_hash: str) -> Document | None:
    result = await session.execute(select(Document).where(Document.file_hash == file_hash))
    return result.scalar_one_or_none()


async def ingest_document_bytes(
    session: AsyncSession,
    data: bytes,
    filename: str,
) -> dict:
    file_hash = _file_hash(data)
    extension = Path(filename).suffix.lower()
    fmt = _detect_format(filename)

    existing = await _check_duplicate(session, file_hash)
    if existing:
        return {
            "id": str(existing.id),
            "filename": existing.filename,
            "status": existing.status.value,
            "chunk_count": 0,
            "duplicate": True,
        }

    doc = Document(
        id=uuid.uuid4(),
        filename=filename,
        format=fmt,
        file_hash=file_hash,
        status=DocumentStatus.processing,
    )
    session.add(doc)
    await session.flush()

    try:
        parser = get_parser(extension)
        if parser is None:
            raise ValueError(f"Unsupported file format: {extension}")

        parse_result = parser.parse_bytes(data, filename)

        chunks = chunk_text(
            parse_result.content,
            chunk_size=settings.rag_chunk_size,
            chunk_overlap=settings.rag_chunk_overlap,
            metadata=parse_result.metadata,
        )

        texts = [c["content"] for c in chunks]
        embeddings = generate_embeddings(texts)

        for chunk_data, embedding in zip(chunks, embeddings):
            chunk = Chunk(
                id=uuid.uuid4(),
                document_id=doc.id,
                content=chunk_data["content"],
                embedding=embedding,
                chunk_index=chunk_data["chunk_index"],
                metadata_=chunk_data["metadata"],
            )
            session.add(chunk)

        doc.status = DocumentStatus.indexed
        doc.metadata_ = parse_result.metadata
        await session.commit()

        return {
            "id": str(doc.id),
            "filename": filename,
            "status": "indexed",
            "chunk_count": len(chunks),
            "duplicate": False,
        }

    except Exception as e:
        doc.status = DocumentStatus.failed
        doc.error_message = str(e)
        await session.commit()
        raise


async def ingest_document_file(session: AsyncSession, file_path: Path) -> dict:
    data = file_path.read_bytes()
    return await ingest_document_bytes(session, data, file_path.name)
```

- [ ] **Step 4: Run pipeline test**

Run: `cd backend && python -m pytest tests/test_pipeline.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add backend/app/ingestion/pipeline.py backend/tests/test_pipeline.py
git commit -m "feat: document ingestion pipeline

Orchestrates the full ingestion flow: parse → chunk → embed → store.
Supports both byte uploads and file path ingestion.
Includes SHA-256 deduplication — skips re-ingestion of unchanged files.
Sets document status to 'indexed' on success, 'failed' with error message on failure."
```

---

## Task 6: RAG Retriever and Chain

**Files:**
- Create: `backend/app/rag/__init__.py`
- Create: `backend/app/rag/retriever.py`
- Create: `backend/app/rag/chain.py`
- Create: `backend/tests/test_retriever.py`

- [ ] **Step 1: Create `backend/app/rag/__init__.py`**

Empty file.

- [ ] **Step 2: Write failing test for retriever**

Create `backend/tests/test_retriever.py`:

```python
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.rag.retriever import retrieve_relevant_chunks


@pytest.mark.asyncio
class TestRetriever:
    @patch("app.rag.retriever.generate_query_embedding")
    async def test_retrieve_returns_chunks(self, mock_embed):
        mock_embed.return_value = [0.1] * 1024

        mock_row = MagicMock()
        mock_row.id = "chunk-1"
        mock_row.content = "Relevant content"
        mock_row.document_id = "doc-1"
        mock_row.metadata_ = {"filename": "test.txt"}
        mock_row.distance = 0.15

        mock_result = MagicMock()
        mock_result.all.return_value = [mock_row]

        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(return_value=mock_result)

        chunks = await retrieve_relevant_chunks(mock_session, "test query", top_k=5, threshold=0.7)

        assert len(chunks) == 1
        assert chunks[0]["content"] == "Relevant content"
        assert chunks[0]["score"] == pytest.approx(0.85, abs=0.01)
```

- [ ] **Step 3: Run test to verify it fails**

Run: `cd backend && python -m pytest tests/test_retriever.py -v`

Expected: FAIL

- [ ] **Step 4: Implement retriever**

Create `backend/app/rag/retriever.py`:

```python
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.ingestion.embeddings import generate_query_embedding


async def retrieve_relevant_chunks(
    session: AsyncSession,
    query: str,
    top_k: int | None = None,
    threshold: float | None = None,
) -> list[dict]:
    top_k = top_k or settings.rag_top_k
    threshold = threshold or settings.rag_similarity_threshold

    query_embedding = generate_query_embedding(query)

    sql = text("""
        SELECT c.id, c.content, c.document_id, c.metadata,
               c.embedding <=> :embedding AS distance,
               d.filename
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE d.status = 'indexed'
        ORDER BY c.embedding <=> :embedding
        LIMIT :top_k
    """)

    result = await session.execute(sql, {"embedding": str(query_embedding), "top_k": top_k})
    rows = result.all()

    chunks = []
    for row in rows:
        score = 1 - row.distance  # cosine distance to similarity
        if score >= threshold:
            chunks.append({
                "id": str(row.id),
                "content": row.content,
                "document_id": str(row.document_id),
                "filename": row.filename,
                "metadata": row.metadata,
                "score": score,
            })

    return chunks
```

- [ ] **Step 5: Run retriever test**

Run: `cd backend && python -m pytest tests/test_retriever.py -v`

Expected: PASS

- [ ] **Step 6: Implement RAG chain**

Create `backend/app/rag/chain.py`:

```python
from collections.abc import AsyncGenerator

import anthropic

from app.config import settings

SYSTEM_PROMPT = """You are a helpful assistant for an internal engineering team. You answer questions about technical documentation.

When provided with context from internal documents:
- Use the provided context to answer the question accurately
- Cite your sources by mentioning the document name and section
- If the context is relevant but incomplete, say so and provide what you can

When no context is provided (or context is not relevant):
- Answer from your general knowledge
- Clearly indicate that you're answering from general knowledge, not internal docs
- If you're unsure, say "I don't know" rather than guessing

Be concise, technical, and helpful."""


def _format_context(chunks: list[dict]) -> str:
    if not chunks:
        return ""

    parts = ["Here are relevant excerpts from internal documentation:\n"]
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("filename", "Unknown source")
        parts.append(f"[Source {i}: {source}]\n{chunk['content']}\n")

    return "\n".join(parts)


async def generate_response(
    query: str,
    chunks: list[dict],
    conversation_history: list[dict] | None = None,
) -> AsyncGenerator[str, None]:
    client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)

    context = _format_context(chunks)

    messages = []
    if conversation_history:
        messages.extend(conversation_history)

    user_content = query
    if context:
        user_content = f"{context}\n\nQuestion: {query}"

    messages.append({"role": "user", "content": user_content})

    async with client.messages.stream(
        model="claude-sonnet-4-20250514",
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=messages,
    ) as stream:
        async for text in stream.text_stream:
            yield text


def _build_sources_json(chunks: list[dict]) -> list[dict]:
    return [
        {
            "chunk_id": chunk["id"],
            "filename": chunk.get("filename", "Unknown"),
            "score": chunk["score"],
        }
        for chunk in chunks
    ]
```

- [ ] **Step 7: Commit**

```bash
git add backend/app/rag/ backend/tests/test_retriever.py
git commit -m "feat: RAG retriever and Claude response chain

Retriever performs pgvector cosine similarity search, filters by threshold,
and returns ranked chunks with scores.

Chain formats retrieved context into a prompt for Claude (claude-sonnet-4-20250514)
with streaming support. System prompt instructs Claude to cite sources from
internal docs and clearly indicate when answering from general knowledge."
```

---

## Task 7: Chat Service and API Endpoints

**Files:**
- Create: `backend/app/services/__init__.py`
- Create: `backend/app/services/chat.py`
- Create: `backend/app/api/__init__.py`
- Create: `backend/app/api/chat.py`
- Create: `backend/app/api/documents.py`
- Modify: `backend/app/main.py`

- [ ] **Step 1: Create `backend/app/services/__init__.py` and `backend/app/api/__init__.py`**

Both empty files.

- [ ] **Step 2: Implement chat service**

Create `backend/app/services/chat.py`:

```python
import uuid
from collections.abc import AsyncGenerator

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.conversation import Conversation, Message, MessageRole
from app.rag.chain import generate_response, _build_sources_json
from app.rag.retriever import retrieve_relevant_chunks


async def get_or_create_conversation(session: AsyncSession, conversation_id: str | None = None) -> Conversation:
    if conversation_id:
        result = await session.execute(select(Conversation).where(Conversation.id == conversation_id))
        conversation = result.scalar_one_or_none()
        if conversation:
            return conversation

    conversation = Conversation(id=uuid.uuid4())
    session.add(conversation)
    await session.flush()
    return conversation


async def get_conversation_history(session: AsyncSession, conversation_id: uuid.UUID) -> list[dict]:
    result = await session.execute(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at)
    )
    messages = result.scalars().all()
    return [{"role": msg.role.value, "content": msg.content} for msg in messages]


async def chat_stream(
    session: AsyncSession,
    query: str,
    conversation_id: str | None = None,
) -> AsyncGenerator[dict, None]:
    conversation = await get_or_create_conversation(session, conversation_id)

    # Save user message
    user_msg = Message(
        id=uuid.uuid4(),
        conversation_id=conversation.id,
        role=MessageRole.user,
        content=query,
    )
    session.add(user_msg)
    await session.flush()

    # Retrieve relevant chunks
    chunks = await retrieve_relevant_chunks(session, query)

    # Get conversation history (excluding current message)
    history = await get_conversation_history(session, conversation.id)
    history = history[:-1]  # exclude the message we just added

    # Stream response
    full_response = ""
    yield {"type": "conversation_id", "data": str(conversation.id)}
    yield {"type": "sources", "data": _build_sources_json(chunks) if chunks else []}

    async for token in generate_response(query, chunks, history):
        full_response += token
        yield {"type": "token", "data": token}

    # Save assistant message
    sources_json = _build_sources_json(chunks) if chunks else None
    assistant_msg = Message(
        id=uuid.uuid4(),
        conversation_id=conversation.id,
        role=MessageRole.assistant,
        content=full_response,
        sources=sources_json,
    )
    session.add(assistant_msg)

    # Auto-generate title from first message
    if not conversation.title and len(history) == 0:
        conversation.title = query[:100]

    await session.commit()

    yield {"type": "done", "data": None}


async def list_conversations(session: AsyncSession) -> list[dict]:
    result = await session.execute(
        select(Conversation).order_by(Conversation.updated_at.desc())
    )
    conversations = result.scalars().all()
    return [
        {
            "id": str(c.id),
            "title": c.title or "Untitled",
            "created_at": c.created_at.isoformat(),
            "updated_at": c.updated_at.isoformat(),
        }
        for c in conversations
    ]


async def get_conversation_messages(session: AsyncSession, conversation_id: str) -> list[dict]:
    result = await session.execute(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at)
    )
    messages = result.scalars().all()
    return [
        {
            "id": str(m.id),
            "role": m.role.value,
            "content": m.content,
            "sources": m.sources,
            "created_at": m.created_at.isoformat(),
        }
        for m in messages
    ]
```

- [ ] **Step 3: Implement chat API endpoints**

Create `backend/app/api/chat.py`:

```python
import json

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.services.chat import chat_stream, get_conversation_messages, list_conversations

router = APIRouter(prefix="/chat", tags=["chat"])


class ChatRequest(BaseModel):
    message: str
    conversation_id: str | None = None


@router.post("")
async def chat(request: ChatRequest, session: AsyncSession = Depends(get_db)):
    async def event_stream():
        async for event in chat_stream(session, request.message, request.conversation_id):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.get("/history")
async def get_history(session: AsyncSession = Depends(get_db)):
    conversations = await list_conversations(session)
    return {"conversations": conversations}


@router.get("/history/{conversation_id}")
async def get_messages(conversation_id: str, session: AsyncSession = Depends(get_db)):
    messages = await get_conversation_messages(session, conversation_id)
    return {"messages": messages}
```

- [ ] **Step 4: Implement document API endpoints**

Create `backend/app/api/documents.py`:

```python
import uuid

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.ingestion.pipeline import ingest_document_bytes
from app.models.document import Chunk, Document

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload")
async def upload_document(file: UploadFile, session: AsyncSession = Depends(get_db)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    data = await file.read()
    result = await ingest_document_bytes(session, data, file.filename)
    return result


@router.get("")
async def list_documents(session: AsyncSession = Depends(get_db)):
    result = await session.execute(
        select(
            Document,
            func.count(Chunk.id).label("chunk_count"),
        )
        .outerjoin(Chunk)
        .group_by(Document.id)
        .order_by(Document.created_at.desc())
    )
    rows = result.all()

    return {
        "documents": [
            {
                "id": str(doc.id),
                "filename": doc.filename,
                "format": doc.format,
                "status": doc.status.value,
                "error_message": doc.error_message,
                "chunk_count": chunk_count,
                "created_at": doc.created_at.isoformat(),
                "updated_at": doc.updated_at.isoformat(),
            }
            for doc, chunk_count in rows
        ]
    }


@router.delete("/{document_id}")
async def delete_document(document_id: str, session: AsyncSession = Depends(get_db)):
    result = await session.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    await session.delete(doc)
    await session.commit()
    return {"status": "deleted"}


@router.get("/{document_id}/status")
async def document_status(document_id: str, session: AsyncSession = Depends(get_db)):
    result = await session.execute(
        select(
            Document,
            func.count(Chunk.id).label("chunk_count"),
        )
        .outerjoin(Chunk)
        .where(Document.id == document_id)
        .group_by(Document.id)
    )
    row = result.first()
    if not row:
        raise HTTPException(status_code=404, detail="Document not found")

    doc, chunk_count = row
    return {
        "id": str(doc.id),
        "filename": doc.filename,
        "status": doc.status.value,
        "error_message": doc.error_message,
        "chunk_count": chunk_count,
    }
```

- [ ] **Step 5: Update `backend/app/main.py` to mount routers**

Replace the full content of `backend/app/main.py`:

```python
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.chat import router as chat_router
from app.api.documents import router as documents_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(title="RAG Chatbot API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router)
app.include_router(documents_router)


@app.get("/health")
async def health():
    return {"status": "ok"}
```

- [ ] **Step 6: Verify the backend starts**

Run: `docker compose up --build backend`

Expected: Backend starts without import errors, all endpoints visible at `http://localhost:8000/docs`

- [ ] **Step 7: Commit**

```bash
git add backend/app/services/ backend/app/api/ backend/app/main.py
git commit -m "feat: chat and document API endpoints

Chat API:
- POST /chat — streaming SSE responses with RAG retrieval
- GET /chat/history — list conversations
- GET /chat/history/{id} — get messages for a conversation

Document API:
- POST /documents/upload — upload and ingest files
- GET /documents — list all documents with chunk counts
- DELETE /documents/{id} — remove document and chunks
- GET /documents/{id}/status — check ingestion status

Chat service orchestrates the RAG flow: retrieve chunks, build context,
stream Claude's response, and persist the conversation."
```

---

## Task 8: Directory Watcher

**Files:**
- Create: `backend/app/ingestion/watcher.py`
- Modify: `backend/app/main.py`

- [ ] **Step 1: Implement directory watcher**

Create `backend/app/ingestion/watcher.py`:

```python
import asyncio
import logging
from pathlib import Path

from app.config import settings
from app.database import async_session
from app.ingestion.pipeline import ingest_document_file

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".html", ".htm"}

_processed_files: dict[str, float] = {}


async def _scan_directory(directory: Path) -> None:
    if not directory.exists():
        logger.warning(f"Watch directory does not exist: {directory}")
        return

    for file_path in directory.rglob("*"):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        mtime = file_path.stat().st_mtime
        key = str(file_path)

        if key in _processed_files and _processed_files[key] >= mtime:
            continue

        logger.info(f"Ingesting: {file_path.name}")
        try:
            async with async_session() as session:
                await ingest_document_file(session, file_path)
            _processed_files[key] = mtime
            logger.info(f"Successfully ingested: {file_path.name}")
        except Exception as e:
            logger.error(f"Failed to ingest {file_path.name}: {e}")
            _processed_files[key] = mtime  # don't retry on every scan


async def watch_directory() -> None:
    directory = Path(settings.watch_directory)
    interval = settings.watch_interval
    logger.info(f"Watching directory: {directory} (interval: {interval}s)")

    while True:
        await _scan_directory(directory)
        await asyncio.sleep(interval)
```

- [ ] **Step 2: Update `backend/app/main.py` to start watcher on startup**

Replace `backend/app/main.py`:

```python
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.chat import router as chat_router
from app.api.documents import router as documents_router
from app.ingestion.watcher import watch_directory


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(watch_directory())
    yield
    task.cancel()


app = FastAPI(title="RAG Chatbot API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router)
app.include_router(documents_router)


@app.get("/health")
async def health():
    return {"status": "ok"}
```

- [ ] **Step 3: Commit**

```bash
git add backend/app/ingestion/watcher.py backend/app/main.py
git commit -m "feat: directory watcher for auto-ingesting documents

Background task polls a configured directory for new/modified files.
Tracks modification times to avoid re-processing unchanged files.
Supports all document formats (txt, md, pdf, docx, html).
Starts automatically on FastAPI startup, configurable interval via WATCH_INTERVAL."
```

---

## Task 9: Next.js Frontend Scaffolding

**Files:**
- Create: `frontend/` (via create-next-app)
- Create: `frontend/src/lib/types.ts`
- Create: `frontend/src/lib/api.ts`
- Create: `frontend/Dockerfile`

- [ ] **Step 1: Scaffold Next.js project**

Run:
```bash
cd /Users/freekvandenbosch/projects/rag-chatbot
npx create-next-app@latest frontend --typescript --tailwind --eslint --app --src-dir --import-alias "@/*" --no-turbopack --use-npm
```

Accept defaults when prompted.

- [ ] **Step 2: Create `frontend/src/lib/types.ts`**

```typescript
export interface Conversation {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources: Source[] | null;
  created_at: string;
}

export interface Source {
  chunk_id: string;
  filename: string;
  score: number;
}

export interface DocumentInfo {
  id: string;
  filename: string;
  format: string;
  status: "processing" | "indexed" | "failed";
  error_message: string | null;
  chunk_count: number;
  created_at: string;
  updated_at: string;
}

export interface ChatStreamEvent {
  type: "conversation_id" | "sources" | "token" | "done";
  data: string | Source[] | null;
}
```

- [ ] **Step 3: Create `frontend/src/lib/api.ts`**

```typescript
const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export async function fetchConversations() {
  const res = await fetch(`${API_BASE}/chat/history`);
  return res.json();
}

export async function fetchMessages(conversationId: string) {
  const res = await fetch(`${API_BASE}/chat/history/${conversationId}`);
  return res.json();
}

export async function sendMessage(
  message: string,
  conversationId: string | null,
  onEvent: (event: { type: string; data: unknown }) => void
) {
  const res = await fetch(`${API_BASE}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, conversation_id: conversationId }),
  });

  const reader = res.body?.getReader();
  const decoder = new TextDecoder();

  if (!reader) throw new Error("No response body");

  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n\n");
    buffer = lines.pop() || "";

    for (const line of lines) {
      if (line.startsWith("data: ")) {
        const event = JSON.parse(line.slice(6));
        onEvent(event);
      }
    }
  }
}

export async function fetchDocuments() {
  const res = await fetch(`${API_BASE}/documents`);
  return res.json();
}

export async function uploadDocument(file: File) {
  const formData = new FormData();
  formData.append("file", file);
  const res = await fetch(`${API_BASE}/documents/upload`, {
    method: "POST",
    body: formData,
  });
  return res.json();
}

export async function deleteDocument(documentId: string) {
  const res = await fetch(`${API_BASE}/documents/${documentId}`, {
    method: "DELETE",
  });
  return res.json();
}
```

- [ ] **Step 4: Create `frontend/Dockerfile`**

```dockerfile
FROM node:20-alpine

WORKDIR /app

COPY package*.json ./
RUN npm ci

COPY . .

ENV NEXT_PUBLIC_API_URL=http://localhost:8000

CMD ["npm", "run", "dev"]
```

- [ ] **Step 5: Add frontend to `docker-compose.yml`**

Add to the services section in `docker-compose.yml`:

```yaml
  frontend:
    build: ./frontend
    ports:
      - "3000:3000"
    depends_on:
      - backend
    volumes:
      - ./frontend/src:/app/src
    environment:
      - NEXT_PUBLIC_API_URL=http://localhost:8000
```

- [ ] **Step 6: Verify frontend starts**

Run: `cd frontend && npm run dev`

Expected: Next.js starts at `http://localhost:3000`

- [ ] **Step 7: Commit**

```bash
git add frontend/ docker-compose.yml
git commit -m "feat: Next.js frontend scaffolding with API client

Set up Next.js 14 with TypeScript, Tailwind CSS, and App Router.
API client module handles all backend communication including
SSE streaming for chat responses.
TypeScript types defined for all API data structures.
Added frontend service to Docker Compose."
```

---

## Task 10: Chat UI Components

**Files:**
- Create: `frontend/src/components/chat/ChatSidebar.tsx`
- Create: `frontend/src/components/chat/ChatInput.tsx`
- Create: `frontend/src/components/chat/MessageBubble.tsx`
- Create: `frontend/src/components/chat/SourceCitation.tsx`
- Create: `frontend/src/components/chat/ChatArea.tsx`
- Modify: `frontend/src/app/page.tsx`
- Modify: `frontend/src/app/layout.tsx`

- [ ] **Step 1: Create `frontend/src/components/chat/SourceCitation.tsx`**

```tsx
"use client";

import { useState } from "react";
import { Source } from "@/lib/types";

export default function SourceCitation({ sources }: { sources: Source[] }) {
  const [expanded, setExpanded] = useState(false);

  if (!sources || sources.length === 0) return null;

  return (
    <div className="mt-2">
      <button
        onClick={() => setExpanded(!expanded)}
        className="text-sm text-blue-600 dark:text-blue-400 hover:underline"
      >
        {expanded ? "Hide" : "Show"} {sources.length} source{sources.length > 1 ? "s" : ""}
      </button>
      {expanded && (
        <ul className="mt-1 space-y-1">
          {sources.map((source, i) => (
            <li key={i} className="text-xs text-gray-500 dark:text-gray-400 bg-gray-100 dark:bg-gray-800 rounded px-2 py-1">
              📄 {source.filename} (relevance: {(source.score * 100).toFixed(0)}%)
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
```

- [ ] **Step 2: Create `frontend/src/components/chat/MessageBubble.tsx`**

```tsx
import { Message } from "@/lib/types";
import SourceCitation from "./SourceCitation";

export default function MessageBubble({ message }: { message: Message }) {
  const isUser = message.role === "user";

  return (
    <div className={`flex ${isUser ? "justify-end" : "justify-start"} mb-4`}>
      <div
        className={`max-w-[80%] rounded-lg px-4 py-3 ${
          isUser
            ? "bg-blue-600 text-white"
            : "bg-gray-100 dark:bg-gray-800 text-gray-900 dark:text-gray-100"
        }`}
      >
        <p className="whitespace-pre-wrap">{message.content}</p>
        {!isUser && message.sources && <SourceCitation sources={message.sources} />}
      </div>
    </div>
  );
}
```

- [ ] **Step 3: Create `frontend/src/components/chat/ChatInput.tsx`**

```tsx
"use client";

import { useState, useRef } from "react";

interface ChatInputProps {
  onSend: (message: string) => void;
  disabled: boolean;
}

export default function ChatInput({ onSend, disabled }: ChatInputProps) {
  const [input, setInput] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (input.trim() && !disabled) {
      onSend(input.trim());
      setInput("");
      if (textareaRef.current) {
        textareaRef.current.style.height = "auto";
      }
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  };

  return (
    <form onSubmit={handleSubmit} className="border-t dark:border-gray-700 p-4">
      <div className="flex gap-2">
        <textarea
          ref={textareaRef}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask a question..."
          disabled={disabled}
          rows={1}
          className="flex-1 resize-none rounded-lg border dark:border-gray-600 bg-white dark:bg-gray-800 px-4 py-2 focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:opacity-50"
        />
        <button
          type="submit"
          disabled={disabled || !input.trim()}
          className="rounded-lg bg-blue-600 px-6 py-2 text-white hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed"
        >
          Send
        </button>
      </div>
    </form>
  );
}
```

- [ ] **Step 4: Create `frontend/src/components/chat/ChatSidebar.tsx`**

```tsx
"use client";

import { Conversation } from "@/lib/types";

interface ChatSidebarProps {
  conversations: Conversation[];
  activeId: string | null;
  onSelect: (id: string) => void;
  onNew: () => void;
}

export default function ChatSidebar({ conversations, activeId, onSelect, onNew }: ChatSidebarProps) {
  return (
    <div className="w-64 border-r dark:border-gray-700 bg-gray-50 dark:bg-gray-900 flex flex-col h-full">
      <div className="p-4">
        <button
          onClick={onNew}
          className="w-full rounded-lg border dark:border-gray-600 px-4 py-2 text-sm hover:bg-gray-100 dark:hover:bg-gray-800"
        >
          + New Chat
        </button>
      </div>
      <div className="flex-1 overflow-y-auto">
        {conversations.map((conv) => (
          <button
            key={conv.id}
            onClick={() => onSelect(conv.id)}
            className={`w-full text-left px-4 py-3 text-sm truncate hover:bg-gray-100 dark:hover:bg-gray-800 ${
              activeId === conv.id ? "bg-gray-200 dark:bg-gray-700" : ""
            }`}
          >
            {conv.title}
          </button>
        ))}
      </div>
    </div>
  );
}
```

- [ ] **Step 5: Create `frontend/src/components/chat/ChatArea.tsx`**

```tsx
"use client";

import { useEffect, useRef } from "react";
import { Message, Source } from "@/lib/types";
import MessageBubble from "./MessageBubble";

interface ChatAreaProps {
  messages: Message[];
  streamingContent: string;
  streamingSources: Source[];
}

export default function ChatArea({ messages, streamingContent, streamingSources }: ChatAreaProps) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streamingContent]);

  return (
    <div className="flex-1 overflow-y-auto p-6">
      {messages.length === 0 && !streamingContent && (
        <div className="flex h-full items-center justify-center text-gray-400">
          <p>Ask a question about your documentation</p>
        </div>
      )}
      {messages.map((msg) => (
        <MessageBubble key={msg.id} message={msg} />
      ))}
      {streamingContent && (
        <MessageBubble
          message={{
            id: "streaming",
            role: "assistant",
            content: streamingContent,
            sources: streamingSources.length > 0 ? streamingSources : null,
            created_at: new Date().toISOString(),
          }}
        />
      )}
      <div ref={bottomRef} />
    </div>
  );
}
```

- [ ] **Step 6: Update `frontend/src/app/page.tsx`**

```tsx
"use client";

import { useEffect, useState, useCallback } from "react";
import ChatSidebar from "@/components/chat/ChatSidebar";
import ChatArea from "@/components/chat/ChatArea";
import ChatInput from "@/components/chat/ChatInput";
import { Conversation, Message, Source } from "@/lib/types";
import { fetchConversations, fetchMessages, sendMessage } from "@/lib/api";

export default function Home() {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [streamingContent, setStreamingContent] = useState("");
  const [streamingSources, setStreamingSources] = useState<Source[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);

  const loadConversations = useCallback(async () => {
    const data = await fetchConversations();
    setConversations(data.conversations);
  }, []);

  useEffect(() => {
    loadConversations();
  }, [loadConversations]);

  const handleSelectConversation = async (id: string) => {
    setActiveConversationId(id);
    const data = await fetchMessages(id);
    setMessages(data.messages);
  };

  const handleNewChat = () => {
    setActiveConversationId(null);
    setMessages([]);
  };

  const handleSend = async (message: string) => {
    const userMessage: Message = {
      id: `temp-${Date.now()}`,
      role: "user",
      content: message,
      sources: null,
      created_at: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, userMessage]);
    setIsStreaming(true);
    setStreamingContent("");
    setStreamingSources([]);

    let newConversationId = activeConversationId;

    await sendMessage(message, activeConversationId, (event) => {
      switch (event.type) {
        case "conversation_id":
          newConversationId = event.data as string;
          setActiveConversationId(newConversationId);
          break;
        case "sources":
          setStreamingSources(event.data as Source[]);
          break;
        case "token":
          setStreamingContent((prev) => prev + (event.data as string));
          break;
        case "done":
          break;
      }
    });

    // After streaming is done, reload messages and conversations
    if (newConversationId) {
      const data = await fetchMessages(newConversationId);
      setMessages(data.messages);
    }
    setStreamingContent("");
    setStreamingSources([]);
    setIsStreaming(false);
    loadConversations();
  };

  return (
    <div className="flex h-screen">
      <ChatSidebar
        conversations={conversations}
        activeId={activeConversationId}
        onSelect={handleSelectConversation}
        onNew={handleNewChat}
      />
      <div className="flex flex-1 flex-col">
        <ChatArea
          messages={messages}
          streamingContent={streamingContent}
          streamingSources={streamingSources}
        />
        <ChatInput onSend={handleSend} disabled={isStreaming} />
      </div>
    </div>
  );
}
```

- [ ] **Step 7: Update `frontend/src/app/layout.tsx`**

```tsx
import type { Metadata } from "next";
import { Inter } from "next/font/google";
import "./globals.css";

const inter = Inter({ subsets: ["latin"] });

export const metadata: Metadata = {
  title: "RAG Chatbot",
  description: "Internal documentation chatbot",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className={`${inter.className} bg-white dark:bg-gray-900 text-gray-900 dark:text-gray-100`}>
        {children}
      </body>
    </html>
  );
}
```

- [ ] **Step 8: Verify the chat UI renders**

Run: `cd frontend && npm run dev`

Open `http://localhost:3000`. Expected: sidebar with "+ New Chat" button, empty chat area with placeholder text, input field at bottom.

- [ ] **Step 9: Commit**

```bash
git add frontend/src/
git commit -m "feat: chat UI with streaming support and conversation sidebar

Components:
- ChatSidebar: conversation list with new chat button
- ChatArea: message display with auto-scroll
- MessageBubble: user/assistant message styling
- SourceCitation: expandable source references
- ChatInput: textarea with Enter to send, Shift+Enter for newline

Main page orchestrates state: conversation selection, message loading,
streaming token display, and conversation refresh after completion."
```

---

## Task 11: Documents Page

**Files:**
- Create: `frontend/src/components/documents/UploadArea.tsx`
- Create: `frontend/src/components/documents/DocumentTable.tsx`
- Create: `frontend/src/app/documents/page.tsx`
- Modify: `frontend/src/components/chat/ChatSidebar.tsx` (add nav link)

- [ ] **Step 1: Create `frontend/src/components/documents/UploadArea.tsx`**

```tsx
"use client";

import { useCallback, useState } from "react";
import { uploadDocument } from "@/lib/api";

interface UploadAreaProps {
  onUploadComplete: () => void;
}

export default function UploadArea({ onUploadComplete }: UploadAreaProps) {
  const [isDragging, setIsDragging] = useState(false);
  const [uploading, setUploading] = useState(false);

  const handleFiles = useCallback(
    async (files: FileList) => {
      setUploading(true);
      for (const file of Array.from(files)) {
        await uploadDocument(file);
      }
      setUploading(false);
      onUploadComplete();
    },
    [onUploadComplete]
  );

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files.length > 0) {
      handleFiles(e.dataTransfer.files);
    }
  };

  return (
    <div
      onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={handleDrop}
      className={`border-2 border-dashed rounded-lg p-8 text-center transition-colors ${
        isDragging
          ? "border-blue-500 bg-blue-50 dark:bg-blue-900/20"
          : "border-gray-300 dark:border-gray-600"
      }`}
    >
      {uploading ? (
        <p className="text-gray-500">Uploading...</p>
      ) : (
        <>
          <p className="text-gray-500 mb-2">Drag & drop files here</p>
          <p className="text-sm text-gray-400">PDF, Markdown, DOCX, HTML, TXT</p>
          <label className="mt-4 inline-block cursor-pointer rounded-lg bg-blue-600 px-4 py-2 text-sm text-white hover:bg-blue-700">
            Browse files
            <input
              type="file"
              multiple
              accept=".pdf,.md,.docx,.html,.htm,.txt"
              className="hidden"
              onChange={(e) => e.target.files && handleFiles(e.target.files)}
            />
          </label>
        </>
      )}
    </div>
  );
}
```

- [ ] **Step 2: Create `frontend/src/components/documents/DocumentTable.tsx`**

```tsx
"use client";

import { DocumentInfo } from "@/lib/types";
import { deleteDocument } from "@/lib/api";

interface DocumentTableProps {
  documents: DocumentInfo[];
  onRefresh: () => void;
}

const STATUS_DISPLAY = {
  processing: { label: "Processing", className: "text-yellow-600" },
  indexed: { label: "Indexed", className: "text-green-600" },
  failed: { label: "Failed", className: "text-red-600" },
};

export default function DocumentTable({ documents, onRefresh }: DocumentTableProps) {
  const handleDelete = async (id: string) => {
    await deleteDocument(id);
    onRefresh();
  };

  if (documents.length === 0) {
    return <p className="text-gray-400 text-center py-8">No documents uploaded yet.</p>;
  }

  return (
    <table className="w-full text-sm">
      <thead>
        <tr className="border-b dark:border-gray-700 text-left text-gray-500">
          <th className="pb-2 font-medium">Name</th>
          <th className="pb-2 font-medium">Format</th>
          <th className="pb-2 font-medium">Status</th>
          <th className="pb-2 font-medium">Chunks</th>
          <th className="pb-2 font-medium">Date</th>
          <th className="pb-2 font-medium"></th>
        </tr>
      </thead>
      <tbody>
        {documents.map((doc) => {
          const status = STATUS_DISPLAY[doc.status];
          return (
            <tr key={doc.id} className="border-b dark:border-gray-800">
              <td className="py-3">{doc.filename}</td>
              <td className="py-3 uppercase">{doc.format}</td>
              <td className={`py-3 ${status.className}`}>{status.label}</td>
              <td className="py-3">{doc.chunk_count}</td>
              <td className="py-3">{new Date(doc.created_at).toLocaleDateString()}</td>
              <td className="py-3">
                <button
                  onClick={() => handleDelete(doc.id)}
                  className="text-red-500 hover:text-red-700 text-xs"
                >
                  Delete
                </button>
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
```

- [ ] **Step 3: Create `frontend/src/app/documents/page.tsx`**

```tsx
"use client";

import { useEffect, useState, useCallback } from "react";
import Link from "next/link";
import UploadArea from "@/components/documents/UploadArea";
import DocumentTable from "@/components/documents/DocumentTable";
import { DocumentInfo } from "@/lib/types";
import { fetchDocuments } from "@/lib/api";

export default function DocumentsPage() {
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);

  const loadDocuments = useCallback(async () => {
    const data = await fetchDocuments();
    setDocuments(data.documents);
  }, []);

  useEffect(() => {
    loadDocuments();
  }, [loadDocuments]);

  return (
    <div className="max-w-4xl mx-auto p-8">
      <div className="flex items-center justify-between mb-8">
        <h1 className="text-2xl font-bold">Documents</h1>
        <Link href="/" className="text-blue-600 hover:underline text-sm">
          Back to Chat
        </Link>
      </div>
      <UploadArea onUploadComplete={loadDocuments} />
      <div className="mt-8">
        <DocumentTable documents={documents} onRefresh={loadDocuments} />
      </div>
    </div>
  );
}
```

- [ ] **Step 4: Add navigation link to ChatSidebar**

Update `frontend/src/components/chat/ChatSidebar.tsx` — add a link at the bottom of the sidebar:

```tsx
"use client";

import Link from "next/link";
import { Conversation } from "@/lib/types";

interface ChatSidebarProps {
  conversations: Conversation[];
  activeId: string | null;
  onSelect: (id: string) => void;
  onNew: () => void;
}

export default function ChatSidebar({ conversations, activeId, onSelect, onNew }: ChatSidebarProps) {
  return (
    <div className="w-64 border-r dark:border-gray-700 bg-gray-50 dark:bg-gray-900 flex flex-col h-full">
      <div className="p-4">
        <button
          onClick={onNew}
          className="w-full rounded-lg border dark:border-gray-600 px-4 py-2 text-sm hover:bg-gray-100 dark:hover:bg-gray-800"
        >
          + New Chat
        </button>
      </div>
      <div className="flex-1 overflow-y-auto">
        {conversations.map((conv) => (
          <button
            key={conv.id}
            onClick={() => onSelect(conv.id)}
            className={`w-full text-left px-4 py-3 text-sm truncate hover:bg-gray-100 dark:hover:bg-gray-800 ${
              activeId === conv.id ? "bg-gray-200 dark:bg-gray-700" : ""
            }`}
          >
            {conv.title}
          </button>
        ))}
      </div>
      <div className="border-t dark:border-gray-700 p-4">
        <Link href="/documents" className="text-sm text-gray-500 hover:text-gray-700 dark:hover:text-gray-300">
          Manage Documents
        </Link>
      </div>
    </div>
  );
}
```

- [ ] **Step 5: Verify documents page**

Open `http://localhost:3000/documents`. Expected: upload area with drag & drop, empty document table, "Back to Chat" link.

- [ ] **Step 6: Commit**

```bash
git add frontend/src/
git commit -m "feat: document management page with upload and table

Documents page at /documents with:
- Drag & drop upload area supporting all formats
- Document table showing name, format, status, chunk count, date
- Delete button per document
- Navigation between chat and documents pages"
```

---

## Task 12: Dark/Light Mode Toggle

**Files:**
- Create: `frontend/src/components/ThemeToggle.tsx`
- Modify: `frontend/src/app/layout.tsx`
- Modify: `frontend/tailwind.config.ts`

- [ ] **Step 1: Update `frontend/tailwind.config.ts` to support dark mode**

```typescript
import type { Config } from "tailwindcss";

const config: Config = {
  darkMode: "class",
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {},
  },
  plugins: [],
};

export default config;
```

- [ ] **Step 2: Create `frontend/src/components/ThemeToggle.tsx`**

```tsx
"use client";

import { useEffect, useState } from "react";

export default function ThemeToggle() {
  const [dark, setDark] = useState(false);

  useEffect(() => {
    const stored = localStorage.getItem("theme");
    const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    const isDark = stored === "dark" || (!stored && prefersDark);
    setDark(isDark);
    document.documentElement.classList.toggle("dark", isDark);
  }, []);

  const toggle = () => {
    const newDark = !dark;
    setDark(newDark);
    document.documentElement.classList.toggle("dark", newDark);
    localStorage.setItem("theme", newDark ? "dark" : "light");
  };

  return (
    <button
      onClick={toggle}
      className="rounded-lg p-2 text-sm hover:bg-gray-200 dark:hover:bg-gray-700"
      aria-label="Toggle theme"
    >
      {dark ? "Light" : "Dark"}
    </button>
  );
}
```

- [ ] **Step 3: Add ThemeToggle to layout**

Update `frontend/src/app/layout.tsx`:

```tsx
import type { Metadata } from "next";
import { Inter } from "next/font/google";
import ThemeToggle from "@/components/ThemeToggle";
import "./globals.css";

const inter = Inter({ subsets: ["latin"] });

export const metadata: Metadata = {
  title: "RAG Chatbot",
  description: "Internal documentation chatbot",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body className={`${inter.className} bg-white dark:bg-gray-900 text-gray-900 dark:text-gray-100`}>
        <div className="fixed top-2 right-2 z-50">
          <ThemeToggle />
        </div>
        {children}
      </body>
    </html>
  );
}
```

- [ ] **Step 4: Verify dark/light toggle**

Open `http://localhost:3000`, click the theme toggle. Expected: colors switch between light and dark mode, persists on refresh.

- [ ] **Step 5: Commit**

```bash
git add frontend/src/ frontend/tailwind.config.ts
git commit -m "feat: dark/light mode toggle

Theme toggle in top-right corner persists preference to localStorage.
Falls back to system preference on first visit.
All components already use dark: variants for full support."
```

---

## Task 13: End-to-End Integration Test

**Files:**
- No new files — manual verification

- [ ] **Step 1: Start all services**

Run: `docker compose up --build`

Expected: PostgreSQL, backend, and frontend all start without errors.

- [ ] **Step 2: Run database migration**

Run: `cd backend && alembic upgrade head`

Expected: All tables created successfully.

- [ ] **Step 3: Upload a test document**

Open `http://localhost:3000/documents`. Upload a small `.txt` or `.md` file. Expected: document appears in the table with status "Indexed".

- [ ] **Step 4: Ask a question about the document**

Go to `http://localhost:3000`. Type a question related to the uploaded document content. Expected: streaming response appears with source citations referencing the uploaded document.

- [ ] **Step 5: Ask a general knowledge question**

Ask something unrelated to your documents (e.g., "What is Python?"). Expected: Claude answers from general knowledge without source citations.

- [ ] **Step 6: Verify conversation history**

Click on the conversation in the sidebar. Expected: previous messages load correctly.

- [ ] **Step 7: Commit any fixes**

If any issues were found and fixed during testing:

```bash
git add -A
git commit -m "fix: integration fixes from end-to-end testing

[describe what was fixed]"
```

---

## Task 14: README

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write README**

Create `README.md`:

```markdown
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
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: add README with setup instructions and architecture overview"
```
