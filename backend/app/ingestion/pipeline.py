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


async def _check_duplicate(session: AsyncSession, file_hash: str):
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
