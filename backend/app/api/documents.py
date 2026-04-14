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
