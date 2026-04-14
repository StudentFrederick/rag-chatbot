from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.ingestion.embeddings import generate_query_embedding


async def retrieve_relevant_chunks(
    session: AsyncSession,
    query: str,
    top_k: int = None,
    threshold: float = None,
) -> list:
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
