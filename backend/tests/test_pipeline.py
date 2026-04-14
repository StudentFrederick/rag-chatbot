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
