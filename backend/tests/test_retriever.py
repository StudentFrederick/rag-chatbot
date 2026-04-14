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
        mock_row.metadata = {"filename": "test.txt"}
        mock_row.distance = 0.15
        mock_row.filename = "test.txt"

        mock_result = MagicMock()
        mock_result.all.return_value = [mock_row]

        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(return_value=mock_result)

        chunks = await retrieve_relevant_chunks(mock_session, "test query", top_k=5, threshold=0.7)

        assert len(chunks) == 1
        assert chunks[0]["content"] == "Relevant content"
        assert chunks[0]["score"] == pytest.approx(0.85, abs=0.01)
