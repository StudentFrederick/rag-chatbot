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
