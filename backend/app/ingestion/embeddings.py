from typing import Optional

from voyageai import Client as VoyageClient

from app.config import settings

_client: Optional[VoyageClient] = None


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
