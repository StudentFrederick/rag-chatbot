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


def _format_context(chunks: list) -> str:
    if not chunks:
        return ""

    parts = ["Here are relevant excerpts from internal documentation:\n"]
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("filename", "Unknown source")
        parts.append(f"[Source {i}: {source}]\n{chunk['content']}\n")

    return "\n".join(parts)


async def generate_response(
    query: str,
    chunks: list,
    conversation_history: list = None,
) -> AsyncGenerator:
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


def _build_sources_json(chunks: list) -> list:
    return [
        {
            "chunk_id": chunk["id"],
            "filename": chunk.get("filename", "Unknown"),
            "score": chunk["score"],
        }
        for chunk in chunks
    ]
