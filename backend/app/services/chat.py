import uuid
from collections.abc import AsyncGenerator

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.conversation import Conversation, Message, MessageRole
from app.rag.chain import generate_response, _build_sources_json
from app.rag.retriever import retrieve_relevant_chunks


async def get_or_create_conversation(session: AsyncSession, conversation_id=None):
    if conversation_id:
        result = await session.execute(select(Conversation).where(Conversation.id == conversation_id))
        conversation = result.scalar_one_or_none()
        if conversation:
            return conversation

    conversation = Conversation(id=uuid.uuid4())
    session.add(conversation)
    await session.flush()
    return conversation


async def get_conversation_history(session: AsyncSession, conversation_id):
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
    conversation_id=None,
):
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


async def list_conversations(session: AsyncSession):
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


async def get_conversation_messages(session: AsyncSession, conversation_id: str):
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
