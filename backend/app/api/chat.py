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
    conversation_id: str = None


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
