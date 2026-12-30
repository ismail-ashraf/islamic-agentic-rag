from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
import json
from islamic_agentic_rag.persistence.database import get_session
from islamic_agentic_rag.persistence.repositories.conversation import ConversationRepository
from islamic_agentic_rag.persistence.repositories.message import MessageRepository
from islamic_agentic_rag.persistence.repositories.usage_logs import UsageLogRepository
from islamic_agentic_rag.auth.dependencies import get_current_user
from pydantic import BaseModel,Field


router = APIRouter()


class ChatMessageRequest(BaseModel):
    message: str = Field(min_length=1)


async def get_owned_conversation(
    chat_id: int,
    user_id: int,
    session: AsyncSession,
):
    repository = ConversationRepository(session=session)

    conversation = await repository.get_chat(chat_id=chat_id,user_id=user_id)

    if conversation is None or conversation.user_id != user_id:
        raise HTTPException(
            status_code=404,
            detail="Chat not found"
        )

    return conversation


@router.post("/chats")
async def create_chat(
    user_id: int = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    repository = ConversationRepository(session=session)

    conversation = await repository.create_chat(user_id=user_id)

    return {
        "chat_id": conversation.id
    }


@router.get("/chats/{chat_id}")
async def get_chat(
    chat_id: int,
    user_id: int = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    conversation = await get_owned_conversation(
        chat_id=chat_id,
        user_id=user_id,
        session=session,
    )

    return {
        "chat_id": conversation.id,
        "title": conversation.title,
        "created_at": conversation.created_at
    }


# Agent without streaming
@router.post("/chats/{chat_id}/run")
async def send_messages_run(
    chat_id: int,
    body: ChatMessageRequest,
    request: Request,
    user_id: int = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    conversation = await get_owned_conversation(
        chat_id=chat_id,
        user_id=user_id,
        session=session,
    )

    msg_repo = MessageRepository(session=session)
    usage_repo = UsageLogRepository(session=session)

    await msg_repo.create_message(
        conversation_id=conversation.id,
        role="user",
        content=body.message,
    )

    kernel = request.app.state.kernel
    context = {
        **request.app.state.context,
        "user_id": user_id,
        "conversation_id": conversation.id,
    }
    state_input = {
        "messages": [HumanMessage(content=body.message)],
        "current_question": body.message,
    }

    result = await kernel.run(
        input_state=state_input,
        context=context,
    )

    answer = result.get("answer")
    if not answer and result.get("messages"):
        last_msg = result["messages"][-1]
        answer = getattr(last_msg, "content", None) or (
            last_msg.get("content") if isinstance(last_msg, dict) else ""
        )
    answer = (answer or "").strip()

    sources = result.get("sources")

    await msg_repo.create_message(
        conversation_id=conversation.id,
        role="assistant",
        content=answer,
        sources_json=sources,
    )

    usage_records = result.get("usage_record") or []
    if usage_records:
        await usage_repo.bulk_create_logs(
            user_id=user_id,
            conversation_id=conversation.id,
            usage_records=usage_records,
        )

    return {
        "chat_id": conversation.id,
        "answer": answer,
        "sources": sources,
    }