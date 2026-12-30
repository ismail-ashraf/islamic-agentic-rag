from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from islamic_agentic_rag.persistence.models.messages import Message


class MessageRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        sources_json: list[dict] | None = None,
    ) -> Message:
        message = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            sources_json=sources_json,
        )

        self.session.add(message)

        await self.session.commit()
        await self.session.refresh(message)

        return message

    async def list_messages(
        self,
        conversation_id: int,
        limit: int | None = None,
    ) -> list[Message]:
        query = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.asc(), Message.id.asc())
        )
        if limit is not None:
            query = query.limit(limit)

        result = await self.session.execute(query)

        return list(result.scalars().all())