from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from islamic_agentic_rag.persistence.models.conversations import Conversation


class ConversationRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create_chat(self, user_id: int) -> Conversation:
        conversation = Conversation(
            user_id=user_id
        )

        self.session.add(conversation)

        await self.session.commit()
        await self.session.refresh(conversation)

        return conversation

    async def get_chat(
        self,
        chat_id: int,
        user_id: int,
    ) -> Conversation | None:
        query = select(Conversation).where(
            Conversation.id == chat_id,
            Conversation.user_id == user_id,
        )

        result = await self.session.execute(query)

        return result.scalar_one_or_none()