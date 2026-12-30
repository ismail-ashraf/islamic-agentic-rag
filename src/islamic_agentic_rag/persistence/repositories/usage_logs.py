from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from islamic_agentic_rag.persistence.models.usage_logs import UsageLog


class UsageLogRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create_log(
        self,
        user_id: int,
        conversation_id: int,
        stage: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int | None = None,
    ) -> UsageLog:
        computed_total = (
            prompt_tokens + completion_tokens
            if total_tokens is None
            else total_tokens
        )

        log = UsageLog(
            user_id=user_id,
            conversation_id=conversation_id,
            stage=stage,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=computed_total,
        )

        self.session.add(log)

        await self.session.commit()
        await self.session.refresh(log)

        return log

    async def bulk_create_logs(
        self,
        user_id: int,
        conversation_id: int,
        usage_records: list[dict],
    ) -> list[UsageLog]:
        logs = [
            UsageLog(
                user_id=user_id,
                conversation_id=conversation_id,
                stage=record["stage"],
                model=record["model"],
                prompt_tokens=int(record.get("prompt_tokens", 0)),
                completion_tokens=int(record.get("completion_tokens", 0)),
                total_tokens=int(
                    record.get(
                        "total_tokens",
                        int(record.get("prompt_tokens", 0))
                        + int(record.get("completion_tokens", 0)),
                    )
                ),
            )
            for record in usage_records
        ]

        self.session.add_all(logs)

        await self.session.commit()
        for log in logs:
            await self.session.refresh(log)

        return logs

    async def sum_tokens_by_conversation(self, conversation_id: int) -> int:
        query = select(func.coalesce(func.sum(UsageLog.total_tokens), 0)).where(
            UsageLog.conversation_id == conversation_id
        )

        result = await self.session.execute(query)

        return int(result.scalar_one())