from islamic_agentic_rag.persistence.models.base import Base
from uuid import uuid4
from sqlalchemy import func, DateTime, String, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column
from datetime import datetime


class Conversation(Base):
    __tablename__ = 'conversations'

    id : Mapped[int] = mapped_column(primary_key=True)

    user_id : Mapped[int] = mapped_column(ForeignKey("users.id" , ondelete='CASCADE') , nullable=True,index=True)

    title : Mapped[str | None] = mapped_column(String(255),nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now()
    )