from islamic_agentic_rag.persistence.models.base import Base
from sqlalchemy.orm import Mapped,mapped_column
from sqlalchemy import String
from passlib.context import CryptContext


pwd_context = CryptContext(
    schemes=["argon2"],
    argon2__type="id",
    argon2__memory_cost=65536,        # 64 MiB (OWASP 2026)
    argon2__time_cost=3,              # iterations
    argon2__parallelism=4,            # threads
)


class Users(Base):
    __tablename__ = 'users'

    id : Mapped[int] = mapped_column(primary_key=True)

    username : Mapped[str] = mapped_column(String(50) , nullable=False , unique=True)

    password_hash : Mapped[str] = mapped_column(String(255) , nullable=False)

    def set_password(self, password: str):
        """Hashes the password and stores it in the model."""
        self.password_hash = pwd_context.hash(password)

    def check_password(self, password: str) -> bool:
        """Verifies the password against the stored hash."""
        return pwd_context.verify(password , self.password_hash)
