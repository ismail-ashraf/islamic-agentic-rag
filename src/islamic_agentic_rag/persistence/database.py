from islamic_agentic_rag.config.configrations import settings
from sqlalchemy.ext.asyncio import async_sessionmaker,create_async_engine,AsyncSession
from collections.abc import AsyncGenerator


DATABASE_URL = settings.DB_URL


engine = create_async_engine(
    DATABASE_URL,
    echo=False
)

SessionLocal = async_sessionmaker(
    bind=engine,
    expire_on_commit=False
)


async def get_session()->AsyncGenerator[AsyncSession,None]:
    async with SessionLocal() as session:
        yield session

