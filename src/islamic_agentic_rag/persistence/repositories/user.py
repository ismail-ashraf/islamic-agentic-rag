from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from islamic_agentic_rag.persistence.models.users import Users



class UserRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create_user(
        self,
        username: str,
        password: str
    ) -> Users:
        user = Users(username=username)
        user.set_password(password)

        self.session.add(user)

        await self.session.commit()
        await self.session.refresh(user)

        return user

    async def get_user_by_username(
        self,
        username: str
    ) -> Users | None:
        query = select(Users).where(
            Users.username == username
        ) # this will get the user row (id , username,password_hash)

        result = await self.session.execute(query)

        return result.scalar_one_or_none()