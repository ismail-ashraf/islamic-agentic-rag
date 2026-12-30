from islamic_agentic_rag.persistence.models.users import Users
from islamic_agentic_rag.persistence.repositories.user import UserRepository

class AuthService:
    def __init__(self, user_repository: UserRepository):
        self.user_repository = user_repository

    async def signup(self, username: str, password: str) -> Users:
        existing_user = await self.user_repository.get_user_by_username(
            username
        )

        if existing_user:
            raise ValueError("Username already exists")

        return await self.user_repository.create_user(
            username=username,
            password=password
        )

    async def authenticate_user(
            self,
            username: str,
            password: str
    )-> Users | None:
        user = await self.user_repository.get_user_by_username(username)

        if user is None:
            return None

        if not user.check_password(password): # check password , its function get the entered user password and compare with the hashed pass
            return None

        return user