from fastapi import APIRouter,status,HTTPException,Depends
from sqlalchemy.ext.asyncio import AsyncSession
from islamic_agentic_rag.persistence.repositories.user import UserRepository
from islamic_agentic_rag.auth.schemas import UserSignup, UserLogin
from islamic_agentic_rag.auth.services import AuthService
from islamic_agentic_rag.persistence.database import get_session
from islamic_agentic_rag.auth.jwt import create_access_token


router = APIRouter(prefix="/auth", tags=["Authentication"])

@router.post("/signup", status_code=status.HTTP_201_CREATED)
async def signup(data:UserSignup , session:AsyncSession = Depends(get_session)):
    repository = UserRepository(session)
    auth_service = AuthService(repository)

    try:
        user = await auth_service.signup(
            username=data.username,
            password=data.password
        )


    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Username already exists",
        )

    access_token = create_access_token(user_id=user.id)

    return {
        "access_token": access_token,
        "token_type": "bearer"
    }


@router.post("/login", status_code=status.HTTP_200_OK)
async def login(
    data: UserLogin,
    session: AsyncSession = Depends(get_session),
):
    user_repository = UserRepository(session)
    auth_service = AuthService(user_repository)

    user = await auth_service.authenticate_user(
        username=data.username,
        password=data.password,
    )

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(user_id=user.id)

    return {
        "access_token": access_token,
        "token_type": "bearer"
    }