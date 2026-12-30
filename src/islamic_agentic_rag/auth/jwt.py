import jwt
from islamic_agentic_rag.config.configrations import settings
from datetime import datetime, timedelta, timezone

def create_access_token(user_id: int) -> str:
    expire = datetime.now(timezone.utc) + timedelta(
        minutes=settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES
    )

    payload = {
        "sub" : str(user_id),
        "exp": expire
    }

    token = jwt.encode(
        payload,
        settings.JWT_SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM
    )

    # pyJWT makes the headers by default and encoded it
    #signature -> payload + headers + secret token
    return token

def decode_token(token: str) -> dict:
    payload = jwt.decode(
        token,
        settings.JWT_SECRET_KEY,
        algorithms=settings.JWT_ALGORITHM
    )

    return payload