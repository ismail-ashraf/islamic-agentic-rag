from fastapi import Depends,HTTPException,status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from islamic_agentic_rag.auth.jwt import decode_token
import jwt

security = HTTPBearer()

async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    token = credentials.credentials
    # this will extract the jwt from header , ex:
    # HTTP Request: Authorization: Bearer JWT
    # token = jwt token without Authorization

    try:
        payload = decode_token(token=token)
        # decode the extracted token
        user_id = int(payload['sub'])
        # extract the user_id to use it in the services, from payload

    except (jwt.InvalidTokenError, KeyError, ValueError, TypeError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"}
        )

    return user_id