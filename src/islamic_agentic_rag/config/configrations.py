from pydantic_settings import BaseSettings,SettingsConfigDict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]  # src/islamic_agentic_rag/config/configrations.py -> project root
ENV_FILE = BASE_DIR / ".env"

class Settings(BaseSettings):
    MODEL_API_KEY : str
    LLM_MODEL_NAME : str
    EMBEDDING_MODEL_NAME : str

    DATA_FILE_PATH : str
    RETRIEVAL_PERSIST_DIRECTORY : str = str(
        BASE_DIR / "src" / "islamic_agentic_rag" / "ingestion" / "data" / "retrieval"
    )
    ROUTER_NODE_GROQ_API_KEY : str
    GRADE_NODE_GROQ_API_KEY : str
    QUERY_REWRITE_GROQ_API_KEY : str
    GENERATE_NODE_GROQ_API_KEY : str

    LANGSMITH_API_KEY : str
    LANGSMITH_PROJECT : str
    LANGSMITH_ENDPOINT : str

    DB_URL : str

    JWT_SECRET_KEY : str
    JWT_ALGORITHM : str
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES : int

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding='utf-8',
        extra="ignore"
    )


settings = Settings() #type:ignore