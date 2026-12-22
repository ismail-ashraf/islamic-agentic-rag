from pydantic_settings import BaseSettings,SettingsConfigDict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]  # src/islamic_agentic_rag/config/configrations.py -> project root
ENV_FILE = BASE_DIR / ".env"

class Settings(BaseSettings):
    MODEL_API_KEY : str
    LLM_MODEL_NAME : str
    EMBEDDING_MODEL_NAME : str

    DATA_FILE_PATH : str
    RETRIEVAL_PERSIST_DIRECTORY : str

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding='utf-8',
        extra="ignore"
    )


settings = Settings() #type:ignore