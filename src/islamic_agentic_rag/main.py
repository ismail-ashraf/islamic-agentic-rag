from contextlib import asynccontextmanager
from fastapi import FastAPI
from islamic_agentic_rag.config.configrations import settings
from islamic_agentic_rag.llm.genai_client import GenAIClient
from islamic_agentic_rag.retrieval.embedding import EmbeddingModel
from islamic_agentic_rag.retrieval.document_loader import DocumentLoader
from islamic_agentic_rag.retrieval.tashkel_normalizer import TashkeelNormalizer
from islamic_agentic_rag.retrieval.vector_store import VectorStore
from islamic_agentic_rag.retrieval.chunks import Chunker


@asynccontextmanager
async def lifespan(_:FastAPI):
    llm_client = GenAIClient(
        model_name=settings.LLM_MODEL_NAME,
        api_key=settings.MODEL_API_KEY
    )

    document_loader = DocumentLoader()

    tashkeel_normalizer = TashkeelNormalizer()

    chunker = Chunker()

    embedding_model = EmbeddingModel(
        model_name=settings.EMBEDDING_MODEL_NAME,
        api_key=settings.MODEL_API_KEY
    )

    vector_store = VectorStore(
        persist_directory=settings.RETRIEVAL_PERSIST_DIRECTORY,
        embedding_model=embedding_model
    )

    yield

    llm_client.close()
    embedding_model.close()


app = FastAPI(lifespan=lifespan)