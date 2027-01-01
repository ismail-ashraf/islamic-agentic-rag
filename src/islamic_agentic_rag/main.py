from contextlib import asynccontextmanager
from fastapi import FastAPI
from islamic_agentic_rag.llm.genai_client import GenAIClient
from islamic_agentic_rag.retrieval.embedding_sentence_transformer import BGEEmbeddingModel
from islamic_agentic_rag.retrieval.document_loader import DocumentLoader
from islamic_agentic_rag.retrieval.tashkel_normalizer import TashkeelNormalizer
from islamic_agentic_rag.retrieval.vector_store import VectorStore
from islamic_agentic_rag.retrieval.chunks import Chunker
from islamic_agentic_rag.retrieval.retrieval import Retriever
from islamic_agentic_rag.retrieval.reranker import Reranker
from dotenv import load_dotenv
from pathlib import Path

from islamic_agentic_rag.llm.generate_node_llm import GroqGeneratorClient
from islamic_agentic_rag.llm.query_rewriting_llm import GroqRewriterClient
from islamic_agentic_rag.llm.grade_node_llm import GroqGraderClient
from islamic_agentic_rag.llm.router_node_llm import GroqRouterClient

from islamic_agentic_rag.graph.builder import GraphBuilder
from islamic_agentic_rag.graph.kernel import Kernel

from islamic_agentic_rag.routes.chat import router as chat_router
from islamic_agentic_rag.routes.users import router as user_router
from fastapi.middleware.cors import CORSMiddleware

from islamic_agentic_rag.config.configrations import settings

load_dotenv(dotenv_path=Path("/content/islamic-agentic-rag/.env"), override=True)

@asynccontextmanager
async def lifespan(_:FastAPI):
    llm_client = GenAIClient(
        model_name=settings.LLM_MODEL_NAME,
        api_key=settings.MODEL_API_KEY
    )

    document_loader = DocumentLoader()

    tashkeel_normalizer = TashkeelNormalizer()

    chunker = Chunker()

    embedding_model = BGEEmbeddingModel()

    vector_store = VectorStore(
        persist_directory=settings.RETRIEVAL_PERSIST_DIRECTORY,
        embedding_model=embedding_model
    )

    reranker = Reranker()

    retriever = Retriever(
        vector_store=vector_store,
        reranker=reranker
    )

    router_client = GroqRouterClient(
        api_key=settings.ROUTER_NODE_GROQ_API_KEY
    )

    grade_client = GroqGraderClient(
        api_key=settings.GRADE_NODE_GROQ_API_KEY
    )

    rewriter_client = GroqRewriterClient(
        api_key=settings.QUERY_REWRITE_GROQ_API_KEY
    )

    generator_client = GroqGeneratorClient(
        api_key=settings.GENERATE_NODE_GROQ_API_KEY
    )

    graph_builder = GraphBuilder()

    compiled_graph = graph_builder.build()

    kernel = Kernel(
        graph=compiled_graph
    )

    context = {
        "retriever" : retriever,
        "groq_router_client" : router_client,
        "groq_grade_client" : grade_client,
        "groq_query_rewrite_client" : rewriter_client,
        "groq_generate_client" : generator_client
    }

    app.state.context = context
    app.state.kernel = kernel

    yield

    llm_client.close()
    embedding_model.close()

    await router_client.close()
    await grade_client.close()
    await rewriter_client.close()
    await generator_client.close()


app = FastAPI(lifespan=lifespan)
app.include_router(chat_router)
app.include_router(user_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)