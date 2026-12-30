from typing_extensions import TypedDict
from islamic_agentic_rag.retrieval.retrieval import Retriever
from islamic_agentic_rag.llm.router_node_llm import GroqRouterClient
from islamic_agentic_rag.llm.grade_node_llm.py import GroqGraderClient
from islamic_agentic_rag.llm.query_rewriting_llm import GroqRewriterClient
from islamic_agentic_rag.llm.generate_node_llm import GroqGeneratorClient


class RuntimeContext(TypedDict):
    user_id : int
    collection_name : str
    retriever: Retriever
    groq_router_client : GroqRouterClient
    groq_grade_client : GroqGraderClient
    groq_query_rewrite_client : GroqRewriterClient
    groq_generate_client : GroqGeneratorClient

