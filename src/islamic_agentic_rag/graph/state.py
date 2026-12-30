from operator import add
from typing import Annotated, Any, Literal
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages
from islamic_agentic_rag.graph.usage_records import UsageRecord

RouteType = Literal["retrieve", "generate"]


class RetrievedChunks(TypedDict):
    text: str
    metadatas: dict[str, Any]


class State(TypedDict):
    original_question: str
    current_question: str  # for retrieval node if we need to rewrite the query
    route: RouteType
    messages: Annotated[list[AnyMessage], add_messages]
    retrieved_chunks: list[RetrievedChunks]
    grade: str
    relevant_indices: list[int]
    relevant_chunks: list[RetrievedChunks]
    retries: int
    usage_record: Annotated[list[UsageRecord], add]
    answer: str