from typing_extensions import TypedDict
from langgraph.graph import add_messages
from langchain_core.messages import AnyMessage
from typing import Annotated
from islamic_agentic_rag.graph.usage_records import UsageRecord
from operator import add

class State(TypedDict):
    messages : Annotated[list[AnyMessage] , add_messages]
    usage_record : Annotated[list[UsageRecord] , add]
    iteration_count : int
