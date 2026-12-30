from islamic_agentic_rag.graph.state import State
from islamic_agentic_rag.graph.context import RuntimeContext
from langgraph.runtime import Runtime
import logging

logger = logging.getLogger(__name__)


async def retrieval_node(
    state:State,
    runtime:Runtime[RuntimeContext]
    )->dict:
    
    try:
        ctx = runtime.context or {}
        user_id = ctx.get("user_id")

        if user_id is None:
           raise ValueError("user_id cannot be empty") 

        query = (state.get("current_question") or "").strip()

        if not query:
            raise ValueError("Query Cannot be Empty")

        retrieval = ctx.get("retriever")
        if retrieval is None:
            raise ValueError("retriever cannot be empty")

        retrieved_chunks = await retrieval.retrieve(
            query=query
        )

        return {
            "retrieved_chunks" : retrieved_chunks
        }

        
    except Exception:
        logger.exception("Retrieval Node Failed")
        raise
