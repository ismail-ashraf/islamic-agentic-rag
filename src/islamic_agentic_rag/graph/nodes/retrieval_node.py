import logging

from langgraph.runtime import Runtime

from islamic_agentic_rag.graph.context import RuntimeContext
from islamic_agentic_rag.graph.state import State

logger = logging.getLogger(__name__)


async def retrieval_node(state: State, runtime: Runtime[RuntimeContext]) -> dict:
    ctx = runtime.context
    user_id = ctx["user_id"] if isinstance(ctx, dict) else ctx.user_id
    retriever = ctx["retriever"] if isinstance(ctx, dict) else ctx.retriever
    query = (state.get("current_question") or "").strip()

    if not user_id or not query or retriever is None:
        raise ValueError("Missing user_id, query, or retriever")

    try:
        chunks = await retriever.retrieve(
            query=query,
            n_results=state.get("top_k", 5),
            candidate_k=state.get("candidate_k", 15),
            where=state.get("retrieval_filter"),
        )
        return {"retrieved_chunks": chunks}
    except Exception:
        logger.exception("Retrieval node failed")
        raise