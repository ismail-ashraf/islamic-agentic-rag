import logging
from typing import Any

from langgraph.runtime import Runtime

from islamic_agentic_rag.graph.context import RuntimeContext
from islamic_agentic_rag.graph.state import State

logger = logging.getLogger(__name__)


def _ctx_get(ctx: Any, key: str, default: Any = None) -> Any:
    if isinstance(ctx, dict):
        return ctx.get(key, default)
    return getattr(ctx, key, default)


async def retrieval_node(
    state: State,
    runtime: Runtime[RuntimeContext],
) -> dict:
    try:
        ctx = runtime.context
        user_id = _ctx_get(ctx, "user_id")
        if not user_id:
            raise ValueError("user_id cannot be empty")

        query = (state.get("current_question") or "").strip()
        if not query:
            raise ValueError("Query Cannot be Empty")

        retriever = _ctx_get(ctx, "retriever")
        if retriever is None:
            raise ValueError("retriever cannot be empty")

        top_k = state.get("top_k", 5)
        candidate_k = state.get("candidate_k", 15)
        where = state.get("retrieval_filter")

        retrieved_chunks = await retriever.retrieve(
            query=query,
            n_results=top_k,
            candidate_k=candidate_k,
            where=where,
        )

        return {"retrieved_chunks": retrieved_chunks}
    except Exception:
        logger.exception("Retrieval Node Failed")
        raise