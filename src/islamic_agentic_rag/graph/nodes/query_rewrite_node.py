import logging
from langgraph.runtime import Runtime

from islamic_agentic_rag.graph.context import RuntimeContext
from islamic_agentic_rag.graph.state import State

logger = logging.getLogger(__name__)


async def query_rewrite_node(state: State, runtime: Runtime[RuntimeContext]) -> dict:
    try:
        ctx = runtime.context or {}
        user_id = ctx.get("user_id")
        if user_id is None:
            raise ValueError("user_id cannot be empty")

        original_question = (
            state.get("original_question") or state.get("current_question") or ""
        ).strip()
        if not original_question:
            raise ValueError("query in rewriting node cannot be empty")

        previous_chunks = state.get("retrieved_chunks") or []

        rewrite_client = ctx.get("groq_query_rewrite_client")
        if rewrite_client is None:
            raise ValueError("rewrite client cannot be empty")

        retries = int(state.get("retries") or 0)

        rewritten, usage_entry = await rewrite_client.rewrite(
            original_question,
            len(previous_chunks),
        )

        return {
            "original_question": original_question,
            "current_question": rewritten,
            "usage_record": [usage_entry],
            "retries": retries + 1,  # cause he will run another loop
        }

    except Exception:
        logger.exception("query rewrite node failed")
        raise