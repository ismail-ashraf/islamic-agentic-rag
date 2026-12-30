from islamic_agentic_rag.graph.state import State
from islamic_agentic_rag.graph.context import RuntimeContext
from langgraph.runtime import Runtime
import logging

logger = logging.getLogger(__name__)


async def router_node(state:State , runtime:Runtime[RuntimeContext])-> dict:
    try:
        ctx = runtime.context or {}
        user_id = ctx.get("user_id")

        if user_id is None:
            raise ValueError("user_id cannot be empty")

        query = (state.get("current_question") or "").strip()
        if not query:
            raise ValueError("Query Cannot be Empty")

        router_client = ctx.get("groq_router_client")
        if router_client is None:
            raise ValueError("groq_router_client cannot be empty")

        route, usage_entry = await router_client.route(query)


        return {
            "route" : route,
            "usage_record" : [usage_entry],
            "retries" : 0
        }

    except Exception:
        logger.exception("router node failed")
        raise