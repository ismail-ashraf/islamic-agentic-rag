import logging
from langgraph.runtime import Runtime

from islamic_agentic_rag.graph.context import RuntimeContext
from islamic_agentic_rag.graph.state import RetrievedChunks, State

logger = logging.getLogger(__name__)

NO_SOURCES_MESSAGE = (
    "لم أجد في المصادر المتاحة معلومات كافية للإجابة بدقة عن هذا السؤال. "
    "يمكنك توضيح السؤال أو تحديد السياق أكثر."
)


async def generate_node(state: State, runtime: Runtime[RuntimeContext]) -> dict:
    try:
        ctx = runtime.context or {}
        if ctx.get("user_id") is None:
            raise ValueError("user_id cannot be empty")

        question = (
            state.get("original_question") or state.get("current_question") or ""
        ).strip()
        if not question:
            raise ValueError("Question cannot be empty")

        route = state.get("route", "retrieve")
        relevant_chunks: list[RetrievedChunks] = list(state.get("relevant_chunks") or [])

        if route == "retrieve" and not relevant_chunks:
            return {"answer": NO_SOURCES_MESSAGE}

        generator_client = ctx.get("groq_generator_client")
        if generator_client is None:
            raise ValueError("groq_generator_client cannot be empty")

        if route == "generate":
            answer, usage_entry = await generator_client.generate_direct(question)
        else:
            answer, usage_entry = await generator_client.generate_grounded(
                question=question,
                chunks=relevant_chunks,
            )

        return {
            "answer": answer,
            "usage_record": [usage_entry],
        }

    except Exception:
        logger.exception("generate node failed")
        raise