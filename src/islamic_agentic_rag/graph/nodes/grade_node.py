import logging
from langgraph.runtime import Runtime

from islamic_agentic_rag.graph.context import RuntimeContext
from islamic_agentic_rag.graph.state import RetrievedChunks, State

logger = logging.getLogger(__name__)


def _match_indices(
    retrieved_chunks: list[RetrievedChunks],
    relevant_chunks: list[RetrievedChunks],
) -> list[int]:
    indices: list[int] = []
    used: set[int] = set()
    for rel in relevant_chunks:
        for i, chunk in enumerate(retrieved_chunks):
            if i not in used and chunk == rel:
                used.add(i)
                indices.append(i)
                break
    return indices


async def grade_node(state: State, runtime: Runtime[RuntimeContext]) -> dict:
    try:
        ctx = runtime.context or {}
        if ctx.get("user_id") is None:
            raise ValueError("user_id cannot be empty")

        query = (state.get("current_question") or "").strip()
        if not query:
            raise ValueError("Query Cannot be Empty")

        grade_client = ctx.get("groq_grade_client")
        if grade_client is None:
            raise ValueError("groq_grade_client cannot be empty")

        retrieved_chunks: list[RetrievedChunks] = list(state.get("retrieved_chunks") or [])
        if not retrieved_chunks:
            return {
                "relevant_indices": [],
                "relevant_chunks": [],
                "grade": "fail",
            }

        relevant_chunks, usage_entry = await grade_client.grade(query, retrieved_chunks)
        relevant_indices = _match_indices(retrieved_chunks, relevant_chunks)

        return {
            "relevant_indices": relevant_indices,
            "relevant_chunks": relevant_chunks,
            "grade": "pass" if relevant_chunks else "fail",
            "usage_record": [usage_entry],
        }

    except Exception:
        logger.exception("grade node failed")
        raise