from typing import Literal

from islamic_agentic_rag.graph.state import State

MAX_RETRIES = 2


def route_after_router(state: State) -> Literal["generate", "retrieve"]:
    return "generate" if state.get("route") == "generate" else "retrieve"


def route_after_grade(state: State) -> Literal["generate", "rewrite"]:
    relevant_chunks = state.get("relevant_chunks") or []
    if state.get("grade") == "pass" and relevant_chunks:
        return "generate"

    retries = int(state.get("retries") or 0)
    if retries < MAX_RETRIES:
        return "rewrite"

    return "generate"