import json
from typing import Literal
from groq import AsyncGroq
from islamic_agentic_rag.config.configrations import settings


RouteAction = Literal["retrieve", "generate"]

SYSTEM_PROMPT = (
    "You are a routing classifier for an Islamic RAG assistant. "
    "Your only job is to decide whether a user message requires searching the Islamic knowledge base "
    "or can be answered directly without retrieval. "
    "Rules:\n"
    "- Choose \"retrieve\" for any question about Quran, Hadith, Tafsir, Fiqh, rulings, history, "
    "stories of prophets, or factual Islamic claims.\n"
    "- Choose \"generate\" only for greetings, thanks, farewells, or pure formatting/meta requests "
    "that do not ask for Islamic facts.\n"
    "- When in doubt, choose \"retrieve\".\n"
    "Output format:\n"
    "Return ONLY valid JSON with a single key: {\"route\": \"retrieve\"} or {\"route\": \"generate\"}. "
    "Do not add explanations, markdown fences, or extra text."
)


def _clean_route(raw: str) -> RouteAction:
    text = (raw or "").strip().lower()

    try:
        data = json.loads(text)
        if isinstance(data, dict):
            value = str(data.get("route", "")).strip().lower()
            if value == "generate":
                return "generate"
            if value == "retrieve":
                return "retrieve"
    except Exception:
        pass

    if "generate" in text and "retrieve" not in text:
        return "generate"
    return "retrieve"


class GroqRouterClient:
    def __init__(self, api_key: str, model: str = "openai/gpt-oss-20b", timeout: float = 15.0) -> None:
        self.client = AsyncGroq(api_key=api_key, timeout=timeout)
        self.model = model

    async def route(self, question: str) -> tuple[RouteAction, dict]:
        response = await self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
        )

        content = response.choices[0].message.content or ""
        route = _clean_route(content)

        usage = response.usage
        usage_record = {
            "stage": "router",
            "model": self.model,
            "prompt_tokens": getattr(usage, "prompt_tokens", 0),
            "completion_tokens": getattr(usage, "completion_tokens", 0),
            "total_tokens": getattr(usage, "total_tokens", 0),
        }
        return route, usage_record

    
    async def close(self):
        self.client.close()