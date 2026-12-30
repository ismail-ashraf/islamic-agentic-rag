import json
from groq import AsyncGroq

SYSTEM_PROMPT = (
    "You are a document relevance grader for an Islamic RAG assistant. "
    "Your only job is to check which numbered chunks actually help answer the user's question. "
    "Rules:\n"
    "- Return the index numbers of chunks that contain relevant information to answer the question.\n"
    "- Even one accurate chunk is enough; do not require multiple chunks.\n"
    "- If none of the chunks are relevant, return an empty list.\n"
    "Output format:\n"
    "Return ONLY valid JSON with a single key: {\"relevant_indices\": [0, 2]} "
    "or {\"relevant_indices\": []}. "
    "Do not add explanations, markdown fences, or extra text."
)


def _extract_valid_indices(raw: str, max_len: int) -> list[int]:
    try:
        data = json.loads((raw or "").strip())
        if not isinstance(data, dict):
            return []
        raw_indices = data.get("relevant_indices", [])
        if not isinstance(raw_indices, list):
            return []
    except Exception:
        return []

    seen: set[int] = set()
    valid: list[int] = []
    for item in raw_indices:
        if isinstance(item, int) and not isinstance(item, bool):
            if 0 <= item < max_len and item not in seen:
                seen.add(item)
                valid.append(item)
    return valid


class GroqGraderClient:
    def __init__(
        self,
        api_key: str,
        model: str = "openai/gpt-oss-120b",
        timeout: float = 15.0,
    ) -> None:
        self.client = AsyncGroq(api_key=api_key, timeout=timeout)
        self.model = model

    async def grade(self, question: str, chunks: list) -> tuple[list, dict]:
        if not chunks:
            return [], {
                "stage": "grade_docs",
                "model": self.model,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }

        formatted_chunks = "\n\n".join(
            f"[{i}]: {getattr(c, 'page_content', str(c))}"
            for i, c in enumerate(chunks)
        )
        user_content = f"Question: {question}\n\nChunks:\n{formatted_chunks}"

        response = await self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        )

        content = response.choices[0].message.content or ""
        indices = _extract_valid_indices(content, len(chunks))
        relevant_chunks = [chunks[i] for i in indices]

        usage = response.usage
        usage_record = {
            "stage": "grade_docs",
            "model": self.model,
            "prompt_tokens": getattr(usage, "prompt_tokens", 0),
            "completion_tokens": getattr(usage, "completion_tokens", 0),
            "total_tokens": getattr(usage, "total_tokens", 0),
        }
        return relevant_chunks, usage_record

    
    async def close(self):
        self.client.close()