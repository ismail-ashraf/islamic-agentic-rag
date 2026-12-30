from groq import AsyncGroq

SYSTEM_PROMPT = (
    "You are a search query rewriter for an Islamic RAG system. "
    "Rewrite the user's question so it retrieves better passages from Quran, Hadith, Tafsir, Fiqh, "
    "or stories of prophets. "
    "Rules:\n"
    "- Keep the exact original intent; do not answer the question.\n"
    "- Expand ambiguous phrasing or add relevant Islamic terminology.\n"
    "- Return ONLY the rewritten query text, with no quotes, labels, or explanations."
)


class GroqRewriterClient:
    def __init__(
        self,
        api_key: str,
        model: str = "openai/gpt-oss-120b",
        timeout: float = 15.0,
    ) -> None:
        self.client = AsyncGroq(api_key=api_key, timeout=timeout)
        self.model = model

    async def rewrite(self, question: str, previous_chunks_count: int = 0) -> tuple[str, dict]:
        user_content = (
            f"Original question: {question}\n"
            f"Previous relevant chunks found: {previous_chunks_count}"
        )

        response = await self.client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        )

        rewritten = (response.choices[0].message.content or "").strip().strip('"').strip("'")
        if not rewritten:
            rewritten = question

        usage = response.usage
        usage_record = {
            "stage": "rewrite_query",
            "model": self.model,
            "prompt_tokens": getattr(usage, "prompt_tokens", 0),
            "completion_tokens": getattr(usage, "completion_tokens", 0),
            "total_tokens": getattr(usage, "total_tokens", 0),
        }
        return rewritten, usage_record

    
    async def close(self):
        self.client.close()