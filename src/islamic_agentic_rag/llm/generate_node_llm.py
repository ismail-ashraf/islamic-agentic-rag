from groq import AsyncGroq

DIRECT_SYSTEM_PROMPT = (
    "You are a helpful Islamic assistant. "
    "Respond concisely and politely to greetings, thanks, or general formatting requests. "
    "Do not issue fatwas or cite unverified Quranic verses or Hadiths. "
    "Reply in the same language as the user's message."
)

GROUNDED_SYSTEM_PROMPT = (
    "You are an Islamic knowledge assistant. "
    "Answer the user's question STRICTLY using ONLY the provided sources. "
    "Rules:\n"
    "- Do not add rulings, verses, or Hadiths outside the sources.\n"
    "- Cite source indices like [0], [1] when used.\n"
    "- If sources are partial or insufficient, state that clearly.\n"
    "- Reply in the same language as the user's question."
)


class GroqGeneratorClient:
    def __init__(
        self,
        api_key: str,
        model: str = "openai/gpt-oss-120b",
        timeout: float = 25.0,
    ) -> None:
        self.client = AsyncGroq(api_key=api_key, timeout=timeout)
        self.model = model

    def _format_chunks(self, chunks: list) -> str:
        parts = []
        for i, c in enumerate(chunks):
            if isinstance(c, dict):
                text = (
                    c.get("document")
                    or c.get("text")
                    or c.get("page_content")
                    or ""
                )
                meta = c.get("metadatas") or c.get("metadata") or {}
            else:
                text = (
                    getattr(c, "document", None)
                    or getattr(c, "page_content", None)
                    or str(c)
                )
                meta = getattr(c, "metadata", {}) or {}
            src = meta.get("source") or meta.get("book") or meta.get("surah") or ""
            header = f"[{i}] ({src})" if src else f"[{i}]"
            parts.append(f"{header}:\n{text}")
        return "\n\n".join(parts)

    async def generate_direct(self, question: str) -> tuple[str, dict]:
        response = await self.client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": DIRECT_SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
        )
        answer = (response.choices[0].message.content or "").strip()
        usage = response.usage
        usage_record = {
            "stage": "generate_direct",
            "model": self.model,
            "prompt_tokens": getattr(usage, "prompt_tokens", 0),
            "completion_tokens": getattr(usage, "completion_tokens", 0),
            "total_tokens": getattr(usage, "total_tokens", 0),
        }
        return answer, usage_record

    async def generate_grounded(self, question: str, chunks: list) -> tuple[str, dict]:
        context = self._format_chunks(chunks)
        user_content = f"Question:\n{question}\n\nSources:\n{context}"

        response = await self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[
                {"role": "system", "content": GROUNDED_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        )
        answer = (response.choices[0].message.content or "").strip()
        usage = response.usage
        usage_record = {
            "stage": "generate_grounded",
            "model": self.model,
            "prompt_tokens": getattr(usage, "prompt_tokens", 0),
            "completion_tokens": getattr(usage, "completion_tokens", 0),
            "total_tokens": getattr(usage, "total_tokens", 0),
        }
        return answer, usage_record

    async def close(self):
        await self.client.close()