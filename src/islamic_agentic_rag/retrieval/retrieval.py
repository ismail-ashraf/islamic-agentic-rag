import logging
from typing import Any

from islamic_agentic_rag.retrieval.reranker import Reranker
from islamic_agentic_rag.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


class Retriever:
    def __init__(self, vector_store: VectorStore, reranker: Reranker) -> None:
        self.vector_store = vector_store
        self.reranker = reranker

    async def retrieve(
        self,
        query: str,
        n_results: int = 5,
        candidate_k: int = 15,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        try:
            fetch_k = max(n_results, candidate_k)
            raw = await self.vector_store.search(
                query=query,
                n_results=fetch_k,
                where=where,
            )

            docs_batch = raw.get("documents") or []
            if not docs_batch or not docs_batch[0]:
                return []

            docs = docs_batch[0]
            metas = (raw.get("metadatas") or [[]])[0]
            ids = (raw.get("ids") or [[]])[0]
            distances = (raw.get("distances") or [[]])[0]

            ranked = self.reranker.reranking(
                query=query,
                retrieved_docs=docs,
                top_k=n_results,
            )

            results: list[dict[str, Any]] = []
            for item in ranked[:n_results]:
                idx = item["index"]
                if not (0 <= idx < len(docs)):
                    continue
                results.append(
                    {
                        "id": ids[idx] if idx < len(ids) else None,
                        "document": item.get("document", docs[idx]),
                        "metadata": (metas[idx] if idx < len(metas) else None) or {},
                        "distance": distances[idx] if idx < len(distances) else None,
                        "rerank_score": item.get("score"),
                    }
                )
            return results
        except Exception:
            logger.exception("Retrieve Failed")
            raise