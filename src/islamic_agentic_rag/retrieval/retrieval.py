import logging
from typing import Any

from islamic_agentic_rag.retrieval.reranker import Reranker
from islamic_agentic_rag.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


def _first_batch(raw: dict[str, Any], key: str) -> list[Any]:
    """Chroma returns lists per query (e.g. [[...]]); grab the first query's items."""
    batches = raw.get(key) or []
    return batches[0] if batches else []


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
            # 1. Fetch more candidates than needed so the reranker has better choices.
            fetch_k = max(n_results, candidate_k)
            raw = await self.vector_store.search(
                query=query,
                n_results=fetch_k,
                where=where,
            )

            documents = _first_batch(raw, "documents")
            if not documents:
                return []

            metadatas = _first_batch(raw, "metadatas")
            ids = _first_batch(raw, "ids")
            distances = _first_batch(raw, "distances")

            # 2. Re-score and order the retrieved documents for the query.
            ranked = self.reranker.reranking(
                query=query,
                retrieved_docs=documents,
                top_k=n_results,
            )

            # 3. Combine each ranked match with its original ID, metadata, and scores.
            results: list[dict[str, Any]] = []
            for item in ranked[:n_results]:
                idx = item["index"]
                if idx < 0 or idx >= len(documents):
                    continue

                results.append({
                    "id": ids[idx] if idx < len(ids) else None,
                    "document": item.get("document", documents[idx]),
                    "metadata": metadatas[idx] if idx < len(metadatas) and metadatas[idx] else {},
                    "distance": distances[idx] if idx < len(distances) else None,
                    "rerank_score": item.get("score"),
                })

            return results
        except Exception:
            logger.exception("Retrieve Failed")
            raise