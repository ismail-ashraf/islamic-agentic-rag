import asyncio
import time
from islamic_agentic_rag.retrieval.vector_store import VectorStore
from islamic_agentic_rag.retrieval.reranker import Reranker
from islamic_agentic_rag.retrieval.retrieval import Retriever  # عدّل المسار حسب ملفك
from islamic_agentic_rag.retrieval.embedding_sentence_transformer import (
    BGEEmbeddingModel,
)
from eval_dataset import EVAL_DATASET

PERSIST_DIR = (
    "/content/islamic-agentic-rag/src/islamic_agentic_rag/ingestion/data/retrieval"
)
COLLECTION_NAME = "stories_of_prophets"
TOP_K = 3
CANDIDATE_K = 15  # عدد المرشحين من Chroma قبل الـ reranker

def compute_metrics(ranked_ids: list[str], expected_ids: set[str]) -> tuple[int | None, float]:
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in expected_ids:
            return rank, 1.0 / rank
    return None, 0.0


async def evaluate_mode(
    mode_name: str,
    fetch_fn,
) -> tuple[int, float, float]:
    hits = 0
    mrr_sum = 0.0
    total_time = 0.0

    print(f"\nMode: {mode_name}")
    print("=" * 60)

    for item in EVAL_DATASET:
        qid = item["id"]
        query = item["question"]
        expected_ids = set(item["expected_ids"])

        t0 = time.perf_counter()
        rows = await fetch_fn(query)
        total_time += time.perf_counter() - t0

        ids = [r["id"] for r in rows]
        retrieved_chunks = [r["metadata"].get("chunk_index") for r in rows]

        first_rank, rr = compute_metrics(ids, expected_ids)
        is_hit = first_rank is not None
        if is_hit:
            hits += 1
            mrr_sum += rr

        status = f"HIT (rank {first_rank})" if is_hit else "MISS"
        print(f"[{qid}] {status}")
        print(f"  Q: {query}")
        print(f"  Expected Chunks: {item['expected_chunks']} | Retrieved: {retrieved_chunks}")
        for i, r in enumerate(rows):
            extra = (
                f"rerank={r['rerank_score']:.4f}"
                if r.get("rerank_score") is not None
                else f"dist={r['distance']:.4f}"
            )
            print(f"    #{i+1} chunk={r['metadata'].get('chunk_index')} | {extra} | id={r['id']}")
        print("-" * 60)

    total = len(EVAL_DATASET)
    hit_rate = hits / total
    mrr = mrr_sum / total
    avg_ms = (total_time / total) * 1000
    print(f"{mode_name} -> Hit@{TOP_K}: {hits}/{total} ({hit_rate:.2%}) | MRR@{TOP_K}: {mrr:.4f} | Avg: {avg_ms:.1f} ms/q")
    return hits, mrr, avg_ms


async def main() -> None:
    embedding_model = BGEEmbeddingModel()
    store = VectorStore(
        persist_directory=PERSIST_DIR,
        embedding_model=embedding_model,
        collection_name=COLLECTION_NAME,
    )
    reranker = Reranker()
    retriever = Retriever(vector_store=store, reranker=reranker)

    print("Collection:", COLLECTION_NAME)
    print("Count:", store.collection.count())
    print("Top-K:", TOP_K, "| Candidate-K:", CANDIDATE_K)

    async def baseline_fetch(query: str):
        raw = await store.search(query=query, n_results=TOP_K)
        ids = raw["ids"][0]
        metas = raw["metadatas"][0]
        distances = raw["distances"][0]
        return [
            {
                "id": ids[i],
                "metadata": metas[i] or {},
                "distance": distances[i],
                "rerank_score": None,
            }
            for i in range(len(ids))
        ]

    async def reranked_fetch(query: str):
        raw = await store.search(query=query, n_results=CANDIDATE_K)
        docs = raw["documents"][0]
        if not docs:
            return []
        ids = raw["ids"][0]
        metas = raw["metadatas"][0]
        distances = raw["distances"][0]

        ranked = await asyncio.to_thread(reranker.reranking, query, docs, TOP_K)
        rows = []
        for item in ranked[:TOP_K]:
            idx = item["index"]
            score = item["score"]
            rows.append(
                {
                    "id": ids[idx],
                    "metadata": metas[idx] or {},
                    "distance": distances[idx],
                    "rerank_score": score,
                }
            )
        return rows

    await evaluate_mode("Baseline (Vector Only)", baseline_fetch)
    await evaluate_mode("Vector + Reranker", reranked_fetch)

    # لو عايز تختبر Retriever مباشرة بعد التأكد من signature بتاعه:
    # _ = retriever


if __name__ == "__main__":
    asyncio.run(main())
