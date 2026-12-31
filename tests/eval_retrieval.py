import asyncio
import json
import re
import time
from pathlib import Path

from eval_dataset_new import EVAL_DATASET
from islamic_agentic_rag.retrieval.embedding_sentence_transformer import (
    BGEEmbeddingModel,
)
from islamic_agentic_rag.retrieval.reranker import Reranker
from islamic_agentic_rag.retrieval.retrieval import Retriever
from islamic_agentic_rag.retrieval.vector_store import VectorStore

PERSIST_DIR = (
    "/content/islamic-agentic-rag/src/islamic_agentic_rag/ingestion/data/retrieval"
)
COLLECTION_NAME = "stories_of_prophets"
TOP_K = 3
CANDIDATE_K = 15
OUTPUT_REPORT_PATH = Path("eval_rerank_report.json")

SECTION_OFFSETS = {
    "adam": 0,
    "qabil_wa_habil": 58,
    "idris": 75,
    "nuh": 78,
}

LOCAL_ID_RE = re.compile(r"^stories_of_prophets_([a-z0-9_]+)_(\d+)$")
GLOBAL_HASH_ID_RE = re.compile(r"^stories_of_prophets_(\d+)_[0-9a-f]+$")


def parse_expected_id(exp_id: str) -> tuple[str | None, int | None]:
    match = LOCAL_ID_RE.match(exp_id)
    if not match:
        return None, None
    return match.group(1), int(match.group(2))


def extract_global_idx(doc_id: str) -> int | None:
    match = GLOBAL_HASH_ID_RE.match(doc_id)
    return int(match.group(1)) if match else None


def expected_to_compare_keys(
    exp_ids: set[str], expected_section: str | None
) -> set[str]:
    keys = set()
    for exp_id in exp_ids:
        keys.add(f"id:{exp_id}")
        sec_slug, local_idx = parse_expected_id(exp_id)
        if sec_slug is not None and local_idx is not None:
            if expected_section:
                keys.add(f"meta:{expected_section}:{local_idx}")
            keys.add(f"meta:{sec_slug}:{local_idx}")
            if sec_slug in SECTION_OFFSETS:
                keys.add(f"global:{SECTION_OFFSETS[sec_slug] + local_idx}")
    return keys


def row_compare_keys(row: dict) -> set[str]:
    doc_id = row["id"]
    meta = row.get("metadata") or {}
    keys = {f"id:{doc_id}"}

    sec = meta.get("section")
    chunk_idx = meta.get("chunk_index")
    if sec is not None and chunk_idx is not None:
        keys.add(f"meta:{sec}:{int(chunk_idx)}")

    global_idx = extract_global_idx(doc_id)
    if global_idx is not None:
        keys.add(f"global:{global_idx}")
    return keys


def compute_metrics(
    rows: list[dict], expected_ids: set[str], expected_section: str | None
) -> dict:
    expected_keys = expected_to_compare_keys(expected_ids, expected_section)

    first_rank = None
    exact_rank = None
    matched_keys = set()

    for rank, row in enumerate(rows, start=1):
        if exact_rank is None and row["id"] in expected_ids:
            exact_rank = rank
        matched_here = row_compare_keys(row) & expected_keys
        if matched_here:
            if first_rank is None:
                first_rank = rank
            matched_keys.update(matched_here)

    recall_at_k = (
        min(len(matched_keys) / len(expected_ids), 1.0) if expected_ids else 0.0
    )
    retrieved_sections = [(r.get("metadata") or {}).get("section") for r in rows]
    section_hit = bool(expected_section and expected_section in retrieved_sections)

    return {
        "hit": first_rank is not None,
        "exact_id_hit": exact_rank is not None,
        "first_rank": first_rank,
        "exact_rank": exact_rank,
        "rr": (1.0 / first_rank) if first_rank else 0.0,
        "recall_at_k": recall_at_k,
        "section_hit": section_hit,
    }


async def evaluate_mode(mode_name: str, fetch_fn) -> dict:
    hits = 0
    exact_hits = 0
    mrr_sum = 0.0
    recall_sum = 0.0
    section_hits = 0
    total_time = 0.0
    results_log = []

    print(f"\nMode: {mode_name}")
    print("=" * 60)

    for item in EVAL_DATASET:
        qid = item["id"]
        expected_section = item.get("section")
        query = item["question"]
        expected_ids = set(item["expected_ids"])

        t0 = time.perf_counter()
        rows = await fetch_fn(query)
        total_time += time.perf_counter() - t0

        m = compute_metrics(rows, expected_ids, expected_section)
        if m["hit"]:
            hits += 1
            mrr_sum += m["rr"]
        if m["exact_id_hit"]:
            exact_hits += 1
        recall_sum += m["recall_at_k"]
        if m["section_hit"]:
            section_hits += 1

        retrieved_chunks = [(r.get("metadata") or {}).get("chunk_index") for r in rows]
        status = f"HIT (rank {m['first_rank']})" if m["hit"] else "MISS"
        print(
            f"[{qid}] {status} | recall={m['recall_at_k']:.2f} | sec_hit={m['section_hit']}"
        )
        print(f"  Q: {query}")
        print(
            f"  Expected Chunks: {item['expected_chunks']} | Retrieved: {retrieved_chunks}"
        )
        for i, r in enumerate(rows):
            meta = r.get("metadata") or {}
            extra = (
                f"rerank={r['rerank_score']:.4f}"
                if r.get("rerank_score") is not None
                else f"dist={r['distance']:.4f}"
            )
            print(
                f"    #{i+1} {meta.get('section')} / chunk={meta.get('chunk_index')} "
                f"| {extra} | id={r['id']}"
            )
        print("-" * 60)

        results_log.append(
            {
                "id": qid,
                "section": expected_section,
                "question": query,
                "rows": rows,
                **m,
            }
        )

    total = len(EVAL_DATASET)
    summary = {
        "mode": mode_name,
        "total": total,
        "hit_at_k": hits / total if total else 0.0,
        "exact_id_hit_at_k": exact_hits / total if total else 0.0,
        "mrr_at_k": mrr_sum / total if total else 0.0,
        "recall_at_k": recall_sum / total if total else 0.0,
        "section_hit_at_k": section_hits / total if total else 0.0,
        "avg_ms_per_query": (total_time / total) * 1000 if total else 0.0,
    }
    print(
        f"{mode_name} -> "
        f"Hit@{TOP_K}: {hits}/{total} ({summary['hit_at_k']:.2%}) | "
        f"MRR@{TOP_K}: {summary['mrr_at_k']:.4f} | "
        f"Recall@{TOP_K}: {summary['recall_at_k']:.2%} | "
        f"SectionHit@{TOP_K}: {section_hits}/{total} ({summary['section_hit_at_k']:.2%}) | "
        f"Avg: {summary['avg_ms_per_query']:.1f} ms/q"
    )
    return {"summary": summary, "results": results_log}


async def main() -> None:
    embedding_model = BGEEmbeddingModel()
    store = VectorStore(
        persist_directory=PERSIST_DIR,
        embedding_model=embedding_model,
        collection_name=COLLECTION_NAME,
    )
    reranker = Reranker()
    _retriever = Retriever(vector_store=store, reranker=reranker)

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
            if not (0 <= idx < len(ids)):
                continue
            rows.append(
                {
                    "id": ids[idx],
                    "metadata": metas[idx] or {},
                    "distance": distances[idx],
                    "rerank_score": item.get("score"),
                }
            )
        return rows

    base_eval = await evaluate_mode("Baseline (Vector Only)", baseline_fetch)
    rerank_eval = await evaluate_mode("Vector + Reranker", reranked_fetch)

    report = {
        "collection": COLLECTION_NAME,
        "collection_count": store.collection.count(),
        "top_k": TOP_K,
        "candidate_k": CANDIDATE_K,
        "baseline": base_eval["summary"],
        "reranked": rerank_eval["summary"],
        "details": {
            "baseline": base_eval["results"],
            "reranked": rerank_eval["results"],
        },
    }
    OUTPUT_REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nSaved report to {OUTPUT_REPORT_PATH}")

    for obj in (reranker, embedding_model):
        close_fn = getattr(obj, "close", None)
        if callable(close_fn):
            close_fn()


if __name__ == "__main__":
    asyncio.run(main())