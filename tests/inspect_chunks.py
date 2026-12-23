import asyncio
import json
from pathlib import Path

from islamic_agentic_rag.retrieval.vector_store import VectorStore

# نفس الاستيراد اللي شغال عندك
from islamic_agentic_rag.retrieval.embedding_sentence_transformer import (
    BGEEmbeddingModel,
)

PERSIST_DIR = (
    "/content/islamic-agentic-rag/src/islamic_agentic_rag/ingestion/data/retrieval"
)
COLLECTION_NAME = "stories_of_prophets"
OUT_PATH = Path("/content/islamic-agentic-rag/tests/chunks_preview.jsonl")


async def main() -> None:
    embedding_model = BGEEmbeddingModel()
    store = VectorStore(
        persist_directory=PERSIST_DIR,
        embedding_model=embedding_model,
        collection_name=COLLECTION_NAME,
    )

    data = store.collection.get(include=["documents", "metadatas"])
    ids = data["ids"]
    docs = data["documents"]
    metas = data["metadatas"]

    print(f"Total chunks: {len(ids)}")

    # مثال: عرض الـ chunks اللي فيها "إدريس" أو "خنوخ" عشان تطلع الـ IDs الصح
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for chunk_id, doc, meta in zip(ids, docs, metas):
            record = {
                "id": chunk_id,
                "metadata": meta,
                "preview": doc[:180].replace("\n", " "),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

            if any(k in doc for k in ("إدريس", "خنوخ", "هرمس")):
                print(f"{chunk_id} | meta={meta} | {doc[:120]!r}")

    print(f"Saved all chunks preview to: {OUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())

