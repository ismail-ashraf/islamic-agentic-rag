import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from islamic_agentic_rag.config.configrations import settings
from islamic_agentic_rag.retrieval.embedding_sentence_transformer import BGEEmbeddingModel
from islamic_agentic_rag.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


def _sanitize_metadata(meta: dict[str, Any], source: str, index: int) -> dict[str, str | int | float | bool]:
    cleaned: dict[str, str | int | float | bool] = {"source": source, "chunk_index": index}
    for k, v in meta.items():
        if v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            cleaned[k] = v
        else:
            cleaned[k] = json.dumps(v, ensure_ascii=False)
    return cleaned


def load_jsonl_for_store(jsonl_path: Path, source: str = "stories_of_prophets") -> tuple[list[str], list[dict[str, Any]]]:
    chunks: list[str] = []
    metadatas: list[dict[str, Any]] = []

    with jsonl_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)

            chunks.append(row["document"])

            raw_meta = dict(row.get("metadata", {}))
            if "id" in row and "chunk_id" not in raw_meta:
                raw_meta["chunk_id"] = str(row["id"])
            if row.get("normalized_text"):
                raw_meta["normalized_text"] = row["normalized_text"]

            metadatas.append(_sanitize_metadata(raw_meta, source=source, index=i))

    return chunks, metadatas


async def main(jsonl_path: str = "/content/islamic-agentic-rag/chunks_with_subsections.jsonl"):
    embedding_model = BGEEmbeddingModel()
    vector_store = VectorStore(
        persist_directory=settings.RETRIEVAL_PERSIST_DIRECTORY,
        embedding_model=embedding_model,
        collection_name="stories_of_prophets",
    )

    try:
        chunks, metadatas = load_jsonl_for_store(
            Path(jsonl_path),
            source=vector_store.get_collection_name(),
        )

        lengths = [len(c) for c in chunks]
        print(
            f"count: {len(lengths)} | min: {min(lengths)} | "
            f"max: {max(lengths)} | avg: {sum(lengths) / len(lengths):.1f}"
        )
        print("under 100 chars:", sum(1 for x in lengths if x < 100))

        stored_count = await vector_store.store(
            chunks=chunks,
            source=vector_store.get_collection_name(),
            metadatas=metadatas,
        )
        return stored_count

    except Exception:
        logger.exception("Ingest Script Failed")
        raise

    finally:
        embedding_model.close()


if __name__ == "__main__":
    asyncio.run(main())