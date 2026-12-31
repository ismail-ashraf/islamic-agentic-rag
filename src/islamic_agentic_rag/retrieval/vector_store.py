import hashlib
import logging
from typing import Any

import chromadb

logger = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 100
UPSERT_BATCH_SIZE = 2500


class VectorStore:
    def __init__(
        self,
        persist_directory: str,
        embedding_model,
        collection_name: str = "stories_of_prophets",
    ):
        client = chromadb.PersistentClient(path=persist_directory)
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        self.collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "VectorStore ready | path=%s | collection=%s | count=%d",
            persist_directory,
            collection_name,
            self.collection.count(),
        )

    def _build_ids(self, chunks: list[str], source: str, ids: list[str] | None) -> list[str]:
        if ids is not None:
            if len(ids) != len(chunks):
                raise ValueError("ids length must match chunks length")
            return ids

        # Hash each chunk so re-ingesting the same text keeps a stable ID.
        return [
            f"{source}_{i}_{hashlib.sha256(f'{i}:{chunk}'.encode()).hexdigest()[:12]}"
            for i, chunk in enumerate(chunks)
        ]

    async def store(
        self,
        chunks: list[str],
        source: str = "stories_of_prophets",
        metadatas: list[dict[str, Any]] | None = None,
        ids: list[str] | None = None,
    ) -> int:
        if not chunks:
            raise ValueError("chunks must not be empty")

        try:
            doc_ids = self._build_ids(chunks, source, ids)
            meta = metadatas or [{"source": source, "chunk_index": i} for i in range(len(chunks))]

            # 1. Embed chunks in smaller batches to avoid memory spikes.
            vectors = []
            for start in range(0, len(chunks), EMBED_BATCH_SIZE):
                batch = chunks[start : start + EMBED_BATCH_SIZE]
                vectors.extend(await self.embedding_model.embedding_chunks_batch(batch))

            # 2. Upsert into Chroma in chunks so large collections don't time out.
            for start in range(0, len(vectors), UPSERT_BATCH_SIZE):
                end = start + UPSERT_BATCH_SIZE
                self.collection.upsert(
                    ids=doc_ids[start:end],
                    documents=chunks[start:end],
                    embeddings=vectors[start:end],  # type: ignore[arg-type]
                    metadatas=meta[start:end],  # type: ignore[arg-type]
                )

            return len(chunks)
        except Exception:
            logger.exception("Storing the embeddings failed")
            raise

    async def search(
        self,
        query: str,
        n_results: int = 5,
        where: dict[str, Any] | None = None,
    ):
        try:
            vector = await self.embedding_model.embedding_human_query(query)
            if not vector:
                raise ValueError("embedding_human_query returned an empty vector")

            # Some embedding wrappers return [[...]] instead of [...].
            if isinstance(vector[0], list):
                vector = vector[0]

            params: dict[str, Any] = {
                "query_embeddings": [vector],
                "n_results": n_results,
                "include": ["documents", "metadatas", "distances"],
            }
            if where:
                params["where"] = where

            return self.collection.query(**params)
        except Exception:
            logger.exception("Search failed")
            raise

    def get_collection_name(self) -> str:
        return self.collection_name