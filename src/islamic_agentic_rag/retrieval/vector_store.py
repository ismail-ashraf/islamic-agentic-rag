import hashlib
from typing import Any
import chromadb
import logging

logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self, persist_directory: str, embedding_model, collection_name: str = "stories_of_prophets"):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.embedding_model = embedding_model
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )


    async def store(self, chunks: list[str], source: str = "stories_of_prophets", metadatas: list[dict[str, Any]] | None = None) -> int:
        try:
            if not chunks:
                raise ValueError("chunks must not be empty")

            ids = [
                f"{source}_{i}_{hashlib.sha256(f'{i}:{c}'.encode()).hexdigest()[:12]}"
                for i, c in enumerate(chunks)
            ]
            meta = metadatas or [{"source": source, "chunk_index": i} for i in range(len(chunks))]

            # print(len(chunks)) # 7699
            batch_size = 100
            for i in range(0,len(chunks),batch_size):
                batch = chunks[i:i+batch_size]
                vectors = await self.embedding_model.embedding_chunks_batch(batch)


            self.collection.upsert(
                ids=ids,
                documents=chunks,
                embeddings=vectors,#type:ignore
                metadatas=meta,#type:ignore
            )
            return len(chunks)
        except Exception:
            logger.exception("Storing The Embedding Failed")
            raise


    async def search(self, query: str, n_results: int = 5):
        try:
            response = await self.embedding_model.embedding_human_query(query)
            query_vector = list(response.embeddings[0].values)
            return self.collection.query(
                query_embeddings=[query_vector],
                n_results=n_results
            )


        except Exception:
            logger.exception("Search Failed")
            raise
